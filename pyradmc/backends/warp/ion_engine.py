"""Warp ion engine: forward runs and beamlet-resolved runs of the ion kernel.

Launch and memory management only. A batch is transported in chunks of source ions;
each chunk's descendants are drained generation by generation through two swapped
queues. The deposits, and so the results, do not depend on the chunking.

Exempt from ``mypy --strict`` with the rest of the Warp backend (AGENTS.md 5).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import warp as wp

from pyradmc import __version__
from pyradmc.backends.ion_results import (
    ION_CHANNELS,
    IonBatchTally,
    IonDijResult,
    IonProvenance,
    IonResult,
)
from pyradmc.backends.warp.engine import _scoring_info
from pyradmc.backends.warp.ion_kernels import (
    BOOK_DEPOSITED,
    BOOK_ESCAPED,
    BOOK_NEUTRAL,
    BOOK_STALLED,
    BOOK_UNSCORED,
    N_BOOKS,
    IonData,
    IonQueue,
    add_channel,
    gather_entries,
    generate_spots,
    generate_upload,
    ion_kernel,
)
from pyradmc.backends.warp.kernels import (
    ENERGY_QUANTUM_MEV,
    accumulate_dij_batch,
    column_max,
    compact_column_chunked,
    count_kept_per_chunk,
    finalize_run,
    truncation_chunk_layout,
)
from pyradmc.data.ions.species import NEUTRON, PROTON
from pyradmc.data.ions.tables import IonTables
from pyradmc.geometry.grid import VoxelGrid
from pyradmc.geometry.ion_spot import IonFieldSource, IonSpotBeamletSource
from pyradmc.geometry.source import BeamletSource, Source
from pyradmc.rng.host import HostRNG
from pyradmc.scoring.dij import DijAssembler, resolve_truncation
from pyradmc.scoring.dose import ScoringGeometry
from pyradmc.scoring.grid import ScoringGrid
from pyradmc.transport.ion import ION_RANGE_CUT, ION_STEP_ENERGY_FRACTION, neutron_majorant

__all__ = ["IonWarpEngine"]

_QUEUE_FACTOR = 2
"""Queue capacity in source ions per chunk. A 230 MeV proton leaves about one charged
descendant over its whole range; an overflow raises, it never loses a particle."""


@dataclass
class IonWarpEngine:
    """Proton and light-ion transport on a Warp device.

    Parameters
    ----------
    grid
        The transport grid (density, material).
    tables
        Ion data, :func:`pyradmc.data.ions.build_ion_tables`.
    scoring
        Dose grid, rectilinear or cylindrical; default the transport grid.
    device
        Warp device name.
    neutrons
        Follow the neutrons of nuclear reactions. Without them the dose loses its widest
        halo, some 0.3 % of the total at 150 MeV; every other deposit stays the same.
    chunk_size
        Source ions in flight at a time. Scheduling only, never the result.
    """

    grid: VoxelGrid
    tables: IonTables
    scoring: ScoringGeometry | None = None
    device: str = "cuda:0"
    step_fraction: float = ION_STEP_ENERGY_FRACTION
    range_cut: float = ION_RANGE_CUT
    neutrons: bool = True
    chunk_size: int = 1 << 20
    _cache: dict = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        """Upload the grid and the tables."""
        dev, tab = self.device, self.tables
        self._scoring = ScoringGrid.for_grid(self.grid) if self.scoring is None else self.scoring
        self._gi = _scoring_info(ScoringGrid.for_grid(self.grid), dev)
        self._si = _scoring_info(self._scoring, dev)
        self._density = wp.array(self.grid.density.astype(np.float32), dtype=float, device=dev)
        self._material = wp.array(self.grid.material.astype(np.uint8), dtype=wp.uint8, device=dev)
        self._mass = np.asarray(self._scoring.voxel_mass, dtype=np.float64)
        self._voxel_mass = wp.array(self._mass.reshape(-1), dtype=wp.float64, device=dev)
        d = IonData()
        for name in ("values", "mass_ratio", "emit_yield", "emit_x", "emit_slope", "emit_local",
                     "elastic_shape", "recoil_mass", "neutron_sigma"):  # fmt: skip
            array = np.ascontiguousarray(getattr(tab, name), dtype=np.float32)
            setattr(d, name, wp.array(array, dtype=float, device=dev))
        d.emit_species = wp.array(tab.emit_species.astype(np.int32), dtype=int, device=dev)
        d.n_materials, d.n_nodes, d.n_species = tab.n_materials, tab.n_nodes, len(tab.species)
        d.log_eps_min, d.inv_dlog = tab.log_eps_min, tab.inv_dlog
        d.eps_floor = 1.05 * math.exp(tab.log_eps_min)
        d.emit_log_min, d.emit_inv_dlog = tab.emit_log_min, tab.emit_inv_dlog
        d.n_channels, d.n_emit_nodes = tab.n_channels, tab.emit_local.shape[1]
        d.n_quantiles = tab.emit_x.shape[2] - 1
        majorant = neutron_majorant(self.grid, tab).astype(np.float32)
        d.neutron_majorant = wp.array(majorant, dtype=float, device=dev)
        d.neutron_log_min, d.neutron_inv_dlog = tab.neutron_log_min, tab.neutron_inv_dlog
        d.n_neutron_nodes, d.proton = majorant.size, tab.proton
        d.step_fraction, d.range_cut = self.step_fraction, self.range_cut
        self._data = d

    # --- particles -------------------------------------------------------------------

    def _queue(self, slot: int, capacity: int) -> IonQueue:
        """One of the two queues, grown on demand and kept."""
        q = self._cache.get(("queue", slot))
        if q is None or q.capacity < capacity:
            q = IonQueue()
            for name in ("energy", "x", "y", "z", "ux", "uy", "uz"):
                setattr(q, name, wp.empty(capacity, dtype=float, device=self.device))
            q.species = wp.empty(capacity, dtype=int, device=self.device)
            q.column = wp.empty(capacity, dtype=int, device=self.device)
            q.rng = wp.empty(capacity, dtype=wp.uint32, device=self.device)
            q.capacity = capacity
            self._cache["queue", slot] = q
        return q

    def _transport(self, n: int, tally: wp.array, books: wp.array) -> None:
        """Drain the ``n`` ions of queue 0 and all their descendants."""
        capacity = max(4096, _QUEUE_FACTOR * self.chunk_size)
        active, idle = self._queue(0, capacity), self._queue(1, capacity)
        count = self._cache.setdefault("count", wp.zeros(1, dtype=int, device=self.device))
        while n > 0:
            count.zero_()
            wp.launch(
                ion_kernel,
                dim=n,
                inputs=[active, 0, idle, count, self._gi, self._si, self._density,
                        self._material, self._data, tally, books],
                device=self.device,
            )  # fmt: skip
            n = int(count.numpy()[0])
            if n > capacity:
                raise RuntimeError(f"ion queue overflow: {n} descendants for {capacity} slots")
            active, idle = idle, active

    def _set_species(self, source: Source | BeamletSource) -> None:
        """Note what the source emits; refuse energies above the tables."""
        ion = getattr(source, "species", PROTON)
        if source.max_energy / ion.mass_ratio > self.tables.e_max * (1.0 + 1.0e-5):
            raise ValueError(f"source reaches {source.max_energy} MeV, above the ion tables")
        self._ion, self._first = ion, self.tables.index(ion)
        # A neutron deposits nothing itself: its LETd is that of the protons it sets free.
        self._data.own_species = self.tables.proton if ion == NEUTRON else self._first
        self._data.follow_neutrons = int(self.neutrons or ion == NEUTRON)

    def _spot_arrays(self, spots: IonSpotBeamletSource) -> list:
        """Device copies of a spot source's sampling arrays."""
        d = spots.data
        arrays = [wp.array(a.astype(np.float32), dtype=float, device=self.device)
                  for a in (d.spots, d.edges, d.cdf)]  # fmt: skip
        return [*arrays, d.n_bins]

    def _shoot(
        self, source, n: int, first: int, beamlets: range, stride: int, seed: int,
        spots: list | None, tally: wp.array, books: wp.array, emitted: wp.array,
    ) -> None:  # fmt: skip
        """Transport ``n`` histories, from number ``first``, of each beamlet of a group."""
        species, dev = self._first, self.device
        q = self._queue(0, max(4096, _QUEUE_FACTOR * self.chunk_size))
        cdf = getattr(source, "cdf", None)
        weights = np.ones((1, 1)) if cdf is None else cdf[None, :]
        weights = wp.array(weights.astype(np.float32), dtype=float, device=dev)
        done = 0
        while done < n:
            per = min(n - done, max(1, self.chunk_size // len(beamlets)))
            total = per * len(beamlets)
            if spots is not None:
                wp.launch(
                    generate_spots,
                    dim=total,
                    inputs=[q, seed, first + done, per, stride, beamlets.start, weights,
                            0 if cdf is None else cdf.size, species, *spots, emitted],
                    device=dev,
                )  # fmt: skip
            else:
                for local, beamlet in enumerate(beamlets):
                    ions = self._host_sample(source, beamlet, seed, first + done, per, stride)
                    ions = wp.array(ions, dtype=float, device=dev)
                    wp.launch(
                        generate_upload,
                        dim=per,
                        inputs=[q, seed, first + done, beamlet * stride, local, species, ions,
                                local * per, emitted],
                        device=dev,
                    )  # fmt: skip
            self._transport(total, tally, books)
            done += per

    @staticmethod
    def _host_sample(source, beamlet: int, seed: int, first: int, n: int, stride: int):
        """Phase space of a source without a device sampler, through its ``emit``."""
        rng = HostRNG()
        rows = np.empty((n, 7), dtype=np.float32)
        for k in range(n):
            state = rng.init_state(seed, first + beamlet * stride + k)
            p = source.emit(state) if isinstance(source, Source) else source.emit(beamlet, state)
            if p.weight != 1.0:
                raise ValueError("the ion engine transports unit-weight sources only")
            rows[k] = p[:7]
        return rows

    def _books(self, books: wp.array, emitted: wp.array) -> dict[str, float]:
        """Read the energy books; raise if a particle hit the step limit."""
        b = books.numpy()
        if b[BOOK_STALLED]:
            raise RuntimeError(f"{b[BOOK_STALLED]} ions did not finish")
        slots = {"deposited": BOOK_DEPOSITED, "unscored": BOOK_UNSCORED,
                 "escaped": BOOK_ESCAPED, "neutral": BOOK_NEUTRAL}  # fmt: skip
        totals = {name: float(b[slot]) * ENERGY_QUANTUM_MEV for name, slot in slots.items()}
        return {"emitted": float(emitted.numpy()[0]) * ENERGY_QUANTUM_MEV, **totals}

    def _tally(self, n: int) -> wp.array:
        """Fixed-point tally of ``n`` column-voxels by channel, channels last.

        The order matters: Warp keeps strides as int32 bytes, so a channel-first map
        overflows its row stride at 2^28 column-voxels and writes out of bounds.
        """
        return wp.zeros((n, len(ION_CHANNELS)), dtype=wp.int64, device=self.device)

    def _provenance(self, seed: int) -> IonProvenance:
        return IonProvenance(
            __version__, "warp", self.device, seed, self._ion.name, self.step_fraction,
            self.range_cut, bool(self._data.follow_neutrons), self.tables.provenance,
        )  # fmt: skip

    # --- runs ------------------------------------------------------------------------

    def run(self, source: Source, n_histories: int, seed: int, n_batches: int = 10) -> IonResult:
        """Transport ``n_histories`` ions of an open source in ``n_batches`` equal batches."""
        if n_histories % n_batches:
            raise ValueError("n_histories must be a multiple of n_batches")
        self._set_species(source)
        spots = self._spot_arrays(source.beamlets) if isinstance(source, IonFieldSource) else None
        dev, size = self.device, n_histories // n_batches
        tally = self._tally(self._scoring.n_voxels)
        books = wp.zeros(N_BOOKS, dtype=wp.int64, device=dev)
        emitted = wp.zeros(1, dtype=wp.int64, device=dev)
        fold = IonBatchTally(self._mass)
        for batch in range(n_batches):
            self._shoot(source, size, batch * size, range(1), 0, seed, spots, tally, books, emitted)
            fold.add_batch(tally.numpy().T * ENERGY_QUANTUM_MEV, size)
            tally.zero_()
        return fold.finalize(self._books(books, emitted), n_histories, self._provenance(seed))

    def run_dij(
        self,
        source: BeamletSource,
        n_histories_per_beamlet: int,
        seed: int,
        n_batches: int = 10,
        truncation: float | None = None,
        correlated: bool = True,
        beamlet_group_size: int | None = None,
    ) -> IonDijResult:
        """Compute dose, LET and biological matrices, one column per beamlet.

        ``truncation`` and ``correlated`` mean what they do for the photon and electron
        Dij (:meth:`pyradmc.backends.warp.engine.WarpEngine.run_dij`): entries below that
        fraction of their column's maximum dose are dropped (default: the charged-particle
        threshold), and beamlets share their random streams.
        """
        if n_histories_per_beamlet % n_batches:
            raise ValueError("n_histories_per_beamlet must be a multiple of n_batches")
        truncation = resolve_truncation(truncation, {"electron"})
        self._set_species(source)
        spots = self._spot_arrays(source) if isinstance(source, IonSpotBeamletSource) else None
        dev, n_vox = self.device, self._scoring.n_voxels
        size, stride = n_histories_per_beamlet // n_batches, 0
        if not correlated:
            stride = n_histories_per_beamlet
            if stride * source.n_beamlets >= 2**31:
                raise ValueError("independent sampling runs out of 2^31 history numbers")
        group = beamlet_group_size or self._group_size(n_vox)
        group = min(group, source.n_beamlets)

        def f64(n: int) -> wp.array:
            return wp.zeros(n, dtype=wp.float64, device=dev)

        tally = self._tally(group * n_vox)
        books = wp.zeros(N_BOOKS, dtype=wp.int64, device=dev)
        emitted, quanta = (wp.zeros(1, dtype=wp.int64, device=dev) for _ in range(2))
        s1, s2, *means = (f64(group * n_vox) for _ in range(1 + len(ION_CHANNELS)))
        columns: list[list[np.ndarray]] = [[] for _ in means]
        assembler = DijAssembler(
            grid_shape=self._scoring.shape,
            n_beamlets=source.n_beamlets,
            n_histories_per_beamlet=n_histories_per_beamlet,
            n_batches=n_batches,
            truncation=truncation,
            correlated=correlated,
        )
        scale = wp.float64(ENERGY_QUANTUM_MEV / n_histories_per_beamlet)
        for start in range(0, source.n_beamlets, group):
            members = range(start, min(start + group, source.n_beamlets))
            dense = len(members) * n_vox
            for a in (s1, s2, *means):
                a.zero_()
            for batch in range(n_batches):
                self._shoot(source, size, batch * size, members, stride, seed, spots,
                            tally, books, emitted)  # fmt: skip
                wp.launch(
                    accumulate_dij_batch,
                    dim=dense,
                    inputs=[tally[:, 0], self._voxel_mass, n_vox, wp.float64(size),
                            wp.float64(ENERGY_QUANTUM_MEV), s1, s2, quanta],
                    device=dev,
                )  # fmt: skip
                for channel, total in enumerate(means, start=1):
                    inputs = [tally, channel, self._voxel_mass, n_vox, scale, total]
                    wp.launch(add_channel, dim=dense, inputs=inputs, device=dev)
            wp.launch(finalize_run, dim=dense, inputs=[s1, s2, n_batches, s1, s2], device=dev)
            counts, indices, dose, sigma = self._compact(s1, s2, len(members), truncation)
            assembler.add_sparse_block(start, counts, indices, dose, sigma)
            flat = indices + np.repeat(np.arange(len(members), dtype=np.int64) * n_vox, counts)
            flat = wp.array(flat, dtype=wp.int64, device=dev)
            for kept, total in zip(columns, means, strict=True):
                out = f64(flat.size)
                wp.launch(gather_entries, dim=flat.size, inputs=[total, flat, out], device=dev)
                kept.append(out.numpy())
        ledger = self._books(books, emitted)
        neutral = ledger.pop("neutral")
        matrix = assembler.finalize(**{f"energy_{name}": v for name, v in ledger.items()})
        return IonDijResult(matrix, *(np.concatenate(c) for c in columns),
                            energy_neutral=neutral, provenance=self._provenance(seed))  # fmt: skip

    def _group_size(self, n_voxels: int) -> int:
        """Beamlets whose dense maps (11 float64 each) take half of the free memory."""
        d = wp.get_device(self.device)
        free = d.free_memory if d.is_cuda else 2 << 30
        # Kernels index (beamlet, voxel) with an int32.
        largest = min(256, (2**31 - 1) // n_voxels)
        return max(1, min(largest, int(0.5 * free / (11 * 8 * n_voxels))))

    def _compact(
        self, mean: wp.array, sigma: wp.array, n: int, truncation: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Truncate a group's dense maps to CSC on the device, with the package's kernels."""
        dev, n_vox = self.device, self._scoring.n_voxels
        n_chunks, chunk = truncation_chunk_layout(n_vox, n)
        t = wp.float64(truncation)
        top = wp.zeros(n, dtype=wp.float64, device=dev)
        wp.launch(column_max, dim=n * n_vox, inputs=[mean, n_vox, top], device=dev)
        kept = wp.zeros(n * n_chunks, dtype=wp.int32, device=dev)
        layout = [n_vox, n_chunks, chunk, t, top]
        wp.launch(count_kept_per_chunk, dim=kept.size, inputs=[mean, *layout, kept], device=dev)
        per_chunk = kept.numpy()
        total = int(per_chunk.sum())
        base = np.concatenate([[0], np.cumsum(per_chunk)[:-1]]).astype(np.int32)
        out = [wp.empty(total, dtype=k, device=dev) for k in (wp.int64, wp.float64, wp.float64)]
        cursor = wp.array(base, dtype=wp.int32, device=dev)
        wp.launch(compact_column_chunked, dim=kept.size,
                  inputs=[mean, sigma, *layout, cursor, *out], device=dev)  # fmt: skip
        counts = per_chunk.reshape(n, n_chunks).sum(axis=1)
        return (counts, *(a.numpy() for a in out))
