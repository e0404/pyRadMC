"""Warp ion engine: forward runs and beamlet-resolved runs of the ion kernel.

Launch and memory management only. A batch is transported in chunks of source ions;
each chunk's descendants are drained generation by generation through two swapped
queues. The deposits, and so the results, do not depend on the chunking. Tallies are folded,
truncated and cleared on the device (:mod:`pyradmc.backends.warp.ion_scoring`).

Exempt from ``mypy --strict`` with the rest of the Warp backend (AGENTS.md 5).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import warp as wp

from pyradmc import __version__
from pyradmc.backends.ion_results import IonDijResult, IonProvenance, IonResult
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
    generate_spots,
    generate_upload,
    make_ion_kernel,
)
from pyradmc.backends.warp.ion_scoring import (
    BLOCK,
    SCORE_BIOLOGY,
    SCORE_LET,
    SUMS_PER_LET,
    IonTally,
    compact_blocks,
    count_blocks,
    finish_blocks,
    finish_run,
    fold_beamlets,
    fold_run,
    numerators,
)
from pyradmc.backends.warp.kernels import ENERGY_QUANTUM_MEV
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

_MAX_COLUMN_ENERGY_MEV = 1.0e10
"""Emitted energy per beamlet above which a run is refused: 4e7 protons of 230 MeV. The
numerators of a Dij gather in int64 over all batches, up to 9.2e9 MeV keV/um a voxel, which
this leaves room for with 5 % of the energy in one voxel at an LETd of 18 keV/um."""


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
    let, biology
        Score LETd; score alpha and sqrt(beta), by default if the tables were built with a
        biological model. What is left out is ``None`` in the result and costs nothing; the
        dose does not change by a bit.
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
    let: bool = True
    biology: bool | None = None
    chunk_size: int = 1 << 20
    _cache: dict = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        """Upload the grid and the tables."""
        dev, tab = self.device, self.tables
        tab.require_materials(self.grid.material)
        if self.biology is None:
            self.biology = tab.biology is not None
        elif self.biology and tab.biology is None:
            raise ValueError("alpha and beta need tables built with a biological model")
        self._scoring = ScoringGrid.for_grid(self.grid) if self.scoring is None else self.scoring
        self._gi = _scoring_info(ScoringGrid.for_grid(self.grid), dev)
        self._si = _scoring_info(self._scoring, dev)
        self._density = wp.array(self.grid.density.astype(np.float32), dtype=float, device=dev)
        self._material = wp.array(self.grid.material.astype(np.uint8), dtype=wp.uint8, device=dev)
        mass = np.asarray(self._scoring.voxel_mass, dtype=np.float64).reshape(-1)
        self._voxel_mass = wp.array(mass, dtype=wp.float64, device=dev)
        self._score = SCORE_LET * bool(self.let) + SCORE_BIOLOGY * bool(self.biology)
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

    def _transport(self, n: int, tally: IonTally, books: wp.array) -> None:
        """Drain the ``n`` ions of queue 0 and all their descendants."""
        capacity = max(4096, _QUEUE_FACTOR * self.chunk_size)
        active, idle = self._queue(0, capacity), self._queue(1, capacity)
        count = self._cache.setdefault("count", wp.zeros(1, dtype=int, device=self.device))
        while n > 0:
            count.zero_()
            wp.launch(
                make_ion_kernel(self._score),
                dim=n,
                inputs=[active, idle, count, self._gi, self._si, self._density,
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
        spots: list | None, tally: IonTally, books: wp.array, emitted: wp.array,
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

    def _tally(self, columns: int) -> IonTally:
        """Empty maps for a group of ``columns`` beamlets."""
        t, dev = IonTally(), self.device
        t.stride = -(-self._scoring.n_voxels // BLOCK) * BLOCK
        n = columns * t.stride
        t.dose = wp.zeros(n, dtype=wp.int64, device=dev)
        t.extra = wp.zeros((n if self._score else 1, max(1, numerators(self._score))),
                           dtype=wp.int64, device=dev)  # fmt: skip
        t.state = wp.zeros(n // BLOCK, dtype=wp.uint8, device=dev)
        return t

    def _provenance(self, seed: int) -> IonProvenance:
        return IonProvenance(
            __version__, "warp", self.device, seed, self._ion.name, self.step_fraction,
            self.range_cut, bool(self._data.follow_neutrons), self.tables.provenance,
            self.tables.biology if self.biology else None,
        )  # fmt: skip

    # --- runs ------------------------------------------------------------------------

    def run(self, source: Source, n_histories: int, n_batches: int, seed: int) -> IonResult:
        """Transport ``n_histories`` ions of an open source in ``n_batches`` equal batches."""
        if n_histories % n_batches:
            raise ValueError("n_histories must be a multiple of n_batches")
        self._set_species(source)
        spots = self._spot_arrays(source.beamlets) if isinstance(source, IonFieldSource) else None
        dev, size = self.device, n_histories // n_batches
        tally = self._tally(1)
        books = wp.zeros(N_BOOKS, dtype=wp.int64, device=dev)
        emitted = wp.zeros(1, dtype=wp.int64, device=dev)
        n_sums = 2 + SUMS_PER_LET * self.let
        sums = wp.zeros((tally.stride, n_sums), dtype=wp.float64, device=dev)
        for batch in range(n_batches):
            self._shoot(source, size, batch * size, range(1), 0, seed, spots, tally, books, emitted)
            wp.launch(
                fold_run,
                dim=tally.state.size,
                inputs=[tally, self._score, self._voxel_mass, wp.float64(size), sums],
                device=dev,
            )
        maps = self._gather_run(tally, sums, n_batches, n_histories)
        ledger = {f"energy_{k}": v for k, v in self._books(books, emitted).items()}
        return IonResult(**maps, **ledger, n_histories=n_histories, n_batches=n_batches,
                         provenance=self._provenance(seed))  # fmt: skip

    def _gather_run(
        self, tally: IonTally, sums: wp.array, n_batches: int, n_histories: int
    ) -> dict[str, np.ndarray | None]:
        """Finish a forward run's maps on the device and bring the touched blocks home."""
        blocks = np.flatnonzero(tally.state.numpy())
        names = ["dose", "dose_sigma"]
        names += ["let_d", "let_d_sigma"] * self.let + ["alpha", "sqrt_beta"] * self.biology
        out = wp.zeros((blocks.size * BLOCK, len(names)), dtype=wp.float64, device=self.device)
        wp.launch(
            finish_run,
            dim=(blocks.size, BLOCK),
            inputs=[tally, self._score, n_batches, self._voxel_mass, wp.float64(n_histories),
                    wp.array(blocks.astype(np.int32), dtype=int, device=self.device), sums, out],
            device=self.device,
        )  # fmt: skip
        values = out.numpy().reshape(blocks.size, BLOCK, len(names))
        maps: dict[str, np.ndarray | None] = dict.fromkeys(
            ("dose", "dose_sigma", "let_d", "let_d_sigma", "alpha", "sqrt_beta")
        )
        for c, name in enumerate(names):
            full = np.zeros((tally.state.size, BLOCK))
            full[blocks] = values[..., c]
            maps[name] = full.reshape(-1)[: self._scoring.n_voxels].reshape(self._scoring.shape)
        return maps

    def run_dij(
        self,
        source: BeamletSource,
        n_histories_per_beamlet: int,
        n_batches: int,
        seed: int,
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
        if n_histories_per_beamlet * source.max_energy > _MAX_COLUMN_ENERGY_MEV:
            raise ValueError("too many histories per beamlet for the fixed-point tallies")
        group = beamlet_group_size or self._group_size(n_vox)
        group = min(group, source.n_beamlets)
        tally = self._tally(group)
        books = wp.zeros(N_BOOKS, dtype=wp.int64, device=dev)
        emitted = wp.zeros(1, dtype=wp.int64, device=dev)
        s1, s2 = (wp.zeros(tally.dose.size, dtype=wp.float64, device=dev) for _ in range(2))
        extras: list[np.ndarray] = []
        assembler = DijAssembler(
            grid_shape=self._scoring.shape,
            n_beamlets=source.n_beamlets,
            n_histories_per_beamlet=n_histories_per_beamlet,
            n_batches=n_batches,
            truncation=truncation,
            correlated=correlated,
        )
        for start in range(0, source.n_beamlets, group):
            members = range(start, min(start + group, source.n_beamlets))
            for batch in range(n_batches):
                self._shoot(source, size, batch * size, members, stride, seed, spots,
                            tally, books, emitted)  # fmt: skip
                wp.launch(
                    fold_beamlets,
                    dim=tally.state.size,
                    inputs=[tally, int(self.let), self._voxel_mass, wp.float64(size), s1, s2],
                    device=dev,
                )
            counts, indices, dose, sigma, extra = self._compact(
                tally, s1, s2, len(members), n_batches, n_histories_per_beamlet, truncation
            )
            assembler.add_sparse_block(start, counts, indices, dose, sigma)
            extras.append(extra)
        ledger = self._books(books, emitted)
        neutral = ledger.pop("neutral")
        matrix = assembler.finalize(**{f"energy_{name}": v for name, v in ledger.items()})
        columns = iter(np.ascontiguousarray(np.concatenate(extras).T))
        let_dose, let_norm = (next(columns) if self.let else None for _ in range(2))
        alpha, sqrt_beta = (next(columns) if self.biology else None for _ in range(2))
        return IonDijResult(matrix, let_dose, let_norm, alpha, sqrt_beta,
                            energy_neutral=neutral, provenance=self._provenance(seed))  # fmt: skip

    def _group_size(self, n_voxels: int) -> int:
        """Beamlets whose dense maps take half of the free memory."""
        d = wp.get_device(self.device)
        free = d.free_memory if d.is_cuda else 2 << 30
        voxels = n_voxels + BLOCK  # a column is padded to whole blocks
        # Dose and its two sums, the numerators, and a byte per block.
        per_voxel = 8 * (3 + numerators(self._score)) + 1
        # Kernels index (beamlet, voxel) with an int32.
        largest = min(256, (2**31 - 1) // voxels)
        return max(1, min(largest, int(0.5 * free / (per_voxel * voxels))))

    def _compact(
        self, tally: IonTally, s1: wp.array, s2: wp.array, n: int, n_batches: int,
        n_histories: int, truncation: float,
    ) -> tuple[np.ndarray, ...]:  # fmt: skip
        """Truncate a group's maps to sparse columns on the device, and clear them.

        Returns counts per column, voxel indices, dose, its error, and the numerators as
        ``(entry, numerator)``.
        """
        dev, dim, t = self.device, tally.state.size, wp.float64(truncation)
        top = wp.zeros(dim * BLOCK // tally.stride, dtype=wp.float64, device=dev)
        wp.launch(finish_blocks, dim=dim, inputs=[tally, n_batches, s1, s2, top], device=dev)
        kept = wp.empty(dim, dtype=int, device=dev)
        counts = wp.zeros(top.size, dtype=int, device=dev)
        wp.launch(count_blocks, dim=dim, inputs=[tally, s1, t, top, kept, counts], device=dev)
        per_column = counts.numpy().astype(np.int64)[:n]
        total = int(per_column.sum())
        if total >= 2**31:
            raise MemoryError("a beamlet group keeps more than 2^31 entries: use a smaller one")
        offset = wp.empty(dim, dtype=int, device=dev)
        wp.utils.array_scan(kept, offset, inclusive=False)
        index = wp.empty(total, dtype=wp.int64, device=dev)
        dose, sigma = (wp.empty(total, dtype=wp.float64, device=dev) for _ in range(2))
        k = numerators(self._score)
        extra = wp.empty((total, max(1, k)), dtype=wp.float64, device=dev)
        wp.launch(
            compact_blocks,
            dim=dim,
            inputs=[tally, k, self._voxel_mass, wp.float64(n_histories), s1, s2, t, top, offset,
                    index, dose, sigma, extra],
            device=dev,
        )  # fmt: skip
        return per_column, index.numpy(), dose.numpy(), sigma.numpy(), extra.numpy()[:, :k]
