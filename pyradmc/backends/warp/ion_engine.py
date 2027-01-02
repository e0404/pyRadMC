"""Warp ion engine: forward runs and beamlet-resolved runs of the ion kernel.

Launch and memory management only. A batch is transported in chunks of source ions;
each chunk's descendants are drained generation by generation through two swapped
queues. The deposits, and so the results, do not depend on the chunking. Tallies are folded,
truncated and cleared on the device (:mod:`pyradmc.backends.warp.ion_scoring`).

Exempt from ``mypy --strict`` with the rest of the Warp backend (AGENTS.md 5).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt
import warp as wp
from scipy.sparse import coo_array

from pyradmc import __version__
from pyradmc.backends.ion_results import IonDijResult, IonProvenance, IonResult
from pyradmc.backends.warp.engine import _scoring_info
from pyradmc.backends.warp.ion_kernels import (
    BOOK_DEPOSITED,
    BOOK_ESCAPED,
    BOOK_LOST,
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
    PAGE,
    PAGE_NODES,
    PAGE_VOXELS,
    IonTally,
    Scores,
    SpectrumPages,
    Truncation,
    compact_blocks,
    compact_entries,
    compact_pages,
    count_blocks,
    count_entries,
    count_pages,
    finish_blocks,
    finish_run,
    fold_beamlets,
    fold_run,
    n_sums,
)
from pyradmc.backends.warp.kernels import ENERGY_QUANTUM_MEV
from pyradmc.data.ions.species import NEUTRON, PROTON, IonSpecies
from pyradmc.data.ions.tables import IonTables
from pyradmc.geometry.grid import VoxelGrid
from pyradmc.geometry.ion_spot import IonFieldSource, IonSpotBeamletSource
from pyradmc.geometry.source import BeamletSource, Source
from pyradmc.rng.host import HostRNG
from pyradmc.scoring.dij import (
    DIJ_ROULETTE_SALT,
    DijAssembler,
    TruncationMode,
    check_truncation,
    resolve_truncation,
)
from pyradmc.scoring.dose import ScoringGeometry
from pyradmc.scoring.grid import ScoringGrid
from pyradmc.scoring.ion_spectrum import (
    EnergySpectrum,
    IonDijSpectrum,
    IonSpectrum,
    voxel_media,
)
from pyradmc.scoring.ions import (
    IonScorer,
    LETd,
    ScoreTable,
    build_score_table,
    describe,
    tissue_rows,
)
from pyradmc.transport.ion import ION_RANGE_CUT, ION_STEP_ENERGY_FRACTION, neutron_majorant

__all__ = ["IonWarpEngine"]

_QUEUE_FACTOR = 2
"""Queue capacity in source ions per chunk. A 230 MeV proton leaves about one charged
descendant over its whole range; an overflow raises, it never loses a particle."""

_MAX_COLUMN_ENERGY_MEV = 1.0e10
"""Emitted energy per beamlet above which a run is refused: 4e7 protons of 230 MeV. The
channels of a Dij gather in int64 over all batches, up to 9.2e9 MeV a voxel times a value of
at most 16 (:attr:`pyradmc.scoring.ions.ScoreTable.scale`), which this leaves room for with
5 % of the energy in one voxel at the largest value."""

_NO_ROOM = (
    "the spectrum does not fit the device's free memory: ask for fewer nodes, a coarser dose grid, "
    "or a smaller one around the region of interest"
)

_MAX_HELD_ENERGY_MEV = 5.0e9
"""Emitted energy after which the sums of a spectrum, which gather in int64 over the batches, are
brought home and start again: even all of it in one entry would fit."""


def _free_memory(device: str) -> int:
    """Free memory of a device in bytes; for the CPU what a run may take."""
    d = wp.get_device(device)
    # Warp's pool gives a finished run's memory back at a synchronization, not before.
    wp.synchronize_device(d)
    return int(d.free_memory) if d.is_cuda else 2 << 30


def _page_budget(device: str) -> int:
    """Pages of a spectrum that fit half of the free memory."""
    # Kernels index the entries with an int32.
    return min((2**31 - 1) // PAGE, int(0.5 * _free_memory(device) / (8 * PAGE + 4)))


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
    scorers
        What to score beside dose (:mod:`pyradmc.scoring.ions`); by default LETd. What is
        scored does not change the dose by a bit.
    tissue
        Tissue index per transport voxel, 0 to 255, for scorers that ask for it.
    spectrum
        Keep the energy spectrum of every voxel, or of every entry of a matrix, so that scorers
        can be applied after the run (:mod:`pyradmc.scoring.ion_spectrum`). It changes no other
        result.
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
    scorers: Sequence[IonScorer] = (LETd(),)
    tissue: npt.ArrayLike | None = None
    spectrum: EnergySpectrum | None = None
    chunk_size: int = 1 << 20
    _cache: dict = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        """Upload the grid and the tables."""
        dev, tab = self.device, self.tables
        tab.require_materials(self.grid.material)
        tissue, self._n_tissues = tissue_rows(self.tissue, self.grid.shape)
        self._media = voxel_media(self.grid, self.scoring is None, tissue)
        if self.spectrum is not None:
            self.spectrum.grid(tab)  # refuses a node count the tables cannot carry
        self._scoring = ScoringGrid.for_grid(self.grid) if self.scoring is None else self.scoring
        self._gi = _scoring_info(ScoringGrid.for_grid(self.grid), dev)
        self._si = _scoring_info(self._scoring, dev)
        self._density = wp.array(self.grid.density.astype(np.float32), dtype=float, device=dev)
        self._material = wp.array(self.grid.material.astype(np.uint8), dtype=wp.uint8, device=dev)
        mass = np.asarray(self._scoring.voxel_mass, dtype=np.float64).reshape(-1)
        self._voxel_mass = wp.array(mass, dtype=wp.float64, device=dev)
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
        d.n_tissues = self._n_tissues
        medium = np.zeros((1, 1, 1), dtype=np.int32)
        if tissue is not None:
            medium = tissue * tab.n_materials + self.grid.material
        d.medium = wp.array(medium.astype(np.uint16), dtype=wp.uint16, device=dev)
        self._data = d
        self._set_scores(tab.species[0])  # a run's source may ask for another; errors show now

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
                make_ion_kernel(self._scores.n, tally.spectrum.capacity > 0),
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
        self._set_scores(ion)
        self._data.follow_neutrons = int(self.neutrons or ion == NEUTRON)

    def _set_scores(self, ion: IonSpecies) -> None:
        """Tabulate the scorers for a source of ``ion``, and keep them."""
        key, dev = ("scores", ion), self.device
        if key not in self._cache:
            table = build_score_table(self.scorers, self.tables, ion, self._n_tissues)
            s = Scores()
            s.n, s.n_quantities = len(table.channels), len(table.quantities)
            s.scale = wp.array(table.scale, dtype=wp.float64, device=dev)
            s.constant = wp.array(table.constant, dtype=wp.float64, device=dev)
            for name in ("numerator", "denominator"):
                index = np.array(getattr(table, name), dtype=np.int32)
                setattr(s, name, wp.array(index, dtype=int, device=dev))
            self._cache[key] = table, s, wp.array(table.scaled(), dtype=float, device=dev)
        self._table: ScoreTable
        self._table, self._scores, self._data.score = self._cache[key]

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
        if b[BOOK_LOST]:
            raise MemoryError(_NO_ROOM)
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
        c = self._scores.n
        t.extra = wp.zeros((n if c else 1, max(1, c)), dtype=wp.int64, device=dev)
        t.state = wp.zeros(n // BLOCK, dtype=wp.uint8, device=dev)
        return t

    def _provenance(self, seed: int) -> IonProvenance:
        return IonProvenance(
            __version__, "warp", self.device, seed, self._ion.name, self.step_fraction,
            self.range_cut, bool(self._data.follow_neutrons), self.tables.provenance,
            self.tables.recoil.name, tuple(map(describe, self.scorers)), self._table.digest,
            repr(self.spectrum) if self.spectrum is not None else "",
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
        columns = n_sums(self._scores.n, self._scores.n_quantities)
        sums = wp.zeros((tally.stride, columns), dtype=wp.float64, device=dev)
        parts, held = [], 0.0
        if self.spectrum is not None:
            tally.spectrum = self._pages(self.spectrum)
        for batch in range(n_batches):
            if held + size * source.max_energy > _MAX_HELD_ENERGY_MEV and held > 0.0:
                parts.append(self._gather_pages(tally.spectrum))
                held = 0.0
            held += size * source.max_energy * (self.spectrum is not None)
            self._shoot(source, size, batch * size, range(1), 0, seed, spots, tally, books, emitted)
            wp.launch(
                fold_run,
                dim=tally.state.size,
                inputs=[tally, self._scores, self._voxel_mass, wp.float64(size), sums],
                device=dev,
            )
        maps = self._gather_run(tally, sums, n_batches)
        ledger = {f"energy_{k}": v for k, v in self._books(books, emitted).items()}
        spectrum = None
        if self.spectrum is not None:
            parts.append(self._gather_pages(tally.spectrum))
            spectrum = self._finish_spectrum(parts, n_histories)
        return IonResult(**maps, **ledger, n_histories=n_histories, n_batches=n_batches,
                         provenance=self._provenance(seed), spectrum=spectrum)  # fmt: skip

    def _pages(self, axis: EnergySpectrum, columns: int = 1) -> SpectrumPages:
        """Empty pages for ``columns`` beamlets: one for each there can be, or what fits."""
        p, dev = SpectrumPages(), self.device
        p.particles, p.nodes = len(self.tables.species) + 1, axis.nodes
        p.per_axis = -(-axis.nodes // PAGE_NODES)
        p.first, p.per_node = axis.grid(self.tables)
        voxels = -(-self._scoring.n_voxels // BLOCK) * BLOCK  # as the tally's stride
        possible = columns * voxels // PAGE_VOXELS * 2 * p.particles * p.per_axis
        if possible >= 2**31 - 1:
            raise ValueError("a spectrum of this many nodes on this many voxels has no numbering")
        p.capacity = max(1, min(possible, _page_budget(dev)))
        p.key = wp.zeros(p.capacity, dtype=int, device=dev)
        p.quanta = wp.zeros(p.capacity * PAGE, dtype=wp.int64, device=dev)
        return p

    def _gather_pages(self, pages: SpectrumPages) -> tuple[np.ndarray, ...]:
        """Bring the entries home as ``(voxel, entry, quanta)``, and clear the pages."""
        dev, dim = self.device, pages.capacity
        filled = wp.empty(dim, dtype=int, device=dev)
        offset = wp.empty(dim, dtype=int, device=dev)
        wp.launch(count_pages, dim=dim, inputs=[pages, filled], device=dev)
        wp.utils.array_scan(filled, offset, inclusive=False)
        total = int(offset[dim - 1 :].numpy()[0]) + int(filled[dim - 1 :].numpy()[0])
        voxel, entry = (wp.empty(total, dtype=int, device=dev) for _ in range(2))
        quanta = wp.empty(total, dtype=wp.int64, device=dev)
        wp.launch(compact_pages, dim=dim, inputs=[pages, offset, voxel, entry, quanta], device=dev)
        return voxel.numpy(), entry.numpy(), quanta.numpy()

    def _finish_spectrum(self, parts: list, n_histories: int) -> IonSpectrum:
        """Sum the parts to one matrix, in MeV/g per source ion, with sorted entries."""
        voxel, entry, quanta = (np.concatenate(column) for column in zip(*parts, strict=True))
        mass = np.asarray(self._scoring.voxel_mass, dtype=np.float64).reshape(-1)[voxel]
        energy = quanta.astype(np.float64) * ENERGY_QUANTUM_MEV
        value = np.divide(energy, mass * n_histories, out=np.zeros_like(energy), where=mass > 0.0)
        shape = (self._scoring.n_voxels, self.spectrum.columns(self.tables))
        matrix = coo_array((value, (voxel, entry)), shape=shape).tocsr()
        matrix.sort_indices()
        return IonSpectrum(matrix=matrix, **self._kept())

    def _kept(self) -> dict:
        """Collect what a spectrum has to know of the run."""
        return {"axis": self.spectrum, "shape": tuple(self._scoring.shape), "tables": self.tables,
                "source": self._ion, **self._media._asdict()}  # fmt: skip

    def _gather_run(self, tally: IonTally, sums: wp.array, n_batches: int) -> dict:
        """Finish a forward run's maps on the device and bring the touched blocks home."""
        blocks = np.flatnonzero(tally.state.numpy())
        names = [q.name for q in self._table.quantities]
        width = 2 + 2 * len(names)
        out = wp.zeros((blocks.size * BLOCK, width), dtype=wp.float64, device=self.device)
        index = wp.array(blocks.astype(np.int32), dtype=int, device=self.device)
        wp.launch(
            finish_run,
            dim=(blocks.size, BLOCK),
            inputs=[self._scores, n_batches, index, sums, out],
            device=self.device,
        )
        values = out.numpy().reshape(blocks.size, BLOCK, width)

        def full(column: int) -> np.ndarray:
            whole = np.zeros((tally.state.size, BLOCK))
            whole[blocks] = values[..., column]
            return whole.reshape(-1)[: self._scoring.n_voxels].reshape(self._scoring.shape)

        return {
            "dose": full(0),
            "dose_sigma": full(1),
            "maps": {name: full(2 + 2 * j) for j, name in enumerate(names)},
            "sigmas": {name: full(3 + 2 * j) for j, name in enumerate(names)},
        }

    def run_dij(
        self,
        source: BeamletSource,
        n_histories_per_beamlet: int,
        n_batches: int,
        seed: int,
        truncation: float | None = None,
        correlated: bool = True,
        beamlet_group_size: int | None = None,
        truncation_mode: TruncationMode = "hard",
    ) -> IonDijResult:
        """Compute the matrices of dose and of the scorers' channels, one column per beamlet.

        ``truncation``, ``truncation_mode`` and ``correlated`` mean what they do for the
        photon and electron Dij (:meth:`pyradmc.backends.warp.engine.WarpEngine.run_dij`).
        Entries below that fraction of their column's maximum dose (default: 1e-4, the
        charged-particle threshold, measured for protons in docs/decisions.md) are
        dropped, or play Russian roulette under ``"stochastic"``, which keeps the
        expectation of the dose and of every channel. Beamlets share their random streams.
        With a ``spectrum`` every stored entry has one; a group of beamlets whose spectra do not
        fit the device's memory is run again in halves, which changes no result.
        """
        if n_histories_per_beamlet % n_batches:
            raise ValueError("n_histories_per_beamlet must be a multiple of n_batches")
        truncation = resolve_truncation(truncation, {"electron"})
        check_truncation(truncation, truncation_mode)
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
            truncation_mode=truncation_mode,
            seed=seed,
        )
        rule = Truncation()
        rule.relative = truncation
        rule.stochastic = int(truncation_mode == "stochastic")
        rule.seed = seed ^ DIJ_ROULETTE_SALT
        spectra: list[tuple[np.ndarray, ...]] = []
        if self.spectrum is not None:
            tally.spectrum = self._pages(self.spectrum, group)
        start = 0
        while start < source.n_beamlets:
            members = range(start, min(start + group, source.n_beamlets))
            before = [wp.clone(a) for a in (books, emitted)]
            for batch in range(n_batches):
                self._shoot(source, size, batch * size, members, stride, seed, spots,
                            tally, books, emitted)  # fmt: skip
                if self.spectrum is not None and books.numpy()[BOOK_LOST]:
                    break
                wp.launch(
                    fold_beamlets,
                    dim=tally.state.size,
                    inputs=[tally, self._voxel_mass, wp.float64(size), s1, s2],
                    device=dev,
                )
            else:
                rule.first_column = start
                counts, indices, dose, sigma, extra, nodes = self._compact(
                    tally, s1, s2, len(members), n_batches, n_histories_per_beamlet, rule
                )
                assembler.add_sparse_block(start, counts, indices, dose, sigma)
                extras.append(extra)
                spectra.append(nodes)
                start += len(members)
                continue
            # No room for the group's spectra: forget it, and go on with half as many beamlets.
            if len(members) == 1:
                raise MemoryError(_NO_ROOM)
            group = len(members) // 2
            for now, then in zip((books, emitted), before, strict=True):
                wp.copy(now, then)
            for a in (tally.dose, tally.extra, tally.state, tally.spectrum.key,
                      tally.spectrum.quanta, s1, s2):  # fmt: skip
                a.zero_()
        ledger = self._books(books, emitted)
        neutral = ledger.pop("neutral")
        matrix = assembler.finalize(**{f"energy_{name}": v for name, v in ledger.items()})
        sums = np.ascontiguousarray(np.concatenate(extras).T)
        names = [channel.name for channel in self._table.channels]
        kept = None
        if self.spectrum is not None:
            counts, column, energy = (np.concatenate(a) for a in zip(*spectra, strict=True))
            starts = np.concatenate(([0], np.cumsum(counts, dtype=np.int64)))
            kept = IonDijSpectrum(start=starts, column=column, energy=energy, **self._kept())
        return IonDijResult(matrix, dict(zip(names, sums, strict=True)), self._table.quantities,
                            energy_neutral=neutral, provenance=self._provenance(seed),
                            spectrum=kept)  # fmt: skip

    def _group_size(self, n_voxels: int) -> int:
        """Beamlets whose dense maps take half of the free memory."""
        free = _free_memory(self.device)
        voxels = n_voxels + BLOCK  # a column is padded to whole blocks
        # Dose and its two sums, the channels, and a byte per block.
        per_voxel = 8 * (3 + self._scores.n) + 1
        # Kernels index (beamlet, voxel) with an int32.
        largest = min(256, (2**31 - 1) // voxels)
        share = 0.5
        if self.spectrum is not None:
            # Leave room for the spectra, whose pages are numbered with an int32, too. A group
            # too large for them is transported in vain: 64 rarely is, and larger gains nothing.
            pages = 2 * self.spectrum.columns(self.tables) // PAGE_NODES  # with the rounding up
            largest = min(largest, (2**31 - 2) * PAGE_VOXELS // (pages * voxels))
            share, largest = 0.25, min(largest, 64)
        return max(1, min(largest, int(share * free / (per_voxel * voxels))))

    def _compact(
        self, tally: IonTally, s1: wp.array, s2: wp.array, n: int, n_batches: int,
        n_histories: int, rule: Truncation,
    ) -> tuple[np.ndarray, ...]:  # fmt: skip
        """Truncate a group's maps to sparse columns on the device, and clear them.

        Returns counts per column, voxel indices, dose, its error, the channels as
        ``(entry, channel)``, and the spectra as nodes per entry, their columns and energies.
        """
        dev, dim = self.device, tally.state.size
        top = wp.zeros(dim * BLOCK // tally.stride, dtype=wp.float64, device=dev)
        wp.launch(finish_blocks, dim=dim, inputs=[tally, n_batches, s1, s2, top], device=dev)
        kept = wp.empty(dim, dtype=int, device=dev)
        counts = wp.zeros(top.size, dtype=int, device=dev)
        wp.launch(
            count_blocks, dim=dim, inputs=[tally, s1, s2, rule, top, kept, counts], device=dev
        )
        per_column = counts.numpy().astype(np.int64)[:n]
        total = int(per_column.sum())
        if total >= 2**31:
            raise MemoryError("a beamlet group keeps more than 2^31 entries: use a smaller one")
        offset = wp.empty(dim, dtype=int, device=dev)
        wp.utils.array_scan(kept, offset, inclusive=False)
        index = wp.empty(total, dtype=wp.int64, device=dev)
        dose, sigma = (wp.empty(total, dtype=wp.float64, device=dev) for _ in range(2))
        k = self._scores.n
        extra = wp.empty((total, max(1, k)), dtype=wp.float64, device=dev)
        wp.launch(
            compact_blocks,
            dim=dim,
            inputs=[tally, self._scores, self._voxel_mass, wp.float64(n_histories), s1, s2, rule,
                    top, offset, index, dose, sigma, extra],
            device=dev,
        )  # fmt: skip
        nodes: tuple[np.ndarray, ...] = ()
        if self.spectrum is not None:
            nodes = self._compact_spectra(tally, per_column, index, dose)
        return per_column, index.numpy(), dose.numpy(), sigma.numpy(), extra.numpy()[:, :k], nodes

    def _compact_spectra(
        self, tally: IonTally, per_column: np.ndarray, index: wp.array, dose: wp.array
    ) -> tuple[np.ndarray, ...]:
        """Bring the spectra of a group's entries home, and clear the pages."""
        dev, dim, pages = self.device, index.size, tally.spectrum
        column = np.repeat(np.arange(per_column.size, dtype=np.int32), per_column)
        column = wp.array(column, dtype=int, device=dev)
        filled = wp.empty(dim, dtype=int, device=dev)
        offset = wp.empty(dim, dtype=int, device=dev)
        inputs = [pages, tally.stride, column, index]
        wp.launch(count_entries, dim=dim, inputs=[*inputs, filled], device=dev)
        wp.utils.array_scan(filled, offset, inclusive=False)  # below 2^31: so are the pages' nodes
        counts = filled.numpy()
        total = int(counts.sum(dtype=np.int64))
        node = wp.empty(total, dtype=wp.uint16, device=dev)
        energy = wp.empty(total, dtype=float, device=dev)
        wp.launch(
            compact_entries, dim=dim, inputs=[*inputs, dose, offset, node, energy], device=dev
        )
        pages.key.zero_()
        pages.quanta.zero_()
        return counts, node.numpy(), energy.numpy()
