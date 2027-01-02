"""Reference ion engine: the step loop of :mod:`pyradmc.transport.ion`, in NumPy."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt
from scipy.sparse import csr_array

from pyradmc import __version__
from pyradmc.backends.ion_results import IonBatchTally, IonProvenance, IonResult
from pyradmc.data.ions.species import NEUTRON, PROTON
from pyradmc.data.ions.tables import IonTables
from pyradmc.geometry.grid import VoxelGrid
from pyradmc.geometry.source import Source
from pyradmc.physics.ion import ion_grid_node, spectrum_node
from pyradmc.rng.host import HostRNG
from pyradmc.scoring.dose import ScoringGeometry
from pyradmc.scoring.grid import ScoringGrid
from pyradmc.scoring.ion_spectrum import EnergySpectrum, IonSpectrum, voxel_media
from pyradmc.scoring.ions import IonScorer, LETd, build_score_table, describe, tissue_rows
from pyradmc.transport.ion import (
    ION_RANGE_CUT,
    ION_STEP_ENERGY_FRACTION,
    neutron_majorant,
    transport_ion_history,
)

__all__ = ["IonReferenceEngine"]


@dataclass
class IonReferenceEngine:
    """The oracle the Warp ion engine is tested against. Slow: a few histories a second."""

    grid: VoxelGrid
    tables: IonTables
    scoring: ScoringGeometry | None = None
    step_fraction: float = ION_STEP_ENERGY_FRACTION
    range_cut: float = ION_RANGE_CUT
    neutrons: bool = True
    """Follow the neutrons of nuclear reactions."""
    scorers: Sequence[IonScorer] = (LETd(),)
    """What to score beside dose (:mod:`pyradmc.scoring.ions`)."""
    tissue: npt.ArrayLike | None = None
    """Tissue index per transport voxel, for scorers that ask for it."""
    spectrum: EnergySpectrum | None = None
    """Keep the energy spectrum of every voxel, for scorers applied after the run."""
    rng: HostRNG = field(default_factory=HostRNG)

    def __post_init__(self) -> None:
        """Refuse a grid with materials the tables do not cover."""
        self.tables.require_materials(self.grid.material)
        self._tissue, self._n_tissues = tissue_rows(self.tissue, self.grid.shape)
        if self.spectrum is not None:
            self.spectrum.grid(self.tables)

    def run(self, source: Source, n_histories: int, n_batches: int, seed: int) -> IonResult:
        """Transport ``n_histories`` ions of ``source`` in ``n_batches`` equal batches."""
        if n_histories % n_batches:
            raise ValueError("n_histories must be a multiple of n_batches")
        ion = getattr(source, "species", PROTON)
        first = self.tables.index(ion)
        scores = build_score_table(self.scorers, self.tables, ion, self._n_tissues)
        n_kinds, n_mat, tissue = len(self.tables.species) + 1, self.tables.n_materials, self._tissue
        followed = self.neutrons or ion == NEUTRON
        majorant = neutron_majorant(self.grid, self.tables) if followed else None
        if source.max_energy / ion.mass_ratio > self.tables.e_max * (1.0 + 1.0e-5):
            raise ValueError(f"source reaches {source.max_energy} MeV, above the ion tables")
        scoring = ScoringGrid.for_grid(self.grid) if self.scoring is None else self.scoring
        tally = IonBatchTally(np.asarray(scoring.voxel_mass), scores)
        energy = np.zeros((1 + len(scores.channels), scoring.n_voxels))
        axis, tab, filed = self.spectrum, self.tables, np.zeros((0, 0))
        if axis is not None:
            filed = np.zeros((scoring.n_voxels, axis.columns(tab)))
        books = {"emitted": 0.0, "deposited": 0.0, "unscored": 0.0, "escaped": 0.0, "neutral": 0.0}

        def deposit(
            x: float, y: float, z: float, e: float, sp: int, eps: float, end: bool,
            voxel: tuple[int, int, int],
        ) -> None:  # fmt: skip
            index = scoring.flat_index(x, y, z)
            if index < 0:
                books["unscored"] += e
                return
            books["deposited"] += e
            medium = int(self.grid.material[voxel])
            if tissue is not None:
                medium += n_mat * int(tissue[voxel])
            energy[0, index] += e
            energy[1:, index] += e * scores.at(medium * n_kinds + sp, eps, end)
            if axis is not None:
                i, w = ion_grid_node(max(eps, 1.0e-6), tab.log_eps_min, tab.inv_dlog, tab.n_nodes)
                j, f = spectrum_node(i + w, *axis.grid(tab), axis.nodes)
                entry = (2 * sp + end) * axis.nodes + j
                filed[index, entry] += e * (1.0 - f)
                filed[index, entry + 1] += e * f

        size = n_histories // n_batches
        for batch in range(n_batches):
            for history in range(batch * size, (batch + 1) * size):
                state = self.rng.init_state(seed, history)
                p = source.emit(state)
                escaped, neutral = transport_ion_history(
                    first, p.energy, (p.x, p.y, p.z), (p.ux, p.uy, p.uz), self.grid, self.tables,
                    state, deposit, self.step_fraction, self.range_cut, majorant,
                )  # fmt: skip
                books["emitted"] += p.energy
                books["escaped"] += escaped
                books["neutral"] += neutral
            tally.add_batch(energy, size)
            energy[:] = 0.0
        provenance = IonProvenance(
            __version__, "ref", "cpu", seed, ion.name,
            self.step_fraction, self.range_cut, followed, self.tables.provenance,
            self.tables.recoil.name, tuple(map(describe, self.scorers)), scores.digest,
            repr(axis) if axis is not None else "",
        )  # fmt: skip
        spectrum = None
        if axis is not None:
            mass = np.asarray(scoring.voxel_mass).reshape(-1, 1) * n_histories
            filed = np.divide(filed, mass, out=np.zeros_like(filed), where=mass > 0.0)
            media = voxel_media(self.grid, self.scoring is None, tissue)
            spectrum = IonSpectrum(
                axis=axis, matrix=csr_array(filed), shape=scoring.shape, tables=tab, source=ion,
                material=media.material, tissue=media.tissue, wants_tissue=media.wants_tissue,
            )  # fmt: skip
        return tally.finalize(books, n_histories, provenance, spectrum)
