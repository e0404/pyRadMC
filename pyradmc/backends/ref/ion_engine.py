"""Reference ion engine: the step loop of :mod:`pyradmc.transport.ion`, in NumPy."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from pyradmc import __version__
from pyradmc.backends.ion_results import ION_CHANNELS, IonBatchTally, IonProvenance, IonResult
from pyradmc.data.ions.species import NEUTRON, PROTON
from pyradmc.data.ions.tables import IonTables
from pyradmc.geometry.grid import VoxelGrid
from pyradmc.geometry.source import Source
from pyradmc.rng.host import HostRNG
from pyradmc.scoring.dose import ScoringGeometry
from pyradmc.scoring.grid import ScoringGrid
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
    rng: HostRNG = field(default_factory=HostRNG)

    def __post_init__(self) -> None:
        """Refuse a grid with materials the tables do not cover."""
        self.tables.require_materials(self.grid.material)

    def run(self, source: Source, n_histories: int, n_batches: int, seed: int) -> IonResult:
        """Transport ``n_histories`` ions of ``source`` in ``n_batches`` equal batches."""
        if n_histories % n_batches:
            raise ValueError("n_histories must be a multiple of n_batches")
        ion = getattr(source, "species", PROTON)
        first = self.tables.index(ion)
        # A neutron deposits nothing itself: its LETd is that of the protons it sets free.
        own = self.tables.proton if ion == NEUTRON else first
        followed = self.neutrons or ion == NEUTRON
        majorant = neutron_majorant(self.grid, self.tables) if followed else None
        if source.max_energy / ion.mass_ratio > self.tables.e_max * (1.0 + 1.0e-5):
            raise ValueError(f"source reaches {source.max_energy} MeV, above the ion tables")
        scoring = ScoringGrid.for_grid(self.grid) if self.scoring is None else self.scoring
        tally = IonBatchTally(np.asarray(scoring.voxel_mass))
        energy = np.zeros((len(ION_CHANNELS), scoring.n_voxels))
        books = {"emitted": 0.0, "deposited": 0.0, "unscored": 0.0, "escaped": 0.0, "neutral": 0.0}

        def deposit(
            x: float, y: float, z: float, e: float, let: float, a: float, b: float, sp: int
        ) -> None:
            index = scoring.flat_index(x, y, z)
            if index < 0:
                books["unscored"] += e
                return
            books["deposited"] += e
            is_own = 1.0 if sp == own else 0.0
            energy[:, index] += (e, e * let * is_own, e * is_own, e * a, e * b)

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
            self.tables.biology,
        )  # fmt: skip
        return tally.finalize(books, n_histories, provenance)
