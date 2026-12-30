"""Nucleon cross-sections from an installed Geant4's data directory (opt-in).

``G4PARTICLEXS`` holds evaluated cross-sections per natural element as text, one file per
projectile, channel and charge number: ``proton/inel8``, ``neutron/el8``. Nothing of it is
shipped (AGENTS.md 2.6): the folder is named by an argument or by ``G4PARTICLEXSDATA``, the
variable Geant4 itself reads.

It answers for proton reactions and for neutron elastic scattering and reactions. The set
has no proton elastic cross-section; that, stopping power, scattering and the emission
spectra stay :class:`~pyradmc.data.ions.source.AnalyticIonData`'s.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from pyradmc.data.ions.source import AnalyticIonData, NuclearCrossSections
from pyradmc.data.ions.species import NEUTRON, PROTON, IonSpecies
from pyradmc.data.materials import AVOGADRO, MATERIALS, STANDARD_ATOMIC_WEIGHT

__all__ = ["G4PARTICLEXS_ENV", "Geant4IonData", "read_particle_xs"]

G4PARTICLEXS_ENV = "G4PARTICLEXSDATA"
"""Geant4's own environment variable for the data set's folder."""

_CM2_PER_MM2 = 1.0e-2

Curve = tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]


def read_particle_xs(path: Path) -> Curve:
    """Read one file: energies in MeV and cross-sections in cm^2 per atom.

    The text form of Geant4's ``G4PhysicsVector``: lowest and highest energy and the number
    of points, that number again, then one ``energy cross-section`` pair (MeV, mm^2) a line.
    """
    words = path.read_text().split()
    try:
        n = int(words[3])
        pairs = np.array(words[4 : 4 + 2 * n], dtype=np.float64).reshape(n, 2)
    except (IndexError, ValueError) as error:
        raise ValueError(f"{path} is not a G4PARTICLEXS file") from error
    if n < 2 or np.any(np.diff(pairs[:, 0]) < 0.0):
        raise ValueError(f"{path} does not hold increasing energies")
    return pairs[:, 0], pairs[:, 1] * _CM2_PER_MM2


class Geant4IonData(AnalyticIonData):
    """The analytic source with nucleon cross-sections from ``G4PARTICLEXS``.

    Parameters
    ----------
    directory
        The data set's folder, such as ``.../G4PARTICLEXS4.0``; default the one
        ``G4PARTICLEXSDATA`` names.
    **options
        Those of :class:`~pyradmc.data.ions.source.AnalyticIonData`.

    Interpolation is linear in energy, as in Geant4; below a file's first energy the
    cross-section is held. Stated approximation: elements have their natural composition,
    without the isotope files.
    """

    def __init__(self, directory: str | os.PathLike[str] | None = None, **options: Any) -> None:
        super().__init__(**options)
        named = directory if directory is not None else os.environ.get(G4PARTICLEXS_ENV)
        if not named:
            raise ValueError(f"name the G4PARTICLEXS folder, or set {G4PARTICLEXS_ENV}")
        self._directory = Path(named)
        if not (self._directory / "proton").is_dir():
            raise FileNotFoundError(f"no G4PARTICLEXS data in {self._directory}")
        self._curves: dict[str, Curve] = {}

    @property
    def provenance(self) -> str:
        """The analytic source's, and the data set."""
        return f"{super().provenance}; nucleon cross-sections: {self._directory.name}"

    def _per_atom(self, name: str, energy: float) -> float:
        """Cross-section in cm^2 from file ``name``, read on first use."""
        if name not in self._curves:
            self._curves[name] = read_particle_xs(self._directory / name)
        return float(np.interp(energy, *self._curves[name]))

    def nuclear_cross_sections(
        self, eps: float, material: int, ion: IonSpecies
    ) -> NuclearCrossSections:
        """Sum the elements by mass fraction; the analytic source where the set is silent."""
        analytic = super().nuclear_cross_sections(eps, material, ion)
        if ion not in (PROTON, NEUTRON) or not self._nuclear:
            return analytic
        energy = eps * ion.mass_ratio
        hydrogen = elastic = inelastic = 0.0
        for z, w in MATERIALS[material].composition:
            atoms = AVOGADRO * w / STANDARD_ATOMIC_WEIGHT[z]
            if ion == NEUTRON:
                scattered = atoms * self._per_atom(f"neutron/el{z}", energy)
                hydrogen += scattered if z == 1 else 0.0
                elastic += scattered if z > 1 else 0.0
            if z > 1:
                inelastic += atoms * self._per_atom(f"{ion.name}/inel{z}", energy)
        if ion == PROTON:
            return analytic._replace(inelastic=inelastic)
        return NuclearCrossSections(hydrogen, elastic, inelastic)
