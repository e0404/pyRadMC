"""Ion species: what a table row, a queue entry and a source agree a particle is."""

from __future__ import annotations

from dataclasses import dataclass

__all__ = [
    "ALPHA",
    "CARBON12",
    "DEUTERON",
    "NEUTRON",
    "PROTON",
    "PROTON_MASS_MEV",
    "IonSpecies",
]

PROTON_MASS_MEV: float = 938.272_088
"""Proton rest energy in MeV (CODATA 2018)."""


@dataclass(frozen=True)
class IonSpecies:
    """One transported particle: charge number, mass number and nuclear rest energy.

    Every velocity-dependent quantity of the ion tables is keyed on the **equivalent
    proton energy** ``eps = T / mass_ratio``: the kinetic energy of a proton at the
    ion's velocity. One energy grid then serves every species. It is within 0.8 % of
    the kinetic energy per nucleon, but it is not that number.
    """

    name: str
    z: int
    a: int
    mass_mev: float

    @property
    def mass_ratio(self) -> float:
        """Rest energy in units of the proton's."""
        return self.mass_mev / PROTON_MASS_MEV


NEUTRON = IonSpecies("neutron", 0, 1, 939.565_420)
"""Not an ion: it has cross-sections and emission spectra, but no stopping power."""
PROTON = IonSpecies("proton", 1, 1, PROTON_MASS_MEV)
DEUTERON = IonSpecies("deuteron", 1, 2, 1875.612_943)
ALPHA = IonSpecies("alpha", 2, 4, 3727.379_407)
CARBON12 = IonSpecies("carbon12", 6, 12, 11174.862)
