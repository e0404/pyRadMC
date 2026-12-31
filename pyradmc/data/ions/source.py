r"""Ion interaction data: the access interface, and its analytic implementation.

:class:`IonDataSource` is to the ion transport what
:class:`~pyradmc.data.interface.CrossSectionSource` is to the photon-electron one: the
only place a kernel's numbers may come from (AGENTS.md 2.6). It is host-side; kernels
read the flattened :class:`~pyradmc.data.ions.tables.IonTables` built from it. Another
source (evaluated tables, a fitted machine-specific set) implements the same queries.

Energies are equivalent proton energies ``eps`` (:class:`~pyradmc.data.ions.species.IonSpecies`).
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import NamedTuple

from pyradmc import ELECTRON_MASS_MEV
from pyradmc.data.berger_seltzer import CLASSICAL_ELECTRON_RADIUS_CM
from pyradmc.data.ions import nuclear, stopping
from pyradmc.data.ions.species import NEUTRON, PROTON, IonSpecies
from pyradmc.data.materials import AVOGADRO, MATERIALS, STANDARD_ATOMIC_WEIGHT, WATER

__all__ = [
    "WATER_MEAN_EXCITATION_EV",
    "AnalyticIonData",
    "CoulombSplit",
    "IonDataSource",
    "NuclearCrossSections",
]

WATER_MEAN_EXCITATION_EV: float = 78.0
"""Mean excitation energy of water for ions, eV: ICRU Report 90 (2016). Accuracy-defining.

The registry's 75 eV (ICRU 37) stays the photon and electron arm's. The range of a proton in
water is 0.5 % longer than with 75 eV, 0.8 mm at 150 MeV (docs/decisions.md; maintainer
decision 2026-12-31).
"""

_HBARC_MEV_CM = 197.326_980e-13
_BOHR_RADIUS_CM = 0.529_177_21e-8
_FINE_STRUCTURE = 1.0 / 137.035_999


class CoulombSplit(NamedTuple):
    r"""Elastic Coulomb scattering split at an angle, per g/cm^2.

    ``lower`` and ``upper`` are :math:`\theta_c^2 + \chi_a^2` and :math:`\theta_m^2 +
    \chi_a^2`: discrete events have :math:`dN/d\theta^2 \propto 1/(\theta^2 +
    \chi_a^2)^2` between them.
    """

    soft_power: float
    hard_cross_section: float
    lower: float
    upper: float
    chi_a2: float


class NuclearCrossSections(NamedTuple):
    """Macroscopic nuclear cross-sections by channel, cm^2/g."""

    hydrogen_elastic: float
    nucleus_elastic: float
    inelastic: float


class IonDataSource(ABC):
    """Abstract source of ion interaction data; see the module docstring."""

    inelastic_model: nuclear.InelasticModel
    """What a nuclear reaction emits."""

    @property
    def n_materials(self) -> int:
        """How many registry materials the source answers for, from index 0."""
        return len(MATERIALS)

    @property
    def energy_max(self) -> float:
        """Highest equivalent proton energy, MeV, the data holds for."""
        return math.inf

    @property
    def provenance(self) -> str:
        """Citation carried into every result."""
        return type(self).__name__

    @abstractmethod
    def stopping_power(self, eps: float, material: int, ion: IonSpecies) -> float:
        """Unrestricted electronic mass stopping power, MeV cm^2/g."""

    @abstractmethod
    def straggling_moments(self, eps: float, material: int, ion: IonSpecies) -> tuple[float, float]:
        """Second and third cumulants of the energy loss per g/cm^2."""

    @abstractmethod
    def coulomb_scattering(
        self, eps: float, material: int, ion: IonSpecies, csda_range: float
    ) -> CoulombSplit:
        """Coulomb scattering, split into a condensed and a discrete part.

        ``csda_range`` (g/cm^2) lets the split angle follow what is left of the track.
        """

    @abstractmethod
    def nuclear_cross_sections(
        self, eps: float, material: int, ion: IonSpecies
    ) -> NuclearCrossSections:
        """Macroscopic nuclear cross-sections of an ion or of :data:`NEUTRON`."""


class AnalyticIonData(IonDataSource):
    r"""Closed forms: Bethe, Vavilov cumulants, screened Rutherford, Tripathi.

    **Coulomb scattering is a Class-II scheme**, like the engine's knock-on electrons.
    Single scattering is screened Rutherford with Moliere's angle :math:`\chi_a`, cut at
    the nuclear form factor. Deflections above a split angle :math:`\theta_c` are
    discrete events; the rest accumulates as a Gaussian with its exact second moment.
    :math:`\theta_c` is chosen so that a discrete event happens once every
    ``hard_scatter_spacing`` g/cm^2, or every fifth of the remaining range if shorter.
    The Moliere distribution, tail included, then follows from the transport, with no
    fitted width and no dependence on the step. Atomic electrons add :math:`Z` to
    :math:`Z^2` only up to the angle :math:`m_e / M` they can cause.

    Parameters
    ----------
    mean_excitation_ev
        Mean excitation energies (eV) by material index. By default water has
        :data:`WATER_MEAN_EXCITATION_EV` and other media the registry's ICRU 37 values.
        The density effect and the fitted shell term keep their coefficients.
    inelastic_model
        What a reaction emits; default :class:`~pyradmc.data.ions.nuclear.ExponentialCascade`.
    hard_scatter_spacing
        Mean path between discrete Coulomb events, g/cm^2. A numerical split, not
        physics: the total moment does not depend on it (test-pinned).
    nuclear_interactions
        ``False`` drops every nuclear channel; an instrument for tests.

    Stated approximations: nuclear interactions are for protons and neutrons only
    (deuterons, alphas and heavier ions lose energy and scatter, but do not react); Coulomb-nuclear
    interference is neglected.
    """

    def __init__(
        self,
        mean_excitation_ev: Mapping[int, float] | None = None,
        inelastic_model: nuclear.InelasticModel | None = None,
        hard_scatter_spacing: float = 2.0,
        nuclear_interactions: bool = True,
    ) -> None:
        self._i_mev = [m.mean_excitation_mev for m in MATERIALS]
        chosen = {WATER: WATER_MEAN_EXCITATION_EV, **(mean_excitation_ev or {})}
        for index, value in chosen.items():
            self._i_mev[index] = 1.0e-6 * value
        self.inelastic_model = inelastic_model or nuclear.ExponentialCascade()
        if hard_scatter_spacing <= 0.0:
            raise ValueError(f"hard_scatter_spacing must be positive, got {hard_scatter_spacing}")
        self._spacing = hard_scatter_spacing
        self._nuclear = nuclear_interactions

    @property
    def energy_max(self) -> float:
        """300 MeV: below the pion threshold, where the nuclear channels are complete."""
        return 300.0

    @property
    def provenance(self) -> str:
        """The formulae, the water I-value and the emission model."""
        reactions = self.inelastic_model.provenance if self._nuclear else "off"
        return (
            f"analytic ions: Bethe (water I={1e6 * self._i_mev[WATER]:g} eV), Vavilov cumulants, "
            f"screened Rutherford; reactions: {reactions}"
        )

    def stopping_power(self, eps: float, material: int, ion: IonSpecies) -> float:
        """Bethe carried onto PSTAR (:mod:`pyradmc.data.ions.stopping`)."""
        return stopping.stopping_power(eps, material, self._i_mev[material], ion)

    def collision_spectrum(
        self, eps: float, material: int, ion: IonSpecies
    ) -> tuple[float, float, float]:
        """``(xi, W_max, beta^2)`` of the free-electron spectrum, per g/cm^2."""
        return stopping.collision_spectrum(eps, MATERIALS[material], ion)

    def straggling_moments(self, eps: float, material: int, ion: IonSpecies) -> tuple[float, float]:
        """Cumulants of Vavilov's spectrum."""
        return stopping.straggling_moments(eps, MATERIALS[material], ion)

    def coulomb_scattering(
        self, eps: float, material: int, ion: IonSpecies, csda_range: float
    ) -> CoulombSplit:
        """Screened Rutherford split at ``theta_c``; see the class docstring."""
        beta2, gamma = stopping.velocity(eps)
        momentum = ion.mass_mev * gamma * math.sqrt(beta2)
        charge = stopping.effective_charge(eps, ion)
        # chi_c^2 / (Z^2 n x) = 4 pi (z e^2 / (p v))^2, per target nucleus.
        unit = 4.0 * math.pi * AVOGADRO * CLASSICAL_ELECTRON_RADIUS_CM**2
        unit *= (charge * ELECTRON_MASS_MEV / (momentum * math.sqrt(beta2))) ** 2
        nuclei = electrons = log_a = log_m = 0.0
        for z, w in MATERIALS[material].composition:
            per_gram = w / STANDARD_ATOMIC_WEIGHT[z]
            chi_0 = _HBARC_MEV_CM * z ** (1.0 / 3.0) / (momentum * 0.885 * _BOHR_RADIUS_CM)
            alpha2 = (charge * z * _FINE_STRUCTURE) ** 2 / beta2
            radius = 0.84 + 0.55 if z == 1 else 0.84 * STANDARD_ATOMIC_WEIGHT[z] ** (1 / 3) + 0.55
            # A Gaussian form factor exp(-q^2 r^2/3) cuts the log moment at q^2 = 1.684/r^2.
            theta_n2 = 1.684 * (197.327 / (momentum * radius)) ** 2
            nuclei += per_gram * z * z
            electrons += per_gram * z
            log_a += per_gram * z * z * math.log(chi_0**2 * (1.13 + 3.76 * alpha2))
            log_m += per_gram * z * z * math.log(min(theta_n2, 1.0))
        chi_a2 = math.exp(log_a / nuclei)
        chi_c2 = unit * nuclei
        upper = math.exp(log_m / nuclei) + chi_a2
        hard = 1.0 / min(self._spacing, 0.2 * csda_range)
        lower = 1.0 / (hard / chi_c2 + 1.0 / upper)
        theta_e2 = (ELECTRON_MASS_MEV / ion.mass_mev) ** 2 + chi_a2
        soft = chi_c2 * (math.log(lower / chi_a2) + chi_a2 / lower - 1.0)
        soft += unit * electrons * (math.log(theta_e2 / chi_a2) + chi_a2 / theta_e2 - 1.0)
        return CoulombSplit(soft, hard, lower, upper, chi_a2)

    def nuclear_cross_sections(
        self, eps: float, material: int, ion: IonSpecies
    ) -> NuclearCrossSections:
        """Sum the elements' cross-sections by mass fraction; zero but for nucleons."""
        if ion not in (PROTON, NEUTRON) or not self._nuclear:
            return NuclearCrossSections(0.0, 0.0, 0.0)
        hydrogen = elastic = inelastic = 0.0
        for z, w in MATERIALS[material].composition:
            per_mb = 1.0e-27 * AVOGADRO * w / STANDARD_ATOMIC_WEIGHT[z]
            if ion == NEUTRON:
                a = round(STANDARD_ATOMIC_WEIGHT[z])
                scattered, reacted = nuclear.neutron_cross_sections_mb(z, a, eps * ion.mass_ratio)
                hydrogen += per_mb * scattered if z == 1 else 0.0
                elastic += per_mb * scattered if z > 1 else 0.0
                inelastic += per_mb * reacted
                continue
            if z == 1:
                hydrogen += per_mb * nuclear.pp_elastic_cross_section_mb(eps)
                continue
            a = round(STANDARD_ATOMIC_WEIGHT[z])
            elastic += per_mb * nuclear.elastic_cross_section_mb(z, a, eps)
            inelastic += per_mb * nuclear.inelastic_cross_section_mb(ion, z, a, eps)
        return NuclearCrossSections(hydrogen, elastic, inelastic)
