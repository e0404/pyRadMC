r"""Analytic photon and electron data for the low-Z registry media, from 25 keV to 1 GeV.

One implementation of :class:`pyradmc.data.interface.CrossSectionSource`. Its job is to
stand up the transport loops with smooth, closed-form or anchored data that needs no
library file: correct to a few percent in the soft spectrum and to about one percent
above 150 keV. It answers for the registry's low-Z prefix (water, air, lung, adipose
tissue, cortical bone), every material that carries the NIST anchors below. It is *not*
final-accuracy data; the tabulated backend replaces it wherever accuracy matters, and is
the only source for tungsten, whose K edge lies above PCUT where no smooth law follows.

Photon channels, each calibrated against NIST XCOM's coherent-free decomposition
(Berger et al., doi:10.18434/T48G6X), one consistent decomposition for every material
(AGENTS.md section 8):

Compton (incoherent)
    Klein-Nishina total cross-section per electron on free electrons at rest, times the
    material electron density. Klein & Nishina, Z. Phys. 52, 853 (1929),
    doi:10.1007/BF01366453. Electron binding is neglected, a stated approximation: the
    incoherent channel is high by 9 to 13 percent at 30 keV, 1 to 2 percent at 100 keV,
    and below 0.1 percent above 1 MeV.

Photoelectric
    A power law per material, :math:`\\tau = \\tau_1 (E_1/E)^n`, through the XCOM
    photoelectric anchors at 50 and 150 keV (``MaterialData.photoelectric_anchors``);
    :math:`n` is 3.15 (cortical bone) to 3.30 (adipose), the usual ``Z^4 / E^3``
    behaviour of Attix, *Introduction to Radiological Physics*, ch. 7 (1986),
    doi:10.1002/9783527617135. Above 1 MeV the channel is below 1e-4 of the total.

Pair production (nuclear plus electron field)
    The complete-screening limit :math:`(7/9)/X_0` of the material, with Tsai's
    radiation length from its composition (:func:`radiation_length`; Tsai, Rev. Mod.
    Phys. 46, 815 (1974), doi:10.1103/RevModPhys.46.815), times the threshold shape
    :math:`(1 - 2 m c^2 / E)^3` (Motz, Olsen & Koch, Rev. Mod. Phys. 41, 581 (1969),
    doi:10.1103/RevModPhys.41.581), times a ratio interpolated monotonically (PCHIP in
    :math:`\\ln E`) through the XCOM pair anchors from 1.25 MeV to 1 GeV
    (``MaterialData.pair_anchors``) and held at its first anchor's value below it.
    Within 0.15 percent of XCOM between the anchors. Nuclear and electron-field (triplet)
    production are one channel.

Rayleigh (coherent)
    Excluded: **no Rayleigh by default** (AGENTS.md section 2.9). Every channel above is
    calibrated without it, so enabling a coherent channel would add to the totals rather
    than double-count.

Electron quantities are per material too, through :mod:`pyradmc.data.berger_seltzer`
(collision and radiative stopping, Moller), the composition (scattering power) and a
CSDA range table built per material to the domain top.

All energies in MeV, mass attenuation coefficients in cm^2/g, macroscopic quantities in
1/cm (see :mod:`pyradmc.data.interface`).
"""

from __future__ import annotations

import math

import numpy as np
from scipy.interpolate import PchipInterpolator

from pyradmc import ELECTRON_MASS_MEV
from pyradmc.data import berger_seltzer
from pyradmc.data.berger_seltzer import (
    CLASSICAL_ELECTRON_RADIUS_CM,
    moller_dcs_per_electron,
)
from pyradmc.data.goudsmit_saunderson import transport_moment_scattering_power
from pyradmc.data.interface import CrossSectionSource, PhotonProcess
from pyradmc.data.material_table import DEFAULT_MATERIAL_TABLE, MaterialTable
from pyradmc.data.materials import (
    AVOGADRO,
    STANDARD_ATOMIC_WEIGHT,
    WATER,
    MaterialData,
)
from pyradmc.data.screening import (
    FINE_STRUCTURE_CONSTANT,
    coulomb_correction,
    radiation_logarithms,
)

__all__ = ["AnalyticCrossSections", "moller_dcs_per_electron", "radiation_length"]

PAIR_THRESHOLD_MEV: float = 2.0 * ELECTRON_MASS_MEV
"""Pair-production threshold, 2 m_e c^2. The triplet threshold offset is in the anchors."""

ANALYTIC_ENERGY_MAX_MEV: float = 1000.0
"""Top of the analytic source's domain: its last pair (XCOM) and radiative (ESTAR) anchor."""


def _analytic_material_count(table: MaterialTable) -> int:
    """Count the leading rows of ``table`` that all carry the photon anchors."""
    count = 0
    for material in table:
        if not (material.photoelectric_anchors and material.pair_anchors):
            break
        count += 1
    return count


def radiation_length(material: MaterialData) -> float:
    r"""Radiation length :math:`X_0` of ``material`` in g/cm^2, from its composition.

    .. math::

        \frac{1}{X_0} = 4 \alpha r_e^2 N_A \sum_i \frac{w_i}{A_i}
            \left[ Z_i^2 \left(L_{rad} - f_c(Z_i)\right) + Z_i L'_{rad} \right]

    with Tsai's radiation logarithms and the Davies-Bethe-Maximon Coulomb correction
    (:mod:`pyradmc.data.screening`); Tsai, Rev. Mod. Phys. 46, 815 (1974), eq. 3.66,
    doi:10.1103/RevModPhys.46.815. Water gives 36.08 g/cm^2, the PDG value.
    """
    total = 0.0
    for z, weight in material.composition:
        l_rad, l_rad_prime = radiation_logarithms(z)
        total += (
            weight
            / STANDARD_ATOMIC_WEIGHT[z]
            * (z * z * (l_rad - coulomb_correction(z)) + z * l_rad_prime)
        )
    return 1.0 / (
        4.0 * FINE_STRUCTURE_CONSTANT * CLASSICAL_ELECTRON_RADIUS_CM**2 * AVOGADRO * total
    )


def _klein_nishina_total_cm2(energy_mev: float) -> float:
    r"""Total Klein-Nishina cross-section per free electron at rest, in cm^2.

    .. math::

        \sigma_{KN}(\alpha) = 2 \pi r_e^2 \left[
            \frac{1+\alpha}{\alpha^2}\left(
                \frac{2(1+\alpha)}{1+2\alpha} - \frac{\ln(1+2\alpha)}{\alpha}
            \right)
            + \frac{\ln(1+2\alpha)}{2\alpha}
            - \frac{1+3\alpha}{(1+2\alpha)^2}
        \right]

    with :math:`\alpha = E / m_e c^2`. Klein & Nishina (1929),
    doi:10.1007/BF01366453; the closed form is standard, e.g. Attix (1986) eq. 7.15.
    """
    alpha = energy_mev / ELECTRON_MASS_MEV
    one_plus_2a = 1.0 + 2.0 * alpha
    log_term = math.log(one_plus_2a)
    bracket = (
        (1.0 + alpha) / alpha**2 * (2.0 * (1.0 + alpha) / one_plus_2a - log_term / alpha)
        + log_term / (2.0 * alpha)
        - (1.0 + 3.0 * alpha) / one_plus_2a**2
    )
    return 2.0 * math.pi * CLASSICAL_ELECTRON_RADIUS_CM**2 * bracket


def _threshold_shape(energy: float) -> float:
    return (1.0 - PAIR_THRESHOLD_MEV / energy) ** 3


class _PhotonModel:
    """One material's photoelectric power law and pair interpolation; built once."""

    def __init__(self, material: MaterialData) -> None:
        (e1, t1), (e2, t2) = material.photoelectric_anchors
        self.photo_energy = e1
        self.photo_value = t1
        self.photo_exponent = math.log(t1 / t2) / math.log(e2 / e1)
        self.pair_limit = (7.0 / 9.0) / radiation_length(material)
        energies = np.array([e for e, _ in material.pair_anchors], dtype=np.float64)
        values = np.array([k for _, k in material.pair_anchors], dtype=np.float64)
        ratio = values / (self.pair_limit * np.array([_threshold_shape(e) for e in energies]))
        self.pair_first = float(energies[0])
        self.pair_ratio = PchipInterpolator(np.log(energies), ratio, extrapolate=False)
        self.pair_ratio_first = float(ratio[0])

    def photoelectric(self, energy: float) -> float:
        return float(self.photo_value * (self.photo_energy / energy) ** self.photo_exponent)

    def pair(self, energy: float) -> float:
        if energy <= PAIR_THRESHOLD_MEV:
            return 0.0
        if energy < self.pair_first:
            ratio = self.pair_ratio_first
        else:
            ratio = float(self.pair_ratio(math.log(energy)))
        return self.pair_limit * ratio * _threshold_shape(energy)


class AnalyticCrossSections(CrossSectionSource):
    """Analytic data for the low-Z registry media; see the module docstring.

    Parameters
    ----------
    geometry_densities
        The ``(material, maximum mass density in g/cm^3)`` pairs present in the
        geometry. The Woodcock majorant is taken over exactly these; transporting
        through a geometry containing a denser voxel than declared here silently
        biases the transport (see :meth:`majorant`).
    material_table
        The table the indices point into, the registry by default. The source answers
        for its rows up to the first without photon anchors.
    """

    def __init__(
        self,
        geometry_densities: tuple[tuple[int, float], ...] = ((WATER, 1.0),),
        material_table: MaterialTable = DEFAULT_MATERIAL_TABLE,
    ) -> None:
        self._material_table = material_table
        self._n_materials = _analytic_material_count(material_table)
        for material, density in geometry_densities:
            self._check_material(material)
            if density <= 0.0:
                raise ValueError(f"non-positive density {density} for material {material}")
        self._geometry_densities = geometry_densities
        self._photon: dict[int, _PhotonModel] = {}  # built per material on first use
        self._ranges: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    @property
    def material_table(self) -> MaterialTable:
        """The table this source was built over."""
        return self._material_table

    @property
    def n_materials(self) -> int:
        """The table's rows up to the first without photon anchors.

        In the registry: water, air, lung, adipose tissue, cortical bone. Tungsten has
        no anchors (its K edge lies above PCUT), so the analytic source stops before it
        and a query for it raises.
        """
        return self._n_materials

    @property
    def energy_max(self) -> float:
        """1 GeV: the last pair anchor (XCOM) and the last radiative anchor (ESTAR)."""
        return ANALYTIC_ENERGY_MAX_MEV

    @property
    def provenance(self) -> str:
        """Name the parameterization, so an archived dose is not mistaken for data.

        Closed forms and NIST anchors with stated few-percent accuracy in the soft
        spectrum, not a library; a result built on them should say so in the same
        place a tabulated result cites its library.
        """
        return (
            "analytic low-Z media (Klein-Nishina without binding, XCOM-anchored "
            "power-law photoelectric and screened pair, Berger-Seltzer ICRU-37 stopping, "
            "ESTAR radiative)"
        )

    # -- photons ------------------------------------------------------------

    def mu_over_rho(self, energy: float, material: int, process: int) -> float:
        """Mass attenuation coefficient for one channel, in cm^2/g."""
        if energy <= 0.0:
            raise ValueError(f"non-positive photon energy {energy} MeV")
        self._check_material(material)
        if process == PhotonProcess.COMPTON:
            per_gram = self._material_table[material].electrons_per_gram
            return per_gram * _klein_nishina_total_cm2(energy)
        if process == PhotonProcess.PHOTOELECTRIC:
            return self._photon_model(material).photoelectric(energy)
        if process == PhotonProcess.PAIR:
            return self._photon_model(material).pair(energy)
        if process == PhotonProcess.RAYLEIGH:
            # No Rayleigh by default; see the module docstring.
            return 0.0
        raise ValueError(f"unknown photon process {process}")

    def mu_over_rho_total(self, energy: float, material: int) -> float:
        """Total mass attenuation coefficient: the sum over enabled channels."""
        return (
            self.mu_over_rho(energy, material, PhotonProcess.COMPTON)
            + self.mu_over_rho(energy, material, PhotonProcess.PHOTOELECTRIC)
            + self.mu_over_rho(energy, material, PhotonProcess.PAIR)
        )

    def majorant(self, energy: float) -> float:
        """Woodcock majorant over the declared geometry contents, in 1/cm.

        The maximum of ``rho * mu/rho_total`` over the ``(material, max density)``
        pairs declared at construction. Woodcock et al. (1965), ANL-7050.
        """
        return max(
            density * self.mu_over_rho_total(energy, material)
            for material, density in self._geometry_densities
        )

    # -- electrons ----------------------------------------------------------

    def restricted_stopping_power(self, energy: float, material: int, delta_cut: float) -> float:
        """Restricted collision stopping power, Berger-Seltzer form, in MeV cm^2/g.

        Delegates to :func:`pyradmc.data.berger_seltzer.restricted_collision_stopping`
        (governing equation, citations and stated approximations there) with the
        material's registry entry: its I-value and Sternheimer coefficients.
        """
        self._check_electron_args(energy, material)
        return berger_seltzer.restricted_collision_stopping(
            energy, self._material_table[material], delta_cut
        )

    def radiative_stopping_power(self, energy: float, material: int) -> float:
        """Radiative stopping power, in MeV cm^2/g: a calibration to ESTAR.

        Like the pair channel, a calibration, not a theory: the exact log-quadratic
        through the material's ESTAR anchors at 1, 10 and 20 MeV, and above 20 MeV the
        interpolated ESTAR ratio of
        :func:`pyradmc.data.berger_seltzer.radiative_stopping_power` to 1 GeV (Berger &
        Seltzer's data behind ESTAR; ICRU Report 37 (1984)).
        """
        self._check_electron_args(energy, material)
        return berger_seltzer.radiative_stopping_power(energy, self._material_table[material])

    def moller_cross_section(self, energy: float, material: int, delta_cut: float) -> float:
        """Restricted Moller cross-section per unit mass, in cm^2/g.

        Delegates to :func:`pyradmc.data.berger_seltzer.restricted_moller_cross_section`
        (closed form and citation there). Zero at or below ``2 delta_cut``.
        """
        self._check_electron_args(energy, material)
        return berger_seltzer.restricted_moller_cross_section(
            energy, self._material_table[material], delta_cut
        )

    def csda_range(self, energy: float, material: int) -> float:
        """CSDA range in g/cm^2: the range integral of the material's total stopping power.

        Built per material on first use, to the domain top
        (:func:`pyradmc.data.berger_seltzer.csda_range_table`, whose 1 keV - 30 MeV
        nodes are the historical ones), and interpolated in log energy. Errs on the
        *under*-estimating side for range rejection (the table's grid starts above
        zero, truncating the sub-keV tail) by well under 1e-4 g/cm^2.
        """
        self._check_electron_args(energy, material)
        table = self._ranges.get(material)
        if table is None:
            table = berger_seltzer.csda_range_table(
                self._material_table[material], e_top=ANALYTIC_ENERGY_MAX_MEV
            )
            self._ranges[material] = table
        log_energies, ranges = table
        return float(np.interp(math.log(energy), log_energies, ranges))

    def scattering_power(self, energy: float, material: int, delta_cut: float) -> float:
        r"""Mass angular scattering power, in rad^2 cm^2/g.

        The Class-II first transport moment of the Moliere-screened Rutherford law,
        ``T = 2 (N_A/A) [Z^2 sigma_tr + Z(sigma_tr - sigma_tr,M^hard)]``,
        from the material's composition
        (:func:`pyradmc.data.goudsmit_saunderson.transport_moment_scattering_power`).
        That is the strength Goudsmit-Saunderson theory pins for the shape the GS
        tables are built from; the Rossi-Greisen/Highland ``(14.1/pv)^2 / X_0`` core
        width used until 2026-09 lacked its energy-growing logarithm and
        under-scattered multi-MeV electrons. Atomic-electron scattering below
        ``delta_cut`` remains condensed; the hard Moller transport moment above
        the cut is removed because the transport loop applies it explicitly.
        """
        self._check_electron_args(energy, material)
        if delta_cut <= 0.0:
            raise ValueError(f"non-positive delta_cut {delta_cut} MeV")
        return transport_moment_scattering_power(
            self._material_table[material].composition, energy, delta_cut
        )

    def _photon_model(self, material: int) -> _PhotonModel:
        model = self._photon.get(material)
        if model is None:
            model = _PhotonModel(self._material_table[material])
            self._photon[material] = model
        return model

    def _check_material(self, material: int) -> None:
        if not 0 <= material < self.n_materials:
            names = ", ".join(m.name for m in self._material_table.rows[: self.n_materials])
            raise ValueError(
                f"material index {material} beyond the analytic source ({names}); "
                "use a tabulated source for it"
            )

    def _check_electron_args(self, energy: float, material: int) -> None:
        """Shared validation for the electron accessors."""
        if energy <= 0.0:
            raise ValueError(f"non-positive electron kinetic energy {energy} MeV")
        self._check_material(material)
