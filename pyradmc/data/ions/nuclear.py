r"""Nuclear interactions of ions: cross-sections and the inelastic emission model.

Cross-sections are closed forms, except for slow neutrons:

- **Reaction**: for nucleons a fit in energy and mass number. For heavier ions Tripathi,
  Cucinotta & Wilson, Nucl. Instrum. Meth. B 117 (1996) 347,
  doi:10.1016/0168-583X(96)00331-X, for any projectile and target.
- **Nucleon-nucleus elastic**: a fit in energy and mass number.
- **Proton-proton elastic**: a fit in energy, isotropic in the centre of mass.
- **Neutrons on nuclei below 20 MeV**: ENDF/B-VIII.0 averaged onto 12 energies.
- **Neutron-proton elastic**: effective-range theory and Charagi & Gupta's formula, unfitted.

What an inelastic event emits is an :class:`InelasticModel`: per product and incident
energy, a multiplicity histogram in ``x = T_out / T_in`` with a mean direction cosine.
Nothing downstream knows where the histogram came from: :class:`ExponentialCascade` is
an analytic form, :class:`HistogramModel` holds tables (a cascade code's, an evaluated
file's), and ion fragmentation is more products in the same shape.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping, Sequence

import numpy as np
import numpy.typing as npt

from pyradmc.data.ions.species import (
    ALPHA,
    DEUTERON,
    NEUTRON,
    PROTON,
    PROTON_MASS_MEV,
    IonSpecies,
)

__all__ = [
    "ExponentialCascade",
    "HistogramModel",
    "InelasticModel",
    "elastic_cross_section_mb",
    "elastic_shape",
    "inelastic_cross_section_mb",
    "neutron_cross_sections_mb",
    "np_elastic_cross_section_mb",
    "nuclear_mass_mev",
    "nucleon_elastic_mb",
    "nucleon_reaction_mb",
    "pp_elastic_cross_section_mb",
]

_AMU_MEV = 931.494_102
_NUCLEON_MASS_MEV = 938.918
_HBAR_C_MEV_FM = 197.327
Histogram = npt.NDArray[np.float64]

# Fitted by tools/proton/fit_cross_sections.py, 2026-12-29, to the nucleon-nucleus cross-sections
# of Geant4 11.4.2 for C, N, O, P and Ca from 10 (neutrons 20) to 250 MeV, Barashenkov's
# evaluation. The formulas are at nucleon_reaction_mb, nucleon_elastic_mb and
# pp_elastic_cross_section_mb.
_REACTION = (45.4, 0.138, 2.7, 70.1, -0.148, 34.9, 2.65, 12.4, 4.58)
_ELASTIC = (14.3, 0.346, 228.0, -0.0762, 66.8, 0.253, 1.38, 0.249, 0.638, 3.65, 1.3, 1.48)
_PP_ELASTIC = (23.0, 3080.0, 60.2, 1.37)

# Slow neutrons, where resonances rule out a formula: elastic and reaction cross-section in mb by
# target charge, ENDF/B-VIII.0 averaged over ln T between the midpoints of this grid and
# rounded (tools/proton/average_neutrons.py, 2026-12-29).
_SLOW_NEUTRON_MEV = (0.5, 0.7, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 7.0, 10.0, 14.0, 20.0)
_SLOW_NEUTRON = {
    6: (
        (3430, 3050, 2590, 2110, 1790, 1990, 2220, 1190, 1030, 740, 913, 936),
        (0, 0, 0, 0, 0, 0, 0, 73, 308, 493, 486, 503),
    ),
    7: (
        (2550, 1950, 1750, 1980, 1590, 1280, 1440, 1070, 982, 853, 972, 980),
        (32, 75, 17, 86, 115, 242, 440, 303, 399, 487, 596, 546),
    ),
    8: (
        (6750, 2800, 4220, 2700, 1410, 1650, 2430, 1300, 836, 779, 935, 1040),
        (0, 0, 0, 0, 0, 0, 49, 66, 300, 572, 671, 616),
    ),
    15: (
        (3600, 2630, 3340, 3040, 2420, 2180, 1930, 1700, 1340, 1030, 961, 1020),
        (0, 0, 0, 50, 438, 800, 827, 832, 890, 965, 910, 825),
    ),
    20: (
        (3150, 3150, 3150, 3150, 3150, 3280, 2970, 2210, 1680, 1300, 942, 899),
        (0, 0, 0, 2, 41, 253, 729, 1130, 1310, 1300, 1240, 1160),
    ),
}
_SLOW_NEUTRON_MASS = {6: 12, 7: 14, 8: 16, 15: 31, 20: 40}
_FAST_NEUTRON_MEV = 30.0
"""From here up neutrons take the formulas; between the last grid point and here, a blend."""

_RMS_RADIUS_FM = {
    (1, 1): 0.84, (1, 2): 2.128, (2, 4): 1.676, (6, 12): 2.471, (7, 14): 2.57,
    (8, 16): 2.730, (15, 31): 3.190, (20, 40): 3.478,
}  # fmt: skip


def _hard_sphere_radius(z: int, a: int) -> float:
    """1.29 times the rms charge radius, fm; Tripathi's prescription."""
    rms = _RMS_RADIUS_FM.get((z, a))
    return 1.29 * (rms if rms is not None else 0.84 * float(a) ** (1.0 / 3.0) + 0.55)


def _sphere_density(z: int, a: int) -> float:
    return a / (4.0 / 3.0 * math.pi * _hard_sphere_radius(z, a) ** 3)


def _tripathi(ion: IonSpecies, z: int, a: int, energy_per_u: float) -> float:
    """Tripathi's universal reaction cross-section, mb, without its light-system fits."""
    m_t = a * _AMU_MEV
    kinetic = energy_per_u * ion.a
    s = ion.mass_mev**2 + m_t**2 + 2.0 * (kinetic + ion.mass_mev) * m_t
    e_cm = math.sqrt(s) - ion.mass_mev - m_t
    p3, t3 = float(ion.a) ** (1.0 / 3.0), float(a) ** (1.0 / 3.0)
    cbrt_e = float(e_cm ** (1.0 / 3.0))
    radius = (
        _hard_sphere_radius(ion.z, ion.a) + _hard_sphere_radius(z, a) + 1.2 * (p3 + t3) / cbrt_e
    )
    barrier = 1.44 * ion.z * z / radius
    if e_cm <= barrier:
        return 0.0
    t1 = 40.0
    if ion.a == 1:
        d = 1.85 + 0.16 / (1.0 + math.exp((500.0 - energy_per_u) / 200.0))
        t1 = 23.0
    elif (ion.z, ion.a) == (2, 4):
        d = 2.77 - 8.0e-3 * a + 1.8e-5 * a * a
        d -= 0.8 / (1.0 + math.exp((250.0 - energy_per_u) / 75.0))
    else:
        overlap = _sphere_density(ion.z, ion.a) + _sphere_density(z, a)
        d = 1.75 * overlap / (2.0 * _sphere_density(6, 12))
    c_e = d * (1.0 - math.exp(-energy_per_u / t1)) - 0.292 * math.exp(
        -energy_per_u / 792.0
    ) * math.cos(0.229 * float(energy_per_u**0.453))
    asym = p3 * t3 / (p3 + t3)
    skin = 0.91 * (a - 2 * z) * ion.z / (a * ion.a)
    delta = 1.85 * asym + 0.16 * asym / cbrt_e - c_e + skin
    return float(10.0 * math.pi * 1.1**2 * (p3 + t3 + delta) ** 2 * (1.0 - barrier / e_cm))


def nucleon_reaction_mb(
    energy: float, a: float, *, neutron: bool, constants: Sequence[float] = _REACTION
) -> float:
    r"""Reaction cross-section of a nucleon on a nucleus heavier than hydrogen, mb.

    .. math::

        \sigma = A^{2/3} \left[ c_0 \left(1 - c_1 (12/A)^{c_2}\right)
            + \frac{c_3 (A/16)^{c_4}}{1 + (T / c_5)^{c_6}} \right] g(T)

    a plateau and the rise below 100 MeV, one curve for both nucleons, with the Coulomb
    barrier ``g = 1 / (1 + exp((c_7 - T) / c_8))`` for protons only.

    Stated approximation: a fit in ``T`` and ``A`` (see the constants). From 30 to 250 MeV
    it is within 2.9 % rms of the evaluation for protons and 4.2 % for neutrons, element by
    element, and within 12 % down to 15 MeV. At 10 MeV it is 32 % above for C and 23 % below for
    P, where ENDF/B-VIII.0 and that evaluation are themselves up to a factor of two apart.
    """
    c = constants
    plateau = c[0] * (1.0 - c[1] * (12.0 / a) ** c[2])
    rise = c[3] * (a / 16.0) ** c[4] / (1.0 + (energy / c[5]) ** c[6])
    gate = 1.0 if neutron else 1.0 / (1.0 + math.exp((c[7] - energy) / c[8]))
    return float(a ** (2.0 / 3.0) * (plateau + rise) * gate)


def nucleon_elastic_mb(energy: float, a: float, constants: Sequence[float] = _ELASTIC) -> float:
    r"""Nuclear elastic cross-section of a nucleon on a nucleus heavier than hydrogen, mb.

    With ``m = A / 16``,

    .. math::

        \sigma = A^{2/3} \left( c_0 m^{c_1} + c_2 m^{c_3}
            e^{-(T / c_4 m^{c_5})^{c_6 m^{c_7}}} \right) \left(1 - c_8
            e^{-(\ln (T / c_9 m^{c_{10}}) / c_{11})^2}\right)

    the diffraction plateau and its fall, and the dip where the wave through the nucleus and
    the one around it cancel. One curve for both nucleons.

    Stated approximation: a fit in ``T`` and ``A`` (see the constants). From 30 to 250 MeV it is
    within 5.2 % rms of the evaluation for protons and 4.1 % for neutrons (N 7 %).
    """
    c, m = constants, a / 16.0
    fall = math.exp(-((energy / (c[4] * m ** c[5])) ** (c[6] * m ** c[7])))
    dip = c[8] * math.exp(-((math.log(energy / (c[9] * m ** c[10])) / c[11]) ** 2))
    high = (c[0] * m ** c[1] + c[2] * m ** c[3] * fall) * (1.0 - dip)
    return float(a ** (2.0 / 3.0) * high)


def inelastic_cross_section_mb(ion: IonSpecies, z: int, a: int, energy: float) -> float:
    """Reaction cross-section in mb at ``energy`` MeV per nucleon.

    Zero on hydrogen: right for protons below the pion threshold, a stated approximation
    for heavier ions.
    """
    if z == 1:
        return 0.0
    if ion.a == 1:
        return nucleon_reaction_mb(energy, a, neutron=False)
    return _tripathi(ion, z, a, energy)


def elastic_cross_section_mb(z: int, a: int, energy: float) -> float:
    """Proton-nucleus nuclear elastic cross-section, mb.

    Held at its 10 MeV value below, where the Coulomb barrier is not modelled.
    """
    return 0.0 if z == 1 else nucleon_elastic_mb(max(energy, 10.0), a)


def elastic_shape(a: float) -> tuple[float, float, float]:
    r"""Momentum-transfer spectrum of proton-nucleus elastic scattering.

    :math:`p(|t|) \propto (1 - w)\,b\,e^{-b|t|} + w\,c\,e^{-c|t|}`; returns ``(b, w, c)``,
    the slopes in MeV^-2. The first term is the diffraction peak, whose slope follows the
    nuclear radius, ``b = 39 A^(1/3) GeV^-2``. The second, 5 % of the events with ``c = 18.4
    GeV^-2``, is the wide-angle part: it carries the primary beam's halo.

    Stated approximation: one joint fit to |t| sampled from Geant4 11.4.2's elastic model
    for C, N, O, P and Ca between 70 and 250 MeV, without the diffraction minima and
    without an energy dependence; below 50 MeV, where Geant4's peak is wider, it is rough.
    """
    return 39.0e-6 * float(a ** (1.0 / 3.0)), 0.05, 18.4e-6


def pp_elastic_cross_section_mb(energy: float, constants: Sequence[float] = _PP_ELASTIC) -> float:
    r"""Proton-proton elastic cross-section, mb: :math:`c_0 + (c_1/T) e^{-(T/c_2)^{c_3}}`.

    Stated approximation: a fit to the same evaluation, within 1.1 % from 30 to 250 MeV and
    2.6 % from 10 MeV. Held at its 10 MeV value below: such a collision moves energy over less
    than the range of a 10 MeV proton, 1.2 mm.
    """
    c, t = constants, max(energy, 10.0)
    return float(c[0] + c[1] / t * math.exp(-((t / c[2]) ** c[3])))


def np_elastic_cross_section_mb(energy: float) -> float:
    r"""Neutron-proton elastic cross-section, mb, from two published closed forms.

    Up to 20 MeV effective-range theory for the two S waves,

    .. math::

        \sigma = \pi \left[ \frac{3}{k^2 + (1/a_t - r_t k^2/2)^2}
            + \frac{1}{k^2 + (1/a_s - r_s k^2/2)^2} \right],

    with the scattering lengths and effective ranges of Hackenburg, Phys. Rev. C 73 (2006)
    044002, doi:10.1103/PhysRevC.73.044002; above, the formula of Charagi & Gupta, Phys.
    Rev. C 41 (1990) 1610, doi:10.1103/PhysRevC.41.1610. Nothing is fitted here. Within
    2 % of ENDF/B-VIII.0 up to its end at 20 MeV, and of Barashenkov's evaluation from 70 to 250
    MeV. Between them the latter is lower, by 12 % at 20 MeV, where ENDF supports the formula.
    """
    if energy < 20.0:
        k2 = _NUCLEON_MASS_MEV * energy / (2.0 * _HBAR_C_MEV_FM**2)
        waves = [
            weight / (k2 + (1.0 / length - 0.5 * effective * k2) ** 2)
            for weight, length, effective in ((3.0, 5.4112, 1.7436), (1.0, -23.7148, 2.750))
        ]
        return 10.0 * math.pi * sum(waves)
    beta = math.sqrt(1.0 - (1.0 + energy / _NUCLEON_MASS_MEV) ** -2)
    return -70.67 - 18.18 / beta + 25.26 / beta**2 + 113.85 * beta


def neutron_cross_sections_mb(z: int, a: int, energy: float) -> tuple[float, float]:
    """Elastic and reaction cross-section of a neutron of ``energy`` MeV, mb.

    On nuclei, from 30 MeV up, the formulas the protons use. Up to 20 MeV the averaged table,
    ``sigma / A^{2/3}`` linear in ln T and ln Z between its elements and held outside them;
    linear in ln T between the two. Averaging removes the resonances: right for a mean free path
    over many collisions, not for the transmission through a thin layer. Radiative capture is
    left out: below 1 mb here.
    """
    if z == 1:
        return np_elastic_cross_section_mb(energy), 0.0
    if energy >= _FAST_NEUTRON_MEV:
        return nucleon_elastic_mb(energy, a), nucleon_reaction_mb(energy, a, neutron=True)
    fast = neutron_cross_sections_mb(z, a, _FAST_NEUTRON_MEV)
    grid = np.log((*_SLOW_NEUTRON_MEV, _FAST_NEUTRON_MEV))
    charges = sorted(_SLOW_NEUTRON)
    out = []
    for channel in (0, 1):
        slow = [
            float(np.interp(math.log(energy), grid[:-1], _SLOW_NEUTRON[c][channel]))
            / _SLOW_NEUTRON_MASS[c] ** (2.0 / 3.0)
            for c in charges
        ]
        value = a ** (2.0 / 3.0) * float(np.interp(math.log(z), np.log(charges), slow))
        blend = max(0.0, (math.log(energy) - grid[-2]) / (grid[-1] - grid[-2]))
        out.append((1.0 - blend) * value + blend * fast[channel])
    return out[0], out[1]


class InelasticModel(ABC):
    """What a nuclear reaction emits, as histograms, by projectile.

    Emission is **inclusive**: every product is drawn from its own spectrum, without a
    correlation to the others. Every mean, and so the dose, is exact; the energy of one
    event is conserved only on average (the engine books the difference as neutral).
    """

    x_edges: Histogram
    """Edges of ``x = T_out / T_in``, shared by every product, target and energy."""
    products: tuple[IonSpecies, ...]
    """The products that are followed; the engines take ions of their tables and neutrons."""
    provenance: str

    @abstractmethod
    def emission(
        self, product: IonSpecies, energy: float, z: int, a: int, projectile: IonSpecies = PROTON
    ) -> tuple[Histogram, Histogram]:
        """Return ``(multiplicity per bin, mean direction cosine per bin)``."""

    @abstractmethod
    def local_fraction(
        self, energy: float, z: int, a: int, projectile: IonSpecies = PROTON
    ) -> float:
        """Share of ``energy`` left at the event by charged fragments not followed."""


class ExponentialCascade(InelasticModel):
    r"""Closed-form emission: cascade, knock-out shelf and evaporation.

    Protons from protons, with ``x = T_out / T_in`` and ``L = ln(T_in / 100 MeV)``:

    - **cascade and knock-out**, ``1.575 (A / 16)^{-0.12} (1 - e^{-T / 33})`` per reaction up
      to ``x_m = 1 - 8.4 / T``: half in ``e^{-k x}`` with ``k = 7.05 - 2.3 L``, half in a flat
      shelf, the protons knocked out in one or two collisions that keep most of the energy;
    - **evaporation**, a Maxwellian of mean 5.3 MeV, nearly isotropic.

    The first part's mean cosine is ``coth s - 1/s``, the exponential angular form of
    Kalbach's systematics (Phys. Rev. C 37 (1988) 2350, doi:10.1103/PhysRevC.37.2350), with
    ``s = exp(-0.179 + 0.433 L - 0.534 L^2 + (1.94 + 0.487 L) x + 0.752 x^2)``. Deuterons
    are cascade-like and few; alphas evaporate.

    **Neutrons**, in or out. Neutrons from neutrons are the proton cascade unchanged, by
    charge symmetry, which Geant4's spectra bear out for every element. A nucleon that left
    as the other kind (p to n, n to p) has a cascade of its own, without a dependence on ``A``:
    ``c (1 - e^{-(T - 28) / 49})`` per reaction, zero below 28 MeV, with ``c = 0.925`` for p to
    n and 0.969 for n to p, 44 % of it shelf, ``k = 4.79 + 2.28 L`` and ``x_m = 1 - 15.2 / T``.
    Each channel has its own evaporation yield, and neutrons, without a barrier, evaporate at
    3.1 MeV. The angles are the proton cascade's, narrower for the exchange: ``s`` times
    ``exp(0.31 - 0.24 L)``. Deuterons, alphas and recoils are those of a proton.

    **Stated approximation:** the proton constants are a least-squares fit to spectra and
    mean cosines of Geant4 11.4.2's binary cascade for C, N, O, P and Ca from 30 to 250 MeV,
    not to any dose. Beyond calcium the yields are held; below about 50 MeV, where little is
    left of the range, the form is rough. Deuteron and alpha constants are eye fits to p + O-16;
    alphas carry at most 55 % of the energy. ICRU 63 and ENDF/B-VIII.0 differ from this
    cascade by up to 40 % in proton number and by far more in deuterons. **The constants hold
    for incident protons and neutrons only**: a heavier projectile needs its own, and is
    refused.
    """

    products = (PROTON, DEUTERON, ALPHA, NEUTRON)
    provenance = "cascade + knock-out + evaporation, fitted to Geant4 11.4.2 BIC, p, n + C to Ca"
    _DEUTERON_SLOPE = 2.05
    # Evaporation yield and its power of A / 16, by (projectile, product).
    _BOIL: Mapping[tuple[IonSpecies, IonSpecies], tuple[float, float]] = {
        (PROTON, PROTON): (0.266, 2.16),
        (PROTON, NEUTRON): (0.092, 1.84),
        (NEUTRON, PROTON): (0.128, 2.64),
        (NEUTRON, NEUTRON): (0.099, 2.14),
    }

    def __init__(self, n_bins: int = 500) -> None:
        self.x_edges = np.linspace(0.0, 1.0, n_bins + 1)

    def _maxwell(self, energy: float, mean: float) -> Histogram:
        """Return a normalized evaporation histogram, ``T e^{-T/tau}`` with ``2 tau = mean``."""
        t = self.x_edges * energy * 2.0 / mean
        cdf = 1.0 - (1.0 + t) * np.exp(-t)
        return np.asarray(np.diff(cdf) / cdf[-1])

    def _cascade(self, energy: float, a: int, exchange: float) -> Histogram:
        """Fast nucleons per bin: the projectile's kind, or the other's with yield ``exchange``."""
        x = 0.5 * (self.x_edges[1:] + self.x_edges[:-1])
        log_e = math.log(energy / 100.0)
        if exchange > 0.0:
            count = exchange * max(0.0, 1.0 - math.exp(-(energy - 28.0) / 49.0))
            slope, shelf, threshold = 4.79 + 2.28 * log_e, 0.44, 15.2
        else:
            count = 1.575 * (min(a, 40) / 16.0) ** -0.12 * (1.0 - math.exp(-energy / 33.0))
            slope, shelf, threshold = 7.05 - 2.3 * log_e, 0.5, 8.4
        open_ = x < max(0.05, 1.0 - threshold / energy)
        steep = np.exp(-max(slope, 0.5) * x) * open_
        shape = (1.0 - shelf) * steep / steep.sum() + shelf * open_ / open_.sum()
        return np.asarray(count * shape)

    def emission(
        self, product: IonSpecies, energy: float, z: int, a: int, projectile: IonSpecies = PROTON
    ) -> tuple[Histogram, Histogram]:
        """Return the closed form of the class docstring; see :class:`InelasticModel`."""
        if projectile not in (PROTON, NEUTRON):
            raise ValueError(f"no emission constants for reactions of {projectile.name}")
        x = 0.5 * (self.x_edges[1:] + self.x_edges[:-1])
        log_e = math.log(energy / 100.0)
        open_ = x < max(0.05, 1.0 - 8.4 / energy)
        s = np.exp(
            -0.179 + 0.433 * log_e - 0.534 * log_e**2 + (1.94 + 0.487 * log_e) * x + 0.752 * x * x
        )
        if product in (PROTON, NEUTRON) and product != projectile:
            s *= math.exp(0.31 - 0.24 * log_e)
        cosine = 1.0 / np.tanh(s) - 1.0 / s
        if product in (PROTON, NEUTRON):
            other = 0.0 if product == projectile else 0.925 if product == NEUTRON else 0.969
            direct = self._cascade(energy, a, exchange=other)
            count, power = self._BOIL[projectile, product]
            count *= (min(a, 40) / 16.0) ** power * energy / (energy + 60.0)
            boil = count * self._maxwell(energy, 5.3 if product == PROTON else 3.1)
            total = direct + boil
            mixed = direct * cosine + boil * 0.05
            return total, np.divide(mixed, total, out=np.zeros_like(x), where=total > 0.0)
        if product == DEUTERON:
            shape = np.exp(-self._DEUTERON_SLOPE * x) * open_
            return 0.06 * float((a / 16.0) ** (1.0 / 3.0)) * shape / shape.sum(), cosine
        if product == ALPHA:
            count = (0.42 + 22.0 / energy) * (2.4 if z == 6 else 1.0) * (0.6 if a > 20 else 1.0)
            boil = count * self._maxwell(energy, 5.0 + 0.035 * energy)
            # The count grows without bound at low energy; its energy must not.
            return boil * min(1.0, 0.55 / float((boil * x).sum())), np.full_like(x, 0.15)
        return np.zeros_like(x), np.zeros_like(x)

    def local_fraction(
        self, energy: float, z: int, a: int, projectile: IonSpecies = PROTON
    ) -> float:
        """Heavy recoil, helium-3 and tritons: 3.1 % at 150 MeV on oxygen."""
        return float(min(0.13, 0.55 / energy**0.575) * (16.0 / a) ** 0.25)


class HistogramModel(InelasticModel):
    """Emission from tables, interpolated in ``ln T``, at the nearest target charge.

    ``records`` holds ``(projectile name, z, energy, product name, multiplicity per bin, mean
    cosine per bin)`` on equal bins of ``x``, and ``local`` maps ``(projectile name, z,
    energy)`` to the local energy fraction. A projectile without any record is left to
    :class:`ExponentialCascade`. The route for a cascade code's output or an evaluated file;
    it is what shows that nothing downstream depends on the closed form.
    """

    def __init__(
        self,
        records: Iterable[tuple[str, int, float, str, Histogram, Histogram]],
        local: Mapping[tuple[str, int, float], float],
        provenance: str,
        products: tuple[IonSpecies, ...] = (PROTON, DEUTERON, ALPHA, NEUTRON),
    ) -> None:
        self._table = {(beam, z, e, name): (h, c) for beam, z, e, name, h, c in records}
        self._local = dict(local)
        self._nodes = {
            beam: (
                np.array(sorted({e for b, _, e, _ in self._table if b == beam})),
                np.array(sorted({z for b, z, _, _ in self._table if b == beam})),
            )
            for beam in {key[0] for key in self._table}
        }
        n_bins = next(iter(self._table.values()))[0].size
        self.x_edges = np.linspace(0.0, 1.0, n_bins + 1)
        self.products = products
        self.provenance = provenance
        self._closed_form = ExponentialCascade(n_bins)

    def _bracket(
        self, beam: str, energy: float, z: int
    ) -> tuple[int, tuple[tuple[float, float], ...]]:
        energies, targets = self._nodes[beam]
        target = int(targets[np.argmin(np.abs(targets - z))])
        e = float(np.clip(energy, energies[0], energies[-1]))
        k = int(np.clip(np.searchsorted(energies, e), 1, energies.size - 1))
        lo, hi = float(energies[k - 1]), float(energies[k])
        w = math.log(e / lo) / math.log(hi / lo)
        return target, ((lo, 1.0 - w), (hi, w))

    def emission(
        self, product: IonSpecies, energy: float, z: int, a: int, projectile: IonSpecies = PROTON
    ) -> tuple[Histogram, Histogram]:
        """Return the interpolated histogram; a missing record is an absent product."""
        beam = projectile.name
        if beam not in self._nodes:
            return self._closed_form.emission(product, energy, z, a, projectile)
        n = self.x_edges.size - 1
        target, nodes = self._bracket(beam, energy, z)
        total, weighted = np.zeros(n), np.zeros(n)
        for node, w in nodes:
            h, c = self._table.get((beam, target, node, product.name), (np.zeros(n), np.zeros(n)))
            total += w * h
            weighted += w * h * c
        return total, np.divide(weighted, total, out=np.zeros(n), where=total > 0.0)

    def local_fraction(
        self, energy: float, z: int, a: int, projectile: IonSpecies = PROTON
    ) -> float:
        """Return the interpolated local energy fraction."""
        beam = projectile.name
        if beam not in self._nodes:
            return self._closed_form.local_fraction(energy, z, a, projectile)
        target, nodes = self._bracket(beam, energy, z)
        return sum(w * self._local.get((beam, target, node), 0.0) for node, w in nodes)


def nuclear_mass_mev(a: float) -> float:
    """Return a target's rest energy, MeV; its mass excess is neglected."""
    return a * _AMU_MEV if a > 1.0 else PROTON_MASS_MEV
