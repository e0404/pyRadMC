r"""Nuclear interactions of ions: cross-sections and the inelastic emission model.

Cross-sections are a universal law times a correction that carries it onto evaluated
data where there is any, the scheme the tabulated electron scattering power uses:

- **Reaction**: Tripathi, Cucinotta & Wilson, Nucl. Instrum. Meth. B 117 (1996) 347,
  doi:10.1016/0168-583X(96)00331-X, for any projectile and target. For protons it is
  multiplied by the ratio to Barashenkov's evaluation at C, N, O, P and Ca, interpolated
  in energy and target charge.
- **Proton-nucleus elastic**: the same evaluation, ``sigma / A`` interpolated.
- **Proton-proton elastic**: the same evaluation, isotropic in the centre of mass.

What an inelastic event emits is an :class:`InelasticModel`: per product and incident
energy, a multiplicity histogram in ``x = T_out / T_in`` with a mean direction cosine.
Nothing downstream knows where the histogram came from: :class:`ExponentialCascade` is
an analytic form, :class:`HistogramModel` holds tables (a cascade code's, an evaluated
file's), and ion fragmentation is more products in the same shape.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping

import numpy as np
import numpy.typing as npt

from pyradmc.data.ions.species import ALPHA, DEUTERON, PROTON, PROTON_MASS_MEV, IonSpecies

__all__ = [
    "ExponentialCascade",
    "HistogramModel",
    "InelasticModel",
    "elastic_cross_section_mb",
    "elastic_shape",
    "inelastic_cross_section_mb",
    "nuclear_mass_mev",
    "pp_elastic_cross_section_mb",
]

_AMU_MEV = 931.494_102
Histogram = npt.NDArray[np.float64]

# Barashenkov evaluation as tabulated by Geant4 11.4.2's G4BGGNucleonInelasticXS and
# G4BGGNucleonElasticXS, read 2026-12-28; mb, for the target of mass number A.
_ANCHOR_E = np.array([10, 15, 20, 30, 40, 50, 70, 100, 125, 150, 175, 200, 225, 250.0])
_REACTION: dict[int, tuple[int, list[float]]] = {
    6: (12, [162, 330, 440, 420, 370, 320, 263, 222, 214, 211, 207, 210, 209, 208]),
    7: (14, [242, 440, 490, 462, 425, 377, 303, 270, 264, 252, 245, 245, 242, 240]),
    8: (16, [285, 485, 535, 500, 432, 390, 320, 293, 286, 279, 278, 276, 273, 270]),
    15: (31, [507, 730, 815, 777, 677, 607, 508, 465, 455, 454, 454, 450, 450, 449]),
    20: (40, [560, 800, 900, 895, 800, 715, 605, 573, 552, 540, 540, 535, 532, 530]),
}
_ELASTIC: dict[int, tuple[int, list[float]]] = {
    6: (12, [900, 1040, 1015, 870, 740, 620, 437, 253, 170, 125, 100, 84, 78, 72]),
    7: (14, [966, 1040, 1060, 963, 835, 713, 502, 282, 182, 132, 110, 100, 93, 86]),
    8: (16, [1021, 1085, 1125, 1055, 963, 817, 605, 352, 234, 159, 120, 102, 97, 92]),
    15: (31, [1118, 1188, 1170, 1338, 1366, 1262, 993, 623, 433, 301, 231, 186, 183, 180]),
    20: (40, [1282, 1330, 1215, 1405, 1560, 1465, 1200, 767, 550, 400, 301, 255, 248, 240]),
}

_PP_ELASTIC = np.array(
    [298, 202, 149, 93.8, 66.5, 51.1, 35.7, 27.3, 24.7, 23.6, 23.2, 23.0, 23.0, 23.0]
)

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


def _anchored(
    table: Mapping[int, tuple[int, list[float]]], z: int, energy: float, law: Histogram
) -> float:
    """Ratio of the evaluation to ``law`` at charge ``z``: linear in ln E and in ln Z."""
    charges = sorted(table)
    ratios = [
        float(np.interp(math.log(energy), np.log(_ANCHOR_E), np.array(table[c][1]) / law[k]))
        for k, c in enumerate(charges)
    ]
    return float(np.interp(math.log(z), np.log(charges), ratios))


_REACTION_LAW = np.array(
    [
        [_tripathi(PROTON, c, _REACTION[c][0], float(e)) for e in _ANCHOR_E]
        for c in sorted(_REACTION)
    ]
)
_ELASTIC_LAW = np.array([[float(_ELASTIC[c][0])] * _ANCHOR_E.size for c in sorted(_ELASTIC)])


def inelastic_cross_section_mb(ion: IonSpecies, z: int, a: int, energy: float) -> float:
    """Reaction cross-section in mb at ``energy`` MeV per nucleon.

    Zero on hydrogen: right for protons below the pion threshold, a stated approximation
    for heavier ions. Below the lowest anchor (10 MeV) the ratio is held.
    """
    if z == 1:
        return 0.0
    bare = _tripathi(ion, z, a, energy)
    return bare if ion.a != 1 else bare * _anchored(_REACTION, z, energy, _REACTION_LAW)


def elastic_cross_section_mb(z: int, a: int, energy: float) -> float:
    """Proton-nucleus nuclear elastic cross-section, mb; ``sigma / A`` interpolated."""
    return 0.0 if z == 1 else a * _anchored(_ELASTIC, z, energy, _ELASTIC_LAW)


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


def pp_elastic_cross_section_mb(energy: float) -> float:
    """Proton-proton elastic cross-section, mb: the same evaluation, log-log interpolated.

    Held at its 10 MeV value below: such a collision moves energy over less than the
    range of a 10 MeV proton, 1.2 mm.
    """
    log_sigma = np.interp(math.log(energy), np.log(_ANCHOR_E), np.log(_PP_ELASTIC))
    return math.exp(float(log_sigma))


class InelasticModel(ABC):
    """What a nuclear reaction of a proton emits, as histograms.

    Emission is **inclusive**: every product is drawn from its own spectrum, without a
    correlation to the others. Every mean, and so the dose, is exact; the energy of one
    event is conserved only on average (the engine books the difference as neutral).
    """

    x_edges: Histogram
    """Edges of ``x = T_out / T_in``, shared by every product, target and energy."""
    products: tuple[IonSpecies, ...]
    """The charged products that are followed."""
    provenance: str

    @abstractmethod
    def emission(
        self, product: IonSpecies, energy: float, z: int, a: int
    ) -> tuple[Histogram, Histogram]:
        """Return ``(multiplicity per bin, mean direction cosine per bin)``."""

    @abstractmethod
    def local_fraction(self, energy: float, z: int, a: int) -> float:
        """Share of ``energy`` left at the event by charged fragments not followed."""


class ExponentialCascade(InelasticModel):
    r"""Closed-form emission: cascade, knock-out shelf and evaporation.

    Protons, with ``x = T_out / T_in`` and ``L = ln(T_in / 100 MeV)``:

    - **cascade and knock-out**, ``1.575 (A / 16)^{-0.12} (1 - e^{-T / 33})`` per reaction up
      to ``x_m = 1 - 8.4 / T``: half in ``e^{-k x}`` with ``k = 7.05 - 2.3 L``, half in a flat
      shelf, the protons knocked out in one or two collisions that keep most of the energy;
    - **evaporation**, a Maxwellian of mean 5.3 MeV, nearly isotropic.

    The first part's mean cosine is ``coth s - 1/s``, the exponential angular form of
    Kalbach's systematics (Phys. Rev. C 37 (1988) 2350, doi:10.1103/PhysRevC.37.2350), with
    ``s = exp(-0.179 + 0.433 L - 0.534 L^2 + (1.94 + 0.487 L) x + 0.752 x^2)``. Deuterons
    are cascade-like and few; alphas evaporate.

    **Stated approximation:** the proton constants are a least-squares fit to spectra and
    mean cosines of Geant4 11.4.2's binary cascade for C, N, O, P and Ca from 30 to 250 MeV,
    not to any dose. Beyond calcium the yields are held; below about 50 MeV, where little is
    left of the range, the form is rough. Deuteron and alpha constants are eye fits to p + O-16;
    alphas carry at most 55 % of the energy. ICRU 63 and ENDF/B-VIII.0 differ from this
    cascade by up to 40 % in proton number and by far more in deuterons. **The constants hold
    for incident protons only**: a heavier projectile needs its own.
    """

    products = (PROTON, DEUTERON, ALPHA)
    provenance = "cascade + knock-out + evaporation, fitted to Geant4 11.4.2 BIC, p + C to Ca"
    _DEUTERON_SLOPE = 2.05

    def __init__(self, n_bins: int = 500) -> None:
        self.x_edges = np.linspace(0.0, 1.0, n_bins + 1)

    def _maxwell(self, energy: float, mean: float) -> Histogram:
        """Return a normalized evaporation histogram, ``T e^{-T/tau}`` with ``2 tau = mean``."""
        t = self.x_edges * energy * 2.0 / mean
        cdf = 1.0 - (1.0 + t) * np.exp(-t)
        return np.asarray(np.diff(cdf) / cdf[-1])

    def emission(
        self, product: IonSpecies, energy: float, z: int, a: int
    ) -> tuple[Histogram, Histogram]:
        """Return the closed form of the class docstring; see :class:`InelasticModel`."""
        x = 0.5 * (self.x_edges[1:] + self.x_edges[:-1])
        log_e = math.log(energy / 100.0)
        open_ = x < max(0.05, 1.0 - 8.4 / energy)
        s = np.exp(
            -0.179 + 0.433 * log_e - 0.534 * log_e**2 + (1.94 + 0.487 * log_e) * x + 0.752 * x * x
        )
        cosine = 1.0 / np.tanh(s) - 1.0 / s
        if product == PROTON:
            steep = np.exp(-max(7.05 - 2.3 * log_e, 0.5) * x) * open_
            shape = 0.5 * steep / steep.sum() + 0.5 * open_ / open_.sum()
            size = min(a, 40) / 16.0
            direct = 1.575 * size**-0.12 * (1.0 - math.exp(-energy / 33.0)) * shape
            boil = 0.266 * size**2.16 * energy / (energy + 60.0) * self._maxwell(energy, 5.3)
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

    def local_fraction(self, energy: float, z: int, a: int) -> float:
        """Heavy recoil, helium-3 and tritons: 3.1 % at 150 MeV on oxygen."""
        return float(min(0.13, 0.55 / energy**0.575) * (16.0 / a) ** 0.25)


class HistogramModel(InelasticModel):
    """Emission from tables, interpolated in ``ln T``, at the nearest target charge.

    ``records`` holds ``(z, energy, product name, multiplicity per bin, mean cosine per
    bin)`` on equal bins of ``x``, and ``local`` maps ``(z, energy)`` to the local energy
    fraction. The route for a cascade code's output or an evaluated file; it is what shows
    that nothing downstream depends on :class:`ExponentialCascade`.
    """

    def __init__(
        self,
        records: Iterable[tuple[int, float, str, Histogram, Histogram]],
        local: Mapping[tuple[int, float], float],
        provenance: str,
        products: tuple[IonSpecies, ...] = (PROTON, DEUTERON, ALPHA),
    ) -> None:
        self._table = {(z, e, name): (h, c) for z, e, name, h, c in records}
        self._local = dict(local)
        self._energies = np.array(sorted({e for _, e, _ in self._table}))
        self._targets = np.array(sorted({z for z, _, _ in self._table}))
        n_bins = next(iter(self._table.values()))[0].size
        self.x_edges = np.linspace(0.0, 1.0, n_bins + 1)
        self.products = products
        self.provenance = provenance

    def _bracket(self, energy: float, z: int) -> tuple[int, tuple[tuple[float, float], ...]]:
        target = int(self._targets[np.argmin(np.abs(self._targets - z))])
        e = float(np.clip(energy, self._energies[0], self._energies[-1]))
        k = int(np.clip(np.searchsorted(self._energies, e), 1, self._energies.size - 1))
        lo, hi = float(self._energies[k - 1]), float(self._energies[k])
        w = math.log(e / lo) / math.log(hi / lo)
        return target, ((lo, 1.0 - w), (hi, w))

    def emission(
        self, product: IonSpecies, energy: float, z: int, a: int
    ) -> tuple[Histogram, Histogram]:
        """Return the interpolated histogram; a missing record is an absent product."""
        n = self.x_edges.size - 1
        target, nodes = self._bracket(energy, z)
        total, weighted = np.zeros(n), np.zeros(n)
        for node, w in nodes:
            h, c = self._table.get((target, node, product.name), (np.zeros(n), np.zeros(n)))
            total += w * h
            weighted += w * h * c
        return total, np.divide(weighted, total, out=np.zeros(n), where=total > 0.0)

    def local_fraction(self, energy: float, z: int, a: int) -> float:
        """Return the interpolated local energy fraction."""
        target, nodes = self._bracket(energy, z)
        return sum(w * self._local.get((target, node), 0.0) for node, w in nodes)


def nuclear_mass_mev(a: float) -> float:
    """Return a target's rest energy, MeV; its mass excess is neglected."""
    return a * _AMU_MEV if a > 1.0 else PROTON_MASS_MEV
