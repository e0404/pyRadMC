r"""Goudsmit-Saunderson multiple-scattering moments.

Host-side table and moment construction for the exact multiple-scattering angular
distribution. The sampling routine that *consumes* this lives in
:mod:`pyradmc.physics.gs`; this module is data-layer (AGENTS.md section 3), so it
may allocate and use NumPy.

The Goudsmit-Saunderson result: for a path carrying ``Lambda`` elastic mean free
paths whose single-scattering distribution has normalized Legendre moments

.. math::

    G_\ell = \int_{-1}^{1} \bigl(1 - P_\ell(\mu)\bigr)\,
             \frac{1}{\sigma}\frac{d\sigma}{d\mu}\, d\mu ,

the accumulated deflection has moments and density

.. math::

    \langle P_\ell \rangle = e^{-\Lambda G_\ell}, \qquad
    f(\mu; \Lambda) = \sum_\ell \frac{2\ell + 1}{2}\, e^{-\Lambda G_\ell} P_\ell(\mu).

Goudsmit & Saunderson, Phys. Rev. 57, 24 (1940), doi:10.1103/PhysRev.57.24; see
also Kawrakow & Bielajew, NIM B 134, 325 (1998), doi:10.1016/S0168-583X(97)00723-4
for the electron-step algorithm this feeds.

**Why this is exactly compatible with the Gaussian hinge it replaces.** The first
transport moment fixes the mass angular scattering power,
``T = 2 (N_A/M) sigma_el G_1``, which is precisely the quantity
:meth:`~pyradmc.data.interface.CrossSectionSource.scattering_power` already
reports. Anchoring ``sigma_el`` to that value makes the GS second moment reduce to
the Fermi-Eyges ``<theta^2> = T rho s`` in the small-step limit *identically*, so
GS is a refinement of the present model rather than a different one: it adds the
large-angle single-scattering tail and the saturation at long steps, and changes
nothing else. Test-pinned in ``tests/unit/test_gs_moments.py``.

**Stated approximation (the screened-Rutherford default).** The
single-scattering shape is taken as screened Rutherford with a single Moliere
screening parameter ``eta``, the model underlying Moliere and PRESTA-II theory.
**Validated against the EEDL MF=26/MT=525 tabulated shape** on the quantity the
anchoring actually consumes — the normalized transport-moment ladder
``G_l/G_1`` (absolute moments cancel when ``sigma_el`` is back-derived from the
scattering power): the Moliere ladder tracks EEDL within ~3-7 percent through
``l = 32`` for H, O and Ca at 0.26 and 10 MeV, and the large-angle tail per
unit strength within 1-13 percent, the worst cases sitting where EEDL's own
``mu = 0.999999`` forward truncation makes the reference ambiguous at a
similar level. Re-fitting ``eta`` to the EEDL ladder was measured *not* to
improve on Moliere (the residual is the screened-Rutherford family, not the
parameter), and the residual bounds the eta-related dose effect at
~0.03 percent of dose. Pinned in ``tests/validation/test_gs_eta_ladder.py``.
Moliere, Z. Naturforsch. 3a, 78 (1948).

**Two node constructions, chosen per node** (uses_planar_construction).
The planar construction is used where the 1024-order series is unconverged,
and for clinical composition nodes with Lambda < 300 and theta2 <= 0.03.
It composes screened-Rutherford chords by a Hankel transform in a tangent
plane. This stated approximation has leading raw first-moment error theta2/4;
at the clinical boundary the measured normalized median/p90/p99 errors are
below 0.5% against the spherical series. Other nodes retain the legacy series
or Monte Carlo composition. The widest bin of either construction is fitted
to a continuous truncated-Rutherford law when its lower edge is positive,
the second stated approximation. See docs/decisions.md, "Clinical-screening
GS nodes, 2026-12-10", for the measured dose change and remaining limitations.

"""

from __future__ import annotations

import hashlib
import itertools
import logging
import math
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    import numpy.typing as npt

    from pyradmc.data.tables import CrossSectionTables

__all__ = [
    "GSGridTables",
    "GSMaterialGrid",
    "McKinleyFeshbachLaw",
    "build_gs_grid",
    "build_gs_material_grid",
    "cached_moments",
    "first_transport_moment",
    "gs_cumulative",
    "gs_node_row",
    "gs_scaled_deflection_table",
    "gs_widest_bin_tail",
    "gs_window_from_tables",
    "hard_moller_transport_cross_section",
    "mean_square_angle",
    "moliere_screening",
    "nuclear_scattering_power",
    "screened_rutherford_cos_theta",
    "screened_rutherford_moments",
    "spin_first_transport_moment",
    "spin_mean_factor",
    "spin_screened_rutherford_moments",
    "subthreshold_moller_scattering_power",
    "transport_moment_scattering_power",
    "uses_planar_construction",
]

_log = logging.getLogger(__name__)

_ELECTRON_MASS_MEV: float = 0.51099895
_HBAR_C_MEV_FM: float = 197.3269804
_BOHR_RADIUS_FM: float = 5.29177210903e4
_FINE_STRUCTURE: float = 7.2973525693e-3
_CLASSICAL_ELECTRON_RADIUS_CM: float = 2.8179403262e-13

_THOMAS_FERMI_MEV: float = _HBAR_C_MEV_FM / (0.885 * _BOHR_RADIUS_FM)
"""``hbar c / (0.885 a_0)`` in MeV: the momentum scale of the screening angle.

The Thomas-Fermi screening radius is ``a = 0.885 a_0 Z^{-1/3}``, so the
characteristic screening angle is ``chi_0 = (hbar c / pc) Z^{1/3} / (0.885 a_0)``.
Folding the constants once here keeps the unit conversion — the step where a
Bohr radius in the wrong unit moves ``eta`` by many decades — in a single place.
"""

_SERIES_CUTOFF: float = 1.0e-12
"""Damping factor ``exp(-Lambda G_l)`` below which series terms are dropped.

The series is truncated where its own terms are negligible rather than at a
fixed order, because the number of significant terms varies by orders of
magnitude across the step sizes the transport takes: the damping is set by
``Lambda G_l``, so a long step needs a handful of terms and a short one needs
hundreds. Truncating too early shows up as Gibbs ringing at the forward peak,
which :func:`gs_cumulative` would then hand to the inverter as a non-monotone
CDF — the failure this cutoff exists to prevent.
"""

_QUADRATURE_POINTS: int = 1 << 16
"""Nodes for the moment quadrature.

Placed uniformly in ``t = ln((xi + eta)/eta)`` rather than in the CDF variable
``xi`` itself. The reason is that the single-scattering weight is exactly

.. math:: 1 - \\mu(\\xi) = \\frac{2\\eta(1-\\xi)}{\\xi + \\eta},

which is ``~1/xi`` over the whole forward peak and contributes the familiar
``2 eta ln(1/eta)`` logarithmically, from ``xi ~ eta`` upward. A uniform ``xi``
grid puts its first node at ``1/(2N)`` and therefore silently discards every
decade between ``eta`` and that node — 8 percent of ``G_1`` at ``eta = 1e-6``,
which the closed-form test caught. The log substitution resolves down to
``xi ~ eta`` for any screening parameter, and reproduces the closed-form ``G_1``
to better than 1e-9 relative across the full range.
"""


def moliere_screening(composition: tuple[tuple[int, float], ...], energy: float) -> float:
    r"""Moliere screening parameter ``eta`` for a material at kinetic ``energy``.

    Per element, the screening angle carries Moliere's relativistic and
    spin/exchange correction,

    .. math::

        \chi_a^2 = \chi_0^2 \left(1.13 + 3.76 \left(\frac{\alpha Z}{\beta}\right)^2\right),
        \qquad \chi_0 = \frac{\hbar c}{pc}\,\frac{Z^{1/3}}{0.885 a_0},

    and ``eta = chi_a^2 / 4`` is the parameter of the screened-Rutherford
    (Wentzel) law in :func:`screened_rutherford_cos_theta`. Moliere,
    Z. Naturforsch. 2a, 133 (1947) and 3a, 78 (1948); the correction factor is
    Bethe, Phys. Rev. 89, 1256 (1953), doi:10.1103/PhysRev.89.1256.

    For a compound the elemental screening angles combine as a **geometric mean
    weighted by ``w_i Z_i (Z_i + 1) / A_i``** — the Moliere nuclear-plus-electron
    scattering strength. This is exact for a single element and matches the
    unrestricted law before its hard Moller moment is removed (test-pinned).

    **Stated approximation.** A single effective screening parameter cannot
    represent a mixture whose elements screen at genuinely different angles; the
    geometric mean is the standard first moment of ``ln chi_a^2`` and is what
    Moliere theory for compounds assumes. For the low-Z media this engine
    transports it is well inside the other approximations in the multiple-
    scattering model. A source carrying real elastic differential data can
    override the moments outright rather than route through ``eta``.

    Parameters
    ----------
    composition
        ``((Z, mass_fraction), ...)`` as carried by
        :class:`~pyradmc.data.materials.MaterialData`.
    energy
        Electron kinetic energy in MeV.
    """
    from pyradmc.data.materials import STANDARD_ATOMIC_WEIGHT

    if not composition:
        raise ValueError("empty composition")
    if energy <= 0.0:
        raise ValueError(f"non-positive electron kinetic energy {energy} MeV")

    total_energy = energy + _ELECTRON_MASS_MEV
    momentum = math.sqrt(energy * (energy + 2.0 * _ELECTRON_MASS_MEV))  # pc, MeV
    beta = momentum / total_energy

    weight_sum = 0.0
    log_sum = 0.0
    for z, fraction in composition:
        # Moliere strength per unit mass: nuclear plus electron scattering.
        weight = fraction * z * (z + 1) / STANDARD_ATOMIC_WEIGHT[z]
        chi_0 = _THOMAS_FERMI_MEV * z ** (1.0 / 3.0) / momentum
        correction = 1.13 + 3.76 * (_FINE_STRUCTURE * z / beta) ** 2
        weight_sum += weight
        log_sum += weight * math.log(0.25 * chi_0 * chi_0 * correction)
    return math.exp(log_sum / weight_sum)


def screened_rutherford_cos_theta(xi: float, eta: float) -> float:
    r"""Single elastic scattering cosine from the screened-Rutherford CDF.

    Exact inversion of

    .. math::

        \frac{1}{\sigma}\frac{d\sigma}{d\mu} =
            \frac{2\eta(1+\eta)}{(1 - \mu + 2\eta)^2},

    the Wentzel/screened-Rutherford form normalized on ``mu in [-1, 1]``. The
    screening parameter ``eta`` is half the squared screening angle in the
    small-angle limit; it removes the Coulomb divergence at ``mu -> 1``.

    Parameters
    ----------
    xi
        Uniform variate on ``[0, 1)``.
    eta
        Moliere screening parameter, dimensionless and positive.
    """
    inverse = xi / (2.0 * eta * (1.0 + eta)) + 1.0 / (2.0 + 2.0 * eta)
    return 1.0 + 2.0 * eta - 1.0 / inverse


def first_transport_moment(eta: float) -> float:
    r"""Closed-form ``G_1`` for the screened-Rutherford distribution.

    .. math::

        G_1 = \langle 1 - \mu \rangle
            = 2\eta(1+\eta)\ln\!\frac{1+\eta}{\eta} - 2\eta .

    This is the quantity the mass scattering power is built from,
    ``T = 2 (N_A/M) sigma_el G_1``, and therefore the anchor between GS and the
    Fermi-Eyges hinge. For small ``eta`` it reduces to the familiar
    ``2 eta (ln(1/eta) - 1)``.
    """
    return float(2.0 * eta * (1.0 + eta) * np.log((1.0 + eta) / eta) - 2.0 * eta)


def _moller_transport_antiderivative(cos_theta: float, tau: float) -> float:
    """Dimensionless antiderivative for the hard-Moller first transport moment."""
    u = cos_theta
    c = tau + 2.0
    denominator = tau * u * u - c
    root = math.sqrt(tau * c)
    return (
        2.0 * tau * c / (tau + 1.0) ** 2 * (u - 1.0) / denominator
        + 2.0 * root / (tau + 1.0) ** 2 * math.atanh(math.sqrt(tau / c) * u)
        + 2.0 / (c * (u + 1.0))
        - math.log(1.0 - u) / c
        + (5.0 * tau * tau + 12.0 * tau + 5.0) / ((tau + 1.0) ** 2 * c) * math.log(u + 1.0)
        - 2.0 * (2.0 * tau + 1.0) / (tau + 1.0) ** 2 * math.log(u)
        + c / u
        - c / (2.0 * u * u)
    )


def hard_moller_transport_cross_section(energy: float, delta_cut: float) -> float:
    r"""First transport cross-section of explicit Moller events, cm^2/electron.

    .. math::

        \sigma_{tr,M}^{hard}(T,\Delta) =
        \int_{\Delta}^{T/2}\!\frac{d\sigma_M}{dW}
        \left[1-\cos\theta_p(T,W)\right]dW,

    where ``d sigma_M/dW`` is the Moller differential cross-section and
    ``theta_p`` is the exact deflection of the higher-energy outgoing electron.
    The expression below is the closed-form antiderivative after substituting
    ``u = cos(theta_p)``; a direct numerical quadrature independently pins it.

    This is the angular moment already delivered by the explicit Class-II event
    and therefore subtracted from the condensed electron contribution. Moller
    (1932), doi:10.1002/andp.19324060506; PENELOPE-2018, sec. 3.2,
    doi:10.1787/32da5043-en.
    """
    if energy <= 0.0:
        raise ValueError(f"non-positive electron kinetic energy {energy} MeV")
    if delta_cut <= 0.0:
        raise ValueError(f"non-positive delta_cut {delta_cut} MeV")
    if energy <= 2.0 * delta_cut:
        return 0.0

    tau = energy / _ELECTRON_MASS_MEV
    beta_sq = tau * (tau + 2.0) / (tau + 1.0) ** 2

    def primary_cosine(transfer: float) -> float:
        remaining = energy - transfer
        return math.sqrt(
            remaining
            * (energy + 2.0 * _ELECTRON_MASS_MEV)
            / (energy * (remaining + 2.0 * _ELECTRON_MASS_MEV))
        )

    u_cut = primary_cosine(delta_cut)
    u_half = primary_cosine(0.5 * energy)
    dimensionless = _moller_transport_antiderivative(u_cut, tau) - _moller_transport_antiderivative(
        u_half, tau
    )
    prefactor = (
        2.0 * math.pi * _CLASSICAL_ELECTRON_RADIUS_CM**2 * _ELECTRON_MASS_MEV / (beta_sq * energy)
    )
    return max(0.0, prefactor * dimensionless)


def _unit_screened_rutherford_transport_cross_section(
    composition: tuple[tuple[int, float], ...], energy: float
) -> float:
    """Unit-charge screened-Rutherford first transport cross-section, cm^2."""
    eta = moliere_screening(composition, energy)
    tau = energy / _ELECTRON_MASS_MEV
    pv = _ELECTRON_MASS_MEV * tau * (tau + 2.0) / (tau + 1.0)
    sigma_el = (
        math.pi
        * _CLASSICAL_ELECTRON_RADIUS_CM**2
        * (_ELECTRON_MASS_MEV / pv) ** 2
        / (eta * (1.0 + eta))
    )
    return sigma_el * first_transport_moment(eta)


def nuclear_scattering_power(composition: tuple[tuple[int, float], ...], energy: float) -> float:
    r"""Mass scattering power from screened-Rutherford nuclear elastic scattering.

    ``T/rho = 2 sum_i w_i (N_A/A_i) Z_i^2 sigma_tr(eta)``, rad^2 cm^2/g: the nuclear
    term of :func:`transport_moment_scattering_power`, with ``sigma_tr`` the
    unit-charge screened-Rutherford first transport cross section at the
    composition's Moliere ``eta``.
    """
    from pyradmc.data.materials import AVOGADRO, STANDARD_ATOMIC_WEIGHT

    sigma_transport = _unit_screened_rutherford_transport_cross_section(composition, energy)
    nuclear_atoms = sum(
        fraction * AVOGADRO / STANDARD_ATOMIC_WEIGHT[z] * z * z for z, fraction in composition
    )
    return 2.0 * nuclear_atoms * sigma_transport


def subthreshold_moller_scattering_power(
    composition: tuple[tuple[int, float], ...], energy: float, delta_cut: float
) -> float:
    r"""Mass scattering power from Moller transfers below ``delta_cut``.

    The unrestricted atomic-electron transport moment is represented by the
    unit-charge screened-Rutherford law. Subtracting
    :func:`hard_moller_transport_cross_section` leaves exactly the part not
    delivered by explicit Moller events. The factor two converts the first
    transport moment ``<1-cos(theta)>`` to the space-angle convention.
    """
    from pyradmc.data.materials import AVOGADRO, STANDARD_ATOMIC_WEIGHT

    unrestricted = _unit_screened_rutherford_transport_cross_section(composition, energy)
    hard = hard_moller_transport_cross_section(energy, delta_cut)
    soft = max(0.0, unrestricted - hard)
    electrons_per_gram = sum(
        fraction * AVOGADRO / STANDARD_ATOMIC_WEIGHT[z] * z for z, fraction in composition
    )
    return 2.0 * electrons_per_gram * soft


def transport_moment_scattering_power(
    composition: tuple[tuple[int, float], ...], energy: float, delta_cut: float
) -> float:
    r"""Class-II mass angular scattering power, in rad^2 cm^2/g.

    .. math::

        \frac{T}{\rho} = 2 \sum_i w_i \frac{N_A}{A_i}
        \left[Z_i^2\sigma_{tr}(\eta)
        + Z_i\left(\sigma_{tr}(\eta)-\sigma_{tr,M}^{hard}(T,\Delta)\right)\right],

    with ``sigma_tr(eta)`` the unit-charge screened-Rutherford first transport
    cross-section. The first term is nuclear elastic scattering; the second is
    electron scattering below the Moller production threshold. Subtracting the
    hard Moller moment avoids double counting the exact deflection applied by the
    transport loop.

    This is the *only* strength consistent with the Goudsmit-Saunderson shape
    the tables are built from: GS pins ``<cos theta> = exp(-s N sigma_el G_1)``
    exactly, so the small-step ``<theta^2> = T rho s`` the transport loop hands
    the sampler must be ``2 N sigma_tr s``. For small ``eta`` this is
    ``T ~ (1/pv)^2 [ln(1/eta) - 1]``: the Rossi-Greisen/Highland
    ``(14.1/pv)^2 / X_0`` that anchored the engine until 2026-09 is a fit to
    the width of the Moliere *core* with that logarithm frozen at a
    thin-target value, and since ``eta ~ 1/p^2`` the two diverge with energy —
    1.25x at 1 MeV, 1.68x at 10 MeV and 1.77x at 15 MeV in water for the
    default 0.2 MeV cut.

    **Stated approximations.** Pure screened Rutherford: no Mott
    (spin-relativistic) factor, which at ``beta -> 1`` lowers the transport
    moment of low-Z media by a few percent; and a single compound screening
    parameter (see :func:`moliere_screening`). Bethe, Phys. Rev. 89, 1256 (1953),
    doi:10.1103/PhysRev.89.1256; Goudsmit & Saunderson, Phys. Rev. 57, 24
    (1940), doi:10.1103/PhysRev.57.24; PENELOPE-2018, sec. 3.2,
    doi:10.1787/32da5043-en.

    Parameters
    ----------
    composition
        ``((Z, mass_fraction), ...)`` as carried by
        :class:`~pyradmc.data.materials.MaterialData`.
    energy
        Electron kinetic energy in MeV.
    delta_cut
        Delta-ray production threshold in MeV. Electron transfers below this
        cut contribute here; harder transfers are transported explicitly.
    """
    return nuclear_scattering_power(composition, energy) + subthreshold_moller_scattering_power(
        composition, energy, delta_cut
    )


def screened_rutherford_moments(eta: float, l_max: int) -> np.ndarray:
    r"""Legendre moments ``G_l``, ``l = 0 .. l_max``, of one elastic scatter.

    Integrated in the CDF variable ``xi``, under which the single-scattering
    measure is uniform:

    .. math::

        G_\ell = \int_0^1 \bigl(1 - P_\ell(\mu(\xi))\bigr)\, d\xi ,

    evaluated on a grid uniform in ``t = ln((xi + eta)/eta)`` so that the
    logarithmic forward peak is resolved; see :data:`_QUADRATURE_POINTS`.

    ``G_0`` is identically zero (``P_0 = 1``) and is returned as such, since a
    nonzero value would damp the entire GS series and break normalization.

    Returns
    -------
    ndarray
        Shape ``(l_max + 1,)``, ascending in ``l``, non-negative and increasing
        in ``l`` for a forward-peaked distribution.
    """
    if eta <= 0.0:
        raise ValueError(f"screening parameter must be positive, got {eta}")
    if l_max < 0:
        raise ValueError(f"l_max must be non-negative, got {l_max}")

    # Midpoint rule in t = ln((xi + eta)/eta), which maps [0, 1] in xi onto
    # [0, ln((1+eta)/eta)] and spreads nodes evenly across the decades of the
    # forward peak. The Jacobian dxi = eta e^t dt carries the measure.
    t_max = np.log((1.0 + eta) / eta)
    t = (np.arange(_QUADRATURE_POINTS) + 0.5) * (t_max / _QUADRATURE_POINTS)
    exp_t = np.exp(t)
    xi = eta * (exp_t - 1.0)
    weight = eta * exp_t * (t_max / _QUADRATURE_POINTS)
    # Exact, and free of the cancellation in 1 + 2 eta - 1/inv near mu -> 1.
    mu = 1.0 - 2.0 * eta * (1.0 - xi) / (xi + eta)

    moments = np.empty(l_max + 1)
    moments[0] = 0.0
    total = weight.sum()
    # Upward recurrence (n+1) P_{n+1} = (2n+1) mu P_n - n P_{n-1}: the whole
    # ladder in one pass, rather than re-deriving it per order.
    p_prev = np.ones_like(mu)  # P_0
    p_curr = mu.copy()  # P_1
    for ell in range(1, l_max + 1):
        moments[ell] = float(total - np.dot(p_curr, weight))
        p_prev, p_curr = (
            p_curr,
            ((2 * ell + 1) * mu * p_curr - ell * p_prev) / (ell + 1),
        )
    return moments


_SHARED_ETAS: int = 128
"""Eta columns whose material-independent terms stay in memory: more than the widest window
has, so that the next material's grid finds them. About 130 kB each (planar) and 25 kB
(moments)."""

SpinCoefficients = tuple[float, float]
"""``(a, b)`` of the McKinley-Feshbach factor ``R = 1 - a s^2 + b s (1 - s)``."""


def _spin_integrals(eta: float, a: float, b: float) -> tuple[float, float]:
    r"""``(N, M)``: integrals of ``R / (y + 2 eta)^2`` and of ``y`` times it, ``y in [0, 2]``.

    With ``c = 2 eta``, ``s = sqrt(y/2)`` and ``U = sqrt(2/c)``, every piece is
    elementary:

    .. math::

        \int_0^2 \frac{dy}{(y+c)^2} = \frac{2}{c(2+c)}, \quad
        \int_0^2 \frac{y\,dy}{(y+c)^2} = \ln\frac{2+c}{c} - \frac{2}{2+c}, \quad
        \int_0^2 \frac{\sqrt{y}\,dy}{(y+c)^2} =
            \frac{\arctan U - U/(1+U^2)}{\sqrt{c}}, \quad\ldots
    """
    c = 2.0 * eta
    u = math.sqrt(2.0 / c)
    atan = math.atan(u)
    log = math.log1p(2.0 / c)
    i0 = 2.0 / (c * (2.0 + c))
    i1 = log - 2.0 / (2.0 + c)
    i2 = 2.0 - 2.0 * c * log + c * c * i0
    j_half = (atan - u / (1.0 + u * u)) / math.sqrt(c)
    j_three_halves = 2.0 * math.sqrt(c) * (u - 1.5 * atan + 0.5 * u / (1.0 + u * u))
    root_half = math.sqrt(0.5)
    norm = i0 + b * root_half * j_half - 0.5 * (a + b) * i1
    moment = i1 + b * root_half * j_three_halves - 0.5 * (a + b) * i2
    return norm, moment


def spin_first_transport_moment(eta: float, a: float, b: float) -> float:
    r"""Closed-form ``G_1 = <1 - mu>`` of screened Rutherford times the spin factor.

    The single-scattering law is
    ``d sigma / d mu ~ R(s) / (1 - mu + 2 eta)^2`` with the McKinley-Feshbach factor
    ``R = 1 - a s^2 + b s (1 - s)``, ``s = sin(theta/2) = sqrt((1 - mu)/2)``;
    ``a = b = 0`` is :func:`first_transport_moment`. McKinley & Feshbach, Phys. Rev.
    74, 1759 (1948), doi:10.1103/PhysRev.74.1759. The ratio of ``N`` and ``M`` in
    :func:`_spin_integrals`; their leading terms are ``1/c`` and ``ln(1/c)``, so the
    quotient loses nothing to cancellation.
    """
    norm, moment = _spin_integrals(eta, a, b)
    return moment / norm


def spin_mean_factor(eta: float, a: float, b: float) -> float:
    """``<R>`` over the spin-free screened-Rutherford law: total spin over spin-free."""
    return _spin_integrals(eta, a, b)[0] / _spin_integrals(eta, 0.0, 0.0)[0]


@lru_cache(maxsize=_SHARED_ETAS)
def _spin_moment_terms(eta: float, l_max: int) -> npt.NDArray[np.float64]:
    r"""``(3, l_max + 1)``: ``int (1 - P_l) d xi`` weighted by ``1``, ``-s^2`` and ``s (1 - s)``.

    The factor ``R = 1 - a s^2 + b s (1 - s)`` is linear in ``(a, b)``, so these three
    ladders at one ``eta`` serve every material. The quadrature of
    :func:`screened_rutherford_moments` (uniform in ``t = ln((xi + eta)/eta)``, ``xi`` the
    spin-free CDF variable). ``1 - P_l`` is summed directly rather than as a
    difference of sums, which keeps ``G_1`` accurate where it is ``1e-8``. Read-only.
    """
    t_max = np.log((1.0 + eta) / eta)
    t = (np.arange(_QUADRATURE_POINTS) + 0.5) * (t_max / _QUADRATURE_POINTS)
    exp_t = np.exp(t)
    xi = eta * (exp_t - 1.0)
    one_minus_mu = 2.0 * eta * (1.0 - xi) / (xi + eta)
    mu = 1.0 - one_minus_mu
    s = np.sqrt(0.5 * one_minus_mu)
    measure = eta * exp_t * (t_max / _QUADRATURE_POINTS)
    weights = np.stack((measure, -measure * s * s, measure * s * (1.0 - s)))

    terms = np.zeros((3, l_max + 1))
    # D_l = 1 - P_l(mu) by its own recurrence in y = 1 - mu, which follows from
    # Bonnet's: D_{l+1} = ((2l+1) y + (2l+1)(1-y) D_l - l D_{l-1}) / (l+1). No
    # cancellation where y is 1e-9 and 1 - P_l would be a difference of ones.
    d_prev = np.zeros_like(mu)
    d_curr = one_minus_mu.copy()
    for ell in range(1, l_max + 1):
        terms[:, ell] = weights @ d_curr
        d_prev, d_curr = (
            d_curr,
            ((2 * ell + 1) * (one_minus_mu + mu * d_curr) - ell * d_prev) / (ell + 1),
        )
    terms.flags.writeable = False
    return terms


def spin_screened_rutherford_moments(eta: float, a: float, b: float, l_max: int) -> np.ndarray:
    r"""Legendre moments ``G_l`` of screened Rutherford times the spin factor.

    The measure of the spin-free law times the density ratio ``R(mu) / <R>``, normalized in
    closed form (:func:`spin_mean_factor`). ``R`` has a square-root edge only at ``mu = 1``,
    where ``s -> 0`` and the term it multiplies vanishes. The integrals are
    :func:`_spin_moment_terms`.
    """
    if eta <= 0.0:
        raise ValueError(f"screening parameter must be positive, got {eta}")
    if l_max < 0:
        raise ValueError(f"l_max must be non-negative, got {l_max}")
    unit, square, edge = _spin_moment_terms(eta, l_max)
    moments: np.ndarray = (unit + a * square + b * edge) / spin_mean_factor(eta, a, b)
    return moments


@dataclass(frozen=True)
class McKinleyFeshbachLaw:
    r"""Screened Rutherford times the McKinley-Feshbach spin factor, for one material.

    Per element the nuclear law is screened Rutherford times

    .. math:: R_Z = 1 - \beta^2 s^2 + \pi\alpha Z\beta\, s(1 - s),
        \qquad s = \sin(\theta/2),

    McKinley & Feshbach's first Born correction to Mott scattering, Phys. Rev. 74,
    1759 (1948), doi:10.1103/PhysRev.74.1759. The atomic electrons keep the
    spin-free unit-charge law, the one their (subthreshold Moller) moment is
    computed with. Under the single compound screening parameter of
    :func:`moliere_screening`, the strength-weighted mixture (``n_i Z_i^2`` with
    ``R_Z``, ``n_i Z_i`` with 1) is exactly one factor

    .. math:: R = 1 - a s^2 + b s(1 - s), \quad a = f\beta^2, \quad
        b = \pi\alpha f \bar Z \beta,

    with ``f = sum n Z^2 / sum n Z (Z + 1)`` and
    ``Zbar = sum n Z^3 / sum n Z^2``: no approximation beyond the factor itself.

    **Stated approximation: the McKinley-Feshbach factor.** First order in
    ``alpha Z``. Against EEDL's elastic angular distributions at 10 and 21.25 MeV it
    holds within 1 % to 90 degrees and 4 % at 150 degrees for H, C and O, and the
    transport moment within 0.5 % (``tests/validation/test_gs_spin_eedl.py``); for Ca
    it is 3-5 % low at 45-90 degrees. It is not Mott scattering for high Z: for
    tungsten EEDL's moment is 1.11-1.26 times screened Rutherford's, the factor's
    1.04-1.05.

    A node of the Goudsmit-Saunderson grid is keyed on ``eta``; the material's own
    energy at that ``eta`` (``moliere_screening`` is monotone in energy) fixes
    ``beta``, so a law's nodes are exact for that material and no other.
    """

    composition: tuple[tuple[int, float], ...]

    @property
    def identity(self) -> str:
        """Cache identity: the composition, exactly as given."""
        return f"mckinley-feshbach:{self.composition!r}"

    def strength(self) -> tuple[float, float]:
        """``(f, Zbar)``: the nuclear share of ``Z(Z+1)`` and its ``Z^3/Z^2`` mean."""
        from pyradmc.data.materials import STANDARD_ATOMIC_WEIGHT

        nuclear = electrons = cubic = 0.0
        for z, fraction in self.composition:
            atoms = fraction / STANDARD_ATOMIC_WEIGHT[z]
            nuclear += atoms * z * z
            electrons += atoms * z
            cubic += atoms * z**3
        return nuclear / (nuclear + electrons), cubic / nuclear

    def energy_at(self, eta: float) -> float:
        """Kinetic energy (MeV) at which this material's Moliere ``eta`` equals ``eta``.

        Bisection in ``ln E`` over 1 eV to 10 TeV, a fixed 200 halvings: monotone,
        deterministic, and exact to the last bit of the bracket.
        """
        lo, hi = math.log(1.0e-6), math.log(1.0e7)
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            if mid in (lo, hi):
                break
            if moliere_screening(self.composition, math.exp(mid)) > eta:
                lo = mid
            else:
                hi = mid
        return math.exp(0.5 * (lo + hi))

    def coefficients(self, eta: float) -> SpinCoefficients:
        """Return ``(a, b)`` of the factor at this material's energy for ``eta``."""
        energy = self.energy_at(eta)
        beta = math.sqrt(energy * (energy + 2.0 * _ELECTRON_MASS_MEV)) / (
            energy + _ELECTRON_MASS_MEV
        )
        share, z_bar = self.strength()
        return share * beta * beta, math.pi * _FINE_STRUCTURE * share * z_bar * beta


def gs_cumulative(lam: float, moments: np.ndarray, mu: np.ndarray) -> np.ndarray:
    r"""Cumulative GS angular distribution ``F(mu)`` over a path of ``lam`` MFPs.

    Integrating the GS series term by term with
    ``\int_{-1}^{x} P_\ell = (P_{\ell+1}(x) - P_{\ell-1}(x))/(2\ell+1)`` collapses
    the ``(2\ell+1)/2`` weights exactly:

    .. math::

        F(x) = \frac{1 + x}{2}
             + \frac{1}{2} \sum_{\ell \ge 1} e^{-\Lambda G_\ell}
               \bigl(P_{\ell+1}(x) - P_{\ell-1}(x)\bigr).

    The ``l = 0`` term is the isotropic ``(1 + x)/2`` and is kept in closed form.

    **The unscattered delta is removed before the series is summed.** A fraction
    ``e^{-Lambda}`` of electrons cross the step without a single elastic
    collision, so the distribution carries a delta at ``mu = 1`` of exactly that
    weight. A Legendre series cannot represent a delta: truncating one that
    contains it does not converge, it rings, and the reconstructed density is
    wrong by an amount that grows as the step shortens — measured at 11 times the
    intended second moment at ``Lambda`` of order one, which real
    boundary-truncated substeps reach. Since ``delta(mu - 1)`` has coefficients
    ``(2l+1)/2``, subtracting it leaves smooth coefficients
    ``e^{-Lambda G_l} - e^{-Lambda}`` that genuinely decay (``G_l -> 1``, so the
    difference vanishes). The delta is added back as the jump to 1 at ``mu = 1``,
    where inversion turns it into the flat forward region of the sampling table —
    so it costs no branch and no extra variate at sampling time.

    Returns a CDF clamped to ``[0, 1]`` and forced non-decreasing: a truncated
    Legendre series rings slightly at the forward peak, and an inverter handed a
    non-monotone CDF produces a silently wrong angular distribution rather than
    an error. The clamp is a numerical guard on a converged series, not a
    physics approximation — the residual it removes is at the truncation level
    (:data:`_SERIES_CUTOFF`), which the monotonicity test pins.
    """
    unscattered = math.exp(-lam)
    # Truncate on the *smooth* coefficient, which is the one being summed.
    coefficients = np.exp(-lam * np.asarray(moments, dtype=np.float64)) - unscattered
    significant = np.flatnonzero(np.abs(coefficients) > _SERIES_CUTOFF)
    l_max = int(significant[-1]) if significant.size else 0

    mu = np.asarray(mu, dtype=np.float64)
    cdf = (1.0 - unscattered) * 0.5 * (1.0 + mu)
    if l_max >= 1:
        # P_{l-1} and P_{l+1} by upward recurrence: eval_legendre per order would
        # re-derive the whole ladder each time.
        p_prev = np.ones_like(mu)  # P_0
        p_curr = mu.copy()  # P_1
        p_next = 1.5 * mu * p_curr - 0.5 * p_prev  # P_2
        for ell in range(1, l_max + 1):
            cdf += 0.5 * coefficients[ell] * (p_next - p_prev)
            p_prev, p_curr = p_curr, p_next
            n = ell + 1
            p_next = ((2 * n + 1) * mu * p_curr - n * p_prev) / (n + 1)

    np.clip(cdf, 0.0, 1.0, out=cdf)
    np.maximum.accumulate(cdf, out=cdf)
    cdf[0] = 0.0
    cdf[-1] = 1.0
    return cdf


_SERIES_MIN_LAMBDA: float = 300.0
"""Elastic path count below which the legacy table is built by composition, not the series.

The Goudsmit-Saunderson *moments* are exact at every ``Lambda``, but reconstructing
the *density* from them is a Legendre expansion, and that expansion cannot resolve
the near-forward structure of a lightly-scattered distribution. Measured departure
of the reconstructed ``2(1 - <cos>)`` from its exact value ``2(1 - e^{-Lambda G_1})``:
1.005 at ``Lambda = 300``, **1.80 at 20, and 14.6 at 1.4** — and raising the
Legendre order from 1024 to 4096 does not move it, so this is a representation
limit, not truncation. Real substeps reach that regime routinely: measured over
100842 substeps of a slab transport, 20 percent had ``Lambda < 50`` and 5 percent
``Lambda < 20``, because a substep truncated at a voxel face is far shorter than
the energy-limited one.

**This split governs the remaining legacy construction** (see
:func:`uses_planar_construction`). It is also the ``Lambda`` at which the planar
switch tests the series for a node below it: a screening at which the 1024-order
series is not converged even at ``Lambda = 300`` has no trustworthy series to
validate the composition against, and there the composition itself loses the
single-scattering tail (raw first moment 0.54 to 0.62 of exact at 200 MeV,
2026-12-07). Unconverged nodes use the planar construction. Bounded clinical
composition also uses it up to theta2 0.03.
"""

_MC_TABLE_SAMPLES: int = 1 << 18
"""Composed deflections per Monte-Carlo-built table."""

_MC_TABLE_SEED: int = 20260720
"""Fixed seed for Monte-Carlo table construction.

The tables are *data*, not samples: a given (eta, Lambda) bin must yield the same
table on every run, or the transport stops being reproducible for a given seed
(AGENTS.md 2.3). Build-time statistical noise is therefore a fixed, testable
property of the table rather than a source of run-to-run variation."""


def _compose(cos_a: np.ndarray, cos_b: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    r"""Compose two independent deflections into a net polar cosine.

    Only the *polar* angle is tracked. By azimuthal symmetry the second
    deflection's azimuth relative to the first is uniform, so the net angle
    follows the spherical law of cosines

    .. math::

        \cos\theta = \cos\theta_a \cos\theta_b
                   + \sin\theta_a \sin\theta_b \cos\varphi ,

    which is exact and needs no direction vector.
    """
    sin_a = np.sqrt(np.maximum(0.0, 1.0 - cos_a * cos_a))
    sin_b = np.sqrt(np.maximum(0.0, 1.0 - cos_b * cos_b))
    phi = rng.uniform(0.0, 2.0 * np.pi, size=cos_a.size)
    composed: np.ndarray = np.clip(cos_a * cos_b + sin_a * sin_b * np.cos(phi), -1.0, 1.0)
    return composed


def _single_scatter_cosines(
    eta: float, k: int, rng: np.random.Generator, spin: SpinCoefficients | None
) -> np.ndarray:
    """``k`` single-scatter cosines from screened Rutherford, times the spin factor if given.

    The spin law is drawn by thinning: a screened-Rutherford candidate is kept with
    probability ``R(s) / R_max``, ``R_max = 1 + b^2 / (4 (a + b))`` the factor's
    maximum on ``s in [0, 1]``; a rejected lane draws again. Exact, and with
    ``spin=None`` the draw is the spin-free one, uniform for uniform.
    """
    xi = rng.random(k)
    inverse = xi / (2.0 * eta * (1.0 + eta)) + 1.0 / (2.0 + 2.0 * eta)
    single: np.ndarray = 1.0 + 2.0 * eta - 1.0 / inverse
    if spin is None:
        return single
    a, b = spin
    r_max = 1.0 + b * b / (4.0 * (a + b)) if a + b > 0.0 else 1.0
    pending = np.ones(k, dtype=bool)
    while True:
        lanes = np.flatnonzero(pending)
        s = np.sqrt(eta * (1.0 - xi[lanes]) / (xi[lanes] + eta))
        keep = rng.random(lanes.size) * r_max < 1.0 - a * s * s + b * s * (1.0 - s)
        pending[lanes[keep]] = False
        if not pending.any():
            return single
        lanes = np.flatnonzero(pending)
        xi[lanes] = rng.random(lanes.size)
        inverse = xi[lanes] / (2.0 * eta * (1.0 + eta)) + 1.0 / (2.0 + 2.0 * eta)
        single[lanes] = 1.0 + 2.0 * eta - 1.0 / inverse


def _mc_gs_cosines(
    eta: float,
    lam: float,
    n: int,
    rng: np.random.Generator,
    spin: SpinCoefficients | None = None,
) -> np.ndarray:
    r"""Sample net deflection cosines by explicit composition of single scatters.

    This is the *definition* of the Goudsmit-Saunderson distribution — a Poisson
    number of elastic collisions, composed — so it is exact wherever the
    Legendre reconstruction is not, and needs no series to converge.

    Composition is done by **repeated self-convolution** rather than one scatter
    at a time. A Poisson process splits, ``Poisson(2 Lambda) = Poisson(Lambda) +
    Poisson(Lambda)``, so a sample for ``Lambda`` composed with an independent
    sample for ``Lambda`` is a sample for ``2 Lambda``. Starting from
    ``Lambda_0 <= 1`` and doubling costs ``log2(Lambda)`` passes instead of
    ``Lambda`` — about ten rather than eight hundred at the step lengths this
    engine takes. The independent partner is a random permutation of the same
    sample: a random matching, exact in the marginals, and the residual pairing
    correlation is checked by validating this construction against the series in
    the regime where the series is trustworthy.

    **Known limitation of the retained legacy composition.** The
    doubling replicates each of the ``n Lambda_0`` base scatters ``2^k`` times,
    so a single-scattering tail event rarer than about ``1/n`` per base sample is
    either absent or replicated into ``2^k`` outputs. The tail carries a share
    ``2 / (ln(1/eta) - 1)`` of ``<1 - cos>`` per e-fold of angle, so the sample's
    first moment is a heavy-tailed random variable: measured 0.69 to 1.12 of
    exact at clinical screening (``eta`` 4.5e-7 to 2.9e-8) and 0.54 to 0.62 at
    200 MeV. The unit-mean normalization of :func:`gs_scaled_deflection_table`
    turns that into a core-width error of the same size, node by node: the
    median scaled deflection at 20 MeV and ``Lambda = 100`` is 0.341 against
    0.272 by explicit composition. The VHEE and bounded clinical nodes now bypass
    this construction (uses_planar_construction); wider-angle composition still
    retains it. The raw algorithm and its fixed seed remain unchanged.
    """
    doublings = max(0, math.ceil(math.log2(lam)) if lam > 1.0 else 0)
    lam_0 = lam / (2.0**doublings)

    # Base: a genuinely Poisson number of scatters, mean <= 1.
    counts = rng.poisson(lam_0, size=n)
    cos_acc = np.ones(n)
    for step in range(int(counts.max()) if counts.size else 0):
        active = counts > step
        k = int(active.sum())
        if k == 0:
            break
        # Vectorized over the active lanes; the scalar form is the same algebra.
        single = _single_scatter_cosines(eta, k, rng, spin)
        cos_acc[active] = _compose(cos_acc[active], single, rng)

    for _ in range(doublings):
        cos_acc = _compose(cos_acc, rng.permutation(cos_acc), rng)
    return cos_acc


_MOMENT_L_MAX: int = 1024
"""Legendre orders computed per screening parameter.

Fixed rather than adaptive because the moments are cached per ``eta`` while the
series truncation is chosen per *step* from the damping. At clinical screening
(``eta`` above about 2.5e-8, kinetic energies below about 25 to 30 MeV in tissue)
it is generous: every node from :data:`_SERIES_MIN_LAMBDA` up is converged well
inside it. **At VHEE screening it is not.** A node's distribution has angular width
about ``sqrt(Lambda eta)``, so the orders it needs grow as ``1/sqrt(eta)``: at
200 MeV in water (``eta`` 4.7e-10) the damping ``exp(-Lambda G_1024)`` is still
0.15 at ``Lambda`` of 520, and 4096 orders are needed. Raising this constant does
not fix that regime (the order would have to reach 3e4 at 1 GeV, and the
self-convolution below 300 fails there too); nodes whose series this order does not
converge are built by the planar construction instead (:func:`uses_planar_construction`).
"""

_moment_cache: dict[float, np.ndarray] = {}


def cached_moments(eta: float) -> np.ndarray:
    """Legendre moments for ``eta``, memoized across table builds.

    The moments depend only on the screening parameter, while the tables that
    consume them are keyed on screening *and* step length; caching here keeps
    the expensive quadrature from being repeated across every step-length bin of
    the same material and energy.
    """
    moments = _moment_cache.get(eta)
    if moments is None:
        moments = screened_rutherford_moments(eta, l_max=_MOMENT_L_MAX)
        _moment_cache[eta] = moments
    return moments


_spin_moment_cache: dict[tuple[float, float, float], np.ndarray] = {}


def law_moments(eta: float, spin: SpinCoefficients | None) -> np.ndarray:
    """Legendre moments to the shared order for either single-scattering law, memoized."""
    if spin is None:
        return cached_moments(eta)
    key = (eta, *spin)
    moments = _spin_moment_cache.get(key)
    if moments is None:
        moments = spin_screened_rutherford_moments(eta, spin[0], spin[1], l_max=_MOMENT_L_MAX)
        _spin_moment_cache[key] = moments
    return moments


def law_first_transport_moment(eta: float, spin: SpinCoefficients | None) -> float:
    """Closed-form ``G_1`` of either law: the anchor ``Lambda = <theta^2> / (2 G_1)``."""
    if spin is None:
        return first_transport_moment(eta)
    return spin_first_transport_moment(eta, spin[0], spin[1])


# -- the planar construction (VHEE and bounded clinical composition) --------------
#
# Where the 1024-order series is not converged, a node's deflections are small:
# convergence fails exactly when exp(-Lambda G_1024) is not negligible, which bounds
# <theta^2> below about 4e-4 (measured over eta from 2.5e-8 down to the 1 GeV value
# 1.9e-11). There the multiple-scattering law is computed in the small-angle
# (planar) form, exactly for the screened-Rutherford single-scattering law.

_CLINICAL_PLANAR_THETA2_MAX: float = 0.03
"""Accuracy-defining clinical composition boundary (maintainer, 2026-12-10).

Only Lambda < _SERIES_MIN_LAMBDA qualifies. The leading raw first-moment
curvature error is theta2/4, at most 0.75%; measured normalized median/p90/p99
errors against the converged spherical series are below 0.5% at the boundary.
See docs/decisions.md, "Clinical-screening GS nodes, 2026-12-10".
"""

_PLANAR_LOG_STEP: float = 0.005
"""Grid step in ``ln x`` of the planar construction's Hankel transform and CDF, the same at
every node.

``x`` is the deflection in units of the screening angle. The transform is spectrally
accurate on this grid (absolute error 1e-15 against closed-form pairs, unchanged at
half the step), and a CDF taken linear in ``1 - mu`` between nodes ``e^{0.01}`` apart
in ``1 - mu`` integrates a ``(1 - mu)^-2`` tail to ``0.01^2 / 6`` relative."""

_PLANAR_Q_MIN: float = 1.0e-9
"""Lower edge the transform window in ``q`` has to reach, times ``beta`` (see
:func:`_planar_cumulative`; the common grid goes lower): the subtracted integrand is
``O(Lambda q^2)`` there, below 1e-18. It also sets the largest ``x`` computed,
``beta / 1e-9``, beyond the backscatter limit ``1 / sqrt(eta)`` for every screening
parameter above 1e-18."""

_PLANAR_Q_MAX: float = 1.0e3
"""Upper edge of the transform window in ``q``: the integrand decays as ``e^{-q}``
and is below 1e-300 there. It also sets the smallest ``x`` computed, 1e-3, below
which the CDF is continued as linear in ``x^2`` to the unscattered point."""


def _one_minus_unit_chi(q: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    r"""``1 - q K_1(q)``: one minus the planar screened-Rutherford characteristic function.

    For a single scatter with planar density ``(1/pi) (1 + x^2)^-2`` (``x`` the
    deflection in units of the screening angle), the two-dimensional Fourier
    transform is ``chi(q) = q K_1(q)``. Below ``q = 2`` the difference from 1 is
    summed from the ascending series of ``K_1`` (Abramowitz & Stegun 9.6.11),

    .. math::

        1 - qK_1(q) = \sum_{k \ge 0} \frac{(q^2/4)^{k+1}}{k!\,(k+1)!}
                      \bigl[\psi(k+1) + \psi(k+2) - 2\ln(q/2)\bigr],

    because ``1 - q K_1(q)`` evaluated directly cancels to nothing at the
    ``q ~ 1e-6`` where the tail of the multiple-scattering law is decided.
    """
    from scipy.special import digamma, k1

    q = np.asarray(q, dtype=np.float64)
    out = np.empty_like(q)
    small = q < 2.0
    qs = q[small]
    z = 0.25 * qs * qs
    log_half = np.log(0.5 * qs)
    total = np.zeros_like(qs)
    term = z.copy()
    for k in range(30):  # (q^2/4)^k / (k! (k+1)!) < 1e-60 by k = 30 for q < 2
        total += term * (digamma(k + 1) + digamma(k + 2) - 2.0 * log_half)
        term = term * z / ((k + 1) * (k + 2))
    out[small] = total
    q_large = q[~small]
    out[~small] = 1.0 - q_large * k1(q_large)
    return out


_INTEGRAL_J0_SWITCH: float = 40.0
"""Above this the asymptotic series of :func:`_integral_j0` is below 1e-15 off."""


_J0_SINES = np.sin((np.arange(32) + 0.5) * (0.5 * math.pi / 32))
"""``sin theta`` at 32 midpoints of a quarter turn, for :func:`_integral_j0`."""


def _integral_j0(z: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    r"""Return ``int_0^z J_0(u) du`` within 1e-14.

    Up to ``z = 40`` from Bessel's integral,
    ``(2 / pi) int_0^{pi/2} sin(z sin t) / sin t dt``, by the midpoint rule: the integrand
    is analytic and periodic, so 32 equal weights are exact to rounding. Gauss-Legendre
    nodes are not: NumPy 2.2's 100-point rule is 1e-13 off. Neither closed form SciPy
    offers will do: ``itj0y0`` returned values of order 1e10 above ``z = 20`` in
    SciPy 1.13 to 1.16, and ``struve(0, z)`` of SciPy 1.17 is off by 1e-12 for ``z`` in 25
    to 29 and NaN within 1e-6 (relative) of ``z = 25.765358``.

    Above it ``1 - int_z^inf J_0 = 1 - J_1 A - J_0 B`` with ``A = sum_k a_k z^{-2k}``,
    ``B = sum_k b_k z^{-(2k+1)}``. Differentiating gives ``a_0 = -1``,
    ``b_k = -(2k + 1) a_k``, ``a_{k+1} = (2k + 1) b_k``.
    """
    from scipy.special import j0, j1

    out = np.empty_like(z)
    small = z <= _INTEGRAL_J0_SWITCH
    out[small] = np.mean(np.sin(z[small][:, None] * _J0_SINES) / _J0_SINES, axis=1)
    zl = z[~small]
    inverse = 1.0 / zl
    power = np.ones_like(zl)
    coefficient = -1.0
    sum_a = np.zeros_like(zl)
    sum_b = np.zeros_like(zl)
    for k in range(12):
        sum_a += coefficient * power
        coefficient *= -(2 * k + 1)
        sum_b += coefficient * power * inverse
        coefficient *= 2 * k + 1
        power = power * inverse * inverse
    out[~small] = 1.0 - (j1(zl) * sum_a + j0(zl) * sum_b)
    return out


def _bessel_f1(z: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    r"""Return ``int_0^z (1 - J_0(u)) / u^2 du``, series below ``z = 0.01``.

    Closed form ``-(1 - J_0(z))/z + int_0^z J_0 - J_1(z)``.
    """
    from scipy.special import j0, j1

    out = np.empty_like(z)
    small = z < 1.0e-2
    zs = z[small]
    total = np.zeros_like(zs)
    for k in range(1, 8):
        total -= (-1.0) ** k * zs ** (2 * k - 1) / (4.0**k * math.factorial(k) ** 2 * (2 * k - 1))
    out[small] = total
    zl = z[~small]
    out[~small] = -(1.0 - j0(zl)) / zl + _integral_j0(zl) - j1(zl)
    return out


def _bessel_f2(z: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """``int_0^z (1 - J_0(u)) / u du`` (Zhang & Jin's ``it2j0y0``)."""
    from scipy.special import it2j0y0

    out: npt.NDArray[np.float64] = it2j0y0(z)[0]
    return out


def _bessel_g3(z: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    r"""``int_z^inf (1 - J_0(u)) / u^3 du = (1-J_0)/(2z^2) + (E_0(z) + J_1(z)/z)/4``.

    ``E_0(z) = int_z^inf J_0(u)/u du = F_2(z) - ln(z/2) - gamma``, by parts twice.
    """
    from scipy.special import j0, j1

    e0 = _bessel_f2(z) - np.log(0.5 * z) - np.euler_gamma
    out: npt.NDArray[np.float64] = (1.0 - j0(z)) / (2.0 * z * z) + 0.25 * (e0 + j1(z) / z)
    return out


def _log_k0_subtracted(q: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    r"""``int_0^inf (1 - J_0(qx)) / (x (1 + x^2)) dx = ln(q/2) + gamma + K_0(q)``.

    From ``int_0^inf J_1(qx)/(1 + x^2) dx = 1/q - K_1(q)``, integrated in ``q``.
    Below ``q = 1/2`` the ascending series of ``K_0`` (Abramowitz & Stegun 9.6.13)
    cancels the logarithm term by term.
    """
    from scipy.special import k0

    out = np.empty_like(q)
    small = q < 0.5
    qs = q[small]
    z = 0.25 * qs * qs
    log_term = np.log(0.5 * qs) + np.euler_gamma
    one_minus_i0 = np.zeros_like(qs)
    series = np.zeros_like(qs)
    term = np.ones_like(qs)
    harmonic = 0.0
    for k in range(1, 25):  # (q^2/4)^k/(k!)^2 < 1e-40 by k = 25 for q < 1/2
        term = term * z / (k * k)
        harmonic += 1.0 / k
        one_minus_i0 -= term
        series += term * harmonic
    out[small] = log_term * one_minus_i0 + series
    ql = q[~small]
    out[~small] = np.log(0.5 * ql) + np.euler_gamma + k0(ql)
    return out


_P1_NODES, _P1_WEIGHTS = np.polynomial.legendre.leggauss(24)
_P1_EDGES = np.concatenate(([0.0], np.geomspace(1.0e-14, 0.5 * math.pi, 50)))


def _hankel_p1_quadrature(q: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    r"""Return ``P_1(q) = int_0^inf x^2 / (1 + x^2)^2 (1 - J_0(qx)) dx`` by quadrature.

    With ``J_0(z) = (2/pi) int_0^{pi/2} cos(z sin psi) d psi`` and the cosine
    transform ``int_0^inf x^2 cos(kx) / (1 + x^2)^2 dx = (pi/4)(1 - k) e^{-k}``,

    .. math:: P_1(q) = \frac12 \int_0^{\pi/2}
        \bigl[1 - (1 - k) e^{-k}\bigr]_{k = q \sin\psi} d\psi,

    a smooth positive integrand, summed by Gauss-Legendre on panels geometric in
    ``psi`` (the integrand turns over at ``psi ~ 1/q``). 1200 points per ``q``:
    :func:`_hankel_q_minus_p1` uses it only where neither series serves.
    """
    total = np.zeros_like(q)
    for lo, hi in itertools.pairwise(_P1_EDGES):
        psi = 0.5 * (hi - lo) * _P1_NODES + 0.5 * (hi + lo)
        k = q[:, None] * np.sin(psi)[None, :]
        total += (-np.expm1(-k) + k * np.exp(-k)) @ (0.5 * (hi - lo) * _P1_WEIGHTS)
    out: npt.NDArray[np.float64] = 0.5 * total
    return out


_P1_SERIES_MAX: float = 0.5
_P1_CLOSED_MAX: float = 8.0
_P1_ASYMPTOTIC_MIN: float = 40.0
_P1_ASYMPTOTIC = np.array(
    [m * math.comb(2 * m, m) * math.factorial(2 * m) / 4.0**m for m in range(1, 15)]
)
"""``m a_m`` of ``P_1 = pi/4 + sum_m m a_m q^-(2m+1)``, ``a_m = C(2m, m) (2m)! / 4^m``."""


def _hankel_q_minus_p1(q: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    r"""Return ``q - P_1(q)`` (:func:`_hankel_p1_quadrature`), without its cancellation.

    With ``A = int_0^{pi/2} e^{-q sin psi} d psi = (pi/2)(I_0 - L_0)`` and
    ``B = -A' = 1 - (pi/2)(I_1 - L_1)`` (modified Bessel and Struve functions),
    ``P_1 = (pi/2 - A + q B)/2``, and the constant and linear terms of the power
    series cancel exactly:

    .. math:: q - P_1 = \frac{\pi}{4} \sum_{j \ge 1}
        \Bigl[\frac{(2j+1) z^{2j}}{(j!)^2}
        - \frac{(2j+2) z^{2j+1}}{\Gamma(j+3/2)^2}\Bigr], \qquad z = q/2,

    ``3 pi q^2/16 - 2 q^3/9 + ...``, summed to ``q = 1/2``. From there to ``q = 8``
    the same expression in closed form, ``(pi/4)(I_0 - L_0 + q (I_1 - L_1) - 1) +
    q/2``: its cancellation costs at most 1e-13 there (``I_0(8) = 427``). Above
    ``q = 40`` the Laplace expansion of ``A`` at ``sin psi = 0`` (the other end
    adds ``O(e^{-q})``) gives ``P_1 = pi/4 + sum_m m a_m q^{-(2m+1)}``, its
    fourteenth term below 1e-17. Between 8 and 40, the quadrature. Agrees with the
    quadrature to 1e-12 relative; every branch is a few vectorized calls, so the
    planar spin nodes keep scaling across the grid's build threads.
    """
    from scipy.special import gamma, iv, modstruve

    out = np.empty_like(q)
    small = q <= _P1_SERIES_MAX
    closed = (q > _P1_SERIES_MAX) & (q <= _P1_CLOSED_MAX)
    large = q >= _P1_ASYMPTOTIC_MIN
    middle = ~(small | closed | large)

    z = 0.5 * q[small]
    z2 = z * z
    even = z2.copy()  # z^(2j) / (j!)^2 at j = 1
    odd = z2 * z / gamma(2.5) ** 2  # z^(2j+1) / Gamma(j + 3/2)^2 at j = 1
    total = np.zeros_like(z)
    for j in range(1, 13):  # term 13 below 1e-29 of the first for z <= 1/4
        total += (2 * j + 1) * even - (2 * j + 2) * odd
        even = even * z2 / (j + 1) ** 2
        odd = odd * z2 / (j + 1.5) ** 2
    out[small] = 0.25 * math.pi * total

    qc = q[closed]
    bessel_struve = iv(0, qc) - modstruve(0, qc) + qc * (iv(1, qc) - modstruve(1, qc))
    out[closed] = 0.25 * math.pi * (bessel_struve - 1.0) + 0.5 * qc

    ql = q[large]
    inverse_square = 1.0 / (ql * ql)
    power = 1.0 / ql
    tail = np.zeros_like(ql)
    for coefficient in _P1_ASYMPTOTIC:
        power = power * inverse_square
        tail += coefficient * power
    out[large] = ql - 0.25 * math.pi - tail

    out[middle] = q[middle] - _hankel_p1_quadrature(q[middle])
    return out


def _planar_spin_integrals(
    q: npt.NDArray[np.float64], eta: float
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """``I_2``, ``I_3`` of :func:`_planar_spin_correction` and ``G_3(q x_m)``; no material."""
    qx = q / math.sqrt(eta)
    g3 = _bessel_g3(qx)
    i2 = q * _bessel_f1(qx) - _hankel_q_minus_p1(q)
    i3 = _bessel_f2(qx) - _log_k0_subtracted(q) - 0.5 * _one_minus_unit_chi(q) + 2.0 * q * q * g3
    return i2, i3, g3


def _planar_spin_correction(
    q: npt.NDArray[np.float64], eta: float, a: float, b: float
) -> npt.NDArray[np.float64]:
    r"""``C(q)``: the spin factor's addition to ``1 - chi(q)`` of one planar scatter.

    In the chord variable ``x = sin(theta/2)/sqrt(eta)`` the single-scatter law on
    the disk ``x <= x_m = 1/sqrt(eta)`` (180 degrees) is ``(1/pi)(1+x^2)^-2 R(x)``,
    and ``R - 1 = c_1 x - c_2 x^2`` with ``c_1 = b sqrt(eta)``,
    ``c_2 = (a + b) eta``. Its contribution to the planar ``1 - chi`` is

    .. math::

        C(q) = \int_0^{x_m} \frac{2x\,(R - 1)}{(1+x^2)^2}\,(1 - J_0(qx))\,dx
             = 2c_1 I_2(q) - 2c_2 I_3(q),

    reduced with ``x^2/(1+x^2)^2 = x^{-2} - (2x^2+1)/(x^2(1+x^2)^2)`` and
    ``x^3/(1+x^2)^2 = x^{-1} - (1+x^2)^{-1}x^{-1} - x(1+x^2)^{-2}`` to the
    non-oscillatory ``P_1`` (:func:`_hankel_q_minus_p1`), the Bessel integrals
    :func:`_bessel_f1`, :func:`_bessel_f2`, :func:`_bessel_g3`, and the closed forms
    :func:`_log_k0_subtracted` and ``1 - q K_1(q)``:

    .. math::

        I_2 = q F_1(q x_m) - (q - P_1(q)), \qquad
        I_3 = F_2(q x_m) - D(q) - \tfrac12 (1 - qK_1(q)) + 2q^2 G_3(q x_m).

    (:func:`_planar_spin_integrals`).
    The parts beyond ``x_m`` are kept to ``x^-3`` (the leading term of each tail);
    what is dropped is relative ``O(eta)`` of ``C``, pinned against direct
    quadrature in ``tests/unit/test_gs_spin_factor.py``.

    This is the correction on the disk alone, which ends in a jump: ``R - 1 = -a``
    at 180 degrees. :func:`_planar_cumulative` continues it past the disk (see
    there); the continuation is :func:`_planar_spin_continuation`.
    """
    i2, i3, _ = _planar_spin_integrals(q, eta)
    c1 = b * math.sqrt(eta)
    c2 = (a + b) * eta
    out: npt.NDArray[np.float64] = 2.0 * c1 * i2 - 2.0 * c2 * i3
    return out


def _planar_spin_continuation(
    q: npt.NDArray[np.float64], eta: float, a: float
) -> npt.NDArray[np.float64]:
    r"""Return the continuation of the spin correction past the disk.

    ``-a int_{x_m}^inf 2x/(1+x^2)^2 (1 - J_0(qx)) dx = -2a q^2 G_3(q x_m) + O(a eta^2)``:
    the spin factor held at its 180-degree value ``1 - a`` beyond the disk. Its
    density meets the disk's at ``x_m``, so the jump that would ring through the
    transform as ``J_1(q x_m)`` (undersampled where ``q x_m`` reaches 1e3, and
    measured as a 1e-4 error in the first moment) leaves only a kink.
    """
    out: npt.NDArray[np.float64] = -2.0 * a * q * q * _bessel_g3(q / math.sqrt(eta))
    return out


def _planar_grid_size(beta: float) -> int:
    """Nodes of the common ``q`` grid a planar node of width ``beta`` needs, a power of two.

    The grid ends at :data:`_PLANAR_Q_MAX` and has to start at or below
    ``_PLANAR_Q_MIN / beta``.
    """
    span = math.log(_PLANAR_Q_MAX) - math.log(_PLANAR_Q_MIN / beta)
    return 1 << math.ceil(math.log2(span / _PLANAR_LOG_STEP))


@lru_cache(maxsize=4)
def _planar_q_grid(n: int) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """``q`` at ``n`` log-midpoints below :data:`_PLANAR_Q_MAX`, and ``1 - q K_1(q)`` there.

    One grid for every node, whatever its ``eta`` and ``Lambda``, so that what depends on
    ``q`` and ``eta`` alone is computed once. Read-only.
    """
    s_max = math.log(_PLANAR_Q_MAX)
    q = np.exp(s_max - (n - np.arange(n) - 0.5) * _PLANAR_LOG_STEP)
    unit = _one_minus_unit_chi(q)
    q.flags.writeable = unit.flags.writeable = False
    return q, unit


@lru_cache(maxsize=_SHARED_ETAS)
def _planar_spin_terms(
    eta: float, n: int
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Return what multiplies ``a`` and ``b`` in the spin correction plus its continuation.

    :func:`_planar_spin_correction` and :func:`_planar_spin_continuation` are linear in
    ``(a, b)``; these coefficients on :func:`_planar_q_grid` serve every step length and
    material at one ``eta``. Evaluating them is thirty times a node's other work. Read-only.
    """
    q, _ = _planar_q_grid(n)
    i2, i3, g3 = _planar_spin_integrals(q, eta)
    term_a = -2.0 * eta * i3 - 2.0 * q * q * g3
    term_b = 2.0 * math.sqrt(eta) * i2 - 2.0 * eta * i3
    term_a.flags.writeable = term_b.flags.writeable = False
    return term_a, term_b


@lru_cache(maxsize=8)
def _hankel_phase(n: int, delta: float) -> npt.NDArray[np.complex128]:
    """Conjugate Fourier phase of the kernel ``e^t J_1(e^t)``, zero-padded period ``2 n``."""
    from scipy.special import loggamma

    w = (2.0 * np.pi * np.fft.rfftfreq(2 * n, d=delta)).astype(np.complex128)
    phase: npt.NDArray[np.complex128] = np.conj(
        np.exp(-1j * w * math.log(2.0) + loggamma(1.0 - 0.5j * w) - loggamma(1.0 + 0.5j * w))
    )
    phase.flags.writeable = False
    return phase


def _hankel_exceedance_samples(h: npt.NDArray[np.float64], delta: float) -> npt.NDArray[np.float64]:
    """:func:`_hankel_exceedance_transform` of samples ``delta`` apart in ``ln q``."""
    n = h.size
    # T(r_m) at r_m = -s_m is a circular correlation, conj(K^) H^ transformed back:
    # the phases of the window's origin cancel between the two transforms.
    t = np.fft.irfft(_hankel_phase(n, delta) * np.fft.rfft(h, 2 * n), 2 * n)[:n]
    out: npt.NDArray[np.float64] = t[::-1]
    return out


def _hankel_exceedance_transform(
    h: Callable[[npt.NDArray[np.float64]], npt.NDArray[np.float64]],
    s_min: float,
    s_max: float,
    n: int,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    r"""``T[h](x) = \int_0^\infty x J_1(q x) h(q) dq`` on a logarithmic grid.

    The transform taking ``1 - phi(q)``, for ``phi`` the characteristic function
    of a planar isotropic distribution, to its exceedance ``P(|X| > x)``.
    Computed by the logarithmic FFT (Talman, J. Comput. Phys. 29, 35 (1978),
    doi:10.1016/0021-9991(78)90107-9; Hamilton, MNRAS 312, 257 (2000),
    doi:10.1046/j.1365-8711.2000.03071.x): with ``q = e^s`` and ``x = e^r`` it is
    the correlation ``T(r) = \int K(r + s) h(e^s) ds`` with ``K(t) = e^t J_1(e^t)``,
    whose Fourier transform is exactly the phase
    ``2^{-i w} Gamma(1 - i w/2) / Gamma(1 + i w/2)``. So the only discretization
    is the sampling of ``h`` itself, which is spectrally accurate when ``h`` is
    smooth in ``s`` and negligible at both window edges; the output is then
    accurate in absolute terms to the double-precision floor, including the
    ``x^-2`` tails that a direct oscillatory quadrature at large ``x`` cannot reach.

    ``h`` is sampled at ``n`` midpoints of ``[s_min, s_max]``; the result is at
    ``x = e^{-s}`` for the same nodes, ascending. ``T`` must itself be negligible
    ``n`` nodes beyond either window edge, since the correlation is circular over
    the zero-padded period.
    """
    delta = (s_max - s_min) / n
    s = s_min + (np.arange(n) + 0.5) * delta
    return np.exp(-s)[::-1], _hankel_exceedance_samples(h(np.exp(s)), delta)


def _planar_cumulative(
    eta: float, lam: float, spin: SpinCoefficients | None = None
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    r"""Planar Goudsmit-Saunderson CDF over a path of ``lam`` elastic mean free paths.

    Returns ``(y, F)``: ``y = 1 - mu`` ascending from 0 to 2 and ``F(y)`` the
    probability of a deflection with ``1 - mu' <= y``, to be read as linear in
    ``y`` between nodes. The first two nodes are ``(0, 0)`` and ``(0, F_0)``:
    the unscattered fraction ``e^{-Lambda}`` is a point mass at ``mu = 1``.

    **Stated approximation: planar composition.** Each screened-Rutherford scatter
    is represented by its chord ``v = 2 sin(theta/2)``, for which
    ``1 - mu = v^2/2`` *exactly*, and the law in ``x = v / (2 sqrt(eta))`` is
    exactly the planar ``(1/pi)(1 + x^2)^{-2}`` on ``x <= 1/sqrt(eta)``
    (180 degrees). The approximation is to add the chords of successive scatters
    as vectors in one tangent plane rather than on the sphere, which is the
    small-angle limit of Goudsmit-Saunderson theory (Moliere, Z. Naturforsch. 3a,
    78 (1948); with the exact screened-Rutherford transform, as in Bethe, Phys.
    Rev. 89, 1256 (1953), doi:10.1103/PhysRev.89.1256). Its error is relative
    ``O(<theta^2>)``: the first moment comes out ``Lambda G_1`` instead of
    ``1 - e^{-Lambda G_1}`` (``<theta^2>/4`` high, renormalized away by the
    table) and the bin means agree with the converged exact series within
    1.3e-5 at 200 MeV and 9e-5 at ``eta`` 2e-8 and ``Lambda`` 300 (the largest
    ``<theta^2>`` this construction is used for, 4e-4). Composing in the plane
    also lets a sum of chords pass 180 degrees, with probability of order
    ``Lambda eta``; the law below is that of the composition conditioned on
    staying inside, see the truncation below.

    In the plane the deflection is a compound-Poisson sum, so its characteristic
    function is ``Phi(q) = exp(-Lambda'(1 - q K_1(q)))`` and its exceedance is the
    Hankel transform :func:`_hankel_exceedance_transform` of ``1 - Phi``. The
    leading tail is subtracted in closed form: with ``c = 1 - e^{-Lambda'}`` and
    ``beta^2 = Lambda'/c``, ``c (1 - q beta K_1(q beta))`` has the same
    ``q^2 ln q`` singularity and transforms to ``c / (1 + x^2/beta^2)``, so the
    numerical transform carries only the remainder, which falls as ``x^{-4} ln x``.

    **Truncation at 180 degrees.** The planar law of a single scatter extends past
    ``x = 1/sqrt(eta)`` with probability ``eta/(1 + eta)``. It is composed at the
    rate ``Lambda' = Lambda (1 + eta)``, so the scatters inside 180 degrees come at
    the screened-Rutherford rate ``Lambda``, and the result is renormalized to the
    probability of ending inside, ``F(x_max)``. That conditions out the paths
    with a scatter beyond 180 degrees, a fraction Lambda eta, exactly to
    first order in it. At the original VHEE nodes this fraction is at most 1e-5.
    The wider clinical domain is bounded and checked against the spherical
    series by uses_planar_construction and its boundary tests.

    **With the spin factor** (``spin = (a, b)``) the law on the disk is the
    screened-Rutherford one times ``R``, normalized by ``<R>``
    (:func:`spin_mean_factor`). Its Levy measure is the extended screened-Rutherford
    one at rate ``Lambda' = Lambda (1 + eta) / <R>`` plus ``Lambda'`` times the
    signed correction ``R - 1``: on the disk the McKinley-Feshbach factor
    (:func:`_planar_spin_correction`), beyond it ``R`` held at its 180-degree value
    ``1 - a`` (:func:`_planar_spin_continuation`), so that the measure has no jump at
    the disk's edge. The continuation, like the screened-Rutherford one, lies beyond
    180 degrees and is conditioned out with it, exactly to first order in
    ``Lambda eta``. The measure stays positive (``R >= 1 - a >= 0``), its total is
    ``M = Lambda' (1 + (<R> - 1 - a eta)/(1 + eta))`` and the unscattered fraction
    ``e^{-M}``. The correction is ``O(q^2)`` without a logarithm at small ``q``, so
    the subtracted tail keeps its form with ``c = 1 - e^{-M}`` and
    ``beta^2 = Lambda'/c``; ``spin=None`` is that construction with no correction.

    Every node is sampled on one ``q`` grid (:func:`_planar_q_grid`), which is what lets the
    Bessel functions of ``q`` and ``eta`` be shared (:func:`_planar_spin_terms`).
    """
    if spin is None:
        lam_p = lam * (1.0 + eta)
        mass = lam_p
    else:
        mean_factor = spin_mean_factor(eta, spin[0], spin[1])
        lam_p = lam * (1.0 + eta) / mean_factor
        mass = lam_p * (1.0 + (mean_factor - 1.0 - spin[0] * eta) / (1.0 + eta))
    c = -math.expm1(-mass)
    beta = math.sqrt(lam_p / c)

    n = _planar_grid_size(beta)
    q, unit = _planar_q_grid(n)
    exponent = unit
    if spin is not None:
        term_a, term_b = _planar_spin_terms(eta, n)
        exponent = unit + spin[0] * term_a + spin[1] * term_b
    one_minus_phi = -np.expm1(-lam_p * exponent)
    remainder = _hankel_exceedance_samples(
        one_minus_phi - c * _one_minus_unit_chi(beta * q), _PLANAR_LOG_STEP
    )
    x = 1.0 / q[::-1]

    def exceedance(
        at: npt.NDArray[np.float64], rem: npt.NDArray[np.float64]
    ) -> npt.NDArray[np.float64]:
        return c / (1.0 + (at / beta) ** 2) + rem

    x_max = 1.0 / math.sqrt(eta)
    inside = x < x_max
    # The remainder is smooth in ln x; at x_max it is interpolated there.
    rem_max = float(np.interp(math.log(x_max), np.log(x), remainder))
    exceed = exceedance(x[inside], remainder[inside])
    f_max = 1.0 - float(exceedance(np.array([x_max]), np.array([rem_max]))[0])
    cdf = (1.0 - exceed) / f_max
    y = np.concatenate(([0.0, 0.0], 2.0 * eta * x[inside] ** 2, [2.0]))
    cumulative = np.concatenate(([0.0, math.exp(-mass) / f_max], cdf, [1.0]))
    if not np.isfinite(cumulative).all():
        # Condensed, this would be a table of zeros: an electron that does not scatter.
        raise FloatingPointError(
            f"planar multiple-scattering law is not finite at eta={eta!r}, Lambda={lam!r}, "
            f"spin={spin!r}; a special function of this SciPy version failed there"
        )
    # Numerical guard, not physics: the transform's 1e-15 absolute noise must not
    # hand the condensation a CDF outside [0, 1] or a decreasing step.
    np.clip(cumulative, 0.0, 1.0, out=cumulative)
    np.maximum.accumulate(cumulative, out=cumulative)
    return y, cumulative


def _conditional_bin_means(
    y: npt.NDArray[np.float64], cdf: npt.NDArray[np.float64], n_u: int
) -> npt.NDArray[np.float64]:
    """Mean of ``y`` over each of ``n_u`` equal-probability bins, ascending in ``y``.

    Exact for a CDF linear in ``y`` between its nodes: within such a cell
    ``int y dF = dF (y_a + y_b) / 2``, and a bin edge inside a cell splits it
    where ``F`` reaches the edge. Unlike the midpoint quantiles of the legacy
    build, nothing beyond the last quantile is lost, so the bins carry the whole
    first moment of the tabulated law.
    """
    step = np.diff(cdf)
    integral = np.concatenate(([0.0], np.cumsum(step * 0.5 * (y[1:] + y[:-1]))))
    edges = np.arange(n_u + 1) / n_u
    cell = np.clip(np.searchsorted(cdf, edges, side="right") - 1, 0, cdf.size - 2)
    span = step[cell]
    frac = np.where(span > 0.0, (edges - cdf[cell]) / np.where(span > 0.0, span, 1.0), 0.0)
    frac = np.clip(frac, 0.0, 1.0)
    y_edge = y[cell] + frac * (y[cell + 1] - y[cell])
    at_edges = integral[cell] + (edges - cdf[cell]) * 0.5 * (y[cell] + y_edge)
    at_edges[0], at_edges[-1] = 0.0, integral[-1]
    means: npt.NDArray[np.float64] = n_u * np.diff(at_edges)
    return means


def _widest_bin_tail_parameter(mean: float, lower_edge: float, y_max: float) -> float:
    r"""Return the ``t`` of the truncated Rutherford law standing for the widest bin.

    The sampler (:func:`pyradmc.physics.gs.sample_gs_cos_theta_bilinear`) draws the
    widest bin from the density ``proportional to y^-2`` on ``[a, a e^t]``, whose mean is
    ``a t e^t / (e^t - 1)``. Matching the bin's exact conditional ``mean`` and its
    ``lower_edge`` ``a`` (the ``1 - 1/n_u`` quantile) fixes ``t``; ``t`` is then
    capped so the law's widest value ``mean (e^t - 1) / t`` stays at or below
    ``y_max``, the backscatter limit in the same units. Zero when the bin has no
    spread to represent.
    """
    if not (mean > 0.0 and lower_edge > 0.0) or mean <= lower_edge * (1.0 + 1.0e-12):
        return 0.0
    ratio = mean / lower_edge

    def mean_over_edge(t: float) -> float:
        return t * math.exp(t) / math.expm1(t) if t < 700.0 else t

    def widest_over_mean(t: float) -> float:
        return math.expm1(t) / t if t < 700.0 else math.inf

    def solve(target: float, fn: Callable[[float], float]) -> float:
        lo, hi = 0.0, 1.0
        while fn(hi) < target:
            hi *= 2.0
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            if mid in (lo, hi):
                break
            if fn(mid) < target:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    t = solve(ratio, mean_over_edge)
    if widest_over_mean(t) * mean > y_max:
        t = solve(y_max / mean, widest_over_mean)
    return t


def uses_planar_construction(
    eta: float, theta2: float, spin: SpinCoefficients | None = None
) -> bool:
    r"""Whether a node uses planar composition of screened-Rutherford chords.

    The original VHEE criterion is retained: use the planar law if the last
    Legendre coefficient at max(Lambda, 300) exceeds _SERIES_CUTOFF. Those nodes
    have theta2 below about 4e-4. Additionally, clinical composition nodes
    (Lambda < 300) qualify when theta2 <= _CLINICAL_PLANAR_THETA2_MAX.

    The approximation is planar rather than spherical composition, with leading
    raw first-moment error theta2/4; the measured clinical boundary limits this
    to 0.75% and the normalized median/p90/p99 errors to 0.5%. Wider-angle
    composition and converged series nodes retain their legacy bin means.
    Selection depends on the node, never the source energy or run options.
    With the spin factor, ``Lambda`` and the series test are the spin law's own.

    Goudsmit & Saunderson, Phys. Rev. 57 (1940) 24,
    doi:10.1103/PhysRev.57.24; see the independent spherical comparison in
    tests/unit/test_gs_clinical_table.py and the 2026-12-10 decision record.
    """
    lam = 0.5 * theta2 / law_first_transport_moment(eta, spin)
    if lam < _SERIES_MIN_LAMBDA and theta2 <= _CLINICAL_PLANAR_THETA2_MAX:
        return True
    lam_series = max(lam, _SERIES_MIN_LAMBDA)
    g_last = float(law_moments(eta, spin)[-1])
    return math.exp(-lam_series * g_last) - math.exp(-lam_series) > _SERIES_CUTOFF


_planar_cache: dict[tuple[float, ...], tuple[npt.NDArray[np.float64], float]] = {}
"""Memo of planar nodes: the unit-mean table and the widest-bin parameter."""


def _spin_key(spin: SpinCoefficients | None) -> tuple[float, ...]:
    """Cache-key suffix of a node's law: empty for the spin-free law, so its keys stay."""
    return () if spin is None else spin


def _planar_table_and_tail(
    eta: float, lam: float, n_u: int, spin: SpinCoefficients | None = None
) -> tuple[npt.NDArray[np.float64], float]:
    """Unit-mean scaled-deflection table (widest first) and widest-bin ``t``."""
    key = (eta, lam, n_u, *_spin_key(spin))
    cached = _planar_cache.get(key)
    if cached is not None:
        return cached
    y, cdf = _planar_cumulative(eta, lam, spin)
    means = _conditional_bin_means(y, cdf, n_u)
    mean = float(means.mean())
    if not mean > 0.0:  # cannot occur for lam > 0; the legacy guard's limit
        result: tuple[npt.NDArray[np.float64], float] = (np.zeros(n_u), 0.0)
    else:
        lower_edge = float(np.interp(1.0 - 1.0 / n_u, cdf, y))
        tail = _widest_bin_tail_parameter(float(means[-1]), lower_edge, 2.0)
        table = means[::-1] / mean
        result = (np.ascontiguousarray(table), tail)
    result[0].flags.writeable = False
    _planar_cache[key] = result
    return result


_node_cache: dict[tuple[float, ...], np.ndarray] = {}
"""Process-wide memo of built node tables, keyed on the node parameters and the
build sample count. A node's value is a pure function of that key (fixed build
seed), so sharing across sources is exact — without this, every
``CrossSectionSource`` instance in a test session rebuilt identical tables into
its own lazy cache, multiplying the ~0.1 s per node across dozens of sources
once Goudsmit-Saunderson became the default. Deliberately unlocked: the
reference loop is single-threaded, and a concurrent duplicate build writes the
identical deterministic array. Cached arrays are frozen read-only, since one
array is now shared by every consumer. Persistent grid reads also populate this
memo with owned rows, so source caches do not retain obsolete grid rectangles
after an extension."""


_GS_TABLE_MU_BINS: int = 4096
"""Inverse-CDF grid resolution used to construct a GS node."""


def gs_scaled_deflection_table(
    eta: float,
    theta2: float,
    n_u: int = 512,
    n_mu: int = _GS_TABLE_MU_BINS,
    spin: SpinCoefficients | None = None,
) -> np.ndarray:
    r"""Tabulate the scaled deflection ``w = (1 - mu) / <1 - mu>`` in ``n_u`` bins.

    The sampling face of the Goudsmit-Saunderson distribution, consumed by
    :func:`pyradmc.physics.gs.sample_gs_cos_theta_bilinear`. The step length enters
    through the anchoring ``Lambda G_1 = <theta^2>/2``, so the caller specifies
    the step by the same Fermi-Eyges mean-square angle the Gaussian hinge takes.

    **Nodes are bin averages, not quantiles.** Entry ``i`` is the conditional mean
    of ``1 - mu`` over the ``i``-th equal-probability bin of the distribution, and
    the sampler draws it piecewise-constant. This is what makes the table's
    moments exact rather than approximate. Storing *quantiles* and interpolating
    between them cannot represent a heavy tail: the outermost node is then an
    extreme order statistic — around the ``1/N``-th quantile of the build sample —
    while carrying ``1/n_u`` of the sampling weight, which over-weighted wide
    angles by a factor of roughly 500 and inflated ``<1 - cos>`` by up to 35x at
    small ``Lambda``. Bin averaging gives every bin its correct probability *and*
    its correct mean contribution, at the cost of the angular spread within a
    bin — negligible where bins are narrow, and in the outermost bin a
    moment-preserving stand-in for a spread of rare wide angles. The sampler
    spreads the outermost bin over a truncated Rutherford law wherever its
    positive lower edge permits a fit (gs_widest_bin_tail).

    **Two constructions**, chosen per node by uses_planar_construction:
    the planar construction where the series is unconverged, and for clinical
    composition nodes with theta2 <= 0.03; legacy Monte Carlo composition at
    wider angles below Lambda 300 and the legacy series above it. Remaining
    legacy body bins are unchanged; their widest-bin law is fitted separately.

    **Normalized to ``<w> = 1``**, so the caller rescales by its own exact
    ``<1 - cos theta> = 1 - e^{-<theta^2>/2}``. The first moment is then exact
    however coarsely ``eta`` and ``<theta^2>`` were binned, and only the shape
    carries interpolation error. ``<1 - cos>`` is the anchor rather than
    ``<theta^2>`` because it is the moment Goudsmit-Saunderson theory pins
    exactly (``<cos> = e^{-Lambda G_1}``) and the one
    :meth:`~pyradmc.data.interface.CrossSectionSource.scattering_power` encodes;
    ``<theta^2>`` is tail-dominated for a heavy-tailed law, so anchoring on it
    amplifies precisely the least well represented part of the distribution.

    **The single-scattering law** is screened Rutherford, or with ``spin = (a, b)``
    screened Rutherford times the McKinley-Feshbach factor
    (:class:`McKinleyFeshbachLaw`); ``Lambda`` is then ``<theta^2> / (2 G_1)`` of
    that law, so the anchor is unchanged and only the shape follows the law.

    Returns
    -------
    ndarray
        Shape ``(n_u,)``, non-negative, mean exactly 1, ascending ``u`` ordered
        from the widest deflection to the most forward. **Read-only and shared**
        (see :data:`_node_cache`); a consumer that needs to mutate must copy.
    """
    if uses_planar_construction(eta, theta2, spin):
        lam = 0.5 * theta2 / law_first_transport_moment(eta, spin)
        return _planar_table_and_tail(eta, lam, n_u, spin)[0]

    key = (eta, theta2, n_u, n_mu, _RAW_SAMPLES, *_spin_key(spin))
    cached = _node_cache.get(key)
    if cached is not None:
        return cached
    return _legacy_table_and_tail(eta, theta2, n_u, n_mu, spin)[0]


_legacy_tail_cache: dict[tuple[float, ...], float] = {}


def _legacy_table_and_tail(
    eta: float, theta2: float, n_u: int, n_mu: int, spin: SpinCoefficients | None = None
) -> tuple[np.ndarray, float]:
    """Legacy bin means and their normalized, backscatter-capped tail fit.

    Build both from the same raw sample. The cap uses the exact transport anchor,
    since normalizing a noisy raw mean otherwise moves the backscatter limit.
    """
    key = (eta, theta2, n_u, n_mu, _RAW_SAMPLES, *_spin_key(spin))
    cached = _node_cache.get(key)
    tail = _legacy_tail_cache.get(key)
    if cached is not None and tail is not None:
        return cached, tail

    raw = _gs_raw_cosines(eta, theta2, n_mu, spin)
    # Equal-probability bins; entry i is the conditional mean of 1 - mu over bin i.
    one_minus_mu = (1.0 - raw).reshape(n_u, raw.size // n_u).mean(axis=1)
    mean = float(one_minus_mu.mean())
    if mean <= 0.0:
        # Degenerate bin: Lambda so small that no build sample scattered at all
        # (near the floored key, Lambda ~ 1e-9, the all-zero Poisson outcome is
        # a near certainty). The correct limit is "no deflection": w = 0 makes
        # the sampler return mu = 1 - 0 * anchor = 1 exactly. Dividing by the
        # zero mean instead yields a NaN row, and max(-1, nan) is -1 under both
        # Python and CUDA fmaxf semantics — silent certain backscatter, not a
        # crash. The bias of the forward table against the true distribution is
        # the anchor itself, 1 - e^{-theta2/2} <= ~1e-12 for any theta2 that
        # can key this bin. Test-pinned in tests/unit/test_gs_sampler.py.
        normalized: np.ndarray = np.zeros(n_u)
    else:
        normalized = one_minus_mu / mean
    normalized.flags.writeable = False
    _node_cache[key] = normalized
    tail = 0.0
    if mean > 0.0 and n_u > 1:
        edge_index = raw.size // n_u
        lower_edge = 0.5 * ((1.0 - raw[edge_index - 1]) + (1.0 - raw[edge_index]))
        anchor = -math.expm1(-0.5 * theta2)
        tail = _widest_bin_tail_parameter(
            float(normalized[0]), float(lower_edge / mean), 2.0 / anchor
        )
    _legacy_tail_cache[key] = tail
    return normalized, tail


def gs_widest_bin_tail(
    eta: float, theta2: float, n_u: int = 512, spin: SpinCoefficients | None = None
) -> float:
    r"""Return the node's widest-bin parameter t, zero if no tail can be fitted.

    **Stated approximation.** Replace the widest equal-probability bin's atom
    by a truncated Rutherford density proportional to y^-2, y = 1 - mu.
    Its fitted law preserves the bin's mean and probability, so it leaves the
    overall first moment unchanged and consumes no extra uniform. This is the
    single-scattering asymptote, not an exact conditional GS distribution.

    Planar nodes use their continuous CDF edge. Legacy nodes keep their body
    bins and use the midpoint of the two raw samples bracketing the widest
    bin's lower edge, in units of their normalized mean. Their maximum is
    capped at 2/(1-exp(-theta2/2)), using the same exact anchor as transport.
    If the lower edge is zero the fit returns zero: the rare-scattering bin
    remains an atom, a documented limitation of the fixed-bin representation.

    Measured clinical effects and residuals are in docs/decisions.md,
    "Clinical-screening GS nodes, 2026-12-10". The parameter remains the last
    entry of each grid row; neither the row format nor the sampler changes.
    Goudsmit & Saunderson, doi:10.1103/PhysRev.57.24.
    """
    if uses_planar_construction(eta, theta2, spin):
        lam = 0.5 * theta2 / law_first_transport_moment(eta, spin)
        return _planar_table_and_tail(eta, lam, n_u, spin)[1]
    return _legacy_table_and_tail(eta, theta2, n_u, _GS_TABLE_MU_BINS, spin)[1]


def gs_node_row(
    eta: float, theta2: float, n_u: int = 512, spin: SpinCoefficients | None = None
) -> npt.NDArray[np.float64]:
    """One grid row: the ``n_u`` scaled-deflection entries, then the widest-bin ``t``.

    Fresh (writable) array; :func:`_fill_rectangle` copies it into the grid.
    """
    table = gs_scaled_deflection_table(eta, theta2, n_u=n_u, n_mu=_GS_TABLE_MU_BINS, spin=spin)
    return np.concatenate((table, [gs_widest_bin_tail(eta, theta2, n_u, spin)]))


_RAW_SAMPLES: int = 1 << 19
"""Equally weighted deflection cosines a table is condensed from.

A multiple of any ``n_u`` the sampler uses, so the bin averages in
:func:`gs_scaled_deflection_table` are over exactly equal-probability groups.
"""


def _gs_raw_cosines(
    eta: float, theta2: float, n_mu: int, spin: SpinCoefficients | None = None
) -> np.ndarray:
    """Equally weighted deflection cosines for one ``(eta, <theta^2>)`` pair.

    Ascending, one per equal-probability slot, so the caller can condense them
    into bin averages by a plain reshape. Two constructions feed it, split at
    :data:`_SERIES_MIN_LAMBDA`: explicit composition where the Legendre density
    reconstruction cannot represent a lightly scattered distribution, and the
    series elsewhere, where it is accurate and far cheaper.
    """
    g1 = law_first_transport_moment(eta, spin)
    lam = 0.5 * theta2 / g1

    if lam < _SERIES_MIN_LAMBDA:
        rng = np.random.default_rng(_MC_TABLE_SEED)
        return np.sort(_mc_gs_cosines(eta, lam, _RAW_SAMPLES, rng, spin))

    # Log grid in 1 - mu: the deflection spans decades and a uniform mu grid
    # would leave the peak — where the probability is — unresolved.
    one_minus_mu = np.geomspace(1.0e-12, 2.0, n_mu)
    mu_grid = np.clip(1.0 - one_minus_mu, -1.0, 1.0)[::-1]
    mu_grid[0], mu_grid[-1] = -1.0, 1.0
    cdf = gs_cumulative(lam, law_moments(eta, spin), mu_grid)
    # Midpoint sampling of the inverse CDF gives equally weighted representatives
    # without an extreme order statistic at either end.
    u = (np.arange(_RAW_SAMPLES) + 0.5) / _RAW_SAMPLES
    keep_lo = int(np.flatnonzero(cdf <= 0.0)[-1]) if np.any(cdf <= 0.0) else 0
    keep_hi = int(np.flatnonzero(cdf >= 1.0)[0]) if np.any(cdf >= 1.0) else cdf.size - 1
    if keep_hi <= keep_lo:
        keep_lo, keep_hi = 0, cdf.size - 1
    sub_cdf, sub_mu = cdf[keep_lo : keep_hi + 1], mu_grid[keep_lo : keep_hi + 1]
    keep = np.concatenate(([True], np.diff(sub_cdf) > 0.0))
    representatives: np.ndarray = np.interp(u, sub_cdf[keep], sub_mu[keep])
    return representatives


def mean_square_angle(lam: float, g1: float) -> float:
    r"""GS mean-square deflection ``<theta^2>`` over a path of ``lam`` mean free paths.

    Uses the small-angle identification ``<theta^2> = 2 <1 - cos theta>`` with the
    exact GS first moment ``<cos theta> = exp(-Lambda G_1)``:

    .. math::

        \langle \theta^2 \rangle = 2\bigl(1 - e^{-\Lambda G_1}\bigr).

    In the small-step limit this is ``2 Lambda G_1 = T rho s``, the Fermi-Eyges
    value the Gaussian hinge uses — the anchoring described in the module
    docstring. At long steps it **saturates** toward 2 (isotropy) instead of
    growing without bound, which is the physical behaviour the Gaussian model
    lacks and the reason its step had to be capped.

    Evaluated with ``expm1`` rather than ``1 - exp(-x)``: the small-step limit is
    exactly where the transport spends its time and where that subtraction
    cancels, losing about six digits at the step sizes this engine actually
    takes.
    """
    return float(-2.0 * np.expm1(-lam * g1))


# -- the eager node grid (device backends) ----------------------------------------


@dataclass(frozen=True)
class GSGridTables:
    """The full rectangle of scaled-deflection tables, precomputed for upload.

    The reference backend looks up tables lazily per ``(eta, <theta^2>)`` node
    key in the persistent grid; a device backend precomputes the whole reachable
    window before the first launch because kernels cannot consult a host cache
    mid-transport. Both paths guard grid extension with the same lock across
    ``devices=[...]`` shard threads. Every entry is built by
    :func:`gs_scaled_deflection_table` at the
    identical node parameters and fixed build seed the lazy cache uses, so the
    two backends sample bit-identical tables (float64, before any device cast).

    Attributes
    ----------
    values
        ``(n_eta, n_theta2, n_u + 1)`` float64; ``values[i, j]`` is the row at
        integer node indices ``(ix0 + i, iy0 + j)``, i.e. at
        ``eta = exp((ix0 + i) / bins_per_log)`` and
        ``<theta^2> = exp((iy0 + j) / bins_per_log)``: the ``n_u`` table entries
        (:func:`gs_scaled_deflection_table`), then the widest-bin parameter
        (:func:`gs_widest_bin_tail`). The last axis is fastest so one row is
        contiguous.
    ix0, iy0
        Integer node index of the first eta column and first theta2 row — the
        offsets a sampler subtracts from ``floor(log(key) * bins_per_log)``.
    n_u
        Equal-probability bins per table.
    bins_per_log
        Grid nodes per natural log in both axes.
    law
        The single-scattering law the nodes are built with: ``None`` for screened
        Rutherford, else the spin law whose coefficients each node takes at its
        own eta (:meth:`McKinleyFeshbachLaw.coefficients`).
    """

    values: npt.NDArray[np.float64]
    ix0: int
    iy0: int
    n_u: int
    bins_per_log: float
    law: McKinleyFeshbachLaw | None = None


def _law_key(law: McKinleyFeshbachLaw | None) -> tuple[str, ...]:
    """Key suffix of a law: empty for screened Rutherford, so its keys are unchanged."""
    return () if law is None else (law.identity,)


def _law_spin(law: McKinleyFeshbachLaw | None, eta: float) -> SpinCoefficients | None:
    """Return the law's coefficients at a node's eta, or None for screened Rutherford."""
    return None if law is None else law.coefficients(eta)


_grid_cache: dict[tuple[int | float | str, ...], GSGridTables] = {}
_grid_cache_lock = threading.Lock()


_GS_GRID_CACHE_VERSION: int = 4
"""Version of the table construction and stored format, for the grid cache key.

**Bump this when the stored format or a node's table contents change**: the
fixed build seed or sample count, the series/composition split
(:data:`_SERIES_MIN_LAMBDA`), the moment quadrature or Legendre order, the inverse-CDF
grid resolution (:data:`_GS_TABLE_MU_BINS`), the bin-average condensation, the
planar construction or its switch, the widest-bin parameter, or
the screened-Rutherford single-scattering model itself. Version 2 (2026-12-07):
rows gained the widest-bin parameter and the planar construction replaced the
nodes at VHEE screening; its legacy nodes were bit-identical to version 1.
Version 3 (2026-12-10) adds bounded planar clinical composition and fits a
widest-bin law to remaining legacy nodes. Version-2 grids cannot be reused.
Version 4 (2027-01-01) samples every planar node on one ``q`` grid and takes the spin laws'
moments from shared integrals: planar bin means above 1e-3 of the node's mean move by at most
1e-5 relative, spin series nodes by 2e-13, and composed nodes are bit-identical. It also
replaces a node that version 3 could store as zeros (:func:`_integral_j0`).
A grid built with a spin law (:class:`McKinleyFeshbachLaw`) is keyed on this plus
:data:`_GS_SPIN_CONSTRUCTION_VERSION` and the law's identity, in its own file; the
screened-Rutherford key is unchanged by the law's existence.
Nothing else invalidates
the cache — node values are pure functions of
the node coordinates and this algorithm, so materials, geometries, cutoffs,
sources and even the screening/scattering-power *data* only move the requested
window, which the cache handles by extension, not rebuild.
"""

_GS_SPIN_CONSTRUCTION_VERSION: int = 2
"""Version of the spin-law node construction (2026-12-18: the McKinley-Feshbach
factor in the moments, the thinned single scatters and the planar correction with
its continuation past 180 degrees). Bump it when any of those change; it keys only
law grids, so the screened-Rutherford cache is never invalidated by it. Version 2
(2026-12-25): the planar correction no longer uses SciPy's ``itj0y0``, whose values are
wrong in SciPy 1.13 to 1.16; version-1 grids built with those releases are wrong."""

_GS_GRID_CACHE_DIR: Path = Path.home() / ".cache" / "pyradmc" / "gs-grid"
"""Default home of the persistent grid, beside the EPICS library cache."""


_lazy_grid_cache: dict[Path, GSGridTables] = {}
"""Reference windows, guarded by ``_grid_cache_lock`` along with disk writes."""


_row_cache: dict[tuple[float | int | str, ...], npt.NDArray[np.float64]] = {}
"""Process-wide memo of grid rows (table plus widest-bin parameter) read from the
persistent grid, keyed like :data:`_node_cache` (plus the law's identity) but
separate from it: a row is one entry longer than the table that key returns."""


def _memo_grid_node(grid: GSGridTables, ix: int, iy: int) -> npt.NDArray[np.float64]:
    """Share an owned node row without pinning obsolete grid allocations."""
    key: tuple[float | int | str, ...] = (
        math.exp(ix / grid.bins_per_log),
        math.exp(iy / grid.bins_per_log),
        grid.n_u,
        _GS_TABLE_MU_BINS,
        _RAW_SAMPLES,
        *_law_key(grid.law),
    )
    row = _row_cache.get(key)
    if row is None:
        row = grid.values[ix - grid.ix0, iy - grid.iy0].copy()
        row.flags.writeable = False
        _row_cache[key] = row
    return row


def gs_grid_node(
    ix: int, iy: int, law: McKinleyFeshbachLaw | None = None
) -> npt.NDArray[np.float64]:
    """Read one immutable node, extending the shared persistent rectangle."""
    with _grid_cache_lock:
        return _memo_grid_node(_reference_grid(ix, ix, iy, iy, law), ix, iy)


def gs_grid_nodes(
    ix: int,
    iy: int,
    law: McKinleyFeshbachLaw | None = None,
) -> tuple[
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
]:
    """Read a bilinear bracket in one locked pass, saving at most once.

    Returns the immutable rows in (00, 10, 01, 11) interpolation order.
    Cold runs grow only the containing rectangle, using the eager builder's
    column parallelism for sufficiently large extensions. The common grid
    lock serializes reads, extension and writes with device shard threads.
    ``law`` selects the single-scattering law's grid (``None``: screened
    Rutherford), each in its own persistent file.
    """
    with _grid_cache_lock:
        grid = _reference_grid(ix, ix + 1, iy, iy + 1, law)
        return (
            _memo_grid_node(grid, ix, iy),
            _memo_grid_node(grid, ix + 1, iy),
            _memo_grid_node(grid, ix, iy + 1),
            _memo_grid_node(grid, ix + 1, iy + 1),
        )


def _reference_grid(
    ix0: int, ix1: int, iy0: int, iy1: int, law: McKinleyFeshbachLaw | None = None
) -> GSGridTables:
    """Ensure rectangle coverage; caller must hold ``_grid_cache_lock``."""
    from pyradmc.data.interface import _GS_BINS_PER_LOG, _GS_TABLE_NODES

    def covers(grid: GSGridTables) -> bool:
        return (
            grid.ix0 <= ix0
            and ix1 < grid.ix0 + grid.values.shape[0]
            and grid.iy0 <= iy0
            and iy1 < grid.iy0 + grid.values.shape[1]
        )

    path = _grid_cache_file(_GS_GRID_CACHE_DIR, law)
    stored = _lazy_grid_cache.get(path)
    if stored is not None and covers(stored):
        return stored
    # An eager build (or another process) may have extended the file since
    # our first read. Re-read before writing, including a coverage early-out.
    latest = _load_grid_cache(path, law)
    if latest is not None:
        stored = latest
        stored.values.flags.writeable = False
        _lazy_grid_cache[path] = stored
        if covers(stored):
            _log.info("loaded the reference Goudsmit-Saunderson grid from %s", path)
            return stored
    if stored is not None:
        ix0, iy0 = min(ix0, stored.ix0), min(iy0, stored.iy0)
        ix1 = max(ix1, stored.ix0 + stored.values.shape[0] - 1)
        iy1 = max(iy1, stored.iy0 + stored.values.shape[1] - 1)
    values = _fill_rectangle(ix0, ix1, iy0, iy1, stored, _GS_TABLE_NODES, _GS_BINS_PER_LOG, law=law)
    grid = GSGridTables(values, ix0, iy0, _GS_TABLE_NODES, _GS_BINS_PER_LOG, law)
    _lazy_grid_cache[path] = grid
    _try_save_grid_cache(path, grid)
    return grid


def _grid_cache_key(law: McKinleyFeshbachLaw | None = None) -> tuple[float | int | str, ...]:
    """Return the construction identity the persistent cache is keyed on.

    A spin law appends :data:`_GS_SPIN_CONSTRUCTION_VERSION` and its identity;
    screened Rutherford (``law=None``) keeps the key it always had. Includes
    numpy's feature version: ``Generator`` distribution streams
    (``poisson``, ``permutation``) are not guaranteed stable across numpy
    feature releases, and a stale grid would silently drift bit-wise from what
    the reference backend builds in-process — one clean rebuild per numpy
    upgrade is the safe trade.
    """
    from pyradmc.data.interface import _GS_BINS_PER_LOG, _GS_TABLE_NODES, _GS_THETA2_MIN

    numpy_feature = ".".join(np.__version__.split(".")[:2])
    return (
        _GS_GRID_CACHE_VERSION,
        _GS_BINS_PER_LOG,
        _GS_TABLE_NODES,
        _GS_THETA2_MIN,
        _RAW_SAMPLES,
        _MC_TABLE_SEED,
        _SERIES_MIN_LAMBDA,
        _MOMENT_L_MAX,
        _QUADRATURE_POINTS,
        _SERIES_CUTOFF,
        numpy_feature,
        _GS_TABLE_MU_BINS,
        _PLANAR_LOG_STEP,
        _PLANAR_Q_MIN,
        _PLANAR_Q_MAX,
        _CLINICAL_PLANAR_THETA2_MAX,
    ) + (() if law is None else (_GS_SPIN_CONSTRUCTION_VERSION, law.identity))


def _grid_cache_file(cache_dir: Path, law: McKinleyFeshbachLaw | None = None) -> Path:
    """One file per construction identity; distinct identities never collide."""
    digest = hashlib.sha256(repr(_grid_cache_key(law)).encode()).hexdigest()[:16]
    return cache_dir / f"gs-grid-{digest}.npz"


def _load_grid_cache(path: Path, law: McKinleyFeshbachLaw | None = None) -> GSGridTables | None:
    """Read a stored grid, or None on absence, corruption, or key mismatch."""
    key = _grid_cache_key(law)
    # Version 1 grids (whose older identity lacked the inverse-CDF resolution)
    # are not read: their rows lack the widest-bin parameter and their VHEE
    # nodes are the defective legacy ones. Version 2 has the same row width
    # as version 3 but lacks the approved clinical construction and tail fits.
    if not path.is_file():
        return None
    try:
        with np.load(path, allow_pickle=False) as stored:
            if str(stored["key"]) != repr(key):
                return None
            from pyradmc.data.interface import _GS_BINS_PER_LOG, _GS_TABLE_NODES

            if stored["values"].shape[2] != _GS_TABLE_NODES + 1:
                return None
            return GSGridTables(
                values=np.ascontiguousarray(stored["values"]),
                ix0=int(stored["ix0"]),
                iy0=int(stored["iy0"]),
                n_u=_GS_TABLE_NODES,
                bins_per_log=_GS_BINS_PER_LOG,
                law=law,
            )
    except Exception:  # a damaged cache entry must never take the run down
        _log.warning("unreadable GS grid cache at %s; rebuilding", path)
        return None


def _save_grid_cache(path: Path, grid: GSGridTables) -> None:
    """Write atomically (temp + replace), the EPICS-cache convention.

    An interrupted save never leaves a truncated file masquerading as a cache
    entry; a concurrent process at worst rebuilds the same deterministic values
    and the last replace wins.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f".partial-{os.getpid()}.npz")
    try:
        np.savez(
            temporary,
            values=grid.values,
            ix0=grid.ix0,
            iy0=grid.iy0,
            key=repr(_grid_cache_key(grid.law)),
        )
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _try_save_grid_cache(path: Path, grid: GSGridTables) -> None:
    """Keep both reference and eager grids usable when persistence fails."""
    try:
        _save_grid_cache(path, grid)
    except OSError:
        _log.warning("cannot write GS grid cache at %s; using memory", path)


_PARALLEL_BUILD_THRESHOLD: int = 256
"""New tables per fill below which construction stays serial: thread-pool spin-up
is pure overhead on the small windows tests construct."""

_BUILD_WORKER_CAP: int = 16
"""Upper bound on build threads. The table construction releases the GIL in its
large-array NumPy phases (measured ~3x at 4 workers) but not everywhere, so
unbounded oversubscription past the physical cores buys nothing."""


def _fill_rectangle(
    ix0: int,
    ix1: int,
    iy0: int,
    iy1: int,
    stored: GSGridTables | None,
    nodes: int,
    bins: float,
    max_workers: int | None = None,
    *,
    law: McKinleyFeshbachLaw | None = None,
) -> npt.NDArray[np.float64]:
    """Fill a rectangle containing ``stored``, reusing its rows bit-for-bit.

    Both callers hold the grid lock. Workers build separate eta columns;
    deterministic nodes make scheduling independent of the returned values.
    ``stored`` must be a grid of the same ``law``.
    """
    n_columns = ix1 - ix0 + 1
    n_rows = iy1 - iy0 + 1

    def build_column(column: int) -> npt.NDArray[np.float64]:
        i = ix0 + column
        eta = math.exp(i / bins)
        spin = _law_spin(law, eta)
        result = np.empty((n_rows, nodes + 1))
        for row in range(n_rows):
            j = iy0 + row
            if (
                stored is not None
                and 0 <= i - stored.ix0 < stored.values.shape[0]
                and 0 <= j - stored.iy0 < stored.values.shape[1]
            ):
                result[row] = stored.values[i - stored.ix0, j - stored.iy0]
            else:
                result[row] = gs_node_row(eta, math.exp(j / bins), n_u=nodes, spin=spin)
        return result

    new_cells = n_columns * n_rows
    if stored is not None:
        new_cells -= stored.values.shape[0] * stored.values.shape[1]
    workers = max_workers
    if workers is None:
        small = new_cells < _PARALLEL_BUILD_THRESHOLD
        workers = 1 if small else min(n_columns, os.cpu_count() or 1, _BUILD_WORKER_CAP)

    started = time.perf_counter()
    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            columns = list(pool.map(build_column, range(n_columns)))
    else:
        columns = [build_column(column) for column in range(n_columns)]
    values = np.stack(columns)
    _log.info(
        "built the Goudsmit-Saunderson grid: %d x %d tables of %d bins "
        "(%d new, %d reused) in %.1f s (%d workers)",
        n_columns,
        n_rows,
        nodes,
        new_cells,
        n_columns * n_rows - new_cells,
        time.perf_counter() - started,
        workers,
    )
    values.flags.writeable = False
    return values


def build_gs_grid(
    log_eta_min: float,
    log_eta_max: float,
    theta2_max: float,
    *,
    theta2_min: float | None = None,
    n_u: int | None = None,
    bins_per_log: float | None = None,
    max_workers: int | None = None,
    cache_dir: Path | str | None = None,
    law: McKinleyFeshbachLaw | None = None,
) -> GSGridTables:
    """Precompute every deflection table inside a reachable-key window.

    The window brackets: any query with ``log_eta`` in
    ``[log_eta_min, log_eta_max]`` and ``<theta^2>`` in
    ``[theta2_min, theta2_max]`` has all four bilinear bracketing nodes in the
    grid, because both axes extend one node past the floor of their upper edge.
    Keys outside (which a correctly derived window never produces — see
    :func:`gs_window_from_tables`) are the caller's to clamp; clamping is
    anchor-safe since table resolution never moves the first moment.

    The defaults for ``theta2_min``, ``n_u`` and ``bins_per_log`` are the
    reference sampler's grid constants
    (:mod:`pyradmc.data.interface`), so the eager grid and the lazy cache key
    the same nodes by construction; they are overridable only so tests can
    build small windows cheaply.

    **Memoized process-wide** on the integer node window (plus the build
    statistics), because every node value is a pure function of its node
    parameters and the fixed build seed — two engines asking for the same
    window get one immutable build, whatever thread asks first. The frozen
    result must never be mutated by callers.

    **Built column-parallel** (one eta per task) above a small-window
    threshold: the per-node work is dominated by large-array NumPy phases that
    release the GIL, and the fixed per-node seed makes the result independent
    of scheduling — worker count is a wall-clock knob, never a value change
    (test-pinned bit-equal against the serial build). ``max_workers`` exists
    for that pin and for constrained environments; ``None`` auto-sizes.

    **Persisted to disk** (default-constants builds only; ``cache_dir`` is for
    tests, ``None`` resolving beside the EPICS cache): node values are pure
    functions of the node coordinates and the construction algorithm, so the
    stored grid is keyed on the construction identity alone
    (:data:`_GS_GRID_CACHE_VERSION` states the — deliberately short —
    invalidation rule) and **extended in place** when a request needs a wider
    window: new phantoms, materials, cutoffs, sources, and even changed
    screening or scattering-power data reuse every stored node bit-for-bit and
    build only the genuinely new ones. A fresh process therefore loads the
    grid in tens of milliseconds instead of paying the ~30 s cold build once
    per run. Builds with overridden grid constants are test instruments and
    stay in-memory.

    **The single-scattering law** is screened Rutherford unless ``law`` gives a
    spin law; each law is its own grid, memoized and persisted under its own key
    (:func:`_grid_cache_key`). A whole transport window over several laws is
    :func:`build_gs_material_grid`.
    """
    from pyradmc.data.interface import _GS_BINS_PER_LOG, _GS_TABLE_NODES, _GS_THETA2_MIN

    bins = _GS_BINS_PER_LOG if bins_per_log is None else bins_per_log
    nodes = _GS_TABLE_NODES if n_u is None else n_u
    floor = _GS_THETA2_MIN if theta2_min is None else theta2_min
    if log_eta_max < log_eta_min:
        raise ValueError(f"empty eta window: [{log_eta_min}, {log_eta_max}]")
    if not 0.0 < floor <= theta2_max:
        raise ValueError(f"invalid theta2 window: [{floor}, {theta2_max}]")

    ix0 = math.floor(log_eta_min * bins)
    ix_top = math.floor(log_eta_max * bins) + 1
    iy0 = math.floor(math.log(floor) * bins)
    iy_top = math.floor(math.log(theta2_max) * bins) + 1

    use_disk = theta2_min is None and n_u is None and bins_per_log is None
    key: tuple[int | float | str, ...] = (
        ix0,
        ix_top,
        iy0,
        iy_top,
        nodes,
        bins,
        _RAW_SAMPLES,
        _GS_TABLE_MU_BINS,
        *_law_key(law),
    )
    with _grid_cache_lock:
        cached = _grid_cache.get(key)
        if cached is not None:
            return cached

        stored = None
        cache_file = None
        if use_disk:
            directory = _GS_GRID_CACHE_DIR if cache_dir is None else Path(cache_dir)
            cache_file = _grid_cache_file(directory, law)
            started = time.perf_counter()
            stored = _load_grid_cache(cache_file, law)
            if stored is not None:
                s_ix_top = stored.ix0 + stored.values.shape[0] - 1
                s_iy_top = stored.iy0 + stored.values.shape[1] - 1
                covered = (
                    stored.ix0 <= ix0
                    and ix_top <= s_ix_top
                    and stored.iy0 <= iy0
                    and iy_top <= s_iy_top
                )
                if covered:
                    _log.info(
                        "loaded the Goudsmit-Saunderson grid from %s in %.0f ms",
                        cache_file,
                        1e3 * (time.perf_counter() - started),
                    )
                    _grid_cache[key] = stored
                    return stored
                # Partial coverage: extend to the union, so every stored node is
                # reused bit-for-bit and the file only ever grows.
                ix0 = min(ix0, stored.ix0)
                iy0 = min(iy0, stored.iy0)
                ix_top = max(ix_top, s_ix_top)
                iy_top = max(iy_top, s_iy_top)

        values = _fill_rectangle(
            ix0, ix_top, iy0, iy_top, stored, nodes, bins, max_workers, law=law
        )
        grid = GSGridTables(values=values, ix0=ix0, iy0=iy0, n_u=nodes, bins_per_log=bins, law=law)
        if cache_file is not None:
            _try_save_grid_cache(cache_file, grid)
        _grid_cache[key] = grid
        return grid


def gs_window_from_tables(
    tables: CrossSectionTables, materials: Sequence[int]
) -> tuple[float, float, float]:
    r"""Return the ``(log_eta_min, log_eta_max, theta2_max)`` window transport can reach.

    Derived from the flattened tables themselves, so the bounds are exact for
    the kernel that consumes them rather than estimated:

    - **eta**: the kernel reads ``eta`` through the log-linear lookup of
      ``tables.log_eta``, which returns a convex combination of row nodes and
      clamps flat outside the grid — so the row minimum and maximum over the
      transported materials *are* the reachable extremes, exactly.
    - **theta2**: the hinge deflection is ``T(E_hinge) rho s``. The range-out
      clamp bounds every substep by ``s <= restricted_range(E_start) / rho``
      independently of ``step_energy_fraction``, and the scattering power is a
      lookup bounded by its row maximum, so the product of per-material row
      maxima is a hard ceiling. Generous by construction (the two maxima sit at
      opposite ends of the energy grid); the excess buys a few extra rows in
      the long-step regime, where the series construction is cheapest.

    Parameters
    ----------
    tables
        Flattened tables carrying ``log_eta``, ``scattering_power`` and
        ``restricted_range``.
    materials
        Material rows electrons step in: the transport grid's voxel map, and the
        air gap's when its air is transported. Other registry materials cannot
        key a lookup.
    """
    rows = np.asarray(sorted(set(int(m) for m in materials)), dtype=int)
    if rows.size == 0:
        raise ValueError("no materials given; the window would be empty")
    log_eta = tables.log_eta[rows]
    ceiling = float(
        np.max(
            tables.scattering_power[rows].max(axis=1) * tables.restricted_range[rows].max(axis=1)
        )
    )
    return float(log_eta.min()), float(log_eta.max()), ceiling


@dataclass(frozen=True)
class GSMaterialGrid:
    """A transport window's grid when materials scatter with different laws.

    Attributes
    ----------
    grid
        The stacked grid a device uploads: one block of eta columns per distinct
        law, consecutive along the eta axis, all on the window's common theta2
        rows. Its ``law`` is ``None`` because it is no single law's grid, and it is
        never persisted (each block is, as its law's own grid).
    log_eta
        The ``log_eta`` table a device kernel must key this grid with: each
        material's row shifted by a whole number of nodes, so that the kernel's
        unchanged lookup lands in that material's block. ``None`` when every
        present material scatters with screened Rutherford: the grid is then the
        one :func:`build_gs_grid` gives for the joint window, keyed by the tables'
        own ``log_eta``, exactly as before laws existed.
    """

    grid: GSGridTables
    log_eta: npt.NDArray[np.float64] | None


def build_gs_material_grid(
    tables: CrossSectionTables,
    materials: Sequence[int],
    laws: Sequence[McKinleyFeshbachLaw | None],
) -> GSMaterialGrid:
    r"""Build the device grid for the materials present, each with its own law.

    ``laws[m]`` is material ``m``'s single-scattering law
    (:meth:`~pyradmc.data.interface.CrossSectionSource.elastic_spin_factor`). With
    no law anywhere this is :func:`build_gs_grid` on
    :func:`gs_window_from_tables`, bit for bit, and no ``log_eta`` is returned.

    Otherwise materials are grouped by law (materials of one composition share a
    block) and each group gets the eta columns its own ``log_eta`` rows reach,
    plus **one node of margin on either side**: the kernel interpolates
    ``log_eta`` in float32, and a key a rounding below a block's lowest node must
    still bracket two nodes of that block's law, not the neighbouring block's last
    column. The blocks are stacked along eta, the first at its own node index, so
    the first group's ``log_eta`` is unshifted; every other group's rows move by
    ``shift / bins_per_log`` with ``shift`` the integer node offset of its block.
    A constant shift commutes with the kernel's linear interpolation in energy,
    and being a multiple of a quarter it changes the float32 key only by rounding.

    Each block is its law's persistent grid (:func:`build_gs_grid` with ``law``),
    so a later run with the same materials loads every block from disk.

    Costs: one eta block per distinct law instead of one shared window, so memory
    and a cold build scale with the number of distinct present compositions
    (about 22 MB of float64 rows and 80 s of 16-thread build per law for a 20 MeV
    water window, against 37 s for the spin-free grid; float32 halves the device copy).
    """
    from pyradmc.data.interface import _GS_BINS_PER_LOG, _GS_TABLE_NODES, _GS_THETA2_MIN

    rows = sorted({int(m) for m in materials})
    log_eta_min, log_eta_max, theta2_max = gs_window_from_tables(tables, rows)
    if all(laws[m] is None for m in rows):
        return GSMaterialGrid(build_gs_grid(log_eta_min, log_eta_max, theta2_max), None)

    bins = _GS_BINS_PER_LOG
    iy0 = math.floor(math.log(_GS_THETA2_MIN) * bins)
    iy_top = math.floor(math.log(theta2_max) * bins) + 1
    groups: dict[McKinleyFeshbachLaw | None, list[int]] = {}
    for m in rows:
        groups.setdefault(laws[m], []).append(m)

    shifted = np.array(tables.log_eta, dtype=np.float64, copy=True)
    blocks: list[npt.NDArray[np.float64]] = []
    ix_base: int | None = None
    offset = 0
    for law, members in groups.items():
        ix_lo = math.floor(float(tables.log_eta[members].min()) * bins) - 1
        ix_hi = math.floor(float(tables.log_eta[members].max()) * bins) + 2
        # Mid-node bounds, so build_gs_grid's floors give exactly [ix_lo, ix_hi].
        grid = build_gs_grid((ix_lo + 0.5) / bins, (ix_hi - 0.5) / bins, theta2_max, law=law)
        blocks.append(
            grid.values[
                ix_lo - grid.ix0 : ix_hi - grid.ix0 + 1,
                iy0 - grid.iy0 : iy_top - grid.iy0 + 1,
            ]
        )
        if ix_base is None:
            ix_base = ix_lo
        shift = ix_base + offset - ix_lo
        if shift:
            shifted[members] += shift / bins
        offset += ix_hi - ix_lo + 1
    assert ix_base is not None
    values = np.ascontiguousarray(np.concatenate(blocks, axis=0))
    values.flags.writeable = False
    stacked = GSGridTables(
        values=values, ix0=ix_base, iy0=iy0, n_u=_GS_TABLE_NODES, bins_per_log=bins
    )
    return GSMaterialGrid(stacked, shifted)
