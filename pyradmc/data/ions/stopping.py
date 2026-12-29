r"""Electronic stopping power and collision straggling of ions, in closed form.

The Bethe formula with the Sternheimer density effect, carried onto NIST PSTAR below
100 MeV, for the media of :mod:`pyradmc.data.materials`:

.. math::

    \frac{S}{\rho} = \frac{K n_e z^2}{\beta^2} \left[ \tfrac12
        \ln\frac{2 m_e c^2 \beta^2 \gamma^2 W_{max}}{I^2} - \beta^2
        - \frac{\delta}{2} \right]

(ICRU Report 49, 1993; Workman et al. (PDG), PTEP 2022, 083C01, sec. 34,
doi:10.1093/ptep/ptac097).

Stated approximations: the shell and Barkas corrections are the ratio of PSTAR to this
formula at a few energies, interpolated in ``ln T`` (1.3 % at 5 MeV, 0.1 % at 50 MeV in
water); a medium PSTAR does not have takes water's ratio. Below :data:`BETHE_MIN_MEV`
every medium takes PSTAR's *water* shape, scaled to its own value there. Ions carry
Barkas' effective charge. Nuclear (elastic recoil) stopping is neglected (below 0.1 %
above 1 MeV).
"""

from __future__ import annotations

import functools
import math

import numpy as np

from pyradmc import ELECTRON_MASS_MEV
from pyradmc.data.berger_seltzer import TWO_PI_RE2_MC2, density_effect
from pyradmc.data.ions.species import PROTON_MASS_MEV, IonSpecies
from pyradmc.data.materials import (
    ADIPOSE,
    AIR,
    CORTICAL_BONE,
    MATERIALS,
    WATER,
    MaterialData,
)

__all__ = [
    "BETHE_MIN_MEV",
    "collision_spectrum",
    "effective_charge",
    "stopping_power",
    "straggling_moments",
    "velocity",
]

BETHE_MIN_MEV: float = 1.0
"""Equivalent proton energy below which the PSTAR water shape replaces Bethe."""

# NIST PSTAR electronic stopping power of liquid water, (T MeV, S MeV cm^2/g);
# doi:10.18434/T4NC7P, retrieved 2026-12-28.
_WATER_LOW = np.array(
    [
        (0.001, 133.7), (0.002, 189.1), (0.003, 231.6), (0.005, 299.0), (0.009, 401.2),
        (0.0125, 466.0), (0.0175, 537.2), (0.0225, 594.6), (0.0275, 642.1), (0.035, 698.9),
        (0.045, 753.8), (0.055, 790.1), (0.065, 811.9), (0.075, 822.3), (0.085, 823.9),
        (0.095, 819.0), (0.125, 780.1), (0.175, 695.9), (0.225, 628.6), (0.275, 573.7),
        (0.35, 507.5), (0.45, 440.1), (0.55, 388.8), (0.65, 348.9), (0.75, 317.2),
        (0.85, 291.4), (0.95, 270.0), (1.0, 260.6),
    ]
)  # fmt: skip


_ANCHOR_E = (1.0, 2.0, 4.0, 8.0, 20.0, 50.0)
# PSTAR electronic stopping power at those energies, by registry material (same source).
_PSTAR_ANCHORS: dict[int, tuple[float, ...]] = {
    WATER: (260.6, 158.5, 93.98, 54.56, 26.05, 12.44),
    AIR: (222.7, 137, 81.92, 47.81, 22.93, 10.98),
    ADIPOSE: (275.2, 166.7, 98.29, 56.73, 26.94, 12.82),
    CORTICAL_BONE: (219.4, 135.4, 81.37, 47.75, 23.06, 11.11),
}


def velocity(eps: float) -> tuple[float, float]:
    """Return ``(beta^2, gamma)`` at equivalent proton energy ``eps`` (MeV)."""
    gamma = 1.0 + eps / PROTON_MASS_MEV
    return 1.0 - 1.0 / (gamma * gamma), gamma


def effective_charge(eps: float, ion: IonSpecies) -> float:
    """Barkas' effective charge, ``z (1 - exp(-125 beta z^(-2/3)))``.

    Barkas, *Nuclear Research Emulsions* I (1963). Applied to ``z >= 2`` only: PSTAR's
    low-energy shape already contains the proton's own charge exchange.
    """
    if ion.z == 1:
        return 1.0
    beta = math.sqrt(velocity(eps)[0])
    return float(ion.z * (1.0 - math.exp(-125.0 * beta * ion.z ** (-2.0 / 3.0))))


def _max_transfer(beta2: float, gamma: float, mass_mev: float) -> float:
    """Largest energy an ion can give a free electron at rest, MeV."""
    r = ELECTRON_MASS_MEV / mass_mev
    return 2.0 * ELECTRON_MASS_MEV * beta2 * gamma * gamma / (1.0 + 2.0 * gamma * r + r * r)


def _bethe(eps: float, medium: MaterialData, i_mev: float, mass_mev: float) -> float:
    """Unit-charge Bethe mass stopping power without shell correction, MeV cm^2/g."""
    beta2, gamma = velocity(eps)
    eta2 = beta2 * gamma * gamma
    w_max = _max_transfer(beta2, gamma, mass_mev)
    # density_effect takes the electron's tau at the same beta*gamma.
    delta = density_effect(gamma - 1.0, medium.sternheimer)
    logarithm = math.log(2.0 * ELECTRON_MASS_MEV * eta2 * w_max / (i_mev * i_mev))
    number = 0.5 * logarithm - beta2 - 0.5 * delta
    return 2.0 * TWO_PI_RE2_MC2 * medium.electrons_per_gram / beta2 * number


@functools.cache
def _low_energy_ratio(material: int) -> tuple[float, ...]:
    """PSTAR over the uncorrected Bethe value, at the anchor energies."""
    source = material if material in _PSTAR_ANCHORS else WATER
    reference = MATERIALS[source]
    i_mev = reference.mean_excitation_mev
    return tuple(
        s / _bethe(e, reference, i_mev, PROTON_MASS_MEV)
        for e, s in zip(_ANCHOR_E, _PSTAR_ANCHORS[source], strict=True)
    )


def stopping_power(eps: float, material: int, i_mev: float, ion: IonSpecies) -> float:
    """Unrestricted electronic mass stopping power, MeV cm^2/g; see the module docstring."""
    charge2 = effective_charge(eps, ion) ** 2
    e = max(eps, BETHE_MIN_MEV)
    nodes = [*(math.log(a) for a in _ANCHOR_E), math.log(100.0)]
    ratio = float(np.interp(math.log(e), nodes, [*_low_energy_ratio(material), 1.0]))
    value = charge2 * ratio * _bethe(e, MATERIALS[material], i_mev, ion.mass_mev)
    if eps >= BETHE_MIN_MEV:
        return value
    log_e, log_s = np.log(_WATER_LOW[:, 0]), np.log(_WATER_LOW[:, 1])
    shape = math.exp(float(np.interp(math.log(eps), log_e, log_s))) / float(_WATER_LOW[-1, 1])
    return value * shape


def collision_spectrum(
    eps: float, medium: MaterialData, ion: IonSpecies
) -> tuple[float, float, float]:
    r"""Return ``(xi, W_max, beta^2)`` of the free-electron spectrum per g/cm^2.

    :math:`dN/dW = \xi (1 - \beta^2 W / W_{max}) / W^2`, with :math:`\xi = K n_e z^2 /
    \beta^2` (Vavilov, Sov. Phys. JETP 5 (1957) 749).
    """
    beta2, gamma = velocity(eps)
    xi = TWO_PI_RE2_MC2 * medium.electrons_per_gram * effective_charge(eps, ion) ** 2 / beta2
    return xi, _max_transfer(beta2, gamma, ion.mass_mev), beta2


def straggling_moments(eps: float, medium: MaterialData, ion: IonSpecies) -> tuple[float, float]:
    r"""Second and third cumulants of the energy loss per g/cm^2 (MeV^2, MeV^3).

    :math:`k_2 = \xi W_{max} (1 - \beta^2/2)` is Bohr's variance with its relativistic
    factor; :math:`k_3 = \xi W_{max}^2 (1/2 - \beta^2/3)`. Cumulants of independent
    path elements add, so a sampler that honours both is step-size invariant to third
    order. Stated approximation: electrons are free, no binding or shell correction.
    """
    xi, w_max, beta2 = collision_spectrum(eps, medium, ion)
    return xi * w_max * (1.0 - 0.5 * beta2), xi * w_max**2 * (0.5 - beta2 / 3.0)
