r"""Electronic stopping power and collision straggling of ions, in closed form.

The Bethe formula with the Sternheimer density effect and a shell correction fitted to NIST
PSTAR, for the media of :mod:`pyradmc.data.materials`:

.. math::

    \frac{S}{\rho} = \frac{K n_e z^2}{\beta^2} \left[ \tfrac12
        \ln\frac{2 m_e c^2 \beta^2 \gamma^2 W_{max}}{I^2} - \beta^2
        - \frac{\delta}{2} + \Delta L \right]

(ICRU Report 49, 1993; Workman et al. (PDG), PTEP 2022, 083C01, sec. 34,
doi:10.1093/ptep/ptac097).

Stated approximations: the shell and Barkas corrections are one term with two constants per
medium, :func:`shell_correction` (1.3 % at 5 MeV, 0.1 % at 50 MeV in water), which leaves up
to 0.5 % to PSTAR below 3 MeV and 0.12 % above; a medium PSTAR does not have takes water's.
Below :data:`BETHE_MIN_MEV` every medium takes the shape of water, :func:`low_energy_shape`
(within 1.7 % of PSTAR), scaled to its own value there. Ions carry
Barkas' effective charge. Nuclear (elastic recoil) stopping is neglected (below 0.1 %
above 1 MeV).
"""

from __future__ import annotations

import math
from collections.abc import Sequence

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
    "low_energy_shape",
    "shell_correction",
    "stopping_power",
    "straggling_moments",
    "velocity",
]

BETHE_MIN_MEV: float = 1.0
"""Equivalent proton energy below which the PSTAR water shape replaces Bethe."""

# Fitted by tools/proton/fit_stopping.py, 2026-12-29, to NIST PSTAR's electronic stopping power
# (doi:10.18434/T4NC7P). The formulas are at shell_correction and low_energy_shape.
_SHELL: dict[int, tuple[float, float]] = {
    WATER: (0.4, 2.77),
    AIR: (0.43, 2.37),
    ADIPOSE: (0.29, 1.76),
    CORTICAL_BONE: (0.69, 5.47),
}
_LOW_ENERGY = (4086.0, 0.4935, 61.52, 2.093, 88.64)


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


def shell_correction(eps: float, constants: tuple[float, float]) -> float:
    r"""Shell and Barkas corrections to the stopping number: :math:`-(c/T)(1 - e^{-T/T_1})`.

    The leading term of the shell correction falls as :math:`1/\beta^2`, hence as ``1/T``.
    """
    c, t1 = constants
    return -c / eps * (1.0 - math.exp(-eps / t1))


def low_energy_shape(eps: float, constants: Sequence[float] = _LOW_ENERGY) -> float:
    r"""Proton stopping power of water below 1 MeV, MeV cm^2/g.

    The form of Varelas & Biersack, Nucl. Instrum. Meth. 79 (1970) 213, that ICRU Report 49
    uses: :math:`1/S = 1/S_l + 1/S_h`, :math:`S_l = a_0 T^{a_1}`, :math:`S_h = (a_2/T)
    \ln(1 + a_3/T + a_4 T)`.
    """
    a = constants
    low = a[0] * eps ** a[1]
    high = a[2] / eps * math.log(1.0 + a[3] / eps + a[4] * eps)
    return float(low * high / (low + high))


def stopping_power(
    eps: float,
    material: int,
    i_mev: float,
    ion: IonSpecies,
    shell: tuple[float, float] | None = None,
) -> float:
    """Unrestricted electronic mass stopping power, MeV cm^2/g; see the module docstring.

    ``shell`` replaces the medium's constants of :func:`shell_correction`; the fit uses it.
    """
    e = max(eps, BETHE_MIN_MEV)
    medium = MATERIALS[material]
    per_number = 2.0 * TWO_PI_RE2_MC2 * medium.electrons_per_gram / velocity(e)[0]
    correction = shell_correction(e, shell or _SHELL.get(material, _SHELL[WATER]))
    value = _bethe(e, medium, i_mev, ion.mass_mev) + per_number * correction
    value *= effective_charge(eps, ion) ** 2
    if eps >= BETHE_MIN_MEV:
        return value
    return value * low_energy_shape(eps) / low_energy_shape(BETHE_MIN_MEV)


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
