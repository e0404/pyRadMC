r"""The ``"analytic"`` air crossing on the host: from the air to the grid in one step.

The reference side of the ``air_gap="analytic"`` model
(:mod:`pyradmc.physics_options`); the Warp electron kernel compiled for the model
mirrors it statement for statement. A charged particle that starts outside the
grid, in the air of an :class:`~pyradmc.geometry.air_gap.AirGap`, and is aimed at
the grid, is moved to the grid surface in one crossing:

1. the straight path to the grid splits into a vacuum part (before the air box)
   and an in-air part of length ``L`` (:func:`~pyradmc.geometry.air_gap.air_path_length`);
2. the energy after the in-air mass path follows the CSDA range of the air,
   :math:`E_{out} = R^{-1}(R(E) - \\rho L)`, by bisection on the source's
   ``csda_range``; a particle whose range ends before the cutoff stops in the air;
3. the Fermi-Eyges offsets of both planes are sampled at the linear scattering
   power of the path's mid energy, :math:`\\rho\\, T/\\rho((E + E_{out})/2)`
   (:func:`~pyradmc.physics.air.sample_fermi_eyges_plane`, four uniforms);
4. the particle is placed at the end of the path with those offsets
   (:func:`~pyradmc.physics.air.air_passage`), from where the loop's ordinary
   vacuum flight takes it the remaining round-off distance into the grid.

The energy lost in the air is returned for the caller to book as escaped: it is
deposited outside the transport grid, where nothing scores. Stated approximations,
named here and in :mod:`pyradmc.physics.air`: Gaussian Fermi-Eyges scattering at
one energy, mean (CSDA) loss without straggling, no secondaries made in the air,
and a particle that stops in the air leaves nothing behind (a positron's
annihilation photons included). The class-II scattering power at ``ecut`` leaves
out the deflection of hard Moller collisions above the cut, a few percent of the
power in air.
"""

from __future__ import annotations

import math

from pyradmc.data.interface import CrossSectionSource
from pyradmc.geometry.air_gap import AirGap
from pyradmc.geometry.grid import VoxelGrid
from pyradmc.physics.air import air_passage, sample_fermi_eyges_plane
from pyradmc.rng import RNGState

__all__ = ["AirCrossing", "AirLedger", "analytic_air_crossing", "csda_energy_after"]


class AirLedger:
    """Deposit callback for energy left in the air: it is escaped, never scored.

    The ``"transport"`` model's step loops hand it, in place of the scorer, to the
    sites that deposit locally when the particle is in the air (an interaction
    there, a particle ending there): the air is outside the transport grid, where
    nothing scores, so the energy joins the escaped ledger the loop returns. Has
    the signature of :data:`~pyradmc.transport.particles.DepositFn` and books only
    the physical amount, like every escaped entry.
    """

    def __init__(self) -> None:
        """Start with nothing booked."""
        self.energy = 0.0

    def __call__(self, x: float, y: float, z: float, amount: float, scored: float) -> None:
        """Book ``amount`` (weight-energy, MeV) as left in the air."""
        self.energy += amount


_BISECTION_STEPS = 60  # halves the log-energy bracket below float64 resolution

AirCrossing = tuple[float, float, float, float, float, float, float, float]
"""``(energy, x, y, z, ux, uy, uz, lost)``: the state after the crossing and the
kinetic energy (per unit weight) left in the air."""


def csda_energy_after(
    cross_sections: CrossSectionSource, material: int, energy: float, mass_path: float, floor: float
) -> float:
    """Return the energy after ``mass_path`` g/cm^2 on the CSDA range, or 0 below ``floor``.

    Inverts ``csda_range`` by bisection in ``ln E`` between ``floor`` and
    ``energy``. A path that leaves less range than ``floor`` has returns 0: the
    particle stops.
    """
    target = cross_sections.csda_range(energy, material) - mass_path
    if target <= cross_sections.csda_range(floor, material):
        return 0.0
    lo, hi = math.log(floor), math.log(energy)
    for _ in range(_BISECTION_STEPS):
        mid = 0.5 * (lo + hi)
        if cross_sections.csda_range(math.exp(mid), material) < target:
            lo = mid
        else:
            hi = mid
    return math.exp(0.5 * (lo + hi))


def analytic_air_crossing(
    energy: float,
    x: float,
    y: float,
    z: float,
    ux: float,
    uy: float,
    uz: float,
    grid: VoxelGrid,
    air_gap: AirGap,
    cross_sections: CrossSectionSource,
    ecut: float,
    rng_state: RNGState,
) -> AirCrossing:
    """Cross the air to the grid; see the module docstring.

    A particle inside the grid, or aimed past it, or with no air on its way,
    returns unchanged with nothing lost and no random number drawn. One that
    stops in the air returns energy 0 and its whole kinetic energy as lost.
    """
    if grid.contains(x, y, z):
        return energy, x, y, z, ux, uy, uz, 0.0
    t_entry = grid.distance_to_entry(x, y, z, ux, uy, uz)
    if math.isinf(t_entry):
        return energy, x, y, z, ux, uy, uz, 0.0
    length = air_gap.path_length(x, y, z, ux, uy, uz, t_entry)
    if length <= 0.0:
        return energy, x, y, z, ux, uy, uz, 0.0
    e_out = csda_energy_after(
        cross_sections, air_gap.material, energy, air_gap.density * length, ecut
    )
    if e_out <= 0.0:
        return 0.0, x, y, z, ux, uy, uz, energy
    power = air_gap.density * cross_sections.scattering_power(
        0.5 * (energy + e_out), air_gap.material, ecut
    )
    offset_1, slope_1 = sample_fermi_eyges_plane(power, length, rng_state)
    offset_2, slope_2 = sample_fermi_eyges_plane(power, length, rng_state)
    vacuum = t_entry - length
    px, py, pz, dx, dy, dz = air_passage(
        x + vacuum * ux,
        y + vacuum * uy,
        z + vacuum * uz,
        ux,
        uy,
        uz,
        length,
        offset_1,
        slope_1,
        offset_2,
        slope_2,
    )
    return e_out, px, py, pz, dx, dy, dz, energy - e_out
