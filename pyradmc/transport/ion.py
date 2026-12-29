r"""Condensed-history ion transport: the reference step loop.

A Class-II scheme on the voxel grid, the ion counterpart of
:mod:`pyradmc.transport.electron` and simpler, because an ion neither turns around nor
starts a shower:

1. A step ends at the voxel face, at :data:`ION_STEP_ENERGY_FRACTION` of the energy, or
   at the next discrete event, whichever is nearest. The flight to the event is drawn
   once, in mean free paths, and spent over the steps (AGENTS.md section 8).
2. A random hinge applies the condensed Coulomb deflection; the second chord ends at the
   face it meets.
3. The loss over the walked path is the stopping power at mid-step, plus straggling with
   the path's own variance and third cumulant. It is filed at the hinge, which is
   uniform on the step.
4. Discrete events: single Coulomb scattering above the split angle, elastic scattering
   on hydrogen (both protons go on) and on nuclei (the recoil stays), and inelastic
   reactions, whose charged products are followed.
5. An ion whose remaining range is below :data:`ION_RANGE_CUT`, or whose energy is at the
   tables' lower end, stops where it is, with the LET of a full track end.
6. A neutron made in a reaction flies straight between collisions, which are drawn by
   Woodcock's method against the largest cross-section in the grid (:func:`neutron_majorant`),
   so that no voxel face stops it. A collision knocks a proton out of hydrogen, scatters
   elastically on a nucleus, or reacts; the charged products are followed as ions. Without
   a majorant neutrons are not followed.

Stated approximations: knock-on electrons are deposited where they are made (their range
is below 1 mm in water for protons under 150 MeV, 2.6 mm at 250 MeV); photons of a
reaction leave without a dose and are booked as ``neutral``; neutrons scatter on hydrogen
isotropically in the centre of mass and on nuclei with the protons' momentum transfer,
and below :data:`~pyradmc.data.ions.tables.NEUTRON_CUT_MEV` deposit their energy where they
are, as a stopping proton; the world outside the grid is vacuum, without a magnetic field.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
import numpy.typing as npt

from pyradmc.data.ions.species import PROTON_MASS_MEV
from pyradmc.data.ions.tables import COLUMNS, NEUTRON_CUT_MEV, IonTables
from pyradmc.geometry.grid import (
    VoxelGrid,
    distance_to_voxel_boundary,
    nudge_across_face,
    voxel_face_axis,
)
from pyradmc.physics.direction import rotate_direction_one_minus_cos
from pyradmc.physics.ion import (
    ion_grid_node,
    ion_grid_value,
    nucleus_elastic,
    proton_proton_elastic,
    sample_emission,
    sample_emission_count,
    sample_energy_loss,
    sample_hard_deflection,
    sample_soft_deflection,
)
from pyradmc.rng import RNGState, uniform

__all__ = [
    "ION_RANGE_CUT",
    "ION_STEP_ENERGY_FRACTION",
    "IonDeposit",
    "neutron_majorant",
    "transport_ion_history",
]

ION_STEP_ENERGY_FRACTION: float = 0.05
"""Largest mean energy loss of a step, relative to the energy. Accuracy-defining."""

ION_RANGE_CUT: float = 0.005
"""Remaining range, cm of unit-density material, below which an ion stops in place:
1.5 MeV for a proton in water. In lighter material it stays the same length, so that a
track end is never piled into one voxel of air."""

_NUDGE_CM = 1.0e-4

IonDeposit = Callable[[float, float, float, float, float, float, float, int], None]
"""``(x, y, z, energy, let, alpha, sqrt_beta, species)`` of one deposit; ``species`` is
-1 for recoils and fragments that are not followed, which no proton LET counts."""

_C = {name: k for k, name in enumerate(COLUMNS)}
_Entry = tuple[int, float, float, float, float, float, float, float]


def neutron_majorant(grid: VoxelGrid, tables: IonTables) -> npt.NDArray[np.float64]:
    """Largest total neutron cross-section of any voxel, 1/cm, on the neutron tables' grid.

    Interpolated like the cross-sections themselves it stays above each of them.
    """
    peak = [
        float(grid.density[grid.material == m].max(initial=0.0)) for m in range(tables.n_materials)
    ]
    total = tables.neutron_sigma.sum(axis=2) * np.array(peak)[:, None]
    return np.asarray(total.max(axis=0))


def transport_ion_history(
    species: int,
    energy: float,
    position: tuple[float, float, float],
    direction: tuple[float, float, float],
    grid: VoxelGrid,
    tables: IonTables,
    rng_state: RNGState,
    deposit: IonDeposit,
    step_fraction: float = ION_STEP_ENERGY_FRACTION,
    range_cut: float = ION_RANGE_CUT,
    majorant: npt.NDArray[np.float64] | None = None,
) -> tuple[float, float]:
    """Follow one particle and its descendants; return ``(escaped, neutral)`` energy.

    ``majorant`` is :func:`neutron_majorant`'s; without it neutrons are not followed.
    ``neutral`` is each reaction's incident energy less what its followed products carry, so
    it holds the photons and the Q-value, and the neutrons where they are not followed.
    Emission is inclusive, so it can be negative for one event and is right on average.
    """
    stack: list[_Entry] = [(species, energy, *position, *direction)]
    escaped = neutral = 0.0
    while stack:
        entry = stack.pop()
        if entry[0] == len(tables.species):
            if majorant is None:
                raise ValueError("a neutron needs a majorant")
            lost, gone = _flights(entry, grid, tables, rng_state, deposit, stack, majorant)
        else:
            lost, gone = _steps(entry, grid, tables, rng_state, deposit, stack,
                                step_fraction, range_cut, majorant is not None)  # fmt: skip
        escaped += lost
        neutral += gone
    return escaped, neutral


def _steps(
    entry: _Entry, grid: VoxelGrid, tab: IonTables, rng: RNGState, deposit: IonDeposit,
    stack: list[_Entry], step_fraction: float, range_cut: float, neutrons: bool,
) -> tuple[float, float]:  # fmt: skip
    """Follow one ion to its end, pushing its descendants on ``stack``."""
    sp, t, x, y, z, ux, uy, uz = entry
    ratio = float(tab.mass_ratio[sp])
    floor = 1.05 * ratio * math.exp(tab.log_eps_min)
    box = (*grid.origin, *grid.spacing, *grid.shape)

    def look(row: int, energy: float) -> Callable[[str], float]:
        i, w = ion_grid_node(energy / ratio, tab.log_eps_min, tab.inv_dlog, tab.n_nodes)
        return lambda name: ion_grid_value(tab.values, row, i, w, _C[name])

    if not grid.contains(x, y, z):
        d = grid.distance_to_entry(x, y, z, ux, uy, uz)
        if math.isinf(d):
            return t, 0.0
        x, y, z = x + (d + _NUDGE_CM) * ux, y + (d + _NUDGE_CM) * uy, z + (d + _NUDGE_CM) * uz
    flight = -math.log(1.0 - uniform(rng))
    while grid.contains(x, y, z):
        ix, iy, iz = grid.voxel_index(x, y, z)
        rho, mat = float(grid.density[ix, iy, iz]), int(grid.material[ix, iy, iz])
        row = sp * tab.n_materials + mat
        q = look(row, t)
        if q("range") < range_cut * min(1.0, rho) or t <= floor:
            deposit(x, y, z, t, q("let_end"), q("alpha_end"), q("sqrt_beta_end"), sp)
            return 0.0, 0.0
        stop = q("stop")
        face = distance_to_voxel_boundary(x, y, z, ux, uy, uz, *box)
        plan = min(face, step_fraction * t / (stop * rho))
        q = look(row, t - 0.5 * stop * rho * plan)
        sig_hard, sig_h, sig_el, sig_in = q("sig_hard"), q("sig_h"), q("sig_el"), q("sig_in")
        sigma = sig_hard + sig_h + sig_el + sig_in
        step = plan
        fires = flight < sigma * rho * plan
        if fires:
            step = flight / (sigma * rho)
        aims_at_face = not fires and plan == face

        # The hinge: uniform on the step, where the loss is filed too.
        first = uniform(rng) * step
        x, y, z = x + first * ux, y + first * uy, z + first * uz
        hx, hy, hz = x, y, z
        bend = sample_soft_deflection(q("soft") * rho * step, rng)
        phi = 2.0 * math.pi * uniform(rng)
        ux, uy, uz = rotate_direction_one_minus_cos(ux, uy, uz, bend, phi)
        rest = step - first
        face = distance_to_voxel_boundary(x, y, z, ux, uy, uz, *box)
        # A step capped at a face goes on to it: the bend moved it by a second-order bit.
        crosses = face <= rest or (aims_at_face and face <= 1.05 * rest + _NUDGE_CM)
        walked = first + rest
        if crosses:
            axis = voxel_face_axis(x, y, z, ux, uy, uz, *box)
            nx, ny, nz = nudge_across_face(axis, ux, uy, uz, _NUDGE_CM)
            x, y, z = x + face * ux + nx, y + face * uy + ny, z + face * uz + nz
            # The nudge's progress along the track is path, and is charged.
            walked = first + face + abs(nx * ux + ny * uy + nz * uz)
        else:
            x, y, z = x + rest * ux, y + rest * uy, z + rest * uz

        # Stopping power at the middle of the walked, not the planned, path.
        # On two faces at once the plan is zero, and so is the difference.
        mid = stop + (q("stop") - stop) * walked / max(plan, 1.0e-30)
        loss = sample_energy_loss(
            mid * rho * walked, q("strag2") * rho * walked, q("strag3") * rho * walked, t, rng
        )
        deposit(hx, hy, hz, loss, q("let"), q("alpha"), q("sqrt_beta"), sp)
        t -= loss
        if t <= 0.0:
            return 0.0, 0.0
        if not fires or crosses:
            flight = max(0.0, flight - sigma * rho * walked)
            continue

        flight = -math.log(1.0 - uniform(rng))
        pick = uniform(rng) * sigma
        phi = 2.0 * math.pi * uniform(rng)
        if pick < sig_hard:
            bend = sample_hard_deflection(q("hard_lo"), q("hard_hi"), q("chi_a2"), rng)
            ux, uy, uz = rotate_direction_one_minus_cos(ux, uy, uz, bend, phi)
        elif pick < sig_hard + sig_h:
            t, bend, t2, bend2 = proton_proton_elastic(t, PROTON_MASS_MEV, rng)
            other = rotate_direction_one_minus_cos(ux, uy, uz, bend2, phi + math.pi)
            stack.append((sp, t2, x, y, z, *other))
            ux, uy, uz = rotate_direction_one_minus_cos(ux, uy, uz, bend, phi)
        elif pick < sig_hard + sig_h + sig_el:
            slope, share, wide = (float(v) for v in tab.elastic_shape[mat])
            t, bend, recoil = nucleus_elastic(
                t, slope, share, wide, float(tab.recoil_mass[mat]), PROTON_MASS_MEV, rng
            )
            _file_recoil(tab, mat, x, y, z, recoil, deposit)
            ux, uy, uz = rotate_direction_one_minus_cos(ux, uy, uz, bend, phi)
        else:
            here = (sp, t, x, y, z, ux, uy, uz)
            return 0.0, _react(0, mat, here, tab, rng, deposit, stack, neutrons)
    return t, 0.0


def _flights(
    entry: _Entry, grid: VoxelGrid, tab: IonTables, rng: RNGState, deposit: IonDeposit,
    stack: list[_Entry], majorant: npt.NDArray[np.float64],
) -> tuple[float, float]:  # fmt: skip
    """Follow one neutron to its end, pushing the charged products on ``stack``."""
    sp, t, x, y, z, ux, uy, uz = entry
    if not grid.contains(x, y, z):
        d = grid.distance_to_entry(x, y, z, ux, uy, uz)
        if math.isinf(d):
            return t, 0.0
        x, y, z = x + (d + _NUDGE_CM) * ux, y + (d + _NUDGE_CM) * uy, z + (d + _NUDGE_CM) * uz
    while True:
        if t < NEUTRON_CUT_MEV:
            mat = int(grid.material[grid.voxel_index(x, y, z)])
            _file_end(tab, tab.proton, mat, x, y, z, t, deposit, tab.proton)
            return 0.0, 0.0
        i, w = ion_grid_node(t, tab.neutron_log_min, tab.neutron_inv_dlog, majorant.size)
        top = float(majorant[i]) * (1.0 - w) + float(majorant[i + 1]) * w
        if top <= 0.0:
            return t, 0.0
        flight = -math.log(1.0 - uniform(rng)) / top
        x, y, z = x + flight * ux, y + flight * uy, z + flight * uz
        if not grid.contains(x, y, z):
            return t, 0.0
        ix, iy, iz = grid.voxel_index(x, y, z)
        rho, mat = float(grid.density[ix, iy, iz]), int(grid.material[ix, iy, iz])
        sig_h, sig_el, sig_in = (
            rho * ion_grid_value(tab.neutron_sigma, mat, i, w, k) for k in range(3)
        )
        pick = uniform(rng) * top
        if pick >= sig_h + sig_el + sig_in:
            continue  # a virtual collision
        phi = 2.0 * math.pi * uniform(rng)
        if pick < sig_h:
            t, bend, t2, bend2 = proton_proton_elastic(t, PROTON_MASS_MEV, rng)
            other = rotate_direction_one_minus_cos(ux, uy, uz, bend2, phi + math.pi)
            stack.append((tab.proton, t2, x, y, z, *other))
        elif pick < sig_h + sig_el:
            slope, share, wide = (float(v) for v in tab.elastic_shape[mat])
            t, bend, recoil = nucleus_elastic(
                t, slope, share, wide, float(tab.recoil_mass[mat]), PROTON_MASS_MEV, rng
            )
            _file_recoil(tab, mat, x, y, z, recoil, deposit)
        else:
            here = (sp, t, x, y, z, ux, uy, uz)
            return 0.0, _react(1, mat, here, tab, rng, deposit, stack, True)
        ux, uy, uz = rotate_direction_one_minus_cos(ux, uy, uz, bend, phi)


def _react(
    projectile: int, mat: int, entry: _Entry, tab: IonTables, rng: RNGState,
    deposit: IonDeposit, stack: list[_Entry], neutrons: bool,
) -> float:  # fmt: skip
    """End ``entry`` in a reaction, push its products and return the energy left over."""
    _, t, x, y, z, ux, uy, uz = entry
    i, w = ion_grid_node(t, tab.emit_log_min, tab.emit_inv_dlog, tab.emit_local.shape[1])
    target = projectile * tab.n_materials + mat
    spent = t * float(tab.emit_local[target, i] * (1.0 - w) + tab.emit_local[target, i + 1] * w)
    _file_recoil(tab, mat, x, y, z, spent, deposit)
    for channel in range(tab.n_channels):
        kind = int(tab.emit_species[channel])
        if kind == len(tab.species) and not neutrons:
            continue
        r = target * tab.n_channels + channel
        mean = float(tab.emit_yield[r, i] * (1.0 - w) + tab.emit_yield[r, i + 1] * w)
        for _ in range(sample_emission_count(mean, rng)):
            share, bend = sample_emission(
                tab.emit_x, tab.emit_slope, r, i, w, tab.emit_x.shape[2] - 1, rng
            )
            phi = 2.0 * math.pi * uniform(rng)
            out = rotate_direction_one_minus_cos(ux, uy, uz, bend, phi)
            stack.append((kind, share * t, x, y, z, *out))
            spent += share * t
    return t - spent


def _file_recoil(
    tab: IonTables, mat: int, x: float, y: float, z: float, energy: float, deposit: IonDeposit
) -> None:
    """File a recoil or unfollowed fragment as the end of a track of the heaviest species.

    Stated approximation: its LET and biological weight are the heaviest transported
    ion's (alphas, by default) at the same energy.
    """
    _file_end(tab, len(tab.species) - 1, mat, x, y, z, energy, deposit, -1)


def _file_end(
    tab: IonTables, sp: int, mat: int, x: float, y: float, z: float, energy: float,
    deposit: IonDeposit, counts_as: int,
) -> None:  # fmt: skip
    """Deposit ``energy`` in place, as species ``sp`` would over the rest of its track."""
    eps = max(energy / float(tab.mass_ratio[sp]), 1.0e-6)
    i, w = ion_grid_node(eps, tab.log_eps_min, tab.inv_dlog, tab.n_nodes)
    row = sp * tab.n_materials + mat
    end = [ion_grid_value(tab.values, row, i, w, _C[c])
           for c in ("let_end", "alpha_end", "sqrt_beta_end")]  # fmt: skip
    deposit(x, y, z, energy, end[0], end[1], end[2], counts_as)
