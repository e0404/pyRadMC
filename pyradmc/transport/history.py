"""One full coupled photon-electron history.

The stack orchestration over :func:`pyradmc.transport.photon.photon_steps` and
:func:`pyradmc.transport.electron.electron_steps`: photons spawn electrons and
positrons, electrons spawn bremsstrahlung photons and delta rays, positrons add
annihilation photons — this module just keeps popping until the family is exhausted.

Energy accounting is exact across the whole family: everything emitted by the source
is either deposited through the callback or returned as escaped.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from pyradmc.data.interface import CrossSectionSource
from pyradmc.geometry.air_gap import AirGap
from pyradmc.geometry.field import MagneticField
from pyradmc.geometry.grid import VoxelGrid
from pyradmc.physics_options import CLINICAL_PHYSICS, ResolvedPhysics
from pyradmc.rng import RNGState
from pyradmc.transport.electron import electron_steps
from pyradmc.transport.particles import (
    PHOTON,
    POSITRON,
    DepositFn,
    DepositWeightFn,
    StackEntry,
    unit_weight,
)
from pyradmc.transport.photon import photon_steps

__all__ = ["transport_history"]


def transport_history(
    kind: int,
    energy: float,
    x: float,
    y: float,
    z: float,
    ux: float,
    uy: float,
    uz: float,
    grid: VoxelGrid,
    cross_sections: CrossSectionSource,
    rng_state: RNGState,
    deposit: DepositFn,
    pcut: float,
    ecut: float,
    transport_electrons: bool = True,
    weight: float = 1.0,
    deposit_weight: DepositWeightFn = unit_weight,
    step_energy_fraction: float | None = None,
    deposit_resolution_cm: float | None = None,
    msc_model: str = "gs",
    matching_voxel_tolerance: float | None = None,
    field: MagneticField | None = None,
    exterior_safety: npt.NDArray[np.float64] | None = None,
    physics: ResolvedPhysics = CLINICAL_PHYSICS,
    air_gap: AirGap | None = None,
) -> float:
    """Transport one primary and all its descendants; returns the escaped energy.

    Parameters
    ----------
    kind
        ``PHOTON``, ``ELECTRON`` or ``POSITRON`` from
        :mod:`pyradmc.transport.particles`.
    energy
        Primary energy in MeV (kinetic, for charged particles).
    x, y, z, ux, uy, uz
        Start position (cm) and unit direction; outside the grid is vacuum, or
        the air of ``air_gap``.
    grid, cross_sections, rng_state, deposit
        As in the step loops.
    pcut, ecut
        Transport/production cutoffs in MeV. Accuracy-defining (AGENTS.md 2.8);
        always explicit here, defaulted only at the engine surface.
    transport_electrons
        False selects the KERMA approximation: charged secondaries deposit
        at their creation voxel. Explicit engine option per docs/decisions.md.
    weight
        Statistical weight of the primary (1.0 for analog beam sources; a
        phase-space record supplies its own). Descendants inherit it and the scorer
        sees weight-scaled (expected) energy throughout, so the returned escaped
        energy is weight-scaled too — callers must weight the emitted-energy book
        the same way for the energy ledger to balance.
    deposit_weight
        Scoring-output weight per deposit (dose-to-water SPR; the default books
        dose-to-medium). Applied by the step loops; see
        :mod:`pyradmc.scoring.dose_to_water`.
    step_energy_fraction
        Maximum fraction of CSDA range per electron substep; ``None`` resolves
        to the selected ``msc_model``'s validated fraction
        (:func:`~pyradmc.transport.electron.default_step_energy_fraction`).
    deposit_resolution_cm
        Longest piece a half-substep's continuous loss is filed as; ``None``
        (default) is the single midpoint deposit. See
        :func:`~pyradmc.transport.electron.electron_steps`.
    matching_voxel_tolerance
        The matching-voxel option as an engine resolved it (never ``"auto"``;
        :func:`~pyradmc.transport.electron.resolve_matching_voxel_tolerance`):
        ``None`` (default) off; a tolerance ``>= 0`` under which a neighbouring voxel
        of the same material matches, so a hinge chord is not cut at the face into it
        (:data:`~pyradmc.transport.electron.MATCHING_VOXEL_TOLERANCE`).
        See :func:`~pyradmc.transport.electron.electron_steps`, also for
        ``msc_model`` (default ``"gs"``, the shipped configuration).
    field
        Static magnetic field the charged particles move in, or ``None`` for the
        field-free world. Photons never see it; it is handed to
        :func:`~pyradmc.transport.electron.electron_steps` alone.
    exterior_safety
        Per-voxel safety of an exterior-air map, or ``None`` for the current stepping;
        handed to :func:`~pyradmc.transport.electron.electron_steps` alone.
    physics
        The run's resolved physics models, handed unchanged to both step loops;
        an engine resolves it once per run
        (:func:`~pyradmc.physics_options.resolve_physics`). The default is the
        clinical set, for callers that drive a history directly.
    air_gap
        The engine's :class:`~pyradmc.geometry.air_gap.AirGap`, or ``None``; handed
        to both step loops, which cross it under ``physics.air_gap``: under
        ``"transport"`` every particle is transported through it and what is left
        there is escaped; under ``"analytic"`` only the electron loop reads it and
        photons fly it as vacuum.
    """
    stack: list[StackEntry] = [(kind, energy, weight, x, y, z, ux, uy, uz)]
    escaped = 0.0
    first = True
    while stack:
        particle_kind, e, w, px, py, pz, dx, dy, dz = stack.pop()
        # Only the source photon is primary — the one particle that may split at
        # its first Compton (transport.photon). It is the initial stack entry,
        # popped first; everything after descends from an interaction. A charged
        # primary (electron-beam tests) is never primary in this sense, and its
        # bremsstrahlung photons must not split, so the flag is consumed here on
        # the first pop regardless of kind.
        is_primary = first and particle_kind == PHOTON
        first = False
        if particle_kind == PHOTON:
            escaped += photon_steps(
                e,
                w,
                px,
                py,
                pz,
                dx,
                dy,
                dz,
                grid,
                cross_sections,
                rng_state,
                deposit,
                stack.append,
                pcut,
                ecut,
                transport_electrons,
                is_primary=is_primary,
                deposit_weight=deposit_weight,
                physics=physics,
                air_gap=air_gap,
            )
        else:
            escaped += electron_steps(
                particle_kind == POSITRON,
                e,
                w,
                px,
                py,
                pz,
                dx,
                dy,
                dz,
                grid,
                cross_sections,
                rng_state,
                deposit,
                stack.append,
                pcut,
                ecut,
                deposit_weight=deposit_weight,
                step_energy_fraction=step_energy_fraction,
                deposit_resolution_cm=deposit_resolution_cm,
                msc_model=msc_model,
                field=field,
                matching_voxel_tolerance=matching_voxel_tolerance,
                exterior_safety=exterior_safety,
                physics=physics,
                air_gap=air_gap,
            )
    return escaped
