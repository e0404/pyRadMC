"""Class II condensed-history electron (and positron) transport.

One particle at a time, for the reference backend. The scheme, per docs/decisions.md:

- **Continuous** energy loss along each substep from the restricted collision
  stopping power (Berger-Seltzer, cut at ECUT), deposited at the two segment
  midpoints around the multiple-scattering hinge.
- **Discrete Moller events** above ECUT, distance-sampled with the restricted Moller
  cross-section; the delta ray is stacked, both outgoing directions from exact
  kinematics with back-to-back azimuths.
- **Random hinge** multiple scattering (PENELOPE-style; Salvat et al.,
  PENELOPE-2018, sec. 4.3, doi:10.1787/32da5043-en): the deflection for the whole
  substep is applied at a uniformly random point within it. The angular law is
  **Goudsmit-Saunderson** by default (exact for arbitrary step length, sampled
  from precomputed tables anchored to the scattering power; the shipped
  configuration since 2026-07-23); the Gaussian Fermi-Eyges hinge it replaced
  survives as the ``msc_model="gaussian"`` test instrument.
- **Discrete bremsstrahlung**, in one of two models, both normalized to the same
  radiative stopping power:

  - ``"thin-target"`` (see :mod:`pyradmc.physics.brems`): at most one photon per
    substep, emitted forward from the hinge point, Bernoulli probability matched to
    the radiative stopping power, ``1/k`` spectrum; the sub-PCUT remainder joins
    the continuous deposit.
  - ``"bethe-heitler"`` (see :mod:`pyradmc.physics.brems_bh`): a discrete channel
    distance-sampled together with Moller from the cross-section for photons above
    PCUT, the event at the end of the substep; photon energy from the screened
    Bethe-Heitler shape, emission angle from Koch & Motz formula 2BS, the electron
    not deflected; the radiative stopping power restricted to photons below PCUT
    joins the continuous deposit.
- **Positrons**, in one of two models (:mod:`pyradmc.physics_options`). Under
  either, a positron that reaches ECUT annihilates **at rest** into two
  back-to-back 511 keV photons where it stops, and one leaving the grid carries
  its annihilation energy (2 m_e c^2) out with it.

  - ``"moller-at-rest"``: **transported as an electron** (no Bhabha distinction
    — a stated, maintainer-approved approximation) and never annihilating in
    flight. An explicit choice since 2026-12-23.
  - ``"bhabha-in-flight"``, what ``"auto"`` selects (see :mod:`pyradmc.physics.bhabha`,
    :mod:`pyradmc.physics.annihilation`, :mod:`pyradmc.data.positron`): the
    continuous loss follows the positron's own restricted collision stopping
    power and range; the discrete collision is **Bhabha**, open from ECUT (not
    2 ECUT: the positron may hand over everything, and one left below ECUT stops
    there); and **two-photon annihilation in flight** competes with it as a
    second discrete channel, ending the positron and emitting two photons that
    carry its kinetic energy and both rest masses. What stays the *electron's*
    under this model, each a named approximation: the CSDA range that sets the
    substep length, the scattering power and the Goudsmit-Saunderson angular
    law (multiple scattering), the radiative stopping power and the
    bremsstrahlung model (either), and the dose-to-water stopping-power ratio.
    One- and three-photon annihilation are neglected.
- **Static magnetic field** (:mod:`pyradmc.physics.lorentz`; Bielajew 1988,
  doi:10.1007/978-1-4613-1059-4_19; Malkov & Rogers 2016, doi:10.1118/1.4954318):
  the field is sampled once per substep and each of the hinge's two straight chords
  is taken along the direction at its own midpoint — rotate about B by half the
  chord's gyration angle, drift, rotate by the other half — with the gyroradius at
  the chord's mid-energy. The direction is then exact and the end point within
  ``s theta^2/24`` of the arc. Multiple scattering and the field are decoupled within
  a substep, as in every production code; the decoupling error is bounded by the
  gyration-angle cap :data:`LORENTZ_STEP_ANGLE_MAX`. Outside the grid there is no
  field: a charged particle born outside flies straight to the entry face.
- **Chords across matching voxels**, on by default for clinical electron runs
  (maintainer decisions 2026-12-18, 2026-12-19 and 2026-12-21): the substep is capped
  at the next voxel face along its start direction, and with the rule off a hinge
  chord that the deflection (or, under a field, the bend) carries across a face is cut
  there. With ``matching_voxel_tolerance`` a tolerance (the engines' ``"auto"``
  resolves to 0.05 for electron and positron primaries at or below 30 MeV without a
  field, and to off otherwise; :func:`resolve_matching_voxel_tolerance`), it is cut
  there only if the voxel beyond does
  not match the substep's medium: same material, density within that tolerance
  relative (0: exact identity). Into matching voxels the chord walks on, and is cut
  at the first face whose next voxel does not match or that leaves the grid
  (:func:`~pyradmc.geometry.grid.chord_face_cut`); its loss is filed voxel by voxel
  in proportion to the path in each (:func:`deposit_chord`). Each such chord is
  charged at the substep's start medium and, under a non-uniform field map, keeps
  the field sampled at the substep's start; with a tolerance above 0 the first is
  an approximation of the size of the tolerance.
- **No electronuclear interactions**: an electron or positron loses energy and scatters
  only electromagnetically. Through the virtual-photon flux the neglected rate is about
  4 % of the (likewise neglected) photonuclear one; see AGENTS.md section 8.
- **Long exact-helix steps in exterior air**, a named approximation and the default
  under a uniform field (:mod:`pyradmc.geometry.exterior`; the engines warn once), taken
  in a voxel whose safety distance is non-zero; ``exterior_air=None`` on the engine
  turns it off. The substep is then limited by the energy fraction and that safety
  alone: no gyration cap, no voxel face. Path bounds displacement, so the whole step
  stays in the exterior. Each chord is the exact helix
  (:func:`~pyradmc.physics.lorentz.helix_chord`) at the chord's mid-energy radius.
  Hinge, loss, Moller, brems (either model) and the ledger are the ordinary loop's. What is
  approximate, and only here: **the deposit of a long step is not spatially resolved**
  (it files at the two chord midpoints, which lie in exterior voxels and never in the
  body, or along the straight chords under ``deposit_resolution_cm``, never along the
  arc), and **the whole step is charged at its start voxel's density and material**,
  though it may cross exterior voxels of other densities below the region's bound.
  Rotation draws no random number, and the hinge decouples from the field exactly as
  above, over a larger angle.

- **Air outside the grid** (``air_gap="transport"``, :mod:`pyradmc.physics_options`):
  with an :class:`~pyradmc.geometry.air_gap.AirGap`, the space inside its box and
  outside the grid is one more region the loop steps through, with every piece of
  the physics above, in a homogeneous medium of the air's material and density. A
  particle leaving the grid into the box is followed until it comes back into the
  grid or leaves the box; secondaries made in the air are stacked and transported
  like any other; energy deposited in the air (continuous loss, a particle ending
  there) is booked as escaped, since nothing scores outside the grid. The region's
  surface replaces the voxel face: a substep in the air is capped at the distance
  to the grid's entry face or the box's exit face
  (:func:`~pyradmc.geometry.air_gap.air_region_distance`), and a particle reaching
  it is carried across by the same nudge along the face normal, charged at the new
  side's density. Approximations of this model, named here where it is
  implemented: **the air is field-free** (as everywhere outside the grid, AGENTS.md
  section 8: under a magnetic field a particle leaving the grid moves straight in
  the air); and **a substep in the air is limited by the energy fraction, the
  region's surface and the AirGap's** ``max_substep`` **alone** (default
  :data:`~pyradmc.geometry.air_gap.AIR_SUBSTEP_MAX_CM`, 5 cm), where a voxel would
  also cap it at its face: each hinge gives the exact first two moments
  of its lateral displacement and the Goudsmit-Saunderson angle is exact at any
  length, but the shape of the spread converges only over several substeps, and
  every rate of a substep is read at its start energy over up to 5 cm (the cap's
  docstring has the measured convergence).

The loop is handed the run's resolved choice per process
(:mod:`pyradmc.physics_options`) and refuses a model it does not implement.

Substeps are limited four ways: a fraction of the CSDA range (energy-loss
accuracy), a mean-square hinge-angle ceiling (multiple-scattering accuracy — the
angular cap that replaced the historic half-voxel-edge limit; see
:data:`STEP_HINGE_THETA2_MAX`), a gyration-angle ceiling in a magnetic field
(:data:`LORENTZ_STEP_ANGLE_MAX`), and truncation at the next voxel face
(heterogeneity: a substep's density and material are those of the voxel it
runs in — exactly so without a field, and to within the chord's bend with one).
A long exterior-air step (above) replaces the last two with its safety distance.
The reference backend keeps the caps conservative; the Warp backend
mirrors this loop step for step and is validated against it — step aggressiveness
beyond it must be bought with better transport mechanics, not by loosening the
oracle.

Electrons at or below ECUT deposit their kinetic energy locally and terminate.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Collection
from typing import Literal, TypeAlias

import numpy as np
import numpy.typing as npt

from pyradmc import (
    ELECTRON_MASS_MEV,
    HIGH_ENERGY_PHYSICS_THRESHOLD_MEV,
    PHOTON_ROULETTE_MEV,
    PHOTON_ROULETTE_SURVIVAL,
    PHOTON_ROULETTE_WEIGHT_CAP,
)
from pyradmc.data.interface import CrossSectionSource
from pyradmc.geometry.air_gap import AIR_SUBSTEP_MAX_CM, AirGap
from pyradmc.geometry.field import MagneticField
from pyradmc.geometry.grid import (
    VoxelGrid,
    chord_face_cut,
    chord_voxel_step,
    distance_to_voxel_boundary,
    nudge_across_face,
    point_axis_index,
    slab_entry_distance,
    voxel_face_axis,
)
from pyradmc.physics.annihilation import (
    annihilation_direction_cosines,
    sample_annihilation_photon_energy,
)
from pyradmc.physics.bhabha import bhabha_direction_cosines, sample_bhabha_delta_energy
from pyradmc.physics.brems import (
    bremsstrahlung_step_parameters,
    sample_bremsstrahlung_energy,
    walked_emission_probability,
)
from pyradmc.physics.brems_bh import (
    sample_bethe_heitler_photon_energy,
    sample_bremsstrahlung_2bs_one_minus_cos_theta,
)
from pyradmc.physics.direction import rotate_direction, rotate_direction_one_minus_cos
from pyradmc.physics.lorentz import (
    gyroradius_cm,
    helix_chord,
    lorentz_rotation_angle,
    rotate_about_axis,
)
from pyradmc.physics.moller import moller_direction_cosines, sample_moller_delta_energy
from pyradmc.physics.msc import sample_hinge_cos_theta
from pyradmc.physics.path import sample_mean_free_paths
from pyradmc.physics.roulette import roulette_weight
from pyradmc.physics_options import (
    AUTO,
    CLINICAL_PHYSICS,
    PRIMARY_KINDS,
    ResolvedPhysics,
    above_high_energy_threshold,
    require_implemented,
)
from pyradmc.rng import RNGState, uniform
from pyradmc.transport.air import AirLedger, analytic_air_crossing
from pyradmc.transport.particles import (
    ELECTRON,
    PHOTON,
    DepositFn,
    DepositWeightFn,
    SpawnFn,
    annihilate_at_rest,
    unit_weight,
)

__all__ = [
    "AIR_GAP_MODELS",
    "AIR_SUBSTEP_MAX_CM",
    "AUTO_MATCHING_VOXEL_TOLERANCE",
    "BOUNDARY_NUDGE_CM",
    "BREMSSTRAHLUNG_MODELS",
    "GS_STEP_ENERGY_FRACTION",
    "LORENTZ_STEP_ANGLE_MAX",
    "MATCHING_VOXEL_TOLERANCE",
    "POSITRON_MODELS",
    "STEP_ENERGY_FRACTION",
    "STEP_HINGE_THETA2_MAX",
    "SUBSTEP_DEPOSIT_CAP",
    "MatchingVoxelTolerance",
    "check_matching_voxel_tolerance",
    "default_step_energy_fraction",
    "deposit_chord",
    "electron_steps",
    "resolve_matching_voxel_tolerance",
    "substep_deposit_count",
    "substep_piece_bounds",
    "substep_pieces",
]

AIR_GAP_MODELS: tuple[str, ...] = ("vacuum", "analytic", "transport")
"""The ``air_gap`` models the reference loops implement (:mod:`pyradmc.physics_options`).

Here and in :func:`pyradmc.transport.photon.photon_steps`, which flies
``"analytic"`` as vacuum: that crossing moves charged particles only."""

BREMSSTRAHLUNG_MODELS: tuple[str, ...] = ("thin-target", "bethe-heitler")
"""The bremsstrahlung models :func:`electron_steps` implements.

Must equal the registered set (``PHYSICS_MODELS["bremsstrahlung"].models``;
test-pinned). A model is implemented at the sites of :func:`electron_steps` marked
"bremsstrahlung model dispatch" — the discrete cross-section, the per-substep
radiative loss and emission decision, and the photon itself, at the hinge
(``"thin-target"``) or at the end of the substep (``"bethe-heitler"``) — and named
here.
"""

POSITRON_MODELS: tuple[str, ...] = ("moller-at-rest", "bhabha-in-flight")
"""The positron models :func:`electron_steps` implements.

Must equal the registered set (``PHYSICS_MODELS["positron"].models``;
test-pinned). A model is implemented at the sites of :func:`electron_steps`
marked "positron model dispatch" — the discrete cross-sections the flight is
sampled from, the range map of the continuous loss, and the event at the end of
the substep (Moller; or Bhabha, or annihilation in flight) — and named here.
Annihilation of a *stopped* positron is not model-dependent.
"""

STEP_ENERGY_FRACTION: float = 0.05
"""Maximum fraction of the CSDA range per substep under the Gaussian instrument.

Bounds the relative energy change per substep so that evaluating the stopping power,
Moller cross-section and scattering power at the substep's *initial* energy stays a
sub-percent approximation. Conservative on purpose, and frozen at the value the
Gaussian hinge was validated at: the retained instrument must keep meaning what it
meant when every paired GS-vs-Gaussian comparison was made against it.
"""

GS_STEP_ENERGY_FRACTION: float = 0.20
"""Maximum fraction of the CSDA range per substep under Goudsmit-Saunderson.

The shipped configuration. With the exact angular law the Gaussian-validity cap
does not apply, and 0.20 was validated as a package (2026-07-21/22): 3.07x fewer
substeps on the realistic 3 mm schedule with zero significant depth-drift bins,
R50/detour and PDD-gamma gates passing, +0.23 percent end-to-end on the tabulated
6 MV spectral thorax, and cross-backend chi-squared on both backends. Larger
fractions were measured to need path-length corrections that 0.20 does not.
"""


MatchingVoxelTolerance: TypeAlias = float | Literal["auto"] | None
"""What an engine accepts for ``matching_voxel_tolerance``: ``"auto"`` (the default,
:func:`resolve_matching_voxel_tolerance`), ``None`` (the rule off) or a tolerance."""


def check_matching_voxel_tolerance(tolerance: MatchingVoxelTolerance) -> None:
    """Refuse a ``matching_voxel_tolerance`` that is not ``"auto"``, ``None`` or finite >= 0.

    ``"auto"`` leaves the choice to :func:`resolve_matching_voxel_tolerance`; ``None``
    is the rule off; a finite tolerance ``>= 0`` is the rule on. A negative one would
    match nothing, which is the rule off by another name; NaN would silently match
    nothing and infinity any density; any other string is a typo. The engines call
    this before a run, since a kernel cannot raise.
    """
    if tolerance is None or tolerance == "auto":
        return
    given: object = tolerance  # an untyped caller may pass any other string
    if isinstance(given, str) or not math.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError(
            f"matching_voxel_tolerance must be {AUTO!r}, None or a finite number >= 0, "
            f"got {tolerance!r}"
        )


def resolve_matching_voxel_tolerance(
    requested: MatchingVoxelTolerance,
    *,
    max_energy_mev: float,
    primary_kinds: Collection[str],
    field: bool,
) -> tuple[float | None, str]:
    """Return the tolerance a run uses, and why: ``(tolerance or None, reason)``.

    Pure, and called once per run by both engines, before the Warp kernel is chosen,
    with the configuration they resolve the physics from: the source's maximum
    energy, the kinds the run starts (:func:`~pyradmc.physics_options.run_primary_kinds`)
    and whether the engine's magnetic field is nonzero anywhere.

    - An explicit ``None`` or tolerance is returned unchanged.
    - ``"auto"`` (the default, :data:`MATCHING_VOXEL_TOLERANCE`) resolves to
      :data:`AUTO_MATCHING_VOXEL_TOLERANCE` when every primary kind is an electron
      or a positron, the maximum energy is at or below
      :data:`pyradmc.HIGH_ENERGY_PHYSICS_THRESHOLD_MEV` (the energy test of
      :func:`~pyradmc.physics_options.resolve_physics`,
      :func:`~pyradmc.physics_options.above_high_energy_threshold`) and the field is
      zero or absent; to ``None`` otherwise. Maintainer decision 2026-12-21
      (docs/decisions.md, "The matching-voxel rule on by default for clinical
      electrons"): there the rule took the falloff of a clinical electron beam back
      to within 0.04 mm of the face-free run, where the cut chords read 0.1 to 0.45
      mm short, at about 2.2 times the CUDA run time. A photon run gains nothing
      measurable for its 2.0 times, nor a VHEE run for 1.5; in a field the rule's
      kernel spills registers (2.3 to 2.4 times), and that case was not measured
      for dose. The choice is accuracy-defining (AGENTS.md 2.8).

    The kinds are the ones the run's configuration declares, as for the physics: a
    source that sets ``Primary.kind`` per record without declaring
    :attr:`~pyradmc.geometry.source.Source.particle_kinds` is read as its fallback
    kind (a photon, unless the engine's ``primary_kind`` decides it), so its
    electrons do not switch the rule on. Declare the kinds to have them counted.

    The reason is commentary for the log and the provenance, never parsed.

    Raises
    ------
    ValueError
        For an invalid request (:func:`check_matching_voxel_tolerance`), and, under
        ``"auto"``, for an empty or unknown set of kinds or a non-positive or
        non-finite energy.
    """
    check_matching_voxel_tolerance(requested)
    if requested is None:
        return None, "rule off, set explicitly"
    if requested != "auto":
        return requested, "set explicitly"
    if not (math.isfinite(max_energy_mev) and max_energy_mev > 0.0):
        raise ValueError(f"max_energy_mev must be positive and finite, got {max_energy_mev}")
    kinds = frozenset(primary_kinds)
    if not kinds or not kinds <= frozenset(PRIMARY_KINDS):
        raise ValueError(
            f"primary_kinds must be a nonempty subset of {PRIMARY_KINDS}, got {sorted(kinds)}"
        )
    started = "/".join(kind for kind in PRIMARY_KINDS if kind in kinds)
    off = []
    if "photon" in kinds:
        off.append(f"{started} primaries, not only electrons and positrons")
    if above_high_energy_threshold(max_energy_mev):
        off.append(
            f"primaries up to {max_energy_mev:g} MeV, above the "
            f"{HIGH_ENERGY_PHYSICS_THRESHOLD_MEV:g} MeV threshold"
        )
    if field:
        off.append("a nonzero magnetic field")
    if off:
        return None, "auto: rule off, " + "; ".join(off)
    return AUTO_MATCHING_VOXEL_TOLERANCE, (
        f"auto: rule on at {AUTO_MATCHING_VOXEL_TOLERANCE:g}, {started} primaries up to "
        f"{max_energy_mev:g} MeV, at or below the {HIGH_ENERGY_PHYSICS_THRESHOLD_MEV:g} MeV "
        "threshold, no magnetic field"
    )


def default_step_energy_fraction(msc_model: str) -> float:
    """Resolve the per-model substep-fraction default.

    The two knobs are coupled: each angular model is validated *at* its
    fraction, so an unspecified ``step_energy_fraction`` follows the model —
    :data:`GS_STEP_ENERGY_FRACTION` for the shipped ``"gs"`` configuration,
    :data:`STEP_ENERGY_FRACTION` for the ``"gaussian"`` instrument. A shared
    default would silently run one model at the other's schedule.
    """
    return GS_STEP_ENERGY_FRACTION if msc_model == "gs" else STEP_ENERGY_FRACTION


STEP_HINGE_THETA2_MAX: float = 0.10
"""Maximum mean-square hinge deflection per substep, in rad^2. Gaussian model only.

The Gaussian random-hinge model's validity is *angular*, so the limiter is
angular: the substep is capped at ``theta2_max / (T(E) rho)`` with the mass
scattering power ``T``, bounding each hinge's accumulated ``<theta^2>``
directly. Because ``T ~ 1/E^2`` outruns the shrinking range, a
fraction-of-range cap alone lets hinge angles *grow* as the electron slows —
the low-energy under-ranging the R50 validation gate caught when the historic
half-voxel-edge cap (whose protection was an accident of voxel size; see the
a6b6c07 revert) was removed without a replacement.

**Where it binds.** Measured 2026-07-20 under the Highland scattering power
then in use: at the ``STEP_ENERGY_FRACTION`` of 0.05 the cap was *inert* in
every soft tissue (``s_theta / s_E >= 1.02`` pointwise over 0.2-20 MeV in
water, air, lung and adipose; the ratio is density-independent — it is a
property of the medium), binding first only in cortical bone below ~2.5 MeV.
With the Class-II transport-moment scattering power (2026-09),
``s_theta / s_E`` in water is 0.96 at 0.2 MeV, 1.01 at 0.5 MeV and rises
steeply above (about 4.8 at 10 MeV), so the angular cap binds only at the soft
end of the transported range. It re-binds at higher energies only for larger
fractions; the exact crossover is energy-dependent.

**Not applied under ``msc_model="gs"`` — the shipped default**:
Goudsmit-Saunderson samples the exact multiple-scattering angle for an
arbitrary step length, so the Gaussian-validity limit does not apply and the
energy-limited step stands (validated with the cap lifted: R50/detour and
PDD-gamma gates, and the tabulated 6 MV spectral thorax at fraction 0.20).
The cap therefore protects only the ``"gaussian"`` instrument path. The value
is validated by the R50/R_CSDA detour-factor gates; do not change it without
rerunning them.
"""

_ENTRY_NUDGE_CM = 1.0e-9  # same convention as the photon loop

LORENTZ_STEP_ANGLE_MAX: float = 0.2
"""Largest gyration angle (radians) a charged-particle substep may turn through.

In a static magnetic field every substep is also capped at ``s_B = 0.2 r_g`` with
``r_g`` the gyroradius at the substep's start energy (:mod:`pyradmc.physics.lorentz`).
The cap is what keeps the two straight chords of the random hinge close to the
gyration arc: each chord is taken along the direction at its own midpoint (rotate by
half the chord's angle, drift, rotate by the other half), which places its end point
within ``s theta^2 / 24`` of the exact arc and leaves the direction exact, so the
residual is second order in the angle. The value is the one Malkov & Rogers (2016,
Med. Phys. 43, 4447, doi:10.1118/1.4954318) validated for their higher-order EGSnrc
scheme: it passes the Fano test in a field to 0.1 % at ``delta_u = 0.2`` and stays
stable to 0.4, where the historical first-order scheme needed 0.02 at two to three
times the cost.

Where it binds: in water at 1.5 T, ``s_B`` is 0.63 mm at 1 MeV against the 0.9 mm
energy-limited GS step, so it shortens substeps below roughly 1.5 MeV; at 0.35 T it is
inert in tissue. In air the energy-limited step is metres and the voxel face bound the
substep before; now ``s_B`` does, so air costs several substeps per voxel. An
:class:`~pyradmc.geometry.exterior.ExteriorAirMap` lifts it in air far from the body,
where the chords are exact instead; it is not relaxed anywhere else.

Accuracy-defining (AGENTS.md 2.8): changing it needs the Fano-in-field gate and a
measurement on realistic spectral, heterogeneous geometry, never water alone.
"""

BOUNDARY_NUDGE_CM: float = 1.0e-4
"""Over-step past a voxel face when a substep is boundary-limited, in cm.

Added to the distance returned by
:func:`pyradmc.geometry.grid.distance_to_voxel_boundary` so a boundary-capped substep
lands just inside the next voxel rather than exactly on the face, where the half-open
lower-inclusive convention could otherwise trap an inward-facing electron at zero
distance. Unlike the entry nudge (which differs by backend for float32 reasons), this
is shared verbatim with the Warp kernel so both backends truncate at identical
positions; 1 micrometre is far below any voxel edge, and its short over-step is charged
to the crossed voxel's stopping power, so it is physically consistent, not a leak."""

MATCHING_VOXEL_TOLERANCE: MatchingVoxelTolerance = "auto"
"""The engines' default ``matching_voxel_tolerance``: ``"auto"``, resolved per run.

With a tolerance set (``>= 0``), a hinge chord is not cut at a voxel face into a
voxel of the substep's material whose density is within that fraction of the
substep's (:func:`~pyradmc.geometry.grid.chord_face_cut`; maintainer decisions
2026-12-18 and 2026-12-19, docs/decisions.md "Chords across matching voxels"). The
random hinge sets its deflection for the planned substep, and a chord cut at a face
walks less than that plan: on a regular lattice the cut is systematic, and a
zero-width electron pencil on a voxel corner read 2 to 7 % low in the distal falloff
at 6 to 20 MeV on 2 to 3 mm voxels. Between matching voxels there is no interface to
stop at, so the chord is walked in full, its deposit split at the faces it crosses.
Zero asks for the identical density and material, which is exact: the chord then
never leaves the medium its loss was charged in. A positive value lets a chord carry
its substep's density into a neighbour up to that fraction different (a CT
soft-tissue grid; the measured trade-off is in the decision record). ``None`` is the
rule off, every chord cut at the first face: the code before the rule, bit for bit.

``"auto"`` (maintainer decision 2026-12-21) switches the rule on at
:data:`AUTO_MATCHING_VOXEL_TOLERANCE` for a run whose primaries are all electrons or
positrons, at or below :data:`pyradmc.HIGH_ENERGY_PHYSICS_THRESHOLD_MEV`, without a
nonzero magnetic field, and leaves it off for every other run
(:func:`resolve_matching_voxel_tolerance`). The transport loops take the resolved
value and default to ``None``. Accuracy-defining (section 2.8)."""

AUTO_MATCHING_VOXEL_TOLERANCE: float = 0.05
"""The tolerance ``"auto"`` switches the matching-voxel rule on at: 5 % in density.

Maintainer decision 2026-12-21 (docs/decisions.md, "The matching-voxel rule on by
default for clinical electrons"). On the head-and-neck CT of the study (matRad
samples, 6 MeV) the high-dose rms dose error fell from 0.81 % (rule off) to 0.38 % at
0.05, against 0.52 % at 0.02 and 0.38 % at 0.1; on the three CTs 0.05 lets 66 to 79 %
of the in-body faces continue (84 to 88 % in soft tissue). It is the one value tested at an
interface: a Fano cavity whose density step lies just inside and just outside it
holds within 0.1 % (``tests/validation/test_fano_magnetic.py``). A chord continued
under it is charged at a density up to 5 % off. Accuracy-defining (section 2.8):
another value needs that interface gate repeated and the CT scan rerun."""


SUBSTEP_DEPOSIT_CAP = 1024
"""Upper bound on pieces per half-substep, so a mis-specified resolution cannot
explode the deposit count. Past it the deposit is coarser than asked — a resolution
shortfall, not a correctness failure."""


def substep_pieces(length: float, resolution: float) -> int:
    """Pieces to split a half-substep of ``length`` cm into; ``resolution <= 0`` gives 1.

    ``ceil(length / resolution)``, clamped to ``[1, SUBSTEP_DEPOSIT_CAP]``. Ceil, not
    round: a piece *longer* than the requested resolution is the failure this exists
    to prevent, so the count errs upward.

    Non-positive ``resolution`` is the "one midpoint deposit" sentinel rather than an
    error, because this is the form the Warp kernels compile (AGENTS.md 2.5) and a
    kernel cannot raise; the host API's ``None`` maps onto it, and the engines
    validate a caller's value before any launch. Keeping one function means host and
    device cannot disagree about how many deposits a step becomes.
    """
    if resolution <= 0.0:
        return 1
    # math.ceil returns an int on the host; under Warp it is a float ceil, and the
    # cast is what makes both return an index (as in point_axis_index).
    n = int(math.ceil(length / resolution))  # noqa: RUF046
    if n < 1:
        return 1
    if n > SUBSTEP_DEPOSIT_CAP:
        return SUBSTEP_DEPOSIT_CAP
    return n


def substep_piece_bounds(length: float, resolution: float, n: int, k: int) -> tuple[float, float]:
    """Start and end of piece ``k`` of ``n``, measured from the half-step's start, in cm.

    ``n`` is :func:`substep_pieces` of the same ``length`` and ``resolution``. The
    pieces are laid at a **fixed spacing**, ``resolution``, from the half-step's
    start, and the last piece takes the remainder, so every piece is at most
    ``resolution`` long and they tile ``[0, length]`` exactly. A single piece is the
    whole half-step (the plain midpoint deposit); past :data:`SUBSTEP_DEPOSIT_CAP`
    the pieces are equal, ``length / n``, longer than asked.

    Why a fixed spacing and not ``n`` equal pieces: half-steps start and end on
    voxel faces, and equal pieces of ``length / n`` (shorter than ``resolution``)
    are anchored at both ends. Against scoring bins aligned with those faces their
    midpoints then sit at a fixed phase, and the midpoint rule's error becomes a
    standing ripple at the voxel period instead of noise: the bins touching a face
    read low, those mid-voxel high (about +-4 % for 1 mm bins under 1 cm voxels at
    the suggested resolution of half a bin; docs/decisions.md). Pieces of exactly
    ``resolution`` laid from a face never straddle a bin edge when the resolution
    divides the bin width, which is what the scorers' suggested resolution
    guarantees (:func:`pyradmc.scoring.cylinder.common_bin_divisor`); a half-step
    starting elsewhere (at a hinge or an interaction) has a random phase. What
    stays is the oblique case: a piece crosses ``resolution * cos(theta)`` of depth,
    so a steeply inclined half-step from a face is no longer commensurate with the
    depth bins, a residual of second order in the angle.

    Pure and scalar, so the reference loop and the Warp kernel share one layout
    (AGENTS.md 2.5).
    """
    if n <= 1:
        return 0.0, length
    piece = length / float(n)
    if resolution > piece:
        piece = resolution
    # Both ends from the same product, so a piece's end is its successor's start
    # bit for bit and the shares tile the half-step without a seam.
    start = float(k) * piece
    if start > length:
        start = length
    end = float(k + 1) * piece
    if k == n - 1 or end > length:
        end = length
    return start, end


def substep_deposit_count(length: float, resolution: float | None) -> int:
    """Host wrapper over :func:`substep_pieces`: ``None`` means one midpoint deposit.

    Refuses a non-positive number, which is a caller error rather than a request for
    the default; ``None`` is how the default is spelled.
    """
    if resolution is None:
        return 1
    if resolution <= 0.0:
        raise ValueError(f"deposit resolution must be positive, got {resolution}")
    return substep_pieces(length, resolution)


def deposit_chord(
    file_piece: Callable[[float, float, float, float, float], float],
    x: float,
    y: float,
    z: float,
    ux: float,
    uy: float,
    uz: float,
    length: float,
    amount: float,
    first: float,
    grid: VoxelGrid,
) -> float:
    """File a chord's continuous loss voxel by voxel; returns what ``file_piece`` escaped.

    A chord that crosses faces into matching voxels (:func:`~pyradmc.geometry.grid.
    chord_face_cut`) is split at every face it crosses, and each piece takes its share
    of ``amount`` in proportion to its length, so no energy moves across a face
    whatever the deposit resolution. ``file_piece(px, py, pz, piece, share)`` files
    one piece that starts at ``(px, py, pz)`` (the loop's ``deposit_spread``, which
    lays its own resolution pieces from that start). ``first`` is the distance to the
    first face, as :func:`~pyradmc.geometry.grid.chord_face_cut` returned it; the faces
    after it come from :func:`~pyradmc.geometry.grid.chord_voxel_step`, the same walk
    the cut took. A chord that crosses no face (``length <= first``) is one piece,
    filed exactly as before. The last piece takes what the others left of
    ``amount``, so the pieces sum to it exactly.

    Host side of the kernel's ``_deposit_chord`` (statement for statement); the
    callback is what keeps this out of :mod:`pyradmc.geometry`.
    """
    # One file_piece call in one loop, as the kernel: there each call is inlined, and
    # the kernel's size costs registers (docs/decisions.md, "Chords across matching
    # voxels", performance). A chord that crosses no face makes one pass with the
    # whole chord: x + ux * 0.0 is x, length - 0.0 is length and the share is amount,
    # so it is filed exactly as before.
    axis = 0
    ix = iy = iz = 0
    if length > first:
        axis = voxel_face_axis(x, y, z, ux, uy, uz, *grid.origin, *grid.spacing, *grid.shape)
        # point_axis_index, as the kernel; the grid's voxel_index stays the substep's.
        ix = point_axis_index(x, grid.origin[0], grid.spacing[0], grid.shape[0])
        iy = point_axis_index(y, grid.origin[1], grid.spacing[1], grid.shape[1])
        iz = point_axis_index(z, grid.origin[2], grid.spacing[2], grid.shape[2])
    escaped = 0.0
    left = amount
    start = 0.0
    t = first
    done = False
    while not done:
        end = length
        share = left
        if t < length:
            end = t
            share = amount * ((t - start) / length)
        else:
            done = True
        escaped += file_piece(x + ux * start, y + uy * start, z + uz * start, end - start, share)
        if not done:
            left -= share
            start = t
            ix, iy, iz, t, axis = chord_voxel_step(
                x, y, z, ux, uy, uz, ix, iy, iz, axis, *grid.origin, *grid.spacing
            )
    return escaped


def electron_steps(
    is_positron: bool,
    energy: float,
    weight: float,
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
    spawn: SpawnFn,
    pcut: float,
    ecut: float,
    deposit_weight: DepositWeightFn = unit_weight,
    step_energy_fraction: float | None = None,
    msc_model: str = "gs",
    deposit_resolution_cm: float | None = None,
    field: MagneticField | None = None,
    exterior_safety: npt.NDArray[np.float64] | None = None,
    physics: ResolvedPhysics = CLINICAL_PHYSICS,
    air_gap: AirGap | None = None,
    matching_voxel_tolerance: float | None = None,
) -> float:
    """Transport one electron or positron; secondaries go to ``spawn``.

    Returns the weight-energy removed from the transported population: physical
    escape (for a positron including the 2 m_e c^2 of latent annihilation energy
    it carries out; a positron that annihilated, in flight or at rest, has handed
    that energy to its photons and books none) plus the net ledger effect of
    rouletting sub-threshold bremsstrahlung or annihilation photons at birth
    (see :mod:`pyradmc.transport.photon`). The
    electron itself never plays; its ``weight`` is constant and scales every
    deposit, so the engine's exact energy balance extends over this loop
    unchanged.

    ``deposit_weight`` (dose-to-water SPR; default dose-to-medium) is evaluated
    once per substep at the substep's *initial* energy and voxel material — the
    same (E, material) the restricted stopping power charged the continuous loss
    with, so the conversion undoes exactly the weighting the medium applied —
    and at the cutoff-clamped energy for local sub-threshold deposits.

    ``msc_model`` selects the multiple-scattering angular law: ``"gs"``
    (default — Goudsmit-Saunderson, the exact law for an arbitrary step
    length, adopted as the shipped configuration 2026-07-23 after the
    validation record in the R50/detour, PDD-gamma and tabulated-thorax
    gates) or ``"gaussian"`` (the small-angle random hinge it replaced,
    retained as the AGENTS.md 2.10 **test instrument**: a paired comparison
    against it isolates the angular model while the rest of the physics is
    held fixed, which is how the GS adoption itself was measured). Both
    consume exactly one uniform, so the random stream does not shift between
    them. Under ``"gs"`` the angular cap (:data:`STEP_HINGE_THETA2_MAX`) is
    **not applied** — it is a Gaussian-validity limit, and removing it is
    what lets the larger GS substep fraction actually grow the step.

    ``deposit_resolution_cm`` is the longest piece a half-substep's continuous
    energy loss may be filed as. ``None`` (the default) files the whole half-step
    as one point deposit at its midpoint — the behaviour every existing result was
    produced with, byte-identical. A value splits the half-step into equal pieces
    no longer than it and deposits an equal share at each piece's midpoint.

    This changes *where* energy is filed, never how much, and never the trajectory
    or the random stream: the substep length, the hinge, the scattering and the
    energy loss are all untouched, so a run with it set transports exactly the same
    histories. It matters only when dose is scored below the transport voxel scale,
    where the midpoint deposit prints the voxel lattice onto the dose profile (see
    the module tests). Set it to the finest bin the scorer resolves; leave it None
    when scoring at voxel resolution, where it would only cost time.

    ``step_energy_fraction`` overrides the per-model default
    (:func:`default_step_energy_fraction`; ``None`` resolves to the selected
    model's validated fraction) — a measurement instrument for substep
    resolution studies. Changing a *default* is a maintainer decision gated
    on the validation tier, not a knob turn.

    ``field`` is the static magnetic field the particle moves in, or ``None`` for
    the field-free world. It is world data handed down from the engine, never a
    per-run option (AGENTS.md 2.10). The Lorentz force does no work, so it enters
    only through the direction of each chord and the step cap that keeps the chord
    close to the gyration arc; the field-free path executes no field operation and
    draws no random number. An explicit zero field therefore reproduces ``None``
    byte for byte; the separate boundary and loss fixes can change historical
    field-free results (see CHANGELOG.md).

    ``exterior_safety`` is the per-voxel safety of an
    :class:`~pyradmc.geometry.exterior.ExteriorAirMap`, or ``None`` for the current
    stepping; the engines pass it only under a uniform non-zero field
    (:func:`~pyradmc.geometry.exterior.resolve_exterior_air`). Where it is positive the
    substep is the long exact-helix step of the module docstring.
    ``physics`` carries the run's resolved models
    (:class:`~pyradmc.physics_options.ResolvedPhysics`). This loop reads
    ``physics.bremsstrahlung`` for every particle and ``physics.positron`` for a
    positron; see :data:`BREMSSTRAHLUNG_MODELS` and :data:`POSITRON_MODELS`.

    ``air_gap`` is the engine's :class:`~pyradmc.geometry.air_gap.AirGap`, or
    ``None`` for vacuum outside the grid. Under ``physics.air_gap == "analytic"`` a
    particle that starts in its air crosses it in one sampled step before the
    vacuum flight (:func:`~pyradmc.transport.air.analytic_air_crossing`); the energy
    left in the air is booked as escaped. Under ``"transport"`` the particle is
    stepped through the air like through a voxel, in and out of the grid, until it
    stops or leaves the box (module docstring); what it leaves in the air is
    booked as escaped. Under ``"vacuum"`` it is not read.

    ``matching_voxel_tolerance`` switches on the matching-voxel rule
    (:data:`MATCHING_VOXEL_TOLERANCE`). The loop takes the value an engine resolved
    (:func:`resolve_matching_voxel_tolerance`), never ``"auto"``, and defaults to
    ``None``, off, for a caller that drives it directly. With a tolerance
    ``>= 0``, the relative density under which a neighbouring voxel of the same
    material *matches*, a hinge chord is not cut at a face into a matching voxel, and
    its deposit is split at the faces it crosses. Off, every chord is cut at the
    first face it reaches, the code before the option statement for statement. The
    air outside the grid and a long exterior-air step are unaffected.
    """
    if msc_model not in ("gaussian", "gs"):
        raise ValueError(f"unknown msc_model {msc_model!r}; expected 'gaussian' or 'gs'")
    where = "the reference electron loop"
    require_implemented("bremsstrahlung", physics.bremsstrahlung, BREMSSTRAHLUNG_MODELS, where)
    if is_positron:
        require_implemented("positron", physics.positron, POSITRON_MODELS, where)
    require_implemented("air_gap", physics.air_gap, AIR_GAP_MODELS, where)
    if step_energy_fraction is None:
        step_energy_fraction = default_step_energy_fraction(msc_model)
    if deposit_resolution_cm is not None and deposit_resolution_cm <= 0.0:
        raise ValueError(f"deposit resolution must be positive, got {deposit_resolution_cm}")
    # One float carries the option from here down, matching what the kernels take:
    # non-positive is the "single midpoint deposit" sentinel.
    resolution = 0.0 if deposit_resolution_cm is None else deposit_resolution_cm
    bethe_heitler = physics.bremsstrahlung == "bethe-heitler"
    # A positron under the model with its own collision physics; an electron, and
    # a positron under "moller-at-rest", take the electron arms everywhere below.
    in_flight = is_positron and physics.positron == "bhabha-in-flight"
    escaped = 0.0
    e = energy
    w = weight
    latent = 2.0 * ELECTRON_MASS_MEV if is_positron else 0.0
    # Path already walked in the current voxel that no substep has charged yet: the
    # nudge a face crossing carries the particle in by. It is charged here, at this
    # voxel's density, by the first substep taken in the voxel (see the hinge).
    carry = 0.0
    # Mean free paths left to the next discrete event, or negative before one is
    # drawn. Drawn when a substep first has a discrete channel, spent at each
    # substep's own cross-section over the path it actually walks (cut at a face
    # or not), and drawn afresh only after an event fires. Resampling it per
    # substep instead dropped events: a chord cut at a face ends at a point that
    # depends on the sampled flight (the hinge sits at a fraction of it), so the
    # walked path was not a stopping time of the event process (docs/decisions.md,
    # "Discrete events across a cut substep").
    mfp_left = -1.0

    # The analytic air crossing, for a particle that starts in the air gap: it ends
    # at the grid surface, and the vacuum flight below nudges it in.
    if physics.air_gap == "analytic" and air_gap is not None:
        e, x, y, z, ux, uy, uz, lost = analytic_air_crossing(
            e, x, y, z, ux, uy, uz, grid, air_gap, cross_sections, ecut, rng_state
        )
        escaped += w * lost
        if e <= 0.0:  # stopped in the air: a positron's latent energy goes too
            return escaped + w * latent

    # The air the particle is stepped through under "transport", or None: then
    # outside the grid is vacuum, and the world ends at the grid surface.
    air: AirGap | None = None
    if physics.air_gap == "transport":
        if air_gap is None:
            raise ValueError('air_gap="transport" needs the engine\'s AirGap')
        air = air_gap

    if air is None:
        # Vacuum flight for a primary born outside the phantom (electron beams).
        if not grid.contains(x, y, z):
            t = grid.distance_to_entry(x, y, z, ux, uy, uz)
            if math.isinf(t):
                return escaped + w * (e + latent)
            t += _ENTRY_NUDGE_CM
            x += t * ux
            y += t * uy
            z += t * uz
            if not grid.contains(x, y, z):
                return escaped + w * (e + latent)
    elif not air.contains(x, y, z):
        # Vacuum flight to the air box, for a particle born outside it.
        t = slab_entry_distance(x, y, z, ux, uy, uz, *air.lower, *air.upper)
        if math.isinf(t):
            return escaped + w * (e + latent)
        t += _ENTRY_NUDGE_CM
        x += t * ux
        y += t * uy
        z += t * uz
        if not air.contains(x, y, z):
            return escaped + w * (e + latent)

    def in_world(px: float, py: float, pz: float) -> bool:
        """Whether a position is still transported: in the grid, or in the air box."""
        if air is None:
            return grid.contains(px, py, pz)
        return air.contains(px, py, pz)

    def deposit_or_escape(px: float, py: float, pz: float, amount: float, factor: float) -> float:
        """Deposit at a point if it is inside the transport grid; else escaped.

        The scoring callback receives the position, not a voxel index: routing
        into the (possibly decoupled) scoring grid is the scorer's job.
        ``factor`` is the caller's deposit weight; escape stays physical.

        ``amount`` is the weighted energy ``w * E``. Nothing is filed unless the
        *unweighted* energy ``E`` is positive, decided from the signs of
        ``amount`` and ``w``: for ``w > 0`` exactly the former ``amount <= 0``
        skip, a zero-weight particle (``amount == 0``) is skipped as before, and
        a negative-weight particle (a derivative estimator's signed history)
        files its negative amount instead of losing it.
        """
        if w > 0.0:
            if amount <= 0.0:
                return 0.0
        elif amount >= 0.0:
            return 0.0
        if grid.contains(px, py, pz):
            deposit(px, py, pz, amount, factor * amount)
            return 0.0
        return amount

    def deposit_spread(
        px: float,
        py: float,
        pz: float,
        dx: float,
        dy: float,
        dz: float,
        length: float,
        amount: float,
        factor: float,
    ) -> float:
        """File one half-substep's loss along its path; returns escaped energy.

        ``(px, py, pz)`` is the half-step's *start* and ``length`` its length. The
        pieces are laid at the resolution from the start, the last taking the
        remainder (:func:`substep_piece_bounds`), and each piece's share, in
        proportion to its length, is deposited at its midpoint. A single piece
        reproduces the plain midpoint deposit exactly (its share is ``amount`` and
        ``0.5 * (0.0 + length)`` equals ``length / 2.0`` in IEEE arithmetic).
        """
        n = substep_pieces(length, resolution)
        out = 0.0
        for k in range(n):
            start, end = substep_piece_bounds(length, resolution, n, k)
            share = amount
            if n > 1:
                share = amount * ((end - start) / length)
            t = 0.5 * (start + end)
            out += deposit_or_escape(px + dx * t, py + dy * t, pz + dz * t, share, factor)
        return out

    def deposit_walked(
        px: float,
        py: float,
        pz: float,
        dx: float,
        dy: float,
        dz: float,
        length: float,
        amount: float,
        factor: float,
        first: float,
    ) -> float:
        """File a chord's loss: whole, or split at the faces it crossed (deposit_chord).

        ``first`` is the distance to the chord's first face; a chord no longer than
        that crossed none and is filed by ``deposit_spread`` exactly as before.
        """
        if length <= first:
            return deposit_spread(px, py, pz, dx, dy, dz, length, amount, factor)

        def piece(qx: float, qy: float, qz: float, part: float, share: float) -> float:
            return deposit_spread(qx, qy, qz, dx, dy, dz, part, share, factor)

        return deposit_chord(piece, px, py, pz, dx, dy, dz, length, amount, first, grid)

    def chord_cut(
        px: float,
        py: float,
        pz: float,
        dx: float,
        dy: float,
        dz: float,
        length: float,
        at_face: bool,
        medium_density: float,
        medium: int,
    ) -> tuple[float, int, float]:
        """Where a chord is cut: ``(cut, axis, first)`` (negative ``cut``: not cut).

        With the matching-voxel rule off (``matching_voxel_tolerance`` None) this is
        the rule before it, the same calls as before: cut at the first face if the
        chord reaches it, or ends within a nudge short of it when ``at_face``, and the
        chord is filed whole (``first`` infinite). With the rule on it is
        :func:`~pyradmc.geometry.grid.chord_face_cut` against the substep's medium.
        The Warp kernel compiles one or the other (``make_electron_kernel``).
        """
        if matching_voxel_tolerance is None:
            face = distance_to_voxel_boundary(
                px, py, pz, dx, dy, dz, *grid.origin, *grid.spacing, *grid.shape
            )
            if length >= face or (at_face and face - length <= BOUNDARY_NUDGE_CM):
                face_axis = voxel_face_axis(
                    px, py, pz, dx, dy, dz, *grid.origin, *grid.spacing, *grid.shape
                )
                return face, face_axis, math.inf
            return -1.0, 0, math.inf
        return chord_face_cut(
            px,
            py,
            pz,
            dx,
            dy,
            dz,
            length,
            at_face,
            BOUNDARY_NUDGE_CM,
            *grid.origin,
            *grid.spacing,
            *grid.shape,
            grid.density,
            grid.material,
            medium_density,
            medium,
            matching_voxel_tolerance,
        )

    def thin_target_photon(
        energy: float,
        reserve: float,
        px: float,
        py: float,
        pz: float,
        dx: float,
        dy: float,
        dz: float,
        medium: int,
    ) -> tuple[float, float]:
        """Emit one thin-target photon at a point; returns ``(k, escaped)``.

        1/k energy from the electron's ``energy``, one uniform, along ``(dx, dy,
        dz)``. ``reserve`` is the continuous loss the substep still owes (the
        second chord's, at the hinge): a sampled photon that would overdraw it is
        capped (a rare tail), and a capped photon at or below PCUT is not
        transportable and deposits at the point instead. The caller takes ``k``
        from the electron.
        """
        k = sample_bremsstrahlung_energy(energy, pcut, rng_state)
        k = min(k, energy - reserve)
        lost = 0.0
        if k > pcut:
            photon_w = w
            if k < PHOTON_ROULETTE_MEV and abs(w) < PHOTON_ROULETTE_WEIGHT_CAP:
                # Basic VR: roulette the soft bremsstrahlung photon at birth; the
                # ledger entry keeps the run's energy balance exact.
                photon_w = roulette_weight(w, PHOTON_ROULETTE_SURVIVAL, rng_state)
                lost += (w - photon_w) * k
            if photon_w != 0.0:
                spawn((PHOTON, k, photon_w, px, py, pz, dx, dy, dz))  # forward
        else:
            lost += deposit_or_escape(px, py, pz, w * k, deposit_weight(k, medium))
        return k, lost

    while True:
        # The air region the particle is in, or None in the grid (always None
        # unless the air is transported).
        region = air if air is not None and not grid.contains(x, y, z) else None
        if e <= ecut and region is not None:
            # Terminal in the air: the energy stays there, outside the scored grid,
            # and a positron annihilates at rest there; its photons are transported.
            left = AirLedger()
            if is_positron:
                annihilate_at_rest(
                    x,
                    y,
                    z,
                    rng_state,
                    left,
                    spawn,
                    pcut,
                    w,
                    deposit_weight(ELECTRON_MASS_MEV, region.material),
                )
            return escaped + w * e + left.energy
        if e <= ecut:
            # Terminal: local deposit; the current position is inside the grid.
            ix, iy, iz = grid.voxel_index(x, y, z)
            terminal_material = int(grid.material[ix, iy, iz])
            deposit(x, y, z, w * e, deposit_weight(e, terminal_material) * w * e)
            if is_positron:
                annihilate_at_rest(
                    x,
                    y,
                    z,
                    rng_state,
                    deposit,
                    spawn,
                    pcut,
                    w,
                    deposit_weight(ELECTRON_MASS_MEV, terminal_material),
                )
            return escaped

        ix, iy, iz = 0, 0, 0
        if region is not None:
            # The air is one homogeneous medium: no voxel, no face inside it.
            rho = region.density
            material = region.material
        else:
            ix, iy, iz = grid.voxel_index(x, y, z)
            rho = float(grid.density[ix, iy, iz])
            material = int(grid.material[ix, iy, iz])

        # --- magnetic field at the substep start -----------------------------------
        # Sampled once per substep and held over both chords (with a face-capped
        # substep a per-voxel map is then exact). A zero vector is the field-free
        # path: no cap, no rotation, no random number — byte-identical to ``None``.
        # The air outside the grid is field-free (module docstring).
        has_field = False
        b_mag = 0.0
        b_ux = 0.0
        b_uy = 0.0
        b_uz = 0.0
        if field is not None and region is None:
            bx, by, bz = field.sample(x, y, z)
            b2 = bx * bx + by * by + bz * bz
            if b2 > 0.0:
                b_mag = math.sqrt(b2)
                b_ux = bx / b_mag
                b_uy = by / b_mag
                b_uz = bz / b_mag
                has_field = True

        # Long exact-helix step in exterior air: positive means the whole of a path this
        # long from here is exterior (pyradmc.geometry.exterior). Zero is the current
        # stepping, and a field-free substep never reads the map.
        exterior = 0.0
        if has_field and exterior_safety is not None:
            exterior = float(exterior_safety[ix, iy, iz])

        # --- substep length --------------------------------------------------------
        range_cm = cross_sections.csda_range(e, material) / rho
        s_max = step_energy_fraction * range_cm
        if msc_model != "gs":
            # The angular cap is a *Gaussian-validity* limit (see
            # STEP_HINGE_THETA2_MAX): it exists because the small-angle hinge is
            # wrong at large per-step angles. Goudsmit-Saunderson is exact at
            # arbitrary angle, so under it the energy-limited step stands
            # (maintainer decision 2026-07-21; validated with the cap lifted on
            # the R50/detour and PDD-gamma gates and the tabulated spectral
            # thorax). The Gaussian branch is unchanged to the bit.
            s_theta = STEP_HINGE_THETA2_MAX / (
                cross_sections.scattering_power(e, material, ecut) * rho
            )
            s_max = min(s_max, s_theta)
        if region is not None:
            # In the air the region's surface is far: cap the substep so that the
            # hinges across a gap sum to a Gaussian spread (the AirGap's max_substep,
            # AIR_SUBSTEP_MAX_CM by default).
            s_max = min(s_max, region.max_substep)
        if has_field:
            # Curvature cap (LORENTZ_STEP_ANGLE_MAX): bound the gyration angle per
            # substep so each straight chord stays close to the arc it stands for.
            if exterior > 0.0:
                # The safety replaces the curvature cap: the chords below are exact at
                # any angle, so the cap has nothing left to protect.
                s_max = min(s_max, exterior)
            else:
                s_max = min(s_max, LORENTZ_STEP_ANGLE_MAX * gyroradius_cm(e, b_mag))
        # Cap at the next voxel face (plus the nudge across it) so the substep's
        # density and material stay those of the voxel it starts in. The distance
        # is taken along the pre-rotation direction: a bent chord can end up to
        # s*theta/2 (at most delta_u^2 r_g / 2, tens of microns at 1 MeV, 1.5 T)
        # off the straight-line prediction, so under a field the one-voxel
        # invariant holds to that tolerance and the next substep re-reads its
        # voxel — the stated approximation of this scheme.
        # A long step has no face cap: it crosses faces between exterior voxels freely.
        # In the air the region's surface is the face: the grid's entry face or the
        # box's exit face, whichever the path meets first.
        s_boundary = math.inf
        if region is not None:
            s_boundary = region.region_step(grid, x, y, z, ux, uy, uz)[0] + BOUNDARY_NUDGE_CM
        elif exterior <= 0.0:
            s_boundary = (
                distance_to_voxel_boundary(
                    x, y, z, ux, uy, uz, *grid.origin, *grid.spacing, *grid.shape
                )
                + BOUNDARY_NUDGE_CM
            )
        s_geometry = min(s_max, s_boundary)
        # Positron model dispatch (physics.positron), first site: the discrete
        # collision cross-section, and the annihilation channel beside it.
        # "moller-at-rest": a positron takes the electron's Moller cross-section
        # and has no second channel. "bhabha-in-flight": Bhabha, which is open
        # from ECUT rather than 2 ECUT, plus two-photon annihilation in flight;
        # both at the substep-start energy, like every rate of the substep.
        # (``sigma_moller`` is the collision channel's cross-section under either.)
        sigma_annihilation = 0.0
        if in_flight:
            sigma_moller = rho * cross_sections.bhabha_cross_section(e, material, ecut)
            sigma_annihilation = rho * cross_sections.annihilation_cross_section(e, material)
        else:
            sigma_moller = rho * cross_sections.moller_cross_section(e, material, ecut)
        # Bremsstrahlung model dispatch (physics.bremsstrahlung), first site.
        # "thin-target" has no discrete cross-section: its emission is decided per
        # substep below, and the flight is sampled from Moller alone.
        # "bethe-heitler": photons above PCUT are a discrete channel competing
        # with Moller, so the flight is sampled from the sum. Both halves of the
        # radiative split are read at this same (E, material, PCUT) — the pair
        # whose sum is the radiative stopping power. On a long exterior-air step
        # both are the start voxel's, like every other rate of that step: the
        # flight competes with the safety, the sub-PCUT loss is charged over the
        # whole step, and a photon is emitted where the step ends.
        sigma_discrete = sigma_moller
        sigma_brems = 0.0
        restricted_radiative = 0.0
        if bethe_heitler:
            brems_per_mass, restricted_radiative = cross_sections.bremsstrahlung_step_coefficients(
                e, material, pcut
            )
            sigma_brems = rho * brems_per_mass
            sigma_discrete = sigma_moller + sigma_brems
        if in_flight:
            # The flight competes among all the positron's discrete channels.
            sigma_discrete += sigma_annihilation
        s_interaction = math.inf
        if sigma_discrete > 0.0:
            if mfp_left < 0.0:
                mfp_left = sample_mean_free_paths(rng_state)
            s_interaction = mfp_left / sigma_discrete
        s = min(s_interaction, s_geometry)
        # A discrete event fires only if the sampled flight is the actual limiter — a
        # geometry-truncated substep ends at the boundary with no interaction.
        event_pending = s_interaction <= s_geometry

        # The face cap ends the substep a nudge past the face. That micron is a
        # geometric device for crossing, not path in this voxel: the chords split
        # and the loss covers the path *inside* this voxel, ``s_in``, plus any
        # ``carry`` — the nudge the particle entered this voxel by, charged now at
        # this voxel's density. (Charging the nudge at the old voxel's density let
        # electrons that range out in the last micron before an air face be carried
        # into the air with a sliver above ECUT and terminate there at water-density
        # rate: the last 10 % of the Fano violation in a 2 mm air gap. Splitting the
        # full s let the first chord overshoot the face on short final steps.)
        face_limited = s == s_boundary
        s_in = s - BOUNDARY_NUDGE_CM if face_limited else s
        crossing = False

        # --- continuous loss over the substep (exact, DPM-style) --------------------
        # E_end = r^-1(r(E) - rho*path) with the restricted-collision range, replacing
        # the first-order S(E_start)*rho*path linearization; the range-out shortening
        # is exact by the same map. Sempau et al. 2000, doi:10.1088/0031-9155/45/8/315.
        path = s_in + carry
        # Positron model dispatch, second site: the range map of the continuous
        # collision loss. "bhabha-in-flight" reads the positron's own (its
        # restricted stopping power differs from the electron's by a few
        # percent); the substep *length* above still came from the electron's
        # CSDA range, a named approximation of the model.
        if in_flight:
            available = cross_sections.positron_restricted_range(e, material, ecut)
        else:
            available = cross_sections.restricted_range(e, material, ecut)
        if rho * path >= available:
            # The electron ranges out inside this substep, in this voxel.
            s_in = max(available / rho - carry, 0.0)
            path = s_in + carry
            de = e - ecut
            event_pending = False
        elif in_flight:
            de = e - cross_sections.positron_energy_after_mass_path(e, material, ecut, rho * path)
        else:
            de = e - cross_sections.energy_after_mass_path(e, material, ecut, rho * path)
        # Bremsstrahlung model dispatch, second site: the radiative loss that stays
        # continuous, and the thin-target emission uniform.
        emit_probability = 0.0
        emit_draw = 1.0
        if bethe_heitler:
            # Only the radiative stopping power of photons below PCUT is charged
            # here; photons above it are the discrete channel. Charging the total
            # would count every transported photon twice. Over ``path``, like the
            # collision loss: the in-voxel path plus the nudge carried into it.
            continuous = de + restricted_radiative * rho * path
        else:
            # "thin-target": a Bernoulli emission per substep, one uniform; the
            # sub-PCUT remainder of the 1/k spectrum joins the continuous loss.
            # The uniform is drawn here and compared once the path the substep
            # walks is known (at the hinge, or where a field cuts the first chord).
            emit_probability, local_brems = bremsstrahlung_step_parameters(
                e, cross_sections.radiative_stopping_power(e, material), rho, path, pcut
            )
            continuous = de + local_brems
            emit_draw = uniform(rng_state)
        # Dose-to-water: one factor per substep, at the (E, material) that set the
        # stopping power above; 1.0 exactly under the dose-to-medium default.
        substep_factor = deposit_weight(e, material)

        # --- random hinge: move, deflect, move --------------------------------------
        # A chord that reaches a face stops on it and the particle is carried across
        # afterwards (or left just inside if terminal there). The carry's share of
        # the loss rides with the first chord: it was walked just behind it.
        s1 = uniform(rng_state) * s_in
        s2 = s_in - s1
        d1 = continuous * ((s1 + carry) / path) if path > 0.0 else 0.0
        d2 = continuous - d1
        carried = carry
        carry = 0.0

        # Under a field each chord is taken along the direction at its midpoint:
        # rotate by half the chord's gyration angle, drift, rotate by the other
        # half. The gyroradius is read at the chord's mid-energy (the hinge already
        # knows the chord's share of the loss), which is the energy half of the
        # midpoint rule. The Lorentz force does no work, so the loss is untouched.
        half = 0.0
        cut = False
        # Distance to the first face a chord crosses, when it was asked: a chord
        # walked past it into matching voxels files its deposit voxel by voxel.
        s1_first = math.inf
        if has_field:
            half = 0.5 * lorentz_rotation_angle(s1, gyroradius_cm(e - 0.5 * d1, b_mag), is_positron)
            ux, uy, uz = rotate_about_axis(ux, uy, uz, b_ux, b_uy, b_uz, half)
            if exterior <= 0.0:
                # The face cap was taken along the pre-rotation direction; the bent
                # chord may reach a face sooner. Stop there and end the substep (the
                # PENELOPE rule for an interface met before the hinge): the remainder
                # is transported from the new voxel with that voxel's medium. A face
                # into a matching voxel is no interface: the chord walks on through
                # it, and the hinge may then sit in that voxel (chord_face_cut).
                s1_cut, cut_axis, s1_first = chord_cut(
                    x, y, z, ux, uy, uz, s1, False, rho, material
                )
                if s1_cut >= 0.0:
                    d1 = d1 * (s1_cut / s1) if s1 > 0.0 else 0.0
                    s1 = s1_cut
                    cut = True
                    axis = cut_axis
                    # The first half-turn was the full chord's; make the whole turn the
                    # cut chord's, so direction and path stay on the same arc.
                    half = (
                        lorentz_rotation_angle(s1, gyroradius_cm(e - 0.5 * d1, b_mag), is_positron)
                        - half
                    )
        # A chord runs along the direction at its midpoint; a long step's is shortened
        # to the true helix displacement, whose midpoint is inside the safety ball, so
        # its deposit lands in an exterior voxel and never in the body.
        cx, cy, cz = ux, uy, uz
        if exterior > 0.0:
            cx, cy, cz = helix_chord(ux, uy, uz, b_ux, b_uy, b_uz, half)
        # Walked across faces into matching voxels, the loss is split at each face.
        escaped += deposit_walked(x, y, z, cx, cy, cz, s1, w * d1, substep_factor, s1_first)
        e -= d1
        x += cx * s1
        y += cy * s1
        z += cz * s1
        if has_field:
            ux, uy, uz = rotate_about_axis(ux, uy, uz, b_ux, b_uy, b_uz, half)
        if cut:
            # The flight spent on the cut chord; the event lies beyond the face.
            if mfp_left >= 0.0:
                mfp_left = max(mfp_left - sigma_discrete * s1, 0.0)
            # "thin-target": the substep walked the cut chord and the carry, and
            # emits over that path; the photon is born where the walk ended, along
            # the direction there (there is no hinge to put it at).
            if (
                not bethe_heitler
                and e > pcut
                and emit_draw < walked_emission_probability(emit_probability, s1 + carried, path)
            ):
                k, lost = thin_target_photon(e, 0.0, x, y, z, ux, uy, uz, material)
                escaped += lost
                e -= k
            # On the face: carry across, or stop just inside if terminal. The
            # micron walked across is charged by the next substep, in that voxel.
            # Along the face *normal*: along the direction, a grazing crossing moves
            # the coordinate by less than a float32 ulp and the particle never
            # leaves the face (see ``voxel_face_axis``).
            nudge = -BOUNDARY_NUDGE_CM if e <= ecut else BOUNDARY_NUDGE_CM
            dx, dy, dz = nudge_across_face(axis, ux, uy, uz, nudge)
            x += dx
            y += dy
            z += dz
            carry = BOUNDARY_NUDGE_CM
            if not in_world(x, y, z):
                return escaped + w * (e + latent)
            continue
        if not in_world(x, y, z):
            return escaped + w * (e + latent)

        mean_square = cross_sections.scattering_power(e, material, ecut) * rho * path
        # Both laws take the same <theta^2> and one uniform; see ``msc_model``.
        if msc_model == "gs":
            cos_hinge = cross_sections.sample_gs_cos_theta(mean_square, e, material, rng_state)
        else:
            cos_hinge = sample_hinge_cos_theta(mean_square, rng_state)
        phi = 2.0 * math.pi * uniform(rng_state)
        ux, uy, uz = rotate_direction(ux, uy, uz, cos_hinge, phi)

        # Bremsstrahlung model dispatch, third site. "thin-target": the emission is
        # decided over the path the substep walks
        # (pyradmc.physics.brems.walked_emission_probability), which depends on
        # whether a face will cut the second chord. A substep walks at most its plan
        # plus a nudge (a face-limited chord stretched onto its face), so a uniform
        # above that bound cannot emit and needs nothing more. Otherwise the second
        # chord is probed as it will be walked without a photon: its direction (under
        # a field, bent at the energy it has without one), its face and the cut rule
        # below, computed the same way. That is the path walked up to the emission.
        # An emitted photon: 1/k energy, born at the hinge along the post-hinge
        # direction, capped so the second chord's planned loss stays owed. The second
        # chord is then laid out at the energy left, as before. ("bethe-heitler" has
        # nothing here: its photon is the discrete event at the end of the substep.)
        if (
            not bethe_heitler
            and e > pcut
            and emit_draw
            < walked_emission_probability(emit_probability, path + BOUNDARY_NUDGE_CM, path)
        ):
            walked = path
            if exterior <= 0.0:
                probe_ux, probe_uy, probe_uz = ux, uy, uz
                if has_field:
                    probe_half = 0.5 * lorentz_rotation_angle(
                        s2, gyroradius_cm(e - 0.5 * d2, b_mag), is_positron
                    )
                    probe_ux, probe_uy, probe_uz = rotate_about_axis(
                        ux, uy, uz, b_ux, b_uy, b_uz, probe_half
                    )
                if region is not None:
                    probe_face = region.region_step(grid, x, y, z, probe_ux, probe_uy, probe_uz)[0]
                    if s2 >= probe_face or (face_limited and probe_face - s2 <= BOUNDARY_NUDGE_CM):
                        walked = s1 + carried + probe_face
                else:
                    probe_cut = chord_cut(
                        x, y, z, probe_ux, probe_uy, probe_uz, s2, face_limited, rho, material
                    )[0]
                    if probe_cut >= 0.0:
                        walked = s1 + carried + probe_cut
            if emit_draw < walked_emission_probability(emit_probability, walked, path):
                k, lost = thin_target_photon(e, d2, x, y, z, ux, uy, uz, material)
                escaped += lost
                e -= k

        half = 0.0
        if has_field:
            half = 0.5 * lorentz_rotation_angle(s2, gyroradius_cm(e - 0.5 * d2, b_mag), is_positron)
            ux, uy, uz = rotate_about_axis(ux, uy, uz, b_ux, b_uy, b_uz, half)
        # The hinge turned the particle; the face cap was taken along the old
        # direction, so the second chord can cross into the neighbouring voxel and
        # would carry this voxel's energy loss (and a range-out termination) into a
        # medium that may be a thousand times lighter. Stop at the face instead:
        # the loss along the shortened chord scales with its length, the untaken
        # part stays kinetic, and a discrete event sampled beyond the face is not
        # reached: the flight left over is carried into the next substep. This is
        # the second-leg interface rule of the random hinge (Salvat et al.,
        # PENELOPE-2018, sec. 4.3) and it closes the Fano test at air contrast.
        # A long step has no interface to stop at: the safety holds for the whole path.
        # A face into a matching voxel is no interface: the chord walks on through it
        # and is cut at the first face whose next voxel does not match, or that leaves
        # the grid (chord_face_cut; maintainer decision 2026-12-18). The deflection was
        # set for the planned path, so a chord cut short of it on a lattice of equal
        # voxels deflected too much per path walked. Between grid voxels only: the air
        # region keeps its surface as the face.
        cx, cy, cz = ux, uy, uz
        s2_first = math.inf
        if exterior > 0.0:
            cx, cy, cz = helix_chord(ux, uy, uz, b_ux, b_uy, b_uz, half)
        else:
            s2_cut = -1.0
            cut_axis = 0
            if region is not None:
                s2_face, cut_axis = region.region_step(grid, x, y, z, ux, uy, uz)
                if s2 >= s2_face or (face_limited and s2_face - s2 <= BOUNDARY_NUDGE_CM):
                    s2_cut = s2_face
            else:
                s2_cut, cut_axis, s2_first = chord_cut(
                    x, y, z, ux, uy, uz, s2, face_limited, rho, material
                )
            if s2_cut >= 0.0:
                # A face-limited substep ends on its face unless the hinge turned the
                # particle away from it by more than a nudge. The exact test alone is
                # not enough: a chord split leaves the particle a rounding residue
                # short of the face, the next substep then has no in-voxel path at all
                # and the exact test is false for ever, so the particle never moves.
                d2 = d2 * (s2_cut / s2) if s2 > 0.0 else 0.0
                s2 = s2_cut
                event_pending = False
                crossing = True
                axis = cut_axis
                if has_field:
                    half = (
                        lorentz_rotation_angle(s2, gyroradius_cm(e - 0.5 * d2, b_mag), is_positron)
                        - half
                    )
        # Walked across faces into matching voxels, the loss is split at each face, so
        # none of it moves across one. An event still pending fires at the chord's
        # end, in the matching voxel it reached.
        escaped += deposit_walked(x, y, z, cx, cy, cz, s2, w * d2, substep_factor, s2_first)
        e -= d2
        x += cx * s2
        y += cy * s2
        z += cz * s2
        # The flight spent on the path walked: both chords, the second cut or not
        # (never the nudge, a free move). An event fires where it is used up.
        if mfp_left >= 0.0:
            mfp_left = max(mfp_left - sigma_discrete * (s1 + s2), 0.0)
        if has_field:
            ux, uy, uz = rotate_about_axis(ux, uy, uz, b_ux, b_uy, b_uz, half)
        if crossing:
            # On the face: carry across (along the normal, see above), or stop just
            # inside if terminal; the micron is charged by the next substep there.
            # In the air the face is the grid's (carried into the grid) or the box's
            # (carried out of the world).
            nudge = -BOUNDARY_NUDGE_CM if e <= ecut else BOUNDARY_NUDGE_CM
            dx, dy, dz = nudge_across_face(axis, ux, uy, uz, nudge)
            x += dx
            y += dy
            z += dz
            carry = BOUNDARY_NUDGE_CM
        if not in_world(x, y, z):
            return escaped + w * (e + latent)

        # --- discrete event at the end of the substep ---------------------------------
        if not event_pending:
            continue
        mfp_left = -1.0  # fired: the next event's flight is drawn afresh
        # Which channel the pending event is. One uniform decides among the
        # channels the flight was sampled from, each at its substep-start value:
        #
        # - Positron model dispatch, third site. "bhabha-in-flight": annihilation
        #   with probability sigma_annihilation / sigma_discrete, bremsstrahlung
        #   (if it is a discrete channel) with sigma_brems / sigma_discrete, else
        #   Bhabha.
        # - Bremsstrahlung model dispatch, fourth site. "bethe-heitler": a photon
        #   with probability sigma_brems / sigma_discrete, else the collision.
        #   "thin-target" has no discrete bremsstrahlung and, for an electron,
        #   draws nothing: every pending event is Moller.
        annihilation_event = False
        brems_event = False
        if in_flight:
            pick = uniform(rng_state) * sigma_discrete
            annihilation_event = pick < sigma_annihilation
            brems_event = (not annihilation_event) and pick < sigma_annihilation + sigma_brems
        elif bethe_heitler:
            brems_event = uniform(rng_state) * sigma_discrete < sigma_brems

        if annihilation_event:
            if e > ecut:
                # Two-photon annihilation in flight, at the end of the substep (on a
                # long exterior-air step: at the chord end). The photons share the
                # kinetic energy and both rest masses, with polar angles from
                # energy-momentum conservation and back-to-back azimuths; the
                # positron ends here, and the 2 m_e c^2 it carried is in the
                # photons: it is not booked again (``latent`` is for a positron
                # that leaves the grid un-annihilated).
                k_first = sample_annihilation_photon_energy(e, rng_state)
                cos_first, cos_second = annihilation_direction_cosines(e, k_first)
                phi = 2.0 * math.pi * uniform(rng_state)
                for k, cos_photon, azimuth in (
                    (k_first, cos_first, phi),
                    (e + 2.0 * ELECTRON_MASS_MEV - k_first, cos_second, phi + math.pi),
                ):
                    photon_dir = rotate_direction(ux, uy, uz, cos_photon, azimuth)
                    if k > pcut:
                        photon_w = w
                        if k < PHOTON_ROULETTE_MEV and abs(w) < PHOTON_ROULETTE_WEIGHT_CAP:
                            # The softer photon of a slow positron can fall below
                            # the roulette threshold: the same game and signed
                            # ledger entry as a bremsstrahlung photon's.
                            photon_w = roulette_weight(w, PHOTON_ROULETTE_SURVIVAL, rng_state)
                            escaped += (w - photon_w) * k
                        if photon_w != 0.0:
                            spawn((PHOTON, k, photon_w, x, y, z, *photon_dir))
                    else:
                        # Not transportable (only for a PCUT above 255 keV).
                        escaped += deposit_or_escape(x, y, z, w * k, deposit_weight(k, material))
                return escaped
            # A positron already at or below ECUT (a thin-target photon at the hinge
            # took the rest) is stopped: the terminal branch annihilates it at rest.
            continue
        if brems_event:
            if e > pcut:
                # Photon energy from the screened shape at the electron's current
                # energy; emission angle from formula 2BS at that photon energy, about
                # the electron's direction, uniform azimuth. The electron keeps its
                # direction (stated approximation of the model) and pays k.
                screening = cross_sections.bremsstrahlung_screening(material)
                k = sample_bethe_heitler_photon_energy(e, pcut, *screening[:5], rng_state)
                one_minus_cos = sample_bremsstrahlung_2bs_one_minus_cos_theta(
                    e, k, screening.z_ratio, screening.g_nuc, rng_state
                )
                phi = 2.0 * math.pi * uniform(rng_state)
                photon_dir = rotate_direction_one_minus_cos(ux, uy, uz, one_minus_cos, phi)
                if k > pcut:
                    photon_w = w
                    if k < PHOTON_ROULETTE_MEV and abs(w) < PHOTON_ROULETTE_WEIGHT_CAP:
                        # Same game, same signed ledger entry as the thin-target
                        # photon; a negative-weight history keeps its sign.
                        photon_w = roulette_weight(w, PHOTON_ROULETTE_SURVIVAL, rng_state)
                        escaped += (w - photon_w) * k
                    if photon_w != 0.0:
                        spawn((PHOTON, k, photon_w, x, y, z, *photon_dir))
                else:
                    # A photon sampled at the cutoff itself is not transportable.
                    escaped += deposit_or_escape(x, y, z, w * k, deposit_weight(k, material))
                e -= k
            continue
        # Positron model dispatch, fourth site: the collision itself.
        if in_flight:
            # "bhabha-in-flight": the delta ray is an electron of ECUT up to the
            # positron's whole kinetic energy, so the gate is ECUT, not 2 ECUT. A
            # positron left at or below ECUT is stopped: the terminal branch
            # deposits what it kept and annihilates it at rest.
            if e > ecut:
                delta_energy = sample_bhabha_delta_energy(e, ecut, rng_state)
                cos_delta, cos_primary = bhabha_direction_cosines(e, delta_energy)
                phi = 2.0 * math.pi * uniform(rng_state)
                delta_dir = rotate_direction(ux, uy, uz, cos_delta, phi)
                spawn((ELECTRON, delta_energy, w, x, y, z, *delta_dir))
                ux, uy, uz = rotate_direction(ux, uy, uz, cos_primary, phi + math.pi)
                e -= delta_energy
        elif e > 2.0 * ecut:
            # "moller-at-rest" (and every electron): sampled as Moller.
            delta_energy = sample_moller_delta_energy(e, ecut, rng_state)
            cos_delta, cos_primary = moller_direction_cosines(e, delta_energy)
            phi = 2.0 * math.pi * uniform(rng_state)
            delta_dir = rotate_direction(ux, uy, uz, cos_delta, phi)
            spawn((ELECTRON, delta_energy, w, x, y, z, *delta_dir))
            ux, uy, uz = rotate_direction(ux, uy, uz, cos_primary, phi + math.pi)
            e -= delta_energy
