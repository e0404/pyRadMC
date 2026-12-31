"""Transport kernels: the compiled mirror of the reference step loops.

Kernel bodies sequence the same single-source physics functions as
:mod:`pyradmc.transport.photon` and :mod:`pyradmc.transport.electron` — the
behavioural specification — with three structural substitutions, and nothing
physical decided here (AGENTS.md section 3):

data access
    Table lookups (:mod:`pyradmc.data.tables`) instead of host method calls.
secondaries
    Persistent queues between separate photon and electron kernels instead of a
    per-history stack (the divergence mitigation the plan schedules first). Each
    queued particle carries its own RNG stream, derived from its parent's via
    ``spawn_stream``; combined with fixed-point scoring, the result is
    bit-reproducible on one device no matter how threads are scheduled.
scoring
    ``atomic_add`` of int64 fixed-point quanta (:data:`ENERGY_QUANTUM_MEV`).
    Integer addition is associative, so the accumulated maps are independent of
    thread interleaving — this is what makes the within-device reproducibility of
    AGENTS.md 2.3 *enforceable* on CUDA, where float atomics are not.

Numerical deviations from the reference loop, each documented where used:

- Transport arithmetic is float32; statistical equivalence with the float64
  reference is asserted by the chi-squared oracle, never bit equality (AGENTS.md
  2.3).
- The module compiles with ``fast_math`` (approximate transcendentals and
  division; see the ``set_module_options`` site). Within-device bit
  reproducibility is unaffected — one fixed binary — and the water dose-to-water
  factor returns an exact 1.0 without dividing, preserving that pinned identity.
- The entry nudge is 1e-4 cm instead of the reference's 1e-9 cm: a nudge below
  float32 resolution at centimetre coordinates would be lost in rounding and
  photons entering exactly on the surface would be dropped. 1 micrometre remains
  far below any voxel size or mean free path this engine sees.
- The majorant sanity check cannot raise from a kernel; it increments a violation
  counter that the engine turns into the same ``RuntimeError`` after the batch.

This module is Warp kernel code: exempt from ``mypy --strict`` (AGENTS.md 5).
"""

from __future__ import annotations

import math

import warp as wp

from pyradmc import (
    ELECTRON_MASS_MEV,
    PHOTON_ROULETTE_MEV,
    PHOTON_ROULETTE_SURVIVAL,
    PHOTON_ROULETTE_WEIGHT_CAP,
    PHOTON_SPLIT_N,
)
from pyradmc.backends.warp.physics import warp_physics
from pyradmc.data.interface import _GS_BINS_PER_LOG, _GS_THETA2_MIN, PhotonProcess
from pyradmc.data.materials import WATER
from pyradmc.geometry.field import FIELD_NONE
from pyradmc.rng.warp_shim import WarpRNGState, init_slot, spawn_stream, uniform
from pyradmc.transport.electron import (
    BOUNDARY_NUDGE_CM,
    LORENTZ_STEP_ANGLE_MAX,
    STEP_HINGE_THETA2_MAX,
)
from pyradmc.transport.particles import ELECTRON, PHOTON, POSITRON

__all__ = [
    "AIR_GAP_ANALYTIC",
    "AIR_GAP_TRANSPORT",
    "AIR_GAP_VACUUM",
    "BREMS_BETHE_HEITLER",
    "BREMS_THIN_TARGET",
    "DRAIN_ELECTRON_COUNT",
    "DRAIN_LAST_BUSY_ROUND",
    "DRAIN_OVERFLOW",
    "DRAIN_PHOTON_COUNT",
    "DRAIN_STATUS_SLOTS",
    "ENERGY_QUANTUM_MEV",
    "KERNEL_PHYSICS_CODES",
    "LEPTONS_BOTH",
    "LEPTONS_ELECTRONS",
    "LEPTONS_POSITRONS",
    "PAIR_BETHE_HEITLER",
    "PAIR_UNIFORM_SPLIT",
    "POSITRON_BHABHA_IN_FLIGHT",
    "POSITRON_MOLLER_AT_REST",
    "TRUNCATION_TARGET_THREADS",
    "ElectronModelTables",
    "GridInfo",
    "PhotonModelTables",
    "Queue",
    "Tables",
    "accumulate_dij_batch",
    "accumulate_run_batch",
    "column_max",
    "compact_column",
    "compact_column_chunked",
    "count_kept_per_chunk",
    "count_kept_per_column",
    "electron_kernel",
    "electron_kernel_for",
    "fill_float64",
    "fill_int32",
    "fill_int64",
    "finalize_run",
    "generate_beamlet_lattice",
    "generate_from_exit_buffer",
    "generate_from_upload",
    "generate_parallel_beam",
    "generate_pencil_beam",
    "generate_spectral_beam",
    "generate_spectral_beamlets",
    "generate_spectral_masked_beam",
    "list_positrons",
    "make_beamlet_generator_kernel",
    "make_electron_kernel",
    "make_generator_kernel",
    "make_photon_kernel",
    "photon_kernel",
    "photon_kernel_for",
    "retire_queue",
    "snapshot_drain_status",
    "splits_positrons",
    "truncation_chunk_layout",
]

ENERGY_QUANTUM_MEV: float = 1.0e-9
"""Fixed-point scoring quantum. Deposits are rounded to the nearest quantum in
float64, so the per-deposit error is at most 5e-10 MeV — orders below the float32
transport arithmetic. int64 headroom: ~9e18 quanta = 9e9 MeV per voxel per batch."""

_INV_QUANTUM = 1.0 / ENERGY_QUANTUM_MEV

# --- physics model codes -------------------------------------------------------
# The run's resolved physics models (pyradmc.physics_options) reach the kernels as
# ints on the ``Tables`` struct: ``tab.brems_model``, ``tab.pair_model`` and
# ``tab.positron_model`` (the air-gap code travels beside the struct on the host,
# see ``Tables``). These are the values those fields take. No kernel reads
# them: the engine does, to pick the kernels compiled for those models
# (``photon_kernel_for``, ``electron_kernel_for``), and inside a kernel the model
# is a compile-time constant resolved at the sites marked "model dispatch"
# (``make_photon_kernel`` for pair production, ``make_electron_kernel`` for
# bremsstrahlung and the positron). Which *particle* a thread carries is run-time
# data, so inside a kernel compiled for a positron model the positron's arm is
# still guarded by ``is_positron``.
BREMS_THIN_TARGET = 0
BREMS_BETHE_HEITLER = 1
PAIR_UNIFORM_SPLIT = 0
PAIR_BETHE_HEITLER = 1
POSITRON_MOLLER_AT_REST = 0
POSITRON_BHABHA_IN_FLIGHT = 1

# Which of the electron queue's particles a kernel transports (make_electron_kernel).
LEPTONS_BOTH = 0
LEPTONS_ELECTRONS = 1
LEPTONS_POSITRONS = 2
AIR_GAP_VACUUM = 0
AIR_GAP_ANALYTIC = 1
AIR_GAP_TRANSPORT = 2

KERNEL_PHYSICS_CODES: dict[str, dict[str, int]] = {
    "bremsstrahlung": {"thin-target": BREMS_THIN_TARGET, "bethe-heitler": BREMS_BETHE_HEITLER},
    "pair": {"uniform-split": PAIR_UNIFORM_SPLIT, "bethe-heitler": PAIR_BETHE_HEITLER},
    "positron": {
        "moller-at-rest": POSITRON_MOLLER_AT_REST,
        "bhabha-in-flight": POSITRON_BHABHA_IN_FLIGHT,
    },
    "air_gap": {
        "vacuum": AIR_GAP_VACUUM,
        "analytic": AIR_GAP_ANALYTIC,
        "transport": AIR_GAP_TRANSPORT,
    },
}
"""Process -> model name -> the code the kernels implement it under.

The Warp side of the registration table: it must name exactly the registered
models (``PHYSICS_MODELS``; test-pinned), and the engine refuses a resolved model
that has no entry here before any launch, because a kernel cannot raise. A new
model gets a constant above, an entry here, and its arm at the marked sites of the
kernel, selected at compile time (:func:`make_photon_kernel`,
:func:`make_electron_kernel`).
"""

_ENTRY_NUDGE_CM = 1.0e-4
"""float32 entry nudge; see the module docstring for why it exceeds the reference's."""

_MAJORANT_TOLERANCE = 1.0e-9  # same relative headroom as the reference loop

_INFINITY_CM = 1.0e30
"""Sentinel threshold for a missed grid: slab_entry_distance returns +inf, and any
comparison against this finite bound classifies it without needing isinf in-kernel."""

# This engine never differentiates: skip warp's default adjoint (backward) kernel
# compilation, which costs ~3x on the cold module compile and buys nothing here.
#
# fast_math: approximate transcendentals/division on the transport kernels —
# measured 14-23% wall time on the latency-bound transport (2026-07-18). This is
# a *documented numerical deviation* in the sense of the module docstring: results
# stay bit-reproducible within one device (one fixed binary; AGENTS.md 2.3), the
# cross-target claim was always statistical-only, and the chi-squared and
# energy-balance suites gate the equivalence. The pre-solve module must NOT take
# this option: its attenuation mode is test-pinned float32-exact against the host.
_MODULE_OPTIONS = {"enable_backward": False, "fast_math": True}
wp.set_module_options(_MODULE_OPTIONS)

_p = warp_physics()

# Bound at module level so the kernel bodies below read like the reference loops.
sample_path_length = _p.sample_path_length
sample_mean_free_paths = _p.sample_mean_free_paths
select_photon_process = _p.select_photon_process
sample_compton_energy_ratio = _p.sample_compton_energy_ratio
compton_cos_theta = _p.compton_cos_theta
compton_electron_cos_theta = _p.compton_electron_cos_theta
sample_rayleigh_cos_theta = _p.sample_rayleigh_cos_theta
sample_coherent_cos_theta_form_factor = _p.sample_coherent_cos_theta_form_factor
rotate_direction = _p.rotate_direction
rotate_direction_one_minus_cos = _p.rotate_direction_one_minus_cos
sample_isotropic_direction = _p.sample_isotropic_direction
sample_moller_delta_energy = _p.sample_moller_delta_energy
moller_direction_cosines = _p.moller_direction_cosines
sample_hinge_cos_theta = _p.sample_hinge_cos_theta
sample_gs_cos_theta_grid = _p.sample_gs_cos_theta_grid
bremsstrahlung_step_parameters = _p.bremsstrahlung_step_parameters
sample_bremsstrahlung_energy = _p.sample_bremsstrahlung_energy
walked_emission_probability = _p.walked_emission_probability
sample_bethe_heitler_photon_energy = _p.sample_bethe_heitler_photon_energy
sample_bremsstrahlung_2bs_one_minus_cos_theta = _p.sample_bremsstrahlung_2bs_one_minus_cos_theta
sample_bhabha_delta_energy = _p.sample_bhabha_delta_energy
bhabha_direction_cosines = _p.bhabha_direction_cosines
sample_annihilation_photon_energy = _p.sample_annihilation_photon_energy
annihilation_direction_cosines = _p.annihilation_direction_cosines
sample_pair_electron_energy = _p.sample_pair_electron_energy
sample_pair_one_minus_cos_theta = _p.sample_pair_one_minus_cos_theta
roulette_weight = _p.roulette_weight
lookup_1d = _p.lookup_loglinear_1d
lookup_2d = _p.lookup_loglinear_2d
point_inside = _p.point_inside
point_axis_index = _p.point_axis_index
cylinder_contains = _p.cylinder_contains
cylinder_radius_squared = _p.cylinder_radius_squared
edge_bin_index = _p.edge_bin_index
substep_pieces = _p.substep_pieces
substep_piece_bounds = _p.substep_piece_bounds
field_at = _p.field_at
gyroradius_cm = _p.gyroradius_cm
helix_chord = _p.helix_chord
lorentz_rotation_angle = _p.lorentz_rotation_angle
rotate_about_axis = _p.rotate_about_axis
slab_entry_distance = _p.slab_entry_distance
air_path_length = _p.air_path_length
sample_fermi_eyges_plane = _p.sample_fermi_eyges_plane
air_passage = _p.air_passage
air_region_distance = _p.air_region_distance
air_region_face_axis = _p.air_region_face_axis
box_exit_distance = _p.box_exit_distance
box_exit_axis = _p.box_exit_axis
distance_to_voxel_boundary = _p.distance_to_voxel_boundary
voxel_face_axis = _p.voxel_face_axis
nudge_across_face = _p.nudge_across_face
chord_face_cut = _p.chord_face_cut
chord_voxel_step = _p.chord_voxel_step
fan_primary = _p.fan_primary


@wp.struct
class GridInfo:
    """Scalar grid metadata; the density/material arrays travel separately.

    Carries the transport grid (always ``mode == 0``) and the *scoring* geometry,
    which may be rectilinear (``mode == 0``, the default) or a cylindrical
    depth-by-radial-shell binning (``mode == 1``; see
    :mod:`pyradmc.scoring.cylinder`). One struct rather than two because the single
    routing point that reads it — :func:`_scoring_index` — is the only place either
    geometry is interpreted, and every kernel signature that carries a grid stays
    unchanged.

    In cylindrical mode ``z_lo``/``z_hi`` stay the depth extent and ``nz`` the depth
    bin count, but the bins themselves are graded — a kernel database wants fine bins
    through the build-up region and coarse ones in the tail — so their boundaries come
    from ``z_edges`` rather than from a single ``sz``. The ``x_*``/``y_*`` fields are
    unused; the lateral fields below replace them.

    The static magnetic field travels here too (``b_*``), for the same reason: the
    electron kernel is the single reader and every signature stays unchanged.
    ``b_mode`` is one of the :mod:`pyradmc.geometry.field` mode constants;
    ``FIELD_NONE`` (the field-free world) leaves the remaining members inert and
    unread, like the cylindrical members at ``mode == 0``.

    So does the deposit fold of a beamlet contraction (``fold_*``, read by
    :func:`_deposit` only; see :func:`_tally_index`), and with it the beamlet column
    stride of the tally (``column_stride``: ``n_voxels`` on every other path, where
    the transport kernels' ``beamlet * column_stride`` is the former
    ``beamlet * n_voxels``).
    """

    x_lo: float
    y_lo: float
    z_lo: float
    x_hi: float
    y_hi: float
    z_hi: float
    sx: float
    sy: float
    sz: float
    nx: int
    ny: int
    nz: int
    n_voxels: int
    min_spacing: float
    # --- cylindrical scoring (mode == 1); inert and unread when mode == 0 --------
    mode: int
    axis_x: float
    axis_y: float
    n_shells: int
    r_inner_sq: float
    r_outer_sq: float
    r_edges_sq: wp.array(dtype=float)
    z_edges: wp.array(dtype=float)
    # --- static magnetic field (b_mode != FIELD_NONE); inert and unread otherwise --
    b_mode: int
    b0x: float
    b0y: float
    b0z: float
    b_ox: float
    b_oy: float
    b_oz: float
    b_sx: float
    b_sy: float
    b_sz: float
    b_nx: int
    b_ny: int
    b_nz: int
    b_values: wp.array3d(dtype=wp.vec3)
    # --- exterior-air safety (air_on != 0, only under a uniform field); else unread -
    air_on: int
    air_safety: wp.array3d(dtype=float)
    # --- beamlet column layout and the deposit fold (scoring geometry only) --------
    # ``column_stride`` is the int32 offset between beamlet columns of ``edep``: the
    # scoring voxel count for a dense map, the sub-accumulator block for a fold.
    column_stride: int
    fold_on: int
    fold_mask: int
    fold_stride: int
    fold_coef: wp.array(dtype=wp.float64)
    fold_band: wp.array(dtype=wp.uint8)


@wp.struct
class Tables:
    """Device copies of :class:`pyradmc.data.tables.CrossSectionTables` (float32).

    The Goudsmit-Saunderson fields (``gs_*``) carry the eagerly built deflection
    grid (:func:`pyradmc.data.goudsmit_saunderson.build_gs_grid`) when the run
    asked for ``msc_model="gs"``; a Gaussian run uploads a 1-element placeholder
    the kernel never reads (the branch is on the launch parameter, not the
    data). ``log_eta`` is always present — it is part of the flattened source.
    It is the GS grid's key and read by nothing else, so when the source gives
    materials their own single-scattering laws it is uploaded shifted, each
    material's row by a whole number of nodes into its law's block of the grid
    (:func:`pyradmc.data.goudsmit_saunderson.build_gs_material_grid`).

    ``brems_model``, ``pair_model`` and ``positron_model`` carry the run's
    resolved physics models as the codes of :data:`KERNEL_PHYSICS_CODES`. They
    ride here because this is the one per-run struct both transport kernels
    already receive. A model's own *tables* do not ride here: three more array
    fields on this struct cost every kernel that takes it 2.0 to 2.7 % on CUDA,
    measured with nothing reading them (it is passed by value into the helper
    functions). They travel in :class:`PhotonModelTables` and
    :class:`ElectronModelTables`, which only a kernel compiled for a non-default
    model takes. Nor does the air-gap model's code: one more ``int`` here cost
    the default path 1.6 to 2.0 % (2026-12-04), so the engine keeps it beside the
    resident struct on the host. The layout is pinned in
    ``tests/unit/test_warp_tables_layout.py``.
    """

    mu_compton: wp.array2d(dtype=float)
    mu_photo: wp.array2d(dtype=float)
    mu_pair: wp.array2d(dtype=float)
    mu_rayleigh: wp.array2d(dtype=float)
    majorant: wp.array(dtype=float)
    stopping_restricted: wp.array2d(dtype=float)
    stopping_radiative: wp.array2d(dtype=float)
    moller: wp.array2d(dtype=float)
    csda_range: wp.array2d(dtype=float)
    scattering_power: wp.array2d(dtype=float)
    log_eta: wp.array2d(dtype=float)
    restricted_range: wp.array2d(dtype=float)
    energy_of_restricted_range: wp.array2d(dtype=float)
    coherent_x: wp.array(dtype=float)
    coherent_cumulative: wp.array2d(dtype=float)
    gs_values: wp.array3d(dtype=float)
    p_log_e_min: float
    p_inv_dlog: float
    e_log_e_min: float
    e_inv_dlog: float
    r_log_min: float
    r_inv_dlog: float
    n_points: int
    n_coherent: int
    gs_ix0: int
    gs_iy0: int
    gs_n_eta: int
    gs_n_theta2: int
    gs_n_u: int
    brems_model: int
    pair_model: int
    positron_model: int


@wp.struct
class Queue:
    """Structure-of-arrays particle queue with an atomic append counter.

    Overflow does not write (the slot does not exist) but the counter keeps
    counting, so the engine detects ``count > capacity`` after the launch and
    raises — secondaries are never silently dropped. (Under the blind drain
    schedule the consuming launch clamps to capacity and ``retire_queue`` books
    the overflow on the device for the next readback.)

    ``beamlet`` is the Dij tag: the group-local index of the beamlet whose
    primary this particle descends from. Secondaries inherit it unchanged, so a
    history's whole family scores into one Dij column. Plain dose runs leave it
    at zero everywhere, which makes them the one-column degenerate case.

    ``primary`` is 1 for a source photon and 0 for every secondary. Only a
    primary splits at its first Compton scatter (Compton splitting);
    the generators set it, ``_queue_push`` always pushes 0. In an electron queue
    nothing reads it, and :func:`list_positrons` keeps its list there.
    """

    kind: wp.array(dtype=wp.int32)
    beamlet: wp.array(dtype=wp.int32)
    primary: wp.array(dtype=wp.int32)
    energy: wp.array(dtype=float)
    weight: wp.array(dtype=float)
    x: wp.array(dtype=float)
    y: wp.array(dtype=float)
    z: wp.array(dtype=float)
    ux: wp.array(dtype=float)
    uy: wp.array(dtype=float)
    uz: wp.array(dtype=float)
    rng: wp.array(dtype=wp.uint32)
    count: wp.array(dtype=wp.int32)
    capacity: int


@wp.func
def _queue_push(
    q: Queue,
    kind: int,
    beamlet: int,
    energy: float,
    weight: float,
    x: float,
    y: float,
    z: float,
    ux: float,
    uy: float,
    uz: float,
    rng_state: wp.uint32,
):
    idx = wp.atomic_add(q.count, 0, 1)
    if idx < q.capacity:
        q.kind[idx] = kind
        q.beamlet[idx] = beamlet
        q.primary[idx] = 0  # every queued particle is a secondary, never a source
        q.energy[idx] = energy
        q.weight[idx] = weight
        q.x[idx] = x
        q.y[idx] = y
        q.z[idx] = z
        q.ux[idx] = ux
        q.uy[idx] = uy
        q.uz[idx] = uz
        q.rng[idx] = rng_state


@wp.func
def _push_source(
    q: Queue,
    kind: int,
    energy: float,
    weight: float,
    x: float,
    y: float,
    z: float,
    ux: float,
    uy: float,
    uz: float,
    rng_slot: wp.uint32,
):
    """Atomic-append a *source* primary (``primary=1``, ``beamlet=0``) to a queue.

    Mirror of :func:`_queue_push` for the wrapped-``wp.func`` generator route: the
    generator may emit either kind, so it pushes into the matching queue at an atomic
    slot rather than the thread's fixed index. ``primary=1`` marks it a source
    particle (the only one that may split at first Compton).
    """
    idx = wp.atomic_add(q.count, 0, 1)
    if idx < q.capacity:
        q.kind[idx] = kind
        q.beamlet[idx] = 0
        q.primary[idx] = 1
        q.energy[idx] = energy
        q.weight[idx] = weight
        q.x[idx] = x
        q.y[idx] = y
        q.z[idx] = z
        q.ux[idx] = ux
        q.uy[idx] = uy
        q.uz[idx] = uz
        q.rng[idx] = rng_slot


_generator_cache: dict = {}


def make_generator_kernel(sampler):
    """Wrap a user ``@wp.func`` primary sampler into a generator kernel (cached).

    ``sampler(history_index: int, state) -> (kind, energy, x, y, z, ux, uy, uz,
    weight)`` is the advanced Warp route
    (:attr:`pyradmc.geometry.source.Source.warp_sampler`): the returned kernel sets up
    the per-history RNG slot exactly as the built-in generators do (so a primary's
    transport continues the same stream the sampler drew from), calls the user func,
    books the emitted weight-energy (plus a positron's ``2 m_e c^2`` rest mass) into a
    signed fixed-point counter, and pushes the primary into the photon or electron
    queue by its kind. Memoized per sampler object so each is compiled once.
    """
    cached = _generator_cache.get(sampler)
    if cached is not None:
        return cached

    @wp.kernel
    def generate(
        seed: int,
        history_offset: int,
        q_photon: Queue,
        q_electron: Queue,
        slots: wp.array(dtype=wp.uint32),
        emitted: wp.array(dtype=wp.int64),
    ):
        tid = wp.tid()
        h = history_offset + tid
        slots[tid] = init_slot(seed, h)
        state = WarpRNGState()
        state.slots = slots
        state.idx = tid
        kind, energy, x, y, z, ux, uy, uz, weight = sampler(h, state)
        latent = 0.0
        if kind == POSITRON:
            latent = 2.0 * ELECTRON_MASS_MEV
        _escape(emitted, weight * (energy + latent))  # signed fixed-point accumulator
        if kind == PHOTON:
            _push_source(q_photon, kind, energy, weight, x, y, z, ux, uy, uz, slots[tid])
        else:
            _push_source(q_electron, kind, energy, weight, x, y, z, ux, uy, uz, slots[tid])

    _generator_cache[sampler] = generate
    return generate


_beamlet_generator_cache: dict = {}


def make_beamlet_generator_kernel(sampler):
    """Wrap a user ``@wp.func`` beamlet sampler into a Dij generator kernel (cached).

    ``sampler(beamlet: int, within_index: int, state) -> (energy, x, y, z, ux, uy, uz,
    weight)`` is the advanced Warp Dij route
    (:attr:`pyradmc.geometry.source.BeamletSource.warp_beamlet_sampler`): the returned
    kernel bakes the same one-batch block mapping as :func:`generate_beamlet_lattice` —
    group-local beamlet ``t // per_batch``, within-beamlet index
    ``r = batch*per_batch + i``, global history ``h = beamlet*n_per + r``, correlated key
    ``r`` — calls the sampler for the primary, and writes a photon at the sampled weight
    tagged with the column ``local`` (the weight carries deterministic source-side
    attenuation; it must match what the host ``emit`` returns or the backends disagree
    systematically). Emitted ``weight * energy`` is booked into a signed fixed-point
    counter. Memoized per sampler.
    """
    cached = _beamlet_generator_cache.get(sampler)
    if cached is not None:
        return cached

    @wp.kernel
    def generate(
        seed: int,
        group_start: int,
        n_per: int,
        per_batch: int,
        batch: int,
        t_offset: int,
        correlated: int,
        slots: wp.array(dtype=wp.uint32),
        emitted: wp.array(dtype=wp.int64),
        q: Queue,
    ):
        tid = wp.tid()
        t = t_offset + tid
        local = t // per_batch
        i = t - local * per_batch
        r = batch * per_batch + i
        beamlet = group_start + local
        h = beamlet * n_per + r
        key = h
        if correlated != 0:
            key = r
        slots[tid] = init_slot(seed, key)
        state = WarpRNGState()
        state.slots = slots
        state.idx = tid
        energy, x, y, z, ux, uy, uz, weight = sampler(beamlet, r, state)
        _escape(emitted, weight * energy)  # photon; no positron latent in a Dij
        q.kind[tid] = PHOTON
        q.beamlet[tid] = local
        q.primary[tid] = 1
        q.energy[tid] = energy
        q.weight[tid] = weight
        q.x[tid] = x
        q.y[tid] = y
        q.z[tid] = z
        q.ux[tid] = ux
        q.uy[tid] = uy
        q.uz[tid] = uz
        q.rng[tid] = slots[tid]

    _beamlet_generator_cache[sampler] = generate
    return generate


@wp.func
def _spr_factor(
    tab: Tables,
    dose_to_water: int,
    energy: float,
    mat: int,
    ecut: float,
) -> float:
    """Dose-to-water deposit weight from the flattened stopping tables.

    In-kernel mirror of :func:`pyradmc.scoring.dose_to_water.water_spr`: the
    restricted collision stopping-power ratio water/medium at the deposit's
    cutoff-clamped energy (the lookup additionally clamps to the table domain).
    Exactly 1.0 under dose-to-medium — and for water deposits, where it is the
    ratio of two identical lookups. The water case returns the exact 1.0
    *without dividing*: the host mirror gets x/x == 1.0 from IEEE float64, but
    this module compiles with fast_math, whose approximate division would break
    the test-pinned water D_w == D_m bit identity.
    """
    if dose_to_water == 0:
        return 1.0
    if mat == WATER:
        return 1.0
    e = wp.max(energy, ecut)
    s_water = lookup_2d(
        tab.stopping_restricted, WATER, tab.e_log_e_min, tab.e_inv_dlog, tab.n_points, e
    )
    s_medium = lookup_2d(
        tab.stopping_restricted, mat, tab.e_log_e_min, tab.e_inv_dlog, tab.n_points, e
    )
    return s_water / s_medium


@wp.func
def _scoring_index(si: GridInfo, x: float, y: float, z: float) -> int:
    """Flat scoring-bin index for a position, or -1 when the geometry excludes it.

    The in-kernel mirror of the host geometries' ``flat_index`` (see
    :meth:`pyradmc.scoring.grid.ScoringGrid.flat_index` and
    :meth:`pyradmc.scoring.cylinder.CylindricalScoringGrid.flat_index`), and the
    single place either binning is interpreted on the device.

    Both branches call the *same* shared scalar primitives the host calls
    (``point_inside``/``point_axis_index``; ``cylinder_contains``/
    ``edge_bin_index``), transplanted by :mod:`pyradmc.backends.warp.physics`,
    so a boundary convention cannot drift between targets. The rectilinear branch
    is the identical arithmetic this function replaced, so the default scoring path
    stays byte-identical.

    ``si.mode`` is uniform across every thread of a launch — it comes from the host
    scoring geometry, not from the particle — so the branch is free.

    Written with early returns rather than by assigning one result variable inside
    the branches: under Warp codegen a value written to a pre-declared variable
    inside a nested conditional does not survive the block, and the silent effect
    was a kernel that scored nothing at all. Every path returns explicitly.
    """
    if si.mode == 0:
        if point_inside(x, y, z, si.x_lo, si.y_lo, si.z_lo, si.x_hi, si.y_hi, si.z_hi):
            ix = point_axis_index(x, si.x_lo, si.sx, si.nx)
            iy = point_axis_index(y, si.y_lo, si.sy, si.ny)
            iz = point_axis_index(z, si.z_lo, si.sz, si.nz)
            return (ix * si.ny + iy) * si.nz + iz
        return -1
    if cylinder_contains(
        x, y, z, si.axis_x, si.axis_y, si.z_lo, si.z_hi, si.r_inner_sq, si.r_outer_sq
    ):
        depth = edge_bin_index(z, si.z_edges, si.nz)
        shell = edge_bin_index(
            cylinder_radius_squared(x, y, si.axis_x, si.axis_y),
            si.r_edges_sq,
            si.n_shells,
        )
        return depth * si.n_shells + shell
    return -1


@wp.func
def _fold_band_slot(band: int) -> int:
    """Offset of an octave band's weighted sum in a deposit-fold sub-accumulator.

    Band 0 at 0, the positive and negative tally quanta at 1 and 2, band 1 in the
    pad at 3 (so up to two bands keep the 4-int64 stride) and bands 2.. from 4 on.
    """
    return band + 2 * wp.min(band, 1)


@wp.func
def _tally_index(
    edep: wp.array(dtype=wp.int64),
    si: GridInfo,
    base: int,
    index: int,
    quanta: wp.int64,
) -> int:
    """Return where a deposit's tally quanta go; under the deposit fold, weight them first.

    Without the fold (``si.fold_on == 0``) this is the dense column entry
    ``base + index`` and nothing else happens. The caller adds the quanta there with
    its one atomic, which both paths share: written as a separate fold branch around
    its own atomics, the fold measured ~1.5 % on plain ``run``/``run_dij`` wall time
    (RTX 4070 Laptop; register use unchanged at 223-224), this form about half that.

    Under the fold the deposit is folded into its beamlet's contraction accumulator:

    ``g_j = sum_v a_v E_vj / m_v`` needs only ``sum_d c_v(d) q_d`` per beamlet and
    batch, ``c_v = a_v / m_v`` (zero where the voxel has no mass) and ``q_d`` the
    deposit's tally quanta. ``si.fold_coef`` holds ``K_b c_v`` for the power of two
    ``K_b`` of the voxel's octave band ``b = si.fold_band[v]`` (see the engine's
    ``_fold_bands``: one ``K`` for every voxel would serve only the largest ``|c|``),
    and the product is rounded to the nearest integer (``floor(x + 1/2)``, either
    sign) and added with an int64 atomic to the band's accumulator: integer addition
    is associative, so the accumulators are bit-reproducible run to run whatever
    order the threads arrive in (AGENTS.md 2.3). The rounding is the fold's one
    departure from the dense fold beyond float64 rounding, at most half a weighted
    quantum ``1/K_b`` per deposit, which the bands keep within
    ``2**(_FOLD_RESOLUTION_BITS - 1)`` energy quanta times ``|c_v|`` in every
    weighted voxel. (The float64 terms:
    the coefficient is a fast_math quotient, see ``fold_coefficients``, and the
    product with ``0.5`` added may be contracted to one fused multiply-add; both are
    a few ulps, fixed per target, and the dense fold rounds its own products in a
    different order.)

    The beamlet's block (``base = beamlet * si.column_stride``) holds
    ``si.fold_mask + 1`` sub-accumulators of ``si.fold_stride`` int64s each, picked
    by the low bits of the scoring index: neighbouring voxels land in different
    ones, so the threads of one beamlet spread over many addresses rather than
    contending on one. Each sub-accumulator keeps band 0's weighted sum, the
    positive and the negative tally quanta (the energy book, and ``sum |q|``, which
    bounds every band's weighted sum for the overflow guard), then the weighted sums
    of bands 1, 2, ... (:func:`_fold_band_slot`); the returned index is the tally
    entry of the deposit's sign. A zero weighted term is not added, so voxels outside
    the objective's support cost one atomic, not two; the band is read only for a
    term that is added (one byte per deposit, the fold's only per-deposit cost beyond
    the coefficient).

    Early returns throughout, as in :func:`_scoring_index`.
    """
    if si.fold_on == 0:
        return base + index
    slot = base + (index & si.fold_mask) * si.fold_stride
    weighted = wp.int64(wp.floor(wp.float64(quanta) * si.fold_coef[index] + wp.float64(0.5)))
    if weighted != wp.int64(0):
        wp.atomic_add(edep, slot + _fold_band_slot(int(si.fold_band[index])), weighted)
    if quanta < wp.int64(0):
        return slot + 2
    return slot + 1


@wp.func
def _deposit(
    edep: wp.array(dtype=wp.int64),
    deposited: wp.array(dtype=wp.int64),
    unscored: wp.array(dtype=wp.int64),
    si: GridInfo,
    base: int,
    x: float,
    y: float,
    z: float,
    energy: float,
    factor: float,
    dose_to_water: int,
):
    """Round-to-nearest fixed-point deposit at a position inside the transport grid.

    Routes by position into the *scoring* geometry ``si`` (decoupled dose grid,
    rectilinear or cylindrical) via :func:`_scoring_index`, mirroring
    ``BatchedDoseScorer.deposit_at``: the containing scoring bin of this particle's
    column, or the unscored ledger counter when the geometry does not cover the
    position — never a clamped edge bin, which would corrupt edge dose.
    Quantization happens once, before routing, so ``deposited + unscored`` is
    invariant to the scoring geometry in exact quanta.

    ``base`` is the flat offset of this particle's beamlet column
    (``beamlet * si.column_stride``); zero for plain dose runs, whose ``edep`` is a
    single column. When the scoring grid is the transport grid (the default),
    the routing math is the identical ``point_axis_index`` arithmetic the
    transport loop used, so behaviour is byte-identical to indexed deposits.

    ``factor`` is the dose-to-water weight of this deposit (``_spr_factor``;
    exactly 1.0 under dose-to-medium, where multiplying by it is a bit-exact
    identity): the *tally* accumulates the weighted quanta, while the ledger —
    the unscored bucket, and under dose-to-water the ``deposited`` counter —
    books physical quanta, so the energy balance is scoring-mode invariant.
    Under dose-to-medium the host derives deposited energy from ``edep``
    directly and the counter is skipped.

    With ``si.fold_on`` the same quanta go to :func:`_tally_index`'s fold instead of the
    dense column (a beamlet contraction's deposit fold); routing, quantization and
    the ledger are unchanged, so both folds see identical integers.
    """
    index = _scoring_index(si, x, y, z)
    if index >= 0:
        quanta = wp.int64(
            wp.float64(energy) * wp.float64(factor) * wp.float64(_INV_QUANTUM) + wp.float64(0.5)
        )
        wp.atomic_add(edep, _tally_index(edep, si, base, index, quanta), quanta)
        if dose_to_water != 0:
            physical = wp.int64(wp.float64(energy) * wp.float64(_INV_QUANTUM) + wp.float64(0.5))
            wp.atomic_add(deposited, 0, physical)
    else:
        physical = wp.int64(wp.float64(energy) * wp.float64(_INV_QUANTUM) + wp.float64(0.5))
        wp.atomic_add(unscored, 0, physical)


@wp.func
def _escape(escaped: wp.array(dtype=wp.int64), energy: float):
    """Signed ledger entry: roulette boosts book *negative* weight-energy here.

    ``floor(x + 0.5)`` is round-to-nearest for either sign (plain int64 casting
    truncates toward zero, which would round negative entries the wrong way); for
    the non-negative deposits it is bit-identical to the previous truncation.
    """
    quanta = wp.int64(wp.floor(wp.float64(energy) * wp.float64(_INV_QUANTUM) + wp.float64(0.5)))
    wp.atomic_add(escaped, 0, quanta)


@wp.func
def _deposit_or_escape(
    edep: wp.array(dtype=wp.int64),
    escaped: wp.array(dtype=wp.int64),
    deposited: wp.array(dtype=wp.int64),
    unscored: wp.array(dtype=wp.int64),
    gi: GridInfo,
    si: GridInfo,
    base: int,
    x: float,
    y: float,
    z: float,
    amount: float,
    weight: float,
    factor: float,
    dose_to_water: int,
):
    """Mirror of the reference electron loop's midpoint deposit helper.

    Escape is decided against the *transport* grid ``gi`` (outside it is
    vacuum); a deposit inside it then routes by position into the scoring grid
    ``si`` or the unscored bucket, exactly as on the reference backend. The
    escaped ledger books the physical amount; ``factor`` weights the tally only.

    ``amount`` is the weighted energy ``weight * E``. Nothing is filed unless the
    *unweighted* energy ``E`` is positive, decided from the signs of ``amount``
    and ``weight``: for ``weight > 0`` exactly the former ``amount <= 0`` skip, a
    zero-weight particle (``amount == 0``) is skipped as before, and a
    negative-weight particle files its negative amount instead of losing it.
    """
    if weight > 0.0:
        if amount <= 0.0:
            return
    elif amount >= 0.0:
        return
    if point_inside(x, y, z, gi.x_lo, gi.y_lo, gi.z_lo, gi.x_hi, gi.y_hi, gi.z_hi):
        _deposit(edep, deposited, unscored, si, base, x, y, z, amount, factor, dose_to_water)
    else:
        _escape(escaped, amount)


@wp.func
def _deposit_spread(
    edep: wp.array(dtype=wp.int64),
    escaped: wp.array(dtype=wp.int64),
    deposited: wp.array(dtype=wp.int64),
    unscored: wp.array(dtype=wp.int64),
    gi: GridInfo,
    si: GridInfo,
    base: int,
    x: float,
    y: float,
    z: float,
    ux: float,
    uy: float,
    uz: float,
    length: float,
    amount: float,
    weight: float,
    factor: float,
    dose_to_water: int,
    resolution: float,
):
    """File one half-substep's continuous loss along its path.

    Mirror of the reference loop's ``deposit_spread`` closure: ``(x, y, z)`` is the
    half-step's *start*, ``length`` its length, and the loss splits into pieces laid
    at ``resolution`` from the start, the last taking the remainder, each piece's
    share (in proportion to its length) deposited at its midpoint.
    ``resolution <= 0`` is the single-midpoint sentinel, which reproduces the previous
    deposit exactly (the share is ``amount`` and ``0.5 * (0.0 + length)`` equals
    ``length / 2.0`` in IEEE arithmetic), so the default path is unchanged.

    The piece count and layout come from the same transplanted
    :func:`pyradmc.transport.electron.substep_pieces` and
    :func:`pyradmc.transport.electron.substep_piece_bounds` the host calls, so the
    two targets cannot split a step differently.
    """
    n = substep_pieces(length, resolution)
    for k in range(n):
        start, end = substep_piece_bounds(length, resolution, n, k)
        share = amount
        if n > 1:
            share = amount * ((end - start) / length)
        t = 0.5 * (start + end)
        _deposit_or_escape(
            edep,
            escaped,
            deposited,
            unscored,
            gi,
            si,
            base,
            x + ux * t,
            y + uy * t,
            z + uz * t,
            share,
            weight,
            factor,
            dose_to_water,
        )


@wp.func
def _deposit_chord(
    edep: wp.array(dtype=wp.int64),
    escaped: wp.array(dtype=wp.int64),
    deposited: wp.array(dtype=wp.int64),
    unscored: wp.array(dtype=wp.int64),
    gi: GridInfo,
    si: GridInfo,
    base: int,
    x: float,
    y: float,
    z: float,
    ux: float,
    uy: float,
    uz: float,
    length: float,
    amount: float,
    weight: float,
    factor: float,
    dose_to_water: int,
    resolution: float,
    first: float,
):
    """File a chord's continuous loss voxel by voxel, split at the faces it crossed.

    Mirror of :func:`pyradmc.transport.electron.deposit_chord` (with the reference
    loop's ``deposit_walked``), statement for statement: a chord no longer than
    ``first``, the distance to its first face, crossed none and is one
    :func:`_deposit_spread`, exactly as before; a chord walked into matching voxels
    is cut into pieces at the faces of :func:`chord_voxel_step`'s walk, each piece
    taking its share of ``amount`` in proportion to its length and the last the
    remainder, so no energy moves across a face.
    """
    # One _deposit_spread call site in one loop: the function is inlined per call
    # site, and the earlier three-call form cost the kernel registers it spilled.
    axis = int(0)  # noqa: UP018, RUF046 - a dynamic Warp variable
    ix = int(0)  # noqa: UP018, RUF046 - a dynamic Warp variable
    iy = int(0)  # noqa: UP018, RUF046 - a dynamic Warp variable
    iz = int(0)  # noqa: UP018, RUF046 - a dynamic Warp variable
    if length > first:
        axis = voxel_face_axis(
            x, y, z, ux, uy, uz,
            gi.x_lo, gi.y_lo, gi.z_lo, gi.sx, gi.sy, gi.sz, gi.nx, gi.ny, gi.nz,
        )  # fmt: skip
        ix = point_axis_index(x, gi.x_lo, gi.sx, gi.nx)
        iy = point_axis_index(y, gi.y_lo, gi.sy, gi.ny)
        iz = point_axis_index(z, gi.z_lo, gi.sz, gi.nz)
    left = amount
    start = float(0.0)  # noqa: UP018 - Warp needs a dynamic var mutated in the loop
    t = first
    done = int(0)  # noqa: UP018, RUF046 - a dynamic Warp variable
    while done == 0:
        end = length
        share = left
        if t < length:
            end = t
            share = amount * ((t - start) / length)
        else:
            done = 1
        _deposit_spread(
            edep, escaped, deposited, unscored, gi, si, base,
            x + ux * start, y + uy * start, z + uz * start, ux, uy, uz,
            end - start, share, weight, factor, dose_to_water, resolution,
        )  # fmt: skip
        if done == 0:
            left = left - share
            start = t
            ix, iy, iz, t, axis = chord_voxel_step(
                x, y, z, ux, uy, uz, ix, iy, iz, axis,
                gi.x_lo, gi.y_lo, gi.z_lo, gi.sx, gi.sy, gi.sz,
            )  # fmt: skip


@wp.func
def _thin_target_photon(
    q_photon: Queue,
    beamlet: int,
    edep: wp.array(dtype=wp.int64),
    escaped: wp.array(dtype=wp.int64),
    deposited: wp.array(dtype=wp.int64),
    unscored: wp.array(dtype=wp.int64),
    gi: GridInfo,
    si: GridInfo,
    base: int,
    tab: Tables,
    dose_to_water: int,
    ecut: float,
    mat: int,
    energy: float,
    reserve: float,
    pcut: float,
    weight: float,
    x: float,
    y: float,
    z: float,
    ux: float,
    uy: float,
    uz: float,
    state: WarpRNGState,
) -> float:
    """Emit one thin-target photon at a point; returns its energy ``k``.

    Mirror of the reference loop's ``thin_target_photon`` closure: 1/k energy from
    the electron's ``energy``, one uniform, along ``(ux, uy, uz)``. ``reserve`` is
    the continuous loss the substep still owes (the second chord's, at the hinge):
    a photon that would overdraw it is capped, and a capped photon at or below PCUT
    deposits at the point instead. The caller takes ``k`` from the electron.
    """
    k = sample_bremsstrahlung_energy(energy, pcut, state)
    k = min(k, energy - reserve)
    if k > pcut:
        photon_w = weight
        if k < PHOTON_ROULETTE_MEV and wp.abs(weight) < PHOTON_ROULETTE_WEIGHT_CAP:
            # Basic VR, mirror of the reference loop: roulette the soft
            # bremsstrahlung photon at birth; signed ledger keeps balance.
            photon_w = roulette_weight(weight, PHOTON_ROULETTE_SURVIVAL, state)
            _escape(escaped, (weight - photon_w) * k)
        if photon_w != 0.0:
            _queue_push(
                q_photon,
                PHOTON,
                beamlet,
                k,
                photon_w,
                x,
                y,
                z,
                ux,
                uy,
                uz,
                spawn_stream(state),
            )
    else:
        _deposit_or_escape(
            edep,
            escaped,
            deposited,
            unscored,
            gi,
            si,
            base,
            x,
            y,
            z,
            weight * k,
            weight,
            _spr_factor(tab, dose_to_water, k, mat, ecut),
            dose_to_water,
        )
    return k


@wp.func
def _annihilate_at_rest(
    x: float,
    y: float,
    z: float,
    si: GridInfo,
    state: WarpRNGState,
    q_photon: Queue,
    edep: wp.array(dtype=wp.int64),
    deposited: wp.array(dtype=wp.int64),
    unscored: wp.array(dtype=wp.int64),
    pcut: float,
    beamlet: int,
    base: int,
    weight: float,
    factor: float,
    dose_to_water: int,
):
    """Positron annihilation at rest; mirror of transport.particles.annihilate_at_rest.

    Called only for positions inside the transport grid. Each annihilation photon
    gets its own child stream, since the pair are transported by independent
    threads; both inherit the positron's beamlet tag and statistical weight.
    ``factor`` is the caller's dose-to-water weight at the deposit site.
    """
    if pcut >= ELECTRON_MASS_MEV:
        _deposit(
            edep,
            deposited,
            unscored,
            si,
            base,
            x,
            y,
            z,
            weight * 2.0 * ELECTRON_MASS_MEV,
            factor,
            dose_to_water,
        )
        return
    ax, ay, az = sample_isotropic_direction(state)
    _queue_push(
        q_photon,
        PHOTON,
        beamlet,
        ELECTRON_MASS_MEV,
        weight,
        x,
        y,
        z,
        ax,
        ay,
        az,
        spawn_stream(state),
    )
    _queue_push(
        q_photon,
        PHOTON,
        beamlet,
        ELECTRON_MASS_MEV,
        weight,
        x,
        y,
        z,
        -ax,
        -ay,
        -az,
        spawn_stream(state),
    )


# --- the transported air (air_gap="transport") --------------------------------------
# A kernel compiled for the model may make a local deposit in the air outside the
# grid, where nothing scores: these two book it as escaped there and act as their
# grid-only counterparts in the grid. They take the counterparts' arguments first,
# so a site reads the same in both arms of its wp.static switch. Only a kernel
# compiled for the model calls them.


@wp.func
def _deposit_in_world(
    edep: wp.array(dtype=wp.int64),
    deposited: wp.array(dtype=wp.int64),
    unscored: wp.array(dtype=wp.int64),
    si: GridInfo,
    base: int,
    x: float,
    y: float,
    z: float,
    energy: float,
    factor: float,
    dose_to_water: int,
    escaped: wp.array(dtype=wp.int64),
    gi: GridInfo,
):
    """:func:`_deposit` inside the transport grid; escaped in the air outside it."""
    if point_inside(x, y, z, gi.x_lo, gi.y_lo, gi.z_lo, gi.x_hi, gi.y_hi, gi.z_hi):
        _deposit(edep, deposited, unscored, si, base, x, y, z, energy, factor, dose_to_water)
    else:
        _escape(escaped, energy)


@wp.func
def _annihilate_in_world(
    x: float,
    y: float,
    z: float,
    si: GridInfo,
    state: WarpRNGState,
    q_photon: Queue,
    edep: wp.array(dtype=wp.int64),
    deposited: wp.array(dtype=wp.int64),
    unscored: wp.array(dtype=wp.int64),
    pcut: float,
    beamlet: int,
    base: int,
    weight: float,
    factor: float,
    dose_to_water: int,
    escaped: wp.array(dtype=wp.int64),
    gi: GridInfo,
):
    """:func:`_annihilate_at_rest`, whose photons are transported from the air too.

    Only the deposit it makes when PCUT is at or above 511 keV depends on where it
    happens: in the air it is escaped.
    """
    if pcut >= ELECTRON_MASS_MEV and not point_inside(
        x, y, z, gi.x_lo, gi.y_lo, gi.z_lo, gi.x_hi, gi.y_hi, gi.z_hi
    ):
        _escape(escaped, weight * 2.0 * ELECTRON_MASS_MEV)
        return
    _annihilate_at_rest(
        x,
        y,
        z,
        si,
        state,
        q_photon,
        edep,
        deposited,
        unscored,
        pcut,
        beamlet,
        base,
        weight,
        factor,
        dose_to_water,
    )


@wp.func
def _photon_coefficients(tab: Tables, mat: int, rho: float, e: float):
    """Return the four linear attenuation coefficients of one medium (transported air).

    Compton, photoelectric, pair and coherent, in the order and with the lookups of
    the photon kernel's voxel branch.
    """
    mu_compton = rho * lookup_2d(
        tab.mu_compton, mat, tab.p_log_e_min, tab.p_inv_dlog, tab.n_points, e
    )
    mu_photo = rho * lookup_2d(tab.mu_photo, mat, tab.p_log_e_min, tab.p_inv_dlog, tab.n_points, e)
    mu_pair = rho * lookup_2d(tab.mu_pair, mat, tab.p_log_e_min, tab.p_inv_dlog, tab.n_points, e)
    mu_rayleigh = rho * lookup_2d(
        tab.mu_rayleigh, mat, tab.p_log_e_min, tab.p_inv_dlog, tab.n_points, e
    )
    return mu_compton, mu_photo, mu_pair, mu_rayleigh


# --- batch reduction: fixed-point energy maps -> per-voxel dose mean & sigma ------
#
# Moves the scoring finalize (the mass divide and the batch mean/variance) onto the
# device, so only the reduced dose maps — not the dense per-group fixed-point buffer —
# cross back to the host. The two helpers below are shared by the open-field ``run``
# and the ``run_dij`` reductions so those two paths stay **bit-identical within a
# device** (AGENTS 2.3): a 1x1 Dij column reduces to the open-field dose bit for bit
# because both fold the same per-batch doses, in the same order, through the same
# float64 arithmetic. They deliberately mirror ``BatchedDoseScorer`` (host, NumPy
# float64); across host and device only statistical equivalence is claimed, never bit
# equality, so ``ref`` is unaffected.


@wp.func
def _batch_dose(
    q: wp.int64, mass: wp.float64, nhist: wp.float64, quantum: wp.float64
) -> wp.float64:
    """One voxel's per-batch dose, float64, matching ``BatchedDoseScorer.end_batch``.

    ``energy = quanta * quantum``; ``dose = energy / (mass * n_histories)``; exactly
    zero where the scoring voxel carries no mass (uncovered — the masked divide on the
    host). The operation order is fixed so the host and device agree bitwise on one
    target.
    """
    if mass <= wp.float64(0.0):
        return wp.float64(0.0)
    energy = wp.float64(q) * quantum
    return energy / (mass * nhist)


@wp.func
def _mean_sigma(s1: wp.float64, s2: wp.float64, n_batches: int):
    """Batch-mean dose and its standard error, mirror of ``BatchedDoseScorer.finalize``.

    ``mean = S1/n``; the sample variance of the batch means, clamped at zero against
    float cancellation; ``sigma = sqrt(var/n)``. A single batch has no spread, so its
    sigma is zero (degenerate, as on the host).
    """
    n = wp.float64(n_batches)
    mean = s1 / n
    if n_batches == 1:
        return mean, wp.float64(0.0)
    var = wp.max(wp.float64(0.0), s2 / n - mean * mean) * n / (n - wp.float64(1.0))
    return mean, wp.sqrt(var / n)


@wp.kernel
def accumulate_dij_batch(
    edep: wp.array(dtype=wp.int64),
    voxel_mass: wp.array(dtype=wp.float64),
    n_voxels: int,
    nhist: wp.float64,
    quantum: wp.float64,
    s1: wp.array(dtype=wp.float64),
    s2: wp.array(dtype=wp.float64),
    total_quanta: wp.array(dtype=wp.int64),
):
    """Fold one batch of a beamlet group into the running per-column dose sums.

    The Dij counterpart of :func:`accumulate_run_batch`: one thread per
    ``(local, voxel)`` over the group's ``group * n_voxels`` dense map, launched once
    per statistical batch. A voxel is touched by a single thread per launch and the
    launches are sequential in batch order, so ``s1`` accumulates ``sum_b dose_b``
    as the same left fold, term for term, that the batch-axis loop it replaces
    performed — which is what keeps ``run`` and ``run_dij`` bitwise equal for a 1x1
    lattice, and keeps the Dij invariant to the batch-vs-device-axis scheduling.

    ``total_quanta`` accumulates the group's fixed-point quanta (the dose-to-medium
    deposited-energy book; dose-to-water uses its physical counter). Integer
    addition is associative, so its atomic accumulation is order-independent.

    Empty entries return immediately. A group's dense map is almost all empty — a
    TG-119-shaped 3 mm Dij measured **99.66 percent zero per batch** (0.345 percent
    occupancy) — and folding them cost a float64 divide each, on a consumer part
    where FP64 runs at 1/64 rate. The skip is an exact equivalence, not an
    approximation: ``_batch_dose`` returns 0.0 for zero quanta, and ``s += 0.0`` and
    ``atomic_add(..., 0)`` leave their accumulators bit-unchanged. Pinned against an
    unconditional reference kernel in ``tests/integration/test_warp_device_reduction``.

    The fold also **consumes** the map: each entry it folds is reset to zero, so the
    engine clears ``edep`` once per group instead of once per batch. Erasing a map
    that is already 99.66 percent zero cost a full dense int64 write per batch; the
    reset rides along on the entries actually visited.
    """
    tid = wp.tid()
    q = edep[tid]
    if q == wp.int64(0):
        return
    edep[tid] = wp.int64(0)
    local = tid // n_voxels
    vox = tid - local * n_voxels
    d = _batch_dose(q, voxel_mass[vox], nhist, quantum)
    s1[tid] = s1[tid] + d
    s2[tid] = s2[tid] + d * d
    wp.atomic_add(total_quanta, 0, q)


@wp.kernel
def contract_dij_batch(
    edep: wp.array(dtype=wp.int64),
    voxel_mass: wp.array(dtype=wp.float64),
    weights: wp.array(dtype=wp.float64),
    n_voxels: int,
    n_chunks: int,
    chunk: int,
    nhist: wp.float64,
    quantum: wp.float64,
    partial: wp.array(dtype=wp.float64),
    total_quanta: wp.array(dtype=wp.int64),
):
    """Contract one batch of a beamlet group with the voxel weights, per chunk.

    The contraction counterpart of :func:`accumulate_dij_batch` (see
    ``ContractionScorer``): ``partial[(local, chunk)] = sum_v a_v dose_v`` over one
    chunk of one column. One thread per ``(column, chunk)`` summing sequentially,
    so the float64 reduction order is fixed by the layout (a float atomic would make
    the result run-to-run nondeterministic, against AGENTS.md 2.3);
    :func:`close_contraction_batch` then sums the chunks in order. Consumes the
    quanta map like the Dij fold, and books the group's deposited quanta with an
    integer atomic, which is order-independent.
    """
    tid = wp.tid()
    local = tid // n_chunks
    start = (tid - local * n_chunks) * chunk
    stop = min(start + chunk, n_voxels)
    base = local * n_voxels
    acc = wp.float64(0.0)
    quanta = wp.int64(0)
    for v in range(start, stop):
        q = edep[base + v]
        if q != wp.int64(0):
            edep[base + v] = wp.int64(0)
            acc = acc + weights[v] * _batch_dose(q, voxel_mass[v], nhist, quantum)
            quanta = quanta + q
    partial[tid] = acc
    if quanta != wp.int64(0):
        wp.atomic_add(total_quanta, 0, quanta)


@wp.kernel
def close_contraction_batch(
    partial: wp.array(dtype=wp.float64),
    n_chunks: int,
    g1: wp.array(dtype=wp.float64),
    g2: wp.array(dtype=wp.float64),
):
    """Sum one batch's chunk partials per column, in order, into the running sums."""
    local = wp.tid()
    s = wp.float64(0.0)
    for c in range(n_chunks):
        s = s + partial[local * n_chunks + c]
    g1[local] = g1[local] + s
    g2[local] = g2[local] + s * s


@wp.kernel
def fold_ratio_seed(
    weights: wp.array(dtype=wp.float64),
    voxel_mass: wp.array(dtype=wp.float64),
    n_voxels: int,
    chunk: int,
    extremes: wp.array(dtype=wp.float64),
    weighted: wp.array(dtype=wp.int32),
):
    """Seed the deposit fold's exact ratio search; one chunk of voxels per thread.

    Over the voxels with mass *and* a nonzero weight: an approximate
    ``max |a_v| / m_v`` into ``extremes[0]`` and ``min |a_v| / m_v`` into
    ``extremes[1]``, and the exact extremes of their masses into ``extremes[2]`` (min)
    and ``extremes[3]`` (max); ``weighted[0]`` becomes 1 if any such voxel exists. The
    engine starts ``extremes`` at ``[0, FLOAT_MAX, FLOAT_MAX, 0]``.

    The quotients are approximate: this module compiles with fast_math, whose division
    need not be correctly rounded, and an overflowing quotient need not even be
    meaningful. They therefore only tell :func:`fold_ratio_octave` where to start; the
    octaves themselves are decided there, without dividing. Maxima and minima are exact and
    order-independent, so the float64 atomics are deterministic.
    """
    start = wp.tid() * chunk
    stop = wp.min(start + chunk, n_voxels)
    r_hi = wp.float64(0.0)
    r_lo = wp.float64(1.7976931348623157e308)
    m_lo = wp.float64(1.7976931348623157e308)
    m_hi = wp.float64(0.0)
    found = wp.int32(0)
    for v in range(start, stop):
        mass = voxel_mass[v]
        a = wp.abs(weights[v])
        if mass > wp.float64(0.0) and a > wp.float64(0.0):
            r = a / mass
            r_hi = wp.max(r_hi, r)
            r_lo = wp.min(r_lo, r)
            m_lo = wp.min(m_lo, mass)
            m_hi = wp.max(m_hi, mass)
            found = wp.int32(1)
    if found != wp.int32(0):
        wp.atomic_max(extremes, 0, r_hi)
        wp.atomic_min(extremes, 1, r_lo)
        wp.atomic_min(extremes, 2, m_lo)
        wp.atomic_max(extremes, 3, m_hi)
        wp.atomic_max(weighted, 0, wp.int32(1))


@wp.kernel
def fold_ratio_octave(
    weights: wp.array(dtype=wp.float64),
    voxel_mass: wp.array(dtype=wp.float64),
    n_voxels: int,
    chunk: int,
    hi: wp.float64,
    lo: wp.float64,
    min_hi: wp.float64,
    min_lo: wp.float64,
    flags: wp.array(dtype=wp.int32),
):
    """Place ``max`` and ``min |a_v| / m_v`` against powers of two, without dividing.

    Over the voxels with mass and a nonzero weight, ``flags[0]`` becomes 1 if some
    ``|a_v| >= hi m_v`` (the maximum ratio is at least ``hi``), ``flags[1]`` if some
    ``|a_v| >= lo m_v``, ``flags[2]`` if some ``|a_v| < min_lo m_v`` (the minimum is
    below ``min_lo``) and ``flags[3]`` if some ``|a_v| < min_hi m_v``. The engine
    passes powers of two for which every such product with a mass is a normal float
    (see its ``_octave_window``): such a product is exact — multiplication is
    correctly rounded under fast_math too, and there is no addition to contract — so
    each flag is the exact truth on every target, and the octaves the engine settles
    on cannot depend on how a device divides. ``flags`` must start at zero.
    """
    start = wp.tid() * chunk
    stop = wp.min(start + chunk, n_voxels)
    above = wp.int32(0)
    reached = wp.int32(0)
    below = wp.int32(0)
    under = wp.int32(0)
    for v in range(start, stop):
        mass = voxel_mass[v]
        a = wp.abs(weights[v])
        if mass > wp.float64(0.0) and a > wp.float64(0.0) and a >= hi * mass:
            above = wp.int32(1)
        if mass > wp.float64(0.0) and a > wp.float64(0.0) and a >= lo * mass:
            reached = wp.int32(1)
        if mass > wp.float64(0.0) and a > wp.float64(0.0) and a < min_lo * mass:
            below = wp.int32(1)
        if mass > wp.float64(0.0) and a > wp.float64(0.0) and a < min_hi * mass:
            under = wp.int32(1)
    if above != wp.int32(0):
        wp.atomic_max(flags, 0, wp.int32(1))
    if reached != wp.int32(0):
        wp.atomic_max(flags, 1, wp.int32(1))
    if below != wp.int32(0):
        wp.atomic_max(flags, 2, wp.int32(1))
    if under != wp.int32(0):
        wp.atomic_max(flags, 3, wp.int32(1))


@wp.kernel
def fold_coefficients(
    weights: wp.array(dtype=wp.float64),
    voxel_mass: wp.array(dtype=wp.float64),
    scale: wp.float64,
    floor: wp.float64,
    step_down: wp.float64,
    step_up: wp.float64,
    n_bands: int,
    coef: wp.array(dtype=wp.float64),
    band: wp.array(dtype=wp.uint8),
):
    """Write each voxel's octave band and factor ``K_b a_v / m_v``, zero where ``m_v = 0``.

    The band of a voxel is the number of band floors its ratio lies below: band 0
    holds ``|a/m| >= floor``, band ``b`` ``|a/m| >= floor * step_down**b``, the last
    band everything else; ``K_b = scale * step_up**b``. ``floor``, ``step_down`` and
    ``step_up`` are powers of two the engine keeps normal against every mass
    (``_fold_bands``), so each floor and each comparison ``|a_v| < t m_v`` is exact:
    the band, like the octave search, cannot depend on how a target divides. It is
    counted without a branch (a value assigned inside a conditional in a loop is the
    codegen hazard :func:`_scoring_index` describes).

    ``K_b`` is a power of two, so multiplying by it is exact while the product stays
    a normal float (it moves the exponent only). The quotient ``a_v / m_v``
    is this module's fast_math division: within a few ulps of the exact ratio, and the
    same bits for the same inputs on one target, which is all the fold's bit
    reproducibility needs — the coefficients are formed here, on the device that
    transports, whichever device the weights came from. A massless voxel scores
    nothing, as ``_batch_dose`` returns zero there.
    """
    v = wp.tid()
    mass = voxel_mass[v]
    w = weights[v]
    a = wp.abs(w)
    b = wp.int32(0)
    k = scale
    t = floor
    for _ in range(n_bands - 1):
        lower = a < t * mass
        b = b + wp.where(lower, wp.int32(1), wp.int32(0))
        k = k * wp.where(lower, step_up, wp.float64(1.0))
        t = t * step_down
    if mass > wp.float64(0.0):
        coef[v] = (w / mass) * k
        band[v] = wp.uint8(b)
    else:
        coef[v] = wp.float64(0.0)
        band[v] = wp.uint8(0)


@wp.kernel
def close_fold_batch(
    slots: wp.array(dtype=wp.int64),
    n_sub: int,
    stride: int,
    n_bands: int,
    scale: wp.float64,
    step_down: wp.float64,
    g1: wp.array(dtype=wp.float64),
    g2: wp.array(dtype=wp.float64),
    total_quanta: wp.array(dtype=wp.int64),
    abs_quanta_max: wp.array(dtype=wp.int64),
):
    """Close one batch of the deposit fold: per beamlet, sum and consume its accumulators.

    One thread per beamlet sums its ``n_sub`` sub-accumulators (integers, so any
    order gives the same sums), resets them for the next batch, and folds the batch
    value ``g = sum_b A_b * scale * step_down**b`` (``scale = quantum / (K_0 *
    n_histories)``, band ``b``'s weighted quantum ``1 / K_b`` with ``K_b = K_0 /
    step_down**b``; bands in ascending order, a fixed float64 order) into the running
    float64 sums in batch order, exactly as :func:`close_contraction_batch` does for
    the dense fold. Books the tally quanta (the dose-to-medium deposited
    energy) with an integer atomic, and the largest per-beamlet ``sum |q|`` seen,
    which bounds every band's ``|A_b| <= (max_{v in b} K_b |c_v| + 1/2) sum |q|
    <= (K_0 2**e + 1/2) sum |q|`` for the engine's overflow guard.
    """
    local = wp.tid()
    base = local * n_sub * stride
    pos = wp.int64(0)
    neg = wp.int64(0)
    for s in range(n_sub):
        k = base + s * stride
        pos = pos + slots[k + 1]
        neg = neg + slots[k + 2]
        slots[k + 1] = wp.int64(0)
        slots[k + 2] = wp.int64(0)
    g = wp.float64(0.0)
    band_scale = scale
    for b in range(n_bands):
        offset = _fold_band_slot(b)
        a = wp.int64(0)
        for s in range(n_sub):
            k = base + s * stride + offset
            a = a + slots[k]
            slots[k] = wp.int64(0)
        g = g + wp.float64(a) * band_scale
        band_scale = band_scale * step_down
    g1[local] = g1[local] + g
    g2[local] = g2[local] + g * g
    if pos + neg != wp.int64(0):
        wp.atomic_add(total_quanta, 0, pos + neg)
    wp.atomic_max(abs_quanta_max, 0, pos - neg)


@wp.kernel
def accumulate_run_batch(
    edep: wp.array(dtype=wp.int64),
    voxel_mass: wp.array(dtype=wp.float64),
    nhist: wp.float64,
    quantum: wp.float64,
    s1: wp.array(dtype=wp.float64),
    s2: wp.array(dtype=wp.float64),
    total_quanta: wp.array(dtype=wp.int64),
):
    """Fold one open-field batch into the running per-voxel dose sums.

    Launched once per statistical batch (one thread per voxel, no race — a voxel is
    touched by a single thread per launch, and launches are sequential), so ``s1``
    accumulates ``sum_b dose_b`` in batch order — the same left fold, term for term,
    that :func:`accumulate_dij_batch` performs for a 1x1 column, hence the bitwise
    equality between ``run`` and ``run_dij`` on one device.
    """
    vox = wp.tid()
    q = edep[vox]
    d = _batch_dose(q, voxel_mass[vox], nhist, quantum)
    s1[vox] = s1[vox] + d
    s2[vox] = s2[vox] + d * d
    wp.atomic_add(total_quanta, 0, q)


@wp.kernel
def finalize_run(
    s1: wp.array(dtype=wp.float64),
    s2: wp.array(dtype=wp.float64),
    n_batches: int,
    mean_out: wp.array(dtype=wp.float64),
    sigma_out: wp.array(dtype=wp.float64),
):
    """Turn the accumulated open-field sums into per-voxel dose mean and sigma.

    An empty voxel's mean and standard error are both exactly zero, so the zeros are
    written directly rather than computed: ``_mean_sigma`` costs a float64 divide and
    a sqrt, and a Dij group's sums stay overwhelmingly empty (the per-batch quanta map
    measured 0.345 percent occupancy; the folded sums are a few percent). The zeros
    are still *stored* — ``run_dij`` aliases the outputs onto the sums, where they are
    already zero, but ``run`` passes separate arrays, so skipping the store would
    leave whatever those held. Pinned against an unconditional reference kernel in
    ``tests/integration/test_warp_device_reduction``.
    """
    vox = wp.tid()
    a = s1[vox]
    b = s2[vox]
    if a == wp.float64(0.0) and b == wp.float64(0.0):
        mean_out[vox] = wp.float64(0.0)
        sigma_out[vox] = wp.float64(0.0)
        return
    mean, sigma = _mean_sigma(a, b, n_batches)
    mean_out[vox] = mean
    sigma_out[vox] = sigma


# --- device truncation + compaction: dense dose maps -> sparse CSC columns --------
#
# The per-column truncation (AGENTS 2.8) and the CSC compaction run on the device, so
# only the surviving sparse entries — not the dense per-column dose maps — read back.
# Determinism (AGENTS 2.3): each column is handled by a single thread that scans
# voxels in ascending index order, so the kept indices come out sorted with no
# atomics and the layout is bit-reproducible. ``col_max`` is a plain maximum (no
# arithmetic), and the keep test ``mean >= truncation * col_max and mean > 0`` uses
# the same float64 product as ``DijAssembler.add_block``, so the sparse pattern and
# values are byte-identical to the host truncation on the same dose maps.


@wp.kernel
def fill_int32(a: wp.array(dtype=wp.int32), value: int):
    """Stream-aware int32 fill.

    ``array.zero_()`` and host uploads run on the device's *current* stream; a
    batch lane running on its own stream must set queue counts with an operation
    it can order on that stream, which a plain kernel launch is.
    """
    a[wp.tid()] = value


@wp.kernel
def fill_int64(a: wp.array(dtype=wp.int64), value: wp.int64):
    """Stream-aware int64 fill; the lane-stream counterpart of ``edep.zero_()``."""
    a[wp.tid()] = value


@wp.kernel
def fill_float64(a: wp.array(dtype=wp.float64), value: wp.float64):
    """Stream-aware float64 fill.

    Also the way a *prefix* of a reused buffer is cleared: the Dij's dense maps are
    allocated once at the largest group's size, so a trailing short group would
    otherwise pay ``array.zero_()`` over the whole allocation — up to the full group's
    cost to clear a fraction of it. A launch dimensioned from the live group clears
    exactly what the group uses; nothing reads past that (every dense launch is
    dimensioned from ``group`` too), which is why group size stays bit-inert.
    """
    a[wp.tid()] = value


# Drain-status slots (see ``retire_queue`` / ``snapshot_drain_status``).
DRAIN_PHOTON_COUNT = 0
DRAIN_ELECTRON_COUNT = 1
DRAIN_LAST_BUSY_ROUND = 2
DRAIN_OVERFLOW = 3
DRAIN_STATUS_SLOTS = 4


@wp.kernel
def retire_queue(
    count: wp.array(dtype=wp.int32),
    capacity: int,
    round_index: int,
    status: wp.array(dtype=wp.int32),
):
    """Reset a queue a blind drain round has just consumed, keeping what it held.

    Single-thread bookkeeping launched on the drain's stream after the kernel that
    consumed the queue, so the count it reads is the count that kernel saw. It
    records the latest round that had work (the engine's adaptive block size) and
    any overflow: a blind launch clamps to capacity, so an overflowed queue would
    otherwise be truncated without the host ever seeing its count.
    """
    n = count[0]
    if n > 0:
        status[DRAIN_LAST_BUSY_ROUND] = wp.max(status[DRAIN_LAST_BUSY_ROUND], round_index + 1)
    if n > capacity:
        status[DRAIN_OVERFLOW] = wp.max(status[DRAIN_OVERFLOW], n)
    count[0] = 0


@wp.kernel
def list_positrons(q: Queue, positron_count: wp.array(dtype=wp.int32)):
    """List the queue slots holding positrons, for the launch that transports them alone.

    Launched before the electron and the positron kernel consume ``q``
    (:func:`splits_positrons`). Positrons are a few per cent of the queue, so their
    kernel runs over this packed list and not over the queue: one positron among 31
    idle threads would cost its warp a whole history. The list is written into the
    queue's ``primary`` column, which only the photon kernel reads and every push
    and generator writes anew, so it needs no memory of its own. Its order depends
    on thread timing and moves no bit: a history does not depend on its thread.
    """
    tid = wp.tid()
    if tid >= wp.min(q.count[0], q.capacity):
        return
    if q.kind[tid] == POSITRON:
        q.primary[wp.atomic_add(positron_count, 0, 1)] = tid


@wp.kernel
def snapshot_drain_status(
    photon_count: wp.array(dtype=wp.int32),
    electron_count: wp.array(dtype=wp.int32),
    status: wp.array(dtype=wp.int32),
):
    """Gather both live queue counts next to the drain's books, for one readback."""
    status[DRAIN_PHOTON_COUNT] = photon_count[0]
    status[DRAIN_ELECTRON_COUNT] = electron_count[0]


@wp.kernel
def count_kept_per_column(
    mean: wp.array(dtype=wp.float64),
    n_voxels: int,
    truncation: wp.float64,
    counts: wp.array(dtype=wp.int32),
):
    """Per-column count of voxels surviving truncation (one thread per column)."""
    local = wp.tid()
    base = local * n_voxels
    col_max = wp.float64(0.0)
    for v in range(n_voxels):
        m = mean[base + v]
        if m > col_max:
            col_max = m
    thr = truncation * col_max
    c = int(0)  # noqa: UP018, RUF046 - Warp needs a dynamic int var for the loop counter
    for v in range(n_voxels):
        m = mean[base + v]
        if m > wp.float64(0.0) and m >= thr:
            c += 1
    counts[local] = c


@wp.kernel
def compact_column(
    mean: wp.array(dtype=wp.float64),
    sigma: wp.array(dtype=wp.float64),
    n_voxels: int,
    truncation: wp.float64,
    offsets: wp.array(dtype=wp.int32),
    out_indices: wp.array(dtype=wp.int64),
    out_dose: wp.array(dtype=wp.float64),
    out_sigma: wp.array(dtype=wp.float64),
):
    """Scatter each column's surviving entries into the compact CSC arrays.

    ``offsets`` is the exclusive prefix sum of the counts, so column ``local`` writes
    a contiguous run; scanning voxels ascending makes the row indices sorted, exactly
    like ``np.flatnonzero`` on the host.
    """
    local = wp.tid()
    base = local * n_voxels
    col_max = wp.float64(0.0)
    for v in range(n_voxels):
        m = mean[base + v]
        if m > col_max:
            col_max = m
    thr = truncation * col_max
    cursor = offsets[local]
    for v in range(n_voxels):
        m = mean[base + v]
        if m > wp.float64(0.0) and m >= thr:
            out_indices[cursor] = wp.int64(v)
            out_dose[cursor] = m
            out_sigma[cursor] = sigma[base + v]
            cursor += 1


# --- the same truncation, with each column's sweep split across many threads -------
#
# ``count_kept_per_column``/``compact_column`` above run one thread per column, so the
# whole ``n_voxels`` sweep is serial inside a thread and consecutive threads read
# addresses ``n_voxels`` apart (fully uncoalesced). At a CT-resolution scoring grid
# that measured 48 percent of Dij wall time — and it does not shrink with a shorter
# group, since a trailing group runs the same per-thread work on fewer threads.
#
# The kernels below tile each column into ``truncation_chunk_layout`` chunks and give
# every chunk its own thread. Output is byte-identical, by construction rather than by
# tolerance: ``col_max`` is a maximum (associative, commutative, exact, so the atomic
# is order-independent), the keep test is the same float64 threshold product, and each
# chunk writes from the exclusive prefix of the chunks before it *within its column* —
# so splitting the sweep cannot reorder the ascending row indices CSC requires. Pinned
# against both the host assembler and the serial kernels in
# ``tests/integration/test_warp_device_reduction.py``; the serial pair is retained as
# that oracle.

TRUNCATION_TARGET_THREADS = 160_000
"""Threads the truncation sweep aims to launch; scheduling only, never a result.

Swept 2026-07-25 on a 36-SM RTX 4070 Laptop (154 columns x 1e6 voxels, best-of-3),
varying only the chunk count — total time for the three truncation kernels:

=========  ==========  =======
threads    per-thread  time
=========  ==========  =======
4,928          31,250  1173 ms
19,712          7,813  1093 ms
39,424          3,907   866 ms
78,848          1,954   728 ms
157,696           977   660 ms
314,930           489   646 ms
628,628           245   629 ms
=========  ==========  =======

The knee is near 160k threads — about 2.9x this card's 55,296 resident slots —
and the curve is flat past it, so the last 3 percent costs 4x the launch width.

This is a *thread* target rather than a per-column chunk count because the useful
chunk count depends on how many columns there are: the same 160k threads is 1039
chunks for a 154-column group and 156 for a 1024-column one. A fixed per-column
constant cannot serve both, and the group width is itself auto-sized. Scaled by
SM count in :func:`truncation_chunk_layout`, so a wider card asks for more.

Fitted on one card and one workload; the shape (scale with SM count, floor the
per-thread work) should generalise, the coefficient is unvalidated elsewhere."""

_TRUNCATION_REFERENCE_SMS = 36
"""SM count the thread target above was measured on; the target scales off this."""

_TRUNCATION_MIN_VOXELS_PER_CHUNK = 64
"""Floor on per-thread work, so a small grid does not degenerate into a launch of
near-empty threads whose overhead exceeds their scan."""


def truncation_chunk_layout(
    n_voxels: int, n_columns: int = 1, sm_count: int = 0
) -> tuple[int, int]:
    """Tile ``[0, n_voxels)`` into ``(n_chunks, chunk_size)`` for the truncation sweep.

    The tiling covers every voxel exactly once with no wholly-empty trailing chunk:
    the chunk size is the ceiling division, then the chunk count is recomputed from
    it. Fewer voxels than the target chunk count degrades to one voxel per chunk.

    ``n_columns`` (the beamlet group being truncated) and ``sm_count`` size the
    request: the launch is ``n_columns * n_chunks`` threads, so the chunk count
    needed to fill a device falls as the group widens. Defaults reproduce the
    single-column, reference-width case. Output is independent of the layout
    (test-pinned across an 8x span), like ``chunk_size`` and ``beamlet_group_size``.
    """
    scale = max(1, sm_count) / _TRUNCATION_REFERENCE_SMS if sm_count > 0 else 1.0
    target = max(1, int(TRUNCATION_TARGET_THREADS * scale))
    wanted = max(1, -(-target // max(1, n_columns)))  # chunks per column
    ceiling = max(1, n_voxels // _TRUNCATION_MIN_VOXELS_PER_CHUNK)
    n_chunks = min(wanted, ceiling, max(1, n_voxels))
    chunk = -(-n_voxels // n_chunks)  # ceil
    return -(-n_voxels // chunk), chunk


@wp.kernel
def column_max(
    mean: wp.array(dtype=wp.float64), n_voxels: int, col_max: wp.array(dtype=wp.float64)
):
    """Per-column maximum of a dense group map; one thread per (column, voxel).

    ``col_max`` must be zeroed by the caller, which reproduces the serial kernels'
    ``col_max = 0.0`` initialiser exactly — dose is non-negative, so a column with no
    deposit keeps a maximum of zero and its keep test rejects every voxel.
    """
    tid = wp.tid()
    local = tid // n_voxels
    wp.atomic_max(col_max, local, mean[tid])


@wp.kernel
def count_kept_per_chunk(
    mean: wp.array(dtype=wp.float64),
    n_voxels: int,
    n_chunks: int,
    chunk: int,
    truncation: wp.float64,
    col_max: wp.array(dtype=wp.float64),
    chunk_counts: wp.array(dtype=wp.int32),
):
    """Count the voxels surviving truncation in one chunk of one column."""
    tid = wp.tid()
    local = tid // n_chunks
    start = (tid - local * n_chunks) * chunk
    stop = min(start + chunk, n_voxels)
    base = local * n_voxels
    thr = truncation * col_max[local]
    c = int(0)  # noqa: UP018, RUF046 - Warp needs a dynamic int var for the loop counter
    for v in range(start, stop):
        m = mean[base + v]
        if m > wp.float64(0.0) and m >= thr:
            c += 1
    chunk_counts[tid] = c


@wp.kernel
def compact_column_chunked(
    mean: wp.array(dtype=wp.float64),
    sigma: wp.array(dtype=wp.float64),
    n_voxels: int,
    n_chunks: int,
    chunk: int,
    truncation: wp.float64,
    col_max: wp.array(dtype=wp.float64),
    chunk_base: wp.array(dtype=wp.int32),
    out_indices: wp.array(dtype=wp.int64),
    out_dose: wp.array(dtype=wp.float64),
    out_sigma: wp.array(dtype=wp.float64),
):
    """Scatter one chunk's surviving entries into the compact CSC arrays.

    ``chunk_base`` is each chunk's write cursor: its column's block offset plus the
    exclusive prefix of the chunk counts before it in that column. Scanning voxels
    ascending within a chunk, and laying chunks out ascending within a column, gives
    exactly the order ``np.flatnonzero`` produces on the host.
    """
    tid = wp.tid()
    local = tid // n_chunks
    start = (tid - local * n_chunks) * chunk
    stop = min(start + chunk, n_voxels)
    base = local * n_voxels
    thr = truncation * col_max[local]
    cursor = chunk_base[tid]
    for v in range(start, stop):
        m = mean[base + v]
        if m > wp.float64(0.0) and m >= thr:
            out_indices[cursor] = wp.int64(v)
            out_dose[cursor] = m
            out_sigma[cursor] = sigma[base + v]
            cursor += 1


@wp.struct
class PhotonModelTables:
    """Data of the photon kernel's non-default physics models; read-only.

    The ``model`` argument of a photon kernel compiled for a non-default model
    (:func:`make_photon_kernel`). The default kernel does not take it: its
    ``model`` argument is an ``int`` placeholder, so the clinical path carries no
    model data at all (the reasons, measured, are on
    :class:`ElectronModelTables`).

    ``pair_screening`` holds the screened Bethe-Heitler pair model's three scalars
    per material, ``(n_materials, 3)``: the ``(screening_constant, coulomb_low,
    coulomb_high)`` arguments of
    :func:`pyradmc.physics.pair.sample_pair_electron_energy`
    (:class:`pyradmc.data.pair.PairScreening`).

    ``air_*`` are the ``"transport"`` air-gap model's world data, as on
    :class:`ElectronModelTables`: the air box corners, its density and its
    material's table row (:class:`pyradmc.geometry.air_gap.AirGap`).

    A kernel that takes this struct gets a 1-element placeholder on the array of a
    model it was not compiled for, and zeros on the scalars.
    """

    pair_screening: wp.array2d(dtype=float)
    air_x_lo: float
    air_y_lo: float
    air_z_lo: float
    air_x_hi: float
    air_y_hi: float
    air_z_hi: float
    air_density: float
    air_material: int


_PHOTON_KERNELS: dict[tuple[int, bool], wp.Kernel] = {}


def make_photon_kernel(pair_model: int, air_gap_model: int = AIR_GAP_VACUUM) -> wp.Kernel:
    """Compile-time specialisation of the photon kernel on its physics model (cached).

    The photon counterpart of :func:`make_electron_kernel`, and the same
    mechanism for the same measured reason (AGENTS.md section 8): the pair model
    is a Python value read through ``wp.static`` at the site marked "pair model
    dispatch", so the other model's arm is not in the kernel at all.

    The default (``PAIR_UNIFORM_SPLIT``) lives in this module, as
    :data:`photon_kernel`, and takes an ``int`` placeholder as ``model``. Any
    other model is compiled in a Warp module of its own (``module="unique"``,
    same options) on the first run that selects it, and reads its data from
    ``model``, a :class:`PhotonModelTables`.

    The air-gap model is the second key, and only ``"transport"`` changes the
    photon kernel: a photon then is tracked through the air box too, analogically
    in the one homogeneous region and by Woodcock in the grid (mirror of
    :func:`pyradmc.transport.photon.photon_steps`), and every local deposit made in
    the air is escaped. ``"vacuum"`` and ``"analytic"`` share the vacuum kernel.
    """
    if air_gap_model not in (AIR_GAP_VACUUM, AIR_GAP_ANALYTIC, AIR_GAP_TRANSPORT):
        raise ValueError(f"no photon kernel for air-gap model code {air_gap_model}")
    transport_air = air_gap_model == AIR_GAP_TRANSPORT
    key = (pair_model, transport_air)
    cached = _PHOTON_KERNELS.get(key)
    if cached is not None:
        return cached
    if pair_model not in (PAIR_UNIFORM_SPLIT, PAIR_BETHE_HEITLER):
        raise ValueError(f"no photon kernel for pair model code {pair_model}")
    bethe_heitler_pair = pair_model == PAIR_BETHE_HEITLER
    if key == (PAIR_UNIFORM_SPLIT, False):
        decorate = wp.kernel
        model_type: type = int  # placeholder: the default kernel takes no model data
    else:
        decorate = wp.kernel(module="unique", module_options=dict(_MODULE_OPTIONS))
        model_type = PhotonModelTables

    def photon_kernel(  # Warp kernel body: compiled from its AST, never run as Python
        gi: GridInfo,
        si: GridInfo,
        density: wp.array3d(dtype=float),
        material: wp.array3d(dtype=wp.uint8),
        tab: Tables,
        model: PhotonModelTables,
        q_in: Queue,
        q_electron: Queue,
        q_photon_out: Queue,
        slots: wp.array(dtype=wp.uint32),
        edep: wp.array(dtype=wp.int64),
        escaped: wp.array(dtype=wp.int64),
        unscored: wp.array(dtype=wp.int64),
        deposited: wp.array(dtype=wp.int64),
        pcut: float,
        ecut: float,
        transport_electrons: int,
        dose_to_water: int,
        majorant_violations: wp.array(dtype=wp.int32),
    ):
        """One thread transports one photon to termination; Woodcock tracking.

        Sequencing mirrors ``transport.photon.photon_steps`` statement for statement;
        consult that loop for the physics commentary. ``gi`` is the transport grid;
        ``si`` the scoring grid deposits route into (equal to ``gi`` by default).
        ``dose_to_water`` selects the tally weighting (``_spr_factor``); the books
        stay physical either way.
        """
        tid = wp.tid()
        # A blind drain round launches at queue capacity; only the first ``count``
        # slots hold particles. A launch sized from the count never takes this.
        if tid >= wp.min(q_in.count[0], q_in.capacity):
            return
        e = q_in.energy[tid]
        beamlet = q_in.beamlet[tid]
        base = beamlet * si.column_stride
        w = q_in.weight[tid]
        primary = q_in.primary[tid]
        x = q_in.x[tid]
        y = q_in.y[tid]
        z = q_in.z[tid]
        ux = q_in.ux[tid]
        uy = q_in.uy[tid]
        uz = q_in.uz[tid]
        slots[tid] = q_in.rng[tid]
        state = WarpRNGState()
        state.slots = slots
        state.idx = tid

        # Model dispatch (air gap, compile time): under "transport" the world ends at
        # the air box, not the grid, and the vacuum flight goes to the box.
        if wp.static(transport_air):
            if not point_inside(
                x, y, z,
                model.air_x_lo, model.air_y_lo, model.air_z_lo,
                model.air_x_hi, model.air_y_hi, model.air_z_hi,
            ):  # fmt: skip
                t = slab_entry_distance(
                    x, y, z, ux, uy, uz,
                    model.air_x_lo, model.air_y_lo, model.air_z_lo,
                    model.air_x_hi, model.air_y_hi, model.air_z_hi,
                )  # fmt: skip
                if t >= _INFINITY_CM:
                    _escape(escaped, w * e)
                    return
                t += _ENTRY_NUDGE_CM
                x += t * ux
                y += t * uy
                z += t * uz
                if not point_inside(
                    x, y, z,
                    model.air_x_lo, model.air_y_lo, model.air_z_lo,
                    model.air_x_hi, model.air_y_hi, model.air_z_hi,
                ):  # fmt: skip
                    _escape(escaped, w * e)
                    return
        else:
            if not point_inside(x, y, z, gi.x_lo, gi.y_lo, gi.z_lo, gi.x_hi, gi.y_hi, gi.z_hi):
                t = slab_entry_distance(
                    x, y, z, ux, uy, uz, gi.x_lo, gi.y_lo, gi.z_lo, gi.x_hi, gi.y_hi, gi.z_hi
                )
                if t >= _INFINITY_CM:
                    _escape(escaped, w * e)
                    return
                t += _ENTRY_NUDGE_CM
                x += t * ux
                y += t * uy
                z += t * uz
                if not point_inside(x, y, z, gi.x_lo, gi.y_lo, gi.z_lo, gi.x_hi, gi.y_hi, gi.z_hi):
                    _escape(escaped, w * e)
                    return

        while True:
            if wp.static(transport_air):
                # Mirror of the reference loop's transported air: analog tracking in
                # the one homogeneous region, Woodcock in the grid; a flight that
                # leaves the grid restarts from its surface (memoryless), and a
                # photon reaching a region face is carried across along its normal.
                if not point_inside(x, y, z, gi.x_lo, gi.y_lo, gi.z_lo, gi.x_hi, gi.y_hi, gi.z_hi):
                    rho = model.air_density
                    mat = model.air_material
                    mu_compton, mu_photo, mu_pair, mu_rayleigh = _photon_coefficients(
                        tab, mat, rho, e
                    )
                    mu_real = mu_compton + mu_photo + mu_pair + mu_rayleigh
                    step = float(_INFINITY_CM)
                    if mu_real > 0.0:
                        step = sample_path_length(mu_real, state)
                    t_region = air_region_distance(
                        x, y, z, ux, uy, uz,
                        gi.x_lo, gi.y_lo, gi.z_lo, gi.x_hi, gi.y_hi, gi.z_hi,
                        model.air_x_lo, model.air_y_lo, model.air_z_lo,
                        model.air_x_hi, model.air_y_hi, model.air_z_hi,
                    )  # fmt: skip
                    if step >= t_region:
                        axis = air_region_face_axis(
                            x, y, z, ux, uy, uz,
                            gi.x_lo, gi.y_lo, gi.z_lo, gi.x_hi, gi.y_hi, gi.z_hi,
                            model.air_x_lo, model.air_y_lo, model.air_z_lo,
                            model.air_x_hi, model.air_y_hi, model.air_z_hi,
                        )  # fmt: skip
                        dx, dy, dz = nudge_across_face(axis, ux, uy, uz, BOUNDARY_NUDGE_CM)
                        x += t_region * ux + dx
                        y += t_region * uy + dy
                        z += t_region * uz + dz
                        if not point_inside(
                            x, y, z,
                            model.air_x_lo, model.air_y_lo, model.air_z_lo,
                            model.air_x_hi, model.air_y_hi, model.air_z_hi,
                        ):  # fmt: skip
                            _escape(escaped, w * e)
                            return
                        continue
                    x += step * ux
                    y += step * uy
                    z += step * uz
                else:
                    mu_majorant = lookup_1d(
                        tab.majorant, tab.p_log_e_min, tab.p_inv_dlog, tab.n_points, e
                    )
                    step = sample_path_length(mu_majorant, state)
                    x_start = x
                    y_start = y
                    z_start = z
                    x += step * ux
                    y += step * uy
                    z += step * uz
                    if not point_inside(
                        x, y, z, gi.x_lo, gi.y_lo, gi.z_lo, gi.x_hi, gi.y_hi, gi.z_hi
                    ):
                        t_exit = box_exit_distance(
                            x_start, y_start, z_start, ux, uy, uz,
                            gi.x_lo, gi.y_lo, gi.z_lo, gi.x_hi, gi.y_hi, gi.z_hi,
                        )  # fmt: skip
                        axis = box_exit_axis(
                            x_start, y_start, z_start, ux, uy, uz,
                            gi.x_lo, gi.y_lo, gi.z_lo, gi.x_hi, gi.y_hi, gi.z_hi,
                        )  # fmt: skip
                        dx, dy, dz = nudge_across_face(axis, ux, uy, uz, BOUNDARY_NUDGE_CM)
                        x = x_start + t_exit * ux + dx
                        y = y_start + t_exit * uy + dy
                        z = z_start + t_exit * uz + dz
                        if not point_inside(
                            x, y, z,
                            model.air_x_lo, model.air_y_lo, model.air_z_lo,
                            model.air_x_hi, model.air_y_hi, model.air_z_hi,
                        ):  # fmt: skip
                            _escape(escaped, w * e)
                            return
                        continue
                    ix = point_axis_index(x, gi.x_lo, gi.sx, gi.nx)
                    iy = point_axis_index(y, gi.y_lo, gi.sy, gi.ny)
                    iz = point_axis_index(z, gi.z_lo, gi.sz, gi.nz)
                    rho = density[ix, iy, iz]
                    mat = int(material[ix, iy, iz])  # uint8 voxel map -> table row index
                    mu_compton, mu_photo, mu_pair, mu_rayleigh = _photon_coefficients(
                        tab, mat, rho, e
                    )
                    mu_real = mu_compton + mu_photo + mu_pair + mu_rayleigh
                    if mu_real > mu_majorant * (1.0 + _MAJORANT_TOLERANCE):
                        wp.atomic_add(majorant_violations, 0, 1)
                        _escape(escaped, w * e)
                        return
                    if uniform(state) * mu_majorant >= mu_real:
                        continue  # delta (fictitious) scattering
            else:
                mu_majorant = lookup_1d(
                    tab.majorant, tab.p_log_e_min, tab.p_inv_dlog, tab.n_points, e
                )
                step = sample_path_length(mu_majorant, state)
                x += step * ux
                y += step * uy
                z += step * uz
                if not point_inside(x, y, z, gi.x_lo, gi.y_lo, gi.z_lo, gi.x_hi, gi.y_hi, gi.z_hi):
                    _escape(escaped, w * e)
                    return

                ix = point_axis_index(x, gi.x_lo, gi.sx, gi.nx)
                iy = point_axis_index(y, gi.y_lo, gi.sy, gi.ny)
                iz = point_axis_index(z, gi.z_lo, gi.sz, gi.nz)
                rho = density[ix, iy, iz]
                mat = int(material[ix, iy, iz])  # uint8 voxel map -> table row index
                mu_compton = rho * lookup_2d(
                    tab.mu_compton, mat, tab.p_log_e_min, tab.p_inv_dlog, tab.n_points, e
                )
                mu_photo = rho * lookup_2d(
                    tab.mu_photo, mat, tab.p_log_e_min, tab.p_inv_dlog, tab.n_points, e
                )
                mu_pair = rho * lookup_2d(
                    tab.mu_pair, mat, tab.p_log_e_min, tab.p_inv_dlog, tab.n_points, e
                )
                mu_rayleigh = rho * lookup_2d(
                    tab.mu_rayleigh, mat, tab.p_log_e_min, tab.p_inv_dlog, tab.n_points, e
                )
                mu_real = mu_compton + mu_photo + mu_pair + mu_rayleigh
                if mu_real > mu_majorant * (1.0 + _MAJORANT_TOLERANCE):
                    wp.atomic_add(majorant_violations, 0, 1)
                    _escape(escaped, w * e)
                    return

                if uniform(state) * mu_majorant >= mu_real:
                    continue  # delta (fictitious) scattering

            process = select_photon_process(mu_compton, mu_photo, mu_pair, mu_rayleigh, state)

            if process == PhotonProcess.RAYLEIGH:
                cos_coherent = sample_coherent_cos_theta_form_factor(
                    tab.coherent_cumulative[mat], tab.coherent_x, tab.n_coherent, e, state
                )
                phi = 2.0 * math.pi * uniform(state)
                ux, uy, uz = rotate_direction(ux, uy, uz, cos_coherent, phi)
            elif process == PhotonProcess.COMPTON:
                if PHOTON_SPLIT_N > 1 and primary != 0:
                    # Compton splitting: the source photon samples
                    # PHOTON_SPLIT_N independent final states, each copy (scattered
                    # photon + recoil electron) weighted w/N and pushed as a
                    # non-primary photon; the primary's thread ends here. Ships at
                    # PHOTON_SPLIT_N=1 (analog), where the constant guard above
                    # dead-codes this block and a primary's first Compton continues
                    # in-thread like every later scatter — no re-queue, no child
                    # stream; the N > 1 machinery compiles in unchanged whenever the
                    # constant says so. Only the primary splits, so the population
                    # is bounded.
                    # Copies get child streams (spawn_stream), the warp counterpart
                    # of the reference's sequential draws; each copy conserves energy
                    # (scattered + recoil = e), so the balance stays exact.
                    split_w = w / float(PHOTON_SPLIT_N)
                    for _ in range(PHOTON_SPLIT_N):
                        ratio = sample_compton_energy_ratio(e, state)
                        recoil = e * (1.0 - ratio)
                        phi = 2.0 * math.pi * uniform(state)
                        if transport_electrons != 0 and recoil > ecut:
                            cos_electron = compton_electron_cos_theta(e, ratio)
                            ex, ey, ez = rotate_direction(ux, uy, uz, cos_electron, phi + math.pi)
                            _queue_push(
                                q_electron,
                                ELECTRON,
                                beamlet,
                                recoil,
                                split_w,
                                x,
                                y,
                                z,
                                ex,
                                ey,
                                ez,
                                spawn_stream(state),
                            )
                        else:
                            f = _spr_factor(tab, dose_to_water, recoil, mat, ecut)
                            if wp.static(transport_air):
                                _deposit_in_world(
                                    edep,
                                    deposited,
                                    unscored,
                                    si,
                                    base,
                                    x,
                                    y,
                                    z,
                                    split_w * recoil,
                                    f,
                                    dose_to_water,
                                    escaped,
                                    gi,
                                )
                            else:
                                _deposit(
                                    edep,
                                    deposited,
                                    unscored,
                                    si,
                                    base,
                                    x,
                                    y,
                                    z,
                                    split_w * recoil,
                                    f,
                                    dose_to_water,
                                )
                        cos_gamma = compton_cos_theta(e, ratio)
                        gx, gy, gz = rotate_direction(ux, uy, uz, cos_gamma, phi)
                        e_scatter = e * ratio
                        if e_scatter <= pcut:
                            f = _spr_factor(tab, dose_to_water, e_scatter, mat, ecut)
                            if wp.static(transport_air):
                                _deposit_in_world(
                                    edep,
                                    deposited,
                                    unscored,
                                    si,
                                    base,
                                    x,
                                    y,
                                    z,
                                    split_w * e_scatter,
                                    f,
                                    dose_to_water,
                                    escaped,
                                    gi,
                                )
                            else:
                                _deposit(
                                    edep,
                                    deposited,
                                    unscored,
                                    si,
                                    base,
                                    x,
                                    y,
                                    z,
                                    split_w * e_scatter,
                                    f,
                                    dose_to_water,
                                )
                        else:
                            copy_w = split_w
                            keep = True
                            if (
                                e_scatter < PHOTON_ROULETTE_MEV
                                and wp.abs(copy_w) < PHOTON_ROULETTE_WEIGHT_CAP
                            ):
                                new_w = roulette_weight(copy_w, PHOTON_ROULETTE_SURVIVAL, state)
                                _escape(escaped, (copy_w - new_w) * e_scatter)
                                if new_w == 0.0:
                                    keep = False
                                else:
                                    copy_w = new_w
                            if keep:
                                _queue_push(
                                    q_photon_out,
                                    PHOTON,
                                    beamlet,
                                    e_scatter,
                                    copy_w,
                                    x,
                                    y,
                                    z,
                                    gx,
                                    gy,
                                    gz,
                                    spawn_stream(state),
                                )
                    return
                # Non-primary photon: single scatter, continue in-thread — the bulk
                # of the cascade. Only the source photon's first Compton re-queues
                # (splitting, above); everything here mirrors the reference loop.
                ratio = sample_compton_energy_ratio(e, state)
                recoil = e * (1.0 - ratio)
                phi = 2.0 * math.pi * uniform(state)
                if transport_electrons != 0 and recoil > ecut:
                    cos_electron = compton_electron_cos_theta(e, ratio)
                    ex, ey, ez = rotate_direction(ux, uy, uz, cos_electron, phi + math.pi)
                    _queue_push(
                        q_electron,
                        ELECTRON,
                        beamlet,
                        recoil,
                        w,
                        x,
                        y,
                        z,
                        ex,
                        ey,
                        ez,
                        spawn_stream(state),
                    )
                else:
                    f = _spr_factor(tab, dose_to_water, recoil, mat, ecut)
                    if wp.static(transport_air):
                        _deposit_in_world(
                            edep,
                            deposited,
                            unscored,
                            si,
                            base,
                            x,
                            y,
                            z,
                            w * recoil,
                            f,
                            dose_to_water,
                            escaped,
                            gi,
                        )
                    else:
                        _deposit(
                            edep,
                            deposited,
                            unscored,
                            si,
                            base,
                            x,
                            y,
                            z,
                            w * recoil,
                            f,
                            dose_to_water,
                        )
                cos_gamma = compton_cos_theta(e, ratio)
                ux, uy, uz = rotate_direction(ux, uy, uz, cos_gamma, phi)
                e *= ratio
                if e <= pcut:
                    if wp.static(transport_air):
                        _deposit_in_world(
                            edep,
                            deposited,
                            unscored,
                            si,
                            base,
                            x,
                            y,
                            z,
                            w * e,
                            _spr_factor(tab, dose_to_water, e, mat, ecut),
                            dose_to_water,
                            escaped,
                            gi,
                        )
                    else:
                        _deposit(
                            edep,
                            deposited,
                            unscored,
                            si,
                            base,
                            x,
                            y,
                            z,
                            w * e,
                            _spr_factor(tab, dose_to_water, e, mat, ecut),
                            dose_to_water,
                        )
                    return
                if e < PHOTON_ROULETTE_MEV and wp.abs(w) < PHOTON_ROULETTE_WEIGHT_CAP:
                    # Basic VR, mirror of the reference loop: roulette the softened
                    # scattered photon; the signed ledger entry keeps the balance exact.
                    new_w = roulette_weight(w, PHOTON_ROULETTE_SURVIVAL, state)
                    _escape(escaped, (w - new_w) * e)
                    if new_w == 0.0:
                        return
                    w = new_w
            elif process == PhotonProcess.PHOTOELECTRIC:
                if transport_electrons != 0 and e > ecut:
                    _queue_push(
                        q_electron,
                        ELECTRON,
                        beamlet,
                        e,
                        w,
                        x,
                        y,
                        z,
                        ux,
                        uy,
                        uz,
                        spawn_stream(state),
                    )
                else:
                    if wp.static(transport_air):
                        _deposit_in_world(
                            edep,
                            deposited,
                            unscored,
                            si,
                            base,
                            x,
                            y,
                            z,
                            w * e,
                            _spr_factor(tab, dose_to_water, e, mat, ecut),
                            dose_to_water,
                            escaped,
                            gi,
                        )
                    else:
                        _deposit(
                            edep,
                            deposited,
                            unscored,
                            si,
                            base,
                            x,
                            y,
                            z,
                            w * e,
                            _spr_factor(tab, dose_to_water, e, mat, ecut),
                            dose_to_water,
                        )
                return
            else:  # pair production
                kinetic = e - 2.0 * ELECTRON_MASS_MEV
                if transport_electrons != 0:
                    # Pair model dispatch (compile time, wp.static): the electron's
                    # share and the two directions; the positron takes the rest.
                    # PAIR_UNIFORM_SPLIT: one uniform for the share, both leptons
                    # forward. PAIR_BETHE_HEITLER: screened Bethe-Heitler sharing for
                    # this voxel's material, then each transported lepton draws its
                    # own polar angle and azimuth (mirror of the reference loop). The
                    # angle travels as 1 - cos(theta): float32 cannot hold the cosine
                    # of an angle of order 1/gamma.
                    if wp.static(bethe_heitler_pair):
                        share_e = sample_pair_electron_energy(
                            e,
                            model.pair_screening[mat, 0],
                            model.pair_screening[mat, 1],
                            model.pair_screening[mat, 2],
                            state,
                        )
                        share_p = kinetic - share_e
                    else:
                        fraction = uniform(state)
                        share_e = fraction * kinetic
                        share_p = (1.0 - fraction) * kinetic
                    if share_e > ecut:
                        if wp.static(bethe_heitler_pair):
                            one_minus_cos = sample_pair_one_minus_cos_theta(share_e, state)
                            phi = 2.0 * math.pi * uniform(state)
                            lx, ly, lz = rotate_direction_one_minus_cos(
                                ux, uy, uz, one_minus_cos, phi
                            )
                            _queue_push(
                                q_electron,
                                ELECTRON,
                                beamlet,
                                share_e,
                                w,
                                x,
                                y,
                                z,
                                lx,
                                ly,
                                lz,
                                spawn_stream(state),
                            )
                        else:
                            _queue_push(
                                q_electron,
                                ELECTRON,
                                beamlet,
                                share_e,
                                w,
                                x,
                                y,
                                z,
                                ux,
                                uy,
                                uz,
                                spawn_stream(state),
                            )
                    else:
                        f = _spr_factor(tab, dose_to_water, share_e, mat, ecut)
                        if wp.static(transport_air):
                            _deposit_in_world(
                                edep,
                                deposited,
                                unscored,
                                si,
                                base,
                                x,
                                y,
                                z,
                                w * share_e,
                                f,
                                dose_to_water,
                                escaped,
                                gi,
                            )
                        else:
                            _deposit(
                                edep,
                                deposited,
                                unscored,
                                si,
                                base,
                                x,
                                y,
                                z,
                                w * share_e,
                                f,
                                dose_to_water,
                            )
                    if share_p > ecut:
                        if wp.static(bethe_heitler_pair):
                            one_minus_cos = sample_pair_one_minus_cos_theta(share_p, state)
                            phi = 2.0 * math.pi * uniform(state)
                            lx, ly, lz = rotate_direction_one_minus_cos(
                                ux, uy, uz, one_minus_cos, phi
                            )
                            _queue_push(
                                q_electron,
                                POSITRON,
                                beamlet,
                                share_p,
                                w,
                                x,
                                y,
                                z,
                                lx,
                                ly,
                                lz,
                                spawn_stream(state),
                            )
                        else:
                            _queue_push(
                                q_electron,
                                POSITRON,
                                beamlet,
                                share_p,
                                w,
                                x,
                                y,
                                z,
                                ux,
                                uy,
                                uz,
                                spawn_stream(state),
                            )
                    else:
                        f = _spr_factor(tab, dose_to_water, share_p, mat, ecut)
                        if wp.static(transport_air):
                            _deposit_in_world(
                                edep,
                                deposited,
                                unscored,
                                si,
                                base,
                                x,
                                y,
                                z,
                                w * share_p,
                                f,
                                dose_to_water,
                                escaped,
                                gi,
                            )
                        else:
                            _deposit(
                                edep,
                                deposited,
                                unscored,
                                si,
                                base,
                                x,
                                y,
                                z,
                                w * share_p,
                                f,
                                dose_to_water,
                            )
                        if wp.static(transport_air):
                            _annihilate_in_world(
                                x,
                                y,
                                z,
                                si,
                                state,
                                q_photon_out,
                                edep,
                                deposited,
                                unscored,
                                pcut,
                                beamlet,
                                base,
                                w,
                                _spr_factor(tab, dose_to_water, ELECTRON_MASS_MEV, mat, ecut),
                                dose_to_water,
                                escaped,
                                gi,
                            )
                        else:
                            _annihilate_at_rest(
                                x,
                                y,
                                z,
                                si,
                                state,
                                q_photon_out,
                                edep,
                                deposited,
                                unscored,
                                pcut,
                                beamlet,
                                base,
                                w,
                                _spr_factor(tab, dose_to_water, ELECTRON_MASS_MEV, mat, ecut),
                                dose_to_water,
                            )
                else:
                    f = _spr_factor(tab, dose_to_water, kinetic, mat, ecut)
                    if wp.static(transport_air):
                        _deposit_in_world(
                            edep,
                            deposited,
                            unscored,
                            si,
                            base,
                            x,
                            y,
                            z,
                            w * kinetic,
                            f,
                            dose_to_water,
                            escaped,
                            gi,
                        )
                    else:
                        _deposit(
                            edep,
                            deposited,
                            unscored,
                            si,
                            base,
                            x,
                            y,
                            z,
                            w * kinetic,
                            f,
                            dose_to_water,
                        )
                    if wp.static(transport_air):
                        _annihilate_in_world(
                            x,
                            y,
                            z,
                            si,
                            state,
                            q_photon_out,
                            edep,
                            deposited,
                            unscored,
                            pcut,
                            beamlet,
                            base,
                            w,
                            _spr_factor(tab, dose_to_water, ELECTRON_MASS_MEV, mat, ecut),
                            dose_to_water,
                            escaped,
                            gi,
                        )
                    else:
                        _annihilate_at_rest(
                            x,
                            y,
                            z,
                            si,
                            state,
                            q_photon_out,
                            edep,
                            deposited,
                            unscored,
                            pcut,
                            beamlet,
                            base,
                            w,
                            _spr_factor(tab, dose_to_water, ELECTRON_MASS_MEV, mat, ecut),
                            dose_to_water,
                        )
                return

    # As in make_electron_kernel: the type of ``model`` is the one thing about the
    # signature that depends on the model, and string annotations cannot name it.
    photon_kernel.__annotations__["model"] = model_type
    kernel = decorate(photon_kernel)
    _PHOTON_KERNELS[key] = kernel
    return kernel


photon_kernel = make_photon_kernel(PAIR_UNIFORM_SPLIT)
"""The photon kernel of the default physics models; see :func:`make_photon_kernel`."""


def photon_kernel_for(tab: Tables, air_gap_model: int) -> wp.Kernel:
    """Return the photon kernel compiled for the models ``tab`` was built under.

    See :func:`electron_kernel_for`. Called on the host, before a launch.
    """
    return make_photon_kernel(int(tab.pair_model), int(air_gap_model))


@wp.struct
class ElectronModelTables:
    """Data of the electron kernel's non-default physics models; read-only.

    The ``model`` argument of an electron kernel compiled for a non-default model
    (:func:`make_electron_kernel`). The default kernel does not take it: its
    ``model`` argument is an ``int`` placeholder, so the clinical path carries no
    model data at all. Measured on CUDA against develop b858f86 (thin-target,
    per-round ratios, sd 0.001 to 0.003): these three arrays as fields of
    :class:`Tables` 1.011 to 1.016 with nothing reading them (that struct is
    copied into the helper calls of every kernel); as this struct passed to the
    default kernel too 0.994 to 1.000; with the ``int`` placeholder 0.989 to
    0.990, which is where the kernel stood before any second model existed.

    ``brems_cross_section``, ``stopping_radiative_restricted`` and
    ``brems_screening`` are the screened Bethe-Heitler model's data
    (:class:`pyradmc.data.bethe_heitler.BetheHeitlerTables`), on the electron grid
    of :class:`Tables`, whose lookup metadata they share.

    ``bhabha``, ``annihilation`` and ``positron_restricted_range`` are the
    ``"bhabha-in-flight"`` positron model's data
    (:class:`pyradmc.data.positron.PositronTables`) on the same electron grid;
    ``positron_energy_of_restricted_range`` is the inverse of the last on a
    log-range grid of its own, with ``positron_r_log_min`` and
    ``positron_r_inv_dlog`` as its lookup metadata (the positron counterparts of
    ``Tables.energy_of_restricted_range``, ``r_log_min`` and ``r_inv_dlog``).

    ``air_*`` are the ``"analytic"`` air-gap model's world data: the air box
    corners, its density and its material's table row
    (:class:`pyradmc.geometry.air_gap.AirGap`). Scalars, so a kernel not compiled
    for the model carries them unread.

    A ``wp.struct`` needs a valid array on every field, so a kernel that takes
    this struct gets a 1-element placeholder on the fields of the models it was
    not compiled for.
    """

    brems_cross_section: wp.array2d(dtype=float)
    stopping_radiative_restricted: wp.array2d(dtype=float)
    brems_screening: wp.array2d(dtype=float)
    bhabha: wp.array2d(dtype=float)
    annihilation: wp.array2d(dtype=float)
    positron_restricted_range: wp.array2d(dtype=float)
    positron_energy_of_restricted_range: wp.array2d(dtype=float)
    positron_r_log_min: float
    positron_r_inv_dlog: float
    air_x_lo: float
    air_y_lo: float
    air_z_lo: float
    air_x_hi: float
    air_y_hi: float
    air_z_hi: float
    air_density: float
    air_material: int
    air_max_substep: float


_ELECTRON_KERNELS: dict[tuple[int, int, int, bool, bool], wp.Kernel] = {}

_AIR_BISECTION_STEPS = 40  # halves the float32 log-energy bracket to its last bit


@wp.func
def _csda_energy_after(tab: Tables, material: int, e: float, mass_path: float, floor: float):
    """Energy after ``mass_path`` g/cm^2 on the CSDA range; 0 when it ends below ``floor``.

    The kernel side of :func:`pyradmc.transport.air.csda_energy_after`: bisection
    in ``ln E`` on the material's ``csda_range`` row of the electron grid.
    """
    target = (
        lookup_2d(tab.csda_range, material, tab.e_log_e_min, tab.e_inv_dlog, tab.n_points, e)
        - mass_path
    )
    r_floor = lookup_2d(
        tab.csda_range, material, tab.e_log_e_min, tab.e_inv_dlog, tab.n_points, floor
    )
    if target <= r_floor:
        return 0.0
    lo = float(wp.log(floor))
    hi = float(wp.log(e))
    for _step in range(_AIR_BISECTION_STEPS):
        mid = 0.5 * (lo + hi)
        r_mid = lookup_2d(
            tab.csda_range, material, tab.e_log_e_min, tab.e_inv_dlog, tab.n_points, wp.exp(mid)
        )
        if r_mid < target:
            lo = mid
        else:
            hi = mid
    return wp.exp(0.5 * (lo + hi))


def make_electron_kernel(
    brems_model: int,
    positron_model: int = POSITRON_MOLLER_AT_REST,
    air_gap_model: int = AIR_GAP_VACUUM,
    field: bool = False,
    matching: bool = False,
    leptons: int = LEPTONS_BOTH,
) -> wp.Kernel:
    """Compile-time specialisation of the electron kernel on its physics models (cached).

    One kernel per model combination, from one source: the model is a Python value
    captured by the kernel body and read through ``wp.static``, so Warp resolves
    every "model dispatch" site while generating code and the other model's arm
    is not in the kernel at all. The alternative, a run-time branch on
    ``tab.brems_model``, was measured on the thin-target path at 1.067 (12 MeV
    electrons), 1.072 (6 MeV photons) and 1.081 (18 MeV photons) of develop
    b858f86 on CUDA (interleaved per-round ratios, sd 0.001 to 0.004; RTX 4070,
    2026-11-14) although the branch is never taken there: a code-generation cost
    of the second arm existing in the loop. Compiled per model, the same three
    cases stand at 0.990, 0.989 and 0.989, where the kernel stood before a second
    model existed; the CPU does not resolve either (1.00, sd 0.01 to 0.04).

    The default combination (``BREMS_THIN_TARGET`` with
    ``POSITRON_MOLLER_AT_REST``) lives in this module, as
    :data:`electron_kernel`. Every other combination is compiled in a Warp module
    of its own (``module="unique"``, same options), on the first run that selects
    it: the shared module's binary, and with it the default path, does not depend
    on which other models exist or have been used. A non-default kernel reads its
    model's tables from ``model``, an :class:`ElectronModelTables`; the default
    kernel's ``model`` is an ``int`` placeholder (measurements on that class).

    The positron model is the second key. It is compiled in the same way, but a
    thread learns only at run time whether it carries a positron, so the
    ``"bhabha-in-flight"`` arm sits under ``wp.static`` *and* ``is_positron``: a
    kernel compiled for it runs electrons through the electron arms unchanged,
    and a kernel not compiled for it does not contain it.

    The air-gap model is the third key: under ``"analytic"`` a particle that
    starts in the air crosses it in one sampled step before the vacuum flight,
    mirroring :func:`pyradmc.transport.air.analytic_air_crossing`; under
    ``"transport"`` the air box is one more region the loop steps through, with
    its surface as the face and no field (mirror of
    :func:`pyradmc.transport.electron.electron_steps`). The air's data is on
    ``model``.

    A further process is one more argument: the model code joins the cache key,
    the body reads it through ``wp.static`` at its marked sites, and
    :func:`electron_kernel_for` passes it on. :func:`make_photon_kernel` is the
    same shape for pair production.

    The magnetic field is the fourth key, and not a model: ``field=False`` leaves
    the field sampling out of the kernel (``wp.static`` at its one site), so every
    substep is field-free, exactly as the field kernel runs where ``|B| = 0``. The
    engine takes the field kernel only for a field that is nonzero somewhere
    (``WarpEngine._field_kernel``). The field code alone held the kernel at about
    230 registers per thread, against about 130 without it: compiled out, the
    field-free path ran at 0.60 (6 and 15 MeV electrons), 0.65 (6 MeV photons) and
    0.92 (200 MeV electrons) of the kernel holding it (CUDA, 2.5 mm water,
    interleaved rounds, 2026-12-18; ``docs/decisions.md``, "The field code in a
    kernel of its own"). A field kernel lives in a Warp module of its own, like a
    non-default model; with the default models it still takes the ``int``
    placeholder for ``model``.

    The matching-voxel rule is the fifth key, an option and not a model
    (``matching_voxel_tolerance``; docs/decisions.md, "Chords across matching
    voxels"). ``matching=False`` compiles none of it: every chord is cut at the
    first face it reaches and filed whole, and the kernel is the one before the
    rule, statement for statement. ``matching=True`` walks a chord on through
    faces into voxels that match the substep's medium to the kernel argument
    ``matching_tolerance`` (:func:`pyradmc.geometry.grid.chord_face_cut`) and
    splits its deposit at each face crossed (:func:`_deposit_chord`). On CUDA the
    rule costs about twice the run time of the kernel without it, so it lives in a
    Warp module of its own, and only a run whose resolved tolerance is not ``None``
    takes it (by default, clinical electron runs without a field:
    :func:`pyradmc.transport.electron.resolve_matching_voxel_tolerance`).

    ``leptons`` is the sixth key and no physics: which of the queue's particles the
    kernel transports. ``LEPTONS_BOTH`` takes every one. ``LEPTONS_ELECTRONS``
    returns on a positron and holds no positron code; ``LEPTONS_POSITRONS`` takes
    the positrons :func:`list_positrons` listed, whose number is the kernel argument
    ``positron_count`` (an ``int`` placeholder in the other two). The engine launches
    the last two after one another where :func:`splits_positrons` says so.
    """
    key = (brems_model, positron_model, air_gap_model, bool(field), bool(matching), leptons)
    cached = _ELECTRON_KERNELS.get(key)
    if cached is not None:
        return cached
    if brems_model not in (BREMS_THIN_TARGET, BREMS_BETHE_HEITLER):
        raise ValueError(f"no electron kernel for bremsstrahlung model code {brems_model}")
    if positron_model not in (POSITRON_MOLLER_AT_REST, POSITRON_BHABHA_IN_FLIGHT):
        raise ValueError(f"no electron kernel for positron model code {positron_model}")
    if air_gap_model not in (AIR_GAP_VACUUM, AIR_GAP_ANALYTIC, AIR_GAP_TRANSPORT):
        raise ValueError(f"no electron kernel for air-gap model code {air_gap_model}")
    if leptons not in (LEPTONS_BOTH, LEPTONS_ELECTRONS, LEPTONS_POSITRONS):
        raise ValueError(f"no electron kernel for lepton selection {leptons}")
    only_electrons = leptons == LEPTONS_ELECTRONS
    only_positrons = leptons == LEPTONS_POSITRONS
    bethe_heitler = brems_model == BREMS_BETHE_HEITLER
    in_flight_model = positron_model == POSITRON_BHABHA_IN_FLIGHT and not only_electrons
    analytic_air = air_gap_model == AIR_GAP_ANALYTIC
    transport_air = air_gap_model == AIR_GAP_TRANSPORT
    with_field = bool(field)
    with_matching = bool(matching)
    default_models = key[:3] == (BREMS_THIN_TARGET, POSITRON_MOLLER_AT_REST, AIR_GAP_VACUUM)
    if default_models and not with_field and not with_matching and leptons == LEPTONS_BOTH:
        decorate = wp.kernel
    else:
        decorate = wp.kernel(module="unique", module_options=dict(_MODULE_OPTIONS))
    # The default models take no model data: an ``int`` placeholder, field or not.
    model_type: type = int if default_models else ElectronModelTables

    def electron_kernel(  # Warp kernel body: compiled from its AST, never run as Python
        gi: GridInfo,
        si: GridInfo,
        density: wp.array3d(dtype=float),
        material: wp.array3d(dtype=wp.uint8),
        tab: Tables,
        model: ElectronModelTables,
        q_in: Queue,
        q_photon: Queue,
        q_electron_out: Queue,
        slots: wp.array(dtype=wp.uint32),
        edep: wp.array(dtype=wp.int64),
        escaped: wp.array(dtype=wp.int64),
        unscored: wp.array(dtype=wp.int64),
        deposited: wp.array(dtype=wp.int64),
        pcut: float,
        ecut: float,
        step_energy_fraction: float,
        deposit_resolution: float,
        matching_tolerance: float,
        msc_model_gs: int,
        dose_to_water: int,
        positron_count: int,
    ):
        """One thread transports one electron or positron; Class II condensed history.

        Sequencing mirrors ``transport.electron.electron_steps`` statement for
        statement; delta rays go to the electron out-queue instead of a stack, and
        bremsstrahlung/annihilation photons to the photon queue. ``gi`` is the
        transport grid; ``si`` the scoring grid deposits route into.
        ``dose_to_water`` selects the tally weighting (``_spr_factor``): one factor
        per substep, at the substep's initial energy and voxel material — the same
        (E, material) the restricted stopping power charged the loss with.
        ``matching_tolerance`` is the run's ``matching_voxel_tolerance``: a hinge
        chord is not cut at a face into a voxel that matches the substep's medium
        (:func:`pyradmc.geometry.grid.chord_face_cut`). Read only by a kernel compiled
        with the rule (``matching=True``); the others take it unread.
        """
        tid = wp.tid()
        # Blind drain rounds launch at capacity; see photon_kernel. ``slot`` is the
        # particle's place in the queue: this thread's, or the listed positron's.
        if wp.static(only_positrons):
            if tid >= positron_count[0]:
                return
            slot = q_in.primary[tid]
            is_positron = True
        else:
            if tid >= wp.min(q_in.count[0], q_in.capacity):
                return
            slot = tid
            if wp.static(only_electrons):
                if q_in.kind[slot] == POSITRON:  # transported by the next launch
                    return
                is_positron = False
            else:
                is_positron = q_in.kind[slot] == POSITRON
        e = q_in.energy[slot]
        # Nudge walked into the current voxel, charged by its first substep there.
        carry = float(0.0)  # noqa: UP018 - Warp needs a dynamic var mutated in the loop
        # Mean free paths left to the next discrete event, negative before one is
        # drawn; spent over every substep's walked path and drawn afresh only after
        # an event fires (mirror of the reference loop). A thread carries one
        # particle from start to end, so it lives here, not in the queue.
        mfp_left = float(-1.0)  # noqa: UP018 - Warp needs a dynamic var mutated in the loop
        beamlet = q_in.beamlet[slot]
        base = beamlet * si.column_stride
        w = q_in.weight[slot]
        x = q_in.x[slot]
        y = q_in.y[slot]
        z = q_in.z[slot]
        ux = q_in.ux[slot]
        uy = q_in.uy[slot]
        uz = q_in.uz[slot]
        # The stream lives at the particle's queue slot, not the thread's index: the
        # electron and the positron launch of one queue run at the same time.
        slots[slot] = q_in.rng[slot]
        state = WarpRNGState()
        state.slots = slots
        state.idx = slot

        latent = 0.0
        if is_positron:
            latent = 2.0 * ELECTRON_MASS_MEV

        # Model dispatch (air gap): the analytic crossing of the air to the grid
        # surface, mirroring transport.air.analytic_air_crossing; the vacuum flight
        # below then nudges the particle in.
        if wp.static(analytic_air):  # noqa: SIM102 - resolved at compile time
            if not point_inside(x, y, z, gi.x_lo, gi.y_lo, gi.z_lo, gi.x_hi, gi.y_hi, gi.z_hi):
                t_air = slab_entry_distance(
                    x, y, z, ux, uy, uz, gi.x_lo, gi.y_lo, gi.z_lo, gi.x_hi, gi.y_hi, gi.z_hi
                )
                if t_air < _INFINITY_CM:
                    length = air_path_length(
                        x, y, z, ux, uy, uz, t_air,
                        model.air_x_lo, model.air_y_lo, model.air_z_lo,
                        model.air_x_hi, model.air_y_hi, model.air_z_hi,
                    )  # fmt: skip
                    if length > 0.0:
                        e_out = _csda_energy_after(
                            tab, model.air_material, e, model.air_density * length, ecut
                        )
                        if e_out <= 0.0:  # stopped in the air: latent energy goes too
                            _escape(escaped, w * (e + latent))
                            return
                        power = model.air_density * lookup_2d(
                            tab.scattering_power,
                            model.air_material,
                            tab.e_log_e_min,
                            tab.e_inv_dlog,
                            tab.n_points,
                            0.5 * (e + e_out),
                        )
                        off_1, slope_1 = sample_fermi_eyges_plane(power, length, state)
                        off_2, slope_2 = sample_fermi_eyges_plane(power, length, state)
                        vac = t_air - length
                        x, y, z, ux, uy, uz = air_passage(
                            x + vac * ux, y + vac * uy, z + vac * uz, ux, uy, uz,
                            length, off_1, slope_1, off_2, slope_2,
                        )  # fmt: skip
                        _escape(escaped, w * (e - e_out))
                        e = e_out

        # Model dispatch (air gap, compile time): under "transport" the world ends at
        # the air box, and the vacuum flight goes to the box (mirror of the reference).
        if wp.static(transport_air):
            if not point_inside(
                x, y, z,
                model.air_x_lo, model.air_y_lo, model.air_z_lo,
                model.air_x_hi, model.air_y_hi, model.air_z_hi,
            ):  # fmt: skip
                t = slab_entry_distance(
                    x, y, z, ux, uy, uz,
                    model.air_x_lo, model.air_y_lo, model.air_z_lo,
                    model.air_x_hi, model.air_y_hi, model.air_z_hi,
                )  # fmt: skip
                if t >= _INFINITY_CM:
                    _escape(escaped, w * (e + latent))
                    return
                t += _ENTRY_NUDGE_CM
                x += t * ux
                y += t * uy
                z += t * uz
                if not point_inside(
                    x, y, z,
                    model.air_x_lo, model.air_y_lo, model.air_z_lo,
                    model.air_x_hi, model.air_y_hi, model.air_z_hi,
                ):  # fmt: skip
                    _escape(escaped, w * (e + latent))
                    return
        else:
            if not point_inside(x, y, z, gi.x_lo, gi.y_lo, gi.z_lo, gi.x_hi, gi.y_hi, gi.z_hi):
                t = slab_entry_distance(
                    x, y, z, ux, uy, uz, gi.x_lo, gi.y_lo, gi.z_lo, gi.x_hi, gi.y_hi, gi.z_hi
                )
                if t >= _INFINITY_CM:
                    _escape(escaped, w * (e + latent))
                    return
                t += _ENTRY_NUDGE_CM
                x += t * ux
                y += t * uy
                z += t * uz
                if not point_inside(x, y, z, gi.x_lo, gi.y_lo, gi.z_lo, gi.x_hi, gi.y_hi, gi.z_hi):
                    _escape(escaped, w * (e + latent))
                    return

        while True:
            if wp.static(transport_air):
                # In the air region (outside the grid, inside the box): one more
                # region of the loop, homogeneous. A particle ending there leaves its
                # energy in the air (escaped); a positron annihilates at rest there
                # and its photons are transported (mirror of the reference loop).
                in_air = not point_inside(
                    x, y, z, gi.x_lo, gi.y_lo, gi.z_lo, gi.x_hi, gi.y_hi, gi.z_hi
                )
                if e <= ecut and in_air:
                    _escape(escaped, w * e)
                    if is_positron:
                        _annihilate_in_world(
                            x,
                            y,
                            z,
                            si,
                            state,
                            q_photon,
                            edep,
                            deposited,
                            unscored,
                            pcut,
                            beamlet,
                            base,
                            w,
                            1.0,
                            dose_to_water,
                            escaped,
                            gi,
                        )
                    return
            if e <= ecut:
                # Terminal: local deposit; the material lookup is needed for the
                # dose-to-water factor (a source may inject a sub-cutoff electron,
                # so the loop body's lookup may not have run yet).
                t_ix = point_axis_index(x, gi.x_lo, gi.sx, gi.nx)
                t_iy = point_axis_index(y, gi.y_lo, gi.sy, gi.ny)
                t_iz = point_axis_index(z, gi.z_lo, gi.sz, gi.nz)
                t_mat = int(material[t_ix, t_iy, t_iz])  # uint8 voxel map -> table row index
                f = _spr_factor(tab, dose_to_water, e, t_mat, ecut)
                _deposit(edep, deposited, unscored, si, base, x, y, z, w * e, f, dose_to_water)
                if is_positron:
                    _annihilate_at_rest(
                        x,
                        y,
                        z,
                        si,
                        state,
                        q_photon,
                        edep,
                        deposited,
                        unscored,
                        pcut,
                        beamlet,
                        base,
                        w,
                        _spr_factor(tab, dose_to_water, ELECTRON_MASS_MEV, t_mat, ecut),
                        dose_to_water,
                    )
                return

            if wp.static(transport_air):
                # The air is one homogeneous medium: no voxel, no face inside it.
                ix = int(0)  # noqa: UP018, RUF046 - a dynamic Warp variable
                iy = int(0)  # noqa: UP018, RUF046 - a dynamic Warp variable
                iz = int(0)  # noqa: UP018, RUF046 - a dynamic Warp variable
                rho = model.air_density
                mat = model.air_material
                if not in_air:
                    ix = point_axis_index(x, gi.x_lo, gi.sx, gi.nx)
                    iy = point_axis_index(y, gi.y_lo, gi.sy, gi.ny)
                    iz = point_axis_index(z, gi.z_lo, gi.sz, gi.nz)
                    rho = density[ix, iy, iz]
                    mat = int(material[ix, iy, iz])  # uint8 voxel map -> table row index
            else:
                ix = point_axis_index(x, gi.x_lo, gi.sx, gi.nx)
                iy = point_axis_index(y, gi.y_lo, gi.sy, gi.ny)
                iz = point_axis_index(z, gi.z_lo, gi.sz, gi.nz)
                rho = density[ix, iy, iz]
                mat = int(material[ix, iy, iz])  # uint8 voxel map -> table row index

            # --- magnetic field at the substep start (mirror of the reference loop) --
            # b_mode == FIELD_NONE is the field-free world: nothing below executes, so
            # the kernel's arithmetic and random stream are those of the pre-field code.
            # A kernel compiled without the field (wp.static) holds none of it.
            has_field = False
            b_mag = 0.0
            b_ux = 0.0
            b_uy = 0.0
            b_uz = 0.0
            if wp.static(with_field):  # noqa: SIM102 - resolved at compile time
                if gi.b_mode != FIELD_NONE:
                    bx, by, bz = field_at(
                        gi.b_values,
                        gi.b_mode,
                        gi.b0x,
                        gi.b0y,
                        gi.b0z,
                        gi.b_ox,
                        gi.b_oy,
                        gi.b_oz,
                        gi.b_sx,
                        gi.b_sy,
                        gi.b_sz,
                        gi.b_nx,
                        gi.b_ny,
                        gi.b_nz,
                        x,
                        y,
                        z,
                    )
                    b2 = bx * bx + by * by + bz * bz
                    if b2 > 0.0:
                        b_mag = math.sqrt(b2)
                        b_ux = bx / b_mag
                        b_uy = by / b_mag
                        b_uz = bz / b_mag
                        has_field = True

            if wp.static(transport_air):  # noqa: SIM102 - resolved at compile time
                if in_air:
                    has_field = False  # the air outside the grid is field-free

            # Long exact-helix step in exterior air (mirror of the reference loop): zero is
            # the current stepping, and a field-free substep never reads the map.
            exterior = 0.0
            if has_field and gi.air_on != 0:
                exterior = gi.air_safety[ix, iy, iz]

            # --- substep length ----------------------------------------------------
            range_cm = (
                lookup_2d(tab.csda_range, mat, tab.e_log_e_min, tab.e_inv_dlog, tab.n_points, e)
                / rho
            )
            s_max = step_energy_fraction * range_cm
            if msc_model_gs == 0:
                # Angular cap: bound each hinge's mean-square deflection (see
                # STEP_HINGE_THETA2_MAX); mirrors the reference loop's s_theta. A
                # *Gaussian-validity* limit: under Goudsmit-Saunderson the exact
                # deflection is sampled at arbitrary step length, so the
                # energy-limited step stands (same conditional as the reference
                # loop; the Gaussian branch's arithmetic is unchanged).
                s_theta = STEP_HINGE_THETA2_MAX / (
                    lookup_2d(
                        tab.scattering_power, mat, tab.e_log_e_min, tab.e_inv_dlog, tab.n_points, e
                    )
                    * rho
                )
                s_max = min(s_max, s_theta)
            if wp.static(transport_air):  # noqa: SIM102 - resolved at compile time
                if in_air:
                    # The hinges across a gap must sum to a Gaussian spread
                    # (the AirGap's max_substep; mirror of the reference loop).
                    s_max = min(s_max, model.air_max_substep)
            if has_field:
                # Curvature cap (LORENTZ_STEP_ANGLE_MAX), as in the reference loop; the
                # safety replaces it on a long step, whose chords are exact at any angle.
                if exterior > 0.0:
                    s_max = min(s_max, exterior)
                else:
                    s_max = min(s_max, LORENTZ_STEP_ANGLE_MAX * gyroradius_cm(e, b_mag))
            # Cap at the next voxel face (plus the nudge across it) so the substep's
            # density and material stay those of the voxel it starts in (to within the
            # chord's bend under a field; see the reference loop).
            # A long step has no face cap (mirror of the reference loop).
            s_boundary = _INFINITY_CM
            if wp.static(transport_air):
                # In the air the region's surface is the face (mirror of the reference).
                if in_air:
                    s_boundary = (
                        air_region_distance(
                            x,
                            y,
                            z,
                            ux,
                            uy,
                            uz,
                            gi.x_lo,
                            gi.y_lo,
                            gi.z_lo,
                            gi.x_hi,
                            gi.y_hi,
                            gi.z_hi,
                            model.air_x_lo,
                            model.air_y_lo,
                            model.air_z_lo,
                            model.air_x_hi,
                            model.air_y_hi,
                            model.air_z_hi,
                        )
                        + BOUNDARY_NUDGE_CM
                    )
                elif exterior <= 0.0:
                    s_boundary = (
                        distance_to_voxel_boundary(
                            x,
                            y,
                            z,
                            ux,
                            uy,
                            uz,
                            gi.x_lo,
                            gi.y_lo,
                            gi.z_lo,
                            gi.sx,
                            gi.sy,
                            gi.sz,
                            gi.nx,
                            gi.ny,
                            gi.nz,
                        )
                        + BOUNDARY_NUDGE_CM
                    )
            else:
                if exterior <= 0.0:
                    s_boundary = (
                        distance_to_voxel_boundary(
                            x,
                            y,
                            z,
                            ux,
                            uy,
                            uz,
                            gi.x_lo,
                            gi.y_lo,
                            gi.z_lo,
                            gi.sx,
                            gi.sy,
                            gi.sz,
                            gi.nx,
                            gi.ny,
                            gi.nz,
                        )
                        + BOUNDARY_NUDGE_CM
                    )
            s_geometry = min(s_max, s_boundary)
            sigma_moller = rho * lookup_2d(
                tab.moller, mat, tab.e_log_e_min, tab.e_inv_dlog, tab.n_points, e
            )
            # Positron model dispatch (compile time, wp.static), first site: the
            # collision cross-section and the annihilation channel beside it.
            # POSITRON_MOLLER_AT_REST: a positron keeps the electron's Moller
            # cross-section above, and this block is not part of the kernel.
            # POSITRON_BHABHA_IN_FLIGHT: a positron takes Bhabha (open from ECUT)
            # and two-photon annihilation in flight, both at the substep-start
            # energy (mirror of the reference loop).
            if wp.static(in_flight_model):
                sigma_annihilation = 0.0
                if is_positron:
                    sigma_moller = rho * lookup_2d(
                        model.bhabha, mat, tab.e_log_e_min, tab.e_inv_dlog, tab.n_points, e
                    )
                    sigma_annihilation = rho * lookup_2d(
                        model.annihilation, mat, tab.e_log_e_min, tab.e_inv_dlog, tab.n_points, e
                    )
            # Bremsstrahlung model dispatch (compile time, wp.static), first site.
            # BREMS_THIN_TARGET has no discrete cross-section: the flight is sampled
            # from Moller alone. BREMS_BETHE_HEITLER: photons above PCUT are a
            # discrete channel competing with Moller, and the flight is sampled from
            # the sum (mirror of the reference loop). On a long exterior-air step
            # both are the start voxel's, like every other rate of that step.
            sigma_discrete = sigma_moller
            if wp.static(bethe_heitler):
                sigma_brems = rho * lookup_2d(
                    model.brems_cross_section,
                    mat,
                    tab.e_log_e_min,
                    tab.e_inv_dlog,
                    tab.n_points,
                    e,
                )
                sigma_discrete = sigma_moller + sigma_brems
            if wp.static(in_flight_model):
                # The flight competes among all the positron's discrete channels
                # (zero for an electron).
                sigma_discrete = sigma_discrete + sigma_annihilation
            s = s_geometry
            event_pending = False
            if sigma_discrete > 0.0:
                if mfp_left < 0.0:
                    mfp_left = sample_mean_free_paths(state)
                s_interaction = mfp_left / sigma_discrete
                if s_interaction <= s_geometry:
                    s = s_interaction
                    event_pending = True

            # --- continuous loss over the substep (exact, DPM-style) ----------------
            # Mirror of the reference loop: E_end = r^-1(r(E) - rho*s) through the
            # flattened restricted-range table and its inverse; clamped so table
            # interpolation can never gain energy or undershoot the cutoff.
            # The nudge past a face is a geometric move: the loss covers the path inside
            # this voxel plus the carried nudge (mirror of the reference loop).
            face_limited = s == s_boundary
            s_in = s
            if face_limited:
                s_in = s - BOUNDARY_NUDGE_CM
            crossing = False
            path = s_in + carry
            available = lookup_2d(
                tab.restricted_range, mat, tab.e_log_e_min, tab.e_inv_dlog, tab.n_points, e
            )
            # Positron model dispatch, second site: the range map of the continuous
            # collision loss. POSITRON_BHABHA_IN_FLIGHT reads the positron's own;
            # the substep *length* above still came from the electron's CSDA range
            # (named approximation of the model, see the reference loop).
            if wp.static(in_flight_model):  # noqa: SIM102 - resolved at compile time
                if is_positron:
                    available = lookup_2d(
                        model.positron_restricted_range,
                        mat,
                        tab.e_log_e_min,
                        tab.e_inv_dlog,
                        tab.n_points,
                        e,
                    )
            if rho * path >= available:
                s_in = max(available / rho - carry, 0.0)
                path = s_in + carry
                de = e - ecut
                event_pending = False
            else:
                # Both ends of the loss through the *same* inverse table. The reference
                # loop inverts one range grid exactly; here range-of-energy and
                # energy-of-range are two tables on different grids, and their round
                # trip E(R(e)) - e is a fixed error per substep (~1e-6 MeV) that the
                # loss of a short step cannot absorb: a gyration-capped substep in air
                # loses tens of micro-eV, and whenever the error exceeded it the clamp
                # e_end <= e zeroed the whole step's loss. Measured 2026-10-18 on the
                # Fano cavity at air density, 1 MeV, 1.5 T: gap-to-wall 0.855 at a cap
                # of 0.05 rad and 0.984 at 0.2 with e - e_end; 1.000 and 1.004 this way.
                e_end = lookup_2d(
                    tab.energy_of_restricted_range,
                    mat,
                    tab.r_log_min,
                    tab.r_inv_dlog,
                    tab.n_points,
                    available - rho * path,
                )
                e_start = lookup_2d(
                    tab.energy_of_restricted_range,
                    mat,
                    tab.r_log_min,
                    tab.r_inv_dlog,
                    tab.n_points,
                    available,
                )
                if wp.static(in_flight_model):  # noqa: SIM102 - resolved at compile time
                    if is_positron:
                        # The same pattern through the positron's one inverse table,
                        # which has a range grid of its own: both ends of the loss,
                        # so their round-trip error cancels (AGENTS.md section 8).
                        e_end = lookup_2d(
                            model.positron_energy_of_restricted_range,
                            mat,
                            model.positron_r_log_min,
                            model.positron_r_inv_dlog,
                            tab.n_points,
                            available - rho * path,
                        )
                        e_start = lookup_2d(
                            model.positron_energy_of_restricted_range,
                            mat,
                            model.positron_r_log_min,
                            model.positron_r_inv_dlog,
                            tab.n_points,
                            available,
                        )
                de = min(max(e_start - e_end, 0.0), e - ecut)
            # Bremsstrahlung model dispatch, second site: the radiative loss that
            # stays continuous, and the thin-target emission uniform.
            emit_probability = 0.0
            emit_draw = 1.0
            if wp.static(bethe_heitler):
                # Only the radiative stopping power of photons below PCUT, read at
                # the same (E, material) as the discrete cross-section above and
                # charged over the same path as the collision loss (the in-voxel
                # path plus the carried nudge); the total would count every
                # transported photon twice.
                continuous = (
                    de
                    + lookup_2d(
                        model.stopping_radiative_restricted,
                        mat,
                        tab.e_log_e_min,
                        tab.e_inv_dlog,
                        tab.n_points,
                        e,
                    )
                    * rho
                    * path
                )
            else:
                # BREMS_THIN_TARGET: a Bernoulli emission per substep, one uniform;
                # the sub-PCUT remainder of the 1/k spectrum joins the continuous loss.
                # The uniform is compared once the walked path is known (mirror of
                # the reference loop).
                emit_probability, local_brems = bremsstrahlung_step_parameters(
                    e,
                    lookup_2d(
                        tab.stopping_radiative,
                        mat,
                        tab.e_log_e_min,
                        tab.e_inv_dlog,
                        tab.n_points,
                        e,
                    ),
                    rho,
                    path,
                    pcut,
                )
                continuous = de + local_brems
                emit_draw = uniform(state)
            substep_factor = _spr_factor(tab, dose_to_water, e, mat, ecut)

            # --- random hinge: move, deflect, move ----------------------------------
            # The carry's share of the loss rides with the first chord (mirror of the
            # reference loop).
            s1 = uniform(state) * s_in
            s2 = s_in - s1
            d1 = 0.0
            if path > 0.0:
                d1 = continuous * ((s1 + carry) / path)
            d2 = continuous - d1
            carried = carry
            carry = 0.0

            # Under a field each chord runs along its midpoint direction: half the
            # gyration angle before, half after (mirror of the reference loop).
            # The first chord: under a field its cut, then its deposit, walked on through
            # matching voxels under the matching-voxel rule, else as before (the rule is
            # compiled only into a kernel asked for it; make_electron_kernel).
            if wp.static(with_matching):
                half = 0.0
                cut = False
                # Distance to the first face a chord crosses, when asked: a chord walked
                # past it into matching voxels files its deposit voxel by voxel.
                s1_first = float(_INFINITY_CM)  # a dynamic Warp variable
                if has_field:
                    half = 0.5 * lorentz_rotation_angle(
                        s1, gyroradius_cm(e - 0.5 * d1, b_mag), is_positron
                    )
                    ux, uy, uz = rotate_about_axis(ux, uy, uz, b_ux, b_uy, b_uz, half)
                    if exterior <= 0.0:
                        # Bent chord may reach a face sooner than the pre-rotation cap allowed:
                        # stop there and end the substep, unless the face leads into a
                        # matching voxel (mirror of the reference loop).
                        s1_cut, cut_axis, s1_first = chord_face_cut(
                            x, y, z, ux, uy, uz, s1, False, BOUNDARY_NUDGE_CM,
                            gi.x_lo, gi.y_lo, gi.z_lo, gi.sx, gi.sy, gi.sz, gi.nx, gi.ny, gi.nz,
                            density, material, rho, mat, matching_tolerance,
                        )  # fmt: skip
                        if s1_cut >= 0.0:
                            d1_scale = 0.0
                            if s1 > 0.0:
                                d1_scale = s1_cut / s1
                            d1 = d1 * d1_scale
                            s1 = s1_cut
                            cut = True
                            axis = cut_axis
                            # Whole turn = the cut chord's (mirror of the reference loop).
                            half = (
                                lorentz_rotation_angle(
                                    s1, gyroradius_cm(e - 0.5 * d1, b_mag), is_positron
                                )
                                - half
                            )
                # A long step's chord is the true helix displacement (mirror of the reference
                # loop); its midpoint is inside the safety ball, so the deposit stays exterior.
                cx = ux
                cy = uy
                cz = uz
                if exterior > 0.0:
                    cx, cy, cz = helix_chord(ux, uy, uz, b_ux, b_uy, b_uz, half)
                # Walked across faces into matching voxels, the loss is split at each face
                # (mirror of the reference loop).
                _deposit_chord(
                    edep, escaped, deposited, unscored, gi, si, base, x, y, z, cx, cy, cz,
                    s1, w * d1, w, substep_factor, dose_to_water, deposit_resolution, s1_first,
                )  # fmt: skip
            else:
                half = 0.0
                cut = False
                if has_field:
                    half = 0.5 * lorentz_rotation_angle(
                        s1, gyroradius_cm(e - 0.5 * d1, b_mag), is_positron
                    )
                    ux, uy, uz = rotate_about_axis(ux, uy, uz, b_ux, b_uy, b_uz, half)
                    if exterior <= 0.0:
                        # Bent chord may reach a face sooner than the pre-rotation cap allowed:
                        # stop there and end the substep (mirror of the reference loop).
                        s1_face = distance_to_voxel_boundary(
                            x,
                            y,
                            z,
                            ux,
                            uy,
                            uz,
                            gi.x_lo,
                            gi.y_lo,
                            gi.z_lo,
                            gi.sx,
                            gi.sy,
                            gi.sz,
                            gi.nx,
                            gi.ny,
                            gi.nz,
                        )
                        if s1 >= s1_face:
                            d1_scale = 0.0
                            if s1 > 0.0:
                                d1_scale = s1_face / s1
                            d1 = d1 * d1_scale
                            s1 = s1_face
                            cut = True
                            axis = voxel_face_axis(
                                x,
                                y,
                                z,
                                ux,
                                uy,
                                uz,
                                gi.x_lo,
                                gi.y_lo,
                                gi.z_lo,
                                gi.sx,
                                gi.sy,
                                gi.sz,
                                gi.nx,
                                gi.ny,
                                gi.nz,
                            )
                            # Whole turn = the cut chord's (mirror of the reference loop).
                            half = (
                                lorentz_rotation_angle(
                                    s1, gyroradius_cm(e - 0.5 * d1, b_mag), is_positron
                                )
                                - half
                            )
                # A long step's chord is the true helix displacement (mirror of the reference
                # loop); its midpoint is inside the safety ball, so the deposit stays exterior.
                cx = ux
                cy = uy
                cz = uz
                if exterior > 0.0:
                    cx, cy, cz = helix_chord(ux, uy, uz, b_ux, b_uy, b_uz, half)
                _deposit_spread(
                    edep,
                    escaped,
                    deposited,
                    unscored,
                    gi,
                    si,
                    base,
                    x,
                    y,
                    z,
                    cx,
                    cy,
                    cz,
                    s1,
                    w * d1,
                    w,
                    substep_factor,
                    dose_to_water,
                    deposit_resolution,
                )
            e -= d1
            x += cx * s1
            y += cy * s1
            z += cz * s1
            if has_field:
                ux, uy, uz = rotate_about_axis(ux, uy, uz, b_ux, b_uy, b_uz, half)
            if cut:
                # The flight spent on the cut chord (mirror of the reference loop).
                if mfp_left >= 0.0:
                    mfp_left = max(mfp_left - sigma_discrete * s1, 0.0)
                # BREMS_THIN_TARGET: emission over the cut chord and the carry, the
                # photon born where the walk ended (mirror of the reference loop).
                if wp.static(not bethe_heitler):  # noqa: SIM102 - resolved at compile time
                    if e > pcut:  # noqa: SIM102 - mirrors the reference condition
                        if emit_draw < walked_emission_probability(
                            emit_probability, s1 + carried, path
                        ):
                            e -= _thin_target_photon(
                                q_photon,
                                beamlet,
                                edep,
                                escaped,
                                deposited,
                                unscored,
                                gi,
                                si,
                                base,
                                tab,
                                dose_to_water,
                                ecut,
                                mat,
                                e,
                                0.0,
                                pcut,
                                w,
                                x,
                                y,
                                z,
                                ux,
                                uy,
                                uz,
                                state,
                            )
                # On the face: carry across along the face normal (a direction-aligned
                # micron is below a float32 ulp at grazing incidence and the lane sits
                # on the face for ever), or stop just inside if terminal; the micron is
                # charged by the next substep, in that voxel.
                nudge = BOUNDARY_NUDGE_CM
                if e <= ecut:
                    nudge = -BOUNDARY_NUDGE_CM
                dx, dy, dz = nudge_across_face(axis, ux, uy, uz, nudge)
                x += dx
                y += dy
                z += dz
                carry = BOUNDARY_NUDGE_CM
                if wp.static(transport_air):
                    if not point_inside(
                        x, y, z,
                        model.air_x_lo, model.air_y_lo, model.air_z_lo,
                        model.air_x_hi, model.air_y_hi, model.air_z_hi,
                    ):  # fmt: skip
                        _escape(escaped, w * (e + latent))
                        return
                else:
                    if not point_inside(
                        x, y, z, gi.x_lo, gi.y_lo, gi.z_lo, gi.x_hi, gi.y_hi, gi.z_hi
                    ):
                        _escape(escaped, w * (e + latent))
                        return
                continue
            if wp.static(transport_air):
                if not point_inside(
                    x, y, z,
                    model.air_x_lo, model.air_y_lo, model.air_z_lo,
                    model.air_x_hi, model.air_y_hi, model.air_z_hi,
                ):  # fmt: skip
                    _escape(escaped, w * (e + latent))
                    return
            else:
                if not point_inside(x, y, z, gi.x_lo, gi.y_lo, gi.z_lo, gi.x_hi, gi.y_hi, gi.z_hi):
                    _escape(escaped, w * (e + latent))
                    return

            mean_square = (
                lookup_2d(
                    tab.scattering_power, mat, tab.e_log_e_min, tab.e_inv_dlog, tab.n_points, e
                )
                * rho
                * path
            )
            # Both laws take the same <theta^2> and one uniform (stream parity is
            # test-pinned through the device RNG), mirroring the reference loop's
            # msc_model branch. GS keys its table grid on (log eta, log <theta^2>)
            # at the same post-deposit energy the scattering power was read at.
            if msc_model_gs == 1:
                fx = (
                    lookup_2d(tab.log_eta, mat, tab.e_log_e_min, tab.e_inv_dlog, tab.n_points, e)
                    * _GS_BINS_PER_LOG
                )
                fy = math.log(max(mean_square, _GS_THETA2_MIN)) * _GS_BINS_PER_LOG
                cos_hinge = sample_gs_cos_theta_grid(
                    tab.gs_values,
                    tab.gs_ix0,
                    tab.gs_iy0,
                    tab.gs_n_eta,
                    tab.gs_n_theta2,
                    tab.gs_n_u,
                    fx,
                    fy,
                    mean_square,
                    state,
                )
            else:
                cos_hinge = sample_hinge_cos_theta(mean_square, state)
            phi = 2.0 * math.pi * uniform(state)
            ux, uy, uz = rotate_direction(ux, uy, uz, cos_hinge, phi)

            if wp.static(with_matching):
                # The second chord's cut. Without a field the emission's probe below walks
                # the second chord itself (same start, direction, length and face limit;
                # an emission changes none of them), so the kernel compiled without one
                # walks it once, here, for both. chord_face_cut and air_region_distance are
                # pure: only the order differs from the field kernel and the reference loop,
                # which cut after the emission (under a field the photon's energy bends the
                # chord) and compute the probe's cut on their own, to the same value.
                s2_cut = float(-1.0)  # noqa: UP018 - a dynamic Warp variable
                cut_axis = int(0)  # noqa: UP018, RUF046 - a dynamic Warp variable
                s2_first = float(_INFINITY_CM)  # a dynamic Warp variable
                if wp.static(not with_field):
                    if wp.static(transport_air):
                        if in_air:
                            s2_face = air_region_distance(
                                x, y, z, ux, uy, uz,
                                gi.x_lo, gi.y_lo, gi.z_lo, gi.x_hi, gi.y_hi, gi.z_hi,
                                model.air_x_lo, model.air_y_lo, model.air_z_lo,
                                model.air_x_hi, model.air_y_hi, model.air_z_hi,
                            )  # fmt: skip
                            cut_axis = air_region_face_axis(
                                x, y, z, ux, uy, uz,
                                gi.x_lo, gi.y_lo, gi.z_lo, gi.x_hi, gi.y_hi, gi.z_hi,
                                model.air_x_lo, model.air_y_lo, model.air_z_lo,
                                model.air_x_hi, model.air_y_hi, model.air_z_hi,
                            )  # fmt: skip
                            if s2 >= s2_face or (
                                face_limited and s2_face - s2 <= BOUNDARY_NUDGE_CM
                            ):
                                s2_cut = s2_face
                        else:
                            s2_cut, cut_axis, s2_first = chord_face_cut(
                                x, y, z, ux, uy, uz, s2, face_limited, BOUNDARY_NUDGE_CM,
                                gi.x_lo, gi.y_lo, gi.z_lo, gi.sx, gi.sy, gi.sz, gi.nx, gi.ny, gi.nz,
                                density, material, rho, mat, matching_tolerance,
                            )  # fmt: skip
                    else:
                        s2_cut, cut_axis, s2_first = chord_face_cut(
                            x, y, z, ux, uy, uz, s2, face_limited, BOUNDARY_NUDGE_CM,
                            gi.x_lo, gi.y_lo, gi.z_lo, gi.sx, gi.sy, gi.sz, gi.nx, gi.ny, gi.nz,
                            density, material, rho, mat, matching_tolerance,
                        )  # fmt: skip

            # Bremsstrahlung model dispatch, third site. BREMS_THIN_TARGET: the emission
            # is decided over the path the substep walks; a uniform above the most it
            # can walk (its plan plus a nudge) cannot emit, and otherwise the second
            # chord is probed as it will be walked without a photon (mirror of the
            # reference loop). An emitted photon: 1/k energy, at the hinge along the
            # post-hinge direction, capped so the second chord's planned loss stays
            # owed. BREMS_BETHE_HEITLER has nothing here: its photon is the discrete
            # event at the end of the substep, and this block is not part of its kernel.
            if wp.static(not bethe_heitler):  # noqa: SIM102 - resolved at compile time
                if e > pcut:  # noqa: SIM102 - mirrors the reference condition
                    if emit_draw < walked_emission_probability(
                        emit_probability, path + BOUNDARY_NUDGE_CM, path
                    ):
                        walked = path
                        if exterior <= 0.0:
                            # The probe as the rule cuts the chord, or as the first
                            # face does (above).
                            if wp.static(with_matching):
                                if wp.static(with_field):
                                    probe_ux = ux
                                    probe_uy = uy
                                    probe_uz = uz
                                    if has_field:
                                        probe_half = 0.5 * lorentz_rotation_angle(
                                            s2, gyroradius_cm(e - 0.5 * d2, b_mag), is_positron
                                        )
                                        probe_ux, probe_uy, probe_uz = rotate_about_axis(
                                            ux, uy, uz, b_ux, b_uy, b_uz, probe_half
                                        )
                                    # The probe cuts where the second chord will be cut: at the
                                    # air region's surface in air, else at the first face into a
                                    # voxel that does not match (mirror of the reference loop).
                                    probe_cut = float(-1.0)  # noqa: UP018 - a dynamic Warp variable
                                    if wp.static(transport_air):
                                        if in_air:
                                            probe_face = air_region_distance(
                                                x, y, z, probe_ux, probe_uy, probe_uz,
                                                gi.x_lo, gi.y_lo, gi.z_lo,
                                                gi.x_hi, gi.y_hi, gi.z_hi,
                                                model.air_x_lo, model.air_y_lo, model.air_z_lo,
                                                model.air_x_hi, model.air_y_hi, model.air_z_hi,
                                            )  # fmt: skip
                                            if s2 >= probe_face or (
                                                face_limited
                                                and probe_face - s2 <= BOUNDARY_NUDGE_CM
                                            ):
                                                probe_cut = probe_face
                                        else:
                                            probe_cut, _probe_axis, _probe_first = chord_face_cut(
                                                x, y, z, probe_ux, probe_uy, probe_uz,
                                                s2, face_limited,
                                                BOUNDARY_NUDGE_CM, gi.x_lo, gi.y_lo, gi.z_lo,
                                                gi.sx, gi.sy, gi.sz, gi.nx, gi.ny, gi.nz,
                                                density, material, rho, mat, matching_tolerance,
                                            )  # fmt: skip
                                    else:
                                        probe_cut, _probe_axis, _probe_first = chord_face_cut(
                                            x, y, z, probe_ux, probe_uy, probe_uz, s2, face_limited,
                                            BOUNDARY_NUDGE_CM, gi.x_lo, gi.y_lo, gi.z_lo,
                                            gi.sx, gi.sy, gi.sz, gi.nx, gi.ny, gi.nz,
                                            density, material, rho, mat, matching_tolerance,
                                        )  # fmt: skip
                                else:
                                    probe_cut = s2_cut
                                if probe_cut >= 0.0:
                                    walked = s1 + carried + probe_cut
                            else:
                                probe_ux = ux
                                probe_uy = uy
                                probe_uz = uz
                                if has_field:
                                    probe_half = 0.5 * lorentz_rotation_angle(
                                        s2, gyroradius_cm(e - 0.5 * d2, b_mag), is_positron
                                    )
                                    probe_ux, probe_uy, probe_uz = rotate_about_axis(
                                        ux, uy, uz, b_ux, b_uy, b_uz, probe_half
                                    )
                                probe_face = 0.0
                                if wp.static(transport_air):
                                    if in_air:
                                        probe_face = air_region_distance(
                                            x, y, z, probe_ux, probe_uy, probe_uz,
                                            gi.x_lo, gi.y_lo, gi.z_lo, gi.x_hi, gi.y_hi, gi.z_hi,
                                            model.air_x_lo, model.air_y_lo, model.air_z_lo,
                                            model.air_x_hi, model.air_y_hi, model.air_z_hi,
                                        )  # fmt: skip
                                    else:
                                        probe_face = distance_to_voxel_boundary(
                                            x, y, z, probe_ux, probe_uy, probe_uz,
                                            gi.x_lo, gi.y_lo, gi.z_lo, gi.sx, gi.sy, gi.sz,
                                            gi.nx, gi.ny, gi.nz,
                                        )  # fmt: skip
                                else:
                                    probe_face = distance_to_voxel_boundary(
                                        x, y, z, probe_ux, probe_uy, probe_uz,
                                        gi.x_lo, gi.y_lo, gi.z_lo, gi.sx, gi.sy, gi.sz,
                                        gi.nx, gi.ny, gi.nz,
                                    )  # fmt: skip
                                if s2 >= probe_face or (
                                    face_limited and probe_face - s2 <= BOUNDARY_NUDGE_CM
                                ):
                                    walked = s1 + carried + probe_face
                        if emit_draw < walked_emission_probability(emit_probability, walked, path):
                            e -= _thin_target_photon(
                                q_photon,
                                beamlet,
                                edep,
                                escaped,
                                deposited,
                                unscored,
                                gi,
                                si,
                                base,
                                tab,
                                dose_to_water,
                                ecut,
                                mat,
                                e,
                                d2,
                                pcut,
                                w,
                                x,
                                y,
                                z,
                                ux,
                                uy,
                                uz,
                                state,
                            )

            # The second chord: walked on through matching voxels and split at its faces
            # under the matching-voxel rule; cut at the first face otherwise, the rule before
            # it, in a kernel compiled without the rule (make_electron_kernel).
            if wp.static(with_matching):
                half = 0.0
                if has_field:
                    half = 0.5 * lorentz_rotation_angle(
                        s2, gyroradius_cm(e - 0.5 * d2, b_mag), is_positron
                    )
                    ux, uy, uz = rotate_about_axis(ux, uy, uz, b_ux, b_uy, b_uz, half)
                # The deflected second chord stops at the voxel face it would cross, so this
                # voxel's energy loss never lands in the neighbour (mirror of the reference
                # loop; the second-leg interface rule of the random hinge).
                # A long step has no interface to stop at (mirror of the reference loop).
                # A face into a matching voxel is no interface: the chord walks on and is cut
                # at the first face whose next voxel does not match or leaves the grid
                # (chord_face_cut). The air region keeps its surface as the face.
                cx = ux
                cy = uy
                cz = uz
                if exterior > 0.0:
                    cx, cy, cz = helix_chord(ux, uy, uz, b_ux, b_uy, b_uz, half)
                else:
                    # Under a field the chord is cut here, rotated by the energy left after
                    # the emission; without one it was cut before the emission (above).
                    if wp.static(with_field):
                        if wp.static(transport_air):
                            if in_air:
                                s2_face = air_region_distance(
                                    x, y, z, ux, uy, uz,
                                    gi.x_lo, gi.y_lo, gi.z_lo, gi.x_hi, gi.y_hi, gi.z_hi,
                                    model.air_x_lo, model.air_y_lo, model.air_z_lo,
                                    model.air_x_hi, model.air_y_hi, model.air_z_hi,
                                )  # fmt: skip
                                cut_axis = air_region_face_axis(
                                    x, y, z, ux, uy, uz,
                                    gi.x_lo, gi.y_lo, gi.z_lo, gi.x_hi, gi.y_hi, gi.z_hi,
                                    model.air_x_lo, model.air_y_lo, model.air_z_lo,
                                    model.air_x_hi, model.air_y_hi, model.air_z_hi,
                                )  # fmt: skip
                                if s2 >= s2_face or (
                                    face_limited and s2_face - s2 <= BOUNDARY_NUDGE_CM
                                ):
                                    s2_cut = s2_face
                            else:
                                s2_cut, cut_axis, s2_first = chord_face_cut(
                                    x, y, z, ux, uy, uz, s2, face_limited, BOUNDARY_NUDGE_CM,
                                    gi.x_lo, gi.y_lo, gi.z_lo, gi.sx, gi.sy, gi.sz,
                                    gi.nx, gi.ny, gi.nz,
                                    density, material, rho, mat, matching_tolerance,
                                )  # fmt: skip
                        else:
                            s2_cut, cut_axis, s2_first = chord_face_cut(
                                x, y, z, ux, uy, uz, s2, face_limited, BOUNDARY_NUDGE_CM,
                                gi.x_lo, gi.y_lo, gi.z_lo, gi.sx, gi.sy, gi.sz, gi.nx, gi.ny, gi.nz,
                                density, material, rho, mat, matching_tolerance,
                            )  # fmt: skip
                    if s2_cut >= 0.0:
                        # A face-limited substep ends on its face unless the hinge turned the
                        # particle away by more than a nudge; the exact test alone leaves a
                        # particle a rounding residue short of the face stuck for ever (mirror
                        # of the reference loop).
                        d2_scale = 0.0
                        if s2 > 0.0:
                            d2_scale = s2_cut / s2
                        d2 = d2 * d2_scale
                        s2 = s2_cut
                        event_pending = False
                        crossing = True
                        axis = cut_axis
                        if has_field:
                            half = (
                                lorentz_rotation_angle(
                                    s2, gyroradius_cm(e - 0.5 * d2, b_mag), is_positron
                                )
                                - half
                            )
                # Walked across faces into matching voxels, the loss is split at each face; an
                # event still pending fires at the chord's end, in the matching voxel it
                # reached (mirror of the reference loop).
                _deposit_chord(
                    edep, escaped, deposited, unscored, gi, si, base, x, y, z, cx, cy, cz,
                    s2, w * d2, w, substep_factor, dose_to_water, deposit_resolution, s2_first,
                )  # fmt: skip
            else:
                half = 0.0
                if has_field:
                    half = 0.5 * lorentz_rotation_angle(
                        s2, gyroradius_cm(e - 0.5 * d2, b_mag), is_positron
                    )
                    ux, uy, uz = rotate_about_axis(ux, uy, uz, b_ux, b_uy, b_uz, half)
                # The deflected second chord stops at the voxel face it would cross, so this
                # voxel's energy loss never lands in the neighbour (mirror of the reference
                # loop; the second-leg interface rule of the random hinge).
                # A long step has no interface to stop at (mirror of the reference loop).
                cx = ux
                cy = uy
                cz = uz
                if exterior > 0.0:
                    cx, cy, cz = helix_chord(ux, uy, uz, b_ux, b_uy, b_uz, half)
                else:
                    if wp.static(transport_air):
                        if in_air:
                            s2_face = air_region_distance(
                                x, y, z, ux, uy, uz,
                                gi.x_lo, gi.y_lo, gi.z_lo, gi.x_hi, gi.y_hi, gi.z_hi,
                                model.air_x_lo, model.air_y_lo, model.air_z_lo,
                                model.air_x_hi, model.air_y_hi, model.air_z_hi,
                            )  # fmt: skip
                        else:
                            s2_face = distance_to_voxel_boundary(
                                x,
                                y,
                                z,
                                ux,
                                uy,
                                uz,
                                gi.x_lo,
                                gi.y_lo,
                                gi.z_lo,
                                gi.sx,
                                gi.sy,
                                gi.sz,
                                gi.nx,
                                gi.ny,
                                gi.nz,
                            )
                    else:
                        s2_face = distance_to_voxel_boundary(
                            x,
                            y,
                            z,
                            ux,
                            uy,
                            uz,
                            gi.x_lo,
                            gi.y_lo,
                            gi.z_lo,
                            gi.sx,
                            gi.sy,
                            gi.sz,
                            gi.nx,
                            gi.ny,
                            gi.nz,
                        )
                    if s2 >= s2_face or (face_limited and s2_face - s2 <= BOUNDARY_NUDGE_CM):
                        # A face-limited substep ends on its face unless the hinge turned the
                        # particle away by more than a nudge; the exact test alone leaves a
                        # particle a rounding residue short of the face stuck for ever (mirror
                        # of the reference loop).
                        d2_scale = 0.0
                        if s2 > 0.0:
                            d2_scale = s2_face / s2
                        d2 = d2 * d2_scale
                        s2 = s2_face
                        event_pending = False
                        crossing = True
                        if wp.static(transport_air):
                            if in_air:
                                axis = air_region_face_axis(
                                    x, y, z, ux, uy, uz,
                                    gi.x_lo, gi.y_lo, gi.z_lo, gi.x_hi, gi.y_hi, gi.z_hi,
                                    model.air_x_lo, model.air_y_lo, model.air_z_lo,
                                    model.air_x_hi, model.air_y_hi, model.air_z_hi,
                                )  # fmt: skip
                            else:
                                axis = voxel_face_axis(
                                    x,
                                    y,
                                    z,
                                    ux,
                                    uy,
                                    uz,
                                    gi.x_lo,
                                    gi.y_lo,
                                    gi.z_lo,
                                    gi.sx,
                                    gi.sy,
                                    gi.sz,
                                    gi.nx,
                                    gi.ny,
                                    gi.nz,
                                )
                        else:
                            axis = voxel_face_axis(
                                x,
                                y,
                                z,
                                ux,
                                uy,
                                uz,
                                gi.x_lo,
                                gi.y_lo,
                                gi.z_lo,
                                gi.sx,
                                gi.sy,
                                gi.sz,
                                gi.nx,
                                gi.ny,
                                gi.nz,
                            )
                        if has_field:
                            half = (
                                lorentz_rotation_angle(
                                    s2, gyroradius_cm(e - 0.5 * d2, b_mag), is_positron
                                )
                                - half
                            )
                _deposit_spread(
                    edep,
                    escaped,
                    deposited,
                    unscored,
                    gi,
                    si,
                    base,
                    x,
                    y,
                    z,
                    cx,
                    cy,
                    cz,
                    s2,
                    w * d2,
                    w,
                    substep_factor,
                    dose_to_water,
                    deposit_resolution,
                )
            e -= d2
            x += cx * s2
            y += cy * s2
            z += cz * s2
            # The flight spent on both chords as walked; a fired event draws afresh
            # (mirror of the reference loop).
            if mfp_left >= 0.0:
                mfp_left = max(mfp_left - sigma_discrete * (s1 + s2), 0.0)
            if event_pending:
                mfp_left = -1.0
            if has_field:
                ux, uy, uz = rotate_about_axis(ux, uy, uz, b_ux, b_uy, b_uz, half)
            if crossing:
                # On the face: carry across along the normal (see the cut above), or
                # stop just inside if terminal; the micron is charged next substep.
                nudge = BOUNDARY_NUDGE_CM
                if e <= ecut:
                    nudge = -BOUNDARY_NUDGE_CM
                dx, dy, dz = nudge_across_face(axis, ux, uy, uz, nudge)
                x += dx
                y += dy
                z += dz
                carry = BOUNDARY_NUDGE_CM
            if wp.static(transport_air):
                if not point_inside(
                    x, y, z,
                    model.air_x_lo, model.air_y_lo, model.air_z_lo,
                    model.air_x_hi, model.air_y_hi, model.air_z_hi,
                ):  # fmt: skip
                    _escape(escaped, w * (e + latent))
                    return
            else:
                if not point_inside(x, y, z, gi.x_lo, gi.y_lo, gi.z_lo, gi.x_hi, gi.y_hi, gi.z_hi):
                    _escape(escaped, w * (e + latent))
                    return

            # --- discrete event at the end of the substep -----------------------------
            # Positron model dispatch, third site. POSITRON_BHABHA_IN_FLIGHT: one
            # uniform decides among the positron's channels, each at the
            # substep-start value the flight was sampled from: annihilation with
            # probability sigma_annihilation / sigma_discrete, bremsstrahlung (where
            # it is a discrete channel) with sigma_brems / sigma_discrete, else
            # Bhabha. Mirror of the reference loop.
            if wp.static(in_flight_model):
                annihilation_event = False
                positron_brems_event = False
                if event_pending and is_positron:
                    pick = uniform(state) * sigma_discrete
                    if pick < sigma_annihilation:
                        annihilation_event = True
                    elif wp.static(bethe_heitler):
                        positron_brems_event = pick < sigma_annihilation + sigma_brems
                if annihilation_event:
                    # A positron already at or below ECUT is stopped instead: the
                    # terminal branch annihilates it at rest.
                    event_pending = False
                    if e > ecut:
                        # Two-photon annihilation in flight, at the end of the
                        # substep (on a long exterior-air step: at the chord end).
                        # The photons share the kinetic energy and both rest masses,
                        # with polar angles from energy-momentum conservation and
                        # back-to-back azimuths. The thread ends here and books no
                        # latent rest mass: it is in the photons.
                        k_first = sample_annihilation_photon_energy(e, state)
                        cos_first, cos_second = annihilation_direction_cosines(e, k_first)
                        phi = 2.0 * math.pi * uniform(state)
                        for j in range(2):
                            k_ann = k_first
                            cos_ann = cos_first
                            azimuth = phi
                            if j == 1:
                                k_ann = e + 2.0 * ELECTRON_MASS_MEV - k_first
                                cos_ann = cos_second
                                azimuth = phi + math.pi
                            ax, ay, az = rotate_direction(ux, uy, uz, cos_ann, azimuth)
                            if k_ann > pcut:
                                ann_w = w
                                if (
                                    k_ann < PHOTON_ROULETTE_MEV
                                    and wp.abs(w) < PHOTON_ROULETTE_WEIGHT_CAP
                                ):
                                    # The softer photon of a slow positron can fall
                                    # below the roulette threshold: same game, same
                                    # signed ledger entry as a bremsstrahlung photon.
                                    ann_w = roulette_weight(w, PHOTON_ROULETTE_SURVIVAL, state)
                                    _escape(escaped, (w - ann_w) * k_ann)
                                if ann_w != 0.0:
                                    _queue_push(
                                        q_photon,
                                        PHOTON,
                                        beamlet,
                                        k_ann,
                                        ann_w,
                                        x,
                                        y,
                                        z,
                                        ax,
                                        ay,
                                        az,
                                        spawn_stream(state),
                                    )
                            else:
                                # Not transportable (only for a PCUT above 255 keV).
                                _deposit_or_escape(
                                    edep,
                                    escaped,
                                    deposited,
                                    unscored,
                                    gi,
                                    si,
                                    base,
                                    x,
                                    y,
                                    z,
                                    w * k_ann,
                                    w,
                                    _spr_factor(tab, dose_to_water, k_ann, mat, ecut),
                                    dose_to_water,
                                )
                        return
            # Bremsstrahlung model dispatch, fourth site. BREMS_BETHE_HEITLER: a
            # pending event is a photon with probability sigma_brems / sigma_discrete
            # (one uniform), else a Moller collision; both are the substep-start
            # values the flight was sampled from. BREMS_THIN_TARGET draws nothing:
            # every pending event is Moller. (A positron under
            # POSITRON_BHABHA_IN_FLIGHT made this choice with its one uniform above.)
            if wp.static(bethe_heitler):
                brems_event = False
                if event_pending:
                    if wp.static(in_flight_model):
                        if is_positron:
                            brems_event = positron_brems_event
                        else:
                            brems_event = uniform(state) * sigma_discrete < sigma_brems
                    else:
                        brems_event = uniform(state) * sigma_discrete < sigma_brems
                if brems_event:
                    event_pending = False
                    if e > pcut:
                        # Mirror of the reference loop: photon energy from the screened
                        # shape at the current energy, 2BS emission angle about the
                        # electron's direction, uniform azimuth; the electron keeps its
                        # direction and pays k. The angle travels as 1 - cos(theta):
                        # float32 cannot hold the cosine of an angle of order 1/gamma.
                        k = sample_bethe_heitler_photon_energy(
                            e,
                            pcut,
                            model.brems_screening[mat, 0],
                            model.brems_screening[mat, 1],
                            model.brems_screening[mat, 2],
                            model.brems_screening[mat, 3],
                            model.brems_screening[mat, 4],
                            state,
                        )
                        one_minus_cos = sample_bremsstrahlung_2bs_one_minus_cos_theta(
                            e,
                            k,
                            model.brems_screening[mat, 0],
                            model.brems_screening[mat, 3],
                            state,
                        )
                        phi = 2.0 * math.pi * uniform(state)
                        px, py, pz = rotate_direction_one_minus_cos(ux, uy, uz, one_minus_cos, phi)
                        if k > pcut:
                            photon_w = w
                            if k < PHOTON_ROULETTE_MEV and wp.abs(w) < PHOTON_ROULETTE_WEIGHT_CAP:
                                photon_w = roulette_weight(w, PHOTON_ROULETTE_SURVIVAL, state)
                                _escape(escaped, (w - photon_w) * k)
                            if photon_w != 0.0:
                                _queue_push(
                                    q_photon,
                                    PHOTON,
                                    beamlet,
                                    k,
                                    photon_w,
                                    x,
                                    y,
                                    z,
                                    px,
                                    py,
                                    pz,
                                    spawn_stream(state),
                                )
                        else:
                            _deposit_or_escape(
                                edep,
                                escaped,
                                deposited,
                                unscored,
                                gi,
                                si,
                                base,
                                x,
                                y,
                                z,
                                w * k,
                                w,
                                _spr_factor(tab, dose_to_water, k, mat, ecut),
                                dose_to_water,
                            )
                        e -= k
            # Positron model dispatch, fourth site: the collision itself.
            # POSITRON_BHABHA_IN_FLIGHT: a positron's is Bhabha, whose delta ray is
            # an electron of ECUT up to the positron's whole kinetic energy, so the
            # gate is ECUT, not 2 ECUT; a positron left at or below ECUT is stopped
            # and the terminal branch annihilates it at rest. POSITRON_MOLLER_AT_REST
            # (and every electron): sampled as Moller, below.
            if wp.static(in_flight_model):  # noqa: SIM102 - resolved at compile time
                if event_pending and is_positron:
                    event_pending = False
                    if e > ecut:
                        delta_energy = sample_bhabha_delta_energy(e, ecut, state)
                        cos_delta, cos_primary = bhabha_direction_cosines(e, delta_energy)
                        phi = 2.0 * math.pi * uniform(state)
                        dx, dy, dz = rotate_direction(ux, uy, uz, cos_delta, phi)
                        _queue_push(
                            q_electron_out,
                            ELECTRON,
                            beamlet,
                            delta_energy,
                            w,
                            x,
                            y,
                            z,
                            dx,
                            dy,
                            dz,
                            spawn_stream(state),
                        )
                        ux, uy, uz = rotate_direction(ux, uy, uz, cos_primary, phi + math.pi)
                        e -= delta_energy
            if event_pending and e > 2.0 * ecut:
                delta_energy = sample_moller_delta_energy(e, ecut, state)
                cos_delta, cos_primary = moller_direction_cosines(e, delta_energy)
                phi = 2.0 * math.pi * uniform(state)
                dx, dy, dz = rotate_direction(ux, uy, uz, cos_delta, phi)
                _queue_push(
                    q_electron_out,
                    ELECTRON,
                    beamlet,
                    delta_energy,
                    w,
                    x,
                    y,
                    z,
                    dx,
                    dy,
                    dz,
                    spawn_stream(state),
                )
                ux, uy, uz = rotate_direction(ux, uy, uz, cos_primary, phi + math.pi)
                e -= delta_energy

    # The types of ``model`` and ``positron_count`` are all of the signature that
    # depends on the keys, so they are set here rather than written in the ``def``: the
    # annotations of this module are strings, which Warp evaluates in the module's
    # globals and which therefore cannot name a per-kernel type.
    electron_kernel.__annotations__["model"] = model_type
    if only_positrons:
        electron_kernel.__annotations__["positron_count"] = wp.array(dtype=wp.int32)
    kernel = decorate(electron_kernel)
    _ELECTRON_KERNELS[key] = kernel
    return kernel


electron_kernel = make_electron_kernel(BREMS_THIN_TARGET, POSITRON_MOLLER_AT_REST)
"""The electron kernel of the default physics models; see :func:`make_electron_kernel`."""


def splits_positrons(positron_model: int) -> bool:
    """Return whether positrons get an electron-kernel launch of their own.

    Under ``"bhabha-in-flight"`` a positron runs code no electron does, and that code
    held every electron back while both shared a kernel. Scheduling only: the two
    launches run the histories of the one kernel carrying both, to the bit but for
    the compiler's freedom to fuse operations differently in each kernel
    (``docs/decisions.md``, "Positrons in a kernel of their own").
    """
    return positron_model == POSITRON_BHABHA_IN_FLIGHT


def electron_kernel_for(
    tab: Tables,
    air_gap_model: int,
    field: bool = False,
    matching: bool = False,
    leptons: int = LEPTONS_BOTH,
) -> wp.Kernel:
    """Return the electron kernel compiled for the models ``tab`` was built under.

    The ``Tables`` struct carries the run's process model codes (stamped by the
    engine when it uploads the tables), so the kernel and the model data it reads
    are chosen from the same record. The air-gap model's code rides on the host
    instead, in the engine's record of the resident struct (see :class:`Tables`).
    ``field`` selects the kernel holding the field code, ``matching`` the one holding
    the matching-voxel rule, ``leptons`` the particles it transports
    (:func:`make_electron_kernel`). Called on the host, before a launch.
    """
    return make_electron_kernel(
        int(tab.brems_model),
        int(tab.positron_model),
        int(air_gap_model),
        field,
        matching,
        leptons,
    )


@wp.kernel
def generate_pencil_beam(
    seed: int,
    history_offset: int,
    kind: int,
    energy: float,
    px: float,
    py: float,
    pz: float,
    dx: float,
    dy: float,
    dz: float,
    q: Queue,
):
    """Write primaries at fixed slots (no atomics: layout is deterministic).

    The engine presets the queue counter; ``emit`` consumes no draws, matching
    the host source.
    """
    tid = wp.tid()
    q.kind[tid] = kind
    q.beamlet[tid] = 0
    q.primary[tid] = 1  # source particle: the only one that may split
    q.energy[tid] = energy
    q.weight[tid] = 1.0
    q.x[tid] = px
    q.y[tid] = py
    q.z[tid] = pz
    q.ux[tid] = dx
    q.uy[tid] = dy
    q.uz[tid] = dz
    q.rng[tid] = init_slot(seed, history_offset + tid)


@wp.kernel
def generate_from_upload(
    seed: int,
    hist: wp.array(dtype=wp.int32),
    beamlet: wp.array(dtype=wp.int32),
    kind: wp.array(dtype=wp.int32),
    energy: wp.array(dtype=float),
    px: wp.array(dtype=float),
    py: wp.array(dtype=float),
    pz: wp.array(dtype=float),
    dx: wp.array(dtype=float),
    dy: wp.array(dtype=float),
    dz: wp.array(dtype=float),
    weight: wp.array(dtype=float),
    q: Queue,
):
    """Write host-sampled primaries at fixed slots.

    Mirror of :func:`generate_pencil_beam` for host-sampled sources (a phase space, or
    a user pre-sampled source): kind, energy, weight, position and direction come
    per-particle from uploaded arrays instead of analytic parameters. ``beamlet`` is
    the per-particle Dij column tag (all zero for a plain ``run``). The transport rng
    is seeded from the uploaded ``hist`` key (the history index for a plain run, the
    correlated-sampling key for a Dij), so it is a pure function of ``(seed, key)`` and
    independent of chunk boundaries — the host drew the position from a separate stream.
    """
    tid = wp.tid()
    q.kind[tid] = kind[tid]
    q.beamlet[tid] = beamlet[tid]
    q.primary[tid] = 1  # source particle: the only one that may split
    q.energy[tid] = energy[tid]
    q.weight[tid] = weight[tid]
    q.x[tid] = px[tid]
    q.y[tid] = py[tid]
    q.z[tid] = pz[tid]
    q.ux[tid] = dx[tid]
    q.uy[tid] = dy[tid]
    q.uz[tid] = dz[tid]
    q.rng[tid] = init_slot(seed, hist[tid])


@wp.kernel
def generate_from_exit_buffer(
    seed: int,
    sampling_seed: int,
    history_offset: int,
    count: int,
    particle_type: wp.array(dtype=wp.int32),
    b_energy: wp.array(dtype=float),
    b_x: wp.array(dtype=float),
    b_y: wp.array(dtype=float),
    b_z: wp.array(dtype=float),
    b_ux: wp.array(dtype=float),
    b_uy: wp.array(dtype=float),
    b_uz: wp.array(dtype=float),
    b_weight: wp.array(dtype=float),
    q_photon: Queue,
    q_electron: Queue,
    slots: wp.array(dtype=wp.uint32),
    emitted: wp.array(dtype=wp.int64),
):
    """Sample one exit-plane record per history from a device pre-solve buffer.

    The device-resident twin of the phase-space path: instead of a host
    ``sample_batch`` + :func:`generate_from_upload`, each history draws a record
    index into the on-device population from a stream keyed on ``sampling_seed``
    (distinct from the transport stream ``init_slot(seed, h)``), books the emitted
    weight-energy, and atomic-appends the record into the photon or electron queue
    as a source primary. Sampling is with replacement over the ``count`` records,
    the same contract as :class:`~pyradmc.geometry.phasespace.InMemoryPhaseSpaceSource`,
    so the no-copy path and the host-handoff path estimate one dose. The pre-solve
    emits only IAEA photons (1) and electrons (2); there is no positron latent term.
    """
    tid = wp.tid()
    h = history_offset + tid
    slots[tid] = init_slot(seed, h)
    sampler = wp.rand_init(sampling_seed, h)
    k = int(wp.randf(sampler) * float(count))
    if k >= count:
        k = count - 1
    energy = b_energy[k]
    weight = b_weight[k]
    _escape(emitted, weight * energy)
    if particle_type[k] == 1:
        _push_source(
            q_photon,
            PHOTON,
            energy,
            weight,
            b_x[k],
            b_y[k],
            b_z[k],
            b_ux[k],
            b_uy[k],
            b_uz[k],
            slots[tid],
        )
    else:
        _push_source(
            q_electron,
            ELECTRON,
            energy,
            weight,
            b_x[k],
            b_y[k],
            b_z[k],
            b_ux[k],
            b_uy[k],
            b_uz[k],
            slots[tid],
        )


@wp.kernel
def generate_parallel_beam(
    seed: int,
    history_offset: int,
    kind: int,
    energy: float,
    z0: float,
    x0: float,
    x_extent: float,
    y0: float,
    y_extent: float,
    slots: wp.array(dtype=wp.uint32),
    q: Queue,
):
    """Uniform rectangular field along +z; two uniforms per primary, like the host."""
    tid = wp.tid()
    slots[tid] = init_slot(seed, history_offset + tid)
    state = WarpRNGState()
    state.slots = slots
    state.idx = tid
    x = x0 + x_extent * uniform(state)
    y = y0 + y_extent * uniform(state)
    q.kind[tid] = kind
    q.beamlet[tid] = 0
    q.primary[tid] = 1  # source particle: the only one that may split
    q.energy[tid] = energy
    q.weight[tid] = 1.0
    q.x[tid] = x
    q.y[tid] = y
    q.z[tid] = z0
    q.ux[tid] = 0.0
    q.uy[tid] = 0.0
    q.uz[tid] = 1.0
    q.rng[tid] = slots[tid]


@wp.kernel
def generate_spectral_beam(
    seed: int,
    history_offset: int,
    edges: wp.array(dtype=float),
    cdf: wp.array(dtype=float),
    n_bins: int,
    fx: float,
    fy: float,
    fz: float,
    ax: float,
    ay: float,
    az: float,
    uxa: float,
    uya: float,
    uza: float,
    vxa: float,
    vya: float,
    vza: float,
    width_u: float,
    width_v: float,
    slots: wp.array(dtype=wp.uint32),
    q: Queue,
    emitted: wp.array(dtype=wp.int64),
):
    """Divergent polyenergetic fan: the in-kernel twin of ``_DivergentFan.emit_through``.

    Four uniforms per primary in the host order — spectrum bin, within-bin position,
    then the in-aperture u and v offsets. The energy inversion mirrors
    ``Spectrum.sample_energy``: ``lower_bound`` is ``searchsorted`` (first cdf entry
    >= u), clamped to the top bin so a float32-rounded ``cdf[n-1] < 1`` cannot index
    past the table. Emitted energy is booked per primary into ``emitted`` (unit
    weight), since a polyenergetic ledger cannot be closed analytically.
    """
    tid = wp.tid()
    slots[tid] = init_slot(seed, history_offset + tid)
    state = WarpRNGState()
    state.slots = slots
    state.idx = tid
    energy, dx, dy, dz = fan_primary(
        state,
        edges,
        cdf,
        n_bins,
        fx,
        fy,
        fz,
        ax,
        ay,
        az,
        uxa,
        uya,
        uza,
        vxa,
        vya,
        vza,
        width_u,
        width_v,
    )
    q.kind[tid] = PHOTON
    q.beamlet[tid] = 0
    q.primary[tid] = 1  # source particle: the only one that may split
    q.energy[tid] = energy
    q.weight[tid] = 1.0
    q.x[tid] = fx
    q.y[tid] = fy
    q.z[tid] = fz
    q.ux[tid] = dx
    q.uy[tid] = dy
    q.uz[tid] = dz
    q.rng[tid] = slots[tid]
    _escape(emitted, energy)


@wp.kernel
def generate_spectral_masked_beam(
    seed: int,
    history_offset: int,
    edges: wp.array(dtype=float),
    cdf: wp.array(dtype=float),
    n_bins: int,
    fx: float,
    fy: float,
    fz: float,
    ax: float,
    ay: float,
    az: float,
    source_ux: float,
    source_uy: float,
    source_uz: float,
    source_vx: float,
    source_vy: float,
    source_vz: float,
    source_width_u: float,
    source_width_v: float,
    mask: wp.array(dtype=float),
    mask_n_u: int,
    mask_n_v: int,
    mask_cx: float,
    mask_cy: float,
    mask_cz: float,
    mask_ux: float,
    mask_uy: float,
    mask_uz: float,
    mask_vx: float,
    mask_vy: float,
    mask_vz: float,
    mask_width_u: float,
    mask_width_v: float,
    slots: wp.array(dtype=wp.uint32),
    q: Queue,
    emitted: wp.array(dtype=wp.int64),
):
    """Device-native spectral fan followed by a bilinear transmission mask.

    This is the scalar device twin of ``SpectralBeamSource`` wrapped by
    ``TransmissionMaskSource``. Four uniforms generate the same source variables
    as :func:`generate_spectral_beam`; the resulting full ray is intersected with
    the mask plane and evaluated using ``_MaskTransmission``'s pixel-centre,
    clamped-bilinear convention. Exactly-zero factors are not queued: they carry
    no dose or ledger contribution, while the statistical denominator remains the
    caller's attempted-history count.
    """
    tid = wp.tid()
    slots[tid] = init_slot(seed, history_offset + tid)
    state = WarpRNGState()
    state.slots = slots
    state.idx = tid
    energy, dx, dy, dz = fan_primary(
        state,
        edges,
        cdf,
        n_bins,
        fx,
        fy,
        fz,
        ax,
        ay,
        az,
        source_ux,
        source_uy,
        source_uz,
        source_vx,
        source_vy,
        source_vz,
        source_width_u,
        source_width_v,
    )

    normal_x = mask_uy * mask_vz - mask_uz * mask_vy
    normal_y = mask_uz * mask_vx - mask_ux * mask_vz
    normal_z = mask_ux * mask_vy - mask_uy * mask_vx
    denominator = dx * normal_x + dy * normal_y + dz * normal_z
    if denominator == 0.0:
        return
    t = (
        (mask_cx - fx) * normal_x + (mask_cy - fy) * normal_y + (mask_cz - fz) * normal_z
    ) / denominator
    off_x = fx + t * dx - mask_cx
    off_y = fy + t * dy - mask_cy
    off_z = fz + t * dz - mask_cz
    u = off_x * mask_ux + off_y * mask_uy + off_z * mask_uz
    v = off_x * mask_vx + off_y * mask_vy + off_z * mask_vz
    if wp.abs(u) > 0.5 * mask_width_u or wp.abs(v) > 0.5 * mask_width_v:
        return

    pixel_u = (u + 0.5 * mask_width_u) / (mask_width_u / float(mask_n_u)) - 0.5
    pixel_v = (v + 0.5 * mask_width_v) / (mask_width_v / float(mask_n_v)) - 0.5
    pixel_u = wp.max(0.0, wp.min(pixel_u, float(mask_n_u - 1)))
    pixel_v = wp.max(0.0, wp.min(pixel_v, float(mask_n_v - 1)))
    i0 = wp.min(int(pixel_u), wp.max(mask_n_u - 2, 0))
    j0 = wp.min(int(pixel_v), wp.max(mask_n_v - 2, 0))
    i1 = wp.min(i0 + 1, mask_n_u - 1)
    j1 = wp.min(j0 + 1, mask_n_v - 1)
    fu = pixel_u - float(i0)
    fv = pixel_v - float(j0)
    value00 = mask[i0 * mask_n_v + j0]
    value10 = mask[i1 * mask_n_v + j0]
    value01 = mask[i0 * mask_n_v + j1]
    value11 = mask[i1 * mask_n_v + j1]
    weight = (
        value00
        + fu * (value10 - value00)
        + fv * (value01 - value00)
        + fu * fv * (value11 - value10 - value01 + value00)
    )
    if weight == 0.0:
        return
    _escape(emitted, weight * energy)
    _push_source(q, PHOTON, energy, weight, fx, fy, fz, dx, dy, dz, slots[tid])


@wp.kernel
def generate_beamlet_lattice(
    seed: int,
    group_start: int,
    n_histories_per_beamlet: int,
    per_batch: int,
    batch: int,
    t_offset: int,
    correlated: int,
    energy: float,
    z0: float,
    x_lo: wp.array(dtype=float),
    x_extent: wp.array(dtype=float),
    y_lo: wp.array(dtype=float),
    y_extent: wp.array(dtype=float),
    slots: wp.array(dtype=wp.uint32),
    q: Queue,
):
    """Primaries for one chunk of *one batch* of a beamlet group, tagged by beamlet.

    Thread ``tid`` handles flat index ``t = t_offset + tid`` of this batch's block:
    group-local beamlet ``t // per_batch``, within-batch index ``i = t % per_batch``,
    and so within-beamlet index ``r = batch * per_batch + i``. The global history
    index follows the project-wide mapping fixed by ``ReferenceEngine.run_dij`` —
    ``h = j * n_per + r`` — so streams, and with them the whole Dij, are invariant
    to grouping, batch merging, and chunking (test-pinned).

    The column tag is ``local`` alone. Batches are separated *in time* (one drain
    per batch, folded into running float64 sums by ``accumulate_dij_batch``) rather
    than along a device axis, so the group's dense buffer costs
    ``group * n_voxels`` int64 instead of ``group * n_batches * n_voxels``. Each
    history still draws exactly the stream its ``(seed, key)`` names, so this is a
    pure scheduling change.

    Correlated sampling keys the stream on ``r`` instead of ``h`` —
    see ``ReferenceEngine.run_dij`` for the mapping's definition and caveats.
    Neither ``r`` nor ``h`` depends on the grouping or chunking, so the
    scheduling bit-inertness above holds in both modes (test-pinned).

    The bounds arrays are per group-local beamlet, precomputed on the host by
    ``BeamletGridSource.beamlet_bounds`` — the lattice geometry has exactly one
    definition. Two uniforms per primary (x, then y), the same arithmetic as
    ``generate_parallel_beam``, so a 1x1 lattice is bit-identical to the open
    field on this device.
    """
    tid = wp.tid()
    t = t_offset + tid
    local = t // per_batch
    i = t - local * per_batch
    r = batch * per_batch + i
    h = (group_start + local) * n_histories_per_beamlet + r
    key = h
    if correlated != 0:
        key = r
    slots[tid] = init_slot(seed, key)
    state = WarpRNGState()
    state.slots = slots
    state.idx = tid
    x = x_lo[local] + x_extent[local] * uniform(state)
    y = y_lo[local] + y_extent[local] * uniform(state)
    q.kind[tid] = PHOTON
    q.beamlet[tid] = local
    q.primary[tid] = 1  # source photon: the only one that may split
    q.energy[tid] = energy
    q.weight[tid] = 1.0
    q.x[tid] = x
    q.y[tid] = y
    q.z[tid] = z0
    q.ux[tid] = 0.0
    q.uy[tid] = 0.0
    q.uz[tid] = 1.0
    q.rng[tid] = slots[tid]


@wp.kernel
def generate_spectral_beamlets(
    seed: int,
    group_start: int,
    n_per: int,
    per_batch: int,
    batch: int,
    t_offset: int,
    correlated: int,
    edges: wp.array(dtype=float),
    cdf: wp.array(dtype=float),
    n_bins: int,
    fx: float,
    fy: float,
    fz: float,
    uxa: float,
    uya: float,
    uza: float,
    vxa: float,
    vya: float,
    vza: float,
    width_u: float,
    width_v: float,
    cx: wp.array(dtype=float),
    cy: wp.array(dtype=float),
    cz: wp.array(dtype=float),
    slots: wp.array(dtype=wp.uint32),
    emitted: wp.array(dtype=wp.int64),
    q: Queue,
):
    """Spectral beamlet primaries: the lattice block mapping with the fan inline.

    ``generate_beamlet_lattice``'s thread-to-history mapping combined with the
    divergent polyenergetic sampling of ``generate_spectral_beam``.

    The centre arrays are per group-local beamlet (uploaded per group, like the
    lattice bounds); focal point, axes and aperture widths are shared by the whole
    fan. Four uniforms per primary in the host ``emit_through`` order, drawn from
    the stream ``(seed, key)`` names — under correlated sampling (``key = r``)
    corresponding histories of every beamlet therefore replay the same energy and
    in-aperture offset, exactly the host route's guarantee. Emitted energy is
    booked per primary (unit weight); a polyenergetic ledger has no analytic total.
    """
    tid = wp.tid()
    t = t_offset + tid
    local = t // per_batch
    i = t - local * per_batch
    r = batch * per_batch + i
    h = (group_start + local) * n_per + r
    key = h
    if correlated != 0:
        key = r
    slots[tid] = init_slot(seed, key)
    state = WarpRNGState()
    state.slots = slots
    state.idx = tid
    energy, dx, dy, dz = fan_primary(
        state,
        edges,
        cdf,
        n_bins,
        fx,
        fy,
        fz,
        cx[local],
        cy[local],
        cz[local],
        uxa,
        uya,
        uza,
        vxa,
        vya,
        vza,
        width_u,
        width_v,
    )
    q.kind[tid] = PHOTON
    q.beamlet[tid] = local
    q.primary[tid] = 1  # source photon: the only one that may split
    q.energy[tid] = energy
    q.weight[tid] = 1.0
    q.x[tid] = fx
    q.y[tid] = fy
    q.z[tid] = fz
    q.ux[tid] = dx
    q.uy[tid] = dy
    q.uz[tid] = dz
    q.rng[tid] = slots[tid]
    _escape(emitted, energy)
