"""The Warp engine: launch and memory management for the transport kernels.

Production backend, ``cpu`` and ``cuda`` from one kernel source (AGENTS.md section 3:
nothing physical lives here). The run loop is:

1. Flatten the cross-sections (``build_tables``) and upload everything as float32 —
   once per engine and device: tables, voxel maps and the transport workspaces stay
   resident between calls (see :class:`WarpEngine`).
2. Per batch, per chunk of histories: generate primaries into a queue, then
   ping-pong the photon and electron kernels until every queue drains. Photons
   spawn charged secondaries into the electron queue; electrons spawn
   bremsstrahlung and annihilation photons back, and delta rays into the next
   electron round.
3. Reduce the int64 fixed-point energy maps to per-voxel dose mean and sigma **on
   the device**: one ``kernels.accumulate_run_batch`` / ``kernels.accumulate_dij_batch``
   launch per statistical batch folds that batch's map into running float64 sums, and
   ``kernels.finalize_run`` turns the sums into mean and sigma — so a batch's map is
   reused, never stored, and only the reduced maps read back. The reduction mirrors
   the reference ``BatchedDoseScorer`` batch statistics (AGENTS.md 2.4) and is shared
   by the open-field and Dij paths, so a 1x1 Dij column reduces to the open-field
   dose bit for bit on one device.

Reproducibility (AGENTS.md 2.3): streams are pure functions of
``(seed, history_index)`` with child streams derived from parent draws, and scoring
is associative integer arithmetic — so one device, one seed is bit-reproducible
regardless of scheduling, chunking, or queue ordering, and *nothing* is reproducible
across targets. Energy conservation holds to float32 transport arithmetic plus the
scoring quantum; the equivalence tests assert it at 1e-4 relative.

This module is Warp backend code: exempt from ``mypy --strict`` (AGENTS.md 5).
"""

from __future__ import annotations

import functools
import logging
import math
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from types import ModuleType
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np
import warp as wp

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    import numpy.typing as npt

from pyradmc import (
    ECUT_MEV,
    ELECTRON_MASS_MEV,
    PCUT_MEV,
    __version__,
)
from pyradmc.backends.extension import covering_engine
from pyradmc.backends.results import RunProvenance, TransportResult
from pyradmc.backends.warp import aperture, dij_output, kernels, sparsify
from pyradmc.backends.warp.dij import DeviceDijResult, device_voxel_weights
from pyradmc.backends.warp.kernels import ENERGY_QUANTUM_MEV, GridInfo, Queue, Tables
from pyradmc.data.interface import CrossSectionSource
from pyradmc.data.tabulated.extension import check_launch_domain
from pyradmc.geometry.air_gap import AirGap, check_air_gap
from pyradmc.geometry.collimation import TransmissionMaskSource
from pyradmc.geometry.exterior import (
    EXTERIOR_AUTO,
    ExteriorAirChoice,
    ExteriorAirMap,
    resolve_exterior_air,
    warn_exterior_air,
)
from pyradmc.geometry.field import FIELD_NONE, MagneticField, field_is_nonzero
from pyradmc.geometry.grid import VoxelGrid
from pyradmc.geometry.segments import SegmentedFanSource, SegmentedPlanSource
from pyradmc.geometry.source import (
    BeamletGridSource,
    BeamletSource,
    ParallelBeamSource,
    PencilBeamSource,
    Source,
    SpectralBeamletSource,
    SpectralBeamSource,
    resolve_unset_kinds,
)
from pyradmc.physics_options import (
    CLINICAL_PHYSICS,
    PHYSICS_MODELS,
    PhysicsOptions,
    ResolvedPhysics,
    resolve_physics,
    run_energy_ceiling,
    run_primary_kinds,
)
from pyradmc.progress import ProgressCallback, ProgressEmitter
from pyradmc.scoring.contraction import ContractionResult
from pyradmc.scoring.cylinder import CylindricalScoringGrid
from pyradmc.scoring.dij import (
    DIJ_ROULETTE_SALT,
    DijAssembler,
    DijResult,
    DijStorage,
    RegionTally,
    TruncationMode,
    check_storage,
    check_truncation,
    dij_voxel_mask,
    region_voxel_indices,
    resolve_truncation,
)
from pyradmc.scoring.dose import ScoringGeometry
from pyradmc.scoring.dose_to_water import validate_scoring_mode
from pyradmc.scoring.grid import ScoringGrid
from pyradmc.transport.electron import (
    MATCHING_VOXEL_TOLERANCE,
    MatchingVoxelTolerance,
    check_matching_voxel_tolerance,
    default_step_energy_fraction,
    resolve_matching_voxel_tolerance,
)
from pyradmc.transport.particles import ELECTRON, PHOTON, POSITRON

__all__ = ["DeviceDijResult", "WarpEngine"]

logger = logging.getLogger(__name__)

_E_MAX_MARGIN = 1.0 + 1.0e-6  # table upper edge strictly above the primary energy

_AIR_GAP_MODELS_WITH_DATA = ("analytic", "transport")
"""The ``air_gap`` models whose kernels read the air's box, density and material."""

# Salt so the device pre-solve buffer's record-sampling stream is independent of the
# transport stream, which is seeded from the bare (seed, history) — a within-device
# concern only; cross-target agreement is statistical (AGENTS.md 2.3).
_PRESOLVE_SAMPLING_SALT = 0x50524553

# IAEA particle code (from a source's sample_batch columns) -> transport constant,
# as a lookup indexed by the code (1/2/3). Slot 0 is the unset kind, which never
# reaches it: every reader resolves code 0 first (resolve_unset_kinds), to the
# run's primary_kind forward and to a photon in a Dij.
_IAEA_TO_TRANSPORT = np.array([-1, PHOTON, ELECTRON, POSITRON], dtype=np.int32)


def _no_shells(device: str):
    """One-element placeholder for the bin-edge fields of a non-cylindrical grid.

    Warp struct array fields must reference real storage even where no kernel reads
    them; the rectilinear branch of ``kernels._scoring_index`` never touches these,
    exactly as the Gaussian-MSC path never touches the GS table placeholder.
    """
    return wp.zeros(1, dtype=float, device=device)


def _no_field(device: str):
    """One-cell placeholder for ``GridInfo.b_values`` where no map is read.

    Same contract as :func:`_no_shells`: a struct array field needs real storage even
    on the paths (scoring copies, the field-free world) that never index it.
    """
    return wp.zeros((1, 1, 1), dtype=wp.vec3, device=device)


def _fill_no_exterior(gi: GridInfo, device: str) -> None:
    """Set the exterior-air members of ``gi`` to the inert current-stepping values."""
    gi.air_on = 0
    gi.air_safety = wp.zeros((1, 1, 1), dtype=float, device=device)


def _fill_no_field(gi: GridInfo, device: str) -> None:
    """Set the magnetic-field members of ``gi`` to the inert field-free values."""
    gi.b_mode = FIELD_NONE
    gi.b0x = gi.b0y = gi.b0z = 0.0
    gi.b_ox = gi.b_oy = gi.b_oz = 0.0
    gi.b_sx = gi.b_sy = gi.b_sz = 1.0
    gi.b_nx = gi.b_ny = gi.b_nz = 1
    gi.b_values = _no_field(device)
    _fill_no_exterior(gi, device)


def _scoring_info(scoring: ScoringGeometry, device: str) -> GridInfo:
    """Scalar metadata of the scoring geometry, in the same struct as the transport grid.

    The kernels' ``_deposit`` routes positions through this exactly as the host
    scorer's ``deposit_at`` does; only the scalars (and, for a cylinder, the small
    shell-edge array) travel — the mass map stays on the host, where the dose
    normalization happens.

    A cylindrical geometry keeps ``z_lo``/``z_hi``/``nz`` as its depth extent and bin
    count but uploads the depth boundaries themselves, because the bins are graded;
    the lateral fields carry the axis and the shell edges, uploaded already squared
    so no root is taken per deposit. ``sx``/``sy``/``sz``, ``nx`` and ``ny`` are never
    read in this mode.
    """
    si = GridInfo()
    _fill_no_field(si, device)  # scoring never reads the field
    if isinstance(scoring, CylindricalScoringGrid):
        si.mode = 1
        si.x_lo = si.y_lo = si.x_hi = si.y_hi = 0.0
        si.sx = si.sy = 1.0
        si.nx = scoring.n_depth
        si.ny = scoring.n_shells
        si.z_lo = scoring.depth_origin
        si.z_hi = scoring.depth_upper
        si.sz = 1.0
        si.nz = scoring.n_depth
        si.z_edges = wp.array(scoring.depth_edges.astype(np.float32), dtype=float, device=device)
        si.axis_x, si.axis_y = scoring.axis
        si.n_shells = scoring.n_shells
        edges_sq = scoring.radial_edges.astype(np.float32) ** 2
        si.r_inner_sq = float(edges_sq[0])
        si.r_outer_sq = float(edges_sq[-1])
        si.r_edges_sq = wp.array(edges_sq, dtype=float, device=device)
        si.n_voxels = scoring.n_voxels
        si.min_spacing = float(scoring.depth_thickness.min())  # unused; kept coherent
        _fill_no_fold(si, scoring.n_voxels, device)
        return si
    si.mode = 0
    si.x_lo, si.y_lo, si.z_lo = scoring.origin
    si.x_hi, si.y_hi, si.z_hi = scoring.upper_corner
    si.sx, si.sy, si.sz = scoring.spacing
    si.nx, si.ny, si.nz = scoring.shape
    si.n_voxels = scoring.n_voxels
    si.min_spacing = min(scoring.spacing)  # unused for scoring; kept coherent
    si.axis_x = si.axis_y = 0.0
    si.n_shells = 0
    si.r_inner_sq = si.r_outer_sq = 0.0
    si.r_edges_sq = _no_shells(device)
    si.z_edges = _no_shells(device)
    _fill_no_fold(si, scoring.n_voxels, device)
    return si


def _fill_no_fold(gi: GridInfo, n_voxels: int, device: str) -> None:
    """Dense beamlet columns (stride ``n_voxels``) and the deposit fold off.

    The fold members are inert at ``fold_on == 0``; the coefficient array is a
    placeholder for the same reason as :func:`_no_shells`.
    """
    gi.column_stride = n_voxels
    gi.fold_on = 0
    gi.fold_mask = 0
    gi.fold_stride = 1
    gi.fold_coef = wp.zeros(1, dtype=wp.float64, device=device)
    gi.fold_band = wp.zeros(1, dtype=wp.uint8, device=device)


def _fold_scoring_info(
    scoring: ScoringGeometry,
    coef: wp.array,
    band: wp.array,
    device: str,
    n_sub: int,
    stride: int,
) -> GridInfo:
    """Build a fresh scoring struct routing deposits into the deposit fold's accumulators.

    Fresh rather than the engine's cached ``_upload_scoring`` struct, which the dense
    paths keep using: only the column stride and the fold members differ.
    """
    si = _scoring_info(scoring, device)
    si.column_stride = n_sub * stride
    si.fold_on = 1
    si.fold_mask = n_sub - 1
    si.fold_stride = stride
    si.fold_coef = coef
    si.fold_band = band
    return si


def _matching_tolerance_arg(tolerance: float | None) -> float:
    """Return the electron kernel's ``matching_tolerance`` argument for a run's option.

    Takes the *resolved* option (``WarpEngine._matching``), never ``"auto"``.
    ``None`` (no matching-voxel rule) travels as ``-1.0``, which selects the electron
    kernel compiled without the rule (``WarpEngine._kernels_for``); a tolerance
    travels as itself, to the kernel compiled with it. Validated here, since a kernel
    cannot raise (:func:`~pyradmc.transport.electron.
    check_matching_voxel_tolerance`).
    """
    check_matching_voxel_tolerance(tolerance)
    return -1.0 if tolerance is None else float(tolerance)


def _validate_msc_model(msc_model: str) -> int:
    """Map the ``msc_model`` name to the kernel's launch flag; refuse unknowns.

    Same names and refusal wording as the reference loop
    (:func:`pyradmc.transport.electron.electron_steps`), but checked *before*
    any launch — a kernel cannot raise. The int is what the kernels branch on:
    0 = Gaussian hinge (the retained test instrument),
    1 = Goudsmit-Saunderson (the shipped default).
    """
    if msc_model not in ("gaussian", "gs"):
        raise ValueError(f"unknown msc_model {msc_model!r}; expected 'gaussian' or 'gs'")
    return 1 if msc_model == "gs" else 0


def _kernel_physics_codes(physics: ResolvedPhysics) -> dict[str, int]:
    """Map the resolved physics models to the codes the kernels carry; refuse gaps.

    Checked *before* any launch, like ``msc_model`` — a kernel cannot raise. A
    model that is registered (:data:`pyradmc.physics_options.PHYSICS_MODELS`) but
    has no entry in :data:`kernels.KERNEL_PHYSICS_CODES` is implemented on the
    reference backend at most; running it here would silently transport another
    model under its name.
    """
    codes = {}
    for process in PHYSICS_MODELS:
        model = getattr(physics, process)
        implemented = kernels.KERNEL_PHYSICS_CODES[process]
        if model not in implemented:
            raise NotImplementedError(
                f"{process} model {model!r} is registered but not implemented in the "
                f"Warp kernels; implemented there: {', '.join(map(repr, implemented))}"
            )
        codes[process] = implemented[model]
    return codes


_GROUP_SIZE_FALLBACK = 128
"""Beamlet group size when free device memory is unknown (cpu, or no query)."""

_GROUP_SIZE_CAP = 1024
"""Upper bound on an auto-sized group: past this the launches are already coarse
and the marginal drain amortization is nil, while the dense maps keep growing."""

_MAX_BLOCK_HISTORIES = 2**31 - 1
"""Largest batch block (``group * per_batch`` histories) a launch can index: the
generators' flat index ``t = t_offset + tid`` and within-beamlet index ``r`` are
int32, and wrap silently past this, re-attributing histories to other beamlets."""

_MAX_DENSE_ENTRIES = 2**31 - 1
"""Largest dense group map (``group * n_voxels`` entries) the kernels can index.

The deposit offset ``beamlet * si.n_voxels + voxel``, ``wp.tid()`` over the map in
the fold, finalize and column-maximum launches, ``local * n_voxels + v`` in the
truncation sweeps and the compaction's write cursors are all Warp ``int`` (int32)
and wrap past this. Reachable at VHEE plan scale: a 2 mm grid of 30 x 30 x 40 cm
has 4.5e6 scoring voxels, so 478 columns pass it (about 51 GB of dense maps)."""

_GROUP_MEMORY_FRACTION = 0.5
"""Fraction of reported-free device memory budgeted for the dense group maps; the
rest stays for geometry, tables, queues, and the sparse compaction output."""

_CHUNK_HISTORIES_PER_SM = 8192
"""Concurrent source histories per SM targeted by the auto chunk size.

Measured 2026-07-25 on a 36-SM RTX 4070 Laptop, 6 MV spectral open field into a
100^3 water phantom, interleaved best-of-3 (round-to-round spread under 0.5
percent). Wall time falls monotonically with chunk size — 32k 7.16 s, 64k 5.59,
128k 4.72, 256k 4.18, 512k 3.97, 1M 3.94 — then *regresses* at 2M (4.20 s) as the
queues crowd the device. The transport is latency-bound, so the lever is simply
how much independent work is resident per launch; the knee is at roughly 7-8k
histories per SM and the curve is flat past ~16k. This coefficient sits at the
knee rather than the flat top: the last 6 percent costs 3x the queue memory,
which on the Dij is memory taken straight out of the beamlet group."""

_CHUNK_SIZE_FALLBACK = 32_768
"""Chunk size where the device reports neither SM count nor free memory (cpu)."""

_CHUNK_SIZE_CAP = 1_048_576
"""Upper bound on an auto chunk size: measured saturation, and 2M regressed."""

_CHUNK_MEMORY_FRACTION = 0.25
"""Fraction of reported-free device memory the auto chunk size may spend on queues."""


_QUEUE_BYTES_PER_SLOT = 4 * 48 + 4
"""Device bytes a lane holds per queue slot: four queues of twelve 4-byte columns,
plus the lane's uint32 RNG-slot array. Pinned in ``tests/unit/test_warp_sizing.py``
against an actual allocation, so a column added to ``Queue`` cannot silently
invalidate the sizing arithmetic."""


def _queue_bytes(chunk: int, queue_factor: int, lanes: int) -> int:
    """Device memory the transport queues occupy for a given chunk size."""
    return chunk * queue_factor * _QUEUE_BYTES_PER_SLOT * lanes


_QUEUE_FACTOR_BASELINE = 16
"""The historic fixed ``queue_factor``, and the floor of the auto factor.

Photon beams queue about one particle per history at their peak (the primaries
themselves; 6 MV and 18 MV, measured 2026-12-04), clinical electron beams 1.2 (6 MeV)
to 4.2 (20 MeV): 16 is ample there and every such run keeps it."""

_QUEUE_PEAK_PER_HISTORY: tuple[tuple[float, float], ...] = (
    (6.0, 1.17),
    (20.0, 4.20),
    (30.0, 6.56),
    (50.0, 11.10),
    (75.0, 15.62),
    (100.0, 19.51),
    (150.0, 25.79),
    (200.0, 30.72),
    (250.0, 34.71),
)
"""Measured peak queue occupancy per chunk history against the run's energy ceiling.

``(MeV, particles)``: the fullest of the four queues at its fullest, divided by the
chunk's histories; a Gaussian electron spot into a water phantom that contains the
shower, default cutoffs, 20 chunks of 4096 histories on CUDA, 2026-12-04
(docs/decisions.md). The peak is the electron queue in the second round: every
primary has been transported to its end and has queued all of its delta rays above
ECUT and all of its bremsstrahlung photons above PCUT, and those photons' Compton
and pair electrons join the delta rays before the electron queue is drained. It
scales with the chunk; only its scatter depends on the chunk size. The other
sources measured peak at or below these values within 1.6 %: a photon pencil of the
same energy (equal at 200 MeV, lower below), the per-mass Fano source (22.5 at
200 MeV), an ``AirGap`` transported in front of the phantom, ``run_dij`` with spot
beamlets, and lung (+0.4 %) and cortical bone (+1.6 %) instead of water."""

_QUEUE_FACTOR_MARGIN = 1.25
"""Auto factor over the measured peak per history (at the default ECUT).

Covers the variation between sources and media (at most +1.6 % measured, cortical
bone), the photon cutoff (PCUT at 10 keV instead of 50 leaves the 200 MeV peak
unchanged), linear interpolation between the table's points, and the
chunk-to-chunk scatter, whose relative standard deviation is about
``0.3 / sqrt(chunk)`` above 50 MeV and so at least 13 standard deviations inside the
margin from :data:`_QUEUE_MIN_HISTORIES` histories up (below 50 MeV the floor of 16
leaves far more)."""

_QUEUE_MIN_HISTORIES = 256
"""Histories an auto-sized queue capacity is never sized below.

A chunk of few histories averages few showers: one 200 MeV history alone queued up
to 62 particles at its peak (mean 34), twice the per-history factor. The floor costs
under 3 MB of device memory per lane even at 250 MeV and leaves a large run alone."""


def _queue_peak_per_history(energy_mev: float) -> float:
    """Interpolate :data:`_QUEUE_PEAK_PER_HISTORY` linearly in energy.

    Proportional to the energy below the first and above the last point. The
    measured peak grows slower than the energy (0.22 per MeV at 50 MeV, 0.14 at
    250 MeV), so the extrapolation over-, never under-states it.
    """
    table = _QUEUE_PEAK_PER_HISTORY
    first_e, first_p = table[0]
    last_e, last_p = table[-1]
    if energy_mev <= first_e:
        return first_p * energy_mev / first_e
    if energy_mev >= last_e:
        return last_p * energy_mev / last_e
    return float(np.interp(energy_mev, [e for e, _ in table], [p for _, p in table]))


def _auto_queue_factor(energy_mev: float, ecut_mev: float = ECUT_MEV) -> int:
    """Queue slots per chunk history for a run whose energy ceiling is ``energy_mev``.

    :data:`_QUEUE_FACTOR_MARGIN` over the measured peak, never below the historic
    :data:`_QUEUE_FACTOR_BASELINE`. Delta rays are made above ECUT, at a rate close
    to ``1 / ECUT``, so a cutoff below the default scales the whole peak up by
    ``ECUT_MEV / ecut``; the Compton share does not scale, so this overstates it
    (measured at ECUT 0.05 MeV: x3.1 at 200 MeV, x3.4 at 50, x3.9 at 20, against
    x4). A cutoff above the default is not credited. The primary kinds do not
    enter: a photon beam peaks at or below an electron beam of the same energy.
    Scheduling only: the capacity changes no scored value as long as nothing
    overflows.
    """
    peak = _queue_peak_per_history(energy_mev) * max(1.0, ECUT_MEV / ecut_mev)
    return max(_QUEUE_FACTOR_BASELINE, int(np.ceil(_QUEUE_FACTOR_MARGIN * peak)))


@dataclass(frozen=True)
class _QueueSizing:
    """One run's queue capacity rule: ``factor`` slots per history, floored.

    ``floor`` is the history count the capacity is never sized below: 0 for an
    explicit ``queue_factor``, which is used exactly as given (capacity = chunk *
    factor, as before the auto rule), :data:`_QUEUE_MIN_HISTORIES` for the auto one.
    """

    factor: int
    floor: int

    @classmethod
    def resolve(cls, explicit: int | None, energy_mev: float, ecut_mev: float) -> _QueueSizing:
        """Return an explicit factor as given, else the auto rule for this run."""
        if explicit is not None:
            return cls(explicit, 0)
        return cls(_auto_queue_factor(energy_mev, ecut_mev), _QUEUE_MIN_HISTORIES)

    def histories(self, chunk: int) -> int:
        """Histories the capacity is sized for: the chunk, or the floor."""
        return max(chunk, self.floor)

    def capacity(self, chunk: int) -> int:
        """Slots per queue for a chunk of ``chunk`` histories."""
        return self.factor * self.histories(chunk)


def _auto_group_size(
    free_bytes: int, n_voxels: int, n_beamlets: int, lanes: int, queue_bytes: int = 0
) -> int:
    """Largest beamlet group whose dense device maps fit the memory budget.

    Group size is bit-inert (test-pinned), so this is pure scheduling policy.
    Dense per-beamlet cost: one int64 quanta map per batch lane plus the two
    float64 running sums — ``(8 * lanes + 16) * n_voxels`` bytes. The result is
    clamped to ``[1, min(n_beamlets, cap)]``; unknown free memory falls back to
    the documented default.

    ``queue_bytes`` is the transport queues' footprint (:func:`_queue_bytes`),
    taken off the top before the dense budget is computed. The queues scale with
    the chunk size, which this function does not otherwise see: budgeting a fixed
    fraction and *assuming* the remainder covered them was safe only while the
    chunk size was small. At the auto chunk size they are of the same order as
    the dense maps, not a rounding error.
    """
    if free_bytes <= 0:
        return min(_GROUP_SIZE_FALLBACK, n_beamlets)
    per_beamlet = (8 * lanes + 16) * n_voxels
    budget = max(0, free_bytes - queue_bytes) * _GROUP_MEMORY_FRACTION
    sized = int(budget) // per_beamlet
    return max(1, min(sized, n_beamlets, _GROUP_SIZE_CAP))


_FOLD_SUBSLOT_TARGET = 4096
"""Sub-accumulators a deposit-fold group aims for in total (see :func:`_fold_subslots`)."""

_FOLD_SUBSLOTS_MAX = 1024
"""At most this many sub-accumulators per beamlet."""


def _fold_subslots(group: int) -> int:
    """Sub-accumulators per beamlet in the deposit fold: a power of two, bit-inert.

    Every deposit of a beamlet's histories lands in one of these, picked by the low
    bits of its scoring index, so the atomics of one beamlet's concurrent threads
    spread over that many addresses instead of one. Integer sums make the count
    bitwise inert (test-pinned); it only trades contention against the footprint of
    the accumulators and their closing pass. Measured 2026-11-09 (RTX 4070 Laptop,
    2535 MHz, interleaved best-of): with thousands of beamlets in flight their
    threads are spread already, and one sub-accumulator is fastest (TG-119 leaf
    edges, 7020 beamlets: 0.153 s at 1, 0.156 s at 64, 0.179 s at 1024); with one
    to four beamlets carrying 2M histories every thread hits the same few
    addresses (0.069 s at 1, 0.039 s at 64, 0.036 s at 256-1024, the dense fold
    0.032 s). So the group as a whole aims for :data:`_FOLD_SUBSLOT_TARGET`.
    """
    n_sub = 1
    while n_sub < _FOLD_SUBSLOTS_MAX and 2 * n_sub * group <= _FOLD_SUBSLOT_TARGET:
        n_sub *= 2
    return n_sub


_FOLD_SLOT_STRIDE = 4
"""int64 elements per sub-accumulator of a one- or two-band fold: band 0's weighted
sum, positive and negative tally quanta, and band 1's weighted sum in the pad of a
32-byte sector (``kernels._fold_band_slot``)."""

_FOLD_SLOT_STRIDE_WIDE = 8
"""int64 elements per sub-accumulator of a fold with three to :data:`_FOLD_BANDS_MAX`
bands: the four above and bands 2-5, one 64-byte line."""

_FOLD_BANDS_MAX = 6
"""Most octave bands a deposit fold uses (:func:`_fold_bands`); a ratio range that
needs more runs the dense fold. At the study's 500 histories per batch and 6 MeV a
band spans 25 octaves, so six cover ``|a/m|`` over about 2**150."""

_FOLD_SCALE_BITS = 56
"""``K`` puts ``2**(e-1) * per_batch * E_max / quantum`` in ``[2**55, 2**56)``, where
``max |a/m|`` lies in ``[2**(e-1), 2**e)`` (its exact octave, :func:`_fold_ratio_octaves`);
this is band 0's scale ``K_0``, and every further band's top reaches the same budget
(:func:`_fold_bands`).
The largest weighted sum a unit-weight batch could reach, ``max |a/m| * per_batch *
E_max / quantum`` (every history's full energy in the voxel of largest ``|a/m|``),
therefore sits in ``[2**55, 2**57)``.

That leaves at least a factor of 2**5 below :data:`_FOLD_GUARD_BITS` for source
weights above one (the edge derivatives are not bounded by one), soft-photon
roulette and the dose-to-water factor; the guard catches anything beyond it. The
budget itself is far from reached in practice: on the TG-119 study's leaf-edge
gradients (1THA232, 4 deg arc, 1000 histories per edge) the measured per-beamlet
bound sat 2**11 below the budget as it was then chosen (from ``max |a/m|`` itself,
up to one octave lower than now). The weighted quantum ``1/K`` is at most ``2**-55``
of that batch budget, so each deposit's rounding error is at most ``2**-56`` of
``max|a/m| * E_max`` on a per-history value (or ``2**-53`` relative, for a single
product beyond ``2**53``, where float64 rounding of the product takes over)."""

_FOLD_GUARD_BITS = 62
"""The overflow guard: a call whose per-beamlet, per-batch bound
``(K_0 2**e + 1/2) * sum |q|`` reaches ``2**62`` (half the int64 range) is rerun at a
smaller ``K_0``. The bound holds for every band's accumulator, since each band's
``K_b`` times its top ratio is ``K_0 2**e``."""

_FOLD_PASSES_MAX = 3
"""Deposit-fold passes one contraction may transport before it runs the dense fold.

Every pass is checked against its own guard (:func:`_fold_guard_holds`) and none
that fails is returned. A deterministic source needs at most two: the rerun at the
guard's rescale transports the same histories, so its ``sum |q|`` is the first
pass's and it holds by construction (likewise a remembered start that missed and the
scale it then settles at, :meth:`WarpEngine._settle_fold`). A source whose deposits
change between passes (the device pre-solve is order-nondeterministic at a fixed
seed) may need a third;
past that the call runs the dense fold, logged, rather than transport again."""


def _fold_guard_holds(scale_exponent: int, ratio_exponent: int | None, quanta_max: int) -> bool:
    """Whether ``(K_0 2**e + 1/2) Q`` stays below the guard at ``K_0 = 2**k``.

    ``Q`` is the largest per-beamlet, per-batch ``sum |q|`` a pass measured: the
    tally quanta before weighting, so it does not depend on ``K_0``. Zero weights
    (``e is None``) cannot reach the guard.
    """
    ratio_bound = 0.0 if ratio_exponent is None else math.ldexp(1.0, ratio_exponent)
    bound = (math.ldexp(1.0, scale_exponent) * ratio_bound + 0.5) * float(quanta_max)
    return bound < math.ldexp(1.0, _FOLD_GUARD_BITS)


def _fold_settled_exponent(a_priori: _FoldSpec, quanta_max: int) -> int:
    """Return the ``log2 K_0`` a fresh engine's call settles at for a pass measuring ``Q``.

    The a-priori scale if its guard holds for ``Q``, else the guard's rescale
    (:func:`_fold_rescale_exponent`): the scale a call returns from when its passes
    measure the same ``Q``, as a deterministic source's do. ``Q`` is the tally quanta
    before weighting, so it is the same whatever scale the pass ran at.
    """
    if a_priori.guard_holds(quanta_max):
        return a_priori.scale_exponent
    assert a_priori.ratio_exponent is not None  # zero weights cannot reach the guard
    return _fold_rescale_exponent(a_priori.ratio_exponent, quanta_max)


_FOLD_MEMORY_KEYS = 8
"""Source kinds whose settled fold headroom an engine remembers, least recently used
evicted (:meth:`WarpEngine._settle_fold`)."""


def _fold_memory_key(
    source: BeamletSource, scoring_mode: str, transport_electrons: bool
) -> tuple[object, ...]:
    """Return what a remembered fold headroom is kept under: the kind of call, not its inputs.

    The headroom is how far a call's ``sum |q|`` pushed its settled scale below the
    a-priori one: a property of the source's particle weights (edge derivatives,
    MU-scaled weights), the dose-to-water factor and what is transported, not of the
    voxel weights (the a-priori ``K_0 2**e`` does not depend on them) nor, to first
    order, of the history count (both ``sum |q|`` and the a-priori budget scale with
    the histories per batch). An optimizer loop rebuilds its source every iteration,
    so the key is the source's type and beamlet count, not its identity. Only a start
    guess hangs on it (every call verifies it), so a wrong match costs a transport,
    never a bit.
    """
    return (type(source), source.n_beamlets, scoring_mode, transport_electrons)


_FOLD_RESOLUTION_BITS = 10
"""The deposit fold's resolution guarantee: ``K_b |a_v| / m_v >= 2**-10`` in *every*
scoring voxel with mass and a nonzero weight, ``K_b`` the scale of its octave band.

One weighted quantum ``1/K_b`` is then worth at most ``2**10`` energy quanta (1.02 eV)
of deposit in that voxel, so the fold's rounding of a deposit (at most half a
weighted quantum) is at most the voxel's ``|a/m|`` times 0.51 eV: about the float32
spacing of a 6 MeV energy, the precision the transport carries its energies in, and
a relative 5e-4 of a 1 keV deposit, 5e-6 of a 100 keV one. A single ``K`` cannot
give this: it serves the voxel of largest ``|a/m|`` only. One near-massless voxel with
a nonzero weight (a rounding residue of a rebinned scoring grid, ``a/m`` 1e14 times
the phantom's) weighted every other deposit below half a quantum and the call
returned exact zeros; and a signed weight passing near zero (``5.6e-17`` in the
tests' own weights) spans 2**56 by itself. Hence the bands (:func:`_fold_bands`);
zero weights score nothing at any mass and do not count. This bounds an existing
rounding and introduces no approximation; a range beyond :data:`_FOLD_BANDS_MAX`
bands runs the dense fold, the deposit fold's own reference."""


def _fold_scale(ratio: float, per_batch: int, max_energy: float) -> float:
    """Return the budget rule's weighted-quanta scale ``K``: a power of two.

    ``K`` is the power of two with ``ratio * per_batch * max_energy / quantum * K``
    in ``[2**(B-1), 2**B)``, ``B = _FOLD_SCALE_BITS``; a power of two so that
    multiplying by it moves exponents only. Zero weights take ``K = 1`` (every
    coefficient is zero). The engine applies this rule at ``ratio = 2**(e-1)``, the
    floor of the exact octave of ``max |a/m|``, in integer form
    (:func:`_fold_scale_exponent`), never at a computed quotient.
    """
    budget = ratio * per_batch * max_energy / ENERGY_QUANTUM_MEV
    if not budget > 0.0:
        return 1.0
    _, exponent = math.frexp(budget)  # budget in [2**(e-1), 2**e)
    return math.ldexp(1.0, _FOLD_SCALE_BITS - exponent)


def _fold_scale_exponent(ratio_exponent: int, per_batch: int, max_energy: float) -> int:
    """Return ``log2 K`` for a call whose ``max |a/m|`` lies in ``[2**(e-1), 2**e)``.

    :func:`_fold_scale` at the octave's floor ``2**(e-1)``, in integers: the budget
    ``2**(e-1) * C``, ``C = per_batch * max_energy / quantum``, has exponent
    ``e - 1 + exponent(C)`` exactly. ``C`` is formed on the host in IEEE float64
    (the same products, in the same order, as :func:`_fold_scale`), and ``e`` is
    decided without dividing, so the result is the same on every target.
    """
    _, c_exponent = math.frexp(per_batch * max_energy / ENERGY_QUANTUM_MEV)
    return _FOLD_SCALE_BITS - (ratio_exponent - 1) - c_exponent


def _fold_rescale_exponent(ratio_exponent: int, abs_quanta_max: int) -> int:
    """Return the largest ``log2 K`` keeping ``(K 2**e + 1/2) Q`` below the guard.

    ``Q`` is the largest per-beamlet, per-batch ``sum |q|`` a call measured and
    ``2**e`` the exact power-of-two bound above ``max |a/m|``; a run at the returned
    scale is therefore safe by construction (one bit of margin below
    :data:`_FOLD_GUARD_BITS`).
    """
    room = math.ldexp(1.0, _FOLD_GUARD_BITS - 1) / abs_quanta_max - 0.5
    if not room > 0.0:
        raise ValueError(
            f"a beamlet batch deposited {abs_quanta_max} quanta in absolute value, beyond "
            "the deposit fold's int64 range at any scale; use fold='dense'"
        )
    _, exponent = math.frexp(room)  # room in [2**(x-1), 2**x): K 2**e = 2**(x-1) <= room
    return exponent - 1 - ratio_exponent


def _fold_bands(
    scale_exponent: int, ratio_exponent: int | None, min_exponent: int | None
) -> tuple[int, int] | None:
    """Return ``(W, n)``: octaves per band and band count; ``None`` if past the limits.

    ``K_0 = 2**k`` (``scale_exponent``) is band 0's scale, ``max |a/m|`` lies in
    ``[2**(e-1), 2**e)`` and ``min |a/m|`` over the weighted voxels in
    ``[2**(f-1), 2**f)``. Band ``b`` holds ``|a/m|`` in ``[2**(e-(b+1)W),
    2**(e-bW))`` (the last band everything below) at ``K_b = K_0 2**(bW)``, so

    - every band's top reaches the same int64 budget, ``K_b 2**(e-bW) = K_0 2**e``,
      and the overflow guard's bound covers all of them;
    - every band's floor keeps the resolution, ``K_b 2**(e-(b+1)W) = 2**(k+e-W) >=
      2**-R`` with ``W = k + e + R`` (:data:`_FOLD_RESOLUTION_BITS`), so each
      weighted voxel has ``K_b |a/m| >= 2**-R``;
    - ``n`` is the fewest bands reaching ``2**(f-1)``.

    All integer arithmetic on exact exponents: the same on every target. ``None``
    when one band cannot hold even an octave (``W < 1``: the budget leaves no room
    for the resolution) or more than :data:`_FOLD_BANDS_MAX` bands are needed.
    Zero weights (``e is None``) take one band.
    """
    if ratio_exponent is None or min_exponent is None:
        return 1, 1
    width = scale_exponent + ratio_exponent + _FOLD_RESOLUTION_BITS
    if width < 1:
        return None
    span = ratio_exponent - min_exponent + 1  # octaves from 2**(f-1) up to 2**e
    count = max(1, -(-span // width))
    if count > _FOLD_BANDS_MAX:
        return None
    return width, count


def _fold_plan(
    scale_exponent: int, ratio_exponent: int | None, min_exponent: int | None, per_batch: int
) -> tuple[int, int] | str:
    """Return the bands ``(W, n)`` at ``K_0 = 2**k``, or why the call must run dense.

    :func:`_fold_bands`, plus the float64 range every scale must stay in: ``K_0`` and
    the top band's ``K_{n-1} = 2**(k+(n-1)W)`` normal floats, and the smallest batch
    scale ``quantum / (K_{n-1} per_batch)`` too (the close multiplies band 0's batch
    scale down by ``2**-W`` per band, which is exact only while it stays normal).
    Extreme weights break this — ``|a/m|`` near 1e-300 wants ``K`` near the top of
    the float range, and near 1e-302 ``K * per_batch`` overflowed and the values
    silently became zero — and are then the dense fold's to fold. Integer and IEEE
    host arithmetic only: the same decision on every target.
    """
    bands = _fold_bands(scale_exponent, ratio_exponent, min_exponent)
    if bands is None:
        return f"needs more than {_FOLD_BANDS_MAX} octave bands"
    width, count = bands
    top = scale_exponent + (count - 1) * width
    if scale_exponent < -1022 or top > 1023:
        return f"scales 2**{scale_exponent} to 2**{top} leave the float64 range"
    if ENERGY_QUANTUM_MEV / (math.ldexp(1.0, top) * per_batch) < sys.float_info.min:
        return f"the batch scale at 2**{top} would be subnormal"
    return bands


def _fold_stride(n_bands: int) -> int:
    """int64 elements per sub-accumulator for ``n_bands`` bands."""
    return _FOLD_SLOT_STRIDE if n_bands <= 2 else _FOLD_SLOT_STRIDE_WIDE


class _FoldRangeError(Exception):
    """A deposit fold whose scales would leave the float64 normal range: run dense."""


_FOLD_SEED_CHUNK = 256
"""Voxels per thread in the fold's ratio reductions (:func:`_fold_ratio_octave`)."""


@dataclass(frozen=True)
class _RatioSeed:
    """What :func:`_fold_ratio_seed` reads back: where the exact ratio search starts.

    ``ratio_max``/``ratio_min`` are the fast_math quotient's extremes (approximate);
    the mass extremes, over the voxels with mass and a nonzero weight, are exact.
    """

    ratio_max: float
    ratio_min: float
    mass_min: float
    mass_max: float
    weighted: bool


def _fold_ratio_seed(flat: wp.array, voxel_mass: wp.array, device: str) -> _RatioSeed:
    """Launch :func:`~pyradmc.backends.warp.kernels.fold_ratio_seed` and read it back."""
    n_voxels = flat.shape[0]
    big = sys.float_info.max
    extremes = wp.array([0.0, big, big, 0.0], dtype=wp.float64, device=device)
    weighted = wp.zeros(1, dtype=wp.int32, device=device)
    wp.launch(
        kernels.fold_ratio_seed,
        dim=(n_voxels + _FOLD_SEED_CHUNK - 1) // _FOLD_SEED_CHUNK,
        inputs=[flat, voxel_mass, n_voxels, _FOLD_SEED_CHUNK, extremes, weighted],
        device=device,
    )
    ext = extremes.numpy()
    return _RatioSeed(
        float(ext[0]), float(ext[1]), float(ext[2]), float(ext[3]), bool(weighted.numpy()[0])
    )


def _octave_window(mass_min: float, mass_max: float) -> tuple[int, int]:
    """Return the ``k`` range over which ``2**k m`` is a normal float for every mass.

    Masses in ``[mass_min, mass_max]``, both positive: ``2**k m >= 2**-1022`` needs
    ``k >= -1021 - exponent(mass_min)`` and ``2**k m < 2**1023`` holds for
    ``k <= 1023 - exponent(mass_max)`` (``frexp`` exponents); ``2**k`` itself must be
    normal. Within it the octave predicates are exact (no product rounds, none
    overflows), which is what makes the search target-independent.
    """
    _, lo = math.frexp(mass_min)
    _, hi = math.frexp(mass_max)
    return max(-1022, -1021 - lo), min(1023, 1023 - hi)


def _seed_exponent(value: float, k_lo: int, k_hi: int) -> int:
    """Return the octave exponent ``e`` of a seed, clamped so ``2**(e-1)`` and ``2**e`` fit."""
    if math.isfinite(value) and value > 0.0:
        _, e = math.frexp(value)
    else:
        e = k_hi if value > 0.0 else k_lo + 1  # an overflowed quotient, or none at all
    return min(max(e, k_lo + 1), k_hi)


def _fold_ratio_octaves(
    flat: wp.array, voxel_mass: wp.array, device: str
) -> tuple[int, int] | None:
    """Return the exact octaves ``(e, f)`` of the largest and smallest ``|a_v| / m_v``.

    ``max |a_v| / m_v`` lies in ``[2**(e-1), 2**e)`` and ``min`` in ``[2**(f-1),
    2**f)``, over the voxels with mass and a nonzero weight, decided without
    dividing; ``None`` if there is no such voxel (the contraction is zero). The
    fast_math quotients seed the search (:func:`_fold_ratio_seed`); each step then
    asks the device, exactly, where both extremes lie against ``2**e``, ``2**(e-1)``,
    ``2**(f-1)`` and ``2**f`` (:func:`~pyradmc.backends.warp.kernels.fold_ratio_octave`)
    and moves each exponent one octave toward the answer. The steps are monotone, so
    a seed within an ulp of the truth takes one launch and a seed on the wrong side
    of a power of two two, and every seed (any target's quotient) ends on the same
    ``(e, f)``. Ratios outside the window in which the comparisons are exact
    (:func:`_octave_window`, about ``2**+-1000`` for ordinary masses) raise
    :class:`_FoldRangeError`, on which the engine runs the dense fold.
    """
    seed = _fold_ratio_seed(flat, voxel_mass, device)
    if not seed.weighted:
        return None
    k_lo, k_hi = _octave_window(seed.mass_min, seed.mass_max)
    out_of_range = _FoldRangeError(
        "|a/m| over the weighted voxels reaches outside the range in which its octaves "
        "can be decided exactly"
    )
    if k_lo + 1 > k_hi:
        raise out_of_range
    e = _seed_exponent(seed.ratio_max, k_lo, k_hi)
    f = _seed_exponent(seed.ratio_min, k_lo, k_hi)
    n_voxels = flat.shape[0]
    flags = wp.zeros(4, dtype=wp.int32, device=device)
    for _ in range(2 * (k_hi - k_lo) + 2):
        flags.zero_()
        wp.launch(
            kernels.fold_ratio_octave,
            dim=(n_voxels + _FOLD_SEED_CHUNK - 1) // _FOLD_SEED_CHUNK,
            inputs=[
                flat,
                voxel_mass,
                n_voxels,
                _FOLD_SEED_CHUNK,
                math.ldexp(1.0, e),
                math.ldexp(1.0, e - 1),
                math.ldexp(1.0, f),
                math.ldexp(1.0, f - 1),
                flags,
            ],
            device=device,
        )
        above, reached, below, under = (bool(x) for x in flags.numpy())
        settled = True
        if above:  # max >= 2**e
            if e == k_hi:
                raise out_of_range
            e, settled = e + 1, False
        elif not reached:  # max < 2**(e-1)
            if e - 1 == k_lo:
                raise out_of_range
            e, settled = e - 1, False
        if below:  # min < 2**(f-1)
            if f - 1 == k_lo:
                raise out_of_range
            f, settled = f - 1, False
        elif not under:  # min >= 2**f
            if f == k_hi:
                raise out_of_range
            f, settled = f + 1, False
        if settled:
            return e, f
    raise AssertionError("unreachable: the octave search is monotone within its window")


def _fold_coefficients(
    spec: _FoldSpec, weights: wp.array, voxel_mass: wp.array, device: str
) -> tuple[wp.array, wp.array]:
    """Return each scoring voxel's ``K_b a_v / m_v`` and octave band ``b`` on ``device``.

    :func:`~pyradmc.backends.warp.kernels.fold_coefficients` with the spec's band
    floors and scales: powers of two that stay normal against every weighted mass,
    since the floors run from ``2**(e-W)`` down to ``2**(e-(n-1)W) > 2**(f-1)``,
    inside the octave search's exact window.
    """
    n_voxels = weights.shape[0]
    coef = wp.empty(n_voxels, dtype=wp.float64, device=device)
    band = wp.empty(n_voxels, dtype=wp.uint8, device=device)
    wp.launch(
        kernels.fold_coefficients,
        dim=n_voxels,
        inputs=[
            weights,
            voxel_mass,
            spec.scale,
            spec.band_floor,
            math.ldexp(1.0, -spec.band_width),
            math.ldexp(1.0, spec.band_width),
            spec.n_bands,
            coef,
            band,
        ],
        device=device,
    )
    return coef, band


def _log_dense_fallback(reason: str) -> None:
    """Say why a call cannot keep the deposit fold's guarantee and runs the dense fold."""
    logger.warning(
        "deposit fold: %s (a weighted quantum of at most 2**%d energy quanta in every "
        "weighted voxel, within the float64 range); running the dense fold for this call",
        reason,
        _FOLD_RESOLUTION_BITS,
    )


def _fold_beamlet_bytes(lanes: int, stride: int) -> int:
    """Return the device bytes per beamlet of a wide deposit-fold group.

    One sub-accumulator a lane plus the running sums g1/g2. A narrow group's extra
    sub-accumulators total at most :data:`_FOLD_SUBSLOT_TARGET` per lane, which
    :func:`_auto_fold_group_size` charges up front. ``stride`` is the call's
    (:attr:`_FoldSpec.stride`): no default, since a wide fold's is twice a narrow one's.
    """
    return lanes * stride * 8 + 16


def _auto_fold_group_size(
    free_bytes: int,
    n_beamlets: int,
    lanes: int,
    queue_bytes: int,
    stride: int,
) -> int:
    """Largest beamlet group whose deposit-fold accumulators fit the memory budget.

    The fold has no dense map, so a beamlet costs :func:`_fold_beamlet_bytes`
    (48 bytes on one lane at the narrow stride, 80 at the wide one) instead of
    ``(8 lanes + 16) n_voxels``, and there is no :data:`_GROUP_SIZE_CAP`: that cap
    stops dense maps growing past the point where wider launches stop paying, but
    here a wider group costs nothing and fills the chunk (a batch block of ``group *
    per_batch`` histories) where a narrow one launches under-filled. Unknown free
    memory (cpu) takes every beamlet. This is one device's memory fit; the group
    rule then cuts it (:func:`_shard_group_size`).
    """
    if free_bytes <= 0:
        return max(1, n_beamlets)
    budget = max(0, free_bytes - queue_bytes) * _GROUP_MEMORY_FRACTION
    budget -= lanes * _FOLD_SUBSLOT_TARGET * stride * 8
    sized = max(0, int(budget)) // _fold_beamlet_bytes(lanes, stride)
    return max(1, min(sized, n_beamlets))


_FOLD_GROUP_HISTORIES = 10_000_000
"""Default histories a deposit-fold auto group holds at most
(:func:`_shard_group_size`; ``WarpEngine.fold_group_histories`` sets it per engine).

Measured 2026-11-13 on two synthetic problems (7020 and 3060 leaf edges), on one
RTX 4070 Laptop and on one to four Tesla V100 (``docs/decisions.md``, "Contraction
by deposit fold"). A group has a fixed host-side cost of a few milliseconds, so at
1000 histories per edge every extra group costs: one group per device is fastest.
Past roughly 1e7 histories a group, the 7020-edge problem ran 5 % faster in groups
of 4e6 to 9e6 histories at 10 000 per edge and 10 % faster in groups of 1e7 to 2e7
at 100 000 per edge; the 3060-edge problem was flat. Not measured elsewhere."""


def _shard_group_size(
    group: int,
    n_beamlets: int,
    n_devices: int,
    n_histories_per_beamlet: int,
    group_histories: int,
) -> int:
    """Largest group ``<= group`` under the deposit fold's group rule.

    The call is cut into ``max(n_devices, ceil(n_beamlets * n_histories_per_beamlet
    / group_histories))`` groups, rounded up to a multiple of ``n_devices`` so that
    the devices' shares are even: one group per device, and more only once a group
    would hold more than ``group_histories`` histories. At least one beamlet a group.

    Devices pull groups from one shared queue, so one whole-call group (the fold's
    auto fit, :func:`_auto_fold_group_size`) left every device but one idle, and on
    a mixed set the whole call ran on whichever device pulled first: hence at least
    one group per device. A group has a fixed cost, so no more than that until the
    groups are large (:data:`_FOLD_GROUP_HISTORIES`). Group size is bit-inert
    (test-pinned), so this is scheduling only.
    """
    histories = n_beamlets * n_histories_per_beamlet
    n_devices = max(1, n_devices)
    n_groups = max(n_devices, -(-histories // max(1, group_histories)))
    n_groups = -(-n_groups // n_devices) * n_devices
    share = -(-n_beamlets // n_groups)
    return max(1, min(group, share))


_BOOK_BUDGET_BITS = 60
"""A deposit-fold group's unit-weight energy books stay within ``2**60`` quanta.

The per-pass books (:data:`_BOOK`) are int64 sums over one group's histories. With
the dense fold's :data:`_GROUP_SIZE_CAP` gone, a fold group can be the whole call:
7020 leaf edges of 1e6 histories absorbing about 1.3 MeV each book 9.1e18 quanta,
at the int64 limit of 9.2e18. :func:`_book_safe_group_size` bounds the group so that
``group * n_histories_per_beamlet * E_max / quantum`` (every history booking its
source's full energy) is at most ``2**60``, an eighth of the int64 range. The
factor of 8 is for source weights above one (the edge derivatives are not bounded
by one), soft-photon roulette and the dose-to-water factor, which this bound does
not see; realistic books are well below it, since a history does not deposit, or
escape with, more than its own energy on average. At 6 MeV the bound binds only
past 1.9e8 histories per group. An auto-sized group is cut long before that
(:data:`_FOLD_GROUP_HISTORIES`), so the bound acts on an explicit
``beamlet_group_size``, on an engine with a very large ``fold_group_histories``,
and on a single beamlet of more histories than the rule's target."""


def _book_safe_group_size(group: int, n_histories_per_beamlet: int, max_energy: float) -> int:
    """Largest group ``<= group`` whose unit-weight books fit :data:`_BOOK_BUDGET_BITS`.

    At least one beamlet: a single beamlet's ``n_histories_per_beamlet * E_max`` can
    exceed the budget (past 1.9e8 histories at 6 MeV) and cannot be split further;
    its books then keep only the int64 range's remaining headroom, as on every other
    path. Group size is bit-inert (test-pinned), so this is scheduling only.
    """
    per_beamlet = n_histories_per_beamlet * max_energy / ENERGY_QUANTUM_MEV
    if not per_beamlet > 0.0:
        return group
    fits = int(math.ldexp(1.0, _BOOK_BUDGET_BITS) // per_beamlet)
    return max(1, min(group, fits))


_DIJ_ENTRY_BYTES = 24
"""Device bytes per stored Dij entry: int64 row index, float64 dose, float64 sigma."""

_COMPACT_ENTRY_BYTES = 12
"""The same under ``storage="compact"``: int32 row index, float32 dose, float32 sigma."""

_COMPACT_CONVERSION_BYTES = 16
"""Extra bytes per entry of the block being converted: compacted at 24 bytes, its first
field is converted beside it, so a block peaks at 28 before it is down to 12."""

_DEVICE_OUTPUT_FRACTION = 0.9
"""Fraction of the memory free at the start of a device-resident Dij's group loop
that :class:`_DeviceOutputPlan` may fill; the rest absorbs the per-group transients
(compaction offsets, uploads) and the allocator's granularity."""


class _DeviceOutputPlan:
    """The memory plan of a Dij whose blocks stay on the device (``run_dij_device``).

    The auto group size budgets the dense group maps and the queues; on the device
    path the matrix itself accumulates beside them, one compacted block per group,
    and is then concatenated. This plan books that output. ``room`` is
    :data:`_DEVICE_OUTPUT_FRACTION` of the memory free once the dense maps are
    allocated, plus the dense maps themselves: they are released before the
    concatenation, and a smaller group gives part of them back. With ``nnz``
    entries the run needs ``dense + 24 * nnz`` while the blocks accumulate and
    ``32 * nnz`` for the concatenation, which builds the matrix one 8-byte field at
    a time and frees each block's field once copied (a single block is handed over
    without one). Under ``storage="compact"`` those are 12 and 16 bytes an entry, plus
    :data:`_COMPACT_CONVERSION_BYTES` for the block being converted.

    After each group, :meth:`admit` books its block before it is allocated (exact:
    the entry count is known), and :meth:`next_group` projects the matrix from the
    mean entries per column so far. If the dense maps no longer fit beside the
    projection, an auto-sized group shrinks to the largest that does (group size is
    bit-inert); otherwise, or if the concatenation cannot fit, it raises a
    ``MemoryError`` before the next group's transport. Scheduling only: the plan
    changes no stored value.
    """

    def __init__(
        self,
        *,
        device: str,
        free: int,
        dense_per_beamlet: int,
        group: int,
        n_beamlets: int,
        shrinkable: bool,
        storage: DijStorage = "full",
    ) -> None:
        compact = storage == "compact"
        self.entry = _COMPACT_ENTRY_BYTES if compact else _DIJ_ENTRY_BYTES
        self.concat_entry = self.entry + (4 if compact else 8)  # the matrix and one field
        self.conversion = _COMPACT_CONVERSION_BYTES if compact else 0
        self.device = device
        self.free = free
        self.dense_per_beamlet = dense_per_beamlet
        self.group = group
        self.n_beamlets = n_beamlets
        self.shrinkable = shrinkable
        self.dense = dense_per_beamlet * group  # the maps allocated when free was read
        self.room = int(free * _DEVICE_OUTPUT_FRACTION) + self.dense
        self.nnz = 0
        self.columns = 0
        self.blocks = 0

    def admit(self, group: int, nnz: int) -> None:
        """Book a finished group's block of ``nnz`` entries, or raise if it cannot fit."""
        need = self.dense_per_beamlet * self.group + self.entry * (self.nnz + nnz)
        need += self.conversion * nnz
        if need > self.room:
            done = self.columns + group
            projected = self._project(self.nnz + nnz, done)
            raise self._error(projected, need, done, fit=None)
        self.nnz += nnz
        self.columns += group
        self.blocks += 1

    def next_group(self) -> int:
        """Return the group size for the remaining columns, or raise ``MemoryError``."""
        remaining = self.n_beamlets - self.columns
        if remaining == 0 and self.blocks == 1:
            return self.group  # handed over whole, and already admitted
        projected = self._project(self.nnz, self.columns)
        concat = self.concat_entry * projected
        if concat > self.room:
            raise self._error(projected, concat, self.columns, fit=None)
        if remaining == 0:
            return self.group
        per_beamlet = self.dense_per_beamlet
        if self.conversion:
            per_beamlet += self.conversion * -(-self.nnz // max(self.columns, 1))
        fit = (self.room - self.entry * projected) // per_beamlet
        if fit >= self.group:
            return self.group
        if fit >= 1 and self.shrinkable:
            logger.info(
                "run_dij_device: beamlet group %d -> %d so the dense maps fit beside a "
                "projected %.3g GB matrix on %s",
                self.group,
                fit,
                self.entry * projected / 1e9,
                self.device,
            )
            self.group = fit
            return fit
        need = per_beamlet * self.group + self.entry * projected
        raise self._error(projected, need, self.columns, fit=fit if fit >= 1 else None)

    def _project(self, nnz: int, columns: int) -> int:
        """Entries of the whole matrix, at the mean count of the columns so far."""
        rest = self.n_beamlets - columns
        return nnz + -(-nnz * rest // max(columns, 1))

    def _error(self, projected: int, need: int, columns: int, fit: int | None) -> MemoryError:
        per_call = self.room * self.n_beamlets // max(self.concat_entry * projected, 1)
        remaining = self.n_beamlets - columns
        stopped = (
            f" Stopped before transporting the remaining {remaining} beamlets." if remaining else ""
        )
        explicit = (
            f" an explicit beamlet_group_size={fit} or less (None sizes it to fit),"
            if fit is not None
            else ""
        )
        return MemoryError(
            f"run_dij_device cannot keep this Dij on {self.device}: after {columns} of "
            f"{self.n_beamlets} beamlets it is projected at "
            f"{_gb(self.entry * projected)} GB ({projected} entries of "
            f"{self.entry} bytes), and holding and concatenating it on the device "
            f"needs {_gb(need)} GB; it may use {_gb(self.room)} GB "
            f"({_DEVICE_OUTPUT_FRACTION:.0%} of the {self.free / 1e9:.2f} GB free once the "
            f"transport state was allocated, plus the {_gb(self.dense)} GB of dense group "
            f"maps it can release)."
            f"{stopped} Use run_dij, which assembles the matrix in host memory,{explicit} "
            f"a coarser scoring_grid, or fewer beamlets per call (about "
            f"{max(per_call, 1)} fit)."
        )


def _gb(n_bytes: int) -> str:
    """Bytes as GB for a message: two decimals, or two significant digits below 0.1."""
    value = n_bytes / 1e9
    return f"{value:.2f}" if value >= 0.1 else f"{value:.2g}"


def _converted(src, kernel, dtype):
    """Return ``src`` converted elementwise by ``kernel`` into a new ``dtype`` array."""
    n = int(src.shape[0])
    out = wp.empty(n, dtype=dtype, device=src.device)
    if n:
        wp.launch(kernel, dim=n, inputs=[src, out], device=src.device)
    return out


def _concatenate_field(blocks: list[list], field: int, nnz: int, dtype, device: str):
    """Concatenate one field of the per-group device blocks, releasing each as copied.

    ``blocks`` holds each group's ``[indices, dose, sigma]`` in column order; the
    copied entry is set to ``None``, so a block's field is freed as soon as it is in
    the result and the next field's result can reuse its memory.
    """
    out = wp.empty(nnz, dtype=dtype, device=device)
    offset = 0
    for block in blocks:
        src, block[field] = block[field], None
        n = int(src.shape[0])
        if n:
            wp.copy(out, src, dest_offset=offset, count=n)
        offset += n
        del src
    return out


def _index_safe_group_size(group: int, per_batch: int) -> int:
    """Largest group ``<= group`` whose batch block fits ``_MAX_BLOCK_HISTORIES``.

    Group size is bit-inert (test-pinned), so the cap changes no scored value; it
    only keeps the kernels' int32 history index from wrapping.
    """
    return max(1, min(group, _MAX_BLOCK_HISTORIES // max(per_batch, 1)))


def _dense_index_safe_group_size(group: int, n_voxels: int) -> int:
    """Largest group ``<= group`` whose dense maps fit :data:`_MAX_DENSE_ENTRIES`.

    Bit-inert like :func:`_index_safe_group_size`: it only keeps the dense maps'
    int32 index from wrapping. The caller refuses a grid where one column cannot fit.
    """
    return max(1, min(group, _MAX_DENSE_ENTRIES // max(n_voxels, 1)))


def _auto_chunk_size(device: str, queue_factor: int) -> int:
    """Concurrent histories per launch, sized from the device's width and memory.

    Bit-inert like every other scheduling knob, so this is pure policy: enough
    resident work to keep a latency-bound transport busy
    (:data:`_CHUNK_HISTORIES_PER_SM` per SM), capped by
    :data:`_CHUNK_SIZE_CAP` and by what the queues may occupy
    (:data:`_CHUNK_MEMORY_FRACTION` of reported-free memory). A device that
    reports neither width nor free memory — cpu — keeps the historic default.
    """
    d = wp.get_device(device)
    sm_count = int(getattr(d, "sm_count", 0) or 0)
    if not d.is_cuda or sm_count <= 0:
        return _CHUNK_SIZE_FALLBACK
    target = min(_CHUNK_HISTORIES_PER_SM * sm_count, _CHUNK_SIZE_CAP)
    free = _device_free_bytes(device)
    if free > 0:
        affordable = int(free * _CHUNK_MEMORY_FRACTION) // (queue_factor * _QUEUE_BYTES_PER_SLOT)
        target = min(target, affordable)
    return max(1, target)


def _device_free_bytes(device: str) -> int:
    """Return a device's reported free memory; 0 where warp has nothing to report."""
    d = wp.get_device(device)
    if d.is_cuda:
        return int(d.free_memory)
    return 0  # cpu: warp needs psutil to report, and RAM is not the binding budget


def _upload_queue(capacity: int, device: str) -> Queue:
    q = Queue()
    q.kind = wp.zeros(capacity, dtype=wp.int32, device=device)
    q.beamlet = wp.zeros(capacity, dtype=wp.int32, device=device)
    q.primary = wp.zeros(capacity, dtype=wp.int32, device=device)
    q.energy = wp.zeros(capacity, dtype=float, device=device)
    q.weight = wp.zeros(capacity, dtype=float, device=device)
    q.x = wp.zeros(capacity, dtype=float, device=device)
    q.y = wp.zeros(capacity, dtype=float, device=device)
    q.z = wp.zeros(capacity, dtype=float, device=device)
    q.ux = wp.zeros(capacity, dtype=float, device=device)
    q.uy = wp.zeros(capacity, dtype=float, device=device)
    q.uz = wp.zeros(capacity, dtype=float, device=device)
    q.rng = wp.zeros(capacity, dtype=wp.uint32, device=device)
    q.count = wp.zeros(1, dtype=wp.int32, device=device)
    q.capacity = capacity
    return q


@dataclass
class _DijShard:
    """One device's share of a Dij: its sparse blocks and its energy books.

    The books stay in exact int64 quanta so the caller can sum shards without the
    total depending on which device finished first. A block is ``(counts, indices,
    dose, sigma)`` with ``counts`` always on the host (it was read back to size the
    compaction) and the other three host copies, or — for ``run_dij_device`` — the
    compaction's own device arrays.
    """

    blocks: dict[int, tuple[np.ndarray, object, object, object]] = field(default_factory=dict)
    region_sums: dict[int, np.ndarray] = field(default_factory=dict)
    """Per group start, ``(n_regions, group, n_batches)`` region tallies (if requested)."""
    deposited_quanta: int = 0
    escaped_quanta: int = 0
    unscored_quanta: int = 0
    emitted_quanta: int = 0
    emitted_energy: float = 0.0
    fold_abs_quanta_max: int = 0


@dataclass
class _FoldSpec:
    """A deposit-fold contraction's weights, scales and octave bands for one call.

    ``weights`` is the flat float64 weight array on some device (each shard reads it
    there or copies it, as the dense contraction does); ``scale_exponent`` is
    ``log2 K_0`` (:func:`_fold_scale_exponent`, or the guard's rescale),
    ``ratio_exponent`` and ``min_exponent`` the exact octaves ``e`` and ``f`` of the
    largest and smallest ``|a_v| / m_v`` over the weighted voxels (``None`` when no
    voxel with mass is weighted), and ``band_width``/``n_bands`` the bands
    :func:`_fold_bands` derives from the three. Build with :meth:`banded`.
    """

    weights: wp.array
    scale_exponent: int
    ratio_exponent: int | None
    min_exponent: int | None
    band_width: int
    n_bands: int

    @classmethod
    def banded(
        cls,
        weights: wp.array,
        scale_exponent: int,
        ratio_exponent: int | None,
        min_exponent: int | None,
        per_batch: int,
    ) -> _FoldSpec | str:
        """Return the spec at ``K_0 = 2**scale_exponent``, or why not (:func:`_fold_plan`)."""
        plan = _fold_plan(scale_exponent, ratio_exponent, min_exponent, per_batch)
        if isinstance(plan, str):
            return plan
        return cls(weights, scale_exponent, ratio_exponent, min_exponent, *plan)

    def rescaled(self, scale_exponent: int, per_batch: int) -> _FoldSpec | str:
        """Return the same weights at ``K_0 = 2**scale_exponent``, re-banded, or why not."""
        return _FoldSpec.banded(
            self.weights, scale_exponent, self.ratio_exponent, self.min_exponent, per_batch
        )

    def guard_holds(self, quanta_max: int) -> bool:
        """Whether a pass at this scale measuring ``quanta_max`` passed its guard."""
        return _fold_guard_holds(self.scale_exponent, self.ratio_exponent, quanta_max)

    @property
    def scale(self) -> float:
        """``K_0``, band 0's weighted-quanta scale."""
        return math.ldexp(1.0, self.scale_exponent)

    @property
    def ratio_bound(self) -> float:
        """``2**e``: the exact power of two above ``max |a_v| / m_v`` (0 for zero weights)."""
        return 0.0 if self.ratio_exponent is None else math.ldexp(1.0, self.ratio_exponent)

    @property
    def stride(self) -> int:
        """int64 elements per sub-accumulator (:func:`_fold_stride`)."""
        return _fold_stride(self.n_bands)

    @property
    def band_floor(self) -> float:
        """``2**(e-W)``: band 0's lowest ratio (1.0, unused, for one band)."""
        if self.ratio_exponent is None or self.n_bands == 1:
            return 1.0
        return math.ldexp(1.0, self.ratio_exponent - self.band_width)


@dataclass
class _DijRun:
    """Every shard's blocks merged by group start, plus the closed energy books (MeV).

    What ``run_dij`` and ``run_dij_device`` share before they part ways on where
    the matrix is assembled. ``group_starts`` is the ascending order the blocks
    concatenate in; ``devices`` the de-duplicated device list that ran them.
    """

    blocks: dict[int, tuple[np.ndarray, object, object, object]]
    group_starts: list[int]
    devices: list[str]
    grid_shape: tuple[int, int, int]
    provenance: RunProvenance
    energy_emitted: float
    energy_deposited: float
    energy_escaped: float
    energy_unscored: float
    fold_abs_quanta_max: int = 0
    fold_spec: _FoldSpec | None = None
    """The deposit fold a contraction's result came from (scale, bands): set by
    :meth:`WarpEngine.run_beamlet_contraction` on the pass it returns; ``None`` for
    the dense fold and for every Dij."""
    fold_passes: int = 0
    """Transport passes the contraction ran in all, the returned one included."""
    region_tallies: dict[str, RegionTally] | None = None
    voxel_mask: np.ndarray | None = None


class _Ticker(Protocol):
    """Where a Dij shard reports progress: a ``ProgressEmitter`` or a :class:`_CallProgress`."""

    def tick(self, histories: int) -> None:
        """Record that ``histories`` more histories completed."""


class _CallProgress:
    """Progress over a call that may transport its histories more than once (guard reruns).

    One :class:`~pyradmc.progress.ProgressEmitter` serves the whole call, so the
    callback keeps the emitter's promises — serialized, strictly increasing
    ``histories_done``, one ``histories_total`` — across passes. A pass reports to
    :meth:`tick` after :meth:`begin_pass`; only work that stands is forwarded:

    - histories beyond what earlier passes already reported (a rerun covers the same
      histories again, so progress pauses until it passes the first pass's mark);
    - never the tick that would reach the total: that is held until :meth:`finish`,
      which the caller sends once it knows the pass stands, so the total is reached
      exactly once, when the call's result exists.

    ``rate_hz`` of a forwarded tick is therefore the rate of standing work: after a
    rerun's pause it is lower than the transport's.
    """

    def __init__(self, callback: ProgressCallback | None, histories_total: int) -> None:
        self._emitter = ProgressEmitter(callback, histories_total)
        self._total = histories_total
        self._lock = threading.Lock()
        self._pass_done = 0
        self._reported = 0

    def begin_pass(self) -> None:
        """Start counting a (re)run of the call's histories from zero."""
        with self._lock:
            self._pass_done = 0

    def tick(self, histories: int) -> None:
        """Record ``histories`` more of this pass; forward what passes the reported mark."""
        with self._lock:
            self._pass_done += histories
            if self._reported < self._pass_done < self._total:
                self._emitter.tick(self._pass_done - self._reported)
                self._reported = self._pass_done

    def finish(self) -> None:
        """Report the rest once the call's last pass stands, reaching the total once."""
        with self._lock:
            if self._reported < self._total:
                self._emitter.tick(self._total - self._reported)
                self._reported = self._total


@dataclass
class _RegionTallyDevice:
    """A shard's device state for ``region_masks``: voxel lists, scratch and tally.

    ``tally`` is ``(region, local column, batch)`` with ``capacity`` columns per region
    (the shard's widest group; later groups only shrink). Every slot a group uses is
    written once per batch by :func:`region_tally.region_reduce_chunks`, so nothing
    is cleared between groups. Allocated only when regions were requested.
    """

    names: list[str]
    voxels: list  # wp.array(int32) per region
    sizes: list[int]
    lengths: list[int]
    chunks: list[int]
    capacity: int
    n_batches: int
    partial: object  # wp.array(float64), capacity * max(chunks)
    tally: object  # wp.array(float64), n_regions * capacity * n_batches

    @classmethod
    def allocate(
        cls, regions: dict[str, np.ndarray], capacity: int, n_batches: int, device: str
    ) -> _RegionTallyDevice:
        from pyradmc.backends.warp import region_tally

        names = list(regions)
        sizes = [int(regions[n].size) for n in names]
        lengths = [region_tally.region_chunk_length(size) for size in sizes]
        chunks = [-(-size // length) for size, length in zip(sizes, lengths, strict=True)]
        voxels = [
            wp.array(regions[n].astype(np.int32), dtype=wp.int32, device=device) for n in names
        ]
        partial = wp.zeros(capacity * max(chunks), dtype=wp.float64, device=device)
        tally = wp.zeros(len(names) * capacity * n_batches, dtype=wp.float64, device=device)
        return cls(names, voxels, sizes, lengths, chunks, capacity, n_batches, partial, tally)

    def launch(self, edep, voxel_mass, n_voxels, group, batch, nhist, quantum, device, stream):
        """Tally one batch of a group from its quanta map, before the fold consumes it."""
        from pyradmc.backends.warp import region_tally

        for r, (voxels, size, length, n_chunks) in enumerate(
            zip(self.voxels, self.sizes, self.lengths, self.chunks, strict=True)
        ):
            _launch(
                region_tally.region_partial_sums,
                group * n_chunks,
                [
                    edep,
                    voxel_mass,
                    n_voxels,
                    voxels,
                    size,
                    length,
                    n_chunks,
                    nhist,
                    quantum,
                    self.partial,
                ],
                device,
                stream,
            )
            _launch(
                region_tally.region_reduce_chunks,
                group,
                [self.partial, n_chunks, r, self.capacity, self.n_batches, batch, self.tally],
                device,
                stream,
            )

    def read(self, group: int) -> np.ndarray:
        """Copy the group's ``(n_regions, group, n_batches)`` tallies to the host."""
        host = self.tally.numpy().reshape(len(self.names), self.capacity, self.n_batches)
        return host[:, :group, :].copy()


@dataclass
class _LaneResources:
    """One batch lane's private device state.

    A lane transports whole batches independently of its peers, so everything a
    batch's transport writes — queues, RNG slots, the quanta map — is per lane;
    the lane's ``stream`` orders its work and ``staging`` is the pinned element
    its count readbacks go through. The sequential path is lane 0 with no stream.
    ``workspace`` is the pooled :class:`_Workspace` behind the lane; the drain loop
    takes its readback buffers from it.
    """

    stream: object
    staging: object
    queues: list
    slots: object
    edep: object
    workspace: object = None


class _Workspace:
    """One batch lane's transport scratch, kept resident between calls.

    Four queues (two ping-pong pairs), the RNG-slot array, the scalar energy and
    violation counters, and — created on first concurrent use — the lane's stream
    and pinned count-staging element. Pooled per engine and device
    (:meth:`WarpEngine._acquire_workspaces`), so a loop of calls stops paying a
    fresh allocation of every queue column per call.

    Every call refits it *exactly* to its own requirement, growing or shrinking:
    the pool holds what the last call needed, never the largest call so far. A
    steady workload (an optimizer's loop of equal calls) therefore reuses it
    untouched, while an alternating big/small workload reallocates on each change,
    as every call did before the pool existed. Holding the largest-ever size
    instead parked up to 1.7 GB behind tiny calls, and let a Dij's dense group maps
    ride on top of a big run's queues (peak 1.33 -> 2.05 GB, measured). An exact
    fit also makes each queue's ``capacity`` — the kernels' write guard and the
    engine's overflow bound — the one a fresh engine would allocate.

    Contents need no clearing between calls: every generator and every push
    writes all fields of a slot before a count publishes it, the transport reads
    only below the count, every RNG slot is written by its generator before it is
    read, and each counter is zeroed by the call that uses it.
    """

    def __init__(self, device: str) -> None:
        self.device = device
        self.slots_allocated = 0
        # Slots per chunk history the queues were fitted for; the blind drain's
        # grid is one chunk wide (_blind_max_blocks). Scheduling only.
        self.queue_factor = _QUEUE_FACTOR_BASELINE
        self.queues: list = []
        self.slots = None
        self.stream = None
        self.staging = None
        self.fold = None
        self.drain_status = None
        self.drain_host = None
        self.positron_count = None
        self.positron_stream = None
        self._book = None
        self._book_views: dict = {}

    @property
    def nbytes(self) -> int:
        """Per-slot bytes held, in the accounting of :data:`_QUEUE_BYTES_PER_SLOT`.

        The handful of scalar counters is left out, as in the sizing model.
        """
        return self.slots_allocated * _QUEUE_BYTES_PER_SLOT

    def fit(self, capacity: int, queue_factor: int = _QUEUE_FACTOR_BASELINE) -> None:
        """Hold exactly ``capacity`` slots per queue, reallocating only on a change."""
        self.queue_factor = queue_factor
        if capacity != self.slots_allocated:
            # Release before reallocating, so the peak is the new size, not old + new.
            self.queues = []
            self.slots = None
            self.slots_allocated = 0
            self.queues = [_upload_queue(capacity, self.device) for _ in range(4)]
            self.slots = wp.zeros(capacity, dtype=wp.uint32, device=self.device)
            self.slots_allocated = capacity
        for q in self.queues:
            q.capacity = capacity

    def fold_stream(self):
        """Return the stream a concurrent call folds its lanes' batches on (made once)."""
        if self.fold is None:
            self.fold = wp.Stream(self.device)
        return self.fold

    def drain_buffers(self, stream):
        """Return the drain's (device status, pinned host element) pair, made on demand.

        The status array is created on the first blind drain and the pinned element
        on the first one that reads back through a lane stream, like
        :meth:`fold_stream`; neither is tied to :meth:`fit`, so a capacity change
        keeps them. The drain zero-fills the status at its start, so nothing stale
        carries over between drains or calls.
        """
        if self.drain_status is None:
            self.drain_status = wp.zeros(
                kernels.DRAIN_STATUS_SLOTS, dtype=wp.int32, device=self.device
            )
            if stream is not None:
                # Allocated (and zeroed) on the device's default stream, then used
                # on the lane's: wait for the default stream once, as uploads do.
                wp.synchronize_stream(wp.get_stream(self.device))
        if stream is not None and self.drain_host is None:
            self.drain_host = wp.zeros(
                kernels.DRAIN_STATUS_SLOTS, dtype=wp.int32, device="cpu", pinned=True
            )
        return self.drain_status, self.drain_host

    def positron_buffers(self, stream):
        """Return the drain's (positron-list length, positron stream) pair, made on demand.

        Not tied to :meth:`fit`, like :meth:`drain_buffers`; the drain zeroes the
        length before every listing, so nothing stale carries over. The stream is
        ``None`` on the CPU. Its high priority places the few positrons first, so
        that the electrons fill the device around their longest histories.
        """
        if self.positron_count is None:
            self.positron_count = wp.zeros(1, dtype=wp.int32, device=self.device)
            if stream is not None:
                # As in drain_buffers: made on the default stream, used on the lane's.
                wp.synchronize_stream(wp.get_stream(self.device))
        if self.positron_stream is None and wp.get_device(self.device).is_cuda:
            self.positron_stream = wp.Stream(self.device, priority=-1)
        return self.positron_count, self.positron_stream

    def book(self, name: str) -> wp.array:
        """Return the one-element int64 energy counter ``name`` (a view of the book).

        The counters share one array so a call clears them in one memset and reads
        them in one readback instead of one synchronizing ``numpy()`` each. Each
        sits on its own 128-byte line, so the kernels' atomics on different
        counters never share a cache line — the layout the kernels had when
        every counter was its own allocation.
        """
        if self._book is None:
            book = wp.zeros(len(_BOOK) * _BOOK_STRIDE, dtype=wp.int64, device=self.device)
            views = {
                key: book[i * _BOOK_STRIDE : i * _BOOK_STRIDE + 1] for i, key in enumerate(_BOOK)
            }
            # The kernels count majorant violations in an int32; that counter is the
            # low half of a zeroed int64 slot (little-endian on every Warp target),
            # so the readback every pass already makes checks it for free. It only
            # grows and is never cleared per pass; any nonzero value is a violation.
            # The view does not own the memory: ``_book`` keeps it alive.
            views["violations"] = wp.array(
                ptr=book.ptr + _BOOK.index("violations") * _BOOK_STRIDE * 8,
                dtype=wp.int32,
                shape=(1,),
                device=self.device,
            )
            self._book, self._book_views = book, views
        return self._book_views[name]

    def clear_pass_books(self) -> None:
        """Zero the per-pass counters (the first :data:`_BOOK_PER_PASS` of the book)."""
        self.book(_BOOK[0])
        self._book[: _BOOK_PER_PASS * _BOOK_STRIDE].zero_()

    def clear_books(self) -> None:
        """Zero every counter in the book, the violation count included."""
        self.book(_BOOK[0])
        self._book.zero_()

    def read_books(self) -> dict[str, int]:
        """Read every counter back in one transfer (synchronizes the default stream)."""
        self.book(_BOOK[0])
        host = self._book.numpy()
        return {key: int(host[i * _BOOK_STRIDE]) for i, key in enumerate(_BOOK)}

    def lane(self, edep, concurrent: bool) -> _LaneResources:
        """View the workspace as a lane, on its own stream only when lanes overlap."""
        if not concurrent:
            return _LaneResources(
                stream=None,
                staging=None,
                queues=self.queues,
                slots=self.slots,
                edep=edep,
                workspace=self,
            )
        if self.stream is None:
            self.stream = wp.Stream(self.device)
            self.staging = wp.zeros(1, dtype=wp.int32, device="cpu", pinned=True)
            # Made here, on the calling thread, like the lane's own stream.
            self.positron_buffers(self.stream)
        return _LaneResources(
            stream=self.stream,
            staging=self.staging,
            queues=self.queues,
            slots=self.slots,
            edep=edep,
            workspace=self,
        )


_BOOK = (
    "escaped",
    "unscored",
    "deposited",
    "total_q",
    "dep_total",
    "emitted",
    "violations",
    "fold_q_max",
)
"""The counters a workspace keeps in one int64 array. The first
:data:`_BOOK_PER_PASS` are cleared and read once per pass — a batch of ``run``, a
group of ``run_dij`` or of a beamlet contraction. A dense group is capped by memory
and :data:`_GROUP_SIZE_CAP`; a deposit-fold group has no such cap and could be the
whole call, so it is bounded instead to keep its unit-weight books within
``2**_BOOK_BUDGET_BITS`` quanta (:func:`_book_safe_group_size`). The rest accumulate
over the whole call on a device, unguarded, on every path alike (the dense fold
included, and before the deposit fold existed): ``dep_total`` over ``run``'s
histories, and ``emitted`` over ``run``'s or over every beamlet history a Dij shard
ran, at unit weight up to ``n_beamlets * n_per * E_max`` quanta, which passes the
int64 range at e.g. 7020 beamlets of 1e6 histories emitting 1.3 MeV on average (the
lattice and pre-sampled routes do not use it). ``violations`` is the kernels' int32
majorant-violation count, aliased onto its slot (see :meth:`_Workspace.book`), so
the per-pass readback raises on a violation in the pass that made it.
``fold_q_max`` is the deposit fold's largest per-beamlet, per-batch ``sum |q|``
(a maximum, for the overflow guard)."""

_BOOK_PER_PASS = 4

_BOOK_STRIDE = 16
"""int64 elements between counters: 128 bytes, one cache line each."""


@dataclass
class _DeviceState:
    """What one engine keeps resident on one device between calls.

    The tables (per ``(ecut, pcut, e_max, with_gs)``, least recently used evicted
    past :data:`_TABLES_RESIDENT`) and the transport grid are functions of the
    engine's frozen fields plus the key. The scoring geometry and the spectra are
    per-call arguments instead, matched by identity with a strong reference held
    (so the identity cannot be recycled) — safe because their arrays are
    read-only. The idle transport workspaces are what the last call used.
    """

    lock: threading.Lock = field(default_factory=threading.Lock)
    grid: tuple | None = None
    tables: dict = field(default_factory=dict)
    table_arrays: dict = field(default_factory=dict)
    model_tables: dict = field(default_factory=dict)
    scoring: tuple | None = None
    spectra: dict = field(default_factory=dict)
    idle: list = field(default_factory=list)


_SPECTRA_RESIDENT = 8
"""Spectrum tables kept per device; a few hundred bytes each, bounded anyway."""

_TABLES_RESIDENT = 4
"""Table structs kept per device, and array sets of each kind behind them (base
tables, GS grids, one kind per physics model), least recently used evicted. Each GS
grid is about 12 MB of float32 on the device, so an unbounded cache would park one per
ECUT of a sweep; the host cache keeps the flattened tables, so an evicted key costs only
its re-upload."""


def _lru_get(cache: dict, key):
    """Look ``key`` up in an insertion-ordered dict, marking it most recently used."""
    value = cache.pop(key, None)
    if value is not None:
        cache[key] = value
    return value


def _lru_put(cache: dict, key, value, bound: int) -> None:
    """Insert ``key`` as most recently used, evicting the oldest beyond ``bound``."""
    cache[key] = value
    while len(cache) > bound:
        cache.pop(next(iter(cache)))


def _arrays_put(cache: dict, key: tuple, value) -> None:
    """Insert an array set, evicting the oldest *of its kind* (``key[0]``) past the bound.

    Bounded per kind, so that the small tables of the physics models, several per
    struct, cannot push out the GS grid that the resident structs share.
    """
    cache[key] = value
    kind = [k for k in cache if k[0] == key[0]]
    for stale in kind[: max(0, len(kind) - _TABLES_RESIDENT)]:
        del cache[stale]


def _check_majorant(books: dict[str, int]) -> None:
    """Raise if the kernels counted a Woodcock majorant violation (book readback)."""
    if books["violations"] != 0:
        raise RuntimeError(
            "Woodcock majorant violated in the kernel despite table headroom. "
            "The geometry contains material or density the majorant "
            "declaration did not cover."
        )


def _ready_kernels(
    device: str, modules: Sequence[ModuleType], made_kernels: Sequence[wp.Kernel | None]
) -> None:
    """Load and look up every kernel worker threads may launch, on the calling thread.

    Neither step is thread-safe in Warp. Its first lookup of a CUDA kernel inserts
    into a process-wide table without a lock (``wp_cuda_get_kernel`` in ``warp.cu``,
    Warp 1.16.0) that every launch reads: two batch lanes colliding there left a run
    looping for ever in the lookup. After this call the workers only read the table.

    ``modules`` are Python modules whose module-level kernels are all taken, launched
    or not (about 0.05 ms a kernel); ``made_kernels`` are the ones built by a factory,
    which no module attribute names. Constructing a :class:`warp.Launch` is Warp's
    public way to resolve a kernel without running it.
    """
    target = wp.get_device(device)
    block_dim = 1 if target.is_cpu else 256  # wp.launch's own defaults
    for module in modules:
        for kernel in vars(module).values():
            if isinstance(kernel, wp.Kernel):
                wp.Launch(kernel, target, block_dim=block_dim)
    for kernel in made_kernels:
        if kernel is not None:
            wp.Launch(kernel, target, block_dim=block_dim)


def _launch(kernel, dim, inputs, device: str, stream, max_blocks: int = 0) -> None:
    """Launch on the device's current stream, or on an explicit lane stream.

    Warp takes *either* ``device`` or ``stream`` (a stream names its device);
    every launch on a Dij code path routes through here so that a batch lane's
    work is ordered on the lane's stream and nothing leaks onto the default one.
    ``max_blocks`` caps the CUDA grid (Warp's grid-stride loop covers the rest of
    ``dim``); 0 is Warp's default of one thread per index.
    """
    if stream is None:
        wp.launch(kernel, dim=dim, inputs=inputs, device=device, max_blocks=max_blocks)
    else:
        wp.launch(kernel, dim=dim, inputs=inputs, stream=stream, max_blocks=max_blocks)


# -- per-group reductions of a Dij-family call -----------------------------------------
#
# ``run_dij``/``run_dij_device`` (dense columns, truncated), the dense contraction and
# the deposit fold transport identically and differ only in how a beamlet group's
# batches are reduced. Each reduction is one pair of classes: a call-level one
# (immutable, shared by the shards' threads) that sizes the groups and opens a
# shard-level one, which owns that shard's buffers, closes each batch and turns a
# finished group into its block. ``_reduction_for`` is the one place that tells the
# three apart.


class _ShardReduction:
    """One shard's reduction of its beamlet groups; made by :meth:`_Reduction.open_shard`.

    Used on the shard's host thread in this order: ``column`` and ``si`` are set when
    it is made, before any transport buffer; :meth:`dense_entries` sizes the shard's
    ``s1``/``s2`` and :meth:`allocate` runs once after them; then per group
    :meth:`begin_group`, :meth:`close_batch` once per batch in batch order (from the
    lane threads, on the fold stream, when lanes overlap) and :meth:`finish_group`
    once the lanes have joined. A device-resident Dij may then ask for narrower
    groups (:meth:`next_group_size`); :meth:`release_maps` and :meth:`allocate` rebuild
    the maps for them.
    """

    column: int
    """int64 entries per beamlet in a lane's quanta map."""
    si: GridInfo
    """The scoring struct the transport scores through."""
    ticks_per_batch: bool = False
    """Progress ticks once per batch of a group (``block_histories``) rather than once
    per finished group."""

    def dense_entries(self, max_group: int) -> int:
        """Entries of the shard's dense running sums ``s1``/``s2``."""
        raise NotImplementedError

    def allocate(
        self,
        counters: _Workspace,
        *,
        s1: wp.array,
        s2: wp.array,
        total_q: wp.array,
        max_group: int,
        n_chunks: int,
        voxel_chunk: int,
    ) -> None:
        """Allocate the group-invariant buffers, sized for the widest group."""
        raise NotImplementedError

    def plan_output(self, *, lanes: int, max_group: int, n_beamlets: int) -> None:
        """Book the output that accumulates on the device, once the maps are allocated."""

    def next_group_size(self, max_group: int) -> int:
        """Group size for the groups still to come (at most ``max_group``), or raise."""
        return max_group

    def release_maps(self) -> None:
        """Drop the dense group maps, ahead of allocating narrower ones."""

    def begin_group(self, group: int) -> None:
        """Clear the running sums a group of ``group`` beamlets uses."""
        raise NotImplementedError

    def close_batch(self, edep: wp.array, group: int, stream, batch: int) -> None:
        """Fold one batch's quanta map into the running sums; consumes ``edep``."""
        raise NotImplementedError

    def finish_group(
        self, group_start: int, group: int, counters: _Workspace, shard: _DijShard
    ) -> tuple[tuple[object, ...], dict[str, int]]:
        """Return the group's block and its books (one readback; majorant checked).

        ``shard`` takes what a group yields beside its block (a Dij's region tallies).
        """
        raise NotImplementedError


class _Reduction:
    """A call's per-group reduction: how its groups are sized, and each shard's reducer.

    The base sizes as the dense paths do: groups capped by memory and
    :data:`_GROUP_SIZE_CAP` (:func:`_auto_group_size`), nothing beyond.
    """

    def fit_group_size(
        self, free: int, *, n_beamlets: int, n_voxels: int, lanes: int, queue_bytes: int
    ) -> int:
        """Largest auto group one device's free memory holds."""
        return _auto_group_size(free, n_voxels, n_beamlets, lanes, queue_bytes)

    def share_group_size(
        self,
        group: int,
        n_beamlets: int,
        n_devices: int,
        n_histories_per_beamlet: int,
        group_histories: int,
    ) -> int:
        """Cut an auto group by the reduction's own group rule (the dense paths: none)."""
        return group

    def bound_group_size(
        self, group: int, *, n_histories_per_beamlet: int, max_energy: float, n_voxels: int
    ) -> int:
        """Bound any group, auto-sized or explicit, by what the reduction can hold.

        The dense paths: the int32 index of a ``group * n_voxels`` map
        (:func:`_dense_index_safe_group_size`).
        """
        return _dense_index_safe_group_size(group, n_voxels)

    def open_shard(
        self,
        device: str,
        *,
        scoring: ScoringGeometry,
        si: GridInfo,
        voxel_mass: wp.array,
        max_group: int,
        per_batch: int,
        n_batches: int,
    ) -> _ShardReduction:
        """Return this reduction's state for one shard on ``device``."""
        raise NotImplementedError


@dataclass(frozen=True, eq=False)  # holds arrays: identity, not values
class _DijReduction(_Reduction):
    """The Dij: dense per-column dose mean and sigma, truncated and compacted per group."""

    truncation: float
    device_blocks: bool
    """Leave each block's indices/dose/sigma on the device (``run_dij_device``)."""
    truncation_mode: TruncationMode = "hard"
    seed: int = 0
    """The run's seed; the stochastic truncation draws from its own stream of it."""
    group_size_auto: bool = False
    """Whether later groups may shrink to fit a device-resident matrix."""
    regions: dict[str, np.ndarray] | None = None
    """Voxel indices per region to tally (``region_masks``)."""
    stored_voxels: np.ndarray | None = None
    """Boolean mask of the voxels a column stores (``voxel_mask``)."""
    storage: DijStorage = "full"

    def open_shard(
        self,
        device: str,
        *,
        scoring: ScoringGeometry,
        si: GridInfo,
        voxel_mass: wp.array,
        max_group: int,
        per_batch: int,
        n_batches: int,
    ) -> _ShardReduction:
        return _DijShardReduction(self, device, scoring, si, voxel_mass, per_batch, n_batches)


class _DijShardReduction(_ShardReduction):
    """A shard's dense Dij columns: ``s1``/``s2`` over ``group * n_voxels``."""

    def __init__(
        self,
        call: _DijReduction,
        device: str,
        scoring: ScoringGeometry,
        si: GridInfo,
        voxel_mass: wp.array,
        per_batch: int,
        n_batches: int,
    ) -> None:
        self.call = call
        self.region_dev: _RegionTallyDevice | None = None
        self.output_plan: _DeviceOutputPlan | None = None
        self.mask_dev = None
        if call.stored_voxels is not None:
            self.mask_dev = wp.array(
                call.stored_voxels.ravel().astype(np.uint8), dtype=wp.uint8, device=device
            )
        self.device = device
        self.n_voxels = scoring.n_voxels
        self.si = si
        self.column = self.n_voxels
        self.voxel_mass = voxel_mass
        self.per_batch = per_batch
        self.n_batches = n_batches

    def dense_entries(self, max_group: int) -> int:
        return max_group * self.n_voxels

    def allocate(
        self,
        counters: _Workspace,
        *,
        s1: wp.array,
        s2: wp.array,
        total_q: wp.array,
        max_group: int,
        n_chunks: int,
        voxel_chunk: int,
    ) -> None:
        self.s1, self.s2, self.total_q = s1, s2, total_q
        self.n_chunks, self.voxel_chunk = n_chunks, voxel_chunk
        self.col_max = wp.zeros(max_group, dtype=wp.float64, device=self.device)
        self.chunk_counts = wp.zeros(max_group * n_chunks, dtype=wp.int32, device=self.device)
        if self.call.regions is not None and self.region_dev is None:
            # Sized at the widest group, which later groups only shrink from. None on
            # the default path, where closing a batch launches nothing extra.
            self.region_dev = _RegionTallyDevice.allocate(
                self.call.regions, max_group, self.n_batches, self.device
            )

    def plan_output(self, *, lanes: int, max_group: int, n_beamlets: int) -> None:
        # A device-resident Dij books its output against the memory left once the
        # transport state is allocated (synchronized first, so the allocator has
        # returned what earlier work freed). Unknown free memory (cpu): no plan.
        if not self.call.device_blocks:
            return
        wp.synchronize_device(self.device)
        free = _device_free_bytes(self.device)
        if free > 0:
            self.output_plan = _DeviceOutputPlan(
                device=self.device,
                free=free,
                dense_per_beamlet=(8 * lanes + 16) * self.n_voxels,
                group=max_group,
                n_beamlets=n_beamlets,
                shrinkable=self.call.group_size_auto,
                storage=self.call.storage,
            )

    def next_group_size(self, max_group: int) -> int:
        return max_group if self.output_plan is None else self.output_plan.next_group()

    def release_maps(self) -> None:
        self.s1 = self.s2 = self.col_max = self.chunk_counts = None

    def begin_group(self, group: int) -> None:
        # The dense maps are allocated at max_group, so zero_() would charge a
        # trailing short group the full group's clear; every dense launch is
        # dimensioned from ``group``, so the tail beyond it is never read.
        span = group * self.column
        wp.launch(kernels.fill_float64, dim=span, inputs=[self.s1, 0.0], device=self.device)
        wp.launch(kernels.fill_float64, dim=span, inputs=[self.s2, 0.0], device=self.device)

    def close_batch(self, edep: wp.array, group: int, stream, batch: int) -> None:
        if self.region_dev is not None:
            # First, on the same stream: the fold below resets every entry it consumes.
            self.region_dev.launch(
                edep,
                self.voxel_mass,
                self.n_voxels,
                group,
                batch,
                float(self.per_batch),
                float(ENERGY_QUANTUM_MEV),
                self.device,
                stream,
            )
        _launch(
            kernels.accumulate_dij_batch,
            group * self.n_voxels,
            [
                edep,
                self.voxel_mass,
                self.n_voxels,
                float(self.per_batch),
                float(ENERGY_QUANTUM_MEV),
                self.s1,
                self.s2,
                self.total_q,
            ],
            self.device,
            stream,
        )

    def finish_group(
        self, group_start: int, group: int, counters: _Workspace, shard: _DijShard
    ) -> tuple[tuple[object, ...], dict[str, int]]:
        device = self.device
        n_voxels = self.n_voxels
        n_chunks, voxel_chunk = self.n_chunks, self.voxel_chunk
        # Turn the group's accumulated sums into per-column dose mean and sigma,
        # in place: each thread reads s1[tid]/s2[tid] and writes only its own
        # element, so aliasing the outputs onto the inputs is safe and saves two
        # dense group * n_voxels float64 maps. Only these read back, never a
        # per-batch buffer.
        wp.launch(
            kernels.finalize_run,
            dim=group * n_voxels,
            inputs=[self.s1, self.s2, self.n_batches, self.s1, self.s2],
            device=device,
        )
        mean_dev, sigma_dev = self.s1, self.s2
        if self.region_dev is not None:
            # Every tally launch precedes this on the default stream, or on the fold
            # stream the shard synchronized before this reduction.
            shard.region_sums[group_start] = self.region_dev.read(group)
        # One readback for the group's books (per group, so no int64 sum spans
        # more than it did); it synchronizes the default stream.
        books = counters.read_books()
        _check_majorant(books)

        # The roulette's own stream (DIJ_ROULETTE_SALT), as on the host assembler.
        roulette_seed = self.call.seed ^ DIJ_ROULETTE_SALT
        # Truncate + compact each column on the device; only the surviving sparse
        # CSC entries read back, never the dense per-column dose maps. col_max is
        # a maximum and the keep test uses the same float64 threshold product as
        # DijAssembler.add_block, so the hard mode is byte-identical to host
        # truncation on these maps (the stochastic mode draws its own uniforms and
        # agrees with the host only statistically). Each column's sweep is split
        # over ``n_chunks`` threads (a
        # single thread per column left the GPU essentially idle through the
        # dominant phase of the Dij); determinism survives because the maximum is
        # order-independent and each chunk writes from the exclusive prefix of the
        # chunks before it *in its own column*, so rows stay ascending.
        self.col_max.zero_()
        wp.launch(
            kernels.column_max,
            dim=group * n_voxels,
            inputs=[mean_dev, n_voxels, self.col_max],
            device=device,
        )
        if self.mask_dev is not None:
            # After the maximum, so the threshold is the unmasked column's; a zero
            # entry is dropped by both modes' keep test.
            wp.launch(
                dij_output.clear_unmasked,
                dim=group * n_voxels,
                inputs=[mean_dev, n_voxels, self.mask_dev],
                device=device,
            )
        if self.call.truncation_mode == "stochastic":
            # Russian roulette on the tail (sparsify module): the same tiling and
            # threshold, the roulette's uniform keyed on the *global* column
            # (group_start + local), so both passes and every grouping agree.
            wp.launch(
                sparsify.count_kept_per_chunk_stochastic,
                dim=group * n_chunks,
                inputs=[
                    mean_dev,
                    sigma_dev,
                    n_voxels,
                    n_chunks,
                    voxel_chunk,
                    float(self.call.truncation),
                    self.col_max,
                    group_start,
                    roulette_seed,
                    self.chunk_counts,
                ],
                device=device,
            )
        else:
            wp.launch(
                kernels.count_kept_per_chunk,
                dim=group * n_chunks,
                inputs=[
                    mean_dev,
                    n_voxels,
                    n_chunks,
                    voxel_chunk,
                    float(self.call.truncation),
                    self.col_max,
                    self.chunk_counts,
                ],
                device=device,
            )
        per_chunk = self.chunk_counts.numpy()[: group * n_chunks].reshape(group, n_chunks)
        counts = per_chunk.sum(axis=1).astype(np.int32)
        column_base = np.zeros(group, dtype=np.int64)
        np.cumsum(counts[:-1], out=column_base[1:])  # exclusive prefix over columns
        within_column = np.zeros((group, n_chunks), dtype=np.int64)
        np.cumsum(per_chunk[:, :-1], axis=1, out=within_column[:, 1:])  # ... and within one
        chunk_base = (column_base[:, None] + within_column).reshape(-1).astype(np.int32)
        nnz = int(counts.sum())
        if self.output_plan is not None:
            self.output_plan.admit(group, nnz)  # raises before allocating a block that cannot fit
        out_indices = wp.zeros(nnz, dtype=wp.int64, device=device)
        out_dose = wp.zeros(nnz, dtype=wp.float64, device=device)
        out_sigma = wp.zeros(nnz, dtype=wp.float64, device=device)
        chunk_base_dev = wp.array(chunk_base, dtype=wp.int32, device=device)
        if self.call.truncation_mode == "stochastic":
            wp.launch(
                sparsify.compact_column_chunked_stochastic,
                dim=group * n_chunks,
                inputs=[
                    mean_dev,
                    sigma_dev,
                    n_voxels,
                    n_chunks,
                    voxel_chunk,
                    float(self.call.truncation),
                    self.col_max,
                    group_start,
                    roulette_seed,
                    chunk_base_dev,
                    out_indices,
                    out_dose,
                    out_sigma,
                ],
                device=device,
            )
        else:
            wp.launch(
                kernels.compact_column_chunked,
                dim=group * n_chunks,
                inputs=[
                    mean_dev,
                    sigma_dev,
                    n_voxels,
                    n_chunks,
                    voxel_chunk,
                    float(self.call.truncation),
                    self.col_max,
                    chunk_base_dev,
                    out_indices,
                    out_dose,
                    out_sigma,
                ],
                device=device,
            )
        if self.call.storage == "compact":
            # One field at a time, each released once converted (rebinding drops
            # the wide array), so a block peaks at 28 bytes an entry.
            out_indices = _converted(out_indices, dij_output.to_int32, wp.int32)
            out_dose = _converted(out_dose, dij_output.to_float32, wp.float32)
            out_sigma = _converted(out_sigma, dij_output.to_float32, wp.float32)
        if self.call.device_blocks:
            # run_dij_device: the compaction buffers are fresh per group, so they
            # are the block itself — handed over without a readback or a copy.
            return (counts, out_indices, out_dose, out_sigma), books
        # ``numpy()`` is a fresh host array for a CUDA device. On a cpu device it is a
        # view that keeps the compaction buffer alive, and that buffer is fresh per
        # group and written by nothing after this. Either way the block is the sparse
        # result itself, and copying it again only costs time and a second matrix of
        # host memory.
        return (counts, out_indices.numpy(), out_dose.numpy(), out_sigma.numpy()), books


class _ContractionShardReduction(_ShardReduction):
    """A shard's contraction: per-column running sums ``g1``/``g2``, no dense map.

    A group's block is ``(values, sigma)``, the per-column mean and sigma formed on
    the host (the BatchedDoseScorer estimator), with no truncation.
    """

    device: str
    n_batches: int
    g1: wp.array
    g2: wp.array

    def dense_entries(self, max_group: int) -> int:
        return 1  # a placeholder: the contraction keeps no dense dose map

    def begin_group(self, group: int) -> None:
        for sums in (self.g1, self.g2):
            wp.launch(kernels.fill_float64, dim=group, inputs=[sums, 0.0], device=self.device)

    def finish_group(
        self, group_start: int, group: int, counters: _Workspace, shard: _DijShard
    ) -> tuple[tuple[object, ...], dict[str, int]]:
        # Same books as the Dij path, read in one transfer (it synchronizes the
        # default stream).
        books = counters.read_books()
        _check_majorant(books)
        n_batches = self.n_batches
        g1 = self.g1.numpy()[:group].astype(np.float64)
        g2 = self.g2.numpy()[:group].astype(np.float64)
        mean = g1 / n_batches
        if n_batches == 1:
            sigma = np.zeros_like(mean)
        else:
            var = np.maximum(0.0, g2 / n_batches - mean**2) * n_batches / (n_batches - 1)
            sigma = np.sqrt(var / n_batches)
        return (mean, sigma), books


@dataclass(frozen=True, eq=False)  # holds arrays: identity, not values
class _DenseContraction(_Reduction):
    """The dense contraction (``fold="dense"``): each batch's dense quanta map, weighted.

    Per (column, chunk) partials, then per column in chunk order: a fixed float64
    order on the shard's device.
    """

    weights: np.ndarray | wp.array
    """Voxel weights in the scoring-grid shape, or flat on some device."""

    def open_shard(
        self,
        device: str,
        *,
        scoring: ScoringGeometry,
        si: GridInfo,
        voxel_mass: wp.array,
        max_group: int,
        per_batch: int,
        n_batches: int,
    ) -> _ShardReduction:
        return _DenseContractionShard(self, device, scoring, si, voxel_mass, per_batch, n_batches)


class _DenseContractionShard(_ContractionShardReduction):
    """A shard's dense contraction: the dense quanta map, contracted batch by batch."""

    def __init__(
        self,
        call: _DenseContraction,
        device: str,
        scoring: ScoringGeometry,
        si: GridInfo,
        voxel_mass: wp.array,
        per_batch: int,
        n_batches: int,
    ) -> None:
        self.weights_in = call.weights
        self.device = device
        self.n_voxels = scoring.n_voxels
        self.si = si
        self.column = self.n_voxels
        self.voxel_mass = voxel_mass
        self.per_batch = per_batch
        self.n_batches = n_batches

    def allocate(
        self,
        counters: _Workspace,
        *,
        s1: wp.array,
        s2: wp.array,
        total_q: wp.array,
        max_group: int,
        n_chunks: int,
        voxel_chunk: int,
    ) -> None:
        device = self.device
        contraction = self.weights_in
        if isinstance(contraction, wp.array):
            # Validated flat by device_voxel_weights; read where it lies, or copied
            # device to device for a shard elsewhere. Never written.
            same = contraction.device == wp.get_device(device)
            self.weights = contraction if same else wp.clone(contraction, device=device)
        else:
            self.weights = wp.array(
                np.asarray(contraction, dtype=np.float64).reshape(self.n_voxels),
                dtype=wp.float64,
                device=device,
            )
        self.partial = wp.zeros(max_group * n_chunks, dtype=wp.float64, device=device)
        self.g1 = wp.zeros(max_group, dtype=wp.float64, device=device)
        self.g2 = wp.zeros(max_group, dtype=wp.float64, device=device)
        self.n_chunks, self.voxel_chunk = n_chunks, voxel_chunk
        self.total_q = total_q

    def close_batch(self, edep: wp.array, group: int, stream, batch: int) -> None:
        # Both launches go on the fold stream, so the lanes' batch-ordered folds keep
        # the contraction's float64 order fixed as well.
        _launch(
            kernels.contract_dij_batch,
            group * self.n_chunks,
            [
                edep,
                self.voxel_mass,
                self.weights,
                self.n_voxels,
                self.n_chunks,
                self.voxel_chunk,
                float(self.per_batch),
                float(ENERGY_QUANTUM_MEV),
                self.partial,
                self.total_q,
            ],
            self.device,
            stream,
        )
        _launch(
            kernels.close_contraction_batch,
            group,
            [self.partial, self.n_chunks, self.g1, self.g2],
            self.device,
            stream,
        )


@dataclass(frozen=True, eq=False)  # holds arrays: identity, not values
class _DepositFold(_Reduction):
    """The deposit fold: deposits weighted into per-beamlet int64 accumulators.

    A beamlet costs its sub-accumulators rather than a dense column, so the auto
    group has no :data:`_GROUP_SIZE_CAP` (:func:`_auto_fold_group_size`); it is cut
    to one group per device, and further past the engine's ``fold_group_histories``
    (:func:`_shard_group_size`), and bounded by what its int64
    energy books hold at unit weight (:func:`_book_safe_group_size`).
    """

    spec: _FoldSpec

    def fit_group_size(
        self, free: int, *, n_beamlets: int, n_voxels: int, lanes: int, queue_bytes: int
    ) -> int:
        return _auto_fold_group_size(free, n_beamlets, lanes, queue_bytes, self.spec.stride)

    def share_group_size(
        self,
        group: int,
        n_beamlets: int,
        n_devices: int,
        n_histories_per_beamlet: int,
        group_histories: int,
    ) -> int:
        return _shard_group_size(
            group, n_beamlets, n_devices, n_histories_per_beamlet, group_histories
        )

    def bound_group_size(
        self, group: int, *, n_histories_per_beamlet: int, max_energy: float, n_voxels: int
    ) -> int:
        return _book_safe_group_size(group, n_histories_per_beamlet, max_energy)

    def open_shard(
        self,
        device: str,
        *,
        scoring: ScoringGeometry,
        si: GridInfo,
        voxel_mass: wp.array,
        max_group: int,
        per_batch: int,
        n_batches: int,
    ) -> _ShardReduction:
        return _DepositFoldShard(
            self.spec, device, scoring, voxel_mass, max_group, per_batch, n_batches
        )


class _DepositFoldShard(_ContractionShardReduction):
    """A shard's deposit fold: the lanes' quanta maps are the beamlets' accumulators.

    The transport scores through a fold scoring struct (:func:`_fold_scoring_info`)
    whose coefficients are formed on this shard's device when it is opened, and each
    batch closes with :func:`~pyradmc.backends.warp.kernels.close_fold_batch` into
    ``g1``/``g2`` with the per-history value of one band-0 weighted quantum,
    ``batch_scale = quantum / (K_0 per_batch)``, stepping down ``2**-W`` per band.
    A fold group may be the whole call, so progress ticks once per batch: after a
    fold batch only its close (one launch, a thread per beamlet) remains, so a tick
    there is not early.
    """

    ticks_per_batch = True

    def __init__(
        self,
        spec: _FoldSpec,
        device: str,
        scoring: ScoringGeometry,
        voxel_mass: wp.array,
        max_group: int,
        per_batch: int,
        n_batches: int,
    ) -> None:
        self.spec = spec
        self.device = device
        self.n_batches = n_batches
        self.batch_scale = float(ENERGY_QUANTUM_MEV) / (spec.scale * float(per_batch))
        self.step_down = math.ldexp(1.0, -spec.band_width)
        self.n_sub = _fold_subslots(max_group)
        self.column = self.n_sub * spec.stride
        same = spec.weights.device == wp.get_device(device)
        weights_dev = spec.weights if same else wp.clone(spec.weights, device=device)
        coef, band = _fold_coefficients(spec, weights_dev, voxel_mass, device)
        self.si = _fold_scoring_info(scoring, coef, band, device, self.n_sub, spec.stride)

    def allocate(
        self,
        counters: _Workspace,
        *,
        s1: wp.array,
        s2: wp.array,
        total_q: wp.array,
        max_group: int,
        n_chunks: int,
        voxel_chunk: int,
    ) -> None:
        self.g1 = wp.zeros(max_group, dtype=wp.float64, device=self.device)
        self.g2 = wp.zeros(max_group, dtype=wp.float64, device=self.device)
        self.abs_quanta_max = counters.book("fold_q_max")
        self.total_q = total_q

    def close_batch(self, edep: wp.array, group: int, stream, batch: int) -> None:
        spec = self.spec
        _launch(
            kernels.close_fold_batch,
            group,
            [
                edep,
                self.n_sub,
                spec.stride,
                spec.n_bands,
                float(self.batch_scale),
                float(self.step_down),
                self.g1,
                self.g2,
                self.total_q,
                self.abs_quanta_max,
            ],
            self.device,
            stream,
        )


def _reduction_for(
    contraction: np.ndarray | wp.array | _FoldSpec | None,
    *,
    truncation: float,
    device_blocks: bool,
    **dij_options: Any,
) -> _Reduction:
    """Return the reduction a Dij-family call's ``contraction`` asks for.

    ``None`` is the Dij (``truncation``, ``device_blocks`` and ``dij_options``, the
    other fields of :class:`_DijReduction`, apply to it alone), a
    :class:`_FoldSpec` the deposit fold, voxel weights the dense contraction.
    """
    if contraction is None:
        return _DijReduction(truncation, device_blocks, **dij_options)
    if isinstance(contraction, _FoldSpec):
        return _DepositFold(contraction)
    return _DenseContraction(contraction)


def _open_shard_maps(
    reducer: _ShardReduction,
    workspaces: list,
    lanes: int,
    max_group: int,
    n_voxels: int,
    total_q: wp.array,
    device: str,
) -> list[_LaneResources]:
    """Allocate a shard's group maps for groups of up to ``max_group`` beamlets.

    Each lane's int64 quanta map (returned as the lane's resources) and, handed to
    ``reducer``, the dense float64 running sums and the reduction's own buffers. A
    contraction keeps no dense dose map: its running sums are per column.

    Truncation runs one thread per (column, chunk) rather than one per column; the
    layout is scheduling only and the output is independent of it. Sized from the
    widest group and this device's SM count, so the launch fills the card: the chunk
    count a group needs falls as the group widens. A trailing short group reuses this
    layout — it launches proportionally fewer threads for proportionally less work,
    at unchanged per-thread cost. The dense contraction reduces per (column, chunk) on
    the same layout.
    """
    lane_resources = [
        ws.lane(wp.zeros(max_group * reducer.column, dtype=wp.int64, device=device), lanes > 1)
        for ws in workspaces
    ]
    dense = reducer.dense_entries(max_group)
    s1 = wp.zeros(dense, dtype=wp.float64, device=device)
    s2 = wp.zeros(dense, dtype=wp.float64, device=device)
    n_chunks, voxel_chunk = kernels.truncation_chunk_layout(
        n_voxels, max_group, int(getattr(wp.get_device(device), "sm_count", 0) or 0)
    )
    reducer.allocate(
        workspaces[0],
        s1=s1,
        s2=s2,
        total_q=total_q,
        max_group=max_group,
        n_chunks=n_chunks,
        voxel_chunk=voxel_chunk,
    )
    return lane_resources


_DRAIN_FIRST_BLOCK = 4
"""Blind rounds before the first count readback when no drain has been seen yet.

Measured 2026-10-22 on 6 MV-class photon chunks in water: a drain needs 3-5 rounds
(primary photons, their electrons, then bremsstrahlung and delta-ray generations
of a few hundred and a few dozen particles). Overshooting by a round costs four
near-empty launches; undershooting costs a readback."""

_DRAIN_FOLLOW_UP_BLOCK = 2
"""Blind rounds per block after the first came back non-empty: the tail is short."""

_DRAIN_MAX_BLOCK = 32
"""Cap on the adaptive block, so one pathological drain cannot set a huge one."""

_DRAIN_THREADS_PER_SM = 2048
"""Threads per SM a blind launch's grid is floored at.

Deliberately at or above every current architecture's resident-thread ceiling
(2048 on most; Ada caps at 1536), so the floor never leaves an SM idle."""

_WARP_BLOCK_DIM = 256
"""Warp's default CUDA block size, which every engine launch uses (``wp.launch``
without ``block_dim``); the blind grid is counted in these blocks."""


def _blind_max_blocks(device: str, capacity: int, queue_factor: int) -> int:
    """CUDA grid of a blind drain launch, which spans the whole queue capacity.

    A blind round is launched at ``capacity`` so that no count readback is needed,
    but a queue rarely holds more than about a chunk. One thread per capacity slot
    would schedule ``queue_factor`` times more blocks than the work needs; instead
    the grid is one chunk wide (at least enough threads to fill every SM), and
    Warp's grid-stride loop walks the remaining slots, where the kernels' count
    guard returns at once. A queue holding more than a chunk is still drained in
    full — its threads take a second slot each. Scheduling only: which thread
    transports a particle never changes its history (``slots[tid]`` is scratch
    for the particle's own stream). 0 (Warp's default) on cpu.
    """
    d = wp.get_device(device)
    if not d.is_cuda:
        return 0
    chunk_blocks = -(-max(1, capacity // max(1, queue_factor)) // _WARP_BLOCK_DIM)
    sm_count = int(getattr(d, "sm_count", 0) or 0)
    floor_blocks = sm_count * _DRAIN_THREADS_PER_SM // _WARP_BLOCK_DIM
    return max(1, chunk_blocks, floor_blocks)


class _DrainState:
    """Mutable drain-schedule state an engine carries across runs.

    ``last_rounds`` is the number of rounds the latest blind drain on each device
    needed — the adaptive schedule's next first block. The drain's readback buffers
    live in the lane's :class:`_Workspace` (:meth:`_Workspace.drain_buffers`).
    """

    def __init__(self) -> None:
        self.last_rounds: dict[str, int] = {}


class _HostAhead:
    """Host pre-sampling one chunk ahead of the device.

    The pre-sampled route used to sample chunk ``k + 1`` only after chunk ``k``'s
    drain had come back, so the device idled while the host sampled: 23 to 64 % of
    a VHEE spot run's wall time (docs/decisions.md, 2026-12-04). :meth:`fetch`
    samples the next chunk while the current one drains (the drain's
    ``while_draining`` hook), and :meth:`take` hands it over. Bit-inert: a chunk's
    columns are a pure function of ``(seed, offset, n)``, the source is called for
    the same chunks in the same order on the same thread, and only *when* changes.
    An error in the early call is kept and raised where the call used to be.
    """

    def __init__(self, sample: Callable[[int, int], Any]) -> None:
        self._sample = sample
        self._key: tuple[int, int] | None = None
        self._value: Any = None
        self._error: BaseException | None = None

    def fetch(self, offset: int, n: int) -> None:
        """Sample ``n`` histories at ``offset`` now, for a later :meth:`take`."""
        self._key = (offset, n)
        try:
            self._value, self._error = self._sample(offset, n), None
        except Exception as exc:  # re-raised by take(), where the call used to be
            self._value, self._error = None, exc

    def take(self, offset: int, n: int) -> Any:
        """Return the columns for ``(offset, n)``: the fetched ones, else sampled now."""
        if self._key != (offset, n):
            self._key, self._value, self._error = None, None, None
            return self._sample(offset, n)
        value, error = self._value, self._error
        self._key, self._value, self._error = None, None, None
        if error is not None:
            raise error
        return value


def _join_pieces(
    pieces: list[tuple[dict, np.ndarray, np.ndarray, np.ndarray]], columns: tuple[str, ...]
) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray]:
    """Concatenate per-beamlet slices into one chunk's ``(columns, kinds, keys, tags)``."""
    if len(pieces) == 1:
        return pieces[0]
    return (
        {name: np.concatenate([p[0][name] for p in pieces]) for name in columns},
        np.concatenate([p[1] for p in pieces]),
        np.concatenate([p[2] for p in pieces]),
        np.concatenate([p[3] for p in pieces]),
    )


_UPLOAD_FLOATS = ("energy", "x", "y", "z", "ux", "uy", "uz", "weight")
"""The float columns of a pre-sampled record the queues are seeded from."""


def _balanced_chunk(total: int, chunk: int) -> int:
    """Chunk size that cuts ``total`` into the fewest pieces of at most ``chunk``, evenly.

    Scheduling only (bit-inert). The pre-sampled route overlaps sampling one chunk
    with draining the one before; a ragged split (a full chunk, then a sliver)
    would leave the sliver's short drain to hide the next full chunk's sampling.
    """
    parts = -(-total // max(1, chunk))
    return -(-total // max(1, parts))


class _PresampledPlan:
    """One Dij group's pre-sampled primaries, cut into chunks across its beamlets.

    Chunk ``k`` of batch ``b`` holds histories ``[k * size, (k + 1) * size)`` of the
    batch's block, in beamlet order (beamlet ``local``, history ``i`` at
    ``local * per_batch + i``), so a chunk may span beamlets. Each beamlet batch is
    sampled once, when the first chunk that needs it is built, and its emitted
    energy added to its batch's sum in beamlet order. :meth:`ahead_of` is the
    drain hook that builds the next chunk, crossing into batch ``b + 1`` when the
    caller runs batches ``0 .. batches_in_order - 1`` in order with this plan.
    """

    def __init__(
        self,
        source,
        seed: int,
        group_start: int,
        group: int,
        n_per: int,
        per_batch: int,
        correlated: bool,
        chunk: int,
        batches_in_order: int,
    ) -> None:
        self._source = source
        self._seed = seed
        self._group_start = group_start
        self._n_per = n_per
        self._per_batch = per_batch
        self._correlated = correlated
        self._total = group * per_batch
        self._size = _balanced_chunk(self._total, chunk)
        self.n_chunks = -(-self._total // self._size)
        self._batches = batches_in_order
        self.emitted: dict[int, float] = {}
        self._cached: tuple | None = None
        self._ahead = _HostAhead(self._build)

    def take(self, batch: int, k: int) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray]:
        """Return chunk ``k`` of ``batch``: ``(columns, particle_type, keys, tags)``."""
        return self._ahead.take(batch, k)

    def ahead_of(self, batch: int, k: int) -> Callable[[], None] | None:
        """Return the drain hook of chunk ``k`` of ``batch``, which builds the next chunk."""
        if k + 1 < self.n_chunks:
            nxt = (batch, k + 1)
        elif batch + 1 < self._batches:
            nxt = (batch + 1, 0)
        else:
            return None
        return lambda: self._ahead.fetch(*nxt)

    def _beamlet(self, batch: int, local: int) -> tuple:
        cached = self._cached
        if cached is not None and cached[0] == batch and cached[1] == local:
            return cached[2:]
        beamlet = self._group_start + local
        per = self._per_batch
        offset = (0 if self._correlated else beamlet * self._n_per) + batch * per
        cols = self._source.sample_beamlet_batch(self._seed, offset, per, beamlet)
        # A Dij has no primary_kind: an unset kind (code 0) is a photon.
        pt = resolve_unset_kinds(cols["particle_type"], "photon")
        # A source positron brings 2 m_e c^2 of rest mass (see the run path).
        latent = np.where(pt == 3, 2.0 * ELECTRON_MASS_MEV, 0.0)
        self.emitted[batch] = self.emitted.get(batch, 0.0) + float(
            np.sum(cols["weight"].astype(np.float64) * (cols["energy"].astype(np.float64) + latent))
        )
        key = (offset + np.arange(per, dtype=np.int64)).astype(np.int32)
        tag = np.full(per, local, dtype=np.int32)
        self._cached = (batch, local, cols, pt, key, tag)
        return cols, pt, key, tag

    def _build(self, batch: int, k: int) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray]:
        start = k * self._size
        end = min(start + self._size, self._total)
        pieces = []
        t = start
        while t < end:
            local, i0 = divmod(t, self._per_batch)
            i1 = min(self._per_batch, i0 + end - t)
            cols, pt, key, tag = self._beamlet(batch, local)
            sub = slice(i0, i1)
            pieces.append(
                ({name: cols[name][sub] for name in _UPLOAD_FLOATS}, pt[sub], key[sub], tag[sub])
            )
            t += i1 - i0
        return _join_pieces(pieces, _UPLOAD_FLOATS)


def _queue_count(q: Queue, stream=None, staging=None) -> int:
    """Read a queue's count back to the host.

    Without a stream this is the plain (default-stream) readback. On a lane
    stream, ``numpy()`` would sync only the *default* stream and could read a
    count the lane has not finished writing, so the value goes through a pinned
    staging element copied and synchronized on the lane's own stream.
    """
    if stream is None:
        count = int(q.count.numpy()[0])
    else:
        wp.copy(staging, q.count, stream=stream)
        wp.synchronize_stream(stream)
        count = int(staging.numpy()[0])
    if count > q.capacity:
        raise RuntimeError(
            f"particle queue overflow: {count} > capacity {q.capacity}. "
            "Lower chunk_size or raise queue_factor on the WarpEngine."
        )
    return count


def _reset_count(q: Queue, device: str, stream=None) -> None:
    if stream is None:
        q.count.zero_()
    else:
        _launch(kernels.fill_int32, 1, [q.count, 0], device, stream)


def _lepton_launches(positron_model: int) -> tuple[int, ...]:
    """Return the lepton selections one drain round launches, electrons first."""
    if kernels.splits_positrons(positron_model):
        return kernels.LEPTONS_ELECTRONS, kernels.LEPTONS_POSITRONS
    return (kernels.LEPTONS_BOTH,)


def _exact_segments(source: object) -> bool:
    """Return whether ``source`` is an exact segmented fan of exact spectral fans.

    The in-kernel route's condition: a subclass of the source or of any fan may
    override what a history means, so it keeps the host pre-sampling route.
    """
    return type(source) is SegmentedFanSource and all(
        type(fan) is SpectralBeamSource for fan in source.fans
    )


def _set_count(q: Queue, value: int, device: str, stream=None) -> None:
    if stream is None:
        wp.copy(q.count, wp.array(np.array([value], dtype=np.int32), device=device))
    else:
        _launch(kernels.fill_int32, 1, [q.count, value], device, stream)


@dataclass(frozen=True)
class WarpEngine:
    """Dual-target production engine over a voxel grid.

    The engine keeps its device state resident between calls, per device: the
    cross-section tables (per ``(ecut, pcut, e_max, with_gs)``, the four most
    recently used), the voxel maps and field, the last scoring geometry and recent
    spectra (by identity), and one transport workspace (queues, RNG slots,
    counters) per batch lane, refitted exactly to each call by ``run`` and
    ``run_dij`` alike. A loop of equal calls — a plan optimization — therefore pays
    the uploads and allocations once. This is bitwise inert (test-pinned against
    fresh engines), and so is the one piece of call history it keeps besides: the
    deposit fold's settled scale per kind of contraction, a start guess every call
    verifies (:meth:`_settle_fold`). The engine-level keys are frozen fields, so treat ``grid``,
    ``cross_sections`` and ``magnetic_field`` as immutable (a mutated array is not
    re-uploaded — build a new engine); the per-call scoring grid and spectrum are
    matched by identity, and their arrays are read-only for that reason.

    **Device memory stays held between calls** while the engine lives: the tables
    and voxel maps, plus the queues the *last* call needed — about 0.9 GB after a
    full-width ``run`` on a 36-SM card at the auto chunk size, times its
    ``concurrent_batches`` lanes; a smaller call shrinks it again. Call
    :meth:`release_device_memory` to hand it all back. The dense dose maps are not
    kept: their size is the scoring grid's (or, for a Dij, budgeted from free
    memory), so they are allocated per call as before.

    Parameters
    ----------
    grid, cross_sections
        As in the reference engine.
    device
        Warp device string: ``"cpu"`` or ``"cuda:N"``.
    chunk_size
        Histories transported concurrently. Statistically and bit-wise inert
        (test-pinned); it only trades memory against launch count. Default
        ``None`` auto-sizes it per device from the SM count and reported-free
        memory (:func:`_auto_chunk_size`); an explicit integer is used as given.
        The transport is latency-bound, so this is the knob that decides how much
        independent work is resident: measured on a 36-SM 4070, the historic
        fixed 32768 ran a 6 MV open field at **0.55x** the auto size's throughput.
    queue_factor
        Queue slots per chunk history, each of the four transport queues.
        Bit-inert like ``chunk_size`` as long as nothing overflows (test-pinned);
        an overflow raises rather than dropping secondaries. Default ``None``
        derives it per run from the run's energy ceiling and ECUT
        (:func:`_auto_queue_factor`): 25 % over the peak occupancy measured on
        showers contained in water, never below the historic 16, and the capacity
        never sized for fewer than 256 histories. Photon beams and clinical
        electron beams keep 16; a 200 MeV electron beam takes 39 (it queues about
        31 particles per history, all of the primaries' delta rays and the
        electrons of their bremsstrahlung photons at once). With the auto chunk
        size a larger factor shrinks the chunk within the same memory budget. An
        explicit integer is used as given, capacity exactly ``chunk * factor``.
    magnetic_field
        Static magnetic field the charged particles are bent by; ``None`` is the
        field-free world; an explicit zero field reproduces it byte for byte on
        each device. World data like ``grid``: uploaded once per device next to
        the density and material maps, and a gridded map must cover the transport
        grid (checked at construction).
    exterior_air
        Where charged particles may take long exact-helix steps under a uniform field
        (:mod:`pyradmc.geometry.exterior`). The default derives the map from ``grid`` when a
        run can use it; ``None`` is the explicit way to the current stepping; a map is used
        as given, and refused if derived from another grid. Uploaded with the voxel maps;
        inert without a uniform non-zero field or without usable exterior air. An engine
        that uses it warns once, at construction: a named approximation (AGENTS.md section 8).
    drain_rounds
        Advanced; leave at the default unless profiling says otherwise. How the
        photon/electron queues are drained between chunks — bit-inert
        scheduling, like ``chunk_size`` (test-pinned). ``0`` is the host-sized
        schedule: every launch is sized from a count read back to the host, one
        synchronization per launch. ``k >= 1`` is the blind schedule: rounds are
        launched at queue capacity (the kernels guard against the device-side
        count) and the counts read back once per ``k`` rounds, issuing further
        blocks until both queues are empty — the end check, never ``k``, decides
        termination. Default ``None``: blind with ``k`` adapted to the round count
        the previous drain on the device needed on CUDA, where each readback idles
        the GPU for a host round trip; host-sized on cpu, where a readback is a
        plain memory read and a capacity-wide launch would loop over every slot.
    fold_group_histories
        Advanced. Histories an auto-sized group of the deposit fold
        (``run_beamlet_contraction(fold="deposit")``) holds at most: the call runs
        one group per device, and more only once a group would exceed this
        (:func:`_shard_group_size`). Bit-inert scheduling, like ``chunk_size``
        (test-pinned). The default is :data:`_FOLD_GROUP_HISTORIES`, measured on two
        machines; an explicit ``beamlet_group_size`` on the call overrides the rule.
    """

    grid: VoxelGrid
    cross_sections: CrossSectionSource
    device: str = "cpu"
    chunk_size: int | None = None
    queue_factor: int | None = None
    magnetic_field: MagneticField | None = None
    drain_rounds: int | None = None
    exterior_air: ExteriorAirChoice = EXTERIOR_AUTO
    air_gap: AirGap | None = None
    fold_group_histories: int = _FOLD_GROUP_HISTORIES
    _exterior: ExteriorAirMap | None = field(default=None, init=False, repr=False, compare=False)
    _auto_chunk: dict = field(default_factory=dict, init=False, repr=False, compare=False)
    _drain: _DrainState = field(default_factory=_DrainState, init=False, repr=False, compare=False)
    # Host-table cache: build_tables flattens the source by looping the Python query
    # API over every grid node — seconds of fixed overhead for a tabulated source —
    # while its result is frozen after construction, so one build per
    # (ecut, pcut, e_max) serves every run and every device shard. Only the host
    # flatten is cached here; the device upload is cached per device in _resident.
    # The lock keeps concurrent Dij shards (one host thread per device) from
    # building the same key twice.
    _table_cache: dict = field(default_factory=dict, init=False, repr=False, compare=False)
    _table_cache_lock: threading.Lock = field(
        default_factory=threading.Lock, init=False, repr=False, compare=False
    )
    # Device-resident state, one _DeviceState per device string (see the class
    # docstring); the lock guards only the dict, each state carries its own.
    _resident: dict = field(default_factory=dict, init=False, repr=False, compare=False)
    _resident_lock: threading.Lock = field(
        default_factory=threading.Lock, init=False, repr=False, compare=False
    )
    _default_scoring: dict = field(default_factory=dict, init=False, repr=False, compare=False)
    # The deposit fold's settled headroom (bits below the a-priori scale) per kind of
    # call (_fold_memory_key): only the next call's start guess, which that call
    # verifies (see _settle_fold), so bitwise inert like the rest of the engine's state.
    _fold_headroom: dict = field(default_factory=dict, init=False, repr=False, compare=False)
    _fold_headroom_lock: threading.Lock = field(
        default_factory=threading.Lock, init=False, repr=False, compare=False
    )
    # Widened compiled tables (pyradmc.backends.extension): one sibling engine per
    # widened top, which owns its own tables and device state, and, on a sibling,
    # the note its results record.
    _extensions: dict = field(default_factory=dict, init=False, repr=False, compare=False)
    _extension_lock: threading.Lock = field(
        default_factory=threading.Lock, init=False, repr=False, compare=False
    )
    _extension_note: str | None = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        """Refuse a negative drain block, a field map missing the grid, a foreign map."""
        if isinstance(self.exterior_air, ExteriorAirMap) and not self.exterior_air.matches(
            self.grid
        ):
            raise ValueError("the exterior-air map was derived from another grid")
        if self.fold_group_histories < 1:
            raise ValueError(
                f"fold_group_histories must be at least 1, got {self.fold_group_histories}"
            )
        if self.drain_rounds is not None and self.drain_rounds < 0:
            raise ValueError(f"drain_rounds must be None or >= 0, got {self.drain_rounds}")
        if self.air_gap is not None:
            check_air_gap(self.air_gap, self.grid, self.cross_sections)
        if self.magnetic_field is not None and not self.magnetic_field.covers(self.grid):
            raise ValueError(
                "the magnetic field map does not cover the transport grid: "
                f"field extent {self.magnetic_field.origin} to "
                f"{self.magnetic_field.upper_corner} cm, grid {self.grid.origin} to "
                f"{self.grid.upper_corner} cm"
            )
        resolved = resolve_exterior_air(self.exterior_air, self.grid, self.magnetic_field)
        object.__setattr__(self, "_exterior", resolved)
        if resolved is not None:
            # __post_init__ <- generated __init__ <- the caller who built this engine.
            warn_exterior_air(stacklevel=3)

    def _world(self) -> tuple[str, ...]:
        """Return the world data this engine holds, for :func:`resolve_physics`."""
        return ("air_gap",) if self.air_gap is not None else ()

    def _matching(
        self, requested: MatchingVoxelTolerance, max_energy_mev: float, kinds: frozenset[str]
    ) -> tuple[float | None, str]:
        """Resolve a run's ``matching_voxel_tolerance``, as the reference engine does.

        :func:`~pyradmc.transport.electron.resolve_matching_voxel_tolerance` with the
        run's configuration and this engine's field, read from the world exactly as
        the reference reads it (the test the field kernel is chosen by, not the
        choice itself); logged once at INFO. The result picks the electron kernel.
        """
        matching = resolve_matching_voxel_tolerance(
            requested,
            max_energy_mev=max_energy_mev,
            primary_kinds=kinds,
            field=field_is_nonzero(self.magnetic_field),
        )
        logger.info("matching-voxel tolerance: %s (%s)", matching[0], matching[1])
        return matching

    def _provenance(
        self,
        seed: int,
        pcut: float,
        ecut: float,
        msc_model: str,
        step_energy_fraction: float,
        deposit_resolution_cm: float | None,
        physics: ResolvedPhysics,
        matching: tuple[float | None, str],
        devices: Sequence[str] | None = None,
    ) -> RunProvenance:
        """Record the configuration this run actually used.

        ``devices`` is the Dij sharding set: a matrix assembled across several cards
        did not come from one device, and recording only ``self.device`` would claim
        a reproducibility that does not hold. The joined string says what ran.
        ``matching`` is the resolved matching-voxel tolerance and its reason
        (:meth:`_matching`).
        """
        return RunProvenance(
            version=__version__,
            backend="warp",
            device="+".join(devices) if devices else self.device,
            seed=seed,
            pcut_mev=pcut,
            ecut_mev=ecut,
            msc_model=msc_model,
            step_energy_fraction=step_energy_fraction,
            cross_sections=self.cross_sections.provenance,
            deposit_resolution_cm=deposit_resolution_cm,
            matching_voxel_tolerance=matching[0],
            matching_voxel_reason=matching[1],
            magnetic_field=(
                None if self.magnetic_field is None else self.magnetic_field.provenance
            ),
            exterior_air=None if self._exterior is None else self._exterior.provenance,
            air_gap=None if self.air_gap is None else self.air_gap.provenance,
            physics=physics,
            cross_section_extension=self._extension_note,
        )

    def _chunk_histories(self, device: str | None = None, queue_factor: int | None = None) -> int:
        """Resolve ``chunk_size``, auto-sizing per device when it was left unset.

        Memoized per device string and queue factor: a ``devices=[...]`` Dij sizes
        each shard from the device that will run it, so a mixed set does not
        inherit one card's width, and a run whose queues need more slots per
        history gets a smaller chunk within the same memory budget. Bit-inert, so
        shards may legitimately differ here. ``queue_factor`` is the run's
        effective factor (:class:`_QueueSizing`); ``None`` takes the explicit
        field, else the historic :data:`_QUEUE_FACTOR_BASELINE`.
        """
        if self.chunk_size is not None:
            return self.chunk_size
        if queue_factor is None:
            queue_factor = (
                self.queue_factor if self.queue_factor is not None else _QUEUE_FACTOR_BASELINE
            )
        key = (device or self.device, queue_factor)
        cached = self._auto_chunk.get(key)
        if cached is None:
            cached = _auto_chunk_size(key[0], queue_factor)
            self._auto_chunk[key] = cached
        return int(cached)

    def _queue_sizing(self, energy_mev: float, ecut_mev: float) -> _QueueSizing:
        """Return a run's queue rule: the explicit factor, or the auto one."""
        return _QueueSizing.resolve(self.queue_factor, energy_mev, ecut_mev)

    # -- device-resident state ----------------------------------------------------

    def release_device_memory(self) -> None:
        """Drop every device array this engine keeps between calls, on every device.

        Use it to hand the card to something else between phases of work: an engine
        otherwise holds its tables, voxel maps and the last call's queues for as
        long as it lives. Results are unaffected — the next call re-uploads and
        reallocates what it needs, bit-identically. Host-side caches (the flattened cross-section
        tables, the Goudsmit-Saunderson grid) are kept: they cost seconds to
        rebuild and no device memory. Not for use while a call on this engine is
        running on another thread. The engines this one runs widened tables on
        (:mod:`pyradmc.backends.extension`) release theirs too.
        """
        with self._resident_lock:
            self._resident.clear()
        with self._extension_lock:
            siblings = list(self._extensions.values())
        for sibling in siblings:
            sibling.release_device_memory()

    def _state(self, device: str) -> _DeviceState:
        with self._resident_lock:
            state = self._resident.get(device)
            if state is None:
                state = _DeviceState()
                self._resident[device] = state
            return state

    def _scoring_geometry(self, scoring_grid: ScoringGeometry | None) -> ScoringGeometry:
        """Resolve a call's scoring geometry; the transport-grid default is built once."""
        if scoring_grid is not None:
            return scoring_grid
        default = self._default_scoring.get("grid")
        if default is None:
            default = ScoringGrid.for_grid(self.grid)
            self._default_scoring["grid"] = default
        return default

    def _upload_scoring(self, scoring: ScoringGeometry, device: str):
        """Return scoring metadata and voxel masses on ``device``, kept for the last one.

        Keyed by identity with the geometry itself held, so the key cannot be
        recycled by a new object at the same address; one entry, because a loop
        scores on one geometry and a dense mass map per entry is not free.
        """
        state = self._state(device)
        with state.lock:
            cached = state.scoring
            if cached is not None and cached[0] is scoring:
                return cached[1], cached[2]
            state.scoring = None  # release the previous map before uploading this one
            si = _scoring_info(scoring, device)
            voxel_mass = wp.array(
                scoring.voxel_mass.reshape(scoring.n_voxels), dtype=wp.float64, device=device
            )
            state.scoring = (scoring, si, voxel_mass)
            return si, voxel_mass

    def _spectral_tables(self, spectrum, device: str):
        """Return the spectrum's float32 inversion tables on ``device``, by identity."""
        state = self._state(device)
        with state.lock:
            cached = state.spectra.get(id(spectrum))
            if cached is not None and cached[0] is spectrum:
                return cached[1]
            tables = (
                wp.array(spectrum.edges.astype(np.float32), dtype=float, device=device),
                wp.array(spectrum.cdf.astype(np.float32), dtype=float, device=device),
            )
            if len(state.spectra) >= _SPECTRA_RESIDENT:
                state.spectra.pop(next(iter(state.spectra)))
            state.spectra[id(spectrum)] = (spectrum, tables)
            return tables

    def _acquire_workspaces(
        self, device: str, n: int, capacity: int, queue_factor: int = _QUEUE_FACTOR_BASELINE
    ) -> list[_Workspace]:
        """Take ``n`` transport workspaces fitted to exactly ``capacity`` slots per queue.

        Idle workspaces are reused and refitted (see :class:`_Workspace`), any idle
        surplus beyond ``n`` is released before anything is allocated, and fresh ones
        make up a shortfall. The pool therefore never holds more than the last
        successful call used, and an acquirer may count every idle byte as free
        (each is either released or reused for its own queues). The caller
        hands them back with :meth:`_release_workspaces` on success only: after an
        exception a lane stream may still be writing into them, so they are left
        to the garbage collector instead of being reused.
        """
        state = self._state(device)
        with state.lock:
            # Dropping the idle list releases the surplus here, before anything below
            # allocates.
            taken, state.idle = state.idle[:n], []
        for ws in taken:
            ws.fit(capacity, queue_factor)
        while len(taken) < n:
            ws = _Workspace(device)
            ws.fit(capacity, queue_factor)
            taken.append(ws)
        return taken

    def _release_workspaces(self, device: str, workspaces: list[_Workspace]) -> None:
        state = self._state(device)
        with state.lock:
            state.idle.extend(workspaces)

    def _idle_workspace_bytes(self, device: str) -> int:
        state = self._state(device)
        with state.lock:
            return sum(ws.nbytes for ws in state.idle)

    def run(
        self,
        source: Source,
        n_histories: int,
        n_batches: int,
        seed: int,
        pcut: float = PCUT_MEV,
        ecut: float = ECUT_MEV,
        transport_electrons: bool = True,
        primary_kind: str = "photon",
        scoring_grid: ScoringGeometry | None = None,
        scoring_mode: str = "dose_to_medium",
        step_energy_fraction: float | None = None,
        deposit_resolution_cm: float | None = None,
        matching_voxel_tolerance: MatchingVoxelTolerance = MATCHING_VOXEL_TOLERANCE,
        msc_model: str = "gs",
        progress: ProgressCallback | None = None,
        concurrent_batches: int = 1,
        physics: PhysicsOptions | str = "auto",
    ) -> TransportResult:
        """Transport ``n_histories`` primaries; same contract as the reference engine.

        See :meth:`pyradmc.backends.ref.engine.ReferenceEngine.run` for parameter
        semantics — the two signatures are deliberately identical (``scoring_grid``
        included: the scoring geometry deposits accumulate on — a rectilinear
        :class:`~pyradmc.scoring.grid.ScoringGrid`, default the transport grid, or a
        :class:`~pyradmc.scoring.cylinder.CylindricalScoringGrid` for a pencil-beam
        kernel — with off-geometry deposits booked to ``energy_unscored``; and ``scoring_mode``:
        dose-to-water weights each deposit in-kernel by the stopping-power ratio
        from the flattened tables while the books stay physical; ``progress``: one
        tick per completed batch, the identical cadence to the reference engine —
        see :mod:`pyradmc.progress`). ``primary_kind`` (``"photon"`` or
        ``"electron"``, validated on every route) is, as on the reference engine,
        the kind of every primary whose ``Primary.kind`` the source leaves unset,
        and the physics, the energy ceiling and the matching-voxel ``"auto"`` are
        resolved from the kinds that gives
        (:func:`~pyradmc.physics_options.run_primary_kinds`). A source with an
        in-kernel generator is generated on-device: the built-in mono beams from
        analytic parameters (all of one ``primary_kind``) and, in a photon run, the
        exact :class:`~pyradmc.geometry.source.SpectralBeamSource` type (alone or
        behind a transmission mask) and the exact segmented plan from their uploaded
        tables. Any other source (a phase space, a beam *subclass*, a mixture, a
        user :class:`~pyradmc.geometry.source.Source`, or, in an electron run, a
        spectral source, whose generators emit photons only, or a source with a
        ``warp_sampler`` that does not declare its ``particle_kinds``) is transported by
        host-sampling each chunk via ``sample_batch`` and seeding the photon and
        electron queues by the per-record kind: an explicit kind is transported as
        itself, an unset one (upload code 0) as ``primary_kind``; ``energy_emitted``
        is booked from the sampled records.

        ``concurrent_batches`` overlaps whole statistical batches on independent
        CUDA streams, with private queues, RNG slots, and fixed-point dose maps.
        The float64 batch-dose fold remains serialized in batch order, so changing
        the lane count is bitwise inert on one device. CPU accepts the same option
        but runs sequentially. Each lane requires another queue set and dose map;
        memory use therefore grows approximately linearly with the lane count.

        ``msc_model`` selects the multiple-scattering law exactly as in the
        reference loop (see
        :func:`pyradmc.transport.electron.electron_steps`): ``"gs"`` — the
        shipped default — samples Goudsmit-Saunderson deflections from an
        eagerly precomputed table grid (built host-side on the first GS run
        for this ``(ecut, e_max)``, persisted to the user cache, uploaded once
        per device and kept resident) and does not apply the Gaussian-validity angular cap; the
        ``"gaussian"`` hinge survives as the paired-comparison test
        instrument. ``step_energy_fraction=None`` resolves to the selected
        model's validated fraction.

        ``matching_voxel_tolerance`` sets the matching-voxel rule exactly as on the
        reference engine: ``"auto"`` (default) is resolved once per run, before any
        launch, by :func:`~pyradmc.transport.electron.resolve_matching_voxel_tolerance`
        (0.05 for electron and positron primaries at or below the high-energy
        threshold without a nonzero field, ``None`` otherwise); ``None`` leaves the
        rule off, every hinge chord cut at the first face it reaches; a tolerance
        ``>= 0`` lets a chord cross a face uncut into a voxel of the same material
        whose density is within that fraction of the substep's
        (:data:`~pyradmc.transport.electron.MATCHING_VOXEL_TOLERANCE`; 0 is identical
        voxels only); negative values and other strings are refused. The rule is
        compiled only into an electron kernel of its own, which a resolved tolerance
        selects; a default run is therefore bit for bit the run with the resolved
        value given explicitly.

        ``physics`` selects the physics model per process exactly as on the
        reference engine: ``"auto"`` (default, the certified path) or a
        :class:`~pyradmc.physics_options.PhysicsOptions`. It is resolved once,
        before any launch, from ``source.max_energy`` and the kinds the run
        starts; the choice is logged at INFO, recorded in the provenance, and
        travels as model codes on the ``Tables`` struct, by which the engine
        launches the electron kernel compiled for those models
        (:func:`~pyradmc.backends.warp.kernels.make_electron_kernel`; the first
        run under a non-default model compiles its kernel). A model the kernels
        have no code for is refused here.
        """
        check_launch_domain(self.cross_sections, source.max_energy)
        if n_histories < 1:
            raise ValueError(f"need at least one history, got {n_histories}")
        if concurrent_batches < 1:
            raise ValueError(f"need at least one lane, got concurrent_batches={concurrent_batches}")
        if n_histories % n_batches != 0:
            raise ValueError(
                f"n_histories={n_histories} not divisible by n_batches={n_batches}; "
                "unequal batches would weight batch means inconsistently"
            )
        from pyradmc.backends.warp.presolve import DevicePhaseSpace

        # Validated on every route, as on the reference: it is the kind of every
        # primary the source leaves unset, whichever route generates it.
        if primary_kind not in ("photon", "electron"):
            raise ValueError(f"unknown primary_kind {primary_kind!r}")
        # Exact type, not isinstance: a subclass may override emit/sample_batch, and
        # the built-in generator would silently bypass the override; a subclass keeps
        # the host pre-sampling route (test-pinned, for every built-in generator).
        in_kernel = type(source) in (PencilBeamSource, ParallelBeamSource)
        is_device_ps = isinstance(source, DevicePhaseSpace)
        # The spectral and segmented generators below emit photons only, while the
        # sources' emit leaves the kind to primary_kind: an electron run of one of
        # them takes the host route, where an unset kind becomes primary_kind.
        photon_run = primary_kind == "photon"
        is_spectral = photon_run and type(source) is SpectralBeamSource
        is_spectral_mask = (
            photon_run
            and type(source) is TransmissionMaskSource
            and type(source.inner) is SpectralBeamSource
        )
        # A segmented plan: exact plan, segments and fan types (an override of any
        # of them, or of any segment's fan, keeps the host route).
        is_segment_plan = (
            photon_run and type(source) is SegmentedPlanSource and _exact_segments(source.segments)
        )
        if is_device_ps and source.device != self.device:
            raise ValueError(
                f"the device pre-solve buffer is on {source.device!r} but this engine "
                f"runs on {self.device!r}; pre-solve on the engine's device"
            )
        if in_kernel:
            kind = PHOTON if primary_kind == "photon" else ELECTRON

        dose_to_water = 1 if validate_scoring_mode(scoring_mode, transport_electrons) else 0
        msc_model_gs = _validate_msc_model(msc_model)
        if step_energy_fraction is None:
            step_energy_fraction = default_step_energy_fraction(msc_model)
        if deposit_resolution_cm is not None and deposit_resolution_cm <= 0.0:
            raise ValueError(f"deposit resolution must be positive, got {deposit_resolution_cm}")
        # One float travels to the kernels; non-positive is the single-midpoint
        # sentinel, matching pyradmc.transport.electron.substep_pieces.
        deposit_resolution = 0.0 if deposit_resolution_cm is None else deposit_resolution_cm
        check_matching_voxel_tolerance(matching_voxel_tolerance)
        # An unset Primary.kind is primary_kind on every route, as on the reference:
        # the in-kernel mono beams generate it, the host route resolves upload code
        # 0 to it (resolve_unset_kinds), and the photon-only generators are not
        # taken for an electron run.
        kinds = run_primary_kinds(source, primary_kind)
        resolved = resolve_physics(
            physics,
            max_energy_mev=source.max_energy,
            primary_kinds=kinds,
            world=self._world(),
            entry="run",
        )
        _kernel_physics_codes(resolved)
        # A source positron annihilating in flight can make a photon harder than
        # the source's maximum energy: the tables are built to that ceiling and
        # the data's domain is checked there. The source's own energy otherwise.
        table_energy = run_energy_ceiling(source.max_energy, kinds, resolved)
        # A compiled table that does not reach it is run widened, by a sibling
        # engine whose tables, grids and model data all derive from the wider table.
        widened = covering_engine(self, table_energy)
        if widened is not None:
            return widened.run(
                source,
                n_histories,
                n_batches,
                seed,
                pcut=pcut,
                ecut=ecut,
                transport_electrons=transport_electrons,
                primary_kind=primary_kind,
                scoring_grid=scoring_grid,
                scoring_mode=scoring_mode,
                step_energy_fraction=step_energy_fraction,
                deposit_resolution_cm=deposit_resolution_cm,
                matching_voxel_tolerance=matching_voxel_tolerance,
                msc_model=msc_model,
                progress=progress,
                concurrent_batches=concurrent_batches,
                physics=physics,
            )
        logger.info("physics models: %s (%s)", resolved.summary(), resolved.reason)
        matching = self._matching(matching_voxel_tolerance, source.max_energy, kinds)
        matching_tolerance = _matching_tolerance_arg(matching[0])

        device = self.device
        gi, density, material = self._upload_grid(device)
        scoring = self._scoring_geometry(scoring_grid)
        si, voxel_mass = self._upload_scoring(scoring, device)
        tab = self._upload_tables(
            table_energy, pcut, ecut, device, with_gs=msc_model_gs == 1, physics=resolved
        )

        sizing = self._queue_sizing(table_energy, ecut)
        chunk = min(self._chunk_histories(device, sizing.factor), n_histories)
        capacity = sizing.capacity(chunk)
        lanes = min(concurrent_batches, n_batches) if wp.get_device(device).is_cuda else 1
        # Queues, RNG slots and counters come from the engine's resident pool (one
        # workspace per lane); the batch dose map is per call, sized by the scoring
        # grid. Handed back to the pool only on success (see _acquire_workspaces).
        workspaces = self._acquire_workspaces(device, lanes, capacity, sizing.factor)
        lane_resources = [
            ws.lane(wp.zeros(scoring.n_voxels, dtype=wp.int64, device=device), lanes > 1)
            for ws in workspaces
        ]
        queues = lane_resources[0].queues
        slots = lane_resources[0].slots
        edep = lane_resources[0].edep
        counters = workspaces[0]
        fold_stream = counters.fold_stream() if lanes > 1 else None
        counters.clear_books()
        escaped = counters.book("escaped")
        unscored = counters.book("unscored")
        deposited = counters.book("deposited")
        violations = counters.book("violations")  # zeroed with the book

        # Advanced route: a source exposing a warp_sampler is generated in-kernel by a
        # wrapper kernel (built once per sampler), which books emitted weight-energy
        # into this cumulative counter (mono beams book analytically; a pre-sampled
        # source books per chunk).
        generator = None
        emitted = None
        wraps = (
            not in_kernel
            and not is_device_ps
            and not is_spectral
            and not is_spectral_mask
            and not is_segment_plan
        )
        # The sampler returns its own kind and cannot see primary_kind: an electron run
        # uses it only for a source that declares its kinds. Otherwise emit leaves the
        # kind unset, and the host route makes it primary_kind, as on the reference.
        sampler_knows_kind = photon_run or getattr(source, "particle_kinds", None) is not None
        if wraps and source.warp_sampler is not None and sampler_knows_kind:
            generator = kernels.make_generator_kernel(source.warp_sampler)
            emitted = counters.book("emitted")
        if is_device_ps:
            # The seeding kernel books emitted weight-energy into this counter,
            # like the wrapped-generator route, read once after the batches.
            emitted = counters.book("emitted")
        spectral_tables = None
        mask_table = None
        if is_spectral or is_spectral_mask:
            # Built-in in-kernel generation for the exact spectral type: the spectrum
            # inversion tables stay resident per spectrum and each chunk samples
            # on-device (the host pre-sampling was measured wall-dominant on CT-grade
            # runs). Emitted energy is booked per primary, like the wrapped-generator
            # route.
            spectral_source = source.inner if is_spectral_mask else source
            spectral_tables = self._spectral_tables(spectral_source.spectrum, device)
            emitted = counters.book("emitted")
            if is_spectral_mask:
                mask_table = wp.array(
                    source.mask.reshape(-1).astype(np.float32), dtype=float, device=device
                )
        segment_plan = None
        if is_segment_plan:
            # The segmented fan's device layout plus the plan's selection shares;
            # each primary picks its segment and weight in-kernel.
            from pyradmc.backends.warp import segments as segments_module

            segment_plan = (
                segments_module.upload_segmented_fan(source.segments, device),
                wp.array(source.selection_cdf.astype(np.float32), dtype=float, device=device),
            )
            emitted = counters.book("emitted")

        n_voxels = scoring.n_voxels
        # Dose finalize on the device: per-voxel batch sums of dose and dose^2, folded
        # in batch order so the open-field reduction matches a 1x1 Dij column bitwise
        # on one device (kernels.accumulate_run_batch). Only the reduced maps read
        # back, not the dense per-batch fixed-point buffer.
        s1 = wp.zeros(n_voxels, dtype=wp.float64, device=device)
        s2 = wp.zeros(n_voxels, dtype=wp.float64, device=device)
        dep_total = counters.book("dep_total")  # dose-to-medium quanta
        per_batch = n_histories // n_batches
        energy_escaped = 0.0
        energy_unscored = 0.0
        energy_deposited = 0.0  # dose-to-water physical book (summed per-batch counter)
        energy_emitted = 0.0
        escaped_quanta = 0
        unscored_quanta = 0
        deposited_quanta = 0
        emitter = ProgressEmitter(progress, n_histories)

        if lanes > 1:
            # Lanes launch from their own host threads: every kernel they can reach
            # is loaded and looked up here first (see _ready_kernels).
            lane_modules: list[ModuleType] = [kernels]
            if is_segment_plan:
                lane_modules.append(segments_module)
            _ready_kernels(
                device,
                lane_modules,
                [generator, *self._kernels_for(tab, device, matching_tolerance)],
            )
            # Shared counters use integer atomics and therefore need only one clear
            # for the whole concurrent run (done above). Each lane owns the state
            # whose writes are not commutative (queues, RNG slots, and its batch dose
            # map).
            energy_emitted += self._run_forward_batch_lanes(
                lane_resources,
                fold_stream,
                n_batches,
                per_batch,
                chunk,
                source=source,
                kind=kind if in_kernel else None,
                primary_kind=primary_kind,
                in_kernel=in_kernel,
                is_device_ps=is_device_ps,
                is_spectral=is_spectral,
                is_spectral_mask=is_spectral_mask,
                segment_plan=segment_plan,
                generator=generator,
                spectral_tables=spectral_tables,
                mask_table=mask_table,
                seed=seed,
                gi=gi,
                si=si,
                density=density,
                material=material,
                tab=tab,
                escaped=escaped,
                unscored=unscored,
                deposited=deposited,
                violations=violations,
                pcut=pcut,
                ecut=ecut,
                step_energy_fraction=step_energy_fraction,
                deposit_resolution=deposit_resolution,
                matching_tolerance=matching_tolerance,
                msc_model_gs=msc_model_gs,
                transport_electrons=transport_electrons,
                dose_to_water=dose_to_water,
                emitted=emitted,
                device=device,
                voxel_mass=voxel_mass,
                n_voxels=n_voxels,
                s1=s1,
                s2=s2,
                dep_total=dep_total,
                emitter=emitter,
            )
            wp.synchronize_device(device)
            books = counters.read_books()
            _check_majorant(books)
            escaped_quanta = books["escaped"]
            unscored_quanta = books["unscored"]
            if dose_to_water != 0:
                deposited_quanta = books["deposited"]

        history = 0
        # The pre-sampled route samples the next chunk while this one drains.
        ahead = _HostAhead(lambda offset, n: source.sample_batch(seed, offset, n))
        presampled = not (
            in_kernel
            or is_device_ps
            or segment_plan is not None
            or is_spectral_mask
            or is_spectral
            or generator is not None
        )
        for batch_index in range(n_batches if lanes == 1 else 0):
            edep.zero_()
            counters.clear_pass_books()
            remaining = per_batch
            while remaining > 0:
                # Even chunks on the pre-sampled route, so that every drain is long
                # enough to hide the next chunk's sampling (_balanced_chunk).
                n_chunk = _balanced_chunk(remaining, chunk) if presampled else min(chunk, remaining)
                if in_kernel:
                    self._transport_chunk(
                        source,
                        kind,
                        seed,
                        history,
                        n_chunk,
                        gi,
                        si,
                        density,
                        material,
                        tab,
                        queues,
                        slots,
                        edep,
                        escaped,
                        unscored,
                        deposited,
                        violations,
                        pcut,
                        ecut,
                        step_energy_fraction,
                        deposit_resolution,
                        matching_tolerance,
                        msc_model_gs,
                        transport_electrons,
                        dose_to_water,
                        device,
                        workspace=counters,
                    )
                elif is_device_ps:
                    self._transport_chunk_device_buffer(
                        source,
                        seed,
                        history,
                        n_chunk,
                        gi,
                        si,
                        density,
                        material,
                        tab,
                        queues,
                        slots,
                        edep,
                        escaped,
                        unscored,
                        deposited,
                        violations,
                        pcut,
                        ecut,
                        step_energy_fraction,
                        deposit_resolution,
                        matching_tolerance,
                        msc_model_gs,
                        transport_electrons,
                        dose_to_water,
                        emitted,
                        device,
                        workspace=counters,
                    )
                elif segment_plan is not None:
                    self._transport_chunk_segment_plan(
                        source,
                        segment_plan,
                        seed,
                        history,
                        n_chunk,
                        gi,
                        si,
                        density,
                        material,
                        tab,
                        queues,
                        slots,
                        edep,
                        escaped,
                        unscored,
                        deposited,
                        violations,
                        pcut,
                        ecut,
                        step_energy_fraction,
                        deposit_resolution,
                        matching_tolerance,
                        msc_model_gs,
                        transport_electrons,
                        dose_to_water,
                        emitted,
                        device,
                        workspace=counters,
                    )
                elif is_spectral_mask:
                    self._transport_chunk_spectral_mask(
                        source,
                        spectral_tables,
                        mask_table,
                        seed,
                        history,
                        n_chunk,
                        gi,
                        si,
                        density,
                        material,
                        tab,
                        queues,
                        slots,
                        edep,
                        escaped,
                        unscored,
                        deposited,
                        violations,
                        pcut,
                        ecut,
                        step_energy_fraction,
                        deposit_resolution,
                        matching_tolerance,
                        msc_model_gs,
                        transport_electrons,
                        dose_to_water,
                        emitted,
                        device,
                        workspace=counters,
                    )
                elif is_spectral:
                    self._transport_chunk_spectral(
                        source,
                        spectral_tables,
                        seed,
                        history,
                        n_chunk,
                        gi,
                        si,
                        density,
                        material,
                        tab,
                        queues,
                        slots,
                        edep,
                        escaped,
                        unscored,
                        deposited,
                        violations,
                        pcut,
                        ecut,
                        step_energy_fraction,
                        deposit_resolution,
                        matching_tolerance,
                        msc_model_gs,
                        transport_electrons,
                        dose_to_water,
                        emitted,
                        device,
                        workspace=counters,
                    )
                elif generator is not None:
                    self._transport_chunk_wrapped(
                        generator,
                        seed,
                        history,
                        n_chunk,
                        gi,
                        si,
                        density,
                        material,
                        tab,
                        queues,
                        slots,
                        edep,
                        escaped,
                        unscored,
                        deposited,
                        violations,
                        pcut,
                        ecut,
                        step_energy_fraction,
                        deposit_resolution,
                        matching_tolerance,
                        msc_model_gs,
                        transport_electrons,
                        dose_to_water,
                        emitted,
                        device,
                        workspace=counters,
                    )
                else:
                    # The chunk after this one: the rest of this batch, else the
                    # next batch's first chunk (history offsets run on across batches).
                    following = remaining - n_chunk
                    if following == 0 and batch_index + 1 < n_batches:
                        following = per_batch
                    next_n = _balanced_chunk(following, chunk)
                    next_offset = history + n_chunk
                    energy_emitted += self._transport_chunk_presampled(
                        source,
                        seed,
                        history,
                        n_chunk,
                        gi,
                        si,
                        density,
                        material,
                        tab,
                        queues,
                        slots,
                        edep,
                        escaped,
                        unscored,
                        deposited,
                        violations,
                        pcut,
                        ecut,
                        step_energy_fraction,
                        deposit_resolution,
                        matching_tolerance,
                        msc_model_gs,
                        transport_electrons,
                        dose_to_water,
                        device,
                        workspace=counters,
                        primary_kind=primary_kind,
                        columns=ahead.take(history, n_chunk),
                        while_draining=(
                            (lambda o=next_offset, n=next_n: ahead.fetch(o, n))
                            if next_n > 0
                            else None
                        ),
                    )
                history += n_chunk
                remaining -= n_chunk
            # Fold this batch into the running dose sums on the device; the dense
            # fixed-point map never leaves the GPU. dep_total sums the physical
            # quanta (dose-to-medium book); dose-to-water reads its own counter.
            wp.launch(
                kernels.accumulate_run_batch,
                dim=n_voxels,
                inputs=[
                    edep,
                    voxel_mass,
                    float(per_batch),
                    float(ENERGY_QUANTUM_MEV),
                    s1,
                    s2,
                    dep_total,
                ],
                device=device,
            )
            # One readback per batch for all three per-batch books; it synchronizes
            # the default stream, which carries every launch of this path, so the
            # tick still marks a finished batch. The int64 sums stay per batch, as
            # before (a whole-run int64 sum could overflow at ~9e9 MeV).
            books = counters.read_books()
            _check_majorant(books)
            escaped_quanta += books["escaped"]
            unscored_quanta += books["unscored"]
            if dose_to_water != 0:
                deposited_quanta += books["deposited"]
            emitter.tick(per_batch)

        # Convert the exact integer books once, after aggregation. Besides avoiding
        # batch-count-dependent float rounding, this matches the Dij energy fold and
        # keeps concurrent lane scheduling bitwise inert.
        energy_escaped = float(escaped_quanta) * ENERGY_QUANTUM_MEV
        energy_unscored = float(unscored_quanta) * ENERGY_QUANTUM_MEV
        if dose_to_water != 0:
            energy_deposited = float(deposited_quanta) * ENERGY_QUANTUM_MEV

        mean_dev = wp.zeros(n_voxels, dtype=wp.float64, device=device)
        sigma_dev = wp.zeros(n_voxels, dtype=wp.float64, device=device)
        wp.launch(
            kernels.finalize_run,
            dim=n_voxels,
            inputs=[s1, s2, n_batches, mean_dev, sigma_dev],
            device=device,
        )
        books = counters.read_books()
        if in_kernel:
            # Mono beams: every primary is one unit-weight photon at the beam energy
            # (max_energy == energy), so the device need not report emitted energy.
            energy_emitted = n_histories * source.max_energy
        elif emitted is not None:
            energy_emitted = float(books["emitted"]) * ENERGY_QUANTUM_MEV

        if dose_to_water == 0:
            energy_deposited = float(books["dep_total"]) * ENERGY_QUANTUM_MEV
        dose = mean_dev.numpy().reshape(scoring.shape)
        dose_sigma = sigma_dev.numpy().reshape(scoring.shape)
        self._release_workspaces(device, workspaces)
        return TransportResult(
            dose=dose,
            dose_sigma=dose_sigma,
            energy_emitted=energy_emitted,
            energy_deposited=energy_deposited,
            energy_escaped=energy_escaped,
            energy_unscored=energy_unscored,
            n_histories=n_histories,
            n_batches=n_batches,
            scoring_mode=scoring_mode,
            provenance=self._provenance(
                seed,
                pcut,
                ecut,
                msc_model,
                step_energy_fraction,
                deposit_resolution_cm,
                resolved,
                matching,
            ),
        )

    def run_dij(
        self,
        source: BeamletSource,
        n_histories_per_beamlet: int,
        n_batches: int,
        seed: int,
        pcut: float = PCUT_MEV,
        ecut: float = ECUT_MEV,
        transport_electrons: bool = True,
        truncation: float | None = None,
        correlated: bool = True,
        beamlet_group_size: int | None = None,
        scoring_grid: ScoringGrid | None = None,
        scoring_mode: str = "dose_to_medium",
        step_energy_fraction: float | None = None,
        deposit_resolution_cm: float | None = None,
        matching_voxel_tolerance: MatchingVoxelTolerance = MATCHING_VOXEL_TOLERANCE,
        msc_model: str = "gs",
        devices: Sequence[str] | None = None,
        concurrent_batches: int = 1,
        progress: ProgressCallback | None = None,
        physics: PhysicsOptions | str = "auto",
        truncation_mode: TruncationMode = "hard",
        region_masks: Mapping[str, npt.ArrayLike] | None = None,
        voxel_mask: npt.ArrayLike | None = None,
        storage: DijStorage = "full",
    ) -> DijResult:
        """Compute the Dij over the lattice; same contract as the reference engine.

        See :meth:`pyradmc.backends.ref.engine.ReferenceEngine.run_dij` for the
        history-to-beamlet mapping and parameter semantics, ``correlated``
        (the shipped sampling configuration, default True; ``False`` is the
        test instrument) included — the signatures are deliberately identical
        up to the one scheduling knob:

        Parameters
        ----------
        beamlet_group_size
            Beamlets scored concurrently into one dense device buffer. Purely a
            memory/occupancy trade-off: streams are pure functions of
            ``(seed, history)`` and scoring is associative, so the result is
            bit-identical for any value (test-pinned), exactly like ``chunk_size``.

            Default ``None`` auto-sizes it from the *reported free* memory of the
            (each) device — the largest group whose dense maps fit half of it,
            clamped to ``[1, min(n_beamlets, 1024)]``, the minimum over a
            multi-device set, and 128 where free memory is unknown (cpu). An
            explicit integer is used as given, except that either is capped so one
            batch's block, ``group * n_histories_per_beamlet / n_batches``, stays
            below ``2**31`` histories (the kernels' int32 history index), and so
            the dense maps' ``group * n_voxels`` entries stay below ``2**31`` (their
            int32 index; reachable on a VHEE plan grid on a large card).

            This is the *only* dial for the dense device cost, which is
            ``group * n_voxels * 24`` bytes — one int64 quanta map plus the two
            float64 sums — and is **independent of** ``n_batches``: batches are
            streamed one drain at a time and folded into the sums, not stored
            along a device axis. It is also what sets the launch width, since a
            batch's block is ``group * n_histories_per_beamlet / n_batches``
            histories; raise it until that block covers ``chunk_size``, memory
            permitting. On a CT-resolution scoring grid the auto-size shrinks
            the group to fit (pass an explicit value to override) — or coarsen
            ``scoring_grid``, which shrinks the dense cost cubically.

        devices
            Devices to shard the beamlet groups over, one host thread each; default
            (``None``) runs everything on the engine's own ``device``. Groups are
            independent — no cross-device reduction — so this scales with the device
            count rather than trading anything away, and each device pays the full
            per-device footprint (geometry, tables, queues, and the dense
            ``group * n_voxels * 24`` maps) since nothing is shared.

            Scheduling is greedy from a shared ordered queue: a device pulls the
            next group the moment it is free, so an idle device always receives new
            work before any deeper concurrency (``concurrent_batches`` lanes) on a
            busy one, and a slow device in a mixed set self-limits to the groups it
            can finish instead of holding an equal share hostage.

            Reproducibility: every column is computed wholly on one device, so
            scheduling never changes *what* a device computes for a beamlet — only
            which device computes it (test-pinned). Over identical devices the Dij
            is therefore bit-identical however the pulls interleave. Over a
            *heterogeneous* set (e.g. ``["cuda:0", "cpu"]``) the column-to-device
            assignment is timing-dependent run to run — columns stay statistically
            equivalent, the cpu/cuda relationship AGENTS.md 2.3 defines, but the
            same run twice may place them differently; pass a single device where
            strict run-to-run bit reproducibility matters on mixed hardware. The
            energy books stay exact either way, being integer quanta summed in
            device-list order.
        concurrent_batches
            Batch lanes per CUDA device: up to this many batches of the current
            group transport concurrently, each lane on its own stream with its own
            queues, RNG slots, and quanta map. **Bitwise inert** (test-pinned): the
            float64 fold of batch sums is serialized in batch order across lanes,
            so any value reproduces the sequential Dij exactly — the knob only
            trades memory for overlap, like ``chunk_size``. Extra lanes cost their
            queues and one ``group * n_voxels`` int64 map each; a cpu device has no
            streams and ignores the setting. On this engine's development hardware
            (laptop RTX 4070) the drain gaps lanes can hide measured at 2-3% of
            Dij wall time — the knob exists for larger cards, where the balance
            may differ; measure before defaulting it on.

        scoring_grid
            Semantics as in :meth:`run`, and the memory lever here: the
            ``n_voxels`` above is the *scoring* voxel count, so a coarser dose
            grid shrinks the per-group device buffer and the sparse Dij cubically
            while transport keeps the full CT resolution.
        scoring_mode
            Weights the column tallies as in :meth:`run`; the energy books stay
            physical in either mode.
        msc_model
            As in :meth:`run`. The GS grid is built once, before any launch, under
            the same lock every device shard takes.
        physics
            The physics model per process, as in :meth:`run`. A Dij starts photons
            only. Resolved and logged once for the whole matrix, so every device
            shard transports the same models.
        progress
            Optional callback, as in :meth:`run` (see :mod:`pyradmc.progress`).
            Ticks once per **beamlet group** *completed* (``ceil(n_beamlets /
            beamlet_group_size)`` ticks total), each covering that group's full
            ``group_size * n_histories_per_beamlet`` histories across all of its
            batches. A tick marks the group finished — transported, reduced,
            truncated and read back — not merely transported, so ``rate_hz``
            describes the group it names and the last tick coincides with the
            method returning — a different axis from the reference engine's per-batch
            ticks, since this engine schedules groups off a shared queue rather
            than iterating batches outermost. Both reach the same total; treat
            ``histories_done / histories_total`` as the portable signal, not tick
            count or spacing. One :class:`~pyradmc.progress.ProgressEmitter` is
            shared across every device shard and, within a shard, is unaffected
            by ``concurrent_batches`` (only the shard's outer per-group point
            ticks): the emitter's own lock serializes ticks arriving from
            multiple device threads, so the callback is thread-safe without any
            extra care on the caller's part.
        truncation
            Per-column relative threshold, as in the reference engine: ``None``
            (default) resolves from the source's primary kinds
            (:func:`~pyradmc.scoring.dij.resolve_truncation`; 1e-4 for photon
            beamlets and for those that start electrons or positrons), and the
            result records the value used.
        truncation_mode
            ``"hard"`` (default) or the opt-in ``"stochastic"``, as in the
            reference engine: Russian roulette on the sub-threshold tail, applied
            on the device by the same rule
            (:func:`~pyradmc.physics.roulette.roulette_dij_entry`, in float64) with
            a uniform keyed on ``(seed, global beamlet, voxel)``
            (:mod:`pyradmc.backends.warp.sparsify`). The result is therefore
            bit-identical for any ``beamlet_group_size``, ``chunk_size`` and
            ``concurrent_batches``, and a sharded column equals its device's whole
            run, as in the hard mode; but it draws independently of the reference
            engine's roulette, so the two agree statistically, never bitwise
            (AGENTS.md 2.3). The beamlet index is the one within this call, so two
            calls with the same seed share their roulette draws as they share their
            transport streams. Unbiased for non-negative scores; negative entries
            are dropped in both modes. Recorded in ``DijResult.truncation_mode``.
        region_masks
            Optional ``{name: boolean mask}`` on the scoring grid, as in the reference
            engine: the result's ``region_tallies`` keeps every column's per-batch dose
            summed over each region, scored on the device from each batch's untruncated
            quanta map before it is folded (:mod:`pyradmc.backends.warp.region_tally`;
            deterministic, bit-inert to grouping, lanes and sharding), and
            :meth:`~pyradmc.scoring.dij.DijResult.region_dose` turns it into a plan's
            region mean or sum with its exact batch sigma. ``None`` (default) launches
            nothing extra.
        voxel_mask
            Optional boolean mask on the scoring grid (a body contour, say): only voxels
            inside it are stored. The result is the unmasked matrix with the other rows
            removed, bit for bit, because the truncation threshold stays relative to the
            whole column's maximum. It saves memory, not transport time. The energy books
            and ``region_masks`` still cover the whole grid. Recorded in
            ``DijResult.voxel_mask``.
        storage
            ``"full"`` (default) stores an entry in 24 bytes: int64 voxel index, float64
            dose and sigma. ``"compact"`` takes 12: int32, float32 and float32, which
            rounds each dose and sigma by at most 6e-8 of itself. Recorded in
            ``DijResult.storage``.

        See Also
        --------
        run_dij_device
            The same computation with the matrix left on the device (Warp only).
        """
        truncation = resolve_truncation(truncation, run_primary_kinds(source, "photon"))
        run = self._compute_dij(
            source,
            n_histories_per_beamlet=n_histories_per_beamlet,
            n_batches=n_batches,
            seed=seed,
            pcut=pcut,
            ecut=ecut,
            transport_electrons=transport_electrons,
            truncation=truncation,
            correlated=correlated,
            beamlet_group_size=beamlet_group_size,
            scoring_grid=scoring_grid,
            scoring_mode=scoring_mode,
            step_energy_fraction=step_energy_fraction,
            deposit_resolution_cm=deposit_resolution_cm,
            matching_voxel_tolerance=matching_voxel_tolerance,
            msc_model=msc_model,
            devices=devices,
            concurrent_batches=concurrent_batches,
            progress=progress,
            physics=physics,
            device_blocks=False,
            truncation_mode=truncation_mode,
            region_masks=region_masks,
            voxel_mask=voxel_mask,
            storage=storage,
        )
        assembler = DijAssembler(
            grid_shape=run.grid_shape,
            n_beamlets=source.n_beamlets,
            n_histories_per_beamlet=n_histories_per_beamlet,
            n_batches=n_batches,
            truncation=truncation,
            correlated=correlated,
            scoring_mode=scoring_mode,
            provenance=run.provenance,
            truncation_mode=truncation_mode,
            seed=seed,
            region_tallies=run.region_tallies,
            voxel_mask=run.voxel_mask,
            storage=storage,
        )
        # The assembler takes blocks in ascending, gap-free beamlet order; shards
        # finish in whatever order the devices happen to, so feed it from the merged
        # map rather than as the blocks arrive.
        for group_start in run.group_starts:
            # pop: the assembler releases each block as it joins it.
            assembler.add_sparse_block(group_start, *run.blocks.pop(group_start))
        return assembler.finalize(
            energy_emitted=run.energy_emitted,
            energy_deposited=run.energy_deposited,
            energy_escaped=run.energy_escaped,
            energy_unscored=run.energy_unscored,
        )

    def run_dij_device(
        self,
        source: BeamletSource,
        n_histories_per_beamlet: int,
        n_batches: int,
        seed: int,
        pcut: float = PCUT_MEV,
        ecut: float = ECUT_MEV,
        transport_electrons: bool = True,
        truncation: float | None = None,
        correlated: bool = True,
        beamlet_group_size: int | None = None,
        scoring_grid: ScoringGrid | None = None,
        scoring_mode: str = "dose_to_medium",
        step_energy_fraction: float | None = None,
        deposit_resolution_cm: float | None = None,
        matching_voxel_tolerance: MatchingVoxelTolerance = MATCHING_VOXEL_TOLERANCE,
        msc_model: str = "gs",
        devices: Sequence[str] | None = None,
        concurrent_batches: int = 1,
        progress: ProgressCallback | None = None,
        physics: PhysicsOptions | str = "auto",
        truncation_mode: TruncationMode = "hard",
        region_masks: Mapping[str, npt.ArrayLike] | None = None,
        voxel_mask: npt.ArrayLike | None = None,
        storage: DijStorage = "full",
    ) -> DeviceDijResult:
        """Compute the Dij exactly as :meth:`run_dij` does, and leave it on the device.

        Same parameters, same computation, same result:
        ``run_dij_device(...).to_host()`` equals ``run_dij(...)`` with the same
        arguments, field for field and bit for bit, on the same device
        (test-pinned for the in-kernel lattice and segmented-fan routes, with and
        without truncation, correlated and independent, on ``cpu`` and ``cuda``).
        Only the end differs: each beamlet group's truncated, compacted CSC block
        stays in the device buffers the compaction kernel wrote, and the groups are
        concatenated there, one array at a time (a preallocation once the total
        entry count is known, one ``wp.copy`` per group, each group's array released
        once copied; a single group is handed over without a copy). Nothing beyond
        what ``run_dij`` already reads back crosses to the host — the per-group,
        per-chunk entry counts that size the compaction — and there is no host
        assembly. The engine synchronizes the device once before returning, so the
        arrays are complete on any stream.

        This is for a consumer that keeps the dose matrix on the same device (an
        optimizer recomputing the Dij every iteration), for which the readback and
        the host concatenation are pure overhead. It is a separate method rather
        than a keyword on :meth:`run_dij` because that method's signature is
        deliberately identical to the reference engine's, and the reference engine
        computes on the host: it has no device to leave a result on.

        Every parameter but ``devices`` is :meth:`run_dij`'s, with the same
        semantics (``correlated=False`` remains a test instrument, AGENTS.md 2.10);
        ``physics`` is resolved, logged and recorded exactly as there.

        Parameters
        ----------
        devices
            ``None`` (the engine's own device) or a single device. The matrix is
            assembled on one device, so a multi-device shard set is refused with a
            ``ValueError``; shard with :meth:`run_dij` and copy if you need that.

        Returns
        -------
        DeviceDijResult
            ``indptr`` (``wp.int64``), ``indices`` (``wp.int64``), ``dose`` and
            ``sigma`` (``wp.float64``; ``wp.int32`` and ``wp.float32`` under
            ``storage="compact"``) on the computing device, plus the metadata,
            energy books and provenance a :class:`~pyradmc.scoring.dij.DijResult`
            carries.

        Raises
        ------
        MemoryError
            When the matrix cannot be held on the device. Unlike :meth:`run_dij`,
            which reads each group's block back, this method keeps the whole matrix
            on the device: 24 bytes an entry (int64 index, float64 dose and sigma;
            12 under ``storage="compact"``) beside the dense group maps while the groups
            accumulate, and 32 (16) bytes an entry while they are concatenated. After
            each group it books that output against the memory free once the transport
            state was allocated, projecting the matrix from the entries per column so
            far. If the dense
            maps no longer fit beside it, an auto-sized ``beamlet_group_size``
            shrinks for the groups still to come (bit-inert, like every grouping);
            an explicit one is kept. If the matrix still cannot fit, the call raises
            before transporting the next group, naming the projected size and the
            memory, instead of failing out of memory part-way. The remedies are
            :meth:`run_dij` (the matrix in host memory), a coarser
            ``scoring_grid``, or fewer beamlets per call. On a device that does not
            report its free memory (cpu) nothing is booked. The projection is a mean
            over the columns so far; a run whose later columns are much fuller
            raises when their block is reached, still before allocating it.
        """
        truncation = resolve_truncation(truncation, run_primary_kinds(source, "photon"))
        if devices is not None:
            distinct = list(dict.fromkeys(devices))
            if len(distinct) > 1:
                raise ValueError(
                    "run_dij_device assembles the matrix on one device; got "
                    f"devices={distinct}. Use run_dij to shard over several."
                )
        run = self._compute_dij(
            source,
            n_histories_per_beamlet=n_histories_per_beamlet,
            n_batches=n_batches,
            seed=seed,
            pcut=pcut,
            ecut=ecut,
            transport_electrons=transport_electrons,
            truncation=truncation,
            correlated=correlated,
            beamlet_group_size=beamlet_group_size,
            scoring_grid=scoring_grid,
            scoring_mode=scoring_mode,
            step_energy_fraction=step_energy_fraction,
            deposit_resolution_cm=deposit_resolution_cm,
            matching_voxel_tolerance=matching_voxel_tolerance,
            msc_model=msc_model,
            devices=devices,
            concurrent_batches=concurrent_batches,
            progress=progress,
            physics=physics,
            device_blocks=True,
            truncation_mode=truncation_mode,
            region_masks=region_masks,
            voxel_mask=voxel_mask,
            storage=storage,
        )
        device = run.devices[0]
        n_beamlets = source.n_beamlets
        # Column counts are host arrays already (the compaction was sized from
        # them), so indptr is a host cumsum — the same int64 cumsum the host
        # assembler's finalize computes — and one small upload.
        counts = [run.blocks[gs][0] for gs in run.group_starts]
        indptr_host = np.zeros(n_beamlets + 1, dtype=np.int64)
        if counts:
            np.cumsum(np.concatenate(counts).astype(np.int64), out=indptr_host[1:])
        nnz = int(indptr_host[-1])
        if len(run.group_starts) == 1:
            _, indices, dose, sigma = run.blocks.pop(run.group_starts[0])
        else:
            # One field at a time, each block's field released once copied: the
            # peak is the matrix plus one 8-byte field (32 bytes an entry), where
            # building all three before releasing any held two matrices.
            fields = [list(run.blocks.pop(gs)[1:]) for gs in run.group_starts]
            indices, dose, sigma = (
                _concatenate_field(fields, i, nnz, dtype, device)
                for i, dtype in enumerate(
                    (wp.int32, wp.float32, wp.float32)
                    if storage == "compact"
                    else (wp.int64, wp.float64, wp.float64)
                )
            )
        indptr = wp.array(indptr_host, dtype=wp.int64, device=device)
        wp.synchronize_device(device)
        return DeviceDijResult(
            device=wp.get_device(device),
            grid_shape=run.grid_shape,
            n_beamlets=n_beamlets,
            n_histories_per_beamlet=n_histories_per_beamlet,
            n_batches=n_batches,
            truncation=truncation,
            indptr=indptr,
            indices=indices,
            dose=dose,
            sigma=sigma,
            energy_emitted=run.energy_emitted,
            energy_deposited=run.energy_deposited,
            energy_escaped=run.energy_escaped,
            energy_unscored=run.energy_unscored,
            correlated=correlated,
            scoring_mode=scoring_mode,
            provenance=run.provenance,
            truncation_mode=truncation_mode,
            region_tallies=run.region_tallies,
            voxel_mask=run.voxel_mask,
            storage=storage,
        )

    def run_beamlet_contraction(
        self,
        source: BeamletSource,
        voxel_weights: np.ndarray | wp.array,
        n_histories_per_beamlet: int,
        n_batches: int,
        seed: int,
        pcut: float = PCUT_MEV,
        ecut: float = ECUT_MEV,
        transport_electrons: bool = True,
        correlated: bool = True,
        beamlet_group_size: int | None = None,
        scoring_grid: ScoringGrid | None = None,
        scoring_mode: str = "dose_to_medium",
        step_energy_fraction: float | None = None,
        deposit_resolution_cm: float | None = None,
        matching_voxel_tolerance: MatchingVoxelTolerance = MATCHING_VOXEL_TOLERANCE,
        msc_model: str = "gs",
        devices: Sequence[str] | None = None,
        concurrent_batches: int = 1,
        progress: ProgressCallback | None = None,
        fold: str = "deposit",
        physics: PhysicsOptions | str = "auto",
    ) -> ContractionResult:
        """Score ``g_j = sum_v a_v D_vj`` per beamlet; same contract as the reference engine.

        See :meth:`pyradmc.backends.ref.engine.ReferenceEngine.run_beamlet_contraction`.
        The run is :meth:`run_dij`'s — routes, devices, batch lanes and the history
        mapping, so the same seeds transport the same histories — with only the
        scoring replaced; no dense dose map, truncation or compaction exists.

        ``voxel_weights`` may also be a ``wp.float64`` Warp array (Warp only; see
        :func:`~pyradmc.backends.warp.dij.device_voxel_weights`), of the scoring
        grid's shape or flat: it is validated on its device and used there without
        a host copy (copied device to device to a device the call runs on, if it
        lies on another one; no device outside ``devices`` is touched), for an
        optimizer that forms the objective gradient on the GPU. The result is
        bit-identical to passing the same values as a NumPy array (test-pinned).

        Parameters
        ----------
        fold
            How the deposits become per-beamlet values; both are the reference
            engine's estimator (per-batch values, their mean and standard error).

            ``"deposit"`` (default): each deposit's tally quanta ``q`` are weighted
            at the deposit by its scoring voxel's ``K_b a_v / m_v`` and added, rounded
            to an integer, to an int64 accumulator of its beamlet (spread over
            sub-accumulators against contention, :func:`_fold_subslots`). Cost and
            memory follow the deposits, not ``beamlets x scoring voxels``: a beamlet
            of a wide group holds 48 bytes (80 past two octave bands), so the auto
            group is not a memory fit: the call runs one group per device, and more
            only once a group would exceed the engine's ``fold_group_histories``
            (:func:`_shard_group_size`), within what the history index and the
            int64 energy books allow (:func:`_book_safe_group_size`), and the
            scoring grid's size costs only its coefficient and band arrays.
            Deterministic on a device for any group size, lane count or arrival
            order, since integer addition is associative. ``K_0`` is a power of two
            chosen per call from the exact octave of ``max_v |a_v| / m_v``
            (:func:`_fold_scale_exponent`, decided without dividing, so host and
            device weights get the same ``K_0`` on any device) so that a unit-weight
            batch's largest possible weighted sum sits in ``[2**55, 2**57)``. Voxels
            of smaller ``|a/m|`` fall into lower octave bands, each with its own
            accumulator and scale ``K_b = K_0 2**(bW)`` (:func:`_fold_bands`), so that
            every voxel with mass and a nonzero weight keeps ``K_b |a_v| / m_v >=
            2**-10`` (:data:`_FOLD_RESOLUTION_BITS`). Beyond float64 rounding the only
            difference from the dense fold is the rounding of each weighted deposit:
            at most half a weighted quantum, which is at most ``|a_v| / m_v`` times
            ``2**9`` energy quanta (0.51 eV) in the deposit's voxel, and at most
            ``2**-56`` of ``max_v |a_v| / m_v * E_max`` per deposit on a per-history
            value (test-pinned against ``"dense"``; see :data:`_FOLD_SCALE_BITS` and
            the measurements in the changelog). A ratio range needing more than
            :data:`_FOLD_BANDS_MAX` bands (about ``2**150`` at the study's settings)
            runs the dense fold for the call, logged. An int64
            guard measures each beamlet's per-batch ``sum |q|``; should a call's
            weights push ``(K_0 2**e + 1/2) sum |q|`` to ``2**62``, the whole call is
            rerun (same seeds, same histories) at the largest safe scale, re-banded,
            and logged. Every rerun is checked against its own guard in turn, since a
            source need not deposit the same on a rerun (the device pre-solve is
            order-nondeterministic): no pass whose guard failed is returned, and a call
            none of whose :data:`_FOLD_PASSES_MAX` passes holds runs the dense fold,
            logged. A rescale by ``2**-h`` coarsens the ``2**-56`` bound above to
            ``2**(h-56)``; the per-voxel ``2**-10`` guarantee holds at every scale a
            pass runs at, since each is re-banded (or the call runs dense). The
            engine remembers how far below the a-priori ``K_0`` a call settled, per
            kind of call (source type and beamlet count, scoring and transport
            mode), and starts the next such call there: an optimizer whose source
            trips the guard every iteration then transports once per call, not twice.
            That start is only a guess, held to the scale the call's own ``sum |q|``
            gives a fresh engine and rerun there if it differs, so the result does not
            depend on the engine's call history (test-pinned; see
            :meth:`_settle_fold`). Energy books are the same integers as the dense fold's.

            ``"dense"``: each batch's group of dense quanta maps
            (``group x n_scoring_voxels``) is contracted with the weights per
            (column, chunk) and per column in chunk order, a fixed float64 order on
            a device. A verification instrument (AGENTS.md 2.10): it is the
            unrounded fold the deposit fold is pinned against, at a cost that
            scales with ``beamlets x scoring voxels``.
        progress
            Optional callback, as in :meth:`run_dij` (see :mod:`pyradmc.progress`):
            one emitter for the whole call, shared by every device shard. The
            deposit fold ticks once per *batch* of each beamlet group, each tick
            covering that batch's ``group * n_histories_per_beamlet / n_batches``
            histories: its group may be every beamlet, and per-group ticks then said
            nothing until the call returned (one whole-call group ticks as the
            reference engine does, once per batch). ``"dense"`` (and a call that
            falls back to it) ticks once per group, as :meth:`run_dij`. Should the
            overflow guard rerun the call (once or more), only work that stands is
            reported: a rerun's histories count once they pass what earlier passes
            reported, so progress pauses during a rerun, and the last tick, reaching the total
            exactly once, is sent when the result is complete; ``histories_done``
            stays strictly increasing throughout.
        """
        if fold not in ("deposit", "dense"):
            raise ValueError(f"unknown fold {fold!r}; expected 'deposit' or 'dense'")
        scoring = self._scoring_geometry(scoring_grid)
        weights: np.ndarray | wp.array
        if isinstance(voxel_weights, wp.array):
            weights = device_voxel_weights(voxel_weights, scoring.shape)
        else:
            weights = np.asarray(voxel_weights, dtype=np.float64)
            if weights.shape != scoring.shape:
                raise ValueError(
                    f"voxel weight shape {weights.shape} != scoring grid shape {scoring.shape}"
                )
            if not np.all(np.isfinite(weights)):
                raise ValueError("voxel weights must be finite")
        common = dict(
            n_histories_per_beamlet=n_histories_per_beamlet,
            n_batches=n_batches,
            seed=seed,
            pcut=pcut,
            ecut=ecut,
            transport_electrons=transport_electrons,
            truncation=0.0,
            correlated=correlated,
            beamlet_group_size=beamlet_group_size,
            scoring_grid=scoring_grid,
            scoring_mode=scoring_mode,
            step_energy_fraction=step_energy_fraction,
            deposit_resolution_cm=deposit_resolution_cm,
            matching_voxel_tolerance=matching_voxel_tolerance,
            msc_model=msc_model,
            devices=devices,
            concurrent_batches=concurrent_batches,
            progress=None,
            device_blocks=False,
            physics=physics,
        )
        # One progress over every pass: a guard rerun must neither restart the count
        # nor reach the total twice (see _CallProgress).
        call_progress = _CallProgress(progress, source.n_beamlets * n_histories_per_beamlet)

        def run_pass(contraction: np.ndarray | wp.array | _FoldSpec) -> _DijRun:
            call_progress.begin_pass()
            return self._compute_dij(
                source, **common, contraction=contraction, emitter=call_progress
            )

        spec = None
        per_batch = n_histories_per_beamlet // max(n_batches, 1)
        if fold == "deposit":
            spec = self._fold_spec(weights, scoring, per_batch, source, devices)
        if spec is None:  # fold="dense", or a ratio range beyond the bands
            run = run_pass(weights)
            run.fold_passes = 1
        else:
            key = _fold_memory_key(source, scoring_mode, transport_electrons)
            run = self._settle_fold(spec, per_batch, run_pass, weights, key)
        call_progress.finish()
        # The record names the fold that ran: a fallback to dense, and a guard rescale,
        # change the bits (the pass returned is the one `run.fold_spec` describes).
        fold_spec = run.fold_spec
        provenance = replace(
            run.provenance,
            fold="dense" if fold_spec is None else "deposit",
            fold_requested=fold,
            fold_scale_exponent=None if fold_spec is None else fold_spec.scale_exponent,
            fold_bands=None if fold_spec is None else fold_spec.n_bands,
            fold_band_width=None if fold_spec is None else fold_spec.band_width,
        )
        return ContractionResult(
            values=np.concatenate([run.blocks[gs][0] for gs in run.group_starts]),
            sigma=np.concatenate([run.blocks[gs][1] for gs in run.group_starts]),
            n_histories_per_beamlet=n_histories_per_beamlet,
            n_batches=n_batches,
            correlated=correlated,
            energy_emitted=run.energy_emitted,
            energy_deposited=run.energy_deposited,
            energy_escaped=run.energy_escaped,
            energy_unscored=run.energy_unscored,
            provenance=provenance,
        )

    def _settle_fold(
        self,
        spec: _FoldSpec,
        per_batch: int,
        run_pass: Callable[[np.ndarray | wp.array | _FoldSpec], _DijRun],
        weights: np.ndarray | wp.array,
        key: tuple[object, ...],
    ) -> _DijRun:
        """Run the deposit fold until a pass holds its own overflow guard; return that pass.

        ``spec`` is the call's a-priori fold (:meth:`_fold_spec`). No pass whose guard
        failed is ever returned: a failing pass is rerun at the guard's rescale from
        the largest ``sum |q|`` any pass of the call measured
        (:func:`_fold_rescale_exponent`), re-banded, and that rerun is checked in
        turn. After :data:`_FOLD_PASSES_MAX` failing passes, or when a rescale cannot
        be banded (:func:`_fold_plan`), the call runs the dense fold, logged.

        **The settled scale carries to the next call of the same kind** (``key``,
        :func:`_fold_memory_key`), as a start guess only. A source whose weights trip
        the guard on every call (one contraction per optimizer iteration) otherwise
        transports every call twice. The engine keeps how many octaves below the
        a-priori ``K_0`` the last call settled (relative, so new voxel weights move it
        with their octave), and the next call's first pass runs there. That pass is
        then held to the scale a fresh engine would settle on from the same pass's
        ``sum |q|`` (:func:`_fold_settled_exponent`; ``sum |q|`` is the tally quanta
        before weighting, independent of ``K_0``): if it is the guess the pass is
        returned, otherwise the call reruns there. A deterministic source therefore
        returns exactly a fresh engine's bits, in one transport when the guess holds
        and in two when it does not: the memory changes how often a call transports,
        never its result, and never makes a pass less safe (the guess is never above
        the a-priori scale and every returned pass held its guard). It follows the
        last call only, so one outlier costs the call after it one extra transport
        and no resolution; a call that settles at the a-priori scale, or runs dense,
        clears it. Zero weights neither use nor change it.
        """
        a_priori = spec
        guess = self._fold_guess(a_priori, key, per_batch)
        current = guess or a_priori
        quanta_max = 0
        for attempt in range(1, _FOLD_PASSES_MAX + 1):
            run = run_pass(current)
            quanta_max = max(quanta_max, run.fold_abs_quanta_max)
            holds = current.guard_holds(run.fold_abs_quanta_max)
            logger.debug(
                "deposit fold pass %d: scale 2**%d%s, %d octave bands of %d, largest "
                "beamlet-batch sum |q| %d, guard %s",
                attempt,
                current.scale_exponent,
                " (remembered)" if current is guess else "",
                current.n_bands,
                current.band_width,
                run.fold_abs_quanta_max,
                "holds" if holds else "exceeded",
            )
            if current is guess:
                # Only a guess: settle where a fresh engine would on this sum |q|.
                k = _fold_settled_exponent(a_priori, run.fold_abs_quanta_max)
                if k == current.scale_exponent:
                    return self._fold_settled(run, current, a_priori, key, attempt)
                why = (
                    f"this call settles at scale 2**{k}, not at the 2**"
                    f"{current.scale_exponent} its kind's last call settled at"
                )
            elif holds:
                return self._fold_settled(run, current, a_priori, key, attempt)
            elif attempt == _FOLD_PASSES_MAX:
                break
            else:
                assert current.ratio_exponent is not None  # zero weights cannot reach it
                k = _fold_rescale_exponent(current.ratio_exponent, quanta_max)
                reach = math.log2(current.scale * current.ratio_bound + 0.5) + math.log2(
                    run.fold_abs_quanta_max
                )
                why = (
                    f"a beamlet batch's weighted sum could reach 2**{reach:.1f} of the "
                    f"int64 range at scale 2**{current.scale_exponent}"
                )
            same = k == a_priori.scale_exponent
            rescaled = a_priori if same else a_priori.rescaled(k, per_batch)
            if isinstance(rescaled, str):
                _log_dense_fallback(f"after rescaling to 2**{k}: {rescaled}")
                return self._fold_dense(run_pass, weights, key, attempt + 1)
            logger.info(
                "deposit fold: %s; rescaling to 2**%d (%d octave bands) and rerunning the call",
                why,
                k,
                rescaled.n_bands,
            )
            current = rescaled
        logger.warning(
            "deposit fold: %d passes, none of them returnable at the int64 guard (the "
            "source's deposits changed between passes of the same histories, largest "
            "beamlet-batch sum |q| %d); running the dense fold for this call",
            _FOLD_PASSES_MAX,
            quanta_max,
        )
        return self._fold_dense(run_pass, weights, key, _FOLD_PASSES_MAX + 1)

    def _fold_guess(
        self, a_priori: _FoldSpec, key: tuple[object, ...], per_batch: int
    ) -> _FoldSpec | None:
        """Return the remembered start for a call of this kind, or ``None``."""
        if a_priori.ratio_exponent is None:
            return None
        with self._fold_headroom_lock:
            headroom = _lru_get(self._fold_headroom, key)
        if not headroom:
            return None
        guess = a_priori.rescaled(a_priori.scale_exponent - headroom, per_batch)
        return guess if isinstance(guess, _FoldSpec) else None

    def _fold_settled(
        self,
        run: _DijRun,
        spec: _FoldSpec,
        a_priori: _FoldSpec,
        key: tuple[object, ...],
        passes: int,
    ) -> _DijRun:
        """Record the pass a call returns and remember where it settled (zero weights: not)."""
        run.fold_spec, run.fold_passes = spec, passes
        if a_priori.ratio_exponent is not None:
            headroom = a_priori.scale_exponent - spec.scale_exponent
            with self._fold_headroom_lock:
                if headroom > 0:
                    _lru_put(self._fold_headroom, key, headroom, _FOLD_MEMORY_KEYS)
                else:
                    self._fold_headroom.pop(key, None)
        return run

    def _fold_dense(
        self,
        run_pass: Callable[[np.ndarray | wp.array | _FoldSpec], _DijRun],
        weights: np.ndarray | wp.array,
        key: tuple[object, ...],
        passes: int,
    ) -> _DijRun:
        """Run a call's dense-fold fallback; a call that ran dense leaves no memory."""
        with self._fold_headroom_lock:
            self._fold_headroom.pop(key, None)
        run = run_pass(weights)
        run.fold_passes = passes
        return run

    def _call_devices(self, devices: Sequence[str] | None) -> list[str]:
        """Return the devices a Dij-family call runs on: de-duplicated, in order, not empty."""
        device_list = [self.device] if devices is None else list(dict.fromkeys(devices))
        if not device_list:
            raise ValueError("devices must name at least one device")
        return device_list

    def _fold_spec(
        self,
        weights: np.ndarray | wp.array,
        scoring: ScoringGeometry,
        per_batch: int,
        source: BeamletSource,
        devices: Sequence[str] | None = None,
    ) -> _FoldSpec | None:
        """Put the weights on a device and derive the deposit fold's scale ``K`` there.

        Only a device the call runs on (``devices``, resolved as the call resolves it)
        is touched, as on the dense fold: host weights go to the first listed device
        (a shard there reads them in place), device weights stay where they are if
        that device is listed and are copied to the first listed device otherwise.
        The engine's own device is used only when ``devices`` is ``None``, where it
        is the call's device. ``K`` depends on the weights only through
        the exact octave of ``max |a_v| / m_v`` (:func:`_fold_ratio_octaves`), which is
        decided by exact comparisons rather than by this module's fast_math division,
        so host weights and device weights — on whichever device — give the same
        ``K``. The per-voxel coefficients are then formed on each transporting
        device from the same weights, so the results are bit-identical.

        The octave of the smallest ratio sets the band count (:func:`_fold_bands`);
        returns ``None`` (logged) when the range needs more than
        :data:`_FOLD_BANDS_MAX` bands or a scale would leave the float64 normal
        range (:func:`_fold_plan`): the caller then runs the dense fold.
        """
        listed = self._call_devices(devices)
        if isinstance(weights, wp.array):
            device = next((d for d in listed if wp.get_device(d) == weights.device), listed[0])
            same = wp.get_device(device) == weights.device
            flat = weights if same else wp.clone(weights, device=device)
        else:
            device = listed[0]
            flat = wp.array(weights.reshape(-1), dtype=wp.float64, device=device)
        _, voxel_mass = self._upload_scoring(scoring, device)
        try:
            octaves = _fold_ratio_octaves(flat, voxel_mass, device)
        except _FoldRangeError as exc:
            _log_dense_fallback(str(exc))
            return None
        if octaves is None:
            zero = _FoldSpec.banded(flat, 0, None, None, per_batch)  # all coefficients 0
            assert isinstance(zero, _FoldSpec)
            return zero
        e, f = octaves
        k = _fold_scale_exponent(e, per_batch, source.max_energy)
        spec = _FoldSpec.banded(flat, k, e, f, per_batch)
        if isinstance(spec, str):
            span = f"|a/m| over the weighted voxels spans 2**{f - 1} to 2**{e}"
            _log_dense_fallback(f"{span}: {spec}")
            return None
        return spec

    def _plan_group_size(
        self,
        beamlet_group_size: int | None,
        *,
        device_list: Sequence[str],
        n_beamlets: int,
        n_histories_per_beamlet: int,
        n_batches: int,
        concurrent_batches: int,
        n_voxels: int,
        reduction: _Reduction,
        max_energy: float,
        sizing: _QueueSizing,
    ) -> int:
        """Return the beamlet group size a call runs at: scheduling only, bit-inert.

        ``None`` auto-sizes from device memory (``reduction.fit_group_size``:
        :func:`_auto_group_size`, or :func:`_auto_fold_group_size` for the deposit
        fold, whose fit is otherwise every beamlet); the fold's auto group is then cut
        to one group per device, and further once a group would exceed
        ``fold_group_histories`` histories (``share_group_size``,
        :func:`_shard_group_size`). Auto-sized or explicit, a
        batch block stays inside the int32 history index
        (:func:`_index_safe_group_size`), and a deposit-fold group inside what its
        int64 energy books hold at unit weight (``bound_group_size``,
        :func:`_book_safe_group_size`; the dense paths' groups are capped by memory,
        :data:`_GROUP_SIZE_CAP` and their maps' int32 index). ``sizing`` is the run's
        queue rule, whose footprint is charged before the maps.
        """
        per_batch = n_histories_per_beamlet // n_batches
        if beamlet_group_size is None:
            # One shared size for every device: group_starts partitions the beamlet
            # axis once, so a multi-device set takes the tightest device's fit. The
            # queues are charged before the dense budget: they scale with the chunk
            # size and, at the auto chunk size, are the same order as the dense maps.
            # ``n_beamlets * per_batch`` bounds the block a group can ever launch, so
            # this over- rather than under-states the queue cost.
            def _fit(d: str) -> int:
                lanes_d = min(concurrent_batches, n_batches) if wp.get_device(d).is_cuda else 1
                chunk_d = min(self._chunk_histories(d, sizing.factor), n_beamlets * per_batch)
                free = _device_free_bytes(d)
                if free > 0:
                    # The shard refits the engine's idle pooled queues to its own
                    # size (releasing the rest) before allocating, so they budget
                    # as free: the group size a fresh engine gets.
                    free += self._idle_workspace_bytes(d)
                return reduction.fit_group_size(
                    free,
                    n_beamlets=n_beamlets,
                    n_voxels=n_voxels,
                    lanes=lanes_d,
                    queue_bytes=_queue_bytes(sizing.histories(chunk_d), sizing.factor, lanes_d),
                )

            beamlet_group_size = reduction.share_group_size(
                min(_fit(d) for d in device_list),
                n_beamlets,
                len(device_list),
                n_histories_per_beamlet,
                self.fold_group_histories,
            )

        # Auto-sized or explicit, one batch's block must stay inside the generators'
        # int32 history index; past it the index wraps and histories land in other
        # columns with no error. Bit-inert, like every grouping.
        beamlet_group_size = _index_safe_group_size(beamlet_group_size, per_batch)
        return reduction.bound_group_size(
            beamlet_group_size,
            n_histories_per_beamlet=n_histories_per_beamlet,
            max_energy=max_energy,
            n_voxels=n_voxels,
        )

    def _compute_dij(
        self,
        source: BeamletSource,
        *,
        n_histories_per_beamlet: int,
        n_batches: int,
        seed: int,
        pcut: float,
        ecut: float,
        transport_electrons: bool,
        truncation: float,
        correlated: bool,
        beamlet_group_size: int | None,
        scoring_grid: ScoringGrid | None,
        scoring_mode: str,
        step_energy_fraction: float | None,
        deposit_resolution_cm: float | None,
        matching_voxel_tolerance: MatchingVoxelTolerance,
        msc_model: str,
        devices: Sequence[str] | None,
        concurrent_batches: int,
        progress: ProgressCallback | None,
        physics: PhysicsOptions | str,
        device_blocks: bool,
        truncation_mode: TruncationMode = "hard",
        region_masks: Mapping[str, npt.ArrayLike] | None = None,
        voxel_mask: npt.ArrayLike | None = None,
        storage: DijStorage = "full",
        contraction: np.ndarray | wp.array | _FoldSpec | None = None,
        emitter: _Ticker | None = None,
    ) -> _DijRun:
        """Validate, schedule and run every beamlet group; merge shards and books.

        ``emitter`` replaces the call's own ``ProgressEmitter(progress, ...)``, for a
        caller that spans several runs with one progress (``progress`` is then unused).

        Everything :meth:`run_dij`, :meth:`run_dij_device` and
        :meth:`run_beamlet_contraction` share. The Dij paths differ only in where
        the per-group blocks end up (``device_blocks``) and how they are
        concatenated; ``contraction`` (voxel weights, scoring-grid shape) switches
        the per-group reduction from dense columns to their contraction, whose
        blocks are ``(values, sigma)`` per group — a :class:`_FoldSpec` to the
        deposit fold, which keeps no dense map at all (:func:`_reduction_for`).
        Transport, routes and the history mapping are identical in all of them.
        """
        check_launch_domain(self.cross_sections, source.max_energy)
        # The host assembler's own check, made before any transport so the device
        # path (which has no assembler) refuses a bad argument equally early.
        check_truncation(truncation, truncation_mode)
        check_storage(storage)
        if n_histories_per_beamlet < 1:
            raise ValueError(
                f"need at least one history per beamlet, got {n_histories_per_beamlet}"
            )
        if n_histories_per_beamlet % n_batches != 0:
            raise ValueError(
                f"n_histories_per_beamlet={n_histories_per_beamlet} not divisible by "
                f"n_batches={n_batches}; unequal batches would weight batch means inconsistently"
            )
        if beamlet_group_size is not None and beamlet_group_size < 1:
            raise ValueError(f"need a positive beamlet group size, got {beamlet_group_size}")
        if concurrent_batches < 1:
            raise ValueError(f"need at least one lane, got concurrent_batches={concurrent_batches}")
        dose_to_water = 1 if validate_scoring_mode(scoring_mode, transport_electrons) else 0
        msc_model_gs = _validate_msc_model(msc_model)
        if step_energy_fraction is None:
            step_energy_fraction = default_step_energy_fraction(msc_model)
        if deposit_resolution_cm is not None and deposit_resolution_cm <= 0.0:
            raise ValueError(f"deposit resolution must be positive, got {deposit_resolution_cm}")
        # One float travels to the kernels; non-positive is the single-midpoint
        # sentinel, matching pyradmc.transport.electron.substep_pieces.
        deposit_resolution = 0.0 if deposit_resolution_cm is None else deposit_resolution_cm
        check_matching_voxel_tolerance(matching_voxel_tolerance)
        # A beamlet source declares its kinds (undeclared: photons). The tables are
        # built to the run's energy ceiling, as in run().
        kinds = run_primary_kinds(source, "photon")
        resolved = resolve_physics(
            physics,
            max_energy_mev=source.max_energy,
            primary_kinds=kinds,
            world=self._world(),
            entry="dij",
        )
        _kernel_physics_codes(resolved)
        table_energy = run_energy_ceiling(source.max_energy, kinds, resolved)
        widened = covering_engine(self, table_energy)
        if widened is not None:
            return widened._compute_dij(
                source,
                n_histories_per_beamlet=n_histories_per_beamlet,
                n_batches=n_batches,
                seed=seed,
                pcut=pcut,
                ecut=ecut,
                transport_electrons=transport_electrons,
                truncation=truncation,
                correlated=correlated,
                beamlet_group_size=beamlet_group_size,
                scoring_grid=scoring_grid,
                scoring_mode=scoring_mode,
                step_energy_fraction=step_energy_fraction,
                deposit_resolution_cm=deposit_resolution_cm,
                matching_voxel_tolerance=matching_voxel_tolerance,
                msc_model=msc_model,
                devices=devices,
                concurrent_batches=concurrent_batches,
                progress=progress,
                physics=physics,
                device_blocks=device_blocks,
                truncation_mode=truncation_mode,
                region_masks=region_masks,
                voxel_mask=voxel_mask,
                storage=storage,
                contraction=contraction,
                emitter=emitter,
            )
        if kinds != frozenset({"photon"}) and source.warp_beamlet_sampler is not None:
            # The in-kernel sampler's signature returns no kind; it would start
            # every primary as a photon. Refuse rather than transport the wrong kind.
            raise ValueError(
                f"a warp_beamlet_sampler emits photons only, but this source declares "
                f"{sorted(kinds)}; drop the sampler to use the pre-sampling route"
            )
        logger.info("physics models: %s (%s)", resolved.summary(), resolved.reason)
        matching = self._matching(matching_voxel_tolerance, source.max_energy, kinds)
        matching_tolerance = _matching_tolerance_arg(matching[0])

        scoring = self._scoring_geometry(scoring_grid)
        n_beamlets = source.n_beamlets
        per_batch = n_histories_per_beamlet // n_batches
        regions = region_voxel_indices(region_masks, scoring.shape)
        stored_voxels = dij_voxel_mask(voxel_mask, scoring.shape)

        device_list = self._call_devices(devices)

        # Only an auto-sized group may shrink to fit a device-resident matrix
        # (_DeviceOutputPlan); an explicit one is used as given, bar the index caps.
        group_size_auto = beamlet_group_size is None

        if n_histories_per_beamlet > _MAX_BLOCK_HISTORIES:
            raise ValueError(
                f"{n_histories_per_beamlet} histories per beamlet exceed the kernels' "
                f"int32 history index ({_MAX_BLOCK_HISTORIES}); split the run into "
                "independently seeded calls"
            )
        # The scoring index and the dense group maps are int32 (deposit offset, fold,
        # finalize, column maximum, truncation sweeps and compaction cursors): refuse a
        # grid of which one column cannot fit; _plan_group_size caps the dense paths'
        # group so ``group * n_voxels`` stays inside it.
        if scoring.n_voxels > _MAX_DENSE_ENTRIES:
            raise ValueError(
                f"{scoring.n_voxels} scoring voxels exceed the kernels' int32 dense-map "
                f"index ({_MAX_DENSE_ENTRIES}) for even one column; coarsen scoring_grid"
            )
        reduction = _reduction_for(
            contraction,
            truncation=truncation,
            device_blocks=device_blocks,
            truncation_mode=truncation_mode,
            seed=seed,
            group_size_auto=group_size_auto,
            regions=regions,
            stored_voxels=stored_voxels,
            storage=storage,
        )
        beamlet_group_size = self._plan_group_size(
            beamlet_group_size,
            device_list=device_list,
            n_beamlets=n_beamlets,
            n_histories_per_beamlet=n_histories_per_beamlet,
            n_batches=n_batches,
            concurrent_batches=concurrent_batches,
            n_voxels=scoring.n_voxels,
            reduction=reduction,
            max_energy=source.max_energy,
            sizing=self._queue_sizing(table_energy, ecut),
        )

        # Beamlet groups are independent — no cross-group reduction — so sharding them
        # over devices needs no communication at all. Assignment is greedy from a
        # shared ordered queue: a device pulls the next group the moment it is free,
        # so an idle device always takes new work before any deeper concurrency
        # (batch lanes) on a busy one — the scheduling preference this engine
        # promises. Each column is computed wholly on one device, so scheduling can
        # never change a column's value on a given device, only which device
        # produces it (test-pinned). Over *identical* devices the whole Dij is
        # therefore bit-identical however the pulls interleave; over a mixed set
        # (e.g. cuda + cpu) the column-to-device assignment is timing-dependent run
        # to run, each column still bit-equal to a whole run of its computing device
        # — pass a single device where strict run-to-run reproducibility on mixed
        # hardware matters. The energy books are exact integer quanta either way.
        # The queue is a cursor over the beamlet axis and a pull names its size: a
        # shard pulls ``beamlet_group_size`` columns (the last group may be short),
        # except that a device-resident Dij may shrink its later groups to fit
        # (_DeviceOutputPlan). Bit-inert either way: every column is computed whole.
        cursor = 0
        cursor_lock = threading.Lock()

        def _next_group(size: int) -> tuple[int, int] | None:
            nonlocal cursor
            with cursor_lock:
                if cursor >= n_beamlets:
                    return None
                start, cursor = cursor, min(cursor + size, n_beamlets)
                return start, cursor - start

        provenance = self._provenance(
            seed,
            pcut,
            ecut,
            msc_model,
            step_energy_fraction,
            deposit_resolution_cm,
            resolved,
            matching,
            devices=device_list,
        )

        if emitter is None:
            emitter = ProgressEmitter(progress, n_beamlets * n_histories_per_beamlet)
        args = dict(
            source=source,
            n_histories_per_beamlet=n_histories_per_beamlet,
            n_batches=n_batches,
            per_batch=per_batch,
            seed=seed,
            pcut=pcut,
            ecut=ecut,
            step_energy_fraction=step_energy_fraction,
            deposit_resolution=deposit_resolution,
            matching_tolerance=matching_tolerance,
            msc_model_gs=msc_model_gs,
            physics=resolved,
            table_energy=table_energy,
            transport_electrons=transport_electrons,
            correlated=correlated,
            beamlet_group_size=beamlet_group_size,
            scoring=scoring,
            dose_to_water=dose_to_water,
            concurrent_batches=concurrent_batches,
            emitter=emitter,
            reduction=reduction,
        )
        # Every kernel is loaded and looked up here whenever any host thread beyond
        # this one will launch (device workers or batch lanes): neither is thread-safe
        # in warp (see _ready_kernels). Everything after takes its device explicitly,
        # so the threads share no warp state.
        if len(device_list) > 1 or concurrent_batches > 1:
            # A non-default physics model has its kernel in a module of its own
            # (kernels.make_photon_kernel, kernels.make_electron_kernel); a wrapped
            # user sampler becomes a kernel here, not on the first worker to need it.
            codes = _kernel_physics_codes(resolved)
            made_kernels = [
                kernels.make_photon_kernel(codes["pair"], codes["air_gap"]),
                *(
                    kernels.make_electron_kernel(
                        codes["bremsstrahlung"],
                        codes["positron"],
                        codes["air_gap"],
                        field=self._field_kernel,
                        matching=matching_tolerance >= 0.0,
                        leptons=leptons,
                    )
                    for leptons in _lepton_launches(codes["positron"])
                ),
            ]
            if source.warp_beamlet_sampler is not None:
                made_kernels.append(
                    kernels.make_beamlet_generator_kernel(source.warp_beamlet_sampler)
                )
            worker_modules: list[ModuleType] = [kernels]
            if aperture.is_device_edge_set(source):
                worker_modules.append(aperture)
            if truncation_mode == "stochastic":
                worker_modules.append(sparsify)
            if regions is not None:
                from pyradmc.backends.warp import region_tally

                worker_modules.append(region_tally)
            if stored_voxels is not None or storage == "compact":
                worker_modules.append(dij_output)
            if type(source) is SegmentedFanSource:
                from pyradmc.backends.warp import segments

                worker_modules.append(segments)
            for d in device_list:
                _ready_kernels(d, worker_modules, made_kernels)
        if len(device_list) == 1:
            shard_results = [self._run_dij_shard(device_list[0], _next_group, **args)]
        else:
            # One host thread per device: warp launches are asynchronous but the drain
            # loop's count readbacks block, so a single thread would serialize the
            # devices on those readbacks.
            with ThreadPoolExecutor(max_workers=len(device_list)) as pool:
                futures = [
                    pool.submit(self._run_dij_shard, d, _next_group, **args) for d in device_list
                ]
                shard_results = [f.result() for f in futures]

        # Energy books in exact integer quanta (Python ints, unbounded), converted
        # to MeV once at the end: float accumulation order would otherwise make
        # the tallies — unlike the matrix — depend on the group size. Summed over
        # shards in device-list order, so the books do not depend on which device
        # finished first.
        deposited_quanta = sum(r.deposited_quanta for r in shard_results)
        escaped_quanta = sum(r.escaped_quanta for r in shard_results)
        unscored_quanta = sum(r.unscored_quanta for r in shard_results)
        emitted_quanta = sum(r.emitted_quanta for r in shard_results)
        emitted_energy = sum(r.emitted_energy for r in shard_results)

        use_lattice = type(source) is BeamletGridSource  # exact type: see run()
        if use_lattice:
            emitted_energy = n_beamlets * n_histories_per_beamlet * source.max_energy
        elif emitted_quanta:
            emitted_energy = float(emitted_quanta) * ENERGY_QUANTUM_MEV
        blocks = {gs: block for r in shard_results for gs, block in r.blocks.items()}
        region_tallies = None
        if regions is not None:
            sums = np.zeros((len(regions), n_beamlets, n_batches))
            for r in shard_results:
                for gs, block in r.region_sums.items():
                    sums[:, gs : gs + block.shape[1], :] = block
            region_tallies = {
                name: RegionTally(n_voxels=int(idx.size), batch_sums=sums[i].copy())
                for i, (name, idx) in enumerate(regions.items())
            }
        return _DijRun(
            blocks=blocks,
            group_starts=sorted(blocks),
            devices=device_list,
            grid_shape=scoring.shape,
            provenance=provenance,
            energy_emitted=emitted_energy,
            energy_deposited=deposited_quanta * ENERGY_QUANTUM_MEV,
            energy_escaped=escaped_quanta * ENERGY_QUANTUM_MEV,
            energy_unscored=unscored_quanta * ENERGY_QUANTUM_MEV,
            fold_abs_quanta_max=max(r.fold_abs_quanta_max for r in shard_results),
            region_tallies=region_tallies,
            voxel_mask=stored_voxels,
        )

    def _run_dij_shard(
        self,
        device: str,
        next_group: Callable[[int], tuple[int, int] | None],
        *,
        source,
        n_histories_per_beamlet: int,
        n_batches: int,
        per_batch: int,
        seed: int,
        pcut: float,
        ecut: float,
        step_energy_fraction: float,
        deposit_resolution: float,
        matching_tolerance: float,
        msc_model_gs: int,
        physics: ResolvedPhysics,
        table_energy: float,
        transport_electrons: bool,
        correlated: bool,
        beamlet_group_size: int,
        scoring: ScoringGrid,
        dose_to_water: int,
        concurrent_batches: int,
        emitter: _Ticker,
        reduction: _Reduction,
    ) -> _DijShard:
        """Pull beamlet groups from the shared queue and run them on one device.

        Owns every device resource it touches (geometry, tables, queues, dense maps,
        energy counters), so shards on different devices share nothing and may run
        concurrently on their own host threads. Returns the shard's blocks keyed by
        group start, plus its energy books in exact quanta for the caller to merge
        in a device-order-independent way. What a group's batches reduce to — dense
        truncated columns (``run_dij``; ``run_dij_device`` leaves the blocks on the
        device), a dense contraction or the deposit fold — is ``reduction``'s
        (:class:`_ShardReduction`); transport is the same for all of them.
        On a device that reports its free memory, ``run_dij_device`` also books the
        accumulating output (:class:`_DeviceOutputPlan`): later groups shrink when the
        group was auto-sized, or the shard raises ``MemoryError`` before transporting a
        group the matrix cannot hold.

        ``concurrent_batches`` > 1 transports that many batches of the current group
        concurrently, each lane on its own CUDA stream with its own queues, RNG
        slots, and quanta map (``_run_dij_group_lanes``); a cpu device has no
        streams and always runs the sequential path.
        """
        gi, density, material = self._upload_grid(device)
        si, voxel_mass = self._upload_scoring(scoring, device)
        tab = self._upload_tables(
            table_energy, pcut, ecut, device, with_gs=msc_model_gs == 1, physics=physics
        )
        n_beamlets = source.n_beamlets
        n_voxels = scoring.n_voxels
        max_group = min(beamlet_group_size, n_beamlets)
        # The reduction's scoring struct and the int64 entries per beamlet in a lane's quanta map
        # (the scoring voxels of a dense column, or the deposit fold's sub-accumulator
        # block); the deposit fold forms its coefficients on this device here.
        reducer = reduction.open_shard(
            device,
            scoring=scoring,
            si=si,
            voxel_mass=voxel_mass,
            max_group=max_group,
            per_batch=per_batch,
            n_batches=n_batches,
        )
        si = reducer.si
        column = reducer.column
        # Route by capability: the built-in lattice generates in-kernel from analytic
        # bounds; the exact spectral beamlet type generates in-kernel from its
        # uploaded spectrum tables (a subclass keeps pre-sampling — exact-type check,
        # since an emit/sample override must not be bypassed; the host route was
        # measured wall-dominant on CT-grade Dij runs); a source with a
        # warp_beamlet_sampler is generated in-kernel by a wrapped kernel; any other
        # source is host pre-sampled per beamlet and uploaded. Beamlet primaries are
        # photons carrying the source's statistical weight (the built-in routes are
        # unit-weight by construction; the other two take the weight from the
        # sampler/emit, matching the reference Dij). The segmented fan weights each
        # primary by its segment's stack transmission, evaluated in-kernel.
        use_lattice = type(source) is BeamletGridSource  # exact type: see run()
        use_spectral = type(source) is SpectralBeamletSource
        # The segmented fan: exact type *and* exact fan types (the TransmissionMask
        # precedent), so an override of the source or of any segment's fan keeps the
        # host route.
        use_segments = _exact_segments(source)
        beamlet_generator = None
        spectral_tables = None
        segment_upload = None
        in_kernel_builtin = use_lattice or use_spectral or use_segments
        if not in_kernel_builtin and source.warp_beamlet_sampler is not None:
            beamlet_generator = kernels.make_beamlet_generator_kernel(source.warp_beamlet_sampler)
        # A set of fan edges (exact types) generates in-kernel from one uploaded
        # edge set: the host route seeded and drained the queues once per edge.
        use_edges = aperture.is_device_edge_set(source)
        edge_set = None
        if use_edges:
            edge_set = aperture.upload_edge_set(source, device)
        if use_segments:
            # One stack layout + per-segment settings + the pre-solve's attenuation
            # table, uploaded once per shard: every group indexes it by segment.
            from pyradmc.backends.warp.segments import upload_segmented_fan

            segment_upload = upload_segmented_fan(source, device)
        if use_spectral:
            spectral_tables = self._spectral_tables(source.spectrum, device)
        shard = _DijShard()
        deposited_quanta = 0
        escaped_quanta = 0
        unscored_quanta = 0

        # Group-invariant device buffers, allocated once at the largest group's size
        # and reused per group. Allocating these *inside* the loop costs twice their
        # footprint at the peak: the successor is allocated while the predecessor is
        # still referenced. A trailing short group uses a prefix of each buffer, which
        # is why every launch below is dimensioned from ``group`` rather than from the
        # buffer length.
        #
        # The batch axis is streamed, not stored: ``edep`` holds one batch at a time
        # and each batch is folded into the running float64 sums (a Dij's s1/s2), so
        # the dense cost is group * n_voxels * (8 + 8 + 8) independent of n_batches,
        # rather than group * n_batches * n_voxels * 8. s1/s2 are then overwritten in
        # place with the mean/sigma they imply (see the finalize_run launch), so the
        # group needs no separate dense output maps.
        sizing = self._queue_sizing(table_energy, ecut)
        shard_chunk = self._chunk_histories(device, sizing.factor)
        max_capacity = sizing.capacity(max(1, min(shard_chunk, max_group * per_batch)))
        # A cpu device has no streams; lanes beyond the first would serialize on the
        # single device queue anyway, so they collapse to the sequential path.
        lanes = 1
        if concurrent_batches > 1 and wp.get_device(device).is_cuda:
            lanes = min(concurrent_batches, n_batches)
        # Queues, RNG slots and counters come from the engine's resident pool, one
        # workspace per lane, shared with run(). The dense group maps stay per call:
        # their size is budgeted from free memory at the call, and parking up to half
        # the card between calls would starve whatever runs next.
        workspaces = self._acquire_workspaces(device, lanes, max_capacity, sizing.factor)
        counters = workspaces[0]
        fold_stream = counters.fold_stream() if lanes > 1 else None
        counters.clear_books()
        escaped = counters.book("escaped")
        unscored = counters.book("unscored")
        deposited = counters.book("deposited")
        violations = counters.book("violations")  # zeroed with the book
        emitted_counter = None
        if beamlet_generator is not None or use_spectral or use_segments or use_edges:
            emitted_counter = counters.book("emitted")
        total_q = counters.book("total_q")
        lane_resources = _open_shard_maps(
            reducer, workspaces, lanes, max_group, n_voxels, total_q, device
        )

        route_args = dict(
            source=source,
            beamlet_generator=beamlet_generator,
            emitted_counter=emitted_counter,
            use_lattice=use_lattice,
            use_spectral=use_spectral,
            use_segments=use_segments,
            spectral_tables=spectral_tables,
            use_edges=use_edges,
            edge_set=edge_set,
            seed=seed,
            n_per=n_histories_per_beamlet,
            per_batch=per_batch,
            correlated=correlated,
            gi=gi,
            si=si,
            density=density,
            material=material,
            tab=tab,
            escaped=escaped,
            unscored=unscored,
            deposited=deposited,
            violations=violations,
            pcut=pcut,
            ecut=ecut,
            step_energy_fraction=step_energy_fraction,
            deposit_resolution=deposit_resolution,
            matching_tolerance=matching_tolerance,
            msc_model_gs=msc_model_gs,
            transport_electrons=transport_electrons,
            dose_to_water=dose_to_water,
            device=device,
        )
        # The deposit fold ticks once per batch of a group (its ``block_histories``),
        # the other reductions once per group: a fold group may be the whole call,
        # which then ticked only on return.
        batch_emitter = emitter if reducer.ticks_per_batch else None

        reducer.plan_output(lanes=lanes, max_group=max_group, n_beamlets=n_beamlets)

        while (pulled := next_group(beamlet_group_size)) is not None:
            group_start, group = pulled
            block_histories = group * per_batch  # one batch's block
            chunk = min(shard_chunk, block_histories)
            # The per-group upload for whichever in-kernel route is active: analytic
            # bounds for the lattice, aperture centres for the spectral fan.
            group_arrays = None
            if use_lattice:
                group_arrays = self._upload_lattice_bounds(source, group_start, group, device)
            elif use_spectral:
                group_arrays = self._upload_spectral_centers(source, group_start, group, device)
            elif use_segments:
                group_arrays = segment_upload  # shard-wide; segments index it directly
            # Clear only what this group uses: the maps are allocated at max_group,
            # so zero_() would charge a trailing short group the full group's clear.
            # Every launch below is dimensioned from ``group``, so the tail beyond it
            # is never read.
            span = group * column
            reducer.begin_group(group)
            # The fold resets every entry it consumes, so a quanta map only needs
            # clearing once per group rather than once per batch. It is still cleared
            # here rather than relying on the reset alone: a shorter group resets only
            # its own prefix, and the buffer should not depend on a short group always
            # being the last one. Each lane keeps its own map, so clear them all.
            for res in lane_resources:
                wp.launch(kernels.fill_int64, dim=span, inputs=[res.edep, 0], device=device)
            counters.clear_pass_books()  # escaped, unscored, deposited, total_q

            if lanes == 1:
                # One drain per batch, folded into the running sums before the next
                # batch reuses edep. Batch order is the fold order.
                res = lane_resources[0]
                # The pre-sampled route samples ahead across the group's batches.
                plan = None
                if not (in_kernel_builtin or beamlet_generator is not None):
                    plan = _PresampledPlan(
                        source,
                        seed,
                        group_start,
                        group,
                        n_histories_per_beamlet,
                        per_batch,
                        correlated,
                        chunk,
                        n_batches,
                    )
                for batch in range(n_batches):
                    shard.emitted_energy += self._run_dij_batch(
                        res,
                        group_start,
                        group,
                        batch,
                        chunk,
                        block_histories,
                        group_arrays,
                        presampled_plan=plan,
                        **route_args,
                    )
                    reducer.close_batch(res.edep, group, None, batch)
                    if batch_emitter is not None:
                        batch_emitter.tick(block_histories)
            else:
                self._run_dij_group_lanes(
                    lane_resources,
                    fold_stream,
                    group_start,
                    group,
                    n_batches,
                    chunk,
                    block_histories,
                    group_arrays,
                    shard,
                    route_args,
                    reducer,
                    batch_emitter,
                )

            if lanes > 1:
                # Order the lanes' streams before the default-stream reduction. The
                # sequential path needs nothing here: every launch it made is on the
                # default stream, and the readbacks below synchronize that stream.
                wp.synchronize_device(device)
            block, books = reducer.finish_group(group_start, group, counters, shard)
            # total_q summed the physical quanta over the batch loop (dose-to-medium
            # book); dose-to-water uses its counter.
            if dose_to_water != 0:
                deposited_quanta += books["deposited"]
            else:
                deposited_quanta += books["total_q"]
            escaped_quanta += books["escaped"]
            unscored_quanta += books["unscored"]
            # The deposit fold's whole-call maximum; zero on the other reductions,
            # which never write it.
            shard.fold_abs_quanta_max = books["fold_q_max"]
            shard.blocks[group_start] = block
            if batch_emitter is None:
                # Tick only now, with the group *complete*. Ticking right after
                # transport instead charged each group's reduction, truncation and
                # readback to its successor's interval: the first group then reported
                # a rate no later one could reach, and the final group's share landed
                # after the last tick as silence at 100 percent. The readback is part
                # of the group's cost, so the tick follows it; ``numpy()`` has already
                # synchronized, so this still lands on an existing hard sync and adds
                # none. On the device path the last sync is the per-chunk counts
                # readback, so the tick lands with only the (small) compaction launch
                # still in flight.
                emitter.tick(group * n_histories_per_beamlet)

            # Before the next pull: shrink the groups still to come, or raise before
            # transporting one the matrix cannot hold (a device-resident Dij only).
            planned = reducer.next_group_size(max_group)
            if planned < max_group:
                beamlet_group_size = max_group = planned
                # Release the wider maps, every alias included, before allocating the
                # narrower ones: the plan counted them as given back.
                lane_resources = res = None
                reducer.release_maps()
                lane_resources = _open_shard_maps(
                    reducer, workspaces, lanes, max_group, n_voxels, total_q, device
                )

        shard.deposited_quanta = deposited_quanta
        shard.escaped_quanta = escaped_quanta
        shard.unscored_quanta = unscored_quanta
        if emitted_counter is not None:
            shard.emitted_quanta = counters.read_books()["emitted"]
        self._release_workspaces(device, workspaces)
        return shard

    def _run_dij_batch(
        self,
        res: _LaneResources,
        group_start,
        group,
        batch,
        chunk,
        block_histories,
        group_arrays,
        *,
        source,
        beamlet_generator,
        emitted_counter,
        use_lattice,
        use_spectral,
        use_segments,
        spectral_tables,
        use_edges,
        edge_set,
        seed,
        n_per,
        per_batch,
        correlated,
        gi,
        si,
        density,
        material,
        tab,
        escaped,
        unscored,
        deposited,
        violations,
        pcut,
        ecut,
        step_energy_fraction,
        deposit_resolution,
        matching_tolerance,
        msc_model_gs,
        transport_electrons,
        dose_to_water,
        device,
        presampled_plan=None,
    ) -> float:
        """Generate and drain one batch of one group with a lane's resources.

        The single routing point for the five generation routes; sequential and
        lane execution differ only in which :class:`_LaneResources` they pass.
        ``group_arrays`` carries the active in-kernel route's upload: lattice
        bounds or spectral aperture centres per group, or the segmented fan's
        shard-wide :class:`~pyradmc.backends.warp.segments.SegmentedFanUpload`.
        Returns the batch's host-summed emitted energy (nonzero only on the
        pre-sampled route; the in-kernel routes book emitted energy on the
        device).
        """
        if use_lattice:
            self._generate_group_lattice(
                source,
                group_arrays,
                group_start,
                group,
                seed,
                n_per,
                per_batch,
                batch,
                correlated,
                chunk,
                block_histories,
                gi,
                si,
                density,
                material,
                tab,
                res.queues,
                res.slots,
                res.edep,
                escaped,
                unscored,
                deposited,
                violations,
                pcut,
                ecut,
                step_energy_fraction,
                deposit_resolution,
                matching_tolerance,
                msc_model_gs,
                transport_electrons,
                dose_to_water,
                device,
                res.stream,
                res.workspace,
            )
            return 0.0
        if use_spectral:
            self._generate_group_spectral(
                source,
                spectral_tables,
                group_arrays,
                group_start,
                group,
                seed,
                n_per,
                per_batch,
                batch,
                correlated,
                chunk,
                block_histories,
                gi,
                si,
                density,
                material,
                tab,
                res.queues,
                res.slots,
                res.edep,
                escaped,
                unscored,
                deposited,
                violations,
                pcut,
                ecut,
                step_energy_fraction,
                deposit_resolution,
                matching_tolerance,
                msc_model_gs,
                transport_electrons,
                dose_to_water,
                emitted_counter,
                device,
                res.stream,
                res.workspace,
            )
            return 0.0
        if use_segments:
            self._generate_group_segments(
                source,
                group_arrays,
                group_start,
                group,
                seed,
                n_per,
                per_batch,
                batch,
                correlated,
                chunk,
                block_histories,
                gi,
                si,
                density,
                material,
                tab,
                res.queues,
                res.slots,
                res.edep,
                escaped,
                unscored,
                deposited,
                violations,
                pcut,
                ecut,
                step_energy_fraction,
                deposit_resolution,
                matching_tolerance,
                msc_model_gs,
                transport_electrons,
                dose_to_water,
                emitted_counter,
                device,
                res.stream,
                res.workspace,
            )
            return 0.0
        if use_edges:
            self._generate_group_edges(
                edge_set,
                group_start,
                seed,
                n_per,
                per_batch,
                batch,
                correlated,
                chunk,
                block_histories,
                gi,
                si,
                density,
                material,
                tab,
                res.queues,
                res.slots,
                res.edep,
                escaped,
                unscored,
                deposited,
                violations,
                pcut,
                ecut,
                step_energy_fraction,
                deposit_resolution,
                matching_tolerance,
                msc_model_gs,
                transport_electrons,
                dose_to_water,
                emitted_counter,
                device,
                res.stream,
                res.workspace,
            )
            return 0.0
        if beamlet_generator is not None:
            self._generate_group_beamlet_wrapped(
                beamlet_generator,
                group_start,
                group,
                seed,
                n_per,
                per_batch,
                batch,
                correlated,
                chunk,
                block_histories,
                gi,
                si,
                density,
                material,
                tab,
                res.queues,
                res.slots,
                res.edep,
                escaped,
                unscored,
                deposited,
                violations,
                pcut,
                ecut,
                step_energy_fraction,
                deposit_resolution,
                matching_tolerance,
                msc_model_gs,
                transport_electrons,
                dose_to_water,
                emitted_counter,
                device,
                res.stream,
                res.workspace,
            )
            return 0.0
        return self._generate_group_presampled(
            source,
            group_start,
            group,
            seed,
            n_per,
            per_batch,
            batch,
            correlated,
            chunk,
            gi,
            si,
            density,
            material,
            tab,
            res.queues,
            res.slots,
            res.edep,
            escaped,
            unscored,
            deposited,
            violations,
            pcut,
            ecut,
            step_energy_fraction,
            deposit_resolution,
            matching_tolerance,
            msc_model_gs,
            transport_electrons,
            dose_to_water,
            device,
            res.stream,
            res.workspace,
            presampled_plan,
        )

    def _run_dij_group_lanes(
        self,
        lane_resources,
        fold_stream,
        group_start,
        group,
        n_batches,
        chunk,
        block_histories,
        group_arrays,
        shard,
        route_args,
        reducer: _ShardReduction,
        batch_emitter: _Ticker | None = None,
    ) -> None:
        """Transport up to ``len(lane_resources)`` batches of one group concurrently.

        Each lane is a host thread driving its own CUDA stream: lane ``l`` takes
        batches ``l, l+lanes, ...``, so the batch-to-lane map is static and the
        transports are fully independent (private queues, slots, quanta map; the
        shared energy counters take int64 atomics, order-independent by integer
        associativity).

        The one float64 reduction — the fold of batch sums into the running sums
        (``reducer.close_batch``) — is forced into batch order: a lane finishing
        batch ``b`` waits its turn on the shared counter, issues the fold on the
        single fold stream, and synchronizes it before releasing the next turn (and
        before reusing its own quanta map).
        The fold sequence is therefore the identical left fold the sequential path
        performs, which is what makes ``concurrent_batches`` bitwise inert
        (test-pinned). The wait costs little: folds are one cheap pass over
        ``group * n_voxels`` against a whole batch transport.

        The pre-sampled route's host-side emitted sums are collected per batch and
        folded into the shard in batch order after the join, so that float sum
        cannot depend on lane timing either.

        ``batch_emitter`` (the deposit fold) gets ``block_histories`` per batch once
        that batch is folded, outside the fold turn so that a slow progress callback
        cannot hold up the other lanes' folds.
        """
        device = route_args["device"]
        lanes = len(lane_resources)
        # The group-start zeroing and any bounds upload ran on the default stream;
        # order them before the first lane-stream launch.
        wp.synchronize_device(device)
        state = {"next_fold": 0, "failed": False}
        cond = threading.Condition()
        emitted_by_batch = [0.0] * n_batches

        def lane(lane_index: int) -> None:
            res = lane_resources[lane_index]
            try:
                for b in range(lane_index, n_batches, lanes):
                    # No per-batch clear: the group-start clear ran on the default
                    # stream (ordered by the synchronize above) and every fold since
                    # has reset the entries it consumed. A lane's own fold is awaited
                    # under ``cond`` below before it loops, so its map is clean here.
                    emitted_by_batch[b] = self._run_dij_batch(
                        res,
                        group_start,
                        group,
                        b,
                        chunk,
                        block_histories,
                        group_arrays,
                        **route_args,
                    )
                    # Transport is complete on the device here: the drain loop's
                    # final count readback synchronized the lane stream.
                    with cond:
                        while state["next_fold"] != b and not state["failed"]:
                            cond.wait()
                        if state["failed"]:
                            return
                        reducer.close_batch(res.edep, group, fold_stream, b)
                        wp.synchronize_stream(fold_stream)
                        state["next_fold"] = b + 1
                        cond.notify_all()
                    if batch_emitter is not None:
                        batch_emitter.tick(block_histories)
            except BaseException:
                with cond:
                    state["failed"] = True
                    cond.notify_all()
                raise

        with ThreadPoolExecutor(max_workers=lanes) as pool:
            futures = [pool.submit(lane, index) for index in range(lanes)]
            for f in futures:
                f.result()
        for emitted in emitted_by_batch:
            shard.emitted_energy += emitted

    def _run_forward_batch_lanes(
        self,
        lane_resources,
        fold_stream,
        n_batches,
        per_batch,
        chunk,
        **route_args,
    ) -> float:
        """Transport forward-dose batches concurrently and fold them in batch order.

        This is the open-field twin of :meth:`_run_dij_group_lanes`. Fixed-point
        scoring and the energy books are associative integer atomics; only the
        float64 batch-statistics reduction is order-sensitive, so one fold stream
        consumes completed lane maps in ascending batch order. A lane's map is
        cleared only after its fold has completed and before that lane reuses it.
        """
        device = route_args["device"]
        n_voxels = route_args["n_voxels"]
        voxel_mass = route_args["voxel_mass"]
        s1 = route_args["s1"]
        s2 = route_args["s2"]
        dep_total = route_args["dep_total"]
        emitter = route_args["emitter"]
        lanes = len(lane_resources)
        wp.synchronize_device(device)
        state = {"next_fold": 0, "failed": False}
        cond = threading.Condition()
        emitted_by_batch = [0.0] * n_batches

        def lane(lane_index: int) -> None:
            res = lane_resources[lane_index]
            try:
                for batch in range(lane_index, n_batches, lanes):
                    emitted_by_batch[batch] = self._run_forward_batch(
                        res,
                        batch,
                        per_batch,
                        chunk,
                        **route_args,
                    )
                    # The drain loop's final count readback has synchronized this
                    # lane stream. Wait until every earlier batch has been folded.
                    with cond:
                        while state["next_fold"] != batch and not state["failed"]:
                            cond.wait()
                        if state["failed"]:
                            return
                        _launch(
                            kernels.accumulate_run_batch,
                            n_voxels,
                            [
                                res.edep,
                                voxel_mass,
                                float(per_batch),
                                float(ENERGY_QUANTUM_MEV),
                                s1,
                                s2,
                                dep_total,
                            ],
                            device,
                            fold_stream,
                        )
                        wp.synchronize_stream(fold_stream)
                        # The fold does not reset the forward map (unlike the Dij
                        # fold), so clear it on this lane before its next transport.
                        _launch(kernels.fill_int64, n_voxels, [res.edep, 0], device, res.stream)
                        emitter.tick(per_batch)
                        state["next_fold"] = batch + 1
                        cond.notify_all()
            except BaseException:
                with cond:
                    state["failed"] = True
                    cond.notify_all()
                raise

        with ThreadPoolExecutor(max_workers=lanes) as pool:
            futures = [pool.submit(lane, index) for index in range(lanes)]
            for future in futures:
                future.result()
        return float(sum(emitted_by_batch))

    def _run_forward_batch(
        self,
        res: _LaneResources,
        batch,
        per_batch,
        chunk,
        *,
        source,
        kind,
        primary_kind,
        in_kernel,
        is_device_ps,
        is_spectral,
        is_spectral_mask,
        segment_plan,
        generator,
        spectral_tables,
        mask_table,
        seed,
        gi,
        si,
        density,
        material,
        tab,
        escaped,
        unscored,
        deposited,
        violations,
        pcut,
        ecut,
        step_energy_fraction,
        deposit_resolution,
        matching_tolerance,
        msc_model_gs,
        transport_electrons,
        dose_to_water,
        emitted,
        device,
        **_fold_args,
    ) -> float:
        """Transport one complete forward statistical batch on one lane."""
        history = batch * per_batch
        remaining = per_batch
        emitted_energy = 0.0
        while remaining > 0:
            n_chunk = min(chunk, remaining)
            common = (
                seed,
                history,
                n_chunk,
                gi,
                si,
                density,
                material,
                tab,
                res.queues,
                res.slots,
                res.edep,
                escaped,
                unscored,
                deposited,
                violations,
                pcut,
                ecut,
                step_energy_fraction,
                deposit_resolution,
                matching_tolerance,
                msc_model_gs,
                transport_electrons,
                dose_to_water,
            )
            if in_kernel:
                self._transport_chunk(
                    source,
                    kind,
                    *common,
                    device,
                    res.stream,
                    res.workspace,
                )
            elif is_device_ps:
                self._transport_chunk_device_buffer(
                    source,
                    *common,
                    emitted,
                    device,
                    res.stream,
                    res.workspace,
                )
            elif segment_plan is not None:
                self._transport_chunk_segment_plan(
                    source,
                    segment_plan,
                    *common,
                    emitted,
                    device,
                    res.stream,
                    res.workspace,
                )
            elif is_spectral_mask:
                self._transport_chunk_spectral_mask(
                    source,
                    spectral_tables,
                    mask_table,
                    *common,
                    emitted,
                    device,
                    res.stream,
                    res.workspace,
                )
            elif is_spectral:
                self._transport_chunk_spectral(
                    source,
                    spectral_tables,
                    *common,
                    emitted,
                    device,
                    res.stream,
                    res.workspace,
                )
            elif generator is not None:
                self._transport_chunk_wrapped(
                    generator,
                    *common,
                    emitted,
                    device,
                    res.stream,
                    res.workspace,
                )
            else:
                emitted_energy += self._transport_chunk_presampled(
                    source,
                    *common,
                    device,
                    res.stream,
                    res.workspace,
                    primary_kind=primary_kind,
                )
            history += n_chunk
            remaining -= n_chunk
        return emitted_energy

    # -- internals --------------------------------------------------------------

    def _transport_chunk(
        self,
        source,
        kind,
        seed,
        history_offset,
        n_chunk,
        gi,
        si,
        density,
        material,
        tab,
        queues,
        slots,
        edep,
        escaped,
        unscored,
        deposited,
        violations,
        pcut,
        ecut,
        step_energy_fraction,
        deposit_resolution,
        matching_tolerance,
        msc_model_gs,
        transport_electrons,
        dose_to_water,
        device,
        stream=None,
        workspace=None,
    ) -> None:
        """Generate one chunk of primaries and drain all queues."""
        q_particle, q_particle_alt, q_other, q_other_alt = queues
        for q in queues:
            _reset_count(q, device, stream)

        if kind == PHOTON:
            q_photon, q_photon_alt = q_particle, q_particle_alt
            q_electron, q_electron_alt = q_other, q_other_alt
            target = q_photon
        else:
            q_electron, q_electron_alt = q_particle, q_particle_alt
            q_photon, q_photon_alt = q_other, q_other_alt
            target = q_electron

        self._generate(source, kind, seed, history_offset, n_chunk, target, slots, device, stream)
        _set_count(target, n_chunk, device, stream)

        self._drain_queues(
            q_photon,
            q_photon_alt,
            q_electron,
            q_electron_alt,
            gi,
            si,
            density,
            material,
            tab,
            slots,
            edep,
            escaped,
            unscored,
            deposited,
            violations,
            pcut,
            ecut,
            step_energy_fraction,
            deposit_resolution,
            matching_tolerance,
            msc_model_gs,
            transport_electrons,
            dose_to_water,
            device,
            stream,
            workspace,
        )

    def _transport_chunk_spectral(
        self,
        source,
        spectral_tables,
        seed,
        history_offset,
        n_chunk,
        gi,
        si,
        density,
        material,
        tab,
        queues,
        slots,
        edep,
        escaped,
        unscored,
        deposited,
        violations,
        pcut,
        ecut,
        step_energy_fraction,
        deposit_resolution,
        matching_tolerance,
        msc_model_gs,
        transport_electrons,
        dose_to_water,
        emitted,
        device,
        stream=None,
        workspace=None,
    ) -> None:
        """Generate one spectral-beam chunk in-kernel, then drain all queues.

        Photons only, at fixed thread slots into the photon queue (the mono-beam
        idiom: an explicit count write, no atomics); the kernel books each primary's
        energy into ``emitted``, since a polyenergetic ledger has no analytic total.
        """
        q_photon, q_photon_alt, q_electron, q_electron_alt = queues
        for q in queues:
            _reset_count(q, device, stream)

        sp_edges, sp_cdf = spectral_tables
        focal = source.focal_point
        center = source.center
        u_axis = source.u_axis
        v_axis = source.v_axis
        _launch(
            kernels.generate_spectral_beam,
            n_chunk,
            [
                seed,
                history_offset,
                sp_edges,
                sp_cdf,
                int(sp_cdf.shape[0]),
                focal[0],
                focal[1],
                focal[2],
                center[0],
                center[1],
                center[2],
                u_axis[0],
                u_axis[1],
                u_axis[2],
                v_axis[0],
                v_axis[1],
                v_axis[2],
                source.width_u,
                source.width_v,
                slots,
                q_photon,
                emitted,
            ],
            device,
            stream,
        )
        _set_count(q_photon, n_chunk, device, stream)

        self._drain_queues(
            q_photon,
            q_photon_alt,
            q_electron,
            q_electron_alt,
            gi,
            si,
            density,
            material,
            tab,
            slots,
            edep,
            escaped,
            unscored,
            deposited,
            violations,
            pcut,
            ecut,
            step_energy_fraction,
            deposit_resolution,
            matching_tolerance,
            msc_model_gs,
            transport_electrons,
            dose_to_water,
            device,
            stream,
            workspace,
        )

    def _transport_chunk_spectral_mask(
        self,
        source,
        spectral_tables,
        mask_table,
        seed,
        history_offset,
        n_chunk,
        gi,
        si,
        density,
        material,
        tab,
        queues,
        slots,
        edep,
        escaped,
        unscored,
        deposited,
        violations,
        pcut,
        ecut,
        step_energy_fraction,
        deposit_resolution,
        matching_tolerance,
        msc_model_gs,
        transport_electrons,
        dose_to_water,
        emitted,
        device,
        stream=None,
        workspace=None,
    ) -> None:
        """Generate a spectral fan and transmission-mask it entirely on-device."""
        q_photon, q_photon_alt, q_electron, q_electron_alt = queues
        for q in queues:
            _reset_count(q, device, stream)

        inner = source.inner
        sp_edges, sp_cdf = spectral_tables
        focal = inner.focal_point
        center = inner.center
        source_u = inner.u_axis
        source_v = inner.v_axis
        mask_center = source.plane_center
        mask_u = source.u_axis
        mask_v = source.v_axis
        mask_n_u, mask_n_v = source.mask.shape
        _launch(
            kernels.generate_spectral_masked_beam,
            n_chunk,
            [
                seed,
                history_offset,
                sp_edges,
                sp_cdf,
                int(sp_cdf.shape[0]),
                focal[0],
                focal[1],
                focal[2],
                center[0],
                center[1],
                center[2],
                source_u[0],
                source_u[1],
                source_u[2],
                source_v[0],
                source_v[1],
                source_v[2],
                inner.width_u,
                inner.width_v,
                mask_table,
                mask_n_u,
                mask_n_v,
                mask_center[0],
                mask_center[1],
                mask_center[2],
                mask_u[0],
                mask_u[1],
                mask_u[2],
                mask_v[0],
                mask_v[1],
                mask_v[2],
                source.width_u,
                source.width_v,
                slots,
                q_photon,
                emitted,
            ],
            device,
            stream,
        )

        # The generator atomically compacts exactly-zero mask weights, so its queue
        # count is already the number of primaries that need transport.
        self._drain_queues(
            q_photon,
            q_photon_alt,
            q_electron,
            q_electron_alt,
            gi,
            si,
            density,
            material,
            tab,
            slots,
            edep,
            escaped,
            unscored,
            deposited,
            violations,
            pcut,
            ecut,
            step_energy_fraction,
            deposit_resolution,
            matching_tolerance,
            msc_model_gs,
            transport_electrons,
            dose_to_water,
            device,
            stream,
            workspace,
        )

    def _transport_chunk_segment_plan(
        self,
        source,
        segment_plan,
        seed,
        history_offset,
        n_chunk,
        gi,
        si,
        density,
        material,
        tab,
        queues,
        slots,
        edep,
        escaped,
        unscored,
        deposited,
        violations,
        pcut,
        ecut,
        step_energy_fraction,
        deposit_resolution,
        matching_tolerance,
        msc_model_gs,
        transport_electrons,
        dose_to_water,
        emitted,
        device,
        stream=None,
        workspace=None,
    ) -> None:
        """Generate one segmented-plan chunk in-kernel, then drain all queues.

        Each primary chooses its segment by its normalized share and carries that
        segment's transmission
        (:func:`~pyradmc.backends.warp.segments.generate_segmented_plan`); fixed
        thread slots into the photon queue, emitted energy booked per primary.
        """
        from pyradmc.backends.warp.segments import generate_segmented_plan

        q_photon, q_photon_alt, q_electron, q_electron_alt = queues
        for q in queues:
            _reset_count(q, device, stream)
        upload, selection_cdf = segment_plan
        _launch(
            generate_segmented_plan,
            n_chunk,
            [
                seed,
                history_offset,
                selection_cdf,
                int(selection_cdf.shape[0]),
                upload.edges,
                upload.cdf,
                int(upload.cdf.shape[0]),
                upload.stack,
                upload.segments,
                upload.mu,
                slots,
                emitted,
                q_photon,
            ],
            device,
            stream,
        )
        _set_count(q_photon, n_chunk, device, stream)
        self._drain_queues(
            q_photon,
            q_photon_alt,
            q_electron,
            q_electron_alt,
            gi,
            si,
            density,
            material,
            tab,
            slots,
            edep,
            escaped,
            unscored,
            deposited,
            violations,
            pcut,
            ecut,
            step_energy_fraction,
            deposit_resolution,
            matching_tolerance,
            msc_model_gs,
            transport_electrons,
            dose_to_water,
            device,
            stream,
            workspace,
        )

    def _transport_chunk_wrapped(
        self,
        generator,
        seed,
        history_offset,
        n_chunk,
        gi,
        si,
        density,
        material,
        tab,
        queues,
        slots,
        edep,
        escaped,
        unscored,
        deposited,
        violations,
        pcut,
        ecut,
        step_energy_fraction,
        deposit_resolution,
        matching_tolerance,
        msc_model_gs,
        transport_electrons,
        dose_to_water,
        emitted,
        device,
        stream=None,
        workspace=None,
    ) -> None:
        """Generate one chunk in-kernel via a wrapped user sampler, then drain.

        The wrapped generator (:func:`~pyradmc.backends.warp.kernels.make_generator_kernel`)
        pushes each primary into the photon or electron queue by its kind at an atomic
        slot and books emitted weight-energy into ``emitted``; the queue counts are then
        whatever the pushes set, so — unlike the mono-beam path — no explicit count is
        written.
        """
        q_photon, q_photon_alt, q_electron, q_electron_alt = queues
        for q in queues:
            _reset_count(q, device, stream)

        _launch(
            generator,
            n_chunk,
            [seed, history_offset, q_photon, q_electron, slots, emitted],
            device,
            stream,
        )

        self._drain_queues(
            q_photon,
            q_photon_alt,
            q_electron,
            q_electron_alt,
            gi,
            si,
            density,
            material,
            tab,
            slots,
            edep,
            escaped,
            unscored,
            deposited,
            violations,
            pcut,
            ecut,
            step_energy_fraction,
            deposit_resolution,
            matching_tolerance,
            msc_model_gs,
            transport_electrons,
            dose_to_water,
            device,
            stream,
            workspace,
        )

    def _transport_chunk_presampled(
        self,
        source,
        seed,
        history_offset,
        n_chunk,
        gi,
        si,
        density,
        material,
        tab,
        queues,
        slots,
        edep,
        escaped,
        unscored,
        deposited,
        violations,
        pcut,
        ecut,
        step_energy_fraction,
        deposit_resolution,
        matching_tolerance,
        msc_model_gs,
        transport_electrons,
        dose_to_water,
        device,
        stream=None,
        workspace=None,
        primary_kind="photon",
        columns=None,
        while_draining=None,
    ) -> float:
        """Host-sample a chunk via ``source.sample_batch``, seed queues by kind, drain.

        The general (pre-sampling) route: works for any source with a ``sample_batch``
        — a phase space, or a user :class:`~pyradmc.geometry.source.Source` using the
        emit-based default. Returns the chunk's emitted energy: sum of
        ``weight * energy`` over the sampled records, plus ``weight * 2 m_e c^2`` for
        each positron whose annihilation photons the device books into
        deposited/escaped (so the emitted = deposited + escaped ledger closes, as on
        the reference backend).

        ``primary_kind`` is the run's: a record whose kind the source left unset
        (upload code 0) is transported as that kind, before anything reads the
        codes (the queue split, the positron latent energy); an explicit code is
        transported as itself.

        ``columns`` is this chunk's ``sample_batch`` output when the caller sampled
        it already (:class:`_HostAhead`); ``while_draining`` is passed to the drain.
        """
        q_photon, q_photon_alt, q_electron, q_electron_alt = queues
        for q in queues:
            _reset_count(q, device, stream)

        batch = (
            columns if columns is not None else source.sample_batch(seed, history_offset, n_chunk)
        )
        pt = resolve_unset_kinds(batch["particle_type"], primary_kind)
        hist = (history_offset + np.arange(n_chunk, dtype=np.int64)).astype(np.int32)
        transport_kind = _IAEA_TO_TRANSPORT[pt]

        # An exactly-zero statistical weight contributes nothing to dose or any
        # energy book. Do not spend a full transport history on it. This matters
        # especially for deterministic transmission masks, whose closed pixels
        # deliberately emit weight-zero records to preserve the source RNG stream.
        # The surviving records retain their global history keys, so compaction
        # changes neither their random streams nor same-device reproducibility.
        active = batch["weight"] != 0.0
        photon = active & (pt == 1)  # electrons (2) and positrons (3) share the e- queue
        charged = active & (pt != 1)
        zero_tag = np.zeros(n_chunk, dtype=np.int32)  # a plain run scores one column
        self._seed_queue(
            q_photon,
            seed,
            hist[photon],
            zero_tag[photon],
            transport_kind[photon],
            batch,
            photon,
            device,
            stream,
        )
        self._seed_queue(
            q_electron,
            seed,
            hist[charged],
            zero_tag[charged],
            transport_kind[charged],
            batch,
            charged,
            device,
            stream,
        )

        self._drain_queues(
            q_photon,
            q_photon_alt,
            q_electron,
            q_electron_alt,
            gi,
            si,
            density,
            material,
            tab,
            slots,
            edep,
            escaped,
            unscored,
            deposited,
            violations,
            pcut,
            ecut,
            step_energy_fraction,
            deposit_resolution,
            matching_tolerance,
            msc_model_gs,
            transport_electrons,
            dose_to_water,
            device,
            stream,
            workspace,
            while_draining,
        )

        latent = np.where(pt == 3, 2.0 * ELECTRON_MASS_MEV, 0.0)
        return float(
            np.sum(
                batch["weight"].astype(np.float64) * (batch["energy"].astype(np.float64) + latent)
            )
        )

    def _transport_chunk_device_buffer(
        self,
        source,
        seed,
        history_offset,
        n_chunk,
        gi,
        si,
        density,
        material,
        tab,
        queues,
        slots,
        edep,
        escaped,
        unscored,
        deposited,
        violations,
        pcut,
        ecut,
        step_energy_fraction,
        deposit_resolution,
        matching_tolerance,
        msc_model_gs,
        transport_electrons,
        dose_to_water,
        emitted,
        device,
        stream=None,
        workspace=None,
    ) -> None:
        """Seed the transport queues straight from a device pre-solve buffer, then drain.

        The no-copy path (``DevicePhaseSpace``): no host ``sample_batch`` and no
        re-upload — one kernel samples a record per history from the on-device
        population and atomic-appends it to the photon or electron queue as a source
        primary, booking the emitted weight-energy into ``emitted``. Transport is
        then identical to every other route.
        """
        q_photon, q_photon_alt, q_electron, q_electron_alt = queues
        for q in queues:
            _reset_count(q, device, stream)
        buf = source.buffer
        _launch(
            kernels.generate_from_exit_buffer,
            n_chunk,
            [
                seed,
                seed ^ _PRESOLVE_SAMPLING_SALT,
                history_offset,
                source.count,
                buf.particle_type,
                buf.energy,
                buf.x,
                buf.y,
                buf.z,
                buf.ux,
                buf.uy,
                buf.uz,
                buf.weight,
                q_photon,
                q_electron,
                slots,
                emitted,
            ],
            device,
            stream,
        )
        self._drain_queues(
            q_photon,
            q_photon_alt,
            q_electron,
            q_electron_alt,
            gi,
            si,
            density,
            material,
            tab,
            slots,
            edep,
            escaped,
            unscored,
            deposited,
            violations,
            pcut,
            ecut,
            step_energy_fraction,
            deposit_resolution,
            matching_tolerance,
            msc_model_gs,
            transport_electrons,
            dose_to_water,
            device,
            stream,
            workspace,
        )

    def _seed_queue(
        self, queue, seed, hist_g, beamlet_g, kind_g, batch, mask, device, stream=None
    ) -> None:
        """Upload one kind-group's primaries (tagged by ``beamlet_g``) into ``queue``."""
        n = int(hist_g.shape[0])
        if n == 0:
            _set_count(queue, 0, device, stream)
            return
        uploads = {
            name: wp.array(batch[name][mask], dtype=float, device=device)
            for name in ("energy", "x", "y", "z", "ux", "uy", "uz", "weight")
        }
        uploads["hist"] = wp.array(hist_g, dtype=wp.int32, device=device)
        uploads["beamlet"] = wp.array(beamlet_g, dtype=wp.int32, device=device)
        uploads["kind"] = wp.array(kind_g, dtype=wp.int32, device=device)
        if stream is not None:
            # Host uploads run on the device's *default* stream; the launch below
            # runs on the lane's. Wait for the copies (only — other lanes' streams
            # are untouched) so the lane cannot read a half-arrived buffer.
            wp.synchronize_stream(wp.get_stream(device))
        _launch(
            kernels.generate_from_upload,
            n,
            [
                seed,
                uploads["hist"],
                uploads["beamlet"],
                uploads["kind"],
                uploads["energy"],
                uploads["x"],
                uploads["y"],
                uploads["z"],
                uploads["ux"],
                uploads["uy"],
                uploads["uz"],
                uploads["weight"],
                queue,
            ],
            device,
            stream,
        )
        _set_count(queue, n, device, stream)

    def _drain_queues(
        self,
        q_photon,
        q_photon_alt,
        q_electron,
        q_electron_alt,
        gi,
        si,
        density,
        material,
        tab,
        slots,
        edep,
        escaped,
        unscored,
        deposited,
        violations,
        pcut,
        ecut,
        step_energy_fraction,
        deposit_resolution,
        matching_tolerance,
        msc_model_gs,
        transport_electrons,
        dose_to_water,
        device,
        stream=None,
        workspace=None,
        while_draining: Callable[[], None] | None = None,
    ) -> None:
        """Ping-pong the photon and electron kernels until every queue is empty.

        One *round* is a photon launch then an electron launch; each consumes its
        queue, pushing photons and electrons into the others. The schedule
        (``drain_rounds``, see the class docstring) decides only how often the
        counts come back to the host: a run is a function of the multiset of
        particles each launch consumes, and an empty launch consumes nothing, so
        every schedule gives the same bits.

        With ``stream`` set (a Dij batch lane), every launch, count reset, and
        count readback is ordered on that stream, so lanes on the same device
        never observe each other's queues.

        ``while_draining`` is host work to overlap with this drain (the next
        chunk's pre-sampling, :class:`_HostAhead`): called once, after the first
        block of rounds is enqueued and before the host first waits on the
        device. It must not touch this drain's queues; it changes no launch.
        """
        # The kernels compiled for the models these tables were built under (one
        # kernel per model, not a run-time branch; see kernels.make_photon_kernel
        # and kernels.make_electron_kernel). Resolved once per drain, on the host.
        photon_kernel, electron_kernel, positron_kernel = self._kernels_for(
            tab, device, matching_tolerance
        )
        photon_model_tables = self._photon_model_tables_for(tab, device)
        model_tables = self._model_tables_for(tab, device)

        def photon_round(dim, q_in, q_electron_out, q_photon_out, max_blocks=0):
            _launch(
                photon_kernel,
                dim,
                [
                    gi,
                    si,
                    density,
                    material,
                    tab,
                    photon_model_tables,
                    q_in,
                    q_electron_out,
                    q_photon_out,
                    slots,
                    edep,
                    escaped,
                    unscored,
                    deposited,
                    pcut,
                    ecut,
                    1 if transport_electrons else 0,
                    dose_to_water,
                    violations,
                ],
                device,
                stream,
                max_blocks,
            )

        def lepton_launch(
            kernel, positron_count, on, dim, q_in, q_photon_out, q_electron_out, max_blocks
        ):
            _launch(
                kernel,
                dim,
                [
                    gi,
                    si,
                    density,
                    material,
                    tab,
                    model_tables,
                    q_in,
                    q_photon_out,
                    q_electron_out,
                    slots,
                    edep,
                    escaped,
                    unscored,
                    deposited,
                    pcut,
                    ecut,
                    step_energy_fraction,
                    deposit_resolution,
                    matching_tolerance,
                    msc_model_gs,
                    dose_to_water,
                    positron_count,
                ],
                device,
                on,
                max_blocks,
            )

        if workspace is None:
            # Every engine route passes its lane's pooled workspace; a bare call
            # gets a throwaway one, whose buffers are made on demand below.
            workspace = _Workspace(device)
        listed = apart = None
        if positron_kernel is not None:
            listed, apart = workspace.positron_buffers(stream)
        own = stream if stream is not None or apart is None else wp.get_stream(device)

        def electron_round(dim, q_in, q_photon_out, q_electron_out, max_blocks=0):
            outs = (q_photon_out, q_electron_out, max_blocks)
            if positron_kernel is None:
                lepton_launch(electron_kernel, 0, stream, dim, q_in, *outs)
                return
            # Positrons apart (kernels.splits_positrons): list them, then transport
            # the listed positrons and the electrons, both out of ``q_in``. On CUDA
            # the two run at the same time, positrons on a stream of their own: they
            # are few, so alone their launch would leave the device idle until its
            # longest history ends. Both only read ``q_in``, write disjoint RNG slots
            # and meet in atomics, so their interleaving moves no bit.
            _launch(kernels.fill_int32, 1, [listed, 0], device, stream)
            _launch(kernels.list_positrons, dim, [q_in, listed], device, stream, max_blocks)
            if apart is not None:
                apart.wait_stream(own)
            lepton_launch(positron_kernel, listed, apart, dim, q_in, *outs)
            lepton_launch(electron_kernel, 0, stream, dim, q_in, *outs)
            if apart is not None:
                own.wait_stream(apart)

        rounds = self.drain_rounds
        if rounds is None:
            rounds = (
                self._drain.last_rounds.get(device, _DRAIN_FIRST_BLOCK)
                if wp.get_device(device).is_cuda
                else 0
            )
        if rounds == 0:
            # Host-sized: read each count back and launch exactly that many threads.
            staging = workspace.staging
            if while_draining is not None:
                # Every launch here waits on a count first, so nothing would overlap
                # it; called up front to keep the hook's contract (once per drain).
                while_draining()
            while True:
                n_photon = _queue_count(q_photon, stream, staging)
                if n_photon > 0:
                    photon_round(n_photon, q_photon, q_electron, q_photon_alt)
                    _reset_count(q_photon, device, stream)
                    q_photon, q_photon_alt = q_photon_alt, q_photon

                n_electron = _queue_count(q_electron, stream, staging)
                if n_electron > 0:
                    electron_round(n_electron, q_electron, q_photon, q_electron_alt)
                    _reset_count(q_electron, device, stream)
                    q_electron, q_electron_alt = q_electron_alt, q_electron

                if n_photon == 0 and n_electron == 0:
                    break
            return

        # Blind: launch whole blocks of rounds at capacity, read back once per block.
        # Every queue a launch consumes is retired by a one-thread kernel on the same
        # stream, which books overflow and the last busy round on the device; the
        # alternate queue a launch pushes into is always a retired (empty) one.
        status, host = workspace.drain_buffers(stream)
        _launch(kernels.fill_int32, kernels.DRAIN_STATUS_SLOTS, [status, 0], device, stream)
        capacity = q_photon.capacity
        # One launch dimension serves every queue: they must share one capacity.
        assert (
            q_photon_alt.capacity == q_electron.capacity == q_electron_alt.capacity == capacity
        ), "drain queues differ in capacity"
        max_blocks = _blind_max_blocks(device, capacity, workspace.queue_factor)
        issued = 0
        block = rounds
        while True:
            for _ in range(block):
                photon_round(capacity, q_photon, q_electron, q_photon_alt, max_blocks)
                _launch(
                    kernels.retire_queue,
                    1,
                    [q_photon.count, capacity, issued, status],
                    device,
                    stream,
                )
                q_photon, q_photon_alt = q_photon_alt, q_photon
                electron_round(capacity, q_electron, q_photon, q_electron_alt, max_blocks)
                _launch(
                    kernels.retire_queue,
                    1,
                    [q_electron.count, capacity, issued, status],
                    device,
                    stream,
                )
                q_electron, q_electron_alt = q_electron_alt, q_electron
                issued += 1
            _launch(
                kernels.snapshot_drain_status,
                1,
                [q_photon.count, q_electron.count, status],
                device,
                stream,
            )
            if while_draining is not None:
                # The block is enqueued and the device busy: overlap the host work
                # with it before the readback below waits.
                while_draining()
                while_draining = None
            if stream is None:
                books = status.numpy()
            else:
                wp.copy(host, status, stream=stream)
                wp.synchronize_stream(stream)
                books = host.numpy()
            n_photon = int(books[kernels.DRAIN_PHOTON_COUNT])
            n_electron = int(books[kernels.DRAIN_ELECTRON_COUNT])
            overflow = max(int(books[kernels.DRAIN_OVERFLOW]), n_photon, n_electron)
            if overflow > capacity:
                raise RuntimeError(
                    f"particle queue overflow: {overflow} > capacity {capacity}. "
                    "Lower chunk_size or raise queue_factor on the WarpEngine."
                )
            if n_photon == 0 and n_electron == 0:
                break
            block = rounds if self.drain_rounds is not None else _DRAIN_FOLLOW_UP_BLOCK
        self._drain.last_rounds[device] = min(
            max(1, int(books[kernels.DRAIN_LAST_BUSY_ROUND])), _DRAIN_MAX_BLOCK
        )

    def _generate(
        self, source, kind, seed, history_offset, n, queue, slots, device, stream=None
    ) -> None:
        if isinstance(source, PencilBeamSource):
            _launch(
                kernels.generate_pencil_beam,
                n,
                [
                    seed,
                    history_offset,
                    kind,
                    source.energy,
                    source.position[0],
                    source.position[1],
                    source.position[2],
                    source.direction[0],
                    source.direction[1],
                    source.direction[2],
                    queue,
                ],
                device,
                stream,
            )
        elif isinstance(source, ParallelBeamSource):
            _launch(
                kernels.generate_parallel_beam,
                n,
                [
                    seed,
                    history_offset,
                    kind,
                    source.energy,
                    source.z,
                    source.x_range[0],
                    source.x_range[1] - source.x_range[0],
                    source.y_range[0],
                    source.y_range[1] - source.y_range[0],
                    slots,
                    queue,
                ],
                device,
                stream,
            )
        else:
            raise ValueError(f"unsupported source type {type(source).__name__}")

    def _upload_lattice_bounds(self, source, group_start, group, device):
        """Upload one group's beamlet bounds once, shared by every batch and lane.

        Hoisted out of the per-batch generation for two reasons: the bounds do not
        change across batches, and host uploads run on the device's *default*
        stream — done here, before any lane stream launches, the single
        ``synchronize_device`` in the group loop orders them for every lane.
        """
        bounds = np.array(
            [source.beamlet_bounds(group_start + k) for k in range(group)], dtype=np.float64
        )
        return (
            wp.array(bounds[:, 0].astype(np.float32), dtype=float, device=device),
            wp.array((bounds[:, 1] - bounds[:, 0]).astype(np.float32), dtype=float, device=device),
            wp.array(bounds[:, 2].astype(np.float32), dtype=float, device=device),
            wp.array((bounds[:, 3] - bounds[:, 2]).astype(np.float32), dtype=float, device=device),
        )

    def _generate_group_lattice(
        self,
        source,
        lattice_bounds,
        group_start,
        group,
        seed,
        n_per,
        per_batch,
        batch,
        correlated,
        chunk,
        block_histories,
        gi,
        si,
        density,
        material,
        tab,
        queues,
        slots,
        edep,
        escaped,
        unscored,
        deposited,
        violations,
        pcut,
        ecut,
        step_energy_fraction,
        deposit_resolution,
        matching_tolerance,
        msc_model_gs,
        transport_electrons,
        dose_to_water,
        device,
        stream=None,
        workspace=None,
    ) -> None:
        """Built-in lattice: generate one batch of the group's block in-kernel, in chunks."""
        x_lo, x_extent, y_lo, y_extent = lattice_bounds
        t = 0
        while t < block_histories:
            n_chunk = min(chunk, block_histories - t)
            for q in queues:
                _reset_count(q, device, stream)
            _launch(
                kernels.generate_beamlet_lattice,
                n_chunk,
                [
                    seed,
                    group_start,
                    n_per,
                    per_batch,
                    batch,
                    t,
                    1 if correlated else 0,
                    source.energy,
                    source.z,
                    x_lo,
                    x_extent,
                    y_lo,
                    y_extent,
                    slots,
                    queues[0],
                ],
                device,
                stream,
            )
            _set_count(queues[0], n_chunk, device, stream)
            self._drain_queues(
                queues[0],
                queues[1],
                queues[2],
                queues[3],
                gi,
                si,
                density,
                material,
                tab,
                slots,
                edep,
                escaped,
                unscored,
                deposited,
                violations,
                pcut,
                ecut,
                step_energy_fraction,
                deposit_resolution,
                matching_tolerance,
                msc_model_gs,
                transport_electrons,
                dose_to_water,
                device,
                stream,
                workspace,
            )
            t += n_chunk

    def _upload_spectral_centers(self, source, group_start, group, device):
        """Upload one group's aperture centres once, shared by every batch and lane.

        The spectral twin of :meth:`_upload_lattice_bounds`, with the same
        default-stream ordering rationale.
        """
        centers = np.array(
            [source.centers[group_start + k] for k in range(group)], dtype=np.float64
        )
        return (
            wp.array(centers[:, 0].astype(np.float32), dtype=float, device=device),
            wp.array(centers[:, 1].astype(np.float32), dtype=float, device=device),
            wp.array(centers[:, 2].astype(np.float32), dtype=float, device=device),
        )

    def _generate_group_edges(
        self,
        edge_set,
        group_start,
        seed,
        n_per,
        per_batch,
        batch,
        correlated,
        chunk,
        block_histories,
        gi,
        si,
        density,
        material,
        tab,
        queues,
        slots,
        edep,
        escaped,
        unscored,
        deposited,
        violations,
        pcut,
        ecut,
        step_energy_fraction,
        deposit_resolution,
        matching_tolerance,
        msc_model_gs,
        transport_electrons,
        dose_to_water,
        emitted,
        device,
        stream=None,
        workspace=None,
    ) -> None:
        """Built-in fan edge route: one batch of the group in-kernel.

        The spectral route's block chunking with
        :func:`~pyradmc.backends.warp.aperture.generate_fan_edges` as the generator;
        one launch and one drain per chunk for the whole group, where the host route
        paid one of each per edge.
        """
        edges, (sp_edges, sp_cdf) = edge_set
        generator = aperture.generate_fan_edges
        if edges.step_first is not None:
            generator = aperture.generate_edge_steps
        t = 0
        while t < block_histories:
            n_chunk = min(chunk, block_histories - t)
            for q in queues:
                _reset_count(q, device, stream)
            _launch(
                generator,
                n_chunk,
                [
                    seed,
                    group_start,
                    n_per,
                    per_batch,
                    batch,
                    t,
                    1 if correlated else 0,
                    sp_edges,
                    sp_cdf,
                    int(sp_cdf.shape[0]),
                    edges,
                    slots,
                    emitted,
                    queues[0],
                ],
                device,
                stream,
            )
            _set_count(queues[0], n_chunk, device, stream)
            self._drain_queues(
                queues[0],
                queues[1],
                queues[2],
                queues[3],
                gi,
                si,
                density,
                material,
                tab,
                slots,
                edep,
                escaped,
                unscored,
                deposited,
                violations,
                pcut,
                ecut,
                step_energy_fraction,
                deposit_resolution,
                matching_tolerance,
                msc_model_gs,
                transport_electrons,
                dose_to_water,
                device,
                stream,
                workspace,
            )
            t += n_chunk

    def _generate_group_spectral(
        self,
        source,
        spectral_tables,
        group_arrays,
        group_start,
        group,
        seed,
        n_per,
        per_batch,
        batch,
        correlated,
        chunk,
        block_histories,
        gi,
        si,
        density,
        material,
        tab,
        queues,
        slots,
        edep,
        escaped,
        unscored,
        deposited,
        violations,
        pcut,
        ecut,
        step_energy_fraction,
        deposit_resolution,
        matching_tolerance,
        msc_model_gs,
        transport_electrons,
        dose_to_water,
        emitted,
        device,
        stream=None,
        workspace=None,
    ) -> None:
        """Built-in spectral Dij route: generate one batch of the group in-kernel.

        Same per-batch block chunking as the lattice, with the spectrum inversion
        and divergent-fan geometry inline
        (:func:`~pyradmc.backends.warp.kernels.generate_spectral_beamlets`); the
        kernel books emitted energy into ``emitted`` per primary.
        """
        sp_edges, sp_cdf = spectral_tables
        cx, cy, cz = group_arrays
        focal = source.focal_point
        u_axis = source.u_axis
        v_axis = source.v_axis
        t = 0
        while t < block_histories:
            n_chunk = min(chunk, block_histories - t)
            for q in queues:
                _reset_count(q, device, stream)
            _launch(
                kernels.generate_spectral_beamlets,
                n_chunk,
                [
                    seed,
                    group_start,
                    n_per,
                    per_batch,
                    batch,
                    t,
                    1 if correlated else 0,
                    sp_edges,
                    sp_cdf,
                    int(sp_cdf.shape[0]),
                    focal[0],
                    focal[1],
                    focal[2],
                    u_axis[0],
                    u_axis[1],
                    u_axis[2],
                    v_axis[0],
                    v_axis[1],
                    v_axis[2],
                    source.width_u,
                    source.width_v,
                    cx,
                    cy,
                    cz,
                    slots,
                    emitted,
                    queues[0],
                ],
                device,
                stream,
            )
            _set_count(queues[0], n_chunk, device, stream)
            self._drain_queues(
                queues[0],
                queues[1],
                queues[2],
                queues[3],
                gi,
                si,
                density,
                material,
                tab,
                slots,
                edep,
                escaped,
                unscored,
                deposited,
                violations,
                pcut,
                ecut,
                step_energy_fraction,
                deposit_resolution,
                matching_tolerance,
                msc_model_gs,
                transport_electrons,
                dose_to_water,
                device,
                stream,
                workspace,
            )
            t += n_chunk

    def _generate_group_segments(
        self,
        source,
        upload,
        group_start,
        group,
        seed,
        n_per,
        per_batch,
        batch,
        correlated,
        chunk,
        block_histories,
        gi,
        si,
        density,
        material,
        tab,
        queues,
        slots,
        edep,
        escaped,
        unscored,
        deposited,
        violations,
        pcut,
        ecut,
        step_energy_fraction,
        deposit_resolution,
        matching_tolerance,
        msc_model_gs,
        transport_electrons,
        dose_to_water,
        emitted,
        device,
        stream=None,
        workspace=None,
    ) -> None:
        """Built-in segmented-fan Dij route: generate one batch of the group in-kernel.

        The spectral route's block chunking, with every primary weighted by its
        segment's stack transmission on the device
        (:func:`~pyradmc.backends.warp.segments.generate_segmented_fan`); the kernel
        books ``weight * energy`` into ``emitted`` per primary.
        """
        from pyradmc.backends.warp.segments import generate_segmented_fan

        t = 0
        while t < block_histories:
            n_chunk = min(chunk, block_histories - t)
            for q in queues:
                _reset_count(q, device, stream)
            _launch(
                generate_segmented_fan,
                n_chunk,
                [
                    seed,
                    group_start,
                    n_per,
                    per_batch,
                    batch,
                    t,
                    1 if correlated else 0,
                    upload.edges,
                    upload.cdf,
                    int(upload.cdf.shape[0]),
                    upload.stack,
                    upload.segments,
                    upload.mu,
                    slots,
                    emitted,
                    queues[0],
                ],
                device,
                stream,
            )
            _set_count(queues[0], n_chunk, device, stream)
            self._drain_queues(
                queues[0],
                queues[1],
                queues[2],
                queues[3],
                gi,
                si,
                density,
                material,
                tab,
                slots,
                edep,
                escaped,
                unscored,
                deposited,
                violations,
                pcut,
                ecut,
                step_energy_fraction,
                deposit_resolution,
                matching_tolerance,
                msc_model_gs,
                transport_electrons,
                dose_to_water,
                device,
                stream,
                workspace,
            )
            t += n_chunk

    def _generate_group_beamlet_wrapped(
        self,
        generator,
        group_start,
        group,
        seed,
        n_per,
        per_batch,
        batch,
        correlated,
        chunk,
        block_histories,
        gi,
        si,
        density,
        material,
        tab,
        queues,
        slots,
        edep,
        escaped,
        unscored,
        deposited,
        violations,
        pcut,
        ecut,
        step_energy_fraction,
        deposit_resolution,
        matching_tolerance,
        msc_model_gs,
        transport_electrons,
        dose_to_water,
        emitted,
        device,
        stream=None,
        workspace=None,
    ) -> None:
        """Advanced Dij route: generate one batch of the group in-kernel via a sampler.

        Same per-batch block chunking as the built-in lattice, but the per-primary
        position comes from the user's ``warp_beamlet_sampler`` (wrapped by
        :func:`~pyradmc.backends.warp.kernels.make_beamlet_generator_kernel`) instead of
        analytic bounds; the wrapper books emitted energy into ``emitted``.
        """
        t = 0
        while t < block_histories:
            n_chunk = min(chunk, block_histories - t)
            for q in queues:
                _reset_count(q, device, stream)
            _launch(
                generator,
                n_chunk,
                [
                    seed,
                    group_start,
                    n_per,
                    per_batch,
                    batch,
                    t,
                    1 if correlated else 0,
                    slots,
                    emitted,
                    queues[0],
                ],
                device,
                stream,
            )
            _set_count(queues[0], n_chunk, device, stream)
            self._drain_queues(
                queues[0],
                queues[1],
                queues[2],
                queues[3],
                gi,
                si,
                density,
                material,
                tab,
                slots,
                edep,
                escaped,
                unscored,
                deposited,
                violations,
                pcut,
                ecut,
                step_energy_fraction,
                deposit_resolution,
                matching_tolerance,
                msc_model_gs,
                transport_electrons,
                dose_to_water,
                device,
                stream,
                workspace,
            )
            t += n_chunk

    def _generate_group_presampled(
        self,
        source,
        group_start,
        group,
        seed,
        n_per,
        per_batch,
        batch,
        correlated,
        chunk,
        gi,
        si,
        density,
        material,
        tab,
        queues,
        slots,
        edep,
        escaped,
        unscored,
        deposited,
        violations,
        pcut,
        ecut,
        step_energy_fraction,
        deposit_resolution,
        matching_tolerance,
        msc_model_gs,
        transport_electrons,
        dose_to_water,
        device,
        stream=None,
        workspace=None,
        plan=None,
    ) -> float:
        """Host pre-sample one batch of each beamlet's primaries and upload them.

        For beamlet ``j`` the within-beamlet index ``r = batch*per_batch + i`` keys the
        transport RNG on ``r`` (correlated) or ``h = j*n_per + r`` (independent) — the
        mapping ``ReferenceEngine.run_dij`` defines — and the column tag is ``local``,
        the batch being separated in time instead (see ``accumulate_dij_batch``), so the
        result is bit-invariant to grouping/chunking. Only this batch's ``per_batch``
        primaries are sampled, at history offset ``offset + batch*per_batch``:
        ``_presample`` keys each history on ``init_state(seed, history_offset + i)``, so
        a per-batch sub-range yields exactly the primaries the full-range sample would
        have put at those indices. Every beamlet primary is a photon at the sampled
        energy/position carrying the sampled statistical weight (the collimated sources
        attenuate by weight), and the emitted book sums ``weight * energy``, matching
        the reference Dij. Returns this batch's emitted energy for the group.

        The group's batch is transported in equal chunks of at most ``chunk``
        histories that run across beamlets, as the in-kernel routes do, rather than
        one drain per beamlet: a VHEE spot Dij's beamlet batch is far smaller than a
        chunk, and the per-beamlet drains left the device mostly idle. Each history
        keeps its key, tag and columns, so this is bit-inert like the group size
        (test-pinned). ``plan`` (:class:`_PresampledPlan`) cuts and samples the
        chunks; the next one is sampled while the current one drains, across the
        batch boundary when the caller runs the group's batches in order and passes
        one plan for all of them. The emitted sum still adds the beamlets in order.
        """
        if plan is None:
            plan = _PresampledPlan(
                source, seed, group_start, group, n_per, per_batch, correlated, chunk, batch + 1
            )
        for k in range(plan.n_chunks):
            cols, pt, key, tag = plan.take(batch, k)
            transport_kind = _IAEA_TO_TRANSPORT[pt]
            for q in queues:
                _reset_count(q, device, stream)
            # Photons seed the photon queue, electrons and positrons the electron
            # queue, each with its own transport kind (the run path's routing). A
            # photon-only source makes the one photon call it always made.
            photon = pt == 1
            self._seed_queue(
                queues[0],
                seed,
                key[photon],
                tag[photon],
                transport_kind[photon],
                cols,
                photon,
                device,
                stream,
            )
            if not photon.all():
                charged = ~photon
                self._seed_queue(
                    queues[2],
                    seed,
                    key[charged],
                    tag[charged],
                    transport_kind[charged],
                    cols,
                    charged,
                    device,
                    stream,
                )
            self._drain_queues(
                queues[0],
                queues[1],
                queues[2],
                queues[3],
                gi,
                si,
                density,
                material,
                tab,
                slots,
                edep,
                escaped,
                unscored,
                deposited,
                violations,
                pcut,
                ecut,
                step_energy_fraction,
                deposit_resolution,
                matching_tolerance,
                msc_model_gs,
                transport_electrons,
                dose_to_water,
                device,
                stream,
                workspace,
                plan.ahead_of(batch, k),
            )
        return plan.emitted.pop(batch)

    def _upload_grid(self, device: str):
        """Return the transport grid (and field) on ``device``, uploaded once per device."""
        state = self._state(device)
        with state.lock:
            if state.grid is None:
                state.grid = self._build_grid(device)
            return state.grid

    def _build_grid(self, device: str):
        gi = GridInfo()
        gi.x_lo, gi.y_lo, gi.z_lo = self.grid.origin
        gi.x_hi, gi.y_hi, gi.z_hi = self.grid.upper_corner
        gi.sx, gi.sy, gi.sz = self.grid.spacing
        gi.nx = self.grid.shape[0]
        gi.ny = self.grid.shape[1]
        gi.nz = self.grid.shape[2]
        gi.n_voxels = int(np.prod(self.grid.shape))
        gi.min_spacing = min(self.grid.spacing)
        # The transport grid is always rectilinear (AGENTS.md 6); these fields exist
        # only because scoring shares the struct, and no kernel reads them at mode 0.
        gi.mode = 0
        gi.axis_x = gi.axis_y = 0.0
        gi.n_shells = 0
        gi.r_inner_sq = gi.r_outer_sq = 0.0
        gi.r_edges_sq = _no_shells(device)
        gi.z_edges = _no_shells(device)
        _fill_no_fold(gi, gi.n_voxels, device)
        # The magnetic field rides in the same struct so that no kernel signature
        # changes: b_mode routes the electron kernel's per-substep lookup (uniform:
        # the three scalars; nearest/trilinear: the vec3 map with its own geometry).
        # The field-free world leaves b_mode at FIELD_NONE and the kernel executes
        # no field operation at all — that is what keeps it byte-identical.
        b = self.magnetic_field
        if b is None:
            _fill_no_field(gi, device)
        else:
            gi.b_mode = b.mode
            if b.is_uniform:
                gi.b0x, gi.b0y, gi.b0z = (float(v) for v in b.values[0, 0, 0])
            else:
                gi.b0x = gi.b0y = gi.b0z = 0.0
            gi.b_ox, gi.b_oy, gi.b_oz = (float(v) for v in b.origin)
            gi.b_sx, gi.b_sy, gi.b_sz = (float(v) for v in b.spacing)
            gi.b_nx, gi.b_ny, gi.b_nz = (int(n) for n in b.shape)
            gi.b_values = wp.array(b.values.astype(np.float32), dtype=wp.vec3, device=device)
            # The long-step map rides along for the same reason. air_on == 0 keeps the
            # kernel on the current stepping, and it is zero unless the field is uniform.
            if self._exterior is None:
                _fill_no_exterior(gi, device)
            else:
                gi.air_on = 1
                gi.air_safety = wp.array(
                    self._exterior.safety.astype(np.float32), dtype=float, device=device
                )
        density = wp.array(self.grid.density.astype(np.float32), dtype=float, device=device)
        # Material indices travel as uint8: 4x narrower than int32 on the transport
        # kernels' random per-step load, and lossless for any registry the tables can
        # hold. astype would silently *truncate* an index above 255 into a different
        # valid-looking material, so an out-of-range source is refused here, before
        # anything is transported.
        if self.cross_sections.n_materials > 256:
            raise ValueError(
                f"the Warp backend addresses at most 256 materials (uint8 voxel map); "
                f"this source declares {self.cross_sections.n_materials}"
            )
        material = wp.array(self.grid.material.astype(np.uint8), dtype=wp.uint8, device=device)
        return gi, density, material

    def _upload_tables(
        self,
        e_max: float,
        pcut: float,
        ecut: float,
        device: str,
        with_gs: bool = False,
        *,
        physics: ResolvedPhysics = CLINICAL_PHYSICS,
    ) -> Tables:
        """Return the flattened tables on ``device``, uploaded once per key and device.

        Mirrors the host cache's ``(ecut, pcut, e_max)`` key, plus ``with_gs``
        because the struct differs; the Goudsmit-Saunderson grid — the one large
        table, independent of ``pcut`` — is uploaded once per ``(ecut, e_max)`` and
        set of scattering materials (:meth:`_gs_materials`), and shared by every
        struct that carries it. The struct is read-only to the kernels, so
        concurrent calls on one device may share it.

        The struct also carries the run's physics-model codes, so they are part
        of its key: two runs that resolve to different models never share a
        struct, and the arrays behind it are shared regardless. Every run path
        passes its resolution; the default is the clinical set, for a caller
        that uploads tables without running.
        """
        state = self._state(device)
        codes = _kernel_physics_codes(physics)
        full_key = (ecut, pcut, e_max, with_gs, *(codes[p] for p in PHYSICS_MODELS))
        with state.lock:
            tab = _lru_get(state.tables, full_key)
        if tab is not None:
            return tab
        key = (ecut, pcut, e_max)
        with self._table_cache_lock:
            host = self._table_cache.get(key)
            if host is None:
                host = self.cross_sections.build_tables(
                    ecut=ecut, pcut=pcut, e_max=e_max * _E_MAX_MARGIN
                )
                self._table_cache[key] = host
        gs_materials = self._gs_materials(physics)
        gs_host = self._gs_grid_host(host, ecut, e_max, gs_materials) if with_gs else None
        # Built before the device lock, like the GS grid, and only by a run that
        # selects the model: a thin-target run neither integrates nor uploads it.
        bh_host = None
        if physics.bremsstrahlung == "bethe-heitler":
            bh_host = self._bethe_heitler_host(host, ecut, pcut, e_max)
        positron_host = None
        if physics.positron == "bhabha-in-flight":
            positron_host = self._positron_host(host, ecut, e_max)
        with state.lock:
            tab = _lru_get(state.tables, full_key)
            if tab is None:
                tab = self._build_tables(
                    state, host, gs_host, gs_materials, ecut, pcut, e_max, device
                )
                tab.brems_model = codes["bremsstrahlung"]
                tab.pair_model = codes["pair"]
                tab.positron_model = codes["positron"]
                _lru_put(state.tables, full_key, tab, _TABLES_RESIDENT)
                # The model data the electron kernel takes beside this struct,
                # held with it (strong reference: the identity cannot be
                # recycled) and dropped when the struct is evicted. The air-gap
                # code rides here too, not on the struct: an unread field there
                # slows every kernel that takes it (kernels.Tables).
                model = self._electron_model_tables(
                    state, bh_host, positron_host, ecut, pcut, e_max, device, physics
                )
                photon_model = self._photon_model_tables(state, physics, device)
                resident = {id(t) for t in state.tables.values()}
                for stale in [k for k in state.model_tables if k not in resident]:
                    del state.model_tables[stale]
                state.model_tables[id(tab)] = (tab, model, photon_model, codes["air_gap"])
            return tab

    def _build_tables(
        self, state: _DeviceState, host, gs_host, gs_materials, ecut, pcut, e_max, device
    ) -> Tables:
        """Assemble a ``Tables`` struct from device arrays shared across structs."""
        base_key = ("base", ecut, pcut, e_max)
        base = _lru_get(state.table_arrays, base_key)
        if base is None:
            base = {
                name: wp.array(getattr(host, name).astype(np.float32), dtype=float, device=device)
                for name in (
                    "mu_compton",
                    "mu_photo",
                    "mu_pair",
                    "mu_rayleigh",
                    "majorant",
                    "stopping_restricted",
                    "stopping_radiative",
                    "moller",
                    "csda_range",
                    "scattering_power",
                    "log_eta",
                    "restricted_range",
                    "energy_of_restricted_range",
                    "coherent_x",
                    "coherent_cumulative",
                )
            }
            _arrays_put(state.table_arrays, base_key, base)
        tab = Tables()
        for name, arr in base.items():
            setattr(tab, name, arr)
        tab.p_log_e_min = host.photon_log_e_min
        tab.p_inv_dlog = host.photon_inv_dlog
        tab.e_log_e_min = host.electron_log_e_min
        tab.e_inv_dlog = host.electron_inv_dlog
        tab.r_log_min = host.range_log_r_min
        tab.r_inv_dlog = host.range_inv_dlog
        tab.n_points = host.n_points
        tab.n_coherent = host.n_coherent
        if gs_host is not None:
            grid = gs_host.grid
            gs_key = ("gs", ecut, e_max, gs_materials)
            gs_values = _lru_get(state.table_arrays, gs_key)
            if gs_values is None:
                gs_values = wp.array(grid.values.astype(np.float32), dtype=float, device=device)
                _arrays_put(state.table_arrays, gs_key, gs_values)
            tab.gs_values = gs_values
            tab.gs_ix0 = grid.ix0
            tab.gs_iy0 = grid.iy0
            tab.gs_n_eta = grid.values.shape[0]
            tab.gs_n_theta2 = grid.values.shape[1]
            tab.gs_n_u = grid.n_u
            if gs_host.log_eta is not None:
                # Per-material laws: the grid stacks one block per law, and the
                # kernel reaches a material's block through its shifted log_eta
                # (build_gs_material_grid). log_eta is read by GS alone, so the
                # shifted row replaces the field here: no new field, no new read.
                eta_key = ("gs-log-eta", ecut, e_max, gs_materials)
                log_eta = _lru_get(state.table_arrays, eta_key)
                if log_eta is None:
                    log_eta = wp.array(
                        gs_host.log_eta.astype(np.float32), dtype=float, device=device
                    )
                    _arrays_put(state.table_arrays, eta_key, log_eta)
                tab.log_eta = log_eta
        else:
            # Placeholder the kernel never reads: the branch is on the launch
            # flag, but a wp.struct must carry a valid array on every field.
            tab.gs_values = wp.zeros((1, 1, 1), dtype=float, device=device)
            tab.gs_ix0 = 0
            tab.gs_iy0 = 0
            tab.gs_n_eta = 1
            tab.gs_n_theta2 = 1
            tab.gs_n_u = 1
        return tab

    def _electron_model_tables(
        self,
        state: _DeviceState,
        bh_host,
        positron_host,
        ecut,
        pcut,
        e_max,
        device,
        physics: ResolvedPhysics = CLINICAL_PHYSICS,
    ) -> kernels.ElectronModelTables | int:
        """Build the electron kernel's ``model`` argument for one resident ``Tables``.

        Called under the device lock by the one builder of a resident struct. The
        default models' kernel takes an ``int`` placeholder, so a clinical run
        builds, uploads and passes nothing. Each selected model's arrays are
        uploaded once per key and device and shared by every struct that selects
        the model, like the base arrays: the screened Bethe-Heitler model's three
        per ``(ecut, pcut, e_max)``, the positron model's four per
        ``(ecut, e_max)``. The fields of a model the kernel was not compiled for
        carry a 1-element placeholder it never reads.
        """
        reads_air = physics.air_gap in _AIR_GAP_MODELS_WITH_DATA
        if bh_host is None and positron_host is None and not reads_air:
            return 0
        model = kernels.ElectronModelTables()
        # The air gap's world data: scalars, read only by a kernel compiled for the
        # "analytic" or "transport" model (the resolver refuses both without an
        # AirGap).
        self._set_air_fields(model, physics)
        # The transported air's substep cap (zero, unread, when there is no air).
        gap = self.air_gap
        model.air_max_substep = gap.max_substep if reads_air and gap is not None else 0.0

        def upload(values) -> wp.array:
            return wp.array(values.astype(np.float32), dtype=float, device=device)

        placeholder = _lru_get(state.table_arrays, ("model-placeholder",))
        if placeholder is None:
            placeholder = wp.zeros((1, 1), dtype=float, device=device)
            _arrays_put(state.table_arrays, ("model-placeholder",), placeholder)

        if bh_host is not None:
            key = ("bethe-heitler", ecut, pcut, e_max)
            arrays = _lru_get(state.table_arrays, key)
            if arrays is None:
                arrays = {
                    "brems_cross_section": upload(bh_host.cross_section),
                    "stopping_radiative_restricted": upload(bh_host.stopping_radiative_restricted),
                    "brems_screening": upload(bh_host.screening),
                }
                _arrays_put(state.table_arrays, key, arrays)
        else:
            arrays = dict.fromkeys(
                ("brems_cross_section", "stopping_radiative_restricted", "brems_screening"),
                placeholder,
            )
        for name, arr in arrays.items():
            setattr(model, name, arr)

        if positron_host is not None:
            key = ("positron", ecut, e_max)
            arrays = _lru_get(state.table_arrays, key)
            if arrays is None:
                arrays = {
                    "bhabha": upload(positron_host.bhabha),
                    "annihilation": upload(positron_host.annihilation),
                    "positron_restricted_range": upload(positron_host.restricted_range),
                    "positron_energy_of_restricted_range": upload(
                        positron_host.energy_of_restricted_range
                    ),
                }
                _arrays_put(state.table_arrays, key, arrays)
            model.positron_r_log_min = positron_host.range_log_r_min
            model.positron_r_inv_dlog = positron_host.range_inv_dlog
        else:
            arrays = dict.fromkeys(
                (
                    "bhabha",
                    "annihilation",
                    "positron_restricted_range",
                    "positron_energy_of_restricted_range",
                ),
                placeholder,
            )
            model.positron_r_log_min = 0.0
            model.positron_r_inv_dlog = 1.0
        for name, arr in arrays.items():
            setattr(model, name, arr)
        return model

    def _photon_model_tables(
        self, state: _DeviceState, physics: ResolvedPhysics, device
    ) -> kernels.PhotonModelTables | int:
        """Build the photon kernel's ``model`` argument for one resident ``Tables``.

        Called under the device lock, like :meth:`_electron_model_tables`. The
        default pair model's kernel takes an ``int`` placeholder. The screened
        Bethe-Heitler pair model needs three scalars per material
        (:meth:`~pyradmc.data.interface.CrossSectionSource.pair_screening`), read
        from the source here and uploaded once per device: they depend on
        neither cutoff nor the energy grid.
        """
        transported_air = physics.air_gap == "transport"
        if physics.pair != "bethe-heitler" and not transported_air:
            return 0
        model = kernels.PhotonModelTables()
        # The air box a photon is tracked through, under "transport" only (the
        # analytic crossing moves charged particles): zeros otherwise, unread.
        self._set_air_fields(model, physics if transported_air else CLINICAL_PHYSICS)
        if physics.pair != "bethe-heitler":
            placeholder = _lru_get(state.table_arrays, ("model-placeholder",))
            if placeholder is None:
                placeholder = wp.zeros((1, 1), dtype=float, device=device)
                _arrays_put(state.table_arrays, ("model-placeholder",), placeholder)
            model.pair_screening = placeholder
            return model
        key = ("pair-bethe-heitler",)
        screening = _lru_get(state.table_arrays, key)
        if screening is None:
            host = np.array(
                [
                    self.cross_sections.pair_screening(material)
                    for material in range(self.cross_sections.n_materials)
                ],
                dtype=np.float32,
            )
            screening = wp.array(host, dtype=float, device=device)
            _arrays_put(state.table_arrays, key, screening)
        model.pair_screening = screening
        return model

    def _set_air_fields(
        self,
        model: kernels.ElectronModelTables | kernels.PhotonModelTables,
        physics: ResolvedPhysics,
    ) -> None:
        """Write the air gap's box, density and material onto a model struct.

        Zeros when the resolved model reads no air (or the engine has none): a
        kernel not compiled for an air model never reads them.
        """
        gap = self.air_gap
        if physics.air_gap in _AIR_GAP_MODELS_WITH_DATA and gap is not None:
            model.air_x_lo, model.air_y_lo, model.air_z_lo = gap.lower
            model.air_x_hi, model.air_y_hi, model.air_z_hi = gap.upper
            model.air_density = gap.density
            model.air_material = gap.material
        else:
            model.air_x_lo = model.air_y_lo = model.air_z_lo = 0.0
            model.air_x_hi = model.air_y_hi = model.air_z_hi = 0.0
            model.air_density = 0.0
            model.air_material = 0

    def _model_entry(self, tab: Tables, device: str) -> tuple:
        """Return the ``(tab, electron model, photon model, air-gap code)`` record.

        The four are made together by :meth:`_upload_tables`; a ``Tables`` struct
        that did not come from there has no model data, and is refused rather
        than run with a placeholder under a model that reads it.
        """
        state = self._state(device)
        with state.lock:
            entry = state.model_tables.get(id(tab))
        if entry is None or entry[0] is not tab:
            raise RuntimeError(
                "tables without model data: build them with _upload_tables on this device"
            )
        return entry

    def _model_tables_for(self, tab: Tables, device: str) -> kernels.ElectronModelTables | int:
        """Return the electron kernel's ``model`` argument for a resident ``tab``."""
        return self._model_entry(tab, device)[1]

    def _photon_model_tables_for(self, tab: Tables, device: str) -> kernels.PhotonModelTables | int:
        """Return the photon kernel's ``model`` argument for a resident ``tab``."""
        return self._model_entry(tab, device)[2]

    def _kernels_for(
        self, tab: Tables, device: str, matching_tolerance: float
    ) -> tuple[wp.Kernel, wp.Kernel, wp.Kernel | None]:
        """Return a resident ``tab``'s ``(photon, electron, positron)`` kernels.

        The third is ``None`` where the electron kernel carries both charges
        (:func:`~pyradmc.backends.warp.kernels.splits_positrons`).

        ``matching_tolerance`` is the electron kernel's argument: negative for a run
        without the matching-voxel rule (``matching_voxel_tolerance=None``), which
        takes the kernel compiled without it (:func:`_matching_tolerance_arg`).
        """
        air_gap = int(self._model_entry(tab, device)[3])
        electron_kernel, *positron_kernel = (
            kernels.electron_kernel_for(
                tab, air_gap, self._field_kernel, matching_tolerance >= 0.0, leptons
            )
            for leptons in _lepton_launches(int(tab.positron_model))
        )
        return (
            kernels.photon_kernel_for(tab, air_gap),
            electron_kernel,
            positron_kernel[0] if positron_kernel else None,
        )

    @functools.cached_property
    def _field_kernel(self) -> bool:
        """Whether to run the electron kernel compiled with the field code.

        Only for a field that is nonzero somewhere: the kernel without the field code
        computes what the field kernel computes where ``|B| = 0``, whose substeps never
        set ``has_field`` (:func:`~pyradmc.backends.warp.kernels.make_electron_kernel`).
        Cached: the field is immutable for the engine's lifetime (see the class), and
        a map is scanned once.
        """
        return field_is_nonzero(self.magnetic_field)

    def _bethe_heitler_host(self, host, ecut: float, pcut: float, e_max: float):
        """Return the screened Bethe-Heitler tables for these tables, built once.

        Laid on the electron grid of ``host`` (same ``ecut``, upper edge and node
        count), so the kernel interpolates them with the metadata it already
        carries. Built on first use by a run that selects the model and cached
        under the engine's table lock like the flattened tables themselves, so
        device shards share one build and a thin-target run never pays for it.
        """
        from pyradmc.data.bethe_heitler import build_bethe_heitler_tables

        key = ("bethe-heitler", ecut, pcut, e_max)
        with self._table_cache_lock:
            bh_host = self._table_cache.get(key)
            if bh_host is None:
                bh_host = build_bethe_heitler_tables(
                    self.cross_sections,
                    ecut=ecut,
                    pcut=pcut,
                    e_max=host.e_max,
                    n_points=host.n_points,
                )
                self._table_cache[key] = bh_host
        return bh_host

    def _positron_host(self, host, ecut: float, e_max: float):
        """Return the ``"bhabha-in-flight"`` positron tables for these tables, built once.

        Laid on the electron grid of ``host`` like the Bethe-Heitler tables, built
        on first use by a run that selects the model and cached under the engine's
        table lock; independent of ``pcut``.
        """
        from pyradmc.data import positron as positron_data

        key = ("positron", ecut, e_max)
        with self._table_cache_lock:
            positron_host = self._table_cache.get(key)
            if positron_host is None:
                positron_host = positron_data.build_positron_tables(
                    self.cross_sections, ecut=ecut, e_max=host.e_max, n_points=host.n_points
                )
                self._table_cache[key] = positron_host
        return positron_host

    def _gs_materials(self, physics: ResolvedPhysics) -> tuple[int, ...]:
        """Return the materials condensed-history electrons scatter in, ascending.

        The voxel map's, plus the air gap's when the run transports its air: that
        air is no voxel, but its substeps read the same grid through the air's
        ``log_eta`` row. The analytic crossing samples a Gaussian, so it adds none
        (and costs no block).
        """
        present = set(np.unique(self.grid.material).astype(int).tolist())
        if physics.air_gap == "transport" and self.air_gap is not None:
            present.add(int(self.air_gap.material))
        return tuple(sorted(present))

    def _gs_grid_host(self, host, ecut: float, e_max: float, materials: tuple[int, ...]):
        """Return the eager Goudsmit-Saunderson grid for these tables, built once.

        Built host-side **before any launch** — never lazily mid-transport (an
        86 s stall, measured) — and cached under the engine's table lock, so
        concurrent ``devices=[...]`` shard threads share one immutable build
        (the thread-safety hazard a lazily growing per-source dict had). The
        window covers exactly the keys the kernel's lookups can produce for
        ``materials`` (:meth:`_gs_materials`); the fixed build seed makes every
        node bit-identical to the reference backend's lazy cache.

        Each of these materials' single-scattering law comes from the source
        (``elastic_spin_factor``); with none, this is the one screened-Rutherford
        grid it always was, keyed by the tables' own ``log_eta``.
        """
        from pyradmc.data.goudsmit_saunderson import build_gs_material_grid

        key = ("gs", ecut, e_max, materials)
        with self._table_cache_lock:
            gs_host = self._table_cache.get(key)
            if gs_host is None:
                laws = [self.cross_sections.elastic_spin_factor(m) for m in materials]
                by_material = [None] * host.log_eta.shape[0]
                for m, law in zip(materials, laws, strict=True):
                    by_material[m] = law
                gs_host = build_gs_material_grid(host, materials, by_material)
                self._table_cache[key] = gs_host
        return gs_host
