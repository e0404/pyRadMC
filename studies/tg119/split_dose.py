"""The split dose model of the Monte Carlo DAO: open beamlets from a Dij, the rest fresh.

The carried model (``plan.optimize`` with ``dose_steps``) carries each segment's whole
dose by Monte Carlo, and the noise it carries is what the optimizer fits. Here a
segment's dose is split in two, exactly:

    D_s = sum_{b in O_s} A_b + R_s,

``O_s`` the bixels of the beamlet layout that are *fully open* in segment ``s``, ``A_b``
the beamlet Dij's column of bixel ``b`` (Gy per unit fluence, built once, on the host),
and ``R_s`` the dose of everything else of the segment: its other bixels' fluence
through the stack as it stands (the tips' penumbra, closed-leaf and contact-line
leakage, jaw transmission, open bixels outside the layout), simulated afresh every
iteration and never carried. The leaf-tip gradient stays the edge contraction on the
full segment source (``SegmentPlan.contract``), unchanged.

Why the split is exact. The engine's collimators attenuate only (``SegmentedFanSource``:
narrow-beam transmission, no head or leaf scatter, no tongue-and-groove or interleaf
gap; rounded tips of radius ``R``, focused leaf sides and jaws, a point focal spot).
A focal ray through a bixel carries the segment's transmission as its weight, so the
segment's dose is the integral over the field of fluence times transmission; where the
transmission is exactly 1 that is the beamlet's dose, whose retracted leaves pass every
ray untouched. So the split is exact provided every bixel counted open has transmission
exactly 1 on every focal ray through it.

The guard (derived; ``open_mask``). Focused sides keep a focal ray inside its own leaf
row through the whole slab, so only the row's two tips can cut it. In the ``(u, w)``
plane (beam frame, ``w`` from the focal spot) the ray is ``u = a w``, ``a`` its slope
(``u`` at the isocentre over the SAD); the ``+u`` leaf is the disc of radius ``R``
centred at ``(t + R, z_mid)`` (``t`` its tip at the mid-plane) united with the body
``u >= t + R``, inside the slab. The ray misses the disc iff
``min_w (t + R - sqrt(R^2 - (w - z_mid)^2) - a w) > 0``; the minimum, at
``w - z_mid = a R / sqrt(1 + a^2)`` (inside the slab for any slope a field has), is
``t + R - R sqrt(1 + a^2) - a z_mid``. So the ray clears the tip iff its mid-plane
coordinate ``a z_mid`` lies below ``t - R (sqrt(1 + a^2) - 1)``; missing the disc, it is
on the open side of it and misses the body too (and symmetrically for the ``-u`` tip).
A bixel is counted open when its far edge, at the mid-plane, lies at least the guard
``g = R (sqrt(1 + a_max^2) - 1) + FLOAT32_ALLOWANCE`` inside each tip, ``a_max`` the
field's edge slope: 0.0144 cm + 0.001 cm on TG-119's field (12 cm, SAD 100, R = 8).
The 0.58 cm partial-chord band of ``segments._tip_band`` lies on the *closed* side of
an apex (rays under the rounded tip); on the open side a ray clears the tip as soon as
it clears the tangent, which is what this guard measures. ``FLOAT32_ALLOWANCE`` covers
the transport's float32 rays (focal point and direction, about 1e-5 cm at the mid-plane).
A float32 ray within about 1e-6 cm of a leaf-row boundary may still be assigned to the
neighbouring row by rounding; that touches an estimated 1e-5 of the histories of a bixel
next to a closed row (not measured), and is the engine's float32 arithmetic, not a term
of the model.

The remainder (``remainder_pieces``, ``tile_pieces``). The bixels not counted open form,
row by row, runs of whole bixel cells; vertically adjacent runs with the same columns
merge into one rectangle. Each rectangle is the fan of one column of a
``SegmentedFanSource`` carrying its segment's tips, jaws and frame, aperture importance
sampling as the plan's (its defensive share samples the leakage); its column, times its
area, is its share of ``R_s``. One ``run_dij`` call gives one history count to every
column, so the rectangles are cut into tiles of a power-of-two number of cells and each
tile area is one call at ``histories_per_cm2`` times its area: the histories per unit
area are uniform over the remainder (to the rounding to an even count), as in a full
forward run's uniform field. Leakage is simulated, not modelled (no transmission times
the open field).

Device bookkeeping: ``D_open = sum A_b`` (:class:`OpenDoses`) and ``R`` are dense float32
``gpu_dose.DeviceSegmentDoses``; the Dij stays on the host and only the columns whose
bixel switched between open and not are added or subtracted when the tips move. ``R`` is
rebuilt from zero every iteration.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np
import scipy.sparse as sp
import warp as wp
from case import DOSE_UNIT, FIELD_U, LEAF_EDGES, SAD, SINGLE_LAYER, TO_MID, make_fan
from fmo import U_EDGES
from gpu_dose import DeviceSegmentDoses

from pyradmc.geometry.collimation import MLC
from pyradmc.geometry.segments import SegmentedFanSource

TIP_RADIUS = 8.0  # case.make_stack's rounded leaf tips (cm)
FLOAT32_ALLOWANCE = 1.0e-3  # mid-plane cm added to the guard for float32 rays (~1e-5 cm)
ROW_EDGES = np.asarray(LEAF_EDGES) / TO_MID  # leaf rows at the isocentre (cm)
MAX_UPLOAD = 2**27  # nonzeros per uploaded CSC block (gpu_dose takes up to 2^28)


def default_guard(tip_radius: float = TIP_RADIUS, half_u: float = 0.5 * FIELD_U,
                  sad: float = SAD, allowance: float = FLOAT32_ALLOWANCE) -> float:  # fmt: skip
    """Mid-plane cm a bixel's edge must clear each tip by: ``R (sqrt(1 + a^2) - 1)`` + allowance.

    ``a = half_u / sad``, the steepest focal ray's slope over the field (module docstring).
    """
    a = half_u / sad
    return tip_radius * (math.sqrt(1.0 + a * a) - 1.0) + allowance


def open_mask(tips: np.ndarray, guard: float, segment_beams=None, layout_index=None,
              u_edges: np.ndarray = U_EDGES, to_mid: float = TO_MID) -> np.ndarray:  # fmt: skip
    """``(segments, rows, columns)``: the bixels whose every focal ray clears both tips.

    ``tips`` is ``(segments, rows, 2)`` at the mid-plane; a bixel counts when its edges lie
    ``guard`` inside the tips. With ``layout_index`` (``(beams, rows, columns)``, a Dij
    column or -1) and ``segment_beams``, only bixels that have a column count.
    """
    tips = np.asarray(tips, dtype=float)
    lo, hi = u_edges[:-1] * to_mid, u_edges[1:] * to_mid
    mask = (tips[..., 0:1] + guard <= lo) & (hi <= tips[..., 1:2] - guard)
    if layout_index is not None:
        mask &= np.asarray(layout_index)[np.asarray(segment_beams)] >= 0
    return mask


class Pieces(NamedTuple):
    """Remainder rectangles in bixel cells: ``[row_lo, row_hi) x [col_lo, col_hi)``."""

    segment: np.ndarray
    row_lo: np.ndarray
    row_hi: np.ndarray
    col_lo: np.ndarray
    col_hi: np.ndarray


def _runs(free: np.ndarray) -> list[tuple[int, int]]:
    """``[lo, hi)`` of each run of ``True`` in a 1-D boolean array."""
    padded = np.concatenate([[False], free, [False]]).astype(np.int8)
    change = np.flatnonzero(np.diff(padded))
    return list(zip(change[::2].tolist(), change[1::2].tolist(), strict=True))


def remainder_pieces(mask: np.ndarray) -> Pieces:
    """Return the cells not counted open as rectangles: runs per row, equal runs merged."""
    out: list[tuple[int, int, int, int, int]] = []
    for s in range(mask.shape[0]):
        active: dict[tuple[int, int], int] = {}  # (col_lo, col_hi) -> row_lo, still growing
        for i in range(mask.shape[1] + 1):
            runs = set(_runs(~mask[s, i])) if i < mask.shape[1] else set()
            for run in [r for r in active if r not in runs]:
                out.append((s, active.pop(run), i, *run))
            for run in sorted(runs - set(active)):
                active[run] = i
    out.sort()
    columns = np.array(out, dtype=np.int64).reshape(-1, 5).T
    return Pieces(*columns)


def _binary(lo: int, hi: int) -> list[tuple[int, int]]:
    """``[lo, hi)`` cut into power-of-two lengths, largest first."""
    lo, hi = int(lo), int(hi)
    parts, start, n = [], lo, hi - lo
    for bit in reversed(range(max(n, 1).bit_length())):
        if n & (1 << bit):
            parts.append((start, start + (1 << bit)))
            start += 1 << bit
    return parts


def tile_pieces(pieces: Pieces) -> Pieces:
    """Cut each rectangle into tiles of power-of-two rows times power-of-two columns."""
    out = []
    for s, i0, i1, j0, j1 in zip(*pieces, strict=True):
        out.extend((s, a, b, c, d) for a, b in _binary(i0, i1) for c, d in _binary(j0, j1))
    columns = np.array(out, dtype=np.int64).reshape(-1, 5).T
    return Pieces(*columns)


def piece_rectangles(pieces: Pieces, u_edges: np.ndarray = U_EDGES,
                     row_edges: np.ndarray = ROW_EDGES) -> tuple[np.ndarray, ...]:  # fmt: skip
    """``(centre_u, centre_v, width_u, width_v)`` of each piece at the isocentre (cm)."""
    u0, u1 = u_edges[pieces.col_lo], u_edges[pieces.col_hi]
    v0, v1 = row_edges[pieces.row_lo], row_edges[pieces.row_hi]
    return 0.5 * (u0 + u1), 0.5 * (v0 + v1), u1 - u0, v1 - v0


def rank_major(targets: np.ndarray) -> np.ndarray:
    """Order the columns so that each target's ``k``-th column comes in block ``k``.

    ``DeviceSegmentDoses`` writes columns sharing a target in passes by rank; in this
    order every pass is one contiguous run of columns.
    """
    targets = np.asarray(targets)
    rank = np.zeros(len(targets), dtype=np.int64)
    seen: dict[int, int] = {}
    for c, t in enumerate(targets.tolist()):
        rank[c] = seen.get(t, 0)
        seen[t] = rank[c] + 1
    return np.lexsort((targets, rank))


class OpenDoses:
    """``D_open``: per segment the sum of its open bixels' Dij columns, on a Warp device.

    ``dij`` is the host beamlet Dij (Gy per unit fluence), ``columns`` ``(segments, rows,
    columns)`` each bixel's Dij column (-1: not in the layout). :meth:`set` adds the
    columns of bixels that opened and subtracts those that closed since the last call.
    """

    def __init__(self, dij: sp.csc_matrix, columns: np.ndarray, device=None) -> None:
        self.dij = sp.csc_matrix(dij)
        self.columns = np.asarray(columns)
        self.doses = DeviceSegmentDoses(self.dij.shape[0], self.columns.shape[0], device)
        self.mask = np.zeros(self.columns.shape, dtype=bool)

    def set(self, mask: np.ndarray) -> int:
        """Make ``D_open`` the sum over ``mask`` (layout bixels only); return the switches."""
        new = np.asarray(mask, dtype=bool) & (self.columns >= 0)
        changed = new ^ self.mask
        s, i, j = np.nonzero(changed)
        signs = np.where(new[s, i, j], 1.0, -1.0)
        order = rank_major(s)
        self._add(self.columns[s, i, j][order], s[order], signs[order])
        self.mask = new
        return len(s)

    def _add(self, cols: np.ndarray, targets: np.ndarray, signs: np.ndarray) -> None:
        """Add ``signs`` times Dij columns ``cols`` into ``targets``, in uploads of bounded size."""
        if not len(cols):
            return
        nnz = np.diff(self.dij.indptr)[cols]
        start = 0
        while start < len(cols):
            room = MAX_UPLOAD - nnz[start]  # the first column always goes
            stop = start + 1 + int(np.searchsorted(np.cumsum(nnz[start + 1 :]), room, "right"))
            block = self.dij[:, cols[start:stop]]
            self.doses.add_csc(block.indptr.astype(np.int64), block.indices.astype(np.int64),
                               block.data.astype(np.float64), 1.0, targets[start:stop],
                               signs[start:stop])  # fmt: skip
            start = stop


@wp.kernel
def _sum(a: wp.array(dtype=wp.float64), b: wp.array(dtype=wp.float64),
         out: wp.array(dtype=wp.float64)):  # fmt: skip
    v = wp.tid()
    out[v] = a[v] + b[v]


class SplitDoses:
    """The segment doses of the split model, ``D_open + R``, on the plan engine's device.

    Has the interface ``plan.optimize``'s device loop reads (``dose``, ``transpose_dot``);
    :meth:`update` moves it to new tips: ``D_open``'s switched columns, a fresh ``R``.

    ``dij`` (host CSC, Gy per unit fluence) is the beamlet Dij of ``layout`` (``fmo``'s
    ``(beam, row, column)``) on the beam angles ``dij_angles``, which must hold every
    segment's angle; build it on the plan's scoring grid and transport settings.
    ``histories_per_cm2`` (at the isocentre plane) sets the remainder's histories;
    ``guard`` (mid-plane cm) defaults to :func:`default_guard` of the plan's MLC.
    ``piece_hook`` (a test instrument) maps each remainder source before it runs.
    """

    def __init__(self, plan, dij: sp.csc_matrix, layout: np.ndarray, dij_angles,
                 histories_per_cm2: float, guard: float | None = None,
                 piece_hook=None) -> None:  # fmt: skip
        if plan.machine.layers != (SINGLE_LAYER,):
            raise ValueError("the split dose model takes the single MLC (machines mlc, y)")
        self.plan, self.histories_per_cm2, self.piece_hook = plan, histories_per_cm2, piece_hook
        dij_angles = np.asarray(dij_angles, dtype=float)
        beams = np.searchsorted(dij_angles, plan.angles)
        if np.any(beams >= len(dij_angles)) or np.any(dij_angles[np.minimum(
                beams, len(dij_angles) - 1)] != plan.angles):  # fmt: skip
            raise ValueError("every segment's angle needs its beamlets in the Dij")
        index = np.full((len(dij_angles), len(ROW_EDGES) - 1, len(U_EDGES) - 1), -1)
        index[layout[:, 0], layout[:, 1], layout[:, 2]] = np.arange(len(layout))
        self.beams, self.layout_index = beams, index
        mlc = next(d for d in plan.source.template.devices if isinstance(d, MLC))
        self.guard = default_guard(mlc.tip_radius) if guard is None else float(guard)
        device = plan.engine.device
        self.open = OpenDoses(dij, index[beams], device)
        n_voxels = int(np.prod(plan.case.grid.shape))
        self.remainder = DeviceSegmentDoses(n_voxels, plan.n_segments, device)
        self._out = wp.empty(n_voxels, dtype=wp.float64, device=self.remainder.device)
        self._fans: dict[tuple, object] = {}
        self.log: list[tuple[int, int, int, int]] = []  # (switched, pieces, calls, histories)

    @property
    def n_segments(self) -> int:
        """Number of segments."""
        return self.plan.n_segments

    def update(self, tips: np.ndarray) -> None:
        """Move to ``tips``: switch ``D_open``'s columns, simulate the remainder afresh."""
        mask = open_mask(tips, self.guard, self.beams, self.layout_index)
        switched = self.open.set(mask)
        tiles = tile_pieces(remainder_pieces(self.open.mask))
        self.remainder.matrix.zero_()
        _, _, width_u, width_v = piece_rectangles(tiles)
        cells = (tiles.row_hi - tiles.row_lo) * (tiles.col_hi - tiles.col_lo)
        histories = calls = 0
        for count in np.unique(cells):
            chosen = np.flatnonzero(cells == count)
            chosen = chosen[rank_major(tiles.segment[chosen])]
            area = float(width_u[chosen[0]] * width_v[chosen[0]])
            n = 2 * max(1, math.ceil(0.5 * self.histories_per_cm2 * area))
            source = self.remainder_source(tips, Pieces(*(a[chosen] for a in tiles)))
            if self.piece_hook is not None:
                source = self.piece_hook(source)
            run = self.plan.engine.run_dij_device(
                source,
                n_histories_per_beamlet=n,
                n_batches=2,
                seed=self.plan._seed(),
                truncation=0.0,
                scoring_grid=self.plan.case.scoring,
                **self.plan.case.transport,
            )
            areas = width_u[chosen] * width_v[chosen]  # column dose per history x area: Gy
            self.remainder.add_csc(run.indptr, run.indices, run.dose, DOSE_UNIT,
                                   tiles.segment[chosen], areas)  # fmt: skip
            histories += n * len(chosen)
            calls += 1
        self.log.append((switched, len(tiles.segment), calls, histories))

    def remainder_source(self, tips: np.ndarray, pieces: Pieces) -> SegmentedFanSource:
        """One column per piece: its rectangle's fan through its segment's stack."""
        plan, full = self.plan, self.plan.source
        cu, cv, wu, wv = piece_rectangles(pieces)
        fans = []
        for k, s in enumerate(pieces.segment.tolist()):
            key = (float(plan.angles[s]), *(int(a[k]) for a in pieces[1:]))
            if key not in self._fans:
                rectangle = {"centre_uv": (cu[k], cv[k]), "size_uv": (wu[k], wv[k])}
                self._fans[key] = make_fan(plan.case, full.spectrum, plan.angles[s], **rectangle)
            fans.append(self._fans[key])
        seg = pieces.segment
        jaws = {name: values[seg] for name, values in plan._jaw_keywords(tips).items()}
        return SegmentedFanSource(
            fans, full.template, full.cross_sections, frames=[full.frames[s] for s in seg],
            tips_neg=tips[seg, :, 0], tips_pos=tips[seg, :, 1],
            attenuation_tables=full.attenuation_tables, **jaws, **plan.aperture,
        )  # fmt: skip

    def dose(self, weights) -> wp.array:
        """``(D_open + R) w`` (float64, on the device; overwritten by the next call)."""
        wp.launch(_sum, dim=self._out.shape[0], device=self.remainder.device,
                  inputs=[self.open.doses.dose(weights), self.remainder.dose(weights),
                          self._out])  # fmt: skip
        return self._out

    def transpose_dot(self, grad) -> np.ndarray:
        """``(D_open + R)^T g`` on the host (float64, ``n_segments``)."""
        return self.open.doses.transpose_dot(grad) + self.remainder.transpose_dot(grad)

    def numpy(self) -> np.ndarray:
        """``D_open + R`` on the host, ``(voxels, segments)`` float64 (a test and debug view)."""
        return self.open.doses.numpy().astype(np.float64) + self.remainder.numpy()
