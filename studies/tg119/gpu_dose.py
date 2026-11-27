"""The DAO iteration's dose bookkeeping and objective on a Warp device.

One iteration of :func:`plan.optimize` with ``dose_steps`` carries a segment-dose matrix
``D`` (voxels x segments, Gy per unit weight) across iterations, forms ``d = D w``, the
objective and its gradient ``g`` w.r.t. ``d``, crops ``g`` to a box for the edge
contraction and forms ``D^T g``. On the host (scipy CSC) that is ~0.4 s per iteration
at 1.2M voxels and 90 segments while the GPU idles; here it stays on the device:

- :class:`DeviceSegmentDoses`: ``D`` dense, float32, segment-major ``(segments, voxels)``
  (both products then read it coalesced), filled from the engine's CSC (device or host)
  by ``set_csc`` (a full run) and ``add_csc`` (signed step columns into their segments).
- :class:`DeviceObjective`: ``Case.objective``'s loss and gradient for pyRadPlan's
  ``SquaredDeviation`` / ``SquaredOverdosing`` / ``SquaredUnderdosing`` and ``MaxDVH`` /
  ``MinDVH`` (their dose quantile from a device sort of the structure's doses).
- :class:`DeviceGradientBox`: ``SegmentPlan.gradient_box`` on the device.

Precision: ``D`` is stored in float32 (one copy, 612 MB at 1.7M voxels x 90 segments);
every write rounds its float64 result once, so a value written ``k`` times is within
``k 2^-24`` of its magnitude bound. Everything else -- products, objective, gradient --
is float64. Every reduction is a fixed-order two-level sum (no float atomics), and no
two writes of one launch touch the same element, so a result is bit-reproducible on
one device.

Limit: Warp forms array byte offsets as an ``int`` product, so every array here must
stay below 2 GiB (checked): ``D`` up to 2^29 values, a CSC input up to 2^28 values.
"""

from __future__ import annotations

import numpy as np
import warp as wp
from plan import GRADIENT_BOX_MARGIN

from pyradmc.scoring.grid import ScoringGrid

MAX_ARRAY_BYTES = 2**31  # Warp's byte offsets are int products
REDUCE_LANES = 1024  # partial sums per output in the two-level reductions
EXTENT_LANES = 65536  # threads of the gradient-extent scan
KINDS = {"SquaredDeviation": 0, "SquaredOverdosing": 1, "SquaredUnderdosing": 2,
         "MaxDVH": 3, "MinDVH": 4}  # fmt: skip
REFERENCE = {"SquaredDeviation": "d_ref", "SquaredOverdosing": "d_max",
             "SquaredUnderdosing": "d_min", "MaxDVH": "d", "MinDVH": "d"}  # fmt: skip
VOLUME = {"MaxDVH": "v_max", "MinDVH": "v_min"}  # the DVH kinds' volume (%) parameter


# --- kernels (Warp-compiled; exempt from typing and coverage, AGENTS.md 5) ---------------


@wp.func
def _column_of(indptr: wp.array(dtype=wp.int64), n_cols: int, k: wp.int64) -> int:
    """Find the column ``c`` with ``indptr[c] <= k < indptr[c + 1]`` (bisection)."""
    lo = wp.int32(0)
    hi = n_cols
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if indptr[mid] <= k:
            lo = mid
        else:
            hi = mid
    return lo


@wp.kernel
def _scatter(
    indptr: wp.array(dtype=wp.int64),
    indices: wp.array(dtype=wp.int64),
    data: wp.array(dtype=wp.float64),
    n_cols: int,
    scale: wp.float64,
    target: wp.array(dtype=wp.int32),
    sign: wp.array(dtype=wp.float64),
    rank: wp.array(dtype=wp.int32),
    this_pass: int,
    accumulate: int,
    first: wp.int64,
    out: wp.array2d(dtype=wp.float32),
):
    nz = wp.int64(wp.tid()) + first
    if nz >= indptr[n_cols]:
        return
    c = _column_of(indptr, n_cols, nz)
    if rank[c] != this_pass:
        return
    s = target[c]
    row = int(indices[nz])
    value = sign[c] * scale * data[nz]
    if accumulate != 0:
        value = wp.float64(out[s, row]) + value
    out[s, row] = wp.float32(value)


@wp.kernel
def _dose(m: wp.array2d(dtype=wp.float32), w: wp.array(dtype=wp.float64), n_seg: int,
          out: wp.array(dtype=wp.float64)):  # fmt: skip
    v = wp.tid()
    acc = wp.float64(0.0)
    for s in range(n_seg):
        acc += w[s] * wp.float64(m[s, v])
    out[v] = acc


@wp.kernel
def _transpose_partial(m: wp.array2d(dtype=wp.float32), g: wp.array(dtype=wp.float64),
                       n_vox: int, lanes: int, partial: wp.array2d(dtype=wp.float64)):  # fmt: skip
    s, b = wp.tid()
    acc = wp.float64(0.0)
    for v in range(b, n_vox, lanes):
        acc += wp.float64(m[s, v]) * g[v]
    partial[s, b] = acc


@wp.kernel
def _row_sums(partial: wp.array2d(dtype=wp.float64), lanes: int,
              out: wp.array(dtype=wp.float64)):  # fmt: skip
    s = wp.tid()
    acc = wp.float64(0.0)
    for b in range(lanes):
        acc += partial[s, b]
    out[s] = acc


@wp.kernel
def _objective_terms(
    dose: wp.array(dtype=wp.float64),
    voxels: wp.array(dtype=wp.int32),
    offset: int,
    kind: int,
    reference: wp.float64,
    quantile: wp.float64,
    priority: wp.float64,
    count: wp.float64,
    grad: wp.array(dtype=wp.float64),
    squares: wp.array(dtype=wp.float64),
):
    i = wp.tid()
    v = voxels[offset + i]
    x = dose[v]
    c = x - reference
    if kind == 1:
        c = wp.max(c, wp.float64(0.0))
    elif kind == 2:
        c = wp.min(c, wp.float64(0.0))
    elif kind == 3:  # MaxDVH: only [reference, quantile] counts
        c = wp.where(x < reference or x > quantile, wp.float64(0.0), c)
    elif kind == 4:  # MinDVH: only [quantile, reference] counts
        c = wp.where(x > reference or x < quantile, wp.float64(0.0), c)
    squares[offset + i] = c * c
    # pyRadPlan's gradient, 2 c / n, times the priority as Case.objective applies it
    grad[v] = grad[v] + priority * (wp.float64(2.0) * c / count)


@wp.kernel
def _gather(dose: wp.array(dtype=wp.float64), voxels: wp.array(dtype=wp.int32), offset: int,
            keys: wp.array(dtype=wp.float64)):  # fmt: skip
    i = wp.tid()
    keys[i] = dose[voxels[offset + i]]


@wp.kernel
def _pick(keys: wp.array(dtype=wp.float64), lower: int, upper: int, slot: int,
          points: wp.array(dtype=wp.float64)):  # fmt: skip
    points[2 * slot] = keys[lower]
    points[2 * slot + 1] = keys[upper]


@wp.kernel
def _segment_partial(values: wp.array(dtype=wp.float64), starts: wp.array(dtype=wp.int32),
                     stops: wp.array(dtype=wp.int32), lanes: int,
                     partial: wp.array2d(dtype=wp.float64)):  # fmt: skip
    o, b = wp.tid()
    acc = wp.float64(0.0)
    for i in range(starts[o] + b, stops[o], lanes):
        acc += values[i]
    partial[o, b] = acc


@wp.kernel
def _extent_init(extent: wp.array(dtype=wp.int32), big: int):
    a = wp.tid()
    if a < 3:
        extent[a] = big
    else:
        extent[a] = -1


@wp.kernel
def _extent(g: wp.array(dtype=wp.float64), ny: int, nz: int, n: int, lanes: int,
            extent: wp.array(dtype=wp.int32)):  # fmt: skip
    t = wp.tid()
    lo_x = n
    lo_y = n
    lo_z = n
    hi_x = wp.int32(-1)
    hi_y = wp.int32(-1)
    hi_z = wp.int32(-1)
    for v in range(t, n, lanes):
        if g[v] != wp.float64(0.0):  # NaN counts as nonzero, as in np.nonzero
            x = v // (ny * nz)
            y = (v // nz) % ny
            z = v % nz
            lo_x = wp.min(lo_x, x)
            lo_y = wp.min(lo_y, y)
            lo_z = wp.min(lo_z, z)
            hi_x = wp.max(hi_x, x)
            hi_y = wp.max(hi_y, y)
            hi_z = wp.max(hi_z, z)
    if hi_x < 0:
        return
    # read before the atomic: once the extent settles, almost no lane contends
    if lo_x < extent[0]:
        wp.atomic_min(extent, 0, lo_x)
    if lo_y < extent[1]:
        wp.atomic_min(extent, 1, lo_y)
    if lo_z < extent[2]:
        wp.atomic_min(extent, 2, lo_z)
    if hi_x > extent[3]:
        wp.atomic_max(extent, 3, hi_x)
    if hi_y > extent[4]:
        wp.atomic_max(extent, 4, hi_y)
    if hi_z > extent[5]:
        wp.atomic_max(extent, 5, hi_z)


@wp.kernel
def _crop(g: wp.array(dtype=wp.float64), ny: int, nz: int, lx: int, ly: int, lz: int,
          out: wp.array3d(dtype=wp.float64)):  # fmt: skip
    i, j, k = wp.tid()
    out[i, j, k] = g[((lx + i) * ny + (ly + j)) * nz + (lz + k)]


# --- host side --------------------------------------------------------------------------


def _check_size(array, name: str) -> None:
    nbytes = int(np.prod(array.shape)) * np.dtype(array.dtype).itemsize if isinstance(
        array, np.ndarray) else array.capacity  # fmt: skip
    if nbytes >= MAX_ARRAY_BYTES:
        raise ValueError(f"{name} is {nbytes} bytes; Warp arrays here must stay below 2 GiB")


def _on_device(x, dtype, device) -> wp.array:
    """Return a Warp array of ``dtype`` on ``device``; host arrays are uploaded."""
    if isinstance(x, wp.array):
        if x.dtype != dtype:
            raise TypeError(f"expected a {dtype.__name__} array, got {x.dtype.__name__}")
        if x.ndim != 1 or not x.is_contiguous:
            raise ValueError("expected a contiguous 1-D array")
        return x if x.device == device else x.to(device)
    host = np.ascontiguousarray(np.asarray(x).ravel(), dtype=wp.dtype_to_numpy(dtype))
    return wp.array(host, dtype=dtype, device=device)


def quantile_rule(n: int, p: float) -> tuple[int, int, float | None]:
    """Sorted positions and weight of the ``p`` quantile of ``n`` values, as pyRadPlan's.

    ``pyRadPlan.core.xp_utils.compat.quantile(..., method="linear")``: the position is
    ``p (n - 1)``; a whole position takes that value (weight ``None``), any other
    interpolates between its neighbours (:func:`quantile_value`).
    """
    position = p * (n - 1)
    if position == round(position):
        k = round(position)
        return k, k, None
    lower = int(position)
    return lower, lower + 1, position - lower


def quantile_value(lower: float, upper: float, weight: float | None) -> float:
    """Form the quantile from the two sorted values, in pyRadPlan's operation order.

    ``x_upper *= w; x_upper += (1 - w) x_lower``: two products and a sum, each rounded
    once, so the value is the host's bit for bit (it can round off a tied value:
    ``21.7`` on both sides gives ``21.699999999999996`` at ``w = 0.83``).
    """
    if weight is None:
        return float(lower)
    return float(upper) * weight + (1.0 - weight) * float(lower)


def step_targets(n_segments: int) -> tuple[np.ndarray, np.ndarray]:
    """``(target, sign)`` of a step run: columns ``2s, 2s + 1`` into segment ``s``, ``+1, -1``.

    As in ``SegmentPlan.step_doses``: ``columns[:, ::2] - columns[:, 1::2]``.
    """
    return np.repeat(np.arange(n_segments), 2), np.tile([1.0, -1.0], n_segments)


class DeviceSegmentDoses:
    """Segment doses ``D`` (voxels x segments) as one dense float32 device matrix.

    Stored segment-major, ``(n_segments, n_voxels)``: ``dose`` reads one row per segment
    for a run of consecutive voxels, ``transpose_dot`` one row per thread block; both
    coalesce. CSC inputs (``indptr``, ``indices``: int64; ``data``: float64; Warp device
    arrays, or anything numpy takes, which is uploaded) must hold each row at most once
    per column, as the engine's and scipy's canonical CSC do.
    """

    def __init__(self, n_voxels: int, n_segments: int, device=None) -> None:
        self.device = wp.get_device(device)
        self.n_voxels, self.n_segments = int(n_voxels), int(n_segments)
        if self.n_voxels * self.n_segments * 4 >= MAX_ARRAY_BYTES:
            raise ValueError("segment doses must stay below 2 GiB of float32")
        self.matrix = wp.zeros((self.n_segments, self.n_voxels), dtype=wp.float32,
                               device=self.device)  # fmt: skip
        self._out = wp.empty(self.n_voxels, dtype=wp.float64, device=self.device)
        self._partial = wp.empty((self.n_segments, REDUCE_LANES), dtype=wp.float64,
                                 device=self.device)  # fmt: skip
        self._sums = wp.empty(self.n_segments, dtype=wp.float64, device=self.device)
        self._mapping = None  # (key, target, sign, rank, passes) of the last add_csc
        identity = np.arange(self.n_segments)
        self._identity = self._upload_mapping(identity, np.ones(self.n_segments))

    def _upload_mapping(self, target: np.ndarray, sign: np.ndarray):
        """Device ``target``, ``sign`` and pass ``rank``; columns of one pass hit distinct targets.

        A column's rank is how many earlier columns share its target; pass ``p`` writes the
        columns of rank ``p``, so no two writes of one launch meet, and repeated targets
        are summed in input order (deterministic, no atomics). When the ranks never
        decrease along the columns (rank-major input, ``split_dose.rank_major``), each
        pass's columns are one run, kept as ``runs`` so that a pass launches over that
        run's nonzeros only: the same writes in the same order, a fraction of the threads.
        """
        target = np.asarray(target).ravel()
        sign = np.asarray(sign, dtype=np.float64).ravel()
        if len(target) != len(sign):
            raise ValueError("target and sign differ in length")
        if np.any(target < 0) or np.any(target >= self.n_segments):
            raise ValueError(f"target outside the {self.n_segments} segments")
        rank = np.zeros(len(target), dtype=np.int32)
        seen: dict[int, int] = {}
        for c, s in enumerate(target.tolist()):
            rank[c] = seen.get(s, 0)
            seen[s] = rank[c] + 1
        passes = int(rank.max()) + 1 if len(rank) else 0
        runs = None
        if passes > 1 and np.all(np.diff(rank) >= 0):
            starts = np.searchsorted(rank, np.arange(passes + 1))
            runs = list(zip(starts[:-1].tolist(), starts[1:].tolist(), strict=True))
        return (
            wp.array(target.astype(np.int32), dtype=wp.int32, device=self.device),
            wp.array(sign, dtype=wp.float64, device=self.device),
            wp.array(rank, dtype=wp.int32, device=self.device),
            passes,
            runs,
        )

    def _scatter(self, indptr, indices, data, scale: float, mapping, accumulate: bool) -> None:
        for name, array in (("indices", indices), ("data", data)):
            _check_size(array, name)
        indptr = _on_device(indptr, wp.int64, self.device)
        indices = _on_device(indices, wp.int64, self.device)
        data = _on_device(data, wp.float64, self.device)
        n_cols = indptr.shape[0] - 1
        target, sign, rank, passes, runs = mapping
        if n_cols != target.shape[0]:
            raise ValueError(f"{n_cols} input columns, {target.shape[0]} targets")
        if data.shape[0] == 0:
            return
        bounds = [(0, data.shape[0])] * passes
        if runs is not None:  # each pass over its own columns' nonzeros (host indptr)
            host = indptr.numpy()
            bounds = [(int(host[a]), int(host[b])) for a, b in runs]
        for p, (first, stop) in enumerate(bounds):
            if stop > first:
                wp.launch(_scatter, dim=stop - first, device=self.device,
                          inputs=[indptr, indices, data, n_cols, float(scale), target, sign,
                                  rank, p, int(accumulate), first, self.matrix])  # fmt: skip

    def set_csc(self, indptr, indices, data, scale: float) -> None:
        """Replace every column: ``D[:, c] = scale * data`` of input column ``c``."""
        self.matrix.zero_()
        self._scatter(indptr, indices, data, scale, self._identity, accumulate=False)

    def add_csc(self, indptr, indices, data, scale: float, target, sign) -> None:
        """Input column ``c`` adds ``sign[c] * scale * data`` into column ``target[c]``.

        ``target`` (ints) and ``sign`` (floats) are host arrays, one per input column;
        :func:`step_targets` gives a step run's. The last mapping stays on the device.
        """
        target, sign = np.asarray(target), np.asarray(sign, dtype=np.float64)
        key = (target.tobytes(), sign.tobytes())
        if self._mapping is None or self._mapping[0] != key:
            self._mapping = (key, self._upload_mapping(target, sign))
        self._scatter(indptr, indices, data, scale, self._mapping[1], accumulate=True)

    def dose(self, weights) -> wp.array:
        """``D w`` (float64, ``n_voxels``, on the device; overwritten by the next call)."""
        w = _on_device(np.asarray(weights, dtype=np.float64), wp.float64, self.device)
        wp.launch(_dose, dim=self.n_voxels, device=self.device,
                  inputs=[self.matrix, w, self.n_segments, self._out])  # fmt: skip
        return self._out

    def transpose_dot(self, grad) -> np.ndarray:
        """``D^T g`` on the host (float64, ``n_segments``); ``g`` flat, device or host."""
        g = _on_device(grad, wp.float64, self.device)
        if g.shape[0] != self.n_voxels:
            raise ValueError(f"gradient of {g.shape[0]} voxels, matrix of {self.n_voxels}")
        wp.launch(_transpose_partial, dim=(self.n_segments, REDUCE_LANES), device=self.device,
                  inputs=[self.matrix, g, self.n_voxels, REDUCE_LANES, self._partial])  # fmt: skip
        wp.launch(_row_sums, dim=self.n_segments, device=self.device,
                  inputs=[self._partial, REDUCE_LANES, self._sums])  # fmt: skip
        return self._sums.numpy().copy()

    def numpy(self) -> np.ndarray:
        """``D`` on the host, ``(n_voxels, n_segments)`` float32 (a test and debug view)."""
        return self.matrix.numpy().T


class DeviceObjective:
    """``Case.objective`` on the device: ``sum priority * f(dose[mask])`` and its gradient.

    pyRadPlan's definitions (``optimization/objectives/_squared_*.py``), ``n`` the
    structure's voxel count: ``c = d - d_ref`` (deviation), ``max(d - d_max, 0)``
    (overdosing), ``min(d - d_min, 0)`` (underdosing); ``f = c.c / n`` and
    ``df/dd = 2 c / n``. An empty structure gives ``0 / 0``: NaN, as there. The voxel
    lists are uploaded once; objectives are applied in list order, so overlapping
    structures and several objectives on one structure add up as in ``Case.objective``.

    The DVH kinds (``_max_dvh.py``, ``_min_dvh.py``; matRad's): ``c = d - d_ref`` where
    ``d_ref <= d <= q`` (``MaxDVH``) or ``q <= d <= d_ref`` (``MinDVH``), else 0, with
    ``q`` the structure's dose quantile at ``1 - v / 100`` (:func:`quantile_rule`); ``f``
    and ``df/dd`` as above, ``q`` held fixed (pyRadPlan's gradient). Each call gathers
    the structure's doses, sorts them (``wp.utils.radix_sort_pairs``, float64 keys: the
    sorted values are a function of the doses alone, whatever the sort's internals),
    reads the two values around ``q`` back (one small copy for all DVH terms) and forms
    ``q`` on the host in pyRadPlan's operation order, so every voxel is in or out
    exactly as there, ties included. Its edge behaviour is pyRadPlan's too: at 100 %
    ``q`` is the minimum, so a ``MaxDVH`` still penalizes the coldest voxels above
    ``d_ref``. An empty structure, for which pyRadPlan's quantile raises, is refused
    here up front. NaN doses are not supported (the sorts place them differently).
    """

    def __init__(self, case, device=None) -> None:
        self.device = wp.get_device(device)
        self.n_voxels = int(np.prod(case.grid.shape))
        voxels, self.terms = [], []  # terms: (offset, count, kind, reference, priority)
        self.dvh = []  # (term index, sorted lower and upper position, weight)
        offset = 0
        for name, obj in case.objectives:
            kind = type(obj).__name__
            if kind not in KINDS:
                raise TypeError(f"{kind} is not implemented on the device")
            flat = np.flatnonzero(np.asarray(case.structures[name]).ravel()).astype(np.int32)
            if kind in VOLUME:
                if not len(flat):
                    raise ValueError(f"{name} is empty: no dose quantile for its {kind}")
                p = 1.0 - getattr(obj, VOLUME[kind]) / 100.0  # as pyRadPlan forms it
                self.dvh.append((len(self.terms), *quantile_rule(len(flat), p)))
            voxels.append(flat)
            self.terms.append((offset, len(flat), KINDS[kind], float(getattr(obj, REFERENCE[kind])),
                               float(obj.priority)))  # fmt: skip
            offset += len(flat)
        largest = max((self.terms[j][1] for j, *_ in self.dvh), default=0)
        # the radix sort's keys and values hold twice the count (its scratch half)
        self._keys = wp.zeros(max(2 * largest, 1), dtype=wp.float64, device=self.device)
        self._values = wp.zeros(max(2 * largest, 1), dtype=wp.int32, device=self.device)
        self._points = wp.zeros(max(2 * len(self.dvh), 1), dtype=wp.float64, device=self.device)
        flat = np.concatenate(voxels) if voxels else np.zeros(0, dtype=np.int32)
        self.voxels = wp.array(flat, dtype=wp.int32, device=self.device)
        self.squares = wp.zeros(max(offset, 1), dtype=wp.float64, device=self.device)
        self.grad = wp.zeros(self.n_voxels, dtype=wp.float64, device=self.device)
        starts = np.array([t[0] for t in self.terms], dtype=np.int32)
        stops = np.array([t[0] + t[1] for t in self.terms], dtype=np.int32)
        self._starts = wp.array(starts, dtype=wp.int32, device=self.device)
        self._stops = wp.array(stops, dtype=wp.int32, device=self.device)
        n_obj = max(len(self.terms), 1)
        self._partial = wp.empty((n_obj, REDUCE_LANES), dtype=wp.float64, device=self.device)
        self._sums = wp.zeros(n_obj, dtype=wp.float64, device=self.device)

    def __call__(self, dose) -> tuple[float, wp.array]:
        """Loss (host float) and its gradient w.r.t. ``dose`` (device, flat float64).

        ``dose`` is flat float64 on the device (``DeviceSegmentDoses.dose``) or a host
        array (uploaded). The gradient array is reused by the next call.
        """
        d = _on_device(dose, wp.float64, self.device)
        if d.shape[0] != self.n_voxels:
            raise ValueError(f"dose of {d.shape[0]} voxels, case of {self.n_voxels}")
        self.grad.zero_()
        quantiles = self._quantiles(d)
        for j, (offset, count, kind, reference, priority) in enumerate(self.terms):
            if count:
                wp.launch(_objective_terms, dim=count, device=self.device,
                          inputs=[d, self.voxels, offset, kind, reference,
                                  quantiles.get(j, 0.0), priority, float(count), self.grad,
                                  self.squares])  # fmt: skip
        if not self.terms:
            return 0.0, self.grad
        wp.launch(_segment_partial, dim=(len(self.terms), REDUCE_LANES), device=self.device,
                  inputs=[self.squares, self._starts, self._stops, REDUCE_LANES,
                          self._partial])  # fmt: skip
        wp.launch(_row_sums, dim=len(self.terms), device=self.device,
                  inputs=[self._partial, REDUCE_LANES, self._sums])  # fmt: skip
        sums = self._sums.numpy()
        loss = 0.0
        for (_, count, _, _, priority), total in zip(self.terms, sums, strict=True):
            loss += priority * (float(total) / count if count else float("nan"))
        return loss, self.grad

    def _quantiles(self, d: wp.array) -> dict[int, float]:
        """Each DVH term's dose quantile (term index -> Gy), from one copy to the host."""
        if not self.dvh:
            return {}
        for slot, (j, lower, upper, _) in enumerate(self.dvh):
            offset, count = self.terms[j][:2]
            wp.launch(_gather, dim=count, device=self.device,
                      inputs=[d, self.voxels, offset, self._keys])  # fmt: skip
            wp.utils.radix_sort_pairs(self._keys, self._values, count)
            wp.launch(_pick, dim=1, device=self.device,
                      inputs=[self._keys, lower, upper, slot, self._points])  # fmt: skip
        points = self._points.numpy()
        return {j: quantile_value(points[2 * slot], points[2 * slot + 1], weight)
                for slot, (j, _, _, weight) in enumerate(self.dvh)}  # fmt: skip


class DeviceGradientBox:
    """``SegmentPlan.gradient_box`` on the device: the active extent, the kept box, the crop.

    The extent of the nonzero voxels comes from a device min/max scan (six ints read
    back); the box keeps ``GRADIENT_BOX_MARGIN`` voxels around it and is re-made only
    when the active voxels leave it, so its scoring grid is re-built that rarely.
    """

    def __init__(self, case, device=None, margin: int = GRADIENT_BOX_MARGIN) -> None:
        self.case, self.margin = case, margin
        self.device = wp.get_device(device)
        self.shape = tuple(int(n) for n in case.grid.shape)
        self.box = None  # (lower, upper, scoring grid), as SegmentPlan.box
        self._extent = wp.empty(6, dtype=wp.int32, device=self.device)
        self._crop = None

    def extent(self, g: wp.array) -> tuple[np.ndarray, np.ndarray] | None:
        """``(lower, upper)`` of the nonzero voxels (``upper`` exclusive), ``None`` if none."""
        nx, ny, nz = self.shape
        n = nx * ny * nz
        wp.launch(_extent_init, dim=6, device=self.device, inputs=[self._extent, n + 1])
        wp.launch(_extent, dim=min(n, EXTENT_LANES), device=self.device,
                  inputs=[g, ny, nz, n, min(n, EXTENT_LANES), self._extent])  # fmt: skip
        ext = self._extent.numpy()
        if ext[3] < 0:
            return None
        return ext[:3].astype(np.int64), ext[3:].astype(np.int64) + 1

    def __call__(self, grad) -> tuple[wp.array, ScoringGrid | None]:
        """Crop the gradient to the box (contiguous float64, box shape); return its grid too.

        ``grad`` is flat float64 on the device or a host array. With the case's own dose
        grid, or no nonzero voxel, the whole gradient (grid shape) and ``case.scoring``.
        The crop array is reused by the next call.
        """
        g = _on_device(grad, wp.float64, self.device)
        if self.case.scoring is not None:
            return g.reshape(self.shape), self.case.scoring
        found = self.extent(g)
        if found is None:
            return g.reshape(self.shape), self.case.scoring
        lower, upper = found
        if self.box is None or np.any(lower < self.box[0]) or np.any(upper > self.box[1]):
            grid = self.case.grid
            low = np.maximum(lower - self.margin, 0)
            high = np.minimum(upper + self.margin, grid.shape)
            origin = tuple(np.asarray(grid.origin) + low * np.asarray(grid.spacing))
            shape = tuple(int(n) for n in high - low)
            self.box = (low, high, ScoringGrid.rebin(grid, shape, grid.spacing, origin))
            self._crop = wp.empty(shape, dtype=wp.float64, device=self.device)
        low, _, scoring = self.box
        _, ny, nz = self.shape
        lx, ly, lz = (int(a) for a in low)
        wp.launch(_crop, dim=self._crop.shape, device=self.device,
                  inputs=[g, ny, nz, lx, ly, lz, self._crop])  # fmt: skip
        return self._crop, scoring
