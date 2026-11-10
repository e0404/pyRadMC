"""The beamlet fluence-map optimization with its Dij on a Warp device (``tune.py``'s FMO).

On the host (``fmo.fmo``) the FMO's time is ``D x`` and ``D^T g`` of a Dij that, for a
large lung target on 45 angles, holds 3.2e8 values: 1,468 s for 500 L-BFGS-B iterations
on 1THA232. Here ``D`` lives on the device twice, float32 values and int32 indices:
row-major for ``D x`` (one thread per voxel) and column-major for ``D^T g``
(``LANES`` threads per beamlet, then a fixed-order sum). Both accumulate in float64 with
no atomics, so a product is bit-reproducible on one device and does not depend on the
blocking. The objective and its gradient are ``gpu_dose.DeviceObjective``'s; only the
beamlet weights and ``D^T g`` cross to the host, where scipy's L-BFGS-B runs as in
``fmo.fmo`` (same start, bounds and options).

Precision: the float32 storage rounds each value once (relative ``2**-24``); the
products carry only that. Limit: Warp forms byte offsets as ``int`` products, so the
rows and the columns are split into blocks of at most ``max_values`` values each.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import warp as wp
from gpu_dose import DeviceObjective, _row_sums

MAX_VALUES = 2**29 - 1  # float32 / int32 values per array below 2 GiB
LANES = 64  # partial sums per beamlet in D^T g


# --- kernels (Warp-compiled; exempt from typing and coverage, AGENTS.md 5) ---------------


@wp.kernel
def _rows_dot(indptr: wp.array(dtype=wp.int32), indices: wp.array(dtype=wp.int32),
              data: wp.array(dtype=wp.float32), x: wp.array(dtype=wp.float64), row0: int,
              out: wp.array(dtype=wp.float64)):  # fmt: skip
    r = wp.tid()
    acc = wp.float64(0.0)
    for k in range(indptr[r], indptr[r + 1]):
        acc += wp.float64(data[k]) * x[indices[k]]
    out[row0 + r] = acc


@wp.kernel
def _columns_partial(indptr: wp.array(dtype=wp.int32), indices: wp.array(dtype=wp.int32),
                     data: wp.array(dtype=wp.float32), g: wp.array(dtype=wp.float64),
                     lanes: int, partial: wp.array2d(dtype=wp.float64)):  # fmt: skip
    c, b = wp.tid()
    acc = wp.float64(0.0)
    for k in range(indptr[c] + b, indptr[c + 1], lanes):
        acc += wp.float64(data[k]) * g[indices[k]]
    partial[c, b] = acc


@wp.kernel
def _add_into(a: wp.array(dtype=wp.float64), out: wp.array(dtype=wp.float64)):
    i = wp.tid()
    out[i] += a[i]


# --- host side ------------------------------------------------------------------------


def _blocks(indptr: np.ndarray, max_values: int) -> list[tuple[int, int]]:
    """``(start, stop)`` runs of consecutive rows (or columns) of at most ``max_values``."""
    blocks, start, n = [], 0, len(indptr) - 1
    while start < n:
        stop = int(np.searchsorted(indptr, indptr[start] + max_values, side="right")) - 1
        stop = max(stop, start + 1)  # one row over the limit still gets its own block
        blocks.append((start, min(stop, n)))
        start = blocks[-1][1]
    return blocks


def _upload(matrix, blocks, device) -> list[tuple]:
    """Each block's local ``(indptr, indices, data)`` on the device."""
    out = []
    for a, b in blocks:
        lo, hi = int(matrix.indptr[a]), int(matrix.indptr[b])
        if hi - lo > MAX_VALUES:
            raise ValueError(f"rows/columns {a}:{b} hold {hi - lo} values, above Warp's limit")
        local = (matrix.indptr[a : b + 1] - lo).astype(np.int32)
        out.append((
            wp.array(local, dtype=wp.int32, device=device),
            wp.array(matrix.indices[lo:hi].astype(np.int32), dtype=wp.int32, device=device),
            wp.array(matrix.data[lo:hi].astype(np.float32), dtype=wp.float32, device=device),
        ))  # fmt: skip
    return out


class DeviceDij:
    """A beamlet Dij (voxels x beamlets) on the device, for ``D x`` and ``D^T g``."""

    def __init__(self, dij: sp.spmatrix, device=None, max_values: int = MAX_VALUES) -> None:
        self.device = wp.get_device(device)
        self.shape = dij.shape
        csc = sp.csc_matrix(dij, dtype=np.float32)
        csc.sort_indices()
        csr = csc.tocsr()
        self.row_blocks = _blocks(csr.indptr, max_values)
        self.column_blocks = _blocks(csc.indptr, max_values)
        self._rows = _upload(csr, self.row_blocks, self.device)
        del csr
        self._columns = _upload(csc, self.column_blocks, self.device)
        self._x = wp.empty(self.shape[1], dtype=wp.float64, device=self.device)
        self._dose = wp.empty(self.shape[0], dtype=wp.float64, device=self.device)
        self._out = wp.empty(self.shape[1], dtype=wp.float64, device=self.device)
        width = max(b - a for a, b in self.column_blocks) if self.column_blocks else 1
        self._partial = wp.empty((width, LANES), dtype=wp.float64, device=self.device)

    def dot(self, x, add: wp.array | None = None) -> wp.array:
        """``D x`` (+ ``add``, a device float64 array), float64 on the device.

        The result is overwritten by the next call.
        """
        self._x.assign(np.ascontiguousarray(x, dtype=np.float64))
        for (a, b), (indptr, indices, data) in zip(self.row_blocks, self._rows, strict=True):
            wp.launch(_rows_dot, dim=b - a, device=self.device,
                      inputs=[indptr, indices, data, self._x, a, self._dose])  # fmt: skip
        if add is not None:
            wp.launch(_add_into, dim=self.shape[0], device=self.device, inputs=[add, self._dose])
        return self._dose

    def rdot(self, g) -> np.ndarray:
        """``D^T g`` on the host (float64); ``g`` flat float64, device or host."""
        if not isinstance(g, wp.array):
            g = wp.array(np.ascontiguousarray(g, dtype=np.float64), dtype=wp.float64,
                         device=self.device)  # fmt: skip
        out = np.empty(self.shape[1])
        for (a, b), (indptr, indices, data) in zip(self.column_blocks, self._columns, strict=True):
            partial = self._partial[: b - a]
            wp.launch(_columns_partial, dim=(b - a, LANES), device=self.device,
                      inputs=[indptr, indices, data, g, LANES, partial])  # fmt: skip
            sums = self._out[a:b]
            wp.launch(_row_sums, dim=b - a, device=self.device, inputs=[partial, LANES, sums])
        out[:] = self._out.numpy()
        return out


def fmo_device(case, dij: sp.spmatrix, device=None, max_iter: int = 500, on=None):
    """``fmo.fmo`` with the products and the objective on the device (``on``: a DeviceDij)."""
    from scipy.optimize import minimize

    on = on or DeviceDij(dij, device)
    objective = DeviceObjective(case, on.device)
    n = on.shape[1]
    target = np.asarray(case.structures[case.target]).ravel()
    x0 = np.full(n, case.prescription / on.dot(np.ones(n)).numpy()[target].mean())

    def fg(x):
        loss, grad = objective(on.dot(x))
        return loss, on.rdot(grad)

    return minimize(fg, x0, jac=True, method="L-BFGS-B", bounds=[(0.0, None)] * n,
                    options=dict(maxiter=max_iter, maxfun=2 * max_iter))  # fmt: skip
