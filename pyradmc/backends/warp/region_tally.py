"""Per-batch region tallies of a Dij on the device (``run_dij(region_masks=...)``).

For every requested region and every column of a beamlet group, one batch's dose
summed over the region's voxels, scored from the batch's int64 quanta map *before*
:func:`pyradmc.backends.warp.kernels.accumulate_dij_batch` folds (and resets) it: the
same per-voxel batch dose (``_batch_dose``, the fold's own arithmetic), untruncated.
The host counterpart is :class:`pyradmc.scoring.dij.BatchedBeamletScorer`'s region
sums; the result type is :class:`pyradmc.scoring.dij.RegionTally`.

Deterministic: a region's voxel list is tiled into fixed chunks; one thread per
``(column, chunk)`` sums its chunk in index order into a partial, and one thread per
column sums its partials in chunk order. No float atomics, so the tally is
bit-reproducible on one device for one seed, and independent of group size, batch
lanes and sharding (each ``(region, column, batch)`` slot is written once).

Cost: these kernels run only when regions were requested; the default path launches
nothing from this module and no existing kernel or table changes. Per batch and region,
one pass over ``group * region_voxels`` quanta entries (most are zero and skipped).

This module is Warp kernel code: exempt from ``mypy --strict`` (AGENTS.md 5) and
importable only when the ``warp`` optional dependency is installed.
"""

from __future__ import annotations

import warp as wp

from pyradmc.backends.warp.kernels import _batch_dose

__all__ = ["region_chunk_length", "region_partial_sums", "region_reduce_chunks"]

wp.set_module_options({"enable_backward": False})

_CHUNK_MIN = 32
_CHUNK_MAX = 1024
_CHUNKS_TARGET = 256


def region_chunk_length(region_size: int) -> int:
    """Region voxels one thread sums per batch: about 256 chunks, 32 to 1024 voxels each.

    A pure function of the region's size, so the float64 summation order (and with
    it the tally, bit for bit) does not depend on the device, the group size or
    anything else about the run. Small regions get short chunks: with 1024-voxel
    chunks a 3375-voxel target ran 4 threads per column, latency-bound, and cost
    more per batch than a whole-grid region.
    """
    return min(_CHUNK_MAX, max(_CHUNK_MIN, -(-region_size // _CHUNKS_TARGET)))


@wp.kernel
def region_partial_sums(
    edep: wp.array(dtype=wp.int64),
    voxel_mass: wp.array(dtype=wp.float64),
    n_voxels: int,
    region: wp.array(dtype=wp.int32),
    region_size: int,
    chunk_length: int,
    n_chunks: int,
    nhist: wp.float64,
    quantum: wp.float64,
    partial: wp.array(dtype=wp.float64),
):
    """One thread per ``(local column, chunk)``: the chunk's batch dose, in index order."""
    tid = wp.tid()
    local = tid // n_chunks
    c = tid - local * n_chunks
    start = c * chunk_length
    stop = wp.min(start + chunk_length, region_size)
    base = local * n_voxels
    acc = wp.float64(0.0)
    for k in range(start, stop):
        v = region[k]
        q = edep[base + v]
        if q != wp.int64(0):
            acc = acc + _batch_dose(q, voxel_mass[v], nhist, quantum)
    partial[tid] = acc


@wp.kernel
def region_reduce_chunks(
    partial: wp.array(dtype=wp.float64),
    n_chunks: int,
    region_index: int,
    capacity: int,
    n_batches: int,
    batch: int,
    tally: wp.array(dtype=wp.float64),
):
    """One thread per local column: its partials in chunk order, into its batch slot.

    ``tally`` is laid out ``(region, local column, batch)`` with ``capacity`` columns
    per region; the slot is written, not accumulated, so it needs no clearing.
    """
    local = wp.tid()
    acc = wp.float64(0.0)
    for c in range(n_chunks):
        acc = acc + partial[local * n_chunks + c]
    tally[(region_index * capacity + local) * n_batches + batch] = acc
