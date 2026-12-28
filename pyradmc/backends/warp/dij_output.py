"""What a Dij stores, on the device: the voxel mask and the compact number formats.

The kernels behind ``run_dij(voxel_mask=..., storage="compact")``. They run only when
asked for: the default path launches nothing from this module, and no existing kernel
changes.

- :func:`clear_unmasked` zeroes a group's dense means outside the mask, after the
  column maxima are taken and before the kept entries are counted. A zero entry is
  dropped in both truncation modes, so the counting and compaction kernels need no mask
  of their own, and the threshold is the unmasked column's.
- :func:`to_int32` and :func:`to_float32` convert a compacted block. The engine caps a
  column block's voxel index inside int32 already; float32 rounds a dose or sigma by at
  most 6e-8 of itself.

This module is Warp kernel code: exempt from ``mypy --strict`` (AGENTS.md 5) and
importable only when the ``warp`` optional dependency is installed.
"""

from __future__ import annotations

import warp as wp

__all__ = ["clear_unmasked", "to_float32", "to_int32"]

wp.set_module_options({"enable_backward": False})


@wp.kernel
def clear_unmasked(mean: wp.array(dtype=wp.float64), n_voxels: int, mask: wp.array(dtype=wp.uint8)):
    """Zero one entry of a dense group map if its voxel is outside the mask."""
    tid = wp.tid()
    if mask[tid % n_voxels] == wp.uint8(0):
        mean[tid] = wp.float64(0.0)


@wp.kernel
def to_int32(src: wp.array(dtype=wp.int64), out: wp.array(dtype=wp.int32)):
    """Narrow one voxel index."""
    tid = wp.tid()
    out[tid] = wp.int32(src[tid])


@wp.kernel
def to_float32(src: wp.array(dtype=wp.float64), out: wp.array(dtype=wp.float32)):
    """Round one dose or sigma."""
    tid = wp.tid()
    out[tid] = wp.float32(src[tid])
