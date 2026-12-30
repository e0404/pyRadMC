"""Ion tallies on the device: what a deposit adds to, and how batches become results.

**Tally.** Fixed-point (int64 quanta), one map for dose and one with up to four numerators
beside it. A plan's beamlet touches a few percent of the grid, so the maps are divided into
blocks of :data:`BLOCK` consecutive voxels, and a deposit marks its block. Folding a batch,
truncating and clearing visit marked blocks only; their cost follows the beam, not the grid.

**LETd's denominator** is the dose of the source's own species. Nearly every deposit is of
that species, so the kernel files the exceptions, with a minus sign, and the fold adds the
dose. The sum is the same integer, for one atomic less per step.

Compiled without ``fast_math`` and without fused multiply-adds: a forward run's folded
result then equals :class:`pyradmc.backends.ion_results.IonBatchTally`'s to the bit
(test-pinned).

This module is Warp kernel code: exempt from ``mypy --strict`` (AGENTS.md 5).
"""

from __future__ import annotations

import warp as wp

from pyradmc.backends.warp.kernels import ENERGY_QUANTUM_MEV

__all__ = [
    "BLOCK",
    "SCORE_BIOLOGY",
    "SCORE_LET",
    "SUMS_PER_LET",
    "IonTally",
    "compact_blocks",
    "count_blocks",
    "file_deposit",
    "finish_blocks",
    "finish_run",
    "fold_beamlets",
    "fold_run",
    "numerators",
]

wp.set_module_options({"enable_backward": False, "fast_math": False, "fuse_fp": False})

BLOCK = 32
"""Voxels per block. Consecutive in memory, so along the grid's last axis."""

SCORE_LET, SCORE_BIOLOGY = 1, 2
"""Flags of what is scored beside dose: LETd; alpha and sqrt(beta)."""

SUMS_PER_LET = 5
"""Forward sums LETd and its error need: L, N, L^2, N^2 and L N of each batch."""

_CLEAN, _HIT, _FOLDED = wp.uint8(0), wp.uint8(1), wp.uint8(2)
"""State of a block: untouched, hit since the last fold, folded at least once."""


def numerators(score: int) -> int:
    """Columns of :attr:`IonTally.extra`: (LET, own dose), then (alpha, sqrt(beta))."""
    return 2 * bool(score & SCORE_LET) + 2 * bool(score & SCORE_BIOLOGY)


@wp.struct
class IonTally:
    """The maps of a group of beamlets; entry ``column * stride + voxel``."""

    dose: wp.array(dtype=wp.int64)
    extra: wp.array2d(dtype=wp.int64)
    """``(entry, numerator)``. In this order: Warp keeps strides as int32 bytes, so a
    numerator-first map would overflow its row stride at 2^28 entries."""
    state: wp.array(dtype=wp.uint8)
    stride: int
    """Voxels per column, rounded up to whole blocks."""


@wp.func
def file_deposit(
    tally: IonTally, k: int, dose: wp.int64, let: wp.int64, alpha: wp.int64, sqrt_beta: wp.int64,
    is_own: int, score: int,
):  # fmt: skip
    """Add one deposit, in quanta, to entry ``k``. ``score`` is a compile-time constant."""
    if tally.state[k // BLOCK] != _HIT:
        tally.state[k // BLOCK] = _HIT
    wp.atomic_add(tally.dose, k, dose)
    first = 0
    if (score & SCORE_LET) != 0:
        first = 2
        if is_own != 0:
            wp.atomic_add(tally.extra, k, 0, let)
        else:
            wp.atomic_add(tally.extra, k, 1, -dose)
    if (score & SCORE_BIOLOGY) != 0:
        wp.atomic_add(tally.extra, k, first, alpha)
        wp.atomic_add(tally.extra, k, first + 1, sqrt_beta)


@wp.func
def _per_gram(quanta: wp.int64, mass: wp.float64, histories: wp.float64) -> wp.float64:
    """Quanta to MeV/g per history; zero in a voxel without mass."""
    if mass <= wp.float64(0.0):
        return wp.float64(0.0)
    return wp.float64(quanta) * wp.float64(ENERGY_QUANTUM_MEV) / (mass * histories)


@wp.func
def _error(mean: wp.float64, square: wp.float64, n_batches: int) -> wp.float64:
    """Return the standard error of the mean, from the batches' mean and mean square."""
    spread = wp.max(wp.float64(0.0), square - mean * mean)
    return wp.sqrt(spread * (wp.float64(1.0) / wp.float64(wp.max(1, n_batches - 1))))


# --- beamlet-resolved runs ---------------------------------------------------------


@wp.kernel
def fold_beamlets(
    tally: IonTally,
    has_let: int,
    voxel_mass: wp.array(dtype=wp.float64),
    histories: wp.float64,
    s1: wp.array(dtype=wp.float64),
    s2: wp.array(dtype=wp.float64),
):
    """Fold one batch's dose into the sums over batches, and clear it; one block.

    The numerators stay where they are: without an uncertainty they need no batches.
    """
    block = wp.tid()
    if tally.state[block] != _HIT:
        return
    tally.state[block] = _FOLDED
    base = (block % (tally.stride // BLOCK)) * BLOCK
    for i in range(BLOCK):
        k = block * BLOCK + i
        q = tally.dose[k]
        if q == wp.int64(0):
            continue
        tally.dose[k] = wp.int64(0)
        if has_let != 0:
            tally.extra[k, 1] = tally.extra[k, 1] + q
        d = _per_gram(q, voxel_mass[base + i], histories)
        s1[k] = s1[k] + d
        s2[k] = s2[k] + d * d


@wp.kernel
def finish_blocks(
    tally: IonTally,
    n_batches: int,
    s1: wp.array(dtype=wp.float64),
    s2: wp.array(dtype=wp.float64),
    top: wp.array(dtype=wp.float64),
):
    """Turn the sums into mean and standard error in place; find each column's maximum."""
    block = wp.tid()
    if tally.state[block] == _CLEAN:
        return
    highest = wp.float64(0.0)
    for i in range(BLOCK):
        k = block * BLOCK + i
        if s1[k] == wp.float64(0.0):
            continue
        mean = s1[k] / wp.float64(n_batches)
        s2[k] = _error(mean, s2[k] / wp.float64(n_batches), n_batches)
        s1[k] = mean
        highest = wp.max(highest, mean)
    wp.atomic_max(top, block // (tally.stride // BLOCK), highest)


@wp.kernel
def count_blocks(
    tally: IonTally,
    mean: wp.array(dtype=wp.float64),
    truncation: wp.float64,
    top: wp.array(dtype=wp.float64),
    kept: wp.array(dtype=int),
    per_column: wp.array(dtype=int),
):
    """Count a block's entries at or above ``truncation`` times the column's maximum."""
    block = wp.tid()
    n = int(0)  # noqa: UP018, RUF046 - a dynamic loop variable for Warp
    if tally.state[block] != _CLEAN:
        column = block // (tally.stride // BLOCK)
        threshold = truncation * top[column]
        for i in range(BLOCK):
            m = mean[block * BLOCK + i]
            if m > wp.float64(0.0) and m >= threshold:
                n += 1
        wp.atomic_add(per_column, column, n)
    kept[block] = n


@wp.kernel
def compact_blocks(
    tally: IonTally,
    n_numerators: int,
    voxel_mass: wp.array(dtype=wp.float64),
    histories: wp.float64,
    mean: wp.array(dtype=wp.float64),
    sigma: wp.array(dtype=wp.float64),
    truncation: wp.float64,
    top: wp.array(dtype=wp.float64),
    offset: wp.array(dtype=int),
    out_index: wp.array(dtype=wp.int64),
    out_dose: wp.array(dtype=wp.float64),
    out_sigma: wp.array(dtype=wp.float64),
    out_extra: wp.array2d(dtype=wp.float64),
):
    """Write a block's kept entries in voxel order, and clear the block for the next group.

    Same rule as :func:`pyradmc.backends.warp.kernels.compact_column_chunked`, the
    package's hard truncation, in blocks.
    """
    block = wp.tid()
    if tally.state[block] == _CLEAN:
        return
    tally.state[block] = _CLEAN
    n_blocks = tally.stride // BLOCK
    threshold = truncation * top[block // n_blocks]
    base = (block % n_blocks) * BLOCK
    cursor = offset[block]
    for i in range(BLOCK):
        k = block * BLOCK + i
        m = mean[k]
        if m > wp.float64(0.0) and m >= threshold:
            out_index[cursor] = wp.int64(base + i)
            out_dose[cursor] = m
            out_sigma[cursor] = sigma[k]
            for c in range(n_numerators):
                out_extra[cursor, c] = _per_gram(tally.extra[k, c], voxel_mass[base + i], histories)
            cursor += 1
        mean[k] = wp.float64(0.0)
        sigma[k] = wp.float64(0.0)
        for c in range(n_numerators):
            tally.extra[k, c] = wp.int64(0)


# --- forward runs --------------------------------------------------------------------


@wp.kernel
def fold_run(
    tally: IonTally,
    score: int,
    voxel_mass: wp.array(dtype=wp.float64),
    histories: wp.float64,
    sums: wp.array2d(dtype=wp.float64),
):
    """Add one batch to the sums of :meth:`IonBatchTally.add_batch`, and clear its maps.

    Columns of ``sums``: dose and its square, then :data:`SUMS_PER_LET` for LETd. Alpha and
    sqrt(beta) carry no error, so they stay in the tally until the end.
    """
    block = wp.tid()
    if tally.state[block] != _HIT:
        return
    tally.state[block] = _FOLDED
    for i in range(BLOCK):
        k = block * BLOCK + i
        q = tally.dose[k]
        if q == wp.int64(0):
            continue
        tally.dose[k] = wp.int64(0)
        mass = voxel_mass[k]
        d = _per_gram(q, mass, histories)
        sums[k, 0] = sums[k, 0] + d
        sums[k, 1] = sums[k, 1] + d * d
        if (score & SCORE_LET) != 0:
            let = _per_gram(tally.extra[k, 0], mass, histories)
            own = _per_gram(tally.extra[k, 1] + q, mass, histories)
            tally.extra[k, 0] = wp.int64(0)
            tally.extra[k, 1] = wp.int64(0)
            sums[k, 2] = sums[k, 2] + let
            sums[k, 3] = sums[k, 3] + own
            sums[k, 4] = sums[k, 4] + let * let
            sums[k, 5] = sums[k, 5] + own * own
            sums[k, 6] = sums[k, 6] + let * own


@wp.func
def _quotient(numerator: wp.float64, denominator: wp.float64) -> wp.float64:
    if denominator > wp.float64(0.0):
        return numerator / denominator
    return wp.float64(0.0)


@wp.kernel
def finish_run(
    tally: IonTally,
    score: int,
    n_batches: int,
    voxel_mass: wp.array(dtype=wp.float64),
    histories: wp.float64,
    blocks: wp.array(dtype=int),
    sums: wp.array2d(dtype=wp.float64),
    out: wp.array2d(dtype=wp.float64),
):
    """Mirror of :meth:`IonBatchTally.finalize` for the touched ``blocks``.

    ``histories`` is the whole run's. Columns of ``out``, which comes in zeroed: dose and
    its error, LETd and its error, alpha, sqrt(beta); those not scored are left out.
    """
    row, i = wp.tid()
    k = blocks[row] * BLOCK + i
    if sums[k, 0] == wp.float64(0.0):
        return
    to = row * BLOCK + i
    n = wp.float64(n_batches)
    d = sums[k, 0] / n
    out[to, 0] = d
    out[to, 1] = _error(d, sums[k, 1] / n, n_batches)
    c = 0
    if (score & SCORE_LET) != 0:
        own = sums[k, 3] / n
        let = _quotient(sums[k, 2] / n, own)
        spread = sums[k, 4] / n - wp.float64(2.0) * let * (sums[k, 6] / n)
        spread = spread + let * let * (sums[k, 5] / n)
        scale = wp.float64(1.0) / wp.float64(wp.max(1, n_batches - 1))
        out[to, 2] = let
        out[to, 3] = _quotient(wp.sqrt(wp.max(wp.float64(0.0), spread) * scale), own)
        c = 2
    if (score & SCORE_BIOLOGY) != 0:
        for j in range(2):
            value = _per_gram(tally.extra[k, c + j], voxel_mass[k], histories)
            out[to, 2 + c + j] = _quotient(value, d)
