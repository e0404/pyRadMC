"""Ion tallies on the device: what a deposit adds to, and how batches become results.

**Tally.** Fixed-point (int64 quanta), one map for dose and one with the scorers' channels
beside it. A plan's beamlet touches a few percent of the grid, so the maps are divided into
blocks of :data:`BLOCK` consecutive voxels, and a deposit marks its block. Folding a batch,
truncating and clearing visit marked blocks only; their cost follows the beam, not the grid.

**A channel is filed as its difference to a constant**, in a unit of its own
(:class:`pyradmc.scoring.ions.ScoreTable`), and :func:`_channel` puts the two back together:
``extra * scale + constant * dose``. LETd's denominator, the dose of the source's
species, then costs an atomic only for the rare deposit of another particle.

Compiled without ``fast_math`` and without fused multiply-adds: a forward run's folded
result then equals :class:`pyradmc.backends.ion_results.IonBatchTally`'s to the bit
(test-pinned).

This module is Warp kernel code: exempt from ``mypy --strict`` (AGENTS.md 5).
"""

from __future__ import annotations

import warp as wp

from pyradmc.backends.warp.kernels import ENERGY_QUANTUM_MEV
from pyradmc.backends.warp.sparsify import _stochastic_entry

__all__ = [
    "BLOCK",
    "IonTally",
    "Scores",
    "Truncation",
    "compact_blocks",
    "count_blocks",
    "file_dose",
    "finish_blocks",
    "finish_run",
    "fold_beamlets",
    "fold_run",
    "n_sums",
]

wp.set_module_options({"enable_backward": False, "fast_math": False, "fuse_fp": False})

BLOCK = 32
"""Voxels per block. Consecutive in memory, so along the grid's last axis."""

_CLEAN, _HIT, _FOLDED = wp.uint8(0), wp.uint8(1), wp.uint8(2)
"""State of a block: untouched, hit since the last fold, folded at least once."""


def n_sums(channels: int, quantities: int) -> int:
    """Columns of a forward run's sums over batches; see :func:`fold_run`."""
    return 2 + 2 * channels + quantities


@wp.struct
class Scores:
    """Device copy of what a :class:`pyradmc.scoring.ions.ScoreTable` says of its channels."""

    n: int
    scale: wp.array(dtype=wp.float64)
    constant: wp.array(dtype=wp.float64)
    n_quantities: int
    numerator: wp.array(dtype=int)
    denominator: wp.array(dtype=int)
    """A channel, -1 for the dose, -2 for none."""


@wp.struct
class IonTally:
    """The maps of a group of beamlets; entry ``column * stride + voxel``."""

    dose: wp.array(dtype=wp.int64)
    extra: wp.array2d(dtype=wp.int64)
    """``(entry, channel)``. In this order: Warp keeps strides as int32 bytes, so a
    channel-first map would overflow its row stride at 2^28 entries."""
    state: wp.array(dtype=wp.uint8)
    stride: int
    """Voxels per column, rounded up to whole blocks."""


@wp.func
def file_dose(tally: IonTally, k: int, dose: wp.int64):
    """Add one deposit, in quanta, to entry ``k`` and mark its block."""
    if tally.state[k // BLOCK] != _HIT:
        tally.state[k // BLOCK] = _HIT
    wp.atomic_add(tally.dose, k, dose)


@wp.func
def _per_gram(quanta: wp.float64, mass: wp.float64, histories: wp.float64) -> wp.float64:
    """Quanta to MeV/g per history; zero in a voxel without mass."""
    if mass <= wp.float64(0.0):
        return wp.float64(0.0)
    return quanta * wp.float64(ENERGY_QUANTUM_MEV) / (mass * histories)


@wp.func
def _channel(scores: Scores, c: int, extra: wp.int64, dose: wp.float64) -> wp.float64:
    """Return a channel's sum, in quanta of dose times its unit, from what was filed."""
    return wp.float64(extra) * scores.scale[c] + scores.constant[c] * dose


@wp.func
def _error(mean: wp.float64, square: wp.float64, n_batches: int) -> wp.float64:
    """Return the standard error of the mean, from the batches' mean and mean square."""
    spread = wp.max(wp.float64(0.0), square - mean * mean)
    return wp.sqrt(spread * (wp.float64(1.0) / wp.float64(wp.max(1, n_batches - 1))))


# --- beamlet-resolved runs ---------------------------------------------------------


@wp.kernel
def fold_beamlets(
    tally: IonTally,
    voxel_mass: wp.array(dtype=wp.float64),
    histories: wp.float64,
    s1: wp.array(dtype=wp.float64),
    s2: wp.array(dtype=wp.float64),
):
    """Fold one batch's dose into the sums over batches, and clear it; one block.

    The channels stay where they are: without an uncertainty they need no batches.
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
        d = _per_gram(wp.float64(q), voxel_mass[base + i], histories)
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


@wp.struct
class Truncation:
    """The package's truncation rules, for a group of beamlets starting at ``first_column``."""

    relative: wp.float64
    stochastic: int
    seed: int
    """Salted seed of the roulette, whose uniform is keyed on (seed, column, voxel)."""
    first_column: int


@wp.func
def _stored(
    rule: Truncation, mean: wp.float64, sigma: wp.float64, top: wp.float64, column: int, voxel: int
):
    """Return the ``(value, sigma)`` an entry is stored with; a value of zero drops it."""
    threshold = rule.relative * top
    if rule.stochastic != 0:
        return _stochastic_entry(
            mean, sigma, threshold, rule.seed, rule.first_column + column, voxel
        )
    if mean > wp.float64(0.0) and mean >= threshold:
        return mean, sigma
    return wp.float64(0.0), wp.float64(0.0)


@wp.kernel
def count_blocks(
    tally: IonTally,
    mean: wp.array(dtype=wp.float64),
    sigma: wp.array(dtype=wp.float64),
    rule: Truncation,
    top: wp.array(dtype=wp.float64),
    kept: wp.array(dtype=int),
    per_column: wp.array(dtype=int),
):
    """Count the entries that a block stores under ``rule``."""
    block = wp.tid()
    n = int(0)  # noqa: UP018, RUF046 - a dynamic loop variable for Warp
    if tally.state[block] != _CLEAN:
        n_blocks = tally.stride // BLOCK
        column = block // n_blocks
        base = (block % n_blocks) * BLOCK
        for i in range(BLOCK):
            k = block * BLOCK + i
            value, _s = _stored(rule, mean[k], sigma[k], top[column], column, base + i)
            if value > wp.float64(0.0):
                n += 1
        wp.atomic_add(per_column, column, n)
    kept[block] = n


@wp.kernel
def compact_blocks(
    tally: IonTally,
    scores: Scores,
    voxel_mass: wp.array(dtype=wp.float64),
    histories: wp.float64,
    mean: wp.array(dtype=wp.float64),
    sigma: wp.array(dtype=wp.float64),
    rule: Truncation,
    top: wp.array(dtype=wp.float64),
    offset: wp.array(dtype=int),
    out_index: wp.array(dtype=wp.int64),
    out_dose: wp.array(dtype=wp.float64),
    out_sigma: wp.array(dtype=wp.float64),
    out_extra: wp.array2d(dtype=wp.float64),
):
    """Write a block's kept entries in voxel order, and clear the block for the next group.

    Same rules as :func:`pyradmc.backends.warp.kernels.compact_column_chunked` and its
    stochastic counterpart in :mod:`pyradmc.backends.warp.sparsify`, in blocks. The dose
    decides; a survivor of the roulette scales its channels like its dose, so their
    expectations are the untruncated ones and their ratios do not change.
    """
    block = wp.tid()
    if tally.state[block] == _CLEAN:
        return
    tally.state[block] = _CLEAN
    n_blocks = tally.stride // BLOCK
    column = block // n_blocks
    base = (block % n_blocks) * BLOCK
    cursor = offset[block]
    for i in range(BLOCK):
        k = block * BLOCK + i
        m = mean[k]
        value, stored = _stored(rule, m, sigma[k], top[column], column, base + i)
        if value > wp.float64(0.0):
            out_index[cursor] = wp.int64(base + i)
            out_dose[cursor] = value
            out_sigma[cursor] = stored
            for c in range(scores.n):
                # The dose is a mean per gram and history already.
                filed = _per_gram(wp.float64(tally.extra[k, c]), voxel_mass[base + i], histories)
                full = filed * scores.scale[c] + scores.constant[c] * m
                out_extra[cursor, c] = full * (value / m)
            cursor += 1
        mean[k] = wp.float64(0.0)
        sigma[k] = wp.float64(0.0)
        for c in range(scores.n):
            tally.extra[k, c] = wp.int64(0)


# --- forward runs --------------------------------------------------------------------


@wp.kernel
def fold_run(
    tally: IonTally,
    scores: Scores,
    voxel_mass: wp.array(dtype=wp.float64),
    histories: wp.float64,
    sums: wp.array2d(dtype=wp.float64),
):
    """Add one batch to the sums of :meth:`IonBatchTally.add_batch`, and clear its maps.

    Columns of ``sums``: dose and its square; each channel; each channel's square; each
    quantity's numerator times denominator.
    """
    block = wp.tid()
    if tally.state[block] != _HIT:
        return
    tally.state[block] = _FOLDED
    n = scores.n
    for i in range(BLOCK):
        k = block * BLOCK + i
        q = tally.dose[k]
        if q == wp.int64(0):
            continue
        tally.dose[k] = wp.int64(0)
        mass = voxel_mass[k]
        d = _per_gram(wp.float64(q), mass, histories)
        sums[k, 0] = sums[k, 0] + d
        sums[k, 1] = sums[k, 1] + d * d
        for j in range(scores.n_quantities):
            up = scores.numerator[j]
            down = scores.denominator[j]
            if down == -2:
                continue
            a = _per_gram(_channel(scores, up, tally.extra[k, up], wp.float64(q)), mass, histories)
            b = d
            if down >= 0:
                filed = _channel(scores, down, tally.extra[k, down], wp.float64(q))
                b = _per_gram(filed, mass, histories)
            sums[k, 2 + 2 * n + j] = sums[k, 2 + 2 * n + j] + a * b
        for c in range(n):
            v = _per_gram(_channel(scores, c, tally.extra[k, c], wp.float64(q)), mass, histories)
            tally.extra[k, c] = wp.int64(0)
            sums[k, 2 + c] = sums[k, 2 + c] + v
            sums[k, 2 + n + c] = sums[k, 2 + n + c] + v * v


@wp.func
def _quotient(numerator: wp.float64, denominator: wp.float64) -> wp.float64:
    if denominator > wp.float64(0.0):
        return numerator / denominator
    return wp.float64(0.0)


@wp.kernel
def finish_run(
    scores: Scores,
    n_batches: int,
    blocks: wp.array(dtype=int),
    sums: wp.array2d(dtype=wp.float64),
    out: wp.array2d(dtype=wp.float64),
):
    """Mirror of :meth:`IonBatchTally.finalize` for the touched ``blocks``.

    Columns of ``out``, which comes in zeroed: dose and its error, then every quantity and its
    error.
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
    scale = wp.float64(1.0) / wp.float64(wp.max(1, n_batches - 1))
    for j in range(scores.n_quantities):
        up = scores.numerator[j]
        down = scores.denominator[j]
        mean = sums[k, 2 + up] / n
        square = sums[k, 2 + scores.n + up] / n
        if down == -2:
            out[to, 2 + 2 * j] = mean
            out[to, 3 + 2 * j] = _error(mean, square, n_batches)
            continue
        norm = d
        norm2 = sums[k, 1] / n
        if down >= 0:
            norm = sums[k, 2 + down] / n
            norm2 = sums[k, 2 + scores.n + down] / n
        value = _quotient(mean, norm)
        spread = square - wp.float64(2.0) * value * (sums[k, 2 + 2 * scores.n + j] / n)
        spread = spread + value * value * norm2
        out[to, 2 + 2 * j] = value
        out[to, 3 + 2 * j] = _quotient(wp.sqrt(wp.max(wp.float64(0.0), spread) * scale), norm)
