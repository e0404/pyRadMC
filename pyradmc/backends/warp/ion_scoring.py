"""Ion tallies on the device: what a deposit adds to, and how batches become results.

**Tally.** Fixed-point (int64 quanta), one map for dose and one with the scorers' channels
beside it. A plan's beamlet touches a few percent of the grid, so the maps are divided into
blocks of :data:`BLOCK` consecutive voxels, and a deposit marks its block. Folding a batch,
truncating and clearing visit marked blocks only; their cost follows the beam, not the grid.

**A channel is filed as its difference to a constant**, in a unit of its own
(:class:`pyradmc.scoring.ions.ScoreTable`), and :func:`_channel` puts the two back together:
``extra * scale + constant * dose``. LETd's denominator, the dose of the source's
species, then costs an atomic only for the rare deposit of another particle.

**A spectrum** (:mod:`pyradmc.scoring.ion_spectrum`) has hundreds of entries per voxel, of which
a handful are hit. It is kept in pages of :data:`PAGE_VOXELS` voxels by :data:`PAGE_NODES` energy
nodes of one particle and state, found through a hash table with open addressing. A thread that
needs a page claims the first free slot of the page's probe sequence with one compare-and-swap,
whose outcome tells the losers of a race which page is there now: nobody waits, and no slot is
wasted. Which slot a page gets depends on the race, its sums do not; they are read by page number.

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
    "PAGE",
    "PAGE_NODES",
    "PAGE_VOXELS",
    "IonTally",
    "Scores",
    "SpectrumPages",
    "Truncation",
    "compact_blocks",
    "compact_entries",
    "compact_pages",
    "count_blocks",
    "count_entries",
    "count_pages",
    "file_dose",
    "file_spectrum",
    "finish_blocks",
    "finish_run",
    "fold_beamlets",
    "fold_run",
    "n_sums",
]

wp.set_module_options({"enable_backward": False, "fast_math": False, "fuse_fp": False})

BLOCK = 32
"""Voxels per block. Consecutive in memory, so along the grid's last axis."""

PAGE_NODES = 4
"""Energy nodes per page of a spectrum."""

PAGE_VOXELS = 8
"""Consecutive voxels per page."""

PAGE = PAGE_VOXELS * PAGE_NODES
"""Entries per page."""

_PROBES = 256
"""Slots tried for a page before its deposit is given up as lost, which fails the run."""

_SCATTER = 2654435761
"""A prime above any table size: with a slot for every page no two share one."""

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
class SpectrumPages:
    """The pages of a spectrum; see the module docstring."""

    key: wp.array(dtype=int)
    """Page number plus one per slot, 0 for a free one. The page number is ``(voxel // PAGE_VOXELS
    * 2 * particles + 2 * particle + stopped) * per_axis + node // PAGE_NODES``."""
    quanta: wp.array(dtype=wp.int64)
    """``slot * PAGE + (voxel % PAGE_VOXELS) * PAGE_NODES + node % PAGE_NODES``."""
    capacity: int
    particles: int
    per_axis: int
    nodes: int
    first: float
    per_node: float
    """Arguments of :func:`pyradmc.physics.ion.spectrum_node`."""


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
    spectrum: SpectrumPages
    """Read by the kernel that is compiled for it only."""


@wp.func
def file_dose(tally: IonTally, k: int, dose: wp.int64):
    """Add one deposit, in quanta, to entry ``k`` and mark its block."""
    if tally.state[k // BLOCK] != _HIT:
        tally.state[k // BLOCK] = _HIT
    wp.atomic_add(tally.dose, k, dose)


@wp.func
def _slot(pages: SpectrumPages, page: int) -> int:
    """Slot of a page, claimed if it has none yet; -1 if there is no room."""
    slot = int(wp.int64(page) * wp.int64(_SCATTER) % wp.int64(pages.capacity))
    for _probe in range(_PROBES):
        held = pages.key[slot]
        if held == 0:
            held = wp.atomic_cas(pages.key, slot, 0, page + 1)
        if held == 0 or held == page + 1:
            return slot
        slot += 1
        if slot == pages.capacity:
            slot = 0
    return -1


@wp.func
def _file_node(pages: SpectrumPages, voxel: int, row: int, node: int, quanta: wp.int64):
    """Add to one node of a voxel's spectrum; return what found no room."""
    if quanta == wp.int64(0):
        return quanta
    page = (voxel // PAGE_VOXELS * 2 * pages.particles + row) * pages.per_axis + node // PAGE_NODES
    slot = _slot(pages, page)
    if slot < 0:
        return quanta
    at = slot * PAGE + voxel % PAGE_VOXELS * PAGE_NODES + node % PAGE_NODES
    wp.atomic_add(pages.quanta, at, quanta)
    return wp.int64(0)


@wp.func
def file_spectrum(
    pages: SpectrumPages, voxel: int, row: int, node: int, weight: float, dose: wp.int64
):
    """Share a deposit between ``node`` and the next, in whole quanta; return what was lost.

    ``row`` is ``2 * particle + stopped``.
    """
    upper = wp.int64(wp.rint(wp.float64(dose) * wp.float64(weight)))
    lost = _file_node(pages, voxel, row, node, dose - upper)
    return lost + _file_node(pages, voxel, row, node + 1, upper)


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


# --- spectra -----------------------------------------------------------------------------


@wp.kernel
def count_pages(pages: SpectrumPages, filled: wp.array(dtype=int)):
    """Count the entries of each slot."""
    slot = wp.tid()
    n = int(0)  # noqa: UP018, RUF046 - a dynamic loop variable for Warp
    if pages.key[slot] != 0:
        for i in range(PAGE):
            if pages.quanta[slot * PAGE + i] != wp.int64(0):
                n += 1
    filled[slot] = n


@wp.kernel
def compact_pages(
    pages: SpectrumPages,
    offset: wp.array(dtype=int),
    voxel: wp.array(dtype=int),
    entry: wp.array(dtype=int),
    quanta: wp.array(dtype=wp.int64),
):
    """Write a slot's entries as (voxel, entry of the voxel, quanta), and free it."""
    slot = wp.tid()
    if pages.key[slot] == 0:
        return
    page = pages.key[slot] - 1
    pages.key[slot] = 0
    rows = 2 * pages.particles
    row = page // pages.per_axis % rows
    base = page // pages.per_axis // rows * PAGE_VOXELS
    first = row * pages.nodes + page % pages.per_axis * PAGE_NODES
    cursor = offset[slot]
    for i in range(PAGE):
        q = pages.quanta[slot * PAGE + i]
        if q != wp.int64(0):
            voxel[cursor] = base + i // PAGE_NODES
            entry[cursor] = first + i % PAGE_NODES
            quanta[cursor] = q
            cursor += 1
            pages.quanta[slot * PAGE + i] = wp.int64(0)


@wp.func
def _find(pages: SpectrumPages, page: int) -> int:
    """Slot of a page, or -1 if nothing was filed in it."""
    slot = int(wp.int64(page) * wp.int64(_SCATTER) % wp.int64(pages.capacity))
    for _probe in range(_PROBES):
        held = pages.key[slot]
        if held == page + 1:
            return slot
        if held == 0:
            return -1
        slot += 1
        if slot == pages.capacity:
            slot = 0
    return -1


@wp.kernel
def count_entries(
    pages: SpectrumPages,
    stride: int,
    column: wp.array(dtype=int),
    voxel: wp.array(dtype=wp.int64),
    filled: wp.array(dtype=int),
):
    """Count the nodes of each entry of a matrix; ``stride`` as in :class:`IonTally`."""
    entry = wp.tid()
    k = column[entry] * stride + int(voxel[entry])
    first = k // PAGE_VOXELS * 2 * pages.particles * pages.per_axis
    n = int(0)  # noqa: UP018, RUF046 - a dynamic loop variable for Warp
    for page in range(2 * pages.particles * pages.per_axis):
        slot = _find(pages, first + page)
        if slot >= 0:
            at = slot * PAGE + k % PAGE_VOXELS * PAGE_NODES
            for i in range(PAGE_NODES):
                if pages.quanta[at + i] != wp.int64(0):
                    n += 1
    filled[entry] = n


@wp.kernel
def compact_entries(
    pages: SpectrumPages,
    stride: int,
    column: wp.array(dtype=int),
    voxel: wp.array(dtype=wp.int64),
    dose: wp.array(dtype=wp.float64),
    offset: wp.array(dtype=int),
    out_column: wp.array(dtype=wp.uint16),
    out_energy: wp.array(dtype=float),
):
    """Write the nodes of each entry of a matrix in order, sharing its stored ``dose``.

    The quanta of an entry's nodes sum to those of its dose, so the shares need neither the
    mass nor the histories, and follow the roulette's scaling.
    """
    entry = wp.tid()
    k = column[entry] * stride + int(voxel[entry])
    first = k // PAGE_VOXELS * 2 * pages.particles * pages.per_axis
    cursor = offset[entry]
    total = wp.int64(0)
    for page in range(2 * pages.particles * pages.per_axis):
        slot = _find(pages, first + page)
        if slot >= 0:
            at = slot * PAGE + k % PAGE_VOXELS * PAGE_NODES
            for i in range(PAGE_NODES):
                total += pages.quanta[at + i]
    for page in range(2 * pages.particles * pages.per_axis):
        slot = _find(pages, first + page)
        if slot >= 0:
            at = slot * PAGE + k % PAGE_VOXELS * PAGE_NODES
            node = page // pages.per_axis * pages.nodes + page % pages.per_axis * PAGE_NODES
            for i in range(PAGE_NODES):
                q = pages.quanta[at + i]
                if q != wp.int64(0):
                    out_column[cursor] = wp.uint16(node + i)
                    share = wp.float64(q) / wp.float64(total)
                    out_energy[cursor] = float(dose[entry] * share)
                    cursor += 1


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
