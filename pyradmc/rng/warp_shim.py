"""Kernel-side RNG shim for the Warp backend (cpu and cuda targets).

The stream is PCG32 on a per-particle ``uint32`` state, as documented in
:mod:`pyradmc.rng.interface`: ``wp.rand_init(seed, history_index)`` seeds it
counter-based per history, and each draw takes one step of the 32-bit linear
congruential generator and returns the top 24 bits of the step's RXS-M-XS output
permutation, a uniform on [0, 1) with 24-bit resolution. O'Neill, "PCG: A Family of
Simple Fast Space-Efficient Statistically Good Algorithms for Random Number
Generation", Harvey Mudd College HMC-CS-2014-0905 (2014); the step and permutation
constants are Warp's ``rand_pcg`` (Jarzynski & Olano, JCGT 9(3), 2020).

**Why not ``wp.randf``.** ``wp.randf`` computes the same step and permutation but
stores the permuted *output* as the next state, so its stream is the orbit of the
seed under one fixed permutation of the 2^32 states. Orbits of a permutation can be
arbitrarily short: this one has cycles of 4, 8, 10, 13, 19, 21, 32, 73, 148 and 206
states among those up to 256 (534 states, enumerated over all 2^32), and a particle
seeded on one draws the same few uniforms for ever. The 200 MeV Fano control at
seed 1000003 seeded a primary onto the 8-cycle (history 15951234), and the Moller
rejection loop then drew the same rejected pair for 7.5 h on CUDA (AGENTS.md
section 8, docs/decisions.md). Stepping the LCG instead, whose odd increment and
multiplier congruent to 1 mod 4 make it one cycle through all 2^32 states, gives
every stream the full period. The first draw from a seed equals ``wp.randf``'s; the
following ones do not (contract-tested, with a host emulation, in
``tests/unit/test_warp_rng.py``).

Why the struct: Warp user functions (``@wp.func``) receive scalar arguments **by
value** — a bare ``wp.uint32`` state would not advance across the ``uniform(state)``
call boundary, and every draw would repeat (probed, not assumed; warp 1.15). Array
*element* writes do cross that boundary, so the state lives in a per-particle slot
of a ``uint32`` array and the struct carries the (array, index) pair. The cost is a
load/store to that slot per draw; that is the price of physics source that compiles
identically for ``ref``, ``cpu`` and ``cuda`` (AGENTS.md 2.5), and it touches one
cached word per thread.

This module is Warp kernel code: exempt from ``mypy --strict`` (AGENTS.md 5) and
importable only when the ``warp`` optional dependency is installed.
"""

from __future__ import annotations

import warp as wp

__all__ = ["WarpRNGState", "init_slot", "keyed_uniform", "spawn_stream", "uniform"]


@wp.struct
class WarpRNGState:
    """Opaque per-particle RNG state: a slot index into a uint32 state array.

    Physics routines annotate their parameter ``RNGState`` and pass it to
    ``uniform`` unopened, exactly as with the host backend's ``numpy`` generator.
    """

    slots: wp.array(dtype=wp.uint32)
    idx: int


@wp.func
def init_slot(seed: int, history_index: int) -> wp.uint32:
    """Seed one history's stream: a pure function of ``(seed, history_index)``.

    Counter-based (AGENTS.md 2.3): independent of thread assignment, launch size,
    and batch decomposition — contract-tested.
    """
    return wp.rand_init(seed, history_index)


@wp.func
def _next_word(state: WarpRNGState) -> wp.uint32:
    """Advance the slot one LCG step and return the step's permuted 32-bit word.

    The arithmetic of Warp's ``rand_pcg`` (step, then RXS-M-XS), except that the
    slot keeps the LCG state, not the output: see the module docstring.
    """
    s = state.slots[state.idx] * wp.uint32(747796405) + wp.uint32(2891336453)
    state.slots[state.idx] = s
    c = ((s >> ((s >> wp.uint32(28)) + wp.uint32(4))) ^ s) * wp.uint32(277803737)
    return (c >> wp.uint32(22)) ^ c


@wp.func
def uniform(state: WarpRNGState) -> float:
    """Draw from U[0, 1) — the only RNG call physics routines make.

    The top 24 bits of the word, as ``wp.randf`` maps them: multiples of 2^-24 in
    [0, 1 - 2^-24]. It cannot produce 1.0, which the transport loop requires (see
    :class:`pyradmc.rng.interface.RNG.uniform`).
    """
    return float(_next_word(state) >> wp.uint32(8)) * (1.0 / 16777216.0)


@wp.func
def keyed_uniform(seed: int, key: int, subkey: int) -> float:
    """One U[0, 1) draw that is a pure function of ``(seed, key, subkey)``.

    For decisions that must come out the same however a computation is split and
    however often it is repeated — the Dij's stochastic truncation keys it on
    ``(salted seed, global column, voxel)`` and evaluates it in both its count and
    its compaction pass. Two-level counter hashing, ``rand_init(rand_init(seed,
    key), subkey)``, so no product ``key * n_subkeys`` is ever formed and nothing
    overflows int32 for any column and voxel count the kernels index. The first
    level's uint32 state is reinterpreted as the int32 seed of the second
    (two's-complement wrap; a bijection, so it loses nothing).

    ``wp.randf`` resolution: 24 bits (multiples of 2^-24 in [0, 1 - 2^-24]), so
    ``keyed_uniform(...) < p`` holds with probability ``p`` rounded *up* to the
    2^-24 grid (about 6e-8).
    """
    return wp.randf(wp.rand_init(int(wp.rand_init(seed, key)), subkey))


@wp.func
def spawn_stream(state: WarpRNGState) -> wp.uint32:
    """Derive a child stream for a spawned secondary from the parent's stream.

    Queued particles are transported concurrently, so a secondary cannot continue
    its parent's sequential stream the way the reference backend's stack does; it
    gets its own state, seeded from two parent draws. The child stream is thereby
    a deterministic function of ``(seed, history_index)`` and the parent's draw
    history, which preserves within-device run-to-run bit reproducibility no
    matter how kernels schedule the queue. The two words are reinterpreted as the
    int32 arguments of ``wp.rand_init`` (two's-complement wrap, as in
    :func:`keyed_uniform`).
    """
    first = int(_next_word(state))
    second = int(_next_word(state))
    return wp.rand_init(first, second)
