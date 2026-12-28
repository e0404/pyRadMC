"""Contract tests for the Warp kernel-side RNG shim.

The same contract the host RNG satisfies (``tests/unit/test_interface_contracts.py``),
restated for kernel-side state: draws in the half-open interval [0, 1), streams that
are pure functions of ``(seed, history_index)`` independent of launch decomposition,
and — specific to the shim — bit-identity with warp's builtin stream, so that wrapping
the state in a struct can never silently change the random sequence.

Reproducibility assertions here are all *within* one device, per AGENTS.md 2.3.
"""

from __future__ import annotations

import numpy as np
import pytest

wp = pytest.importorskip("warp", reason="warp-lang optional dependency not installed")

pytestmark = pytest.mark.warp

DEVICES = [
    "cpu",
    pytest.param("cuda:0", marks=pytest.mark.gpu),
]


def _skip_without_device(device: str) -> None:
    if device.startswith("cuda") and not wp.is_cuda_available():
        pytest.skip("no CUDA device")


@pytest.fixture(scope="module")
def kernels():
    """Compile the test kernels once for the module."""
    from pyradmc.rng.warp_shim import WarpRNGState, init_slot, uniform

    @wp.kernel
    def draw_many(
        seed: int,
        n_draws: int,
        slots: wp.array(dtype=wp.uint32),
        out: wp.array2d(dtype=float),
    ):
        tid = wp.tid()
        slots[tid] = init_slot(seed, tid)
        state = WarpRNGState()
        state.slots = slots
        state.idx = tid
        for j in range(n_draws):
            out[tid, j] = uniform(state)

    @wp.kernel
    def draw_one_history(
        seed: int,
        history: int,
        slots: wp.array(dtype=wp.uint32),
        out: wp.array(dtype=float),
    ):
        slots[0] = init_slot(seed, history)
        state = WarpRNGState()
        state.slots = slots
        state.idx = 0
        for j in range(out.shape[0]):
            out[j] = uniform(state)

    @wp.kernel
    def draw_builtin(seed: int, history: int, out: wp.array(dtype=float)):
        s = wp.rand_init(seed, history)
        for j in range(out.shape[0]):
            out[j] = wp.randf(s)

    return draw_many, draw_one_history, draw_builtin


@pytest.mark.parametrize("device", DEVICES)
def test_uniform_in_half_open_interval(kernels, seed: int, device: str) -> None:
    """No draw may be negative, and none may round to exactly 1.0.

    An exact 1.0 gives an infinite Woodcock path and a division by zero in the Kahn
    loop; float32 rounding-to-one is the classic failure of 32-bit generators. 1e7
    draws through the actual shim the physics routines call.
    """
    _skip_without_device(device)
    draw_many, _, _ = kernels
    n_threads, n_draws = 10_000, 1_000
    slots = wp.zeros(n_threads, dtype=wp.uint32, device=device)
    out = wp.zeros((n_threads, n_draws), dtype=float, device=device)
    wp.launch(draw_many, dim=n_threads, inputs=[seed, n_draws, slots], outputs=[out], device=device)
    u = out.numpy()
    assert np.all(u >= 0.0)
    assert np.all(u < 1.0)


# --- host emulation of the stream (integer arithmetic: exact on every target) ------
_MASK = 0xFFFFFFFF

# The seed and history of the 200 MeV Fano control that never finished (AGENTS.md
# section 8, docs/decisions.md 2026-12-07): its primary's slot, 3015203597, lies on an
# 8-cycle of the hash ``wp.randf`` iterates, and so does every state its stream visits.
TRAPPED_SEED = 1_000_003
TRAPPED_HISTORY = 15_951_234
TRAPPED_SLOT = 3_015_203_597
# The slot the Moller rejection loop spun on, on the same 8-cycle.
TRAPPED_MOLLER_SLOT = 3_043_653_478
# Members of the two shortest cycles of that hash (lengths 4 and 8, found by
# enumerating all 2^32 states).
SHORT_CYCLE_SLOTS = (1_223_387_312, 2_986_873_789, TRAPPED_MOLLER_SLOT, TRAPPED_SLOT)


def _hash(s: int) -> int:
    """Warp's ``rand_pcg``: the PCG RXS-M-XS output permutation of one LCG step."""
    b = (s * 747796405 + 2891336453) & _MASK
    c = (((b >> ((b >> 28) + 4)) ^ b) * 277803737) & _MASK
    return ((c >> 22) ^ c) & _MASK


def _rand_init(seed: int, offset: int) -> int:
    """Warp's ``rand_init(seed, offset)``."""
    return _hash(((seed & _MASK) + _hash(offset & _MASK)) & _MASK)


class _EmulatedStream:
    """The shim's stream from a raw slot, on the host, with a draw budget.

    The slot takes one step of the 32-bit LCG per draw and the draw is the top 24 bits
    of that step's RXS-M-XS permutation (PCG32). ``pyradmc.rng.uniform`` calls
    ``random()``; running out of budget raises, so a rejection loop that cannot accept
    fails a test instead of hanging it.
    """

    def __init__(self, slot: int, budget: int = 1 << 62) -> None:
        self.slot = slot
        self.budget = budget

    def random(self) -> float:
        if self.budget == 0:
            raise RuntimeError("draw budget exhausted: the sampler is not accepting")
        self.budget -= 1
        self.slot = (self.slot * 747796405 + 2891336453) & _MASK
        c = (((self.slot >> ((self.slot >> 28) + 4)) ^ self.slot) * 277803737) & _MASK
        return float((((c >> 22) ^ c) & _MASK) >> 8) / 16777216.0


def _pcg32_uniforms(slot: int, n: int) -> np.ndarray:
    stream = _EmulatedStream(slot)
    return np.array([stream.random() for _ in range(n)], dtype=np.float32)


@pytest.fixture(scope="module")
def slot_kernel():
    """Draw ``out.shape[0]`` uniforms through the shim from a given raw slot."""
    from pyradmc.rng.warp_shim import WarpRNGState, uniform

    @wp.kernel
    def draw_from_slot(
        slot: wp.uint32, slots: wp.array(dtype=wp.uint32), out: wp.array(dtype=float)
    ):
        slots[0] = slot
        state = WarpRNGState()
        state.slots = slots
        state.idx = 0
        for j in range(out.shape[0]):
            out[j] = uniform(state)

    return draw_from_slot


def test_trapped_history_seeds_onto_a_short_cycle_of_the_builtin_hash() -> None:
    """The recorded hang, restated on the host: why the shim cannot iterate ``rand_pcg``.

    ``wp.randf`` stores its output as its next state, so its stream is the orbit of
    the seed under one fixed permutation of the 2^32 states, and an orbit can be
    short. The trapped history's orbit has eight states.
    """
    assert _rand_init(TRAPPED_SEED, TRAPPED_HISTORY) == TRAPPED_SLOT
    orbit = [TRAPPED_SLOT]
    for _ in range(16):
        orbit.append(_hash(orbit[-1]))
    assert orbit[8] == TRAPPED_SLOT
    assert len(set(orbit)) == 8
    assert TRAPPED_MOLLER_SLOT in orbit


@pytest.mark.parametrize("device", DEVICES)
def test_shim_stream_is_pcg32(kernels, seed: int, device: str) -> None:
    """The device stream is the documented generator, bit for bit, on every target.

    Seeding is ``wp.rand_init``; each draw takes one step of the 32-bit LCG and returns
    the top 24 bits of that step's RXS-M-XS permutation (PCG32). Its first draw is
    ``wp.randf``'s, which applies the same step and permutation; the following ones
    differ, because ``wp.randf`` steps from the permuted output instead of from the
    LCG state. An extra, dropped or reordered draw breaks the equality, and so does a
    stream other than the documented one. Integer arithmetic, so exact on CPU and CUDA.
    """
    _skip_without_device(device)
    _, draw_one_history, draw_builtin = kernels
    for s, history in ((seed, 0), (seed, 1), (seed, 12345), (TRAPPED_SEED, TRAPPED_HISTORY)):
        slots = wp.zeros(1, dtype=wp.uint32, device=device)
        via_shim = wp.zeros(64, dtype=float, device=device)
        builtin = wp.zeros(64, dtype=float, device=device)
        wp.launch(
            draw_one_history,
            dim=1,
            inputs=[s, history, slots],
            outputs=[via_shim],
            device=device,
        )
        wp.launch(draw_builtin, dim=1, inputs=[s, history], outputs=[builtin], device=device)
        assert np.array_equal(via_shim.numpy(), _pcg32_uniforms(_rand_init(s, history), 64))
        assert via_shim.numpy()[0] == builtin.numpy()[0]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("slot", SHORT_CYCLE_SLOTS)
def test_stream_from_a_short_cycle_slot_does_not_repeat(
    slot_kernel, slot: int, device: str
) -> None:
    """A stream seeded on a short cycle of the builtin hash still has the full period.

    The LCG step is one cycle through all 2^32 states, so no slot recurs before 2^32
    draws: 4096 draws are 4096 states and, as 24-bit words (birthday bound about 0.5
    coincidences), essentially 4096 distinct uniforms. Iterating the builtin hash
    gives 4 or 8 distinct values from these slots, which is what hung the 200 MeV
    Fano control.
    """
    _skip_without_device(device)
    slots = wp.zeros(1, dtype=wp.uint32, device=device)
    out = wp.zeros(4096, dtype=float, device=device)
    wp.launch(slot_kernel, dim=1, inputs=[wp.uint32(slot), slots], outputs=[out], device=device)
    u = out.numpy()
    assert np.unique(u).size >= 4090
    assert np.array_equal(u, _pcg32_uniforms(slot, 4096))


@pytest.mark.parametrize("device", DEVICES)
def test_spawn_stream_seeds_from_two_words_of_the_parent(device: str) -> None:
    """A child slot is ``rand_init`` of the parent's next two words, read as int32.

    It advances the parent by exactly two draws, so the parent's stream after a
    spawn continues where two ``uniform`` calls would have left it.
    """
    _skip_without_device(device)
    from pyradmc.rng.warp_shim import WarpRNGState, spawn_stream, uniform

    @wp.kernel
    def spawn_then_draw(
        slot: wp.uint32,
        slots: wp.array(dtype=wp.uint32),
        child: wp.array(dtype=wp.uint32),
        after: wp.array(dtype=float),
    ):
        slots[0] = slot
        state = WarpRNGState()
        state.slots = slots
        state.idx = 0
        child[0] = spawn_stream(state)
        after[0] = uniform(state)

    def as_int32(word: int) -> int:
        return word - (1 << 32) if word >= 1 << 31 else word

    for slot in (TRAPPED_SLOT, 12345):
        slots = wp.zeros(1, dtype=wp.uint32, device=device)
        child = wp.zeros(1, dtype=wp.uint32, device=device)
        after = wp.zeros(1, dtype=float, device=device)
        wp.launch(
            spawn_then_draw,
            dim=1,
            inputs=[wp.uint32(slot), slots],
            outputs=[child, after],
            device=device,
        )
        stream = _EmulatedStream(slot)
        words = []
        for _ in range(2):
            stream.random()
            c = (((stream.slot >> ((stream.slot >> 28) + 4)) ^ stream.slot) * 277803737) & _MASK
            words.append(((c >> 22) ^ c) & _MASK)
        expected = _rand_init(as_int32(words[0]), as_int32(words[1]))
        assert int(child.numpy()[0]) == expected
        assert after.numpy()[0] == np.float32(stream.random())


def test_moller_sampler_terminates_from_the_recorded_trap() -> None:
    """The rejection loop that spun for 7.5 h accepts on the shim's stream.

    Recorded on CUDA and on Warp CPU alike: the trapped history's primary reached its
    first Moller event at 41.642 MeV (ECUT 0.2 MeV) with its slot at 3043653478, and
    every rejection round drew the same pair of the 8-cycle. From that slot, on the
    stream the device now draws (``test_shim_stream_is_pcg32``), the sampler returns
    event after event; the draw budget bounds the test if that ever regresses.
    """
    from pyradmc.physics.moller import sample_moller_delta_energy

    state = _EmulatedStream(TRAPPED_MOLLER_SLOT, budget=10_000)
    for _ in range(100):  # successive events on one stream
        delta = sample_moller_delta_energy(41.642, 0.2, state)
        assert 0.2 <= delta <= 0.5 * 41.642 + 1e-6


@pytest.mark.parametrize("device", DEVICES)
def test_stream_independent_of_launch_partitioning(kernels, seed: int, device: str) -> None:
    """Counter-based seeding: the stream depends on (seed, history_index) only.

    History ``i`` drawn inside a wide launch must reproduce, bit for bit on the same
    device, history ``i`` drawn alone in a dim-1 launch. This is what makes a result
    independent of batch decomposition and thread scheduling.
    """
    _skip_without_device(device)
    draw_many, draw_one_history, _ = kernels
    n_threads, n_draws = 8, 16
    slots = wp.zeros(n_threads, dtype=wp.uint32, device=device)
    wide = wp.zeros((n_threads, n_draws), dtype=float, device=device)
    wp.launch(
        draw_many, dim=n_threads, inputs=[seed, n_draws, slots], outputs=[wide], device=device
    )
    wide_np = wide.numpy()

    for history in range(n_threads):
        slot = wp.zeros(1, dtype=wp.uint32, device=device)
        alone = wp.zeros(n_draws, dtype=float, device=device)
        wp.launch(
            draw_one_history, dim=1, inputs=[seed, history, slot], outputs=[alone], device=device
        )
        assert np.array_equal(alone.numpy(), wide_np[history])

    # Distinct histories must not share a stream.
    assert not np.array_equal(wide_np[0], wide_np[1])
