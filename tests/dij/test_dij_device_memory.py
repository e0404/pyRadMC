"""A device-resident Dij budgets its own output (``WarpEngine.run_dij_device``).

``run_dij_device`` keeps every group's compacted block on the device and
concatenates them there. The auto group size budgets the dense group maps and the
queues, not that output, so a large matrix used to fail out of memory part-way,
after the transport (measured on a 48 GB card: a 6 GB untruncated matrix peaked at
15.9 GB with group 50). Now the device path plans the output after each group
(:class:`~pyradmc.backends.warp.engine._DeviceOutputPlan`, whose arithmetic is pinned
in ``tests/unit/test_dij_device_output_plan.py``): it shrinks a later auto-sized
group when the dense maps no longer fit beside the projected matrix, and raises a
``MemoryError`` naming the matrix and the memory before transporting a group that
cannot fit.

A small card is emulated by monkeypatching ``_device_free_bytes`` (and, for the
shrink, ``_auto_group_size``, so that the starting group does not depend on the
queue arithmetic); the budgets are computed from an unconstrained run's own entry
counts, so the tests do not depend on the physics. Group size is bit-inert, so the
shrunk run must equal every other grouping and chunking bit for bit.
"""

from __future__ import annotations

import numpy as np
import pytest

wp = pytest.importorskip("warp", reason="warp-lang optional dependency not installed")

pytestmark = pytest.mark.warp

from pyradmc.backends.warp import engine as warp_engine  # noqa: E402
from pyradmc.backends.warp.engine import (  # noqa: E402
    _DEVICE_OUTPUT_FRACTION,
    _DIJ_ENTRY_BYTES,
    WarpEngine,
)
from pyradmc.data.analytic import AnalyticCrossSections  # noqa: E402
from pyradmc.geometry.grid import VoxelGrid  # noqa: E402
from pyradmc.geometry.source import BeamletGridSource  # noqa: E402
from pyradmc.progress import ProgressEvent  # noqa: E402
from tests.conftest import SEED  # noqa: E402

SHAPE = (8, 8, 12)
N_VOXELS = SHAPE[0] * SHAPE[1] * SHAPE[2]
DENSE_PER_BEAMLET = 24 * N_VOXELS  # one lane: int64 quanta map + two float64 sums
N_BEAMLETS = 6
FIRST_GROUP = 3

DEVICES = [
    "cpu",
    pytest.param("cuda:0", marks=pytest.mark.gpu),
]


@pytest.fixture(params=DEVICES)
def device(request) -> str:
    if request.param.startswith("cuda") and not wp.is_cuda_available():
        pytest.skip("no CUDA device")
    return request.param


def _engine(device: str, chunk_size: int = 2048) -> WarpEngine:
    # An explicit chunk keeps the emulated free memory out of the chunk sizing.
    grid = VoxelGrid.uniform_water(shape=SHAPE, spacing=(1.0, 1.0, 1.0))
    xs = AnalyticCrossSections(geometry_densities=grid.max_density_by_material())
    return WarpEngine(grid=grid, cross_sections=xs, device=device, chunk_size=chunk_size)


def _lattice() -> BeamletGridSource:
    return BeamletGridSource(
        energy=6.0, z=-1.0, x_range=(2.0, 6.0), y_range=(2.0, 6.0), n_x=3, n_y=2
    )


def _kwargs(group: int | None, events: list[ProgressEvent] | None = None, **extra) -> dict:
    return dict(
        n_histories_per_beamlet=2400,
        n_batches=2,
        seed=SEED,
        beamlet_group_size=group,
        progress=None if events is None else events.append,
        **extra,
    )


def _emulate_free(monkeypatch: pytest.MonkeyPatch, free: int) -> None:
    monkeypatch.setattr(warp_engine, "_device_free_bytes", lambda d: free)


def _free_for_room(room: int, group: int, per_beamlet: int = DENSE_PER_BEAMLET) -> int:
    """Reported free memory that gives the plan ``room`` with ``group``'s dense maps."""
    return -(-(room - group * per_beamlet) * 10 // int(_DEVICE_OUTPUT_FRACTION * 10))


def _assert_identical(got, want) -> None:
    for name in ("indptr", "indices", "dose", "sigma"):
        a, b = getattr(got, name), getattr(want, name)
        assert a.dtype == b.dtype, name
        assert np.array_equal(a, b), name


def test_free_for_room_inverts_the_budget() -> None:
    free = _free_for_room(500_000, FIRST_GROUP)
    room = int(free * _DEVICE_OUTPUT_FRACTION) + FIRST_GROUP * DENSE_PER_BEAMLET
    assert 500_000 <= room <= 500_002


class TestTooLargeRaisesEarly:
    def test_raises_before_the_next_group_is_transported(
        self, device: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        free = _engine(device).run_dij(_lattice(), **_kwargs(1, truncation=0.0))
        first = int(free.indptr[1])
        assert first > 0
        # Room for the dense maps and the first column's block, not for six columns.
        room = DENSE_PER_BEAMLET + _DIJ_ENTRY_BYTES * first + 64
        assert room < (_DIJ_ENTRY_BYTES + 8) * int(free.indptr[-1])
        _emulate_free(monkeypatch, _free_for_room(room, 1))
        events: list[ProgressEvent] = []
        with pytest.raises(MemoryError) as info:
            _engine(device).run_dij_device(_lattice(), **_kwargs(1, events, truncation=0.0))
        # One group completed, none of the other five transported.
        assert len(events) == 1
        message = str(info.value)
        assert "after 1 of 6 beamlets" in message
        assert "GB" in message and "free" in message
        assert "run_dij" in message and "scoring_grid" in message and "per call" in message

    def test_host_output_is_unaffected(self, device: str, monkeypatch: pytest.MonkeyPatch) -> None:
        """``run_dij`` reads every block back: the device budget does not bind it."""
        _emulate_free(monkeypatch, 1)
        got = _engine(device).run_dij(_lattice(), **_kwargs(1, truncation=0.0))
        assert got.indices.size > 0


def _shrinking_budget(device: str, truncation: float, mode: str, lanes: int = 1) -> tuple[int, int]:
    """Free memory under which the first group's projection forces a shrink.

    Returns it with the group the plan should shrink to. ``lanes`` batch lanes add
    an int64 quanta map each to the dense maps.
    """
    per_beamlet = (8 * lanes + 16) * N_VOXELS
    want = _engine(device).run_dij(
        _lattice(), **_kwargs(N_BEAMLETS, truncation=truncation, truncation_mode=mode)
    )
    counts = np.diff(want.indptr)
    first = int(counts[:FIRST_GROUP].sum())
    projected = first + -(-first * (N_BEAMLETS - FIRST_GROUP) // FIRST_GROUP)
    total = int(counts.sum())
    dense = FIRST_GROUP * per_beamlet
    # Room for the first group's block beside its dense maps and for the whole
    # matrix's concatenation; not for those dense maps beside the projection.
    low = max(dense + _DIJ_ENTRY_BYTES * first, (_DIJ_ENTRY_BYTES + 8) * max(projected, total))
    high = dense + _DIJ_ENTRY_BYTES * projected
    room = (low + high) // 2
    assert low < room < high
    shrunk = (room - _DIJ_ENTRY_BYTES * projected) // per_beamlet
    assert 1 <= shrunk < FIRST_GROUP
    # The smaller groups' blocks then fit beside their maps to the last column.
    assert shrunk * per_beamlet + _DIJ_ENTRY_BYTES * total <= room
    return _free_for_room(room, FIRST_GROUP, per_beamlet), shrunk


@pytest.mark.parametrize(
    ("truncation", "mode"), [(0.0, "hard"), (1e-3, "hard"), (1e-3, "stochastic")]
)
class TestAutoGroupShrinks:
    def test_the_shrunk_run_completes_bit_identically(
        self, device: str, monkeypatch: pytest.MonkeyPatch, truncation: float, mode: str
    ) -> None:
        extra = dict(truncation=truncation, truncation_mode=mode)
        free, shrunk = _shrinking_budget(device, truncation, mode)
        # Group size and chunk size are bit-inert: any of these is the reference.
        references = [
            _engine(device).run_dij(_lattice(), **_kwargs(N_BEAMLETS, **extra)),
            _engine(device, chunk_size=64).run_dij(_lattice(), **_kwargs(1, **extra)),
            _engine(device).run_dij_device(_lattice(), **_kwargs(2, **extra)).to_host(),
        ]

        _emulate_free(monkeypatch, free)
        monkeypatch.setattr(warp_engine, "_auto_group_size", lambda *a, **k: FIRST_GROUP)
        events: list[ProgressEvent] = []
        got = _engine(device).run_dij_device(_lattice(), **_kwargs(None, events, **extra))

        remaining = N_BEAMLETS - FIRST_GROUP
        assert len(events) == 1 + -(-remaining // shrunk)  # the later groups are smaller
        host = got.to_host()
        assert host.indices.size > 0
        for want in references:
            _assert_identical(host, want)

    def test_an_explicit_group_is_kept_and_refused(
        self, device: str, monkeypatch: pytest.MonkeyPatch, truncation: float, mode: str
    ) -> None:
        extra = dict(truncation=truncation, truncation_mode=mode)
        free, shrunk = _shrinking_budget(device, truncation, mode)
        _emulate_free(monkeypatch, free)
        events: list[ProgressEvent] = []
        with pytest.raises(MemoryError, match=f"beamlet_group_size={shrunk}"):
            _engine(device).run_dij_device(_lattice(), **_kwargs(FIRST_GROUP, events, **extra))
        assert len(events) == 1


@pytest.mark.gpu
def test_the_shrink_reallocates_every_lane(monkeypatch: pytest.MonkeyPatch) -> None:
    """Two batch lanes on CUDA: each lane's quanta map is rebuilt at the smaller size."""
    if not wp.is_cuda_available():
        pytest.skip("no CUDA device")
    device = "cuda:0"
    extra = dict(truncation=0.0, concurrent_batches=2)
    free, shrunk = _shrinking_budget(device, 0.0, "hard", lanes=2)
    want = _engine(device).run_dij(_lattice(), **_kwargs(N_BEAMLETS, truncation=0.0))
    _emulate_free(monkeypatch, free)
    monkeypatch.setattr(warp_engine, "_auto_group_size", lambda *a, **k: FIRST_GROUP)
    events: list[ProgressEvent] = []
    got = _engine(device).run_dij_device(_lattice(), **_kwargs(None, events, **extra))
    assert len(events) == 1 + -(-(N_BEAMLETS - FIRST_GROUP) // shrunk)
    _assert_identical(got.to_host(), want)
