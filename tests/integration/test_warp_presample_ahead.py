"""The host pre-sampling route overlaps the device and changes no bit.

A source the Warp kernels cannot generate (a phase space, a user source, the
electron spot sources) is sampled on the host and uploaded chunk by chunk. The
engine samples chunk ``k + 1`` while chunk ``k`` drains, and a ``run_dij`` packs a
beamlet group's batch into chunk-wide uploads that run across beamlets, instead of
one drain per beamlet (docs/decisions.md, 2026-12-04: the device idled while the
host sampled, 23 to 64 % of a VHEE spot run's wall time).

Both are scheduling. A chunk's columns are a pure function of ``(seed, offset,
n)``; each history keeps its key, tag and columns; tallies are integer atomics.
Pinned here per device against the shapes that exercise them (several chunks per
batch, a chunk spanning batches' boundary call, a chunk spanning beamlets, the
host-sized drain, batch lanes), and on the source: the same calls, in the same
order. Cross-device equality is not asserted (AGENTS.md 2.3).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from pyradmc.data.analytic import AnalyticCrossSections
from pyradmc.geometry.electron_spot import (
    EmittanceElectronSpotBeamletSource,
    GaussianElectronSpotSource,
)
from pyradmc.geometry.grid import VoxelGrid
from pyradmc.geometry.source import BeamletSource, Primary, Source
from tests.conftest import SEED

wp = pytest.importorskip("warp", reason="warp-lang optional dependency not installed")

from pyradmc.backends.warp.engine import WarpEngine, _balanced_chunk, _HostAhead  # noqa: E402

pytestmark = pytest.mark.warp

DEVICES = ["cpu", pytest.param("cuda:0", marks=pytest.mark.gpu)]

GRID = VoxelGrid.uniform_water(shape=(8, 8, 16), spacing=(1.0, 1.0, 1.0))
XS = AnalyticCrossSections(geometry_densities=GRID.max_density_by_material())
SPOT = GaussianElectronSpotSource(20.0, (4.0, 4.0, -1.0), 0.3, 0.3)
SPOTS = EmittanceElectronSpotBeamletSource(
    [12.0, 16.0, 20.0],
    [(3.0, 4.0, -1.0), (4.0, 4.0, -1.0), (5.0, 4.0, -1.0)],
    0.3,
    0.2,
    2.0e-3,
    3.0e-3,
    0.4,
    -0.3,
)
N_RUN, BATCHES = 1_200, 3  # 400 per batch
N_BEAMLET = 300  # 100 per beamlet batch


@pytest.fixture(scope="module", params=DEVICES)
def device(request) -> str:
    if request.param.startswith("cuda") and not wp.is_cuda_available():
        pytest.skip("no CUDA device")
    return request.param


class _Spy(Source):
    """Delegates to a source and records every ``sample_batch`` call."""

    def __init__(self, inner: Source, fail_at: int | None = None) -> None:
        self.inner = inner
        self.calls: list[tuple[int, int, int]] = []
        self.fail_at = fail_at

    @property
    def max_energy(self) -> float:
        return self.inner.max_energy

    @property
    def particle_kinds(self) -> frozenset[str]:
        return self.inner.particle_kinds

    def emit(self, rng_state: Any) -> Primary:
        return self.inner.emit(rng_state)

    def sample_batch(self, seed: int, history_offset: int, n: int) -> dict[str, np.ndarray]:
        self.calls.append((seed, history_offset, n))
        if self.fail_at is not None and history_offset >= self.fail_at:
            raise LookupError(f"no records at {history_offset}")
        return self.inner.sample_batch(seed, history_offset, n)


class _BeamletSpy(BeamletSource):
    def __init__(self, inner: BeamletSource) -> None:
        self.inner = inner
        self.calls: list[tuple[int, int, int, int]] = []

    @property
    def max_energy(self) -> float:
        return self.inner.max_energy

    @property
    def n_beamlets(self) -> int:
        return self.inner.n_beamlets

    @property
    def particle_kinds(self) -> frozenset[str]:
        return self.inner.particle_kinds

    def emit(self, beamlet: int, rng_state: Any) -> Primary:
        return self.inner.emit(beamlet, rng_state)

    def sample_beamlet_batch(
        self, seed: int, history_offset: int, n: int, beamlet: int
    ) -> dict[str, np.ndarray]:
        self.calls.append((seed, history_offset, n, beamlet))
        return self.inner.sample_beamlet_batch(seed, history_offset, n, beamlet)


def _engine(device: str, **kw) -> WarpEngine:
    return WarpEngine(grid=GRID, cross_sections=XS, device=device, **kw)


def _assert_same(got, want, fields) -> None:
    for name in fields:
        np.testing.assert_array_equal(
            np.asarray(getattr(got, name)), np.asarray(getattr(want, name))
        )
    for name in ("energy_emitted", "energy_deposited", "energy_escaped", "energy_unscored"):
        assert getattr(got, name) == getattr(want, name), name


RUN_FIELDS = ("dose", "dose_sigma")
DIJ_FIELDS = ("indptr", "indices", "dose", "sigma")


class TestRun:
    def _run(self, device: str, source: Source | None = None, **kw):
        return _engine(device, **kw).run(
            source or SPOT, n_histories=N_RUN, n_batches=BATCHES, seed=SEED
        )

    def test_chunking_and_schedule_are_bit_inert(self, device: str) -> None:
        """One chunk per batch (the overlap crosses batches), three, a ragged split,
        the host-sized drain, and two batch lanes all give the same bits."""
        reference = self._run(device, chunk_size=400)
        for kw in (
            {"chunk_size": 150},
            {"chunk_size": 1_000},
            {"chunk_size": 133, "drain_rounds": 0},
            {"chunk_size": 150, "drain_rounds": 1},
        ):
            _assert_same(self._run(device, **kw), reference, RUN_FIELDS)
        lanes = _engine(device, chunk_size=150).run(
            SPOT, n_histories=N_RUN, n_batches=BATCHES, seed=SEED, concurrent_batches=2
        )
        _assert_same(lanes, reference, RUN_FIELDS)

    def test_the_source_sees_each_chunk_once_in_order(self, device: str) -> None:
        """Each batch of 400 in the fewest even chunks of at most 150: 134, 133, 133."""
        spy = _Spy(SPOT)
        self._run(device, spy, chunk_size=150)
        offsets = [(o, n) for _, o, n in spy.calls]
        expected = []
        for b in range(BATCHES):
            start = b * (N_RUN // BATCHES)
            expected += [(start, 134), (start + 134, 133), (start + 267, 133)]
        assert offsets == expected
        assert {s for s, _, _ in spy.calls} == {SEED}

    def test_a_source_error_is_raised_from_the_run(self, device: str) -> None:
        """An error in the early call for the next chunk still reaches the caller."""
        spy = _Spy(SPOT, fail_at=450)
        with pytest.raises(LookupError, match="no records at 534"):
            self._run(device, spy, chunk_size=150)


class TestDij:
    def _dij(self, device: str, source: BeamletSource | None = None, *, engine_kw=None, **kw):
        return _engine(device, **(engine_kw or {})).run_dij(
            source or SPOTS, n_histories_per_beamlet=N_BEAMLET, n_batches=BATCHES, seed=SEED, **kw
        )

    @pytest.mark.parametrize("correlated", [True, False])
    def test_packing_across_beamlets_is_bit_inert(self, device: str, correlated: bool) -> None:
        """A chunk per beamlet batch, chunks spanning beamlets (ragged and exact), one
        beamlet per group, and two batch lanes all give the same matrix."""
        reference = self._dij(device, engine_kw={"chunk_size": 100}, correlated=correlated)
        for engine_kw, kw in (
            ({"chunk_size": 64}, {}),
            ({"chunk_size": 300}, {}),
            ({"chunk_size": 1_000}, {}),
            ({"chunk_size": 64}, {"beamlet_group_size": 1}),
            ({"chunk_size": 70, "drain_rounds": 0}, {"beamlet_group_size": 2}),
            ({"chunk_size": 64}, {"concurrent_batches": 2}),
        ):
            got = self._dij(device, engine_kw=engine_kw, correlated=correlated, **kw)
            _assert_same(got, reference, DIJ_FIELDS)

    def test_the_source_sees_each_beamlet_batch_once_in_order(self, device: str) -> None:
        spy = _BeamletSpy(SPOTS)
        self._dij(device, spy, engine_kw={"chunk_size": 64}, correlated=False)
        per = N_BEAMLET // BATCHES
        expected = [
            (SEED, j * N_BEAMLET + b * per, per, j) for b in range(BATCHES) for j in range(3)
        ]
        assert spy.calls == expected


class TestHostAhead:
    def test_take_without_fetch_samples_now(self) -> None:
        calls = []
        ahead = _HostAhead(lambda o, n: calls.append((o, n)) or (o, n))
        assert ahead.take(5, 2) == (5, 2)
        assert calls == [(5, 2)]

    def test_a_fetched_chunk_is_handed_over_once(self) -> None:
        calls = []
        ahead = _HostAhead(lambda o, n: calls.append((o, n)) or (o, n))
        ahead.fetch(7, 3)
        assert ahead.take(7, 3) == (7, 3)
        assert ahead.take(7, 3) == (7, 3)  # the second take samples again
        assert calls == [(7, 3), (7, 3)]

    def test_a_mismatched_take_discards_the_fetch(self) -> None:
        ahead = _HostAhead(lambda o, n: (o, n))
        ahead.fetch(7, 3)
        assert ahead.take(10, 3) == (10, 3)

    def test_a_fetch_error_is_raised_by_its_take(self) -> None:
        def sample(o: int, n: int) -> tuple[int, int]:
            raise ValueError(f"bad {o}")

        ahead = _HostAhead(sample)
        ahead.fetch(3, 1)  # does not raise
        with pytest.raises(ValueError, match="bad 3"):
            ahead.take(3, 1)


@pytest.mark.parametrize(
    ("total", "chunk", "size"),
    [(700_000, 688_128, 350_000), (400, 150, 134), (100, 688, 100), (300, 100, 100), (0, 64, 0)],
)
def test_balanced_chunk(total: int, chunk: int, size: int) -> None:
    """The fewest chunks of at most ``chunk``, as even as integers allow."""
    assert _balanced_chunk(total, chunk) == size
