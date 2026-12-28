"""A beamlet group's dense maps must stay inside the kernels' int32 index.

The dense group maps (the int64 quanta map per lane, the float64 sums ``s1``/``s2``)
hold ``group * n_voxels`` entries, and every kernel that touches them indexes them
in Warp ``int``, i.e. int32: the deposit offset ``beamlet * si.n_voxels + voxel``,
``wp.tid()`` over ``group * n_voxels`` in the fold, the finalize and the column
maximum, ``local * n_voxels + v`` in the truncation sweeps, and the compaction's
int32 write cursors, which are bounded by the same product. Past ``2**31 - 1`` the
index wraps. A VHEE plan grid makes this reachable: a 2 mm grid of 30 x 30 x 40 cm
is 4.5e6 voxels, so 478 beamlets of it already pass the limit — about 51 GB of
dense maps, which the auto-size reaches on a card with more than about 105 GB free,
and an explicit ``beamlet_group_size`` reaches on any device with the host memory.

Group size is bit-inert, so the engine caps the group to fit, as it does for the
history index (``test_warp_block_index_range.py``); the cap is exercised here by
lowering the limit, since ``2**31`` dense entries is not a unit-test budget.
"""

from __future__ import annotations

import numpy as np
import pytest

wp = pytest.importorskip("warp", reason="warp-lang optional dependency not installed")

pytestmark = pytest.mark.warp

from pyradmc.backends.warp import engine as warp_engine  # noqa: E402
from pyradmc.backends.warp.engine import WarpEngine, _dense_index_safe_group_size  # noqa: E402
from pyradmc.data.analytic import AnalyticCrossSections  # noqa: E402
from pyradmc.geometry.grid import VoxelGrid  # noqa: E402
from pyradmc.geometry.source import BeamletGridSource  # noqa: E402
from pyradmc.progress import ProgressEvent  # noqa: E402
from tests.conftest import SEED  # noqa: E402

SHAPE = (8, 8, 12)
N_VOXELS = SHAPE[0] * SHAPE[1] * SHAPE[2]
N_PER = 240
N_BATCHES = 2
N_BEAMLETS = 6


def _engine() -> WarpEngine:
    grid = VoxelGrid.uniform_water(shape=SHAPE, spacing=(1.0, 1.0, 1.0))
    xs = AnalyticCrossSections(geometry_densities=grid.max_density_by_material())
    return WarpEngine(grid=grid, cross_sections=xs, device="cpu", chunk_size=2048)


def _lattice() -> BeamletGridSource:
    return BeamletGridSource(
        energy=6.0, z=-1.0, x_range=(2.0, 6.0), y_range=(2.0, 6.0), n_x=3, n_y=2
    )


def _kwargs(group: int | None, events: list[ProgressEvent] | None = None) -> dict:
    return dict(
        n_histories_per_beamlet=N_PER,
        n_batches=N_BATCHES,
        seed=SEED,
        beamlet_group_size=group,
        progress=None if events is None else events.append,
    )


class TestDenseIndexSafeGroupSize:
    def test_the_real_limit_is_int32(self) -> None:
        assert warp_engine._MAX_DENSE_ENTRIES == 2**31 - 1

    def test_a_vhee_plan_grid_is_capped(self) -> None:
        """30 x 30 x 40 cm at 2 mm: 4.5e6 voxels; at most 477 columns fit."""
        n_voxels = 150 * 150 * 200
        assert _dense_index_safe_group_size(1024, n_voxels) == 477
        assert 477 * n_voxels <= 2**31 - 1 < 478 * n_voxels

    def test_a_group_that_fits_is_unchanged(self) -> None:
        assert _dense_index_safe_group_size(128, 150 * 150 * 200) == 128

    def test_one_column_always_fits_a_legal_grid(self) -> None:
        assert _dense_index_safe_group_size(1024, 2**31 - 1) == 1


class TestRunDijCapsTheGroup:
    @pytest.fixture
    def limit_two_columns(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(warp_engine, "_MAX_DENSE_ENTRIES", 2 * N_VOXELS)

    @pytest.mark.parametrize("group", [N_BEAMLETS, None])
    def test_an_oversized_group_is_split(self, limit_two_columns, group) -> None:
        events: list[ProgressEvent] = []
        _engine().run_dij(_lattice(), **_kwargs(group, events))
        assert len(events) == N_BEAMLETS // 2  # one tick per completed group

    @pytest.mark.parametrize("truncation_mode", ["hard", "stochastic"])
    def test_the_split_is_bit_inert(self, monkeypatch: pytest.MonkeyPatch, truncation_mode) -> None:
        kwargs = dict(truncation_mode=truncation_mode, **_kwargs(N_BEAMLETS))
        whole = _engine().run_dij(_lattice(), **kwargs)
        monkeypatch.setattr(warp_engine, "_MAX_DENSE_ENTRIES", 2 * N_VOXELS)
        split = _engine().run_dij(_lattice(), **kwargs)
        device = _engine().run_dij_device(_lattice(), **kwargs).to_host()
        for got in (split, device):
            np.testing.assert_array_equal(got.indptr, whole.indptr)
            np.testing.assert_array_equal(got.indices, whole.indices)
            np.testing.assert_array_equal(got.dose, whole.dose)
            np.testing.assert_array_equal(got.sigma, whole.sigma)

    def test_a_grid_past_the_index_range_is_refused(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """One column of more than ``2**31 - 1`` voxels: no group size helps."""
        monkeypatch.setattr(warp_engine, "_MAX_DENSE_ENTRIES", N_VOXELS - 1)
        with pytest.raises(ValueError, match="scoring voxels"):
            _engine().run_dij(_lattice(), **_kwargs(1))
