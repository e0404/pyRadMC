"""Per-batch region tallies on the Warp engine: semantics, scheduling, agreement with ref.

The device tallies each batch from its untruncated quanta map before the fold
consumes it (:mod:`pyradmc.backends.warp.region_tally`). Pinned here: bit-inertness
to beamlet grouping, batch lanes and ``run_dij_device``; the untruncated semantics;
the no-mask path; the helper's sigma against the seed spread (as on the reference
engine, ``test_dij_region_tally.py``); and statistical agreement with the reference
engine.
"""

from __future__ import annotations

import numpy as np
import pytest

from pyradmc.backends.ref.engine import ReferenceEngine
from pyradmc.data.analytic import AnalyticCrossSections
from pyradmc.geometry.grid import VoxelGrid
from pyradmc.geometry.source import BeamletGridSource
from pyradmc.rng.host import HostRNG
from tests.conftest import SEED, assert_hotelling_consistent_batched

wp = pytest.importorskip("warp", reason="warp-lang optional dependency not installed")

from pyradmc.backends.warp.engine import WarpEngine  # noqa: E402

pytestmark = pytest.mark.warp

DEVICES = [
    "cpu",
    pytest.param("cuda:0", marks=pytest.mark.gpu),
]

SHAPE = (16, 16, 12)
WEIGHTS = np.linspace(0.5, 1.5, 16)


@pytest.fixture(scope="module", params=DEVICES)
def device(request) -> str:
    if request.param.startswith("cuda") and not wp.is_cuda_available():
        pytest.skip("no CUDA device")
    return request.param


def _grid() -> VoxelGrid:
    return VoxelGrid.uniform_water(shape=SHAPE, spacing=(0.5, 0.5, 0.5))


def _xs(grid: VoxelGrid) -> AnalyticCrossSections:
    return AnalyticCrossSections(geometry_densities=grid.max_density_by_material())


def _warp(device: str) -> WarpEngine:
    grid = _grid()
    return WarpEngine(grid=grid, cross_sections=_xs(grid), device=device)


def _lattice() -> BeamletGridSource:
    return BeamletGridSource(
        energy=6.0, z=-1.0, x_range=(3.0, 5.0), y_range=(3.0, 5.0), n_x=4, n_y=4
    )


def _box(z_lo: int, z_hi: int) -> np.ndarray:
    m = np.zeros(SHAPE, dtype=bool)
    m[6:10, 6:10, z_lo:z_hi] = True
    return m


def _regions() -> dict[str, np.ndarray]:
    return {"target": _box(1, 12), "body": np.ones(SHAPE, dtype=bool)}


def _same_tallies(a, b) -> bool:
    return a.keys() == b.keys() and all(
        a[k].n_voxels == b[k].n_voxels and np.array_equal(a[k].batch_sums, b[k].batch_sums)
        for k in a
    )


KWARGS = {"n_histories_per_beamlet": 96, "n_batches": 6, "seed": SEED, "truncation": 0.0}


class TestSchedulingAndSemantics:
    def test_tallies_are_bit_inert_to_grouping_lanes_and_device_output(self, device) -> None:
        engine = _warp(device)
        base = engine.run_dij(_lattice(), region_masks=_regions(), **KWARGS)
        grouped = engine.run_dij(
            _lattice(), region_masks=_regions(), beamlet_group_size=3, **KWARGS
        )
        lanes = engine.run_dij(
            _lattice(),
            region_masks=_regions(),
            beamlet_group_size=5,
            concurrent_batches=3,
            **KWARGS,
        )
        on_device = engine.run_dij_device(
            _lattice(), region_masks=_regions(), beamlet_group_size=7, **KWARGS
        ).to_host()
        for other in (grouped, lanes, on_device):
            assert _same_tallies(other.region_tallies, base.region_tallies)

    def test_masks_change_nothing_else_and_no_masks_tally_nothing(self, device) -> None:
        engine = _warp(device)
        plain = engine.run_dij(_lattice(), **KWARGS)
        tallied = engine.run_dij(_lattice(), region_masks=_regions(), **KWARGS)
        assert plain.region_tallies is None
        assert engine.run_dij_device(_lattice(), **KWARGS).region_tallies is None
        for name in ("indptr", "indices", "dose", "sigma"):
            np.testing.assert_array_equal(getattr(tallied, name), getattr(plain, name))
        assert tallied.energy_deposited == plain.energy_deposited

    def test_tally_mean_is_the_untruncated_region_sum(self, device) -> None:
        engine = _warp(device)
        kwargs = dict(KWARGS)
        kwargs.pop("truncation")
        truncated = engine.run_dij(_lattice(), region_masks=_regions(), truncation=3e-2, **kwargs)
        untruncated = engine.run_dij(_lattice(), truncation=0.0, **kwargs)
        for name, mask in _regions().items():
            tally = truncated.region_tallies[name]  # type: ignore[index]
            assert tally.batch_sums.shape == (16, 6)
            total, _ = truncated.region_dose(name, WEIGHTS, statistic="sum")
            want = float(untruncated.dose_for_weights(WEIGHTS)[mask].sum())
            assert total == pytest.approx(want, rel=1e-12)


@pytest.fixture(scope="module")
def warp_seed_scan(device) -> dict[bool, tuple[float, float]]:
    """``(R, Q)`` per mode on Warp, as ``seed_scan`` in ``test_dij_region_tally.py``."""
    engine = _warp(device)
    target = {"target": _box(1, 12)}
    out = {}
    for correlated, offset in ((True, 0), (False, 500)):
        x, helper_var, covariance_free_var = [], [], []
        for s in range(12):
            dij = engine.run_dij(
                _lattice(),
                n_histories_per_beamlet=16,
                n_batches=4,
                seed=SEED + offset + s,
                truncation=0.0,
                correlated=correlated,
                region_masks=target,
            )
            estimate, sigma = dij.region_dose("target", WEIGHTS)
            x.append(estimate)
            helper_var.append(sigma**2)
            tally = dij.region_tallies["target"]  # type: ignore[index]
            column_var = tally.batch_sums.var(axis=1, ddof=1) / dij.n_batches
            covariance_free_var.append(float(WEIGHTS**2 @ column_var) / tally.n_voxels**2)
        out[correlated] = (
            float(np.var(x, ddof=1)) / float(np.mean(helper_var)),
            float(np.mean(helper_var)) / float(np.mean(covariance_free_var)),
        )
    return out


class TestHelperSigmaIsHonestOnWarp:
    """The reference engine's ``TestHelperSigmaIsHonest``, on the device.

    The same statistic and windows. Measured on CUDA over 200 disjoint 12-seed sets:
    ``R`` correlated 0.17 to 3.1 (mean 1.06), independent 0.18 to 3.5 (mean 1.07);
    ``Q`` correlated 11.8 to 15.3, independent 0.50 to 1.62. Warp on the cpu follows
    the same histories to float32 transcendental differences here (tallies agree to
    1e-5 relative on this problem), so it lands on the same values. Seeds are fixed.
    """

    @pytest.mark.parametrize("correlated", [True, False])
    def test_helper_sigma_matches_the_seed_spread(self, warp_seed_scan, correlated) -> None:
        r, _ = warp_seed_scan[correlated]
        assert 0.1 < r < 6.0, f"seed variance / helper variance {r:.2f}, correlated={correlated}"

    def test_correlated_helper_carries_the_cross_column_covariance(self, warp_seed_scan) -> None:
        _, q = warp_seed_scan[True]
        assert q > 8.0, f"helper / covariance-free variance {q:.2f}: covariance missing"

    def test_independent_columns_have_none_to_carry(self, warp_seed_scan) -> None:
        _, q = warp_seed_scan[False]
        assert 0.3 < q < 2.5, f"helper / covariance-free variance {q:.2f} != 1"


def test_device_tallies_agree_with_the_reference(device) -> None:
    """Per-batch plan region means, three depth slabs, correlated Dij: ref against Warp.

    Batches are independent realizations in either mode, so the two engines' batch
    samples compare by the two-sample Hotelling T^2 with unequal covariances (the
    slabs share histories, so a per-slab test would count dependent evidence; AGENTS.md
    section 4). 16 beamlets, 192 histories each in 12 batches. Measured false-alarm
    rate at alpha = 0.01: 4 of 300 seeds on CUDA, 2 of 150 on the cpu (seeds
    ``SEED + 104729 k``, Warp at ``+ 1``). Seed fixed; p = 0.68 on both devices.
    """
    regions = {"shallow": _box(1, 4), "middle": _box(4, 8), "deep": _box(8, 12)}
    kwargs = dict(n_histories_per_beamlet=192, n_batches=12, truncation=0.0, region_masks=regions)
    grid = _grid()
    ref = ReferenceEngine(grid=grid, cross_sections=_xs(grid), rng=HostRNG()).run_dij(
        _lattice(), seed=SEED, **kwargs
    )
    dev = _warp(device).run_dij(_lattice(), seed=SEED + 1, **kwargs)

    def batches(dij) -> np.ndarray:
        return np.stack(
            [np.ones(16) @ t.batch_sums / t.n_voxels for t in dij.region_tallies.values()],
            axis=1,
        )

    assert_hotelling_consistent_batched(batches(ref), batches(dev))
