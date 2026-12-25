"""Per-batch region tallies (``run_dij(region_masks=...)``) on the reference engine.

A correlated Dij's columns share histories, so no combination of per-column or
per-voxel variances gives a plan's region uncertainty (AGENTS.md section 8). The
tallies keep, for each requested region, every column's per-batch dose summed over the
region. Batches draw disjoint streams in either sampling mode, so they are independent
realizations of the whole matrix, and ``DijResult.region_dose`` takes a plan's region
mean or sum with its sigma from their spread, every covariance included.

Pinned here: validation, shapes and units, the no-mask path, the untruncated
semantics, the disjoint batch streams, and the helper's sigma against the seed-to-seed
spread of the same quantity in both sampling modes. The Warp counterparts (the same
statements on the device, bit-inertness to scheduling, and agreement with this
engine) are in ``test_dij_region_tally_warp.py``.
"""

from __future__ import annotations

import numpy as np
import pytest

from pyradmc import GY_PER_MEV_PER_G
from pyradmc.backends.ref.engine import ReferenceEngine
from pyradmc.data.analytic import AnalyticCrossSections
from pyradmc.geometry.grid import VoxelGrid
from pyradmc.geometry.source import BeamletGridSource
from pyradmc.rng.host import HostRNG
from pyradmc.scoring.dij import DijResult, region_voxel_indices
from tests.conftest import SEED
from tests.dij.test_dij_correlated import RecordingRNG

SHAPE = (16, 16, 12)
WEIGHTS = np.linspace(0.5, 1.5, 16)


def _engine(rng=None) -> ReferenceEngine:
    grid = VoxelGrid.uniform_water(shape=SHAPE, spacing=(0.5, 0.5, 0.5))
    xs = AnalyticCrossSections(geometry_densities=grid.max_density_by_material())
    return ReferenceEngine(grid=grid, cross_sections=xs, rng=rng or HostRNG())


def _lattice() -> BeamletGridSource:
    """4 x 4 beamlets of 0.5 cm over x, y 3..5 cm: one voxel column each."""
    return BeamletGridSource(
        energy=6.0, z=-1.0, x_range=(3.0, 5.0), y_range=(3.0, 5.0), n_x=4, n_y=4
    )


def _target() -> np.ndarray:
    """The field's footprint below the surface."""
    m = np.zeros(SHAPE, dtype=bool)
    m[6:10, 6:10, 1:] = True
    return m


def _regions() -> dict[str, np.ndarray]:
    return {"target": _target(), "body": np.ones(SHAPE, dtype=bool)}


def _dij(**kwargs) -> DijResult:
    args = dict(n_histories_per_beamlet=64, n_batches=4, seed=SEED, region_masks=_regions())
    args.update(kwargs)
    return _engine().run_dij(_lattice(), **args)


class TestValidation:
    def test_none_and_empty_mean_no_regions(self) -> None:
        assert region_voxel_indices(None, SHAPE) is None
        assert region_voxel_indices({}, SHAPE) is None

    def test_indices_are_flat_c_order(self) -> None:
        m = np.zeros(SHAPE, dtype=bool)
        m[1, 2, 3] = m[0, 0, 5] = True
        idx = region_voxel_indices({"r": m}, SHAPE)
        assert idx is not None
        np.testing.assert_array_equal(idx["r"], np.flatnonzero(m.ravel()))

    @pytest.mark.parametrize(
        ("masks", "error"),
        [
            ({"r": np.zeros(SHAPE, dtype=np.uint8)}, TypeError),
            ({"r": np.ones((16, 16, 11), dtype=bool)}, ValueError),
            ({"r": np.zeros(SHAPE, dtype=bool)}, ValueError),
            ({1: np.ones(SHAPE, dtype=bool)}, TypeError),
        ],
    )
    def test_bad_masks_fail_before_transport(self, masks, error) -> None:
        with pytest.raises(error):
            _engine().run_dij(
                _lattice(), n_histories_per_beamlet=4, n_batches=2, seed=SEED, region_masks=masks
            )


class TestShapesUnitsAndTheNoMaskPath:
    def test_no_masks_tallies_nothing(self) -> None:
        dij = _dij(region_masks=None)
        assert dij.region_tallies is None
        with pytest.raises(ValueError, match="no region tallies"):
            dij.region_dose("target", WEIGHTS)

    def test_masks_do_not_change_the_matrix(self) -> None:
        plain, tallied = _dij(region_masks=None), _dij()
        for name in ("indptr", "indices", "dose", "sigma"):
            np.testing.assert_array_equal(getattr(tallied, name), getattr(plain, name))

    def test_shapes_and_voxel_counts(self) -> None:
        dij = _dij()
        assert dij.region_tallies is not None
        assert set(dij.region_tallies) == {"target", "body"}
        for name, mask in _regions().items():
            tally = dij.region_tallies[name]
            assert tally.batch_sums.shape == (dij.n_beamlets, dij.n_batches)
            assert tally.batch_sums.dtype == np.float64
            assert tally.n_voxels == int(mask.sum())

    def test_statistic_and_unit(self) -> None:
        dij = _dij()
        n = dij.region_tallies["target"].n_voxels  # type: ignore[index]
        mean, sigma_mean = dij.region_dose("target", WEIGHTS)
        total, sigma_total = dij.region_dose("target", WEIGHTS, statistic="sum")
        assert total == pytest.approx(mean * n, rel=1e-12)
        assert sigma_total == pytest.approx(sigma_mean * n, rel=1e-12)
        gy, sigma_gy = dij.region_dose("target", WEIGHTS, unit="gy")
        assert gy == pytest.approx(mean * GY_PER_MEV_PER_G, rel=1e-12)
        assert sigma_gy == pytest.approx(sigma_mean * GY_PER_MEV_PER_G, rel=1e-12)

    def test_helper_refuses_bad_arguments(self) -> None:
        dij = _dij()
        with pytest.raises(KeyError):
            dij.region_dose("oar", WEIGHTS)
        with pytest.raises(ValueError, match="weights shape"):
            dij.region_dose("target", WEIGHTS[:3])
        with pytest.raises(ValueError, match="statistic"):
            dij.region_dose("target", WEIGHTS, statistic="median")  # type: ignore[arg-type]

    def test_single_batch_gives_zero_sigma(self) -> None:
        _, sigma = _dij(n_batches=1, n_histories_per_beamlet=16).region_dose("target", WEIGHTS)
        assert sigma == 0.0


class TestUntruncatedSemantics:
    """The tally scores the physics, not the stored matrix.

    Truncation is decided on the finished column (its maximum and its mean), so a
    per-batch truncated tally is not defined; the tally is taken from the batch doses
    before it. Its batch mean is therefore the region sum of the *untruncated*
    matrix, which a ``truncation=0`` run of the same seed reproduces (truncation does
    not touch transport), and the truncated matrix's region sum differs from it by the
    truncation alone.
    """

    @pytest.mark.parametrize("truncation_mode", ["hard", "stochastic"])
    def test_tally_mean_is_the_untruncated_region_sum(self, truncation_mode) -> None:
        truncated = _dij(truncation=3e-2, truncation_mode=truncation_mode)
        untruncated = _dij(truncation=0.0, region_masks=None)
        for name, mask in _regions().items():
            total, _ = truncated.region_dose(name, WEIGHTS, statistic="sum")
            want = float(untruncated.dose_for_weights(WEIGHTS)[mask].sum())
            assert total == pytest.approx(want, rel=1e-12)

    def test_hard_truncation_shows_as_the_gap_to_the_stored_matrix(self) -> None:
        truncated = _dij(truncation=3e-2)
        total, _ = truncated.region_dose("body", WEIGHTS, statistic="sum")
        stored = float(truncated.dose_for_weights(WEIGHTS).sum())
        assert stored < total  # hard truncation only removes non-negative entries

    def test_tallies_equal_per_column_region_sums_at_zero_truncation(self) -> None:
        dij = _dij(truncation=0.0)
        tally = dij.region_tallies["target"]  # type: ignore[index]
        mask = _target().ravel()
        for j in range(dij.n_beamlets):
            column = dij.column_dense(j).ravel()
            assert tally.batch_sums[j].mean() == pytest.approx(column[mask].sum(), rel=1e-12)


class TestBatchStreamsAreDisjoint:
    """What makes the batch spread honest: no stream is shared between batches.

    The reference loop is batch-major, so the recorded keys split into ``n_batches``
    consecutive runs of ``n_beamlets * per_batch``. Correlated sampling keys on the
    within-beamlet index ``r = batch * per_batch + i`` (shared *across beamlets*,
    never across batches); the independent mapping on ``j * n_per + r``.
    """

    @pytest.mark.parametrize("correlated", [True, False])
    def test_no_key_appears_in_two_batches(self, correlated: bool) -> None:
        rng = RecordingRNG()
        n_batches, n_per = 4, 8
        _engine(rng).run_dij(
            _lattice(),
            n_histories_per_beamlet=n_per,
            n_batches=n_batches,
            seed=SEED,
            transport_electrons=False,
            correlated=correlated,
        )
        per_batch = len(rng.keys) // n_batches
        assert per_batch == 16 * n_per // n_batches
        batches = [set(rng.keys[b * per_batch : (b + 1) * per_batch]) for b in range(n_batches)]
        for a in range(n_batches):
            for b in range(a + 1, n_batches):
                assert not batches[a] & batches[b], f"batches {a} and {b} share streams"


REGION_N_SEEDS = 12


@pytest.fixture(scope="module")
def seed_scan() -> dict[bool, tuple[float, float]]:
    """``(R, Q)`` per mode over 12 seeds; see :class:`TestHelperSigmaIsHonest`."""
    engine = _engine()
    target = {"target": _target()}
    out = {}
    for correlated, offset in ((True, 0), (False, 500)):
        x, helper_var, covariance_free_var = [], [], []
        for s in range(REGION_N_SEEDS):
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
        spread = float(np.var(x, ddof=1))
        out[correlated] = (
            spread / float(np.mean(helper_var)),
            float(np.mean(helper_var)) / float(np.mean(covariance_free_var)),
        )
    return out


class TestHelperSigmaIsHonest:
    """``region_dose``'s sigma against the seed-to-seed spread of the same estimate.

    ``R`` is the seed variance of the plan's target mean (4 x 4 beamlets of 0.5 cm,
    weights 0.5 to 1.5, 12 seeds, 4 batches of 4 histories) over the mean of the
    helper's ``sigma**2``: 1 for an honest sigma, in either mode. ``Q`` is the
    helper's variance over a sigma that drops the cross-column covariance (each
    column's batch variance, added in quadrature): the share of the plan's variance
    that only the joint batches see, about the number of beamlets for correlated
    columns and 1 for independent ones.

    Measured over 1000 disjoint seed sets (seeds ``SEED + 104729 i + s``, the
    independent mode at ``+ 500``): ``R`` correlated 0.13 to 4.9 (mean 1.02), ``R``
    independent 0.17 to 4.3 (mean 1.03); ``Q`` correlated 11.1 to 14.5, independent
    0.41 to 1.76. Warp on CUDA over 200 sets: ``R`` means 1.06 / 1.07, ``Q``
    correlated 11.8 to 15.3, independent 0.50 to 1.62. Every window below held in
    all 1000 sets; seeds are fixed, so each assertion is deterministic. The window
    on ``R`` is wide because 12 seeds and 3 batch degrees of freedom resolve a
    single set's ratio poorly; the means over the scan are what calibrate the sigma.
    """

    @pytest.mark.parametrize("correlated", [True, False])
    def test_helper_sigma_matches_the_seed_spread(self, seed_scan, correlated: bool) -> None:
        r, _ = seed_scan[correlated]
        assert 0.1 < r < 6.0, f"seed variance / helper variance {r:.2f}, correlated={correlated}"

    def test_correlated_helper_carries_the_cross_column_covariance(self, seed_scan) -> None:
        _, q = seed_scan[True]
        assert q > 8.0, f"helper / covariance-free variance {q:.2f}: covariance missing"

    def test_independent_columns_have_none_to_carry(self, seed_scan) -> None:
        _, q = seed_scan[False]
        assert 0.3 < q < 2.5, f"helper / covariance-free variance {q:.2f} != 1"
