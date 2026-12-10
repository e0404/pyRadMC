"""Correlated sampling across beamlets: the stream-mapping pin.

Correlated sampling is a change of the *stream mapping* only (docs/decisions.md):
with ``correlated=True``, the history at within-beamlet index ``rw`` of beamlet
``j`` draws the stream keyed on ``rw`` instead of the global index
``h = j * n_per + rw``, so corresponding histories of every beamlet replay the
same random sequence and only the entry position differs. The physics, the
scoring, and the batching are untouched.

The mapping pinned here on the reference engine is the specification every
backend follows, exactly like the ``h`` mapping fixed in
``ReferenceEngine.run_dij``.

``correlated=True`` is the shipped Dij configuration (decided at exit
from the noise/bias study); ``correlated=False`` is the sanctioned test
instrument (AGENTS.md 2.10) that the fluence-sum identity needs. A correlated
Dij's columns are *not* statistically independent: per-column sigmas stay valid,
but their quadrature across columns under-reports a plan's noise
(:class:`TestPlanVarianceQuadrature`). The result carries ``correlated`` so
downstream code can tell.
"""

from __future__ import annotations

import numpy as np
import pytest

from pyradmc.backends.ref.engine import ReferenceEngine
from pyradmc.data.analytic import AnalyticCrossSections
from pyradmc.geometry.grid import VoxelGrid
from pyradmc.geometry.source import BeamletGridSource, ParallelBeamSource
from pyradmc.rng.host import HostRNG
from pyradmc.rng.interface import RNG, RNGState
from tests.conftest import SEED, assert_chi2_consistent_batched

FIELD_X = (2.0, 14.0)
FIELD_Y = (2.0, 14.0)
ENERGY = 6.0
Z0 = -1.0


class RecordingRNG(RNG):
    """HostRNG wrapper that records the ``history_index`` key of every stream.

    A test instrument: the stream mapping is engine behavior, and the only
    observable that pins it exactly is the sequence of keys the engine asks
    the RNG interface for.
    """

    def __init__(self) -> None:
        self._inner = HostRNG()
        self.keys: list[int] = []

    def init_state(self, seed: int, history_index: int) -> RNGState:
        self.keys.append(history_index)
        return self._inner.init_state(seed, history_index)

    def uniform(self, state: RNGState) -> float:
        return self._inner.uniform(state)


def _grid() -> VoxelGrid:
    return VoxelGrid.uniform_water(shape=(8, 8, 16), spacing=(2.0, 2.0, 0.5))


def _engine(rng: RNG) -> ReferenceEngine:
    grid = _grid()
    xs = AnalyticCrossSections(geometry_densities=grid.max_density_by_material())
    return ReferenceEngine(grid=grid, cross_sections=xs, rng=rng)


def _lattice(n_x: int, n_y: int) -> BeamletGridSource:
    return BeamletGridSource(
        energy=ENERGY, z=Z0, x_range=FIELD_X, y_range=FIELD_Y, n_x=n_x, n_y=n_y
    )


class TestStreamMapping:
    """The (seed, key) a history draws is the whole definition of the mode."""

    def test_correlated_streams_key_on_the_within_beamlet_index(self) -> None:
        """Every beamlet replays the keys 0..n_per-1: the repetition pin.

        Loop order (batch-major, then beamlet, then within-batch index) is
        fixed by ``run_dij``; with n_per=4 in 2 batches over 2 beamlets the
        correlated keys repeat identically for each beamlet within a batch.
        """
        rng = RecordingRNG()
        dij = _engine(rng).run_dij(
            _lattice(2, 1),
            n_histories_per_beamlet=4,
            n_batches=2,
            seed=SEED,
            transport_electrons=False,
            correlated=True,
        )
        assert rng.keys == [0, 1, 0, 1, 2, 3, 2, 3]
        assert dij.correlated is True

    def test_default_run_dij_is_correlated(self) -> None:
        """Correlated sampling is the shipped configuration.

        The noise/bias study (``examples/noise_bias_study.py``) settled
        the default in correlated's favour, so ``run_dij`` without the flag
        keys streams on the within-beamlet index. One configuration ships
        (AGENTS.md 2.10); ``correlated=False`` survives only as the test
        instrument exercised below.
        """
        rng = RecordingRNG()
        dij = _engine(rng).run_dij(
            _lattice(2, 1),
            n_histories_per_beamlet=4,
            n_batches=2,
            seed=SEED,
            transport_electrons=False,
        )
        assert rng.keys == [0, 1, 0, 1, 2, 3, 2, 3]
        assert dij.correlated is True

    def test_independent_instrument_keys_on_the_global_index(self) -> None:
        """``correlated=False`` is the test instrument: the h-mapping.

        Its one remaining job is to isolate column independence for the
        fluence-sum identity, whose quadrature sigma requires it
        (``tests/dij/test_dij_ref.py``).
        """
        rng = RecordingRNG()
        dij = _engine(rng).run_dij(
            _lattice(2, 1),
            n_histories_per_beamlet=4,
            n_batches=2,
            seed=SEED,
            transport_electrons=False,
            correlated=False,
        )
        assert rng.keys == [0, 1, 4, 5, 2, 3, 6, 7]
        assert dij.correlated is False


class TestSingleBeamletAnchor:
    """On a 1x1 lattice rw == h: correlated mode degenerates to the open field."""

    def test_correlated_1x1_column_equals_open_field_dose_bitwise(self) -> None:
        engine = _engine(HostRNG())
        dij = engine.run_dij(
            _lattice(1, 1),
            n_histories_per_beamlet=1_200,
            n_batches=6,
            seed=SEED,
            truncation=0.0,
            correlated=True,
        )
        run = engine.run(
            ParallelBeamSource(energy=ENERGY, z=Z0, x_range=FIELD_X, y_range=FIELD_Y),
            n_histories=1_200,
            n_batches=6,
            seed=SEED,
        )
        np.testing.assert_array_equal(dij.column_dense(0), run.dose)
        np.testing.assert_array_equal(dij.sigma_dense(0), run.dose_sigma)

    def test_beamlet_zero_is_bitwise_invariant_to_the_mode(self) -> None:
        """For beamlet 0, rw == h: the remap is the identity on its histories."""
        engine = _engine(HostRNG())
        kwargs = dict(
            source=_lattice(2, 1),
            n_histories_per_beamlet=400,
            n_batches=2,
            seed=SEED,
            transport_electrons=False,
            truncation=0.0,
        )
        ind = engine.run_dij(**kwargs)
        corr = engine.run_dij(correlated=True, **kwargs)
        np.testing.assert_array_equal(corr.column_dense(0), ind.column_dense(0))
        np.testing.assert_array_equal(corr.sigma_dense(0), ind.sigma_dense(0))


class TestCorrelatedColumnsStayUnbiased:
    """Sharing streams across columns must not move any single column.

    Each correlated column reuses the key set {0..n_per-1}, which is exactly a
    valid independent stream set for *one* beamlet — so per-column statistics
    are untouched by construction, and this pins it: the correlated column is
    chi-squared-consistent with an independently sampled estimate of the same
    column (different seed, so different histories; batched sigmas on both
    sides are individually valid — no cross-column combination anywhere).
    """

    def test_correlated_column_matches_independent_estimate(self) -> None:
        engine = _engine(HostRNG())
        kwargs = dict(
            source=_lattice(2, 1),
            n_histories_per_beamlet=2_000,
            n_batches=8,
            transport_electrons=False,
            truncation=0.0,
        )
        corr = engine.run_dij(seed=SEED, correlated=True, **kwargs)
        ind = engine.run_dij(seed=SEED + 1, **kwargs)
        # Column 1 is the interesting one: in correlated mode it replays
        # beamlet 0's sequences from a shifted entry position.
        dose_c, sigma_c = corr.column_dense(1), corr.sigma_dense(1)
        dose_i, sigma_i = ind.column_dense(1), ind.sigma_dense(1)
        # Beamlet 1's geometric footprint: x 8..14 cm -> ix 4..6, y 2..14 cm
        # -> iy 1..6 on the 2 cm voxels — deterministic, unlike a threshold
        # relative to a noisy per-voxel maximum.
        mask = np.zeros(dose_i.shape, dtype=bool)
        mask[4:7, 1:7, :] = True
        mask &= (sigma_c > 0.0) & (sigma_i > 0.0)
        assert np.count_nonzero(mask) > 100, "mask too small to detect anything"
        assert_chi2_consistent_batched(
            dose_c, sigma_c, corr.n_batches, dose_i, sigma_i, ind.n_batches, mask=mask
        )


class TestDifferenceVarianceCollapses:
    """The variance-reduction claim itself, measured.

    Two beamlets of a uniform lattice over uniform water are geometric
    translates; with shared streams their histories are translates too, so the
    *difference* between a column and its neighbour's column translated onto
    the same frame is nearly deterministic. Its variance over independent
    realizations (different seeds) must sit far below the same quantity under
    independent streams — that variance ratio is the correlated-sampling
    speedup for plan-difference-like quantities.

    Seeds are fixed: the assertion is deterministic, not a statistical flake
    risk. The lattice pitch (6 cm) is an exact multiple of the voxel pitch
    (2 cm), so the translation is a pure 3-voxel index shift.
    """

    N_SEEDS = 6
    SHIFT = 3  # beamlet pitch in x-voxels: 6 cm / 2 cm

    def _column_differences(self, correlated: bool) -> np.ndarray:
        engine = _engine(HostRNG())
        diffs = []
        for s in range(self.N_SEEDS):
            dij = engine.run_dij(
                _lattice(2, 1),
                n_histories_per_beamlet=300,
                n_batches=2,
                seed=SEED + s,
                transport_electrons=False,
                truncation=0.0,
                correlated=correlated,
            )
            a = dij.column_dense(0)
            b = dij.column_dense(1)
            b_on_a = np.zeros_like(b)
            b_on_a[: -self.SHIFT] = b[self.SHIFT :]  # translate b onto a's frame
            diffs.append(a - b_on_a)
        return np.stack(diffs)

    def test_translated_difference_variance_far_below_independent(self) -> None:
        d_ind = self._column_differences(correlated=False)
        d_corr = self._column_differences(correlated=True)
        var_ind = np.var(d_ind, axis=0, ddof=1)
        var_corr = np.var(d_corr, axis=0, ddof=1)
        # Beamlet 0's geometric footprint: x 2..8 cm -> ix 1..3, y 2..14 cm
        # -> iy 1..6 — inside the valid range of the 3-voxel shift by design.
        mask = np.zeros(var_ind.shape, dtype=bool)
        mask[1:4, 1:7, :] = True
        assert np.count_nonzero(mask) > 100, "mask too small to detect anything"
        ratio = var_corr[mask].sum() / var_ind[mask].sum()
        assert ratio < 0.25, f"difference-variance ratio {ratio:.3f}: correlation buys too little"


class TestPlanVarianceQuadrature:
    """What the column variances say about a plan's noise, in each mode.

    The plan ``Dij @ w`` has the obvious variance estimate ``variance @ w**2``
    (the quadrature of the column sigmas, the path a planning consumer takes
    through ``variance_csc``). Measured against the seed-to-seed spread of the
    plan dose itself:

    - with **independent** columns the quadrature is exact — the columns are
      independent estimators, so their variances add;
    - with **correlated** columns it under-reports. Shared streams make the
      corresponding histories of neighbouring beamlets translates of each other,
      so their deposits in one voxel are *positively* correlated; that inflates
      the variance of a sum by the covariance the quadrature cannot see, exactly
      as it deflates the variance of a difference
      (:class:`TestDifferenceVarianceCollapses`). The marginal column variances
      do not change between modes, so the quadrature is numerically the *same*
      estimate in both; only its meaning does.

    The covariance lives at the beamlet pitch, so the pin uses fine beamlets
    (0.5 cm) with electron transport on (a photon-only history deposits at a few
    points and shows little of it). Measured on this configuration over four
    disjoint 12-seed sets: independent 0.999 +- 0.041 (range 0.96-1.06),
    correlated 1.16 +- 0.05 (range 1.10-1.22); at demo scale
    (``examples/dij_plan_sigma_demo.py``, 40x40 beamlets, CUDA) the correlated
    ratio reaches 1.4. Seeds are fixed, so the assertion is deterministic; the
    windows sit outside every measured set.
    """

    N_SEEDS = 12
    N_X = 4
    PITCH = 0.5

    def _plan_and_quadrature(self, correlated: bool) -> tuple[np.ndarray, np.ndarray]:
        grid = VoxelGrid.uniform_water(shape=(16, 8, 12), spacing=(0.5, 1.0, 0.5))
        xs = AnalyticCrossSections(geometry_densities=grid.max_density_by_material())
        engine = ReferenceEngine(grid=grid, cross_sections=xs, rng=HostRNG())
        lattice = BeamletGridSource(
            energy=ENERGY,
            z=Z0,
            x_range=(3.0, 3.0 + self.N_X * self.PITCH),
            y_range=(1.0, 7.0),
            n_x=self.N_X,
            n_y=1,
        )
        weights = np.full(self.N_X, 1.0 / self.N_X)
        plans, quads = [], []
        for s in range(self.N_SEEDS):
            dij = engine.run_dij(
                lattice,
                n_histories_per_beamlet=200,
                n_batches=4,
                seed=SEED + s,
                truncation=0.0,
                correlated=correlated,
            )
            assert dij.correlated is correlated
            plans.append(dij.dose_for_weights(weights))
            if correlated:
                with pytest.warns(UserWarning, match="statistically dependent"):
                    variance = dij.variance_csc()
            else:
                variance = dij.variance_csc()  # no caveat: filterwarnings=error would trip
            quads.append(np.asarray(variance @ weights**2).reshape(dij.grid_shape))
        return np.stack(plans), np.stack(quads)

    def _ratio(self, correlated: bool) -> float:
        plans, quads = self._plan_and_quadrature(correlated)
        var_empirical = np.var(plans, axis=0, ddof=1)
        var_quadrature = quads.mean(axis=0)
        # Field footprint x 3..5 cm -> ix 6..9, y 1..7 cm -> iy 1..6, below the surface.
        mask = np.zeros(var_empirical.shape, dtype=bool)
        mask[6 : 6 + self.N_X, 1:7, 1:] = True
        mask &= var_quadrature > 0.0
        assert np.count_nonzero(mask) > 200, "mask too small to detect anything"
        return float(var_empirical[mask].sum() / var_quadrature[mask].sum())

    def test_quadrature_is_exact_for_independent_columns(self) -> None:
        ratio = self._ratio(correlated=False)
        assert 0.85 < ratio < 1.15, f"empirical/quadrature plan variance {ratio:.3f} != 1"

    def test_quadrature_under_reports_correlated_plan_noise(self) -> None:
        ratio = self._ratio(correlated=True)
        assert ratio > 1.08, f"empirical/quadrature plan variance {ratio:.3f}: no covariance seen"


REGION_N_SEEDS = 12
REGION_N_SIDE = 4  # 4 x 4 beamlets of 0.5 cm: one voxel column each


@pytest.fixture(scope="module")
def region_statistics() -> dict[bool, tuple[float, float]]:
    """``(A, V)`` of :class:`TestRegionAggregateVariance` for each sampling mode."""
    grid = VoxelGrid.uniform_water(shape=(16, 16, 12), spacing=(0.5, 0.5, 0.5))
    xs = AnalyticCrossSections(geometry_densities=grid.max_density_by_material())
    engine = ReferenceEngine(grid=grid, cross_sections=xs, rng=HostRNG())
    edge = (3.0, 3.0 + 0.5 * REGION_N_SIDE)
    lattice = BeamletGridSource(
        energy=ENERGY, z=Z0, x_range=edge, y_range=edge, n_x=REGION_N_SIDE, n_y=REGION_N_SIDE
    )
    n_beamlets = lattice.n_beamlets
    weights = np.ones(n_beamlets)
    # The field's footprint (x, y 3..5 cm -> 6..9 on the 0.5 cm voxels), below the surface.
    region = np.zeros(grid.shape, dtype=bool)
    region[6 : 6 + REGION_N_SIDE, 6 : 6 + REGION_N_SIDE, 1:] = True
    in_region = region.ravel()
    out = {}
    for correlated, offset in ((True, 0), (False, 500)):
        column_means, plans, quads = [], [], []
        for s in range(REGION_N_SEEDS):
            dij = engine.run_dij(
                lattice,
                n_histories_per_beamlet=16,
                n_batches=4,
                seed=SEED + offset + s,
                truncation=0.0,
                correlated=correlated,
            )
            matrix = dij.dose_csc()
            column_means.append(np.asarray(matrix[in_region].mean(axis=0)).ravel())
            plans.append(np.asarray(matrix @ weights)[in_region])
            if correlated:
                with pytest.warns(UserWarning, match="statistically dependent"):
                    variance = dij.variance_csc()
            else:
                variance = dij.variance_csc()
            quads.append(np.asarray(variance @ weights**2)[in_region])
        r, p, q = np.array(column_means), np.array(plans), np.array(quads)
        a = float(r.sum(axis=1).var(ddof=1) / r.var(axis=0, ddof=1).sum())
        scored = q.mean(axis=0) > 0.0
        v = float(p[:, scored].var(axis=0, ddof=1).sum() / q[:, scored].mean(axis=0).sum())
        out[correlated] = (a, v)
    return out


class TestRegionAggregateVariance:
    """A region aggregate of a correlated plan, where the per-voxel factor fails.

    The shortfall :class:`TestPlanVarianceQuadrature` pins (1.02 to 1.4 in variance)
    is a *per-voxel* statement. A region aggregate (a mean dose, an integral dose, a
    DVH point) sums many voxels. That cancels the noise independent histories leave
    in each voxel, but not the noise the columns share: under correlated sampling
    corresponding histories of every beamlet replay one random sequence, so the
    columns' contributions to a region fluctuate together, and the aggregate keeps
    the noise of roughly the histories of *one* beamlet rather than of all of them.

    The statistic isolates that cross-column part. With ``r_j`` the region mean of
    column ``j`` in one realization, ``A = Var(sum_j r_j) / sum_j Var(r_j)`` over
    seeds: independent columns give 1 (their variances add), fully coherent columns
    of equal size give the number of beamlets (16 here). ``V`` is the per-voxel
    ratio of :class:`TestPlanVarianceQuadrature` on the same plans: the seed spread
    over the ``variance_csc`` quadrature, summed over the region.

    Measured over 1000 disjoint 12-seed sets of this configuration (seeds
    ``SEED + 104729 i + s``, the independent mode at ``+ 500``): ``A`` correlated
    8.6 to 15.5 (1 % quantile 11.6, median 14.2); ``A`` independent 0.17 to 3.0
    (median 0.93); ``V`` correlated 0.81 to 2.5 (median 1.41); ``A / V``
    correlated 5.9 to 17 (median 9.9). The Warp engine on CUDA gives the same
    medians over 200 sets (14.2, 1.00, 1.40). Every window below held in all 1000
    sets; seeds are fixed, so each assertion is deterministic. At plan scale the
    effect is larger: in a 6 MeV field of 5 mm beamlets ``A`` is 75 for a 4 cm
    target and the target mean's spread is 10 times an independent Dij's
    (docs/decisions.md, "Correlated sampling and region aggregates").
    """

    def test_independent_columns_add_in_quadrature_over_a_region(
        self, region_statistics: dict[bool, tuple[float, float]]
    ) -> None:
        a, _ = region_statistics[False]
        assert 0.15 < a < 3.5, f"independent columns: region-mean variance ratio {a:.2f} != 1"

    def test_correlated_columns_add_coherently_over_a_region(
        self, region_statistics: dict[bool, tuple[float, float]]
    ) -> None:
        a, _ = region_statistics[True]
        assert a > 5.0, f"correlated columns: region-mean variance ratio {a:.2f}, no coherence"

    def test_per_voxel_factor_understates_the_region_aggregate(
        self, region_statistics: dict[bool, tuple[float, float]]
    ) -> None:
        """The per-voxel factor must not be applied to an aggregate: it is far smaller."""
        a, v = region_statistics[True]
        assert a > 3.0 * v, f"region ratio {a:.2f} not far above the per-voxel ratio {v:.2f}"
