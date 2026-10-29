"""The leaf projection against an independent QP solve (``python -m pytest studies/tg119``)."""

import numpy as np
import pytest
from case import TIP_LIMIT
from plan import LeafProjection
from scipy.optimize import minimize

N_CP, N_PAIRS, DELTA = 8, 3, 0.5


def reference(y: np.ndarray, d: np.ndarray) -> np.ndarray:
    """``min sum d (x - y)^2 / 2`` under the projection's constraints, pair by pair (SLSQP).

    Solved in ``u = sqrt(d) x``, where the objective is isotropic (SLSQP fails on the raw
    ill-conditioned metric).
    """
    out = np.empty_like(y)
    for p in range(y.shape[1]):
        yp, s = y[:, p].T.ravel(), np.sqrt(d[:, p].T.ravel())  # [neg..., pos...]
        cons = [{"type": "ineq", "fun": lambda u, s=s: (u / s)[N_CP:] - (u / s)[:N_CP]}]
        for side in (0, N_CP):
            for sign in (1.0, -1.0):
                cons.append({"type": "ineq", "fun": lambda u, s=s, a=side, b=sign:
                             DELTA - b * np.diff((u / s)[a:a + N_CP])})  # fmt: skip
        target = s * yp
        res = minimize(lambda u, t=target: 0.5 * ((u - t) ** 2).sum(), np.zeros_like(yp),
                       jac=lambda u, t=target: u - t, method="SLSQP", constraints=cons,
                       bounds=list(zip(-TIP_LIMIT * s, TIP_LIMIT * s, strict=True)),
                       options={"ftol": 1e-12, "maxiter": 1000})  # fmt: skip
        assert res.success, res.message
        out[:, p] = (res.x / s).reshape(2, N_CP).T
    return out


def normalized(metric: np.ndarray) -> np.ndarray:
    """Normalize the metric as the projection does: per pair to its mean, clipped."""
    m = metric / metric.mean(axis=(0, 2), keepdims=True)
    return np.clip(m, 1e-3, 1e3)


def infeasible(rng):
    """Tips that cross, leave the field and travel too far, and an ill-conditioned metric."""
    y = rng.normal(scale=3.0, size=(N_CP, N_PAIRS, 2))
    y[0, 0] = (TIP_LIMIT + 1.0, -TIP_LIMIT - 1.0)
    metric = np.exp(3.0 * rng.normal(size=y.shape))
    return y, metric


@pytest.mark.parametrize("tol, close", [(1e-9, 1e-6), (None, 1e-3)])
def test_projection_is_the_metric_nearest_feasible_point(tol, close):
    """Exact at a tight tolerance; within 10 microns at the default."""
    rng = np.random.default_rng(7)
    proj = LeafProjection(N_CP, DELTA) if tol is None else LeafProjection(N_CP, DELTA, tol=tol)
    for _ in range(3):  # the later calls start warm from the earlier solution
        y, metric = infeasible(rng)
        x = proj(y, metric)
        np.testing.assert_allclose(x, reference(y, normalized(metric)), atol=close)
        assert np.abs(x).max() <= TIP_LIMIT + 1e-12
        assert (x[..., 0] <= x[..., 1]).all()
        assert LeafProjection.max_travel(x) <= DELTA + close


class NoisyQuadratic:
    """A stand-in plan: dose ``A w`` with noisy columns, tips pulled to ``TIPS_STAR`` with noise."""

    def __init__(self, seed: int) -> None:
        self.rng, self.seed = np.random.default_rng(seed), 0
        self.a = np.abs(np.random.default_rng(0).normal(size=(40, 6))) + 0.5
        self.target = self.a @ np.ones(6)
        self.tips = None
        self.case = self

    class grid:  # noqa: N801, D106
        shape = (40,)

    def set_tips(self, tips):  # noqa: D102
        self.tips = tips

    def segment_doses(self, n, seed=None):  # noqa: D102
        import scipy.sparse as sp

        return sp.csc_matrix(self.a * (1.0 + 0.3 * self.rng.normal(size=self.a.shape)))

    def objective(self, dose):  # noqa: D102
        return float(((dose - self.target) ** 2).sum()), 2.0 * (dose - self.target)

    def tip_gradient(self, weights, grad_dose, n_edge):  # noqa: D102
        return 2.0 * (self.tips - TIPS_STAR) + 2.0 * self.rng.normal(size=self.tips.shape)


TIPS_STAR = np.linspace(-1.0, 1.0, 6 * 2 * 2).reshape(6, 2, 2)


def test_stationarity_decays_lr_and_averages_to_a_closer_plan():
    """In the noise ball, decay + averaging lands closer to the optimum than constant lr."""
    from plan import optimize

    errors = {}
    for mode in ("constant", "stationary"):
        error = []
        for seed in range(5):
            stationary = {"window": 30, "factor": 0.5} if mode == "stationary" else None
            tips, weights, _ = optimize(
                NoisyQuadratic(seed), np.zeros((6, 2, 2)), np.full(6, 0.5), np.inf,
                lambda k: (100, 10), 0.05, lambda x, m=None: x, log_every=10**9,
                max_iterations=600, stationary=stationary,
            )  # fmt: skip
            error.append(np.abs(tips - TIPS_STAR).max() + np.abs(weights - 1.0).max())
            if stationary is not None:
                blocks = {block for _, block, _ in stationary["events"]}
                assert blocks == {"tips", "weights"}, stationary["events"]
                assert stationary["last"][0].shape == tips.shape
        errors[mode] = np.mean(error)
    assert errors["stationary"] < 0.5 * errors["constant"], errors
