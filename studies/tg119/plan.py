"""Segment plans on TG119: Monte Carlo doses, leaf-tip gradients, projected Adam.

A plan is a list of segments, each a gantry angle, one aperture (one opening per leaf
pair) and a weight in fluence units (``case.FLUENCE_UNIT`` photons/cm^2 over the open
field). Every segment is one segment of a single ``SegmentedFanSource``, so a whole
plan costs one ``run_dij`` (forward) and one ``run_beamlet_contraction`` (gradient),
whatever its number of segments. Leaf-speed limits couple consecutive segments of an
arc and are enforced by projection (``LeafProjection``, as in
``examples/vmat_arc_dao.py``).
"""

from __future__ import annotations

import collections
import time

import numpy as np
import scipy.sparse as sp
from case import (
    DOSE_UNIT,
    FIELD_U,
    FIELD_V,
    MACHINES,
    TIP_LIMIT,
    make_fan,
    make_stack,
    project,
)
from scipy import ndimage, signal

from pyradmc.geometry.segment_edge_steps import SegmentedEdgeStepSource
from pyradmc.geometry.segment_edges import SegmentedEdgeSource
from pyradmc.geometry.segments import SegmentedFanSource
from pyradmc.scoring.grid import ScoringGrid

GRADIENT_BOX_MARGIN = 4  # voxels kept around the objective's active ones


class SegmentPlan:
    """Per-segment doses (Gy per unit weight), the objective and the tip gradients.

    ``aperture`` (``{"aperture_sampling": delta, "aperture_margin": m}``) importance-samples
    each segment's aperture in the forward runs (unbiased; the edge gradient is unchanged).
    ``machine``'s jaws track the tips and are not differentiated: they clear the opening
    by a margin, so the leaf edges' gradients see them only as attenuation.
    """

    def __init__(self, engine, xs, spectrum, case, angles, tips, seed: int = 1,
                 aperture: dict | None = None, machine=MACHINES["mlc"]) -> None:  # fmt: skip
        self.engine, self.case, self.machine = engine, case, machine
        self.angles = np.asarray(angles, dtype=float)
        self.seed = seed
        self.aperture = dict(aperture or {})  # the source's sampling keywords (split_dose)
        fans, frames = {}, {}
        for angle in np.unique(self.angles):  # segments at one angle share fan and frame
            fans[angle] = make_fan(case, spectrum, angle)
            frames[angle] = make_stack(case, angle, tips[0], machine).frame
        self.source = SegmentedFanSource(
            [fans[a] for a in self.angles],
            make_stack(case, self.angles[0], tips[0], machine),
            xs,
            frames=[frames[a] for a in self.angles],
            tips_neg=tips[..., 0],
            tips_pos=tips[..., 1],
            **self._jaw_keywords(tips),
            **(aperture or {}),
        )
        # dose per fan history x fan area = dose per unit fluence (photons/cm^2)
        self.unit = FIELD_U * FIELD_V * DOSE_UNIT
        self.box = None  # the gradient's voxel box: (lower, upper, its scoring grid)

    @property
    def n_segments(self) -> int:
        """Number of segments."""
        return len(self.angles)

    def _jaw_keywords(self, tips: np.ndarray) -> dict:
        settings = self.machine.jaw_settings(tips)
        return {} if settings is None else {"jaw_neg": settings[0], "jaw_pos": settings[1]}

    def _seed(self) -> int:
        self.seed += 1
        return self.seed

    def set_tips(self, tips: np.ndarray) -> None:
        """Re-target the plan to new tips (arrays only, no MLC objects)."""
        self.source = self.source.with_settings(tips_neg=tips[..., 0], tips_pos=tips[..., 1],
                                                **self._jaw_keywords(tips))  # fmt: skip

    def segment_doses(self, n_per_segment: int, seed: int | None = None) -> sp.csc_matrix:
        """``(voxels, segments)`` Gy per unit weight: one correlated, untruncated Dij.

        ``seed`` re-uses a seed (a correlated comparison) instead of drawing the next one.
        """
        dij = self.engine.run_dij(
            self.source,
            n_histories_per_beamlet=n_per_segment,
            n_batches=2,
            seed=self._seed() if seed is None else seed,
            truncation=0.0,
            scoring_grid=self.case.scoring,
            **self.case.transport,
        )
        shape = (dij.n_voxels, dij.n_beamlets)
        return sp.csc_matrix((dij.dose * self.unit, dij.indices, dij.indptr), shape=shape)

    def step_doses(self, old: np.ndarray, new: np.ndarray, n_per_column: int) -> sp.csc_matrix:
        """``(voxels, segments)`` change of Gy per unit weight from tips ``old`` to ``new``.

        First order at the step's midpoint: histories in the swept strips only. Leaves the
        plan at ``new``. The columns are independent, unlike the correlated forward run's:
        their noise stays in the dose, so correlations would add up along the iterations.
        """
        self.set_tips(0.5 * (old + new))
        edges = SegmentedEdgeSource(self.source, devices=self.machine.mlc_devices)
        dij = self.engine.run_dij(
            SegmentedEdgeStepSource(edges, (new - old).reshape(-1)),
            n_histories_per_beamlet=n_per_column,
            n_batches=2,
            seed=self._seed(),
            truncation=0.0,
            correlated=False,
            scoring_grid=self.case.scoring,
            **self.case.transport,
        )
        self.set_tips(new)
        shape = (dij.n_voxels, dij.n_beamlets)
        columns = sp.csc_matrix((dij.dose * self.unit, dij.indices, dij.indptr), shape=shape)
        return (columns[:, ::2] - columns[:, 1::2]).tocsc()

    def segment_doses_device(self, n_per_segment: int):
        """:meth:`segment_doses` left on the engine's device, unscaled (``DeviceDijResult``)."""
        return self.engine.run_dij_device(
            self.source,
            n_histories_per_beamlet=n_per_segment,
            n_batches=2,
            seed=self._seed(),
            truncation=0.0,
            scoring_grid=self.case.scoring,
            **self.case.transport,
        )

    def step_doses_device(self, old: np.ndarray, new: np.ndarray, n_per_column: int):
        """:meth:`step_doses`' raw columns on the device, two per segment, unscaled.

        Column ``2 s`` minus column ``2 s + 1`` is segment ``s``'s change
        (``gpu_dose.step_targets``). Leaves the plan at ``new``.
        """
        self.set_tips(0.5 * (old + new))
        edges = SegmentedEdgeSource(self.source, devices=self.machine.mlc_devices)
        run = self.engine.run_dij_device(
            SegmentedEdgeStepSource(edges, (new - old).reshape(-1)),
            n_histories_per_beamlet=n_per_column,
            n_batches=2,
            seed=self._seed(),
            truncation=0.0,
            correlated=False,
            scoring_grid=self.case.scoring,
            **self.case.transport,
        )
        self.set_tips(new)
        return run

    def dose(self, weights: np.ndarray, n_per_segment: int) -> np.ndarray:
        """Return the plan dose (Gy) on the grid."""
        return (self.segment_doses(n_per_segment) @ weights).reshape(self.case.grid.shape)

    def gradient_box(self, grad_dose: np.ndarray) -> tuple[np.ndarray, ScoringGrid | None]:
        """Crop the objective gradient to a box around its nonzero voxels; return its grid too.

        Voxels of zero weight add nothing to a contraction, so the box returns the same
        one (up to the rebinned grid's scoring geometry, ~3e-5 of the largest value).
        It paid off with the engine's dense fold, a map per edge over the scoring grid;
        the default deposit fold costs about the same on the full grid, so the box is
        now merely harmless. Kept while the voxels stay inside.
        """
        if self.case.scoring is not None or not np.any(grad_dose):
            return grad_dose, self.case.scoring
        active = np.nonzero(grad_dose)
        lower = np.array([axis.min() for axis in active])
        upper = np.array([axis.max() + 1 for axis in active])
        if self.box is None or np.any(lower < self.box[0]) or np.any(upper > self.box[1]):
            grid = self.case.grid
            low = np.maximum(lower - GRADIENT_BOX_MARGIN, 0)
            high = np.minimum(upper + GRADIENT_BOX_MARGIN, grid.shape)
            origin = tuple(np.asarray(grid.origin) + low * np.asarray(grid.spacing))
            shape = tuple(int(n) for n in high - low)
            scoring = ScoringGrid.rebin(grid, shape, grid.spacing, origin)
            self.box = (low, high, scoring)
        low, high, scoring = self.box
        return grad_dose[tuple(slice(a, b) for a, b in zip(low, high, strict=True))], scoring

    def tip_gradient(self, weights, grad_dose: np.ndarray, n_per_edge: int) -> np.ndarray:
        """dL/d(tip), ``(segments, n_pairs, 2)``: one edge contraction for the whole plan."""
        cropped, scoring = self.gradient_box(grad_dose)
        return self.contract(weights, cropped, scoring, n_per_edge)

    def contract(self, weights, voxel_weights, scoring, n_per_edge: int) -> np.ndarray:
        """dL/d(tip) from the gradient already cropped to ``scoring`` (host or device array)."""
        result = self.engine.run_beamlet_contraction(
            SegmentedEdgeSource(self.source, devices=self.machine.mlc_devices),
            voxel_weights,
            n_histories_per_beamlet=n_per_edge,
            n_batches=2,
            seed=self._seed(),
            scoring_grid=scoring,
            **self.case.transport,
        )
        values = result.values.reshape(self.n_segments, self.machine.n_pairs, 2)
        return self.unit * weights[:, None, None] * values


class LeafProjection:
    """Nearest feasible tips: in the field, uncrossed, leaf travel limited along the arc.

    Per leaf pair, ``min sum D (x - y)^2`` s.t. ``|x| <= TIP_LIMIT``, ``neg <= pos``,
    ``|x(a+1) - x(a)| <= delta`` between consecutive control points, ``D`` Adam's metric;
    batched ADMM (OSQP's splitting, variables scaled by ``sqrt(dij)``, residual-balanced
    penalty, warm start) to ``tol`` cm, a few microns at the default against
    0.03 cm steps. ``delta=None``: clip and uncross only (static fields). ``limit`` and
    ``delta`` are scalars or one value per pair (layers sit at different mid-planes).
    """

    RHO_CHANGE = 2.0  # 5 (OSQP default) stalls at the iteration cap on Adam's spread metric

    def __init__(self, n_cp: int, delta, tol: float = 1e-5, limit=TIP_LIMIT) -> None:
        self.n_cp, self.n = n_cp, 2 * n_cp
        self.delta, self.tol, self.limit = delta, tol, limit
        self.state = None
        if delta is None:
            return
        # constraint rows C x: identity (field), neg - pos (uncrossed), travel of each side
        pairs = np.broadcast(np.asarray(limit), np.asarray(delta)).size
        tip = np.broadcast_to(limit, (pairs,))[:, None] * np.ones((pairs, self.n))
        travel = np.broadcast_to(delta, (pairs,))[:, None] * np.ones((pairs, 2 * (n_cp - 1)))
        self.lo = np.concatenate([-tip, np.full((pairs, n_cp), -np.inf), -travel], axis=1)
        self.hi = np.concatenate([tip, np.zeros((pairs, n_cp)), travel], axis=1)
        eye = np.eye(self.n)
        self.gram = self._ct(self._c(eye))  # C^T C (symmetric), banded when interleaved
        self.order = np.arange(self.n).reshape(2, n_cp).T.ravel()  # neg_0, pos_0, neg_1, ...

    def _c(self, x: np.ndarray) -> np.ndarray:
        """``C x`` for rows of ``x`` (each ``[neg..., pos...]``)."""
        neg, pos = x[:, : self.n_cp], x[:, self.n_cp :]
        return np.concatenate([x, neg - pos, np.diff(neg, axis=1), np.diff(pos, axis=1)], axis=1)

    def _ct(self, v: np.ndarray) -> np.ndarray:
        """``C^T v`` for rows of ``v``."""
        a = self.n_cp
        ident, cross = v[:, : 2 * a], v[:, 2 * a : 3 * a]
        t_neg, t_pos = v[:, 3 * a : 4 * a - 1], v[:, 4 * a - 1 :]
        zero = np.zeros((len(v), 1))

        def diff_t(w):
            return np.concatenate([zero, w], axis=1) - np.concatenate([w, zero], axis=1)

        return ident + np.concatenate([cross + diff_t(t_neg), -cross + diff_t(t_pos)], axis=1)

    def _factor(self, s: np.ndarray, rho: np.ndarray, sigma: float, inverse=None, pairs=None):
        """``K^-1`` per pair, ``K = (1 + sigma) I + rho S^-1 C^T C S^-1`` (SPD, ``>= I``).

        The inverse turns each ADMM solve into one batched product instead of a banded
        solve per pair; ``K`` changes only with ``rho``, so only ``pairs`` are refreshed
        in ``inverse`` when given.
        """
        from scipy.linalg import cho_solve_banded, cholesky_banded

        if inverse is None:
            inverse, pairs = np.empty((len(s), self.n, self.n)), np.arange(len(s))
        order, eye = self.order, np.eye(self.n)
        for p in pairs:  # banded in the interleaved order (np.linalg.inv is ~50x slower)
            k = rho[p] * self.gram[np.ix_(order, order)] / np.outer(s[p, order], s[p, order])
            k[np.diag_indices(self.n)] += 1.0 + sigma
            bands = np.zeros((3, self.n))  # lower form: bands[i, j] = K[j + i, j]
            for i in range(3):
                bands[i, : self.n - i] = np.diagonal(k, offset=-i)
            chol = cholesky_banded(bands, lower=True)
            inverse[p][np.ix_(order, order)] = cho_solve_banded((chol, True), eye)
        return inverse

    @staticmethod
    def _solve(inverse: np.ndarray, rhs: np.ndarray) -> np.ndarray:
        return (inverse @ rhs[:, :, None])[:, :, 0]

    def __call__(self, tips: np.ndarray, metric: np.ndarray | None = None) -> np.ndarray:
        """Project ``(n_cp, n_pairs, 2)`` tips; ``metric`` has their shape."""
        if self.delta is None:
            return project(tips.copy(), self.limit)
        a = self.n_cp
        y = np.concatenate([tips[:, :, 0].T, tips[:, :, 1].T], axis=1)  # (pairs, 2A)
        d = np.ones_like(y) if metric is None else np.concatenate(
            [metric[:, :, 0].T, metric[:, :, 1].T], axis=1)  # fmt: skip
        d = np.clip(d / d.mean(axis=1, keepdims=True), 1e-3, 1e3)
        s = np.sqrt(d)  # u = s x: objective |u - s y|^2 / 2, constraints C (u / s)
        sigma, alpha = 1e-6, 1.6
        if self.state is None or self.state[0].shape[0] != y.shape[0]:
            z = np.clip(self._c(y), self.lo, self.hi)
            lam, rho = np.zeros_like(z), np.ones(len(y))
        else:
            z, lam, rho = self.state
        factors = self._factor(s, rho, sigma)
        target = s * y
        u = target.copy()
        for it in range(1, 3001):
            rhs = target + sigma * u + self._ct(rho[:, None] * z - lam) / s
            u = self._solve(factors, rhs)
            cu = self._c(u / s)
            relaxed = alpha * cu + (1 - alpha) * z
            z_new = np.clip(relaxed + lam / rho[:, None], self.lo, self.hi)
            lam = lam + rho[:, None] * (relaxed - z_new)
            if it % 10:  # residuals only where they are checked
                z = z_new
                continue
            dual = rho * np.abs(self._ct(z_new - z) / s).max(axis=1)
            z = z_new
            primal = np.abs(cu - z).max(axis=1)
            if max(primal.max(), dual.max()) < self.tol:
                break
            if it % 50 == 0:
                new = np.clip(rho * np.clip(np.sqrt((primal + 1e-12) / (dual + 1e-12)), 0.2, 5.0),
                              1e-4, 1e4)  # fmt: skip
                # re-factor only pairs whose rho moves by RHO_CHANGE or more (as OSQP does)
                changed = np.flatnonzero(np.maximum(new / rho, rho / new) >= self.RHO_CHANGE)
                rho = rho.copy()
                rho[changed] = new[changed]
                factors = self._factor(s, rho, sigma, factors, changed)
        self.state = (z, lam, rho)
        self.iterations = it
        x = u / s
        return project(np.stack([x[:, :a].T, x[:, a:].T], axis=-1), self.limit)

    def cap_travel(self, caps: np.ndarray | None) -> None:
        """Bound each interval's travel by ``caps`` as well, ``(pairs, n_cp - 1)`` mid-plane cm.

        A fixed dose rate makes the travel a segment's MU allow a cap per interval
        (``delivery.RateLimit``); ``None`` lifts the caps. Only the bounds change: the
        factorization holds and the warm state is re-clipped by the next iteration.
        """
        a = self.n_cp
        travel = np.broadcast_to(self.delta, (len(self.lo),))[:, None] * np.ones((1, a - 1))
        if caps is not None:
            travel = np.minimum(travel, caps)
        n = len(travel)
        self.lo = np.concatenate([np.broadcast_to(self.lo[:, : 3 * a], (n, 3 * a)),
                                  -travel, -travel], axis=1)  # fmt: skip
        self.hi = np.concatenate([np.broadcast_to(self.hi[:, : 3 * a], (n, 3 * a)),
                                  travel, travel], axis=1)  # fmt: skip

    @staticmethod
    def max_travel(tips: np.ndarray) -> float:
        """Largest tip travel between consecutive control points (mid-plane cm)."""
        return float(np.abs(np.diff(tips, axis=0)).max()) if len(tips) > 1 else 0.0


def segment_weights(plan: SegmentPlan, tips, weights, n_per_segment: int, max_iter: int = 300):
    """Segment-weight optimization on one MC segment Dij (convex, L-BFGS-B, weights >= 0).

    The shapes stay fixed; the MC doses carry the leaf leakage and the tip transmission
    that the beamlet model of the FMO omits. Returns the weights and the solver result.
    """
    from scipy.optimize import minimize

    plan.set_tips(tips)
    dij = plan.segment_doses(n_per_segment)
    dij_t, shape = dij.T.tocsr(), plan.case.grid.shape

    def fg(w):
        loss, grad = plan.case.objective((dij @ w).reshape(shape))
        return loss, dij_t @ grad.ravel()

    res = minimize(fg, weights, jac=True, method="L-BFGS-B", bounds=[(0.0, None)] * len(weights),
                   options=dict(maxiter=max_iter, maxfun=2 * max_iter))  # fmt: skip
    return res.x, res


class MovementLog:
    """Smoothed movement of the iterates: an exponential moving average and its recent change.

    ``EMA_k = (1 - alpha) EMA_(k-1) + alpha x_k`` for the tips and for the weights, started at
    the DAO's start (``EMA_0 = x_0``); ``alpha = 1 / 25`` by default, a time constant of 25
    iterations. :meth:`update` appends one row per iteration ``k``:
    ``(k, rms, max, w_rel, step)``, with ``rms`` and ``max`` the root mean square and the
    largest absolute entry of ``EMA_k - EMA_(k - window)`` over all tips (mid-plane cm, the unit
    of the tips), ``w_rel = |EMA_w,k - EMA_w,(k - window)| / |EMA_w,k|`` (Euclidean norms), both
    NaN while ``k < window``, and ``step`` the rms of the raw tip step ``x_k - x_(k-1)``.
    Logging only: it reads the iterates and changes nothing.
    """

    def __init__(self, tips, weights, alpha: float = 1.0 / 25.0, window: int = 50) -> None:
        self.alpha, self.window = float(alpha), int(window)
        self.ema_tips = np.array(tips, dtype=np.float64)
        self.ema_weights = np.array(weights, dtype=np.float64)
        self._history = collections.deque([(self.ema_tips.copy(), self.ema_weights.copy())],
                                          maxlen=self.window + 1)  # fmt: skip
        self._previous = np.array(tips, dtype=np.float64)
        self.rows: list[tuple[int, float, float, float, float]] = []

    def update(self, k: int, tips, weights) -> tuple[int, float, float, float, float]:
        """Fold in iterate ``k`` and return (and keep) its row."""
        a = self.alpha
        self.ema_tips = (1.0 - a) * self.ema_tips + a * np.asarray(tips, dtype=np.float64)
        self.ema_weights = (1.0 - a) * self.ema_weights + a * np.asarray(weights, dtype=np.float64)
        self._history.append((self.ema_tips.copy(), self.ema_weights.copy()))
        step = float(np.sqrt(np.mean((np.asarray(tips, dtype=np.float64) - self._previous) ** 2)))
        self._previous = np.array(tips, dtype=np.float64)
        rms = big = w_rel = float("nan")
        if len(self._history) == self.window + 1:
            old_tips, old_weights = self._history[0]
            d = self.ema_tips - old_tips
            rms, big = float(np.sqrt(np.mean(d**2))), float(np.max(np.abs(d)))
            w_rel = float(np.linalg.norm(self.ema_weights - old_weights)
                          / np.linalg.norm(self.ema_weights))  # fmt: skip
        row = (int(k), rms, big, w_rel, step)
        self.rows.append(row)
        return row


def optimize(plan: SegmentPlan, tips, weights, budget: float, schedule, lr,
             projection, log_every: int = 10, keep_best: bool = False,
             weight_lr: float = 0.05, weight_hold: int = 0, max_iterations: int | None = None,
             search: dict | None = None, trace: list | None = None,
             secant: list | None = None, stationary: dict | None = None,
             dose_average: float | None = None, dose_filter=None,
             dose_steps: dict | None = None, device: bool = False,
             rate=None, split=None, movement: MovementLog | None = None,
             snapshot=None, snapshot_every: int = 0, weight_follows_lr: bool = False):  # fmt: skip
    """Projected Adam on tips (mid-plane cm) and weights for ``budget`` seconds.

    Step ``lr`` on the tips (mid-plane cm; a constant or ``lr(k)``) and ``weight_lr``
    relative on the weights (held for the first ``weight_hold`` iterations, their Adam
    moments still gathered), forward histories per segment from ``schedule(k)``, which is
    shown each tip gradient (``schedule.update``) if it has that; the tips are
    projected after every step in Adam's metric ``sqrt(v_hat)``. Stops at ``budget``
    seconds or ``max_iterations``. Returns the final tips and weights and a
    per-iteration log (loss in the loop's own sample, histories, forward / gradient /
    step seconds, the step including any line search). ``keep_best`` returns the
    iterate of the lowest loss instead of the last (for an exact, noise-free loss only).

    ``search`` (keys ``grow``, ``shrink``, ``max_scale``, ``backtracks``) adds a
    backtracking line search on a correlated sample: the Adam step, both tips and
    weights, scaled by ``scale``, is accepted only if the loss on the iteration's own
    seed and histories does not rise; otherwise the step towards it is halved (still
    feasible: the constraints are convex), at most ``backtracks`` times, and the iterate
    stays put if none passes. ``scale`` grows by ``grow`` after a full step (at most
    ``max_scale``) and shrinks to the accepted fraction otherwise, by ``shrink`` if all
    fail. Each trial costs one forward run; ``trace`` collects ``(scale, accepted
    fraction, trials)`` per iteration.

    ``secant`` collects, free, the slopes along each taken step ``d`` at both its ends,
    ``(<g_before, d>, <g_after, d>, tips-only before, tips-only after)``, the gradients on
    independent seeds; ``s0 / (s0 - s1)`` is the fraction of the step at the line's
    minimum (a quadratic model).

    ``stationary`` (keys ``window``, ``factor``) adds a Pflug-type stationarity test per
    block, tips and weights, once the forward histories stop growing: the slope at each
    new iterate along the step that reached it, ``<g_k, x_k - x_(k-1)>``, is summed over
    the last ``window`` steps (forgetting the descent transient); a positive sum (the
    steps overshoot on average: the iterates jitter in their noise ball) multiplies that
    block's step by ``factor`` and clears its window. From the first tips detection the
    iterates are averaged (Polyak-Ruppert; feasible, the constraints being convex) and
    the average is returned.
    Writes ``stationary["events"]`` ``(iteration, block, step factor)`` and
    ``stationary["last"]`` (the last iterate's tips and weights).

    ``dose_average`` (a decay in (0, 1)) evaluates the objective and its gradient at a
    bias-corrected exponential average of the segment doses over the iterates, not at
    this iteration's noisy sample: less noise bias at fewer histories, some lag behind
    the moving tips. The weights multiply the average, so they do not lag; averaging the
    plan dose instead lets them run away (target mean 77 Gy on TG-119).

    ``dose_filter`` (self-adjoint, see :func:`make_dose_filter`) evaluates the objective at
    the filtered plan dose, its adjoint carrying the gradient back: voxel noise falls
    with no lag, at the cost of some blur in what the objective sees.

    ``dose_steps`` (keys ``histories``, per column of :meth:`SegmentPlan.step_doses`, and
    ``refresh``, a full forward run every that many iterations, 0 for the first only)
    carries the segment doses along the moving tips instead of re-simulating them: noise
    stays in the dose until the next full run. Excludes ``search`` and ``dose_average``.

    ``device`` keeps the carried doses, the plan dose, the objective, its gradient and the
    gradient's box on the engine's device (``gpu_dose``: float32 segment doses, float64
    otherwise); the engine hands its runs over and takes the cropped gradient there, and
    only the loss, ``D^T g`` and the tip gradient cross to the host. Needs ``dose_steps``;
    excludes ``dose_filter``. ``projection`` may be a ``gpu_projection.DeviceLeafProjection``
    independently of it.

    A plan whose ``objective_on_device`` is true (``beamlet_dao.BeamletPlan`` with a
    device) returns the loss and both gradients from ``objective_gradients``; it takes
    neither ``device``, ``dose_average`` nor ``dose_filter``.

    ``rate`` (a ``delivery.RateLimit``, for a fixed dose rate) keeps every iterate
    deliverable: the weights are held at its minimum or above, and each interval's travel
    is capped by its segment's weight (``projection.cap_travel``) before the tips are
    projected, the start included. The set is convex, so line-search trials and averaged
    iterates stay in it.

    ``split`` (a ``split_dose.SplitDoses``) replaces the carried doses by the split model:
    every iteration ``split.update(tips)`` switches its open-beamlet columns and simulates
    the remainder afresh, and the device loop reads the doses from it. Needs ``device``;
    excludes ``dose_steps``, ``search``, ``dose_average`` and ``dose_filter``. The forward
    count of ``schedule`` then sets only the edge histories (and the log).

    ``movement`` (a :class:`MovementLog`) is updated with every iterate; ``snapshot``, a
    callable ``snapshot(k, tips, weights, movement)``, is called after every
    ``snapshot_every``-th iteration with the iterate and the movement log (to save
    intermediate plans). ``weight_follows_lr`` scales the weight step by ``lr(k) / lr(1)``
    when ``lr`` is a schedule (``warm_lr``), so both blocks follow the same relative decay.
    All three only read the iterates; off (the defaults) the loop is unchanged.
    """
    if split is not None and (not device or dose_steps is not None or search is not None
                              or dose_average is not None or dose_filter is not None):  # fmt: skip
        raise ValueError("the split dose model runs on the device loop, without dose steps, "
                         "line search, dose average or dose filter")  # fmt: skip
    if dose_steps is not None and (search is not None or dose_average is not None):
        raise ValueError("dose steps exclude a line search and dose averaging")
    if device and split is None and (dose_steps is None or dose_filter is not None):
        raise ValueError("the device loop carries dose steps and has no dose filter")
    on_device = getattr(plan, "objective_on_device", False)
    if on_device and (device or dose_average is not None or dose_filter is not None):
        raise ValueError("a plan with its objective on the device takes no device loop, "
                         "dose average or dose filter")  # fmt: skip
    if device:
        from gpu_dose import DeviceGradientBox, DeviceObjective, DeviceSegmentDoses, step_targets

        on = plan.engine.device
        if split is None:
            doses = DeviceSegmentDoses(int(np.prod(plan.case.grid.shape)), plan.n_segments, on)
        else:
            doses = split
        device_objective = DeviceObjective(plan.case, on)
        device_box = DeviceGradientBox(plan.case, on)
        targets, signs = step_targets(plan.n_segments)
    m_t, v_t = np.zeros_like(tips), np.zeros_like(tips)
    if rate is not None:
        weights = np.maximum(weights, rate.min_weight)
        projection.cap_travel(rate.caps(weights))
        tips = projection(tips)
    m_w, v_w = np.zeros_like(weights), np.zeros_like(weights)
    beta1, beta2, eps = 0.9, 0.999, 1e-12
    log, k, spent = [], 0, 0.0
    best = (np.inf, tips, weights)
    scale, last = 1.0, None  # last: the previous iterate, its gradients and histories
    decay = {"tips": 1.0, "weights": 1.0}
    tests = {"tips": [], "weights": []}  # slopes since the last detection
    average = None  # summed tips, summed weights, count
    smoothed = None  # exponentially averaged segment doses
    carried = None  # the segment doses and the tips they are at (dose_steps)
    if stationary is not None:
        stationary["events"] = []
    while spent < budget and (max_iterations is None or k < max_iterations):
        k += 1
        n_fwd, n_edge = schedule(k)
        t0 = time.perf_counter()
        plan.set_tips(tips)
        # the forward run's, re-used by the line search (a deterministic plan has none)
        seed = plan.seed + 1 if search is not None else None
        refresh = dose_steps is not None and dose_steps["refresh"] > 0
        full = carried is None or (refresh and (k - 1) % dose_steps["refresh"] == 0)
        if split is not None:
            split.update(tips)
        elif device and full:
            run = plan.segment_doses_device(n_fwd)
            doses.set_csc(run.indptr, run.indices, run.dose, plan.unit)
        elif device:
            run = plan.step_doses_device(carried[1], tips, dose_steps["histories"])
            doses.add_csc(run.indptr, run.indices, run.dose, plan.unit, targets, signs)
        if device:
            dij, run = doses, None
        elif full:
            dij = plan.segment_doses(n_fwd)
        else:
            dij = carried[0] + plan.step_doses(carried[1], tips, dose_steps["histories"])
        if dose_steps is not None:
            carried = (dij, tips)
        t1 = time.perf_counter()
        if device:
            loss, grad_flat = device_objective(doses.dose(weights))
            if keep_best and loss < best[0]:
                best = (loss, tips.copy(), weights.copy())
            g_tips = plan.contract(weights, *device_box(grad_flat), n_edge)
            g_w = doses.transpose_dot(grad_flat)
        elif on_device:  # a beamlet plan with its Dij and objective on the device
            loss, g_tips, g_w = plan.objective_gradients(weights)
            if keep_best and loss < best[0]:
                best = (loss, tips.copy(), weights.copy())
        else:
            if dose_average is not None:
                part = (1.0 - dose_average) * dij
                smoothed = part if smoothed is None else dose_average * smoothed + part
                dij = smoothed / (1.0 - dose_average**k)
            dose = (dij @ weights).reshape(plan.case.grid.shape)
            if dose_filter is not None:
                dose = dose_filter(dose)
            loss, grad_dose = plan.case.objective(dose)
            if dose_filter is not None:
                grad_dose = dose_filter(grad_dose)
            if keep_best and loss < best[0]:
                best = (loss, tips.copy(), weights.copy())
            g_tips = plan.tip_gradient(weights, grad_dose, n_edge)
            g_w = dij.T @ grad_dose.ravel()
        if hasattr(schedule, "update"):
            schedule.update(g_tips)
        if secant is not None or stationary is not None:
            if last is not None and (np.any(tips != last[0]) or np.any(weights != last[1])):
                d_t, d_w = tips - last[0], weights - last[1]
                before_t, after_t = (last[2] * d_t).sum(), (g_tips * d_t).sum()
                after_w = g_w @ d_w
                if secant is not None:
                    secant.append((before_t + last[3] @ d_w, after_t + after_w, before_t, after_t))
                if stationary is not None and n_fwd == last[4]:
                    for block, slope in (("tips", after_t), ("weights", after_w)):
                        test = tests[block]
                        test.append(slope)
                        if (
                            len(test) >= stationary["window"]
                            and sum(test[-stationary["window"] :]) > 0
                        ):
                            decay[block] *= stationary["factor"]
                            test.clear()
                            stationary["events"].append((k, block, decay[block]))
                            if block == "tips" and average is None:
                                average = [np.zeros_like(tips), np.zeros_like(weights), 0]
            last = (tips, weights, g_tips, g_w, n_fwd)
        t2 = time.perf_counter()
        for m, v, g in ((m_t, v_t, g_tips), (m_w, v_w, g_w)):
            m *= beta1
            m += (1 - beta1) * g
            v *= beta2
            v += (1 - beta2) * g * g
        metric = np.sqrt(v_t / (1 - beta2**k)) + eps
        step = (lr(k) if callable(lr) else lr) * scale * decay["tips"]
        w_lr = weight_lr * lr(k) / lr(1) if weight_follows_lr and callable(lr) else weight_lr
        step_w = (w_lr * scale * decay["weights"] * (m_w / (1 - beta1**k))
                  / (np.sqrt(v_w / (1 - beta2**k)) + eps))  # fmt: skip
        new_weights = weights if k <= weight_hold else np.maximum(weights * (1.0 - step_w), 0.0)
        if rate is not None:  # the tips' caps follow the weights they will be delivered with
            new_weights = np.maximum(new_weights, rate.min_weight)
            projection.cap_travel(rate.caps(new_weights))
        new_tips = projection(tips - step * (m_t / (1 - beta1**k)) / metric, metric)
        if search is None:
            tips, weights = new_tips, new_weights
        else:
            fraction, trials = 1.0, 0
            for _ in range(search["backtracks"] + 1):
                trial_tips = tips + fraction * (new_tips - tips)
                trial_weights = weights + fraction * (new_weights - weights)
                plan.set_tips(trial_tips)
                trial = plan.segment_doses(n_fwd, seed=seed) @ trial_weights
                trials += 1
                if plan.case.objective(trial.reshape(plan.case.grid.shape))[0] <= loss:
                    break
                fraction *= 0.5
            else:
                fraction = 0.0
            if fraction > 0.0:
                tips, weights = trial_tips, trial_weights
            if trace is not None:
                trace.append((scale, fraction, trials))
            if fraction == 1.0:
                scale = min(scale * search["grow"], search["max_scale"])
            else:
                scale *= fraction if fraction > 0.0 else search["shrink"]
        if movement is not None:
            movement.update(k, tips, weights)
        if snapshot is not None and snapshot_every > 0 and k % snapshot_every == 0:
            snapshot(k, tips.copy(), weights.copy(), movement)
        if average is not None:
            average[0] += tips
            average[1] += weights
            average[2] += 1
        t3 = time.perf_counter()
        spent += t3 - t0
        log.append((loss, n_fwd, n_edge, t1 - t0, t2 - t1, t3 - t2))
        if k == 1 or k % log_every == 0:
            print(f"  iteration {k:4d}: loss {loss:10.3f}   {n_fwd:>9,} histories/segment   "
                  f"step {step:.3f} cm   "
                  f"forward {t1 - t0:5.2f} s   gradient {t2 - t1:5.2f} s   step "
                  f"{t3 - t2:5.3f} s   ({spent:6.0f} s)", flush=True)  # fmt: skip
    if keep_best:
        return best[1], best[2], np.array(log)
    if stationary is not None:
        stationary["last"] = (tips, weights)
        if average is not None:
            tips, weights = average[0] / average[2], average[1] / average[2]
    return tips, weights, np.array(log)


def make_dose_filter(spec: str, spacing):
    """Build a self-adjoint dose filter: ``gauss:<sigma cm>`` or ``sg:<odd window voxels>``.

    ``sg`` is the separable Savitzky-Golay filter of order 2: it keeps a dose's local slope
    and curvature, so a penumbra blurs less than under a Gaussian of equal noise reduction.
    """
    kind, value = spec.split(":")
    if kind == "gauss":
        sigma = [float(value) / h for h in spacing]
        return lambda field: ndimage.gaussian_filter(field, sigma, mode="reflect", truncate=3.0)
    if kind == "sg":
        coefficients = signal.savgol_coeffs(int(value), 2)

        def apply(field):
            for axis in range(field.ndim):
                field = ndimage.correlate1d(field, coefficients, axis=axis, mode="reflect")
            return field

        return apply
    raise ValueError(f"unknown dose filter {spec!r}")


def histories(k: int, start: int, top: int, growth: float, per_edge: int,
              edge_divisor: int = 200) -> tuple[int, int]:  # fmt: skip
    """Forward histories per segment and per edge at iteration ``k`` (even: two batches)."""
    n = min(top, int(start * growth ** (k - 1)))
    return 2 * (n // 2), 2 * (max(per_edge, n // edge_divisor) // 2)


def warm_lr(start: float, end: float, decay: float):
    """``lr(k)``: ``start`` at the first iteration, relaxing to ``end`` over ``decay`` ones."""
    return lambda k: end + (start - end) * np.exp(-(k - 1) / decay)


class NormTest:
    """Forward histories grown when the tip gradient's noise dominates it (Byrd et al. 2012).

    The norm test: the sample suffices while ``|var g| <= theta^2 |E g|^2``; when it
    fails, the histories grow by the factor that would restore it (at most
    ``max_growth``, up to ``top``) and never shrink. Mean and variance are taken across
    iterations, exponential averages over about ``window`` of them, so they hold every
    source of noise (forward dose and edges) and also the gradient's drift, which errs
    towards more histories. The test waits a ``window`` at the start and after each
    growth, so the window holds iterates at the new count. Edge histories follow as in
    ``histories``; ``ratio`` keeps the last ``|var g| / (theta |E g|)^2``.
    """

    def __init__(self, start: int, top: int, per_edge: int, theta: float = 1.0,
                 window: int = 10, max_growth: float = 2.0) -> None:  # fmt: skip
        self.n, self.top, self.per_edge = start, top, per_edge
        self.theta, self.window, self.max_growth = theta, window, max_growth
        self.beta = 1.0 - 1.0 / window
        self.mean = self.square = None
        self.count, self.ratio = 0, 0.0

    def __call__(self, k: int) -> tuple[int, int]:
        """Forward and edge histories for iteration ``k`` (even: two batches)."""
        n = int(self.n)
        return 2 * (n // 2), 2 * (max(self.per_edge, n // 200) // 2)

    def update(self, g: np.ndarray) -> None:
        """Fold in this gradient; grow the histories if the norm test fails."""
        if self.mean is None:
            self.mean, self.square = np.zeros_like(g), np.zeros_like(g)
        self.mean = self.beta * self.mean + (1.0 - self.beta) * g
        self.square = self.beta * self.square + (1.0 - self.beta) * g * g
        self.count += 1
        if self.count < self.window:
            return
        correction = 1.0 - self.beta**self.count
        mean, square = self.mean / correction, self.square / correction
        variance = np.maximum(square - mean * mean, 0.0)
        self.ratio = float(variance.sum() / (self.theta**2 * np.sum(mean * mean) + 1e-300))
        if self.ratio > 1.0 and self.n < self.top:
            self.n = min(self.top, self.n * min(self.ratio, self.max_growth))
            self.mean = self.square = None
            self.count = 0
