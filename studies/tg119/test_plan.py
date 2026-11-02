"""The leaf projection against an independent QP solve (``python -m pytest studies/tg119``)."""

from types import SimpleNamespace

import numpy as np
import pytest
import scipy.sparse as sp
from case import (
    JAW_MARGIN,
    LEAF_EDGES,
    MACHINES,
    TIP_LIMIT,
    TO_MID,
    coarsen_case,
    make_stack,
    pad_air,
)
from case import N_PAIRS as N_MACHINE_PAIRS
from plan import LeafProjection
from scipy.optimize import minimize

from pyradmc.geometry.collimation import MLC, JawPair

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


def _flat_tips(machine, half_width=2.0):
    """One segment with every pair open to ``half_width`` cm at the isocentre."""
    tips = np.tile([-half_width, half_width], (machine.n_pairs, 1)) * machine.to_mid[:, None]
    return tips[None]


@pytest.mark.parametrize(
    ("machine", "axes", "layers"),
    [(MACHINES["mlc"], (), 1), (MACHINES["xy"], ("v", "u"), 1), (MACHINES["y"], ("v",), 1),
     (MACHINES["dual"], (), 2)],
)  # fmt: skip
def test_machine_stacks_hold_the_named_devices(machine, axes, layers):
    """Jaws come first (upstream), in the stated axes, above the machine's MLC layers."""
    case = SimpleNamespace(iso=np.zeros(3))
    stack = make_stack(case, 30.0, _flat_tips(machine)[0], machine)
    jaws = [d for d in stack.devices if isinstance(d, JawPair)]
    mlcs = [d for d in stack.devices if isinstance(d, MLC)]
    assert tuple(j.axis for j in jaws) == axes
    assert len(mlcs) == layers
    assert sum(m.n_pairs for m in mlcs) == machine.n_pairs
    assert machine.mlc_devices == tuple(range(len(jaws), len(stack.devices)))
    assert all(j.focused for j in jaws)


def test_default_machine_is_the_studys_single_mlc():
    """``mlc`` keeps every existing result valid: same pairs, limits and scaling."""
    machine = MACHINES["mlc"]
    assert machine.n_pairs == N_MACHINE_PAIRS
    np.testing.assert_array_equal(machine.limit, TIP_LIMIT)
    np.testing.assert_array_equal(machine.to_mid, TO_MID)
    assert machine.jaw_settings(_flat_tips(machine)) is None
    stack = make_stack(SimpleNamespace(iso=np.zeros(3)), 0.0, _flat_tips(machine)[0], machine)
    assert stack.devices[0].leaf_edges_v == LEAF_EDGES


def test_tracking_jaws_clear_the_opening_by_the_margin():
    """Jaw edges are the opening's bounding box plus the margin, at each jaw's own mid-plane."""
    machine = MACHINES["xy"]
    tips = np.full((2, machine.n_pairs, 2), -TIP_LIMIT)  # parked shut
    tips[0, 5:9] = (-1.0, 2.0)  # mid-plane cm; rows 5-8 open in segment 0
    neg, pos = machine.jaw_settings(tips)
    assert neg.shape == pos.shape == (2, 2)
    y_jaw, x_jaw = machine.jaws
    v_edges = np.asarray(LEAF_EDGES) / TO_MID
    assert neg[0, 0] == pytest.approx((v_edges[5] - JAW_MARGIN) * y_jaw.to_mid)
    assert pos[0, 0] == pytest.approx((v_edges[9] + JAW_MARGIN) * y_jaw.to_mid)
    assert neg[0, 1] == pytest.approx((-1.0 / TO_MID - JAW_MARGIN) * x_jaw.to_mid)
    assert pos[0, 1] == pytest.approx((2.0 / TO_MID + JAW_MARGIN) * x_jaw.to_mid)
    # a closed segment stays valid: a small opening on the axis, never crossed
    assert np.all(neg[1] < 0.0) and np.all(pos[1] > 0.0)
    assert pos[1, 0] - neg[1, 0] < 2.0


def test_jaw_margin_keeps_the_next_row_reachable():
    """The row next to the opening stays out of the v jaws' shadow, so it can still open."""
    machine = MACHINES["y"]
    tips = np.full((1, machine.n_pairs, 2), -TIP_LIMIT)
    tips[0, 10] = (-1.0, 1.0)
    neg, pos = machine.jaw_settings(tips)
    v_edges = np.asarray(LEAF_EDGES) / TO_MID
    jaw = machine.jaws[0]
    assert neg[0, 0] / jaw.to_mid <= v_edges[9] + 1e-12
    assert pos[0, 0] / jaw.to_mid >= v_edges[12] - 1e-12


def test_dual_layers_reproduce_rows_by_intersection():
    """Each row's opening through both staggered layers contains the row's own opening."""
    single, dual = MACHINES["mlc"], MACHINES["dual"]
    rng = np.random.default_rng(5)
    centre = rng.uniform(-3.0, 3.0, single.n_pairs)
    rows = np.stack([centre - 1.0, centre + 1.0], axis=-1)[None]  # mid-plane cm, all open
    tips = dual.from_rows(rows)
    assert tips.shape == (1, dual.n_pairs, 2)
    lo = tips[0, :, 0] / dual.to_mid
    hi = tips[0, :, 1] / dual.to_mid
    edges = np.asarray(LEAF_EDGES) / TO_MID
    for r in range(single.n_pairs):
        a, b = edges[r], edges[r + 1]
        over = [i for i, (s0, s1) in enumerate(dual.strips) if s0 < b - 1e-9 and s1 > a + 1e-9]
        assert len(over) == 2  # one leaf of each layer
        assert lo[over].max() <= rows[0, r, 0] / TO_MID + 1e-9
        assert hi[over].min() >= rows[0, r, 1] / TO_MID - 1e-9


def test_dual_parks_a_leaf_with_every_row_closed():
    """A leaf over closed rows only is shut and parked, within its own limit."""
    dual = MACHINES["dual"]
    rows = np.full((1, MACHINES["mlc"].n_pairs, 2), -TIP_LIMIT)
    tips = dual.from_rows(rows)
    np.testing.assert_allclose(tips[0, :, 0], -dual.limit)
    np.testing.assert_allclose(tips[0, :, 1], -dual.limit)


def test_projection_honours_per_pair_limits_and_travel():
    """Each pair keeps its own field limit and travel limit (layers scale differently)."""
    rng = np.random.default_rng(11)
    limit = np.array([3.0, 4.0, 5.0])
    delta = np.array([0.2, 0.4, 0.6])
    y = rng.normal(scale=4.0, size=(N_CP, 3, 2))
    x = LeafProjection(N_CP, delta, limit=limit, tol=1e-7)(y)
    assert np.all(np.abs(x).max(axis=(0, 2)) <= limit + 1e-9)
    assert np.all(np.abs(np.diff(x, axis=0)).max(axis=(0, 2)) <= delta + 1e-4)
    assert np.all(x[..., 0] <= x[..., 1] + 1e-9)
    clipped = LeafProjection(N_CP, None, limit=limit)(y)
    assert np.all(np.abs(clipped).max(axis=(0, 2)) <= limit + 1e-12)


def test_air_margin_pads_only_the_transverse_plane():
    """The padding is air, keeps the structures' voxels, and leaves z alone."""
    hu = np.zeros((4, 5, 6))
    masks = {"BODY": np.ones_like(hu, dtype=bool)}
    padded, structures = pad_air(hu, masks, spacing=(0.5, 0.5, 0.25), margin=1.0)
    assert padded.shape == (8, 9, 6)
    assert padded[0, 0, 0] == -1000.0
    assert padded[2, 2, 0] == 0.0
    assert structures["BODY"].sum() == masks["BODY"].sum()
    assert not structures["BODY"][0, 0, 0]


def test_coarsen_case_keeps_isocentre_and_scores_mass_conservatively():
    """A coarse voxel takes a structure at half its fine voxels; mass is conserved."""
    from case import Case

    from pyradmc.adapters.ct import grid_from_hu

    hu = np.zeros((5, 4, 4))
    mask = np.zeros((5, 4, 4), dtype=bool)
    mask[:2, :2, :2] = True  # a whole coarse voxel
    mask[2, 0, 0] = True  # one eighth of the next: out
    mask[4, :2, :2] = True  # the top partial voxel, half of its eight: in
    grid = grid_from_hu(hu, (0.3, 0.3, 0.3))
    iso = np.array([1.0, 2.0, 3.0])
    case = Case(grid=grid, hu=hu, structures={"s": mask}, objectives=[], iso=iso)
    coarse = coarsen_case(case, 2)
    assert coarse.grid.shape == (3, 2, 2)
    assert coarse.grid.spacing == pytest.approx((0.6, 0.6, 0.6))
    assert coarse.iso is iso
    assert coarse.structures["s"].shape == (3, 2, 2)
    assert coarse.structures["s"][0, 0, 0]
    assert not coarse.structures["s"][1, 0, 0]
    assert coarse.structures["s"][2, 0, 0]
    assert coarse.scoring.voxel_mass.sum() == pytest.approx((grid.density * 0.3**3).sum())


def test_dose_average_lags_only_the_columns_never_the_weights():
    """A weight change reaches the objective at once: it is exact, not sampled (runaway else)."""
    from plan import optimize

    seen = []

    class Exact(NoisyQuadratic):
        def segment_doses(self, n, seed=None):
            import scipy.sparse as sp

            return sp.csc_matrix(self.a)

        def objective(self, dose):
            self.dose = dose
            return super().objective(dose)

        def tip_gradient(self, weights, grad_dose, n_edge):
            seen.append(np.abs(self.dose - self.a @ weights).max())
            return super().tip_gradient(weights, grad_dose, n_edge)

    optimize(
        Exact(0), np.zeros((6, 2, 2)), np.full(6, 0.5), np.inf, lambda k: (100, 10), 0.05,
        lambda x, m=None: x, log_every=10**9, max_iterations=30, dose_average=0.9,
    )  # fmt: skip
    assert max(seen) < 1e-9, max(seen)


def test_dose_filter_is_applied_to_the_dose_and_its_adjoint_to_the_gradient():
    """The objective sees F d, and dL/dd = F^T dL/d(F d) reaches the tips and the weights."""
    from plan import optimize

    seen = {}

    class Recording(NoisyQuadratic):
        def segment_doses(self, n, seed=None):
            import scipy.sparse as sp

            return sp.csc_matrix(self.a)

        def objective(self, dose):
            seen["dose"] = dose.copy()
            value, grad = super().objective(dose)
            seen["raw"] = grad.copy()
            return value, grad

        def tip_gradient(self, weights, grad_dose, n_edge):
            seen["weights"], seen["grad"] = weights.copy(), grad_dose.copy()
            return super().tip_gradient(weights, grad_dose, n_edge)

    def double(field):
        return 2.0 * field

    plan = Recording(0)
    optimize(
        plan, np.zeros((6, 2, 2)), np.full(6, 0.5), np.inf, lambda k: (100, 10), 0.05,
        lambda x, m=None: x, log_every=10**9, max_iterations=1, dose_filter=double,
    )  # fmt: skip
    assert seen["dose"] == pytest.approx(2.0 * plan.a @ seen["weights"])
    assert seen["grad"] == pytest.approx(2.0 * seen["raw"])


@pytest.mark.parametrize("spec", ["gauss:0.3", "sg:5"])
def test_dose_filters_keep_a_linear_field_cut_noise_and_are_self_adjoint(spec):
    """Noise falls, a linear dose stays, and the adjoint needs no separate code."""
    from plan import make_dose_filter

    apply = make_dose_filter(spec, (0.3, 0.3, 0.25))
    rng = np.random.default_rng(0)
    noise = rng.normal(size=(40, 40, 40))
    assert apply(noise)[10:-10, 10:-10, 10:-10].std() < 0.5
    x, _, _ = np.meshgrid(*[np.arange(40.0)] * 3, indexing="ij")
    assert apply(x)[10:-10, 10:-10, 10:-10] == pytest.approx(x[10:-10, 10:-10, 10:-10])
    other = rng.normal(size=noise.shape)
    assert (apply(noise) * other).sum() == pytest.approx((noise * apply(other)).sum(), rel=1e-3)


def test_coarsen_ct_transports_on_larger_voxels_and_keeps_the_frame():
    """Mean HU per block, majority masks, the isocentre and the origin untouched."""
    from case import Case, coarsen_ct

    from pyradmc.adapters.ct import grid_from_hu

    hu = np.zeros((4, 4, 4))
    hu[:2] = -1000.0
    mask = np.zeros((4, 4, 4), dtype=bool)
    mask[2:, :, :] = True
    grid = grid_from_hu(hu, (0.3, 0.3, 0.25), origin=(1.0, 2.0, 3.0))
    iso = np.array([1.0, 2.0, 3.0])
    coarse = coarsen_ct(Case(grid=grid, hu=hu, structures={"s": mask}, objectives=[], iso=iso), 2)
    assert coarse.grid.shape == (2, 2, 2)
    assert coarse.grid.spacing == pytest.approx((0.6, 0.6, 0.5))
    assert coarse.grid.origin == pytest.approx((1.0, 2.0, 3.0))
    assert coarse.hu[0, 0, 0] == pytest.approx(-1000.0)
    assert coarse.hu[1, 0, 0] == pytest.approx(0.0)
    assert coarse.structures["s"][1, 0, 0]
    assert not coarse.structures["s"][0, 0, 0]
    assert coarse.iso is iso
    assert coarse.scoring is None


def test_segment_doses_pass_the_cases_cutoff_to_the_engine():
    """The optimizer's ECUT reaches the run; unset, the engine's default stands."""
    from plan import SegmentPlan

    calls = []

    class Engine:
        def run_dij(self, source, **kwargs):
            calls.append(kwargs)
            return SimpleNamespace(n_voxels=1, n_beamlets=1, dose=np.ones(1),
                                   indices=np.zeros(1, int), indptr=np.array([0, 1]))  # fmt: skip

    for ecut, expected in ((0.5, {"ecut": 0.5}), (None, {})):
        plan = SimpleNamespace(engine=Engine(), source=None, unit=1.0, _seed=lambda: 1,
                               case=SimpleNamespace(scoring=None, transport=expected))  # fmt: skip
        SegmentPlan.segment_doses(plan, 10)
        assert ("ecut" in calls[-1]) == (ecut is not None)
        if ecut is not None:
            assert calls[-1]["ecut"] == ecut


def test_to_4deg_interpolates_tips_and_splits_each_weight_with_its_arc():
    """Midpoints average their neighbours, the ends clamp, and the total weight stays."""
    from to_4deg import to_4deg

    angles = np.arange(0.0, 360.0, 8.0) + 4.0
    tips = np.zeros((len(angles), 2, 2))
    tips[:, :, 0] = -1.0 - 0.01 * np.arange(len(angles))[:, None]
    tips[:, :, 1] = 1.0 + 0.01 * np.arange(len(angles))[:, None]
    weights = 1.0 + np.arange(len(angles), dtype=float)
    fine, new_tips, new_weights = to_4deg(angles, tips, weights)
    assert fine[:3] == pytest.approx([2.0, 6.0, 10.0])
    assert len(fine) == 90
    assert new_tips[0, 0, 1] == pytest.approx(tips[0, 0, 1])
    assert new_tips[1, 0, 1] == pytest.approx(tips[0, 0, 1] + 0.0025)
    assert new_tips[-1, 0, 1] == pytest.approx(tips[-1, 0, 1])
    assert new_weights.sum() == pytest.approx(weights.sum())
    assert np.all(new_tips[..., 0] <= new_tips[..., 1])


def test_dose_steps_carry_the_doses_between_full_runs():
    """A full run at the first and every ``refresh``-th iteration, steps in between."""
    from plan import optimize

    calls = []
    base = sp.csc_matrix(np.ones((8, 1)))

    class Plan:
        case = SimpleNamespace(
            grid=SimpleNamespace(shape=(2, 2, 2)),
            objective=lambda dose: (float((dose**2).sum()), 2.0 * dose),
        )
        seed = 1

        def set_tips(self, tips):
            pass

        def segment_doses(self, n):
            calls.append(("full", n))
            return base

        def step_doses(self, old, new, n):
            calls.append(("step", n))
            assert np.any(old != new)
            return 0.1 * base

        def tip_gradient(self, weights, grad_dose, n):
            return np.ones((1, 1, 2))

    tips = np.array([[[-1.0, 1.0]]])
    optimize(Plan(), tips, np.ones(1), 1e9, lambda k: (10, 2), 0.01, lambda x, m: x,
             max_iterations=5, dose_steps={"histories": 3, "refresh": 3})  # fmt: skip
    kinds = [c[0] for c in calls]
    assert kinds == ["full", "step", "step", "full", "step"]
    assert calls[1] == ("step", 3)


def test_the_gradient_scores_only_a_box_around_the_nonzero_voxels():
    """Same contraction: zero weights outside the box, which is kept until voxels leave it."""
    from plan import SegmentPlan

    from pyradmc.geometry.grid import VoxelGrid

    grid = VoxelGrid.uniform_water(shape=(40, 30, 20), spacing=(0.3, 0.3, 0.25))
    seen = []

    class Engine:
        def run_beamlet_contraction(self, source, weights, scoring_grid, **kwargs):
            seen.append((weights, scoring_grid))
            return SimpleNamespace(values=np.zeros(4))

    plan = SimpleNamespace(
        engine=Engine(), unit=1.0, _seed=lambda: 1, n_segments=1, source=None, box=None,
        machine=SimpleNamespace(n_pairs=2, mlc_devices=None),
        case=SimpleNamespace(scoring=None, transport={}, grid=grid),
    )  # fmt: skip
    plan.gradient_box = lambda g: SegmentPlan.gradient_box(plan, g)
    plan.contract = lambda *args: SegmentPlan.contract(plan, *args)
    weights = np.zeros(grid.shape)
    weights[20, 15, 10] = 2.0
    weights[22, 16, 11] = -1.0
    import plan as module

    original = module.SegmentedEdgeSource
    module.SegmentedEdgeSource = lambda *a, **k: None
    try:
        SegmentPlan.tip_gradient(plan, np.ones(1), weights, 10)
        cropped, scoring = seen[-1]
        assert cropped.shape == scoring.shape == (3 + 2 * 4, 2 + 2 * 4, 2 + 2 * 4)
        assert cropped.sum() == pytest.approx(1.0)
        assert scoring.origin == pytest.approx((16 * 0.3, 11 * 0.3, 6 * 0.25))
        assert scoring.spacing == pytest.approx(grid.spacing)
        assert scoring.voxel_mass[0, 0, 0] == pytest.approx(0.3 * 0.3 * 0.25)
        weights[23, 16, 11] = 1.0  # inside: the same box
        SegmentPlan.tip_gradient(plan, np.ones(1), weights, 10)
        assert seen[-1][1] is scoring
        weights[39, 16, 11] = 1.0  # outside: a new one, clipped to the grid
        SegmentPlan.tip_gradient(plan, np.ones(1), weights, 10)
        assert seen[-1][1].shape[0] == 40 - 16
    finally:
        module.SegmentedEdgeSource = original


def test_pipeline_stages_differ_only_in_grid_statistics_and_start():
    """The screen's two command lines, the user's options reaching both."""
    from pipeline import stages

    coarse, fine = stages(
        ["--tag", "x", "--coarse-iterations", "100", "--fine-iterations", "60", "--steps", "1000",
         "--seed", "2", "--machine", "y", "--field", "1.5"]
    )  # fmt: skip
    assert (coarse.cp_spacing, coarse.iterations, coarse.forward) == (8.0, 100, 2_000_000)
    assert (fine.cp_spacing, fine.iterations, fine.forward) == (4.0, 60, 8_000_000)
    assert coarse.forward_max == coarse.forward
    assert fine.forward_max == fine.forward
    assert (coarse.edge_divisor, fine.edge_divisor) == (2000, 8000)
    assert (coarse.tag, fine.tag) == ("_x_c", "_x")
    assert (coarse.refine_from, fine.refine_from) == (None, "arc_x_i")
    for stage in (coarse, fine):
        assert (stage.seed, stage.machine, stage.field) == (2, "y", 1.5)
        assert (stage.dose_steps, stage.dose_refresh) == (1000, 0)
        assert (stage.aperture_sampling, stage.aperture_margin) == (0.1, 0.25)
        assert stage.evaluate == 0
        assert stage.device_loop


def test_no_evaluation_histories_run_nothing():
    """A timed run scores nothing: rescore.py scores the saved plan on fresh histories."""
    from run import evaluate, report

    def no_run(*args):
        raise AssertionError("evaluate ran the plan")

    plan = SimpleNamespace(set_tips=no_run, dose=no_run, case=None, seed=1)
    dose, scores, seconds = evaluate(plan, None, None, 0)
    assert dose.size == 0
    assert np.isnan(scores["loss"])
    assert seconds == 0.0
    report("not scored", scores)
