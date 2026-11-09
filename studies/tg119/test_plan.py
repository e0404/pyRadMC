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


def test_a_plan_without_a_seed_optimizes_without_a_line_search():
    """A deterministic plan (the beamlet model) has no seed; only the line search needs one."""
    from plan import optimize

    plan = NoisyQuadratic(0)
    del plan.seed
    tips, _, log = optimize(
        plan, np.zeros((6, 2, 2)), np.full(6, 0.5), np.inf, lambda k: (0, 0), 0.05,
        lambda x, m=None: x, log_every=10**9, max_iterations=5,
    )  # fmt: skip
    assert len(log) == 5 and tips.shape == (6, 2, 2)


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


@pytest.mark.parametrize(
    ("half_u", "half_v", "field"),
    [(4.12, 3.3, (11.5, 10.0)), (4.5, 4.0, (12.0, 11.0)), (0.2, 0.1, (3.5, 3.5))],
)
def test_a_patients_field_is_its_arc_envelope_plus_the_margin(half_u, half_v, field):
    """Centred on the isocentre, rounded up to whole bixels (u) and leaf widths (v)."""
    from case import field_size

    assert field_size(half_u, half_v, margin=1.5) == pytest.approx(field)


def test_unlisted_cases_keep_the_studys_field():
    """TG-119 and any patient without a table entry stay on 12 x 11 cm."""
    from case import DEFAULT_FIELD, FIELD_U, FIELD_V, collimator_field

    assert DEFAULT_FIELD == (12.0, 11.0)
    assert collimator_field("tg119") == collimator_field("matrad") == DEFAULT_FIELD
    assert (FIELD_U, FIELD_V) == DEFAULT_FIELD  # this process selects no patient


def test_dual_layers_tile_the_field_staggered_by_half_a_leaf():
    """The default field keeps its layers; each layer covers the whole field."""
    from case import FIELD_V, dual_layer_edges

    proximal, distal = dual_layer_edges(FIELD_V)
    np.testing.assert_allclose(proximal, np.arange(-6.0, 6.5, 1.0))
    np.testing.assert_allclose(distal, np.arange(-5.5, 6.0, 1.0))
    for v in (9.0, 10.5, 17.5):
        proximal, distal = dual_layer_edges(v)
        for edges in (proximal, distal):
            assert edges[0] <= -0.5 * v + 1e-9 and edges[-1] >= 0.5 * v - 1e-9
            np.testing.assert_allclose(np.diff(edges), 1.0)
        assert distal[0] - proximal[0] == pytest.approx(0.5)


def test_a_listed_patient_gets_its_field_in_every_module():
    """The table's field sets the leaves, tip range, bixels and machines of the process."""
    import json
    import os
    import subprocess
    import sys
    from pathlib import Path

    from case import SYNTHRAD_FIELDS

    name, (u, v) = next(iter(SYNTHRAD_FIELDS.items()))
    code = (
        "import json, numpy as np, case, fmo\n"
        "print(json.dumps({'u': case.FIELD_U, 'v': case.FIELD_V, 'pairs': case.N_PAIRS,\n"
        "  'edges': [case.LEAF_EDGES[0] / case.TO_MID, case.LEAF_EDGES[-1] / case.TO_MID],\n"
        "  'tip': case.TIP_LIMIT / case.TO_MID, 'bixels': len(fmo.U_EDGES) - 1,\n"
        "  'u_edges': [fmo.U_EDGES[0], fmo.U_EDGES[-1]],\n"
        "  'machines': {k: m.n_pairs for k, m in case.MACHINES.items()},\n"
        "  'dual': [[l.edges[0], l.edges[-1]] for l in case.MACHINES['dual'].layers]}))\n"
    )
    env = {**os.environ, "TG119_OBJECTIVES": name}
    run = subprocess.run([sys.executable, "-c", code], cwd=Path(__file__).parent, env=env,
                         capture_output=True, text=True, check=True)  # fmt: skip
    got = json.loads(run.stdout.strip().splitlines()[-1])
    assert (got["u"], got["v"]) == (u, v)
    assert got["pairs"] * 0.5 == pytest.approx(v)
    assert got["edges"] == pytest.approx([-0.5 * v, 0.5 * v])
    assert got["tip"] == pytest.approx(0.5 * u + 1.0)
    assert got["bixels"] * 0.5 == pytest.approx(u)
    assert got["u_edges"] == pytest.approx([-0.5 * u, 0.5 * u])
    assert got["machines"]["mlc"] == got["machines"]["y"] == got["pairs"]
    for lo, hi in got["dual"]:
        assert lo <= -0.5 * v + 1e-9 and hi >= 0.5 * v - 1e-9


def test_a_plan_of_another_field_is_refused():
    """A saved plan carries its field; scoring it on another machine fails loudly."""
    from case import DEFAULT_FIELD, FIELD_U, FIELD_V, check_collimator_field, collimator_record

    assert collimator_record() == {
        "collimator_field": [FIELD_U, FIELD_V],
        "head": "standard",
        "beam": "6x",
    }
    check_collimator_field(collimator_record())
    check_collimator_field({"collimator_field": list(DEFAULT_FIELD)})
    check_collimator_field({})  # plans from before the record: the default field
    with pytest.raises(ValueError, match="field"):
        check_collimator_field({"collimator_field": [16.0, 15.0]})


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


def _synthrad_arrays():
    """Return a (y, x, z) cube like matRad's: 12 x 18 x 4 voxels of 1 x 1 x 3 mm."""
    hu = np.full((12, 18, 4), 40.0)
    hu[:, 15:, :] = 1000.0  # a couch, outside the body
    body = np.zeros(hu.shape, dtype=bool)
    body[:, :15, :] = True
    target = np.zeros(hu.shape, dtype=bool)
    target[3:6, 6:9, 1:3] = True
    lung = np.zeros(hu.shape, dtype=bool)
    lung[3:9, 6:12, 1:3] = True  # overlaps the target
    return hu, {"Target": target, "Lungs": lung, "BODY": body}


def test_a_matrad_cube_becomes_engine_axes_with_air_outside_the_body():
    """(y, x, z) to (x, y, z), block means in x and y, the couch gone, cropped to the body."""
    from case import synthrad_volumes

    hu, masks = _synthrad_arrays()
    hu[0:3, 12:15, :] = -500.0  # low y, high x: a block at the far end of engine x
    volumes, structures, spacing, crop = synthrad_volumes(hu, masks, (0.1, 0.1, 0.3), 3)
    assert spacing == pytest.approx((0.3, 0.3, 0.3))
    assert volumes.shape == (5, 4, 4)
    assert volumes[4, 0, 0] == pytest.approx(-500.0)
    assert volumes[0, 3, 0] == pytest.approx(40.0)
    assert volumes.max() <= 40.0  # the couch is gone
    assert structures["Target"].shape == volumes.shape
    assert structures["Target"][2, 1, 1]  # x 6-8, y 3-5
    assert [c.start for c in crop] == [0, 0, 0]


def test_a_higher_priority_structure_takes_its_voxels_from_the_later_ones():
    """Every voxel counts once, for the first structure that claims it."""
    from case import synthrad_volumes

    hu, masks = _synthrad_arrays()
    _, structures, _, _ = synthrad_volumes(hu, masks, (0.1, 0.1, 0.3), 3)
    assert structures["Target"].any()
    assert not np.any(structures["Target"] & structures["Lungs"])
    assert not np.any(structures["Target"] & structures["BODY"])
    assert not np.any(structures["Lungs"] & structures["BODY"])


def test_a_stored_dose_is_resampled_like_the_ct():
    """A stored plan lands on the same voxels as the CT."""
    from case import resample_like_ct, synthrad_volumes

    hu, masks = _synthrad_arrays()
    volumes, _, _, crop = synthrad_volumes(hu, masks, (0.1, 0.1, 0.3), 3)
    dose = np.ones(hu.shape)
    assert resample_like_ct(dose, crop, 3).shape == volumes.shape
    assert resample_like_ct(dose, crop, 3) == pytest.approx(np.ones(volumes.shape))


def test_metrics_read_the_cases_own_structures():
    """The names come from the case, so a patient reports its own organs."""
    from run import metrics

    masks = {"T": np.array([True, True, False, False]), "L": np.array([False, False, True, False]),
             "B": np.array([False, False, False, True])}  # fmt: skip
    case = SimpleNamespace(structures=masks, target="T", core="L", body="B",
                           objective=lambda dose: (1.5, None))  # fmt: skip
    m = metrics(case, np.array([60.0, 60.0, 7.0, 3.0]))
    assert (m["target_mean"], m["core_mean"], m["body_mean"], m["loss"]) == (60.0, 7.0, 3.0, 1.5)


def _patient_like_case():
    """Return a case whose target is named and prescribed as a patient's, not as TG-119's."""
    from case import Case

    from pyradmc.geometry.grid import VoxelGrid

    grid = VoxelGrid.uniform_water(shape=(40, 40, 30), spacing=(0.3, 0.3, 0.3))
    target = np.zeros(grid.shape, dtype=bool)
    target[16:24, 16:24, 12:18] = True
    return Case(grid=grid, hu=np.zeros(grid.shape), objectives=[], structures={"Target": target},
                iso=np.array([6.0, 6.0, 4.5]), target="Target", prescription=60.0)  # fmt: skip


def test_beamlets_cover_the_cases_own_target():
    """The layout reads the case's target, so a patient gets beamlets on its PTV."""
    import fmo
    from case import bev_coordinates, voxel_centres

    case = _patient_like_case()
    layout = fmo.beamlet_layout(case, np.array([0.0]), margin=0.0)
    bev = bev_coordinates(case, voxel_centres(case.grid, case.structures["Target"]), 0.0)
    rows = np.asarray(LEAF_EDGES) / TO_MID
    for u, v in bev:
        r, c = np.searchsorted(rows, v) - 1, np.searchsorted(fmo.U_EDGES, u) - 1
        assert ((layout[:, 1] == r) & (layout[:, 2] == c)).any()


def test_fmo_starts_at_the_cases_prescription():
    """The flat start scales to the case's prescription (60 Gy here), not TG-119's 50 Gy."""
    import fmo

    case = _patient_like_case()
    n = 5
    rng = np.random.default_rng(0)
    dij = sp.csc_matrix(rng.uniform(0.5, 1.5, (int(np.prod(case.grid.shape)), n)))
    flat = replace_objective(case, lambda dose: (0.0, np.zeros_like(dose)))
    x = fmo.fmo(flat, dij).x  # zero gradient: the optimizer stops at its start
    target = case.structures["Target"].ravel()
    assert (dij @ x)[target].mean() == pytest.approx(60.0)


def replace_objective(case, objective):
    """``case`` whose objective is ``objective`` (``(loss, gradient)`` of a dose)."""
    return SimpleNamespace(grid=case.grid, structures=case.structures, target=case.target,
                           prescription=case.prescription, objective=objective)  # fmt: skip


def test_the_start_can_ignore_the_reported_organ():
    """A real organ only sometimes behind the target: the start keeps the whole target open."""
    from case import Case, avoiding_tips

    from pyradmc.geometry.grid import VoxelGrid

    grid = VoxelGrid.uniform_water(shape=(40, 40, 30), spacing=(0.3, 0.3, 0.3))
    target = np.zeros(grid.shape, dtype=bool)
    target[12:28, 12:28, 10:20] = True
    organ = np.zeros(grid.shape, dtype=bool)
    organ[18:22, 18:22, 10:20] = True
    target &= ~organ
    kwargs = dict(grid=grid, hu=np.zeros(grid.shape), objectives=[],
                  structures={"OuterTarget": target, "Core": organ},
                  iso=np.array([6.0, 6.0, 4.5]))  # fmt: skip
    angles = np.array([0.0, 90.0])
    spared = avoiding_tips(Case(**kwargs), angles)
    whole = avoiding_tips(Case(**kwargs, avoid_core=False), angles)
    assert np.sum(whole[..., 1] - whole[..., 0]) > 1.2 * np.sum(spared[..., 1] - spared[..., 0])


def test_a_stored_bixel_lands_on_the_studys_beam_axes():
    """The ray of gantry 80 in the stored file: the world point it was stored with."""
    from case import beam_axes
    from recalc_stored import stored_bixels

    ray = SimpleNamespace(rayPos_bev=np.array([-25, 0, -30]))
    beam = SimpleNamespace(gantryAngle=80, ray=np.array([ray]))
    ((angle, u, v),) = stored_bixels([beam])
    axis_u, axis_v, _ = beam_axes(angle)
    assert (u * axis_u + v * axis_v) * 10.0 == pytest.approx([-4.34, -24.62, -30.0], abs=0.01)


def test_a_cst_groups_into_the_studys_structures():
    """Rings carry no objectives; the body is the largest external; absent organs stay absent."""
    from case import synthrad_groups

    rows = [
        (0, "PTV_6000_stitched", "TARGET", np.arange(5), 0, np.arange(2)),
        (0, "PTV_3CM_stitched", "TARGET", np.arange(50), 0, np.zeros(0)),
        (0, "GTV_stitched", "TARGET", np.arange(2), 0, np.arange(2)),
        (0, "Lung_L_stitched", "OAR", np.arange(9), 0, np.arange(2)),
        (0, "Lung_R_stitched", "OAR", np.arange(9), 0, np.arange(2)),
        (0, "Skin_stitched", "EXTERNAL", np.arange(7), 0, np.arange(1)),
        (0, "Body_stitched", "EXTERNAL", np.arange(99), 0, np.zeros(0)),
    ]
    groups = synthrad_groups(rows)
    assert groups["Target"] == ["PTV_6000_stitched"]
    assert groups["Lungs"] == ["Lung_L_stitched", "Lung_R_stitched"]
    assert groups["BODY"] == ["Body_stitched"]
    assert "Heart" not in groups


def test_near_maximum_dose_reads_the_hottest_volume():
    """D0.03 cc over 0.027 cc voxels: the second hottest voxel holds the last of the volume."""
    from patient_report import near_max

    assert near_max(np.array([1.0, 5.0, 3.0, 9.0]), 0.027) == pytest.approx(5.0)
    assert near_max(np.array([7.0]), 0.027) == pytest.approx(7.0)


TUNED = (("Target", "SquaredUnderdosing", 60.0, 8000.0), ("Lungs", "SquaredOverdosing", 5.0, 50.0))


def _tuned_file(tmp_path, monkeypatch, name="1THA210"):
    import json

    import case

    monkeypatch.setattr(case, "OBJECTIVE_DIR", tmp_path)
    (tmp_path / f"{name}.json").write_text(json.dumps({"objectives": [list(r) for r in TUNED]}))
    return case


def test_a_patients_objective_file_replaces_the_class_solution(tmp_path, monkeypatch):
    """A tuned file is the patient's set; without one the class solution stands."""
    case = _tuned_file(tmp_path, monkeypatch)
    assert case.objective_spec("1THA210") == TUNED
    assert case.objective_spec("1THA225") == case.SYNTHRAD_OBJECTIVES
    assert case.objective_spec("1THA210", tuned=False) == case.SYNTHRAD_OBJECTIVES
    assert case.objective_spec("tg119") == case.OBJECTIVE_SETS["tg119"]
    assert case.objective_spec("matrad") is None


def test_tuned_files_can_be_switched_off_for_a_reference(tmp_path, monkeypatch):
    """``TG119_TUNED_OBJECTIVES=0`` (read at import): the class solution, file or not."""
    case = _tuned_file(tmp_path, monkeypatch)
    monkeypatch.setattr(case, "USE_TUNED_OBJECTIVES", False)
    assert case.objective_spec("1THA210") == case.SYNTHRAD_OBJECTIVES
    case.check_objective_spec({}, "1THA210")  # the class set is then the current one


def test_objective_terms_skip_organs_a_patient_lacks():
    """One pyRadPlan term per row whose structure exists, with the row's dose and priority."""
    from case import objective_terms

    mask = np.array([True, False])
    spec = (*TUNED, ("Heart", "SquaredOverdosing", 10.0, 1.0))
    terms = objective_terms(spec, {"Target": mask, "Lungs": ~mask, "Heart": np.zeros(2, bool)})
    assert [name for name, _ in terms] == ["Target", "Lungs"]
    (_, under), (_, over) = terms
    assert (type(under).__name__, under.d_min, under.priority) == (TUNED[0][1], 60.0, 8000.0)
    assert (type(over).__name__, over.d_max, over.priority) == (TUNED[1][1], 5.0, 50.0)


def test_a_plan_of_other_objectives_is_refused(tmp_path, monkeypatch):
    """Losses are only comparable on one objective set: a plan records it, rescoring checks."""
    case = _tuned_file(tmp_path, monkeypatch)
    record = case.objective_record("1THA210")
    assert record == {"objective_spec": [list(r) for r in TUNED]}
    case.check_objective_spec(record, "1THA210")
    with pytest.raises(ValueError, match="objectives"):
        case.check_objective_spec({}, "1THA210")  # made before the tuned file: the class set
    case.check_objective_spec({}, "1THA225")
    with pytest.raises(ValueError, match="objectives"):
        case.check_objective_spec(record, "1THA225")


def test_target_overdose_priority_changes_only_that_objective():
    """Every other row of the class solution's objectives stays as it is."""
    from case import SYNTHRAD_OBJECTIVES, synthrad_objectives

    assert synthrad_objectives(None) == SYNTHRAD_OBJECTIVES
    changed = [
        (old, new)
        for old, new in zip(SYNTHRAD_OBJECTIVES, synthrad_objectives(9000.0), strict=True)
        if old != new
    ]
    assert changed == [
        (
            ("Target", "SquaredOverdosing", 63.0, 2000.0),
            ("Target", "SquaredOverdosing", 63.0, 9000.0),
        )
    ]


def test_a_plan_can_take_its_scale_from_another_dose():
    """``plan@reference``: the reference's D95 sets the factor, the plan's own stays free."""
    from patient_report import normalized, plan_and_reference

    assert plan_and_reference("arc") == ("arc", "arc")
    assert plan_and_reference("arc_true@arc_ovr") == ("arc_true", "arc_ovr")
    target = np.ones(100, dtype=bool)
    reference = np.linspace(40.0, 60.0, 100)
    d95 = np.percentile(reference, 5)
    scaled = normalized(0.5 * reference, reference, target, 60.0)
    assert np.percentile(scaled, 5) == pytest.approx(0.5 * 60.0)
    assert scaled[-1] == pytest.approx(0.5 * 60.0 * 60.0 / d95)


def test_crop_air_undoes_pad_air():
    """A field plan's dose comes back onto the voxels of the case without the margin."""
    from case import crop_air

    spacing = (0.5, 0.25, 0.3)
    hu = np.arange(24.0).reshape(2, 3, 4)
    padded, _ = pad_air(hu, {}, spacing, margin=1.0)
    assert padded.shape != hu.shape
    np.testing.assert_array_equal(crop_air(padded, spacing, 1.0), hu)
    np.testing.assert_array_equal(crop_air(hu, spacing, 0.0), hu)


def test_saved_dose_lands_on_the_reports_grid_whatever_the_plans_margin(tmp_path, monkeypatch):
    """0 T and field plans share a table: each is cropped by the margin it recorded."""
    import json

    import patient_report

    monkeypatch.setattr(patient_report, "RESULTS", tmp_path)
    spacing = (0.5, 0.5, 0.3)
    dose = np.arange(24.0).reshape(2, 3, 4)
    case = SimpleNamespace(grid=SimpleNamespace(shape=dose.shape, spacing=spacing))
    padded, _ = pad_air(dose, {}, spacing, margin=1.0)
    for name, volume, info in (("flat", dose, {}), ("field", padded, {"air_margin": 1.0})):
        np.savez(tmp_path / f"{name}.npz", final_dose_32M=volume.ravel())
        (tmp_path / f"{name}.json").write_text(json.dumps(info))
        np.testing.assert_array_equal(patient_report.saved_dose(name, case), dose)


def test_density_override_raises_only_the_targets_low_density_voxels():
    """Lung in the target becomes water; its bone and everything outside keep their HU."""
    from case import raise_density

    from pyradmc.adapters.ct import grid_from_hu

    hu = np.array([[[-800.0, 300.0, -800.0, 40.0]]])
    mask = np.array([[[True, True, False, False]]])
    raised = raise_density(hu, mask, 0.0)
    assert raised.ravel() == pytest.approx([0.0, 300.0, -800.0, 40.0])
    assert hu[0, 0, 0] == pytest.approx(-800.0)  # the caller's CT stays true
    assert grid_from_hu(raised, (0.3, 0.3, 0.3)).density[0, 0, 0] == pytest.approx(1.0)


def test_depth_profile_averages_each_shell_from_the_target_edge():
    """A block 7 voxels wide: 0.3 cm voxels, shells at one, two, three and four voxels deep."""
    from patient_limits_figure import depth_profile

    target = np.zeros((9, 9, 9), dtype=bool)
    target[1:8, 1:8, 1:8] = True
    centre = np.abs(np.indices(target.shape) - 4).max(axis=0)
    values = (4 - centre).astype(float)  # 1 at the edge voxels, 4 at the centre
    x, mean = depth_profile(values, target, (0.3, 0.3, 0.3))
    assert x == pytest.approx([0.45, 0.75, 1.05, 1.35])
    assert mean == pytest.approx([1.0, 2.0, 3.0, 4.0])


def test_limits_report_only_the_organs_a_patient_has():
    """Every limit names its organ, its value and whether the dose meets it."""
    from patient_report import acceptance

    whole = {"Lungs": np.ones(100, dtype=bool)}
    dose = np.r_[np.full(40, 40.0), np.zeros(60)]
    rows = acceptance(dose, whole, 0.027)
    assert {row[0] for row in rows} == {"Lungs"}
    v35 = next(row for row in rows if row[1] == "V35 Gy (%)")
    assert v35[2:] == (pytest.approx(40.0), 33.0, False)
    mean = next(row for row in rows if row[1] == "mean (Gy)")
    assert mean[2:] == (pytest.approx(16.0), 18.0, True)


def test_lung_limits_exclude_the_target():
    """The lungs' limits apply to lungs minus target; other organs keep their overlap."""
    from case import limit_organs

    target = np.r_[np.ones(3, dtype=bool), np.zeros(7, dtype=bool)]
    whole = {"Lungs": np.ones(10, dtype=bool), "Esophagus": np.ones(10, dtype=bool)}
    organs = limit_organs(whole, target)
    assert organs["Lungs"].sum() == 7 and not organs["Lungs"][:3].any()
    assert organs["Esophagus"].sum() == 10
    assert whole["Lungs"].sum() == 10  # the caller's masks stay whole
