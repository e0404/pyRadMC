"""The beamlet model behind tracking jaws (``python -m pytest studies/tg119``)."""

from types import SimpleNamespace

import numpy as np
import pytest
import scipy.sparse as sp
from beamlet_dao import BeamletPlan
from case import LEAF_EDGES, MACHINES, N_PAIRS, TIP_LIMIT, TO_MID
from fmo import N_U

N_VOX = 30
DLG, T = 0.13, 0.0055


def _model(rng):
    """One angle, every bixel a beamlet; random columns and per-row open-field columns."""
    layout = np.array([(0, i, j) for i in range(N_PAIRS) for j in range(N_U)])
    dij = sp.csc_matrix(rng.uniform(0.0, 1.0, (N_VOX, len(layout))))
    rows = rng.uniform(0.0, 1.0, (N_VOX, N_PAIRS))
    case = SimpleNamespace(grid=SimpleNamespace(shape=(N_VOX,)))
    return case, layout, dij, rows


def _tips(rng, open_rows):
    """Two segments: ``open_rows`` open at random, every other pair parked shut."""
    tips = np.full((2, N_PAIRS, 2), -TIP_LIMIT)
    centre = rng.uniform(-2.0, 2.0, (2, len(open_rows))) * TO_MID
    half = rng.uniform(0.6, 2.0, (2, len(open_rows))) * TO_MID
    tips[:, open_rows, 0], tips[:, open_rows, 1] = centre - half, centre + half
    return tips


def _evaluate(plan, tips, weights, grad):
    plan.set_tips(tips)
    ops = plan.segment_doses()
    return ops @ weights, ops.T @ grad, plan.tip_gradient(weights, grad)


def test_per_row_field_columns_reproduce_the_per_angle_column():
    """Without jaws, open-field columns per row add up to the angle's: same model."""
    rng = np.random.default_rng(1)
    case, layout, dij, rows = _model(rng)
    tips, weights, grad = _tips(rng, range(4, 12)), np.array([1.3, 0.7]), rng.normal(size=N_VOX)
    per_angle = sp.csc_matrix(rows.sum(axis=1, keepdims=True))
    a, b = (
        _evaluate(BeamletPlan(case, dij, layout, [0.0], [0.0, 0.0], field=sp.csc_matrix(f),
                              dlg=DLG, transmission=T), tips, weights, grad)
        for f in (per_angle, rows)
    )  # fmt: skip
    for x, y in zip(a, b, strict=True):
        np.testing.assert_allclose(x, y, rtol=1e-12, atol=1e-12)


def test_rows_behind_the_jaws_pass_nothing():
    """With tracking v jaws the model is the jaw-free one with the shadowed rows removed."""
    rng = np.random.default_rng(2)
    case, layout, dij, rows = _model(rng)
    open_rows = list(range(6, 10))
    tips, weights, grad = _tips(rng, open_rows), np.array([1.3, 0.7]), rng.normal(size=N_VOX)
    machine = MACHINES["y"]
    jawed = BeamletPlan(case, dij, layout, [0.0], [0.0, 0.0], field=sp.csc_matrix(rows),
                        dlg=DLG, transmission=T, machine=machine)  # fmt: skip
    got = _evaluate(jawed, tips, weights, grad)
    # the jaws clear the open rows by one row (JAW_MARGIN): rows 5..10 in both segments
    neg, pos = machine.jaw_settings(tips)
    edges = np.asarray(LEAF_EDGES) / TO_MID
    jaw = machine.jaws[0]
    np.testing.assert_allclose(neg[:, 0] / jaw.to_mid, edges[5], atol=1e-12)
    np.testing.assert_allclose(pos[:, 0] / jaw.to_mid, edges[11], atol=1e-12)  # 0 cm here
    inside = np.zeros(N_PAIRS, dtype=bool)
    inside[5:11] = True
    keep = sp.diags(np.repeat(inside, N_U).astype(float))
    masked = BeamletPlan(case, dij @ keep, layout, [0.0], [0.0, 0.0],
                         field=sp.csc_matrix(rows * inside), dlg=DLG, transmission=T)  # fmt: skip
    want = _evaluate(masked, tips, weights, grad)
    np.testing.assert_allclose(got[0], want[0], rtol=1e-12)
    np.testing.assert_allclose(got[1], want[1], rtol=1e-12)
    np.testing.assert_allclose(got[2][:, inside], want[2][:, inside], rtol=1e-12)
    assert np.all(got[2][:, ~inside] == 0.0)  # a shadowed tip moves no dose


def test_row_field_columns_are_each_rows_open_fan(monkeypatch):
    """One column per (angle, row): the open fan clipped to the row, in fluence units."""
    import fmo
    from case import DOSE_UNIT, FIELD_U, LEAF_WIDTH

    fans = []
    monkeypatch.setattr(fmo, "make_fan", lambda *a, **k: fans.append((a[2], k)) or object())
    monkeypatch.setattr(fmo, "SegmentedFanSource", lambda fan_list, *a, **k: fan_list)
    monkeypatch.setattr(fmo, "make_stack", lambda *a, **k: SimpleNamespace(frame=None))
    seen = {}

    class Engine:
        def run_dij(self, source, n_histories_per_beamlet, **kwargs):
            seen["n"], seen["histories"] = len(source), n_histories_per_beamlet
            n = len(source)
            return SimpleNamespace(n_voxels=2, n_beamlets=n, dose=np.ones(n),
                                   indices=np.zeros(n, int), indptr=np.arange(n + 1))  # fmt: skip

    angles = np.array([10.0, 50.0])
    # 4422 shares to 201 per row: rounded down to the engine's two equal batches
    field = fmo.row_field_dij(Engine(), None, None, None, angles, 4400 + N_PAIRS, seed=3)
    assert field.shape == (2, 2 * N_PAIRS) and seen == {"n": 2 * N_PAIRS, "histories": 200}
    np.testing.assert_allclose(field.toarray()[0], FIELD_U * LEAF_WIDTH * DOSE_UNIT)
    edges = np.asarray(LEAF_EDGES) / TO_MID
    for c, (angle, kwargs) in enumerate(fans):  # column angle * N_PAIRS + row
        b, row = divmod(c, N_PAIRS)
        assert angle == angles[b]
        assert kwargs["size_uv"] == pytest.approx((FIELD_U, edges[row + 1] - edges[row]))
        assert kwargs["centre_uv"] == pytest.approx((0.0, 0.5 * (edges[row] + edges[row + 1])))


def test_jaws_need_the_per_row_field_columns():
    """Per-angle columns cannot leave the shadowed rows out: refused, not approximated."""
    rng = np.random.default_rng(3)
    case, layout, dij, rows = _model(rng)
    per_angle = sp.csc_matrix(rows.sum(axis=1, keepdims=True))
    with pytest.raises(ValueError, match="per-row"):
        BeamletPlan(case, dij, layout, [0.0], [0.0], field=per_angle, dlg=DLG, transmission=T,
                    machine=MACHINES["y"])  # fmt: skip


@pytest.mark.parametrize("name", ["xy", "dual"])
def test_the_model_refuses_collimators_it_does_not_have(name):
    """Jaws along the leaf travel and stacked layers are not in the beamlet model."""
    rng = np.random.default_rng(4)
    case, layout, dij, rows = _model(rng)
    with pytest.raises(ValueError, match="single MLC"):
        BeamletPlan(case, dij, layout, [0.0], [0.0], field=sp.csc_matrix(rows), dlg=DLG,
                    transmission=T, machine=MACHINES[name])  # fmt: skip


def test_an_iteration_budget_lifts_the_wall_clock_one():
    """``--beamlet-iterations`` runs that many steps whatever the time; without, the budget."""
    from run import beamlet_stop

    assert beamlet_stop(600.0, None) == (600.0, None)
    assert beamlet_stop(600.0, 2000) == (np.inf, 2000)


@pytest.mark.skipif(not __import__("warp").is_cuda_available(), reason="no CUDA device")
def test_both_arms_take_the_same_device_projection():
    """The leaf-speed projection moves to the device with its parameters; none stays."""
    from gpu_projection import DeviceLeafProjection
    from plan import LeafProjection
    from run import device_projection

    host = LeafProjection(90, 0.4, tol=1e-7, limit=TIP_LIMIT)
    on = device_projection(host, "cuda:0")
    assert isinstance(on, DeviceLeafProjection)
    assert (on.n_cp, on.delta, on.tol, on.limit) == (90, 0.4, 1e-7, TIP_LIMIT)
    unlimited = LeafProjection(90, None)
    assert device_projection(unlimited, "cuda:0") is unlimited


def test_tail_drop_is_the_best_losses_fall_over_the_last_fifth():
    """The best loss so far: 100 at 80 % of the run, 99 at its end, so 1 %."""
    from run import tail_drop

    losses = np.r_[np.linspace(200.0, 100.0, 80), np.linspace(100.0, 99.0, 20)]
    losses[90] = 120.0  # a worse iterate does not count
    assert tail_drop(losses) == pytest.approx(0.01, rel=1e-3)


TP, TD, DLG_P, DLG_D = 0.006, 0.004, 0.11, 0.15  # the stacked layers' own calibration


def _stacked_tips(rng, dual):
    """Two segments on the dual machine: random overlapping openings in both layers."""
    tips = np.zeros((2, dual.n_pairs, 2))
    centre = rng.uniform(-1.5, 1.5, (2, dual.n_pairs))
    half = rng.uniform(0.7, 2.5, (2, dual.n_pairs))
    scale = dual.to_mid[None, :]
    tips[..., 0], tips[..., 1] = (centre - half) * scale, (centre + half) * scale
    return tips


def test_stacked_layers_with_one_layer_open_are_the_single_mlc():
    """The distal layer parked open: the proximal layer's leaves alone, as rows of a single MLC."""
    from beamlet_dao import StackedBeamletPlan

    rng = np.random.default_rng(5)
    case, layout, dij, _ = _model(rng)
    field = sp.csc_matrix(dij.sum(axis=1))  # the open fan: every bixel's beamlet
    dual = MACHINES["dual"]
    tips = _stacked_tips(rng, dual)
    proximal = np.arange(dual.layers[0].n_pairs)
    distal = np.arange(dual.layers[0].n_pairs, dual.n_pairs)
    tips[:, distal] = dual.limit[distal][:, None] * np.array([-1.0, 1.0])
    weights, grad = np.array([1.3, 0.7]), rng.normal(size=N_VOX)
    stacked = StackedBeamletPlan(case, dij, layout, [0.0], [0.0, 0.0], field=field,
                                 layers=((DLG_P, TP), (DLG_D, TD)), machine=dual)  # fmt: skip
    got = _evaluate(stacked, tips, weights, grad)
    over = dual.row_leaves()[0]  # each row's proximal leaf
    ratio = TO_MID / dual.to_mid[over]
    rows = tips[:, over] * ratio[None, :, None]
    single = BeamletPlan(case, dij, layout, [0.0], [0.0, 0.0], field=field, dlg=DLG_P,
                         transmission=TP)  # fmt: skip
    want = _evaluate(single, rows, weights, grad)
    np.testing.assert_allclose(got[0], want[0], rtol=1e-10)
    np.testing.assert_allclose(got[1], want[1], rtol=1e-10)
    leaf = np.zeros_like(tips)
    np.add.at(leaf, (slice(None), over), want[2] * ratio[None, :, None])
    np.testing.assert_allclose(got[2][:, proximal], leaf[:, proximal], rtol=1e-10, atol=1e-14)
    assert np.all(got[2][:, distal] == 0.0)  # an open layer's tips move no dose


def test_the_stacked_tip_gradient_is_the_dose_derivative():
    """Central differences of g . dose match the analytic gradient of every tip."""
    from beamlet_dao import StackedBeamletPlan

    rng = np.random.default_rng(6)
    case, layout, dij, _ = _model(rng)
    field = sp.csc_matrix(dij.sum(axis=1))
    dual = MACHINES["dual"]
    tips = _stacked_tips(rng, dual)
    weights, grad = np.array([1.3, 0.7]), rng.normal(size=N_VOX)
    plan = StackedBeamletPlan(case, dij, layout, [0.0], [0.0, 0.0], field=field,
                              layers=((DLG_P, TP), (DLG_D, TD)), machine=dual)  # fmt: skip
    plan.set_tips(tips)
    analytic = plan.tip_gradient(weights, grad)
    eps = 1e-4  # piecewise linear: exact off the kinks, and 1e-6 drowns in round-off
    numeric = np.zeros_like(tips)
    for index in np.ndindex(tips.shape):
        shifted = []
        for sign in (1.0, -1.0):
            t = tips.copy()
            t[index] += sign * eps
            plan.set_tips(t)
            shifted.append(grad @ plan.dose(weights))
        numeric[index] = (shifted[0] - shifted[1]) / (2.0 * eps)
    assert np.abs(analytic).max() > 0.0
    np.testing.assert_allclose(analytic, numeric, rtol=1e-5, atol=1e-8)


DEVICES = ["cpu", pytest.param("cuda:0", marks=pytest.mark.skipif(
    not __import__("warp").is_cuda_available(), reason="no CUDA device"))]  # fmt: skip


def _float32(m) -> sp.csc_matrix:
    m = sp.csc_matrix(m, dtype=np.float32)
    m.sort_indices()
    return m


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("stacked", [False, True], ids=["single", "dual"])
def test_device_products_are_the_hosts(device, stacked):
    """The Dij and open-field columns on a Warp device give the host's gradients.

    Dose, weight and tip gradients from the same float32 values; the host takes the product
    of their float64 copies here, so the two differ only by summation order.
    """
    from beamlet_dao import StackedBeamletPlan

    rng = np.random.default_rng(8)
    case, layout, dij, rows = _model(rng)
    dij = _float32(dij)
    weights, grad = np.array([1.3, 0.7]), rng.normal(size=N_VOX)
    if stacked:
        dual = MACHINES["dual"]
        field, tips = _float32(dij.sum(axis=1)), _stacked_tips(rng, dual)
        kwargs = dict(layers=((DLG_P, TP), (DLG_D, TD)), machine=dual)
        make = StackedBeamletPlan
    else:
        field, tips = _float32(rows), _tips(rng, range(4, 12))
        kwargs = dict(dlg=DLG, transmission=T, machine=MACHINES["y"])
        make = BeamletPlan
    host = make(case, dij.astype(np.float64), layout, [0.0], [0.0, 0.0],
                field=field.astype(np.float64), **kwargs)  # fmt: skip
    on = make(case, dij, layout, [0.0], [0.0, 0.0], field=field, device=device, **kwargs)
    want, got = _evaluate(host, tips, weights, grad), _evaluate(on, tips, weights, grad)
    for x, y in zip(got, want, strict=True):  # float64 sums in another order
        np.testing.assert_allclose(x, y, rtol=1e-12, atol=1e-12 * np.abs(y).max())


def _objective_case(dvh: bool = True):
    """Return the model's voxels as a line: a target, an organ, the rest; real objectives."""
    from case import Case
    from pyRadPlan.optimization.objectives import (
        MaxDVH,
        MinDVH,
        SquaredDeviation,
        SquaredOverdosing,
        SquaredUnderdosing,
    )

    from pyradmc.geometry.grid import VoxelGrid

    shape = (N_VOX, 1, 1)
    target, organ = np.zeros(shape, dtype=bool), np.zeros(shape, dtype=bool)
    target[5:15], organ[15:25] = True, True
    # doses of the models' plans are about 40 to 120: every term takes part
    objectives = [("Target", SquaredUnderdosing(d_min=90.0, priority=100.0)),
                  ("Target", SquaredDeviation(d_ref=80.0, priority=10.0)),
                  ("Organ", SquaredOverdosing(d_max=50.0, priority=30.0))]  # fmt: skip
    if dvh:
        objectives += [("Target", MinDVH(d=95.0, v_min=90.0, priority=300.0)),
                       ("Organ", MaxDVH(d=40.0, v_max=40.0, priority=30.0))]  # fmt: skip
    return Case(grid=VoxelGrid.uniform_water(shape=shape, spacing=(1.0, 1.0, 1.0)),
                hu=np.zeros(shape), structures={"Target": target, "Organ": organ},
                objectives=objectives, iso=np.zeros(3))  # fmt: skip


def _pair(rng, stacked, device):
    """Return one model as a host plan (float64 copies), as a device plan, and tips."""
    from beamlet_dao import StackedBeamletPlan

    _, layout, dij, rows = _model(rng)
    case, dij = _objective_case(), _float32(dij)
    if stacked:
        dual = MACHINES["dual"]
        field, tips = _float32(dij.sum(axis=1)), _stacked_tips(rng, dual)
        kwargs, make = dict(layers=((DLG_P, TP), (DLG_D, TD)), machine=dual), StackedBeamletPlan
    else:
        field, tips = _float32(rows), _tips(rng, range(4, 12))
        kwargs, make = dict(dlg=DLG, transmission=T, machine=MACHINES["y"]), BeamletPlan
    host = make(case, dij.astype(np.float64), layout, [0.0], [0.0, 0.0],
                field=field.astype(np.float64), **kwargs)  # fmt: skip
    on = make(case, dij, layout, [0.0], [0.0, 0.0], field=field, device=device, **kwargs)
    return host, on, tips


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("stacked", [False, True], ids=["single", "dual"])
def test_the_device_objective_gives_the_hosts_loss_and_gradients(device, stacked):
    """``Case.objective`` on the device: the loss, tip and weight gradients of the host's."""
    rng = np.random.default_rng(9)
    host, on, tips = _pair(rng, stacked, device)
    weights = np.array([1.3, 0.7])
    host.set_tips(tips)
    loss, grad = host.case.objective(host.dose(weights))
    want = (host.tip_gradient(weights, grad), host.segment_doses().T @ grad.ravel())
    assert on.objective_on_device and not host.objective_on_device
    on.set_tips(tips)
    got_loss, *got = on.objective_gradients(weights)
    assert got_loss == pytest.approx(loss, rel=1e-12)
    assert np.abs(want[0]).max() > 0.0 and np.abs(want[1]).max() > 0.0
    for x, y in zip(got, want, strict=True):
        np.testing.assert_allclose(x, y, rtol=1e-11, atol=1e-11 * np.abs(y).max())


@pytest.mark.parametrize("device", DEVICES)
def test_optimize_follows_the_host_loop_with_the_device_objective(device):
    """Five projected Adam steps: the device plan's losses, tips and weights are the host's."""
    from plan import LeafProjection, optimize

    def run(plan, tips):
        projection = LeafProjection(2, 0.5, tol=1e-12, limit=TIP_LIMIT)
        return optimize(plan, tips, np.array([1.3, 0.7]), np.inf, lambda k: (0, 0), 0.03,
                        projection, log_every=1000, keep_best=True, max_iterations=5)  # fmt: skip

    host, on, tips = _pair(np.random.default_rng(10), False, device)
    host_tips, host_weights, host_log = run(host, tips)
    dev_tips, dev_weights, dev_log = run(on, tips)
    assert host_log[-1, 0] < host_log[0, 0]  # the loop moved
    np.testing.assert_allclose(dev_log[:, 0], host_log[:, 0], rtol=1e-10)
    np.testing.assert_allclose(dev_weights, host_weights, rtol=1e-10)
    np.testing.assert_allclose(dev_tips, host_tips, atol=1e-10)


def test_the_device_objective_refuses_a_dose_filter():
    """The device objective sees the plan dose itself: a host dose filter is refused."""
    from plan import LeafProjection, optimize

    _, on, tips = _pair(np.random.default_rng(11), False, "cpu")
    with pytest.raises(ValueError, match="objective on the device"):
        optimize(on, tips, np.ones(2), 1.0, lambda k: (0, 0), 0.03, LeafProjection(2, 0.5),
                 dose_filter=lambda d: d)  # fmt: skip


def test_stacked_transmission_passes_both_layers():
    """Every leaf shut: the field through both layers, T_P T_D of the open fan."""
    from beamlet_dao import StackedBeamletPlan

    rng = np.random.default_rng(7)
    case, layout, dij, _ = _model(rng)
    field = sp.csc_matrix(dij.sum(axis=1))
    dual = MACHINES["dual"]
    shut = np.broadcast_to(-dual.limit[None, :, None], (2, dual.n_pairs, 2))
    plan = StackedBeamletPlan(case, dij, layout, [0.0], [0.0, 0.0], field=field,
                              layers=((DLG_P, TP), (DLG_D, TD)), machine=dual)  # fmt: skip
    plan.set_tips(shut)
    np.testing.assert_allclose(plan.dose(np.array([1.0, 0.0])), TP * TD * field.toarray()[:, 0],
                               rtol=1e-12)  # fmt: skip
