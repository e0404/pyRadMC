"""The device leaf projection against the CPU one and the SLSQP reference.

Run from ``studies/tg119``: ``python -m pytest test_gpu_projection.py``. Every test runs on
Warp's ``cpu`` device and, when there is one, on CUDA (skipped cleanly without).

Agreement tolerances, and why. Both projections stop on ADMM residuals (primal in cm, dual
in the scaled variables), not on the distance to the optimum, so a converged answer sits
within a conditioning-dependent multiple of ``tol`` of the true projection. The existing
CPU test (``test_plan.py``) measured that multiple on Adam-like metrics: 1e-6 cm at
``tol=1e-9`` and 1e-3 cm (10 microns) at the default ``1e-5``. The device solver is the
same iteration with per-pair stopping (each pair at least as converged as under the global
test) and different float rounding, so it is held to exactly those tolerances against the
reference and against the CPU projection. Feasibility is held to the solver tolerance
itself: tips are clipped and uncrossed exactly, and the travel can exceed ``delta`` by at
most the primal residual, ``tol``.
"""

import numpy as np
import pytest
from case import MACHINES, TIP_LIMIT, project
from plan import LeafProjection
from test_plan import DELTA, N_CP, infeasible, normalized, reference

wp = pytest.importorskip("warp")

from gpu_projection import DeviceLeafProjection  # noqa: E402

wp.init()
DEVICES = [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(not wp.is_cuda_available(), reason="no CUDA")),
]
ROUNDING = 1e-12  # float slack on exact (clip) bounds


def assert_feasible(x: np.ndarray, limit, delta, tol: float) -> None:
    """Every constraint: field (exact), uncrossed (exact), travel within ``tol``."""
    limit = np.broadcast_to(limit, (x.shape[1],))
    delta = np.broadcast_to(delta, (x.shape[1],))
    assert np.all(np.abs(x).max(axis=(0, 2)) <= limit + ROUNDING)
    assert np.all(x[..., 0] <= x[..., 1])
    assert np.all(np.abs(np.diff(x, axis=0)).max(axis=(0, 2)) <= delta + tol + ROUNDING)


def adam_metric(rng, shape) -> np.ndarray:
    """Adam-like spread: several orders of magnitude, some leaves almost without gradient."""
    metric = np.exp(3.0 * rng.normal(size=shape))
    metric[rng.random(shape) < 0.1] = 1e-12
    return metric


def machine_problem(machine, n_cp: int, spacing: float, rng):
    """Build a feasible arc on ``machine`` (per-pair limits, leaf speed) plus one step.

    What the optimizer hands the projection: a feasible iterate moved by an Adam step of
    ~0.03 cm. The arc walks by at most ``delta``; clipping and uncrossing keep that.
    """
    limit = machine.limit
    delta = 2.5 / 4.8 * spacing * machine.to_mid
    centre = rng.uniform(-0.5, 0.5, size=(1, machine.n_pairs)) * limit
    half = rng.uniform(0.0, 0.5, size=(1, machine.n_pairs)) * limit
    steps = rng.uniform(-1.0, 1.0, size=(n_cp, machine.n_pairs, 2)) * delta[:, None]
    walk = np.cumsum(steps, axis=0) - steps[:1]
    feasible = project(np.stack([centre - half, centre + half], axis=-1) + walk, limit)
    return feasible + rng.normal(scale=0.03, size=feasible.shape), limit, delta


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("tol, close", [(1e-9, 1e-6), (None, 1e-3)])
def test_device_projection_is_the_metric_nearest_feasible_point(device, tol, close):
    """Same answers as the reference and the CPU projection, warm start included."""
    rng = np.random.default_rng(7)
    kwargs = {} if tol is None else {"tol": tol}
    gpu = DeviceLeafProjection(N_CP, DELTA, device=device, **kwargs)
    cpu = LeafProjection(N_CP, DELTA, **kwargs)
    for _ in range(3):  # the later calls start warm from the earlier solution
        y, metric = infeasible(rng)
        x = gpu(y, metric)
        np.testing.assert_allclose(x, reference(y, normalized(metric)), atol=close)
        np.testing.assert_allclose(x, cpu(y, metric), atol=close)
        assert_feasible(x, TIP_LIMIT, DELTA, gpu.tol)


@pytest.mark.parametrize("device", DEVICES)
def test_device_projection_honours_per_pair_limits_and_travel(device):
    """Each pair keeps its own field and travel limit, as on the CPU."""
    rng = np.random.default_rng(11)
    limit = np.array([3.0, 4.0, 5.0])
    delta = np.array([0.2, 0.4, 0.6])
    y = rng.normal(scale=4.0, size=(N_CP, 3, 2))
    metric = adam_metric(rng, y.shape)
    for m in (None, metric):
        x = DeviceLeafProjection(N_CP, delta, limit=limit, tol=1e-9, device=device)(y, m)
        assert_feasible(x, limit, delta, 1e-9)
        cpu = LeafProjection(N_CP, delta, limit=limit, tol=1e-9)(y, m)
        np.testing.assert_allclose(x, cpu, atol=1e-6)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", ["mlc", "dual"])
@pytest.mark.parametrize("n_cp, spacing", [(45, 8.0), (90, 4.0)])
def test_device_projection_on_realistic_sizes(device, name, n_cp, spacing):
    """The study's arcs and machines (per-pair limits), cold then warm, at the default tol."""
    rng = np.random.default_rng(3)
    y, limit, delta = machine_problem(MACHINES[name], n_cp, spacing, rng)
    gpu = DeviceLeafProjection(n_cp, delta, limit=limit, device=device)
    cpu = LeafProjection(n_cp, delta, limit=limit)
    for _ in range(2):
        metric = adam_metric(rng, y.shape)
        x = gpu(y, metric)
        assert_feasible(x, limit, delta, gpu.tol)
        np.testing.assert_allclose(x, cpu(y, metric), atol=1e-3)
        assert 10 <= gpu.iterations <= 3000
        y = y + rng.normal(scale=0.03, size=y.shape)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("n_cp", [2, 3, 33])
def test_device_projection_on_odd_arc_lengths(device, n_cp):
    """Cyclic-reduction edges: a pair of control points, odd counts, idle threads."""
    rng = np.random.default_rng(n_cp)
    y = rng.normal(scale=3.0, size=(n_cp, 4, 2))
    metric = adam_metric(rng, y.shape)
    x = DeviceLeafProjection(n_cp, DELTA, tol=1e-9, device=device)(y, metric)
    assert_feasible(x, TIP_LIMIT, DELTA, 1e-9)
    np.testing.assert_allclose(x, LeafProjection(n_cp, DELTA, tol=1e-9)(y, metric), atol=1e-6)


@pytest.mark.parametrize("device", DEVICES)
def test_warm_started_small_steps_track_the_cpu_projection(device):
    """An optimizer-like sequence: Adam steps of ~0.03 cm, each projected warm."""
    rng = np.random.default_rng(5)
    machine = MACHINES["mlc"]
    y, limit, delta = machine_problem(machine, 45, 8.0, rng)
    gpu = DeviceLeafProjection(45, delta, limit=limit, device=device)
    cpu = LeafProjection(45, delta, limit=limit)
    x_gpu = x_cpu = cpu(y)
    scale = np.exp(2.0 * rng.normal(size=y.shape))
    m, v = np.zeros_like(y), np.zeros_like(y)
    for k in range(1, 9):
        g = scale * (0.3 + rng.normal(size=y.shape))
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * g * g
        metric = np.sqrt(v / (1 - 0.999**k)) + 1e-12
        step = 0.03 * (m / (1 - 0.9**k)) / metric
        x_gpu, x_cpu = gpu(x_gpu - step, metric), cpu(x_cpu - step, metric)
        assert_feasible(x_gpu, limit, delta, gpu.tol)
        np.testing.assert_allclose(x_gpu, x_cpu, atol=1e-3)
        x_gpu = x_cpu  # both continue from one iterate: the comparison stays per call


@pytest.mark.parametrize("device", DEVICES)
def test_warm_state_lives_on_the_device_and_resets_with_the_pairs(device):
    """The state is device arrays; a new pair count starts cold instead of failing."""
    rng = np.random.default_rng(2)
    proj = DeviceLeafProjection(N_CP, DELTA, device=device)
    assert proj.state is None
    y, metric = infeasible(rng)
    proj(y, metric)
    z, lam, rho = proj.state
    assert all(isinstance(a, wp.array) for a in (z, lam, rho))
    assert z.device == wp.get_device(device)
    assert z.shape == (y.shape[1], 5 * N_CP - 2) and rho.shape == (y.shape[1],)
    y = rng.normal(scale=3.0, size=(N_CP, 5, 2))
    x = proj(y)
    assert proj.state[0].shape[0] == 5
    np.testing.assert_allclose(x, LeafProjection(N_CP, DELTA)(y), atol=1e-3)


@pytest.mark.parametrize("device", DEVICES)
def test_no_travel_limit_only_clips_and_uncrosses(device):
    """``delta=None`` is the static-field projection, as on the CPU."""
    rng = np.random.default_rng(4)
    y = rng.normal(scale=5.0, size=(3, 4, 2))
    np.testing.assert_array_equal(
        DeviceLeafProjection(3, None, device=device)(y), project(y.copy())
    )
    assert DeviceLeafProjection.max_travel(y) == LeafProjection.max_travel(y)


@pytest.mark.parametrize("device", DEVICES)
def test_travel_caps_per_interval_bind_on_both_projections(device):
    """Caps per pair and interval tighten the travel; both projections agree; None lifts them."""
    rng = np.random.default_rng(13)
    limit, delta = np.array([3.0, 4.0, 5.0]), np.array([0.6, 0.6, 0.6])
    caps = rng.uniform(0.05, 0.8, size=(3, N_CP - 1))
    y = rng.normal(scale=3.0, size=(N_CP, 3, 2))
    metric = adam_metric(rng, y.shape)
    gpu = DeviceLeafProjection(N_CP, delta, limit=limit, tol=1e-9, device=device)
    cpu = LeafProjection(N_CP, delta, limit=limit, tol=1e-9)
    for projection in (gpu, cpu):
        projection.cap_travel(caps)
    x, x_cpu = gpu(y, metric), cpu(y, metric)
    allowed = np.minimum(delta[:, None], caps).T  # (intervals, pairs)
    assert np.all(np.abs(np.diff(x, axis=0)).max(axis=2) <= allowed + 1e-9 + ROUNDING)
    np.testing.assert_allclose(x, x_cpu, atol=1e-6)
    for projection in (gpu, cpu):
        projection.cap_travel(None)
    fresh = LeafProjection(N_CP, delta, limit=limit, tol=1e-9)(y, metric)
    np.testing.assert_allclose(gpu(y, metric), fresh, atol=1e-6)
    np.testing.assert_allclose(cpu(y, metric), fresh, atol=1e-6)
