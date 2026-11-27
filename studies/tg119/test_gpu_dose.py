"""Device segment doses, objective and gradient box against float64 host references.

``python -m pytest test_gpu_dose.py`` from ``studies/tg119`` (``PYTHONPATH=.``). Runs on
Warp's CPU device always and on ``cuda:0`` when present.

Tolerances follow from the storage, not from fitting: the segment-dose matrix is float32
and every write rounds its float64 result once, to within ``U = 2**-24`` relative of the
stored value (round to nearest). A value written ``k`` times is therefore within
``k U`` of its float64 history's magnitude bound; the products read the stored float32
and accumulate in float64, so they inherit only the storage error. The objective is
float64 throughout: its loss is a sum of ``n`` non-negative terms (relative error at most
``n eps`` each way), its gradient one formula per voxel.
"""

from types import SimpleNamespace

import numpy as np
import pytest
import scipy.sparse as sp
import warp as wp
from case import Case
from plan import SegmentPlan
from pyRadPlan.optimization.objectives import (
    MaxDVH,
    MeanDose,
    MinDVH,
    SquaredDeviation,
    SquaredOverdosing,
    SquaredUnderdosing,
)

from pyradmc.adapters.ct import grid_from_hu

U32 = 2.0**-24  # float32 unit roundoff (round to nearest)
EPS = 2.0**-53  # float64 unit roundoff

wp.init()
DEVICES = ["cpu", pytest.param("cuda:0", marks=pytest.mark.skipif(
    not wp.is_cuda_available(), reason="no CUDA device"))]  # fmt: skip


@pytest.fixture(params=DEVICES)
def device(request):
    """Each Warp device the test runs on."""
    return request.param


def random_csc(rng, n_rows: int, n_cols: int, density: float) -> sp.csc_matrix:
    """Canonical CSC (rows strictly ascending per column), signed values of mixed scale."""
    m = sp.random(n_rows, n_cols, density=density, format="csc", random_state=rng)
    m.data = rng.normal(size=m.nnz) * 10.0 ** rng.uniform(-3, 1, size=m.nnz)
    m.sum_duplicates()
    m.sort_indices()
    return m


def test_set_csc_stores_each_value_rounded_once(device):
    """``set_csc`` replaces every column by ``scale * data``, one float32 rounding."""
    from gpu_dose import DeviceSegmentDoses

    rng = np.random.default_rng(1)
    first, second = random_csc(rng, 500, 7, 0.3), random_csc(rng, 500, 7, 0.2)
    first.data[first.indptr[3] : first.indptr[4]] = 0.0  # an empty column, over a full one
    first.eliminate_zeros()
    assert first.indptr[3] == first.indptr[4]
    doses = DeviceSegmentDoses(500, 7, device=device)
    doses.set_csc(second.indptr, second.indices, second.data, 2.5)
    doses.set_csc(first.indptr, first.indices, first.data, 0.75)  # replaces all of it
    ref = 0.75 * first.toarray()
    got = doses.numpy()
    assert got.dtype == np.float32
    assert got.shape == (500, 7)
    assert np.all(np.abs(got - ref) <= U32 * np.abs(ref))
    assert np.all(got[:, 3] == 0.0)


def test_set_csc_takes_device_arrays_like_host_ones(device):
    """The engine's device CSC (int64 indices, float64 data) gives the host path's matrix."""
    from gpu_dose import DeviceSegmentDoses

    rng = np.random.default_rng(2)
    m = random_csc(rng, 300, 5, 0.4)
    host = DeviceSegmentDoses(300, 5, device=device)
    host.set_csc(m.indptr, m.indices, m.data, 3.0)
    dev = DeviceSegmentDoses(300, 5, device=device)
    dev.set_csc(
        wp.array(m.indptr.astype(np.int64), dtype=wp.int64, device=device),
        wp.array(m.indices.astype(np.int64), dtype=wp.int64, device=device),
        wp.array(m.data, dtype=wp.float64, device=device),
        3.0,
    )
    np.testing.assert_array_equal(dev.numpy(), host.numpy())


def add_bound(base: np.ndarray, contributions: list[np.ndarray]) -> np.ndarray:
    """Storage error bound after a set and ``len(contributions)`` adds, elementwise.

    Each write rounds once to within ``U32`` of the stored value, whose magnitude is at
    most ``|base| + sum |contribution|`` (times ``1 + small`` for the earlier roundings).
    """
    size = np.abs(base) + sum(np.abs(c) for c in contributions)
    return (1 + len(contributions)) * U32 * size * (1.0 + 1e-6)


def test_add_csc_adds_signed_columns_into_their_targets(device):
    """Input column ``c`` adds ``sign[c] scale data`` to ``target[c]``; repeats are summed."""
    from gpu_dose import DeviceSegmentDoses

    rng = np.random.default_rng(3)
    n_rows, n_seg = 400, 6
    base = random_csc(rng, n_rows, n_seg, 0.5)
    step = random_csc(rng, n_rows, 9, 0.3)
    target = np.array([4, 0, 4, 2, 4, 0, 5, 1, 2])  # segment 4 three times, 3 never
    sign = np.array([1.0, -1.0, -0.5, 1.0, 2.0, 1.0, -1.0, 1.0, -1.0])
    doses = DeviceSegmentDoses(n_rows, n_seg, device=device)
    doses.set_csc(base.indptr, base.indices, base.data, 1.0)
    doses.add_csc(step.indptr, step.indices, step.data, 0.25, target, sign)
    ref = base.toarray()
    cols = step.toarray()
    got = doses.numpy()
    for s in range(n_seg):
        parts = [sign[c] * 0.25 * cols[:, c] for c in np.flatnonzero(target == s)]
        expected = ref[:, s] + sum(parts) if parts else ref[:, s]
        assert np.all(np.abs(got[:, s] - expected) <= add_bound(ref[:, s], parts)), s


def test_rank_major_columns_launch_per_run_with_the_same_writes(device):
    """Rank-major input (each pass one column run) writes exactly what all-nonzero passes do."""
    from gpu_dose import DeviceSegmentDoses

    rng = np.random.default_rng(5)
    n_rows, n_seg = 300, 5
    base = random_csc(rng, n_rows, n_seg, 0.5)
    step = random_csc(rng, n_rows, 9, 0.3)
    target = np.array([4, 0, 2, 4, 0, 1, 4, 0, 4])  # ranks 0 0 0 1 1 0 2 2 3: not rank-major
    order = np.lexsort((target, [0, 0, 0, 1, 1, 0, 2, 2, 3]))
    step, target = step[:, order].tocsc(), target[order]  # now rank-major
    sign = rng.normal(size=9)
    got = []
    for runs in (True, False):
        doses = DeviceSegmentDoses(n_rows, n_seg, device=device)
        doses.set_csc(base.indptr, base.indices, base.data, 1.0)
        mapping = doses._upload_mapping(target, sign)
        assert mapping[4] is not None  # rank-major: the runs were found
        mapping = mapping if runs else (*mapping[:4], None)
        doses._scatter(step.indptr.astype(np.int64), step.indices.astype(np.int64),
                       step.data, 0.5, mapping, accumulate=True)  # fmt: skip
        got.append(doses.numpy())
    np.testing.assert_array_equal(got[0], got[1])
    assert not np.array_equal(got[0], base.toarray().astype(np.float32))


def test_add_csc_rejects_targets_outside_the_matrix(device):
    """A target past the last segment (or a length mismatch) is an error, not a stray write."""
    from gpu_dose import DeviceSegmentDoses

    m = random_csc(np.random.default_rng(4), 50, 2, 0.5)
    doses = DeviceSegmentDoses(50, 2, device=device)
    with pytest.raises(ValueError, match="target"):
        doses.add_csc(m.indptr, m.indices, m.data, 1.0, np.array([0, 2]), np.ones(2))
    with pytest.raises(ValueError, match="target"):
        doses.add_csc(m.indptr, m.indices, m.data, 1.0, np.array([0]), np.ones(1))


def test_step_targets_reproduce_the_plans_column_difference(device):
    """Columns ``2s`` and ``2s + 1`` enter segment ``s`` with ``+1`` and ``-1`` (``step_doses``)."""
    from gpu_dose import DeviceSegmentDoses, step_targets

    rng = np.random.default_rng(5)
    n_rows, n_seg = 300, 4
    base = random_csc(rng, n_rows, n_seg, 0.6)
    step = random_csc(rng, n_rows, 2 * n_seg, 0.2)
    target, sign = step_targets(n_seg)
    doses = DeviceSegmentDoses(n_rows, n_seg, device=device)
    doses.set_csc(base.indptr, base.indices, base.data, 2.0)
    doses.add_csc(step.indptr, step.indices, step.data, 2.0, target, sign)
    plan_way = 2.0 * base + (2.0 * step[:, ::2] - 2.0 * step[:, 1::2])
    cols = 2.0 * step.toarray()
    bound = add_bound(2.0 * base.toarray(), [cols[:, ::2], cols[:, 1::2]])
    assert np.all(np.abs(doses.numpy() - plan_way.toarray()) <= bound)


def test_products_carry_only_the_storage_error(device):
    """``dose(w)`` and ``transpose_dot(g)``: float64 sums of the stored float32 values."""
    from gpu_dose import DeviceSegmentDoses

    rng = np.random.default_rng(6)
    n_rows, n_seg = 5000, 11
    m = random_csc(rng, n_rows, n_seg, 0.4)
    doses = DeviceSegmentDoses(n_rows, n_seg, device=device)
    doses.set_csc(m.indptr, m.indices, m.data, 1.0)
    w = rng.uniform(0.0, 3.0, n_seg)
    g = rng.normal(size=n_rows)
    stored = doses.numpy().astype(np.float64)
    dense = m.toarray()
    a = np.abs(dense)

    dose = doses.dose(w)
    assert isinstance(dose, wp.array)
    assert dose.dtype == wp.float64
    dose = dose.numpy()
    # against the stored values: float64 rounding only (n_seg terms)
    exact = stored @ w
    assert np.all(np.abs(dose - exact) <= 2 * n_seg * EPS * (np.abs(stored) @ w))
    # against the float64 matrix: one float32 rounding per stored value
    assert np.all(np.abs(dose - dense @ w) <= (U32 + 2 * n_seg * EPS) * (a @ w))

    out = doses.transpose_dot(wp.array(g, dtype=wp.float64, device=device))
    assert isinstance(out, np.ndarray)
    assert out.dtype == np.float64
    assert out.shape == (n_seg,)
    scale = a.T @ np.abs(g)
    assert np.all(np.abs(out - stored.T @ g) <= 2 * n_rows * EPS * scale)
    assert np.all(np.abs(out - dense.T @ g) <= (U32 + 2 * n_rows * EPS) * scale)
    # a host gradient is uploaded
    np.testing.assert_array_equal(doses.transpose_dot(g), out)


def test_realistic_accumulation_stays_within_the_storage_bound(device):
    """One full set and 60 step adds (the carried Dij): error within ``61 U`` of magnitude."""
    from gpu_dose import DeviceSegmentDoses, step_targets

    rng = np.random.default_rng(7)
    n_rows, n_seg, n_adds = 2000, 5, 60
    full = random_csc(rng, n_rows, n_seg, 0.6)
    full.data = np.abs(full.data)  # a dose: non-negative
    target, sign = step_targets(n_seg)
    doses = DeviceSegmentDoses(n_rows, n_seg, device=device)
    doses.set_csc(full.indptr, full.indices, full.data, 1.0)
    ref, size = full.toarray(), np.abs(full.toarray())
    for _ in range(n_adds):
        step = random_csc(rng, n_rows, 2 * n_seg, 0.05)
        step.data *= 0.05
        doses.add_csc(step.indptr, step.indices, step.data, 1.0, target, sign)
        cols = step.toarray()
        ref += cols[:, ::2] - cols[:, 1::2]
        size += np.abs(cols[:, ::2]) + np.abs(cols[:, 1::2])
    error = np.abs(doses.numpy() - ref)
    assert np.all(error <= (1 + 2 * n_adds) * U32 * size * (1.0 + 1e-6))


def test_device_path_is_bit_reproducible(device):
    """Fixed-order sums and conflict-free passes: one device repeats itself exactly."""
    from gpu_dose import DeviceSegmentDoses, step_targets

    rng = np.random.default_rng(12)
    base, step = random_csc(rng, 3000, 6, 0.5), random_csc(rng, 3000, 12, 0.3)
    w, g = rng.uniform(size=6), rng.normal(size=3000)
    runs = []
    for _ in range(2):
        doses = DeviceSegmentDoses(3000, 6, device=device)
        doses.set_csc(base.indptr, base.indices, base.data, 1.0)
        for _ in range(3):
            doses.add_csc(step.indptr, step.indices, step.data, 0.5, *step_targets(6))
        runs.append((doses.numpy(), doses.dose(w).numpy(), doses.transpose_dot(g)))
    for a, b in zip(*runs, strict=True):
        np.testing.assert_array_equal(a, b)


def synthetic_case(shape=(9, 8, 7)) -> Case:
    """Overlapping structures, two objectives on one, an empty structure, all three kinds."""
    n = int(np.prod(shape))
    rng = np.random.default_rng(8)
    body = np.ones(shape, dtype=bool)
    target = np.zeros(shape, dtype=bool)
    target[2:6, 2:6, 1:5] = True
    core = np.zeros(shape, dtype=bool)
    core[4:7, 3:5, 2:6] = True  # overlaps the target
    ring = rng.uniform(size=shape) < 0.3
    empty = np.zeros(shape, dtype=bool)
    objectives = [
        ("target", SquaredDeviation(d_ref=50.0, priority=1000.0)),
        ("target", SquaredUnderdosing(d_min=48.0, priority=200.0)),
        ("core", SquaredOverdosing(d_max=25.0, priority=300.0)),
        ("body", SquaredOverdosing(d_max=30.0, priority=100.0)),
        ("ring", SquaredUnderdosing(d_min=20.0, priority=7.0)),
        ("ring", SquaredDeviation(d_ref=22.0, priority=3.0)),
    ]
    assert n > 0
    return Case(grid=SimpleNamespace(shape=shape), hu=None, iso=None,
                structures={"target": target, "core": core, "body": body, "ring": ring,
                            "empty": empty},
                objectives=objectives)  # fmt: skip


def gradient_bound(case: Case, dose: np.ndarray) -> np.ndarray:
    """Per voxel: a few float64 roundings of each objective's term, summed in list order."""
    terms = np.zeros(case.grid.shape)
    for s, o in case.objectives:
        mask = case.structures[s]
        if mask.any():
            terms[mask] += np.abs(o.priority * np.asarray(o.compute_gradient(dose[mask])))
    return 8 * EPS * terms


def test_objective_matches_the_case_objective(device):
    """Loss and gradient of ``Case.objective`` with pyRadPlan's own classes, on doses that clip."""
    from gpu_dose import DeviceObjective

    case = synthetic_case()
    objective = DeviceObjective(case, device=device)
    rng = np.random.default_rng(9)
    for _ in range(3):
        dose = rng.uniform(0.0, 60.0, case.grid.shape)
        loss, grad = case.objective(dose)
        got_loss, got_grad = objective(wp.array(dose.ravel(), dtype=wp.float64, device=device))
        assert isinstance(got_loss, float)
        n_max = max(int(case.structures[s].sum()) for s, _ in case.objectives)
        assert got_loss == pytest.approx(loss, rel=2 * n_max * EPS, abs=0.0)
        assert got_grad.dtype == wp.float64
        got = got_grad.numpy().reshape(case.grid.shape)
        assert np.all(np.abs(got - grad) <= gradient_bound(case, dose))
        assert np.any(got != 0.0)


def test_objective_mirrors_an_empty_structure_as_nan(device):
    """An empty structure's loss is NaN, as pyRadPlan's (it divides by the voxel count)."""
    from gpu_dose import DeviceObjective

    case = synthetic_case()
    case.objectives.append(("empty", SquaredOverdosing(d_max=1.0, priority=5.0)))
    dose = np.random.default_rng(10).uniform(0.0, 60.0, case.grid.shape)
    with np.errstate(invalid="ignore"):
        loss, grad = case.objective(dose)
    assert np.isnan(loss)
    got_loss, got_grad = DeviceObjective(case, device=device)(dose)  # host dose uploaded
    assert np.isnan(got_loss)
    got = got_grad.numpy().reshape(case.grid.shape)
    assert np.all(np.abs(got - grad) <= gradient_bound(case, dose))


def dvh_case(shape=(9, 8, 7)) -> Case:
    """Both DVH kinds next to squared ones, overlapping, on structures of 1 to all voxels."""
    rng = np.random.default_rng(13)
    body = np.ones(shape, dtype=bool)
    target = np.zeros(shape, dtype=bool)
    target[2:6, 2:6, 1:5] = True
    ring = rng.uniform(size=shape) < 0.3
    point = np.zeros(shape, dtype=bool)
    point[4, 4, 4] = True
    objectives = [
        ("target", MinDVH(d=50.0, v_min=95.0, priority=1000.0)),
        ("target", SquaredOverdosing(d_max=55.0, priority=200.0)),
        ("target", MaxDVH(d=53.0, v_max=10.0, priority=50.0)),
        ("body", MaxDVH(d=20.0, v_max=30.0, priority=100.0)),
        ("ring", MinDVH(d=25.0, v_min=37.5, priority=7.0)),
        ("ring", SquaredDeviation(d_ref=22.0, priority=3.0)),
        ("point", MaxDVH(d=10.0, v_max=50.0, priority=2.0)),
    ]
    return Case(grid=SimpleNamespace(shape=shape), hu=None, iso=None,
                structures={"target": target, "body": body, "ring": ring, "point": point},
                objectives=objectives)  # fmt: skip


def assert_matches_host(case: Case, dose: np.ndarray, device) -> None:
    """Device loss within the float64 sum bound of the host's; gradient voxel by voxel."""
    from gpu_dose import DeviceObjective

    loss, grad = case.objective(dose)
    got_loss, got_grad = DeviceObjective(case, device=device)(dose.ravel())
    n_max = max(int(case.structures[s].sum()) for s, _ in case.objectives)
    assert got_loss == pytest.approx(loss, rel=2 * n_max * EPS, abs=0.0)
    got = got_grad.numpy().reshape(case.grid.shape)
    assert np.all(np.abs(got - grad) <= gradient_bound(case, dose))


def test_dvh_objective_matches_the_case_objective(device):
    """MaxDVH / MinDVH on the device: pyRadPlan's loss and gradient, signed doses and ties."""
    case = dvh_case()
    rng = np.random.default_rng(14)
    for trial in range(4):
        dose = rng.uniform(-1.0, 60.0, case.grid.shape)
        if trial >= 2:  # ties everywhere, at the quantiles too
            dose = np.round(dose / 5.0) * 5.0
        assert_matches_host(case, dose, device)
    _, grad = case.objective(dose)
    assert np.count_nonzero(grad) > 50


def _line(doses, *objectives) -> Case:
    doses = np.asarray(doses, dtype=np.float64)
    mask = np.ones((doses.size, 1, 1), dtype=bool)
    return Case(grid=SimpleNamespace(shape=mask.shape), hu=None, iso=None,
                structures={"s": mask}, objectives=[("s", o) for o in objectives])  # fmt: skip


SPREAD = np.linspace(5.0, 45.0, 21)  # 21 doses: the 1 - v / 100 quantiles at 0, 5, ... 100 %
EDGES = {
    "volume 0 %": (SPREAD, MaxDVH(d=20.0, v_max=0.0), MinDVH(d=30.0, v_min=0.0)),
    "volume 100 %": (SPREAD, MaxDVH(d=4.0, v_max=100.0), MinDVH(d=30.0, v_min=100.0)),
    "100 %, minimum above d": (SPREAD + 20.0, MaxDVH(d=10.0, v_max=100.0)),
    "0 %, maximum below d": (SPREAD, MinDVH(d=50.0, v_min=0.0)),
    "all below d": (SPREAD, MaxDVH(d=60.0, v_max=30.0), MinDVH(d=60.0, v_min=30.0)),
    "all above d": (SPREAD, MaxDVH(d=1.0, v_max=30.0), MinDVH(d=1.0, v_min=30.0)),
    # whole positions: q is a voxel's own dose (25, 35 Gy), and that voxel counts
    "quantile on a dose": (SPREAD, MaxDVH(d=20.0, v_max=50.0), MinDVH(d=40.0, v_min=25.0)),
    "one voxel": ([12.0], MaxDVH(d=10.0, v_max=40.0), MinDVH(d=15.0, v_min=40.0)),
    "all tied": (np.full(17, 30.0), MaxDVH(d=20.0, v_max=30.0), MinDVH(d=40.0, v_min=60.0)),
    # pyRadPlan interpolates between equal doses: 21.7 (1 - w) + 21.7 w rounds to
    # 21.699999999999996 at w = 0.83, so the tied voxels all sit above the quantile
    "tie rounding off": ([16.7] + [21.7] * 9, MaxDVH(d=20.0, v_max=13.0)),
}


@pytest.mark.parametrize("edge", list(EDGES))
def test_dvh_edge_cases_follow_pyradplan(device, edge):
    """Volume 0 / 100 %, doses all on one side, quantile on a dose, ties: as on the host."""
    doses, *objectives = EDGES[edge]
    assert_matches_host(_line(doses, *objectives), np.asarray(doses, float).reshape(-1, 1, 1),
                        device)  # fmt: skip


def test_dvh_quirks_are_pyradplans():
    """The edge behaviour the device reproduces, pinned on the host so a change is seen.

    MaxDVH at 100 %: the quantile is the minimum, so the coldest voxels are penalized when
    they exceed ``d`` (a limit on the whole volume, not none). Ties can sit wholly above an
    interpolated quantile, so the tied voxels drop out together.
    """
    doses, over = EDGES["100 %, minimum above d"]
    loss, grad = _line(doses, over).objective(doses.reshape(-1, 1, 1))
    assert loss == pytest.approx((doses[0] - 10.0) ** 2 / doses.size, rel=1e-14)
    assert np.count_nonzero(grad) == 1
    doses, tied = EDGES["tie rounding off"]
    assert _line(doses, tied).objective(np.reshape(doses, (-1, 1, 1)))[0] == 0.0


def test_dvh_objective_is_bit_reproducible(device):
    """The sort and the fixed-order sums: one device repeats itself exactly."""
    from gpu_dose import DeviceObjective

    case = dvh_case()
    dose = np.random.default_rng(15).uniform(0.0, 60.0, int(np.prod(case.grid.shape)))
    objective = DeviceObjective(case, device=device)
    first_loss, first_grad = objective(dose)
    first_grad = first_grad.numpy().copy()
    again_loss, again_grad = DeviceObjective(case, device=device)(dose)
    assert first_loss == again_loss
    np.testing.assert_array_equal(again_grad.numpy(), first_grad)


def test_dvh_objective_refuses_an_empty_structure():
    """The host quantile of no doses raises (pyRadPlan); the device refuses the term up front."""
    from gpu_dose import DeviceObjective

    case = dvh_case()
    case.structures["empty"] = np.zeros(case.grid.shape, dtype=bool)
    case.objectives.append(("empty", MaxDVH(d=1.0, v_max=5.0)))
    with pytest.raises(IndexError):
        case.objective(np.zeros(case.grid.shape))
    with pytest.raises(ValueError, match="empty"):
        DeviceObjective(case, device="cpu")


def test_objective_rejects_kinds_it_does_not_implement():
    """Anything but the squared and DVH objectives is refused, not silently mis-evaluated."""
    from gpu_dose import DeviceObjective

    case = synthetic_case()
    case.objectives.append(("core", MeanDose(d_ref=10.0)))
    with pytest.raises(TypeError, match="MeanDose"):
        DeviceObjective(case, device="cpu")


def box_case(shape=(14, 11, 9)) -> Case:
    """Build a case on a small real grid (``ScoringGrid.rebin`` needs its densities)."""
    hu = np.random.default_rng(11).uniform(-200.0, 200.0, shape)
    grid = grid_from_hu(hu, (0.3, 0.25, 0.4), origin=(1.0, -2.0, 0.5))
    return Case(grid=grid, hu=hu, structures={}, objectives=[], iso=None)


def sparse_gradient(shape, lower, upper, seed) -> np.ndarray:
    """Build a gradient nonzero at scattered voxels spanning exactly ``[lower, upper)``."""
    rng = np.random.default_rng(seed)
    g = np.zeros(shape)
    box = tuple(slice(a, b) for a, b in zip(lower, upper, strict=True))
    g[box] = rng.normal(size=g[box].shape) * (rng.uniform(size=g[box].shape) < 0.2)
    for axis in range(3):  # pin the extent: one voxel on each face
        for end in (lower[axis], upper[axis] - 1):
            index = [lo for lo in lower]
            index[axis] = end
            g[tuple(index)] = 1.5
    return g


def test_gradient_box_follows_the_plans_box(device):
    """Extent, margin, keeping and re-growing, and the crop: as ``SegmentPlan.gradient_box``."""
    from gpu_dose import DeviceGradientBox

    case = box_case()
    shape = case.grid.shape
    stub = SimpleNamespace(case=case, box=None)
    box = DeviceGradientBox(case, device=device)
    sequence = [
        sparse_gradient(shape, (5, 4, 3), (9, 8, 6), 1),  # first box, margin clipped at 0
        sparse_gradient(shape, (3, 2, 2), (10, 9, 5), 2),  # inside the margin: kept
        sparse_gradient(shape, (0, 4, 3), (14, 7, 9), 3),  # beyond it: a new box
        sparse_gradient(shape, (6, 5, 4), (7, 6, 5), 4),  # a single voxel, inside: kept
    ]
    for g in sequence:
        ref, ref_scoring = SegmentPlan.gradient_box(stub, g)
        got, scoring = box(wp.array(g.ravel(), dtype=wp.float64, device=device))
        assert got.dtype == wp.float64
        assert got.shape == ref.shape
        assert got.is_contiguous
        np.testing.assert_array_equal(got.numpy(), ref)
        np.testing.assert_array_equal(box.box[0], stub.box[0])
        np.testing.assert_array_equal(box.box[1], stub.box[1])
        assert scoring.shape == ref_scoring.shape
        np.testing.assert_allclose(scoring.origin, ref_scoring.origin, rtol=0, atol=0)
        np.testing.assert_array_equal(scoring.voxel_mass, ref_scoring.voxel_mass)


def test_gradient_box_passes_zero_and_scored_gradients_through(device):
    """An all-zero gradient, or a case with its own dose grid, keeps the whole gradient."""
    from gpu_dose import DeviceGradientBox

    case = box_case()
    zero = np.zeros(case.grid.shape)
    got, scoring = DeviceGradientBox(case, device=device)(zero)
    assert scoring is None
    assert got.shape == case.grid.shape
    assert not np.any(got.numpy())

    scored = box_case()
    scored.scoring = SimpleNamespace(shape=scored.grid.shape)  # a stand-in dose grid
    g = sparse_gradient(scored.grid.shape, (2, 2, 2), (4, 4, 4), 5)
    got, scoring = DeviceGradientBox(scored, device=device)(g)
    assert scoring is scored.scoring
    np.testing.assert_array_equal(got.numpy(), g)
