"""The beamlet FMO on a Warp device against scipy and the host FMO.

``python -m pytest test_gpu_fmo.py`` from ``studies/tg119``. Runs on Warp's CPU device
always and on ``cuda:0`` when present. The device Dij stores float32 values: each is the
float64 input rounded once (relative ``2**-24``); the products accumulate in float64, so
against a float64 product of the stored values they differ only by summation order.
"""

import numpy as np
import pytest
import scipy.sparse as sp
import warp as wp
from case import Case, objective_terms

from pyradmc.geometry.grid import VoxelGrid

wp.init()
DEVICES = ["cpu", pytest.param("cuda:0", marks=pytest.mark.skipif(
    not wp.is_cuda_available(), reason="no CUDA device"))]  # fmt: skip


@pytest.fixture(params=DEVICES)
def device(request):
    """Each Warp device the test runs on."""
    return request.param


def _dij(rng, n_vox=600, n_beam=90, density=0.05) -> sp.csc_matrix:
    """Non-negative float32 CSC with some empty rows and columns, as a beamlet Dij."""
    m = sp.random(n_vox, n_beam, density=density, format="csc", random_state=rng, dtype=np.float64)
    m.data = rng.uniform(0.0, 2.0, m.nnz)
    m = m.tolil()
    m[:7, :] = 0.0  # voxels no beamlet reaches
    m[:, 3] = 0.0  # a beamlet that misses the grid
    m = m.tocsc().astype(np.float32)
    m.sort_indices()
    return m


def _bound(dij, x):
    return 64 * 2.0**-53 * (abs(dij).astype(np.float64) @ np.abs(x))


def test_products_are_scipys_of_the_stored_values(device):
    """``D x`` and ``D^T g`` of the stored float32 values, to float64 summation order."""
    from gpu_fmo import DeviceDij

    rng = np.random.default_rng(0)
    dij = _dij(rng)
    on = DeviceDij(dij, device)
    x, g = rng.uniform(0.0, 3.0, dij.shape[1]), rng.normal(size=dij.shape[0])
    stored = dij.astype(np.float64)
    assert np.all(np.abs(on.dot(x).numpy() - stored @ x) <= _bound(dij, x))
    assert np.all(np.abs(on.rdot(g) - stored.T @ g) <= _bound(dij.T, g))


def test_blocks_change_no_bit(device):
    """Splitting rows and columns into blocks (the 2 GiB limit) leaves every result as it was."""
    from gpu_fmo import DeviceDij

    rng = np.random.default_rng(1)
    dij = _dij(rng)
    x, g = rng.uniform(0.0, 3.0, dij.shape[1]), rng.normal(size=dij.shape[0])
    whole, blocked = DeviceDij(dij, device), DeviceDij(dij, device, max_values=300)
    assert len(blocked.row_blocks) > 3 and len(blocked.column_blocks) > 3
    np.testing.assert_array_equal(whole.dot(x).numpy(), blocked.dot(x).numpy())
    np.testing.assert_array_equal(whole.rdot(g), blocked.rdot(g))
    np.testing.assert_array_equal(whole.rdot(g), whole.rdot(g))  # run to run


def _case(n_vox: int) -> Case:
    grid = VoxelGrid.uniform_water(shape=(n_vox, 1, 1), spacing=(1.0, 1.0, 1.0))
    target = np.zeros((n_vox, 1, 1), dtype=bool)
    target[100:200] = True
    organ = np.zeros_like(target)
    organ[200:300] = True
    structures = {"Target": target, "Organ": organ, "BODY": np.ones_like(target)}
    spec = (("Target", "SquaredUnderdosing", 60.0, 5000.0),
            ("Target", "SquaredOverdosing", 63.0, 2000.0),
            ("Organ", "SquaredOverdosing", 10.0, 300.0),
            ("BODY", "SquaredOverdosing", 30.0, 100.0))  # fmt: skip
    return Case(grid=grid, hu=np.zeros(grid.shape), structures=structures, iso=np.zeros(3),
                objectives=objective_terms(spec, structures), target="Target",
                prescription=60.0)  # fmt: skip


def test_device_fmo_takes_dvh_rows(device):
    """MinDVH / MaxDVH rows run on the device; the loss it reports is the host's at its x.

    The DVH objectives are not convex, so the two solvers' paths are not compared; what
    is checked is that the device objective inside the FMO is ``Case.objective``.
    """
    from gpu_fmo import fmo_device

    rng = np.random.default_rng(3)
    dij = _dij(rng, density=0.2)
    case = _case(dij.shape[0])
    spec = (("Target", "MinDVH", 60.0, 95.0, 5000.0),
            ("Target", "MaxDVH", 64.0, 5.0, 2000.0),
            ("Organ", "MaxDVH", 10.0, 30.0, 300.0),
            ("BODY", "SquaredOverdosing", 30.0, 100.0))  # fmt: skip
    case.objectives = objective_terms(spec, case.structures)
    on = fmo_device(case, dij, device, max_iter=30)
    host_loss, _ = case.objective((dij.astype(np.float64) @ on.x).reshape(case.grid.shape))
    assert on.fun == pytest.approx(host_loss, rel=1e-9)
    n = dij.shape[1]
    x0 = np.full(n, case.prescription / (dij.astype(np.float64) @ np.ones(n))[100:200].mean())
    assert on.fun < case.objective((dij.astype(np.float64) @ x0).reshape(case.grid.shape))[0]


def test_device_fmo_reaches_the_host_fmos_optimum(device):
    """Same start, bounds and solver as ``fmo.fmo``: the same convex optimum."""
    import fmo
    from gpu_fmo import fmo_device

    rng = np.random.default_rng(2)
    dij = _dij(rng, density=0.2)
    case = _case(dij.shape[0])
    host = fmo.fmo(case, dij.astype(np.float64), max_iter=300)
    on = fmo_device(case, dij, device, max_iter=300)
    assert on.success and host.success
    assert on.fun == pytest.approx(host.fun, rel=1e-6)
    assert np.all(on.x >= 0.0)
