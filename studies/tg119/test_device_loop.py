"""The DAO loop on the device (``optimize(..., device=True)``) against the host loop.

A stand-in plan with fixed random matrices replaces the engine: a full forward run, step
columns two per segment, and a tip contraction. Both loops see the same numbers, so their
trajectories differ only by the device path's float32 segment doses and the projection's
solver tolerance (both set tight here).
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import scipy.sparse as sp
from case import TIP_LIMIT, Case
from plan import LeafProjection, optimize

from pyradmc.geometry.grid import VoxelGrid

wp = pytest.importorskip("warp")
if not wp.is_cuda_available():
    pytest.skip("the device loop's projection runs on CUDA", allow_module_level=True)

from gpu_projection import DeviceLeafProjection  # noqa: E402

N_SEG, N_PAIRS, SHAPE = 6, 3, (8, 7, 5)
N_VOX = int(np.prod(SHAPE))


def _case(dvh: bool = False) -> Case:
    from pyRadPlan.optimization.objectives import (
        MaxDVH,
        MinDVH,
        SquaredDeviation,
        SquaredOverdosing,
    )

    grid = VoxelGrid.uniform_water(shape=SHAPE, spacing=(1.0, 1.0, 1.0))
    target = np.zeros(SHAPE, dtype=bool)
    target[2:6, 2:5, 1:4] = True
    body = np.ones(SHAPE, dtype=bool) & ~target
    body[0, :, :] = False  # an untouched rim: the gradient box is smaller than the grid
    objectives = [("Target", SquaredDeviation(d_ref=2.0, priority=100.0)),
                  ("BODY", SquaredOverdosing(d_max=0.5, priority=10.0))]  # fmt: skip
    if dvh:
        objectives += [("Target", MinDVH(d=2.2, v_min=90.0, priority=300.0)),
                       ("BODY", MaxDVH(d=0.3, v_max=40.0, priority=30.0))]  # fmt: skip
    return Case(grid=grid, hu=np.zeros(SHAPE), structures={"Target": target, "BODY": body},
                objectives=objectives, iso=np.zeros(3))  # fmt: skip


class FakePlan:
    """The engine-facing part of ``SegmentPlan``, from fixed random matrices."""

    def __init__(self, case: Case) -> None:
        rng = np.random.default_rng(7)
        self.case, self.unit, self.seed = case, 1.0, 1
        self.engine = SimpleNamespace(device="cuda:0")
        self.full = sp.random(N_VOX, N_SEG, density=0.6, random_state=rng, format="csc")
        self.edges = rng.normal(size=(N_VOX, N_SEG * N_PAIRS * 2)) * 1e-3
        self.calls = 0

    @property
    def n_segments(self) -> int:
        """Number of segments."""
        return N_SEG

    def set_tips(self, tips) -> None:
        """No apertures to move: the matrices are fixed."""
        pass

    def segment_doses(self, n: int) -> sp.csc_matrix:
        """Return the full forward run on the host."""
        return self.full.copy()

    def _columns(self) -> sp.csc_matrix:
        self.calls += 1
        rng = np.random.default_rng(100 + self.calls)
        return sp.random(N_VOX, 2 * N_SEG, density=0.2, random_state=rng, format="csc") * 0.05

    def step_doses(self, old, new, n: int) -> sp.csc_matrix:
        """Return the next step columns, paired into segments, on the host."""
        columns = self._columns()
        return (columns[:, ::2] - columns[:, 1::2]).tocsc()

    def tip_gradient(self, weights, grad_dose, n: int) -> np.ndarray:
        """Return the tip contraction of the whole gradient."""
        values = self.edges.T @ grad_dose.ravel()
        return weights[:, None, None] * values.reshape(N_SEG, N_PAIRS, 2)

    @staticmethod
    def _device(m: sp.csc_matrix):
        return SimpleNamespace(**{k: wp.array(v, dtype=t, device="cuda:0") for k, v, t in (
            ("indptr", m.indptr.astype(np.int64), wp.int64),
            ("indices", m.indices.astype(np.int64), wp.int64),
            ("dose", m.data.astype(np.float64), wp.float64))})  # fmt: skip

    def segment_doses_device(self, n: int):
        """Return the full forward run on the device."""
        return self._device(self.full)

    def step_doses_device(self, old, new, n: int):
        """Return the next step columns, unpaired, on the device."""
        columns = self._columns()
        columns.sort_indices()
        return self._device(columns)

    def contract(self, weights, voxel_weights, scoring, n: int) -> np.ndarray:
        """Return the tip contraction of a gradient cropped to ``scoring``."""
        crop = voxel_weights.numpy() if isinstance(voxel_weights, wp.array) else voxel_weights
        grid = self.case.grid
        low = np.rint((np.asarray(scoring.origin) - grid.origin) / grid.spacing).astype(int)
        full = np.zeros(SHAPE)
        full[tuple(slice(a, a + s) for a, s in zip(low, crop.shape, strict=True))] = crop
        return self.tip_gradient(weights, full, n)


def _run(device: bool, dvh: bool = False):
    case = _case(dvh)
    tips = np.zeros((N_SEG, N_PAIRS, 2))
    tips[..., 0], tips[..., 1] = -1.0, 1.0
    projection = (DeviceLeafProjection if device else LeafProjection)(
        N_SEG, 0.5, tol=1e-9, limit=TIP_LIMIT
    )
    return optimize(FakePlan(case), tips, np.full(N_SEG, 1.0), 1e9, lambda k: (1000, 100), 0.03,
                    projection, max_iterations=8, log_every=1000,
                    dose_steps={"histories": 10, "refresh": 0}, device=device)  # fmt: skip


def test_device_loop_follows_the_host_loop():
    """Losses, weights and tips agree over eight carried iterations."""
    host_tips, host_weights, host_log = _run(device=False)
    dev_tips, dev_weights, dev_log = _run(device=True)
    np.testing.assert_allclose(dev_log[:, 0], host_log[:, 0], rtol=1e-5)
    np.testing.assert_allclose(dev_weights, host_weights, rtol=1e-5)
    np.testing.assert_allclose(dev_tips, host_tips, atol=1e-5)
    assert np.any(host_tips != 0.0) and not np.allclose(host_log[0, 0], host_log[-1, 0])


def test_device_loop_follows_the_host_loop_with_dvh_terms():
    """MinDVH and MaxDVH terms next to the squared ones: the same eight iterations."""
    host_tips, host_weights, host_log = _run(device=False, dvh=True)
    dev_tips, dev_weights, dev_log = _run(device=True, dvh=True)
    np.testing.assert_allclose(dev_log[:, 0], host_log[:, 0], rtol=1e-5)
    np.testing.assert_allclose(dev_weights, host_weights, rtol=1e-5)
    np.testing.assert_allclose(dev_tips, host_tips, atol=1e-5)
    plain = _run(device=False)[2]
    assert host_log[0, 0] > plain[0, 0] * (1.0 + 1e-3)  # the DVH terms take part at the start


def test_device_loop_refuses_what_it_does_not_carry():
    """Without dose steps there is nothing for the device to carry."""
    case = _case()
    with pytest.raises(ValueError, match="device"):
        optimize(FakePlan(case), np.zeros((N_SEG, N_PAIRS, 2)), np.ones(N_SEG), 1.0,
                 lambda k: (1000, 100), 0.03, LeafProjection(N_SEG, 0.5), device=True)  # fmt: skip
