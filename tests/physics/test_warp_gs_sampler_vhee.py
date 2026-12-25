r"""The GS grid sampler at VHEE screening, compiled under Warp, against the host.

The planar nodes of the VHEE screening range carry a nonzero widest-bin parameter,
and the sampler then draws its widest bin from a truncated Rutherford law
(:func:`pyradmc.data.goudsmit_saunderson.gs_widest_bin_tail`). That branch is
taken by one draw in 512, so the comparison here resolves the tail: device draws
against host draws from the same float64 grid, chi-squared over bins that put six
of ten edges inside the widest 1 % (AGENTS.md 2.3: statistical equivalence across
targets, never bitwise). The window is two ``eta`` columns around 200 MeV water
and ``<theta^2>`` from 2e-6 to 2e-4, ``Lambda`` of about 50 to 5000.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import stats

from tests.conftest import SEED

wp = pytest.importorskip("warp", reason="warp-lang optional dependency not installed")

from pyradmc.data.goudsmit_saunderson import build_gs_grid  # noqa: E402

pytestmark = pytest.mark.warp

DEVICES = [
    "cpu",
    pytest.param("cuda:0", marks=pytest.mark.gpu),
]

N = 200_000
LOG_ETA = -21.48  # off-node; eta ~ 4.7e-10, water at 200 MeV
THETA2_MIN = 2.0e-6
THETA2 = (2.5e-6, 8.0e-5)  # Lambda ~ 65 and ~ 2100 at this screening
QUANTILES = (0.0, 0.5, 0.9, 0.99, 0.996, 0.998, 0.999, 0.9995, 0.9998, 1.0)


@pytest.fixture(scope="module")
def grid():
    return build_gs_grid(LOG_ETA, LOG_ETA, 2.0e-4, theta2_min=THETA2_MIN)


def test_window_is_planar(grid) -> None:
    """Every node of the window carries the widest-bin law the device must apply."""
    assert np.all(grid.values[:, :, grid.n_u] > 0.0)


@pytest.fixture(scope="module", params=DEVICES)
def device_draws(request, grid):
    device = request.param
    if device.startswith("cuda") and not wp.is_cuda_available():
        pytest.skip("no CUDA device")

    from pyradmc.backends.warp.physics import warp_physics
    from pyradmc.rng.warp_shim import WarpRNGState, init_slot

    p = warp_physics()
    gs_grid = p.sample_gs_cos_theta_grid
    n_eta, n_theta2 = grid.values.shape[:2]

    @wp.kernel
    def sample_gs(
        seed: int,
        values: wp.array3d(dtype=float),
        ix0: int,
        iy0: int,
        n_eta_k: int,
        n_theta2_k: int,
        n_u_k: int,
        fx: float,
        fy_a: float,
        fy_b: float,
        theta2_a: float,
        theta2_b: float,
        slots: wp.array(dtype=wp.uint32),
        out: wp.array2d(dtype=float),
    ):
        tid = wp.tid()
        slots[tid] = init_slot(seed, tid)
        state = WarpRNGState()
        state.slots = slots
        state.idx = tid
        out[tid, 0] = gs_grid(
            values, ix0, iy0, n_eta_k, n_theta2_k, n_u_k, fx, fy_a, theta2_a, state
        )
        out[tid, 1] = gs_grid(
            values, ix0, iy0, n_eta_k, n_theta2_k, n_u_k, fx, fy_b, theta2_b, state
        )

    values32 = wp.array(grid.values.astype(np.float32), dtype=float, device=device)
    slots = wp.zeros(N, dtype=wp.uint32, device=device)
    out = wp.zeros((N, 2), dtype=float, device=device)
    wp.launch(
        sample_gs,
        dim=N,
        inputs=[
            SEED,
            values32,
            grid.ix0,
            grid.iy0,
            n_eta,
            n_theta2,
            grid.n_u,
            float(LOG_ETA * grid.bins_per_log),
            float(math.log(THETA2[0]) * grid.bins_per_log),
            float(math.log(THETA2[1]) * grid.bins_per_log),
            THETA2[0],
            THETA2[1],
            slots,
        ],
        outputs=[out],
        device=device,
    )
    wp.synchronize_device(device)
    return out.numpy()


@pytest.mark.parametrize("column", [0, 1])
def test_device_tail_matches_host(grid, device_draws: np.ndarray, column: int) -> None:
    from pyradmc.physics.gs import sample_gs_cos_theta_grid

    theta2 = THETA2[column]
    rng = np.random.default_rng(SEED + 1)
    fx = LOG_ETA * grid.bins_per_log
    fy = math.log(theta2) * grid.bins_per_log
    host = np.array(
        [
            sample_gs_cos_theta_grid(
                grid.values,
                grid.ix0,
                grid.iy0,
                grid.values.shape[0],
                grid.values.shape[1],
                grid.n_u,
                fx,
                fy,
                theta2,
                rng,
            )
            for _ in range(N)
        ]
    )
    # float32 on the device: compare 1 - cos as the device rounds it.
    device = 1.0 - device_draws[:, column].astype(np.float64)
    host_y = 1.0 - host.astype(np.float32).astype(np.float64)

    edges = np.quantile(host_y, QUANTILES)
    edges[0], edges[-1] = -1.0, 3.0
    obs, _ = np.histogram(device, bins=edges)
    exp, _ = np.histogram(host_y, bins=edges)
    chi2 = float(np.sum((obs - exp) ** 2 / (obs + exp)))
    p = float(stats.chi2.sf(chi2, len(obs) - 1))
    assert p > 0.001, f"device vs host VHEE GS draws: chi2={chi2:.1f} p={p:.2e} obs={obs} exp={exp}"

    # The anchor survives the device and the tail branch.
    expected = float(-np.expm1(-0.5 * theta2))
    sem = float(np.std(device)) / math.sqrt(N)
    assert abs(float(np.mean(device)) - expected) < 4.0 * sem + 1.0e-3 * expected
