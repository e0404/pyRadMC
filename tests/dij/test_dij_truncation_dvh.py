"""The photon Dij default (hard 1e-4) on DVH endpoints, against the former 1e-3.

AGENTS.md 2.8: a change of the truncation default ships with a test of its
dosimetric effect, on DVH endpoints. Here 1e-3 removes target dose and most of an
out-of-field OAR's mean dose, while the default 1e-4 keeps both within a stated
bound of the untruncated matrix.

Case: 6 MeV photons, a 10 x 10 lattice of 1 cm beamlets (a 10 x 10 cm field) on
16 x 16 x 20 cm of water in 1 cm voxels, 16000 histories per beamlet, unit weights.
Target: the central 6 x 6 cm, 10-16 cm deep. OAR: 13-16 cm in x (beside the field),
the central 6 cm in y, 4-16 cm deep. KERMA mode (``transport_electrons=False``, the
test instrument of AGENTS.md 2.10): the truncated tail is the photon scatter tail,
and electron transport would cost about ten times the time. The 1 cm voxels make
16000 histories converge the tail the way about 1e6 do on a 2.5 mm grid
(docs/decisions.md, "Photon Dij truncation on a clinical plan").

Truncated and untruncated matrices come from one seed on one device, so their dense
columns are bit-identical before sparsification. Each difference below is the
truncation alone, deterministic for the seed: nothing here can flake. Its size still
depends on the realization. Scan over 20 seeds (101-120) on CPU, CUDA identical on
five of them: 1e-3 moves the target mean by -1.65 to -2.09 %, D98 by -1.26 to
-2.29 %, the OAR mean by -42 to -52 %. 1e-4 moves them by -0.058 to -0.095 %, -0.041 to
-0.117 % and -2.2 to -3.8 %. The bounds below were set from that scan, before this
seed was run, with at least a factor 1.25 of margin.
"""

from __future__ import annotations

import numpy as np
import pytest

from pyradmc import DIJ_TRUNCATION_RELATIVE
from pyradmc.data.analytic import AnalyticCrossSections
from pyradmc.geometry.grid import VoxelGrid
from pyradmc.geometry.source import BeamletGridSource
from pyradmc.scoring.dij import DijResult
from tests.conftest import SEED

wp = pytest.importorskip("warp", reason="warp-lang optional dependency not installed")

pytestmark = pytest.mark.warp

DEVICES = ["cpu", pytest.param("cuda:0", marks=pytest.mark.gpu)]
FORMER_DEFAULT = 1.0e-3
N = 16_000

# Bounds, relative to the untruncated plan (see the module docstring for the scan).
FORMER_TARGET_LOSS_MIN = 1.0e-2  # 1e-3 removes at least 1 % of target mean and D98
FORMER_OAR_LOSS_MIN = 0.30  # and at least 30 % of the OAR mean
DEFAULT_TARGET_MAX = 2.5e-3  # 1e-4 keeps target mean and D98 within 0.25 %
DEFAULT_OAR_MAX = 0.06  # and the out-of-field OAR mean within 6 %


def _grid() -> VoxelGrid:
    return VoxelGrid.uniform_water(shape=(16, 16, 20), spacing=(1.0, 1.0, 1.0))


def _source() -> BeamletGridSource:
    return BeamletGridSource(
        energy=6.0, z=-1.0, x_range=(3.0, 13.0), y_range=(3.0, 13.0), n_x=10, n_y=10
    )


def _regions() -> tuple[np.ndarray, np.ndarray]:
    c = np.indices((16, 16, 20)).reshape(3, -1).T + 0.5
    target = (np.abs(c[:, 0] - 8) < 3) & (np.abs(c[:, 1] - 8) < 3) & (c[:, 2] > 10) & (c[:, 2] < 16)
    oar = (c[:, 0] > 13) & (np.abs(c[:, 1] - 8) < 3) & (c[:, 2] > 4) & (c[:, 2] < 16)
    return target, oar


@pytest.fixture(scope="module", params=DEVICES)
def plans(request) -> dict[str, np.ndarray | DijResult]:
    if request.param.startswith("cuda") and not wp.is_cuda_available():
        pytest.skip("no CUDA device")
    from pyradmc.backends.warp.engine import WarpEngine

    grid = _grid()
    xs = AnalyticCrossSections(geometry_densities=grid.max_density_by_material())
    engine = WarpEngine(grid=grid, cross_sections=xs, device=request.param)
    source = _source()
    kw = dict(n_histories_per_beamlet=N, n_batches=2, seed=SEED, transport_electrons=False)
    full = engine.run_dij(source, truncation=0.0, **kw)
    default = engine.run_dij(source, **kw)
    former = engine.run_dij(source, truncation=FORMER_DEFAULT, **kw)
    w = np.ones(source.n_beamlets)
    return {
        "default_dij": default,
        "full": full.dose_for_weights(w).ravel(),
        "default": default.dose_for_weights(w).ravel(),
        "former": former.dose_for_weights(w).ravel(),
    }


def _endpoints(dose: np.ndarray) -> dict[str, float]:
    target, oar = _regions()
    return {
        "target mean": float(dose[target].mean()),
        "target D98": float(np.percentile(dose[target], 2.0)),
        "OAR mean": float(dose[oar].mean()),
    }


def _shift(plans: dict, name: str) -> dict[str, float]:
    full, test = _endpoints(plans["full"]), _endpoints(plans[name])
    return {k: test[k] / full[k] - 1.0 for k in full}


def test_the_default_is_the_photon_default(plans: dict) -> None:
    assert plans["default_dij"].truncation == DIJ_TRUNCATION_RELATIVE == 1.0e-4


def test_the_former_default_biases_the_endpoints(plans: dict) -> None:
    """Non-vacuity: the case is one where the threshold matters."""
    shift = _shift(plans, "former")
    assert shift["target mean"] < -FORMER_TARGET_LOSS_MIN, shift
    assert shift["target D98"] < -FORMER_TARGET_LOSS_MIN, shift
    assert shift["OAR mean"] < -FORMER_OAR_LOSS_MIN, shift


def test_the_default_keeps_the_endpoints(plans: dict) -> None:
    shift = _shift(plans, "default")
    assert abs(shift["target mean"]) <= DEFAULT_TARGET_MAX, shift
    assert abs(shift["target D98"]) <= DEFAULT_TARGET_MAX, shift
    assert abs(shift["OAR mean"]) <= DEFAULT_OAR_MAX, shift


def test_truncation_only_removes_dose(plans: dict) -> None:
    assert np.all(plans["default"] <= plans["full"] + 1e-30)
    assert np.all(plans["former"] <= plans["default"] + 1e-30)
