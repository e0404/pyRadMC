"""VHEE electron beams complete on the default Warp engine, at the auto chunk size.

Regression for the queue overflow at 200 MeV (docs/decisions.md, 2026-12-04): a run
on default settings raised ``particle queue overflow`` because the queues held a fixed
16 particles per chunk history and a 200 MeV shower queues about 31. The fast tier
reproduces it with a 16-history chunk on the cpu (tests/integration/
test_warp_queue_sizing.py); this one runs what a user runs, full auto-sized chunks of
showers contained in water, where the chunk average sits on the measured peak. CUDA
only: each case is a few million histories.
"""

from __future__ import annotations

import pytest

from pyradmc.data.analytic import AnalyticCrossSections
from pyradmc.geometry.electron_spot import (
    GaussianElectronSpotBeamletSource,
    GaussianElectronSpotSource,
)
from pyradmc.geometry.grid import VoxelGrid
from tests.conftest import SEED

wp = pytest.importorskip("warp", reason="warp-lang optional dependency not installed")

pytestmark = [pytest.mark.validation, pytest.mark.warp, pytest.mark.gpu]

ENERGY_BALANCE_RTOL = 1.0e-4  # float32 transport + 1e-9 MeV scoring quanta, as elsewhere
N_CHUNKS = 3  # full auto-sized chunks per run


@pytest.fixture(scope="module", autouse=True)
def _needs_cuda() -> None:
    if not wp.is_cuda_available():
        pytest.skip("full auto-sized VHEE chunks are millions of histories; CUDA only")


def _engine():
    from pyradmc.backends.warp.engine import WarpEngine

    # 60 x 60 x 150 cm of water in 2 cm voxels: contains a 250 MeV shower's queue peak.
    grid = VoxelGrid.uniform_water(
        shape=(30, 30, 75), spacing=(2.0, 2.0, 2.0), origin=(-30.0, -30.0, 0.0)
    )
    xs = AnalyticCrossSections(geometry_densities=grid.max_density_by_material())
    return WarpEngine(grid=grid, cross_sections=xs, device="cuda:0")


def _closes(result) -> None:
    balance = result.energy_deposited + result.energy_escaped + result.energy_unscored
    assert balance == pytest.approx(result.energy_emitted, rel=ENERGY_BALANCE_RTOL)


@pytest.mark.parametrize("energy", [200.0, 250.0])
def test_a_vhee_spot_runs_on_the_default_engine(energy: float) -> None:
    from pyradmc.backends.warp.engine import _auto_queue_factor

    engine = _engine()
    chunk = engine._chunk_histories("cuda:0", _auto_queue_factor(energy))
    spot = GaussianElectronSpotSource(energy, (0.0, 0.0, -1.0), 0.3, 0.3)
    result = engine.run(spot, n_histories=N_CHUNKS * chunk, n_batches=N_CHUNKS, seed=SEED)
    _closes(result)
    engine.release_device_memory()


def test_a_vhee_dij_runs_on_the_default_engine() -> None:
    from pyradmc.backends.warp.engine import _auto_queue_factor

    engine = _engine()
    chunk = engine._chunk_histories("cuda:0", _auto_queue_factor(200.0))
    centers = [(x, y, -1.0) for x in (-2.0, 0.0, 2.0) for y in (-2.0, 0.0, 2.0)]
    spots = GaussianElectronSpotBeamletSource(200.0, centers, 0.3, 0.3)
    per_beamlet = -(-N_CHUNKS * chunk // len(centers) // 2) * 2  # even, for two batches
    dij = engine.run_dij(spots, n_histories_per_beamlet=per_beamlet, n_batches=2, seed=SEED)
    assert dij.n_beamlets == len(centers)
    engine.release_device_memory()
