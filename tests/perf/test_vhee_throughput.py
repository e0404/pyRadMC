"""VHEE electron-spot throughput. Alerts, not pass/fail — with one floor.

The workload of the VHEE performance record (docs/decisions.md, 2026-12-04): a
Gaussian electron spot (sigma 3 mm) into a 60 x 60 x 150 cm water phantom in 1 cm
voxels that contains the shower, analytic cross-sections, shipped defaults (the
auto chunk and the auto queue factor). The spot sources have no in-kernel
generator, so these runs take the host pre-sampling route, whose overlap with the
device these benchmarks defend: ``run`` at 50 and 200 MeV, and a nine-spot
``run_dij`` at 200 MeV. Recorded via pytest-benchmark (``pytest -m perf
--benchmark-only``); regressions surface as baseline drift.

Measured at adoption on an RTX A6000 (84 SMs, auto chunk 688,128), 1e6 histories,
medians (in brackets: 2604af9, before the overlap and the faster sampler):

=====================  =======  ===========  ======  =========
case                   wall     histories/s  MeV/s   (before)
=====================  =======  ===========  ======  =========
run, 50 MeV            216 ms   4.6e6        2.3e8   (482 ms)
run, 200 MeV           668 ms   1.5e6        3.0e8   (911 ms)
run_dij, 9 x 200 MeV   552 ms   1.8e6        3.6e8   (1057 ms)
cpu run, 200 MeV       540 ms   2000 histories, toy statistics
=====================  =======  ===========  ======  =========

For comparison, the 6 MeV photon field of ``test_warp_throughput.py`` ran at about
4e7 histories/s, 2.4e8 MeV/s, on the same card.

The hard floor is the catastrophic one the open-field benchmark carries, scaled to
the energy transported: 5e7 MeV per second, about a fifth of the slowest case at
adoption. Tripping it means the route is structurally broken, not merely slow.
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

pytestmark = [pytest.mark.perf, pytest.mark.warp]

FLOOR_MEV_PER_S = 5.0e7
N = 1_000_000
CENTRE = (30.0, 30.0, -1.0)


def _engine(device: str):
    """Engine at shipped defaults: chunk size and queue factor auto-size (see
    ``tests/perf/test_dij_throughput.py`` on why the benchmark must not pin them)."""
    from pyradmc.backends.warp.engine import WarpEngine

    grid = VoxelGrid.uniform_water(shape=(60, 60, 150), spacing=(1.0, 1.0, 1.0))
    xs = AnalyticCrossSections(geometry_densities=grid.max_density_by_material())
    return WarpEngine(grid=grid, cross_sections=xs, device=device)


def _floor(benchmark, energy: float) -> None:
    if benchmark.stats is None:
        pytest.skip("benchmarking disabled; the throughput floor needs timing data")
    rate = N * energy / benchmark.stats["mean"]
    assert rate >= FLOOR_MEV_PER_S, f"{rate:.3e} MeV/s is below the VHEE floor"


@pytest.mark.gpu
@pytest.mark.parametrize("energy", [50.0, 200.0])
def test_cuda_spot_run(benchmark, energy: float) -> None:
    if not wp.is_cuda_available():
        pytest.skip("no CUDA device")
    engine = _engine("cuda:0")
    spot = GaussianElectronSpotSource(energy, CENTRE, 0.3, 0.3)
    engine.run(spot, n_histories=N, n_batches=10, seed=SEED)  # compile, warm, adapt
    benchmark.pedantic(
        lambda: engine.run(spot, n_histories=N, n_batches=10, seed=SEED), rounds=5, iterations=1
    )
    _floor(benchmark, energy)
    engine.release_device_memory()


@pytest.mark.gpu
def test_cuda_spot_dij(benchmark) -> None:
    if not wp.is_cuda_available():
        pytest.skip("no CUDA device")
    engine = _engine("cuda:0")
    centers = [(CENTRE[0] + a, CENTRE[1] + b, CENTRE[2]) for a in (-1, 0, 1) for b in (-1, 0, 1)]
    spots = GaussianElectronSpotBeamletSource(200.0, centers, 0.3, 0.3)
    per = 111_112  # nine spots, 1e6 histories, eight batches
    engine.run_dij(spots, n_histories_per_beamlet=per, n_batches=8, seed=SEED)  # warm
    benchmark.pedantic(
        lambda: engine.run_dij(spots, n_histories_per_beamlet=per, n_batches=8, seed=SEED),
        rounds=3,
        iterations=1,
    )
    _floor(benchmark, 200.0)
    engine.release_device_memory()


def test_warp_cpu_spot_run(benchmark) -> None:
    """CPU baseline for regression tracking; no threshold, toy statistics."""
    engine = _engine("cpu")
    spot = GaussianElectronSpotSource(200.0, CENTRE, 0.3, 0.3)
    engine.run(spot, n_histories=200, n_batches=2, seed=SEED)  # compile + warm
    benchmark.pedantic(
        lambda: engine.run(spot, n_histories=2_000, n_batches=4, seed=SEED),
        rounds=3,
        iterations=1,
    )
