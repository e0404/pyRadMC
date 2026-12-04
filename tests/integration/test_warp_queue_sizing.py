"""The default queue capacity holds what a VHEE shower queues, and changes no bit.

Each Warp transport launch takes a particle to the end of its track and queues every
secondary it makes, so the queues peak when a chunk's primaries have all been
transported: about 31 particles per history for a 200 MeV electron beam, against the
historic fixed capacity of 16 per history (docs/decisions.md, 2026-12-04). The default
``queue_factor=None`` sizes the capacity from the run's energy ceiling.

The capacity is scheduling, like the chunk size: each particle carries its own
random-number state and every tally is an integer atomic, so as long as nothing
overflows a run does not depend on it. Pinned here per device; cross-device
equality is not asserted (AGENTS.md 2.3).
"""

from __future__ import annotations

import numpy as np
import pytest

from pyradmc.data.analytic import AnalyticCrossSections
from pyradmc.geometry.electron_spot import GaussianElectronSpotSource
from pyradmc.geometry.grid import VoxelGrid
from pyradmc.geometry.source import PencilBeamSource
from tests.conftest import SEED

wp = pytest.importorskip("warp", reason="warp-lang optional dependency not installed")

from pyradmc.backends.warp.engine import (  # noqa: E402
    _QUEUE_MIN_HISTORIES,
    WarpEngine,
    _auto_queue_factor,
)

pytestmark = pytest.mark.warp

DEVICES = [
    "cpu",
    pytest.param("cuda:0", marks=pytest.mark.gpu),
]

ENERGY_BALANCE_RTOL = 1.0e-4  # float32 transport + 1e-9 MeV scoring quanta, as elsewhere

# 30 x 30 x 60 cm of water in 5 cm voxels: holds most of a 200 MeV shower's first
# generation, with few voxels to keep the cpu run cheap.
VHEE_GRID = VoxelGrid.uniform_water(
    shape=(6, 6, 12), spacing=(5.0, 5.0, 5.0), origin=(-15.0, -15.0, 0.0)
)
VHEE_XS = AnalyticCrossSections(geometry_densities=VHEE_GRID.max_density_by_material())
VHEE_SPOT = GaussianElectronSpotSource(200.0, (0.0, 0.0, -1.0), 0.3, 0.3)
VHEE_CHUNK = 16  # every history in one chunk; 16 * 16 slots cannot hold its peak


@pytest.fixture(scope="module", params=DEVICES)
def device(request) -> str:
    if request.param.startswith("cuda") and not wp.is_cuda_available():
        pytest.skip("no CUDA device")
    return request.param


_VHEE_HOST_TABLES: dict = {}


def _vhee(device: str, **kw) -> WarpEngine:
    engine = WarpEngine(
        grid=VHEE_GRID, cross_sections=VHEE_XS, device=device, chunk_size=VHEE_CHUNK, **kw
    )
    # The host-side tables are a function of the cross-section source and the cutoffs
    # alone, frozen once built; sharing them saves each engine the seconds-long
    # Bethe-Heitler build and changes nothing it computes.
    object.__setattr__(engine, "_table_cache", _VHEE_HOST_TABLES)
    return engine


def _run_vhee(engine: WarpEngine):
    return engine.run(VHEE_SPOT, n_histories=2 * VHEE_CHUNK, n_batches=2, seed=SEED)


def _assert_run_bit_identical(got, want) -> None:
    np.testing.assert_array_equal(got.dose, want.dose)
    np.testing.assert_array_equal(got.dose_sigma, want.dose_sigma)
    assert got.energy_emitted == want.energy_emitted
    assert got.energy_deposited == want.energy_deposited
    assert got.energy_escaped == want.energy_escaped
    assert got.energy_unscored == want.energy_unscored


class TestVheeOnDefaults:
    def test_the_historic_factor_overflows_at_200_mev(self, device: str) -> None:
        """The bug, reproduced cheaply: sixteen 200 MeV electrons in one chunk queue
        far more than 16 particles each."""
        with pytest.raises(RuntimeError, match="overflow"):
            _run_vhee(_vhee(device, queue_factor=16))

    def test_the_default_completes_and_closes_its_books(self, device: str) -> None:
        result = _run_vhee(_vhee(device))
        balance = result.energy_deposited + result.energy_escaped + result.energy_unscored
        assert balance == pytest.approx(result.energy_emitted, rel=ENERGY_BALANCE_RTOL)
        assert result.energy_deposited > 0.0


class TestCapacityIsBitInert:
    """Same seed, same chunk, different capacity: the same bits."""

    @pytest.mark.parametrize("drain_rounds", [0, 2])
    def test_6_mev_historic_auto_and_large_factors_agree(
        self, device: str, drain_rounds: int
    ) -> None:
        """At 6 MeV everything fits 16. The auto rule keeps 16 there but floors the
        capacity at ``_QUEUE_MIN_HISTORIES`` histories, so with a 64-history chunk
        the three capacities are 1024, 4096 and 4096 * 4 slots."""
        assert _auto_queue_factor(6.0) == 16 and _QUEUE_MIN_HISTORIES > 64
        grid = VoxelGrid.uniform_water(shape=(10, 10, 24), spacing=(1.0, 1.0, 1.0))
        xs = AnalyticCrossSections(geometry_densities=grid.max_density_by_material())
        pencil = PencilBeamSource(energy=6.0, position=(5.0, 5.0, -1.0), direction=(0.0, 0.0, 1.0))

        def run(**kw):
            engine = WarpEngine(
                grid=grid,
                cross_sections=xs,
                device=device,
                chunk_size=64,
                drain_rounds=drain_rounds,
                **kw,
            )
            return engine.run(
                pencil, n_histories=512, n_batches=4, seed=SEED, primary_kind="electron"
            )

        reference = run(queue_factor=16)
        _assert_run_bit_identical(run(), reference)
        _assert_run_bit_identical(run(queue_factor=64), reference)

    def test_200_mev_auto_and_explicit_factors_agree(self, device: str) -> None:
        """Where the auto factor (39) is above 16: explicit 64 and 128 hold too."""
        reference = _run_vhee(_vhee(device))
        _assert_run_bit_identical(_run_vhee(_vhee(device, queue_factor=64)), reference)
        _assert_run_bit_identical(
            _run_vhee(_vhee(device, queue_factor=128, drain_rounds=2)), reference
        )
