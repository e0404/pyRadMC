"""Electron Dij: run_dij transports the kind each beamlet primary carries.

Before this, both engines started every beamlet primary as a photon and resolved
"auto" physics for photons only. A beamlet source now declares its kinds
(``BeamletSource.particle_kinds``, ``None`` meaning photons as before), the
engines resolve physics and the energy ceiling from them, and each primary is
transported as what it is: on the reference loop through ``transport_history``,
on Warp by seeding the electron queue for charged primaries.

Oracles: a one-spot Dij column equals the open-field run of the same spot, bit
for bit, on each backend (the 1x1-lattice precedent); reference against Warp
per column by the batched chi-squared; the energy books close with a source
positron's rest mass; the positron ceiling is enforced on the Dij path.
"""

from __future__ import annotations

from typing import Any, ClassVar

import numpy as np
import pytest

from pyradmc.backends.ref.engine import ReferenceEngine
from pyradmc.data.analytic import AnalyticCrossSections
from pyradmc.geometry.electron_spot import (
    EmittanceElectronSpotBeamletSource,
    EmittanceElectronSpotSource,
)
from pyradmc.geometry.grid import VoxelGrid
from pyradmc.geometry.source import BeamletSource, Primary
from pyradmc.physics_options import PhysicsOptions
from pyradmc.rng.host import HostRNG
from pyradmc.rng.interface import RNGState
from tests.conftest import SEED, assert_chi2_consistent_batched

ENERGY = 12.0  # MeV: CSDA range ~6 cm, inside the test grid
Z0 = -1.0
SPOT = dict(sigma_u=0.4, sigma_v=0.4, divergence_u=0.01, divergence_v=0.01, correlation_u=0.3)
CENTERS = ((4.0, 4.0, Z0), (8.0, 4.0, Z0), (4.0, 10.0, Z0))
ENERGY_BALANCE_RTOL = 1.0e-4  # Warp: float32 transport + fixed-point scoring quanta


def _grid() -> VoxelGrid:
    return VoxelGrid.uniform_water(shape=(12, 14, 20), spacing=(1.0, 1.0, 0.5))


# Annihilation at rest: the only positron model a 19.8 MeV source can run on data to 20 MeV.
AT_REST = PhysicsOptions(positron="moller-at-rest")


class _AnalyticTo20MeV(AnalyticCrossSections):
    """Test instrument: the analytic source with its domain capped at 20 MeV.

    These tests need data whose domain ends just above a clinical positron source,
    so that in-flight annihilation photons cross it while ``"auto"`` stays on the
    clinical models. The analytic source itself now reaches 1 GeV.
    """

    @property
    def energy_max(self) -> float:
        return 20.0


def _xs(grid: VoxelGrid) -> AnalyticCrossSections:
    return _AnalyticTo20MeV(geometry_densities=grid.max_density_by_material())


def _spots(centers=CENTERS) -> EmittanceElectronSpotBeamletSource:
    return EmittanceElectronSpotBeamletSource(energies=ENERGY, centers=centers, **SPOT)


def _single() -> EmittanceElectronSpotSource:
    return EmittanceElectronSpotSource(energy=ENERGY, center=CENTERS[0], **SPOT)


def _ref() -> ReferenceEngine:
    grid = _grid()
    return ReferenceEngine(grid=grid, cross_sections=_xs(grid), rng=HostRNG())


class _PositronSpot(BeamletSource):
    """Test instrument: one pencil of positrons just below the analytic domain top."""

    energy: ClassVar[float] = 19.8

    @property
    def max_energy(self) -> float:
        return self.energy

    @property
    def n_beamlets(self) -> int:
        return 1

    @property
    def particle_kinds(self) -> frozenset[str]:
        return frozenset({"positron"})

    def emit(self, beamlet: int, rng_state: RNGState) -> Primary:
        return Primary(self.energy, 6.0, 7.0, Z0, 0.0, 0.0, 1.0, kind="positron")


class TestReference:
    def test_one_spot_column_equals_the_open_field_run_bitwise(self) -> None:
        """Electrons in the Dij are transported exactly as run() transports them."""
        engine = _ref()
        dij = engine.run_dij(
            _spots(CENTERS[:1]), n_histories_per_beamlet=300, n_batches=3, seed=SEED, truncation=0.0
        )
        run = engine.run(_single(), n_histories=300, n_batches=3, seed=SEED)
        np.testing.assert_array_equal(dij.column_dense(0), run.dose)
        np.testing.assert_array_equal(dij.sigma_dense(0), run.dose_sigma)
        assert dij.energy_emitted == run.energy_emitted

    def test_electron_depth_dose_stops_near_the_csda_range(self) -> None:
        """A photon-transported 'electron' would build up and pass through instead."""
        dij = _ref().run_dij(
            _spots(CENTERS[:1]), n_histories_per_beamlet=400, n_batches=4, seed=SEED, truncation=0.0
        )
        depth_dose = dij.column_dense(0).reshape(_grid().shape).sum(axis=(0, 1))
        # Voxel k spans z in [k/2, (k+1)/2) cm; CSDA range of 12 MeV in water ~6.0 cm.
        assert depth_dose[:4].min() > 0.5 * depth_dose.max()  # no photon build-up
        assert depth_dose[15:].max() < 0.05 * depth_dose.max()  # beyond 7.5 cm: brems tail only

    def test_books_close_for_a_source_positron(self) -> None:
        dij = _ref().run_dij(
            _PositronSpot(), n_histories_per_beamlet=200, n_batches=2, seed=SEED, physics=AT_REST
        )
        assert dij.energy_emitted == pytest.approx(200 * (19.8 + 2 * 0.51099895069), rel=1e-12)
        balance = dij.energy_deposited + dij.energy_escaped + dij.energy_unscored
        assert balance == pytest.approx(dij.energy_emitted, rel=1e-12)

    def test_positron_ceiling_is_enforced_on_the_dij_path(self) -> None:
        """In-flight annihilation of a 19.8 MeV positron needs data to 20.56 MeV."""
        with pytest.raises(ValueError, match="energy domain"):
            _ref().run_dij(
                _PositronSpot(),
                n_histories_per_beamlet=2,
                n_batches=2,
                seed=SEED,
                physics=PhysicsOptions(positron="bhabha-in-flight"),
            )

    def test_photon_beamlet_sources_still_default_to_photons(self) -> None:
        assert BeamletSource.particle_kinds.fget(object()) is None  # type: ignore[attr-defined]


wp = pytest.importorskip("warp", reason="warp-lang optional dependency not installed")

DEVICES = ["cpu", pytest.param("cuda:0", marks=pytest.mark.gpu)]


@pytest.fixture(scope="module", params=DEVICES)
def device(request) -> str:
    if request.param.startswith("cuda") and not wp.is_cuda_available():
        pytest.skip("no CUDA device")
    return request.param


def _warp(device: str):
    from pyradmc.backends.warp.engine import WarpEngine

    grid = _grid()
    return WarpEngine(grid=grid, cross_sections=_xs(grid), device=device)


@pytest.mark.warp
class TestWarp:
    def test_one_spot_column_equals_the_open_field_run_bitwise(self, device: str) -> None:
        engine = _warp(device)
        dij = engine.run_dij(
            _spots(CENTERS[:1]),
            n_histories_per_beamlet=2_000,
            n_batches=4,
            seed=SEED,
            truncation=0.0,
        )
        run = engine.run(_single(), n_histories=2_000, n_batches=4, seed=SEED)
        np.testing.assert_array_equal(dij.column_dense(0), run.dose)
        np.testing.assert_array_equal(dij.sigma_dense(0), run.dose_sigma)

    def test_columns_match_the_reference_dij(self, device: str) -> None:
        ref = _ref().run_dij(
            _spots(), n_histories_per_beamlet=400, n_batches=8, seed=SEED, truncation=0.0
        )
        result = _warp(device).run_dij(
            _spots(), n_histories_per_beamlet=1_600, n_batches=8, seed=SEED, truncation=0.0
        )
        for j in range(len(CENTERS)):
            ref_dose, ref_sigma = ref.column_dense(j), ref.sigma_dense(j)
            warp_dose, warp_sigma = result.column_dense(j), result.sigma_dense(j)
            mask = (ref_dose > 0.1 * ref_dose.max()) & (ref_sigma > 0.0) & (warp_sigma > 0.0)
            assert np.count_nonzero(mask) > 50, f"column {j}: mask too small"
            assert_chi2_consistent_batched(
                ref_dose,
                ref_sigma,
                ref.n_batches,
                warp_dose,
                warp_sigma,
                result.n_batches,
                mask=mask,
            )

    def test_books_close(self, device: str) -> None:
        for source, per_history in (
            (_spots(), ENERGY),
            (_PositronSpot(), 19.8 + 2 * 0.51099895069),
        ):
            dij = _warp(device).run_dij(
                source, n_histories_per_beamlet=500, n_batches=2, seed=SEED, physics=AT_REST
            )
            n = source.n_beamlets * 500
            assert dij.energy_emitted == pytest.approx(n * per_history, rel=1e-6)
            balance = dij.energy_deposited + dij.energy_escaped + dij.energy_unscored
            assert balance == pytest.approx(dij.energy_emitted, rel=ENERGY_BALANCE_RTOL)

    def test_positron_ceiling_is_enforced_on_the_dij_path(self, device: str) -> None:
        with pytest.raises(ValueError, match="energy domain"):
            _warp(device).run_dij(
                _PositronSpot(),
                n_histories_per_beamlet=2,
                n_batches=2,
                seed=SEED,
                physics=PhysicsOptions(positron="bhabha-in-flight"),
            )

    def test_an_in_kernel_sampler_must_emit_photons(self, device: str) -> None:
        """The warp_beamlet_sampler signature carries no kind: refuse rather than guess."""

        class _Declared(_PositronSpot):
            warp_beamlet_sampler: ClassVar[Any] = object()

        with pytest.raises(ValueError, match="warp_beamlet_sampler"):
            _warp(device).run_dij(
                _Declared(), n_histories_per_beamlet=2, n_batches=2, seed=SEED, physics=AT_REST
            )
