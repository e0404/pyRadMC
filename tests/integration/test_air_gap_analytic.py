"""The ``"analytic"`` air gap: one sampled crossing from the air to the grid.

Oracles, from the crossing outwards:

- the crossing alone (:func:`pyradmc.transport.air.analytic_air_crossing`): at
  the grid face the plane offsets and slopes carry the Fermi-Eyges moments at the
  source's own scattering power of the path's mid energy, the energy is the CSDA
  inverse of the in-air mass path, a particle inside the grid or aimed past it is
  untouched and draws nothing, and one whose range ends in the air stops;
- an engine without an air gap, and one with an air gap pinned to ``"vacuum"``,
  give the same dose bit for bit: the air costs nothing unless it is crossed;
- with the crossing the books close (the energy left in the air is escaped), the
  provenance names the air and the model, a one-spot Dij equals the open-field
  run bit for bit, and reference against Warp agrees by the batched chi-squared.

A forward run resolves ``"auto"`` to the transported air (``"transport"``,
``tests/integration/test_air_gap_transport.py``) and a Dij to this model, so the
runs here name ``"analytic"`` explicitly (:data:`ANALYTIC`).

The cross-section source is the analytic one, which answers for the registry's air.
Every expectation is computed from what that source answers.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from pyradmc import ECUT_MEV
from pyradmc.backends.ref.engine import ReferenceEngine
from pyradmc.data.analytic import AnalyticCrossSections
from pyradmc.data.materials import AIR, TUNGSTEN, WATER
from pyradmc.geometry.air_gap import AirGap
from pyradmc.geometry.electron_spot import (
    GaussianElectronSpotBeamletSource,
    GaussianElectronSpotSource,
)
from pyradmc.geometry.grid import VoxelGrid
from pyradmc.physics_options import PhysicsOptions
from pyradmc.rng.host import HostRNG, uniform
from pyradmc.transport.air import analytic_air_crossing, csda_energy_after
from tests.conftest import SEED, assert_chi2_consistent_batched

ENERGY = 15.0  # MeV: about 3 cm of Fermi-Eyges offset over 100 cm of air
CENTER = (5.0, 5.0, -100.0)  # the nozzle exit: 100 cm of air before the grid at z = 0
GAP = AirGap(lower=(-20.0, -20.0, -101.0), upper=(30.0, 30.0, 11.0))
Z_BOUND = 4.0
ANALYTIC = PhysicsOptions(air_gap="analytic")


def _grid() -> VoxelGrid:
    return VoxelGrid.uniform_water(shape=(10, 10, 10), spacing=(1.0, 1.0, 1.0))


def _xs() -> AnalyticCrossSections:
    return AnalyticCrossSections(geometry_densities=((WATER, 1.0),))


def _spot() -> GaussianElectronSpotSource:
    return GaussianElectronSpotSource(energy=ENERGY, center=CENTER, sigma_u=0.2, sigma_v=0.2)


def _ref(air_gap: AirGap | None = GAP) -> ReferenceEngine:
    return ReferenceEngine(grid=_grid(), cross_sections=_xs(), rng=HostRNG(), air_gap=air_gap)


def _z_var(sample: np.ndarray, variance: float) -> float:
    return (float(np.var(sample)) - variance) / (variance * math.sqrt(2.0 / sample.size))


@pytest.fixture(scope="module")
def crossings() -> np.ndarray:
    rng, grid, xs = HostRNG(), _grid(), _xs()
    out = [
        analytic_air_crossing(
            ENERGY, *CENTER, 0.0, 0.0, 1.0, grid, GAP, xs, ECUT_MEV, rng.init_state(SEED, h)
        )
        for h in range(20_000)
    ]
    return np.array(out)


class TestCrossing:
    def test_energy_is_the_csda_inverse(self, crossings: np.ndarray) -> None:
        xs = _xs()
        e_out = crossings[0, 0]
        np.testing.assert_array_equal(crossings[:, 0], e_out)
        path = GAP.density * 100.0
        assert xs.csda_range(e_out, AIR) == pytest.approx(
            xs.csda_range(ENERGY, AIR) - path, rel=1e-9
        )
        np.testing.assert_allclose(crossings[:, 7], ENERGY - e_out, rtol=1e-12)

    def test_lands_on_the_grid_face(self, crossings: np.ndarray) -> None:
        np.testing.assert_allclose(crossings[:, 3], 0.0, atol=1e-9)

    def test_fermi_eyges_moments(self, crossings: np.ndarray) -> None:
        xs = _xs()
        e_mid = 0.5 * (ENERGY + crossings[0, 0])
        power = GAP.density * xs.scattering_power(e_mid, AIR, ECUT_MEV)
        length = 100.0
        dx = crossings[:, 1] - CENTER[0]
        slope_x = crossings[:, 4] / crossings[:, 6]
        assert abs(_z_var(slope_x, power * length / 2.0)) < Z_BOUND
        assert abs(_z_var(dx, power * length**3 / 6.0)) < Z_BOUND
        r = float(np.corrcoef(dx, slope_x)[0, 1])
        z = (math.atanh(r) - math.atanh(math.sqrt(3.0) / 2.0)) * math.sqrt(dx.size - 3)
        assert abs(z) < Z_BOUND

    def test_untouched_inside_the_grid_or_aimed_past_it(self) -> None:
        rng, grid, xs = HostRNG(), _grid(), _xs()
        for start, u in (((5.0, 5.0, 5.0), (0.0, 0.0, 1.0)), (CENTER, (0.0, 0.0, -1.0))):
            state = rng.init_state(SEED, 0)
            out = analytic_air_crossing(ENERGY, *start, *u, grid, GAP, xs, ECUT_MEV, state)
            assert out == (ENERGY, *start, *u, 0.0)
            assert uniform(state) == uniform(rng.init_state(SEED, 0))  # nothing drawn

    def test_a_short_range_stops_in_the_air(self) -> None:
        dense = AirGap(GAP.lower, GAP.upper, density=0.5)  # 50 g/cm^2 over 100 cm
        out = analytic_air_crossing(
            ENERGY,
            *CENTER,
            0.0,
            0.0,
            1.0,
            _grid(),
            dense,
            _xs(),
            ECUT_MEV,
            HostRNG().init_state(SEED, 0),
        )
        assert out[0] == 0.0 and out[7] == ENERGY

    def test_csda_inverse_round_trips(self) -> None:
        xs = _xs()
        for e in (1.0, 5.0, 15.0):
            for path in (0.01, 0.3, 1.0):
                after = csda_energy_after(xs, AIR, e, path, ECUT_MEV)
                if after > 0.0:
                    assert xs.csda_range(after, AIR) == pytest.approx(
                        xs.csda_range(e, AIR) - path, rel=1e-9
                    )


class TestEngineSetup:
    def test_a_material_the_source_lacks_is_refused(self) -> None:
        """The analytic source stops before tungsten; an air gap of it is refused."""
        tungsten_gap = AirGap(GAP.lower, GAP.upper, density=19.3, material=TUNGSTEN)
        with pytest.raises(ValueError, match="air-gap material"):
            _ref(tungsten_gap)

    def test_the_box_must_contain_the_grid(self) -> None:
        with pytest.raises(ValueError, match="does not contain"):
            _ref(AirGap(lower=(1.0, -20.0, -101.0), upper=(30.0, 30.0, 11.0)))


class TestReference:
    def test_vacuum_with_an_air_gap_is_no_air_gap_bitwise(self) -> None:
        kwargs = dict(n_histories=200, n_batches=2, seed=SEED)
        plain = _ref(None).run(_spot(), **kwargs)
        pinned = _ref().run(_spot(), physics=PhysicsOptions(air_gap="vacuum"), **kwargs)
        np.testing.assert_array_equal(plain.dose, pinned.dose)
        assert plain.energy_escaped == pinned.energy_escaped

    def test_books_close_and_provenance_names_the_air(self) -> None:
        result = _ref().run(_spot(), n_histories=200, n_batches=2, seed=SEED, physics=ANALYTIC)
        balance = result.energy_deposited + result.energy_escaped + result.energy_unscored
        assert balance == pytest.approx(result.energy_emitted, rel=1e-12)
        assert result.provenance.physics.air_gap == "analytic"
        assert "air gap" in result.provenance.summary()

    def test_the_air_widens_the_spot(self) -> None:
        """Lateral spread at the first layer: about 3 cm of Fermi-Eyges offset at 15 MeV."""
        kwargs = dict(n_histories=400, n_batches=2, seed=SEED)
        vacuum = _ref(None).run(_spot(), **kwargs).dose
        air = _ref().run(_spot(), physics=ANALYTIC, **kwargs).dose
        centre = (5, 5, 0)
        assert air[centre] < 0.5 * vacuum[centre]

    def test_one_spot_dij_equals_the_run_bitwise(self) -> None:
        engine = _ref()
        spots = GaussianElectronSpotBeamletSource(
            energies=ENERGY, centers=(CENTER,), sigma_u=0.2, sigma_v=0.2
        )
        dij = engine.run_dij(
            spots, n_histories_per_beamlet=200, n_batches=2, seed=SEED, truncation=0.0
        )
        run = engine.run(_spot(), n_histories=200, n_batches=2, seed=SEED, physics=ANALYTIC)
        np.testing.assert_array_equal(dij.column_dense(0), run.dose)
        assert dij.provenance.physics.air_gap == "analytic"


wp = pytest.importorskip("warp", reason="warp-lang optional dependency not installed")

DEVICES = ["cpu", pytest.param("cuda:0", marks=pytest.mark.gpu)]


@pytest.fixture(scope="module", params=DEVICES)
def device(request) -> str:
    if request.param.startswith("cuda") and not wp.is_cuda_available():
        pytest.skip("no CUDA device")
    return request.param


def _warp(device: str, air_gap: AirGap | None = GAP):
    from pyradmc.backends.warp.engine import WarpEngine

    return WarpEngine(grid=_grid(), cross_sections=_xs(), device=device, air_gap=air_gap)


@pytest.mark.warp
class TestWarp:
    def test_vacuum_with_an_air_gap_is_no_air_gap_bitwise(self, device: str) -> None:
        kwargs = dict(n_histories=2_000, n_batches=2, seed=SEED)
        plain = _warp(device, None).run(_spot(), **kwargs)
        pinned = _warp(device).run(_spot(), physics=PhysicsOptions(air_gap="vacuum"), **kwargs)
        np.testing.assert_array_equal(plain.dose, pinned.dose)

    def test_matches_the_reference(self, device: str) -> None:
        ref = _ref().run(_spot(), n_histories=1_600, n_batches=8, seed=SEED, physics=ANALYTIC)
        warp = _warp(device).run(
            _spot(), n_histories=16_000, n_batches=8, seed=SEED, physics=ANALYTIC
        )
        mask = (ref.dose > 0.1 * ref.dose.max()) & (ref.dose_sigma > 0) & (warp.dose_sigma > 0)
        assert np.count_nonzero(mask) > 50
        assert_chi2_consistent_batched(
            ref.dose,
            ref.dose_sigma,
            ref.n_batches,
            warp.dose,
            warp.dose_sigma,
            warp.n_batches,
            mask=mask,
        )

    def test_books_close(self, device: str) -> None:
        result = _warp(device).run(
            _spot(), n_histories=4_000, n_batches=2, seed=SEED, physics=ANALYTIC
        )
        balance = result.energy_deposited + result.energy_escaped + result.energy_unscored
        assert balance == pytest.approx(result.energy_emitted, rel=1e-4)
        assert result.provenance.physics.air_gap == "analytic"

    def test_dij_uses_the_crossing(self, device: str) -> None:
        spots = GaussianElectronSpotBeamletSource(
            energies=ENERGY, centers=(CENTER,), sigma_u=0.2, sigma_v=0.2
        )
        dij = _warp(device).run_dij(
            spots, n_histories_per_beamlet=2_000, n_batches=2, seed=SEED, truncation=0.0
        )
        run = _warp(device).run(
            _spot(), n_histories=2_000, n_batches=2, seed=SEED, physics=ANALYTIC
        )
        np.testing.assert_array_equal(dij.column_dense(0), run.dose)
