"""The Dij truncation default follows the primary kinds a beamlet source starts.

Photon beamlets keep :data:`pyradmc.DIJ_TRUNCATION_RELATIVE` (1e-3). A source that
starts electrons or positrons gets :data:`pyradmc.DIJ_TRUNCATION_RELATIVE_CHARGED`
(1e-4): measured on VHEE spots, the hard cut at 1e-3 under-doses the target of a
400-spot plan by a fixed 1.1-2.1 % of the prescription at 100-250 MeV, at 1e-4 by
under 0.1 % (docs/decisions.md, "Dij size and truncation at VHEE energies";
maintainer decision 2026-12-04). An explicit ``truncation`` is used as given; a
mixed source takes the smaller threshold. The resolved value is the one recorded
on the result.
"""

from __future__ import annotations

import numpy as np
import pytest

from pyradmc import DIJ_TRUNCATION_RELATIVE, DIJ_TRUNCATION_RELATIVE_CHARGED
from pyradmc.backends.ref.engine import ReferenceEngine
from pyradmc.data.analytic import AnalyticCrossSections
from pyradmc.data.materials import WATER
from pyradmc.geometry.electron_spot import GaussianElectronSpotBeamletSource
from pyradmc.geometry.grid import VoxelGrid
from pyradmc.geometry.source import BeamletGridSource
from pyradmc.rng.host import HostRNG
from pyradmc.scoring.dij import resolve_truncation
from tests.conftest import SEED


def test_the_charged_default_is_the_measured_one() -> None:
    assert DIJ_TRUNCATION_RELATIVE == 1.0e-3
    assert DIJ_TRUNCATION_RELATIVE_CHARGED == 1.0e-4


@pytest.mark.parametrize(
    ("kinds", "expected"),
    [
        ({"photon"}, DIJ_TRUNCATION_RELATIVE),
        ({"electron"}, DIJ_TRUNCATION_RELATIVE_CHARGED),
        ({"positron"}, DIJ_TRUNCATION_RELATIVE_CHARGED),
        ({"photon", "electron"}, DIJ_TRUNCATION_RELATIVE_CHARGED),
    ],
)
def test_none_resolves_from_the_kinds(kinds: set[str], expected: float) -> None:
    assert resolve_truncation(None, frozenset(kinds)) == expected


@pytest.mark.parametrize("explicit", [0.0, 5.0e-4, 1.0e-3])
def test_an_explicit_threshold_is_used_as_given(explicit: float) -> None:
    assert resolve_truncation(explicit, frozenset({"electron"})) == explicit
    assert resolve_truncation(explicit, frozenset({"photon"})) == explicit


def test_a_negative_threshold_is_still_refused() -> None:
    with pytest.raises(ValueError, match="negative truncation"):
        resolve_truncation(-1.0, frozenset({"photon"}))


def _grid() -> VoxelGrid:
    return VoxelGrid.uniform_water(shape=(8, 8, 8), spacing=(0.5, 0.5, 0.5))


def _xs() -> AnalyticCrossSections:
    return AnalyticCrossSections(geometry_densities=((WATER, 1.0),))


def _spots() -> GaussianElectronSpotBeamletSource:
    return GaussianElectronSpotBeamletSource(
        energies=8.0, centers=((2.0, 2.0, -0.5), (2.5, 2.0, -0.5)), sigma_u=0.2, sigma_v=0.2
    )


def _photons() -> BeamletGridSource:
    return BeamletGridSource(
        energy=6.0, z=-0.5, x_range=(1.5, 2.5), y_range=(1.75, 2.25), n_x=2, n_y=1
    )


class TestReference:
    def _engine(self) -> ReferenceEngine:
        return ReferenceEngine(grid=_grid(), cross_sections=_xs(), rng=HostRNG())

    def test_electron_spots_default_to_the_charged_threshold(self) -> None:
        dij = self._engine().run_dij(_spots(), 40, 2, SEED)
        assert dij.truncation == DIJ_TRUNCATION_RELATIVE_CHARGED

    def test_photon_beamlets_keep_the_photon_threshold(self) -> None:
        dij = self._engine().run_dij(_photons(), 40, 2, SEED)
        assert dij.truncation == DIJ_TRUNCATION_RELATIVE

    def test_the_default_equals_naming_the_charged_threshold(self) -> None:
        engine = self._engine()
        default = engine.run_dij(_spots(), 40, 2, SEED)
        named = engine.run_dij(_spots(), 40, 2, SEED, truncation=DIJ_TRUNCATION_RELATIVE_CHARGED)
        np.testing.assert_array_equal(default.dose_csc().toarray(), named.dose_csc().toarray())


@pytest.mark.warp
class TestWarp:
    def _engine(self):
        pytest.importorskip("warp", reason="warp-lang optional dependency not installed")
        from pyradmc.backends.warp.engine import WarpEngine

        return WarpEngine(grid=_grid(), cross_sections=_xs(), device="cpu")

    def test_electron_spots_default_to_the_charged_threshold(self) -> None:
        dij = self._engine().run_dij(_spots(), 40, 2, SEED)
        assert dij.truncation == DIJ_TRUNCATION_RELATIVE_CHARGED

    def test_photon_beamlets_keep_the_photon_threshold(self) -> None:
        dij = self._engine().run_dij(_photons(), 40, 2, SEED)
        assert dij.truncation == DIJ_TRUNCATION_RELATIVE

    def test_the_device_result_resolves_the_same(self) -> None:
        dij = self._engine().run_dij_device(_spots(), 40, 2, SEED)
        assert dij.truncation == DIJ_TRUNCATION_RELATIVE_CHARGED
