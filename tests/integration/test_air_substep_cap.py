"""The air's substep cap is the AirGap's ``max_substep``, honoured by both engines.

``AIR_SUBSTEP_MAX_CM`` (5 cm) is the accuracy-defining default; the maintainer made it
configurable per air gap (2026-12-04). Oracles: the default is the measured 5 cm,
non-physical values are refused, a non-default cap is in the provenance, and each
engine's transported air reads the value (a different cap draws a different number
of substeps across the air, hence a different dose at a fixed seed), while a cap no
substep reaches leaves the run bit for bit unchanged.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from pyradmc.backends.ref.engine import ReferenceEngine
from pyradmc.data.analytic import AnalyticCrossSections
from pyradmc.data.materials import WATER
from pyradmc.geometry.air_gap import AIR_SUBSTEP_MAX_CM, AirGap
from pyradmc.geometry.electron_spot import GaussianElectronSpotSource
from pyradmc.geometry.grid import VoxelGrid
from pyradmc.physics_options import PhysicsOptions
from pyradmc.rng.host import HostRNG
from tests.conftest import SEED

TRANSPORT = PhysicsOptions(air_gap="transport")
LOWER, UPPER = (-20.0, -20.0, -61.0), (30.0, 30.0, 11.0)
SPOT = GaussianElectronSpotSource(energy=15.0, center=(5.0, 5.0, -60.0), sigma_u=0.2, sigma_v=0.2)


def _grid() -> VoxelGrid:
    return VoxelGrid.uniform_water(shape=(10, 10, 10), spacing=(1.0, 1.0, 1.0))


def _xs() -> AnalyticCrossSections:
    return AnalyticCrossSections(geometry_densities=((WATER, 1.0),))


def _gap(cap: float = AIR_SUBSTEP_MAX_CM) -> AirGap:
    return AirGap(lower=LOWER, upper=UPPER, max_substep=cap)


def test_the_default_cap_is_the_measured_five_cm() -> None:
    assert AIR_SUBSTEP_MAX_CM == 5.0
    assert AirGap(lower=LOWER, upper=UPPER).max_substep == AIR_SUBSTEP_MAX_CM


@pytest.mark.parametrize("cap", [0.0, -1.0, math.nan, math.inf])
def test_a_non_physical_cap_is_refused(cap: float) -> None:
    with pytest.raises(ValueError, match="substep"):
        _gap(cap)


def test_only_a_non_default_cap_is_in_the_provenance() -> None:
    assert "substep" not in _gap().provenance
    assert "substep cap 2 cm" in _gap(2.0).provenance


def _ref_dose(cap: float) -> np.ndarray:
    engine = ReferenceEngine(grid=_grid(), cross_sections=_xs(), rng=HostRNG(), air_gap=_gap(cap))
    return engine.run(SPOT, n_histories=40, n_batches=2, seed=SEED, physics=TRANSPORT).dose


def test_the_reference_reads_the_cap() -> None:
    default = _ref_dose(AIR_SUBSTEP_MAX_CM)
    assert not np.array_equal(default, _ref_dose(1.0))


def test_a_cap_above_the_energy_limited_step_changes_nothing_on_the_reference() -> None:
    """At 15 MeV the energy fraction allows metres in air: a cap of 1e4 cm never binds."""
    np.testing.assert_array_equal(_ref_dose(1.0e4), _ref_dose(2.0e4))


@pytest.mark.warp
def test_warp_reads_the_cap() -> None:
    pytest.importorskip("warp", reason="warp-lang optional dependency not installed")
    from pyradmc.backends.warp.engine import WarpEngine

    def dose(cap: float) -> np.ndarray:
        engine = WarpEngine(grid=_grid(), cross_sections=_xs(), device="cpu", air_gap=_gap(cap))
        return engine.run(SPOT, n_histories=200, n_batches=2, seed=SEED, physics=TRANSPORT).dose

    assert not np.array_equal(dose(AIR_SUBSTEP_MAX_CM), dose(1.0))
