"""The contraction takes the run options that change ``run_dij``'s histories.

``run_beamlet_contraction`` promises the untruncated Dij of the same call contracted
with the voxel weights, so an option that moves a history (a physics model, the
matching-voxel rule, a step limit) must exist on both and mean the same. Pinned by
signature, so an option added to ``run_dij`` alone fails here, and by value: on each
engine the contraction equals its own Dij under every case, and each case moves the
result, so an option that was accepted and dropped fails too.
"""

from __future__ import annotations

import inspect

import numpy as np
import pytest

from pyradmc.backends.ref.engine import ReferenceEngine
from pyradmc.data.analytic import AnalyticCrossSections
from pyradmc.data.materials import WATER
from pyradmc.geometry.electron_spot import GaussianElectronSpotBeamletSource
from pyradmc.geometry.grid import VoxelGrid
from pyradmc.geometry.source import BeamletGridSource
from pyradmc.physics_options import PhysicsOptions
from pyradmc.rng.host import HostRNG
from tests.conftest import SEED

ENGINES = [
    "ref",
    pytest.param("cpu", marks=pytest.mark.warp),
    pytest.param("cuda:0", marks=[pytest.mark.warp, pytest.mark.gpu]),
]

#: ``run_dij`` parameters that act on the finished columns, which a contraction has not.
STORAGE_ONLY = {"truncation", "truncation_mode", "region_masks", "voxel_mask", "storage"}

THIN_TARGET = PhysicsOptions(
    bremsstrahlung="thin-target", pair="uniform-split", positron="moller-at-rest"
)


def _grid() -> VoxelGrid:
    return VoxelGrid.uniform_water(shape=(8, 8, 8), spacing=(0.5, 0.5, 0.5))


def _engine(name: str):
    xs = AnalyticCrossSections(geometry_densities=((WATER, 1.0),))
    if name == "ref":
        return ReferenceEngine(grid=_grid(), cross_sections=xs, rng=HostRNG())
    wp = pytest.importorskip("warp", reason="warp-lang optional dependency not installed")
    if name.startswith("cuda") and not wp.is_cuda_available():
        pytest.skip("no CUDA device")
    from pyradmc.backends.warp.engine import WarpEngine

    return WarpEngine(grid=_grid(), cross_sections=xs, device=name)


def _electrons() -> GaussianElectronSpotBeamletSource:
    return GaussianElectronSpotBeamletSource(
        energies=12.0, centers=((1.75, 2.0, -0.5), (2.25, 2.0, -0.5)), sigma_u=0.2, sigma_v=0.2
    )


def _photons() -> BeamletGridSource:
    return BeamletGridSource(
        energy=15.0, z=-0.5, x_range=(1.5, 2.5), y_range=(1.75, 2.25), n_x=2, n_y=1
    )


def _weights() -> np.ndarray:
    x, y, z = np.meshgrid(*(np.arange(n) for n in _grid().shape), indexing="ij")
    return np.sin(0.7 * x) + 0.3 * y - 0.1 * z


CASES = {
    "electrons-physics": (_electrons, dict(physics=THIN_TARGET)),
    "electrons-matching-off": (_electrons, dict(matching_voxel_tolerance=None)),
    "photons-physics": (_photons, dict(physics=THIN_TARGET)),
    "photons-matching-on": (_photons, dict(matching_voxel_tolerance=0.1)),
}


def _engine_types() -> list[type]:
    types: list[type] = [ReferenceEngine]
    try:
        from pyradmc.backends.warp.engine import WarpEngine
    except ImportError:
        return types
    return [*types, WarpEngine]


@pytest.mark.parametrize("engine_type", _engine_types())
def test_the_contraction_takes_every_transport_option_of_run_dij(engine_type: type) -> None:
    dij = inspect.signature(engine_type.run_dij).parameters
    contraction = inspect.signature(engine_type.run_beamlet_contraction).parameters
    assert set(dij) >= STORAGE_ONLY
    shared = set(dij) - STORAGE_ONLY
    assert shared <= set(contraction), sorted(shared - set(contraction))
    for name in shared:
        assert contraction[name].default == dij[name].default, name


@pytest.mark.parametrize("name", ENGINES)
@pytest.mark.parametrize("case", CASES)
def test_the_contraction_equals_its_dij_under_the_option(name: str, case: str) -> None:
    engine = _engine(name)
    make_source, options = CASES[case]
    a = _weights()
    run = dict(n_histories_per_beamlet=80 if name == "ref" else 400, n_batches=4, seed=SEED)
    dij = engine.run_dij(make_source(), truncation=0.0, **options, **run)
    result = engine.run_beamlet_contraction(make_source(), a, **options, **run)
    expected = np.array([np.sum(a * dij.column_dense(j)) for j in range(dij.n_beamlets)])
    np.testing.assert_allclose(result.values, expected, rtol=1e-9, atol=1e-14)
    assert result.energy_emitted == pytest.approx(dij.energy_emitted, rel=1e-12)
    assert result.energy_deposited == pytest.approx(dij.energy_deposited, rel=1e-12)
    assert result.provenance.physics == dij.provenance.physics
    assert result.provenance.matching_voxel_tolerance == dij.provenance.matching_voxel_tolerance
    default = engine.run_beamlet_contraction(make_source(), a, **run)
    assert np.any(default.values != result.values)
