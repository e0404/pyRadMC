"""The transported air at high statistics: converged against voxels, and at VHEE energy.

Two gates for the ``"transport"`` air-gap model, too slow for the fast tier:

- **The bath is the voxels, converged.** A 4 cm water grid inside a 10 cm box of
  water "air" against the same region of a voxelized 10 cm water grid, 2 million
  histories (CUDA), by the batched chi-squared. At the shipped substep fraction
  (0.20) the two differ by a condensed-history step-size effect: substeps in the box
  are not truncated at the 1 cm faces the voxels impose, and 10 MeV electrons give
  the bath +0.4 to +0.7 % in the deeper layers at 0.3 % per-voxel sigma, the same
  size as halving the voxels in the voxelized grid (-0.7 % in the last layer;
  measured 2026-12-04). The gate therefore runs both at the substep fraction 0.05
  (``step_energy_fraction``, the substep-resolution instrument), where that effect
  is below 0.15 % per layer and both models must agree.
- **Fermi-Eyges at VHEE energy.** A 100 MeV electron pencil through 100 cm of dry
  air on the reference loop, 20 000 primaries: the lateral variance at the grid face
  is the Fermi-Eyges value at the unrestricted scattering power under the Gaussian
  hinge instrument and under the shipped Goudsmit-Saunderson law (its own
  fourth-moment standard error), and the mean energy is the CSDA energy.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from pyradmc import ECUT_MEV, PCUT_MEV
from pyradmc.data.analytic import AnalyticCrossSections
from pyradmc.data.materials import AIR, MATERIALS, WATER
from pyradmc.geometry.air_gap import AirGap
from pyradmc.geometry.grid import VoxelGrid
from pyradmc.geometry.source import ParallelBeamSource
from pyradmc.physics_options import PhysicsOptions, ResolvedPhysics
from pyradmc.rng.host import HostRNG
from pyradmc.transport.air import csda_energy_after
from pyradmc.transport.electron import electron_steps
from tests.conftest import SEED, assert_chi2_consistent_batched

pytestmark = [pytest.mark.validation]

BATH = AirGap(lower=(-3.0, -3.0, -3.0), upper=(7.0, 7.0, 7.0), density=1.0, material=WATER)
INNER = (slice(3, 7), slice(3, 7), slice(3, 7))
CONVERGED_FRACTION = 0.05
BEAMS = {
    "electrons": (ParallelBeamSource(10.0, -1.0, (0.5, 3.5), (0.5, 3.5)), "electron"),
    "photons": (ParallelBeamSource(2.0, -3.0, (0.5, 3.5), (0.5, 3.5)), "photon"),
}


def _xs() -> AnalyticCrossSections:
    return AnalyticCrossSections(geometry_densities=((WATER, 1.0),))


@pytest.mark.warp
@pytest.mark.gpu
@pytest.mark.parametrize("beam", sorted(BEAMS))
def test_the_bath_is_the_voxels_converged(beam: str) -> None:
    wp = pytest.importorskip("warp", reason="warp-lang optional dependency not installed")
    if not wp.is_cuda_available():
        pytest.skip("no CUDA device")
    from pyradmc.backends.warp.engine import WarpEngine

    source, kind = BEAMS[beam]
    small = VoxelGrid.uniform_water(shape=(4, 4, 4), spacing=(1.0, 1.0, 1.0))
    voxels = VoxelGrid.uniform_water(
        shape=(10, 10, 10), spacing=(1.0, 1.0, 1.0), origin=(-3.0, -3.0, -3.0)
    )
    kwargs = dict(
        n_histories=2_000_000,
        n_batches=10,
        primary_kind=kind,
        step_energy_fraction=CONVERGED_FRACTION,
    )
    bath = WarpEngine(grid=small, cross_sections=_xs(), device="cuda:0", air_gap=BATH).run(
        source, seed=SEED, physics=PhysicsOptions(air_gap="transport"), **kwargs
    )
    flat = WarpEngine(grid=voxels, cross_sections=_xs(), device="cuda:0").run(
        source, seed=SEED + 1, **kwargs
    )
    inner, inner_sigma = flat.dose[INNER], flat.dose_sigma[INNER]
    mask = (bath.dose > 0.05 * bath.dose.max()) & (bath.dose_sigma > 0) & (inner_sigma > 0)
    assert np.count_nonzero(mask) > 40
    assert_chi2_consistent_batched(
        bath.dose, bath.dose_sigma, 10, inner, inner_sigma, 10, mask=mask
    )


ENERGY = 100.0
LENGTH = 100.0
N = 20_000
Z_BOUND = 4.0
FACE = VoxelGrid.uniform_water(
    shape=(1, 1, 1), spacing=(40.0, 40.0, 0.01), origin=(-20.0, -20.0, 0.0)
)
AIR_BOX = AirGap(lower=(-30.0, -30.0, -LENGTH - 1.0), upper=(30.0, 30.0, 0.01))


def _at_the_face(msc_model: str) -> tuple[np.ndarray, np.ndarray]:
    """The primaries' (x, y) and energies at the grid face; see the fast-tier twin."""
    rng, xs = HostRNG(), _xs()
    physics = ResolvedPhysics("thin-target", "uniform-split", "moller-at-rest", "transport")
    positions, energies = [], []
    for h in range(N):
        seen: dict[str, object] = {}

        def deposit_weight(e: float, material: int, seen=seen) -> float:
            if material == WATER and "e" not in seen:
                seen["e"] = e
            return 1.0

        def deposit(x: float, y: float, z: float, amount: float, scored: float, seen=seen) -> None:
            if "x" not in seen and FACE.contains(x, y, z):
                seen["x"] = (x, y)

        electron_steps(
            False,
            ENERGY,
            1.0,
            0.0,
            0.0,
            -LENGTH,
            0.0,
            0.0,
            1.0,
            FACE,
            xs,
            rng.init_state(SEED, h),
            deposit,
            lambda particle: None,
            PCUT_MEV,
            ECUT_MEV,
            deposit_weight=deposit_weight,
            msc_model=msc_model,
            physics=physics,
            air_gap=AIR_BOX,
        )
        if "x" in seen and "e" in seen:
            positions.append(seen["x"])
            energies.append(seen["e"])
    return np.array(positions), np.array(energies)


def _e_out() -> float:
    return csda_energy_after(_xs(), AIR, ENERGY, MATERIALS[AIR].density * LENGTH, ECUT_MEV)


@pytest.mark.parametrize("msc_model", ["gaussian", "gs"])
def test_vhee_pencil_through_air_is_fermi_eyges(msc_model: str) -> None:
    positions, energies = _at_the_face(msc_model)
    assert len(energies) > 0.99 * N
    e_mid = 0.5 * (ENERGY + _e_out())
    power = MATERIALS[AIR].density * _xs().scattering_power(e_mid, AIR, ENERGY)
    expected = power * LENGTH**3 / 6.0
    sq = positions.ravel() ** 2
    z = (float(np.mean(sq)) - expected) / (float(np.std(sq)) / math.sqrt(sq.size))
    assert abs(z) < Z_BOUND
    z_e = (float(np.mean(energies)) - _e_out()) / (float(np.std(energies)) / math.sqrt(N))
    assert abs(z_e) < Z_BOUND
