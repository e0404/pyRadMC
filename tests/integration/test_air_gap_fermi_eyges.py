"""The transported air against Fermi-Eyges, where the analytic crossing is valid.

A 15 MeV electron pencil crosses 50 cm of dry air to a thin water layer: small
angles, a homogeneous slab, a loss of a few percent. There the ``"analytic"``
crossing (Fermi-Eyges offsets, CSDA energy) is a valid model, and the transported
air must agree with it:

- the lateral variance per plane at the grid face is the Fermi-Eyges
  ``T L^3 / 6`` at the path's mid energy, with ``T`` the *unrestricted* scattering
  power: the transported loop condenses the collisions below ECUT and transports
  the hard Moller collisions above it explicitly, which together scatter as the
  whole moment. The analytic crossing takes the ECUT-restricted power (a named
  approximation, a few percent less in air), so the ratio of the two variances is
  the ratio of the two powers;
- the mean energy at the grid face is the CSDA energy after the in-air mass path.

The variance is checked under the Gaussian hinge, the instrument that isolates the
angular law (AGENTS.md 2.10): Fermi-Eyges is the Gaussian small-angle theory, and
the Goudsmit-Saunderson law's single-scattering tail makes a sample variance a
heavy-tailed estimate. The energy is checked under the shipped Goudsmit-Saunderson
configuration.

The state at the grid face is read off the reference loop's documented callbacks,
for the primary alone (a direct :func:`~pyradmc.transport.electron.electron_steps`
call, its secondaries discarded): its energy is the first ``deposit_weight`` call in
the grid's material (one per substep, at the substep's start energy and medium, the
air being another material), its position the first deposit inside the 0.01 cm
grid. Variances are tested at |z| < 4 against the sample's own fourth moment.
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
from pyradmc.physics_options import ResolvedPhysics
from pyradmc.rng.host import HostRNG
from pyradmc.transport.air import analytic_air_crossing, csda_energy_after
from pyradmc.transport.electron import electron_steps
from tests.conftest import SEED

ENERGY = 15.0
LENGTH = 50.0
N = 3_000
Z_BOUND = 4.0
GRID = VoxelGrid.uniform_water(shape=(1, 1, 1), spacing=(40.0, 40.0, 0.01), origin=(-20, -20, 0))
GAP = AirGap(lower=(-30.0, -30.0, -LENGTH - 1.0), upper=(30.0, 30.0, 0.01))
START = (0.0, 0.0, -LENGTH)


def _xs() -> AnalyticCrossSections:
    return AnalyticCrossSections(geometry_densities=((WATER, 1.0),))


def _physics(air_gap: str) -> ResolvedPhysics:
    return ResolvedPhysics("thin-target", "uniform-split", "moller-at-rest", air_gap)


def _at_the_face(msc_model: str) -> tuple[np.ndarray, np.ndarray]:
    """Return the primaries' (x, y) and energies at the grid face, transported air."""
    rng, xs = HostRNG(), _xs()
    positions, energies = [], []
    for h in range(N):
        seen: dict[str, object] = {}

        def deposit_weight(e: float, material: int, seen=seen) -> float:
            if material == WATER and "e" not in seen:
                seen["e"] = e
            return 1.0

        def deposit(x: float, y: float, z: float, amount: float, scored: float, seen=seen) -> None:
            if "x" not in seen and GRID.contains(x, y, z):
                seen["x"] = (x, y)

        electron_steps(
            False,
            ENERGY,
            1.0,
            *START,
            0.0,
            0.0,
            1.0,
            GRID,
            xs,
            rng.init_state(SEED, h),
            deposit,
            lambda particle: None,
            PCUT_MEV,
            ECUT_MEV,
            deposit_weight=deposit_weight,
            msc_model=msc_model,
            physics=_physics("transport"),
            air_gap=GAP,
        )
        if "x" in seen and "e" in seen:
            positions.append(seen["x"])
            energies.append(seen["e"])
    return np.array(positions), np.array(energies)


def _variance_z(offsets: np.ndarray, expected: float) -> tuple[float, float]:
    """Pooled per-plane variance (mean zero by symmetry) and its z against ``expected``."""
    sq = offsets.ravel() ** 2
    variance = float(np.mean(sq))
    return variance, (variance - expected) / float(np.std(sq) / math.sqrt(sq.size))


def _power(energy: float, delta_cut: float) -> float:
    return MATERIALS[AIR].density * _xs().scattering_power(energy, AIR, delta_cut)


@pytest.fixture(scope="module")
def gaussian() -> tuple[np.ndarray, np.ndarray]:
    return _at_the_face("gaussian")


@pytest.fixture(scope="module")
def shipped() -> tuple[np.ndarray, np.ndarray]:
    return _at_the_face("gs")


@pytest.fixture(scope="module")
def crossed() -> np.ndarray:
    """The analytic crossing of the same air, from the same start."""
    rng, xs = HostRNG(), _xs()
    out = [
        analytic_air_crossing(
            ENERGY, *START, 0.0, 0.0, 1.0, GRID, GAP, xs, ECUT_MEV, rng.init_state(SEED, h)
        )
        for h in range(N)
    ]
    return np.array(out)


def _e_out() -> float:
    return csda_energy_after(_xs(), AIR, ENERGY, MATERIALS[AIR].density * LENGTH, ECUT_MEV)


class TestTransportedAir:
    def test_nearly_every_primary_reaches_the_face(self, gaussian, shipped) -> None:
        assert len(gaussian[0]) > 0.99 * N
        assert len(shipped[0]) > 0.99 * N

    def test_lateral_variance_is_fermi_eyges(self, gaussian) -> None:
        positions, _ = gaussian
        e_mid = 0.5 * (ENERGY + _e_out())
        expected = _power(e_mid, ENERGY) * LENGTH**3 / 6.0  # the unrestricted moment
        _, z = _variance_z(positions, expected)
        assert abs(z) < Z_BOUND

    def test_mean_energy_is_csda(self, shipped) -> None:
        _, energies = shipped
        z = (float(np.mean(energies)) - _e_out()) / float(np.std(energies) / math.sqrt(N))
        assert abs(z) < Z_BOUND


class TestAgainstTheAnalyticCrossing:
    """Model against model: the same air, crossed in one step or transported."""

    def test_variances_differ_by_the_hard_collisions(self, gaussian, crossed) -> None:
        """Transported over analytic is the unrestricted over the ECUT-restricted power."""
        positions, _ = gaussian
        e_mid = 0.5 * (ENERGY + _e_out())
        ratio = _power(e_mid, ENERGY) / _power(e_mid, ECUT_MEV)
        sq_t = positions.ravel() ** 2
        sq_a = crossed[:, 1:3].ravel() ** 2
        # Both are estimates: each sample's own spread enters the standard error.
        se = math.hypot(
            float(np.std(sq_t)) / math.sqrt(sq_t.size),
            ratio * float(np.std(sq_a)) / math.sqrt(sq_a.size),
        )
        assert abs(float(np.mean(sq_t)) - ratio * float(np.mean(sq_a))) < Z_BOUND * se
        assert 1.0 < ratio < 1.1  # a few percent in air, as the analytic model states

    def test_mean_energies_agree(self, shipped, crossed) -> None:
        _, energies = shipped
        z = (float(np.mean(energies)) - float(crossed[0, 0])) / float(
            np.std(energies) / math.sqrt(N)
        )
        assert abs(z) < Z_BOUND
