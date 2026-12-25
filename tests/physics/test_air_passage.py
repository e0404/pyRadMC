"""The analytic air passage: Fermi-Eyges offsets and the geometry of the crossing.

The ``"analytic"`` air-gap model replaces the transport of a charged particle
through the air between an emission plane and the grid by one sampled crossing
(:mod:`pyradmc.physics.air`). ``T`` is the linear scattering power as the
cross-section sources define it, the growth of the *polar* angle's mean square,
``d<theta^2>/ds`` (the transport loop's hinge draws ``theta^2`` with mean
``T s``). Each projected plane carries half of it, so per plane the Fermi-Eyges
solution for a homogeneous slab of length ``L`` gives a bivariate normal with

    var(slope) = T L / 2,  cov(offset, slope) = T L^2 / 4,  var(offset) = T L^3 / 6

(Eyges, Phys. Rev. 74, 1534 (1948), doi:10.1103/PhysRev.74.1534; ICRU Report 35,
the projected moments A0, A1, A2), and the two planes together give the polar
``<theta^2> = T L``. The planes are independent, and the crossing consumes
exactly four uniforms. Moments are checked at the fixed seed with |z| < 4
(AGENTS.md 2.4).
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from pyradmc.physics.air import air_passage, sample_fermi_eyges_plane
from pyradmc.physics.direction import perpendicular_frame
from pyradmc.rng.host import HostRNG, uniform
from tests.conftest import SEED

T_PER_CM = 2.0e-6  # rad^2/cm: air at ~100 MeV, order of magnitude
LENGTH = 80.0  # cm
N = 100_000
Z_BOUND = 4.0


def _z_var(sample: np.ndarray, variance: float) -> float:
    """z-score of a sample variance against its normal-theory standard error."""
    return (float(np.var(sample)) - variance) / (variance * math.sqrt(2.0 / sample.size))


@pytest.fixture(scope="module")
def plane_samples() -> tuple[np.ndarray, np.ndarray]:
    rng = HostRNG()
    pairs = [sample_fermi_eyges_plane(T_PER_CM, LENGTH, rng.init_state(SEED, h)) for h in range(N)]
    arr = np.array(pairs)
    return arr[:, 0], arr[:, 1]


class TestFermiEyges:
    def test_slope_variance(self, plane_samples) -> None:
        _, slope = plane_samples
        assert abs(_z_var(slope, T_PER_CM * LENGTH / 2.0)) < Z_BOUND

    def test_polar_mean_square_is_the_scattering_power_times_the_path(self) -> None:
        """Two planes make the polar angle: <theta^2> = T L, the hinge's own law."""
        rng = HostRNG()
        theta2 = np.array(
            [
                sample_fermi_eyges_plane(T_PER_CM, LENGTH, state)[1] ** 2
                + sample_fermi_eyges_plane(T_PER_CM, LENGTH, state)[1] ** 2
                for state in (rng.init_state(SEED, h) for h in range(N))
            ]
        )
        expected = T_PER_CM * LENGTH  # theta^2 is exponential: sd equals the mean
        z = (float(np.mean(theta2)) - expected) / (expected / math.sqrt(N))
        assert abs(z) < Z_BOUND

    def test_offset_variance(self, plane_samples) -> None:
        offset, _ = plane_samples
        assert abs(_z_var(offset, T_PER_CM * LENGTH**3 / 6.0)) < Z_BOUND

    def test_offset_slope_correlation(self, plane_samples) -> None:
        """rho = (T L^2 / 4) / sqrt(T L / 2 * T L^3 / 6) = sqrt(3) / 2, at any T and L."""
        offset, slope = plane_samples
        r = float(np.corrcoef(offset, slope)[0, 1])
        z = (math.atanh(r) - math.atanh(math.sqrt(3.0) / 2.0)) * math.sqrt(N - 3)
        assert abs(z) < Z_BOUND

    def test_means_are_zero(self, plane_samples) -> None:
        offset, slope = plane_samples
        assert abs(float(np.mean(slope))) < Z_BOUND * math.sqrt(T_PER_CM * LENGTH / 2 / N)
        assert abs(float(np.mean(offset))) < Z_BOUND * math.sqrt(T_PER_CM * LENGTH**3 / 6 / N)

    def test_consumes_two_uniforms_per_plane(self) -> None:
        rng = HostRNG()
        state = rng.init_state(SEED, 3)
        sample_fermi_eyges_plane(T_PER_CM, LENGTH, state)
        after = uniform(state)
        reference = rng.init_state(SEED, 3)
        uniform(reference)
        uniform(reference)
        assert after == uniform(reference)

    def test_zero_length_or_power_is_no_deflection(self) -> None:
        rng = HostRNG()
        assert sample_fermi_eyges_plane(0.0, LENGTH, rng.init_state(SEED, 0)) == (0.0, 0.0)
        assert sample_fermi_eyges_plane(T_PER_CM, 0.0, rng.init_state(SEED, 0)) == (0.0, 0.0)


class TestFrame:
    @pytest.mark.parametrize(
        "u",
        [(0.0, 0.0, 1.0), (0.0, 0.0, -1.0), (1.0, 0.0, 0.0), (0.3, -0.4, math.sqrt(0.75))],
    )
    def test_frame_is_orthonormal_and_right_handed(self, u) -> None:
        e1x, e1y, e1z, e2x, e2y, e2z = perpendicular_frame(*u)
        e1, e2, w = np.array([e1x, e1y, e1z]), np.array([e2x, e2y, e2z]), np.array(u)
        np.testing.assert_allclose([e1 @ e1, e2 @ e2], 1.0, atol=1e-12)
        np.testing.assert_allclose([e1 @ w, e2 @ w, e1 @ e2], 0.0, atol=1e-12)
        np.testing.assert_allclose(np.cross(w, e1), e2, atol=1e-12)


class TestPassage:
    def test_no_deflection_is_a_straight_drift(self) -> None:
        out = air_passage(1.0, 2.0, -50.0, 0.0, 0.0, 1.0, 40.0, 0.0, 0.0, 0.0, 0.0)
        assert out == (1.0, 2.0, -10.0, 0.0, 0.0, 1.0)

    def test_offsets_and_slopes_act_in_the_frame(self) -> None:
        u = (0.0, 0.0, 1.0)
        e1x, e1y, e1z, e2x, e2y, e2z = perpendicular_frame(*u)
        x, y, z, ux, uy, uz = air_passage(0.0, 0.0, 0.0, *u, 10.0, 0.1, 0.02, -0.2, 0.01)
        np.testing.assert_allclose(
            [x, y, z],
            np.array([0.0, 0.0, 10.0])
            + 0.1 * np.array([e1x, e1y, e1z])
            - 0.2 * np.array([e2x, e2y, e2z]),
            atol=1e-12,
        )
        d = np.array(u) + 0.02 * np.array([e1x, e1y, e1z]) + 0.01 * np.array([e2x, e2y, e2z])
        np.testing.assert_allclose([ux, uy, uz], d / np.linalg.norm(d), atol=1e-12)
