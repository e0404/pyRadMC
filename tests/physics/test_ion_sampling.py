"""Ion sampling routines: conservation laws, and moments against their own data."""

from __future__ import annotations

import math

import numpy as np
import pytest

from pyradmc.data.ions import PROTON, AnalyticIonData, build_ion_tables
from pyradmc.data.materials import WATER
from pyradmc.geometry.grid import VoxelGrid
from pyradmc.physics.ion import (
    nucleus_elastic,
    proton_proton_elastic,
    sample_energy_loss,
    sample_exponential_cosine,
    sample_hard_deflection,
    sample_soft_deflection,
)
from pyradmc.rng.host import HostRNG
from pyradmc.transport.ion import transport_ion_history
from tests.conftest import SEED

N = 40_000
M = PROTON.mass_mev


def momentum(energy: float) -> float:
    return math.sqrt(energy * (energy + 2.0 * M))


@pytest.mark.parametrize("skewness", [0.005, 0.3, 1.5])
def test_energy_loss_has_the_three_cumulants(skewness: float) -> None:
    """Mean, variance and third cumulant: what makes the loss additive in the step."""
    rng = np.random.default_rng(SEED)
    mean, var = 5.0, 0.09
    k3 = skewness * var**1.5
    loss = np.array([sample_energy_loss(mean, var, k3, 100.0, rng) for _ in range(N)])
    assert loss.mean() == pytest.approx(mean, abs=4.0 * math.sqrt(var / N))
    assert loss.var() == pytest.approx(var, rel=4.0 * math.sqrt((2.0 + 4.0 * skewness**2) / N))
    sample = ((loss - loss.mean()) ** 3).mean() / loss.std() ** 3
    assert sample == pytest.approx(skewness, abs=0.05 + 0.25 * skewness**2)


def test_energy_loss_never_exceeds_the_energy_or_goes_negative() -> None:
    rng = np.random.default_rng(SEED)
    loss = np.array([sample_energy_loss(0.02, 0.01, 0.01, 0.5, rng) for _ in range(2000)])
    assert loss.min() >= 0.0
    assert loss.max() <= 0.5


def test_soft_deflection_mean_square() -> None:
    rng = np.random.default_rng(SEED)
    x = np.array([sample_soft_deflection(1.0e-4, rng) for _ in range(N)])
    assert 2.0 * x.mean() == pytest.approx(1.0e-4, rel=4.0 / math.sqrt(N))


def test_hard_deflection_follows_screened_rutherford() -> None:
    """The survival function of theta^2 is linear in 1 / (theta^2 + chi_a^2)."""
    rng = np.random.default_rng(SEED)
    lo, hi, a = 1.0e-5, 1.0e-2, 1.0e-9
    theta2 = 2.0 * np.array([sample_hard_deflection(lo, hi, a, rng) for _ in range(N)])
    cut = 5.0e-5
    expected = (1.0 / (cut + a) - 1.0 / hi) / (1.0 / lo - 1.0 / hi)
    assert (theta2 > cut).mean() == pytest.approx(expected, abs=4.0 * math.sqrt(expected / N))
    assert theta2.min() >= (lo - a) * 0.999
    assert theta2.max() <= hi * 1.001


def test_proton_proton_elastic_conserves_energy_and_momentum() -> None:
    rng = np.random.default_rng(SEED)
    share = []
    for energy in (20.0, 150.0, 250.0) * 200:
        t1, x1, t2, x2 = proton_proton_elastic(energy, M, rng)
        assert t1 + t2 == pytest.approx(energy)
        p1, p2 = momentum(t1), momentum(t2)
        assert p1 * (1 - x1) + p2 * (1 - x2) == pytest.approx(momentum(energy))
        s1, s2 = math.sqrt(x1 * (2 - x1)), math.sqrt(x2 * (2 - x2))
        assert p1 * s1 == pytest.approx(p2 * s2, abs=1e-6 * momentum(energy))
        share.append(t1 / energy)
    # Isotropic in the centre of mass: the energy share is uniform.
    assert np.mean(share) == pytest.approx(0.5, abs=4.0 * math.sqrt(1.0 / 12.0 / len(share)))


@pytest.mark.parametrize("share", [0.0, 0.05, 0.4])
def test_nucleus_elastic_conserves_energy_and_momentum(share: float) -> None:
    """Exact kinematics, and the mean and tail of the two-exponential ``|t|`` spectrum."""
    rng = np.random.default_rng(SEED)
    slope, wide, target, energy = 9.0e-5, 2.0e-5, 14899.0, 120.0
    n = 8000
    transfers = []
    for _ in range(n):
        out, x, recoil = nucleus_elastic(energy, slope, share, wide, target, M, rng)
        assert out + recoil == pytest.approx(energy)
        q2 = momentum(energy) ** 2 + momentum(out) ** 2
        q2 -= 2.0 * momentum(energy) * momentum(out) * (1.0 - x)
        assert q2 == pytest.approx(recoil * (recoil + 2.0 * target), rel=1e-6, abs=1e-3)
        transfers.append(2.0 * target * recoil)
    t = np.array(transfers)
    # Backscattering, |t| = 0.83 GeV^2, cuts off e^-16 of the wide term: negligible here.
    mean = (1.0 - share) / slope + share / wide
    assert t.mean() == pytest.approx(mean, abs=4.0 * t.std() / math.sqrt(n))
    cut = 5.0e4
    tail = (1.0 - share) * math.exp(-slope * cut) + share * math.exp(-wide * cut)
    assert (t > cut).mean() == pytest.approx(tail, abs=4.0 * math.sqrt(tail / n))


@pytest.mark.parametrize("slope", [1.0e-3, 0.8, 6.0, 60.0])
def test_exponential_cosine_mean(slope: float) -> None:
    rng = np.random.default_rng(SEED)
    cosine = 1.0 - np.array([sample_exponential_cosine(slope, rng) for _ in range(N)])
    expected = 1.0 / math.tanh(slope) - 1.0 / slope
    assert cosine.mean() == pytest.approx(expected, abs=4.0 * cosine.std() / math.sqrt(N))


def test_a_beam_along_a_voxel_edge_is_transported() -> None:
    """On two faces at once the planned step can be zero; the history goes on.

    One nudge leaves the first face and the proton is still exactly on the second, zero
    distance away: a quarter of the histories of a pencil beam aimed along an edge.
    """
    tables = build_ion_tables(AnalyticIonData(nuclear_interactions=False), 60.0, materials=[WATER])
    grid = VoxelGrid.uniform_water((4, 4, 40), (1.0, 1.0, 0.1), (-2.0, -2.0, 0.0))
    rng = HostRNG()
    scored: list[float] = []
    for history in range(20):
        escaped, neutral = transport_ion_history(
            0, 50.0, (0.0, 0.0, -1.0), (0.0, 0.0, 1.0), grid, tables,
            rng.init_state(SEED, history), lambda *deposit: scored.append(deposit[3]),
        )  # fmt: skip
        assert escaped == neutral == 0.0
    assert math.fsum(scored) == pytest.approx(20 * 50.0, rel=1e-12)
