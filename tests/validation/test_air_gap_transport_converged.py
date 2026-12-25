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
- **VHEE through air.** A 100 MeV electron pencil through 100 cm of dry air on the
  reference loop, 20 000 primaries. Under the Gaussian hinge instrument the lateral
  variance at the grid face is the Fermi-Eyges value at the unrestricted scattering
  power (its own fourth-moment standard error). Under the shipped
  Goudsmit-Saunderson law it is not, and is not meant to be: see
  :func:`test_vhee_pencil_through_air_matches_single_scattering`. Under both the
  mean energy is the CSDA energy.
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


# The electron case runs at the next seed of the declared rule, SEED + 104729 k (AGENTS.md
# 2.4). Over k = 0..199 (CUDA, 2026-12-22) it fails at alpha = 0.01 for 8 seeds under the
# Bethe-Heitler default and 6 under the thin-target spectrum, k = 0 being one of the 8
# (p = 5.5e-5). Summed over the grid the bath and the voxels agree to 0.001 +- 0.002 % and
# 0.003 +- 0.002 %, so it is the seed and not a bias. The rate is above the nominal 2 in 200
# because the statistic treats neighbouring voxels as independent.
BATH_SEEDS = {"electrons": SEED + 104729, "photons": SEED}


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
        source, seed=BATH_SEEDS[beam], physics=PhysicsOptions(air_gap="transport"), **kwargs
    )
    flat = WarpEngine(grid=voxels, cross_sections=_xs(), device="cuda:0").run(
        source, seed=BATH_SEEDS[beam] + 1, **kwargs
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


def _at_the_face(msc_model: str, seed: int = SEED) -> tuple[np.ndarray, np.ndarray]:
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
            rng.init_state(seed, h),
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


def _fermi_eyges() -> float:
    """Per-plane Fermi-Eyges variance at the face, ``T L^3 / 6``, unrestricted ``T``."""
    e_mid = 0.5 * (ENERGY + _e_out())
    power = MATERIALS[AIR].density * _xs().scattering_power(e_mid, AIR, ENERGY)
    return power * LENGTH**3 / 6.0


def _check_energy(energies: np.ndarray) -> None:
    z_e = (float(np.mean(energies)) - _e_out()) / (float(np.std(energies)) / math.sqrt(N))
    assert abs(z_e) < Z_BOUND


def test_vhee_pencil_through_air_is_fermi_eyges() -> None:
    """The Gaussian hinge instrument: Fermi-Eyges is its own small-angle law."""
    positions, energies = _at_the_face("gaussian")
    assert len(energies) > 0.99 * N
    expected = _fermi_eyges()
    sq = positions.ravel() ** 2
    z = (float(np.mean(sq)) - expected) / (float(np.std(sq)) / math.sqrt(sq.size))
    assert abs(z) < Z_BOUND
    _check_energy(energies)


ORACLE_N = 100_000
ORACLE_SEED = SEED + 1
WINDOW_SIGMAS = 2.0


def _rotate(ux, uy, uz, cos_t, phi):  # type: ignore[no-untyped-def]
    sin_t = np.sqrt(np.maximum(0.0, 1.0 - cos_t * cos_t))
    sz = np.sqrt(np.maximum(0.0, 1.0 - uz * uz))
    safe = sz > 1e-10
    szs = np.where(safe, sz, 1.0)
    cp, sp = np.cos(phi), np.sin(phi)
    nx = np.where(safe, ux * cos_t + sin_t * (ux * uz * cp - uy * sp) / szs, sin_t * cp)
    ny = np.where(safe, uy * cos_t + sin_t * (uy * uz * cp + ux * sp) / szs, sin_t * sp)
    nz = np.where(safe, uz * cos_t - sin_t * sz * cp, np.sign(uz) * cos_t)
    norm = np.sqrt(nx * nx + ny * ny + nz * nz)
    return nx / norm, ny / norm, nz / norm


def _single_scattering_at_the_face(n: int, seed: int) -> np.ndarray:
    """(x, y) at the face from explicit screened-Rutherford single scattering.

    The assumption-free oracle for the GS law: the transport's own cross-section
    source, the screened-Rutherford law at its ``elastic_screening`` and the rate
    ``T / (2 G_1)`` from its unrestricted ``scattering_power`` (the strength the
    condensed and the explicit hard collisions scatter with together), at the path's
    mid energy (the loss over the path is 0.25 %), composed scatter by scatter (about
    1000 per history) through the same box and onto the same face.
    """
    from pyradmc.data.goudsmit_saunderson import (
        first_transport_moment,
        screened_rutherford_cos_theta,
    )

    xs = _xs()
    e_mid = 0.5 * (ENERGY + _e_out())
    eta = xs.elastic_screening(e_mid, AIR)
    power = MATERIALS[AIR].density * xs.scattering_power(e_mid, AIR, ENERGY)
    mfp = 2.0 * first_transport_moment(eta) / power
    lo, hi = AIR_BOX.lower, AIR_BOX.upper
    rng = np.random.default_rng(seed)
    x, y, z = np.zeros(n), np.zeros(n), np.full(n, -LENGTH)
    ux, uy, uz = np.zeros(n), np.zeros(n), np.ones(n)
    alive = np.ones(n, dtype=bool)
    while alive.any():
        idx = np.flatnonzero(alive)
        free = rng.exponential(mfp, idx.size)
        cz = uz[idx]
        to_face = np.where(cz > 0.0, -z[idx] / np.maximum(cz, 1e-30), np.inf)
        reaches = free >= to_face
        travel = np.where(reaches, to_face, free)
        x[idx] += ux[idx] * travel
        y[idx] += uy[idx] * travel
        z[idx] += cz * travel
        lost = (x[idx] < lo[0]) | (x[idx] > hi[0]) | (y[idx] < lo[1]) | (y[idx] > hi[1])
        lost |= z[idx] < lo[2]
        alive[idx[reaches | lost]] = False
        hit = idx[~reaches & ~lost]
        if hit.size:
            cos_t = screened_rutherford_cos_theta(rng.random(hit.size), eta)
            phi = rng.uniform(0.0, 2.0 * math.pi, hit.size)
            ux[hit], uy[hit], uz[hit] = _rotate(ux[hit], uy[hit], uz[hit], cos_t, phi)
    on_face = (np.abs(z) < 1e-9) & (np.abs(x) < 20.0) & (np.abs(y) < 20.0)
    return np.stack([x[on_face], y[on_face]], axis=1)


def _windowed_moment(positions: np.ndarray, window: float) -> tuple[float, float]:
    """Mean ``x^2`` over the planar coordinates inside ``|x| < window``, and its error.

    A ratio estimator over particles, ``sum_i a_i / sum_i c_i`` with ``a_i`` the
    windowed ``x^2 + y^2`` and ``c_i`` the number of the particle's two coordinates
    inside: its delta-method standard error,
    ``sqrt(sum_i (a_i - m c_i)^2) / sum_i c_i``, keeps the correlation between a
    particle's ``x`` and ``y`` that pooling the coordinates as independent drops.
    """
    inside = np.abs(positions) < window
    a = np.sum(np.where(inside, positions**2, 0.0), axis=1)
    c = np.sum(inside, axis=1)
    m = float(a.sum() / c.sum())
    return m, float(np.sqrt(np.sum((a - m * c) ** 2)) / c.sum())


def test_vhee_pencil_through_air_matches_single_scattering() -> None:
    """Under GS, the core's lateral second moment against explicit single scattering.

    Not against Fermi-Eyges: an exact angular law keeps ``<1 - cos theta>`` and so
    spreads with ``<sin^2 theta>``, short of Fermi-Eyges by the single-scattering
    tail's ``<(1 - cos)^2>`` (Lewis's moments with the closed-form ``G_2``: 0.9475 of
    it here, without a face), and the unwindowed ``<x^2>`` is set by that tail out
    to the face's edge: single scattering itself gives 0.78 to 0.83 of Fermi-Eyges,
    two independent samples of 2e5 and 4e5 histories 3.6 of their standard errors
    apart (docs/decisions.md, 2026-12-08). Before the 2026-12-07 GS change the law
    read 1.019 of Fermi-Eyges and passed that check, with its core 36 % too wide.

    **The window**, ``|x| < 2 sigma_FE`` per plane (``sigma_FE^2 = T L^3 / 6``, 1.0 cm
    here), holds the core: 97.9 % of the coordinates, where the law is
    Gaussian-like, so the windowed moment has a finite, well-estimated variance,
    while a widened or narrowed core (the old tables, or a tail mis-weighted
    through the unit-mean normalization) moves it directly. The tail beyond it is
    checked against single scattering by ``tests/validation/test_gs_vhee_step_invariance.py``.

    **The statistic.** z of the two windowed moments, with the ratio estimator's
    error on each arm, at ``Z_BOUND``. Checked by a seed scan, 20 independent seeds per
    arm (2026-12-08): the quoted errors are 0.94 (transport) and 0.81 (oracle) of the
    arms' seed spreads, so z is not overconfident; over all 400 pairs z has standard
    deviation 0.90, and none passes 4 (5.8 % pass 3). Its mean is not zero: the
    transport's core reads 1.24 +- 0.17 % below single scattering (z = -1.52 on
    average; -2.44 at the shipped seeds), so the expected false-alarm rate at 4 is
    about 0.6 %. That offset is the transport's partition, not the GS tables: the
    tables composed alone at the unrestricted strength read +0.1 % against the oracle,
    at the ECUT-restricted strength without the hard Moller collisions -3.6 %, and the
    explicit Moller deflections, rarer and wider than a screened-Rutherford share of
    the same moment, return two thirds of that to the core. The check has power: the
    tables of 8ee365e read z = +27 and a law whose widest bin carries a quarter more of
    the first moment z = -14.
    """
    positions, energies = _at_the_face("gs")
    assert len(energies) > 0.99 * N
    window = WINDOW_SIGMAS * math.sqrt(_fermi_eyges())
    m_gs, s_gs = _windowed_moment(positions, window)
    oracle = _single_scattering_at_the_face(ORACLE_N, ORACLE_SEED)
    m_ss, s_ss = _windowed_moment(oracle, window)
    z = (m_gs - m_ss) / math.hypot(s_gs, s_ss)
    assert abs(z) < Z_BOUND, (
        f"windowed <x^2>: GS {m_gs:.5f} +- {s_gs:.5f}, single scattering "
        f"{m_ss:.5f} +- {s_ss:.5f} (z = {z:.2f})"
    )
    _check_energy(energies)
