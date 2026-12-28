"""Discrete events per walked path: the flight must survive a face that cuts a substep.

The condensed-history loop samples a flight to the next discrete event (Moller,
Bethe-Heitler photon, Bhabha, annihilation in flight) and fires the event at the
end of the hinge's second chord. A chord that meets a voxel face is cut there and
the event is not reached. If the next substep then *resampled* the flight, the
cut point would depend on the sampled flight (the hinge sits at a uniform
fraction of it), the walked path would not be a stopping time of the event
process, and events per walked length would fall below the cross-section. For a
particle travelling along a face, whose hinge turns it back across that face on
most substeps, they did: a zero-width 100 MeV pencil on a voxel edge made 0.71 of
its Moller and Bethe-Heitler events in the first centimetre (docs/decisions.md,
"Voxel-lattice artefacts under coarse transport voxels").

Oracle (Wald's identity): the expected number of events is the cross-section
integrated over the path walked. For a 200 MeV primary over the first centimetre
of water the path equals the depth to 1e-4 and every cross-section is constant to
well under 0.1 %, so the expectation per primary is ``rho * sigma(E0) * 1 cm`` for
each channel. Counted per primary: Moller (or Bhabha) deltas born in the
first centimetre; Bethe-Heitler photons as the sum of their weights over the
primary's, which is unbiased under the soft-photon roulette. The statistic is the
z-score of the per-primary mean against the expectation, with the sample sigma.
Seeds fixed; two starts: on a voxel edge (the case the bias lives in) and on a
voxel centre (a control the old scheme also passed).
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from pyradmc import ECUT_MEV, PCUT_MEV
from pyradmc.data.analytic import AnalyticCrossSections
from pyradmc.data.materials import WATER
from pyradmc.geometry.grid import VoxelGrid
from pyradmc.geometry.source import Primary, Source
from pyradmc.physics_options import resolve_physics
from pyradmc.rng import RNGState
from pyradmc.rng.host import HostRNG
from pyradmc.scoring.cylinder import CylindricalScoringGrid
from pyradmc.transport.electron import electron_steps
from pyradmc.transport.particles import ELECTRON, PHOTON
from tests.conftest import SEED

ENERGY = 200.0
DEPTH = 1.0
N_PRIMARIES = 3000
Z_MAX = 3.5
"""Two-sided bound on the z-score: a false alarm of 5e-4 per check at a fixed seed.
The edge start under the resampled flight sits near z = -10 for each channel."""

STARTS = {"edge": 2.0, "centre": 2.5}


def _grid() -> VoxelGrid:
    """1 cm water voxels; x = y = 2 is a voxel edge (the corner of four columns)."""
    return VoxelGrid.uniform_water(shape=(4, 4, 2), spacing=(1.0, 1.0, 1.0))


def _counts(kind: str, start: float) -> tuple[np.ndarray, np.ndarray, AnalyticCrossSections]:
    """Per primary: deltas, and photon weight over the primary's, born at z < DEPTH."""
    grid = _grid()
    xs = AnalyticCrossSections(geometry_densities=grid.max_density_by_material())
    positron = kind == "positron"
    physics = resolve_physics(
        "auto",
        max_energy_mev=ENERGY,
        primary_kinds=(kind,),
        world=(),
        entry="run",
    )
    deltas = np.zeros(N_PRIMARIES)
    photons = np.zeros(N_PRIMARIES)
    rng = HostRNG()
    for h in range(N_PRIMARIES):

        def spawn(p, h=h):
            if p[5] >= DEPTH:
                return
            if p[0] == ELECTRON:
                deltas[h] += 1.0
            elif p[0] == PHOTON:
                photons[h] += p[2]

        electron_steps(
            positron,
            ENERGY,
            1.0,
            start,
            start,
            -1.0e-4,
            0.0,
            0.0,
            1.0,
            grid,
            xs,
            rng.init_state(SEED, h),
            lambda *a: None,
            spawn,
            PCUT_MEV,
            ECUT_MEV,
            physics=physics,
        )
    return deltas, photons, xs


def _z(per_primary: np.ndarray, expected: float) -> float:
    return float(
        (per_primary.mean() - expected) / (per_primary.std(ddof=1) / math.sqrt(per_primary.size))
    )


@pytest.mark.parametrize("start", sorted(STARTS))
def test_electron_moller_and_bethe_heitler_events_follow_the_cross_section(start: str) -> None:
    deltas, photons, xs = _counts("electron", STARTS[start])
    rho = 1.0
    moller = rho * xs.moller_cross_section(ENERGY, WATER, ECUT_MEV) * DEPTH
    brems = rho * xs.bremsstrahlung_step_coefficients(ENERGY, WATER, PCUT_MEV)[0] * DEPTH
    z_moller = _z(deltas, moller)
    z_brems = _z(photons, brems)
    assert abs(z_moller) < Z_MAX, (
        f"Moller events {deltas.mean():.4f} per primary against {moller:.4f} (z = {z_moller:.1f})"
    )
    assert abs(z_brems) < Z_MAX, (
        f"Bethe-Heitler events {photons.mean():.4f} per primary against {brems:.4f} "
        f"(z = {z_brems:.1f})"
    )


@pytest.mark.parametrize("start", sorted(STARTS))
def test_positron_bhabha_events_follow_the_cross_section(start: str) -> None:
    deltas, _, xs = _counts("positron", STARTS[start])
    bhabha = xs.bhabha_cross_section(ENERGY, WATER, ECUT_MEV) * DEPTH
    z = _z(deltas, bhabha)
    assert abs(z) < Z_MAX, (
        f"Bhabha events {deltas.mean():.4f} per primary against {bhabha:.4f} (z = {z:.1f})"
    )


# ---------------------------------------------------------------------------
# The Warp kernel, the same way: its spawns are not visible from here, so the
# check is on dose. In a homogeneous box far wider than the beam's spread the
# energy left in the first centimetre cannot depend on where the axis sits
# relative to the voxel lattice; a dropped event (a missing delta ray or photon
# born there) moves energy deeper. Under the resampled flight the edge start held
# 0.961 of the centre start's first-centimetre energy (z = -20 at these settings).
# ---------------------------------------------------------------------------

wp = pytest.importorskip("warp", reason="warp-lang optional dependency not installed")

WARP_HISTORIES = 50_000
WARP_BATCHES = 10
WIDE_STARTS = {"edge": 4.0, "centre": 4.5}


class _Pencil(Source):
    """A zero-width 200 MeV pencil of one particle kind along +z at (x0, x0)."""

    def __init__(self, kind: str, x0: float) -> None:
        self.kind = kind
        self.x0 = x0

    @property
    def particle_kinds(self) -> frozenset[str]:
        return frozenset({self.kind})

    @property
    def max_energy(self) -> float:
        return ENERGY

    def emit(self, rng_state: RNGState) -> Primary:
        return Primary(ENERGY, self.x0, self.x0, -1.0e-4, 0.0, 0.0, 1.0, kind=self.kind)


def _first_centimetre(kind: str, start: str, seed: int) -> tuple[float, float]:
    """Energy per primary in the first centimetre within 3.5 cm of the axis, and sigma."""
    from pyradmc.backends.warp.engine import WarpEngine

    grid = VoxelGrid.uniform_water(shape=(8, 8, 2), spacing=(1.0, 1.0, 1.0))
    x0 = WIDE_STARTS[start]
    cylinder = CylindricalScoringGrid.for_grid(
        grid,
        radial_edges=np.array([0.0, 3.5]),
        axis=(x0, x0),
        depth_edges=np.array([0.0, 1.0, 2.0]),
    )
    engine = WarpEngine(
        grid=grid,
        cross_sections=AnalyticCrossSections(geometry_densities=grid.max_density_by_material()),
        device="cpu",
    )
    result = engine.run(
        _Pencil(kind, x0),
        n_histories=WARP_HISTORIES,
        n_batches=WARP_BATCHES,
        seed=seed,
        scoring_grid=cylinder,
    )
    mass = float(cylinder.voxel_mass[0, 0])
    return float(result.dose[0, 0]) * mass, float(result.dose_sigma[0, 0]) * mass


@pytest.mark.warp
@pytest.mark.parametrize("kind", ["electron", "positron"])
def test_warp_first_centimetre_does_not_depend_on_the_lattice(kind: str) -> None:
    edge, edge_sigma = _first_centimetre(kind, "edge", SEED)
    centre, centre_sigma = _first_centimetre(kind, "centre", SEED + 1)
    z = (edge - centre) / math.hypot(edge_sigma, centre_sigma)
    assert abs(z) < Z_MAX, (
        f"{kind}: first centimetre {edge:.4f} MeV on a voxel edge against {centre:.4f} "
        f"on a centre (ratio {edge / centre:.4f}, z = {z:.1f})"
    )
