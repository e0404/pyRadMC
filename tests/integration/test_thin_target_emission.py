"""Thin-target photons per walked path: a face that cuts a substep must thin the emission.

Under ``"thin-target"`` bremsstrahlung a substep emits at most one photon, at the
hinge, with a probability linear in the substep's path
(:func:`~pyradmc.physics.brems.bremsstrahlung_step_parameters`). A chord that meets
a voxel face is cut there and the rest of the planned path is not walked. Deciding
the emission on the planned path then over-counts photons by the unwalked share; for
a particle travelling along a face, whose hinge turns it back across that face on
most substeps, the share is large: a zero-width 200 MeV pencil on a voxel edge
emitted 1.35 times the oracle's photons in the first centimetre (z = +11.6 at this
history count; 1.21 under the field below) (docs/decisions.md, "Thin-target
emission over the walked path"). Under a field the first chord can be cut as well,
and that substep emitted nothing at all.

Oracle (Wald's identity): the expected number of photons is the emission rate
integrated over the path walked. For a 200 MeV primary over the first centimetre of
water the path equals the depth to 1e-4, so the expectation per primary is the rate
per centimetre at the primary's energy,
``bremsstrahlung_step_parameters(E, S_rad(E), rho, 1 cm, PCUT)[0]``, times 1 cm. The
rate falls with the energy the primary has lost on the way (collision loss and the
photons already radiated): by about 0.35 % on average over the centimetre, 0.13 of
the sigma of the per-primary mean at this history count. Counted per primary:
photons born at z < 1 cm. The primary carries the roulette's weight cap, so no soft
photon is rouletted and each emission is one photon of the primary's weight; at
200 MeV the hinge's cap on k never brings a photon down to PCUT. The statistic is
the z-score of the per-primary mean against the expectation, with the sample sigma.
Seeds fixed; starts on a voxel edge (where the bias lives) and on a voxel centre (a
control the old scheme also passed), an electron and a positron (the same emission
path), and an electron on the edge in a 1.5 T field across the beam. That case cuts
the first chord (about one substep per primary), but the cut first chords are
microns long there and carry 0.2 % of the emission: it runs the branch without
resolving it.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from pyradmc import ECUT_MEV, PCUT_MEV, PHOTON_ROULETTE_WEIGHT_CAP
from pyradmc.data.analytic import AnalyticCrossSections
from pyradmc.data.materials import WATER
from pyradmc.geometry.field import MagneticField
from pyradmc.geometry.grid import VoxelGrid
from pyradmc.geometry.source import Primary, Source
from pyradmc.physics.brems import bremsstrahlung_step_parameters
from pyradmc.physics_options import PhysicsOptions, resolve_physics
from pyradmc.rng import RNGState
from pyradmc.rng.host import HostRNG
from pyradmc.transport.electron import electron_steps
from pyradmc.transport.particles import PHOTON
from tests.conftest import SEED

ENERGY = 200.0
DEPTH = 1.0
N_PRIMARIES = 6000
Z_MAX = 3.5
"""Two-sided bound on the z-score: a false alarm of 5e-4 per check at a fixed seed.
The edge start under the planned-path decision sits at z = +11.6."""

STARTS = {"edge": 2.0, "centre": 2.5}
FIELD_T = 1.5


def _photons_per_primary(kind: str, start: float, field: MagneticField | None) -> np.ndarray:
    """Per primary: thin-target photons born at z < DEPTH (count, not energy)."""
    grid = VoxelGrid.uniform_water(shape=(4, 4, 2), spacing=(1.0, 1.0, 1.0))
    xs = AnalyticCrossSections(geometry_densities=grid.max_density_by_material())
    physics = resolve_physics(
        PhysicsOptions(bremsstrahlung="thin-target"),
        max_energy_mev=ENERGY,
        primary_kinds=(kind,),
        world=(),
        entry="run",
    )
    weight = PHOTON_ROULETTE_WEIGHT_CAP
    photons = np.zeros(N_PRIMARIES)
    rng = HostRNG()
    for h in range(N_PRIMARIES):

        def spawn(p, h=h):
            if p[0] == PHOTON and p[5] < DEPTH:
                photons[h] += p[2] / weight

        electron_steps(
            kind == "positron",
            ENERGY,
            weight,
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
            field=field,
        )
    return photons


def _oracle() -> float:
    """Photons per primary over DEPTH: the rate at the primary's energy times the path."""
    xs = AnalyticCrossSections()
    rate = bremsstrahlung_step_parameters(
        ENERGY, xs.radiative_stopping_power(ENERGY, WATER), 1.0, 1.0, PCUT_MEV
    )[0]
    return rate * DEPTH


def _check(photons: np.ndarray, label: str) -> None:
    expected = _oracle()
    sigma = photons.std(ddof=1) / math.sqrt(photons.size)
    z = (photons.mean() - expected) / sigma
    assert abs(z) < Z_MAX, (
        f"{label}: {photons.mean():.4f} thin-target photons per primary against "
        f"{expected:.4f} (ratio {photons.mean() / expected:.3f}, z = {z:.1f})"
    )


@pytest.mark.parametrize("kind", ["electron", "positron"])
@pytest.mark.parametrize("start", sorted(STARTS))
def test_thin_target_photons_follow_the_walked_path(kind: str, start: str) -> None:
    _check(_photons_per_primary(kind, STARTS[start], None), f"{kind} on a voxel {start}")


def test_thin_target_photons_follow_the_walked_path_under_a_field() -> None:
    field = MagneticField.uniform((FIELD_T, 0.0, 0.0))
    _check(_photons_per_primary("electron", STARTS["edge"], field), "electron on an edge, 1.5 T")


# ---------------------------------------------------------------------------
# The Warp kernel: its photons are not visible from here, so the check is on the
# energy that leaves the box. A 20 MeV pencil on a voxel edge stops in a water box
# under 1 cm voxels; what escapes is mostly thin-target photons, about 1.84 MeV per
# primary. The planned-path decision gave 1.96 on Warp, 0.124 MeV more, against the
# fixed reference loop's 1.837 (scratch runs of 1M Warp and 200k reference
# histories). The statistic is Welch's on independent runs (Warp 10 of 20 000, the
# reference 20 of 500 histories): the old kernel against the fixed reference gives
# z = +6.5 at these seeds, the fixed kernel z = +1.4.
# Validation tier: about 50 s of Warp CPU, too slow for the fast tier.
# ---------------------------------------------------------------------------

wp = pytest.importorskip("warp", reason="warp-lang optional dependency not installed")

ESCAPE_ENERGY = 20.0
WARP_RUNS = 10
WARP_RUN_HISTORIES = 20_000
REF_RUNS = 20
REF_RUN_HISTORIES = 500


class _EdgePencil(Source):
    """A zero-width 20 MeV electron pencil along +z on the corner of four voxels."""

    @property
    def particle_kinds(self) -> frozenset[str]:
        return frozenset({"electron"})

    @property
    def max_energy(self) -> float:
        return ESCAPE_ENERGY

    def emit(self, rng_state: RNGState) -> Primary:
        return Primary(ESCAPE_ENERGY, 4.0, 4.0, -1.0e-4, 0.0, 0.0, 1.0, kind="electron")


def _escaped_per_primary(engine, n_histories: int, seed: int) -> float:
    result = engine.run(
        _EdgePencil(),
        n_histories=n_histories,
        n_batches=10,
        seed=seed,
        physics=PhysicsOptions(bremsstrahlung="thin-target"),
    )
    return result.energy_escaped / n_histories


@pytest.mark.validation
@pytest.mark.warp
def test_warp_escaped_photon_energy_matches_the_reference() -> None:
    from pyradmc.backends.ref.engine import ReferenceEngine
    from pyradmc.backends.warp.engine import WarpEngine

    grid = VoxelGrid.uniform_water(shape=(8, 8, 16), spacing=(1.0, 1.0, 1.0))
    xs = AnalyticCrossSections(geometry_densities=grid.max_density_by_material())
    warp_engine = WarpEngine(grid=grid, cross_sections=xs, device="cpu")
    ref_engine = ReferenceEngine(grid=grid, cross_sections=xs, rng=HostRNG())
    warp = np.array(
        [_escaped_per_primary(warp_engine, WARP_RUN_HISTORIES, SEED + k) for k in range(WARP_RUNS)]
    )
    ref = np.array(
        [
            _escaped_per_primary(ref_engine, REF_RUN_HISTORIES, SEED + 1000 + k)
            for k in range(REF_RUNS)
        ]
    )
    z = (warp.mean() - ref.mean()) / math.sqrt(
        warp.var(ddof=1) / warp.size + ref.var(ddof=1) / ref.size
    )
    assert abs(z) < Z_MAX, (
        f"escaped energy per primary: Warp {warp.mean():.4f} MeV against the reference "
        f"{ref.mean():.4f} (z = {z:.1f})"
    )
