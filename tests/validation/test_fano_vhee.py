"""Fano cavity test at VHEE energies: 50 and 200 MeV electrons, field-free.

The oracle is the one of :mod:`tests.validation.test_fano_magnetic` (Bouchard et al. 2015,
doi:10.1088/0031-9155/60/17/6639; Malkov & Rogers 2016, doi:10.1118/1.4954318): an
isotropic electron source uniform per unit mass in one medium gives the same dose per unit
mass everywhere, whatever the density pattern. Two water walls, a 2 cm gap of water at a
tenth or a thousandth of the density between them, the gap embedded laterally in water
(:func:`tests.fano_fixtures.fano_phantom`), and the gap's dose per mass compared with the
2 cm of wall on either side of it. Those gates start electrons at 0.5 and 1 MeV; this one
puts the VHEE stepping through the same oracle, on the path a user gets: ``"auto"``
physics, which above 30 MeV resolves to Bethe-Heitler bremsstrahlung and pair sharing and
Bhabha positrons with annihilation in flight, the shipped ECUT 0.2 MeV and GS substep
fraction 0.20.

**Why VHEE needs its own phantom: Fano needs equilibrium, and photons never reach it.**
The theorem holds where every particle that could reach the scoring region is replaced
by one from the uniform source, i.e. more than a range from the vacuum. The CSDA range
in water is 19.8 cm at 50 MeV and 49.6 cm at 200 MeV, so walls and lateral margins are
sized to the range (20 and 60 cm), with lateral voxels of 4 and 12 cm (the gap is
laterally uniform, and coarse lateral voxels keep the grid at 34k and 98k voxels).
Electrons then reach equilibrium; bremsstrahlung photons, with a mean free path of about
60 cm, do not, and a fifth (50 MeV) to a half (200 MeV) of the source energy is
radiated. The photon leak is a dome over the whole phantom (at 50 MeV the dose per mass
falls from the centre to 0.51 of it at the faces), and it breaks Fano at the gap in a
way no symmetric placement removes: along directions that run through the gap, a gap
point sees less mass between itself and the vacuum than a wall point does, so it loses
more photons. Measured, that
residual moves with the lateral margin (at 50 MeV, +0.13 % at a tenth of the density
and +0.27 % at air density from a 20 to a 40 cm margin), i.e. it is geometry, not
transport. Hence two kinds of gate.

**Test instrument: PCUT at the source energy.** Fano holds for any cutoff. With PCUT at
the source energy no photon is created; every radiative loss is charged to the
continuous loss and deposited along the electron's track like the collision loss, a
per-mass process, and nothing reaches beyond the electron range. The phantom is then in
full equilibrium (the control, gap at wall density, reads 1.0001 +- 0.0003 at 50 MeV and
1.0006 +- 0.0005 at 200 MeV) and the oracle is exact. This is the gate on the electron
stepping (substep length, the hinge, the chord split, the face crossing, the high-energy
restricted radiative loss), and the one held tightly. It is an existing run argument at
a test value, like ECUT 0.05 in the low-energy gates and PCUT 0.99 MeV in the positron
cavity (docs/decisions.md), not an engine instrument. It skips the photon side of the
auto path (no discrete bremsstrahlung above PCUT, hence no pairs and no positrons); the
full-physics gate keeps it.

**Gates.** Measured 2026-12-04 on CUDA, five seeds per number, sigma the standard error
of the seed mean (see *Statistics*); a tenth of the density / air density:

1. *Photon-free, shipped substep fraction 0.20:* within ``GATE_SHIPPED`` (1.5 / 2 %) of
   unity. Measured 0.9922 +- 0.0003 / 0.9879 +- 0.0001 at 50 MeV and 0.9901 +- 0.0005 /
   0.9848 +- 0.0009 at 200 MeV: margins of at least 10 and 5 standard errors.
2. *Photon-free, substep fraction 0.02:* within ``GATE_CONVERGED`` (0.75 %). Measured
   0.9988 +- 0.0006 / 0.9975 +- 0.0006 at 50 MeV and 0.9965 +- 0.0004 / 0.9950 +-
   0.0007 at 200 MeV (at 2e7 histories per seed; the 200 MeV gate runs 4e7). The
   residual shrinks two- to fivefold, and gates 1 and 2 together pin it as step-size
   convergence rather than bookkeeping: a residual that did not shrink would fail here.
3. *Full ``"auto"`` physics, photons transported:* the gap's ratio over its control's
   (the control carries the photon dome's curvature) within ``GATE_FULL`` (1.5 / 2 %).
   Measured 0.9954 / 0.9883 at 50 MeV and 0.9951 / 0.9881 at 200 MeV, +- 0.0007 or
   better. The controls themselves are within ``GATE_FULL_CONTROL`` (measured 1.0018 +-
   0.0005 and 1.0003 +- 0.0004), and the photon-free control within ``GATE_CONTROL``.

A second set of five seeds (seed 1000003 on) reproduces every gated number within its
error. Photon-free at 0.20: 0.9922 / 0.9875 and 0.9893 / 0.9856; at 0.02: 0.9993 / 0.9984
and 0.9968 / 0.9947; with photons, over the control: 0.9940 / 0.9887 and 0.9953 / 0.9879
(50 / 200 MeV each). Every case also checks that the upstream and downstream walls agree within 1 %
(at most 0.4 % per seed measured).

**The residual is step-size convergence of the hinge at a thin interface, and at VHEE
every gap is thin.** At 1 MeV a 2 cm gap is within 0.4 % of Fano at every contrast and
only a 0.2 cm gap shows the residual (test_fano_magnetic, gate 2). The water-side
substep at VHEE may reach 4 to 10 g/cm^2 (a fifth of the range) against a gap of 0.2 or
0.002 g/cm^2, so a 2 cm gap is in the thin regime. Photon-free, a tenth of the density:
-0.78 / -0.49 / -0.26 / -0.12 % at fractions 0.20 / 0.10 / 0.05 / 0.02 at 50 MeV, and
-0.99 / -0.72 / -0.35 / -0.19 % at 0.20 / 0.05 / 0.02 / 0.01 at 200 MeV (air: -1.52 /
-0.90 / -0.50 / -0.30 %). With the z voxel at 0.25 / 0.5 / 1.0 cm (50 MeV, a tenth):
-0.71 / -0.78 / -0.97 %. Against energy at 0.20 (a tenth / air): 10 MeV -0.44 / -0.67 %,
20 MeV -0.69 / -1.15 %, 50 MeV -0.78 / -1.21 %, 100 MeV -0.95 / -1.40 %, 200 MeV -0.99 /
-1.52 %. A 0.5 cm air gap at 50 MeV reads like the 2 cm one (-1.21 %). The deficit is
uniform across the gap and the walls next to it show no excess. The shipped fraction
stays 0.20 (AGENTS.md section 8: a change needs a measurement on realistic geometry).

**Statistics: the seed spread, not the in-run sigma.** Each case is ``N_SEEDS``
independent runs (``N_SEEDS_FULL_AIR`` for the air-density full-physics cases and their
controls), and its sigma is the standard error of their mean. The quadrature of
per-voxel batch sigmas that the low-energy gates quote ignores the covariance between
voxels of a region and between gap and walls; AGENTS.md section 8 records it two to three
times below the seed scatter there. For these regions it is not an underestimate (the
seed spread is 0.2 to 1.7 times it), but nothing here relies on that.

**Queue capacity.** The photon-free 200 MeV case queues about 16.7 particles per chunk
history at its peak, which overflowed the engine's former fixed ``queue_factor`` of 16.
The default now sizes the queues from the run's energy (39 per history at 200 MeV), so
these gates run on the default engine (docs/decisions.md, 2026-12-04).

No field: VHEE in an MR-linac is not a use case. CUDA only.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass

import numpy as np
import pytest

from pyradmc.data.analytic import AnalyticCrossSections
from tests.conftest import SEED
from tests.fano_fixtures import FanoElectronSource, fano_phantom

wp = pytest.importorskip("warp", reason="warp-lang optional dependency not installed")

pytestmark = [pytest.mark.validation, pytest.mark.warp, pytest.mark.gpu]

GAP_CM = 2.0
ADJACENT_WALL_CM = 2.0
DZ_CM = 0.5
AIR_LIKE = 1.0e-3
N_SEEDS = 5
SEED_STRIDE = 7919
N_SEEDS_FULL_AIR = 10
"""Seeds for the air-density full-physics cases and their controls (maintainer decisions,
2026-12-07 for 200 MeV, 2026-12-08 for 50 MeV). Their seed spread is the largest of the
module. At 200 MeV, after the GS change of 2026-12-07, five seeds gave a standard error of
0.00124 against ``SEM_LIMIT``, with the mean (0.98655) well inside its gate. At 50 MeV,
after the RNG change of the same day, five gave 0.0010035; twenty seeds put the per-seed
spread at 0.00141 (gap over control) and 0.00092 (control), so the guard trips on 8.7 %
of five-seed realizations and on none of 200000 simulated ten-seed ones (expected
standard error 0.00053). More seeds of the same scheme, not a looser guard."""
CONVERGED_STEP_FRACTION = 0.02
# Gates: |ratio - 1|. Measured values and margins in the module docstring.
GATE_SHIPPED = {0.1: 0.015, AIR_LIKE: 0.02}
GATE_CONVERGED = 0.0075
GATE_FULL = GATE_SHIPPED
GATE_CONTROL = 0.003  # photon-free: the phantom is in equilibrium
GATE_FULL_CONTROL = 0.005  # photons on: the curvature of the photon dome at the gap
WALL_GATE = 0.01  # upstream / downstream wall dose, as in test_fano_magnetic
SEM_LIMIT = 0.001  # the standard error a case must reach to be gated at all


@dataclass(frozen=True)
class _Geometry:
    """Walls and lateral margin about one CSDA range; lateral voxels coarse."""

    wall_cm: float
    nxy: int
    dxy: float
    n_histories: int  # per seed
    n_converged: int  # per seed, at the converged substep (gate 2)


GEOMETRY = {
    50.0: _Geometry(
        wall_cm=20.0,
        nxy=20,
        dxy=4.0,
        n_histories=20_000_000,
        n_converged=20_000_000,
    ),
    200.0: _Geometry(
        wall_cm=60.0,
        nxy=20,
        dxy=12.0,
        n_histories=20_000_000,
        n_converged=40_000_000,
    ),
}


@pytest.fixture(scope="module", autouse=True)
def _needs_cuda() -> None:
    if not wp.is_cuda_available():
        pytest.skip("the VHEE Fano gates need ~1e8 electron histories per case; CUDA only")


@functools.cache  # a control serves two gap densities
def _ratios(
    energy: float,
    gap_density: float,
    *,
    photon_free: bool,
    step: float | None = None,
    n_seeds: int = N_SEEDS,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-seed (gap / adjacent walls, upstream / downstream walls) on CUDA."""
    from pyradmc.backends.warp.engine import WarpEngine

    g = GEOMETRY[energy]
    n_histories = g.n_histories if step is None else g.n_converged
    grid, _, upstream, gap, downstream = fano_phantom(
        GAP_CM,
        gap_density,
        wall_cm=g.wall_cm,
        buffer_cm=g.wall_cm - ADJACENT_WALL_CM,
        margin_cm=g.wall_cm,
        nxy=g.nxy,
        dxy=g.dxy,
        dz=DZ_CM,
    )
    n_margin = round(g.wall_cm / g.dxy)
    lateral = slice(n_margin, g.nxy - n_margin)  # the whole gap, and the walls above it
    xs = AnalyticCrossSections(geometry_densities=grid.max_density_by_material())
    engine = WarpEngine(grid=grid, cross_sections=xs, device="cuda:0")
    source = FanoElectronSource(grid, energy)
    pcut = {"pcut": energy} if photon_free else {}
    ratios, walls = [], []
    for k in range(n_seeds):
        result = engine.run(
            source,
            n_histories=n_histories,
            n_batches=10,
            seed=SEED + SEED_STRIDE * k,
            step_energy_fraction=step,
            **pcut,
        )
        dose = result.dose
        up = float(dose[lateral, lateral, upstream].mean())
        down = float(dose[lateral, lateral, downstream].mean())
        ratios.append(float(dose[lateral, lateral, gap].mean()) / (0.5 * (up + down)))
        walls.append(up / down)
    engine.release_device_memory()
    return np.array(ratios), np.array(walls)


def _mean_sem(values: np.ndarray) -> tuple[float, float]:
    return float(values.mean()), float(values.std(ddof=1) / np.sqrt(values.size))


def _check(label: str, values: np.ndarray, walls: np.ndarray, gate: float) -> float:
    mean, sem = _mean_sem(values)
    text = f"{label}: {mean:.5f} +- {sem:.5f} (seeds {np.array2string(values, precision=5)})"
    print(f"\n{text}")
    assert np.all(np.abs(walls - 1.0) < WALL_GATE), f"walls differ ({walls}): {text}"
    assert sem < SEM_LIMIT, f"statistics too poor to gate at {gate}: {text}"
    assert abs(mean - 1.0) < gate, f"Fano violated by more than {gate}: {text}"
    return mean


@pytest.mark.parametrize("energy", [50.0, 200.0])
def test_photon_free_control_is_in_equilibrium(energy: float) -> None:
    """The phantom itself: with the gap at wall density the dose is flat across it."""
    ratios, walls = _ratios(energy, 1.0, photon_free=True)
    _check(f"{energy} MeV photon-free control", ratios, walls, GATE_CONTROL)


@pytest.mark.parametrize("gap_density", [0.1, AIR_LIKE], ids=["rho0.1", "air"])
@pytest.mark.parametrize("energy", [50.0, 200.0])
def test_photon_free_gap_at_the_shipped_substep(energy: float, gap_density: float) -> None:
    """Gate 1: exact Fano conditions, the shipped stepping."""
    ratios, walls = _ratios(energy, gap_density, photon_free=True)
    _check(f"{energy} MeV photon-free, rho {gap_density}", ratios, walls, GATE_SHIPPED[gap_density])


@pytest.mark.parametrize("gap_density", [0.1, AIR_LIKE], ids=["rho0.1", "air"])
@pytest.mark.parametrize("energy", [50.0, 200.0])
def test_photon_free_gap_converges_with_the_substep(energy: float, gap_density: float) -> None:
    """Gate 2: the residual of gate 1 is step-size convergence."""
    ratios, walls = _ratios(energy, gap_density, photon_free=True, step=CONVERGED_STEP_FRACTION)
    _check(
        f"{energy} MeV photon-free, rho {gap_density}, substep {CONVERGED_STEP_FRACTION}",
        ratios,
        walls,
        GATE_CONVERGED,
    )


@pytest.mark.parametrize("gap_density", [0.1, AIR_LIKE], ids=["rho0.1", "air"])
@pytest.mark.parametrize("energy", [50.0, 200.0])
def test_full_physics_gap_over_its_control(energy: float, gap_density: float) -> None:
    """Gate 3: the ``"auto"`` path with photons, against the control's photon dome."""
    n_seeds = N_SEEDS_FULL_AIR if gap_density == AIR_LIKE else N_SEEDS
    control, control_walls = _ratios(energy, 1.0, photon_free=False, n_seeds=n_seeds)
    ratios, walls = _ratios(energy, gap_density, photon_free=False, n_seeds=n_seeds)
    c_mean, c_sem = _mean_sem(control)
    _check(f"{energy} MeV full-physics control", control, control_walls, GATE_FULL_CONTROL)
    double = ratios / c_mean
    # The control's own seed error enters every double ratio alike; add it in quadrature.
    mean, sem = _mean_sem(double)
    total = float(np.hypot(sem, mean * c_sem / c_mean))
    text = f"{energy} MeV full physics, rho {gap_density}: {mean:.5f} +- {total:.5f} over control"
    print(f"\n{text}")
    assert np.all(np.abs(walls - 1.0) < WALL_GATE), f"walls differ ({walls}): {text}"
    assert total < SEM_LIMIT, f"statistics too poor: {text}"
    assert abs(mean - 1.0) < GATE_FULL[gap_density], f"Fano violated: {text}"
