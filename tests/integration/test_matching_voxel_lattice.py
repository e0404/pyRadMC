"""A pencil on a voxel corner in water reads like a pencil in one big voxel.

The random hinge sets its deflection for the planned substep; a chord cut at a voxel
face walks less than that plan, and on a regular lattice the cut is systematic. A
zero-width 6 MeV pencil on the corner of 2.5 mm voxels read 1.026 before the peak and
0.93 in the distal falloff against a run with no faces (1 cm voxels: 1.06 and 0.85;
docs/decisions.md, "Cut-chord residual at clinical energies"). With the
matching-voxel rule (maintainer decisions 2026-12-18 and 2026-12-19; on by default for
clinical electrons since 2026-12-21 at 0.05, here asked for with
``matching_voxel_tolerance=0``, exact identity) a chord
is not cut at a face into a voxel of the same material and density, so in homogeneous
water no chord is cut inside the grid and the lattice is invisible (docs/decisions.md,
"Chords across matching voxels").

**Statistic.** Energy deposited over the whole lateral extent of a 4 x 4 cm water
phantom in two depth windows, predeclared before the fix ran: before the peak,
0.5 to 1.5 cm, and the distal falloff, 2.0 to 3.0 cm (R50 is about 2.6 cm). Each
window's ratio between two independent runs carries the batch sigma of both; the
band is |z| < 3.5 for each window (a false alarm of 5e-4 per window at a fixed seed).

1. Warp CPU, 2.5 mm voxels, pencil on a corner, against one 4 cm voxel, 100 000
   histories per arm, deposit resolution 0.5 mm (the big voxel's midpoint deposits
   would otherwise blur the windows' edges). The rule off (``None``, pinned: the
   default now resolves to the rule on) is run as the power check; it reads about
   +1.026 and 0.93 there, far outside the band, and must.
2. The reference loop against Warp CPU on the same lattice, 1 cm voxels, pencil on a
   corner: the reference with 4 000 histories, Warp with 200 000. Both loops must
   take the rule; one without it differs by the 1 cm residual above (z of order +5
   and -5 at these histories).
3. Where no neighbour matches (a checkerboard of densities 1.0 and 1.1), the rule is
   the one before, bit for bit, on both loops: a run at tolerance 0 equals one with
   the rule off (on Warp, two kernels compiled from one source).
4. A negative tolerance is refused on both engines: it would be the rule off by
   another name.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from pyradmc.data.analytic import AnalyticCrossSections
from pyradmc.data.materials import WATER
from pyradmc.geometry.grid import VoxelGrid
from pyradmc.geometry.source import PencilBeamSource
from pyradmc.rng.host import HostRNG
from pyradmc.scoring.grid import ScoringGrid
from tests.conftest import SEED

ENERGY = 6.0
SIDE = 4.0
DEPTH = 4.0
WINDOWS = {"before the peak": (0.5, 1.5), "falloff": (2.0, 3.0)}
Z_MAX = 3.5


def _lattice(voxel: float, density: np.ndarray | None = None) -> VoxelGrid:
    n = round(SIDE / voxel)
    nz = round(DEPTH / voxel)
    if density is None:
        return VoxelGrid.uniform_water(shape=(n, n, nz), spacing=(voxel, voxel, voxel))
    return VoxelGrid(
        shape=(n, n, nz),
        spacing=(voxel, voxel, voxel),
        density=density,
        material=np.full((n, n, nz), WATER, dtype=np.int32),
    )


def _one_voxel() -> VoxelGrid:
    return VoxelGrid.uniform_water(shape=(1, 1, 1), spacing=(SIDE, SIDE, DEPTH))


def _slabs(grid: VoxelGrid) -> ScoringGrid:
    """Energy per 5 mm depth slab over the whole lateral extent."""
    return ScoringGrid.rebin(grid, (1, 1, round(DEPTH / 0.5)), (SIDE, SIDE, 0.5), (0.0, 0.0, 0.0))


def _corner_pencil() -> PencilBeamSource:
    return PencilBeamSource(
        energy=ENERGY, position=(0.5 * SIDE, 0.5 * SIDE, -1.0e-4), direction=(0.0, 0.0, 1.0)
    )


def _windows(engine, n_histories: int, seed: int, **kw) -> dict[str, tuple[float, float]]:
    """Energy (MeV per history) and its batch sigma in each window."""
    grid = engine.grid
    scoring = _slabs(grid)
    result = engine.run(
        _corner_pencil(),
        n_histories=n_histories,
        n_batches=20,
        seed=seed,
        primary_kind="electron",
        scoring_grid=scoring,
        **kw,
    )
    energy = (result.dose * scoring.voxel_mass)[0, 0]
    sigma = (result.dose_sigma * scoring.voxel_mass)[0, 0]
    out = {}
    for name, (lo, hi) in WINDOWS.items():
        k = slice(round(lo / 0.5), round(hi / 0.5))
        out[name] = (float(energy[k].sum()), float(np.sqrt((sigma[k] ** 2).sum())))
    return out


def _z(a: tuple[float, float], b: tuple[float, float]) -> tuple[float, float]:
    ratio = a[0] / b[0]
    sigma = ratio * math.hypot(a[1] / a[0], b[1] / b[0])
    return ratio, (ratio - 1.0) / sigma


def _report(a, b) -> tuple[dict[str, float], str]:
    zs, text = {}, []
    for name in WINDOWS:
        ratio, z = _z(a[name], b[name])
        zs[name] = z
        text.append(f"{name}: {ratio:.4f} (z = {z:+.1f})")
    return zs, "; ".join(text)


wp = pytest.importorskip("warp", reason="warp-lang optional dependency not installed")


def _warp(grid: VoxelGrid):
    from pyradmc.backends.warp.engine import WarpEngine

    xs = AnalyticCrossSections(geometry_densities=grid.max_density_by_material())
    return WarpEngine(grid=grid, cross_sections=xs, device="cpu")


def _reference(grid: VoxelGrid):
    from pyradmc.backends.ref.engine import ReferenceEngine

    xs = AnalyticCrossSections(geometry_densities=grid.max_density_by_material())
    return ReferenceEngine(grid=grid, cross_sections=xs, rng=HostRNG())


@pytest.mark.warp
def test_warp_corner_pencil_on_a_lattice_reads_like_one_voxel() -> None:
    truth = _windows(_warp(_one_voxel()), 100_000, SEED, deposit_resolution_cm=0.05)
    lattice = _warp(_lattice(0.25))
    matched = _windows(
        lattice, 100_000, SEED + 1, deposit_resolution_cm=0.05, matching_voxel_tolerance=0.0
    )
    zs, text = _report(matched, truth)
    assert all(abs(z) < Z_MAX for z in zs.values()), f"lattice / one voxel: {text}"
    # Power: every face cut, the rule off (pinned; the default is now the rule on).
    cut = _windows(
        lattice, 100_000, SEED + 1, deposit_resolution_cm=0.05, matching_voxel_tolerance=None
    )
    zs, text = _report(cut, truth)
    assert all(abs(z) > 2.0 * Z_MAX for z in zs.values()), f"no power: {text}"


@pytest.mark.warp
def test_reference_takes_the_rule_like_warp() -> None:
    grid = _lattice(1.0)
    warp = _windows(_warp(grid), 200_000, SEED + 2, matching_voxel_tolerance=0.0)
    reference = _windows(_reference(grid), 4_000, SEED + 3, matching_voxel_tolerance=0.0)
    zs, text = _report(reference, warp)
    assert all(abs(z) < Z_MAX for z in zs.values()), f"reference / Warp: {text}"


@pytest.mark.warp
@pytest.mark.parametrize("backend", ["reference", "warp"])
def test_without_a_matching_neighbour_the_rule_is_the_one_before(backend: str) -> None:
    n = round(SIDE / 0.25)
    nz = round(DEPTH / 0.25)
    checker = np.indices((n, n, nz)).sum(axis=0) % 2
    grid = _lattice(0.25, 1.0 + 0.1 * checker)
    engine = _reference(grid) if backend == "reference" else _warp(grid)
    histories = 300 if backend == "reference" else 20_000
    runs = [
        engine.run(
            _corner_pencil(),
            n_histories=histories,
            n_batches=10,
            seed=SEED,
            primary_kind="electron",
            matching_voxel_tolerance=tolerance,
        )
        for tolerance in (0.0, None)
    ]
    np.testing.assert_array_equal(runs[0].dose, runs[1].dose)
    assert runs[0].energy_escaped == runs[1].energy_escaped


@pytest.mark.warp
@pytest.mark.parametrize("backend", ["reference", "warp"])
@pytest.mark.parametrize("tolerance", [-1.0, -0.0001, math.nan, math.inf])
def test_a_tolerance_that_is_not_none_or_finite_and_nonnegative_is_refused(
    backend: str, tolerance: float
) -> None:
    grid = _lattice(1.0)
    engine = _reference(grid) if backend == "reference" else _warp(grid)
    with pytest.raises(ValueError, match="matching_voxel_tolerance"):
        engine.run(
            _corner_pencil(),
            n_histories=10,
            n_batches=2,
            seed=SEED,
            primary_kind="electron",
            matching_voxel_tolerance=tolerance,
        )
