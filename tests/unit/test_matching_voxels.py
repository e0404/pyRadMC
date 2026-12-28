"""A hinge chord crosses a face into a matching voxel uncut, and splits its deposit there.

The random hinge sets its deflection for the planned substep. A chord cut at a voxel
face walks less than that plan, and on a regular lattice the cut is systematic: a
pencil on a voxel corner read 2 to 7 % low in the distal falloff against a run with
no faces (docs/decisions.md, "Cut-chord residual at clinical energies"). Not cutting
at a face between voxels of the same medium removes it exactly there (maintainer
decision 2026-12-18, "Chords across matching voxels"). These tests pin the geometry
of that rule on the host and as Warp-compiled float32 twins:

- :func:`voxels_match`: same material index, and density within a relative tolerance;
  a negative tolerance matches nothing (an instrument of the helpers only; the run
  options refuse it and take ``None`` for the rule off, ``"auto"`` for the default).
- :func:`chord_voxel_step`: the voxel walk of a straight chord, one face at a time,
  measured from the chord's start.
- :func:`chord_face_cut`: where a chord is cut, if at all: at the first face whose
  next voxel does not match, out of the grid included. A chord that does not cross
  into a matching voxel is cut exactly as before, near-face stretch included; one
  that ends within a nudge past a matching face is cut there, so the nudge always
  carries the particle across.
- :func:`pyradmc.transport.electron.deposit_chord`: an uncut chord's continuous
  deposit is split at every face it crosses, in proportion to the path on each side.
"""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

from pyradmc.data.materials import LUNG, WATER
from pyradmc.geometry.grid import (
    VoxelGrid,
    chord_face_cut,
    chord_voxel_step,
    distance_to_voxel_boundary,
    point_axis_index,
    voxel_face_axis,
    voxels_match,
)
from pyradmc.transport.electron import (
    BOUNDARY_NUDGE_CM,
    MATCHING_VOXEL_TOLERANCE,
    check_matching_voxel_tolerance,
    deposit_chord,
)
from tests.conftest import SEED

NUDGE = BOUNDARY_NUDGE_CM
SPACING = (0.25, 0.25, 0.25)
SHAPE = (8, 8, 8)


def _grid(density: np.ndarray | None = None, material: np.ndarray | None = None) -> VoxelGrid:
    if density is None:
        density = np.ones(SHAPE)
    if material is None:
        material = np.full(SHAPE, WATER, dtype=np.int32)
    return VoxelGrid(shape=SHAPE, spacing=SPACING, density=density, material=material)


def _cut(grid: VoxelGrid, p, u, length, tolerance=0.0, face_limited=False, rho=None, mat=None):
    ix, iy, iz = grid.voxel_index(*p)
    if rho is None:
        rho = float(grid.density[ix, iy, iz])
    if mat is None:
        mat = int(grid.material[ix, iy, iz])
    return chord_face_cut(
        *p,
        *u,
        length,
        face_limited,
        NUDGE,
        *grid.origin,
        *grid.spacing,
        *grid.shape,
        grid.density,
        grid.material,
        rho,
        mat,
        tolerance,
    )


def _unit(rng: np.random.Generator) -> tuple[float, float, float]:
    v = rng.normal(size=3)
    v /= np.linalg.norm(v)
    return float(v[0]), float(v[1]), float(v[2])


# --- the option -----------------------------------------------------------------------


def test_none_is_accepted_and_the_default_is_resolved_per_run() -> None:
    """``None`` is the rule off (maintainer decision 2026-12-19); the engines' default
    is ``"auto"``, resolved per run (2026-12-21, tests/unit/test_matching_voxel_default.py)."""
    assert MATCHING_VOXEL_TOLERANCE == "auto"
    check_matching_voxel_tolerance(None)


@pytest.mark.parametrize("tolerance", [0.0, 0.005, 0.05, 1.0])
def test_a_finite_nonnegative_tolerance_is_accepted(tolerance: float) -> None:
    check_matching_voxel_tolerance(tolerance)


@pytest.mark.parametrize("tolerance", [-1.0, -1e-12, math.nan, math.inf, -math.inf])
def test_a_negative_or_non_finite_tolerance_is_refused(tolerance: float) -> None:
    with pytest.raises(ValueError, match="matching_voxel_tolerance"):
        check_matching_voxel_tolerance(tolerance)


# --- voxels_match -------------------------------------------------------------------


def test_exact_identity_matches_at_zero_tolerance() -> None:
    density = np.ones(SHAPE)
    density[1, 0, 0] = 1.0 + 1e-12
    grid = _grid(density)
    assert voxels_match(grid.density, grid.material, 0, 0, 0, 1.0, WATER, 0.0)
    assert not voxels_match(grid.density, grid.material, 1, 0, 0, 1.0, WATER, 0.0)


def test_density_within_the_relative_tolerance_matches() -> None:
    density = np.ones(SHAPE)
    density[1, 0, 0] = 1.019
    density[2, 0, 0] = 0.981
    density[3, 0, 0] = 1.021
    grid = _grid(density)
    assert voxels_match(grid.density, grid.material, 1, 0, 0, 1.0, WATER, 0.02)
    assert voxels_match(grid.density, grid.material, 2, 0, 0, 1.0, WATER, 0.02)
    assert not voxels_match(grid.density, grid.material, 3, 0, 0, 1.0, WATER, 0.02)


def test_another_material_never_matches() -> None:
    material = np.full(SHAPE, WATER, dtype=np.int32)
    material[1, 0, 0] = LUNG
    grid = _grid(material=material)
    assert not voxels_match(grid.density, grid.material, 1, 0, 0, 1.0, WATER, 1.0)


def test_a_negative_tolerance_matches_nothing() -> None:
    """The instrument for the rule before the decision: every face cuts."""
    grid = _grid()
    assert not voxels_match(grid.density, grid.material, 0, 0, 0, 1.0, WATER, -1.0)


# --- chord_voxel_step ---------------------------------------------------------------


def test_voxel_walk_partitions_the_chord_like_dense_sampling() -> None:
    """The faces the walk names are where points along the chord change voxel."""
    grid = _grid()
    rng = np.random.default_rng(SEED)
    for _ in range(200):
        p = tuple(float(c) for c in rng.uniform(0.3, 1.7, 3))
        u = _unit(rng)
        ix, iy, iz = grid.voxel_index(*p)
        t = distance_to_voxel_boundary(*p, *u, *grid.origin, *grid.spacing, *grid.shape)
        axis = voxel_face_axis(*p, *u, *grid.origin, *grid.spacing, *grid.shape)
        faces = [t]
        for _step in range(4):
            ix, iy, iz, t, axis = chord_voxel_step(
                *p, *u, ix, iy, iz, axis, *grid.origin, *grid.spacing
            )
            faces.append(t)
        assert all(b >= a for a, b in itertools.pairwise(faces))
        # Between two consecutive faces every point is in one voxel; across a face
        # the voxel changes.
        for a, b in itertools.pairwise(faces):
            if b - a < 1e-9:
                continue  # a corner: two faces at one point
            for f in (0.1, 0.5, 0.9):
                s = a + f * (b - a)
                q = [p[k] + u[k] * s for k in range(3)]
                q0 = [p[k] + u[k] * (a + 0.5 * (b - a)) for k in range(3)]
                idx = [point_axis_index(q[k], 0.0, SPACING[k], 10_000) for k in range(3)]
                idx0 = [point_axis_index(q0[k], 0.0, SPACING[k], 10_000) for k in range(3)]
                assert idx == idx0


def test_voxel_walk_steps_against_the_direction_too() -> None:
    grid = _grid()
    p = (0.6, 0.6, 0.6)  # voxel (2, 2, 2), faces at 0.5 and 0.75
    u = (-1.0, 0.0, 0.0)
    t = distance_to_voxel_boundary(*p, *u, *grid.origin, *grid.spacing, *grid.shape)
    assert t == pytest.approx(0.1)
    ix, iy, iz, t2, axis = chord_voxel_step(*p, *u, 2, 2, 2, 0, *grid.origin, *grid.spacing)
    assert (ix, iy, iz, axis) == (1, 2, 2, 0)
    assert t2 == pytest.approx(0.35)


# --- chord_face_cut -----------------------------------------------------------------


def test_a_chord_inside_its_voxel_is_not_cut() -> None:
    cut, _, first = _cut(_grid(), (0.6, 0.6, 0.6), (0.0, 0.0, 1.0), 0.1)
    assert cut < 0.0
    assert first == pytest.approx(0.15)


def test_a_chord_into_a_matching_voxel_is_not_cut() -> None:
    cut, _, first = _cut(_grid(), (0.6, 0.6, 0.6), (0.0, 0.0, 1.0), 0.3)
    assert cut < 0.0
    assert first == pytest.approx(0.15)


def test_a_chord_into_a_voxel_of_another_density_is_cut_on_the_face() -> None:
    density = np.ones(SHAPE)
    density[2, 2, 3] = 1.05
    cut, axis, first = _cut(_grid(density), (0.6, 0.6, 0.6), (0.0, 0.0, 1.0), 0.3)
    assert cut == first == pytest.approx(0.15)
    assert axis == 2


def test_the_cut_is_at_the_first_face_that_does_not_match() -> None:
    """Two matching voxels crossed, the third face leads into lung: cut there."""
    material = np.full(SHAPE, WATER, dtype=np.int32)
    material[2, 2, 5] = LUNG
    grid = _grid(material=material)
    cut, axis, first = _cut(grid, (0.6, 0.6, 0.6), (0.0, 0.0, 1.0), 1.0)
    assert first == pytest.approx(0.15)
    assert cut == pytest.approx(0.65)  # faces at z = 0.75, 1.0, 1.25
    assert axis == 2


def test_the_grid_surface_cuts_as_before() -> None:
    grid = _grid()
    cut, axis, _ = _cut(grid, (0.6, 0.6, 1.9), (0.0, 0.0, 1.0), 0.3)
    assert cut == pytest.approx(0.1)  # the grid ends at z = 2.0
    assert axis == 2


def test_a_corner_crossing_checks_every_voxel_entered() -> None:
    """Through an edge of four voxels: the diagonal neighbour must match too."""
    density = np.ones(SHAPE)
    density[3, 3, 2] = 1.05  # the voxel diagonally across the edge at x = y = 0.75
    grid = _grid(density)
    s = 1.0 / math.sqrt(2.0)
    cut, _, first = _cut(grid, (0.7, 0.7, 0.6), (s, s, 0.0), 0.2)
    assert first == pytest.approx(0.05 * math.sqrt(2.0))
    assert cut == pytest.approx(first)  # both faces at one point; the far voxel differs
    uncut, _, _ = _cut(_grid(), (0.7, 0.7, 0.6), (s, s, 0.0), 0.2)
    assert uncut < 0.0


def test_a_chord_ending_within_a_nudge_past_a_matching_face_is_cut_there() -> None:
    """Otherwise a float32 end point can round back onto the face and stall there."""
    cut, axis, first = _cut(_grid(), (0.6, 0.6, 0.6), (0.0, 0.0, 1.0), 0.15 + 0.5 * NUDGE)
    assert cut == first == pytest.approx(0.15)
    assert axis == 2


def test_a_face_limited_chord_short_of_its_face_is_stretched_onto_it_as_before() -> None:
    p, u = (0.6, 0.6, 0.6), (0.0, 0.0, 1.0)
    cut, _, first = _cut(_grid(), p, u, 0.15 - 0.5 * NUDGE, face_limited=True)
    assert cut == first == pytest.approx(0.15)
    free, _, _ = _cut(_grid(), p, u, 0.15 - 0.5 * NUDGE, face_limited=False)
    assert free < 0.0


def test_without_matching_the_cut_is_the_rule_before_bit_for_bit() -> None:
    """Negative tolerance, or no neighbour matching: the cut, its axis and the first face
    are exactly what the loop computed before (distance and axis to the first face)."""
    rng = np.random.default_rng(SEED)
    checker = np.indices(SHAPE).sum(axis=0) % 2
    variants = [(_grid(), -1.0), (_grid(1.0 + 0.1 * checker), 0.0)]
    for grid, tolerance in variants:
        for _ in range(2000):
            p = tuple(float(c) for c in rng.uniform(0.0, 2.0, 3))
            u = _unit(rng)
            length = float(rng.uniform(0.0, 0.5))
            face_limited = bool(rng.integers(2))
            cut, axis, first = _cut(grid, p, u, length, tolerance, face_limited)
            face = distance_to_voxel_boundary(*p, *u, *grid.origin, *grid.spacing, *grid.shape)
            assert first == face
            if length >= face or (face_limited and face - length <= NUDGE):
                assert cut == face
                assert axis == voxel_face_axis(*p, *u, *grid.origin, *grid.spacing, *grid.shape)
            else:
                assert cut < 0.0


def test_matching_is_against_the_substep_medium() -> None:
    """The comparison is with the medium the substep was charged in, not the voxel the
    chord starts in (a chord after the hinge may start in a matching neighbour)."""
    density = np.ones(SHAPE)
    density[2, 2, 3] = 1.05
    grid = _grid(density)
    p, u = (0.6, 0.6, 0.6), (0.0, 0.0, 1.0)
    assert _cut(grid, p, u, 0.3, rho=1.05)[0] < 0.0  # the next voxel holds the medium
    assert _cut(_grid(), p, u, 0.3, rho=1.05)[0] == pytest.approx(0.15)  # it does not
    assert _cut(grid, p, u, 0.3, tolerance=0.06, rho=1.0)[0] < 0.0


# --- deposit_chord -------------------------------------------------------------------


def _filed(grid: VoxelGrid, p, u, length, amount=1.0):
    pieces: list[tuple[float, float, float, float, float]] = []

    def file_piece(px: float, py: float, pz: float, piece: float, share: float) -> float:
        pieces.append((px, py, pz, piece, share))
        return 0.0

    first = distance_to_voxel_boundary(*p, *u, *grid.origin, *grid.spacing, *grid.shape)
    deposit_chord(file_piece, *p, *u, length, amount, first, grid)
    return pieces


def test_a_chord_that_crosses_no_face_is_filed_whole_and_unchanged() -> None:
    pieces = _filed(_grid(), (0.6, 0.6, 0.6), (0.0, 0.0, 1.0), 0.1, 0.37)
    assert pieces == [(0.6, 0.6, 0.6, 0.1, 0.37)]


def test_the_deposit_splits_at_every_face_in_proportion_to_the_path() -> None:
    grid = _grid()
    rng = np.random.default_rng(SEED + 1)
    for _ in range(300):
        p = tuple(float(c) for c in rng.uniform(0.3, 1.7, 3))
        u = _unit(rng)
        length = float(rng.uniform(0.0, 0.6))
        pieces = _filed(grid, p, u, length, 2.0)
        assert sum(piece[4] for piece in pieces) == pytest.approx(2.0, rel=1e-14)
        start = 0.0
        for px, py, pz, piece, share in pieces:
            # contiguous pieces along the chord, each inside one voxel
            assert px == pytest.approx(p[0] + u[0] * start, abs=1e-12)
            assert py == pytest.approx(p[1] + u[1] * start, abs=1e-12)
            assert pz == pytest.approx(p[2] + u[2] * start, abs=1e-12)
            assert share == pytest.approx(2.0 * piece / length, rel=1e-12, abs=1e-15)
            if piece > 1e-9:
                q = [p[k] + u[k] * (start + 0.5 * piece) for k in range(3)]
                for f in (0.02, 0.98):
                    r = [p[k] + u[k] * (start + f * piece) for k in range(3)]
                    assert grid.voxel_index(*r) == grid.voxel_index(*q)
            start += piece
        assert start == pytest.approx(length, abs=1e-12)


def test_the_split_files_the_exact_amount() -> None:
    """The last piece takes the remainder, so the books close to float64 rounding."""
    pieces = _filed(_grid(), (0.6, 0.6, 0.6), (0.3, 0.4, math.sqrt(0.75)), 0.55, 0.1)
    assert len(pieces) > 2
    total = 0.0
    for piece in pieces:
        total += piece[4]
    assert total == pytest.approx(0.1, rel=4e-16)


# --- Warp-compiled twins ----------------------------------------------------------------


@pytest.mark.warp
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.gpu)])
def test_compiled_cut_matches_the_host(device: str) -> None:
    """The float32 twin cuts the same chords at the same faces, away from float ties."""
    wp = pytest.importorskip("warp", reason="warp-lang optional dependency not installed")
    if device.startswith("cuda") and not wp.is_cuda_available():
        pytest.skip("no CUDA device")
    from pyradmc.backends.warp.physics import warp_physics

    cut_fn = warp_physics().chord_face_cut
    rng = np.random.default_rng(SEED + 2)
    density = np.ones(SHAPE)
    density[rng.random(SHAPE) < 0.3] = 1.04
    material = np.full(SHAPE, WATER, dtype=np.int32)
    material[rng.random(SHAPE) < 0.1] = LUNG
    grid = _grid(density, material)
    x_lo, y_lo, z_lo = grid.origin
    sx, sy, sz = grid.spacing
    nx, ny, nz = grid.shape

    @wp.kernel
    def probe(
        pos: wp.array(dtype=wp.vec3),
        dirs: wp.array(dtype=wp.vec3),
        lengths: wp.array(dtype=float),
        dens: wp.array3d(dtype=float),
        mats: wp.array3d(dtype=wp.uint8),
        cuts: wp.array(dtype=float),
        axes: wp.array(dtype=int),
    ):
        i = wp.tid()
        q = pos[i]
        u = dirs[i]
        ix = int(wp.floor(q[0] / sx))
        iy = int(wp.floor(q[1] / sy))
        iz = int(wp.floor(q[2] / sz))
        c, a, _first = cut_fn(
            q[0], q[1], q[2], u[0], u[1], u[2], lengths[i], False, NUDGE,
            x_lo, y_lo, z_lo, sx, sy, sz, nx, ny, nz,
            dens, mats, dens[ix, iy, iz], int(mats[ix, iy, iz]), 0.02,
        )  # fmt: skip
        cuts[i] = c
        axes[i] = a

    n = 4096
    # Starts a little off any face, so float32 names the same start voxel.
    cells = rng.integers(0, 8, size=(n, 3))
    pos = ((cells + rng.uniform(0.05, 0.95, size=(n, 3))) * 0.25).astype(np.float32)
    dirs = np.array([_unit(rng) for _ in range(n)], dtype=np.float32)
    lengths = rng.uniform(0.0, 0.8, n).astype(np.float32)
    cuts = wp.zeros(n, dtype=float, device=device)
    axes = wp.zeros(n, dtype=int, device=device)
    wp.launch(
        probe,
        dim=n,
        inputs=[
            wp.array(pos, dtype=wp.vec3, device=device),
            wp.array(dirs, dtype=wp.vec3, device=device),
            wp.array(lengths, dtype=float, device=device),
            wp.array(density.astype(np.float32), dtype=float, device=device),
            wp.array(material.astype(np.uint8), dtype=wp.uint8, device=device),
            cuts,
            axes,
        ],
        device=device,
    )
    wp.synchronize()
    dev_cuts, dev_axes = cuts.numpy(), axes.numpy()
    agree = cut_count = 0
    for i in range(n):
        p = tuple(float(c) for c in pos[i])
        u = tuple(float(c) for c in dirs[i])
        cut, axis, _ = _cut(grid, p, u, float(lengths[i]), 0.02)
        if cut >= 0.0:
            cut_count += 1
        same = (cut < 0.0) == (dev_cuts[i] < 0.0)
        if same and cut >= 0.0:
            same = abs(cut - dev_cuts[i]) < 1e-5 and axis == dev_axes[i]
        agree += same
    assert cut_count > n // 4, "the probe must exercise cuts"
    # float32 may decide a chord ending within an ulp of a face, or a near-tied
    # corner, the other way; everything else agrees.
    assert agree >= n - 8, f"{n - agree} of {n} chords cut differently"
