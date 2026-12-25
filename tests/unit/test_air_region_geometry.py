"""Navigation in the air region: inside the air-gap box and outside the grid.

The ``"transport"`` air-gap model moves particles through the air with the
voxels' physics, and its geometry is two boxes: the grid, which the air surrounds,
and the air box, whose surface is the end of the world. From a point in the air,
the region ends where a straight path first enters the grid or leaves the box;
the face it ends on is the one a crossing nudge goes across, along its normal.
Pure scalar functions, compiled for the Warp kernels too (AGENTS.md 2.5).
"""

from __future__ import annotations

import math

import pytest

from pyradmc.geometry.air_gap import (
    AirGap,
    air_region_distance,
    air_region_face_axis,
    box_exit_axis,
    box_exit_distance,
    slab_entry_axis,
)
from pyradmc.geometry.grid import nudge_across_face, point_inside, slab_entry_distance
from tests.conftest import SEED

GRID = (0.0, 0.0, 0.0, 10.0, 10.0, 10.0)
BOX = (-20.0, -20.0, -50.0, 30.0, 30.0, 10.0)


def _unit(ux: float, uy: float, uz: float) -> tuple[float, float, float]:
    n = math.sqrt(ux * ux + uy * uy + uz * uz)
    return ux / n, uy / n, uz / n


class TestBoxExit:
    @pytest.mark.parametrize(
        ("point", "u", "distance", "axis"),
        [
            ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), 30.0, 0),
            ((0.0, 0.0, 0.0), (0.0, -1.0, 0.0), 20.0, 1),
            ((0.0, 0.0, 0.0), (0.0, 0.0, -1.0), 50.0, 2),
            ((25.0, 0.0, 0.0), _unit(1.0, 0.0, 1.0), 5.0 * math.sqrt(2.0), 0),
            ((0.0, 0.0, 5.0), _unit(0.0, 1.0, 1.0), 5.0 * math.sqrt(2.0), 2),
        ],
    )
    def test_distance_and_axis(self, point, u, distance, axis) -> None:
        assert box_exit_distance(*point, *u, *BOX) == pytest.approx(distance, rel=1e-12)
        assert box_exit_axis(*point, *u, *BOX) == axis

    def test_on_the_face_heading_out_is_zero(self) -> None:
        assert box_exit_distance(30.0 - 1e-12, 0.0, 0.0, 1.0, 0.0, 0.0, *BOX) >= 0.0
        assert box_exit_distance(-20.0, 0.0, 0.0, -1.0, 0.0, 0.0, *BOX) == 0.0

    def test_never_negative(self) -> None:
        """A point a rounding residue outside reads as on the face, like the voxel walk."""
        assert box_exit_distance(30.0 + 1e-9, 0.0, 0.0, 1.0, 0.0, 0.0, *BOX) == 0.0


class TestSlabEntryAxis:
    @pytest.mark.parametrize(
        ("point", "u", "axis"),
        [
            ((-5.0, 5.0, 5.0), (1.0, 0.0, 0.0), 0),
            ((5.0, 15.0, 5.0), (0.0, -1.0, 0.0), 1),
            ((5.0, 5.0, -30.0), (0.0, 0.0, 1.0), 2),
            ((-1.0, 5.0, -3.0), _unit(0.5, 0.0, 1.0), 2),  # the z plane is crossed last
            ((-3.0, 5.0, -1.0), _unit(1.0, 0.0, 0.5), 0),
        ],
    )
    def test_axis_of_the_entry_face(self, point, u, axis) -> None:
        assert slab_entry_axis(*point, *u, *GRID) == axis

    def test_on_an_upper_face_heading_in(self) -> None:
        """Upper faces are outside: a point on one, heading in, enters there at zero."""
        assert slab_entry_distance(5.0, 5.0, 10.0, 0.0, 0.0, -1.0, *GRID) == 0.0
        assert slab_entry_axis(5.0, 5.0, 10.0, 0.0, 0.0, -1.0, *GRID) == 2


class TestAirRegion:
    def test_upstream_of_the_grid_ends_on_its_face(self) -> None:
        args = (5.0, 5.0, -40.0, 0.0, 0.0, 1.0, *GRID, *BOX)
        assert air_region_distance(*args) == pytest.approx(40.0)
        assert air_region_face_axis(*args) == 2

    def test_aimed_past_the_grid_ends_on_the_box(self) -> None:
        args = (-10.0, 5.0, 5.0, 0.0, -1.0, 0.0, *GRID, *BOX)
        assert air_region_distance(*args) == pytest.approx(25.0)
        assert air_region_face_axis(*args) == 1

    def test_backscattered_out_of_the_grid_ends_on_the_box(self) -> None:
        args = (5.0, 5.0, -1e-4, 0.0, 0.0, -1.0, *GRID, *BOX)
        assert air_region_distance(*args) == pytest.approx(50.0 - 1e-4)
        assert air_region_face_axis(*args) == 2

    @pytest.mark.parametrize(
        ("point", "u"),
        [
            ((5.0, 5.0, -40.0), (0.0, 0.0, 1.0)),
            ((-3.0, 4.0, -2.0), _unit(1.0, 0.1, 0.4)),
            ((12.0, 3.0, 5.0), _unit(-1.0, 0.2, -0.1)),
            ((5.0, 5.0, 10.0), (0.0, 0.0, -1.0)),  # on the grid's upper face
        ],
    )
    def test_a_nudge_across_the_face_enters_the_grid(self, point, u) -> None:
        t = air_region_distance(*point, *u, *GRID, *BOX)
        axis = air_region_face_axis(*point, *u, *GRID, *BOX)
        x, y, z = (p + t * c for p, c in zip(point, u, strict=True))
        dx, dy, dz = nudge_across_face(axis, *u, 1.0e-4)
        assert point_inside(x + dx, y + dy, z + dz, *GRID)

    @pytest.mark.parametrize(
        ("point", "u"),
        [
            ((5.0, 5.0, -40.0), (0.0, 0.0, -1.0)),
            ((-3.0, 4.0, -2.0), _unit(-1.0, 0.1, -0.4)),
            ((25.0, 5.0, 9.99), (0.0, 0.0, 1.0)),  # the box face the grid's lies in
        ],
    )
    def test_a_nudge_across_the_face_leaves_the_box(self, point, u) -> None:
        t = air_region_distance(*point, *u, *GRID, *BOX)
        axis = air_region_face_axis(*point, *u, *GRID, *BOX)
        x, y, z = (p + t * c for p, c in zip(point, u, strict=True))
        dx, dy, dz = nudge_across_face(axis, *u, 1.0e-4)
        assert not point_inside(x + dx, y + dy, z + dz, *BOX)


class TestAirGapContains:
    def test_half_open_box(self) -> None:
        gap = AirGap(lower=BOX[:3], upper=BOX[3:])
        assert gap.contains(-20.0, -20.0, -50.0)
        assert not gap.contains(30.0, 0.0, 0.0)
        assert gap.contains(5.0, 5.0, 5.0)  # the grid is inside the box


class TestCompiledForWarp:
    """The kernels compile this source: float32 distances and the same faces."""

    @pytest.mark.warp
    @pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.gpu)])
    def test_matches_the_host(self, device: str) -> None:
        import numpy as np

        wp = pytest.importorskip("warp", reason="warp-lang optional dependency not installed")
        if device.startswith("cuda") and not wp.is_cuda_available():
            pytest.skip("no CUDA device")
        from pyradmc.backends.warp.physics import warp_physics

        physics = warp_physics()
        distance_fn, axis_fn = physics.air_region_distance, physics.air_region_face_axis

        @wp.kernel
        def evaluate(
            points: wp.array(dtype=wp.vec3),
            directions: wp.array(dtype=wp.vec3),
            distances: wp.array(dtype=float),
            axes: wp.array(dtype=int),
        ):
            i = wp.tid()
            p = points[i]
            u = directions[i]
            distances[i] = distance_fn(
                p[0], p[1], p[2], u[0], u[1], u[2],
                0.0, 0.0, 0.0, 10.0, 10.0, 10.0,
                -20.0, -20.0, -50.0, 30.0, 30.0, 10.0,
            )  # fmt: skip
            axes[i] = axis_fn(
                p[0], p[1], p[2], u[0], u[1], u[2],
                0.0, 0.0, 0.0, 10.0, 10.0, 10.0,
                -20.0, -20.0, -50.0, 30.0, 30.0, 10.0,
            )  # fmt: skip

        rng = np.random.default_rng(SEED)
        points = rng.uniform((-20.0, -20.0, -50.0), (30.0, 30.0, 10.0), size=(4000, 3))
        points = points[[not point_inside(*p, *GRID) for p in points]]
        directions = rng.normal(size=(len(points), 3))
        directions /= np.linalg.norm(directions, axis=1)[:, None]
        n = len(points)
        dist = wp.zeros(n, dtype=float, device=device)
        axes = wp.zeros(n, dtype=int, device=device)
        wp.launch(
            evaluate,
            dim=n,
            inputs=[
                wp.array(points.astype(np.float32), dtype=wp.vec3, device=device),
                wp.array(directions.astype(np.float32), dtype=wp.vec3, device=device),
                dist,
                axes,
            ],
            device=device,
        )
        host = [
            air_region_distance(*p.astype(np.float32), *u.astype(np.float32), *GRID, *BOX)
            for p, u in zip(points, directions, strict=True)
        ]
        host_axes = [
            air_region_face_axis(*p.astype(np.float32), *u.astype(np.float32), *GRID, *BOX)
            for p, u in zip(points, directions, strict=True)
        ]
        np.testing.assert_allclose(dist.numpy(), host, rtol=1e-4, atol=1e-4)
        assert np.mean(axes.numpy() == np.array(host_axes)) > 0.999
