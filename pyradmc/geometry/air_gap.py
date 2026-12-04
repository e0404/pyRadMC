"""The air between a beam's emission plane and the patient: world data, not voxels.

An :class:`AirGap` declares that the space inside an axis-aligned box and outside
the transport grid is air, of one material and density. Without one, that space
is vacuum (AGENTS.md section 8). Like a magnetic field it is world data handed to
an engine at construction, never a run option (AGENTS.md 2.10). How a particle
crosses it is the ``air_gap`` process of :class:`~pyradmc.physics_options.PhysicsOptions`:
``"analytic"`` moves a charged particle that starts in the air to the grid surface
in one sampled Fermi-Eyges crossing (:mod:`pyradmc.physics.air`); ``"transport"``
transports every particle through the air with the voxels' physics until it
enters the grid or leaves the box (:mod:`pyradmc.transport.electron`,
:mod:`pyradmc.transport.photon`).

The air is never voxelized: its geometry is this box, and its cross-sections are
the source's row for ``material`` scaled by ``density``. The box must contain the
grid, so a particle reaching the grid from inside the box is in air all the way.

The *air region* is the box minus the grid. From a point in it, a straight path
stays in it until it enters the grid or leaves the box: :func:`air_region_distance`
is that length and :func:`air_region_face_axis` the axis of the face it ends on,
the two queries the ``"transport"`` step loops make in the air where the voxel walk
makes :func:`~pyradmc.geometry.grid.distance_to_voxel_boundary` and
:func:`~pyradmc.geometry.grid.voxel_face_axis`. Pure scalar functions, like those,
so the Warp kernels compile the same source (AGENTS.md 2.5).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

from pyradmc.data.materials import AIR, MATERIALS
from pyradmc.geometry.grid import VoxelGrid, point_inside, slab_entry_distance

if TYPE_CHECKING:
    from pyradmc.data.interface import CrossSectionSource

__all__ = [
    "AirGap",
    "air_path_length",
    "air_region_distance",
    "air_region_face_axis",
    "box_exit_axis",
    "box_exit_distance",
    "check_air_gap",
    "slab_entry_axis",
]


def air_path_length(
    x: float,
    y: float,
    z: float,
    ux: float,
    uy: float,
    uz: float,
    t_entry: float,
    x_lo: float,
    y_lo: float,
    z_lo: float,
    x_hi: float,
    y_hi: float,
    z_hi: float,
) -> float:
    """Return the length of the straight path to the grid that lies inside the air box.

    ``t_entry`` is the distance along ``u`` to the grid surface. A point inside the
    box is in air from the start; one outside first flies the vacuum to the box,
    then the rest of the way in air. Zero if the box is not reached before the grid
    (it cannot be when the box contains the grid; the guard keeps the length
    non-negative under round-off). Pure scalar: compiled for the Warp kernels too.
    """
    t_box = 0.0
    if not point_inside(x, y, z, x_lo, y_lo, z_lo, x_hi, y_hi, z_hi):
        t_box = slab_entry_distance(x, y, z, ux, uy, uz, x_lo, y_lo, z_lo, x_hi, y_hi, z_hi)
    return max(t_entry - t_box, 0.0)


def box_exit_distance(
    x: float,
    y: float,
    z: float,
    ux: float,
    uy: float,
    uz: float,
    x_lo: float,
    y_lo: float,
    z_lo: float,
    x_hi: float,
    y_hi: float,
    z_hi: float,
) -> float:
    """Distance along (ux, uy, uz) from a point inside a box to its surface.

    The minimum over the axes of the distance to the face the direction points at.
    Clamped non-negative, like
    :func:`~pyradmc.geometry.grid.distance_to_voxel_boundary` and for the same
    reason: a point a rounding residue outside reads as on the face, and the
    caller's nudge carries it across instead of a negative step.
    """
    result = math.inf
    if ux > 0.0:
        result = min(result, (x_hi - x) / ux)
    elif ux < 0.0:
        result = min(result, (x_lo - x) / ux)
    if uy > 0.0:
        result = min(result, (y_hi - y) / uy)
    elif uy < 0.0:
        result = min(result, (y_lo - y) / uy)
    if uz > 0.0:
        result = min(result, (z_hi - z) / uz)
    elif uz < 0.0:
        result = min(result, (z_lo - z) / uz)
    return max(result, 0.0)


def box_exit_axis(
    x: float,
    y: float,
    z: float,
    ux: float,
    uy: float,
    uz: float,
    x_lo: float,
    y_lo: float,
    z_lo: float,
    x_hi: float,
    y_hi: float,
    z_hi: float,
) -> int:
    """Axis (0, 1, 2) of the face :func:`box_exit_distance` measures to.

    The first axis attaining the minimum: the tie-break of
    :func:`~pyradmc.geometry.grid.voxel_face_axis`.
    """
    best = math.inf
    axis = 0
    if ux > 0.0:
        best = (x_hi - x) / ux
    elif ux < 0.0:
        best = (x_lo - x) / ux
    d = math.inf
    if uy > 0.0:
        d = (y_hi - y) / uy
    elif uy < 0.0:
        d = (y_lo - y) / uy
    if d < best:
        best = d
        axis = 1
    d = math.inf
    if uz > 0.0:
        d = (z_hi - z) / uz
    elif uz < 0.0:
        d = (z_lo - z) / uz
    if d < best:
        axis = 2
    return axis


def slab_entry_axis(
    x: float,
    y: float,
    z: float,
    ux: float,
    uy: float,
    uz: float,
    x_lo: float,
    y_lo: float,
    z_lo: float,
    x_hi: float,
    y_hi: float,
    z_hi: float,
) -> int:
    """Axis (0, 1, 2) of the face a path from outside enters a box by.

    The axis whose entry plane is crossed last, which is where the slab clipping of
    :func:`~pyradmc.geometry.grid.slab_entry_distance` takes its distance from. The
    later axis wins a tie, so a point on an upper face heading in (outside, under the
    half-open convention) enters by that face at zero distance. Meaningful only where
    that distance is finite.
    """
    t_near = 0.0
    axis = 0
    if ux != 0.0:
        t1 = min((x_lo - x) / ux, (x_hi - x) / ux)
        if t1 >= t_near:
            t_near = t1
            axis = 0
    if uy != 0.0:
        t1 = min((y_lo - y) / uy, (y_hi - y) / uy)
        if t1 >= t_near:
            t_near = t1
            axis = 1
    if uz != 0.0:
        t1 = min((z_lo - z) / uz, (z_hi - z) / uz)
        if t1 >= t_near:
            axis = 2
    return axis


def air_region_distance(
    x: float,
    y: float,
    z: float,
    ux: float,
    uy: float,
    uz: float,
    g_x_lo: float,
    g_y_lo: float,
    g_z_lo: float,
    g_x_hi: float,
    g_y_hi: float,
    g_z_hi: float,
    a_x_lo: float,
    a_y_lo: float,
    a_z_lo: float,
    a_x_hi: float,
    a_y_hi: float,
    a_z_hi: float,
) -> float:
    """Distance along u from a point in the air region to the end of the region.

    The air region is the air box ``a_*`` minus the grid ``g_*``: a straight path in
    it ends where it enters the grid or, if that comes first, where it leaves the
    box. The caller guarantees the point is in the box and outside the grid.
    """
    t_grid = slab_entry_distance(
        x, y, z, ux, uy, uz, g_x_lo, g_y_lo, g_z_lo, g_x_hi, g_y_hi, g_z_hi
    )
    t_box = box_exit_distance(x, y, z, ux, uy, uz, a_x_lo, a_y_lo, a_z_lo, a_x_hi, a_y_hi, a_z_hi)
    return min(t_grid, t_box)


def air_region_face_axis(
    x: float,
    y: float,
    z: float,
    ux: float,
    uy: float,
    uz: float,
    g_x_lo: float,
    g_y_lo: float,
    g_z_lo: float,
    g_x_hi: float,
    g_y_hi: float,
    g_z_hi: float,
    a_x_lo: float,
    a_y_lo: float,
    a_z_lo: float,
    a_x_hi: float,
    a_y_hi: float,
    a_z_hi: float,
) -> int:
    """Axis of the face :func:`air_region_distance` ends on: the grid's or the box's.

    The grid's entry face when the path reaches the grid no later than the box
    surface, else the box's exit face. A nudge along that face's normal in the sense
    of travel (:func:`~pyradmc.geometry.grid.nudge_across_face`) carries the
    particle into the grid, or out of the world.
    """
    t_grid = slab_entry_distance(
        x, y, z, ux, uy, uz, g_x_lo, g_y_lo, g_z_lo, g_x_hi, g_y_hi, g_z_hi
    )
    t_box = box_exit_distance(x, y, z, ux, uy, uz, a_x_lo, a_y_lo, a_z_lo, a_x_hi, a_y_hi, a_z_hi)
    if t_grid <= t_box:
        return slab_entry_axis(x, y, z, ux, uy, uz, g_x_lo, g_y_lo, g_z_lo, g_x_hi, g_y_hi, g_z_hi)
    return box_exit_axis(x, y, z, ux, uy, uz, a_x_lo, a_y_lo, a_z_lo, a_x_hi, a_y_hi, a_z_hi)


@dataclass(frozen=True)
class AirGap:
    """Air inside the box ``[lower, upper)`` and outside the transport grid.

    Parameters
    ----------
    lower, upper
        Box corners in the engine frame, cm. It must contain the transport grid;
        put the beam's emission plane inside it to have the whole flight in air.
    density
        Mass density of the air, g/cm^3; the registry's dry air by default.
    material
        Registry index of the air's material; the cross-section source must answer
        for it (both the tabulated and the analytic source answer for air).
    """

    lower: tuple[float, float, float]
    upper: tuple[float, float, float]
    density: float = MATERIALS[AIR].density
    material: int = AIR

    def __post_init__(self) -> None:
        """Normalize the corners to floats and refuse an empty box or a bad density."""
        lower = tuple(float(c) for c in self.lower)
        upper = tuple(float(c) for c in self.upper)
        if len(lower) != 3 or len(upper) != 3:
            raise ValueError("lower and upper must be three coordinates each")
        if any(not lo < hi for lo, hi in zip(lower, upper, strict=True)):
            raise ValueError(f"empty air box: lower={lower}, upper={upper}")
        if not (math.isfinite(self.density) and self.density > 0.0):
            raise ValueError(f"air density must be positive, got {self.density}")
        if not 0 <= self.material < len(MATERIALS):
            raise ValueError(f"material index {self.material} not in the registry")
        object.__setattr__(self, "lower", lower)
        object.__setattr__(self, "upper", upper)

    def covers(self, grid: VoxelGrid) -> bool:
        """Whether the box contains the transport grid."""
        return all(
            lo <= g_lo and g_hi <= hi
            for lo, hi, g_lo, g_hi in zip(
                self.lower, self.upper, grid.origin, grid.upper_corner, strict=True
            )
        )

    def contains(self, x: float, y: float, z: float) -> bool:
        """Whether the position lies inside the box (upper faces excluded), grid included."""
        return point_inside(x, y, z, *self.lower, *self.upper)

    def region_step(
        self, grid: VoxelGrid, x: float, y: float, z: float, ux: float, uy: float, uz: float
    ) -> tuple[float, int]:
        """Return :func:`air_region_distance` and :func:`air_region_face_axis` for ``grid``."""
        args = (x, y, z, ux, uy, uz, *grid.origin, *grid.upper_corner, *self.lower, *self.upper)
        return air_region_distance(*args), air_region_face_axis(*args)

    def path_length(
        self, x: float, y: float, z: float, ux: float, uy: float, uz: float, t_entry: float
    ) -> float:
        """Return the in-air length of a straight path of ``t_entry`` to the grid."""
        return air_path_length(x, y, z, ux, uy, uz, t_entry, *self.lower, *self.upper)

    @property
    def provenance(self) -> str:
        """One line naming the box, the material and the density, for a result's record."""
        return (
            f"air gap {MATERIALS[self.material].name} at {self.density:.6g} g/cm3, "
            f"box {self.lower} to {self.upper} cm"
        )


def check_air_gap(air_gap: AirGap, grid: VoxelGrid, cross_sections: CrossSectionSource) -> None:
    """Refuse an air gap an engine cannot use.

    That is one whose box does not contain the grid, or whose air the cross-section
    source has no data for. Both engines run it at construction.
    """
    if not air_gap.covers(grid):
        raise ValueError(
            f"the air-gap box {air_gap.lower} to {air_gap.upper} cm does not contain the "
            f"transport grid {grid.origin} to {grid.upper_corner} cm"
        )
    if not 0 <= air_gap.material < cross_sections.n_materials:
        raise ValueError(
            f"the air-gap material {MATERIALS[air_gap.material].name!r} (index "
            f"{air_gap.material}) is beyond the cross-section source's "
            f"{cross_sections.n_materials} material(s); a tabulated source compiled for "
            "the registry answers for every registry material, the analytic source for "
            "the low-Z media up to cortical bone"
        )
