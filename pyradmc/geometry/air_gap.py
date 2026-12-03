"""The air between a beam's emission plane and the patient: world data, not voxels.

An :class:`AirGap` declares that the space inside an axis-aligned box and outside
the transport grid is air, of one material and density. Without one, that space
is vacuum (AGENTS.md section 8). Like a magnetic field it is world data handed to
an engine at construction, never a run option (AGENTS.md 2.10). How a particle
crosses it is the ``air_gap`` process of :class:`~pyradmc.physics_options.PhysicsOptions`:
``"analytic"`` moves a charged particle that starts in the air to the grid surface
in one sampled Fermi-Eyges crossing (:mod:`pyradmc.physics.air`).

The air is never voxelized: its geometry is this box, and its cross-sections are
the source's row for ``material`` scaled by ``density``. The box must contain the
grid, so a particle reaching the grid from inside the box is in air all the way.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

from pyradmc.data.materials import AIR, MATERIALS
from pyradmc.geometry.grid import VoxelGrid, point_inside, slab_entry_distance

if TYPE_CHECKING:
    from pyradmc.data.interface import CrossSectionSource

__all__ = ["AirGap", "air_path_length", "check_air_gap"]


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
