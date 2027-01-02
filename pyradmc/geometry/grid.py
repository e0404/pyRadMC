"""Rectilinear voxel grid.

The only geometry this engine will ever have (AGENTS.md section 6): axis-aligned
voxels, per-voxel mass density and material index. Woodcock (delta) tracking removes
the need for surface crossing logic; the transport loop only ever asks "which voxel am
I in and what is there" (see :mod:`pyradmc.transport.photon`).

The point queries live in pure scalar module-level functions (AGENTS.md section 2.5)
that the :class:`VoxelGrid` methods delegate to and the Warp kernels compile directly,
so the half-open voxel convention and the slab-clipping edge cases have exactly one
definition. A convention drift between host and kernel geometry would move dose by one
voxel at every boundary — the single source is the guard.

Lengths are in cm, densities in g/cm^3.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np

from pyradmc.data.handles import DensityMap, MaterialMap
from pyradmc.data.material_table import DEFAULT_MATERIAL_TABLE, MaterialTable
from pyradmc.data.materials import WATER

if TYPE_CHECKING:
    from pyradmc.data.interface import CrossSectionSource

__all__ = [
    "VoxelGrid",
    "chord_face_cut",
    "chord_voxel_step",
    "distance_to_voxel_boundary",
    "nudge_across_face",
    "override_region",
    "point_axis_index",
    "point_inside",
    "slab_entry_distance",
    "voxel_face_axis",
    "voxels_match",
]


def point_inside(
    x: float,
    y: float,
    z: float,
    x_lo: float,
    y_lo: float,
    z_lo: float,
    x_hi: float,
    y_hi: float,
    z_hi: float,
) -> bool:
    """Half-open box containment: lower faces inside, upper faces outside.

    The convention is test-pinned (see :class:`VoxelGrid`); every containment
    decision on every target goes through this one comparison chain.
    """
    if x < x_lo or x >= x_hi:
        return False
    if y < y_lo or y >= y_hi:
        return False
    return not (z < z_lo or z >= z_hi)


def point_axis_index(position: float, origin: float, spacing: float, n: int) -> int:
    """Voxel index along one axis for a position the caller guarantees inside.

    ``floor`` (not ``int()``, which truncates toward zero) keeps the half-open
    convention correct for positions below the origin during the containment
    check race — identical semantics on the host and under Warp, where
    ``int(math.floor(...))`` compiles to a floor-then-cast.

    The result is clamped to ``[0, n - 1]``. A position within a rounding ULP of
    the upper face passes :func:`point_inside` (``pos < hi``) yet
    ``floor((pos - origin) / spacing)`` can round up to ``n`` — notably in float32
    under Warp — which would index out of bounds; the clamp keeps that point in its
    (last) voxel. Only such ULP-edge points are affected, so the half-open
    convention is unchanged for every interior point (test-pinned).
    """
    # Host math.floor already returns int, but the Warp compile of this same
    # source gets a float32 floor; the cast is what makes both return an index.
    idx = int(math.floor((position - origin) / spacing))  # noqa: RUF046
    if idx < 0:
        return 0
    if idx >= n:
        return n - 1
    return idx


def slab_entry_distance(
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
    """Distance along (ux, uy, uz) from an *outside* point to the box; inf if missed.

    Standard axis-aligned slab clipping, unrolled per axis so the same source
    compiles under Warp (AGENTS.md 2.5). The accumulation order (x, then y, then z)
    is fixed; the :class:`VoxelGrid` method delegates here, so host and kernel
    cannot disagree about grazing rays.
    """
    t_near = 0.0
    t_far = math.inf

    if ux == 0.0:
        if x < x_lo or x >= x_hi:
            return math.inf
    else:
        t1 = (x_lo - x) / ux
        t2 = (x_hi - x) / ux
        if t1 > t2:
            t_swap = t1
            t1 = t2
            t2 = t_swap
        t_near = max(t_near, t1)
        t_far = min(t_far, t2)

    if uy == 0.0:
        if y < y_lo or y >= y_hi:
            return math.inf
    else:
        t1 = (y_lo - y) / uy
        t2 = (y_hi - y) / uy
        if t1 > t2:
            t_swap = t1
            t1 = t2
            t2 = t_swap
        t_near = max(t_near, t1)
        t_far = min(t_far, t2)

    if uz == 0.0:
        if z < z_lo or z >= z_hi:
            return math.inf
    else:
        t1 = (z_lo - z) / uz
        t2 = (z_hi - z) / uz
        if t1 > t2:
            t_swap = t1
            t1 = t2
            t2 = t_swap
        t_near = max(t_near, t1)
        t_far = min(t_far, t2)

    if t_near > t_far or t_far <= 0.0:
        return math.inf
    return t_near


def distance_to_voxel_boundary(
    x: float,
    y: float,
    z: float,
    ux: float,
    uy: float,
    uz: float,
    x_lo: float,
    y_lo: float,
    z_lo: float,
    sx: float,
    sy: float,
    sz: float,
    nx: int,
    ny: int,
    nz: int,
) -> float:
    """Distance along (ux, uy, uz) from an interior point to the next voxel face.

    The electron condensed-history loop caps each substep at this distance so a
    substep never spans two voxels: its density and material — which drive the
    continuous energy loss, multiple scattering and interaction sampling — then match
    the voxel the electron is actually in, instead of plowing one voxel's stopping
    power across a boundary and depositing it into the neighbour's mass (the
    single-voxel interface-dose artifact this removes). Pure and scalar so the
    reference loop and the Warp kernel share one definition (AGENTS.md 2.5); the
    caller guarantees the point is inside the grid, so the per-axis voxel index is in
    range and the minimum over axes is finite for any real direction.

    Half-open voxels are lower-inclusive: a point exactly on a face belongs to the
    upper voxel, so moving further up measures a full voxel while moving back down the
    same axis measures zero. The loop biases each boundary-limited step just past the
    face (:data:`pyradmc.transport.electron.BOUNDARY_NUDGE_CM`) so that degenerate
    zero cannot recur into a stall.

    **The result is clamped non-negative.** A distance to the exit face of the
    voxel a point is assigned to is non-negative by definition; a negative value
    can only be float rounding, and it is not a harmless nit. In the sub-ulp
    band around a face, ``point_axis_index`` can round *up* to the voxel whose
    recomputed lower face lies half an ulp above the position, making
    ``(face - coord) / u`` negative — and a grazing direction amplifies the
    face error by ``1/|u|`` past any fixed nudge (measured -6e-5 in float32 at
    ``|u| = 0.0088`` on the 3 mm thorax grid). An electron substep capped by
    that value has *negative* length: no energy loss, a position frozen below
    one ulp, and under the Goudsmit-Saunderson model — whose zero-step guard
    returns exactly forward — a frozen direction too, a self-sustaining fixed
    point that held single GPU lanes for over 1e6 iterations (one launch
    measured at 126.9 s against a 10.8 ms median). Clamping restores the
    definition: the point is treated as *on* the face, and the caller's nudge
    carries it across. Test-pinned in float32 with the measured trap state
    (``tests/physics/test_warp_boundary_distance.py``).
    """
    result = math.inf

    ix = point_axis_index(x, x_lo, sx, nx)
    if ux > 0.0:
        result = min(result, (x_lo + float(ix + 1) * sx - x) / ux)
    elif ux < 0.0:
        result = min(result, (x_lo + float(ix) * sx - x) / ux)

    iy = point_axis_index(y, y_lo, sy, ny)
    if uy > 0.0:
        result = min(result, (y_lo + float(iy + 1) * sy - y) / uy)
    elif uy < 0.0:
        result = min(result, (y_lo + float(iy) * sy - y) / uy)

    iz = point_axis_index(z, z_lo, sz, nz)
    if uz > 0.0:
        result = min(result, (z_lo + float(iz + 1) * sz - z) / uz)
    elif uz < 0.0:
        result = min(result, (z_lo + float(iz) * sz - z) / uz)

    return max(result, 0.0)


def voxel_face_axis(
    x: float,
    y: float,
    z: float,
    ux: float,
    uy: float,
    uz: float,
    x_lo: float,
    y_lo: float,
    z_lo: float,
    sx: float,
    sy: float,
    sz: float,
    nx: int,
    ny: int,
    nz: int,
) -> int:
    """Axis (0, 1, 2) of the voxel face :func:`distance_to_voxel_boundary` measures to.

    Same per-axis exit distances, same tie-breaking (the first axis attaining the
    minimum), so a chord truncated at that distance ends on the face normal to this
    axis. The electron loop carries a particle across a face it has reached by a
    nudge along that normal (:func:`nudge_across_face`) rather than along its
    direction: at grazing incidence the normal component of a direction-aligned
    micron is below one float32 ulp of the coordinate, the position does not move,
    and a particle that reaches the face with no in-voxel path left — a bent chord
    under a magnetic field cut at the face, whose substep then ends without a hinge
    — sits there for ever (measured 2026-10-18: a water / air slab at 1.5 T ran 7.6x
    slower on the GPU and not at all slower in float64).
    """
    best = math.inf
    axis = 0

    ix = point_axis_index(x, x_lo, sx, nx)
    if ux > 0.0:
        best = (x_lo + float(ix + 1) * sx - x) / ux
    elif ux < 0.0:
        best = (x_lo + float(ix) * sx - x) / ux

    iy = point_axis_index(y, y_lo, sy, ny)
    d = math.inf
    if uy > 0.0:
        d = (y_lo + float(iy + 1) * sy - y) / uy
    elif uy < 0.0:
        d = (y_lo + float(iy) * sy - y) / uy
    if d < best:
        best = d
        axis = 1

    iz = point_axis_index(z, z_lo, sz, nz)
    d = math.inf
    if uz > 0.0:
        d = (z_lo + float(iz + 1) * sz - z) / uz
    elif uz < 0.0:
        d = (z_lo + float(iz) * sz - z) / uz
    if d < best:
        axis = 2

    return axis


def nudge_across_face(
    axis: int, ux: float, uy: float, uz: float, length: float
) -> tuple[float, float, float]:
    """Displacement of ``length`` along the normal of the face on ``axis``.

    In the sense of travel along that axis; a negative ``length`` steps back. See
    :func:`voxel_face_axis` for why the nudge is taken along the normal.
    """
    dx = 0.0
    dy = 0.0
    dz = 0.0
    if axis == 0:
        dx = length if ux > 0.0 else -length
    elif axis == 1:
        dy = length if uy > 0.0 else -length
    else:
        dz = length if uz > 0.0 else -length
    return dx, dy, dz


def voxels_match(
    density: DensityMap,
    material: MaterialMap,
    ix: int,
    iy: int,
    iz: int,
    rho: float,
    mat: int,
    tolerance: float,
) -> bool:
    """Whether voxel ``(ix, iy, iz)`` holds the medium ``(rho, mat)``, to ``tolerance``.

    The same material index, and a density within ``tolerance`` of ``rho``,
    relatively: ``|rho_v - rho| <= tolerance * rho``. Zero asks for the identical
    density; a negative tolerance matches nothing. The caller guarantees the index
    is inside the grid. Used by :func:`chord_face_cut`: a hinge chord is not cut at a
    face into a matching voxel (maintainer decision 2026-12-18).
    """
    if int(material[ix, iy, iz]) != mat:
        return False
    return abs(float(density[ix, iy, iz]) - rho) <= tolerance * rho


def chord_voxel_step(
    x: float,
    y: float,
    z: float,
    ux: float,
    uy: float,
    uz: float,
    ix: int,
    iy: int,
    iz: int,
    axis: int,
    x_lo: float,
    y_lo: float,
    z_lo: float,
    sx: float,
    sy: float,
    sz: float,
) -> tuple[int, int, int, float, int]:
    """Step a straight chord across a face into the next voxel; where it leaves that one.

    ``(x, y, z)`` is the chord's start and ``(ux, uy, uz)`` its direction; voxel
    ``(ix, iy, iz)`` is left through its face on ``axis``, in the sense of travel.
    Returns the entered voxel's indices, the distance along the chord *from its
    start* to where it leaves the entered voxel, and the axis of that face (the first
    axis attaining the minimum, as :func:`voxel_face_axis`). The per-axis distances
    are those of :func:`distance_to_voxel_boundary`, with the voxel carried rather
    than recomputed from a position, so a walk of several faces never depends on a
    rounded intermediate point. The indices are not range-checked: the entered voxel
    may lie outside the grid, which the caller tests.

    Pure and scalar, so the reference loop and the Warp kernel walk a chord through
    the same faces (AGENTS.md 2.5).
    """
    if axis == 0:
        ix = ix + 1 if ux > 0.0 else ix - 1
    elif axis == 1:
        iy = iy + 1 if uy > 0.0 else iy - 1
    else:
        iz = iz + 1 if uz > 0.0 else iz - 1

    best = math.inf
    exit_axis = 0
    if ux > 0.0:
        best = (x_lo + float(ix + 1) * sx - x) / ux
    elif ux < 0.0:
        best = (x_lo + float(ix) * sx - x) / ux
    d = math.inf
    if uy > 0.0:
        d = (y_lo + float(iy + 1) * sy - y) / uy
    elif uy < 0.0:
        d = (y_lo + float(iy) * sy - y) / uy
    if d < best:
        best = d
        exit_axis = 1
    d = math.inf
    if uz > 0.0:
        d = (z_lo + float(iz + 1) * sz - z) / uz
    elif uz < 0.0:
        d = (z_lo + float(iz) * sz - z) / uz
    if d < best:
        best = d
        exit_axis = 2
    return ix, iy, iz, max(best, 0.0), exit_axis


def chord_face_cut(
    x: float,
    y: float,
    z: float,
    ux: float,
    uy: float,
    uz: float,
    length: float,
    face_limited: bool,
    nudge: float,
    x_lo: float,
    y_lo: float,
    z_lo: float,
    sx: float,
    sy: float,
    sz: float,
    nx: int,
    ny: int,
    nz: int,
    density: DensityMap,
    material: MaterialMap,
    rho: float,
    mat: int,
    tolerance: float,
) -> tuple[float, int, float]:
    """Where a hinge chord is cut at a voxel face: ``(cut, axis, first)``.

    ``cut`` is the distance along the chord to the face it stops on, with ``axis``
    that face's normal, or negative when the chord is walked in full. ``first`` is
    the distance to the first face along the chord,
    :func:`distance_to_voxel_boundary` from its start, whatever happens.

    The rule (maintainer decision 2026-12-18, docs/decisions.md "Chords across
    matching voxels"): a chord is not cut at a face whose next voxel matches the
    substep's medium ``(rho, mat)`` (:func:`voxels_match`); it is cut at the first
    face whose next voxel does not, or that leaves the grid. Every voxel the chord
    enters is checked, so a chord past an edge or a corner crosses only through
    matching voxels. What does not cross into a matching voxel is cut exactly as
    before, the second-leg interface rule of the random hinge:

    - a chord that reaches its first face (``length >= first``) is cut there unless
      the next voxel matches;
    - a ``face_limited`` chord that ends within ``nudge`` short of its first face is
      stretched onto it and cut there, matching or not: the substep was capped at
      that face, and a rounding residue short of it would otherwise leave the
      particle on the face for ever.

    And one rule for an uncut chord: if it ends within ``nudge`` past the last face
    it crossed, it is cut on that face instead. The loop then carries the particle
    across by the nudge along the face normal, which float32 always resolves; an end
    point a fraction of a micron past the face can round back onto it, and a chord
    of no length would then cross that face for ever. The path given up is less
    than the nudge, which the next substep charges in the matching voxel.

    A negative ``tolerance`` matches nothing: every face cuts, the rule before the
    decision, bit for bit (test-pinned). The caller guarantees the start is inside
    the grid and that ``length`` is non-negative.
    """
    first = distance_to_voxel_boundary(
        x, y, z, ux, uy, uz, x_lo, y_lo, z_lo, sx, sy, sz, nx, ny, nz
    )
    if length < first:
        if face_limited and first - length <= nudge:
            axis = voxel_face_axis(x, y, z, ux, uy, uz, x_lo, y_lo, z_lo, sx, sy, sz, nx, ny, nz)
            return first, axis, first
        return -1.0, 0, first
    axis = voxel_face_axis(x, y, z, ux, uy, uz, x_lo, y_lo, z_lo, sx, sy, sz, nx, ny, nz)
    ix = point_axis_index(x, x_lo, sx, nx)
    iy = point_axis_index(y, y_lo, sy, ny)
    iz = point_axis_index(z, z_lo, sz, nz)
    t = first
    while True:
        jx, jy, jz, t_next, next_axis = chord_voxel_step(
            x, y, z, ux, uy, uz, ix, iy, iz, axis, x_lo, y_lo, z_lo, sx, sy, sz
        )
        if jx < 0 or jx >= nx or jy < 0 or jy >= ny or jz < 0 or jz >= nz:
            return t, axis, first
        if not voxels_match(density, material, jx, jy, jz, rho, mat, tolerance):
            return t, axis, first
        if length < t_next:
            if length - t < nudge:
                return t, axis, first
            return -1.0, 0, first
        ix = jx
        iy = jy
        iz = jz
        t = t_next
        axis = next_axis


@dataclass(frozen=True)
class VoxelGrid:
    """Axis-aligned voxel grid with per-voxel density and material.

    Voxels are half-open boxes: a position on an internal boundary belongs to the
    voxel on the upper side, and positions on the upper outer faces are outside. This
    convention is test-pinned; changing it moves dose by one voxel at every boundary.

    Attributes
    ----------
    shape
        Number of voxels along (x, y, z).
    spacing
        Voxel edge lengths in cm.
    origin
        Position of the lower corner of voxel (0, 0, 0), in cm.
    density
        Mass density per voxel in g/cm^3, shape ``shape``.
    material
        Material index per voxel, a row of ``material_table``, shape ``shape``.
    material_table
        The materials the indices name, the registry by default. The engines refuse a
        cross-section source built over another table (:func:`check_grid_materials`).
    """

    shape: tuple[int, int, int]
    spacing: tuple[float, float, float]
    density: np.ndarray
    material: np.ndarray
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0)
    material_table: MaterialTable = DEFAULT_MATERIAL_TABLE

    def __post_init__(self) -> None:
        """Validate array shapes, dtypes, and physical ranges."""
        if any(n < 1 for n in self.shape):
            raise ValueError(f"empty grid shape {self.shape}")
        if any(s <= 0.0 for s in self.spacing):
            raise ValueError(f"non-positive spacing {self.spacing}")
        if self.density.shape != self.shape:
            raise ValueError(f"density shape {self.density.shape} != grid shape {self.shape}")
        if self.material.shape != self.shape:
            raise ValueError(f"material shape {self.material.shape} != grid shape {self.shape}")
        if np.any(self.density <= 0.0):
            raise ValueError("non-positive voxel density; vacuum is not supported")
        if np.any((self.material < 0) | (self.material >= len(self.material_table))):
            raise ValueError(
                "material index outside the registry or the grid's own material table "
                f"({len(self.material_table)} rows)"
            )

    @classmethod
    def uniform_water(
        cls,
        shape: tuple[int, int, int],
        spacing: tuple[float, float, float],
        origin: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> VoxelGrid:
        """Build a homogeneous unit-density water grid, the workhorse phantom."""
        return cls(
            shape=shape,
            spacing=spacing,
            origin=origin,
            density=np.ones(shape, dtype=np.float64),
            material=np.full(shape, WATER, dtype=np.int32),
        )

    @property
    def voxel_volume(self) -> float:
        """Volume of one voxel in cm^3."""
        return self.spacing[0] * self.spacing[1] * self.spacing[2]

    @property
    def upper_corner(self) -> tuple[float, float, float]:
        """Position of the upper outer corner, in cm (outside, half-open)."""
        return (
            self.origin[0] + self.shape[0] * self.spacing[0],
            self.origin[1] + self.shape[1] * self.spacing[1],
            self.origin[2] + self.shape[2] * self.spacing[2],
        )

    def contains(self, x: float, y: float, z: float) -> bool:
        """Whether the position lies inside the grid (upper faces excluded)."""
        hi = self.upper_corner
        return point_inside(x, y, z, *self.origin, *hi)

    def voxel_index(self, x: float, y: float, z: float) -> tuple[int, int, int]:
        """Voxel containing the position; the caller guarantees ``contains``."""
        return (
            point_axis_index(x, self.origin[0], self.spacing[0], self.shape[0]),
            point_axis_index(y, self.origin[1], self.spacing[1], self.shape[1]),
            point_axis_index(z, self.origin[2], self.spacing[2], self.shape[2]),
        )

    def distance_to_entry(
        self, x: float, y: float, z: float, ux: float, uy: float, uz: float
    ) -> float:
        """Distance along (ux, uy, uz) to the grid surface; 0 inside; inf if missed.

        The region outside the grid is vacuum, so a particle born outside flies this
        distance for free before Woodcock tracking starts. The grid is convex: a
        straight flight that leaves it never re-enters, so this is only ever needed
        once per particle. Clipping delegates to :func:`slab_entry_distance`.
        """
        if self.contains(x, y, z):
            return 0.0
        return slab_entry_distance(x, y, z, ux, uy, uz, *self.origin, *self.upper_corner)

    def max_density_by_material(self) -> tuple[tuple[int, float], ...]:
        """Collect the ``(material, max density)`` pairs, for the Woodcock majorant.

        Feeding anything less than the true per-material maximum into
        :meth:`pyradmc.data.interface.CrossSectionSource.majorant` silently biases
        the transport; this method exists so callers never compute it by hand.
        """
        pairs = []
        for material in np.unique(self.material):
            rho_max = float(self.density[self.material == material].max())
            pairs.append((int(material), rho_max))
        return tuple(pairs)


def override_region(
    grid: VoxelGrid,
    mask: np.ndarray,
    *,
    material: str | None = None,
    density: float | None = None,
) -> VoxelGrid:
    """Return ``grid`` with the material, the density or both set where ``mask`` is true.

    For what a CT number does not tell: an implant, contrast agent, a couch, a density
    override of a target. ``grid`` itself is not changed.

    Build the cross-section source from the grid returned: its densest voxel of each
    material (:meth:`VoxelGrid.max_density_by_material`) may be another one.

    Parameters
    ----------
    mask
        Boolean array of the grid's shape.
    material
        Name of a row of ``grid.material_table``. Left out, each voxel keeps its material.
    density
        Mass density in g/cm^3. Left out, each voxel keeps its density, which for metal in
        a CT is the last one of the calibration curve.
    """
    if material is None and density is None:
        raise ValueError("an override needs a material, a density, or both")
    mask = np.asarray(mask)
    if mask.dtype != np.bool_:
        raise ValueError(f"the mask must be boolean, got {mask.dtype} (labels == n makes one)")
    if mask.shape != grid.shape:
        raise ValueError(f"mask shape {mask.shape} != grid shape {grid.shape}")
    if not mask.any():
        raise ValueError("the mask selects no voxel")
    densities, materials = grid.density, grid.material
    if density is not None:
        if not (math.isfinite(density) and density > 0.0):
            raise ValueError(f"density must be positive and finite, got {density}")
        # A whole-number type would truncate the density; a floating one is kept.
        dtype = densities.dtype if np.issubdtype(densities.dtype, np.floating) else np.float64
        densities = densities.astype(dtype)
        densities[mask] = density
    if material is not None:
        index = grid.material_table.index(material)
        # Widened only if the index does not fit, where it would wrap to another row.
        materials = materials.astype(np.result_type(materials.dtype, np.min_scalar_type(index)))
        materials[mask] = index
    return replace(grid, density=densities, material=materials)


def check_grid_materials(grid: VoxelGrid, cross_sections: CrossSectionSource) -> None:
    """Refuse a grid and a source whose material indices mean different materials.

    Both engines run it at construction. The two tables must hold the same values at
    every index they share. One may be longer: a source compiled for the first few
    materials answers for a grid that uses only those, and raises on a query beyond.
    """
    ours, theirs = grid.material_table, cross_sections.material_table
    if ours is theirs:
        return
    for index, (left, right) in enumerate(zip(ours, theirs, strict=False)):
        if left != right:
            detail = "another material" if left.name != right.name else "other values"
            raise ValueError(
                f"the grid and the cross-section source use different material tables: row "
                f"{index} is {left.name!r} in the grid and {right.name!r} in the source "
                f"({detail}). Build both with the same material_table"
            )
