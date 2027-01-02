"""CT image -> :class:`~pyradmc.geometry.grid.VoxelGrid` adapter.

Turns a patient CT into the engine's geometry: a Hounsfield-unit calibration maps each
voxel's CT number to a mass density (a piecewise-linear ramp) and to a registry
material index (HU threshold bins into the ICRP media the materials task added), and
:func:`grid_from_hu` assembles the grid. :func:`read_ct` reads an image file through
SimpleITK; everything above it is pure NumPy and needs no optional dependency, so the
calibration is testable and reusable on its own.

Segmentation and density are deliberately independent, which is the whole point of the
multi-material design: the material index selects the elemental composition (the
compiled cross-section row) and the per-voxel density scales it. A voxel at -500 HU is
*lung tissue* (composition) at ~0.5 g/cm^3 (density), not a fixed reference-density
material.

The default calibration is illustrative, in Schneider's spirit (Schneider, Bortfeld &
Schlegel, Phys. Med. Biol. 45, 459 (2000), doi:10.1088/0031-9155/45/2/314; bilinear
density ramp after Schneider, Pedroni & Lomax, Phys. Med. Biol. 41, 111 (1996),
doi:10.1088/0031-9155/41/1/009). CT calibration is scanner-specific: a real plan passes
its own :class:`HounsfieldCalibration`, and these defaults are a runnable starting
point, not a clinical curve. :func:`read_calibration` reads one from two small ASCII files
that refer to materials by name, and :func:`schneider_calibration` is the paper's own
conversion into 24 tissue compositions.

This adapter is out of the core (AGENTS.md 6); ``read_ct`` needs the optional
``pyradmc[ct]`` extra (SimpleITK, Apache-2.0).
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from pyradmc.data.material_table import (
    DEFAULT_MATERIAL_TABLE,
    MaterialTable,
    ascii_rows,
    read_material_table,
)
from pyradmc.data.materials import ADIPOSE, AIR, CORTICAL_BONE, LUNG, WATER
from pyradmc.geometry.grid import VoxelGrid

if TYPE_CHECKING:
    import SimpleITK as sitk

__all__ = [
    "DEFAULT_CALIBRATION",
    "HounsfieldCalibration",
    "grid_from_hu",
    "grid_from_image",
    "read_calibration",
    "read_ct",
    "schneider_calibration",
]

_MM_PER_CM = 10.0

_MAX_DENSITY = 25.0
"""g/cm^3, above osmium's 22.6, the densest element: beyond it the unit is wrong."""

_SCHNEIDER_FOLDER = Path(__file__).parent / "schneider2000"


# Default HU -> mass density ramp (g/cm^3), linearly interpolated and clamped at the
# ends. Air and water are the fixed physical anchors; the bone segment reaches liquid
# water's cortical-bone reference density (~1.85 g/cm^3) near 1400 HU and continues to
# dense mineral above. Nodes ascending in HU.
_DEFAULT_DENSITY_HU: tuple[float, ...] = (-1000.0, 0.0, 1000.0, 3000.0)
_DEFAULT_DENSITY_VALUES: tuple[float, ...] = (0.00121, 1.000, 1.600, 2.800)

# Default HU -> material bins. n thresholds cut the HU axis into n+1 bins; bin i (HU in
# [thresholds[i-1], thresholds[i])) takes material_indices[i]. Illustrative Schneider-
# style cut points into the ICRP registry media.
_DEFAULT_MATERIAL_THRESHOLDS: tuple[float, ...] = (-950.0, -120.0, -20.0, 125.0)
_DEFAULT_MATERIAL_INDICES: tuple[int, ...] = (AIR, LUNG, ADIPOSE, WATER, CORTICAL_BONE)


@dataclass(frozen=True)
class HounsfieldCalibration:
    """A CT-number calibration: HU -> mass density and HU -> material.

    Attributes
    ----------
    density_hu, density_values
        The density ramp: HU control points (strictly ascending) and the mass density
        in g/cm^3 at each. Interpolated linearly, clamped flat beyond the ends. All
        densities must be positive — the grid rejects non-positive density.
    material_thresholds
        Ascending HU cut points. ``n`` thresholds define ``n + 1`` bins.
    material_indices
        The material index for each bin, low-HU to high-HU; length must be
        ``len(material_thresholds) + 1``. Each must be a row of ``material_table``.
    material_table
        The table the indices point into, the registry by default. The grids made with
        this calibration carry it.
    """

    density_hu: tuple[float, ...]
    density_values: tuple[float, ...]
    material_thresholds: tuple[float, ...]
    material_indices: tuple[int, ...]
    material_table: MaterialTable = DEFAULT_MATERIAL_TABLE
    _density_hu_arr: npt.NDArray[np.float64] = field(init=False, repr=False, compare=False)
    _density_val_arr: npt.NDArray[np.float64] = field(init=False, repr=False, compare=False)
    _threshold_arr: npt.NDArray[np.float64] = field(init=False, repr=False, compare=False)
    _index_arr: npt.NDArray[np.int32] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        """Validate the ramp and the bins, then cache their array forms."""
        hu = np.asarray(self.density_hu, dtype=np.float64)
        values = np.asarray(self.density_values, dtype=np.float64)
        if hu.shape != values.shape or hu.size < 2:
            raise ValueError("density_hu and density_values must be equal-length (>=2)")
        if not np.all(np.diff(hu) > 0.0):
            raise ValueError("density_hu must be strictly ascending")
        if not np.all(values > 0.0):
            raise ValueError("density_values must all be positive (g/cm^3)")

        thresholds = np.asarray(self.material_thresholds, dtype=np.float64)
        indices = np.asarray(self.material_indices, dtype=np.int32)
        if thresholds.size and not np.all(np.diff(thresholds) > 0.0):
            raise ValueError("material_thresholds must be strictly ascending")
        if indices.size != thresholds.size + 1:
            raise ValueError(
                f"{thresholds.size} thresholds define {thresholds.size + 1} bins, "
                f"but got {indices.size} material_indices"
            )
        if np.any((indices < 0) | (indices >= len(self.material_table))):
            raise ValueError(
                "material_indices must all be valid registry indices, or rows of the "
                "calibration's own material_table"
            )

        object.__setattr__(self, "_density_hu_arr", hu)
        object.__setattr__(self, "_density_val_arr", values)
        object.__setattr__(self, "_threshold_arr", thresholds)
        object.__setattr__(self, "_index_arr", indices)

    @classmethod
    def from_names(
        cls,
        density_hu: Sequence[float],
        density_values: Sequence[float],
        material_thresholds: Sequence[float],
        material_names: Sequence[str],
        material_table: MaterialTable = DEFAULT_MATERIAL_TABLE,
    ) -> HounsfieldCalibration:
        """Build a calibration whose bins name rows of ``material_table``, low HU to high."""
        return cls(
            density_hu=tuple(density_hu),
            density_values=tuple(density_values),
            material_thresholds=tuple(material_thresholds),
            material_indices=tuple(material_table.index(name) for name in material_names),
            material_table=material_table,
        )

    def density(self, hu: npt.ArrayLike) -> npt.NDArray[np.float64]:
        """Mass density in g/cm^3 for the given HU (scalar or array), clamped at the ends."""
        return np.interp(
            np.asarray(hu, dtype=np.float64), self._density_hu_arr, self._density_val_arr
        )

    def material(self, hu: npt.ArrayLike) -> npt.NDArray[np.int32]:
        """Material index for the given HU (scalar or array).

        ``np.digitize`` places each HU in its bin (left-closed, ``x < threshold``);
        the bin index gathers the material index.
        """
        bins = np.digitize(np.asarray(hu, dtype=np.float64), self._threshold_arr)
        return self._index_arr[bins]


DEFAULT_CALIBRATION = HounsfieldCalibration(
    density_hu=_DEFAULT_DENSITY_HU,
    density_values=_DEFAULT_DENSITY_VALUES,
    material_thresholds=_DEFAULT_MATERIAL_THRESHOLDS,
    material_indices=_DEFAULT_MATERIAL_INDICES,
)
"""A runnable, scanner-independent default calibration; see the module docstring."""


def read_calibration(
    material_path: Path | str,
    density_path: Path | str,
    material_table: MaterialTable = DEFAULT_MATERIAL_TABLE,
) -> HounsfieldCalibration:
    """Read a calibration from two ASCII files: HU to material, and HU to density.

    Columns are separated by blanks or commas, ``#`` starts a comment. The first file names
    rows of ``material_table``::

        HU_from  material
        -        air        # everything below the next row
        -950     lung
        -120     water

    A material holds from its number up to the next row's. The first row also holds below
    its own number, which may be left empty (``-``). The second file holds the density in
    g/cm^3 at ascending CT numbers, linear between them and constant outside::

        HU     density
        -1000  0.00121
        0      1.0
        3000   2.8

    The two are separate because they come from different sources: the densities are
    measured on a scanner, the compositions are a choice of tissues.
    """
    edges: list[float] = []
    indices: list[int] = []
    path = Path(material_path)
    try:
        for number, hu, name in _two_columns(path, "HU_from", "material"):
            if hu != "-":
                edges.append(_ascending(number, "HU_from", hu, edges))
            elif not edges:
                edges.append(-math.inf)
            else:
                raise ValueError(f"line {number}: only the first row can leave HU_from empty")
            try:
                indices.append(material_table.index(name))
            except ValueError as exc:
                raise ValueError(f"line {number}: {exc}") from exc
    except ValueError as exc:
        raise ValueError(f"{path}: {exc}") from exc

    points: list[float] = []
    densities: list[float] = []
    path = Path(density_path)
    try:
        for number, hu, text in _two_columns(path, "HU", "density"):
            points.append(_ascending(number, "HU", hu, points))
            densities.append(_density(number, text))
        if len(points) < 2:
            raise ValueError("a density curve needs at least two rows")
    except ValueError as exc:
        raise ValueError(f"{path}: {exc}") from exc
    return HounsfieldCalibration(
        density_hu=tuple(points),
        density_values=tuple(densities),
        material_thresholds=tuple(edges[1:]),
        material_indices=tuple(indices),
        material_table=material_table,
    )


def _two_columns(path: Path, first: str, second: str) -> Iterator[tuple[int, str, str]]:
    """Yield ``(line number, first, second)`` of a file with exactly these two columns."""
    rows = ascii_rows(path.read_text(encoding="utf-8"))
    header = next(rows, None)
    if header is None:
        raise ValueError(f"no header line ({first} and {second})")
    if header[1] != [first, second]:
        raise ValueError(f"expected the columns {first} and {second}, got {' '.join(header[1])!r}")
    empty = True
    for number, fields in rows:
        empty = False
        yield number, fields[0], fields[1]
    if empty:
        raise ValueError("no rows below the header")


def _finite(number: int, label: str, text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        value = math.nan
    if not math.isfinite(value):
        raise ValueError(f"line {number}: {label} must be a number, got {text!r}")
    return value


def _ascending(number: int, label: str, text: str, before: Sequence[float]) -> float:
    value = _finite(number, label, text)
    if before and not value > before[-1]:
        raise ValueError(f"line {number}: {label} must ascend, {value:g} follows {before[-1]:g}")
    return value


def _density(number: int, text: str) -> float:
    value = _finite(number, "density", text)
    if value <= 0.0:
        raise ValueError(f"line {number}: density must be positive, got {value:g}")
    if value > _MAX_DENSITY:
        raise ValueError(f"line {number}: density is {value:g} g/cm^3, more than any element's")
    return value


@lru_cache(maxsize=1)
def schneider_calibration() -> HounsfieldCalibration:
    """Return the conversion of Schneider, Bortfeld & Schlegel (2000) into 24 tissues.

    Table 6 and the density functions (eqs. 19, 21, 23) of Phys. Med. Biol. 45, 459,
    doi:10.1088/0031-9155/45/2/314. It is read from the three files in
    ``pyradmc/adapters/schneider2000``, which also serve as templates.

    - **The density curve belongs to the paper's scanner** (120 kV). Replace it with your
      own through :func:`dataclasses.replace` or :func:`read_calibration`. It ends at
      1600 HU, like the paper's table, and holds 1.964 g/cm^3 above: no metal.
    - The mean excitation energies and density effects are derived from the compositions
      (:mod:`pyradmc.data.derive`), so transport needs the EPICS set compiled for this
      ``material_table``.
    - The density effect of each material is evaluated at the density of its bin's centre, in
      lung at 1.05 g/cm^3, the density of the tissue and the convention of the built-in lung.
    - A 25th row, ``water``, is there for dose to water only.
    """
    folder = _SCHNEIDER_FOLDER
    return read_calibration(
        folder / "hu_material.txt",
        folder / "hu_density.txt",
        read_material_table(folder / "materials.txt"),
    )


def grid_from_hu(
    hu: npt.NDArray[np.float64],
    spacing: tuple[float, float, float],
    *,
    calibration: HounsfieldCalibration = DEFAULT_CALIBRATION,
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> VoxelGrid:
    """Assemble a :class:`VoxelGrid` from a HU volume and a voxel ``spacing`` (cm).

    Pure NumPy: ``hu`` is a ``(nx, ny, nz)`` array of CT numbers already in the engine's
    axis order. The calibration maps it to per-voxel density and material; the grid
    validates the result (positive density, in-registry material).

    Voxels above the last point of the density curve get its density, with a warning: if
    they are metal, set them with :func:`pyradmc.geometry.grid.override_region`.
    """
    hu = np.asarray(hu, dtype=np.float64)
    top = calibration.density_hu[-1]
    above = int(np.count_nonzero(hu > top))
    if above:
        warnings.warn(
            f"{above} voxel{'s' if above > 1 else ''} (up to {hu.max():g} HU) lie above the "
            f"density curve, which ends at {top:g} HU, and get its last density, "
            f"{calibration.density_values[-1]:.4g} g/cm^3. If they are metal, set them with "
            "pyradmc.geometry.grid.override_region",
            stacklevel=2,
        )
    nx, ny, nz = hu.shape
    return VoxelGrid(
        shape=(nx, ny, nz),
        spacing=spacing,
        origin=origin,
        density=calibration.density(hu),
        material=calibration.material(hu).astype(np.int32),
        material_table=calibration.material_table,
    )


def grid_from_image(
    image: sitk.Image,
    *,
    calibration: HounsfieldCalibration = DEFAULT_CALIBRATION,
) -> VoxelGrid:
    """Convert a 3D SimpleITK CT image into a :class:`VoxelGrid`.

    Handles the frame mismatch between ITK and the engine: SimpleITK indexes ``(z, y, x)``
    and works in mm with the physical origin at voxel (0,0,0)'s *centre*, while the grid
    is ``(x, y, z)`` in cm with the origin at that voxel's lower *corner*. The image's
    intensities are taken to be Hounsfield units already (true for NIfTI/NRRD and for a
    rescale-applied DICOM series).

    Only axis-aligned CTs are supported: the direction cosine matrix must be diagonal.
    A negative diagonal entry (an LPS/RAS sign flip, common clinically) means that axis's
    physical coordinate decreases with index; the array is flipped and the origin
    recomputed so the grid is stored in increasing-coordinate order. An oblique
    (off-diagonal) orientation raises — resample to an axis-aligned grid first.
    """
    import SimpleITK as sitk

    if image.GetDimension() != 3:
        raise ValueError(f"expected a 3D CT image, got {image.GetDimension()}D")

    direction = np.asarray(image.GetDirection(), dtype=np.float64).reshape(3, 3)
    if not np.allclose(direction - np.diag(np.diagonal(direction)), 0.0, atol=1.0e-6):
        raise ValueError(
            "oblique CT orientation is not supported; resample to an axis-aligned grid first"
        )

    # SimpleITK array is (z, y, x); transpose to the engine's (x, y, z). Spacing, origin
    # and the direction diagonal are all in image (x, y, z) order, so they line up.
    hu = np.transpose(sitk.GetArrayFromImage(image).astype(np.float64), (2, 1, 0))
    spacing_mm = np.asarray(image.GetSpacing(), dtype=np.float64)
    origin_mm = np.asarray(image.GetOrigin(), dtype=np.float64)
    signs = np.sign(np.diagonal(direction))

    first_center_mm = origin_mm.copy()
    for axis in range(3):
        if signs[axis] < 0.0:
            hu = np.flip(hu, axis=axis)
            # Physical coordinate fell with index, so the minimum-coordinate voxel was
            # the last one; after the flip it is index 0.
            first_center_mm[axis] = origin_mm[axis] - spacing_mm[axis] * (hu.shape[axis] - 1)

    lower_corner_mm = first_center_mm - 0.5 * spacing_mm
    ox, oy, oz = (lower_corner_mm / _MM_PER_CM).tolist()
    sx, sy, sz = (spacing_mm / _MM_PER_CM).tolist()
    return grid_from_hu(
        np.ascontiguousarray(hu),
        spacing=(sx, sy, sz),
        calibration=calibration,
        origin=(ox, oy, oz),
    )


def read_ct(
    path: str,
    *,
    calibration: HounsfieldCalibration = DEFAULT_CALIBRATION,
) -> VoxelGrid:
    """Read a CT image file into a :class:`VoxelGrid` (needs the ``pyradmc[ct]`` extra).

    Accepts anything SimpleITK reads as a single volume — NIfTI, NRRD, MetaImage, a
    single multi-frame DICOM. For a DICOM *series* (a directory of slices), read it with
    ``SimpleITK.ImageSeriesReader`` yourself and pass the image to :func:`grid_from_image`,
    so slice ordering and the rescale slope/intercept are handled explicitly. See
    :func:`grid_from_image` for the frame and orientation handling.
    """
    try:
        import SimpleITK as sitk
    except ImportError as exc:  # pragma: no cover - exercised only without the extra
        raise ImportError("read_ct needs the optional CT extra: pip install 'pyradmc[ct]'") from exc

    return grid_from_image(sitk.ReadImage(path), calibration=calibration)
