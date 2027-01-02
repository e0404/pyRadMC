"""Setting the material or the density of a region by hand, over what the CT gave."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from pyradmc.data.material_table import DEFAULT_MATERIAL_TABLE, MaterialTable
from pyradmc.data.materials import CORTICAL_BONE, TUNGSTEN, WATER
from pyradmc.geometry.grid import VoxelGrid, override_region


@pytest.fixture
def grid() -> VoxelGrid:
    return VoxelGrid.uniform_water((4, 3, 2), (0.1, 0.2, 0.3), origin=(1.0, 2.0, 3.0))


@pytest.fixture
def mask() -> np.ndarray:
    mask = np.zeros((4, 3, 2), dtype=bool)
    mask[1:3, 1, :] = True
    return mask


def test_both_are_set_inside_and_nothing_outside(grid: VoxelGrid, mask: np.ndarray) -> None:
    ours = override_region(grid, mask, material="tungsten", density=19.3)
    assert np.all(ours.material[mask] == TUNGSTEN)
    assert np.all(ours.density[mask] == 19.3)
    assert np.all(ours.material[~mask] == WATER)
    assert np.all(ours.density[~mask] == 1.0)
    assert (ours.shape, ours.spacing, ours.origin) == (grid.shape, grid.spacing, grid.origin)
    assert ours.material_table is grid.material_table


def test_the_grid_given_is_left_alone(grid: VoxelGrid, mask: np.ndarray) -> None:
    override_region(grid, mask, material="tungsten", density=19.3)
    assert np.all(grid.material == WATER)
    assert np.all(grid.density == 1.0)


def test_one_alone_keeps_the_other(grid: VoxelGrid, mask: np.ndarray) -> None:
    denser = override_region(grid, mask, density=1.3)
    assert np.all(denser.material == WATER)
    assert np.all(denser.density[mask] == 1.3)
    bone = override_region(grid, mask, material="cortical_bone")
    assert np.all(bone.material[mask] == CORTICAL_BONE)
    assert np.all(bone.density == 1.0)


def test_the_later_override_wins_where_two_overlap(grid: VoxelGrid, mask: np.ndarray) -> None:
    everywhere = np.ones(grid.shape, dtype=bool)
    ours = override_region(override_region(grid, everywhere, density=0.5), mask, density=2.0)
    assert np.all(ours.density[mask] == 2.0)
    assert np.all(ours.density[~mask] == 0.5)


def test_the_name_is_looked_up_in_the_grids_own_table(mask: np.ndarray) -> None:
    table = MaterialTable.from_names(("air", "tungsten", "water"))
    grid = VoxelGrid(
        (4, 3, 2), (0.1, 0.1, 0.1), np.ones((4, 3, 2)), np.full((4, 3, 2), 2), material_table=table
    )
    assert np.all(override_region(grid, mask, material="tungsten").material[mask] == 1)
    with pytest.raises(ValueError, match="no material 'lung' in the table"):
        override_region(grid, mask, material="lung")


@pytest.mark.parametrize("dtype", [np.int64, np.uint8, np.float32, np.float64])
def test_the_density_survives_the_type_of_the_array(mask: np.ndarray, dtype: type) -> None:
    """Whole-number densities would cut 4.54 down to 4, and 0.26 to nothing."""
    shape = (4, 3, 2)
    water = np.full(shape, WATER)
    grid = VoxelGrid(shape, (0.1, 0.1, 0.1), np.ones(shape, dtype=dtype), water)
    for density in (4.54, 0.26):
        ours = override_region(grid, mask, density=density).density
        np.testing.assert_allclose(ours[mask], density, rtol=1e-7)
        assert np.all(ours[~mask] == 1.0)
        assert ours.dtype == (dtype if np.issubdtype(dtype, np.floating) else np.float64)


def test_the_material_survives_the_type_of_the_array(mask: np.ndarray) -> None:
    """Row 300 would wrap around to row 44 in an array of bytes."""
    shape = (4, 3, 2)
    water = DEFAULT_MATERIAL_TABLE[WATER]
    table = MaterialTable(tuple(replace(water, name=f"m{i}") for i in range(301)))
    grid = VoxelGrid(
        shape,
        (0.1, 0.1, 0.1),
        np.ones(shape),
        np.zeros(shape, dtype=np.uint8),
        material_table=table,
    )
    ours = override_region(grid, mask, material="m300")
    assert np.all(ours.material[mask] == 300)
    assert np.all(ours.material[~mask] == 0)


def test_the_majorant_follows(grid: VoxelGrid, mask: np.ndarray) -> None:
    """The densest voxel of each material, which photon tracking relies on, is recomputed."""
    ours = override_region(grid, mask, material="tungsten", density=19.3)
    assert ours.max_density_by_material() == ((WATER, 1.0), (TUNGSTEN, 19.3))


class TestRefusals:
    def test_nothing_to_set(self, grid: VoxelGrid, mask: np.ndarray) -> None:
        with pytest.raises(ValueError, match="a material, a density, or both"):
            override_region(grid, mask)

    def test_a_mask_of_another_shape(self, grid: VoxelGrid) -> None:
        with pytest.raises(ValueError, match=r"mask shape \(2, 3, 4\) != grid shape \(4, 3, 2\)"):
            override_region(grid, np.ones((2, 3, 4), dtype=bool), density=2.0)

    def test_labels_instead_of_a_mask(self, grid: VoxelGrid) -> None:
        """A label image would index or select something else than the one region meant."""
        with pytest.raises(ValueError, match="boolean"):
            override_region(grid, np.ones(grid.shape, dtype=np.int32), density=2.0)

    def test_an_empty_region(self, grid: VoxelGrid) -> None:
        with pytest.raises(ValueError, match="selects no voxel"):
            override_region(grid, np.zeros(grid.shape, dtype=bool), density=2.0)

    @pytest.mark.parametrize("density", [0.0, -1.0, float("nan"), float("inf")])
    def test_a_density_that_is_none(
        self, grid: VoxelGrid, mask: np.ndarray, density: float
    ) -> None:
        with pytest.raises(ValueError, match="density must be positive and finite"):
            override_region(grid, mask, density=density)
