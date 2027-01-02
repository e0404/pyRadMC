"""A CT calibration by material name: from Python, from two ASCII files, and the shipped one.

The shipped calibration is the 24-bin conversion of Schneider, Bortfeld & Schlegel, Phys.
Med. Biol. 45, 459 (2000), doi:10.1088/0031-9155/45/2/314. The oracles are the paper's
own formulas: the density functions (eqs. 19, 21, 23) and the CT number of a composition
(eqs. 6 and 10), which the files do not contain.
"""

from __future__ import annotations

from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest

from pyradmc.adapters.ct import (
    DEFAULT_CALIBRATION,
    HounsfieldCalibration,
    grid_from_hu,
    read_calibration,
    schneider_calibration,
)
from pyradmc.data.material_table import DEFAULT_MATERIAL_TABLE, MaterialTable, read_material_table
from pyradmc.data.materials import STANDARD_ATOMIC_WEIGHT

MATERIAL = """\
# the default bins, by name
HU_from  material
-        air        # everything below the next row
-950     lung
-120     adipose
-20      water
125      cortical_bone
"""
DENSITY = """\
HU     density
-1000  0.00121
0      1.0
1000   1.6
3000   2.8
"""


def _read(
    folder: Path,
    material: str = MATERIAL,
    density: str = DENSITY,
    table: MaterialTable = DEFAULT_MATERIAL_TABLE,
) -> HounsfieldCalibration:
    (folder / "hu_material.txt").write_text(material, encoding="utf-8")
    (folder / "hu_density.txt").write_text(density, encoding="utf-8")
    return read_calibration(folder / "hu_material.txt", folder / "hu_density.txt", table)


class TestByName:
    """Bins name materials; the indices come from the table."""

    def test_the_default_written_as_files_is_the_default(self, tmp_path: Path) -> None:
        assert _read(tmp_path) == DEFAULT_CALIBRATION

    def test_names_follow_the_table_whatever_its_order(self, tmp_path: Path) -> None:
        table = MaterialTable.from_names(
            ("cortical_bone", "water", "tungsten", "lung", "air", "adipose")
        )
        ours = _read(tmp_path, table=table)
        hu = np.linspace(-1100.0, 2000.0, 400)
        theirs = [DEFAULT_MATERIAL_TABLE.names[i] for i in DEFAULT_CALIBRATION.material(hu)]
        assert [table.names[i] for i in ours.material(hu)] == theirs
        assert grid_from_hu(hu.reshape(1, 1, -1), (0.1, 0.1, 0.1), calibration=ours).material_table

    def test_from_names_equals_the_indices(self) -> None:
        ours = HounsfieldCalibration.from_names(
            DEFAULT_CALIBRATION.density_hu,
            DEFAULT_CALIBRATION.density_values,
            DEFAULT_CALIBRATION.material_thresholds,
            ("air", "lung", "adipose", "water", "cortical_bone"),
        )
        assert ours == DEFAULT_CALIBRATION

    def test_from_names_refuses_an_unknown_name(self) -> None:
        with pytest.raises(ValueError, match="no material 'bone' in the table"):
            HounsfieldCalibration.from_names((0.0, 1.0), (1.0, 1.1), (), ("bone",))

    def test_a_number_may_start_the_first_bin(self, tmp_path: Path) -> None:
        """Below it the first material holds on, as the first density does."""
        ours = _read(tmp_path, MATERIAL.replace("-        air", "-1024    air"))
        assert ours == DEFAULT_CALIBRATION

    def test_a_bin_starts_at_its_number(self, tmp_path: Path) -> None:
        ours = _read(tmp_path)
        names = [DEFAULT_MATERIAL_TABLE.names[i] for i in ours.material([-950.0, -950.001, 125.0])]
        assert names == ["lung", "air", "cortical_bone"]

    def test_commas_and_one_material(self, tmp_path: Path) -> None:
        ours = _read(tmp_path, "HU_from, material\n-, water\n", "HU,density\n0,1\n\n10, 1.01\n")
        assert ours.material([-1000.0, 3000.0]).tolist() == [0, 0]
        assert ours.density(5.0) == pytest.approx(1.005)


class TestRefusals:
    """Each mistake names the file, and the line where there is one."""

    @pytest.mark.parametrize(
        ("text", "message"),
        [
            ("", "no header line"),
            ("HU_from material\n", "no rows"),
            ("-950 lung\n", "expected the columns HU_from and material"),
            (DENSITY, "expected the columns HU_from and material"),
            (MATERIAL + "300\n", "line 8: 1 fields under 2 columns"),
            (MATERIAL + "300 marrow\n", "line 8: no material 'marrow' in the table"),
            (MATERIAL + "300 -\n", "line 8: no material '-'"),
            (MATERIAL + "high water\n", "line 8: HU_from must be a number, got 'high'"),
            (MATERIAL + "nan water\n", "line 8: HU_from must be a number, got 'nan'"),
            (MATERIAL + "- water\n", "line 8: only the first row can leave HU_from empty"),
            (MATERIAL + "125 water\n", "line 8: HU_from must ascend, 125 follows 125"),
            (MATERIAL.replace("-        air", "-900 air"), "line 4: HU_from must ascend"),
        ],
    )
    def test_material_file(self, tmp_path: Path, text: str, message: str) -> None:
        with pytest.raises(ValueError, match=message) as caught:
            _read(tmp_path, material=text)
        assert "hu_material.txt" in str(caught.value)

    @pytest.mark.parametrize(
        ("text", "message"),
        [
            (MATERIAL, "expected the columns HU and density"),
            ("HU density\n0 1\n", "at least two rows"),
            (DENSITY + "4000 0\n", "line 6: density must be positive"),
            (DENSITY + "4000 -\n", "line 6: density must be a number"),
            (DENSITY + "2000 2\n", "line 6: HU must ascend, 2000 follows 3000"),
            (DENSITY + "4000 1050\n", "line 6: density is 1050 g/cm"),
        ],
    )
    def test_density_file(self, tmp_path: Path, text: str, message: str) -> None:
        with pytest.raises(ValueError, match=message) as caught:
            _read(tmp_path, density=text)
        assert "hu_density.txt" in str(caught.value)


class TestAboveTheCurve:
    """A voxel denser than the calibration knows is reported, not silently made lighter."""

    def test_it_warns_with_the_number_and_the_way_out(self) -> None:
        hu = np.array([0.0, 1600.0, 1601.0, 3071.0]).reshape(1, 1, -1)
        with pytest.warns(UserWarning, match=r"2 voxels \(up to 3071 HU\)") as caught:
            grid = grid_from_hu(hu, (0.1, 0.1, 0.1), calibration=schneider_calibration())
        message = str(caught[0].message)
        assert "1600 HU" in message
        assert "1.964 g/cm^3" in message
        assert "override_region" in message
        assert grid.density[0, 0, 2] == grid.density[0, 0, 3] == grid.density[0, 0, 1]

    def test_the_default_warns_too(self) -> None:
        with pytest.warns(UserWarning, match=r"1 voxel \(up to 3071 HU\)"):
            grid_from_hu(np.full((1, 1, 1), 3071.0), (0.1, 0.1, 0.1))

    def test_padding_below_the_curve_is_air(self) -> None:
        """Scanners pad with -1024 or less; warnings are errors in this suite."""
        grid = grid_from_hu(np.full((1, 1, 1), -3024.0), (0.1, 0.1, 0.1))
        assert grid.density[0, 0, 0] == 0.00121


# The paper's bins (table 6) for integer CT numbers: first one of each, and its density.
FIRST_HU = (-950, -120, -82, -52, -22, 8, 19, 80, 120, *range(200, 1600, 100))


def _paper_density(hu: float) -> float:
    """Eqs. 21, 23 and 19, and the straight line from air to adipose tissue 3."""
    if hu <= -98:
        return 0.00121 + (0.93 - 0.00121) * (hu + 1000) / 902
    if hu <= 14:
        return 1.018 + 0.893e-3 * hu
    if hu < 23:
        return 1.03
    if hu <= 100:
        return 1.003 + 1.169e-3 * hu
    return 1.017 + 0.592e-3 * hu


def _ct_number(composition: tuple[tuple[int, float], ...], density: float) -> float:
    """Eqs. 6 and 10: the CT number of a composition in the paper's scanner."""

    def attenuation(parts: tuple[tuple[int, float], ...]) -> float:
        return sum(
            w / STANDARD_ATOMIC_WEIGHT[z] * (z + 1.24e-3 * z**2.86 + 3.06e-5 * z**4.62)
            for z, w in parts
        )

    return 1000.0 * (
        density * attenuation(composition) / attenuation(((1, 0.1119), (8, 0.8881))) - 1.0
    )


class TestSchneider:
    """The shipped conversion is the paper's."""

    def test_it_has_the_papers_bins_and_water(self) -> None:
        calibration = schneider_calibration()
        table = calibration.material_table
        assert calibration.material_thresholds == tuple(float(hu) for hu in FIRST_HU)
        assert calibration.material_indices == tuple(range(24))
        # Dose to water needs the row; no CT number maps to it.
        assert table.names[24:] == ("water",)
        assert table[24] is DEFAULT_MATERIAL_TABLE[0]

    def test_density_is_the_papers_at_every_whole_ct_number(self) -> None:
        hu = np.arange(-1000, 1601)
        ours = schneider_calibration().density(hu)
        np.testing.assert_allclose(ours, [_paper_density(h) for h in hu], atol=6.0e-4)
        assert schneider_calibration().density(3000.0) == ours[-1]

    def test_every_composition_gives_back_its_own_ct_number(self) -> None:
        """At the density of a CT number, the composition assigned to it has that CT number.

        Measured at the centres of the bins: within 1 HU in soft tissue (3 for the mean of
        35 tissues from 19 to 80 HU) and 7 in bone. Neighbouring rows swapped miss by 15 or
        more in bone. Lung and connective tissue are single tissues with their own numbers.
        """
        calibration = schneider_calibration()
        edges = (*FIRST_HU, 1600)
        for index, (low, high) in enumerate(pairwise(edges), start=1):
            hu = {1: -741.0, 8: 100.0}.get(index, 0.5 * (low + high))
            density = {1: 0.26}.get(index, float(calibration.density(hu)))
            found = _ct_number(calibration.material_table[index].composition, density)
            assert found == pytest.approx(hu, abs=3.5 if high <= 120 else 8.0), (index, hu)

    def test_the_density_effect_is_taken_at_the_bins_density(self) -> None:
        """Lung keeps the density of the tissue, as the built-in lung does."""
        calibration = schneider_calibration()
        edges = (-1000, *FIRST_HU, 1600)
        for index, row in enumerate(calibration.material_table.rows[:24]):
            centre = 0.5 * (edges[index] + edges[index + 1])
            expected = {0: 0.00121, 1: 1.05}.get(index, float(calibration.density(centre)))
            assert row.density == pytest.approx(expected, abs=1.0e-3), row.name

    def test_the_files_serve_as_templates(self) -> None:
        folder = Path(read_calibration.__code__.co_filename).parent / "schneider2000"
        table = read_material_table(folder / "materials.txt")
        assert schneider_calibration() == read_calibration(
            folder / "hu_material.txt", folder / "hu_density.txt", table
        )
