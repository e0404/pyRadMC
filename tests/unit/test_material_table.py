"""The material table: rows by name, the files it is read from, and who must share one.

A material index means nothing without the table it points into. These tests pin that
the table travels with everything that holds an index, that mixing two tables is
refused, and that the default is the registry.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest

from pyradmc.adapters.ct import DEFAULT_CALIBRATION, grid_from_hu
from pyradmc.data.analytic import AnalyticCrossSections
from pyradmc.data.material_table import (
    _SYMBOLS,
    DEFAULT_MATERIAL_TABLE,
    NAMED_MATERIALS,
    MaterialTable,
    read_material_table,
    read_named_materials,
    write_material_table,
)
from pyradmc.data.materials import (
    AIR,
    CORTICAL_BONE,
    LUNG,
    MATERIALS,
    STANDARD_ATOMIC_WEIGHT,
    TUNGSTEN,
    WATER,
)
from pyradmc.data.tabulated.format import load_tables, save_tables
from pyradmc.data.tabulated.model import TabulatedData
from pyradmc.data.tabulated.source import TabulatedCrossSections
from pyradmc.geometry.air_gap import AirGap, check_air_gap
from pyradmc.geometry.collimation import check_device_materials
from pyradmc.geometry.grid import VoxelGrid, check_grid_materials
from tests.table_extension_fixtures import analytic_table

BONE_FIRST = MaterialTable.from_names(["cortical_bone", "water", "lung", "air"])
"""The same media as the registry's, at other indices."""


def _grid(table: MaterialTable = DEFAULT_MATERIAL_TABLE, index: int = 0) -> VoxelGrid:
    shape = (2, 2, 2)
    return VoxelGrid(
        shape=shape,
        spacing=(1.0, 1.0, 1.0),
        density=np.ones(shape),
        material=np.full(shape, index, dtype=np.int32),
        material_table=table,
    )


class TestTable:
    """Order, names and identity of a table."""

    def test_default_is_the_registry(self) -> None:
        """The default table's rows are the registry's entries, at the registry's indices."""
        assert tuple(DEFAULT_MATERIAL_TABLE) == MATERIALS
        assert DEFAULT_MATERIAL_TABLE.index("lung") == LUNG
        assert DEFAULT_MATERIAL_TABLE[TUNGSTEN] is MATERIALS[TUNGSTEN]

    def test_rows_follow_the_given_names(self) -> None:
        """``from_names`` takes the published entries in the order asked for."""
        assert BONE_FIRST.names == ("cortical_bone", "water", "lung", "air")
        assert BONE_FIRST[0] is MATERIALS[CORTICAL_BONE]
        assert BONE_FIRST.index("water") == 1

    def test_unknown_names_are_refused(self) -> None:
        """A name neither the database nor the table has raises, and says what exists."""
        with pytest.raises(ValueError, match=r"'muscle'.*water"):
            MaterialTable.from_names(["water", "muscle"])
        with pytest.raises(ValueError, match="no material 'tungsten'"):
            BONE_FIRST.index("tungsten")

    def test_empty_and_duplicate_rows_are_refused(self) -> None:
        """A table needs a row, and a name identifies one."""
        with pytest.raises(ValueError, match="no rows"):
            MaterialTable(())
        with pytest.raises(ValueError, match="'water' twice"):
            MaterialTable.from_names(["water", "air", "water"])

    def test_digest_follows_content_not_only_names(self) -> None:
        """One changed value changes the digest and equality, with every name the same."""
        changed = dataclasses.replace(MATERIALS[WATER], mean_excitation_mev=78.0e-6)
        other = MaterialTable((changed, *MATERIALS[1:]))
        assert other.names == DEFAULT_MATERIAL_TABLE.names
        assert other != DEFAULT_MATERIAL_TABLE
        assert other.digest() != DEFAULT_MATERIAL_TABLE.digest()
        assert MaterialTable(MATERIALS).digest() == DEFAULT_MATERIAL_TABLE.digest()


class TestFiles:
    """ASCII and JSON tables, and the named-material database."""

    def test_every_element_with_a_weight_has_a_symbol(self) -> None:
        """A composition the registry can hold can be written to a file."""
        assert set(_SYMBOLS) == set(STANDARD_ATOMIC_WEIGHT)

    def test_ascii_and_json_read_the_same_table(self, tmp_path: Path) -> None:
        """Both formats give the same rows; an empty ``material`` means the row's own name."""
        spaces = tmp_path / "a.txt"
        spaces.write_text(
            "# CT materials\nname       material\nair        -   # outside\n\n"
            "soft       water\nlung       lung\n",
            encoding="utf-8",
        )
        commas = tmp_path / "a.csv"
        commas.write_text("name, material\nair,\nsoft, water\nlung, lung\n", encoding="utf-8")
        as_json = tmp_path / "a.json"
        as_json.write_text(
            json.dumps(
                {
                    "materials": [
                        {"name": "air"},
                        {"name": "soft", "material": "water"},
                        {"name": "lung", "material": "lung"},
                    ]
                }
            ),
            encoding="utf-8",
        )
        table = read_material_table(spaces)
        assert table.names == ("air", "soft", "lung")
        assert table[1] == dataclasses.replace(MATERIALS[WATER], name="soft")
        assert table[2] is MATERIALS[LUNG]
        assert read_material_table(commas) == table
        assert read_material_table(as_json) == table

    @pytest.mark.parametrize(
        ("text", "message"),
        [
            ("", "no header"),
            ("name\n", "no rows"),
            ("material\nwater\n", "no 'name' column"),
            ("name name\nwater water\n", "column 'name' twice"),
            ("name I_eV\nwater 78\n", "column 'I_eV'"),
            ("name material\nwater\n", "line 2"),
            ("name material\n- water\n", "line 2"),
            ("name\nmuscle\n", "line 2.*'muscle'"),
            ("name material\nwater lung\n", "line 2.*is a named material"),
        ],
    )
    def test_bad_ascii_is_refused(self, tmp_path: Path, text: str, message: str) -> None:
        """A table that is not understood in full raises and names the place."""
        path = tmp_path / "bad.txt"
        path.write_text(text, encoding="utf-8")
        with pytest.raises(ValueError, match=message):
            read_material_table(path)

    def test_written_table_reads_back_exactly(self, tmp_path: Path) -> None:
        """A written table holds every value, so it needs no database and loses no bit."""
        path = write_material_table(BONE_FIRST, tmp_path / "resolved.json")
        again = read_material_table(path, named={})
        assert again == BONE_FIRST
        assert again.digest() == BONE_FIRST.digest()

    def test_user_database_adds_named_materials(self, tmp_path: Path) -> None:
        """A database file's entries are found by name beside the shipped ones."""
        entry = DEFAULT_MATERIAL_TABLE.to_dict()["materials"][WATER]
        entry = {**entry, "name": "gel", "source": "made up for this test"}
        del entry["electrons_per_gram"]  # follows from the composition
        path = tmp_path / "mine.json"
        path.write_text(json.dumps({"materials": [entry]}), encoding="utf-8")
        named = read_named_materials(path)
        assert set(named) == {*NAMED_MATERIALS, "gel"}
        table = MaterialTable.from_names(["water", "gel"], named)
        assert table[1].source == "made up for this test"
        assert table[1].electrons_per_gram == pytest.approx(
            MATERIALS[WATER].electrons_per_gram, rel=5.0e-5
        )

    @pytest.mark.parametrize(
        ("change", "message"),
        [
            ({"name": "water"}, "'water'.*already"),
            ({"composition": {"H": 0.2, "O": 0.7}}, "sum to 0.9"),
            ({"composition": {"Xx": 1.0}}, "'Xx'"),
            ({"composition": {"H": -0.1, "O": 1.1}}, "positive"),
            ({"density": 0.0}, "density"),
            ({"mean_excitation_mev": float("nan")}, "mean_excitation_mev"),
            ({"radiative_anchors": [[1.0, 0.01]]}, "radiative_anchors"),
            ({"radiative_anchors": [[1.0, 0.01], [20.0, 0.4], [10.0, 0.2]]}, "ascending"),
            ({"radiative_high_anchors": []}, "radiative_high_anchors.*1000 MeV"),
            ({"radiative_high_anchors": [[30.0, 0.65]]}, "radiative_high_anchors.*1000 MeV"),
            ({"radiative_high_anchors": [[15.0, 0.3], [1000.0, 26.8]]}, "above 20 MeV"),
            ({"pair_anchors": [[1.25, 1.8e-5], [30.0, 0.0097]]}, "pair_anchors.*1000 MeV"),
            ({"pair_anchors": [[1.0, 1.0e-6], [1000.0, 0.02]]}, "pair_anchors.*threshold"),
            ({"sternheimer": {"a": 0.1}}, "sternheimer"),
            ({"colour": "red"}, "'colour'"),
        ],
    )
    def test_bad_database_entries_are_refused(
        self, tmp_path: Path, change: dict[str, object], message: str
    ) -> None:
        """Every value that would reach a stopping power is checked where it is read."""
        entry = {**DEFAULT_MATERIAL_TABLE.to_dict()["materials"][WATER], "name": "gel", **change}
        path = tmp_path / "bad.json"
        path.write_text(json.dumps({"materials": [entry]}), encoding="utf-8")
        with pytest.raises(ValueError, match=message):
            read_named_materials(path)

    def test_a_material_built_in_python_needs_the_same_coverage(self) -> None:
        """Data that stop early would be extrapolated silently; no table holds them."""
        short = dataclasses.replace(
            MATERIALS[WATER], radiative_high_anchors=MATERIALS[WATER].radiative_high_anchors[:1]
        )
        with pytest.raises(ValueError, match=r"'water'.*radiative_high_anchors.*1000 MeV"):
            MaterialTable((short,))

    def test_an_accepted_material_answers_over_the_whole_domain(self, tmp_path: Path) -> None:
        """What the reader lets through has finite data to 1 GeV, ranges included."""
        entry = {**DEFAULT_MATERIAL_TABLE.to_dict()["materials"][WATER], "name": "gel"}
        path = tmp_path / "mine.json"
        path.write_text(json.dumps({"materials": [entry]}), encoding="utf-8")
        table = MaterialTable.from_names(["gel"], read_named_materials(path))
        source = AnalyticCrossSections(material_table=table)
        for energy in (6.0, 30.0, source.energy_max):
            assert np.isfinite(source.csda_range(energy, 0))
            assert np.isfinite(source.mu_over_rho_total(energy, 0))

    def test_a_database_entry_must_be_complete(self, tmp_path: Path) -> None:
        """A missing value raises: nothing is derived or defaulted silently."""
        entry = dict(DEFAULT_MATERIAL_TABLE.to_dict()["materials"][WATER], name="gel")
        del entry["sternheimer"]
        path = tmp_path / "bad.json"
        path.write_text(json.dumps({"materials": [entry]}), encoding="utf-8")
        with pytest.raises(ValueError, match=r"'gel'.*sternheimer"):
            read_named_materials(path)


class TestCompiledTables:
    """A compiled table says which materials its rows are."""

    def _data(self) -> TabulatedData:
        data = analytic_table(30.0)
        changed = dataclasses.replace(
            MATERIALS[WATER], name="water_78", mean_excitation_mev=78.0e-6
        )
        return dataclasses.replace(
            data, materials=("water_78",), material_table=MaterialTable((changed,))
        )

    def test_source_answers_for_the_compiled_rows(self, tmp_path: Path) -> None:
        """The rows come back from the file in full, and the source uses them."""
        loaded = load_tables(save_tables(self._data(), tmp_path / "t.npz"))
        assert loaded.material_table == self._data().material_table
        source = TabulatedCrossSections(loaded)
        assert source.material_table.names == ("water_78",)
        registry = TabulatedCrossSections(analytic_table(30.0))
        assert registry.material_table.rows == MATERIALS[:1]
        assert source.positron_restricted_stopping_power(
            6.0, 0, 0.2
        ) < registry.positron_restricted_stopping_power(6.0, 0, 0.2)
        with pytest.raises(ValueError, match="row 0"):
            check_grid_materials(_grid(), source)

    def test_names_and_rows_must_agree(self) -> None:
        """A table whose names contradict its rows is refused."""
        data = dataclasses.replace(self._data(), materials=("water",))
        with pytest.raises(ValueError, match="do not match"):
            TabulatedCrossSections(data)

    def test_registry_files_are_unchanged(self, tmp_path: Path) -> None:
        """A registry table writes no rows: its file is what it was before tables."""
        path = save_tables(analytic_table(30.0), tmp_path / "t.npz")
        with np.load(path) as npz:
            manifest = json.loads(str(npz["_manifest"].item()))
        assert "material_table" not in manifest
        assert "materials_digest" not in manifest["recipe"]


class TestHolders:
    """Everything that holds a material index holds the table too."""

    def test_source_answers_for_its_own_rows(self) -> None:
        """Row 0 of a reordered table is bone, in every query a source answers."""
        default = AnalyticCrossSections(((CORTICAL_BONE, 1.85),))
        ours = AnalyticCrossSections(((0, 1.85),), material_table=BONE_FIRST)
        bone = CORTICAL_BONE
        assert ours.n_materials == 4
        assert ours.majorant(2.0) == default.majorant(2.0)
        for energy in (0.3, 6.0):
            for process in range(4):
                assert ours.mu_over_rho(energy, 0, process) == default.mu_over_rho(
                    energy, bone, process
                )
            for query in ("radiative_stopping_power", "csda_range", "elastic_screening"):
                assert getattr(ours, query)(energy, 0) == getattr(default, query)(energy, bone)
            assert ours.annihilation_cross_section(energy, 0) == default.annihilation_cross_section(
                energy, bone
            )
            for query in (
                "restricted_stopping_power",
                "moller_cross_section",
                "scattering_power",
                "positron_restricted_stopping_power",
                "bhabha_cross_section",
            ):
                assert getattr(ours, query)(energy, 0, 0.2) == getattr(default, query)(
                    energy, bone, 0.2
                )
        assert ours.bremsstrahlung_screening(0) == default.bremsstrahlung_screening(bone)
        assert ours.pair_screening(0) == default.pair_screening(bone)

    def test_grid_validates_against_its_own_table(self) -> None:
        """An index the registry has but the grid's table lacks is refused."""
        assert _grid(BONE_FIRST, 3).material_table is BONE_FIRST
        with pytest.raises(ValueError, match="material"):
            _grid(BONE_FIRST, 4)

    def test_calibration_hands_its_table_to_the_grid(self) -> None:
        """A CT calibration's indices point into the table its grid carries."""
        calibration = dataclasses.replace(
            DEFAULT_CALIBRATION, material_indices=(3, 2, 1, 1, 0), material_table=BONE_FIRST
        )
        grid = grid_from_hu(
            np.array([[[-1000.0, 40.0, 1200.0]]]), (1.0, 1.0, 1.0), calibration=calibration
        )
        assert grid.material_table is BONE_FIRST
        assert grid.material.ravel().tolist() == [3, 1, 0]
        with pytest.raises(ValueError, match="material_indices"):
            dataclasses.replace(DEFAULT_CALIBRATION, material_table=BONE_FIRST)

    def test_grid_and_source_must_share_a_table(self) -> None:
        """Different rows are refused; a source that covers a shorter prefix is not."""
        check_grid_materials(_grid(), AnalyticCrossSections())
        check_grid_materials(
            _grid(), AnalyticCrossSections(material_table=MaterialTable(MATERIALS[:1]))
        )
        check_grid_materials(
            _grid(BONE_FIRST), AnalyticCrossSections(((1, 1.0),), material_table=BONE_FIRST)
        )
        with pytest.raises(ValueError, match=r"row 0 .*'cortical_bone'.*'water'"):
            check_grid_materials(_grid(BONE_FIRST), AnalyticCrossSections())

    def test_air_gap_must_share_the_grids_table(self) -> None:
        """The default air index would be water in this table, so it is refused."""
        corners = ((-9.0, -9.0, -9.0), (9.0, 9.0, 9.0))
        source = AnalyticCrossSections(((1, 1.0),), material_table=BONE_FIRST)
        with pytest.raises(ValueError, match="material table"):
            check_air_gap(AirGap(*corners), _grid(BONE_FIRST), source)
        gap = AirGap(*corners, material=3, material_table=BONE_FIRST)
        check_air_gap(gap, _grid(BONE_FIRST), source)
        assert "air gap air" in gap.provenance

    def test_device_materials_are_registry_indices(self) -> None:
        """Jaws and leaves are given by registry index; another row there is refused."""
        check_device_materials(AnalyticCrossSections(), (AIR,))
        source = AnalyticCrossSections(((1, 1.0),), material_table=BONE_FIRST)
        with pytest.raises(ValueError, match=r"'air'.*'water'"):
            check_device_materials(source, (AIR,))
