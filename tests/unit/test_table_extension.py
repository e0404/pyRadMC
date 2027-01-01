"""A compiled table that does not reach a run is widened at launch, once, from its recipe.

The pieces, each pinned here without the EPICS libraries (the real compile is in
``tests/validation/test_tabulated_extension_compile.py``):

- the **recipe** a compile writes into the file, and its round trip;
- the **cache key**, a digest of the full recipe, stable across processes;
- the **e_max ladder** the extended top is rounded up to;
- the **cache**: compiled once, written atomically, reused, never rewritten;
- **no network**: missing or corrupt libraries raise with the fetch command;
- **refusals**: a table without a recipe, or a run above the ladder, raises the
  domain error with the recompile advice;
- **bit identity**: below the 30 MeV reference top a wider table answers every
  query, and flattens every kernel table, bit for bit as the 30 MeV table does.
"""

from __future__ import annotations

import dataclasses
import json
import urllib.request
from pathlib import Path

import numpy as np
import pytest

from pyradmc import ECUT_MEV, PCUT_MEV
from pyradmc.data.interface import PhotonProcess
from pyradmc.data.material_table import MaterialTable
from pyradmc.data.materials import MATERIALS, WATER
from pyradmc.data.tabulated import build, extension
from pyradmc.data.tabulated.extension import (
    EXTENSION_LADDER_MEV,
    TABLE_CACHE_ENV,
    TableExtensionError,
    cache_entry,
    covering_source,
    extended_source,
    extension_e_max,
    table_cache_dir,
)
from pyradmc.data.tabulated.format import FORMAT_VERSION, load_tables, save_tables
from pyradmc.data.tabulated.recipe import TableRecipe
from pyradmc.data.tabulated.source import TabulatedCrossSections
from tests.table_extension_fixtures import (
    FakeCompiler,
    analytic_recipe,
    analytic_table,
    install_fake_libraries,
    pin_fake_digests,
    table_from_recipe,
)
from tests.unit.test_tabulated_format import synthetic_tables


@pytest.fixture
def table_cache(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Point the extended-table cache at a temporary directory."""
    directory = tmp_path / "tables"
    monkeypatch.setenv(TABLE_CACHE_ENV, str(directory))
    return directory


@pytest.fixture
def no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail any attempt to download during a launch."""

    def refuse(*args: object, **kwargs: object) -> None:
        raise AssertionError("the table extension must never touch the network")

    monkeypatch.setattr(urllib.request, "urlopen", refuse)


@pytest.fixture
def compiler(monkeypatch: pytest.MonkeyPatch) -> FakeCompiler:
    fake = FakeCompiler()
    monkeypatch.setattr(extension, "compile_from_recipe", fake)
    return fake


# -- the recipe ----------------------------------------------------------------


def test_recipe_round_trips_through_a_dict() -> None:
    recipe = analytic_recipe(30.0)
    as_json = json.dumps(recipe.to_dict())
    assert TableRecipe.from_dict(json.loads(as_json)) == recipe


def test_recipe_round_trips_through_the_file(tmp_path: Path) -> None:
    """The file carries the recipe, with the dtype and format it was written at."""
    data = analytic_table(30.0)
    back = load_tables(save_tables(data, tmp_path / "t.npz", dtype=np.float32))
    assert back.recipe == dataclasses.replace(
        analytic_recipe(30.0), dtype="float32", format_version=FORMAT_VERSION
    )


def test_a_file_without_a_recipe_still_loads(tmp_path: Path) -> None:
    """Tables compiled before recipes existed load unchanged; they carry none."""
    back = load_tables(save_tables(synthetic_tables(), tmp_path / "old.npz"))
    assert back.recipe is None


def test_an_unknown_recipe_version_is_refused() -> None:
    raw = analytic_recipe(30.0).to_dict()
    raw["recipe_version"] = 999
    with pytest.raises(ValueError, match="recipe version"):
        TableRecipe.from_dict(raw)


# -- the cache key -------------------------------------------------------------


def test_the_cache_key_is_stable() -> None:
    """The digest of a fixed recipe is pinned: it names files across processes.

    A change here orphans every cache entry users hold. That is allowed when the
    serialization has to change, but never by accident.
    """
    recipe = TableRecipe(
        strategy="berger-seltzer",
        pcut=0.05,
        ecut=0.2,
        delta_cut=0.2,
        n_points=2048,
        grid_e_ref=30.0,
        coherent_points=512,
        e_max=100.0,
        materials=("water", "air"),
        libraries=(("eedl", "e" * 64), ("epdl", "f" * 64)),
        dtype="float32",
        format_version=2,
        compiler="pyradmc 1.2.3",
    )
    assert recipe.digest() == ("4ff445a9839aa56d778feb901de44d7517110dffa98ca3a448713abf9a61e2b7")


@pytest.mark.parametrize(
    "change",
    [
        {"strategy": "eedl"},
        {"pcut": 0.06},
        {"ecut": 0.25},
        {"delta_cut": 0.25},
        {"n_points": 97},
        {"grid_e_ref": 31.0},
        {"coherent_points": 256},
        {"e_max": 300.0},
        {"materials": ("water", "air")},
        {"libraries": (("eedl", "0" * 64), ("epdl", "1" * 64))},
        {"dtype": "float32"},
        {"format_version": FORMAT_VERSION + 1},
        {"compiler": "another build"},
        {"materials_digest": "0" * 64},
    ],
)
def test_every_recipe_field_enters_the_key(change: dict[str, object]) -> None:
    recipe = analytic_recipe(100.0)
    assert dataclasses.replace(recipe, **change).digest() != recipe.digest()  # type: ignore[arg-type]


def test_the_cache_entry_is_named_by_the_digest(table_cache: Path) -> None:
    recipe = analytic_recipe(100.0)
    assert cache_entry(recipe) == table_cache / f"table-{recipe.digest()[:16]}.npz"


def test_the_cache_directory_has_an_environment_override(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv(TABLE_CACHE_ENV, raising=False)
    assert table_cache_dir() == Path.home() / ".cache" / "pyradmc" / "tables"
    monkeypatch.setenv(TABLE_CACHE_ENV, str(tmp_path))
    assert table_cache_dir() == tmp_path


# -- the e_max ladder ----------------------------------------------------------


@pytest.mark.parametrize(
    ("energy", "rung"),
    [(30.5, 100.0), (50.0, 100.0), (100.0, 100.0), (100.01, 300.0), (250.77, 300.0)],
)
def test_the_extended_top_is_rounded_up_the_ladder(energy: float, rung: float) -> None:
    assert extension_e_max(energy) == rung


def test_the_ladder_ends_at_the_radiative_models_validity() -> None:
    """1 GeV: the analytic radiative interpolation and the ESTAR anchors end there."""
    assert EXTENSION_LADDER_MEV[-1] == 1000.0
    assert extension_e_max(1000.0) == 1000.0
    with pytest.raises(ValueError, match="energy domain"):
        extension_e_max(1000.5)


# -- the cache: compile once, reuse ---------------------------------------------


def test_a_wider_table_is_compiled_once_and_then_reused(
    table_cache: Path,
    compiler: FakeCompiler,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    no_network: None,
) -> None:
    install_fake_libraries(monkeypatch, tmp_path / "epics")
    narrow = TabulatedCrossSections(analytic_table(30.0))

    wide = extended_source(narrow, 50.0)
    assert len(compiler.calls) == 1
    assert compiler.calls[0] == dataclasses.replace(
        analytic_recipe(100.0),
        compiler=extension.compiler_identity(),
        format_version=FORMAT_VERSION,
    )
    assert wide.energy_max >= 100.0
    entry = cache_entry(wide.data.recipe)  # type: ignore[arg-type]
    assert entry.is_file()
    written = entry.read_bytes()
    assert [p.name for p in table_cache.iterdir()] == [entry.name]  # no partial file left

    # A different source object, another run, another energy on the same rung.
    again = extended_source(TabulatedCrossSections(analytic_table(30.0)), 80.0)
    assert len(compiler.calls) == 1
    assert entry.read_bytes() == written  # never rewritten
    assert again.energy_max == wide.energy_max


def test_a_cache_hit_needs_no_libraries(
    table_cache: Path,
    compiler: FakeCompiler,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    no_network: None,
) -> None:
    install_fake_libraries(monkeypatch, tmp_path / "epics")
    extended_source(TabulatedCrossSections(analytic_table(30.0)), 50.0)
    pin_fake_digests(monkeypatch, tmp_path / "empty")
    extended_source(TabulatedCrossSections(analytic_table(30.0)), 50.0)
    assert len(compiler.calls) == 1


def test_the_extension_leaves_the_users_source_alone(
    table_cache: Path, compiler: FakeCompiler, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    install_fake_libraries(monkeypatch, tmp_path / "epics")
    data = analytic_table(30.0)
    narrow = TabulatedCrossSections(data, geometry_densities=((WATER, 1.3),))
    top = narrow.energy_max
    wide = extended_source(narrow, 50.0)
    assert wide is not narrow
    assert narrow.energy_max == top and narrow.data is data
    # The geometry declaration travels with the table: same majorant below 30 MeV.
    assert wide.majorant(2.0) == narrow.majorant(2.0)
    assert wide.geometry_densities == ((WATER, 1.3),)


def test_a_wider_table_that_moves_an_existing_value_is_refused(
    table_cache: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A compiler that no longer reproduces the user's table must not stand in for it."""
    install_fake_libraries(monkeypatch, tmp_path / "epics")

    def drifted(recipe: TableRecipe, libraries: dict[str, Path], materials: object) -> object:
        data = table_from_recipe(recipe)
        data.restricted_stopping[0, 3] *= 1.0 + 1.0e-6
        return data

    monkeypatch.setattr(extension, "compile_from_recipe", drifted)
    with pytest.raises(TableExtensionError, match="does not reproduce"):
        extended_source(TabulatedCrossSections(analytic_table(30.0)), 50.0)


def test_widening_keeps_the_tables_own_materials(
    table_cache: Path, compiler: FakeCompiler, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A table over other materials is widened for those, under a key of its own."""
    install_fake_libraries(monkeypatch, tmp_path / "epics")
    table = MaterialTable(
        (dataclasses.replace(MATERIALS[WATER], mean_excitation_mev=78.0e-6, name="water_78"),)
    )
    plain = analytic_recipe(30.0)
    recipe = dataclasses.replace(plain, materials=table.names, materials_digest=table.digest())
    data = dataclasses.replace(table_from_recipe(recipe), material_table=table)
    wide = extended_source(TabulatedCrossSections(data), 50.0)
    assert wide.material_table == table
    assert wide.data.recipe is not None
    assert wide.data.recipe.materials_digest == table.digest()
    assert cache_entry(recipe) != cache_entry(plain)


# -- no network: the libraries must already be cached ---------------------------


def test_missing_libraries_raise_with_the_fetch_command(
    table_cache: Path,
    compiler: FakeCompiler,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    no_network: None,
) -> None:
    pin_fake_digests(monkeypatch, tmp_path / "empty")
    with pytest.raises(TableExtensionError, match="--fetch-only") as caught:
        extended_source(TabulatedCrossSections(analytic_table(30.0)), 50.0)
    assert "EPDL2023.ALL" in str(caught.value)
    assert compiler.calls == []
    assert not table_cache.exists() or not any(table_cache.iterdir())


def test_a_corrupt_library_raises_with_the_fetch_command(
    table_cache: Path,
    compiler: FakeCompiler,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    no_network: None,
) -> None:
    library_dir = install_fake_libraries(monkeypatch, tmp_path / "epics")
    (library_dir / build.LIBRARY_FILES["eedl"]).write_bytes(b"truncated")
    with pytest.raises(TableExtensionError, match="SHA-256") as caught:
        extended_source(TabulatedCrossSections(analytic_table(30.0)), 50.0)
    assert "--fetch-only --force-download" in str(caught.value)
    assert compiler.calls == []


# -- refusals --------------------------------------------------------------------


def test_a_source_that_covers_the_run_is_used_as_it_is() -> None:
    narrow = TabulatedCrossSections(analytic_table(30.0))
    assert covering_source(narrow, 20.0) is narrow


def test_a_table_without_a_recipe_raises_the_domain_error_with_the_recompile_advice() -> None:
    old = TabulatedCrossSections(synthetic_tables())  # 10 MeV, no recipe
    with pytest.raises(ValueError, match="energy domain") as caught:
        covering_source(old, 50.0)
    assert "--e-max 100" in str(caught.value)


def test_a_table_from_unpinned_libraries_is_not_extended(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Only the libraries this release pins are rebuilt from automatically."""
    install_fake_libraries(monkeypatch, tmp_path / "epics")
    recipe = dataclasses.replace(
        analytic_recipe(30.0), libraries=(("eedl", "0" * 64), ("epdl", "1" * 64))
    )
    with pytest.raises(ValueError, match="energy domain") as caught:
        covering_source(TabulatedCrossSections(table_from_recipe(recipe)), 50.0)
    assert "--e-max" in str(caught.value)


def test_a_run_above_the_ladder_is_refused() -> None:
    with pytest.raises(ValueError, match="energy domain"):
        covering_source(TabulatedCrossSections(analytic_table(30.0)), 1500.0)


# -- bit identity below the reference top ---------------------------------------


_PROBE_TOP = 29.5
"""Highest probe energy (MeV). The restricted-range and bremsstrahlung-step grids of
the interface (64 MeV reference span) each have one interval straddling the narrow
table's 30 MeV top, whose trapezoid reads the narrow table's clamped value above it:
inside that interval (above 29.96 MeV for the range, 29.8 MeV for the bremsstrahlung
step) the narrow and wide answers differ, by 6e-10 relative for the range at 30 MeV.
That is the narrow table's own edge, not the lookup, and is left as it is: matching it
would move the 30 MeV table's numbers."""


def _probe_energies() -> np.ndarray:
    return np.geomspace(0.03, _PROBE_TOP, 157)


# (reference nodes, wide top): each pair's full-span inverse spacing differs from the
# 30 MeV table's in the last bits on at least one grid (measured), so each fails
# without the reference-span spacing; whether it does depends on rounding luck.
_WIDENINGS = [(96, 100.0), (512, 100.0), (2048, 300.0)]


@pytest.mark.parametrize(("n_points", "top"), _WIDENINGS)
def test_a_wider_table_answers_every_query_bit_for_bit_below_30_mev(
    n_points: int, top: float
) -> None:
    """The lookup's spacing comes from the 30 MeV reference span, not the full grid.

    Before, the inverse spacing was computed over the whole grid, so the same
    nodes gave lookups that differed in the last bits (~1e-12) between a
    30 MeV table and a wider one.
    """
    narrow = TabulatedCrossSections(analytic_table(30.0, n_points=n_points))
    wide = TabulatedCrossSections(analytic_table(top, n_points=n_points))
    for energy in map(float, _probe_energies()):
        for process in (
            PhotonProcess.COMPTON,
            PhotonProcess.PHOTOELECTRIC,
            PhotonProcess.PAIR,
            PhotonProcess.RAYLEIGH,
        ):
            assert wide.mu_over_rho(energy, WATER, process) == narrow.mu_over_rho(
                energy, WATER, process
            )
        assert wide.majorant(energy) == narrow.majorant(energy)
        assert wide.restricted_stopping_power(
            energy, WATER, ECUT_MEV
        ) == narrow.restricted_stopping_power(energy, WATER, ECUT_MEV)
        assert wide.radiative_stopping_power(energy, WATER) == narrow.radiative_stopping_power(
            energy, WATER
        )
        assert wide.moller_cross_section(energy, WATER, ECUT_MEV) == narrow.moller_cross_section(
            energy, WATER, ECUT_MEV
        )
        assert wide.csda_range(energy, WATER) == narrow.csda_range(energy, WATER)
        assert wide.scattering_power(energy, WATER, ECUT_MEV) == narrow.scattering_power(
            energy, WATER, ECUT_MEV
        )
        assert wide.restricted_range(energy, WATER, ECUT_MEV) == narrow.restricted_range(
            energy, WATER, ECUT_MEV
        )
        assert wide.positron_restricted_range(
            energy, WATER, ECUT_MEV
        ) == narrow.positron_restricted_range(energy, WATER, ECUT_MEV)
        assert wide.bremsstrahlung_step_coefficients(
            energy, WATER, PCUT_MEV
        ) == narrow.bremsstrahlung_step_coefficients(energy, WATER, PCUT_MEV)


@pytest.mark.parametrize(("n_points", "top"), _WIDENINGS)
def test_a_wider_table_flattens_to_the_same_kernel_tables_below_30_mev(
    n_points: int, top: float
) -> None:
    """Every per-run kernel table is a function of the run's energy, not the source's top.

    The kernel grids are laid from the cuts to the run's own ceiling
    (:func:`~pyradmc.data.tables.build_cross_section_tables`) and filled through the
    query API, so with bit-identical queries they are bit-identical too.
    """
    narrow = TabulatedCrossSections(analytic_table(30.0, n_points=n_points))
    wide = TabulatedCrossSections(analytic_table(top, n_points=n_points))
    for e_max in (6.0, 21.0, _PROBE_TOP):
        a = narrow.build_tables(ecut=ECUT_MEV, pcut=PCUT_MEV, e_max=e_max, n_points=128)
        b = wide.build_tables(ecut=ECUT_MEV, pcut=PCUT_MEV, e_max=e_max, n_points=128)
        for field in dataclasses.fields(a):
            left, right = getattr(a, field.name), getattr(b, field.name)
            if isinstance(left, np.ndarray):
                np.testing.assert_array_equal(left, right, err_msg=field.name)
            else:
                assert left == right, field.name


def test_a_table_without_a_recipe_keeps_its_full_span_spacing() -> None:
    """Old files are read exactly as before: their lookups do not move."""
    data = dataclasses.replace(analytic_table(100.0), recipe=None)
    xs = TabulatedCrossSections(data)
    log_e = np.log(data.photon_energies)
    expected = (log_e.size - 1) / (log_e[-1] - log_e[0])
    assert xs._p_inv_dlog == float(expected)  # the quantity under test


def test_the_library_path_variables_are_where_a_launch_finds_the_libraries(
    table_cache: Path,
    compiler: FakeCompiler,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    no_network: None,
) -> None:
    """Libraries outside the default cache, named as the validation tier names them."""
    stash = install_fake_libraries(monkeypatch, tmp_path / "stash")
    monkeypatch.setattr(build, "DEFAULT_CACHE_DIR", tmp_path / "empty")
    for which, variable in build.LIBRARY_PATH_ENV.items():
        monkeypatch.setenv(variable, str(stash / build.LIBRARY_FILES[which]))
    wide = extended_source(TabulatedCrossSections(analytic_table(30.0)), 50.0)
    assert wide.energy_max >= 50.0
    assert len(compiler.calls) == 1
