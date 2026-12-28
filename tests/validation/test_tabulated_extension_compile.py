"""Validation tier: a real 30 MeV compiled table is widened at launch for a 50 MeV run.

End to end with the EPICS libraries: water is compiled to 30 MeV exactly as the build
tool does (library digests recorded, saved at float32), and handed to both engines
for a 50 MeV electron pencil beam. Each engine must run it on the table widened to
the 100 MeV rung, compiled once from the cached libraries into a temporary table
cache and reused afterwards; and below 30 MeV the widened table must answer, and
flatten, bit for bit as the 30 MeV table does.

The libraries are read where ``PYRADMC_EPDL_PATH`` / ``PYRADMC_EEDL_PATH`` point (both
in one directory, under their release names), and only read: the table cache is a
temporary directory. Otherwise the test skips.
"""

from __future__ import annotations

import dataclasses
import os
from pathlib import Path

import numpy as np
import pytest

from pyradmc import ECUT_MEV, PCUT_MEV
from pyradmc.backends.ref.engine import ReferenceEngine
from pyradmc.data.interface import PhotonProcess
from pyradmc.data.materials import WATER
from pyradmc.data.tabulated import build, extension
from pyradmc.data.tabulated.extension import TABLE_CACHE_ENV, extended_source
from pyradmc.data.tabulated.format import load_tables, save_tables
from pyradmc.data.tabulated.model import TabulatedData
from pyradmc.data.tabulated.precompile import compile_water
from pyradmc.data.tabulated.source import TabulatedCrossSections
from pyradmc.geometry.grid import VoxelGrid
from pyradmc.geometry.source import PencilBeamSource
from pyradmc.rng.host import HostRNG
from tests.conftest import SEED


def _library_dir() -> Path:
    epdl = os.environ.get("PYRADMC_EPDL_PATH")
    eedl = os.environ.get("PYRADMC_EEDL_PATH")
    if not (epdl and Path(epdl).is_file() and eedl and Path(eedl).is_file()):
        pytest.skip("set PYRADMC_EPDL_PATH and PYRADMC_EEDL_PATH to run this validation")
    directory = Path(epdl).parent
    if Path(eedl).parent != directory or any(
        not (directory / name).is_file() for name in build.LIBRARY_FILES.values()
    ):
        pytest.skip("the extension reads both libraries from one directory, by release name")
    return directory


@pytest.fixture(scope="module")
def table_file(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Water to 30 MeV, compiled and saved as ``python -m ...build`` would."""
    directory = _library_dir()
    epdl = (directory / build.LIBRARY_FILES["epdl"]).read_text(encoding="latin-1")
    eedl = (directory / build.LIBRARY_FILES["eedl"]).read_text(encoding="latin-1")
    data = compile_water(epdl, eedl, e_max=30.0, libraries=build.LIBRARY_SHA256)
    return save_tables(data, tmp_path_factory.mktemp("compiled") / "water.npz")


@pytest.fixture(scope="module")
def table_cache(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tmp_path_factory.mktemp("table-cache")


@pytest.fixture
def libraries(monkeypatch: pytest.MonkeyPatch, table_cache: Path) -> None:
    """Read the real libraries, write widened tables to the temporary cache."""
    monkeypatch.setattr(build, "DEFAULT_CACHE_DIR", _library_dir())
    monkeypatch.setenv(TABLE_CACHE_ENV, str(table_cache))


def _grid() -> VoxelGrid:
    return VoxelGrid.uniform_water(shape=(6, 6, 10), spacing=(1.0, 1.0, 1.0))


def _source(table_file: Path, grid: VoxelGrid) -> TabulatedCrossSections:
    return TabulatedCrossSections(
        load_tables(table_file), geometry_densities=grid.max_density_by_material()
    )


@pytest.mark.validation
def test_a_30_mev_table_runs_a_50_mev_electron_beam_widened(
    table_file: Path, libraries: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("warp")
    from pyradmc.backends.warp.engine import WarpEngine

    grid = _grid()
    beam = PencilBeamSource(50.0, (3.0, 3.0, -1.0), (0.0, 0.0, 1.0))
    source = _source(table_file, grid)
    assert source.energy_max == pytest.approx(30.0, rel=1e-12)

    ref = ReferenceEngine(grid=grid, cross_sections=source, rng=HostRNG()).run(
        beam, n_histories=20, n_batches=2, seed=SEED, primary_kind="electron"
    )
    # Compiled once, by the run above: every later engine reads the cache.
    calls: list[object] = []

    def refuse(*args: object, **kwargs: object) -> None:
        calls.append(args)
        raise AssertionError("the widened table must come from the cache")

    monkeypatch.setattr(extension, "compile_from_recipe", refuse)
    warp = WarpEngine(grid=grid, cross_sections=_source(table_file, grid), device="cpu").run(
        beam, n_histories=2_000, n_batches=4, seed=SEED, primary_kind="electron"
    )
    assert calls == []
    for result in (ref, warp):
        assert result.provenance is not None
        note = result.provenance.cross_section_extension
        assert note is not None and "e_max=100 MeV" in note
        books = result.energy_deposited + result.energy_escaped + result.energy_unscored
        assert books == pytest.approx(result.energy_emitted, rel=1e-4)
        assert result.energy_deposited > 0.0
    assert source.energy_max == pytest.approx(30.0, rel=1e-12)  # untouched


@pytest.mark.validation
def test_the_widened_real_table_is_bit_identical_below_30_mev(
    table_file: Path, libraries: None
) -> None:
    narrow = TabulatedCrossSections(load_tables(table_file))
    wide = extended_source(narrow, 50.0)
    assert wide.energy_max >= 100.0
    _assert_same_answers(narrow, wide)


@pytest.mark.validation
def test_the_widened_real_table_flattens_bit_identically_below_30_mev(
    table_file: Path, libraries: None
) -> None:
    narrow = TabulatedCrossSections(load_tables(table_file))
    wide = extended_source(narrow, 50.0)
    for e_max in (6.0, 18.0):
        a = narrow.build_tables(ecut=ECUT_MEV, pcut=PCUT_MEV, e_max=e_max)
        b = wide.build_tables(ecut=ECUT_MEV, pcut=PCUT_MEV, e_max=e_max)
        for field in dataclasses.fields(a):
            left, right = getattr(a, field.name), getattr(b, field.name)
            if isinstance(left, np.ndarray):
                np.testing.assert_array_equal(left, right, err_msg=field.name)
            else:
                assert left == right, field.name


def _assert_same_answers(narrow: TabulatedCrossSections, wide: TabulatedCrossSections) -> None:
    data: TabulatedData = narrow.data
    for energy in map(float, np.geomspace(0.03, 29.5, 97)):
        for process in data.mu_over_rho:
            assert wide.mu_over_rho(energy, WATER, process) == narrow.mu_over_rho(
                energy, WATER, process
            )
        for query in (
            lambda xs, e: xs.restricted_stopping_power(e, WATER, ECUT_MEV),
            lambda xs, e: xs.radiative_stopping_power(e, WATER),
            lambda xs, e: xs.moller_cross_section(e, WATER, ECUT_MEV),
            lambda xs, e: xs.csda_range(e, WATER),
            lambda xs, e: xs.scattering_power(e, WATER, ECUT_MEV),
            lambda xs, e: xs.restricted_range(e, WATER, ECUT_MEV),
        ):
            assert query(wide, energy) == query(narrow, energy)
    x_grid = np.geomspace(1.0e-6, 30.0, 64)
    np.testing.assert_array_equal(
        wide.coherent_cumulative(x_grid, WATER), narrow.coherent_cumulative(x_grid, WATER)
    )
    assert PhotonProcess.RAYLEIGH in data.mu_over_rho
