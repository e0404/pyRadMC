"""Validation tier: compiling a material table of one's own from the EPICS libraries.

The compiled rows follow the table's order and depend on each row's material alone: a
reordered table compiles to the registry's rows, reordered, bit for bit. Skips unless
``PYRADMC_EPDL_PATH`` and ``PYRADMC_EEDL_PATH`` point at the libraries.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from pyradmc.data.material_table import DEFAULT_MATERIAL_TABLE, MaterialTable
from pyradmc.data.tabulated.extension import compile_from_recipe
from pyradmc.data.tabulated.format import load_tables, save_tables
from pyradmc.data.tabulated.precompile import compile_materials
from pyradmc.data.tabulated.source import TabulatedCrossSections

NAMES = ("cortical_bone", "water", "tungsten")
_ELECTRON = ("restricted_stopping", "radiative_stopping", "moller", "csda_range")


@pytest.mark.validation
def test_a_reordered_table_compiles_to_the_reordered_rows(tmp_path: Path) -> None:
    paths = {which: os.environ.get(f"PYRADMC_{which.upper()}_PATH") for which in ("epdl", "eedl")}
    if not all(path and Path(path).is_file() for path in paths.values()):
        pytest.skip("set PYRADMC_EPDL_PATH and PYRADMC_EEDL_PATH to run this validation")
    files = {which: Path(str(path)) for which, path in paths.items()}
    texts = [files[which].read_text(encoding="latin-1") for which in ("epdl", "eedl")]
    table = MaterialTable.from_names(NAMES)
    ours = compile_materials(*texts, n_points=128, material_table=table)
    registry = compile_materials(*texts, n_points=128)
    rows = [DEFAULT_MATERIAL_TABLE.index(name) for name in NAMES]

    assert ours.materials == NAMES
    assert ours.material_table == table
    assert registry.material_table is None
    for process, values in ours.mu_over_rho.items():
        np.testing.assert_array_equal(values, registry.mu_over_rho[process][rows])
    for field in (*_ELECTRON, "scattering_power", "coherent_cumulative"):
        np.testing.assert_array_equal(getattr(ours, field), getattr(registry, field)[rows])

    # The file alone is enough to use the table and to build it again.
    loaded = load_tables(save_tables(ours, tmp_path / "ours.npz", dtype=np.float64))
    assert TabulatedCrossSections(loaded).material_table == table
    assert loaded.recipe is not None
    again = compile_from_recipe(loaded.recipe, files, loaded.material_table)
    np.testing.assert_array_equal(again.restricted_stopping, ours.restricted_stopping)
