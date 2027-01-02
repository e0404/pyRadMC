"""Validation tier: materials given by composition, compiled from the EPICS libraries.

Photon data come from EPDL by element. PTFE, PMMA and titanium, none of them in the
registry, are compared with the mass attenuation coefficients of NIST XCOM as tabulated by
Hubbell & Seltzer (NISTIR 5632, doi:10.18434/T4D01F; retrieved 2027-01-01). The element
data shipped in :mod:`pyradmc.data.elements` are compared with the EEDL file they were read
from. Skips unless ``PYRADMC_EPDL_PATH`` and ``PYRADMC_EEDL_PATH`` point at the libraries.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from pyradmc.data.elements import ELEMENTS
from pyradmc.data.material_table import MaterialTable, read_material_table
from pyradmc.data.materials import MATERIALS
from pyradmc.data.tabulated.endf import read_tab1_by_mf
from pyradmc.data.tabulated.format import load_tables, save_tables
from pyradmc.data.tabulated.precompile import compile_materials
from pyradmc.data.tabulated.source import TabulatedCrossSections

TABLE = """\
name      material  density  I_eV  H       C       O       F       Ti
water     -         -        -     -       -       -       -       -
ptfe      -         2.2      99.1  -       24.0183 -       75.9817 -
pmma      -         1.19     74    8.0538  59.9848 31.9614 -       -
titanium  -         4.54     -     -       -       -       -       100
water_78  water     -        78    -       -       -       -       -
"""
ENERGIES = (0.05, 0.1, 0.5, 1.25, 2.0, 6.0, 10.0, 20.0)
# Total mass attenuation coefficient with coherent scattering, cm^2/g.
XCOM = {
    "ptfe": (0.2132, 0.15, 0.0838, 0.05469, 0.0428, 0.0246, 0.0202, 0.01722),
    "pmma": (0.2074, 0.1641, 0.0941, 0.06143, 0.04796, 0.02659, 0.02105, 0.01684),
    "titanium": (1.213, 0.2721, 0.08191, 0.05263, 0.0418, 0.02868, 0.02727, 0.02844),
}


def _libraries() -> dict[str, str]:
    paths = {which: os.environ.get(f"PYRADMC_{which.upper()}_PATH") for which in ("epdl", "eedl")}
    if not all(path and Path(path).is_file() for path in paths.values()):
        pytest.skip("set PYRADMC_EPDL_PATH and PYRADMC_EEDL_PATH to run this validation")
    return {which: Path(str(path)).read_text(encoding="latin-1") for which, path in paths.items()}


@pytest.mark.validation
def test_derived_rows_compile(tmp_path: Path) -> None:
    """Photons match XCOM within 1 %, and the file carries the rows it was compiled for."""
    texts = _libraries()
    path = tmp_path / "table.txt"
    path.write_text(TABLE, encoding="utf-8")
    table = read_material_table(path)
    data = compile_materials(texts["epdl"], texts["eedl"], material_table=table)
    source = TabulatedCrossSections(load_tables(save_tables(data, tmp_path / "t.npz")))
    assert source.material_table == table
    for name, expected in XCOM.items():
        row = table.index(name)
        ours = [sum(source.mu_over_rho(e, row, p) for p in data.mu_over_rho) for e in ENERGIES]
        np.testing.assert_allclose(ours, expected, rtol=0.01, err_msg=name)

    # A changed I-value moves the electron stopping and nothing else.
    registry = compile_materials(
        texts["epdl"], texts["eedl"], material_table=MaterialTable(MATERIALS[:1])
    )
    changed = table.index("water_78")
    for process, values in registry.mu_over_rho.items():
        np.testing.assert_array_equal(data.mu_over_rho[process][changed], values[0])
    for field in ("radiative_stopping", "moller", "scattering_power"):
        np.testing.assert_array_equal(getattr(data, field)[changed], getattr(registry, field)[0])
    ratio = data.restricted_stopping[changed] / registry.restricted_stopping[0]
    assert ratio.min() > 0.99
    assert ratio.max() <= 1.0 + 1.0e-12
    assert ratio.min() < 0.997


@pytest.mark.validation
def test_shell_energies_are_eedls() -> None:
    """Every binding energy shipped is an ionization threshold of the library."""
    thresholds: dict[int, set[float]] = {z: set() for z in ELEMENTS}
    for (mat, mt), (energy, _) in read_tab1_by_mf(_libraries()["eedl"], 23).items():
        if mat // 100 in thresholds and 534 <= mt <= 572:
            thresholds[mat // 100].add(float(energy[0]))
    for z, element in ELEMENTS.items():
        ours = sorted({binding for _, binding in element.shells})
        np.testing.assert_allclose(ours, sorted(thresholds[z]), rtol=1.0e-5, err_msg=element.symbol)
