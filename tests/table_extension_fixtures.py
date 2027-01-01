"""Shared instruments for the compiled-table extension tests.

A real compile needs the EPICS libraries (validation tier). The fast tiers need a
table that is built *exactly* the way a compile is — on the append-only grids of
:func:`~pyradmc.data.tabulated.precompile.compiled_grids`, carrying a
:class:`~pyradmc.data.tabulated.recipe.TableRecipe` — but without the libraries. The
analytic source answers that: its values evaluated node by node on the compiled
grids are a deterministic function of the node energy, so a wider table repeats
every node and value of a narrower one, as a real compile does. They are a stand-in
for the compiler, never a statement about the libraries' data.
"""

from __future__ import annotations

import dataclasses
import hashlib
from pathlib import Path

import numpy as np
import pytest

from pyradmc import ECUT_MEV, PCUT_MEV
from pyradmc.data.analytic import AnalyticCrossSections
from pyradmc.data.interface import PhotonProcess
from pyradmc.data.material_table import MaterialTable
from pyradmc.data.materials import WATER
from pyradmc.data.tabulated import build
from pyradmc.data.tabulated.model import TabulatedData
from pyradmc.data.tabulated.precompile import COMPILED_GRID_E_REF, compiled_grids
from pyradmc.data.tabulated.recipe import TableRecipe

N_POINTS = 96
"""Nodes per reference span: small, so the instrument builds in milliseconds."""

_PROCESSES = (
    PhotonProcess.COMPTON,
    PhotonProcess.PHOTOELECTRIC,
    PhotonProcess.PAIR,
    PhotonProcess.RAYLEIGH,
)

FAKE_LIBRARY_BYTES = {"epdl": b"fake EPDL library\n", "eedl": b"fake EEDL library\n"}
"""Stand-in library files: what the extension verifies, never parsed."""

FAKE_LIBRARIES = tuple(
    sorted((which, hashlib.sha256(raw).hexdigest()) for which, raw in FAKE_LIBRARY_BYTES.items())
)


def analytic_recipe(e_max: float, *, n_points: int = N_POINTS) -> TableRecipe:
    """The recipe :func:`analytic_table` is built to."""
    return TableRecipe(
        strategy="berger-seltzer",
        pcut=PCUT_MEV,
        ecut=ECUT_MEV,
        delta_cut=ECUT_MEV,
        n_points=n_points,
        grid_e_ref=COMPILED_GRID_E_REF,
        coherent_points=512,
        e_max=e_max,
        materials=("water",),
        libraries=FAKE_LIBRARIES,
        compiler="test-instrument",
    )


def table_from_recipe(recipe: TableRecipe) -> TabulatedData:
    """Analytic water on the compiled grids of ``recipe``, carrying ``recipe``."""
    photon, electron, _ = compiled_grids(
        pcut=recipe.pcut, ecut=recipe.ecut, e_max=recipe.e_max, n_points=recipe.n_points
    )
    xs = AnalyticCrossSections()
    mu = {
        process: np.array([[xs.mu_over_rho(float(e), WATER, process) for e in photon]])
        for process in _PROCESSES
    }

    def row(quantity: object) -> np.ndarray:
        return np.array([[quantity(float(e)) for e in electron]])  # type: ignore[operator]

    cut = recipe.delta_cut
    return TabulatedData(
        photon_energies=photon,
        mu_over_rho=mu,
        electron_energies=electron,
        restricted_stopping=row(lambda e: xs.restricted_stopping_power(e, WATER, cut)),
        radiative_stopping=row(lambda e: xs.radiative_stopping_power(e, WATER)),
        moller=row(lambda e: xs.moller_cross_section(e, WATER, cut)),
        csda_range=row(lambda e: xs.csda_range(e, WATER)),
        scattering_power=row(lambda e: xs.scattering_power(e, WATER, cut)),
        delta_cut=cut,
        materials=recipe.materials,
        provenance="analytic water on the compiled grids (test instrument)",
        recipe=recipe,
    )


def analytic_table(e_max: float, *, n_points: int = N_POINTS) -> TabulatedData:
    """A compiled-shape water table reaching ``e_max``; see the module docstring."""
    return table_from_recipe(analytic_recipe(e_max, n_points=n_points))


class FakeCompiler:
    """Replaces :func:`~pyradmc.data.tabulated.extension.compile_from_recipe`; counts calls."""

    def __init__(self) -> None:
        self.calls: list[TableRecipe] = []

    def __call__(
        self,
        recipe: TableRecipe,
        libraries: dict[str, Path],
        material_table: MaterialTable | None = None,
    ) -> TabulatedData:
        assert set(libraries) == {"epdl", "eedl"}
        self.calls.append(recipe)
        return dataclasses.replace(table_from_recipe(recipe), material_table=material_table)


def install_fake_libraries(monkeypatch: pytest.MonkeyPatch, directory: Path) -> Path:
    """Put the stand-in libraries in ``directory`` and pin their digests there."""
    directory.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(build, "DEFAULT_CACHE_DIR", directory)
    for variable in build.LIBRARY_PATH_ENV.values():
        monkeypatch.delenv(variable, raising=False)
    for which, raw in FAKE_LIBRARY_BYTES.items():
        (directory / build.LIBRARY_FILES[which]).write_bytes(raw)
        monkeypatch.setitem(build.LIBRARY_SHA256, which, hashlib.sha256(raw).hexdigest())
    return directory


def pin_fake_digests(monkeypatch: pytest.MonkeyPatch, library_dir: Path) -> None:
    """Pin the stand-in digests but leave ``library_dir`` (the library cache) empty."""
    monkeypatch.setattr(build, "DEFAULT_CACHE_DIR", library_dir)
    for variable in build.LIBRARY_PATH_ENV.values():
        monkeypatch.delenv(variable, raising=False)
    for which, raw in FAKE_LIBRARY_BYTES.items():
        monkeypatch.setitem(build.LIBRARY_SHA256, which, hashlib.sha256(raw).hexdigest())
