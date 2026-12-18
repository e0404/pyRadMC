"""The Warp engine's wiring of per-material Goudsmit-Saunderson laws.

What the stacked grid and its shifted ``log_eta`` mean is pinned on the data side
(``tests/unit/test_gs_material_grid.py``); the transport they produce, against
the reference backend, in the validation tier (``test_gs_thorax_cross_backend``,
``test_gs_vhee_cross_backend``, both on the tabulated source). Here: the engine
asks the source for each present material's law, hands them to the builder by
material index, and uploads what comes back, including ``log_eta`` only when the
builder shifts it. The builder is stubbed, so nothing is built.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("warp", reason="warp-lang optional dependency not installed")

import pyradmc.data.goudsmit_saunderson as gs
from pyradmc import ECUT_MEV, PCUT_MEV
from pyradmc.data.analytic import AnalyticCrossSections
from pyradmc.data.goudsmit_saunderson import (
    GSGridTables,
    GSMaterialGrid,
    McKinleyFeshbachLaw,
)
from pyradmc.data.materials import CORTICAL_BONE, MATERIALS, WATER
from pyradmc.geometry.grid import VoxelGrid

pytestmark = pytest.mark.warp

E_MAX = 6.0


class _SpinAnalytic(AnalyticCrossSections):
    """The analytic source with a spin law on every material: a wiring probe only."""

    def elastic_spin_factor(self, material: int) -> McKinleyFeshbachLaw:
        super().elastic_spin_factor(material)
        return McKinleyFeshbachLaw(MATERIALS[material].composition)


def _grid() -> VoxelGrid:
    material = np.full((4, 4, 4), WATER, dtype=np.int32)
    material[:, :, 2:] = CORTICAL_BONE
    return VoxelGrid(
        shape=(4, 4, 4),
        spacing=(1.0, 1.0, 1.0),
        density=np.ones((4, 4, 4)),
        material=material,
    )


def _engine(source_type: type[AnalyticCrossSections]):
    from pyradmc.backends.warp.engine import WarpEngine

    grid = _grid()
    xs = source_type(geometry_densities=grid.max_density_by_material())
    return WarpEngine(grid=grid, cross_sections=xs, device="cpu")


@pytest.fixture
def recorded(monkeypatch: pytest.MonkeyPatch):
    """Replace the builder; record its arguments and return a tiny marked grid."""
    calls: list[tuple[list[int], list[McKinleyFeshbachLaw | None]]] = []

    def build(tables, materials, laws):  # type: ignore[no-untyped-def]
        calls.append((list(materials), list(laws)))
        values = np.arange(2 * 3 * 4, dtype=np.float64).reshape(2, 3, 4)
        grid = GSGridTables(values=values, ix0=-40, iy0=-110, n_u=3, bins_per_log=4.0)
        if all(law is None for law in laws):
            return GSMaterialGrid(grid, None)
        rows = np.arange(tables.log_eta.shape[0], dtype=np.float64)[:, None]
        return GSMaterialGrid(grid, tables.log_eta + 0.25 * rows)

    monkeypatch.setattr(gs, "build_gs_material_grid", build)
    return calls


def test_laws_reach_the_builder_and_the_shifted_log_eta_the_kernel(recorded) -> None:
    engine = _engine(_SpinAnalytic)
    tab = engine._upload_tables(E_MAX, PCUT_MEV, ECUT_MEV, "cpu", with_gs=True)
    host = engine._table_cache[(ECUT_MEV, PCUT_MEV, E_MAX)]

    [(materials, laws)] = recorded
    assert materials == [WATER, CORTICAL_BONE]
    assert len(laws) == host.log_eta.shape[0]
    for m, law in enumerate(laws):
        expected = McKinleyFeshbachLaw(MATERIALS[m].composition) if m in materials else None
        assert law == expected
    rows = np.arange(host.log_eta.shape[0], dtype=np.float64)[:, None]
    np.testing.assert_array_equal(
        tab.log_eta.numpy(), (host.log_eta + 0.25 * rows).astype(np.float32)
    )
    assert (tab.gs_ix0, tab.gs_iy0, tab.gs_n_eta, tab.gs_n_theta2, tab.gs_n_u) == (
        -40,
        -110,
        2,
        3,
        3,
    )
    # A run without GS keeps the tables' own log_eta (it never reads it).
    plain = engine._upload_tables(E_MAX, PCUT_MEV, ECUT_MEV, "cpu", with_gs=False)
    np.testing.assert_array_equal(plain.log_eta.numpy(), host.log_eta.astype(np.float32))


def test_without_laws_the_tables_own_log_eta_is_uploaded(recorded) -> None:
    engine = _engine(AnalyticCrossSections)
    tab = engine._upload_tables(E_MAX, PCUT_MEV, ECUT_MEV, "cpu", with_gs=True)
    host = engine._table_cache[(ECUT_MEV, PCUT_MEV, E_MAX)]
    [(_, laws)] = recorded
    assert all(law is None for law in laws)
    np.testing.assert_array_equal(tab.log_eta.numpy(), host.log_eta.astype(np.float32))
