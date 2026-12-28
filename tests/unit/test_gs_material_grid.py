r"""Goudsmit-Saunderson grids under a single-scattering law other than screened Rutherford.

A source whose elastic shape carries the McKinley-Feshbach spin factor
(:meth:`~pyradmc.data.interface.CrossSectionSource.elastic_spin_factor`) needs
grid nodes built with that law, one law per material. The spin-free grid, its
cache file and its rows stay exactly as they were: the analytic source must not
move by a bit.

The device grid stacks one block of eta columns per law along the eta axis, and
shifts each material's ``log_eta`` row by a whole number of nodes so the kernel's
unchanged lookup lands in that material's block. These tests pin that the shifted
lookup reads the same rows, at the same interpolation weights, as the law's own
grid read at the unshifted key.

The windows here sit at the theta2 floor, where every node is a cheap planar one.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

import pyradmc.data.goudsmit_saunderson as gs
from pyradmc.data.goudsmit_saunderson import (
    McKinleyFeshbachLaw,
    build_gs_grid,
    build_gs_material_grid,
    gs_node_row,
    gs_window_from_tables,
)
from pyradmc.data.interface import _GS_BINS_PER_LOG
from pyradmc.data.materials import CORTICAL_BONE, MATERIALS, WATER

LOG_ETA = -11.5
WINDOW = {"log_eta_min": LOG_ETA, "log_eta_max": LOG_ETA, "theta2_max": 4.0e-12}
# Off the floor (Lambda ~ 0.2-1.5, planar nodes): rows with a shape to compare.
SHAPED = {**WINDOW, "theta2_max": 2.0e-4, "theta2_min": 1.0e-4}
WATER_LAW = McKinleyFeshbachLaw(MATERIALS[WATER].composition)
BONE_LAW = McKinleyFeshbachLaw(MATERIALS[CORTICAL_BONE].composition)


@pytest.fixture
def fresh(monkeypatch: pytest.MonkeyPatch, tmp_path):
    """Empty process caches and a private disk cache."""
    monkeypatch.setattr(gs, "_grid_cache", {})
    monkeypatch.setattr(gs, "_lazy_grid_cache", {})
    monkeypatch.setattr(gs, "_row_cache", {})
    monkeypatch.setattr(gs, "_GS_GRID_CACHE_DIR", tmp_path)
    return tmp_path


class TestLawGrid:
    def test_the_spin_free_identity_is_unchanged(self, tmp_path) -> None:
        """No law: the key, and so the cache file every existing grid lives in, is
        the one it was; a law appends its identity and gets its own file."""
        assert gs._grid_cache_key(None) == gs._grid_cache_key()
        assert gs._grid_cache_file(tmp_path, None) == gs._grid_cache_file(tmp_path)
        keyed = gs._grid_cache_key(WATER_LAW)
        assert keyed[: len(gs._grid_cache_key())] == gs._grid_cache_key()
        assert WATER_LAW.identity in keyed
        files = {gs._grid_cache_file(tmp_path, law) for law in (None, WATER_LAW, BONE_LAW)}
        assert len(files) == 3

    def test_law_nodes_are_the_spin_rows(self, fresh) -> None:
        """Every node of a law's grid is ``gs_node_row`` with the law's coefficients
        at the node's eta, bit for bit; and the law changes the rows (off the floor,
        where the floor's rows are all in the widest bin whatever the law)."""
        grid = build_gs_grid(**SHAPED, law=WATER_LAW)
        plain = build_gs_grid(**SHAPED)
        assert grid.law == WATER_LAW
        assert plain.law is None
        for i in range(grid.values.shape[0]):
            eta = math.exp((grid.ix0 + i) / _GS_BINS_PER_LOG)
            for j in range(grid.values.shape[1]):
                theta2 = math.exp((grid.iy0 + j) / _GS_BINS_PER_LOG)
                row = gs_node_row(eta, theta2, spin=WATER_LAW.coefficients(eta))
                assert grid.values[i, j].tobytes() == row.tobytes()
        assert not np.array_equal(grid.values, plain.values)

    def test_a_law_grid_persists_in_its_own_file(self, fresh, monkeypatch) -> None:
        first = build_gs_grid(**WINDOW, law=WATER_LAW)
        assert gs._grid_cache_file(fresh, WATER_LAW).is_file()
        assert not gs._grid_cache_file(fresh).is_file()

        def refuse(*args: object, **kwargs: object) -> None:
            raise AssertionError("a stored law grid must load, not rebuild")

        gs._grid_cache.clear()
        monkeypatch.setattr(gs, "gs_scaled_deflection_table", refuse)
        second = build_gs_grid(**WINDOW, law=WATER_LAW)
        assert second.law == WATER_LAW
        assert second.values.tobytes() == first.values.tobytes()

    def test_the_reference_reads_the_law_grid(self, fresh) -> None:
        """The lazy reference rows are the eager rows of the same law."""
        eager = build_gs_grid(**SHAPED, law=WATER_LAW)
        ix, iy = eager.ix0, eager.iy0
        rows = gs.gs_grid_nodes(ix, iy, WATER_LAW)
        expected = (
            eager.values[0, 0],
            eager.values[1, 0],
            eager.values[0, 1],
            eager.values[1, 1],
        )
        for got, want in zip(rows, expected, strict=True):
            assert got.tobytes() == want.tobytes()
        assert gs._grid_cache_file(fresh, WATER_LAW).is_file()
        spin_free = gs.gs_grid_nodes(ix, iy)
        assert spin_free[0].tobytes() != rows[0].tobytes()


def _fake_tables(log_eta: np.ndarray) -> SimpleNamespace:
    """The three fields the window reads; theta2 stays at the floor."""
    n_materials, n_points = log_eta.shape
    return SimpleNamespace(
        log_eta=log_eta,
        scattering_power=np.full((n_materials, n_points), 1.0e-12),
        restricted_range=np.full((n_materials, n_points), 4.0),
    )


LOG_ETA_ROWS = np.array(
    [
        np.linspace(-11.62, -11.41, 7),
        np.linspace(-11.55, -11.20, 7),
        np.linspace(-11.70, -11.48, 7),
        np.linspace(-11.40, -11.30, 7),
    ]
)


class TestMaterialGrid:
    def test_without_laws_it_is_the_spin_free_grid(self, fresh) -> None:
        """All laws None: exactly :func:`build_gs_grid` on the joint window, and the
        tables' own ``log_eta`` (no shift, nothing re-uploaded)."""
        tables = _fake_tables(LOG_ETA_ROWS)
        laws = [None, None, None, None]
        material_grid = build_gs_material_grid(tables, [0, 1, 2], laws)
        plain = build_gs_grid(*gs_window_from_tables(tables, [0, 1, 2]))
        assert material_grid.log_eta is None
        assert material_grid.grid.values.tobytes() == plain.values.tobytes()
        assert (material_grid.grid.ix0, material_grid.grid.iy0) == (plain.ix0, plain.iy0)

    @pytest.mark.parametrize("cast", [np.float64, np.float32])
    def test_shifted_keys_read_each_laws_own_rows(self, fresh, cast: type) -> None:
        """At every tabulated ``log_eta`` and between them, the stacked grid read at
        the shifted key gives the law's own rows at the unshifted key, with the same
        interpolation weight (to float32 dust when cast as the engine casts)."""
        tables = _fake_tables(LOG_ETA_ROWS)
        # Materials 0 and 2 share a law (one block); 1 has its own; 3 is absent.
        laws = [WATER_LAW, BONE_LAW, WATER_LAW, BONE_LAW]
        present = [0, 1, 2]
        material_grid = build_gs_material_grid(tables, present, laws)
        stacked = material_grid.grid
        shifted = material_grid.log_eta
        assert shifted is not None
        assert shifted.shape == LOG_ETA_ROWS.shape
        np.testing.assert_array_equal(shifted[3], LOG_ETA_ROWS[3])

        _, _, theta2_max = gs_window_from_tables(tables, present)

        def shifted_key(m: int, log_eta: float) -> float:
            """The kernel's key: the shifted row interpolated (here: a constant shift)."""
            return float(log_eta + (shifted[m, 0] - LOG_ETA_ROWS[m, 0]))

        for m in present:
            own = build_gs_grid(
                float(LOG_ETA_ROWS[m].min()), float(LOG_ETA_ROWS[m].max()), theta2_max, law=laws[m]
            )
            nodes = (shifted[m] - LOG_ETA_ROWS[m]) * _GS_BINS_PER_LOG
            np.testing.assert_allclose(nodes, np.round(nodes[0]), rtol=0.0, atol=1e-9)
            probes = np.concatenate(
                (LOG_ETA_ROWS[m], 0.5 * (LOG_ETA_ROWS[m][1:] + LOG_ETA_ROWS[m][:-1]))
            )
            for log_eta in probes:
                key = float(cast(shifted_key(m, log_eta))) * _GS_BINS_PER_LOG
                ix = math.floor(key) - stacked.ix0
                assert 0 <= ix < stacked.values.shape[0] - 1
                exact = log_eta * _GS_BINS_PER_LOG
                own_ix = math.floor(exact) - own.ix0
                dust = 1.0e-12 if cast is np.float64 else 2.0e-5
                assert (key - math.floor(key)) == pytest.approx(exact - math.floor(exact), abs=dust)
                for d in (0, 1):
                    np.testing.assert_array_equal(
                        stacked.values[ix + d, :, :],
                        own.values[own_ix + d, stacked.iy0 - own.iy0 :][: stacked.values.shape[1]],
                    )

    def test_float_dust_at_a_block_edge_stays_in_the_block(self, fresh) -> None:
        """A key a float32 ulp below a material's smallest ``log_eta`` (or above its
        largest) still brackets two nodes of that material's law: each block carries
        one node of margin on either side."""
        tables = _fake_tables(LOG_ETA_ROWS)
        laws = [WATER_LAW, BONE_LAW, WATER_LAW, BONE_LAW]
        material_grid = build_gs_material_grid(tables, [0, 1], laws)
        stacked = material_grid.grid
        shifted = material_grid.log_eta
        assert shifted is not None
        for m in (0, 1):
            law_rows = build_gs_grid(
                *gs_window_from_tables(tables, [m])[:2],
                gs_window_from_tables(tables, [0, 1])[2],
                law=laws[m],
            )
            for edge, step in ((shifted[m].min(), -1), (shifted[m].max(), 1)):
                dusted = np.nextafter(np.float32(edge), np.float32(step * np.inf))
                key = float(dusted) * _GS_BINS_PER_LOG
                ix = math.floor(key) - stacked.ix0
                assert 0 <= ix < stacked.values.shape[0] - 1
                shift = (shifted[m, 0] - LOG_ETA_ROWS[m, 0]) * _GS_BINS_PER_LOG
                unshifted = math.floor(key - shift)
                for d in (0, 1):
                    column = unshifted + d - law_rows.ix0
                    np.testing.assert_array_equal(
                        stacked.values[ix + d, :, :],
                        law_rows.values[column, stacked.iy0 - law_rows.iy0 :][
                            : stacked.values.shape[1]
                        ],
                    )
