"""The prebuild of CI's GS cache: right laws, exact node windows, a full identity."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

import tests.build_gs_grids as prebuild
from pyradmc.data import goudsmit_saunderson as gs
from pyradmc.data.interface import _GS_BINS_PER_LOG, _GS_THETA2_MIN
from pyradmc.data.materials import AIR, MATERIALS, WATER


def test_builds_exactly_the_declared_nodes(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """One persistent build per law, over the nodes ``WINDOWS`` declares."""
    built = {}

    def fill(ix0, ix_top, iy0, iy_top, stored, nodes, bins, workers=None, *, law=None):
        built[law] = prebuild.Window(ix0, ix_top, iy_top)
        assert iy0 == math.floor(math.log(_GS_THETA2_MIN) * _GS_BINS_PER_LOG)
        return gs.np.zeros((ix_top - ix0 + 1, iy_top - iy0 + 1, nodes + 1))

    monkeypatch.setattr(gs, "_fill_rectangle", fill)
    monkeypatch.setattr(gs, "_GS_GRID_CACHE_DIR", tmp_path)
    monkeypatch.setattr(gs, "_grid_cache", {})
    prebuild.build()

    water, air = (gs.McKinleyFeshbachLaw(MATERIALS[m].composition) for m in (WATER, AIR))
    assert built == prebuild.WINDOWS
    assert set(built) == {None, water, air}
    assert {p.name for p in tmp_path.iterdir()} == {
        gs._grid_cache_file(tmp_path, law).name for law in built
    }


def test_identity_follows_windows_and_construction(monkeypatch: pytest.MonkeyPatch) -> None:
    """A wider window or another construction must miss the cache, or it is never saved."""
    first = prebuild.identity()
    assert prebuild.identity() == first
    with monkeypatch.context() as patch:
        wider = {law: w._replace(iy_top=w.iy_top + 1) for law, w in prebuild.WINDOWS.items()}
        patch.setattr(prebuild, "WINDOWS", wider)
        assert prebuild.identity() != first
    monkeypatch.setattr(gs, "_GS_GRID_CACHE_VERSION", -1)
    assert prebuild.identity() != first
