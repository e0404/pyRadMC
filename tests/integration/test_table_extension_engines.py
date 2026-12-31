"""Both engines run a compiled table that does not reach the run on the table widened.

At launch, ``run`` and ``run_dij`` of the reference and the Warp engine find that the
run's energy ceiling lies above the tabulated source's top, and instead of refusing
they run on the same table compiled wider (:mod:`pyradmc.data.tabulated.extension`),
with everything they derive from a source (flattened tables, range and GS grids,
majorants, model tables) derived from the widened one. The user's source object is
untouched, the widening is recorded in the result's provenance, and a run the table
covers is not affected at all.

The compiler is the analytic stand-in of :mod:`tests.table_extension_fixtures`, so
this runs without the EPICS libraries; the real compile is in the validation tier
(``tests/validation/test_tabulated_extension_compile.py``). Below 30 MeV a widened table must give
the *same* transport, bit for bit within a target (AGENTS.md 2.3); that is pinned
here on both engines.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from pyradmc.backends.ref.engine import ReferenceEngine
from pyradmc.data.tabulated import extension
from pyradmc.data.tabulated.extension import TABLE_CACHE_ENV
from pyradmc.data.tabulated.source import TabulatedCrossSections
from pyradmc.geometry.grid import VoxelGrid
from pyradmc.geometry.source import BeamletGridSource, PencilBeamSource
from pyradmc.rng.host import HostRNG
from tests.conftest import SEED
from tests.table_extension_fixtures import FakeCompiler, analytic_table, install_fake_libraries
from tests.unit.test_tabulated_format import synthetic_tables


@pytest.fixture
def compiler(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> FakeCompiler:
    """A temporary table cache, stand-in libraries, and the counting stand-in compiler."""
    monkeypatch.setenv(TABLE_CACHE_ENV, str(tmp_path / "tables"))
    install_fake_libraries(monkeypatch, tmp_path / "epics")
    fake = FakeCompiler()
    monkeypatch.setattr(extension, "compile_from_recipe", fake)
    return fake


def _grid() -> VoxelGrid:
    return VoxelGrid.uniform_water(shape=(4, 4, 6), spacing=(1.0, 1.0, 1.0))


def _narrow(grid: VoxelGrid) -> TabulatedCrossSections:
    return TabulatedCrossSections(
        analytic_table(30.0), geometry_densities=grid.max_density_by_material()
    )


def _electrons(energy: float) -> PencilBeamSource:
    return PencilBeamSource(energy, (2.0, 2.0, -1.0), (0.0, 0.0, 1.0))


def _beamlets(energy: float) -> BeamletGridSource:
    return BeamletGridSource(energy, -1.0, (0.0, 4.0), (0.0, 4.0), 2, 2)


def _assert_widened(provenance: object, source: TabulatedCrossSections) -> None:
    note = getattr(provenance, "cross_section_extension", None)
    assert note is not None and "e_max=100 MeV" in note, note
    assert source.energy_max == pytest.approx(30.0, rel=1e-12)  # the user's source, untouched


# -- the reference engine -------------------------------------------------------


def test_reference_run_widens_the_table_for_a_50_mev_electron_beam(
    compiler: FakeCompiler,
) -> None:
    grid = _grid()
    source = _narrow(grid)
    engine = ReferenceEngine(grid=grid, cross_sections=source, rng=HostRNG())
    result = engine.run(
        _electrons(50.0), n_histories=4, n_batches=2, seed=SEED, primary_kind="electron"
    )
    _assert_widened(result.provenance, source)
    assert engine.cross_sections is source
    assert len(compiler.calls) == 1 and compiler.calls[0].e_max == 100.0
    books = result.energy_deposited + result.energy_escaped + result.energy_unscored
    assert books == pytest.approx(result.energy_emitted, rel=1e-9)
    assert result.energy_deposited > 0.0

    # The engine keeps the widened source: a second run compiles and loads nothing.
    again = engine.run(
        _electrons(80.0), n_histories=2, n_batches=2, seed=SEED, primary_kind="electron"
    )
    _assert_widened(again.provenance, source)
    assert len(compiler.calls) == 1

    # A run the table covers runs on the user's source, and records no widening.
    covered = engine.run(
        _electrons(20.0), n_histories=2, n_batches=2, seed=SEED, primary_kind="electron"
    )
    assert covered.provenance is not None
    assert covered.provenance.cross_section_extension is None


def test_reference_dij_widens_the_table(compiler: FakeCompiler) -> None:
    grid = _grid()
    source = _narrow(grid)
    engine = ReferenceEngine(grid=grid, cross_sections=source, rng=HostRNG())
    dij = engine.run_dij(_beamlets(50.0), n_histories_per_beamlet=2, n_batches=2, seed=SEED)
    _assert_widened(dij.provenance, source)
    contraction = engine.run_beamlet_contraction(
        _beamlets(50.0), np.ones(grid.shape), n_histories_per_beamlet=2, n_batches=2, seed=SEED
    )
    _assert_widened(contraction.provenance, source)
    assert len(compiler.calls) == 1


def test_reference_engine_refuses_a_table_without_a_recipe() -> None:
    grid = _grid()
    engine = ReferenceEngine(
        grid=grid, cross_sections=TabulatedCrossSections(synthetic_tables()), rng=HostRNG()
    )
    with pytest.raises(ValueError, match="energy domain") as caught:
        engine.run(_electrons(50.0), n_histories=2, n_batches=2, seed=SEED, primary_kind="electron")
    assert "--e-max 100" in str(caught.value)
    with pytest.raises(ValueError, match="energy domain"):
        engine.run_dij(_beamlets(50.0), n_histories_per_beamlet=2, n_batches=2, seed=SEED)


def test_reference_transport_below_30_mev_is_bit_identical_on_a_wider_table() -> None:
    grid = _grid()
    densities = grid.max_density_by_material()
    doses = []
    for top in (30.0, 100.0):
        xs = TabulatedCrossSections(analytic_table(top, n_points=512), geometry_densities=densities)
        result = ReferenceEngine(grid=grid, cross_sections=xs, rng=HostRNG()).run(
            _electrons(6.0), n_histories=40, n_batches=4, seed=SEED, primary_kind="electron"
        )
        doses.append((result.dose, result.dose_sigma, result.energy_escaped))
    np.testing.assert_array_equal(doses[0][0], doses[1][0])
    np.testing.assert_array_equal(doses[0][1], doses[1][1])
    assert doses[0][2] == doses[1][2]


# -- the Warp engine --------------------------------------------------------------


@pytest.fixture
def warp_engine_type() -> type:
    pytest.importorskip("warp")
    from pyradmc.backends.warp.engine import WarpEngine

    return WarpEngine


def test_warp_run_and_dij_widen_the_table(compiler: FakeCompiler, warp_engine_type: type) -> None:
    grid = _grid()
    source = _narrow(grid)
    engine = warp_engine_type(grid=grid, cross_sections=source, device="cpu")
    result = engine.run(
        _electrons(50.0), n_histories=64, n_batches=2, seed=SEED, primary_kind="electron"
    )
    _assert_widened(result.provenance, source)
    assert engine.cross_sections is source
    assert result.energy_deposited > 0.0
    books = result.energy_deposited + result.energy_escaped + result.energy_unscored
    assert books == pytest.approx(result.energy_emitted, rel=1e-4)

    dij = engine.run_dij(_beamlets(50.0), n_histories_per_beamlet=8, n_batches=2, seed=SEED)
    _assert_widened(dij.provenance, source)
    device_dij = engine.run_dij_device(
        _beamlets(50.0), n_histories_per_beamlet=8, n_batches=2, seed=SEED
    )
    _assert_widened(device_dij.provenance, source)
    for fold in ("deposit", "dense"):
        contraction = engine.run_beamlet_contraction(
            _beamlets(50.0),
            np.ones(grid.shape),
            n_histories_per_beamlet=8,
            n_batches=2,
            seed=SEED,
            fold=fold,
        )
        _assert_widened(contraction.provenance, source)
        assert contraction.provenance.fold == fold
    assert len(compiler.calls) == 1  # one table, one widened engine, every entry point

    engine.release_device_memory()  # releases the widened engine's device state too


def test_warp_engine_refuses_a_table_without_a_recipe(warp_engine_type: type) -> None:
    engine = warp_engine_type(
        grid=_grid(), cross_sections=TabulatedCrossSections(synthetic_tables()), device="cpu"
    )
    with pytest.raises(ValueError, match="energy domain") as caught:
        engine.run(_electrons(50.0), n_histories=2, n_batches=2, seed=SEED, primary_kind="electron")
    assert "--e-max 100" in str(caught.value)
    with pytest.raises(ValueError, match="energy domain"):
        engine.run_dij(_beamlets(50.0), n_histories_per_beamlet=2, n_batches=2, seed=SEED)


def test_warp_transport_below_30_mev_is_bit_identical_on_a_wider_table(
    warp_engine_type: type,
) -> None:
    grid = _grid()
    densities = grid.max_density_by_material()
    results = []
    for top in (30.0, 100.0):
        xs = TabulatedCrossSections(analytic_table(top, n_points=512), geometry_densities=densities)
        engine = warp_engine_type(grid=grid, cross_sections=xs, device="cpu")
        results.append(
            engine.run(
                _electrons(6.0), n_histories=256, n_batches=4, seed=SEED, primary_kind="electron"
            )
        )
    np.testing.assert_array_equal(results[0].dose, results[1].dose)
    np.testing.assert_array_equal(results[0].dose_sigma, results[1].dose_sigma)
    assert results[0].energy_escaped == results[1].energy_escaped
