"""Relabelling materials must not move a dose.

The table decides which medium an index names, nothing else. The same phantom with its
materials in another order is therefore the same transport, bit for bit, on either
backend: an index read through the wrong table anywhere on the path shows up here.
"""

from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np
import pytest

from pyradmc.backends.ref.engine import ReferenceEngine
from pyradmc.data.analytic import AnalyticCrossSections
from pyradmc.data.berger_seltzer import restricted_collision_stopping
from pyradmc.data.derive import shifted_density_effect
from pyradmc.data.material_table import DEFAULT_MATERIAL_TABLE, MaterialTable
from pyradmc.data.materials import LUNG, MATERIALS
from pyradmc.geometry.air_gap import AirGap
from pyradmc.geometry.grid import VoxelGrid
from pyradmc.geometry.source import PencilBeamSource
from pyradmc.rng.host import HostRNG

SHUFFLED = MaterialTable.from_names(["cortical_bone", "air", "adipose", "lung", "water"])
LAYERS = ("water", "cortical_bone", "lung", "water")
DENSITY = {"water": 1.0, "cortical_bone": 1.85, "lung": 0.26}


def _dose(backend: str, table: MaterialTable, **options: Any) -> np.ndarray:
    shape = (8, 8, 8)
    density, material = np.empty(shape), np.empty(shape, dtype=np.int32)
    for layer, name in enumerate(LAYERS):
        density[:, :, 2 * layer : 2 * layer + 2] = DENSITY[name]
        material[:, :, 2 * layer : 2 * layer + 2] = table.index(name)
    grid = VoxelGrid(shape, (1.0, 1.0, 1.0), density, material, (-4.0, -4.0, 0.0), table)
    air = table.index("air")
    source = AnalyticCrossSections(
        (*grid.max_density_by_material(), (air, 0.0013)), material_table=table
    )
    gap = AirGap((-9.0, -9.0, -9.0), (9.0, 9.0, 9.0), material=air, material_table=table)
    beam = PencilBeamSource(energy=6.0, position=(0.0, 0.0, -5.0), direction=(0.0, 0.0, 1.0))
    if backend == "ref":
        engine: Any = ReferenceEngine(grid, source, HostRNG(), air_gap=gap)
        histories = 40
    else:
        warp = pytest.importorskip("pyradmc.backends.warp.engine")
        engine = warp.WarpEngine(grid, source, device="cpu", air_gap=gap)
        histories = 2000
    result = engine.run(beam, n_histories=histories, n_batches=4, seed=11, **options)
    assert result.provenance.material_table == table
    dose: np.ndarray = result.dose
    return dose


@pytest.mark.parametrize("backend", ["ref", "warp"])
@pytest.mark.parametrize("mode", ["dose_to_medium", "dose_to_water"])
def test_material_order_does_not_move_dose(backend: str, mode: str) -> None:
    """Medium and water dose are bit-identical, water's own row included."""
    default = _dose(backend, DEFAULT_MATERIAL_TABLE, scoring_mode=mode)
    shuffled = _dose(backend, SHUFFLED, scoring_mode=mode)
    assert default.sum() > 0.0
    np.testing.assert_array_equal(shuffled, default)


@pytest.mark.parametrize("backend", ["ref", "warp"])
def test_mismatched_tables_are_refused(backend: str) -> None:
    """An engine whose grid and source index different tables is never built."""
    shape = (2, 2, 2)
    grid = VoxelGrid(
        shape, (1.0,) * 3, np.ones(shape), np.zeros(shape, dtype=np.int32), material_table=SHUFFLED
    )
    with pytest.raises(ValueError, match="row 0"):
        if backend == "ref":
            ReferenceEngine(grid, AnalyticCrossSections(), HostRNG())
        else:
            warp = pytest.importorskip("pyradmc.backends.warp.engine")
            warp.WarpEngine(grid, AnalyticCrossSections())


@pytest.mark.parametrize("backend", ["ref", "warp"])
def test_dose_to_water_needs_a_water_row(backend: str) -> None:
    """Without water in the table there is no stopping power to convert to."""
    table = MaterialTable((MATERIALS[2], MATERIALS[1]))
    shape = (2, 2, 2)
    grid = VoxelGrid(
        shape, (1.0,) * 3, np.ones(shape), np.zeros(shape, dtype=np.int32), material_table=table
    )
    source = AnalyticCrossSections(((0, 1.0),), material_table=table)
    beam = PencilBeamSource(energy=6.0, position=(1.0, 1.0, -1.0), direction=(0.0, 0.0, 1.0))
    if backend == "ref":
        engine: Any = ReferenceEngine(grid, source, HostRNG())
    else:
        warp = pytest.importorskip("pyradmc.backends.warp.engine")
        engine = warp.WarpEngine(grid, source)
    with pytest.raises(ValueError, match="'water'"):
        engine.run(beam, n_histories=4, n_batches=2, seed=1, scoring_mode="dose_to_water")


def _paired_ratio(doses: np.ndarray) -> tuple[float, float]:
    """Return the ratio of the column sums of ``(runs, 2)`` paired doses, and its sigma.

    The sigma is the ratio estimator's, from the scatter of ``b - R a`` over the runs. It
    keeps the covariance of the two columns, which share their random numbers.
    """
    first, second = doses.sum(axis=0)
    ratio = second / first
    residual = doses[:, 1] - ratio * doses[:, 0]
    return float(ratio), float(residual.std(ddof=1) * np.sqrt(len(doses)) / first)


def test_a_changed_density_effect_reaches_the_dose() -> None:
    """Lung with the density effect of its bulk density deposits what its stopping gains.

    The voxels are the same 0.26 g/cm^3 in both runs of a pair; only the density the
    collision stopping power is evaluated at differs. Few 10 MeV electrons stop or scatter
    out within 4 cm. The density effect changes the restricted loss and not the sampled
    secondary electrons, so the dose ratio lies between two stopping-power ratios: the
    restricted one if every secondary leaves the slab, the unrestricted one if all are
    absorbed in it. Taken at 9.5 MeV, the middle of the slab; 0.5 MeV either way moves them
    by 5e-4.

    Ten independent pairs of runs per backend give the ratio's sigma. Both backends must lie
    in the bracket and agree with each other, each within 4 sigma. The effect must be over 10
    sigma, so that the runs can tell a backend that ignores the change. In 41 seed sets these
    checks never failed; the effect was 14 sigma or more, and 58 at the seeds used here.
    """
    warp = pytest.importorskip("pyradmc.backends.warp.engine")
    lung = MATERIALS[LUNG]
    bulk = dataclasses.replace(
        lung,
        density=0.26,
        sternheimer=shifted_density_effect(lung.sternheimer, 0.26 / lung.density, 1.0),
    )
    energy, cut, shape = 9.5, 0.2, (1, 1, 4)
    beam = PencilBeamSource(10.0, (0.0, 0.0, -1.0), (0.0, 0.0, 1.0))
    histories = {"ref": 100, "warp": 5000}
    doses = {backend: np.empty((10, 2)) for backend in histories}
    for column, material in enumerate((lung, bulk)):
        table = MaterialTable((material,))
        grid = VoxelGrid(
            shape,
            (60.0, 60.0, 1.0),
            np.full(shape, 0.26),
            np.zeros(shape, dtype=np.int32),
            (-30.0, -30.0, 0.0),
            table,
        )
        source = AnalyticCrossSections(((0, 0.26),), material_table=table)
        engines: dict[str, Any] = {
            "ref": ReferenceEngine(grid, source, HostRNG()),
            "warp": warp.WarpEngine(grid, source, device="cpu"),
        }
        for backend, engine in engines.items():
            for run in range(10):
                result = engine.run(
                    beam,
                    n_histories=histories[backend],
                    n_batches=2,
                    seed=500 + run,
                    ecut=cut,
                    primary_kind="electron",
                )
                doses[backend][run, column] = result.dose.sum()

    def stopping_ratio(delta_cut: float) -> float:
        new, old = (restricted_collision_stopping(energy, m, delta_cut) for m in (bulk, lung))
        return new / old

    low, high = stopping_ratio(energy / 2.0), stopping_ratio(cut)
    assert 1.04 < low < high
    ratios = {backend: _paired_ratio(pairs) for backend, pairs in doses.items()}
    for backend, (ratio, sigma) in ratios.items():
        assert ratio - 1.0 > 10.0 * sigma, backend
        assert low - 4.0 * sigma <= ratio <= high + 4.0 * sigma, backend
    (ref, ref_sigma), (fast, fast_sigma) = ratios["ref"], ratios["warp"]
    assert abs(ref - fast) <= 4.0 * np.hypot(ref_sigma, fast_sigma)
