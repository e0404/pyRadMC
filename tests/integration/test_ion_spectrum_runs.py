"""Ion energy spectra in forward runs, on both backends."""

from __future__ import annotations

import numpy as np
import pytest
import warp as wp
from scipy import stats

import pyradmc.backends.warp.ion_engine as ion_engine
from pyradmc.backends.ref.ion_engine import IonReferenceEngine
from pyradmc.backends.warp.ion_engine import IonWarpEngine
from pyradmc.backends.warp.ion_scoring import PAGE_NODES, PAGE_VOXELS
from pyradmc.data.ions import (
    CARBON12,
    PROTON,
    AnalyticIonData,
    IonTables,
    WedenbergModel,
    build_ion_tables,
)
from pyradmc.data.materials import CORTICAL_BONE, WATER
from pyradmc.geometry.grid import VoxelGrid
from pyradmc.geometry.ion_spot import IonSpotBeamletSource
from pyradmc.scoring.grid import ScoringGrid
from pyradmc.scoring.ion_spectrum import EnergySpectrum
from pyradmc.scoring.ions import LETd, LETt, LinearQuadratic
from tests.conftest import SEED

pytestmark = pytest.mark.skipif(not wp.is_cuda_available(), reason="needs a CUDA device")

SHAPE = (15, 15, 60)
SPOTS = IonSpotBeamletSource(
    [90.0, 100.0, 110.0], [[-0.4, 0, -2], [0, 0, -2], [0.6, 0.2, -2]], 0.3, 0.3,
    divergence_u=0.003, divergence_v=0.003, energy_spread=0.8,
)  # fmt: skip
MODELS = LinearQuadratic((WedenbergModel(0.1, 0.05), WedenbergModel(0.3, 0.02)))
SCORERS = (LETd(), LETt("all"), MODELS)


@pytest.fixture(scope="module")
def tables() -> IonTables:
    return build_ion_tables(AnalyticIonData(), 160.0, materials=[WATER, CORTICAL_BONE])


@pytest.fixture(scope="module")
def grid() -> VoxelGrid:
    density, material = np.ones(SHAPE), np.full(SHAPE, WATER, dtype=np.int32)
    density[:, :, 10:18], material[:, :, 10:18] = 1.85, CORTICAL_BONE
    return VoxelGrid(SHAPE, (0.4, 0.4, 0.2), density, material, (-3.0, -3.0, 0.0))


@pytest.fixture(scope="module")
def tissue() -> np.ndarray:
    halves = np.zeros(SHAPE, dtype=np.int32)
    halves[7:] = 1
    return halves


@pytest.fixture(scope="module")
def runs(tables: IonTables, grid: VoxelGrid, tissue: np.ndarray) -> tuple:
    """The same run without and with a spectrum."""
    options = {"scorers": SCORERS, "tissue": tissue}
    plain = IonWarpEngine(grid, tables, **options)
    spectral = IonWarpEngine(grid, tables, spectrum=EnergySpectrum(), **options)
    return tuple(e.run(SPOTS.field(), 200_000, 10, SEED) for e in (plain, spectral))


def same(a, b) -> None:
    for name in ("indptr", "indices", "data"):
        np.testing.assert_array_equal(getattr(a.matrix, name), getattr(b.matrix, name))


def pages_in(spectrum) -> int:
    """Pages a spectrum takes on the device."""
    entries = spectrum.matrix.tocoo()
    row, node = np.divmod(entries.coords[1], spectrum.axis.nodes)
    numbers = (entries.coords[0] // PAGE_VOXELS, row, node // PAGE_NODES)
    return np.unique(np.stack(numbers), axis=1).shape[1]


def test_a_spectrum_changes_nothing_else(runs: tuple) -> None:
    plain, spectral = runs
    np.testing.assert_array_equal(spectral.dose, plain.dose)
    np.testing.assert_array_equal(spectral.dose_sigma, plain.dose_sigma)
    for name in plain.maps:
        np.testing.assert_array_equal(spectral.maps[name], plain.maps[name])
    assert plain.spectrum is None
    assert plain.provenance.spectrum == ""
    assert "EnergySpectrum" in spectral.provenance.spectrum
    with pytest.raises(ValueError, match="without a spectrum"):
        plain.apply(LETd())


def test_every_deposit_is_in_the_spectrum(runs: tuple) -> None:
    """A deposit is split in whole quanta, so the nodes of a voxel sum to its dose."""
    spectrum, dose = runs[1].spectrum, runs[1].dose
    np.testing.assert_allclose(spectrum.matrix.sum(axis=1), dose.ravel(), rtol=1e-11)
    own = spectrum.mean(np.ones(SHAPE, dtype=bool))
    assert own[0].sum() > 0.9 * own.sum()
    assert spectrum.particles[0] == "proton"
    # Entries are few: this is what makes the spectrum fit in memory.
    assert spectrum.matrix.nnz < 0.1 * np.count_nonzero(dose) * spectrum.matrix.shape[1]


def test_scorers_applied_after_the_run_agree_with_the_scored_maps(runs: tuple) -> None:
    """Same histories, so the difference is the nodes' alone. Both materials and tissues."""
    _, r = runs
    got = r.apply(*SCORERS)
    assert list(got) == list(r.maps)
    hot = r.dose > 0.01 * r.dose.max()
    for name, want in r.maps.items():
        off = got[name][hot] / want[hot] - 1.0
        assert abs(off.mean()) < 1e-3, name
        assert abs(off).max() < 1e-2, name


def test_more_nodes_come_closer(tables: IonTables, grid: VoxelGrid) -> None:
    worst = []
    for nodes in (12, 48):
        engine = IonWarpEngine(grid, tables, spectrum=EnergySpectrum(nodes))
        r = engine.run(SPOTS.field(), 50_000, 10, SEED)
        hot = r.dose > 0.01 * r.dose.max()
        worst.append(abs(r.apply(LETd())["let_d"][hot] / r.maps["let_d"][hot] - 1.0).max())
    assert worst[1] < 0.2 * worst[0]


def test_warp_matches_the_reference(tables: IonTables, grid: VoxelGrid) -> None:
    """Energy by particle, state and energy range, over independent replicates (Welch)."""
    options = {"scorers": (), "spectrum": EnergySpectrum(16)}

    def parts(engine, n: int, seed: int) -> np.ndarray:
        r = engine.run(SPOTS.field(), n, 2, seed)
        mean = r.spectrum.mean(np.ones(SHAPE, dtype=bool))
        protons = mean[0, 0].reshape(4, 4).sum(axis=1)[2:]
        return np.array([*protons, mean[0, 1].sum(), mean[1:-1].sum(), mean[-1].sum()])

    ref, dev = IonReferenceEngine(grid, tables, **options), IonWarpEngine(grid, tables, **options)
    a = [parts(ref, 300, SEED + k) for k in range(10)]
    b = [parts(dev, 40_000, SEED + 100 + k) for k in range(10)]
    p = stats.ttest_ind(np.array(a), np.array(b), axis=0, equal_var=False).pvalue
    assert p.min() > 0.01 / p.size


def test_the_reference_spectrum_holds_its_dose_and_scores(tables: IonTables, grid) -> None:
    r = IonReferenceEngine(grid, tables, spectrum=EnergySpectrum()).run(SPOTS.field(), 200, 2, SEED)
    np.testing.assert_allclose(r.spectrum.matrix.sum(axis=1), r.dose.ravel(), rtol=1e-11)
    hot = r.dose > 0.2 * r.dose.max()
    off = r.apply(LETd())["let_d"][hot] / r.maps["let_d"][hot] - 1.0
    assert abs(off).max() < 0.02


def test_memory_and_scheduling_do_not_change_the_spectrum(
    runs: tuple, tables: IonTables, grid: VoxelGrid, tissue: np.ndarray, monkeypatch
) -> None:
    """Crowded pages, other chunks, and sums brought home early give the same entries."""
    want = runs[1].spectrum
    options = {"scorers": SCORERS, "tissue": tissue, "spectrum": EnergySpectrum()}

    def spectrum(**more):
        engine = IonWarpEngine(grid, tables, **options, **more)
        return engine.run(SPOTS.field(), 200_000, 10, SEED).spectrum

    same(spectrum(chunk_size=7_000), want)
    used = pages_in(want)
    monkeypatch.setattr(ion_engine, "_page_budget", lambda _: int(1.2 * used))
    same(spectrum(), want)
    monkeypatch.setattr(ion_engine, "_page_budget", lambda _: used // 2)
    with pytest.raises(MemoryError, match="spectrum"):
        spectrum()
    monkeypatch.undo()
    monkeypatch.setattr(ion_engine, "_MAX_HELD_ENERGY_MEV", 7.0e6)
    early = spectrum().matrix
    np.testing.assert_array_equal(early.indices, want.matrix.indices)
    np.testing.assert_allclose(early.data, want.matrix.data, rtol=1e-12)


def test_a_run_leaves_the_next_one_as_much_memory() -> None:
    """Warp's pool keeps freed memory until a synchronization; a budget read before it shrank."""
    before = ion_engine._page_budget("cuda:0")
    held = wp.zeros(1 << 30, dtype=wp.uint8, device="cuda:0")
    del held
    assert ion_engine._page_budget("cuda:0") > 0.95 * before


def test_a_dose_grid_of_its_own(tables: IonTables, grid: VoxelGrid, tissue: np.ndarray) -> None:
    coarse = ScoringGrid.rebin(grid, (5, 5, 15), (1.2, 1.2, 0.8), (-3.0, -3.0, 0.0))
    engine = IonWarpEngine(grid, tables, coarse, tissue=tissue, spectrum=EnergySpectrum())
    r = engine.run(SPOTS.field(), 50_000, 10, SEED)
    np.testing.assert_allclose(r.spectrum.matrix.sum(axis=1), r.dose.ravel(), rtol=1e-11)
    with pytest.raises(ValueError, match="tissue"):
        r.apply(LETd())
    none = np.zeros(coarse.shape, dtype=int)
    hot = r.dose > 0.01 * r.dose.max()
    got = r.apply(LETd(), tissue=none)["let_d"][hot]
    np.testing.assert_allclose(got, r.maps["let_d"][hot], rtol=1e-2)
    with pytest.raises(ValueError, match="material"):
        r.apply(LETt(), tissue=none)


def test_carbon_ions() -> None:
    """A heavier source, with its own range of LET."""
    water = VoxelGrid.uniform_water(SHAPE, (0.4, 0.4, 0.2), (-3.0, -3.0, 0.0))
    tab = build_ion_tables(AnalyticIonData(nuclear_interactions=False), 200.0,
                           species=(CARBON12, PROTON), materials=[WATER])  # fmt: skip
    source = IonSpotBeamletSource(12 * 180.0, [[0.0, 0.0, -1.0]], 0.3, 0.3, species=CARBON12)
    engine = IonWarpEngine(water, tab, spectrum=EnergySpectrum())
    r = engine.run(source.field(), 50_000, 10, SEED)
    hot = r.dose > 0.01 * r.dose.max()
    np.testing.assert_allclose(r.apply(LETd())["let_d"][hot], r.maps["let_d"][hot], rtol=1e-2)


def test_a_matrix_refuses_a_spectrum(tables: IonTables, grid: VoxelGrid) -> None:
    engine = IonWarpEngine(grid, tables, spectrum=EnergySpectrum())
    with pytest.raises(ValueError, match="forward"):
        engine.run_dij(SPOTS, 1000, 10, SEED)
