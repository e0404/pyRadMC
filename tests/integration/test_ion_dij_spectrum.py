"""Energy spectra in a beamlet-resolved ion run."""

from __future__ import annotations

import numpy as np
import pytest
import warp as wp
from scipy import stats

import pyradmc.backends.warp.ion_engine as ion_engine
from pyradmc.backends.warp.ion_engine import IonWarpEngine
from pyradmc.data.ions import AnalyticIonData, IonTables, WedenbergModel, build_ion_tables
from pyradmc.data.ions.lineal import LinealEnergyTable
from pyradmc.data.materials import CORTICAL_BONE, WATER
from pyradmc.geometry.grid import VoxelGrid
from pyradmc.geometry.ion_spot import IonSpotBeamletSource
from pyradmc.scoring.ion_spectrum import EnergySpectrum
from pyradmc.scoring.ions import LETd, LETt, LinealEnergySpectrum, LinearQuadratic, TabulatedScorer
from tests.conftest import SEED

pytestmark = pytest.mark.skipif(not wp.is_cuda_available(), reason="needs a CUDA device")

SHAPE, N = (15, 15, 60), 20_000
SPOTS = IonSpotBeamletSource(
    [90.0, 100.0, 110.0, 95.0, 105.0],
    [[-0.4, 0, -2], [0, 0, -2], [0.6, 0.2, -2], [0.2, -0.6, -2], [1.0, 1.0, -2]], 0.3, 0.3,
    divergence_u=0.003, divergence_v=0.003, energy_spread=0.8,
)  # fmt: skip
MODELS = LinearQuadratic((WedenbergModel(0.1, 0.05), WedenbergModel(0.3, 0.02)))
SCORERS = (LETd(), LETt("all"), MODELS)
WEIGHTS = np.array([1.0, 0.0, 2.5, 0.3, 1.7])


@pytest.fixture(scope="module")
def tables() -> IonTables:
    return build_ion_tables(AnalyticIonData(), 160.0, materials=[WATER, CORTICAL_BONE])


@pytest.fixture(scope="module")
def setup(tables: IonTables) -> dict:
    density, material = np.ones(SHAPE), np.full(SHAPE, WATER, dtype=np.int32)
    density[:, :, 10:18], material[:, :, 10:18] = 1.85, CORTICAL_BONE
    grid = VoxelGrid(SHAPE, (0.4, 0.4, 0.2), density, material, (-3.0, -3.0, 0.0))
    tissue = np.zeros(SHAPE, dtype=np.int32)
    tissue[7:] = 1
    return {"grid": grid, "tables": tables, "tissue": tissue, "scorers": SCORERS}


def compute(setup: dict, **run):
    engine = IonWarpEngine(**setup, spectrum=EnergySpectrum())
    return engine.run_dij(SPOTS, N, 10, SEED, **run)


@pytest.fixture(scope="module")
def dij(setup: dict):
    return compute(setup)


def same(a, b) -> None:
    np.testing.assert_array_equal(a.dose.indices, b.dose.indices)
    np.testing.assert_array_equal(a.dose.dose, b.dose.dose)
    for name in ("start", "column", "energy"):
        np.testing.assert_array_equal(getattr(a.spectrum, name), getattr(b.spectrum, name))


def test_a_spectrum_changes_nothing_else(setup: dict, dij) -> None:
    plain = IonWarpEngine(**setup).run_dij(SPOTS, N, 10, SEED)
    np.testing.assert_array_equal(dij.dose.indptr, plain.dose.indptr)
    np.testing.assert_array_equal(dij.dose.indices, plain.dose.indices)
    np.testing.assert_array_equal(dij.dose.dose, plain.dose.dose)
    np.testing.assert_array_equal(dij.dose.sigma, plain.dose.sigma)
    for name, values in plain.sums.items():
        np.testing.assert_array_equal(dij.sums[name], values)
    assert dij.dose.energy_deposited == plain.dose.energy_deposited
    assert dij.energy_neutral == plain.energy_neutral
    with pytest.raises(ValueError, match="without a spectrum"):
        plain.apply(LETd())
    with pytest.raises(ValueError, match="without a spectrum"):
        plain.plan_spectrum(WEIGHTS)


@pytest.mark.parametrize("run", [{}, {"truncation": 1e-2, "truncation_mode": "stochastic"}])
def test_each_entry_has_the_spectrum_of_its_dose(setup: dict, run: dict) -> None:
    """Also under the roulette, whose survivors carry their dose at the threshold."""
    got = compute(setup, **run)
    spectrum = got.spectrum
    assert spectrum.start.size == got.dose.indices.size + 1
    each = np.add.reduceat(spectrum.energy.astype(np.float64), spectrum.start[:-1])
    np.testing.assert_allclose(each, got.dose.dose, rtol=1e-6)
    assert spectrum.energy.min() > 0.0
    within = np.ones(spectrum.column.size, dtype=bool)
    within[spectrum.start[1:-1]] = False
    assert np.all(np.diff(spectrum.column.astype(int))[within[1:]] > 0)  # sorted, no repeats
    assert spectrum.column.size < 0.1 * got.dose.indices.size * EnergySpectrum().columns(
        setup["tables"]
    )


def test_scorers_applied_to_the_matrix_agree_with_the_scored_sums(dij) -> None:
    """Entry by entry: same histories, so the difference is the nodes' alone."""
    applied = dij.apply(*SCORERS)
    assert list(applied.sums) == list(dij.sums)
    assert applied.quantities == dij.quantities
    assert applied.dose is dij.dose
    hot = dij.dose.dose > 0.01 * dij.dose.dose.max()
    for name, want in dij.sums.items():
        off = applied.sums[name][hot] / want[hot] - 1.0
        assert abs(off.mean()) < 1e-3, name
        assert abs(off).max() < 2e-2, name
    # What goes into an optimization: the matrices, and the plan's maps.
    a, b = applied.plan(WEIGHTS), dij.plan(WEIGHTS)
    hot = b["dose"] > 0.01 * b["dose"].max()
    for name in b:
        np.testing.assert_allclose(a[name][hot], b[name][hot], rtol=1e-2)
    assert applied.provenance.scorer_digest == dij.provenance.scorer_digest
    other = dij.apply(LinearQuadratic(WedenbergModel(0.2, 0.05)))
    assert other.provenance.scorer_digest != dij.provenance.scorer_digest
    assert "0.2" in other.provenance.scorers[0]


def test_the_spectrum_of_a_plan(dij) -> None:
    """Applying and weighting commute, and the entries sum to the plan's dose."""
    spectrum = dij.plan_spectrum(WEIGHTS)
    plan = dij.plan(WEIGHTS)
    np.testing.assert_allclose(spectrum.matrix.sum(axis=1), plan["dose"].ravel(), rtol=1e-6)
    maps, want = spectrum.apply(*SCORERS), dij.apply(*SCORERS).plan(WEIGHTS)
    hot = want["dose"] > 0.0
    for name, values in maps.items():
        np.testing.assert_allclose(values[hot], want[name][hot], rtol=1e-5)
    with pytest.raises(ValueError, match="weights"):
        dij.plan_spectrum(np.ones(3))


def test_a_plans_spectrum_is_that_of_the_forward_run(setup: dict) -> None:
    """Energy by particle, state and energy range, over independent replicates (Welch).

    Not history by history: a field draws its spot with a random number that a beamlet does
    not use, so the two kinds of run never share a history.
    """
    one = IonSpotBeamletSource(100.0, [[0.0, 0.0, -2.0]], 0.3, 0.3)
    engine = IonWarpEngine(**setup, spectrum=EnergySpectrum(16))

    def parts(spectrum) -> np.ndarray:
        mean = spectrum.mean(np.ones(SHAPE, dtype=bool))
        protons = mean[0, 0].reshape(4, 4).sum(axis=1)[2:]
        return np.array([*protons, mean[0, 1].sum(), mean[1:-1].sum(), mean[-1].sum()])

    a, b = [], []
    for k in range(10):
        a.append(parts(engine.run(one.field(), 2 * N, 2, SEED + k).spectrum))
        column = engine.run_dij(one, 2 * N, 2, SEED + 100 + k, truncation=0.0)
        b.append(parts(column.plan_spectrum(np.ones(1))))
    p = stats.ttest_ind(np.array(a), np.array(b), axis=0, equal_var=False).pvalue
    assert p.min() > 0.01 / p.size


def test_grouping_and_memory_do_not_change_the_matrix(setup: dict, dij, monkeypatch) -> None:
    """Groups that do not fit are run again in halves, and nothing is counted twice."""
    same(compute(setup, beamlet_group_size=2), dij)
    budgets = []

    def budget(_device: str) -> int:
        budgets.append(1)
        return 9000

    monkeypatch.setattr(ion_engine, "_page_budget", budget)
    launched = []
    shoot = IonWarpEngine._shoot

    def counted(self, source, n, first, members, *rest):
        launched.append(len(members))
        return shoot(self, source, n, first, members, *rest)

    monkeypatch.setattr(IonWarpEngine, "_shoot", counted)
    small = compute(setup)
    assert launched[0] == 5
    assert min(launched) < 5
    same(small, dij)
    assert small.dose.energy_emitted == dij.dose.energy_emitted
    assert small.dose.energy_deposited == dij.dose.energy_deposited
    monkeypatch.setattr(ion_engine, "_page_budget", lambda _: 100)
    with pytest.raises(MemoryError, match="spectrum"):
        compute(setup)


def test_a_lineal_energy_model_in_a_matrix(dij) -> None:
    """A model given d(y) per ion: from each entry's own d(y), or averaged per ion before."""
    edges, energies = np.geomspace(1e-3, 1e4, 41), np.geomspace(0.01, 200.0, 40)
    y = np.geomspace(1e-3, 1e4, 2000)
    rows = {
        z: (energies, [(y, np.exp(-2.0 * np.log(y * e**0.7 / (z * z * 15.0)) ** 2) / y)
                       for e in energies])
        for z in (1, 2)
    }  # fmt: skip
    table = LinealEnergyTable.from_densities(edges, rows)

    def saturated(y: np.ndarray) -> np.ndarray:
        return (1.0 - np.exp(-((y / 100.0) ** 2))) * 100.0**2 / y

    bins = LinealEnergySpectrum(table)
    spectra = dij.apply(bins)
    local = sum(f * spectra.sums[c.name] for f, c in
                zip(saturated(table.y), bins.channels(), strict=True))  # fmt: skip
    direct = dij.apply(TabulatedScorer("star", table.mean(saturated))).sums["star_sum"]
    np.testing.assert_allclose(local, direct, rtol=1e-9)
    total = sum(spectra.sums[c.name] for c in bins.channels())
    np.testing.assert_allclose(total, dij.dose.dose, rtol=1e-6)
