"""Ion transport: the step loop, its Warp mirror, and the beamlet-resolved run."""

from __future__ import annotations

import numpy as np
import pytest
import warp as wp
from scipy import stats

from pyradmc.backends.ion_results import IonResult, rbe_weighted_dose
from pyradmc.backends.ref.ion_engine import IonReferenceEngine
from pyradmc.backends.warp.ion_engine import IonWarpEngine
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
from pyradmc.geometry.source import Primary, Source
from tests.conftest import SEED, assert_chi2_consistent_batched

pytestmark = pytest.mark.skipif(not wp.is_cuda_available(), reason="needs a CUDA device")

GRID = VoxelGrid.uniform_water((15, 15, 60), (0.4, 0.4, 0.2), (-3.0, -3.0, 0.0))
SPOTS = IonSpotBeamletSource(
    [90.0, 100.0, 110.0], [[-0.4, 0, -2], [0, 0, -2], [0.6, 0.2, -2]], 0.3, 0.3,
    divergence_u=0.003, divergence_v=0.003, energy_spread=0.8,
)  # fmt: skip


@pytest.fixture(scope="module")
def tables() -> IonTables:
    return build_ion_tables(
        AnalyticIonData(),
        160.0,
        materials=[WATER, CORTICAL_BONE],
        biology=WedenbergModel(0.1, 0.05),
    )


def single(energy: float, **kwargs) -> Source:
    return IonSpotBeamletSource(energy, [[0.0, 0.0, -1.0]], 0.2, 0.2, **kwargs).field()


def r80(result: IonResult, dz: float) -> float:
    depth = result.dose.sum(axis=(0, 1))
    k = int(depth.argmax())
    j = k + int(np.argmax(depth[k:] < 0.8 * depth[k]))
    return dz * (j - 0.5 + (depth[j - 1] - 0.8 * depth[k]) / (depth[j - 1] - depth[j]))


def books_close(r: IonResult) -> None:
    out = r.energy_deposited + r.energy_unscored + r.energy_escaped + r.energy_neutral
    assert out == pytest.approx(r.energy_emitted, rel=1e-5)


@pytest.mark.parametrize("ion,energy", [(PROTON, 150.0), (CARBON12, 12 * 120.0)])
def test_range_is_the_csda_range(ion, energy: float) -> None:
    """Electromagnetic transport alone: R80 is the mean range, for every species."""
    data = AnalyticIonData(nuclear_interactions=False)
    tab = build_ion_tables(data, 160.0, species=(ion,), materials=[WATER])
    grid = VoxelGrid.uniform_water((9, 9, 400), (1.0, 1.0, 0.05), (-4.5, -4.5, 0.0))
    result = IonWarpEngine(grid, tab).run(single(energy, species=ion), 100_000, SEED)
    # Lateral bends shorten the projected range by about 0.1 % for protons.
    expected = tab.column(ion, WATER, energy / ion.mass_ratio, "range")
    assert r80(result, 0.05) == pytest.approx(expected, rel=0.003)
    assert result.energy_neutral == 0.0
    books_close(result)


def test_energy_books_close_and_dose_matches_them(tables: IonTables) -> None:
    result = IonWarpEngine(GRID, tables).run(SPOTS.field(), 100_000, SEED)
    books_close(result)
    mass = GRID.density * GRID.voxel_volume
    assert (result.dose * mass).sum() * 100_000 == pytest.approx(result.energy_deposited, rel=1e-6)
    assert result.energy_neutral > 0.0


def test_step_size_does_not_move_the_result(tables: IonTables) -> None:
    runs = [
        IonWarpEngine(GRID, tables, step_fraction=f).run(single(100.0), 400_000, SEED + k)
        for k, f in enumerate((0.02, 0.1))
    ]
    assert r80(runs[0], 0.2) == pytest.approx(r80(runs[1], 0.2), abs=0.005)
    a, b = (r.dose.sum(axis=(0, 1)) for r in runs)
    np.testing.assert_allclose(a[:38], b[:38], rtol=0.01)


def test_warp_matches_the_reference(tables: IonTables) -> None:
    """Depth dose and LETd of the two backends, through a bone slab, by chi-squared."""
    density, material = np.ones(GRID.shape), np.full(GRID.shape, WATER, dtype=np.int32)
    density[:, :, 10:18], material[:, :, 10:18] = 1.85, CORTICAL_BONE
    grid = VoxelGrid((15, 15, 60), (0.4, 0.4, 0.2), density, material, (-3.0, -3.0, 0.0))
    field, coarse = SPOTS.field(), {"n_batches": 20}
    ref = IonReferenceEngine(grid, tables).run(field, 3000, SEED, **coarse)
    dev = IonWarpEngine(grid, tables).run(field, 400_000, SEED + 1, **coarse)
    books_close(ref)
    # The region is fixed by the high-statistics side: where 3000 histories have a signal.
    hot = dev.dose > 0.2 * dev.dose.max()
    assert_chi2_consistent_batched(
        ref.dose, ref.dose_sigma, 20, dev.dose, dev.dose_sigma, 20, mask=hot
    )
    e, d = (r.energy_neutral / r.energy_emitted for r in (ref, dev))
    assert e == pytest.approx(d, rel=0.2)


def test_warp_matches_the_reference_in_let_and_alpha(tables: IonTables) -> None:
    """Region sums over independent replicates, by Welch's test.

    Not voxel by voxel: rare secondaries of high LET give a few thousand histories a
    standard error that is far too small wherever none of them happened to stop.
    """
    regions = (slice(0, 10), slice(10, 24), slice(24, 29))

    def sums(engine, n: int, seed: int) -> list[float]:
        r = engine.run(SPOTS.field(), n, seed, n_batches=2)
        return [float((r.dose * q)[:, :, z].sum()) for q in (r.let_d, r.alpha) for z in regions]

    ref = [sums(IonReferenceEngine(GRID, tables), 300, SEED + k) for k in range(10)]
    dev = [sums(IonWarpEngine(GRID, tables), 40_000, SEED + 100 + k) for k in range(10)]
    p = stats.ttest_ind(np.array(ref), np.array(dev), axis=0, equal_var=False).pvalue
    assert p.min() > 0.01 / p.size


def test_runs_are_bit_reproducible_and_do_not_depend_on_chunks(tables: IonTables) -> None:
    a = IonWarpEngine(GRID, tables).run(SPOTS.field(), 50_000, SEED)
    b = IonWarpEngine(GRID, tables, chunk_size=1777).run(SPOTS.field(), 50_000, SEED)
    for name in ("dose", "let_d", "alpha", "sqrt_beta"):
        np.testing.assert_array_equal(getattr(a, name), getattr(b, name))
    assert a.energy_neutral == b.energy_neutral


def test_dij_columns_are_the_forward_doses(tables: IonTables) -> None:
    """Independent streams: each column against a forward run, and the plan sum."""
    engine = IonWarpEngine(GRID, tables)
    n = 100_000
    dij = engine.run_dij(SPOTS, n, SEED, truncation=0.0, correlated=False, beamlet_group_size=2)
    weights = np.array([1.0, 2.0, 0.5])
    plan = dij.plan(weights)
    forward = engine.run(SPOTS.field(weights), 400_000, SEED + 5)
    d = plan["dose"] / weights.sum()
    hot = forward.dose > 0.1 * forward.dose.max()
    np.testing.assert_allclose(d[hot], forward.dose[hot], rtol=0.06)
    assert d.sum() == pytest.approx(forward.dose.sum(), rel=2e-3)
    for name in ("let_d", "alpha", "sqrt_beta"):
        a, b = plan[name][hot], getattr(forward, name)[hot]
        assert np.mean(a / b) == pytest.approx(1.0, abs=5e-3)
    total = dij.dose.energy_deposited + dij.dose.energy_escaped + dij.energy_neutral
    assert total + dij.dose.energy_unscored == pytest.approx(dij.dose.energy_emitted, rel=1e-5)


def test_dij_does_not_depend_on_grouping_and_truncates_every_quantity(tables: IonTables) -> None:
    engine = IonWarpEngine(GRID, tables)
    a = engine.run_dij(SPOTS, 20_000, SEED, beamlet_group_size=1)
    b = engine.run_dij(SPOTS, 20_000, SEED, beamlet_group_size=3)
    full = engine.run_dij(SPOTS, 20_000, SEED, truncation=0.0)
    assert a.dose.truncation == 1e-4
    assert a.dose.indices.size < full.dose.indices.size
    for name in ("dose", "let_dose", "let_norm", "alpha_dose", "sqrt_beta_dose"):
        np.testing.assert_array_equal(a.matrix(name).toarray(), b.matrix(name).toarray())
        kept = a.matrix("dose").toarray() > 0.0
        np.testing.assert_array_equal(
            a.matrix(name).toarray()[kept], full.matrix(name).toarray()[kept]
        )


def test_a_user_source_runs_through_its_emit(tables: IonTables) -> None:
    class Disc(Source):
        max_energy = 100.0
        particle_kinds = frozenset({"proton"})

        def emit(self, rng_state) -> Primary:
            r, a = 0.5 * np.sqrt(rng_state.random()), 2.0 * np.pi * rng_state.random()
            return Primary(100.0, r * np.cos(a), r * np.sin(a), -1.0, 0.0, 0.0, 1.0, "proton")

    result = IonWarpEngine(GRID, tables).run(Disc(), 4000, SEED)
    books_close(result)
    assert r80(result, 0.2) == pytest.approx(tables.column(PROTON, WATER, 100.0, "range"), abs=0.05)


def test_let_rises_with_depth_and_rbe_with_let(tables: IonTables) -> None:
    r = IonWarpEngine(GRID, tables).run(single(100.0), 200_000, SEED)
    let, alpha = r.let_d[7, 7], r.alpha[7, 7]
    assert let[1] == pytest.approx(0.8, abs=0.15)
    assert 1.5 < let[30] < let[37] < let[39]
    assert alpha[1] < alpha[30] < alpha[38]
    np.testing.assert_allclose(r.sqrt_beta[7, 7, :38], np.sqrt(0.05), rtol=1e-3)
    dose = np.full(3, 2.0)
    rbe = rbe_weighted_dose(dose, alpha[[1, 30, 38]], np.sqrt(0.05), 0.1, 0.05) / dose
    assert 1.0 < rbe[0] < rbe[1] < rbe[2] < 2.0


def test_alpha_follows_wedenberg_without_nuclear_products() -> None:
    """Protons alone: the dose-mean alpha is linear in LETd, exactly."""
    tab = build_ion_tables(
        AnalyticIonData(nuclear_interactions=False),
        110.0,
        materials=[WATER],
        biology=WedenbergModel(0.1, 0.05),
    )
    r = IonWarpEngine(GRID, tab).run(single(100.0), 50_000, SEED)
    hit = r.dose > 0.0
    np.testing.assert_allclose(r.alpha[hit], 0.1 + 0.434 * 0.05 * r.let_d[hit], rtol=2e-3)


def test_energies_above_the_tables_are_refused(tables: IonTables) -> None:
    for engine in (IonWarpEngine(GRID, tables), IonReferenceEngine(GRID, tables)):
        with pytest.raises(ValueError, match="above the ion tables"):
            engine.run(single(200.0), 100, SEED)


def test_tally_strides_do_not_grow_with_the_beamlet_group(tables: IonTables) -> None:
    """Warp strides are int32 bytes: a channel-first map overflowed at 2^28 column-voxels.

    Seen as an illegal memory access with 140 beamlets on a 2-million-voxel grid, which
    the automatic group size reaches on a 48 GB card.
    """
    engine = IonWarpEngine(GRID, tables)
    assert engine._tally(10).strides == engine._tally(100_000).strides
    assert engine._group_size(10**9) * 10**9 < 2**31
