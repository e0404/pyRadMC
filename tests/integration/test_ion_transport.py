"""Ion transport: the step loop, its Warp mirror, and the beamlet-resolved run."""

from __future__ import annotations

import inspect

import numpy as np
import pytest
import warp as wp
from scipy import stats

from pyradmc.backends.ion_results import IonBatchTally, IonResult, rbe_weighted_dose
from pyradmc.backends.ref.ion_engine import IonReferenceEngine
from pyradmc.backends.warp.engine import WarpEngine
from pyradmc.backends.warp.ion_engine import IonWarpEngine
from pyradmc.backends.warp.ion_scoring import BLOCK, SUMS_PER_LET, fold_run
from pyradmc.backends.warp.kernels import ENERGY_QUANTUM_MEV
from pyradmc.data.ions import (
    CARBON12,
    NEUTRON,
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
from pyradmc.rng.host import HostRNG
from pyradmc.transport.ion import neutron_majorant, transport_ion_history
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
    # Bins well below the range tolerance: carbon's edge is sharper than half a millimetre.
    grid = VoxelGrid.uniform_water((9, 9, 1000), (1.0, 1.0, 0.02), (-4.5, -4.5, 0.0))
    result = IonWarpEngine(grid, tab).run(single(energy, species=ion), 100_000, 10, SEED)
    # Lateral bends shorten the projected range by about 0.1 % for protons.
    expected = tab.column(ion, WATER, energy / ion.mass_ratio, "range")
    assert r80(result, 0.02) == pytest.approx(expected, rel=0.003)
    assert result.energy_neutral == 0.0
    books_close(result)


def test_energy_books_close_and_dose_matches_them(tables: IonTables) -> None:
    result = IonWarpEngine(GRID, tables).run(SPOTS.field(), 100_000, 10, SEED)
    books_close(result)
    mass = GRID.density * GRID.voxel_volume
    assert (result.dose * mass).sum() * 100_000 == pytest.approx(result.energy_deposited, rel=1e-6)
    assert result.energy_neutral > 0.0


def test_step_size_does_not_move_the_result(tables: IonTables) -> None:
    runs = [
        IonWarpEngine(GRID, tables, step_fraction=f).run(single(100.0), 400_000, 10, SEED + k)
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
    ref = IonReferenceEngine(grid, tables).run(field, 3000, seed=SEED, **coarse)
    dev = IonWarpEngine(grid, tables).run(field, 400_000, seed=SEED + 1, **coarse)
    books_close(ref)
    # The region is fixed by the high-statistics side: where 3000 histories have a signal.
    hot = dev.dose > 0.2 * dev.dose.max()
    assert_chi2_consistent_batched(
        ref.dose, ref.dose_sigma, 20, dev.dose, dev.dose_sigma, 20, mask=hot
    )


def test_warp_matches_the_reference_in_let_and_alpha(tables: IonTables) -> None:
    """Region sums and the neutral energy over independent replicates, by Welch's test.

    Not voxel by voxel: rare secondaries of high LET give a few thousand histories a
    standard error that is far too small wherever none of them happened to stop.
    """
    regions = (slice(0, 10), slice(10, 24), slice(24, 29))

    def sums(engine, n: int, seed: int) -> list[float]:
        r = engine.run(SPOTS.field(), n, 2, seed)
        out = [float((r.dose * q)[:, :, z].sum()) for q in (r.let_d, r.alpha) for z in regions]
        return [*out, r.energy_neutral / n]

    ref = [sums(IonReferenceEngine(GRID, tables), 300, SEED + k) for k in range(10)]
    dev = [sums(IonWarpEngine(GRID, tables), 40_000, SEED + 100 + k) for k in range(10)]
    p = stats.ttest_ind(np.array(ref), np.array(dev), axis=0, equal_var=False).pvalue
    assert p.min() > 0.01 / p.size


def bone_slab() -> VoxelGrid:
    density, material = np.ones(GRID.shape), np.full(GRID.shape, WATER, dtype=np.int32)
    density[:, :, 10:35], material[:, :, 10:35] = 1.85, CORTICAL_BONE
    return VoxelGrid(GRID.shape, GRID.spacing, density, material, GRID.origin)


def test_neutron_free_flight_through_a_slab(tables: IonTables) -> None:
    """The uncollided fraction is ``exp(-integral of rho sigma)``, across materials."""
    grid, n, energy = bone_slab(), 3000, 20.0
    majorant = neutron_majorant(grid, tables)
    neutron = tables.index(NEUTRON)
    rng = HostRNG()
    free = 0
    for k in range(n):
        out, _ = transport_ion_history(
            neutron, energy, (0.0, 0.0, -1.0), (0.0, 0.0, 1.0), grid, tables,
            rng.init_state(SEED, k), lambda *_: None, majorant=majorant,
        )  # fmt: skip
        free += out == energy
    data = AnalyticIonData()
    depth = 7.0 * sum(data.nuclear_cross_sections(energy, WATER, NEUTRON))
    depth += 5.0 * 1.85 * sum(data.nuclear_cross_sections(energy, CORTICAL_BONE, NEUTRON))
    p = np.exp(-depth)
    assert free / n == pytest.approx(p, abs=4.0 * np.sqrt(p * (1.0 - p) / n))


def test_neutron_majorant_bounds_every_voxel(tables: IonTables) -> None:
    grid = bone_slab()
    majorant = neutron_majorant(grid, tables)
    for material, rho in ((WATER, 1.0), (CORTICAL_BONE, 1.85)):
        assert np.all(majorant >= rho * tables.neutron_sigma[material].sum(axis=1) - 1e-12)


@pytest.mark.parametrize("energy", [5.0, 60.0])
def test_warp_neutrons_match_the_reference(tables: IonTables, energy: float) -> None:
    """A neutron beam through bone: dose by region and energy that leaves, by Welch's test."""
    grid, source = bone_slab(), single(energy, species=NEUTRON)
    regions = [(slice(None), slice(None), slice(a, b)) for a, b in ((0, 10), (10, 35), (35, 60))]
    regions += [(slice(5, 10), slice(5, 10), slice(None))]

    def sums(engine, n: int, seed: int) -> list[float]:
        r = engine.run(source, n, 1, seed)
        books_close(r)
        mass = grid.density * grid.voxel_volume
        return [float((r.dose * mass)[z].sum()) for z in regions] + [
            r.energy_escaped / n,
            r.energy_neutral / n,
        ]

    ref = [sums(IonReferenceEngine(grid, tables), 400, SEED + k) for k in range(12)]
    dev = [sums(IonWarpEngine(grid, tables), 50_000, SEED + 100 + k) for k in range(12)]
    p = stats.ttest_ind(np.array(ref), np.array(dev), axis=0, equal_var=False).pvalue
    assert p.min() > 0.01 / p.size


def test_neutrons_only_add_dose_and_can_be_switched_off(tables: IonTables) -> None:
    """The charged part of a run is the same, to the bit, with and without them."""
    on, off = (
        IonWarpEngine(GRID, tables, neutrons=flag).run(single(110.0), 100_000, 10, SEED)
        for flag in (True, False)
    )
    assert np.all(on.dose >= off.dose)
    assert on.energy_deposited > off.energy_deposited
    assert on.energy_neutral < off.energy_neutral
    assert (on.provenance.neutrons, off.provenance.neutrons) == (True, False)
    books_close(on)
    books_close(off)


def test_neutron_dose_in_water_matches_topas() -> None:
    """150 MeV protons, 20 cm of water, within 9.5 cm of the axis.

    OpenTOPAS 4.3 (QGSP_BIC_HP) deposits 0.460 MeV per proton by neutrons and what they
    set free, half of it more than 3.4 cm from the axis.
    """
    tab = build_ion_tables(AnalyticIonData(), 160.0, materials=[WATER])
    grid = VoxelGrid.uniform_water((40, 40, 20), (0.5, 0.5, 1.0), (-10.0, -10.0, 0.0))
    n = 400_000
    maps = [
        IonWarpEngine(grid, tab, neutrons=flag).run(single(150.0), n, 10, SEED).dose * 0.25
        for flag in (True, False)
    ]
    extra = maps[0] - maps[1]
    mid = -10.0 + 0.5 * (np.arange(40) + 0.5)
    r = np.hypot(*np.meshgrid(mid, mid, indexing="ij"))
    assert extra[r < 9.5].sum() == pytest.approx(0.460, rel=0.1)
    assert extra[r < 3.4].sum() == pytest.approx(0.230, rel=0.12)


def test_runs_are_bit_reproducible_and_do_not_depend_on_chunks(tables: IonTables) -> None:
    a = IonWarpEngine(GRID, tables).run(SPOTS.field(), 50_000, 10, SEED)
    b = IonWarpEngine(GRID, tables, chunk_size=1777).run(SPOTS.field(), 50_000, 10, SEED)
    for name in ("dose", "let_d", "alpha", "sqrt_beta"):
        np.testing.assert_array_equal(getattr(a, name), getattr(b, name))
    assert a.energy_neutral == b.energy_neutral


def test_dij_columns_are_the_forward_doses(tables: IonTables) -> None:
    """Independent streams: each column against a forward run, and the plan sum."""
    engine = IonWarpEngine(GRID, tables)
    n = 400_000
    dij = engine.run_dij(SPOTS, n, 10, SEED, truncation=0.0, correlated=False, beamlet_group_size=2)
    weights = np.array([1.0, 2.0, 0.5])
    plan = dij.plan(weights)
    forward = engine.run(SPOTS.field(weights), 1_600_000, 10, SEED + 5)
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
    a = engine.run_dij(SPOTS, 20_000, 10, SEED, beamlet_group_size=1)
    b = engine.run_dij(SPOTS, 20_000, 10, SEED, beamlet_group_size=3)
    full = engine.run_dij(SPOTS, 20_000, 10, SEED, truncation=0.0)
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

    result = IonWarpEngine(GRID, tables).run(Disc(), 4000, 10, SEED)
    books_close(result)
    assert r80(result, 0.2) == pytest.approx(tables.column(PROTON, WATER, 100.0, "range"), abs=0.05)


def test_let_rises_with_depth_and_rbe_with_let(tables: IonTables) -> None:
    r = IonWarpEngine(GRID, tables).run(single(100.0), 200_000, 10, SEED)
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
    r = IonWarpEngine(GRID, tab).run(single(100.0), 50_000, 10, SEED)
    hit = r.dose > 0.0
    np.testing.assert_allclose(r.alpha[hit], 0.1 + 0.434 * 0.05 * r.let_d[hit], rtol=2e-3)


def test_energies_above_the_tables_are_refused(tables: IonTables) -> None:
    for engine in (IonWarpEngine(GRID, tables), IonReferenceEngine(GRID, tables)):
        with pytest.raises(ValueError, match="above the ion tables"):
            engine.run(single(200.0), 100, 10, SEED)


def test_tally_strides_do_not_grow_with_the_beamlet_group(tables: IonTables) -> None:
    """Warp strides are int32 bytes: a channel-first map overflowed at 2^28 column-voxels.

    Seen as an illegal memory access with 140 beamlets on a 2-million-voxel grid, which
    the automatic group size reaches on a 48 GB card.
    """
    engine = IonWarpEngine(GRID, tables)
    assert engine._tally(1).extra.strides == engine._tally(100).extra.strides
    assert engine._group_size(10**9) * 10**9 < 2**31


def test_what_is_scored_does_not_change_the_dose(tables: IonTables) -> None:
    """A quantity left out is None; what remains is the same to the bit."""
    full = IonWarpEngine(GRID, tables)
    want = full.run(SPOTS.field(), 50_000, 10, SEED)
    want_dij = full.run_dij(SPOTS, 10_000, 10, SEED)
    let, bio = ("let_d", "let_d_sigma"), ("alpha", "sqrt_beta")
    let_dij, bio_dij = ("let_dose", "let_norm"), ("alpha_dose", "sqrt_beta_dose")
    for has_let, has_bio in ((True, False), (False, True), (False, False)):
        engine = IonWarpEngine(GRID, tables, let=has_let, biology=has_bio)
        got = engine.run(SPOTS.field(), 50_000, 10, SEED)
        dij = engine.run_dij(SPOTS, 10_000, 10, SEED)
        for name in ("dose", "dose_sigma"):
            np.testing.assert_array_equal(getattr(got, name), getattr(want, name))
        np.testing.assert_array_equal(dij.dose.dose, want_dij.dose.dose)
        np.testing.assert_array_equal(dij.dose.indices, want_dij.dose.indices)
        for flag, names, names_dij in ((has_let, let, let_dij), (has_bio, bio, bio_dij)):
            for a, b, name in [(got, want, n) for n in names] + [
                (dij, want_dij, n) for n in names_dij
            ]:
                if flag:
                    np.testing.assert_array_equal(getattr(a, name), getattr(b, name))
                else:
                    assert getattr(a, name) is None
        assert set(dij.plan(np.ones(3))) == {"dose"} | ({"let_d"} if has_let else set()) | (
            set(bio) if has_bio else set()
        )
        if not has_let:
            with pytest.raises(ValueError, match="not scored"):
                dij.matrix("let_dose")


def test_device_fold_equals_the_host_fold(tables: IonTables) -> None:
    """The forward run's folding kernels against IonBatchTally, on the same random quanta."""
    engine = IonWarpEngine(GRID, tables)
    rng, n_vox, n_batches = np.random.default_rng(SEED), GRID.density.size, 4
    tally = engine._tally(1)
    sums = wp.zeros((tally.stride, 2 + SUMS_PER_LET), dtype=wp.float64, device=engine.device)
    host = IonBatchTally(np.asarray(engine._scoring.voxel_mass))
    for _ in range(n_batches):
        q = np.zeros((5, tally.stride), dtype=np.int64)  # the channels of ION_CHANNELS
        hit = np.flatnonzero(rng.random(n_vox) < 0.1)
        hit = hit[hit // 1000 % 3 > 0]  # leave whole blocks untouched
        q[:, hit] = rng.integers(1, 10**12, (5, hit.size))
        q[2, hit] = np.minimum(q[2, hit], q[0, hit])
        host.add_batch(q[:, :n_vox] * ENERGY_QUANTUM_MEV, 1000)
        tally.dose.assign(q[0])
        extra = tally.extra.numpy()
        extra[:, 0], extra[:, 1] = q[1], q[2] - q[0]
        extra[:, 2:] += q[3:].T
        tally.extra.assign(extra)
        state = tally.state.numpy()
        state[np.unique(hit // BLOCK)] = 1
        tally.state.assign(state)
        inputs = [tally, engine._score, engine._voxel_mass, wp.float64(1000.0), sums]
        wp.launch(fold_run, dim=tally.state.size, inputs=inputs, device=engine.device)
        assert not tally.dose.numpy().any()
    maps = engine._gather_run(tally, sums, n_batches, 1000 * n_batches)
    books = dict.fromkeys(("emitted", "deposited", "unscored", "escaped", "neutral"), 0.0)
    want = host.finalize(books, 1000 * n_batches, None)
    for name in ("dose", "dose_sigma", "let_d", "let_d_sigma"):
        np.testing.assert_array_equal(maps[name], getattr(want, name))
    for name in ("alpha", "sqrt_beta"):
        np.testing.assert_allclose(maps[name], getattr(want, name), rtol=1e-14)


def test_too_many_histories_for_the_fixed_point_tallies_are_refused(tables: IonTables) -> None:
    with pytest.raises(ValueError, match="too many histories"):
        IonWarpEngine(GRID, tables).run_dij(SPOTS, 10**9, 10, SEED)


@pytest.mark.parametrize("engine", [IonWarpEngine, IonReferenceEngine])
def test_a_material_without_table_rows_is_refused(engine) -> None:
    """Its rows are zero: a beam would stop in it at once, and nothing else would tell."""
    water_only = build_ion_tables(AnalyticIonData(), 160.0, materials=[WATER])
    with pytest.raises(ValueError, match="cortical_bone"):
        engine(bone_slab(), water_only)


def test_engines_agree_on_the_order_of_their_arguments() -> None:
    """Batches and seed are both integers: a swapped pair would run without a complaint."""
    for name in ("run", "run_dij"):
        order = [
            [p for p in inspect.signature(getattr(engine, name)).parameters][1:5]
            for engine in (WarpEngine, IonWarpEngine)
        ]
        assert order[0] == order[1]
    ref = list(inspect.signature(IonReferenceEngine.run).parameters)
    assert ref == list(inspect.signature(IonWarpEngine.run).parameters)


def test_without_a_biological_model_there_is_no_alpha(tables: IonTables) -> None:
    plain = build_ion_tables(AnalyticIonData(), 160.0, materials=[WATER])
    for engine in (IonWarpEngine, IonReferenceEngine):
        r = engine(GRID, plain).run(SPOTS.field(), 100, 2, SEED)
        assert r.alpha is None and r.sqrt_beta is None
        assert r.provenance.biology is None
        r = engine(GRID, tables).run(SPOTS.field(), 100, 2, SEED)
        assert r.provenance.biology == "WedenbergModel(alpha_x=0.1, beta_x=0.05)"
    with pytest.raises(ValueError, match="biological model"):
        IonWarpEngine(GRID, plain, biology=True)
    assert IonWarpEngine(GRID, plain).run_dij(SPOTS, 100, 2, SEED).alpha_dose is None
