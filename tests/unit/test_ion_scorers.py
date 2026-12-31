"""Ion scorers: what a channel's table holds, and which mistakes are refused."""

from __future__ import annotations

import math

import numpy as np
import pytest

from pyradmc.data.ions import (
    ALPHA,
    CARBON12,
    DEUTERON,
    NEUTRON,
    PROTON,
    AnalyticIonData,
    ElementTable,
    IonTables,
    TabulatedModel,
    WedenbergModel,
    build_ion_tables,
)
from pyradmc.data.materials import CORTICAL_BONE, WATER
from pyradmc.scoring.ions import (
    RECOIL,
    Channel,
    LETd,
    LETt,
    LinearQuadratic,
    Quantity,
    ScoreTable,
    TabulatedScorer,
    build_score_table,
    tissue_rows,
)

WEDENBERG = WedenbergModel(0.1, 0.05)
E_PER_U = np.geomspace(0.01, 300.0, 60)


@pytest.fixture(scope="module")
def tables() -> IonTables:
    return build_ion_tables(AnalyticIonData(), 160.0, materials=[WATER, CORTICAL_BONE])


def row(tables: IonTables, species: int, material: int = WATER, tissue: int = 0) -> int:
    return (tissue * tables.n_materials + material) * (len(tables.species) + 1) + species


class One:
    """A scorer of the least kind: one channel, one map."""

    def __init__(self, value=lambda p: 1.0, denominator="dose", **kwargs) -> None:
        self._channel = Channel("one_sum", value, **kwargs)
        self._quantity = Quantity("one", "one_sum", denominator)

    def channels(self):
        return (self._channel,)

    def quantities(self):
        return (self._quantity,)


def test_let_columns_are_the_let_in_water_and_its_mean_over_the_rest(tables: IonTables) -> None:
    scores = build_score_table([LETd(particles="all")], tables, PROTON)
    for s, ion in enumerate(tables.species):
        in_bone = scores.at(row(tables, s, CORTICAL_BONE), 20.0, False)
        assert in_bone[0] == pytest.approx(tables.let(ion, 20.0), rel=1e-5)
    step, end = (scores.at(row(tables, 0), 5.0, flag)[0] for flag in (False, True))
    eps = np.linspace(1e-4, 5.0, 20_000)
    mean = np.mean([tables.let(PROTON, max(float(e), 1e-3)) for e in eps])
    assert end == pytest.approx(mean, rel=2e-3)
    assert end > step


def test_particles_choose_rows(tables: IonTables) -> None:
    """The source's kind by default; a neutron source counts protons; recoils are nobody's."""
    recoil = len(tables.species)
    alpha = tables.species.index(ALPHA)
    for source, own in ((PROTON, 0), (NEUTRON, 0), (ALPHA, alpha)):
        norm = build_score_table([LETd()], tables, source).values[:, 0, 2]
        assert [norm[row(tables, s)] for s in range(recoil + 1)] == [
            float(s == own) for s in range(recoil + 1)
        ]
    named = build_score_table([One(particles=("alpha", RECOIL))], tables, PROTON).values[:, 0, 0]
    assert [named[row(tables, s)] for s in range(recoil + 1)] == [0.0, 0.0, 1.0, 1.0]


def test_path_weight_divides_by_the_stopping_power_of_the_medium(tables: IonTables) -> None:
    scores = build_score_table([One(weight="path")], tables, PROTON)
    for material in (WATER, CORTICAL_BONE):
        got = scores.at(row(tables, 0, material), 80.0, False)[0]
        assert got == pytest.approx(1.0 / tables.column(PROTON, material, 80.0, "stop"), rel=1e-4)
        # A track that stops here runs its remaining range.
        rest = 10.0 * scores.at(row(tables, 0, material), 10.0, True)[0]
        assert rest == pytest.approx(tables.column(PROTON, material, 10.0, "range"), rel=2e-3)


def test_what_is_constant_for_the_source_costs_no_deposits(tables: IonTables) -> None:
    scores = build_score_table([LETd(), LinearQuadratic(WEDENBERG)], tables, PROTON)
    assert scores.constant == pytest.approx([0.0, 1.0, 0.0, math.sqrt(0.05)])
    filed = scores.scaled()
    own = row(tables, 0)
    assert not filed[own, :, 2:4].any()
    assert np.all(filed[row(tables, 1), :, 2:4] * scores.scale[1] == -1.0)
    assert not filed[own, :, 6:8].any()


@pytest.mark.parametrize("factor", [1e-12, 1.0, 1e15])
def test_filed_values_stay_in_range_whatever_the_unit(tables: IonTables, factor: float) -> None:
    """The engine's limit on the energy per beamlet relies on it."""
    scores = build_score_table([One(lambda p: factor * p.let)], tables, PROTON)
    filed = scores.scaled()
    assert 8.0 < np.abs(filed).max() <= 16.0
    np.testing.assert_allclose(filed * scores.scale[0], scores.values, rtol=1e-6)


def test_the_recoil_ion_changes_its_own_row_alone(tables: IonTables) -> None:
    carbon = build_ion_tables(
        AnalyticIonData(), 160.0, materials=[WATER, CORTICAL_BONE], recoil=CARBON12
    )
    a, b = (build_score_table([LETd("all")], t, PROTON).values for t in (tables, carbon))
    recoil = [row(tables, len(tables.species), m) for m in (WATER, CORTICAL_BONE)]
    others = np.setdiff1d(np.arange(len(a)), recoil)
    np.testing.assert_array_equal(a[others], b[others])
    # At one MeV of kinetic energy per nucleon and above, charge squared rules.
    assert np.all(b[recoil][:, 400:, 0] > 5.0 * a[recoil][:, 400:, 0])


def test_element_tables_are_read_per_nucleon_and_shared_by_isotopes() -> None:
    table = ElementTable({1: (E_PER_U, np.log(E_PER_U)), 2: (E_PER_U, 2.0 * np.log(E_PER_U))})
    for ion, factor in ((PROTON, 1.0), (DEUTERON, 1.0), (ALPHA, 2.0)):
        eps = 30.0 / ion.mass_ratio * ion.a  # 30 MeV per nucleon
        assert table(ion, eps) == pytest.approx(factor * math.log(30.0))
    assert table(PROTON, 0.001) == pytest.approx(math.log(0.01))
    with pytest.raises(ValueError, match="no row for Z=6"):
        table(CARBON12, 30.0)
    with pytest.raises(ValueError, match="ends at 300"):
        table(PROTON, 320.0)


MALFORMED = [
    ([1.0], [1.0]),
    ([2.0, 1.0], [1.0, 1.0]),
    ([1.0, 2.0], [1.0]),
    ([1.0, 2.0], [1.0, math.nan]),
    ([0.0, 2.0], [1.0, 1.0]),
]


@pytest.mark.parametrize("rows", MALFORMED)
def test_malformed_element_tables_are_refused(rows) -> None:
    with pytest.raises(ValueError, match="Z=1"):
        ElementTable({1: rows})


def test_a_tabulated_model_scores_like_the_formula_it_was_made_from(tables: IonTables) -> None:
    eps = np.geomspace(1e-3, 170.0, 1500)
    rows = {}
    for z, ion in ((1, PROTON), (2, ALPHA)):
        let = [tables.let(ion, float(e)) for e in eps]
        rows[z] = (eps * ion.mass_ratio / ion.a, [WEDENBERG.alpha(v, 0.0, ion) for v in let])
    beta = ElementTable({z: (e, np.full(e.size, 0.05)) for z, (e, _) in rows.items()})
    model = TabulatedModel(ElementTable(rows), beta)
    a, b = (build_score_table([LinearQuadratic(m)], tables, PROTON) for m in (WEDENBERG, model))
    np.testing.assert_allclose(b.values, a.values, rtol=1e-3)
    assert a.digest != b.digest


def test_wedenberg_rises_with_let(tables: IonTables) -> None:
    alpha, sqrt_beta = build_score_table([LinearQuadratic(WEDENBERG)], tables, PROTON).at(
        row(tables, 0), 60.0, False
    )
    let = tables.let(PROTON, 60.0)
    assert alpha == pytest.approx(0.1 * (1.0 + 0.434 * let / 2.0), rel=1e-4)
    assert sqrt_beta == pytest.approx(math.sqrt(0.05))


def test_the_digest_identifies_the_numbers(tables: IonTables) -> None:
    def digest(alpha_x: float) -> str:
        scorer = LinearQuadratic(WedenbergModel(alpha_x, 0.05))
        return build_score_table([scorer], tables, PROTON).digest

    assert digest(0.1) == digest(0.1) != digest(0.11)
    mean, total = (build_score_table([One(denominator=d)], tables, PROTON) for d in ("dose", None))
    assert mean.digest != total.digest


def test_tissues_have_their_own_rows(tables: IonTables) -> None:
    models = (WEDENBERG, WedenbergModel(0.3, 0.02))
    scores = build_score_table([LinearQuadratic(models)], tables, PROTON, n_tissues=2)
    let = tables.let(PROTON, 50.0)
    for tissue, model in enumerate(models):
        got = scores.at(row(tables, 0, CORTICAL_BONE, tissue), 50.0, False)
        assert got == pytest.approx([model.alpha(let, 50.0, PROTON), math.sqrt(model.beta_x)])
    as_list = build_score_table([LinearQuadratic(list(models))], tables, PROTON, n_tissues=2)
    np.testing.assert_array_equal(as_list.values, scores.values)
    with pytest.raises(ValueError, match="no biological model for tissue 2"):
        build_score_table([LinearQuadratic(models)], tables, PROTON, n_tissues=3)


def test_averages_and_sums_name_the_right_denominator(tables: IonTables) -> None:
    table = ElementTable({z: (E_PER_U, E_PER_U) for z in (1, 2)})
    cases = [
        ({}, 1, ScoreTable.DOSE),
        ({"average": False}, 1, ScoreTable.NOTHING),
        ({"weight": "path"}, 2, 1),
        ({"particles": "source"}, 2, 1),
    ]
    for options, n_channels, denominator in cases:
        scores = build_score_table([TabulatedScorer("q", table, **options)], tables, PROTON)
        assert len(scores.channels) == n_channels
        assert scores.denominator == (denominator,)


def test_scorers_that_do_not_fit_together_are_refused(tables: IonTables) -> None:
    def build(*scorers):
        return build_score_table(scorers, tables, PROTON)

    build(LETd(), LETd("all", "let_all"), LETt(), LinearQuadratic(WEDENBERG),
          LinearQuadratic(WEDENBERG, "second_"))  # fmt: skip
    with pytest.raises(ValueError, match="channel name let_d_norm, let_d_sum"):
        build(LETd(), LETd("all"))
    with pytest.raises(ValueError, match="unknown channel nowhere"):
        build(One(denominator="nowhere"))
    dose_first = One()
    dose_first._quantity = Quantity("one", "dose", "one_sum")
    with pytest.raises(ValueError, match="unknown channel dose"):
        build(dose_first)
    with pytest.raises(ValueError, match="unknown particles"):
        build(One(particles=("carbon",)))
    with pytest.raises(ValueError, match="weight must be"):
        build(One(weight="number"))
    with pytest.raises(ValueError, match="not finite for proton"):
        build(One(lambda p: math.inf))


def test_tissue_maps_are_checked() -> None:
    assert tissue_rows(None, (2, 2, 2)) == (None, 1)
    good, n = tissue_rows(np.array([[[0, 3]]]), (1, 1, 2))
    assert n == 4 and good is not None
    for bad in (np.zeros((1, 1, 3), int), np.zeros((1, 1, 2)), np.full((1, 1, 2), -1),
                np.full((1, 1, 2), 256)):  # fmt: skip
        with pytest.raises(ValueError, match="tissue"):
            tissue_rows(bad, (1, 1, 2))
