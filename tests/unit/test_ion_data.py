"""Ion data layer: stopping, straggling, scattering and nuclear data against anchors."""

from __future__ import annotations

import math

import numpy as np
import pytest

from pyradmc.data.ions import (
    ALPHA,
    CARBON12,
    COLUMNS,
    NEUTRON,
    PROTON,
    AnalyticIonData,
    HistogramModel,
    WedenbergModel,
    build_ion_tables,
)
from pyradmc.data.ions.nuclear import (
    ExponentialCascade,
    elastic_cross_section_mb,
    elastic_shape,
    inelastic_cross_section_mb,
    neutron_cross_sections_mb,
    pp_elastic_cross_section_mb,
)
from pyradmc.data.ions.species import IonSpecies
from pyradmc.data.materials import ADIPOSE, AIR, CORTICAL_BONE, MATERIALS, WATER

# NIST PSTAR (doi:10.18434/T4NC7P), retrieved 2026-12-28: T (MeV), electronic stopping
# power (MeV cm^2/g), CSDA range (g/cm^2). None of these energies is an anchor of the model.
PSTAR = {
    WATER: [
        (1.5, 195.5, 0.004698),
        (3, 117.1, 0.01499),
        (6, 68.54, 0.04984),
        (10, 45.64, 0.123),
        (15, 32.9, 0.2539),
        (30, 18.75, 0.8853),
        (70, 9.555, 4.08),
        (100, 7.286, 7.718),
        (150, 5.443, 15.77),
        (200, 4.491, 25.96),
        (250, 3.91, 37.94),
    ],
    AIR: [
        (1.5, 168.2, 0.005479),
        (3, 101.7, 0.01737),
        (6, 59.94, 0.05731),
        (10, 40.04, 0.1408),
        (15, 28.92, 0.2899),
        (30, 16.52, 1.007),
        (70, 8.44, 4.628),
        (100, 6.441, 8.744),
        (150, 4.815, 17.86),
        (200, 3.975, 29.37),
        (250, 3.462, 42.9),
    ],
    ADIPOSE: [
        (1.5, 206, 0.004379),
        (3, 122.8, 0.01417),
        (6, 71.42, 0.04754),
        (10, 47.39, 0.1179),
        (15, 34.08, 0.2442),
        (30, 19.35, 0.8551),
        (70, 9.834, 3.956),
        (100, 7.492, 7.492),
        (150, 5.591, 15.33),
        (200, 4.61, 25.25),
        (250, 4.012, 36.92),
    ],
    CORTICAL_BONE: [
        (1.5, 166.1, 0.00556),
        (3, 100.9, 0.01757),
        (6, 59.72, 0.05775),
        (10, 40.06, 0.1414),
        (15, 29.03, 0.2901),
        (30, 16.67, 1.002),
        (70, 8.549, 4.582),
        (100, 6.534, 8.642),
        (150, 4.892, 17.62),
        (200, 4.042, 28.94),
        (250, 3.522, 42.24),
    ],
}


@pytest.fixture(scope="module")
def data() -> AnalyticIonData:
    return AnalyticIonData()


@pytest.fixture(scope="module")
def icru37() -> AnalyticIonData:
    """PSTAR's own water, I = 75 eV, which the stopping constants were fitted with."""
    return AnalyticIonData(mean_excitation_ev={WATER: 75.0})


@pytest.mark.parametrize("material", sorted(PSTAR))
def test_proton_stopping_power_matches_pstar(icru37: AnalyticIonData, material: int) -> None:
    """Within 0.3 % of PSTAR between and above the anchors."""
    for energy, stopping, _ in PSTAR[material]:
        got = icru37.stopping_power(energy, material, PROTON)
        assert got == pytest.approx(stopping, rel=0.003), energy


@pytest.mark.parametrize("material", sorted(PSTAR))
def test_proton_csda_range_matches_pstar(icru37: AnalyticIonData, material: int) -> None:
    tables = build_ion_tables(icru37, e_max=260.0, species=(PROTON,), materials=(material,))
    for energy, _, csda in PSTAR[material]:
        if energy >= 10.0:
            assert tables.column(PROTON, material, energy, "range") == pytest.approx(csda, rel=2e-3)


def test_water_has_the_icru_90_mean_excitation_energy(
    data: AnalyticIonData, icru37: AnalyticIonData
) -> None:
    """78 eV instead of 75: about 0.5 % less stopping at 100 MeV; other media are unchanged."""
    ratio = data.stopping_power(100.0, WATER, PROTON) / icru37.stopping_power(100.0, WATER, PROTON)
    # d ln S / d ln I = -1 / L, with stopping number L = 7.84 at 100 MeV in water.
    assert ratio == pytest.approx(1.0 - math.log(78.0 / 75.0) / 7.84, abs=5e-4)
    assert "water I=78 eV" in data.provenance
    bone = AnalyticIonData(mean_excitation_ev={CORTICAL_BONE: 100.0})
    assert "water I=78 eV" in bone.provenance
    for material in (AIR, ADIPOSE, CORTICAL_BONE):
        assert data.stopping_power(100.0, material, PROTON) == icru37.stopping_power(
            100.0, material, PROTON
        )
    assert MATERIALS[WATER].mean_excitation_mev == 75.0e-6  # photons and electrons keep it


def test_ion_stopping_scales_with_charge_at_equal_velocity(data: AnalyticIonData) -> None:
    """At 100 MeV/u the effective charge is the bare one, up to the T_max of the mass."""
    for ion in (ALPHA, CARBON12):
        ratio = data.stopping_power(100.0, WATER, ion) / data.stopping_power(100.0, WATER, PROTON)
        assert ratio == pytest.approx(ion.z**2, rel=3e-3)


def test_carbon_range(data: AnalyticIonData) -> None:
    """R(C-12) = R_p mass_ratio / z^2 at equal velocity: near 16.3 cm for 290 MeV/u."""
    tables = build_ion_tables(data, species=(CARBON12,), e_max=300.0, materials=(WATER,))
    eps = 290.0 * 12.0 / CARBON12.mass_ratio
    assert 16.0 < tables.column(CARBON12, WATER, eps, "range") < 16.6


def test_straggling_moments_are_the_collision_spectrum_moments(data: AnalyticIonData) -> None:
    r"""k_n = integral of W^n dN/dW, with dN/dW = xi (1 - beta^2 W / W_max) / W^2."""
    eps = 120.0
    k2, k3 = data.straggling_moments(eps, WATER, PROTON)
    xi, w_max, beta2 = data.collision_spectrum(eps, WATER, PROTON)
    w = np.linspace(0.0, w_max, 200_001)
    shape = xi * (1.0 - beta2 * w / w_max)
    assert k2 == pytest.approx(np.trapezoid(shape, w), rel=1e-6)
    assert k3 == pytest.approx(np.trapezoid(shape * w, w), rel=1e-6)


def test_range_straggling_in_water(data: AnalyticIonData) -> None:
    """Bortfeld's 0.012 R^0.935 (1997, doi:10.1118/1.598116) is Bohr's variance.

    So the relativistic factor gamma^2 (1 - beta^2/2) is divided out for the comparison.
    """
    tables = build_ion_tables(data, e_max=260.0, species=(PROTON,), materials=(WATER,))
    for energy in (100.0, 150.0, 200.0):
        eps = np.linspace(2.0, energy, 1000)
        stop = np.array([tables.column(PROTON, WATER, e, "stop") for e in eps])
        k2 = np.array([tables.column(PROTON, WATER, e, "strag2") for e in eps])
        gamma = 1.0 + eps / PROTON.mass_mev
        k2 /= gamma**2 * (1.0 - 0.5 * (1.0 - 1.0 / gamma**2))
        sigma = math.sqrt(np.trapezoid(k2 / stop**3, eps))
        csda = tables.column(PROTON, WATER, energy, "range")
        assert sigma == pytest.approx(0.012 * csda**0.935, rel=0.04)


def test_soft_and_hard_scattering_sum_to_the_full_moment(data: AnalyticIonData) -> None:
    """Splitting at another angle moves events between channels, not the total moment."""
    totals = []
    for spacing in (0.5, 2.0):
        split = AnalyticIonData(hard_scatter_spacing=spacing)
        c = split.coulomb_scattering(150.0, WATER, PROTON, csda_range=16.0)
        a, lo, hi = c.chi_a2, c.lower, c.upper  # lower/upper are theta^2 + chi_a2
        chi_c2 = c.hard_cross_section / (1.0 / lo - 1.0 / hi)
        hard = chi_c2 * (math.log(hi / lo) + a / hi - a / lo)
        totals.append(c.soft_power + hard)
        assert c.hard_cross_section == pytest.approx(1.0 / spacing, rel=1e-6)
    assert totals[0] == pytest.approx(totals[1], rel=1e-9)


@pytest.mark.parametrize(
    ("z", "a", "energy", "expected"),
    [(8, 16, 100.0, 293), (8, 16, 200.0, 276), (6, 12, 150.0, 211), (20, 40, 150.0, 540)],
)
def test_inelastic_cross_section_anchors(z: int, a: int, energy: float, expected: float) -> None:
    """Barashenkov's evaluation, as Geant4 11.4.2 tabulates it, in mb."""
    assert inelastic_cross_section_mb(PROTON, z, a, energy) == pytest.approx(expected, rel=0.02)


def test_tripathi_alone_covers_an_unanchored_system() -> None:
    """C-12 on C-12 at 200 MeV/u: measured 864 +- 45 mb (Kox et al., PRC 35 (1987) 1678)."""
    assert inelastic_cross_section_mb(CARBON12, 6, 12, 200.0) == pytest.approx(864.0, rel=0.1)


@pytest.mark.parametrize(("energy", "expected"), [(50.0, 51.1), (100.0, 27.3), (200.0, 23.0)])
def test_pp_elastic_cross_section(energy: float, expected: float) -> None:
    assert pp_elastic_cross_section_mb(energy) == pytest.approx(expected, rel=0.01)


@pytest.mark.parametrize(
    ("a", "mean_t"), [(12, 13273.0), (14, 13189.0), (16, 12855.0), (31, 10575.0), (40, 9719.0)]
)
def test_elastic_momentum_transfer(a: int, mean_t: float) -> None:
    """Mean ``|t|`` (MeV^2) of p + C, N, O, P, Ca at 150 MeV, sampled from Geant4 11.4.2."""
    slope, share, wide = elastic_shape(a)
    assert (1.0 - share) / slope + share / wide == pytest.approx(mean_t, rel=0.05)


def test_elastic_shape_reaches_the_tables() -> None:
    """Water's elastic target is oxygen; an absent wide term would be a zero share."""
    tables = build_ion_tables(AnalyticIonData(), 100.0, materials=[WATER])
    assert tables.elastic_shape[WATER] == pytest.approx(elastic_shape(15.999), rel=1e-3)
    assert tables.elastic_shape[WATER, 1] > 0.0


def test_inelastic_energy_partition_on_oxygen() -> None:
    """Protons carry about half of a 150 MeV reaction's energy, neutrals over a quarter."""
    model = ExponentialCascade()
    x = 0.5 * (model.x_edges[1:] + model.x_edges[:-1])
    share = {
        ion.name: float((model.emission(ion, 150.0, 8, 16)[0] * x).sum()) for ion in model.products
    }
    assert share["proton"] == pytest.approx(0.54, abs=0.05)
    assert share["deuteron"] == pytest.approx(0.016, abs=0.01)
    assert share["alpha"] == pytest.approx(0.035, abs=0.01)
    assert share["neutron"] == pytest.approx(0.25, abs=0.03)
    # What is left is photons and the reaction's Q-value.
    total = sum(share.values()) + model.local_fraction(150.0, 8, 16)
    assert total == pytest.approx(0.88, abs=0.05)


# Protons per reaction in Geant4 11.4.2's binary cascade, sampled 2026-12-28: z, a, T (MeV),
# multiplicity, share of T, their energy-weighted mean cosine for 0.2 < T_out / T < 0.5,
# and the share of T in protons above 0.7 T.
CASCADE_PROTONS = [
    (6, 12, 100.0, 1.46, 0.435, 0.53, 0.113),
    (6, 12, 200.0, 1.87, 0.520, 0.57, 0.161),
    (8, 16, 70.0, 1.44, 0.425, 0.44, 0.122),
    (8, 16, 100.0, 1.62, 0.472, 0.51, 0.148),
    (8, 16, 150.0, 1.78, 0.516, 0.54, 0.185),
    (8, 16, 200.0, 1.85, 0.551, 0.57, 0.218),
    (8, 16, 250.0, 1.94, 0.571, 0.59, 0.220),
    (15, 31, 150.0, 2.06, 0.449, 0.56, 0.141),
    (20, 40, 100.0, 2.34, 0.431, 0.44, 0.100),
    (20, 40, 200.0, 2.71, 0.509, 0.58, 0.168),
]


@pytest.mark.parametrize(
    ("z", "a", "energy", "count", "share", "cosine", "fast_share"), CASCADE_PROTONS
)
def test_emitted_protons_follow_the_cascade(
    z: int, a: int, energy: float, count: float, share: float, cosine: float, fast_share: float
) -> None:
    """Number, energy, direction and the knock-out shelf, across energy and target."""
    model = ExponentialCascade()
    x = 0.5 * (model.x_edges[1:] + model.x_edges[:-1])
    n, c = model.emission(PROTON, energy, z, a)
    middle = (x > 0.2) & (x < 0.5)
    assert n.sum() == pytest.approx(count, rel=0.15)
    assert (n * x).sum() == pytest.approx(share, abs=0.05)
    assert np.average(c[middle], weights=(n * x)[middle]) == pytest.approx(cosine, abs=0.08)
    assert (n * x)[x > 0.7].sum() == pytest.approx(fast_share, abs=0.04)


# The same quantities for the channels with a neutron, sampled 2026-12-29: projectile,
# product, z, a, T, multiplicity, share of T, mean cosine, share of T above 0.7 T.
CASCADE_NEUTRONS = [
    (PROTON, NEUTRON, 6, 12, 150.0, 0.93, 0.231, 0.65, 0.032),
    (PROTON, NEUTRON, 8, 16, 70.0, 0.55, 0.146, 0.61, 0.006),
    (PROTON, NEUTRON, 8, 16, 100.0, 0.69, 0.198, 0.67, 0.024),
    (PROTON, NEUTRON, 8, 16, 150.0, 0.82, 0.251, 0.68, 0.066),
    (PROTON, NEUTRON, 8, 16, 200.0, 0.87, 0.266, 0.62, 0.086),
    (PROTON, NEUTRON, 20, 40, 150.0, 1.07, 0.232, 0.63, 0.052),
    (NEUTRON, PROTON, 6, 12, 150.0, 0.98, 0.235, 0.62, 0.044),
    (NEUTRON, PROTON, 8, 16, 100.0, 0.83, 0.240, 0.58, 0.049),
    (NEUTRON, PROTON, 8, 16, 200.0, 1.01, 0.282, 0.59, 0.098),
    (NEUTRON, PROTON, 20, 40, 150.0, 1.75, 0.292, 0.52, 0.083),
    (NEUTRON, NEUTRON, 6, 12, 150.0, 1.71, 0.483, 0.58, 0.150),
    (NEUTRON, NEUTRON, 8, 16, 100.0, 1.37, 0.451, 0.54, 0.151),
    (NEUTRON, NEUTRON, 8, 16, 200.0, 1.64, 0.541, 0.59, 0.219),
    (NEUTRON, NEUTRON, 20, 40, 150.0, 1.77, 0.428, 0.59, 0.141),
]


@pytest.mark.parametrize(
    ("beam", "product", "z", "a", "energy", "count", "share", "cosine", "fast_share"),
    CASCADE_NEUTRONS,
)
def test_channels_with_a_neutron_follow_the_cascade(
    beam: IonSpecies, product: IonSpecies, z: int, a: int, energy: float,
    count: float, share: float, cosine: float, fast_share: float,
) -> None:  # fmt: skip
    model = ExponentialCascade()
    x = 0.5 * (model.x_edges[1:] + model.x_edges[:-1])
    n, c = model.emission(product, energy, z, a, projectile=beam)
    middle = (x > 0.2) & (x < 0.5)
    assert n.sum() == pytest.approx(count, rel=0.2)
    assert (n * x).sum() == pytest.approx(share, abs=0.05)
    assert np.average(c[middle], weights=(n * x)[middle]) == pytest.approx(cosine, abs=0.17)
    assert (n * x)[x > 0.7].sum() == pytest.approx(fast_share, abs=0.05)


def test_neutrons_scatter_and_react_as_protons_do_without_the_charge() -> None:
    """Fast nucleon-to-like-nucleon emission is one curve; only the evaporation differs."""
    model = ExponentialCascade()
    x = 0.5 * (model.x_edges[1:] + model.x_edges[:-1])
    pp, _ = model.emission(PROTON, 150.0, 20, 40)
    nn, _ = model.emission(NEUTRON, 150.0, 20, 40, projectile=NEUTRON)
    np.testing.assert_allclose(nn[x > 0.3], pp[x > 0.3], rtol=0.02)
    assert nn[x < 0.05].sum() < pp[x < 0.05].sum()
    with pytest.raises(ValueError, match="alpha"):
        model.emission(PROTON, 150.0, 8, 16, projectile=ALPHA)


@pytest.mark.parametrize(
    ("z", "a", "energy", "elastic", "inelastic", "within"),
    [
        (1, 1, 1.0, 4257.0, 0.0, 0.02),
        (1, 1, 14.0, 689.0, 0.0, 0.02),
        (1, 1, 100.0, 72.7, 0.0, 0.02),
        (6, 12, 7.0, 1040.0, 298.0, 0.05),
        (8, 16, 14.0, 929.0, 678.0, 0.05),
        (8, 16, 50.0, 787.0, 420.0, 0.07),
        (8, 16, 100.0, 345.0, 300.0, 0.07),
        (20, 40, 150.0, 380.0, 560.0, 0.07),
    ],
)
def test_neutron_cross_sections_follow_the_evaluation(
    z: int, a: int, energy: float, elastic: float, inelastic: float, within: float
) -> None:
    """G4NDL below 20 MeV (averaged over resonances), Barashenkov above; mb.

    ``within`` is 2 % for scattering on hydrogen, which is published theory; 5 % where a table
    is interpolated; and above 30 MeV the fit's largest difference on these nuclei.
    """
    got = neutron_cross_sections_mb(z, a, energy)
    assert got == pytest.approx((elastic, inelastic), rel=within)


def test_slow_neutrons_keep_what_a_formula_cannot_follow() -> None:
    """The dip at 2 MeV and the (n, alpha) reactions of oxygen; no reaction in carbon at 3 MeV."""
    dip, _ = neutron_cross_sections_mb(8, 16, 2.0)
    assert dip < 0.7 * min(neutron_cross_sections_mb(8, 16, e)[0] for e in (1.0, 4.0))
    assert neutron_cross_sections_mb(8, 16, 4.0)[1] == pytest.approx(49.0, rel=0.05)
    assert neutron_cross_sections_mb(6, 12, 3.0)[1] == 0.0


@pytest.mark.parametrize(("z", "a"), [(1, 1), (6, 12), (8, 16), (13, 27), (20, 40), (26, 56)])
def test_neutron_cross_sections_have_no_step(z: int, a: int) -> None:
    """Where the table meets the formula, and at both ends of the interpolation."""
    for joint in (0.5, 20.0, 30.0):
        below, above = (neutron_cross_sections_mb(z, a, joint * f) for f in (0.9999, 1.0001))
        assert below == pytest.approx(above, rel=0.002 if z > 1 else 0.02)


@pytest.mark.parametrize(
    ("z", "a", "energy", "elastic", "inelastic"),
    [(8, 16, 50.0, 817.0, 390.0), (8, 16, 125.0, 234.5, 286.0), (6, 12, 70.0, 437.0, 263.0),
     (15, 31, 150.0, 301.0, 454.0), (20, 40, 100.0, 767.0, 573.0)],
)  # fmt: skip
def test_proton_cross_sections_follow_the_evaluation(
    z: int, a: int, energy: float, elastic: float, inelastic: float
) -> None:
    """One fit in energy and mass number for all elements, against Barashenkov; mb."""
    got = elastic_cross_section_mb(z, a, energy), inelastic_cross_section_mb(PROTON, z, a, energy)
    assert got == pytest.approx((elastic, inelastic), rel=0.06)


@pytest.mark.parametrize(("energy", "expected"), [(0.01, 422.9), (0.08, 824.1), (0.5, 412.8)])
def test_low_energy_stopping_power_of_water(
    icru37: AnalyticIonData, energy: float, expected: float
) -> None:
    """PSTAR, across the maximum."""
    assert icru37.stopping_power(energy, WATER, PROTON) == pytest.approx(expected, rel=0.02)


def test_neutron_mean_free_path_in_water(data: AnalyticIonData) -> None:
    """Free paths of centimetres to tens of centimetres: why neutron dose is a halo."""
    paths = [1.0 / sum(data.nuclear_cross_sections(e, WATER, NEUTRON)) for e in (1.0, 14.0, 150.0)]
    assert 1.5 < paths[0] < 3.5
    assert 8.0 < paths[1] < 12.0
    assert 45.0 < paths[2] < 65.0
    off = AnalyticIonData(nuclear_interactions=False)
    assert sum(off.nuclear_cross_sections(14.0, WATER, NEUTRON)) == 0.0


def test_neutron_tables(data: AnalyticIonData) -> None:
    tables = build_ion_tables(data, 230.0, materials=[WATER, CORTICAL_BONE])
    assert NEUTRON not in tables.species
    assert tables.index(NEUTRON) == len(tables.species)
    nodes = np.exp(tables.neutron_log_min + np.arange(tables.neutron_sigma.shape[1])
                   / tables.neutron_inv_dlog)  # fmt: skip
    assert nodes[-1] == pytest.approx(230.0)
    for material in (WATER, CORTICAL_BONE):
        got = [np.interp(math.log(80.0), np.log(nodes), tables.neutron_sigma[material, :, k])
               for k in range(3)]  # fmt: skip
        assert got == pytest.approx(data.nuclear_cross_sections(80.0, material, NEUTRON), rel=0.02)
    # One neutron channel, last, and rows for both projectiles.
    assert list(tables.emit_species) == [0, 1, 2, 3]
    assert tables.emit_yield.shape[0] == 2 * tables.n_materials * 4
    with pytest.raises(ValueError, match="neutron"):
        build_ion_tables(data, 100.0, species=(NEUTRON,), materials=[WATER])


def test_histograms_are_kept_apart_by_projectile() -> None:
    """Tables for protons alone leave neutron reactions to the closed form."""
    n = 50
    flat = [("proton", 8, e, "proton", np.full(n, 1.0 / n), np.zeros(n)) for e in (50.0, 200.0)]
    model = HistogramModel(flat, {("proton", 8, 50.0): 0.1, ("proton", 8, 200.0): 0.1}, "flat")
    assert model.emission(PROTON, 100.0, 8, 16)[0].sum() == pytest.approx(1.0)
    assert model.emission(NEUTRON, 100.0, 8, 16)[0].sum() == 0.0
    assert model.local_fraction(100.0, 8, 16) == pytest.approx(0.1)
    form = ExponentialCascade(n)
    for product in (PROTON, NEUTRON):
        a = model.emission(product, 100.0, 8, 16, projectile=NEUTRON)[0]
        b = form.emission(product, 100.0, 8, 16, projectile=NEUTRON)[0]
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("beam", [PROTON, NEUTRON])
@pytest.mark.parametrize(("z", "a"), [(6, 12), (8, 16), (20, 40), (74, 184)])
def test_emission_stays_physical_outside_the_fit(z: int, a: int, beam: IonSpecies) -> None:
    """From 5 to 400 MeV and up to tungsten: no energy created, cosines valid."""
    model = ExponentialCascade()
    x = 0.5 * (model.x_edges[1:] + model.x_edges[:-1])
    for energy in np.geomspace(5.0, 400.0, 12):
        total = model.local_fraction(float(energy), z, a, projectile=beam)
        for product in model.products:
            n, c = model.emission(product, float(energy), z, a, projectile=beam)
            assert np.all(np.isfinite(n)) and np.all(n >= 0.0)
            assert np.all(np.abs(c) <= 1.0)
            total += float((n * x).sum())
        assert total < 1.0
    # The yields are fitted from C to Ca and held beyond.
    heavy = model.emission(PROTON, 150.0, 74, 184)[0].sum()
    assert heavy == pytest.approx(model.emission(PROTON, 150.0, 20, 40)[0].sum())


def test_table_columns_and_domain(data: AnalyticIonData) -> None:
    tables = build_ion_tables(data, e_max=230.0)
    assert tables.values.shape[2] == len(COLUMNS)
    assert np.all(np.isfinite(tables.values))
    assert np.all(tables.values[..., COLUMNS.index("stop")] > 0.0)
    with pytest.raises(ValueError, match="above"):
        tables.column(PROTON, WATER, 250.0, "stop")


def test_let_is_water_stopping_in_kev_per_um(data: AnalyticIonData) -> None:
    tables = build_ion_tables(data, e_max=230.0)
    let = tables.column(PROTON, CORTICAL_BONE, 100.0, "let")
    assert let == pytest.approx(0.1 * data.stopping_power(100.0, WATER, PROTON), rel=1e-4)
    # The stopping track's own dose average is above its starting LET.
    assert tables.column(PROTON, WATER, 5.0, "let_end") > tables.column(PROTON, WATER, 5.0, "let")


def test_wedenberg_columns(data: AnalyticIonData) -> None:
    model = WedenbergModel(alpha_x=0.1, beta_x=0.05)
    tables = build_ion_tables(data, e_max=230.0, biology=model)
    let = tables.column(PROTON, WATER, 60.0, "let")
    assert tables.column(PROTON, WATER, 60.0, "alpha") == pytest.approx(
        0.1 * (1.0 + 0.434 * let / 2.0), rel=1e-4
    )
    assert tables.column(PROTON, WATER, 60.0, "sqrt_beta") == pytest.approx(math.sqrt(0.05))
