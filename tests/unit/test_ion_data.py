"""Ion data layer: stopping, straggling, scattering and nuclear data against anchors."""

from __future__ import annotations

import math

import numpy as np
import pytest

from pyradmc.data.ions import (
    ALPHA,
    CARBON12,
    COLUMNS,
    PROTON,
    AnalyticIonData,
    WedenbergModel,
    build_ion_tables,
)
from pyradmc.data.ions.nuclear import (
    ExponentialCascade,
    elastic_shape,
    inelastic_cross_section_mb,
    pp_elastic_cross_section_mb,
)
from pyradmc.data.materials import ADIPOSE, AIR, CORTICAL_BONE, WATER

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


@pytest.mark.parametrize("material", sorted(PSTAR))
def test_proton_stopping_power_matches_pstar(data: AnalyticIonData, material: int) -> None:
    """Within 0.3 % of PSTAR between and above the anchors."""
    for energy, stopping, _ in PSTAR[material]:
        got = data.stopping_power(energy, material, PROTON)
        assert got == pytest.approx(stopping, rel=0.003), energy


@pytest.mark.parametrize("material", sorted(PSTAR))
def test_proton_csda_range_matches_pstar(data: AnalyticIonData, material: int) -> None:
    tables = build_ion_tables(data, e_max=260.0, species=(PROTON,), materials=(material,))
    for energy, _, csda in PSTAR[material]:
        if energy >= 10.0:
            assert tables.column(PROTON, material, energy, "range") == pytest.approx(csda, rel=2e-3)


def test_mean_excitation_energy_can_be_overridden(data: AnalyticIonData) -> None:
    """ICRU 90 moved water from 75 to 78 eV: about 0.5 % less stopping at 100 MeV."""
    icru90 = AnalyticIonData(mean_excitation_ev={WATER: 78.0})
    ratio = icru90.stopping_power(100.0, WATER, PROTON) / data.stopping_power(100.0, WATER, PROTON)
    # d ln S / d ln I = -1 / L, with stopping number L = 7.84 at 100 MeV in water.
    assert ratio == pytest.approx(1.0 - math.log(78.0 / 75.0) / 7.84, abs=5e-4)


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
    assert sum(share.values()) + model.local_fraction(150.0, 8, 16) < 0.75  # rest is neutral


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


@pytest.mark.parametrize(("z", "a"), [(6, 12), (8, 16), (20, 40), (74, 184)])
def test_emission_stays_physical_outside_the_fit(z: int, a: int) -> None:
    """From 5 to 400 MeV and up to tungsten: no energy created, cosines valid."""
    model = ExponentialCascade()
    x = 0.5 * (model.x_edges[1:] + model.x_edges[:-1])
    for energy in np.geomspace(5.0, 400.0, 12):
        charged = model.local_fraction(float(energy), z, a)
        for product in model.products:
            n, c = model.emission(product, float(energy), z, a)
            assert np.all(np.isfinite(n)) and np.all(n >= 0.0)
            assert np.all(np.abs(c) <= 1.0)
            charged += float((n * x).sum())
        assert charged < 1.0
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
