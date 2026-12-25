"""The analytic source for the low-Z registry media, to 1 GeV, gated against NIST XCOM.

The analytic source used to be water only and end at 20 MeV: its photoelectric anchor
and pair calibration were water's, and the pair fit was a polynomial in ``ln E`` that
cannot be extrapolated. It now answers for water, air, lung, adipose tissue and
cortical bone (the registry prefix up to tungsten, whose K edge above PCUT no smooth law
can follow) from 25 keV to 1 GeV:

- Compton: Klein-Nishina on free electrons times the electron density, as before.
- Photoelectric: a power law per material through XCOM at 50 and 150 keV.
- Pair (nuclear plus electron field): the material's complete-screening limit
  ``(7/9) / X_0`` (Tsai's radiation length from the composition) times a ratio
  interpolated (PCHIP in ``ln E``) through XCOM anchors from 1.25 MeV to 1 GeV, with the
  threshold shape ``(1 - 2 m c^2 / E)^3`` factored out.
- Coherent: zero (no Rayleigh by default). Every channel is now calibrated against
  XCOM's coherent-free decomposition, water included (AGENTS.md section 8).

Reference values: NIST XCOM (Berger et al., doi:10.18434/T48G6X), retrieved 2026-12-03
for the registry compositions, at energies that are *not* calibration anchors. The
gates: the total within 1 % from 150 keV to 1 GeV, and within 7 % from 30 to 150 keV,
where Klein-Nishina's neglect of binding is the stated approximation (up to 13 % on the
incoherent channel at 30 keV in bone); the pair channel within 0.5 %.
"""

from __future__ import annotations

import math

import pytest

from pyradmc.data.analytic import AnalyticCrossSections, radiation_length
from pyradmc.data.interface import PhotonProcess
from pyradmc.data.materials import (
    ADIPOSE,
    AIR,
    CORTICAL_BONE,
    LUNG,
    MATERIALS,
    TUNGSTEN,
    WATER,
)

# XCOM total attenuation without coherent scattering, cm^2/g, at photon energy (MeV).
XCOM_TOTAL: dict[int, dict[float, float]] = {
    WATER: {
        0.03: 0.3286,
        0.06: 0.192,
        0.1: 0.1654,
        0.2: 0.1356,
        0.5: 0.09665,
        1: 0.07066,
        2: 0.0494,
        4: 0.03403,
        6: 0.0277,
        10: 0.02219,
        20: 0.01813,
        40: 0.01679,
        80: 0.01702,
        100: 0.01727,
        200: 0.01829,
        300: 0.01888,
        500: 0.01954,
        800: 0.02002,
        1000: 0.0202,
    },
    AIR: {
        0.03: 0.3076,
        0.06: 0.1738,
        0.1: 0.1489,
        0.2: 0.122,
        0.5: 0.0869,
        1: 0.06353,
        2: 0.04446,
        4: 0.03079,
        6: 0.02522,
        10: 0.02045,
        20: 0.01706,
        40: 0.01611,
        80: 0.01654,
        100: 0.01683,
        200: 0.01793,
        300: 0.01855,
        500: 0.01923,
        800: 0.01971,
        1000: 0.01991,
    },
    LUNG: {
        0.03: 0.3357,
        0.06: 0.1914,
        0.1: 0.164,
        0.2: 0.1343,
        0.5: 0.0957,
        1: 0.06997,
        2: 0.04892,
        4: 0.03369,
        6: 0.02742,
        10: 0.02196,
        20: 0.01794,
        40: 0.0166,
        80: 0.01682,
        100: 0.01707,
        200: 0.01807,
        300: 0.01866,
        500: 0.01931,
        800: 0.01978,
        1000: 0.01997,
    },
    ADIPOSE: {
        0.03: 0.268,
        0.06: 0.1875,
        0.1: 0.1656,
        0.2: 0.1365,
        0.5: 0.09726,
        1: 0.07108,
        2: 0.04962,
        4: 0.0339,
        6: 0.02732,
        10: 0.02146,
        20: 0.01693,
        40: 0.01514,
        80: 0.01496,
        100: 0.0151,
        200: 0.01582,
        300: 0.0163,
        500: 0.01686,
        800: 0.01728,
        1000: 0.01744,
    },
    CORTICAL_BONE: {
        0.03: 1.192,
        0.06: 0.2827,
        0.1: 0.1751,
        0.2: 0.1294,
        0.5: 0.09086,
        1: 0.06637,
        2: 0.0466,
        4: 0.03289,
        6: 0.02753,
        10: 0.0232,
        20: 0.02059,
        40: 0.02051,
        80: 0.02176,
        100: 0.02228,
        200: 0.02396,
        300: 0.02484,
        500: 0.02577,
        800: 0.02643,
        1000: 0.02668,
    },
}

# XCOM pair production, nuclear plus electron field, cm^2/g, away from the anchors.
XCOM_PAIR: dict[int, dict[float, float]] = {
    WATER: {
        1.022: 0,
        4: 0.001867,
        6: 0.003155,
        10: 0.00509,
        20: 0.007974,
        40: 0.01091,
        80: 0.01368,
        100: 0.0145,
        200: 0.01674,
        300: 0.01779,
        500: 0.01883,
        800: 0.01954,
    },
    AIR: {
        1.022: 0,
        4: 0.001867,
        6: 0.003148,
        10: 0.005067,
        20: 0.007921,
        40: 0.01082,
        80: 0.01354,
        100: 0.01434,
        200: 0.01654,
        300: 0.01757,
        500: 0.01859,
        800: 0.01929,
    },
    LUNG: {
        1.022: 0,
        4: 0.001845,
        6: 0.003117,
        10: 0.005029,
        20: 0.007879,
        40: 0.01078,
        80: 0.01352,
        100: 0.01433,
        200: 0.01654,
        300: 0.01758,
        500: 0.01861,
        800: 0.01931,
    },
    ADIPOSE: {
        1.022: 0,
        4: 0.001543,
        6: 0.002624,
        10: 0.004258,
        20: 0.00671,
        40: 0.009228,
        80: 0.0116,
        100: 0.01231,
        200: 0.01427,
        300: 0.01521,
        500: 0.01614,
        800: 0.0168,
    },
    CORTICAL_BONE: {
        1.022: 0,
        4: 0.002683,
        6: 0.004477,
        10: 0.007141,
        20: 0.01106,
        40: 0.015,
        80: 0.01863,
        100: 0.01969,
        200: 0.02251,
        300: 0.02381,
        500: 0.0251,
        800: 0.02598,
    },
}

MEDIA = [WATER, AIR, LUNG, ADIPOSE, CORTICAL_BONE]
TOTAL_TOLERANCE = 0.01
TOTAL_TOLERANCE_SOFT = 0.07  # below 150 keV: Klein-Nishina without binding
PAIR_TOLERANCE = 0.005


@pytest.fixture(scope="module")
def xs() -> AnalyticCrossSections:
    return AnalyticCrossSections()


def _total(xs: AnalyticCrossSections, energy: float, material: int) -> float:
    return xs.mu_over_rho_total(energy, material)


class TestCoverage:
    def test_the_low_z_registry_prefix(self, xs: AnalyticCrossSections) -> None:
        assert xs.n_materials == TUNGSTEN
        assert [m.name for m in MATERIALS[: xs.n_materials]] == [
            "water",
            "air",
            "lung",
            "adipose",
            "cortical_bone",
        ]

    def test_tungsten_is_refused(self, xs: AnalyticCrossSections) -> None:
        with pytest.raises(ValueError, match="analytic"):
            xs.mu_over_rho(1.0, TUNGSTEN, PhotonProcess.COMPTON)

    def test_the_domain_reaches_a_gev(self, xs: AnalyticCrossSections) -> None:
        assert xs.energy_max == 1000.0

    def test_no_coherent_channel(self, xs: AnalyticCrossSections) -> None:
        for material in MEDIA:
            assert xs.mu_over_rho(0.1, material, PhotonProcess.RAYLEIGH) == 0.0


@pytest.mark.parametrize("material", MEDIA, ids=lambda m: MATERIALS[m].name)
class TestAgainstXcom:
    def test_total_attenuation(self, xs: AnalyticCrossSections, material: int) -> None:
        for energy, expected in sorted(XCOM_TOTAL[material].items()):
            tolerance = TOTAL_TOLERANCE if energy >= 0.15 else TOTAL_TOLERANCE_SOFT
            actual = _total(xs, energy, material)
            assert actual == pytest.approx(expected, rel=tolerance), (
                f"{MATERIALS[material].name} at {energy} MeV: {actual:.5g} vs XCOM {expected:.5g}"
            )

    def test_pair_channel(self, xs: AnalyticCrossSections, material: int) -> None:
        for energy, expected in sorted(XCOM_PAIR[material].items()):
            actual = xs.mu_over_rho(energy, material, PhotonProcess.PAIR)
            if expected == 0.0:  # XCOM's threshold row, 1.022 MeV, a hair above 2 m c^2
                assert actual < 1e-12
                continue
            assert actual == pytest.approx(expected, rel=PAIR_TOLERANCE), (
                f"{MATERIALS[material].name} pair at {energy} MeV: {actual:.5g} vs {expected:.5g}"
            )

    def test_photoelectric_passes_its_anchors(
        self, xs: AnalyticCrossSections, material: int
    ) -> None:
        for energy, expected in MATERIALS[material].photoelectric_anchors:
            actual = xs.mu_over_rho(energy, material, PhotonProcess.PHOTOELECTRIC)
            assert actual == pytest.approx(expected, rel=1e-12)

    def test_pair_is_zero_below_threshold_and_continuous(
        self, xs: AnalyticCrossSections, material: int
    ) -> None:
        assert xs.mu_over_rho(1.0, material, PhotonProcess.PAIR) == 0.0
        below = xs.mu_over_rho(1.2499999, material, PhotonProcess.PAIR)
        above = xs.mu_over_rho(1.2500001, material, PhotonProcess.PAIR)
        assert above == pytest.approx(below, rel=1e-5)


def test_radiation_length_of_water_is_pdg() -> None:
    """36.08 g/cm^2 (PDG atomic and nuclear properties); Tsai's form from the composition."""
    assert radiation_length(MATERIALS[WATER]) == pytest.approx(36.08, rel=1e-3)


@pytest.mark.parametrize("material", MEDIA, ids=lambda m: MATERIALS[m].name)
def test_csda_range_is_per_material(material: int) -> None:
    """The range table is the material's own, not water's, and reaches a GeV."""
    xs = AnalyticCrossSections()
    assert math.isfinite(xs.csda_range(900.0, material))
    if material != WATER:
        assert xs.csda_range(10.0, material) != xs.csda_range(10.0, WATER)
