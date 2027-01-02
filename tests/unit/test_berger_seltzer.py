"""Material-parameterized Berger-Seltzer electron stopping .

The formulas the analytic backend has always evaluated for water — Berger-Seltzer
restricted collision stopping, the Sternheimer density effect, the restricted Moller
cross-section, the log-quadratic ESTAR radiative fit, and the CSDA range integral —
move to ``pyradmc.data.berger_seltzer`` as pure functions of a ``MaterialData``, so the
precompiler can evaluate them for any registry material. The analytic backend delegates
with the water entry; the delegation-identity tests here pin that the refactor moved
the oracle, verbatim, rather than changing it (AGENTS.md 2.2).
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from pyradmc.data.analytic import AnalyticCrossSections
from pyradmc.data.berger_seltzer import (
    csda_range_table,
    density_effect,
    radiative_fit_coefficients,
    radiative_stopping,
    restricted_collision_stopping,
    restricted_moller_cross_section,
)
from pyradmc.data.materials import MATERIALS, TUNGSTEN, WATER, MaterialData

DELTA_CUT = 0.2
ENERGIES = (0.05, 0.2, 0.5, 1.0, 2.0, 6.0, 10.0, 20.0)

WATER_DATA = MATERIALS[WATER]


def _synthetic(mean_excitation_mev: float) -> MaterialData:
    """A water-like material whose I-value can be dialed."""
    return MaterialData(
        name="synthetic",
        density=1.0,
        electrons_per_gram=WATER_DATA.electrons_per_gram,
        composition=WATER_DATA.composition,
        mean_excitation_mev=mean_excitation_mev,
        sternheimer=WATER_DATA.sternheimer,
        radiative_anchors=WATER_DATA.radiative_anchors,
    )


@pytest.fixture(scope="module")
def xs() -> AnalyticCrossSections:
    return AnalyticCrossSections()


class TestDelegationIdentity:
    """The analytic backend's water answers are these functions with the water entry.

    Exact equality, not approx: the analytic source *delegates*, so any difference
    means two diverging copies of the oracle exist — the failure mode this module
    exists to prevent.
    """

    @pytest.mark.parametrize("energy", ENERGIES)
    def test_restricted_stopping(self, xs: AnalyticCrossSections, energy: float) -> None:
        assert restricted_collision_stopping(
            energy, WATER_DATA, DELTA_CUT
        ) == xs.restricted_stopping_power(energy, WATER, DELTA_CUT)

    @pytest.mark.parametrize("energy", ENERGIES)
    def test_moller(self, xs: AnalyticCrossSections, energy: float) -> None:
        assert restricted_moller_cross_section(
            energy, WATER_DATA, DELTA_CUT
        ) == xs.moller_cross_section(energy, WATER, DELTA_CUT)

    @pytest.mark.parametrize("energy", ENERGIES)
    def test_radiative(self, xs: AnalyticCrossSections, energy: float) -> None:
        coeffs = radiative_fit_coefficients(WATER_DATA.radiative_anchors)
        assert radiative_stopping(energy, coeffs) == xs.radiative_stopping_power(energy, WATER)

    @pytest.mark.parametrize("energy", ENERGIES)
    def test_csda_range(self, xs: AnalyticCrossSections, energy: float) -> None:
        log_energies, ranges = csda_range_table(WATER_DATA)
        table_value = float(np.interp(math.log(energy), log_energies, ranges))
        assert table_value == xs.csda_range(energy, WATER)


class TestMaterialDependence:
    """The formulas respond to the material data the way the physics says they must."""

    def test_higher_mean_excitation_lowers_stopping(self) -> None:
        """dS/dI < 0: a tighter-bound medium stops less (Bethe logarithm)."""
        soft = restricted_collision_stopping(1.0, _synthetic(63.2e-6), DELTA_CUT)
        hard = restricted_collision_stopping(1.0, _synthetic(106.4e-6), DELTA_CUT)
        assert soft > hard

    def test_stopping_scales_with_electron_density(self) -> None:
        """The prefactor is linear in N_e at fixed I and delta parameters."""
        doubled = MaterialData(
            name="doubled",
            density=1.0,
            electrons_per_gram=2.0 * WATER_DATA.electrons_per_gram,
            composition=WATER_DATA.composition,
            mean_excitation_mev=WATER_DATA.mean_excitation_mev,
            sternheimer=WATER_DATA.sternheimer,
            radiative_anchors=WATER_DATA.radiative_anchors,
        )
        assert restricted_collision_stopping(1.0, doubled, DELTA_CUT) == pytest.approx(
            2.0 * restricted_collision_stopping(1.0, WATER_DATA, DELTA_CUT), rel=1e-12
        )
        assert restricted_moller_cross_section(1.0, doubled, DELTA_CUT) == pytest.approx(
            2.0 * restricted_moller_cross_section(1.0, WATER_DATA, DELTA_CUT), rel=1e-12
        )

    def test_radiative_fit_passes_through_anchors(self) -> None:
        """The log-quadratic is exact at its three anchors, whatever they are."""
        anchors = ((1.0, 0.0182), (10.0, 0.2476), (20.0, 0.5525))  # ESTAR cortical bone
        coeffs = radiative_fit_coefficients(anchors)
        for energy, expected in anchors:
            assert radiative_stopping(energy, coeffs) == pytest.approx(expected, rel=1e-12)

    def test_csda_range_is_monotone(self) -> None:
        _, ranges = csda_range_table(WATER_DATA)
        assert np.all(np.diff(ranges) > 0.0)


class TestDensityEffect:
    """The Sternheimer piecewise form, on the water row."""

    PARAMS = WATER_DATA.sternheimer

    def test_asymptotic_form_above_x1(self) -> None:
        """delta -> 4.6052 x - Cbar for x >= x1 (complete screening)."""
        tau = 1000.0 / 0.51099895  # ~1 GeV: x ~ 3.3, above water's x1 = 2.8
        x = 0.5 * math.log10(tau * (tau + 2.0))
        assert x >= self.PARAMS.x1
        assert density_effect(tau, self.PARAMS) == pytest.approx(
            4.6052 * x - self.PARAMS.cbar, rel=1e-12
        )

    def test_conduction_term_below_x0(self) -> None:
        """A metal's delta0 gives a small positive delta below x0."""
        params = MATERIALS[TUNGSTEN].sternheimer
        tau = 0.05 / 0.51099895  # 50 keV: x = -0.33, below tungsten's x0 = 0.22
        assert 0.5 * math.log10(tau * (tau + 2.0)) < params.x0
        assert 0.0 < density_effect(tau, params) < params.delta0

    @pytest.mark.parametrize("material", MATERIALS, ids=lambda m: m.name)
    def test_only_metals_have_a_conduction_term(self, material: MaterialData) -> None:
        """An insulator has no density effect below x0, and no jump at it.

        Published coefficients make the curve continuous there: what the interpolation
        reaches at x0 is delta0, to the rounding of their digits. The tungsten alloy's are
        fitted here (tests/unit/test_tungsten_alloy.py) and jump by 0.034.
        """
        a, m, x0, x1, cbar, delta0 = material.sternheimer
        assert (delta0 > 0.0) == material.name.startswith("tungsten")
        if material.name != "tungsten_alloy":
            reached = 4.6052 * x0 - cbar + a * (x1 - x0) ** m
            assert reached == pytest.approx(delta0, abs=2.0e-3)

    def test_water_collision_stopping_is_estars_below_the_onset(self) -> None:
        """Without a density effect the formula is ESTAR's, to its printed digits.

        NIST ESTAR (doi:10.18434/T4NC7P), liquid water, retrieved 2027-01-01. The effect
        sets in at 0.51 MeV. Until 2027-01-02 a conduction term that water does not have
        lowered these by up to 0.5 %.
        """
        estar = {0.05: 6.603, 0.1: 4.115, 0.2: 2.793, 0.3: 2.355, 0.4: 2.148, 0.5: 2.034}
        for energy, expected in estar.items():
            assert restricted_collision_stopping(energy, WATER_DATA, energy / 2.0) == pytest.approx(
                expected, rel=3.0e-4
            )
