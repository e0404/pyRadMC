"""Flattened restricted-range tables mirror the interface queries.

``build_cross_section_tables`` gains two electron-side tables for the
exact-energy-loss substep: ``restricted_range`` on the electron energy grid and
its inverse ``energy_of_restricted_range`` on a shared log-range grid (one grid
for all materials; host values up to each material's own top range, the last
chord continued above it).
Parity pins: the flattened lookups reproduce the host queries, and the two
tables invert each other through the kernel-side lookup functions alone.
"""

from __future__ import annotations

import numpy as np
import pytest

from pyradmc.data.analytic import AnalyticCrossSections
from pyradmc.data.tables import build_cross_section_tables, lookup_loglinear_2d

ECUT = 0.2
PCUT = 0.05
E_MAX = 20.0
WATER = 0


@pytest.fixture(scope="module")
def fixtures() -> tuple:
    xs = AnalyticCrossSections(geometry_densities=((WATER, 1.0),))
    tab = build_cross_section_tables(xs, ecut=ECUT, pcut=PCUT, e_max=E_MAX)
    return xs, tab


@pytest.mark.parametrize("energy", [0.3, 1.0, 6.0, 19.0])
def test_range_table_matches_interface(fixtures: tuple, energy: float) -> None:
    xs, tab = fixtures
    looked_up = lookup_loglinear_2d(
        tab.restricted_range,
        WATER,
        tab.electron_log_e_min,
        tab.electron_inv_dlog,
        tab.n_points,
        energy,
    )
    assert looked_up == pytest.approx(xs.restricted_range(energy, WATER, ECUT), rel=1e-4)


@pytest.mark.parametrize("energy", [0.5, 1.0, 6.0, 19.0])
def test_inverse_table_round_trips_through_lookups(fixtures: tuple, energy: float) -> None:
    # The kernel-side arithmetic: r = range(E); E' = energy_of_range(r - rho*s).
    xs, tab = fixtures
    r = lookup_loglinear_2d(
        tab.restricted_range,
        WATER,
        tab.electron_log_e_min,
        tab.electron_inv_dlog,
        tab.n_points,
        energy,
    )
    mass_path = 0.3 * r
    e_end = lookup_loglinear_2d(
        tab.energy_of_restricted_range,
        WATER,
        tab.range_log_r_min,
        tab.range_inv_dlog,
        tab.n_points,
        r - mass_path,
    )
    expected = xs.energy_after_mass_path(energy, WATER, ECUT, mass_path)
    assert e_end == pytest.approx(expected, rel=2e-4)


def test_inverse_table_is_monotone(fixtures: tuple) -> None:
    _, tab = fixtures
    values = tab.energy_of_restricted_range[WATER]
    assert np.all(np.diff(values) >= 0.0)


# -- the top of the table ----------------------------------------------------------
#
# Every material's inverse row shares one log-range grid, whose top node is the
# *longest* material's range at e_max. Any other material's own top range falls
# inside a bin, and the primary of a monoenergetic beam starts exactly there. A
# substep from e_max must lose what the host query says, in every material: before
# 2026-12-07 the nodes above a material's own top were clamped to e_max, so the
# interpolation across that bin ran at a fraction of the true slope and Warp
# under-deposited the entrance layers of every electron beam (0.43 of the loss in
# the first 2.5 mm of water at 200 MeV, 0.97 at 15 MeV, on this source).
#
# Tolerance: inside one bin the log-linear chord's slope differs from the true
# slope by at most about half the bin's log width, 0.34 % at TABLE_POINTS nodes
# over the six decades of the range grid (measured 0.2 to 0.4 % on the longest
# material's top bin, the one bin the clamp never touched); 1 % bounds that and
# is far below what the clamp removed (up to 93 %).

_TOP_ENERGIES = (6.0, 15.0, 40.0, 200.0)
_LOSS_RTOL = 1e-2


@pytest.fixture(scope="module", params=_TOP_ENERGIES, ids=lambda e: f"{e:g}MeV")
def top_tables(request: pytest.FixtureRequest) -> tuple:
    xs = AnalyticCrossSections()
    return xs, build_cross_section_tables(xs, ecut=ECUT, pcut=PCUT, e_max=request.param)


def _kernel_loss(tab, material: int, energy: float, mass_path: float) -> float:  # type: ignore[no-untyped-def]
    """The Warp kernel's substep loss: both ends through the inverse table."""
    available = lookup_loglinear_2d(
        tab.restricted_range,
        material,
        tab.electron_log_e_min,
        tab.electron_inv_dlog,
        tab.n_points,
        energy,
    )

    def energy_of(r: float) -> float:
        return lookup_loglinear_2d(
            tab.energy_of_restricted_range,
            material,
            tab.range_log_r_min,
            tab.range_inv_dlog,
            tab.n_points,
            r,
        )

    return energy_of(available) - energy_of(available - mass_path)


@pytest.mark.parametrize("mass_path", [1e-3, 0.25])
def test_a_substep_from_the_table_top_loses_the_host_loss(
    top_tables: tuple, mass_path: float
) -> None:
    xs, tab = top_tables
    for material in range(xs.n_materials):
        exact = tab.e_max - xs.energy_after_mass_path(tab.e_max, material, ECUT, mass_path)
        assert _kernel_loss(tab, material, tab.e_max, mass_path) == pytest.approx(
            exact, rel=_LOSS_RTOL
        ), f"material {material}"


def test_the_top_inverse_rows_are_monotone(top_tables: tuple) -> None:
    xs, tab = top_tables
    for material in range(xs.n_materials):
        assert np.all(np.diff(tab.energy_of_restricted_range[material]) >= 0.0)
