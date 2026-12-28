"""Validation tier: EEDL scattering power for water, consistency vs the analytic anchor.

Scattering power has no NIST reference table (unlike photon mu/rho vs XCOM or radiative
stopping vs ESTAR). This gate is therefore a *consistency* check: it confirms the
EEDL-derived nuclear-elastic mass angular scattering power plus the restricted
soft-electron moment agrees with the analytic Class-II transport moment to within a
factor of two
across the transported range. Its real job is to pin the space-angle convention (the
mean-square-angle factor of two) and the order of magnitude -- a factor-2 error in the
moment definition would blow this gate. EEDL's large-angle data stop at
1 - mu = 1e-6; the forward tail beyond is added from EEDL's small-angle cross section
with a screened-Rutherford shape (``element_scattering_power``, since 2026-12-15).
Between EEDL's sparse angular energies (a gap from 0.256 to 10 MeV) the moment follows
screened Rutherford scaled to EEDL at the nodes (since 2026-12-17).
Both sides add the same below-ECUT electron term and exclude the hard Moller moment
whose deflection is transported separately. Measured 2026-12-17, tabulated / analytic:
0.96 at 0.1-0.5 MeV, 0.95 at 1-3, 0.94-0.95 at 4-15, 0.95-0.96 at 20-200 MeV. Before,
<1-mu> was interpolated log-log across the gap: 1.10 at 1, 1.27 at 2, 1.26 at 3, 1.14
at 6 and 0.97 at 15 MeV. The flat 0.94-0.96 is the Mott factor the analytic anchor
omits.

An *absolute* external gate (ICRU-35 water mass scattering powers, after accounting
for their electron-scattering convention and large-angle cutoff) is intentionally left as
a documented slot: those values require the report and cannot be verified against a
live source here. The existing EGSnrc PDD gamma gate and the EGSnrc/TOPAS pencil-kernel
comparisons exercise the transport effect; central-axis PDD beyond dmax is largely
insensitive to it.

Point ``PYRADMC_EEDL_PATH`` at a local ``EEDL2023.ALL`` to run this; otherwise it skips.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from pyradmc.data.analytic import AnalyticCrossSections
from pyradmc.data.goudsmit_saunderson import subthreshold_moller_scattering_power
from pyradmc.data.materials import MATERIALS, WATER
from pyradmc.data.tabulated.eedl import (
    element_scattering_power,
    material_scattering_power,
)
from pyradmc.data.tabulated.epdl import mass_fractions_from_formula

# Consistency band (EEDL / analytic): wide enough that it certifies convention and
# magnitude, tight enough that a factor-2 moment error or a wrong mixing fails it.
RATIO_LOW, RATIO_HIGH = 0.7, 2.0
ENERGIES_MEV = [0.5, 1.0, 2.0, 6.0, 10.0, 20.0]
ECUT = 0.2


def _eedl_path() -> Path:
    raw = os.environ.get("PYRADMC_EEDL_PATH")
    if not raw or not Path(raw).is_file():
        pytest.skip("set PYRADMC_EEDL_PATH to a local EEDL2023.ALL to run this validation")
    return Path(raw)


@pytest.mark.validation
def test_eedl_water_scattering_power_tracks_the_transport_moment() -> None:
    """EEDL water scattering power sits within a factor of two of the analytic anchor."""
    text = _eedl_path().read_text(encoding="latin-1")
    elements = element_scattering_power(text, elements={1, 8})
    fractions = mass_fractions_from_formula({1: 2, 8: 1})  # H2O
    grid = np.geomspace(0.1, 20.0, 1024)
    scattering = material_scattering_power(elements, fractions, grid)

    analytic = AnalyticCrossSections()
    for energy in ENERGIES_MEV:
        eedl = float(np.interp(np.log(energy), np.log(grid), scattering))
        eedl += subthreshold_moller_scattering_power(MATERIALS[WATER].composition, energy, ECUT)
        anchor = analytic.scattering_power(energy, WATER, ECUT)
        ratio = eedl / anchor
        assert RATIO_LOW < ratio < RATIO_HIGH, (
            f"T/rho(water, {energy} MeV): EEDL = {eedl:.4g}, analytic = {anchor:.4g}, "
            f"ratio {ratio:.2f} outside [{RATIO_LOW}, {RATIO_HIGH}]"
        )


@pytest.mark.validation
def test_eedl_water_scattering_power_is_monotone_decreasing() -> None:
    """Scattering power falls monotonically with energy (~1/(pv)^2); a smoothness check.

    Guards the sparse-shape-grid interpolation: the pre-fix bug interpolated the final
    product across EEDL's 0.256->10 MeV angular gap and produced a non-monotone bump.
    """
    text = _eedl_path().read_text(encoding="latin-1")
    elements = element_scattering_power(text, elements={1, 8})
    fractions = mass_fractions_from_formula({1: 2, 8: 1})
    grid = np.geomspace(0.5, 20.0, 256)
    scattering = material_scattering_power(elements, fractions, grid)
    scattering += np.array(
        [
            subthreshold_moller_scattering_power(MATERIALS[WATER].composition, float(e), ECUT)
            for e in grid
        ]
    )
    assert np.all(np.diff(scattering) < 0.0), "scattering power is not monotone decreasing"


# VHEE band (EEDL / analytic) for the nuclear-plus-soft-electron total, predeclared
# 2026-12-15 before the forward tail was restored. Below 1: the analytic anchor carries
# no Mott (spin) factor, which lowers a low-Z transport moment by a few percent as
# beta -> 1 (``transport_moment_scattering_power``). Above 1 by at most ~2 %: EEDL's own
# small-angle cross section (MT 526 - 525) matches the screened-Rutherford integral to
# 1-3 % of the tail. Without the tail the ratio is 0.87 at 20 MeV and 0.70 at 200 MeV.
VHEE_RATIO_LOW, VHEE_RATIO_HIGH = 0.90, 1.02
VHEE_ENERGIES_MEV = [20.0, 50.0, 100.0, 200.0, 250.0]


@pytest.mark.validation
def test_eedl_water_scattering_power_keeps_the_forward_tail_at_vhee() -> None:
    """At 20-250 MeV the EEDL water scattering power tracks the screened-Rutherford moment.

    The forward elastic tail beyond EEDL's large-angle cutoff (1 - mu = 1e-6) carries
    a growing share of the transport moment as the screening angle narrows with
    energy: ~10 % at 20 MeV, ~30 % at 200 MeV. Dropping it made VHEE pencil beams
    ~15 % too narrow against TOPAS (docs/decisions.md, forward elastic tail, 2026-12-15).
    """
    text = _eedl_path().read_text(encoding="latin-1")
    elements = element_scattering_power(text, elements={1, 8})
    fractions = mass_fractions_from_formula({1: 2, 8: 1})
    grid = np.geomspace(10.0, 300.0, 512)
    scattering = material_scattering_power(elements, fractions, grid)

    analytic = AnalyticCrossSections()
    for energy in VHEE_ENERGIES_MEV:
        eedl = float(np.interp(np.log(energy), np.log(grid), scattering))
        eedl += subthreshold_moller_scattering_power(MATERIALS[WATER].composition, energy, ECUT)
        anchor = analytic.scattering_power(energy, WATER, ECUT)
        ratio = eedl / anchor
        assert VHEE_RATIO_LOW < ratio < VHEE_RATIO_HIGH, (
            f"T/rho(water, {energy} MeV): EEDL = {eedl:.4g}, analytic = {anchor:.4g}, "
            f"ratio {ratio:.3f} outside [{VHEE_RATIO_LOW}, {VHEE_RATIO_HIGH}]"
        )


# Angular-gap band (EEDL / analytic), predeclared 2026-12-17 before the fix was run.
# EEDL tabulates the elastic angular shape at 0.256 MeV and next at 10 MeV. At those
# two nodes its nuclear transport moment is 0.951 and 0.939 of the screened-Rutherford
# one for oxygen (1.13 and 0.93 for hydrogen, 3 % of water's nuclear moment), so the
# same band as at VHEE applies: below 1 by the Mott factor the anchor omits, at most
# ~2 % above. Interpolating <1-mu> log-log across the gap gave 1.10 at 1, 1.27 at 2,
# 1.26 at 3 and 1.14 at 6 MeV, which shortened a 6 MeV R50 by 1.3 mm against TOPAS.
GAP_RATIO_LOW, GAP_RATIO_HIGH = 0.90, 1.02
GAP_ENERGIES_MEV = [0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0]


@pytest.mark.validation
def test_eedl_water_scattering_power_tracks_screened_rutherford_across_the_angular_gap() -> None:
    """Across EEDL's 0.256 -> 10 MeV angular gap the water moment stays on the anchor.

    The moment between angular nodes is screened Rutherford's scaled to EEDL at the
    nodes (``element_scattering_power``), so it can carry no bump the nodes do not.
    """
    text = _eedl_path().read_text(encoding="latin-1")
    elements = element_scattering_power(text, elements={1, 8})
    fractions = mass_fractions_from_formula({1: 2, 8: 1})
    grid = np.geomspace(0.2, 12.0, 512)
    scattering = material_scattering_power(elements, fractions, grid)

    analytic = AnalyticCrossSections()
    for energy in GAP_ENERGIES_MEV:
        eedl = float(np.interp(np.log(energy), np.log(grid), scattering))
        eedl += subthreshold_moller_scattering_power(MATERIALS[WATER].composition, energy, ECUT)
        anchor = analytic.scattering_power(energy, WATER, ECUT)
        ratio = eedl / anchor
        assert GAP_RATIO_LOW < ratio < GAP_RATIO_HIGH, (
            f"T/rho(water, {energy} MeV): EEDL = {eedl:.4g}, analytic = {anchor:.4g}, "
            f"ratio {ratio:.3f} outside [{GAP_RATIO_LOW}, {GAP_RATIO_HIGH}]"
        )
