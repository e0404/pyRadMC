"""The tabulated multiple-scattering core on compiled EEDL water, against the analytic core.

The fast tier pins this on a synthetic EEDL-like water
(``tests/unit/test_gs_tabulated_core.py``); here the scattering power is the compiled
EEDL one. The two sets now differ in the large-angle shape (spin, which the tabulated
set carries and the analytic set does not) and in EEDL's moment against the spin
factor's own. Neither moves the core by much where the core is narrow: before the
change the tabulated core was about 3 % narrower than the analytic one, because the
spin-free shape was scaled to the spin-reduced moment.

Band, declared before running: the median single-step deflection within 1 % of the
analytic one at 10 and 20 MeV, for 0.3 and 1.5 cm of water (cores of 3 to 16
degrees). And, as in the fast tier, the table's ratio is the exact Goudsmit-Saunderson
series' ratio within 0.25 %, which separates the table machinery from the physics.
"""

from __future__ import annotations

import math
import os
from pathlib import Path

import pytest

from pyradmc import ECUT_MEV
from pyradmc.data.analytic import AnalyticCrossSections
from pyradmc.data.goudsmit_saunderson import (
    cached_moments,
    first_transport_moment,
    law_moments,
    moliere_screening,
)
from pyradmc.data.materials import MATERIALS, WATER
from pyradmc.data.tabulated.model import TabulatedData
from pyradmc.data.tabulated.precompile import compile_water
from pyradmc.data.tabulated.source import TabulatedCrossSections
from tests.unit.test_gs_tabulated_core import _median_angle, _series_median_angle

pytestmark = pytest.mark.validation


@pytest.fixture(scope="module")
def water() -> TabulatedData:
    epdl = os.environ.get("PYRADMC_EPDL_PATH")
    eedl = os.environ.get("PYRADMC_EEDL_PATH")
    if not (epdl and Path(epdl).is_file() and eedl and Path(eedl).is_file()):
        pytest.skip("PYRADMC_EPDL_PATH / PYRADMC_EEDL_PATH not set to EPICS libraries")
    return compile_water(
        Path(epdl).read_text(encoding="latin-1"),
        Path(eedl).read_text(encoding="latin-1"),
        e_max=30.0,
    )


@pytest.mark.parametrize("energy", [10.0, 20.0])
@pytest.mark.parametrize("path_cm", [0.3, 1.5])
def test_compiled_eedl_core_matches_the_analytic_core(
    water: TabulatedData, energy: float, path_cm: float
) -> None:
    analytic = AnalyticCrossSections()
    tabulated = TabulatedCrossSections(water)
    rho = MATERIALS[WATER].density
    theta2_an = analytic.scattering_power(energy, WATER, ECUT_MEV) * rho * path_cm
    theta2_tab = tabulated.scattering_power(energy, WATER, ECUT_MEV) * rho * path_cm
    ratio = _median_angle(tabulated, theta2_tab, energy) / _median_angle(
        analytic, theta2_an, energy
    )
    assert math.isclose(ratio, 1.0, abs_tol=1.0e-2), f"tabulated/analytic median {ratio:.4f}"

    eta = moliere_screening(MATERIALS[WATER].composition, energy)
    spin_moments = law_moments(eta, tabulated.elastic_spin_factor(WATER).coefficients(eta))
    expected = _series_median_angle(
        0.5 * theta2_tab / spin_moments[1], spin_moments
    ) / _series_median_angle(0.5 * theta2_an / first_transport_moment(eta), cached_moments(eta))
    assert math.isclose(ratio, expected, abs_tol=2.5e-3), f"{ratio:.4f} vs series {expected:.4f}"
