"""The tabulated set's multiple-scattering core against the analytic set's.

EEDL's elastic angular distribution is screened Rutherford times the McKinley-Feshbach
spin factor: spin removes large-angle scattering only, and lowers the transport moment
of low-Z nuclei to about 0.94-0.95 of screened Rutherford's (EEDL nodes at 10 and
21.25 MeV). The tabulated scattering power carries that lower moment. If the
Goudsmit-Saunderson table behind it keeps the spin-free shape, the lower moment is
spread over the whole distribution and the core shrinks with the tail, although spin
leaves the small angles alone. The Ross et al. (2008) thin foils showed it: the
tabulated arm's theta_1/e was about 2.8 % narrower than the analytic arm's
(docs/decisions.md, "Spin factor in the tabulated GS shape").

Deterministic, no Monte Carlo noise: the production sampler is driven with stratified
uniforms, so the median deflection is the table's own quantile.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from pyradmc import ECUT_MEV
from pyradmc.data.analytic import AnalyticCrossSections
from pyradmc.data.goudsmit_saunderson import (
    nuclear_scattering_power,
    subthreshold_moller_scattering_power,
)
from pyradmc.data.interface import PhotonProcess
from pyradmc.data.materials import MATERIALS, WATER
from pyradmc.data.tabulated.model import TabulatedData
from pyradmc.data.tabulated.source import TabulatedCrossSections

_EEDL_LIKE_NUCLEAR_RATIO = 0.94
"""EEDL's nuclear transport moment over screened Rutherford's, low-Z, 10-21 MeV.

Measured on EEDL2023's angular nodes (O 0.939 at 10 MeV and 0.946 at 21.25 MeV; H
0.935/0.942, C 0.938/0.944). A constant stands in for the compiled EEDL row so this
fast-tier test needs no EPICS library; the validation tier repeats it on the
compiled water table (``tests/validation/test_gs_tabulated_core_eedl.py``).
"""


class _Stratified:
    """A host RNG state whose ``random()`` walks the bin midpoints of ``n`` strata."""

    def __init__(self, n: int) -> None:
        self._u = iter((np.arange(n) + 0.5) / n)

    def random(self) -> float:
        return float(next(self._u))


def _tabulated_water() -> TabulatedCrossSections:
    """Water with EEDL-like nuclear scattering power and the shipped electron term."""
    composition = MATERIALS[WATER].composition
    energies = np.geomspace(0.05, 60.0, 400)
    power = np.array(
        [
            _EEDL_LIKE_NUCLEAR_RATIO * nuclear_scattering_power(composition, float(e))
            + subthreshold_moller_scattering_power(composition, float(e), ECUT_MEV)
            for e in energies
        ]
    )[None, :]
    photons = np.geomspace(0.01, 60.0, 16)
    flat = np.full((1, photons.size), 1.0e-2)
    ones = np.ones((1, energies.size))
    data = TabulatedData(
        photon_energies=photons,
        mu_over_rho={
            p: flat
            for p in (
                PhotonProcess.COMPTON,
                PhotonProcess.PHOTOELECTRIC,
                PhotonProcess.PAIR,
                PhotonProcess.RAYLEIGH,
            )
        },
        electron_energies=energies,
        restricted_stopping=2.0 * ones,
        radiative_stopping=0.01 * ones,
        moller=0.1 * ones,
        csda_range=0.5 * energies[None, :],
        scattering_power=power,
        delta_cut=ECUT_MEV,
        materials=("water",),
        provenance="synthetic, EEDL-like nuclear moment",
    )
    return TabulatedCrossSections(data)


def _median_angle(source: object, theta2: float, energy: float, n: int = 4096) -> float:
    state = _Stratified(n)
    cosines = np.array(
        [source.sample_gs_cos_theta(theta2, energy, WATER, state) for _ in range(n)]  # type: ignore[attr-defined]
    )
    return float(np.median(np.arccos(np.clip(cosines, -1.0, 1.0))))


_WIDE_CORE_DEG = 20.0
"""Median deflection above which the core band widens from 0.6 % to 1 %.

Below it the spin factor is unity to 0.3 % across the core and the band covers the
moment difference alone. In wider cores it reaches into the core itself: the exact GS
series at equal collision count reads 0.9933 for the 24-degree case (1.5 cm, 6 MeV;
``test_core_ratio_is_the_exact_series_ratio``), where the tabulated set gives 0.9922.
The 1 % band was set by the maintainer on 2026-12-18 after that reading, not before.
"""


@pytest.mark.parametrize(
    ("path_cm", "energy"),
    [(0.3, 6.0), (0.3, 15.0), (1.5, 6.0), (1.5, 15.0)],
)
def test_tabulated_core_matches_the_analytic_core(energy: float, path_cm: float) -> None:
    """Median single-step deflection, tabulated over analytic, within 0.6 % (1 % wide).

    Band declared before the fix: 0.6 %, widened to 1 % for cores wider than
    :data:`_WIDE_CORE_DEG` (see there). The two sets differ only in the nuclear
    moment (0.94 x screened Rutherford here against the spin factor's own 0.943 to
    0.952 for water at 6-15 MeV), which moves the number of collisions behind the
    core by at most about 0.8 % and the core width by half that. A spin-free shape
    scaled to the lower moment reads 2.5 to 3.5 % narrower.
    """
    analytic = AnalyticCrossSections()
    tabulated = _tabulated_water()
    rho = MATERIALS[WATER].density
    theta2_an = analytic.scattering_power(energy, WATER, ECUT_MEV) * rho * path_cm
    theta2_tab = tabulated.scattering_power(energy, WATER, ECUT_MEV) * rho * path_cm
    assert theta2_tab < theta2_an  # the fixture carries the spin-reduced moment
    analytic_median = _median_angle(analytic, theta2_an, energy)
    ratio = _median_angle(tabulated, theta2_tab, energy) / analytic_median
    band = 1.0e-2 if math.degrees(analytic_median) > _WIDE_CORE_DEG else 6.0e-3
    assert math.isclose(ratio, 1.0, abs_tol=band), f"tabulated/analytic median {ratio:.4f}"


def _series_median_angle(lam: float, moments: np.ndarray) -> float:
    """Median deflection of the Goudsmit-Saunderson Legendre series itself."""
    from pyradmc.data.goudsmit_saunderson import gs_cumulative

    mu = np.cos(np.linspace(0.0, math.pi, 100_001))[::-1]
    cdf = gs_cumulative(lam, moments, mu)
    return math.acos(float(np.interp(0.5, cdf, mu)))


@pytest.mark.parametrize(("path_cm", "energy"), [(0.3, 6.0), (0.3, 15.0), (1.5, 6.0), (1.5, 15.0)])
def test_core_ratio_is_the_exact_series_ratio(energy: float, path_cm: float) -> None:
    """The tabulated/analytic median ratio is the exact GS series' ratio, within 0.25 %.

    The oracle is the Legendre series of each arm's own law at its own collision
    count ``Lambda = <theta^2> / (2 G_1)``: screened Rutherford for the analytic
    arm, screened Rutherford times the McKinley-Feshbach factor for the tabulated
    one (:mod:`pyradmc.data.goudsmit_saunderson`, converged at these ``Lambda`` of
    2e3 to 1e4). It isolates the table machinery (grid interpolation, node
    construction) from the physics, which is the ratio itself: 0.993 to 1.000 here,
    the low end where the core is 24 degrees wide. Band set after the first reading
    (largest residual 0.11 %), at about twice it.
    """
    from pyradmc.data.goudsmit_saunderson import (
        cached_moments,
        first_transport_moment,
        law_moments,
        moliere_screening,
    )

    analytic = AnalyticCrossSections()
    tabulated = _tabulated_water()
    rho = MATERIALS[WATER].density
    theta2_an = analytic.scattering_power(energy, WATER, ECUT_MEV) * rho * path_cm
    theta2_tab = tabulated.scattering_power(energy, WATER, ECUT_MEV) * rho * path_cm
    eta = moliere_screening(MATERIALS[WATER].composition, energy)
    spin = tabulated.elastic_spin_factor(WATER).coefficients(eta)
    spin_moments = law_moments(eta, spin)
    expected = _series_median_angle(
        0.5 * theta2_tab / spin_moments[1], spin_moments
    ) / _series_median_angle(0.5 * theta2_an / first_transport_moment(eta), cached_moments(eta))
    ratio = _median_angle(tabulated, theta2_tab, energy) / _median_angle(
        analytic, theta2_an, energy
    )
    assert math.isclose(ratio, expected, abs_tol=2.5e-3), f"{ratio:.4f} vs series {expected:.4f}"


def test_the_tabulated_source_names_the_spin_law_and_the_analytic_none() -> None:
    from pyradmc.data.goudsmit_saunderson import McKinleyFeshbachLaw

    assert AnalyticCrossSections().elastic_spin_factor(WATER) is None
    law = _tabulated_water().elastic_spin_factor(WATER)
    assert law == McKinleyFeshbachLaw(MATERIALS[WATER].composition)
