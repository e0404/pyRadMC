r"""The McKinley-Feshbach spin factor behind the tabulated Goudsmit-Saunderson shape.

The single-scattering law is screened Rutherford times

.. math:: R = 1 - a s^2 + b s (1 - s), \qquad s = \sin(\theta/2),

with ``a = f beta^2`` and ``b = pi alpha f Z beta`` for one element (McKinley &
Feshbach, Phys. Rev. 74, 1759 (1948), doi:10.1103/PhysRev.74.1759); ``f`` is the
nuclear share of the screened-Rutherford strength ``Z(Z+1)``, the atomic electrons
keeping the spin-free law their moment is computed with. Every quantity is checked
here against an independent quadrature or a closed form.
"""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest
from scipy import integrate
from scipy.special import j0

import pyradmc.data.goudsmit_saunderson as gs
from pyradmc.data.materials import CORTICAL_BONE, MATERIALS, STANDARD_ATOMIC_WEIGHT, WATER

_ALPHA = 7.2973525693e-3
_ME = 0.51099895


def _beta(energy: float) -> float:
    return math.sqrt(energy * (energy + 2.0 * _ME)) / (energy + _ME)


def _one_minus_legendre(ell: int, y: float) -> float:
    """``1 - P_l(1 - y)`` by a scalar recurrence on the difference itself."""
    d_prev, d_curr = 0.0, y
    for n in range(1, ell):
        d_prev, d_curr = d_curr, ((2 * n + 1) * (y + (1.0 - y) * d_curr) - n * d_prev) / (n + 1)
    return d_curr if ell >= 1 else 0.0


def _quad_moment(eta: float, a: float, b: float, ell: int) -> float:
    """``G_l`` by adaptive quadrature in ``u = ln(y + 2 eta)``, independent of the module.

    ``dy / (y + 2 eta)^2 = du / (y + 2 eta)``: smooth over the decades of the peak.
    """
    c = 2.0 * eta

    def factor(u: float) -> tuple[float, float]:
        y = max(math.exp(u) - c, 0.0)
        s = math.sqrt(0.5 * y)
        return y, (1.0 - a * s * s + b * s * (1.0 - s)) / (y + c)

    lo, hi = math.log(c), math.log(2.0 + c)
    opts = {"limit": 400, "epsabs": 0.0, "epsrel": 1e-13}
    norm = integrate.quad(lambda u: factor(u)[1], lo, hi, **opts)[0]
    moment = integrate.quad(
        lambda u: _one_minus_legendre(ell, factor(u)[0]) * factor(u)[1], lo, hi, **opts
    )[0]
    return moment / norm


CASES = [(1.0e-4, 0.80, 0.07), (2.0e-7, 0.87, 0.155), (5.0e-10, 0.91, 0.28), (3.0e-6, 0.3, 0.05)]


class TestMoments:
    @pytest.mark.parametrize(("eta", "a", "b"), CASES)
    def test_first_moment_closed_form_matches_quadrature(
        self, eta: float, a: float, b: float
    ) -> None:
        assert gs.spin_first_transport_moment(eta, a, b) == pytest.approx(
            _quad_moment(eta, a, b, 1), rel=1e-9
        )

    @pytest.mark.parametrize(("eta", "a", "b"), CASES)
    def test_legendre_ladder_matches_quadrature(self, eta: float, a: float, b: float) -> None:
        moments = gs.spin_screened_rutherford_moments(eta, a, b, l_max=40)
        assert moments[0] == 0.0
        for ell in (1, 2, 5, 40):
            assert moments[ell] == pytest.approx(_quad_moment(eta, a, b, ell), rel=1e-8)

    @pytest.mark.parametrize("eta", [1.0e-3, 2.0e-7, 5.0e-10])
    def test_zero_coefficients_reduce_to_screened_rutherford(self, eta: float) -> None:
        assert gs.spin_first_transport_moment(eta, 0.0, 0.0) == pytest.approx(
            gs.first_transport_moment(eta), rel=1e-12
        )
        np.testing.assert_allclose(
            gs.spin_screened_rutherford_moments(eta, 0.0, 0.0, 64),
            gs.screened_rutherford_moments(eta, 64),
            rtol=1e-12,
            atol=1e-15,  # that function sums 1 - P_l as a difference of sums of ones
        )

    @pytest.mark.parametrize(("eta", "a", "b"), CASES)
    def test_normalization_is_the_mean_factor(self, eta: float, a: float, b: float) -> None:
        """``<R>`` over screened Rutherford: the spin law's total over the spin-free one."""

        def sr(y: float) -> float:
            return 1.0 / (y + 2.0 * eta) ** 2

        def srr(y: float) -> float:
            s = math.sqrt(0.5 * y)
            return (1.0 - a * s * s + b * s * (1.0 - s)) * sr(y)

        points = [2.0 * eta * 10.0**k for k in range(-2, 12) if 2.0 * eta * 10.0**k < 2.0]
        expected = (
            integrate.quad(srr, 0.0, 2.0, points=points, limit=400, epsrel=1e-12)[0]
            / integrate.quad(sr, 0.0, 2.0, points=points, limit=400, epsrel=1e-12)[0]
        )
        assert gs.spin_mean_factor(eta, a, b) == pytest.approx(expected, rel=1e-10)

    def test_spin_lowers_the_transport_moment_of_oxygen_as_eedl_does(self) -> None:
        """O at 10 MeV: the factor's moment ratio 0.944 against EEDL's 0.939 (nodes).

        Recorded, not tuned: EEDL's own ratio is pinned in the validation tier.
        """
        eta = gs.moliere_screening(((8, 1.0),), 10.0)
        beta = _beta(10.0)
        ratio = gs.spin_first_transport_moment(
            eta, beta * beta, math.pi * _ALPHA * 8 * beta
        ) / gs.first_transport_moment(eta)
        assert ratio == pytest.approx(0.9437, abs=5e-4)


class TestLaw:
    @pytest.mark.parametrize("z", [1, 6, 8, 20])
    @pytest.mark.parametrize("energy", [0.3, 2.0, 15.0, 150.0])
    def test_single_element_coefficients(self, z: int, energy: float) -> None:
        """One element: ``a = f beta^2``, ``b = pi alpha f Z beta``, ``f = Z/(Z+1)``."""
        law = gs.McKinleyFeshbachLaw(((z, 1.0),))
        eta = gs.moliere_screening(((z, 1.0),), energy)
        a, b = law.coefficients(eta)
        beta = _beta(energy)
        f = z / (z + 1.0)
        assert a == pytest.approx(f * beta * beta, rel=1e-10)
        assert b == pytest.approx(math.pi * _ALPHA * f * z * beta, rel=1e-10)

    @pytest.mark.parametrize("material", [WATER, CORTICAL_BONE])
    def test_compound_factor_is_the_strength_weighted_mixture(self, material: int) -> None:
        """Nuclei weighted ``n Z^2`` with their own spin factor, electrons ``n Z`` without.

        Under the single compound screening parameter this mixture is exactly one
        McKinley-Feshbach factor, so the law needs no further approximation.
        """
        composition = MATERIALS[material].composition
        energy = 4.0
        eta = gs.moliere_screening(composition, energy)
        a, b = gs.McKinleyFeshbachLaw(composition).coefficients(eta)
        beta = _beta(energy)
        atoms = [(z, w / STANDARD_ATOMIC_WEIGHT[z]) for z, w in composition]
        total = sum(n * z * (z + 1) for z, n in atoms)
        s = np.linspace(0.0, 1.0, 11)
        mixture = (
            sum(
                n * z * z * (1.0 - beta**2 * s**2 + math.pi * _ALPHA * z * beta * s * (1.0 - s))
                + n * z
                for z, n in atoms
            )
            / total
        )
        np.testing.assert_allclose(1.0 - a * s**2 + b * s * (1.0 - s), mixture, rtol=1e-12)

    def test_identity_follows_the_composition(self) -> None:
        water = gs.McKinleyFeshbachLaw(MATERIALS[WATER].composition)
        assert water == gs.McKinleyFeshbachLaw(MATERIALS[WATER].composition)
        bone = gs.McKinleyFeshbachLaw(MATERIALS[CORTICAL_BONE].composition)
        assert water.identity != bone.identity


class TestPlanarCorrection:
    """``C(q)``: the spin factor's change to ``1 - chi(q)`` of one planar scatter."""

    def test_q_minus_p1_against_quadrature_and_its_small_q_terms(self) -> None:
        """``q - P_1(q)``, ``P_1 = int_0^inf x^2/(1+x^2)^2 (1 - J_0(qx)) dx``.

        Where the subtraction loses nothing (q >= 1e-2) against the direct
        Gauss-Legendre quadrature of ``P_1``, rel 1e-11; below, against the
        series ``3 pi q^2/16 - 2 q^3/9 + O(q^4)`` (from ``P_1`` in modified Bessel
        and Struve functions), rel 10 q^2.
        """
        q = np.geomspace(1.0e-2, 1.0e3, 4001)
        np.testing.assert_allclose(
            gs._hankel_q_minus_p1(q), q - gs._hankel_p1_quadrature(q), rtol=1.0e-11
        )
        small = np.geomspace(1.0e-12, 1.0e-2, 41)
        leading = 3.0 * math.pi / 16.0 * small**2 - 2.0 / 9.0 * small**3
        rel = np.abs(gs._hankel_q_minus_p1(small) / leading - 1.0)
        assert np.all(rel <= 10.0 * small**2 + 1.0e-14)

    @pytest.mark.parametrize(
        ("z", "exact"),
        [
            (0.01, 0.0024999947916753473),
            (1.0, 0.24487751090279327),
            (19.5, 0.94884136494778598),
            (20.5, 0.95094061406966456),
            (30.0, 0.96678788532272981),
            (39.9, 0.97486020394611932),
            (40.1, 0.97498428211532161),
            (100.0, 0.99000776747732046),
            (1000.0, 0.99899999534608959),
        ],
    )
    def test_first_bessel_integral(self, z: float, exact: float) -> None:
        """``int_0^z (1 - J_0(u)) / u^2 du`` against 60-digit arithmetic (mpmath).

        SciPy 1.13 to 1.16 return nonsense from ``itj0y0`` above ``z = 20``, so the
        values span its branches and those of :func:`_integral_j0` (switch at 40).
        The bound is rounding: ``1 - J_0`` over ``z = 0.01``, and the Struve form's
        cancellation near 30.
        """
        got = gs._bessel_f1(np.array([z]))[0]
        assert abs(got - exact) <= 5.0e-14

    @staticmethod
    def _brute(q: float, eta: float, a: float, b: float) -> float:
        """Gauss-Legendre over the disk, panels resolving the oscillation of J0."""
        x_m = 1.0 / math.sqrt(eta)
        nodes, weights = np.polynomial.legendre.leggauss(24)
        edges = list(np.geomspace(1e-8, min(1.0, x_m), 60))
        x = edges[-1]
        while x < x_m:
            x = min(x_m, x + math.pi / q if q * x > 1.0 else 1.2 * x)
            edges.append(x)
        lo, hi = np.array([0.0, *edges[:-1]]), np.array(edges)
        xx = 0.5 * (hi - lo)[:, None] * nodes + 0.5 * (hi + lo)[:, None]
        ww = 0.5 * (hi - lo)[:, None] * weights
        s = math.sqrt(eta) * xx
        f = 2.0 * xx * (b * s - (a + b) * s * s) / (1.0 + xx * xx) ** 2 * (1.0 - j0(q * xx))
        return float((f * ww).sum())

    @pytest.mark.parametrize("eta", [3.0e-4, 1.0e-5, 1.0e-7])
    def test_matches_direct_quadrature(self, eta: float) -> None:
        """Relative error below ``eta``: the tails beyond 180 degrees enter to x^-3."""
        a, b = 0.87, 0.155
        q = np.geomspace(1e-6, 50.0, 9)
        got = gs._planar_spin_correction(q, eta, a, b)
        brute = np.array([self._brute(float(qq), eta, a, b) for qq in q])
        # Relative to the larger of the value and C's scale (it changes sign near
        # q ~ 0.1, where its two terms cancel).
        scale = np.maximum(np.abs(brute), np.abs(brute).max() * 1e-2)
        assert np.all(np.abs(got - brute) <= max(eta, 1e-9) * scale)


def _water_spin(energy: float) -> tuple[float, tuple[float, float]]:
    composition = MATERIALS[WATER].composition
    eta = gs.moliere_screening(composition, energy)
    return eta, gs.McKinleyFeshbachLaw(composition).coefficients(eta)


def _spin_series_cdf(
    eta: float, spin: tuple[float, float], lam: float, y: np.ndarray
) -> np.ndarray:
    """``P(1 - mu' < y)`` from the spin law's Legendre series, summed to convergence."""
    l_max = 512
    while True:
        moments = gs.spin_screened_rutherford_moments(eta, *spin, l_max=l_max)
        if math.exp(-lam * moments[-1]) - math.exp(-lam) < 1e-12:
            break
        l_max *= 2
        assert l_max <= 131072, "spin series did not converge"
    cdf = 1.0 - gs.gs_cumulative(lam, moments, (1.0 - y)[::-1])[::-1]
    cdf[0], cdf[-1] = math.exp(-lam), 1.0
    return np.maximum.accumulate(np.clip(cdf, 0.0, 1.0))


class TestNodes:
    """Each node construction with the spin law, against the spin law's own oracle."""

    def test_planar_single_scattering_limit(self) -> None:
        """At ``Lambda << 1``: ``P(y' > y) = Lambda e^-Lambda P_1(y' > y)``, ``P_1`` the
        spin law's exceedance by quadrature. Second order is relative ``O(Lambda)``."""
        eta, spin = _water_spin(200.0)
        a, b = spin
        lam = 1.0e-4
        y, cdf = gs._planar_cumulative(eta, lam, spin)

        def density(v: float) -> float:
            s = math.sqrt(0.5 * v)
            return (1.0 - a * s * s + b * s * (1.0 - s)) / (v + 2.0 * eta) ** 2

        norm = integrate.quad(density, 0.0, 2.0, points=[2e-9, 1e-6, 1e-3], limit=400)[0]
        probe = y[(y > 1e-7) & (y < 1.0)][::40]
        single = np.array(
            [integrate.quad(density, v, 2.0, points=[1e-3, 0.1], limit=400)[0] for v in probe]
        )
        got = 1.0 - np.interp(probe, y, cdf)
        # The measure: the disk's spin law plus the extended screened-Rutherford
        # tail beyond 180 degrees, weighted by 1 - a (R held at its value there).
        mean_r = gs.spin_mean_factor(eta, a, b)
        mass = lam * (mean_r + eta * (1.0 - a)) / mean_r
        np.testing.assert_allclose(got, lam * math.exp(-lam) * single / norm, rtol=3e-4, atol=1e-15)
        assert cdf[1] == pytest.approx(math.exp(-mass), rel=1e-6)

    @pytest.mark.parametrize("lam", [0.01, 30.0, 520.0, 5000.0])
    def test_planar_first_moment_matches_goudsmit_saunderson(self, lam: float) -> None:
        """``<1 - mu> = 1 - exp(-Lambda G_1)`` of the spin law, to the planar ``O(<theta^2>)``."""
        eta, spin = _water_spin(200.0)
        y, cdf = gs._planar_cumulative(eta, lam, spin)
        mean = float(np.sum(np.diff(cdf) * 0.5 * (y[1:] + y[:-1])))
        g1 = gs.spin_first_transport_moment(eta, *spin)
        assert mean == pytest.approx(-math.expm1(-lam * g1), rel=1e-4)

    @pytest.mark.parametrize(("energy", "lam"), [(50.0, 310.0), (200.0, 310.0), (200.0, 1040.0)])
    def test_planar_bin_means_match_the_converged_series(self, energy: float, lam: float) -> None:
        """Planar nodes (series unconverged at 1024 orders) against the converged series.

        The spin-free gate of ``test_gs_vhee_table``: 1e-3 relative, every bin.
        """
        from tests.unit.test_gs_vhee_table import conditional_means

        eta, spin = _water_spin(energy)
        theta2 = 2.0 * lam * gs.spin_first_transport_moment(eta, *spin)
        assert gs.uses_planar_construction(eta, theta2, spin)
        table = gs.gs_scaled_deflection_table(eta, theta2, spin=spin)
        y = np.concatenate(([0.0], np.geomspace(1.0e-14, 2.0, 6000)))
        cdf = _spin_series_cdf(eta, spin, lam, y)
        cdf[0] = 0.0
        means = conditional_means(y, cdf, 512)[::-1]
        np.testing.assert_allclose(table, means / means.mean(), rtol=1.0e-3)

    @pytest.mark.parametrize("material", [WATER, CORTICAL_BONE])
    @pytest.mark.parametrize("energy", [0.2, 1.0, 6.0, 20.0])
    def test_planar_boundary_quantiles_match_the_converged_series(
        self, material: int, energy: float
    ) -> None:
        """At theta2 0.03 the normalized quantiles are within the spin-free 0.5 %."""
        from tests.unit.test_gs_vhee_table import conditional_means

        composition = MATERIALS[material].composition
        eta = gs.moliere_screening(composition, energy)
        spin = gs.McKinleyFeshbachLaw(composition).coefficients(eta)
        theta2 = 0.03
        lam = 0.5 * theta2 / gs.spin_first_transport_moment(eta, *spin)
        y = np.concatenate(([0.0], np.geomspace(1e-14, 2.0, 12000)))
        cdf = _spin_series_cdf(eta, spin, lam, y)
        y, cdf = np.concatenate(([0.0], y)), np.concatenate(([0.0], cdf))
        mean = float(conditional_means(y, cdf, 512).mean())
        py, pf = gs._planar_cumulative(eta, lam, spin)
        pmean = float(np.sum(np.diff(pf) * 0.5 * (py[1:] + py[:-1])))
        q = np.array([0.5, 0.9, 0.99])
        ratio = (np.interp(q, pf, py) / pmean) / (np.interp(q, cdf, y) / mean)
        np.testing.assert_allclose(ratio, 1.0, atol=0.005, rtol=0.0)

    @pytest.mark.parametrize(("energy", "lam"), [(1.0, 299.0), (0.3, 30.0)])
    def test_composition_preserves_the_spin_moments(self, energy: float, lam: float) -> None:
        """Legacy composition (thinned scatters) against the spin law's exact ``1 - P_l``.

        The spin-free gate of ``test_gs_clinical_table``: ``l = 1`` to 1e-6 (the
        anchor), ``l = 2, 10`` to 2 %.
        """
        from tests.unit.test_gs_clinical_table import deficits

        eta, spin = _water_spin(energy)
        theta2 = 2.0 * lam * gs.spin_first_transport_moment(eta, *spin)
        if gs.uses_planar_construction(eta, theta2, spin):
            pytest.skip("planar node")
        moments = gs.spin_screened_rutherford_moments(eta, *spin, l_max=10)
        exact = -np.expm1(-lam * moments[[1, 2, 10]])
        ratio = deficits(gs.gs_node_row(eta, theta2, spin=spin), theta2) / exact
        assert ratio[0] == pytest.approx(1.0, abs=1e-6)
        np.testing.assert_allclose(ratio[1:], 1.0, atol=0.02, rtol=0.0)

    def test_thinned_single_scatters_follow_the_spin_law(self) -> None:
        """Chi-squared of 2e5 thinned single scatters against the spin law's CDF."""
        from scipy import stats

        eta, spin = 1.0e-3, (0.9, 0.3)
        rng = np.random.default_rng(20261218)
        y = 1.0 - gs._single_scatter_cosines(eta, 200_000, rng, spin)
        edges = np.concatenate(([0.0], np.geomspace(1e-4, 2.0, 30)))
        a, b = spin

        def density(v: float) -> float:
            s = math.sqrt(0.5 * v)
            return (1.0 - a * s * s + b * s * (1.0 - s)) / (v + 2.0 * eta) ** 2

        mass = np.array(
            [integrate.quad(density, lo, hi)[0] for lo, hi in itertools.pairwise(edges)]
        )
        expected = mass / mass.sum() * y.size
        observed, _ = np.histogram(y, bins=edges)
        chi2 = float(np.sum((observed - expected) ** 2 / expected))
        assert stats.chi2.sf(chi2, edges.size - 2) > 0.001
