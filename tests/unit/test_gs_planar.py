r"""The planar Goudsmit-Saunderson construction's numerical pieces, each against
an exact result.

The construction (``pyradmc.data.goudsmit_saunderson``) composes screened-
Rutherford scatters as tangent-plane vectors, so the deflection's distribution is
a Hankel transform of ``exp(-Lambda (1 - chi(q)))`` with ``chi(q) = q K_1(q)``.
Its pieces are checked here separately: the cancellation-free ``1 - chi``, the
logarithmic-FFT Hankel transform against closed-form transform pairs, the
single-scattering limit of the resulting distribution, the exact condensation into
conditional bin means, and the truncated-Rutherford law of the widest bin.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.special import k1

import pyradmc.data.goudsmit_saunderson as gs


class TestOneMinusChi:
    def test_matches_scipy_where_there_is_no_cancellation(self) -> None:
        q = np.geomspace(0.05, 50.0, 200)
        np.testing.assert_allclose(gs._one_minus_unit_chi(q), 1.0 - q * k1(q), rtol=1e-13)

    def test_small_argument_limit(self) -> None:
        """``1 - q K_1(q) = (q^2/4)(1 - 2 gamma - 2 ln(q/2)) + O(q^4 ln q)``."""
        q = np.geomspace(1e-12, 1e-4, 20)
        leading = 0.25 * q * q * (1.0 - 2.0 * np.euler_gamma - 2.0 * np.log(0.5 * q))
        np.testing.assert_allclose(gs._one_minus_unit_chi(q), leading, rtol=1e-7)


class TestHankelTransform:
    """``T[h](x) = int_0^inf x J_1(q x) h(q) dq`` against closed-form pairs."""

    def test_screened_rutherford_pair(self) -> None:
        """``chi(b q)`` transforms to the single-scatter CDF ``x^2 / (x^2 + b^2)``.

        The difference of two widths carries the ``q^2 ln q`` singularity whose
        transform is the ``1 / x^2`` tail the construction must get right.
        """
        b1, b2 = 3.0, 40.0

        def h(q: np.ndarray) -> np.ndarray:
            return gs._one_minus_unit_chi(b1 * q) - gs._one_minus_unit_chi(b2 * q)

        x, t = gs._hankel_exceedance_transform(h, math.log(1e-14), math.log(1e3), 1 << 15)
        exact = 1.0 / (1.0 + (x / b1) ** 2) - 1.0 / (1.0 + (x / b2) ** 2)
        inside = (x > 1e-3) & (x < 1e10)
        assert np.max(np.abs(t - exact)[inside]) < 1e-13
        far = (x > 1e3) & (x < 1e5)
        np.testing.assert_allclose(t[far], exact[far], rtol=1e-8)

    def test_gaussian_pair(self) -> None:
        s1, s2 = 0.3, 20.0

        def h(q: np.ndarray) -> np.ndarray:
            return np.exp(-s1 * q * q) - np.exp(-s2 * q * q)

        x, t = gs._hankel_exceedance_transform(h, math.log(1e-10), math.log(1e3), 1 << 15)
        exact = np.exp(-x * x / (4 * s2)) - np.exp(-x * x / (4 * s1))
        inside = (x > 1e-4) & (x < 1e4)
        assert np.max(np.abs(t - exact)[inside]) < 1e-13


class TestPlanarCumulative:
    def test_single_scattering_limit(self) -> None:
        """At ``Lambda << 1``: ``P(y' > y) = Lambda e^-Lambda P_1(y' > y) + O(Lambda^2)``.

        ``P_1`` is the screened-Rutherford exceedance, exact in ``y = 1 - mu``:
        ``(1 + eta) (2 eta / (y + 2 eta) - eta / (1 + eta))``. The second-order
        term is relative ``O(Lambda)`` (measured 1.1e-4); below an exceedance of
        about 1e-12 the transform's absolute floor of 1e-15 takes over.
        """
        eta, lam = 4.7e-10, 1.0e-4
        y, cdf = gs._planar_cumulative(eta, lam)
        probe = (y > 1e-8) & (y < 1.0)
        single = (1.0 + eta) * (2.0 * eta / (y[probe] + 2.0 * eta) - eta / (1.0 + eta))
        np.testing.assert_allclose(
            1.0 - cdf[probe], lam * math.exp(-lam) * single, rtol=2e-4, atol=1e-15
        )
        assert cdf[1] == pytest.approx(math.exp(-lam * (1.0 + eta)), rel=1e-6)  # the delta

    def test_first_moment_matches_goudsmit_saunderson(self) -> None:
        """``<1 - mu> = 1 - exp(-Lambda G_1)`` to the planar approximation's
        ``O(<theta^2>)``: measured 7e-6 at ``Lambda`` of 0.01 to 5e-5 at 5000."""
        eta = 4.7e-10
        g1 = gs.first_transport_moment(eta)
        for lam in (0.01, 1.0, 30.0, 520.0, 5000.0):
            y, cdf = gs._planar_cumulative(eta, lam)
            mean = float(np.sum(np.diff(cdf) * 0.5 * (y[1:] + y[:-1])))
            assert mean == pytest.approx(-math.expm1(-lam * g1), rel=1e-4), lam


class TestConditionalBinMeans:
    def test_uniform_distribution(self) -> None:
        y = np.array([0.0, 2.0])
        cdf = np.array([0.0, 1.0])
        means = gs._conditional_bin_means(y, cdf, 8)
        np.testing.assert_allclose(means, (np.arange(8) + 0.5) / 8 * 2.0, rtol=1e-14)

    def test_a_delta_and_a_piecewise_density_preserve_the_mean(self) -> None:
        """A point mass at ``y = 0`` gives zero bins; the total mean is exact."""
        y = np.array([0.0, 0.0, 0.5, 1.0, 2.0])
        cdf = np.array([0.0, 0.3, 0.6, 0.95, 1.0])
        means = gs._conditional_bin_means(y, cdf, 10)
        exact = 0.3 * 0.25 + 0.35 * 0.75 + 0.05 * 1.5
        assert means.mean() == pytest.approx(exact, rel=1e-14)
        np.testing.assert_array_equal(means[:3], 0.0)


class TestWidestBinTail:
    def test_law_has_unit_mean_and_the_requested_range(self) -> None:
        """``tau(f) = (e^t - 1) / (t (1 + f (e^t - 1)))``: mean 1, max/min ``e^t``."""
        for t in (1e-6, 0.5, 5.0, 15.0):
            em = math.expm1(t)
            v = (np.arange(20000) + 0.5) / 20000  # f = (e^{v t} - 1) / (e^t - 1)
            tau = em * np.exp(-v * t) / t
            weight = t * np.exp(v * t) / em / v.size
            assert float(np.dot(tau, weight)) == pytest.approx(1.0, rel=1e-8)
            assert (em / t) / (em / (t * math.exp(t))) == pytest.approx(math.exp(t))

    def test_parameter_reproduces_bin_mean_and_lower_edge(self) -> None:
        """The law on ``[a, a e^t]`` has mean ``a t e^t / (e^t - 1)``; solving it
        for the bin's mean and lower edge returns that ``t``."""
        for t in (0.3, 4.0, 12.0):
            mean = t * math.exp(t) / math.expm1(t)
            got = gs._widest_bin_tail_parameter(mean, 1.0, math.inf)
            assert got == pytest.approx(t, rel=1e-10)

    def test_parameter_is_capped_at_backscatter(self) -> None:
        """The law's widest value ``mean (e^t - 1) / t`` never passes ``y_max``."""
        got = gs._widest_bin_tail_parameter(50.0, 1.0, 400.0)
        assert 50.0 * math.expm1(got) / got == pytest.approx(400.0, rel=1e-10)

    def test_no_spread_gives_zero(self) -> None:
        assert gs._widest_bin_tail_parameter(1.0, 1.0, math.inf) == 0.0
        assert gs._widest_bin_tail_parameter(0.0, 0.0, math.inf) == 0.0
