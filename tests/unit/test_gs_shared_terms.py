r"""What the nodes of a Goudsmit-Saunderson grid share, and that sharing it changes nothing.

Every planar node of an eta column needs the same Bessel functions of ``q``, and every
spin law needs the same three integrals at a given eta: the McKinley-Feshbach factor
``R = 1 - a s^2 + b s (1 - s)`` is linear in the material's ``(a, b)``. Recomputing them per
node was most of a cold build. The counts below pin the sharing without timing it; the
others pin the values against the direct evaluation.
"""

from __future__ import annotations

import math
from collections.abc import Iterator

import numpy as np
import pytest

import pyradmc.data.goudsmit_saunderson as gs
from pyradmc.data.materials import ADIPOSE, CORTICAL_BONE, MATERIALS, WATER

# Screening at about 200, 10 and 0.5 MeV in water.
ETAS = [4.7e-10, 1.6e-7, 3.5e-5]


def _spin(material: int, eta: float) -> tuple[float, float]:
    return gs.McKinleyFeshbachLaw(MATERIALS[material].composition).coefficients(eta)


def _clear() -> None:
    for memo in (gs._planar_cache, gs._node_cache, gs._spin_moment_cache):
        memo.clear()
    gs._planar_spin_terms.cache_clear()
    gs._spin_moment_terms.cache_clear()


@pytest.fixture
def cold_memos() -> Iterator[None]:
    """Empty the in-memory tables around a test that counts evaluations."""
    _clear()
    yield
    _clear()


class TestSharedOnce:
    def test_one_bessel_evaluation_per_eta(
        self, monkeypatch: pytest.MonkeyPatch, cold_memos: None
    ) -> None:
        """Step lengths and materials at one eta reuse one evaluation."""
        calls = []
        original = gs._hankel_q_minus_p1
        monkeypatch.setattr(
            gs, "_hankel_q_minus_p1", lambda q: (calls.append(q.size), original(q))[1]
        )
        eta = ETAS[1]
        for material in (WATER, ADIPOSE, CORTICAL_BONE):
            for lam in (1.0e-3, 0.3, 20.0):
                gs._planar_table_and_tail(eta, lam, 512, _spin(material, eta))
        after_one_eta = len(calls)
        gs._planar_table_and_tail(ETAS[2], 0.3, 512, _spin(WATER, ETAS[2]))
        assert after_one_eta == 1
        assert len(calls) == 2

    def test_one_moment_quadrature_per_eta(
        self, monkeypatch: pytest.MonkeyPatch, cold_memos: None
    ) -> None:
        """A second material's Legendre moments cost no second recurrence."""
        eta = ETAS[1]
        gs.law_moments(eta, _spin(WATER, eta))
        monkeypatch.setattr(gs, "_QUADRATURE_POINTS", -1)  # a second quadrature would fail
        assert gs.law_moments(eta, _spin(CORTICAL_BONE, eta))[1] > 0.0


class TestSameValues:
    @pytest.mark.parametrize("eta", ETAS)
    @pytest.mark.parametrize("material", [WATER, CORTICAL_BONE])
    def test_planar_terms_sum_to_the_direct_correction(self, eta: float, material: int) -> None:
        a, b = _spin(material, eta)
        q, _ = gs._planar_q_grid(1 << 13)
        term_a, term_b = gs._planar_spin_terms(eta, 1 << 13)
        direct = gs._planar_spin_correction(q, eta, a, b) + gs._planar_spin_continuation(q, eta, a)
        # Relative to the terms, not to their sum, which passes through zero.
        scale = np.abs(a * term_a) + np.abs(b * term_b)
        assert np.all(np.abs(a * term_a + b * term_b - direct) <= 1.0e-12 * scale)

    @pytest.mark.parametrize("eta", ETAS)
    def test_spin_moments_match_their_closed_form(self, eta: float) -> None:
        for material in (WATER, CORTICAL_BONE):
            a, b = _spin(material, eta)
            moments = gs.spin_screened_rutherford_moments(eta, a, b, 64)
            assert moments[0] == 0.0
            assert moments[1] == pytest.approx(gs.spin_first_transport_moment(eta, a, b), rel=1e-8)
            np.testing.assert_allclose(moments, gs.law_moments(eta, (a, b))[:65], rtol=1e-13)

    @pytest.mark.parametrize("eta", ETAS)
    @pytest.mark.parametrize("lam", [1.0e-3, 0.3, 20.0, 290.0])
    def test_common_grid_is_converged(
        self, eta: float, lam: float, monkeypatch: pytest.MonkeyPatch, cold_memos: None
    ) -> None:
        """Half the grid step moves no bin mean by 3e-5 of itself.

        The step's own error is the CDF taken linear between nodes, ``0.01^2 / 6`` of a
        ``(1 - mu)^-2`` tail (1.7e-5). The bin an unscattered fraction ends in is a sliver of
        the law at its smallest angles, so bins below 1e-6 of the mean are not compared.
        """
        spin = _spin(WATER, eta)
        table = gs._planar_table_and_tail(eta, lam, 512, spin)[0]
        _clear()
        monkeypatch.setattr(gs, "_PLANAR_LOG_STEP", 0.5 * gs._PLANAR_LOG_STEP)
        gs._planar_q_grid.cache_clear()
        fine = gs._planar_table_and_tail(eta, lam, 512, spin)[0]
        gs._planar_q_grid.cache_clear()
        compared = fine > 1.0e-6
        np.testing.assert_allclose(table[compared], fine[compared], rtol=3.0e-5)

    def test_window_reaches_the_longest_steps(self) -> None:
        """The common window doubles where a node's ``beta`` needs a smaller ``q``."""
        assert gs._planar_grid_size(1.0) == 1 << 13
        for beta in (1.0, 17.0, 1.0e3, 1.0e7):
            n = gs._planar_grid_size(beta)
            q, _ = gs._planar_q_grid(n)
            assert q[0] * beta <= gs._PLANAR_Q_MIN * math.exp(gs._PLANAR_LOG_STEP)
            assert q[-1] == pytest.approx(gs._PLANAR_Q_MAX, rel=gs._PLANAR_LOG_STEP)


class TestIntegralOfJ0:
    """SciPy 1.17's ``struve(0, z)`` is NaN within 1e-6 (relative) of ``z = 25.765358``.

    Version 3 used it and hit that interval at one bone node, which stored a table of zeros:
    an electron drawing from that node did not scatter.
    """

    GAP = 25.765358254829213

    def test_matches_composite_quadrature(self) -> None:
        """Across the gap, the rest of the quadrature branch and the switch at 40."""
        from scipy.special import j0

        nodes, weights = np.polynomial.legendre.leggauss(40)
        z = np.concatenate(([self.GAP, 1.0e-2, 39.999, 40.001], np.linspace(0.5, 60.0, 120)))
        expected = np.zeros_like(z)
        for panel in range(12):
            expected += z / 24.0 * (j0(z[:, None] / 24.0 * (nodes + 1.0 + 2.0 * panel)) @ weights)
        np.testing.assert_allclose(gs._integral_j0(z), expected, rtol=0.0, atol=2.0e-14)

    def test_node_that_hit_it_has_a_table(self) -> None:
        """The argument that failed in version 3: ``q / sqrt(eta)`` at the gap."""
        eta = math.exp((5 - 68) / 4.0)
        q = np.array([self.GAP * math.sqrt(eta)])
        a, b = _spin(CORTICAL_BONE, eta)
        assert np.isfinite(gs._planar_spin_correction(q, eta, a, b)).all()

    def test_a_node_that_is_not_finite_raises(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A NaN anywhere in the transform must not become a table without scattering."""
        nan_terms = (np.full(1 << 13, np.nan), np.zeros(1 << 13))
        monkeypatch.setattr(gs, "_planar_spin_terms", lambda eta, n: nan_terms)
        with pytest.raises(FloatingPointError, match="not finite"):
            gs._planar_cumulative(1.0e-7, 0.01, _spin(WATER, 1.0e-7))
