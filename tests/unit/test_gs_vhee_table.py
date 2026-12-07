r"""The Goudsmit-Saunderson node at VHEE screening, against exact oracles.

At VHEE energies the screening parameter is a thousand times smaller than at
clinical ones (water: 4.5e-7 at 6 MeV, 4.7e-10 at 200 MeV). Until 2026-12-07 a node
with ``Lambda`` at or above ``_SERIES_MIN_LAMBDA`` was reconstructed from the
Legendre series cut at 1024 orders, which there still carries a damping
``exp(-Lambda G_1024)`` of about 0.15 at ``Lambda = 520``: the truncated series had
a spurious wide tail, and normalizing it to the exact first moment collapsed its
core (median scaled deflection 0.0005 instead of 0.28). Below 300 the node was
built by self-convolution of 2^19 samples, which at that screening loses the
single-scattering tail beyond a few hundredths of a radian (raw first moment
0.54 to 0.62 of exact). Both are replaced there by the planar construction of
:mod:`pyradmc.data.goudsmit_saunderson`, selected per node by whether the
1024-order series is converged (docs/decisions.md, "Goudsmit-Saunderson tables at
VHEE screening, 2026-12-07").

The oracles here are independent of that construction:

- the **closed-form screened-Rutherford Legendre moments**,
  ``<P_l> = l (Q_{l-1}(z) - z Q_l(z))`` with ``z = 1 + 2 eta`` and ``Q_l`` the
  Legendre function of the second kind, evaluated in 60-digit decimal arithmetic;
- the **converged Legendre series** built from those moments, with as many orders
  as its own damping requires, condensed into exact conditional bin means;
- **explicit composition of single scatters** where the series cannot converge.
"""

from __future__ import annotations

import math
from decimal import Decimal, getcontext

import numpy as np
import pytest
from scipy.special import eval_legendre

import pyradmc.data.goudsmit_saunderson as gs
from pyradmc.data.analytic import AnalyticCrossSections
from pyradmc.data.goudsmit_saunderson import (
    first_transport_moment,
    gs_cumulative,
    gs_scaled_deflection_table,
    gs_widest_bin_tail,
    moliere_screening,
)
from pyradmc.data.materials import MATERIALS, WATER
from tests.conftest import SEED
from tests.unit.test_gs_moments import _brute_force_cosines

LAMBDA = 520.0  # elastic path count: above the series threshold of 300
CORE_FLOOR = 0.1  # median scaled deflection; about 0.3 where the node is resolved
N_U = 512
SERIES_CUTOFF = 1.0e-12  # the oracle series is summed to this damping, like production's


def closed_form_moments(eta: float, l_max: int) -> np.ndarray:
    """``G_l = 1 - <P_l>`` of the screened-Rutherford law, exactly.

    ``<P_l> = 2 eta (1 + eta) int P_l / (z - mu)^2 dmu = -4 eta (1 + eta) Q_l'(z)``,
    and ``(z^2 - 1) Q_l' = l (z Q_l - Q_{l-1})`` with ``z^2 - 1 = 4 eta (1 + eta)``.
    The forward recurrence for ``Q_l`` is unstable only once ``l`` exceeds about
    ``1 / (2 sqrt(eta))``; sixty digits leave a wide margin at every order used here.
    """
    getcontext().prec = 60
    e = Decimal(eta)
    z = 1 + 2 * e
    q_prev = ((1 + e) / e).ln() / 2
    q_curr = z * q_prev - 1
    out = np.empty(l_max + 1)
    out[0] = 0.0
    for ell in range(1, l_max + 1):
        out[ell] = float(1 - ell * (q_prev - z * q_curr))
        q_prev, q_curr = q_curr, ((2 * ell + 1) * z * q_curr - ell * q_prev) / (ell + 1)
    return out


def conditional_means(y: np.ndarray, cdf: np.ndarray, n_u: int) -> np.ndarray:
    """Mean of ``y = 1 - mu`` over each equal-probability bin of a tabulated CDF.

    Ascending in ``y``. The CDF is taken as linear in ``y`` between its nodes and
    the bin edges are found by inverse interpolation; written independently of the
    production condensation.
    """
    edges = np.linspace(0.0, 1.0, n_u + 1)
    # Within a node interval F is linear in y, so int y dF = dF (y_a + y_b) / 2.
    knots_f = np.union1d(cdf, edges)
    knots_y = np.interp(knots_f, cdf, y)
    partial = np.concatenate(
        ([0.0], np.cumsum(np.diff(knots_f) * 0.5 * (knots_y[1:] + knots_y[:-1])))
    )
    at_edges = np.interp(edges, knots_f, partial)
    return n_u * np.diff(at_edges)


def series_table(eta: float, lam: float) -> np.ndarray:
    """Unit-mean bin means, widest first, from the converged closed-form series."""
    l_max = 512
    while True:
        moments = closed_form_moments(eta, l_max)
        if math.exp(-lam * moments[-1]) < SERIES_CUTOFF:
            break
        l_max *= 2
    y = np.concatenate(([0.0], np.geomspace(1.0e-14, 2.0, 6000)))
    mu = (1.0 - y)[::-1]  # gs_cumulative takes ascending cosines
    cdf = 1.0 - gs_cumulative(lam, moments, mu)[::-1]  # P(1 - mu' < y)
    cdf[0], cdf[-1] = 0.0, 1.0
    cdf = np.maximum.accumulate(np.clip(cdf, 0.0, 1.0))
    means = conditional_means(y, cdf, N_U)[::-1]
    return means / means.mean()


def _node(energy: float, lam: float, material: int = WATER) -> tuple[float, float]:
    eta = moliere_screening(MATERIALS[material].composition, energy)
    return eta, 2.0 * lam * first_transport_moment(eta)


def _median_scaled_deflection(energy: float) -> float:
    eta = AnalyticCrossSections().elastic_screening(energy, WATER)
    theta2 = 2.0 * LAMBDA * first_transport_moment(eta)
    return float(np.median(gs_scaled_deflection_table(eta, theta2)))


def test_series_node_at_clinical_screening_has_a_core() -> None:
    """6 MeV: the series at this ``Lambda`` resolves the distribution."""
    assert _median_scaled_deflection(6.0) > CORE_FLOOR


def test_series_node_at_vhee_screening_has_a_core() -> None:
    """200 MeV: the same ``Lambda`` keeps its core (it collapsed to 0.0005 before)."""
    assert _median_scaled_deflection(200.0) > CORE_FLOOR


class TestConstructionSwitch:
    """Which construction builds a node, and that the two meet."""

    @pytest.mark.parametrize("material", range(5))  # the tissue media and air
    def test_clinical_nodes_keep_the_legacy_construction(self, material: int) -> None:
        """Every node a clinical electron (up to 25 MeV) can key is built as before.

        The bilinear lookup reads the nodes at ``floor(f)`` and ``floor(f) + 1`` in
        ``log eta``; both must be legacy nodes, whatever the step, so photon and
        clinical-electron results do not move. The tail parameter of a legacy node
        is zero, which leaves the sampler's arithmetic unchanged.
        """
        bins = 4.0
        for energy in (1.0, 6.0, 12.0, 20.0, 25.0):
            eta = moliere_screening(MATERIALS[material].composition, energy)
            ix = math.floor(math.log(eta) * bins)
            for node in (ix, ix + 1):
                eta_node = math.exp(node / bins)
                for iy in range(-111, 4, 3):  # the theta2 floor up to theta2 ~ 2.7
                    theta2 = math.exp(iy / bins)
                    assert not gs.uses_planar_construction(eta_node, theta2), (
                        f"{MATERIALS[material].name} at {energy} MeV: node ({node}, {iy})"
                    )
                    assert gs_widest_bin_tail(eta_node, theta2) == 0.0

    def test_vhee_nodes_below_convergence_use_the_planar_construction(self) -> None:
        for energy in (50.0, 100.0, 200.0, 1000.0):
            for lam in (0.01, 1.0, 30.0, 299.0, 310.0, 1040.0):
                if energy == 50.0 and lam > 700.0:  # converged there from 745 up
                    continue
                eta, theta2 = _node(energy, lam)
                assert gs.uses_planar_construction(eta, theta2), (energy, lam)
                assert gs_widest_bin_tail(eta, theta2) > 0.0, (energy, lam)

    @pytest.mark.parametrize("energy", [50.0, 100.0, 200.0, 1000.0])
    def test_the_constructions_meet_where_the_series_converges(self, energy: float) -> None:
        """Just beyond the switch both constructions are accurate, so they agree.

        Measured legacy over planar, all bins but the widest five: 2.6e-4 (50 MeV)
        to 9.8e-4 (1 GeV), the legacy build's midpoint condensation losing 0.04 to
        0.09 % of the first moment in its extreme tail plus the planar
        construction's O(<theta^2>) of 1e-4.
        """
        eta = moliere_screening(MATERIALS[WATER].composition, energy)
        g_last = gs.cached_moments(eta)[-1]
        lam_converged = max(math.log(1.0 / SERIES_CUTOFF) / g_last, gs._SERIES_MIN_LAMBDA)
        theta2_hi = 2.0 * 1.02 * lam_converged * first_transport_moment(eta)
        theta2_lo = 2.0 * 0.98 * lam_converged * first_transport_moment(eta)
        assert not gs.uses_planar_construction(eta, theta2_hi)
        assert gs.uses_planar_construction(eta, theta2_lo)
        legacy = gs_scaled_deflection_table(eta, theta2_hi)
        planar = gs._planar_table_and_tail(eta, 0.5 * theta2_hi / first_transport_moment(eta), N_U)[
            0
        ]
        np.testing.assert_allclose(legacy[5:], planar[5:], rtol=2.0e-3)


class TestShapeAgainstTheExactSeries:
    """The planar node against the converged series with closed-form moments."""

    @pytest.mark.parametrize(
        ("energy", "lam"),
        [(50.0, 310.0), (100.0, 310.0), (200.0, 310.0), (200.0, 1040.0)],
    )
    def test_bin_means_match_the_converged_series(self, energy: float, lam: float) -> None:
        """Every bin mean, to the planar approximation's O(<theta^2>).

        Measured 1.3e-5 (200 MeV, Lambda 520) to 9e-5 (eta 2e-8, Lambda 300),
        the widest bin included; the gate is 1e-3 relative.
        """
        eta, theta2 = _node(energy, lam)
        table = gs_scaled_deflection_table(eta, theta2)
        oracle = series_table(eta, lam)
        np.testing.assert_allclose(table, oracle, rtol=1.0e-3)

    @pytest.mark.parametrize("energy", [50.0, 100.0, 200.0, 1000.0])
    @pytest.mark.parametrize("lam", [3.0, 30.0])
    def test_median_matches_single_scattering_below_the_series_range(
        self, energy: float, lam: float
    ) -> None:
        """Where no series converges, explicit composition is the oracle.

        Medians of the scaled deflection: the node's (from its bin means, which
        bracket the median to within one bin) against 100 000 composed histories.
        """
        eta, theta2 = _node(energy, lam)
        table = np.sort(gs_scaled_deflection_table(eta, theta2))
        reference = 1.0 - _brute_force_cosines(lam, eta, 100_000, np.random.default_rng(SEED))
        anchor = -math.expm1(-lam * first_transport_moment(eta))
        expected = float(np.median(reference)) / anchor
        got = float(np.median(table))
        # One bin of 512 in probability, and the oracle's own sampling error.
        assert got == pytest.approx(expected, rel=0.02), (got, expected)


def _sampled_one_minus_moments(eta: float, theta2: float, ells: list[int]) -> np.ndarray:
    """``1 - <P_l>`` of the production sampler's distribution at an exact node.

    The 511 narrower bins are atoms; the widest is the sampler's truncated
    Rutherford law, integrated in ``v = ln(1 + f (e^t - 1)) / t``, where its
    integrand is smooth, with the weights normalized to one. ``1 - P_l`` is
    averaged directly: ``<P_l>`` itself is within 1e-9 of one at small ``Lambda``.
    """
    table = gs_scaled_deflection_table(eta, theta2)
    t = gs_widest_bin_tail(eta, theta2)
    anchor = -math.expm1(-0.5 * theta2)
    v = (np.arange(4000) + 0.5) / 4000
    em = math.expm1(t)
    y_tail = np.minimum(2.0, table[0] * anchor * em * np.exp(-v * t) / t)
    weight = np.exp(v * t)
    weight /= weight.sum()
    y_atoms = table[1:] * anchor

    def one_minus_p(ell: int, y: np.ndarray) -> np.ndarray:
        return y if ell == 1 else 1.0 - eval_legendre(ell, 1.0 - y)

    return np.array(
        [
            (one_minus_p(ell, y_atoms).sum() + np.dot(one_minus_p(ell, y_tail), weight)) / N_U
            for ell in ells
        ]
    )


class TestMomentsAgainstTheClosedForm:
    """``<P_l> = exp(-Lambda G_l)``: the defining Goudsmit-Saunderson result."""

    @pytest.mark.parametrize("energy", [50.0, 200.0, 1000.0])
    @pytest.mark.parametrize("lam", [1.0, 30.0, 520.0])
    def test_sampled_moments(self, energy: float, lam: float) -> None:
        """The first exactly; the second and tenth to the widest bin's law; the
        core-scale order to the planar approximation.

        ``1 - <P_1>`` is pinned by the normalization. ``1 - <P_2>`` and
        ``1 - <P_10>`` are carried by the single-scattering tail and measured
        within 1.4 % with the widest bin sampled from its truncated Rutherford law
        (an atom there, as before, gives +5 % and +20 %). At the order where
        ``<P_l>`` is 0.5, the core, the measured residual is below 1e-3 absolute.
        """
        eta, theta2 = _node(energy, lam)
        exact = closed_form_moments(eta, 70_000)
        l_core = int(np.argmin(np.abs(np.exp(-lam * exact) - 0.5)))
        ells = [1, 2, 10, l_core]
        got = _sampled_one_minus_moments(eta, theta2, ells)
        want = -np.expm1(-lam * exact[ells])
        ratio = got / want
        assert ratio[0] == pytest.approx(1.0, abs=1.0e-6)
        assert ratio[1] == pytest.approx(1.0, abs=0.02)
        assert ratio[2] == pytest.approx(1.0, abs=0.02)
        assert abs(got[3] - want[3]) < 2.0e-3


class TestGridRowsAreSane:
    """Every row a VHEE window can hand a kernel is finite, ordered and in range.

    A non-finite or out-of-range row does not crash a kernel; it turns into a NaN
    direction or a certain backscatter. Checked on the eager grid over the full
    ``<theta^2>`` range at 200 MeV and 1 GeV water screening (two columns each),
    including the floor rows where the table is all unscattered.
    """

    @pytest.mark.parametrize("energy", [200.0, 1000.0])
    def test_rows(self, energy: float, tmp_path) -> None:  # type: ignore[no-untyped-def]
        log_eta = math.log(moliere_screening(MATERIALS[WATER].composition, energy))
        grid = gs.build_gs_grid(log_eta, log_eta, 0.05, cache_dir=tmp_path)
        tables = grid.values[:, :, : grid.n_u]
        tails = grid.values[:, :, grid.n_u]
        assert np.isfinite(grid.values).all()
        assert np.all(tables >= 0.0)
        assert np.all(np.diff(tables, axis=2) <= 0.0), "rows must run widest first"
        means = tables.mean(axis=2)
        scattered = means > 0.0
        np.testing.assert_allclose(means[scattered], 1.0, rtol=1e-12)
        assert np.all(tails >= 0.0)
        # The widest-bin law in float32: e^t - 1 finite, and its widest value
        # within 180 degrees at every node (y = w0 (e^t - 1) / t * <1 - cos>). The
        # cap is set in the node's own mean, the sampler rescales by the exact
        # anchor; the two differ by the planar construction's error, measured at
        # most 3e-5 (Lambda ~ 0.003, 1 GeV), and the sampler clamps at -1 anyway.
        assert np.all(np.isfinite(np.expm1(tails.astype(np.float32))))
        bins = grid.bins_per_log
        theta2 = np.exp((grid.iy0 + np.arange(tails.shape[1])) / bins)
        anchor = -np.expm1(-0.5 * theta2)[None, :]
        spread = np.where(tails > 0.0, np.expm1(tails) / np.where(tails > 0.0, tails, 1.0), 1.0)
        assert np.all(tables[:, :, 0] * spread * anchor <= 2.0 * (1.0 + 1e-4))
