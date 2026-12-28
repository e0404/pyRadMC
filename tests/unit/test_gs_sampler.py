r"""The Goudsmit-Saunderson sampler as the transport loop reaches it.

:mod:`tests.unit.test_gs_moments` pins the distribution's *construction*; this
module pins the *sampler* — the binned table lookup, the scaled-angle rescaling,
and the properties the transport-level (L1) comparison depends on:

- the first moment survives table binning exactly, so an L1 dose difference
  cannot be a mis-scaled deflection;
- the binned table still reproduces the exactly-built distribution, which is what
  justifies the chosen bin density rather than an eyeballed one;
- and the recorded, *expected* departure from the Gaussian hinge at small steps,
  which is the large-angle tail GS exists to add.
"""

from __future__ import annotations

import numpy as np
import pytest

from tests.conftest import SEED


def _draw(source: object, theta2: float, energy: float, material: int, n: int) -> np.ndarray:
    """``n`` deflection cosines through the public source-level sampler."""
    rng = np.random.default_rng(SEED)
    return np.array(
        [source.sample_gs_cos_theta(theta2, energy, material, rng) for _ in range(n)]  # type: ignore[attr-defined]
    )


class TestFirstMomentAnchoring:
    """The property that makes a binned table safe."""

    @pytest.mark.parametrize("theta2", [1.0e-6, 1.0e-4, 1.0e-2, 0.1])
    def test_integrated_first_moment_matches_the_request_exactly(self, theta2: float) -> None:
        r"""``<1 - cos theta>`` integrated through the sampler equals ``1 - e^{-<theta^2>/2}``.

        The anchoring is on the *first* moment because that is what
        Goudsmit-Saunderson pins exactly (``<cos> = e^{-Lambda G_1}``) and what
        the scattering power encodes; ``<theta^2>`` is tail-dominated for a
        heavy-tailed law. This must hold *despite* the lookup being binned in
        both ``eta`` and ``<theta^2>``, because the table is normalized in a
        scaled deflection and rescaled by the caller's exact value. If it ever
        fails, the L1 transport comparison stops measuring the angular model and
        starts measuring table resolution.
        """
        from pyradmc.data.analytic import AnalyticCrossSections
        from pyradmc.data.materials import WATER

        source = AnalyticCrossSections()
        measured = _integrated_deflection(source, theta2, 1.0, WATER)
        expected = -np.expm1(-0.5 * theta2)
        # Keep the existing 1e-3 deterministic allowance; the invalid noisy
        # 4-SEM term is no longer needed when every probability bin is integrated.
        assert abs(measured - expected) < 1.0e-3 * expected, (
            f"requested <1-cos>={expected:.4e}, integrated {measured:.4e}"
        )

    def test_deflection_is_forward_for_a_vanishing_step(self) -> None:
        """A zero-length step cannot deflect; the sampler must not consume the
        table (or a uniform) to say so."""
        from pyradmc.data.analytic import AnalyticCrossSections
        from pyradmc.data.materials import WATER

        rng = np.random.default_rng(SEED)
        assert AnalyticCrossSections().sample_gs_cos_theta(0.0, 1.0, WATER, rng) == 1.0

    def test_empty_legacy_build_yields_a_forward_table_not_nan(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The legacy zero-sample guard still works when no build sample scatters.

        Clinical floor nodes now use planar construction instead; isolate the
        legacy guard explicitly so a future empty raw build cannot yield NaNs.
        """
        import pyradmc.data.goudsmit_saunderson as gs

        monkeypatch.setattr(gs, "uses_planar_construction", lambda eta, theta2, spin=None: False)
        monkeypatch.setattr(
            gs, "_gs_raw_cosines", lambda eta, theta2, n_mu, spin=None: np.ones(512)
        )
        monkeypatch.setattr(gs, "_node_cache", {})
        monkeypatch.setattr(gs, "_legacy_tail_cache", {})
        row = gs.gs_node_row(1e-5, 1e-12)
        np.testing.assert_array_equal(row, np.zeros(513))

    def test_planar_floor_preserves_the_tiny_mean_without_nan(self) -> None:
        """At vanishing Lambda all scattering fits in the widest probability bin."""
        from pyradmc.data.analytic import AnalyticCrossSections
        from pyradmc.data.goudsmit_saunderson import gs_scaled_deflection_table
        from pyradmc.data.materials import WATER

        source = AnalyticCrossSections()
        eta = source.elastic_screening(1.0, WATER)
        table = gs_scaled_deflection_table(eta, 1.0e-12)
        np.testing.assert_array_equal(table, np.concatenate(([512.0], np.zeros(511))))
        assert source.sample_gs_cos_theta(1e-13, 1.0, WATER, _FixedState(0.5)) == 1.0
        widest = source.sample_gs_cos_theta(1e-13, 1.0, WATER, _FixedState(0.0))
        assert np.isfinite(widest) and 0.0 < widest < 1.0


class TestBinningFidelity:
    """The binned lookup must reproduce an exactly-built table."""

    @pytest.mark.validation
    def test_binned_table_matches_the_exact_distribution(self) -> None:
        """Chi-squared: the grid lookup vs a table built at the exact parameters.

        Runs at high build statistics, in the validation tier, because the
        residual this measures is **Monte-Carlo noise in the table build**, not a
        modelling error, and it converges away. Measured chi-squared at
        ``<theta^2> = 0.02 / 0.05`` against build samples: 73.6 / 137.3 at 2^19,
        51.3 / 71.5 at 2^21, 25.8 / 36.2 at 2^23 — the ``1/sqrt(N)`` fall of a
        noise term.

        That convergence is the load-bearing result for the whole table design.
        The two error sources are separable and neither needs a finer grid:
        *interpolation* error is removed by the bilinear lookup (which is why
        ``<theta^2>`` values landing between grid nodes already pass at the
        default statistics), and *build noise* costs only **linearly** in
        samples, where refining the two-dimensional grid would cost
        quadratically — 16 bins per log ran to ~10k tables and ~20 MB, against
        ~1.1 MB for the full grid at the shipped 4 per log.
        """
        from scipy import stats

        import pyradmc.data.goudsmit_saunderson as gs
        from pyradmc.data.analytic import AnalyticCrossSections
        from pyradmc.data.goudsmit_saunderson import gs_scaled_deflection_table
        from pyradmc.data.materials import WATER

        # Build statistics, not a physics parameter: see the docstring. The
        # default is set for interactive use of the reference backend; tables
        # shipped to a device backend are precomputed once, so they are built
        # here at the statistics the convergence above shows are needed.
        original = gs._RAW_SAMPLES
        gs._RAW_SAMPLES = 1 << 23
        gs._moment_cache.clear()

        source = AnalyticCrossSections()
        energy, theta2, n = 1.0, 0.05, 100_000

        binned = _draw(source, theta2, energy, WATER, n)

        # The same distribution, built at the exact (eta, theta2) with no binning.
        eta = source.elastic_screening(energy, WATER)
        exact_table = gs_scaled_deflection_table(eta, theta2, n_u=512)
        rng = np.random.default_rng(SEED + 1)
        w = exact_table[np.minimum((rng.random(n) * 512).astype(int), 511)]
        exact = np.maximum(-1.0, 1.0 - w * -np.expm1(-0.5 * theta2))

        edges = np.quantile(1.0 - exact, np.linspace(0.0, 1.0, 21))
        edges[0], edges[-1] = 0.0, 2.0
        obs, _ = np.histogram(1.0 - binned, bins=edges)
        exp, _ = np.histogram(1.0 - exact, bins=edges)
        keep = (obs + exp) > 20
        chi2 = float(np.sum((obs[keep] - exp[keep]) ** 2 / (obs[keep] + exp[keep])))
        p = float(stats.chi2.sf(chi2, int(keep.sum()) - 1))
        gs._RAW_SAMPLES = original
        assert p > 0.001, f"binned vs exact GS table: chi2={chi2:.1f} p={p:.2e}"


class TestGridSampler:
    """The windowed flat-grid sampler: the device backends' lookup path.

    ``sample_gs_cos_theta_grid`` is the flat-rectangle face of
    ``sample_gs_cos_theta_bilinear``: it selects the four bracketing rows from
    an eagerly built grid (:func:`pyradmc.data.goudsmit_saunderson.build_gs_grid`)
    and delegates the blend to the very same function. Pinned host-side with
    paired RNG streams and bit-equality — the two are one code path, so any
    difference is an indexing defect — and the device port inherits the
    equivalence through the single-source physics loader.
    """

    N_U = 64
    N_ETA = 4
    N_THETA2 = 5
    IX0 = -13
    IY0 = -47

    def _grid(self) -> np.ndarray:
        """Synthetic unit-mean rows, ``1 + a_ij (u - 1/2)`` with a distinct tilt
        per node, so a transposed or off-by-one lookup draws from a visibly
        different row while the anchor stays exact for every blend. Each row ends
        in its widest-bin tail parameter, distinct per node too."""
        u = (np.arange(self.N_U) + 0.5) / self.N_U
        tilt = (
            0.1
            + 0.4
            * (np.arange(self.N_ETA)[:, None] + 2.0 * np.arange(self.N_THETA2)[None, :])
            / 10.0
        )
        tables = 1.0 - tilt[..., None] * (u - 0.5)  # widest first
        return np.concatenate((tables, 3.0 * tilt[..., None]), axis=2)

    def test_grid_lookup_equals_the_bilinear_blend_of_bracketing_rows(self) -> None:
        from pyradmc.physics.gs import sample_gs_cos_theta_bilinear, sample_gs_cos_theta_grid

        values = self._grid()
        theta2 = 0.02
        fx, fy = -11.3, -44.2  # strictly inside the window, off-node in both axes
        ix = int(np.floor(fx)) - self.IX0
        iy = int(np.floor(fy)) - self.IY0
        rng_grid = np.random.default_rng(SEED)
        rng_rows = np.random.default_rng(SEED)
        for _ in range(256):
            got = sample_gs_cos_theta_grid(
                values,
                self.IX0,
                self.IY0,
                self.N_ETA,
                self.N_THETA2,
                self.N_U,
                fx,
                fy,
                theta2,
                rng_grid,
            )
            want = sample_gs_cos_theta_bilinear(
                values[ix, iy],
                values[ix + 1, iy],
                values[ix, iy + 1],
                values[ix + 1, iy + 1],
                fx - np.floor(fx),
                fy - np.floor(fy),
                self.N_U,
                theta2,
                rng_rows,
            )
            assert got == want

    def test_out_of_window_keys_clamp_to_the_edge_nodes(self) -> None:
        """A key past the window edge lands on the edge pair with saturated weight.

        A correctly derived window never produces one (test_gs_grid pins the
        coverage), so the clamp only guards float dust at the edges — but it
        must degrade to the nearest edge node, never index out of bounds, and
        the anchor survives because clamping moves only the *shape*.
        """
        from pyradmc.physics.gs import sample_gs_cos_theta_bilinear, sample_gs_cos_theta_grid

        values = self._grid()
        theta2 = 0.05
        fx = self.IX0 - 3.7  # far below the first eta column
        fy = self.IY0 + self.N_THETA2 + 2.9  # far above the last theta2 row
        ey = self.N_THETA2 - 2
        rng_grid = np.random.default_rng(SEED)
        rng_rows = np.random.default_rng(SEED)
        for _ in range(256):
            got = sample_gs_cos_theta_grid(
                values,
                self.IX0,
                self.IY0,
                self.N_ETA,
                self.N_THETA2,
                self.N_U,
                fx,
                fy,
                theta2,
                rng_grid,
            )
            want = sample_gs_cos_theta_bilinear(
                values[0, ey],
                values[1, ey],
                values[0, ey + 1],
                values[1, ey + 1],
                0.0,
                1.0,
                self.N_U,
                theta2,
                rng_rows,
            )
            assert got == want


class _CountingState:
    """Host RNG state that counts its draws; ``uniform(state)`` calls ``random()``."""

    def __init__(self, seed: int) -> None:
        self._rng = np.random.default_rng(seed)
        self.draws = 0

    def random(self) -> float:
        self.draws += 1
        return float(self._rng.random())


class TestStreamParity:
    """Both angular models consume exactly one uniform per hinge.

    This is the contract every paired GS-vs-Gaussian comparison leans on: with
    identical consumption the random streams never shift between the models, so
    a transport difference is the angular law and nothing else. It holds for
    every ``mean_square_angle > 0``, which every real substep satisfies
    (``T rho s`` with ``s`` at least the boundary nudge); the zero-step early
    return is reachable only through the public sampler API, never transport.
    """

    def test_gaussian_hinge_consumes_exactly_one_uniform(self) -> None:
        from pyradmc.physics.msc import sample_hinge_cos_theta

        state = _CountingState(SEED)
        sample_hinge_cos_theta(0.02, state)
        assert state.draws == 1

    def test_gs_source_sampler_consumes_exactly_one_uniform(self) -> None:
        from pyradmc.data.analytic import AnalyticCrossSections
        from pyradmc.data.materials import WATER

        source = AnalyticCrossSections()
        state = _CountingState(SEED)
        source.sample_gs_cos_theta(0.02, 1.0, WATER, state)
        assert state.draws == 1

    def test_gs_grid_sampler_consumes_exactly_one_uniform(self) -> None:
        from pyradmc.physics.gs import sample_gs_cos_theta_grid

        values = TestGridSampler()._grid()
        state = _CountingState(SEED)
        sample_gs_cos_theta_grid(
            values,
            TestGridSampler.IX0,
            TestGridSampler.IY0,
            TestGridSampler.N_ETA,
            TestGridSampler.N_THETA2,
            TestGridSampler.N_U,
            -11.3,
            -44.2,
            0.02,
            state,
        )
        assert state.draws == 1


class TestDepartureFromTheGaussianHinge:
    """What L1 is expected to measure, quantified before transport runs."""

    def test_gs_adds_a_large_angle_tail_at_matched_second_moment(self) -> None:
        r"""At identical ``<theta^2>``, GS puts more probability at wide angles.

        The two samplers agree in the first moment *by construction*, so this
        records the difference that remains — the physical content of the change.
        It is deliberately an inequality, not a tolerance: the tail is the
        improvement being bought, and pinning its direction stops a later
        transport difference from being misread as a defect.
        """
        from pyradmc.data.analytic import AnalyticCrossSections
        from pyradmc.data.materials import WATER
        from pyradmc.physics.msc import sample_hinge_cos_theta

        source = AnalyticCrossSections()
        theta2, n = 0.05, 200_000

        gs = _draw(source, theta2, 1.0, WATER, n)
        rng = np.random.default_rng(SEED)
        hinge = np.array([sample_hinge_cos_theta(theta2, rng) for _ in range(n)])

        # Wide angle: beyond three times the rms deflection.
        wide = np.cos(3.0 * np.sqrt(theta2))
        gs_tail = float(np.mean(gs < wide))
        hinge_tail = float(np.mean(hinge < wide))
        assert gs_tail > hinge_tail, (
            f"GS wide-angle fraction {gs_tail:.5f} is not above the Gaussian hinge's "
            f"{hinge_tail:.5f} at matched <theta^2>={theta2}"
        )

    @pytest.mark.parametrize("theta2", [1.0e-4, 1.0e-3, 1.0e-2, 0.1])
    def test_first_moments_have_the_expected_small_angle_difference(self, theta2: float) -> None:
        """GS has mean 1-exp(-theta2/2); the Gaussian's is sqrt(theta2)*Dawson(sqrt(theta2)/2).

        Their difference starts at theta2**2/24, so they agree only to leading
        order. Compare the Gaussian sample with its own analytic mean, with the
        existing four-SEM bound, and bound the model difference deterministically.
        The clamp at pi changes that mean by at most 2*exp(-pi**2/theta2),
        below 3e-43 at the largest theta2 here.
        A 100-seed scan found zero four-SEM rejections at each step and empirical
        sigma/RMS reported sigma 0.923; no retries are applied.
        """
        from scipy.special import dawsn

        from pyradmc.data.analytic import AnalyticCrossSections
        from pyradmc.data.materials import WATER
        from pyradmc.physics.msc import sample_hinge_cos_theta

        source = AnalyticCrossSections()
        n = 50_000

        a = _integrated_deflection(source, theta2, 1.0, WATER)
        rng = np.random.default_rng(SEED)
        hinge = 1.0 - np.array([sample_hinge_cos_theta(theta2, rng) for _ in range(n)])
        expected = float(np.sqrt(theta2) * dawsn(np.sqrt(theta2) / 2.0))
        assert 0.0 <= expected - a <= theta2**2 / 24.0

        b = float(np.mean(hinge))
        sem = np.std(hinge) / np.sqrt(n)
        assert abs(b - expected) < 4.0 * sem, (
            f"Gaussian <1-cos> at {theta2}: sampled {b:.5e}, analytic {expected:.5e}"
        )


class _FixedState:
    """Host RNG state returning one prescribed uniform."""

    def __init__(self, value: float) -> None:
        self.value = value

    def random(self) -> float:
        return self.value


class TestWidestBinTail:
    """The widest bin with a positive tail fit is a continuous truncated Rutherford law.

    A single atom of probability ``1/n_u`` cannot stand for a single-scattering
    tail that at VHEE screening carries 40 percent of ``<1 - cos>`` above the
    ``1 - 1/512`` quantile: composed over many short steps it acts as an extra
    core width (docs/decisions.md, 2026-12-07). The row's last entry ``t`` sets
    the law; ``t = 0`` (a node without a positive tail edge) leaves the atom and its arithmetic
    untouched.
    """

    N_U = 8

    def _row(self, t: float) -> np.ndarray:
        table = np.array([4.0, 1.5, 1.0, 0.6, 0.4, 0.3, 0.15, 0.05])
        return np.concatenate((table / table.mean(), [t]))

    def test_zero_parameter_is_the_atom_sampler(self) -> None:
        """Bit-equal to ``1 - w e`` with the blended atom, at every uniform."""
        import math

        from pyradmc.physics.gs import sample_gs_cos_theta_bilinear

        rows = [np.concatenate((self._row(0.0)[:-1] ** p, [0.0])) for p in (1.0, 0.9, 1.1, 1.2)]
        theta2, tx, ty = 3.0e-4, 0.3, 0.7
        anchor = -math.expm1(-0.5 * theta2)
        for u in np.linspace(0.0, 0.999999, 4001):
            index = min(int(u * self.N_U), self.N_U - 1)
            w_lo = float(rows[0][index]) * (1.0 - tx) + float(rows[1][index]) * tx
            w_hi = float(rows[2][index]) * (1.0 - tx) + float(rows[3][index]) * tx
            w = w_lo * (1.0 - ty) + w_hi * ty
            want = max(-1.0, 1.0 - w * anchor)
            got = sample_gs_cos_theta_bilinear(*rows, tx, ty, self.N_U, theta2, _FixedState(u))
            assert got == want

    @pytest.mark.parametrize("t", [0.5, 6.0, 14.0])
    def test_widest_bin_keeps_its_mean_and_spans_e_to_the_t(self, t: float) -> None:
        """Integrated over the bin's uniforms the mean is the stored atom's, so the
        anchor stays exact; the widest and narrowest values are ``e^t`` apart."""
        import math

        from pyradmc.physics.gs import sample_gs_cos_theta_bilinear

        row = self._row(t)
        theta2 = 1.0e-6
        anchor = -math.expm1(-0.5 * theta2)
        # Uniforms inside bin 0, mapped so the integrand is smooth: f = (e^{v t}-1)/(e^t-1).
        v = (np.arange(20000) + 0.5) / 20000
        f = np.expm1(v * t) / math.expm1(t)
        weight = t * np.exp(v * t) / math.expm1(t) / v.size
        y = np.array(
            [
                1.0
                - sample_gs_cos_theta_bilinear(
                    row, row, row, row, 0.0, 0.0, self.N_U, theta2, _FixedState(fi / self.N_U)
                )
                for fi in f
            ]
        )
        assert float(np.dot(y, weight)) == pytest.approx(row[0] * anchor, rel=1e-6)
        widest = 1.0 - sample_gs_cos_theta_bilinear(
            row, row, row, row, 0.0, 0.0, self.N_U, theta2, _FixedState(0.0)
        )
        narrowest = 1.0 - sample_gs_cos_theta_bilinear(
            row, row, row, row, 0.0, 0.0, self.N_U, theta2, _FixedState((1.0 - 1e-12) / self.N_U)
        )
        assert widest / narrowest == pytest.approx(math.exp(t), rel=1e-6)

    def test_other_bins_are_unaffected(self) -> None:
        from pyradmc.physics.gs import sample_gs_cos_theta_bilinear

        theta2 = 1.0e-6
        for u in (0.2, 0.5, 0.99):
            a = sample_gs_cos_theta_bilinear(
                *[self._row(9.0)] * 4, 0.0, 0.0, self.N_U, theta2, _FixedState(u)
            )
            b = sample_gs_cos_theta_bilinear(
                *[self._row(0.0)] * 4, 0.0, 0.0, self.N_U, theta2, _FixedState(u)
            )
            assert a == b


def _integrated_deflection(source: object, theta2: float, energy: float, material: int) -> float:
    """Integrate the public sampler over its bins and the continuous tail.

    The old self-normalized Monte Carlo mean gate is invalid for this heavy
    tail: 100 fixed seeds rejected 23/100 at theta2=1e-6 and 6/100 at 1e-4
    (50000 draws, four SEM), although the exact first moment is correct.
    Integrate each atom and use log-coordinate quadrature in the widest bin;
    no seed, history count or tolerance is changed to hide a failure.
    """
    import math

    from pyradmc.data.goudsmit_saunderson import gs_grid_nodes
    from pyradmc.data.interface import _GS_BINS_PER_LOG, _GS_TABLE_NODES, _GS_THETA2_MIN

    eta = source.elastic_screening(energy, material)  # type: ignore[attr-defined]
    fx = math.log(eta) * _GS_BINS_PER_LOG
    fy = math.log(max(theta2, _GS_THETA2_MIN)) * _GS_BINS_PER_LOG
    ix, iy = math.floor(fx), math.floor(fy)
    tx, ty = fx - ix, fy - iy
    rows = gs_grid_nodes(ix, iy)
    t = (rows[0][-1] * (1 - tx) + rows[1][-1] * tx) * (1 - ty)
    t += (rows[2][-1] * (1 - tx) + rows[3][-1] * tx) * ty
    n = _GS_TABLE_NODES

    def draw(u: float) -> float:
        return 1.0 - source.sample_gs_cos_theta(  # type: ignore[attr-defined,no-any-return]
            theta2, energy, material, _FixedState(u)
        )

    atoms = sum(draw((i + 0.5) / n) for i in range(1, n))
    if t <= 0.0:
        tail = draw(0.5 / n)
    else:
        q, w = np.polynomial.legendre.leggauss(128)
        v = (q + 1.0) / 2.0
        em = math.expm1(t)
        uniforms = np.expm1(v * t) / em / n
        weight = w * 0.5 * t * np.exp(v * t) / em
        tail = float(np.dot([draw(float(u)) for u in uniforms], weight))
    return (atoms + tail) / n
