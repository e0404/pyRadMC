"""The pre-declared retry of a calibrated statistical test, and the block Hotelling oracle.

AGENTS.md section 2.4: a test whose per-run false-alarm rate was measured may be
given a fixed number of attempts at seeds declared in advance; it fails only if
every attempt fails. Checked here with a fake check that fails with a known
probability: the effective rate is the per-run rate to the power of the attempts,
the seeds are the declared ones, a retry is never silent, and a first-attempt pass
is a single run. The unequal-covariance Hotelling oracle the bath comparison uses is
checked for its nominal false-alarm rate on Gaussian batches.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from scipy import stats

from tests.conftest import (
    RETRY_SEED_STRIDE,
    SEED,
    RetryPlan,
    StatisticalRetryWarning,
    assert_hotelling_consistent_batched,
    attempts_for_target,
    calibrated_retry,
    hotelling_unequal_covariance,
    run_calibrated,
)


def _fails_with(probability: float):
    """A fake statistical check: fails with ``probability``, a pure function of the seed."""
    calls: list[int] = []

    def check(seed: int) -> None:
        calls.append(seed)
        u = np.random.default_rng(seed).random()
        assert u >= probability, f"statistic u={u:.4f}, p={u:.4f} < alpha={probability}"

    return check, calls


class TestPlan:
    def test_seeds_are_declared_in_advance(self) -> None:
        plan = RetryPlan.with_retries(2, 0.01)
        assert plan.seeds == (SEED, SEED + RETRY_SEED_STRIDE, SEED + 2 * RETRY_SEED_STRIDE)
        assert plan.attempts == 3
        assert plan.effective_rate == pytest.approx(1e-6)

    @pytest.mark.parametrize(
        "rate, target, attempts",
        [(0.01, 1e-6, 3), (0.0133, 1e-6, 4), (0.05, 1e-6, 5), (0.5, 0.5, 1)],
    )
    def test_attempts_follow_from_the_measured_rate(
        self, rate: float, target: float, attempts: int
    ) -> None:
        assert attempts_for_target(rate, target) == attempts
        plan = RetryPlan.for_target(rate, target, base_seed=7)
        assert plan.attempts == attempts
        assert plan.seeds[0] == 7
        assert plan.effective_rate <= target * (1 + 1e-9)

    def test_refuses_a_rate_that_is_not_a_probability(self) -> None:
        with pytest.raises(ValueError, match="per-run"):
            attempts_for_target(0.0, 1e-6)
        with pytest.raises(ValueError, match="retries"):
            RetryPlan.with_retries(-1, 0.01)


class TestRunner:
    def test_a_first_pass_is_a_single_run(self) -> None:
        check, calls = _fails_with(0.0)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            passed = run_calibrated(check, RetryPlan.with_retries(3, 0.01), "fake")
        assert calls == [SEED]
        assert passed == SEED
        assert not caught

    def test_a_retry_is_never_silent(self) -> None:
        # Find a base seed whose first attempt fails and second passes.
        base = next(
            s
            for s in range(1000)
            if np.random.default_rng(s).random() < 0.5
            and np.random.default_rng(s + RETRY_SEED_STRIDE).random() >= 0.5
        )
        check, calls = _fails_with(0.5)
        plan = RetryPlan.with_retries(2, 0.5, base_seed=base)
        with pytest.warns(StatisticalRetryWarning) as record:
            passed = run_calibrated(check, plan, "fake_test")
        assert calls == [base, base + RETRY_SEED_STRIDE]
        assert passed == base + RETRY_SEED_STRIDE
        (warning,) = record
        message = str(warning.message)
        assert "fake_test" in message
        assert f"seed {base}" in message
        assert "p=" in message
        assert f"retrying at seed {base + RETRY_SEED_STRIDE}" in message

    def test_a_final_failure_reports_every_attempt(self) -> None:
        check, calls = _fails_with(1.0)
        plan = RetryPlan.with_retries(2, 0.01)
        with pytest.warns(StatisticalRetryWarning), pytest.raises(AssertionError) as failure:
            run_calibrated(check, plan, "fake_test")
        assert calls == list(plan.seeds)
        text = str(failure.value)
        assert "all 3 pre-declared attempts failed" in text
        for seed in plan.seeds:
            assert f"seed {seed}:" in text

    def test_the_effective_rate_is_the_power_of_the_per_run_rate(self) -> None:
        """20 000 plans of three attempts at a per-run rate of 0.3: 0.027 fail."""
        rate, attempts, n = 0.3, 3, 20_000
        failures = 0
        for k in range(n):
            check, _ = _fails_with(rate)
            plan = RetryPlan.with_retries(attempts - 1, rate, base_seed=1_000_003 * (k + 1))
            # Recorded, not shown: the runner itself always emits its warnings.
            with warnings.catch_warnings(record=True):
                try:
                    run_calibrated(check, plan, "fake")
                except AssertionError:
                    failures += 1
        expected = rate**attempts
        p_value = stats.binomtest(failures, n, expected).pvalue
        assert p_value > 0.001, f"{failures}/{n} failed, expected {expected * n:.0f}"


class TestDecorator:
    def test_hides_the_seed_and_carries_the_plan(self) -> None:
        seen: list[int] = []

        @calibrated_retry(per_run_rate=0.01, target_rate=1e-6)
        def fake(x: int, attempt_seed: int) -> None:
            seen.append(attempt_seed)
            assert x == 3

        fake(3)
        assert seen == [SEED]
        assert "attempt_seed" not in str(fake.__signature__)
        assert fake.retry_plan.attempts == 3
        assert [m.name for m in fake.pytestmark] == ["calibrated_retry"]

    def test_needs_exactly_one_of_target_and_retries(self) -> None:
        with pytest.raises(ValueError, match="exactly one"):
            calibrated_retry(per_run_rate=0.01)
        with pytest.raises(ValueError, match="exactly one"):
            calibrated_retry(per_run_rate=0.01, target_rate=1e-6, retries=2)


class TestHotelling:
    def test_nominal_false_alarms_with_unequal_covariances(self) -> None:
        """Gaussian batches, 8 quantities, 64 batches a side, covariances unequal by 10x."""
        rng = np.random.default_rng(SEED)
        p, n, trials, alpha = 8, 64, 4000, 0.01
        mix = rng.normal(size=(p, p))
        cov_a = mix @ mix.T + p * np.eye(p)
        cov_b = 0.1 * np.diag(np.arange(1.0, p + 1.0))
        chol_a, chol_b = np.linalg.cholesky(cov_a), np.linalg.cholesky(cov_b)
        p_values = np.array(
            [
                hotelling_unequal_covariance(
                    rng.normal(size=(n, p)) @ chol_a.T, rng.normal(size=(n, p)) @ chol_b.T
                )[2]
                for _ in range(trials)
            ]
        )
        failures = int(np.count_nonzero(p_values < alpha))
        assert stats.binomtest(failures, trials, alpha).pvalue > 0.001, failures
        assert stats.kstest(p_values, "uniform").pvalue > 0.001

    def test_detects_a_shift_and_reports_it(self) -> None:
        rng = np.random.default_rng(SEED)
        a = rng.normal(size=(64, 8))
        b = rng.normal(size=(64, 8)) + 1.0
        with pytest.raises(AssertionError, match=r"Hotelling T\^2=.*p=.*< alpha=0.01"):
            assert_hotelling_consistent_batched(a, b)

    def test_needs_more_batches_than_quantities(self) -> None:
        with pytest.raises(ValueError, match="more batches"):
            hotelling_unequal_covariance(np.zeros((8, 8)), np.zeros((64, 8)))
