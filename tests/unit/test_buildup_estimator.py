"""Independent function and covariance oracles for the build-up gate."""

import numpy as np
import pytest

from tests.buildup import buildup_batch_seeds, buildup_boundary_slopes, buildup_peak_difference

Z_MM = np.arange(0.25, 40.0, 0.5)


@pytest.mark.parametrize("peak", [9.5, 12.0, 14.5, 17.0])
def test_local_derivatives_recover_cubic_slopes(peak: float) -> None:
    x = Z_MM - peak
    profile = 1.0 - 0.001 * x**2 + 0.00001 * x**3
    result = buildup_boundary_slopes(Z_MM, np.tile(profile, (10, 1)))
    offset = np.array([10.0, 14.0]) - peak
    expected = -0.002 * offset + 0.00003 * offset**2
    np.testing.assert_allclose(result.mean, expected, atol=1e-12, rtol=0.0)
    assert np.max(result.sigma) < 1e-12


def test_batch_covariance_includes_shared_depth_noise() -> None:
    x = Z_MM - 12.0
    offsets = np.linspace(-1.0, 1.0, 10)
    batches = (
        1.0
        - 0.001 * x[None, :] ** 2
        + 0.002 * offsets[:, None] * x[None, :]
        + 0.2 * offsets[:, None]
    )
    result = buildup_boundary_slopes(Z_MM, batches)
    np.testing.assert_allclose(result.mean, [0.004, -0.004], atol=1e-12, rtol=0)
    expected_variance = (0.002 * offsets.std(ddof=1)) ** 2 / len(offsets)
    np.testing.assert_allclose(result.covariance, expected_variance, rtol=1e-9, atol=0)


@pytest.mark.parametrize("rise_mm", [2.0, 3.0, 4.0, 5.0])
@pytest.mark.parametrize("peak", [9.5, 12.0, 14.5])
def test_asymmetric_analytic_profiles_keep_the_physical_boundary(
    rise_mm: float, peak: float
) -> None:
    """(1-exp(-z/a))*exp(-z/b) peaks at a*log(1+b/a), independently known."""
    fall_mm = rise_mm * np.expm1(peak / rise_mm)
    profile = -np.expm1(-Z_MM / rise_mm) * np.exp(-Z_MM / fall_mm)
    result = buildup_boundary_slopes(Z_MM, np.tile(profile, (10, 1)))
    within = bool(result.mean[0] > 0.0 > result.mean[1])
    assert within == (peak == 12.0)


def test_paired_peak_bootstrap_keeps_common_noise() -> None:
    offsets = np.linspace(-1.0, 1.0, 10)
    first = np.array([1.0 - 0.001 * (Z_MM - 15.25 - o) ** 2 for o in offsets])
    second = np.array([1.0 - 0.001 * (Z_MM - 12.25 - o) ** 2 for o in offsets])
    result = buildup_peak_difference(Z_MM, first, second)
    assert result.difference_mm == pytest.approx(3.0, abs=1e-12)
    assert result.sigma_mm < 1e-12


def test_uncertainty_requires_independent_batches() -> None:
    with pytest.raises(ValueError, match="batches"):
        buildup_boundary_slopes(Z_MM, np.ones((1, Z_MM.size)))


def test_nonfinite_data_are_refused() -> None:
    values = np.ones((10, Z_MM.size))
    values[2, 20] = np.nan
    with pytest.raises(ValueError, match="finite"):
        buildup_boundary_slopes(Z_MM, values)


def test_retry_attempts_share_no_batch_streams() -> None:
    first = set(buildup_batch_seeds(20260711))
    second = set(buildup_batch_seeds(20260711 + 104729))
    assert len(first) == len(second) == 10
    assert first.isdisjoint(second)
    assert min(first) == 20260711
