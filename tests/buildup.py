"""Test-only build-up measurements; no transport or scoring code uses these.

For a locally unimodal depth-dose curve, a positive slope at the lower depth
bound and a negative slope at the upper bound bracket its maximum. The named
statistical approximation is a Gaussian-weighted local cubic with bandwidth
2 mm at each bound. Approximation bias and detection power require calibration;
this is not a general peak-finding or multi-peak acceptance test.

Slope estimates are linear in each independent batch profile. Their covariance
therefore includes every correlation between depths. Relative peak ordering
retains the original five-bin smoothed argmax and reports paired whole-batch
bootstrap uncertainty; no uncertainty allowance widens the physical bounds.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class BoundarySlopes:
    mean: np.ndarray
    covariance: np.ndarray

    @property
    def sigma(self) -> np.ndarray:
        return np.sqrt(np.diag(self.covariance))


@dataclass(frozen=True)
class PeakDifference:
    first_mm: float
    second_mm: float
    sigma_mm: float

    @property
    def difference_mm(self) -> float:
        return self.first_mm - self.second_mm


def _profiles(z_mm: np.ndarray, batch_profiles: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    z = np.asarray(z_mm, dtype=float)
    batches = np.asarray(batch_profiles, dtype=float)
    if batches.ndim != 2 or batches.shape[0] < 2:
        raise ValueError("at least two independent batches are required")
    if z.ndim != 1 or batches.shape[1] != z.size:
        raise ValueError("profile and depth dimensions disagree")
    if not np.all(np.isfinite(z)) or not np.all(np.isfinite(batches)):
        raise ValueError("depths and profiles must be finite")
    if not np.all(np.diff(z) > 0.0):
        raise ValueError("depths must increase strictly")
    return z, batches


def buildup_boundary_slopes(
    z_mm: np.ndarray,
    batch_profiles: np.ndarray,
    limits_mm: tuple[float, float] = (10.0, 14.0),
) -> BoundarySlopes:
    """Local slopes and covariance of their mean, from independent batches.

    At each bound z_b, minimize sum(exp(-x**2/2) * (D - sum(c_k*x**k))**2),
    with x=(z-z_b)/h and h=2 mm. The derivative is c_1/h; the covariance
    of the mean is the sample covariance of batch derivatives divided by B.
    """
    z, batches = _profiles(z_mm, batch_profiles)
    if not z[0] < limits_mm[0] < limits_mm[1] < z[-1]:
        raise ValueError("depth bounds must be ordered and inside the profile")
    slopes = []
    bandwidth = 2.0
    for center in limits_mm:
        x = (z - center) / bandwidth
        # Square-root Gaussian weights for least squares.
        weight = np.exp(-0.25 * x**2)
        design = np.polynomial.polynomial.polyvander(x, 3)
        coefficients = np.linalg.lstsq(design * weight[:, None], (batches * weight).T, rcond=None)[
            0
        ]
        slopes.append(coefficients[1] / bandwidth)
    samples = np.asarray(slopes).T
    return BoundarySlopes(samples.mean(axis=0), np.cov(samples, rowvar=False) / len(samples))


def buildup_peak_difference(
    z_mm: np.ndarray, first_batches: np.ndarray, second_batches: np.ndarray
) -> PeakDifference:
    """Original smoothed peak ordering, with paired batch-bootstrap uncertainty."""
    z, first = _profiles(z_mm, first_batches)
    _, second = _profiles(z_mm, second_batches)
    if first.shape != second.shape:
        raise ValueError("paired profiles need the same independent batches")
    if not np.allclose(np.diff(z), 0.5, atol=1e-12, rtol=0.0):
        raise ValueError("the calibrated smoother requires 0.5 mm depth bins")
    keep = z < 40.0
    depth = z[keep]
    smooth = [
        np.array([np.convolve(row[keep], np.ones(5) / 5.0, mode="same") for row in rows])
        for rows in (first, second)
    ]
    peaks = [float(depth[np.argmax(rows.mean(axis=0))]) for rows in smooth]
    count = len(first)
    weights = (
        np.random.default_rng(20261211).multinomial(count, np.full(count, 1.0 / count), size=2048)
        / count
    )
    samples = [depth[np.argmax(weights @ rows, axis=1)] for rows in smooth]
    return PeakDifference(peaks[0], peaks[1], float((samples[0] - samples[1]).std(ddof=1)))


def buildup_batch_seeds(attempt_seed: int) -> tuple[int, ...]:
    """Ten independent streams, disjoint for adjacent standard retry seeds.

    Retry attempts advance by 104729. Batches advance by 100 times that
    stride, so the two declared attempts share no seed or history stream.
    """
    return tuple(attempt_seed + 100 * 104729 * batch for batch in range(10))
