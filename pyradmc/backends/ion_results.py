r"""Ion transport results: dose, and the quantities of the run's scorers.

Quantities are ratios of sums that are scored in one pass (:mod:`pyradmc.scoring.ions`). A Dij
stores the sums, which add linearly over beamlets; the ratios do not.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace

import numpy as np
import numpy.typing as npt
from scipy.sparse import csc_array

from pyradmc.scoring.dij import DijResult
from pyradmc.scoring.ion_spectrum import IonDijSpectrum, IonSpectrum
from pyradmc.scoring.ions import IonScorer, Quantity, ScoreTable, describe

__all__ = [
    "MEV_PER_G_TO_GY",
    "IonBatchTally",
    "IonDijResult",
    "IonProvenance",
    "IonResult",
    "rbe_weighted_dose",
]

MEV_PER_G_TO_GY = 1.602176634e-10

FloatArray = npt.NDArray[np.float64]


@dataclass(frozen=True)
class IonProvenance:
    """The configuration an ion result was produced under."""

    version: str
    backend: str
    device: str
    seed: int
    species: str
    step_fraction: float
    range_cut: float
    neutrons: bool
    """Whether the neutrons of nuclear reactions were followed."""
    data: str
    """Provenance of the ion data source."""
    recoil: str
    """The ion that recoils and unfollowed fragments were scored as."""
    scorers: tuple[str, ...]
    """What was scored beside dose, models and parameters included."""
    scorer_digest: str
    """Hash of the numbers the scorers gave; it tells two models apart whatever they are called."""
    spectrum: str = ""
    """The spectrum that was kept, if any."""


def _ratio(numerator: FloatArray, denominator: FloatArray) -> FloatArray:
    out = np.zeros_like(numerator)
    np.divide(numerator, denominator, out=out, where=denominator > 0.0)
    return out


def rbe_weighted_dose(
    dose_gy: npt.ArrayLike,
    alpha: npt.ArrayLike,
    sqrt_beta: npt.ArrayLike,
    alpha_x: float,
    beta_x: float,
) -> FloatArray:
    r"""Photon-equivalent dose of one fraction, in Gy(RBE), linear-quadratic model.

    Solves :math:`\alpha_x D_R + \beta_x D_R^2 = \alpha D + (\sqrt\beta D)^2`.
    """
    d = np.asarray(dose_gy, dtype=np.float64)
    effect = np.asarray(alpha) * d + (np.asarray(sqrt_beta) * d) ** 2
    root = np.sqrt(alpha_x**2 + 4.0 * beta_x * effect)
    return np.asarray((root - alpha_x) / (2.0 * beta_x), dtype=np.float64)


@dataclass(frozen=True, eq=False)
class IonResult:
    """A forward run.

    Doses are in MeV/g per source ion; the energy books are totals in MeV. ``maps`` and
    ``sigmas`` hold the scorers' quantities and their standard errors by name, in the units
    the scorers state.
    """

    dose: FloatArray
    dose_sigma: FloatArray
    maps: Mapping[str, FloatArray]
    sigmas: Mapping[str, FloatArray]
    energy_emitted: float
    energy_deposited: float
    energy_unscored: float
    energy_escaped: float
    energy_neutral: float
    """Energy handed to photons and Q-values, and to neutrons where they are not followed."""
    n_histories: int
    n_batches: int
    provenance: IonProvenance | None
    spectrum: IonSpectrum | None = None
    """Energy spectrum per voxel, from an engine that was asked for one."""

    def apply(
        self, *scorers: IonScorer, tissue: npt.ArrayLike | None = None
    ) -> dict[str, FloatArray]:
        """Form the quantities of ``scorers`` from the spectrum: :meth:`IonSpectrum.apply`."""
        if self.spectrum is None:
            raise ValueError("the run was made without a spectrum: give the engine spectrum=")
        return self.spectrum.apply(*scorers, tissue=tissue)


class IonBatchTally:
    """Folds per-batch sums into means and standard errors of the mean.

    The error of a ratio is that of a ratio of batch means (first-order propagation with
    the batches' own covariance). It needs statistics: LETd has a heavy tail (rare
    secondaries of high LET), and a voxel that has not met one yet reports too small an error.
    """

    def __init__(self, voxel_mass: npt.NDArray[np.float64], scores: ScoreTable) -> None:
        self._mass = voxel_mass.reshape(-1)
        self._shape = voxel_mass.shape
        self._scores = scores
        self._n = 0
        n = 1 + len(scores.channels)
        self._sum = np.zeros((n, self._mass.size))
        self._square = np.zeros((n, self._mass.size))
        self._cross = np.zeros((len(scores.quantities), self._mass.size))

    def add_batch(self, energy: FloatArray, n_histories: int) -> None:
        """Add one batch's ``(1 + channel, voxel)`` sums, dose first, in MeV times the value."""
        b = _ratio(energy, np.broadcast_to(self._mass * n_histories, energy.shape))
        self._sum += b
        self._square += b * b
        for q, (up, down) in enumerate(self._pairs()):
            if down is not None:
                self._cross[q] += b[up] * b[down]
        self._n += 1

    def _pairs(self) -> list[tuple[int, int | None]]:
        """Rows of numerator and denominator of each quantity, the dose being row 0."""
        s = self._scores
        return [
            (1 + up, None if down == s.NOTHING else 1 + down)
            for up, down in zip(s.numerator, s.denominator, strict=True)
        ]

    def finalize(
        self, books: Mapping[str, float], n_histories: int, provenance: IonProvenance | None,
        spectrum: IonSpectrum | None = None,
    ) -> IonResult:  # fmt: skip
        """Combine the batches; ``books`` holds the energy totals by field name."""
        n = self._n
        mean, square, cross = self._sum / n, self._square / n, self._cross / n
        scale = 1.0 / max(1, n - 1)

        def error(row: int) -> FloatArray:
            spread = np.maximum(0.0, square[row] - mean[row] ** 2)
            return np.asarray(np.sqrt(spread * scale))

        maps, sigmas = {}, {}
        pairs = zip(self._scores.quantities, self._pairs(), strict=True)
        for q, (quantity, (up, down)) in enumerate(pairs):
            if down is None:
                value, sigma = mean[up], error(up)
            else:
                value = _ratio(mean[up], mean[down])
                # The mean residual is zero.
                spread = square[up] - 2.0 * value * cross[q] + value**2 * square[down]
                sigma = _ratio(np.sqrt(np.maximum(0.0, spread) * scale), mean[down])
            maps[quantity.name] = value.reshape(self._shape)
            sigmas[quantity.name] = sigma.reshape(self._shape)
        return IonResult(
            dose=mean[0].reshape(self._shape),
            dose_sigma=error(0).reshape(self._shape),
            maps=maps,
            sigmas=sigmas,
            energy_emitted=books["emitted"],
            energy_deposited=books["deposited"],
            energy_unscored=books["unscored"],
            energy_escaped=books["escaped"],
            energy_neutral=books["neutral"],
            n_histories=n_histories,
            n_batches=n,
            provenance=provenance,
            spectrum=spectrum,
        )


@dataclass(frozen=True, eq=False)
class IonDijResult:
    """A beamlet-resolved run: the dose matrix and the sums that share its pattern.

    ``dose`` is the package's own :class:`~pyradmc.scoring.dij.DijResult`, so anything
    that consumes one consumes an ion Dij. ``sums`` holds the scorers' channels by name, aligned
    with ``dose.indices``: an entry truncated by its dose is truncated everywhere. No
    uncertainty is carried for them.
    """

    dose: DijResult
    sums: Mapping[str, FloatArray]
    quantities: tuple[Quantity, ...]
    energy_neutral: float
    provenance: IonProvenance
    spectrum: IonDijSpectrum | None = None
    """Energy spectrum per entry, from an engine that was asked for one."""

    def apply(self, *scorers: IonScorer, tissue: npt.ArrayLike | None = None) -> IonDijResult:
        """Return this run with the sums and quantities of other ``scorers``, from its spectra.

        The dose, its pattern and the spectra are shared, not copied. ``tissue`` holds a tissue
        index per voxel of the dose grid; by default the run's own.
        """
        table, sums = self._spectrum().sums(scorers, self.dose.indices, tissue)
        provenance = replace(
            self.provenance, scorers=tuple(map(describe, scorers)), scorer_digest=table.digest
        )
        return replace(self, sums=sums, quantities=table.quantities, provenance=provenance)

    def plan_spectrum(self, weights: npt.ArrayLike) -> IonSpectrum:
        """Energy spectrum per voxel of a plan with the given spot weights."""
        spectrum = self._spectrum()
        w = np.asarray(weights, dtype=np.float64)
        if w.shape != (self.dose.n_beamlets,):
            raise ValueError(f"needs {self.dose.n_beamlets} weights, got {w.shape}")
        return spectrum.combine(self.dose.indices, np.repeat(w, np.diff(self.dose.indptr)))

    def _spectrum(self) -> IonDijSpectrum:
        if self.spectrum is None:
            raise ValueError("the run was made without a spectrum: give the engine spectrum=")
        return self.spectrum

    def matrix(self, name: str) -> csc_array:
        """``"dose"`` or a channel, as voxels x beamlets."""
        if name != "dose" and name not in self.sums:
            raise ValueError(f"{name} was not scored; there are dose, {', '.join(self.sums)}")
        values = self.dose.dose if name == "dose" else self.sums[name]
        shape = (self.dose.n_voxels, self.dose.n_beamlets)
        return csc_array((values, self.dose.indices, self.dose.indptr), shape=shape)

    def plan(self, weights: npt.ArrayLike) -> dict[str, FloatArray]:
        """Dose and every scored quantity of a plan with the given spot weights."""
        w = np.asarray(weights, dtype=np.float64)
        totals = {name: self.matrix(name) @ w for name in ("dose", *self.sums)}
        maps = {"dose": totals["dose"]}
        for q in self.quantities:
            up = totals[q.numerator]
            maps[q.name] = up if q.denominator is None else _ratio(up, totals[q.denominator])
        return {name: m.reshape(self.dose.grid_shape) for name, m in maps.items()}
