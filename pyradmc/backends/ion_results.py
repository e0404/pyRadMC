r"""Ion transport results: dose, dose-averaged LET and biological weights.

Averages are scored as numerator and denominator in one pass. With :math:`\epsilon_i`
the energy of deposit :math:`i` in a voxel,

.. math::

    \mathrm{LET_d} = \frac{\sum_i \epsilon_i L_i}{\sum_i \epsilon_i}, \qquad
    \bar\alpha = \frac{\sum_i \epsilon_i \alpha_i}{\sum_i \epsilon_i}, \qquad
    \sqrt{\bar\beta} = \frac{\sum_i \epsilon_i \sqrt{\beta_i}}{\sum_i \epsilon_i},

the first over the source's own ion species only (for protons: primary and secondary
protons), the others over all deposits (Zaider and Rossi, Radiat. Res. 83 (1980) 732,
doi:10.2307/3575352). A Dij stores the numerators, which add linearly over beamlets; the
averages do not.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from scipy.sparse import csc_array

from pyradmc.scoring.dij import DijResult

__all__ = [
    "ION_CHANNELS",
    "MEV_PER_G_TO_GY",
    "IonBatchTally",
    "IonDijResult",
    "IonProvenance",
    "IonResult",
    "rbe_weighted_dose",
]

ION_CHANNELS = ("dose", "let_dose", "let_norm", "alpha_dose", "sqrt_beta_dose")
"""Tally channels, in order: every deposit adds ``e`` times 1, LET, [own species],
alpha and sqrt(beta)."""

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
    biology: str | None
    """The biological model behind alpha and sqrt(beta); ``None`` if they were not scored."""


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

    Doses are in MeV/g per source ion, LET in keV/um in unit-density water, alpha in
    1/Gy, sqrt(beta) in 1/Gy; the energy books are totals in MeV. A quantity the engine was
    told not to score is ``None``.
    """

    dose: FloatArray
    dose_sigma: FloatArray
    let_d: FloatArray | None
    let_d_sigma: FloatArray | None
    alpha: FloatArray | None
    sqrt_beta: FloatArray | None
    energy_emitted: float
    energy_deposited: float
    energy_unscored: float
    energy_escaped: float
    energy_neutral: float
    """Energy handed to photons and Q-values, and to neutrons where they are not followed."""
    n_histories: int
    n_batches: int
    provenance: IonProvenance | None


class IonBatchTally:
    """Folds per-batch channel maps into means and standard errors of the mean.

    The LETd error is that of a ratio of batch means (first-order propagation with the
    batches' own covariance). It needs statistics: LETd has a heavy tail (rare secondaries
    of high LET), and a voxel that has not met one yet reports too small an error.
    """

    def __init__(self, voxel_mass: npt.NDArray[np.float64]) -> None:
        self._mass = voxel_mass.reshape(-1)
        self._shape = voxel_mass.shape
        self._n = 0
        self._sum = np.zeros((len(ION_CHANNELS), self._mass.size))
        self._squares = np.zeros((4, self._mass.size))

    def add_batch(self, energy: FloatArray, n_histories: int) -> None:
        """Add one batch's ``(channel, voxel)`` energy sums, MeV times the weight."""
        b = _ratio(energy, np.broadcast_to(self._mass * n_histories, energy.shape))
        self._sum += b
        self._squares += np.stack([b[0] ** 2, b[1] ** 2, b[2] ** 2, b[1] * b[2]])
        self._n += 1

    def finalize(
        self, books: Mapping[str, float], n_histories: int, provenance: IonProvenance | None
    ) -> IonResult:
        """Combine the batches; ``books`` holds the energy totals by field name."""
        n = self._n
        dose, let_dose, norm, alpha, sqrt_beta = self._sum / n
        let_d = _ratio(let_dose, norm)
        dd, ll, nn, ln = self._squares / n
        scale = 1.0 / max(1, n - 1)
        scored = provenance is None or provenance.biology is not None
        sigma = np.sqrt(np.maximum(0.0, dd - dose**2) * scale)
        spread = ll - 2.0 * let_d * ln + let_d**2 * nn  # the mean residual is zero
        let_sigma = _ratio(np.sqrt(np.maximum(0.0, spread) * scale), norm)
        return IonResult(
            dose=dose.reshape(self._shape),
            dose_sigma=sigma.reshape(self._shape),
            let_d=let_d.reshape(self._shape),
            let_d_sigma=let_sigma.reshape(self._shape),
            alpha=_ratio(alpha, dose).reshape(self._shape) if scored else None,
            sqrt_beta=_ratio(sqrt_beta, dose).reshape(self._shape) if scored else None,
            energy_emitted=books["emitted"],
            energy_deposited=books["deposited"],
            energy_unscored=books["unscored"],
            energy_escaped=books["escaped"],
            energy_neutral=books["neutral"],
            n_histories=n_histories,
            n_batches=n,
            provenance=provenance,
        )


@dataclass(frozen=True, eq=False)
class IonDijResult:
    """A beamlet-resolved run: the dose matrix and the numerators that share its pattern.

    ``dose`` is the package's own :class:`~pyradmc.scoring.dij.DijResult`, so anything
    that consumes one consumes an ion Dij. The other arrays are aligned with
    ``dose.indices``: an entry truncated by its dose is truncated everywhere. No
    uncertainty is carried for them. Those the engine was told not to score are ``None``.
    """

    dose: DijResult
    let_dose: FloatArray | None
    let_norm: FloatArray | None
    alpha_dose: FloatArray | None
    sqrt_beta_dose: FloatArray | None
    energy_neutral: float
    provenance: IonProvenance

    def matrix(self, name: str) -> csc_array:
        """One quantity (a name of :data:`ION_CHANNELS`) as voxels x beamlets."""
        values = self.dose.dose if name == "dose" else getattr(self, name)
        if values is None:
            raise ValueError(f"{name} was not scored")
        shape = (self.dose.n_voxels, self.dose.n_beamlets)
        return csc_array((values, self.dose.indices, self.dose.indptr), shape=shape)

    def plan(self, weights: npt.ArrayLike) -> dict[str, FloatArray]:
        """Dose, LETd, alpha and sqrt(beta) maps of a plan with the given spot weights.

        Holds what was scored: without LET there is no ``"let_d"``.
        """
        w = np.asarray(weights, dtype=np.float64)
        dose = self.matrix("dose") @ w
        maps = {"dose": dose}
        if self.let_dose is not None:
            maps["let_d"] = _ratio(self.matrix("let_dose") @ w, self.matrix("let_norm") @ w)
        if self.alpha_dose is not None:
            maps["alpha"] = _ratio(self.matrix("alpha_dose") @ w, dose)
            maps["sqrt_beta"] = _ratio(self.matrix("sqrt_beta_dose") @ w, dose)
        return {name: m.reshape(self.dose.grid_shape) for name, m in maps.items()}
