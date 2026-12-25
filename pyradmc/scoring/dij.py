"""Batched Dij scoring and sparse assembly.

The Dij pipeline has two host-side stages, shared by every backend:

:class:`BatchedBeamletScorer`
    The per-column generalization of :class:`pyradmc.scoring.dose.BatchedDoseScorer`:
    dense ``(n_beamlets, n_voxels)`` energy accumulation, closed per batch, so each
    Dij column carries a batch-spread sigma (AGENTS.md 2.4). Engines score one
    *group* of beamlets at a time through it — the group size bounds the dense
    memory and is statistically and bit-wise inert (test-pinned).

:class:`DijAssembler`
    Collects the finalized dense blocks into one sparse CSC-layout Dij, applying
    the truncation threshold. Truncation is relative to each column's own maximum
    (AGENTS.md 2.8): it is a physics decision disguised as a memory optimization,
    biases the low-dose tail, and its default lives in :data:`pyradmc.DIJ_TRUNCATION_RELATIVE`.
    Its dosimetric effect is tested against DVH endpoints in the dij tier, never
    against a matrix norm. The opt-in ``truncation_mode="stochastic"`` replaces the
    hard cut of the tail by Russian roulette, which removes that bias in
    expectation (see :class:`DijAssembler`).

Doses are per emitted history *of that beamlet*, in MeV/g, so a column scaled by a
fluence weight is that beamlet's dose contribution; absolute calibration stays out
of the scorer, as in the dose module.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Collection, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, TypeAlias

import numpy as np
import numpy.typing as npt

from pyradmc import GY_PER_MEV_PER_G
from pyradmc.geometry.grid import VoxelGrid
from pyradmc.rng.host import HostRNG, uniform_block
from pyradmc.scoring.grid import ScoringGrid

if TYPE_CHECKING:
    from scipy.sparse import csc_array

    # Type-only: with postponed annotations the provenance record is just carried
    # through, so scoring keeps no runtime dependency on the backend layer.
    from pyradmc.backends.results import RunProvenance

__all__ = [
    "DIJ_ROULETTE_SALT",
    "BatchedBeamletScorer",
    "BeamletDoseBlock",
    "DijAssembler",
    "DijResult",
    "DijStorage",
    "RegionTally",
    "TruncationMode",
    "check_storage",
    "check_truncation",
    "dij_voxel_mask",
    "region_voxel_indices",
    "resolve_truncation",
]

TruncationMode: TypeAlias = Literal["hard", "stochastic"]
"""How sub-threshold Dij entries are treated; see :class:`DijAssembler`."""

_TRUNCATION_MODES: tuple[str, ...] = ("hard", "stochastic")

DijStorage: TypeAlias = Literal["full", "compact"]
"""Number formats of a stored Dij entry; see :data:`STORAGE_DTYPES`."""

STORAGE_DTYPES: dict[str, tuple[np.dtype[Any], np.dtype[Any]]] = {
    "full": (np.dtype(np.int64), np.dtype(np.float64)),
    "compact": (np.dtype(np.int32), np.dtype(np.float32)),
}
"""``(index, dose and sigma)`` types by storage: 24 and 12 bytes an entry."""


def check_storage(storage: str) -> None:
    """Refuse an unknown ``storage``; engines call it before transport."""
    if storage not in STORAGE_DTYPES:
        raise ValueError(f"unknown storage {storage!r}; expected one of {tuple(STORAGE_DTYPES)}")


def dij_voxel_mask(
    mask: npt.ArrayLike | None, shape: tuple[int, int, int]
) -> npt.NDArray[np.bool_] | None:
    """Validate ``run_dij``'s ``voxel_mask`` and return a copy of it, or ``None``.

    Engines call this before transport, so a bad mask fails before the run.
    """
    if mask is None:
        return None
    m = np.asarray(mask)
    if m.dtype != np.bool_:
        raise TypeError(f"voxel_mask must be boolean, got {m.dtype}")
    if m.shape != tuple(shape):
        raise ValueError(f"voxel_mask shape {m.shape} != scoring grid {shape}")
    if not m.any():
        raise ValueError("voxel_mask selects no voxels")
    return np.array(m)


def check_truncation(truncation: float, truncation_mode: str) -> None:
    """Refuse a negative threshold or an unknown mode, as the assembler does.

    For engines to call before transport, so a bad argument fails before the run;
    a device path that never builds an assembler refuses it equally.
    """
    if truncation < 0.0:
        raise ValueError(f"negative truncation {truncation}")
    if truncation_mode not in _TRUNCATION_MODES:
        raise ValueError(
            f"unknown truncation_mode {truncation_mode!r}; expected one of {_TRUNCATION_MODES}"
        )


def resolve_truncation(truncation: float | None, primary_kinds: Collection[str]) -> float:
    """Return the relative truncation threshold a ``run_dij`` call uses.

    ``None`` is the default for the beamlets' primaries:
    :data:`pyradmc.DIJ_TRUNCATION_RELATIVE` for photons,
    :data:`pyradmc.DIJ_TRUNCATION_RELATIVE_CHARGED` as soon as any primary is an
    electron or a positron (the smaller one for a mixed source). Both are 1e-4 since
    2026-12-10; they stay two constants so the modalities can differ again by a
    measured decision. An explicit value is used as given. Accuracy-defining
    (AGENTS.md 2.8): both values are measured defaults, recorded on the result's
    ``truncation``.
    """
    from pyradmc import DIJ_TRUNCATION_RELATIVE, DIJ_TRUNCATION_RELATIVE_CHARGED

    if truncation is None:
        charged = bool({"electron", "positron"} & set(primary_kinds))
        return DIJ_TRUNCATION_RELATIVE_CHARGED if charged else DIJ_TRUNCATION_RELATIVE
    if truncation < 0.0:
        raise ValueError(f"negative truncation {truncation}")
    return float(truncation)


def region_voxel_indices(
    region_masks: Mapping[str, npt.ArrayLike] | None, shape: tuple[int, int, int]
) -> dict[str, npt.NDArray[np.int64]] | None:
    """Validate ``run_dij``'s ``region_masks`` and return each region's voxel indices.

    Each mask is a boolean array of the scoring grid's ``shape``; the indices are
    the flat C-order voxel indices the Dij's rows use, ascending. ``None`` (or an
    empty mapping) means no region tallies, and the engines then do no extra work.
    Engines call this before transport, so a bad mask fails before the run.
    """
    if not region_masks:
        return None
    out: dict[str, npt.NDArray[np.int64]] = {}
    for name, mask in region_masks.items():
        if not isinstance(name, str):
            raise TypeError(f"region names must be str, got {name!r}")
        m = np.asarray(mask)
        if m.dtype != np.bool_:
            raise TypeError(f"region {name!r}: mask must be boolean, got {m.dtype}")
        if m.shape != tuple(shape):
            raise ValueError(f"region {name!r}: mask shape {m.shape} != scoring grid {shape}")
        idx = np.flatnonzero(m.ravel()).astype(np.int64)
        if idx.size == 0:
            raise ValueError(f"region {name!r} has no voxels")
        out[name] = idx
    return out


@dataclass(frozen=True)
class RegionTally:
    """Every column's per-batch dose summed over one region (``run_dij(region_masks=...)``).

    ``batch_sums[j, b]`` is the sum over the region's voxels of column ``j``'s dose in
    batch ``b``: MeV/g per emitted history of that beamlet *in that batch*, the Dij's
    own units and scaling, so the mean over batches is the region sum of the column.
    It is scored from the **untruncated** per-batch dose, before the hard or
    stochastic truncation the stored matrix went through: the tally estimates the
    physics, and ``dose_for_weights`` summed over the region differs from it by the
    truncation's bias (hard) or by the roulette's noise (stochastic, unbiased).

    Batches draw disjoint random streams in either sampling mode (test-pinned), so
    they are independent realizations of the whole matrix, and the spread of any
    weighted sum of columns over the batches carries every covariance, the one
    between correlated columns included. See :meth:`DijResult.region_dose`.
    """

    n_voxels: int
    """Voxels in the region (for a mean dose)."""
    batch_sums: np.ndarray
    """``(n_beamlets, n_batches)`` float64, MeV/g per history."""


DIJ_ROULETTE_SALT = 0x44494A52
"""Salt of the stochastic truncation's stream (ASCII ``DIJR``).

The roulette of column ``j`` draws from the counter-based stream
``(seed ^ DIJ_ROULETTE_SALT, j)``. Transport streams are ``(seed, h)``, and under
correlated sampling ``h`` runs over the within-beamlet indices ``0, 1, ...`` that
column indices also take; the salt keeps the roulette off every transport stream of
the same seed, the way the Warp pre-solve's ``_PRESOLVE_SAMPLING_SALT`` does.

The keys are local to one call: ``j`` is the column index *within* that ``run_dij``
call. Two calls with the same seed — two fields computed separately, say — therefore
share their roulette uniforms column by column, exactly as they already share their
transport streams; give separately computed matrices distinct seeds when their draws
must be independent."""


def _join_blocks(blocks: list[np.ndarray], dtype: np.dtype) -> np.ndarray:
    """Concatenate ``blocks`` and leave the result as their only element.

    One block is returned as it is. Several are released one by one as they are
    copied, so a field's own blocks do not outlive its joined array; a matrix is
    gigabytes, and holding it twice was the host-memory peak of ``run_dij``.
    """
    if len(blocks) != 1:
        joined = np.empty(sum(b.size for b in blocks), dtype=dtype)
        end = joined.size
        while blocks:
            block = blocks.pop()
            joined[end - block.size : end] = block
            end -= block.size
        blocks.append(joined)
    return blocks[0]


def _roulette_uniforms(seed: int, column: int, n_voxels: int) -> npt.NDArray[np.float64]:
    """Uniforms of column ``column``'s roulette, element ``v`` for voxel ``v``.

    A pure function of ``(seed, column, v)``: the stream is keyed on the global
    column index (never a block-local row), and voxel ``v`` takes the stream's
    ``v``-th draw whatever the length requested, so the decision for an entry does
    not depend on how columns are grouped into blocks, batches or devices.
    Distinct columns get distinct counter-based streams and so draw independently,
    also when a correlated Dij makes their contents coincide.
    """
    state = HostRNG().init_state(seed ^ DIJ_ROULETTE_SALT, column)
    return uniform_block(state, n_voxels)


def _roulette_row(
    mean: npt.NDArray[np.float64],
    sigma: npt.NDArray[np.float64],
    threshold: float,
    u: npt.NDArray[np.float64],
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Vectorized :func:`pyradmc.physics.roulette.roulette_dij_entry` over one column.

    The same operations in the same order, so equal to the scalar rule element for
    element and bit for bit (test-pinned); a zero value is a dropped entry.
    """
    value = np.zeros_like(mean)
    stored = np.zeros_like(sigma)
    above = (mean > 0.0) & (mean >= threshold)
    value[above] = mean[above]
    stored[above] = sigma[above]
    tail = np.flatnonzero((mean > 0.0) & (mean < threshold))
    m = mean[tail]
    keep = u[tail] < m / threshold
    kept = tail[keep]
    m, s = m[keep], sigma[kept]
    value[kept] = threshold
    stored[kept] = np.sqrt(s * s * threshold / m + threshold * (threshold - m))
    return value, stored


@dataclass(frozen=True)
class BeamletDoseBlock:
    """Finalized dense dose block for a contiguous group of beamlets.

    Attributes
    ----------
    dose
        ``(n_beamlets, n_voxels)`` mean dose per emitted history of each beamlet,
        MeV/g, scoring-grid voxels flattened C-order.
    sigma
        Matching 1-sigma standard error from the batch spread; zero where no batch
        deposited and, degenerately, for a single batch.
    energy_deposited
        Total energy deposited by the group into the scoring grid over all
        batches, MeV. Exact bookkeeping for conservation checks, not an estimate.
    energy_unscored
        Total energy deposited inside the transport grid but outside the scoring
        grid, MeV. Exactly zero when the scoring grid covers the transport grid.
    region_tallies
        Per-batch region sums of the group's columns (:class:`RegionTally`), or
        ``None`` when no regions were requested.
    """

    dose: np.ndarray
    sigma: np.ndarray
    energy_deposited: float
    energy_unscored: float
    region_tallies: dict[str, RegionTally] | None = None


class BatchedBeamletScorer:
    """Accumulates energy deposits into per-batch, per-beamlet dose rows.

    Usage mirrors :class:`~pyradmc.scoring.dose.BatchedDoseScorer`: ``deposit`` (or
    ``deposit_block``) any number of times, ``end_batch`` after each batch with the
    per-beamlet history count of that batch, ``finalize`` once. The beamlet index
    here is *local to the group* being scored; the assembler restores global
    column positions.
    """

    def __init__(
        self,
        grid: VoxelGrid | ScoringGrid,
        n_batches: int,
        n_beamlets: int,
        regions: Mapping[str, npt.NDArray[np.int64]] | None = None,
    ) -> None:
        if n_batches < 1:
            raise ValueError(f"need at least one batch, got {n_batches}")
        if n_beamlets < 1:
            raise ValueError(f"need at least one beamlet, got {n_beamlets}")
        scoring = grid if isinstance(grid, ScoringGrid) else ScoringGrid.for_grid(grid)
        self._n_batches = n_batches
        self._n_beamlets = n_beamlets
        self._closed = 0
        self._scoring = scoring
        self._grid_shape = scoring.shape
        self._ny = scoring.shape[1]
        self._nz = scoring.shape[2]
        n_voxels = scoring.n_voxels
        # Row of per-voxel masses, flattened C-order like the deposits.
        self._voxel_mass = scoring.voxel_mass.reshape(n_voxels)  # g
        self._covered = self._voxel_mass > 0.0
        self._current_energy = np.zeros((n_beamlets, n_voxels), dtype=np.float64)
        self._batch_sum = np.zeros((n_beamlets, n_voxels), dtype=np.float64)
        self._batch_sum_sq = np.zeros((n_beamlets, n_voxels), dtype=np.float64)
        self._energy_deposited = 0.0
        self._energy_unscored = 0.0
        # Region tallies (run_dij's region_masks): the flat voxel indices of each
        # region and its (n_beamlets, n_batches) per-batch sums. None: no extra work.
        self._regions = dict(regions) if regions else None
        self._region_sums = (
            {name: np.zeros((n_beamlets, n_batches)) for name in self._regions}
            if self._regions
            else None
        )

    def deposit(
        self, beamlet: int, ix: int, iy: int, iz: int, energy: float, scored: float | None = None
    ) -> None:
        """Add an energy deposit, in MeV, to a voxel of one beamlet's current batch.

        ``energy`` is the physical energy the ledger books; ``scored`` (default:
        the same) is what the dose tally accumulates.
        """
        flat = (ix * self._ny + iy) * self._nz + iz
        self._current_energy[beamlet, flat] += energy if scored is None else scored
        self._energy_deposited += energy

    def deposit_at(
        self,
        beamlet: int,
        x: float,
        y: float,
        z: float,
        energy: float,
        scored: float | None = None,
    ) -> None:
        """Add a deposit at a position (cm) inside the transport grid.

        Routes to the containing scoring voxel of the beamlet's current batch, or
        to the unscored bucket when the position lies outside the scoring grid
        (mirror of :meth:`pyradmc.scoring.dose.BatchedDoseScorer.deposit_at`); the
        unscored ledger always books the physical energy.
        """
        if self._scoring.contains(x, y, z):
            ix, iy, iz = self._scoring.voxel_index(x, y, z)
            self.deposit(beamlet, ix, iy, iz, energy, scored)
        else:
            self._energy_unscored += energy

    def add_unscored(self, energy: float) -> None:
        """Book energy, in MeV, that a kernel backend tallied as unscored."""
        self._energy_unscored += energy

    def deposit_block(self, energy: np.ndarray) -> None:
        """Add a whole ``(n_beamlets, n_voxels)`` energy block to the current batch.

        The bulk entry point for kernel backends; statistically identical to the
        equivalent sequence of :meth:`deposit` calls.
        """
        if energy.shape != self._current_energy.shape:
            raise ValueError(f"energy block shape {energy.shape} != {self._current_energy.shape}")
        self._current_energy += energy
        self._energy_deposited += float(energy.sum())

    def end_batch(self, n_histories: int) -> None:
        """Close the current batch of ``n_histories`` emitted histories per beamlet."""
        if self._closed >= self._n_batches:
            raise RuntimeError("all batches already closed")
        if n_histories < 1:
            raise ValueError(f"empty batch ({n_histories} histories per beamlet)")
        # Uncovered scoring voxels (zero mass) have zero dose by definition; the
        # masked divide leaves them at exactly 0 instead of 0/0 = NaN.
        batch_dose = np.divide(
            self._current_energy,
            self._voxel_mass[np.newaxis, :] * n_histories,
            out=np.zeros_like(self._current_energy),
            where=self._covered[np.newaxis, :],
        )
        self._batch_sum += batch_dose
        self._batch_sum_sq += batch_dose**2
        if self._regions is not None and self._region_sums is not None:
            for name, idx in self._regions.items():
                self._region_sums[name][:, self._closed] = batch_dose[:, idx].sum(axis=1)
        self._current_energy[:] = 0.0
        self._closed += 1

    def finalize(self) -> BeamletDoseBlock:
        """Combine the batch means into per-column dose and standard error."""
        if self._closed != self._n_batches:
            raise RuntimeError(f"finalize after {self._closed}/{self._n_batches} batch closures")
        n = self._n_batches
        mean = self._batch_sum / n
        if n == 1:
            sigma = np.zeros_like(mean)
        else:
            # Same clamped estimator as BatchedDoseScorer.finalize.
            variance = np.maximum(0.0, self._batch_sum_sq / n - mean**2) * n / (n - 1)
            sigma = np.sqrt(variance / n)
        tallies = None
        if self._regions is not None and self._region_sums is not None:
            tallies = {
                name: RegionTally(n_voxels=int(idx.size), batch_sums=self._region_sums[name])
                for name, idx in self._regions.items()
            }
        return BeamletDoseBlock(
            dose=mean,
            sigma=sigma,
            energy_deposited=self._energy_deposited,
            energy_unscored=self._energy_unscored,
            region_tallies=tallies,
        )


@dataclass(frozen=True)
class DijResult:
    """Sparse beamlet-resolved dose influence matrix, CSC layout by column.

    Column ``j`` holds beamlet ``j``'s dose per emitted history (MeV/g) in the
    voxels that survived truncation; ``sigma`` is the matching per-entry standard
    error. Voxel indices are flat C-order over ``grid_shape``. Under
    ``truncation_mode="stochastic"`` that holds for the entries at or above the
    threshold only: a surviving tail entry's ``sigma`` carries the entry's total
    variance (Monte Carlo plus roulette) *in expectation over the roulette draw*,
    which is what quadrature and other linear uses need, but it is not the
    standard error of that one entry.

    ``correlated`` records the stream mapping the Dij was computed under.
    When True, columns share random streams and are statistically
    *dependent*: each per-entry ``sigma`` stays valid on its own (with the
    stochastic-mode caveat above), but their
    quadrature across columns (``variance @ weights**2``) omits the positive
    cross-column covariance, which is not carried here, and so under-reports a
    plan's noise. Per voxel the shortfall is modest and grows at fine beamlet
    pitch (``examples/dij_plan_sigma_demo.py``). For a region aggregate (a mean
    dose, an integral dose, a DVH point) it is one to two orders of magnitude in
    variance, because the shared noise does not average out over voxels; see
    :meth:`variance_csc`. From an independent Dij the same quadrature is exact per
    voxel.
    """

    grid_shape: tuple[int, int, int]
    n_beamlets: int
    n_histories_per_beamlet: int
    n_batches: int
    truncation: float
    indptr: np.ndarray
    indices: np.ndarray
    dose: np.ndarray
    sigma: np.ndarray
    energy_emitted: float
    energy_deposited: float
    energy_escaped: float
    energy_unscored: float = 0.0
    correlated: bool = False
    scoring_mode: str = "dose_to_medium"
    provenance: RunProvenance | None = None
    """How this matrix was produced; see
    :class:`~pyradmc.backends.results.RunProvenance`. Every engine ``run_dij``
    populates it (test-pinned); optional on the dataclass so a hand-assembled or
    reloaded matrix need not fabricate one."""
    truncation_mode: TruncationMode = "hard"
    """How entries below ``truncation * column_max`` were treated (see
    :class:`DijAssembler`): ``"hard"`` dropped them, ``"stochastic"`` played
    Russian roulette on them, so each surviving tail entry is stored at the
    threshold with an inflated sigma. Under ``"stochastic"`` the matrix is
    unbiased for non-negative scores but a tail entry's value is not its scored
    dose; the roulette's stream is keyed on ``provenance.seed``. In both modes,
    and at ``truncation = 0``, negative entries are dropped: a signed column (a
    source with negative weights) loses its negative part whatever the
    statistics."""
    region_tallies: dict[str, RegionTally] | None = None
    """Per-batch region sums of every column, by region name, when ``run_dij`` was
    given ``region_masks`` (:class:`RegionTally`); ``None`` otherwise. The exact
    route to a plan's region uncertainty in either sampling mode:
    :meth:`region_dose`."""
    voxel_mask: npt.NDArray[np.bool_] | None = None
    """The ``grid_shape`` mask ``run_dij`` was given, or ``None``. Voxels outside it
    are not stored: their rows are empty whatever dose they received."""
    storage: DijStorage = "full"
    """Number formats of ``indices``, ``dose`` and ``sigma`` (:data:`STORAGE_DTYPES`)."""

    @property
    def n_voxels(self) -> int:
        """Number of voxels (rows of the matrix)."""
        return int(np.prod(self.grid_shape))

    def column_dense(self, beamlet: int) -> np.ndarray:
        """One beamlet's truncated dose column as a dense ``grid_shape`` array."""
        return self._scatter(self.dose, beamlet)

    def sigma_dense(self, beamlet: int) -> np.ndarray:
        """One beamlet's per-entry sigma as a dense ``grid_shape`` array."""
        return self._scatter(self.sigma, beamlet)

    def _scatter(self, values: np.ndarray, beamlet: int) -> np.ndarray:
        if not 0 <= beamlet < self.n_beamlets:
            raise IndexError(f"beamlet {beamlet} outside 0..{self.n_beamlets - 1}")
        lo, hi = int(self.indptr[beamlet]), int(self.indptr[beamlet + 1])
        out = np.zeros(self.n_voxels, dtype=np.float64)
        out[self.indices[lo:hi]] = values[lo:hi]
        return out.reshape(self.grid_shape)

    def dose_for_weights(self, weights: np.ndarray) -> np.ndarray:
        """Dense dose grid for a fluence-weight vector: ``sum_j w_j * column_j``."""
        w = np.asarray(weights, dtype=np.float64)
        if w.shape != (self.n_beamlets,):
            raise ValueError(f"weights shape {w.shape} != ({self.n_beamlets},)")
        out = np.zeros(self.n_voxels, dtype=np.float64)
        for j in range(self.n_beamlets):
            lo, hi = int(self.indptr[j]), int(self.indptr[j + 1])
            np.add.at(out, self.indices[lo:hi], w[j] * self.dose[lo:hi])
        return out.reshape(self.grid_shape)

    def region_dose(
        self,
        region: str,
        weights: npt.ArrayLike,
        statistic: Literal["sum", "mean"] = "mean",
        unit: str = "mev_per_g",
    ) -> tuple[float, float]:
        """Return a plan's dose over one tallied region and its standard error.

        For the plan ``sum_j w_j column_j``, each batch ``b`` gives the region's
        ``x_b = sum_j w_j batch_sums[j, b]`` (divided by the region's voxel count for
        ``statistic="mean"``, the mean dose of the region's voxels). The batches are
        independent realizations of the whole matrix in **either** sampling mode, so
        the estimate is ``mean_b x_b`` and its sigma ``std_b(x_b, ddof=1) /
        sqrt(n_batches)``: the cross-column covariance of a correlated Dij and the
        covariance between voxels are both in it. This is the honest uncertainty that
        the quadrature of :meth:`variance_csc` cannot give for an aggregate
        (AGENTS.md section 8). Measured against the seed-to-seed spread of the same
        quantity, correlated and independent, in ``tests/dij/test_dij_region_tally.py``.

        Linear aggregates only: a region sum or mean dose, an integral over the
        region, or any fixed weighting of the columns. A DVH point (D98, D2) is not a
        linear function of the columns and is not covered. Mass-weighted integrals
        would need a mass-weighted tally, which this does not keep.

        The estimate is of the **untruncated** dose (see :class:`RegionTally`); the
        stored matrix's region sum differs from it by the truncation's bias (hard
        mode) or roulette noise (stochastic mode), neither of which this sigma
        contains. The sigma itself is estimated from ``n_batches - 1`` degrees of
        freedom (about +-25 % at 8 batches); a single batch gives sigma 0.

        ``unit="gy"`` applies :data:`pyradmc.GY_PER_MEV_PER_G`, as in
        :meth:`dose_csc`.
        """
        if self.region_tallies is None:
            raise ValueError("this Dij has no region tallies; pass region_masks to run_dij")
        if region not in self.region_tallies:
            raise KeyError(f"no region {region!r}; tallied: {sorted(self.region_tallies)}")
        if statistic not in ("sum", "mean"):
            raise ValueError(f"unknown statistic {statistic!r}; expected 'sum' or 'mean'")
        w = np.asarray(weights, dtype=np.float64)
        if w.shape != (self.n_beamlets,):
            raise ValueError(f"weights shape {w.shape} != ({self.n_beamlets},)")
        tally = self.region_tallies[region]
        per_batch = w @ tally.batch_sums
        if statistic == "mean":
            per_batch = per_batch / tally.n_voxels
        per_batch = per_batch * self._unit_factor(unit)
        n = per_batch.size
        estimate = float(per_batch.mean())
        sigma = float(per_batch.std(ddof=1) / math.sqrt(n)) if n > 1 else 0.0
        return estimate, sigma

    def dose_csc(self, unit: str = "mev_per_g") -> csc_array:
        """Export the dose matrix as a ``scipy.sparse.csc_array``, (n_voxels, n_beamlets).

        ``unit="mev_per_g"`` (default) is the engines' native score, per emitted
        history of each column's beamlet; ``unit="gy"`` applies the exact SI
        calibration :data:`pyradmc.GY_PER_MEV_PER_G` for absolute dose per
        history — a planning consumer scales by its own particles-per-MU on top.
        """
        return self._csc(self.dose, self._unit_factor(unit))

    def sigma_csc(self, unit: str = "mev_per_g") -> csc_array:
        """Export the per-entry sigma as a ``scipy.sparse.csc_array``, aligned with the dose.

        Valid per column (per-beamlet QA) in either sampling mode; see
        :meth:`variance_csc` for the cross-column caveat under correlated sampling.
        Under ``truncation_mode="stochastic"`` a surviving tail entry's sigma is the
        entry's variance in expectation over the roulette draw, not its standard
        error (see the class docstring).
        """
        return self._csc(self.sigma, self._unit_factor(unit))

    def variance_csc(self, unit: str = "mev_per_g") -> csc_array:
        """Export the per-entry variance (``sigma**2``), aligned with the dose.

        The export a planning consumer stores as its dose-influence variance
        matrix (pyRadPlan's ``physical_dose_var``). Each entry is valid on its
        own, except a surviving tail entry under ``truncation_mode="stochastic"``,
        whose variance is the entry's total (Monte Carlo plus roulette) variance in
        expectation over the draw: right for the quadrature below, not a per-entry
        error bar. When the Dij was computed under **correlated sampling** (the
        shipped default) the columns are statistically *dependent* with positive
        covariance, so the cross-column quadrature ``variance @ weights**2`` is a
        *lower bound* on a plan's variance, not an estimate of it:

        - **Per voxel**, the plan's variance exceeds the quadrature by a measured
          1.02 / 1.07 / 1.4 to 1.6 at 2 / 1 / 0.5 cm beamlet pitch (6 MeV, water;
          ``examples/dij_plan_sigma_demo.py``).
        - **For a region aggregate** (a mean dose, an integral dose, a DVH point)
          the per-voxel factor does not apply. Every beamlet replays the same
          histories, so the columns' contributions to a region fluctuate together
          and the shared noise does not average out over the voxels. At equal total
          histories, a target mean's variance was 6 / 24 / 100 times that from an
          independent Dij at those pitches, and the body integral's 13 / 48 / 230
          times. Propagated with independent voxels, this export under-reports
          the target mean's sigma 5 / 10 / 22 times (docs/decisions.md,
          "Correlated sampling and region aggregates"; AGENTS.md section 8).
          Separate ``run_dij`` calls with one seed are coupled the same way.
          The exact route for a region's mean or integral, in either mode, is
          ``run_dij(..., region_masks=...)`` and :meth:`region_dose`.

        That known downstream use is why this export carries a
        :func:`warnings.warn` result caveat when ``correlated`` is True. From an
        independent-columns Dij (``correlated=False``, a distinct seed per call) the
        same quadrature is exact per voxel; a direct forward run of the plan is
        exact per voxel in either mode. Neither gives a region aggregate's sigma
        directly: voxels share histories, so independent-voxel propagation is low
        by about 2 in sigma for a mean even then.
        """
        if self.correlated:
            warnings.warn(
                "this Dij was sampled with correlated columns: per-entry variances "
                "are valid within a column, but the columns are statistically "
                "dependent, so combining them across columns (a quadrature "
                "plan-dose variance) omits their positive covariance. Per voxel it "
                "under-reports the plan's variance by up to about 1.5x at 5 mm "
                "beamlets; for a region aggregate (a mean dose, an integral dose, "
                "a DVH point) by one to two orders of magnitude. For a mean or an "
                "integral use region_masks in run_dij and DijResult.region_dose "
                "(AGENTS.md section 8)",
                UserWarning,
                stacklevel=2,
            )
        # float64 whatever the storage: a variance in Gy^2 can underflow float32.
        sigma = self.sigma.astype(np.float64, copy=False)
        return self._csc(sigma**2, self._unit_factor(unit) ** 2)

    @staticmethod
    def _unit_factor(unit: str) -> float:
        """Return the linear scale for a unit choice; variance exports square it."""
        if unit == "mev_per_g":
            return 1.0
        if unit == "gy":
            return GY_PER_MEV_PER_G
        raise ValueError(f"unknown unit {unit!r}; expected 'mev_per_g' or 'gy'")

    def _csc(self, values: np.ndarray, factor: float) -> csc_array:
        from scipy.sparse import csc_array

        data = values if factor == 1.0 else values * factor
        return csc_array((data, self.indices, self.indptr), shape=(self.n_voxels, self.n_beamlets))


@dataclass
class DijAssembler:
    """Assembles finalized dense blocks into one sparse :class:`DijResult`.

    Blocks arrive in ascending, gap-free beamlet order (the engines iterate groups
    in order); ``finalize`` checks complete coverage. With ``t = truncation *
    column_max``, an entry with ``dose >= t`` and nonzero dose is kept unchanged in
    both modes. ``truncation_mode`` decides the rest:

    ``"hard"`` (default)
        Entries below ``t`` are dropped. This biases the low-dose tail, and by an
        amount that grows with the histories per beamlet: at low statistics a
        single hit in a tail voxel exceeds ``t`` and survives, at high statistics
        the tail converges below ``t`` and is dropped whole (body dose kept
        0.992 / 0.979 / 0.947 / 0.894 at 20k / 40k / 80k / 160k histories per
        beamlet on a TG-119 arc, while the untruncated matrix is independent of the
        histories within 0.03 %).
    ``"stochastic"``
        Entries below ``t`` play Russian roulette,
        :func:`~pyradmc.physics.roulette.roulette_dij_entry`: kept with
        probability ``dose / t`` and then stored as ``t``, with sigma
        ``sqrt(s^2 t / m + t (t - m))``. Every stored value has expectation equal
        to the scored dose, so for non-negative scores column sums and plan doses
        are unbiased for every history count — the importance sampling of the dose
        calculation matrix of
        Thieke et al., Med. Phys. 29 (2002) 676 (doi:10.1118/1.1469633). The
        matrix gains the roulette's variance ``m (t - m)`` per tail entry, which
        the stored sigma carries in expectation. The draw for the entry in voxel
        ``v`` of column ``j`` is a pure function of ``(seed, j, v)`` on its own
        salted stream (:data:`DIJ_ROULETTE_SALT`), so the matrix is
        bit-reproducible for a seed and invariant to how columns are grouped into
        blocks; ``seed`` is required in this mode and set by the engines to the
        run seed. The column index is the one within this assembly (one
        ``run_dij`` call): calls with the same seed share their uniforms column by
        column, as they share their transport streams.

    ``truncation = 0`` keeps every positive entry in both modes, byte-identically.
    Negative entries are dropped in both modes and at every threshold, and
    ``column_max`` is the positive maximum: a signed column (negative-weight
    sources) loses its negative part whatever the statistics, so the unbiasedness
    above is for non-negative scores.
    """

    grid_shape: tuple[int, int, int]
    n_beamlets: int
    n_histories_per_beamlet: int
    n_batches: int
    truncation: float
    correlated: bool = False
    scoring_mode: str = "dose_to_medium"
    provenance: RunProvenance | None = None
    """Passed straight through to the assembled :class:`DijResult`; the engines set
    it, hand-built assemblers (test instruments) need not."""
    truncation_mode: TruncationMode = "hard"
    """``"hard"`` (default, the shipped behaviour) or ``"stochastic"``; see above."""
    seed: int | None = None
    """Seed of the stochastic mode's roulette stream; the engines set the run seed.
    Required for ``"stochastic"``, ignored by ``"hard"``."""
    region_tallies: dict[str, RegionTally] | None = None
    """Passed straight through to the assembled :class:`DijResult`: tallies are
    scored before truncation, so the assembler never touches them."""
    voxel_mask: npt.NDArray[np.bool_] | None = None
    """Voxels to store (:func:`dij_voxel_mask`), ``None`` for all. Applied by
    :meth:`add_block`, after the column maximum is taken."""
    storage: DijStorage = "full"
    """Number formats of the stored entries (:data:`STORAGE_DTYPES`)."""
    _next_beamlet: int = 0
    _indices: list[np.ndarray] = field(default_factory=list)
    _dose: list[np.ndarray] = field(default_factory=list)
    _sigma: list[np.ndarray] = field(default_factory=list)
    _counts: list[int] = field(default_factory=list)

    def __post_init__(self) -> None:
        """Validate the truncation threshold and mode."""
        check_truncation(self.truncation, self.truncation_mode)
        if self.truncation_mode == "stochastic" and self.seed is None:
            raise ValueError("truncation_mode='stochastic' needs the run seed (seed=...)")
        check_storage(self.storage)
        n_voxels = math.prod(self.grid_shape)
        if self.storage == "compact" and n_voxels > np.iinfo(np.int32).max:
            raise ValueError(f"{n_voxels} voxels exceed the int32 index of storage='compact'")

    def _append(self, idx: np.ndarray, dose: np.ndarray, sigma: np.ndarray) -> None:
        """Store one column's kept entries, less those outside the mask."""
        if self.voxel_mask is not None:
            inside = self.voxel_mask.ravel()[idx]
            idx, dose, sigma = idx[inside], dose[inside], sigma[inside]
        index_type, value_type = STORAGE_DTYPES[self.storage]
        self._indices.append(idx.astype(index_type))
        self._dose.append(dose.astype(value_type, copy=False))
        self._sigma.append(sigma.astype(value_type, copy=False))
        self._counts.append(int(idx.size))

    def add_block(self, start: int, dose: np.ndarray, sigma: np.ndarray) -> None:
        """Truncate and append a dense block whose first beamlet is column ``start``."""
        if start != self._next_beamlet:
            raise RuntimeError(f"block starts at {start}, expected {self._next_beamlet}")
        if dose.shape != sigma.shape or dose.ndim != 2:
            raise ValueError("dose and sigma must be matching (n_beamlets, n_voxels) blocks")
        if self.truncation_mode == "stochastic":
            self._add_block_stochastic(start, dose, sigma)
            return
        for row_dose, row_sigma in zip(dose, sigma, strict=True):
            col_max = float(row_dose.max(initial=0.0))
            keep = row_dose >= self.truncation * col_max
            keep &= row_dose > 0.0
            idx = np.flatnonzero(keep)
            self._append(idx, row_dose[idx], row_sigma[idx])
        self._next_beamlet += dose.shape[0]

    def _add_block_stochastic(self, start: int, dose: np.ndarray, sigma: np.ndarray) -> None:
        """Roulette-truncate a block; column ``start + row`` keys its own stream."""
        assert self.seed is not None  # __post_init__ enforces it for this mode
        n_voxels = dose.shape[1]
        for row, (row_dose, row_sigma) in enumerate(zip(dose, sigma, strict=True)):
            col_max = float(row_dose.max(initial=0.0))
            threshold = self.truncation * col_max
            has_tail = bool(np.any((row_dose > 0.0) & (row_dose < threshold)))
            # No tail, no draw: the stream is only read where the rule consults it.
            u = (
                _roulette_uniforms(self.seed, start + row, n_voxels)
                if has_tail
                else np.zeros(n_voxels, dtype=np.float64)
            )
            value, stored = _roulette_row(row_dose, row_sigma, threshold, u)
            idx = np.flatnonzero(value > 0.0)
            self._append(idx, value[idx], stored[idx])
        self._next_beamlet += dose.shape[0]

    def add_sparse_block(
        self,
        start: int,
        counts: np.ndarray,
        indices: np.ndarray,
        dose: np.ndarray,
        sigma: np.ndarray,
    ) -> None:
        """Append an **already-truncated** sparse block of ``len(counts)`` columns.

        The device backend truncates and compacts each group on the GPU and hands
        back the CSC arrays directly (``indices``/``dose``/``sigma`` concatenated in
        column order, each column's row indices sorted ascending) with the per-column
        entry ``counts``. This assembler then only concatenates groups — the same
        result :meth:`add_block` would build from the dense dose maps, without the
        dense readback. ``counts`` sums to the block's entry total; the caller is
        responsible for having applied :attr:`truncation` under
        :attr:`truncation_mode`, and :attr:`voxel_mask`.

        The arrays are kept, not copied, and a matrix of one block is returned as
        they are: hand over arrays that nothing else writes to.
        """
        if start != self._next_beamlet:
            raise RuntimeError(f"block starts at {start}, expected {self._next_beamlet}")
        counts = np.asarray(counts, dtype=np.int64)
        if int(counts.sum()) != int(indices.size):
            raise ValueError("counts do not sum to the number of sparse entries")
        index_type, value_type = STORAGE_DTYPES[self.storage]
        self._indices.append(np.asarray(indices, dtype=index_type))
        self._dose.append(np.asarray(dose, dtype=value_type))
        self._sigma.append(np.asarray(sigma, dtype=value_type))
        self._counts.extend(int(c) for c in counts)
        self._next_beamlet += int(counts.size)

    def finalize(
        self,
        energy_emitted: float,
        energy_deposited: float,
        energy_escaped: float,
        energy_unscored: float = 0.0,
    ) -> DijResult:
        """Concatenate the columns into CSC arrays and close the books.

        The energy tallies are the *engine's* to close, not the assembler's: a
        kernel backend keeps them in exact integer quanta so that the books, like
        the matrix, are invariant to how beamlets were grouped into blocks.
        """
        if self._next_beamlet != self.n_beamlets:
            raise RuntimeError(f"assembled {self._next_beamlet}/{self.n_beamlets} beamlet columns")
        indptr = np.zeros(self.n_beamlets + 1, dtype=np.int64)
        np.cumsum(self._counts, out=indptr[1:])
        index_type, value_type = STORAGE_DTYPES[self.storage]
        return DijResult(
            grid_shape=self.grid_shape,
            n_beamlets=self.n_beamlets,
            n_histories_per_beamlet=self.n_histories_per_beamlet,
            n_batches=self.n_batches,
            truncation=self.truncation,
            indptr=indptr,
            indices=_join_blocks(self._indices, index_type),
            dose=_join_blocks(self._dose, value_type),
            sigma=_join_blocks(self._sigma, value_type),
            energy_emitted=energy_emitted,
            energy_deposited=energy_deposited,
            energy_escaped=energy_escaped,
            energy_unscored=energy_unscored,
            correlated=self.correlated,
            scoring_mode=self.scoring_mode,
            provenance=self.provenance,
            truncation_mode=self.truncation_mode,
            region_tallies=self.region_tallies,
            voxel_mask=self.voxel_mask,
            storage=self.storage,
        )
