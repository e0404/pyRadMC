"""Dij scoring: batched per-beamlet accumulation and sparse assembly.

The scorer is the per-column generalization of BatchedDoseScorer: dose *and*
dose-squared per batch per beamlet, so every Dij column carries a sigma
(AGENTS.md 2.4). The assembler turns dense column blocks into the sparse Dij,
applying the truncation threshold of AGENTS.md 2.8 — whose dosimetric effect is
tested in the dij tier against DVH endpoints, not here and never via a norm.
"""

from __future__ import annotations

import warnings
import weakref

import numpy as np
import pytest

from pyradmc import GY_PER_MEV_PER_G
from pyradmc.geometry.grid import VoxelGrid
from pyradmc.scoring.dij import BatchedBeamletScorer, DijAssembler, DijResult


def _grid() -> VoxelGrid:
    return VoxelGrid.uniform_water(shape=(2, 2, 2), spacing=(1.0, 1.0, 1.0))


# The threshold this module was designed at (the photon default until 2026-12-10);
# its counts and tail sizes assume it, so it is passed explicitly.
THRESHOLD = 1.0e-3
N_VOX = 8


class TestBatchedBeamletScorer:
    def test_deposits_land_in_their_beamlet_column(self) -> None:
        scorer = BatchedBeamletScorer(_grid(), n_batches=1, n_beamlets=2)
        scorer.deposit(0, 0, 0, 0, 3.0)
        scorer.deposit(1, 1, 1, 1, 5.0)
        scorer.end_batch(n_histories=1)
        block = scorer.finalize()
        # Water at 1 g/cm^3, 1 cm^3 voxels: dose in MeV/g equals energy in MeV.
        assert block.dose[0, 0] == pytest.approx(3.0)
        assert block.dose[1, N_VOX - 1] == pytest.approx(5.0)
        assert np.count_nonzero(block.dose) == 2

    def test_flat_voxel_index_is_c_order(self) -> None:
        """(ix, iy, iz) flattens C-order, matching the engines' edep layout."""
        scorer = BatchedBeamletScorer(_grid(), n_batches=1, n_beamlets=1)
        scorer.deposit(0, 1, 0, 1, 1.0)  # flat = (1*2 + 0)*2 + 1 = 5
        scorer.end_batch(n_histories=1)
        assert scorer.finalize().dose[0, 5] == pytest.approx(1.0)

    def test_dose_is_per_emitted_history_of_that_beamlet(self) -> None:
        scorer = BatchedBeamletScorer(_grid(), n_batches=1, n_beamlets=1)
        scorer.deposit(0, 0, 0, 0, 6.0)
        scorer.end_batch(n_histories=4)
        assert scorer.finalize().dose[0, 0] == pytest.approx(1.5)

    def test_sigma_from_batch_spread(self) -> None:
        """Two batches a, b: sigma of the mean is |a - b| / 2, per column."""
        scorer = BatchedBeamletScorer(_grid(), n_batches=2, n_beamlets=2)
        scorer.deposit(0, 0, 0, 0, 1.0)
        scorer.end_batch(n_histories=1)
        scorer.deposit(0, 0, 0, 0, 3.0)
        scorer.end_batch(n_histories=1)
        block = scorer.finalize()
        assert block.dose[0, 0] == pytest.approx(2.0)
        assert block.sigma[0, 0] == pytest.approx(1.0)
        assert block.sigma[1].max() == 0.0  # untouched column: no spread

    def test_deposit_block_matches_pointwise_deposits(self) -> None:
        a = BatchedBeamletScorer(_grid(), n_batches=1, n_beamlets=2)
        b = BatchedBeamletScorer(_grid(), n_batches=1, n_beamlets=2)
        energies = np.zeros((2, N_VOX))
        a.deposit(0, 0, 1, 0, 2.5)
        energies[0, 2] = 2.5
        a.deposit(1, 1, 1, 1, 0.5)
        energies[1, 7] = 0.5
        b.deposit_block(energies)
        for s in (a, b):
            s.end_batch(n_histories=2)
        ra, rb = a.finalize(), b.finalize()
        np.testing.assert_array_equal(ra.dose, rb.dose)
        assert ra.energy_deposited == pytest.approx(rb.energy_deposited)

    def test_energy_deposited_is_exact_bookkeeping(self) -> None:
        scorer = BatchedBeamletScorer(_grid(), n_batches=1, n_beamlets=2)
        scorer.deposit(0, 0, 0, 0, 1.25)
        scorer.deposit(1, 0, 0, 0, 0.75)
        scorer.end_batch(n_histories=1)
        assert scorer.finalize().energy_deposited == pytest.approx(2.0)

    def test_batch_protocol_is_enforced(self) -> None:
        scorer = BatchedBeamletScorer(_grid(), n_batches=2, n_beamlets=1)
        scorer.end_batch(n_histories=1)
        with pytest.raises(RuntimeError):
            scorer.finalize()
        scorer.end_batch(n_histories=1)
        with pytest.raises(RuntimeError):
            scorer.end_batch(n_histories=1)

    def test_deposit_at_routes_by_position_with_unscored_bucket(self) -> None:
        """Position-based deposits: inside the scoring grid they land in the
        beamlet's column at the C-order flat index; outside (but inside the CT)
        they go to the unscored ledger, never clamped into an edge voxel."""
        from pyradmc.scoring.grid import ScoringGrid

        grid = _grid()  # transport: [0, 2)^3
        sg = ScoringGrid.rebin(
            grid, shape=(1, 2, 2), spacing=(1.0, 1.0, 1.0), origin=(0.0, 0.0, 0.0)
        )
        scorer = BatchedBeamletScorer(sg, n_batches=1, n_beamlets=2)
        scorer.deposit_at(1, 0.5, 1.5, 0.5, 3.0)  # scoring voxel (0,1,0) -> flat 2
        scorer.deposit_at(0, 1.5, 0.5, 0.5, 5.0)  # x >= 1: outside the scoring grid
        scorer.end_batch(n_histories=1)
        block = scorer.finalize()

        assert block.dose[1, 2] == pytest.approx(3.0)
        assert np.count_nonzero(block.dose) == 1
        assert block.energy_deposited == pytest.approx(3.0)
        assert block.energy_unscored == pytest.approx(5.0)


class TestDijAssembler:
    def _assemble(self, dose: np.ndarray, sigma: np.ndarray, truncation: float):
        n_beamlets = dose.shape[0]
        asm = DijAssembler(
            grid_shape=(2, 2, 2),
            n_beamlets=n_beamlets,
            n_histories_per_beamlet=10,
            n_batches=2,
            truncation=truncation,
        )
        asm.add_block(0, dose, sigma)
        return asm.finalize(
            energy_emitted=1.0, energy_deposited=float(dose.sum()), energy_escaped=0.0
        )

    def test_truncation_drops_below_relative_column_max(self) -> None:
        dose = np.zeros((1, N_VOX))
        dose[0, :4] = [10.0, 10.0e-3, 9.0e-3, 0.0]  # threshold at 1e-3 * 10 = 1e-2
        dij = self._assemble(dose, np.zeros_like(dose), THRESHOLD)
        kept = dij.column_dense(0).ravel()
        assert kept[0] == pytest.approx(10.0)
        assert kept[1] == pytest.approx(10.0e-3)  # exactly at threshold: kept
        assert kept[2] == 0.0  # below threshold: truncated
        assert dij.indices.size == 2

    def test_truncation_is_per_column(self) -> None:
        dose = np.zeros((2, N_VOX))
        dose[0, 0] = 100.0
        dose[1, 0] = 1.0
        dose[1, 1] = 5.0e-3  # above 1e-3 of *its own* column max, kept
        dij = self._assemble(dose, np.zeros_like(dose), THRESHOLD)
        assert dij.column_dense(1).ravel()[1] == pytest.approx(5.0e-3)

    def test_zero_truncation_keeps_every_nonzero_entry(self) -> None:
        dose = np.zeros((1, N_VOX))
        dose[0, :3] = [1.0, 1.0e-9, 1.0e-12]
        dij = self._assemble(dose, np.zeros_like(dose), truncation=0.0)
        assert dij.indices.size == 3

    def test_sigma_stays_aligned_with_kept_entries(self) -> None:
        dose = np.zeros((1, N_VOX))
        sigma = np.zeros((1, N_VOX))
        dose[0, :3] = [1.0, 0.5, 1.0e-5]
        sigma[0, :3] = [0.1, 0.05, 0.9]
        dij = self._assemble(dose, sigma, THRESHOLD)
        np.testing.assert_allclose(dij.sigma_dense(0).ravel()[:2], [0.1, 0.05])
        assert dij.sigma_dense(0).ravel()[2] == 0.0

    def test_multi_block_assembly_and_weighted_dose(self) -> None:
        asm = DijAssembler(
            grid_shape=(2, 2, 2),
            n_beamlets=3,
            n_histories_per_beamlet=10,
            n_batches=2,
            truncation=0.0,
        )
        dose = np.arange(3 * N_VOX, dtype=float).reshape(3, N_VOX) + 1.0
        asm.add_block(0, dose[:2], np.zeros((2, N_VOX)))
        asm.add_block(2, dose[2:], np.zeros((1, N_VOX)))
        dij = asm.finalize(energy_emitted=1.0, energy_deposited=0.0, energy_escaped=0.0)
        weights = np.array([1.0, 0.0, 2.0])
        expected = (weights[:, None] * dose).sum(axis=0).reshape(2, 2, 2)
        np.testing.assert_allclose(dij.dose_for_weights(weights), expected)

    def test_blocks_must_cover_all_beamlets_exactly_once(self) -> None:
        asm = DijAssembler(
            grid_shape=(2, 2, 2),
            n_beamlets=2,
            n_histories_per_beamlet=10,
            n_batches=2,
            truncation=0.0,
        )
        asm.add_block(0, np.zeros((1, N_VOX)), np.zeros((1, N_VOX)))
        with pytest.raises(RuntimeError):
            asm.finalize(energy_emitted=1.0, energy_deposited=0.0, energy_escaped=0.0)

    def _sparse(self, blocks: list[tuple[np.ndarray, ...]]) -> DijAssembler:
        asm = DijAssembler(
            grid_shape=(2, 2, 2),
            n_beamlets=len(blocks),
            n_histories_per_beamlet=10,
            n_batches=2,
            truncation=0.0,
        )
        for j, (idx, dose, sigma) in enumerate(blocks):
            asm.add_sparse_block(j, np.array([idx.size]), idx, dose, sigma)
        return asm

    def test_a_single_sparse_block_is_not_copied(self) -> None:
        """A VHEE field's matrix is gigabytes: one block *is* the result."""
        idx, dose, sigma = np.array([1, 3]), np.array([2.0, 1.0]), np.array([0.2, 0.1])
        dij = self._sparse([(idx, dose, sigma)]).finalize(1.0, 0.0, 0.0)
        assert np.shares_memory(dij.indices, idx)
        assert np.shares_memory(dij.dose, dose)
        assert np.shares_memory(dij.sigma, sigma)

    def test_finalize_releases_the_blocks_it_joined(self) -> None:
        """Joining must not hold the blocks and the joined matrix at once."""
        blocks = [
            (np.array([1, 3]), np.array([2.0, 1.0]), np.array([0.2, 0.1])),
            (np.array([0]), np.array([4.0]), np.array([0.4])),
        ]
        refs = [weakref.ref(a) for block in blocks for a in block]
        asm = self._sparse(blocks)
        del blocks
        first = asm.finalize(1.0, 0.0, 0.0)
        assert all(ref() is None for ref in refs)
        again = asm.finalize(1.0, 0.0, 0.0)  # still repeatable
        for dij in (first, again):
            np.testing.assert_array_equal(dij.indptr, [0, 2, 3])
            np.testing.assert_array_equal(dij.indices, [1, 3, 0])
            np.testing.assert_array_equal(dij.dose, [2.0, 1.0, 4.0])
            np.testing.assert_array_equal(dij.sigma, [0.2, 0.1, 0.4])

    def test_csc_export_matches_dense_columns(self) -> None:
        rng = np.random.default_rng(3)
        dose = rng.random((3, N_VOX))
        dose[dose < 0.3] = 0.0
        dij = self._assemble_multi(dose)
        csc = dij.dose_csc()
        assert csc.shape == (N_VOX, 3)
        for j in range(3):
            np.testing.assert_allclose(
                np.asarray(csc[:, [j]].todense()).ravel(), dij.column_dense(j).ravel()
            )

    def _assemble_multi(self, dose: np.ndarray):
        asm = DijAssembler(
            grid_shape=(2, 2, 2),
            n_beamlets=dose.shape[0],
            n_histories_per_beamlet=10,
            n_batches=2,
            truncation=0.0,
        )
        asm.add_block(0, dose, np.zeros_like(dose))
        return asm.finalize(energy_emitted=1.0, energy_deposited=0.0, energy_escaped=0.0)


class TestDijConsumerHooks:
    """The adapter-facing exports: absolute calibration and the variance caveat.

    Column doses are MeV/g per emitted history; a planning consumer (the pyRadPlan
    adapter) needs them in Gy per history so its own particles-per-MU scaling can
    apply downstream, and needs the per-entry variance for ``physical_dose_var`` —
    with the caveat attached when the Dij was sampled correlated.
    """

    def _dij(self, correlated: bool) -> DijResult:
        return DijResult(
            grid_shape=(2, 2, 2),
            n_beamlets=2,
            n_histories_per_beamlet=4,
            n_batches=2,
            truncation=THRESHOLD,
            indptr=np.array([0, 2, 3]),
            indices=np.array([0, 5, 7]),
            dose=np.array([1.0, 2.0, 3.0]),
            sigma=np.array([0.1, 0.2, 0.3]),
            energy_emitted=1.0,
            energy_deposited=1.0,
            energy_escaped=0.0,
            correlated=correlated,
        )

    def test_gray_constant_is_the_exact_si_conversion(self) -> None:
        """1 MeV/g = e * 1e6 J / 1e-3 kg with the exact SI elementary charge.

        The constant is the correctly rounded decimal (the float product of the
        three factors differs in the last ulp, hence approx for the derivation).
        """
        assert GY_PER_MEV_PER_G == 1.602176634e-10
        assert pytest.approx(1.602176634e-19 * 1.0e6 * 1.0e3, rel=1e-15) == GY_PER_MEV_PER_G

    def test_dose_and_sigma_in_gray_scale_exactly(self) -> None:
        """unit='gy' is the same matrix times the exact constant, entry for entry."""
        dij = self._dij(correlated=False)
        np.testing.assert_array_equal(
            dij.dose_csc(unit="gy").data, dij.dose_csc().data * GY_PER_MEV_PER_G
        )
        np.testing.assert_array_equal(
            dij.sigma_csc(unit="gy").data, dij.sigma_csc().data * GY_PER_MEV_PER_G
        )

    def test_unknown_unit_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="unit"):
            self._dij(correlated=False).dose_csc(unit="cgy")

    def test_variance_is_sigma_squared_and_scales_quadratically(self) -> None:
        """Variance entries are sigma^2; in gray they carry the constant squared."""
        dij = self._dij(correlated=False)
        np.testing.assert_array_equal(dij.variance_csc().data, dij.sigma**2)
        np.testing.assert_array_equal(
            dij.variance_csc(unit="gy").data, dij.sigma**2 * GY_PER_MEV_PER_G**2
        )

    def test_variance_of_a_correlated_dij_carries_the_caveat(self) -> None:
        """Correlated columns are dependent: exporting per-entry variance warns.

         Per-column sigma stays valid for per-beamlet QA, but the known downstream
         use of a variance matrix is a cross-column combination (a plan-dose
         variance), which quadrature cannot give under correlated sampling
        . The caveat is a ``warnings.warn`` per the
         library output policy.
        """
        with pytest.warns(UserWarning, match="correlated"):
            self._dij(correlated=True).variance_csc()

    def test_variance_of_an_independent_dij_is_silent(self) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            self._dij(correlated=False).variance_csc()
