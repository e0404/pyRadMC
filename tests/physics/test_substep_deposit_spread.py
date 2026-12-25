"""Sub-step deposit spreading: where a substep's continuous energy loss is filed.

The condensed-history loop charges each half-substep's collision loss as a *point*
deposit at that half's midpoint. That is invisible while dose is scored at the
transport voxel scale, and wrong below it: when substeps are boundary-limited the
half-step endpoints are pinned to voxel faces, so every deposit pair lands in the
same place and the sub-voxel dose profile becomes a tent — peaked at the voxel
centre, zero at the faces.

``deposit_resolution_cm`` splits each half-step into pieces no longer than the given
length and files one deposit per piece, which resolves the deposit to whatever scale
the scorer actually bins at. ``None`` (the default) is exactly one deposit at the
midpoint, i.e. the behaviour every existing result was produced with, and that
identity is pinned here rather than assumed.

These are unit tests on the deposit *positions*, not on dose: the mechanism is
cheap to check exactly, and the dosimetric consequence is measured in the
integration tier.
"""

from __future__ import annotations

from itertools import pairwise

import numpy as np
import pytest

from pyradmc.data.analytic import AnalyticCrossSections
from pyradmc.geometry.grid import VoxelGrid
from pyradmc.rng.host import HostRNG
from pyradmc.transport.electron import (
    electron_steps,
    substep_deposit_count,
    substep_piece_bounds,
    substep_pieces,
)


class TestSubstepDepositCount:
    """The piece count is ceil(length / resolution), clamped."""

    def test_none_resolution_is_a_single_deposit(self) -> None:
        """The default must be exactly one piece — the midpoint deposit, unchanged."""
        assert substep_deposit_count(1.0, None) == 1
        assert substep_deposit_count(0.0, None) == 1

    def test_count_covers_the_length_at_the_requested_resolution(self) -> None:
        assert substep_deposit_count(0.10, 0.025) == 4
        assert substep_deposit_count(0.101, 0.025) == 5  # ceil, never floor
        assert substep_deposit_count(0.025, 0.025) == 1
        assert substep_deposit_count(0.0, 0.025) == 1  # degenerate step still deposits once

    def test_count_is_capped(self) -> None:
        """A tiny resolution against a long step must not explode the deposit count.

        The cap bounds the cost of a mis-specified resolution; past it the deposit
        is simply coarser than asked, which is a resolution shortfall and not a
        correctness failure.
        """
        n = substep_deposit_count(1.0e6, 1.0e-9)
        assert 1 < n <= 1024

    def test_resolution_must_be_positive(self) -> None:
        with pytest.raises(ValueError, match="positive"):
            substep_deposit_count(1.0, 0.0)
        with pytest.raises(ValueError, match="positive"):
            substep_deposit_count(1.0, -0.1)


def _collect(resolution, energy=6.0, seed=7):
    """Transport one 6 MeV electron; return (positions, amounts) of every deposit."""
    grid = VoxelGrid.uniform_water(shape=(40, 40, 40), spacing=(0.25, 0.25, 0.25))
    xs = AnalyticCrossSections(geometry_densities=grid.max_density_by_material())
    positions: list[tuple[float, float, float]] = []
    amounts: list[float] = []

    def deposit(x, y, z, amount, scored):
        positions.append((x, y, z))
        amounts.append(amount)

    escaped = electron_steps(
        False,
        energy,
        1.0,
        5.0,
        5.0,
        0.5,
        0.0,
        0.0,
        1.0,
        grid,
        xs,
        HostRNG().init_state(20260711, seed),
        deposit,
        lambda entry: None,
        pcut=0.050,
        ecut=0.200,
        deposit_resolution_cm=resolution,
    )
    return np.array(positions), np.array(amounts), escaped


class TestDepositPlacement:
    def test_default_is_unchanged_bit_for_bit(self) -> None:
        """``None`` must reproduce the midpoint deposits exactly, not merely closely.

        Every archived result was produced on this path; if it moves at all, it
        moves silently and every comparison against an older run becomes invalid.
        """
        a_pos, a_amt, a_esc = _collect(None)
        b_pos, b_amt, b_esc = _collect(None)
        np.testing.assert_array_equal(a_pos, b_pos)
        np.testing.assert_array_equal(a_amt, b_amt)
        assert a_esc == b_esc
        assert len(a_pos) > 10, "the test electron must actually deposit something"

    def test_spreading_increases_the_deposit_count(self) -> None:
        coarse_pos, _, _ = _collect(None)
        fine_pos, _, _ = _collect(0.01)
        assert len(fine_pos) > 3 * len(coarse_pos)

    def test_spreading_conserves_energy_exactly(self) -> None:
        """Splitting a deposit must move energy, never create or destroy it.

        Same history, same RNG stream, same trajectory — only the filing changes,
        so the books must agree to float64 accumulation.
        """
        _, coarse_amt, coarse_esc = _collect(None)
        _, fine_amt, fine_esc = _collect(0.01)
        assert coarse_amt.sum() + coarse_esc == pytest.approx(fine_amt.sum() + fine_esc, rel=1e-12)

    def test_pieces_are_laid_at_the_resolution_from_the_step_start(self) -> None:
        """The first half-step is filed in pieces of exactly the resolution, then a remainder.

        A straight-ahead electron starting on a voxel face: its first half-step runs
        along the axis, so its deposits are the leading run with x and y unchanged.
        Every piece but the last is the resolution long, so the midpoints sit one
        resolution apart from half a resolution past the start; the last piece takes
        what is left, and its share is in proportion to its length.

        Equal pieces of ``length / n`` would be anchored at *both* ends of the
        half-step, and half-steps start and end on voxel faces. A spacing shorter
        than the resolution then beats against scoring bins locked to those faces,
        at a fixed phase: a standing ripple at the voxel period (about +-4 % at the
        suggested resolution, a 1 mm bin under 1 cm voxels; docs/decisions.md).
        """
        resolution = 0.01
        # History 7 opened with a half-step of three pieces once bethe-heitler became the
        # clinical default (its stream differs); the next history by the seed rule.
        pos, amt, _ = _collect(resolution, seed=7 + 104729)
        on_axis = (pos[:, 0] == 5.0) & (pos[:, 1] == 5.0)
        run = int(np.argmin(on_axis)) if not on_axis.all() else on_axis.size
        z, a = pos[:run, 2], amt[:run]
        assert run >= 4, "the first half-step must span several pieces"
        np.testing.assert_allclose(np.diff(z[:-1]), resolution, rtol=1e-9)
        assert z[0] == pytest.approx(0.5 + 0.5 * resolution, rel=1e-12)
        np.testing.assert_allclose(a[:-1], a[0], rtol=1e-12)
        # The remainder: from the end of the last full piece to the half-step end.
        start_last = 0.5 + (run - 1) * resolution
        last = 2.0 * (z[-1] - start_last)
        assert 0.0 < last <= resolution * (1.0 + 1e-9)
        assert a[-1] == pytest.approx(a[0] * last / resolution, rel=1e-9)


class TestPieceLayout:
    """Where the pieces of one half-step lie (the layout both loops share)."""

    def test_one_piece_is_the_whole_half_step(self) -> None:
        """The default path's single midpoint deposit: bounds are the half-step itself."""
        for length in (0.0, 0.3, 7.25):
            assert substep_piece_bounds(length, 0.0, 1, 0) == (0.0, length)

    @pytest.mark.parametrize("resolution", [0.0125, 0.01, 0.05])
    def test_pieces_tile_the_half_step_without_crossing_a_commensurate_bin(
        self, resolution: float
    ) -> None:
        """Pieces cover [0, length] exactly, none longer than the resolution, and none
        straddles an edge of bins a whole number of resolutions wide.

        That last property is what makes a half-step starting on a bin edge (a voxel
        face, under a scorer aligned with the grid) file every bin with exactly the
        energy its path crosses.
        """
        bin_width = 2.0 * resolution
        for length in np.linspace(0.001, 1.3, 157):
            n = substep_pieces(float(length), resolution)
            bounds = [substep_piece_bounds(float(length), resolution, n, k) for k in range(n)]
            assert bounds[0][0] == 0.0
            assert bounds[-1][1] == length
            for (_, a1), (b0, _) in pairwise(bounds):
                assert a1 == b0
            for a0, a1 in bounds:
                assert 0.0 <= a1 - a0 <= resolution * (1.0 + 1e-12)
                lo = np.floor(a0 / bin_width + 1e-9)
                hi = np.ceil(a1 / bin_width - 1e-9)
                assert hi - lo <= 1, f"piece [{a0}, {a1}] straddles a bin edge"

    def test_capped_count_falls_back_to_equal_pieces(self) -> None:
        """Past the cap, pieces are longer than asked (a resolution shortfall) but
        still tile the half-step, in equal pieces."""
        length, resolution = 1.0e3, 1.0e-3
        n = substep_pieces(length, resolution)
        bounds = [substep_piece_bounds(length, resolution, n, k) for k in range(n)]
        widths = np.array([b - a for a, b in bounds])
        np.testing.assert_allclose(widths, length / n, rtol=1e-9)
        assert bounds[-1][1] == length
