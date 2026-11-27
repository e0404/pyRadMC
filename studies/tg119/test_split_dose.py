"""The split dose model (``split_dose.py``): open beamlets from a Dij, the rest fresh MC.

``python -m pytest studies/tg119/test_split_dose.py`` from the repository root. Warp's
CPU device only: nothing here runs on CUDA.

1. Deterministic tiling. Per segment, the bixels counted open and the remainder pieces
   tile the field exactly (every bixel cell covered once, areas summing to the field),
   and every focal ray through a bixel counted open crosses no collimator material at
   the default guard: its chord through the segment's stack (and through the beamlet's
   retracted stack) is exactly 0, so its transmission is exactly 1. The guard-0 mutant
   counts bixels open whose rays clip a rounded tip, and must fail that.
2. Statistical equivalence (Warp CPU, 16^3 water): full-MC segment doses against split
   doses at equal histories per unit area, replicate-batched chi-square on a rebinned
   grid, with the power of three mutants.
3. Bookkeeping. The open-beamlet doses updated incrementally along a sequence of tip
   moves equal a rebuild from scratch to the float32 storage bound (not bit for bit:
   each write rounds a float64 sum to float32 once, and ``(a + b) - b`` need not
   round back to ``a``).
"""

from __future__ import annotations

import dataclasses
from types import SimpleNamespace

import fmo
import numpy as np
import plan as plan_module
import pytest
import scipy.sparse as sp
from case import (
    BIXEL,
    FIELD_U,
    FIELD_V,
    LEAF_EDGES,
    MACHINES,
    N_PAIRS,
    TIP_LIMIT,
    TO_MID,
    Case,
    beam_axes,
    beam_spectrum,
    focal_point,
    make_stack,
    voxel_centres,
)
from fmo import N_U, RETRACT, U_EDGES
from plan import SegmentPlan
from scipy import stats

from pyradmc.data.materials import WATER
from pyradmc.geometry.grid import VoxelGrid

wp = pytest.importorskip("warp")
wp.init()

import split_dose  # noqa: E402
from split_dose import (  # noqa: E402
    OpenDoses,
    SplitDoses,
    default_guard,
    open_mask,
    piece_rectangles,
    remainder_pieces,
    tile_pieces,
)

ROWS = np.asarray(LEAF_EDGES) / TO_MID  # leaf-row edges at the isocentre
U32 = 2.0**-24  # float32 unit roundoff


# --- 1. deterministic tiling and transmission ------------------------------------------


def _edge(j: int) -> float:
    """Bixel edge ``j`` at the MLC mid-plane."""
    return float(U_EDGES[j] * TO_MID)


def _tips() -> np.ndarray:
    """``(segments, N_PAIRS, 2)`` mid-plane tips covering the cases that matter.

    0: random openings, some rows closed and parked beyond the field's edge; 1: tips at
    bixel edges plus the default guard, off axis (the guard's boundary, still open);
    2: tips exactly at off-axis bixel edges (what the guard-0 mutant miscounts); 3:
    rows closed inside the field (touching tips), rows open beyond the field, and a
    narrow opening inside one bixel.
    """
    rng = np.random.default_rng(11)
    guard = default_guard()
    tips = np.empty((4, N_PAIRS, 2))
    centre = rng.uniform(-3.0, 3.0, N_PAIRS) * TO_MID
    half = rng.uniform(0.0, 3.0, N_PAIRS) * TO_MID
    tips[0, :, 0], tips[0, :, 1] = centre - half, centre + half
    closed = rng.random(N_PAIRS) < 0.3
    tips[0, closed] = -TIP_LIMIT
    j_lo = rng.integers(1, N_U // 2 - 1, N_PAIRS)
    j_hi = rng.integers(N_U // 2 + 1, N_U - 1, N_PAIRS)
    tips[1, :, 0] = U_EDGES[j_lo] * TO_MID - guard
    tips[1, :, 1] = U_EDGES[j_hi] * TO_MID + guard
    tips[2, :, 0] = U_EDGES[j_lo] * TO_MID
    tips[2, :, 1] = U_EDGES[j_hi] * TO_MID
    tips[3, :, 0], tips[3, :, 1] = -TIP_LIMIT, TIP_LIMIT
    tips[3, ::3] = 0.7 * TO_MID  # touching inside the field
    tips[3, 1, :] = (_edge(14) + 0.05, _edge(15) - 0.05)  # inside one bixel: none open
    return tips


def _layout_index(n_beams: int) -> np.ndarray:
    """``(beams, rows, columns)``: a beamlet column per bixel, holes outside a band."""
    index = np.full((n_beams, N_PAIRS, N_U), -1)
    keep = np.zeros((n_beams, N_PAIRS, N_U), dtype=bool)
    keep[:, 2 : N_PAIRS - 3, 3 : N_U - 4] = True
    keep[0, 5, 10:13] = False  # a hole: open bixels outside the layout
    index[keep] = np.arange(int(keep.sum()))
    return index


def _coverage(mask: np.ndarray, pieces) -> np.ndarray:
    """``(segments, rows, columns)``: how often each bixel cell is covered."""
    count = mask.astype(int)
    for s, i0, i1, j0, j1 in zip(*pieces, strict=True):
        count[s, i0:i1, j0:j1] += 1
    return count


@pytest.mark.parametrize("layout", [False, True])
@pytest.mark.parametrize("tiled", [False, True])
def test_open_bixels_and_pieces_tile_the_field(layout, tiled):
    """Every bixel cell once, no overlap; the areas sum to the field's."""
    tips = _tips()
    beams = np.array([0, 1, 0, 1])
    index = _layout_index(2) if layout else None
    mask = open_mask(tips, default_guard(), beams, index)
    pieces = remainder_pieces(mask)
    if tiled:
        pieces = tile_pieces(pieces)
        cells = (pieces.row_hi - pieces.row_lo) * (pieces.col_hi - pieces.col_lo)
        assert np.all(cells & (cells - 1) == 0)  # power-of-two cell counts
    np.testing.assert_array_equal(_coverage(mask, pieces), 1)
    _, _, width_u, width_v = piece_rectangles(pieces)
    bixel_area = BIXEL * (ROWS[1] - ROWS[0])
    for s in range(len(tips)):
        area = mask[s].sum() * bixel_area + np.sum((width_u * width_v)[pieces.segment == s])
        assert area == pytest.approx(FIELD_U * FIELD_V, rel=1e-12)
    assert mask[1].any() and mask[2].any()
    assert not mask[3, ::3].any() and not mask[3, 1].any()  # touching; inside one bixel
    if layout:  # the hole is not counted open, though its leaves are open
        assert not mask[0, 5, 10:13].any()


def _rays(angle: float, row: int, col: int, n: int, rng):
    """``n`` float64 focal rays through bixel ``(row, col)`` at the isocentre plane."""
    case = SimpleNamespace(iso=np.array([8.0, 8.0, 8.0]))
    u_axis, v_axis, _ = beam_axes(angle)
    u = rng.uniform(U_EDGES[col], U_EDGES[col + 1], n)
    v = rng.uniform(ROWS[row], ROWS[row + 1], n)
    points = case.iso + u[:, None] * u_axis + v[:, None] * v_axis
    focal = focal_point(case, angle)
    directions = points - focal
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    return case, np.tile(focal, (n, 1)), directions


def _open_chords(tips: np.ndarray, guard: float, machine, angle: float = 30.0) -> np.ndarray:
    """Largest chord (cm) any sampled ray through a bixel counted open cuts, per segment."""
    rng = np.random.default_rng(3)
    mask = open_mask(tips, guard)
    worst = np.zeros(len(tips))
    for s in range(len(tips)):
        stack = None
        for row, col in np.argwhere(mask[s]):
            case, origins, directions = _rays(angle, row, col, 400, rng)
            if stack is None:
                stack = make_stack(case, angle, tips[s], machine)
            worst[s] = max(worst[s], stack.path_lengths(origins, directions).max())
    return worst


@pytest.mark.parametrize("machine", ["mlc", "y"])
def test_rays_through_open_bixels_cross_no_material(machine):
    """Chord exactly 0 (transmission exactly 1) at the default guard, also at its boundary."""
    worst = _open_chords(_tips(), default_guard(), MACHINES[machine])
    np.testing.assert_array_equal(worst, 0.0)


def test_the_guard_0_mutant_clips_a_tip():
    """Without the guard, rays through bixels counted open cut the rounded tips."""
    worst = _open_chords(_tips(), 0.0, MACHINES["mlc"])
    assert worst[2] > 0.0  # tips exactly at off-axis bixel edges


def test_rays_through_beamlets_cross_no_material():
    """The beamlet Dij's retracted stack lets every ray of every bixel through untouched."""
    rng = np.random.default_rng(4)
    open_tips = np.tile([[-TIP_LIMIT - RETRACT, TIP_LIMIT + RETRACT]], (N_PAIRS, 1))
    for row, col in ((0, 0), (0, N_U - 1), (N_PAIRS - 1, 0), (N_PAIRS - 1, N_U - 1), (5, 7)):
        case, origins, directions = _rays(30.0, row, col, 2000, rng)
        stack = make_stack(case, 30.0, open_tips)
        np.testing.assert_array_equal(stack.path_lengths(origins, directions), 0.0)


def test_default_guard_is_the_tangent_bound():
    """``R (sqrt(1 + a^2) - 1)`` at the field's edge slope, plus the float32 allowance."""
    a = 0.5 * FIELD_U / 100.0
    expected = 8.0 * (np.sqrt(1.0 + a * a) - 1.0) + split_dose.FLOAT32_ALLOWANCE
    assert default_guard() == pytest.approx(expected, rel=1e-12)
    assert default_guard() < 0.02  # far below the closed side's 0.58 cm partial-chord band


# --- 2. statistical equivalence ---------------------------------------------------------
#
# The analytic cross-sections are water's only, so the collimators are the study's
# geometry (case.make_stack: rounded tips, focused sides, its slabs) in water at
# STACK_DENSITY: about 15 % transmission through a closed leaf, so that the leakage the
# remainder carries is a large share of the out-of-field dose. KERMA scoring
# (transport_electrons=False, a test instrument, AGENTS.md 2.10): the split is a
# partition of the primary fluence, which KERMA resolves; electrons would only blur it.

STACK_DENSITY = 6.0
PER_CM2 = 2000  # histories per cm^2 at the isocentre, both estimators
REPLICATES = 10  # independent seeds per estimator: the batches of the chi-square
ANGLES = np.array([0.0, 90.0])
APERTURE = {"aperture_sampling": 0.25}
# Rebinned grid: 2 cm along x and y (leaf travel and depth for both beams), the leaf-row
# axis z in two halves; 128 bins per segment (the profile bins of
# tests/dij/test_segmented_aperture_dij.py). Measured with the seeds below: the two pass
# cases give p from 0.06 to 0.91 over the binnings tried (2 to 16 cm blocks); finer bins
# miss the hard mutant (a coherent -1 % shift, below their 4.5 % per-bin sigma), coarser
# ones the dropped column (a local deficit). This one catches all three.
BLOCK = (2, 2, 8)
# The hard-truncation mutant's threshold, 10x the default. At this test's 500 histories
# per bixel, KERMA-scored on 1 cm voxels, every nonzero entry is at least one photon
# interaction, which clears 1e-3 of the column maximum: the default hard rule keeps
# 0.9993 of the open columns' dose here (0.986 at 5000 and 0.957 at 20000 histories per
# bixel, measured on this phantom; its bias grows with the histories, AGENTS.md 8), so
# at equal histories per area it is no mutant. 1e-2 keeps 0.966.
HARD_MUTANT = 1e-2


class _KermaCase(Case):
    """A water phantom case scored as KERMA."""

    @property
    def transport(self) -> dict:
        """KERMA: no electron transport."""
        return {"transport_electrons": False}


def _phantom() -> _KermaCase:
    grid = VoxelGrid.uniform_water(shape=(16, 16, 16), spacing=(1.0, 1.0, 1.0))
    target = np.zeros(grid.shape, dtype=bool)
    target[6:10, 6:10, 6:10] = True
    return _KermaCase(grid=grid, hu=np.zeros(grid.shape), structures={"OuterTarget": target},
                      objectives=[], iso=voxel_centres(grid, target).mean(axis=0))  # fmt: skip


def _water_stack(case, angle, tips, machine=MACHINES["mlc"]):
    stack = make_stack(case, angle, tips, machine)
    devices = tuple(dataclasses.replace(d, material=WATER, density=STACK_DENSITY)
                    for d in stack.devices)  # fmt: skip
    return dataclasses.replace(stack, devices=devices)


def _segment_tips() -> np.ndarray:
    """Return two segments' tips, at the isocentre (cm).

    Tips inside bixels, closed rows, a contact line in the field, and (segment 1) an
    opening beyond the beamlet layout's edge.
    """
    iso = np.full((2, N_PAIRS, 2), -0.5 * FIELD_U - 1.0)  # closed, parked beyond the field
    iso[0, 8:14] = [(-1.7, 1.3), (-1.9, 1.6), (-2.2, 1.1), (-1.3, 2.05), (-0.4, -0.4),
                    (-1.6, 0.9)]  # fmt: skip
    iso[1, 7:15] = [(-2.3, 0.2), (-2.1, 4.1), (-1.15, 1.8), (-0.7, 2.6), (-2.6, 2.4),
                    (1.0, 1.0), (-1.8, 0.35), (-2.0, 1.2)]  # fmt: skip
    return iso * TO_MID


@pytest.fixture(scope="module")
def split_runs():
    """Replicates of the full MC and of the split doses (and its mutants), rebinned."""
    from pyradmc.backends.warp.engine import WarpEngine
    from pyradmc.data.analytic import AnalyticCrossSections

    case = _phantom()
    xs = AnalyticCrossSections(geometry_densities=case.grid.max_density_by_material())
    engine = WarpEngine(grid=case.grid, cross_sections=xs, device="cpu")
    spectrum, tips = beam_spectrum(), _segment_tips()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(plan_module, "make_stack", _water_stack)
        patch.setattr(fmo, "make_stack", _water_stack)
        layout = fmo.beamlet_layout(case, ANGLES, margin=0.5)
        beamlets = fmo.beamlet_source(case, xs, spectrum, ANGLES, layout)
        plan = SegmentPlan(engine, xs, spectrum, case, ANGLES, tips, aperture=APERTURE)
        n_full = round(PER_CM2 * FIELD_U * FIELD_V)
        n_bixel = round(PER_CM2 * BIXEL * (ROWS[1] - ROWS[0]))
        keys = ("full", "split", "stochastic", "dropped", "hard", "leakless")
        out: dict[str, list] = {key: [] for key in keys}
        for r in range(REPLICATES):
            plan.seed = 1_000 + 100 * r
            out["full"].append(plan.segment_doses(n_full).toarray())
            dij_args = dict(seed=2_000 + r, scoring_grid=case.scoring, transport=case.transport)
            dij, _ = fmo.beamlet_dij(engine, beamlets, n_bixel, truncation=0.0, **dij_args)
            hard, _ = fmo.beamlet_dij(engine, beamlets, n_bixel, truncation=HARD_MUTANT,
                                      **dij_args)  # fmt: skip
            split = SplitDoses(plan, dij, layout, ANGLES, PER_CM2)
            plan.seed = 3_000 + 100 * r
            split.update(tips)
            open_doses = split.open.doses.numpy().astype(np.float64)
            remainder = split.remainder.numpy().astype(np.float64)
            out["split"].append(open_doses + remainder)
            dropped = open_doses.copy()
            dropped[:, 0] -= dij[:, _dropped_column(split)].toarray()[:, 0]
            out["dropped"].append(dropped + remainder)
            truncated = OpenDoses(hard, split.open.columns, device="cpu")
            truncated.set(split.open.mask)
            out["hard"].append(truncated.doses.numpy() + remainder)
            roulette, _ = fmo.beamlet_dij(engine, beamlets, n_bixel, truncation_mode="stochastic",
                                          **dij_args)  # fmt: skip
            production = OpenDoses(roulette, split.open.columns, device="cpu")
            production.set(split.open.mask)
            out["stochastic"].append(production.doses.numpy() + remainder)
            leakless = SplitDoses(plan, dij, layout, ANGLES, PER_CM2, piece_hook=_no_leakage)
            plan.seed = 3_000 + 100 * r  # the same remainder seeds
            leakless.update(tips)
            out["leakless"].append(open_doses + leakless.remainder.numpy())
    stats = {key: _replicate_stats([_rebin(m, case.grid.shape) for m in runs])
             for key, runs in out.items()}  # fmt: skip
    return SimpleNamespace(stats=stats, runs=out, split=split, shape=case.grid.shape)


def _dropped_column(split) -> int:
    """Return the Dij column of segment 0's open bixel nearest the field's centre."""
    rows, cols = np.nonzero(split.open.mask[0])
    k = np.argmin(np.abs(rows - 0.5 * N_PAIRS) + np.abs(cols - 0.5 * N_U))
    return int(split.open.columns[0, rows[k], cols[k]])


def _no_leakage(source):
    """Mutant: rays drawn outside the aperture region weigh 0 (the defensive share lost)."""
    table = source.aperture_table.copy()
    table[:, 0] = 0.0
    table.setflags(write=False)
    source._aperture_table = table
    source._aperture_flat = table.reshape(-1)
    return source


def _rebin(doses: np.ndarray, shape) -> np.ndarray:
    """``(voxels, segments)`` to ``(segments, bins)``: block means over ``BLOCK``."""
    split = [x for n, b in zip(shape, BLOCK, strict=True) for x in (n // b, b)]
    blocks = doses.T.reshape(-1, *shape).reshape(-1, *split).mean(axis=(2, 4, 6))
    return blocks.reshape(doses.shape[1], -1)


def _replicate_stats(runs: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Mean over the replicates and its standard error."""
    stack = np.stack(runs)
    return stack.mean(axis=0), stack.std(axis=0, ddof=1) / np.sqrt(len(runs))


def _p_value(a, b) -> float:
    """Batched chi-square p-value of two estimates, each from ``REPLICATES`` batches.

    The null of ``tests/conftest.py``'s ``assert_chi2_consistent_batched``: each bin's
    ``z^2`` is F(1, nu) with the Welch-Satterthwaite ``nu``, the sum of the bins'
    against the normal approximation of its first two moments. Bins: pooled dose above
    1 % of the segment's maximum.
    """
    (mean_a, sigma_a), (mean_b, sigma_b) = a, b
    pooled = 0.5 * (mean_a + mean_b)
    mask = (pooled > 0.01 * pooled.max(axis=1, keepdims=True)) & (sigma_a > 0) & (sigma_b > 0)
    va, vb = sigma_a[mask] ** 2, sigma_b[mask] ** 2
    nu = (va + vb) ** 2 / ((va**2 + vb**2) / (REPLICATES - 1))
    chi2 = np.sum((mean_a[mask] - mean_b[mask]) ** 2 / (va + vb))
    mean = np.sum(nu / (nu - 2.0))
    sd = np.sqrt(np.sum(2.0 * nu**2 * (nu - 1.0) / ((nu - 2.0) ** 2 * (nu - 4.0))))
    return float(stats.norm.sf((chi2 - mean) / sd))


@pytest.mark.parametrize("model", ["split", "stochastic"])
def test_split_doses_equal_the_full_monte_carlo(split_runs, model):
    """Full MC against open-beamlet Dij columns plus the fresh remainder.

    ``split``: the Dij at truncation 0; ``stochastic``: at the default threshold with
    Russian roulette (the split arm's default), unbiased too.
    """
    p = _p_value(split_runs.stats["full"], split_runs.stats[model])
    print(f"{model} vs full: p = {p:.3g}")
    assert p > 0.01


@pytest.mark.parametrize("mutant", ["leakless", "hard", "dropped"])
def test_the_comparison_catches_each_mutant(split_runs, mutant):
    """Power, same seeds: no leakage share, a hard-truncated Dij, one open column dropped."""
    p = _p_value(split_runs.stats["full"], split_runs.stats[mutant])
    print(f"{mutant} vs full: p = {p:.3g}")
    assert p < 0.01


def test_the_split_covers_open_bixels_and_remainder(split_runs):
    """The comparison exercises what it should: open columns, a layout edge, leakage."""
    split = split_runs.split
    assert split.open.mask[0].sum() >= 10 and split.open.mask[1].sum() >= 10
    _, pieces, calls, histories = split.log[-1]
    assert pieces > 20 and calls > 2 and histories > 0
    beyond = open_mask(_segment_tips(), split.guard) & (split.open.columns < 0)
    assert beyond[1].any()  # open leaves outside the layout: simulated in the remainder


# --- 3. bookkeeping ---------------------------------------------------------------------


def _random_dij(rng, n_voxels: int, n_columns: int) -> sp.csc_matrix:
    m = sp.random(n_voxels, n_columns, density=0.3, format="csc", random_state=rng)
    m.data = rng.uniform(0.0, 1.0, m.nnz) * 10.0 ** rng.uniform(-3, 1, m.nnz)
    m.sum_duplicates()
    m.sort_indices()
    return m


def _walk(rng, n_steps: int) -> list[np.ndarray]:
    """Tips of 4 segments along a random walk whose openings grow, shrink and close."""
    tips = np.zeros((4, N_PAIRS, 2))
    tips[..., 0], tips[..., 1] = -1.5, 1.5
    out = [tips.copy()]
    for _ in range(n_steps):
        tips = tips + rng.normal(scale=0.4, size=tips.shape)
        tips = np.clip(tips, -TIP_LIMIT, TIP_LIMIT)
        crossed = tips[..., 0] > tips[..., 1]
        tips[crossed] = tips[crossed].mean(axis=-1, keepdims=True)
        out.append(tips.copy())
    return out


def test_incremental_open_doses_equal_a_rebuild():
    """Switched columns only, against all open columns from zero: the float32 bound."""
    rng = np.random.default_rng(21)
    index = _layout_index(2)
    beams = np.array([0, 1, 0, 1])
    columns = index[beams]
    dij = _random_dij(rng, 300, int(index.max()) + 1)
    incremental = OpenDoses(dij, columns, device="cpu")
    switched = np.zeros(len(beams), dtype=int)  # columns written per segment
    ever = np.zeros(columns.shape, dtype=bool)  # every bixel ever open
    previous = np.zeros(columns.shape, dtype=bool)
    for tips in _walk(rng, 12):
        mask = open_mask(tips, default_guard(), beams, index)
        incremental.set(mask)
        switched += (mask ^ previous).sum(axis=(1, 2))
        ever |= mask
        previous = mask
    assert switched.sum() > 3 * mask.sum()  # the walk switched many columns
    rebuilt = OpenDoses(dij, columns, device="cpu")
    rebuilt.set(mask)
    segments = range(len(beams))
    exact = np.stack([dij[:, columns[s][mask[s]]].sum(axis=1).A1 for s in segments], 1)
    # every partial sum lies within the sum of |column| over the columns ever open
    bound = np.stack([abs(dij)[:, columns[s][ever[s]]].sum(axis=1).A1 for s in segments], 1)
    got, again = incremental.doses.numpy().astype(np.float64), rebuilt.doses.numpy()
    writes = switched + mask.sum(axis=(1, 2))
    assert np.all(np.abs(got - again) <= writes * U32 * bound)
    assert np.all(np.abs(got - exact) <= switched * U32 * bound)
    assert np.all(np.abs(again - exact) <= mask.sum(axis=(1, 2)) * U32 * bound)
    np.testing.assert_array_equal(incremental.mask, rebuilt.mask)


# --- 4. the DAO loop --------------------------------------------------------------------

N_SEG, LOOP_SHAPE = 3, (6, 5, 4)


class _FixedPlan:
    """The engine-facing part of ``SegmentPlan``: a fixed dose matrix, a fixed contraction."""

    def __init__(self) -> None:
        from pyRadPlan.optimization.objectives import SquaredDeviation, SquaredOverdosing

        grid = VoxelGrid.uniform_water(shape=LOOP_SHAPE, spacing=(1.0, 1.0, 1.0))
        target = np.zeros(LOOP_SHAPE, dtype=bool)
        target[1:4, 1:4, 1:3] = True
        objectives = [("Target", SquaredDeviation(d_ref=2.0, priority=100.0)),
                      ("BODY", SquaredOverdosing(d_max=0.5, priority=10.0))]  # fmt: skip
        structures = {"Target": target, "BODY": ~target}
        self.case = Case(grid=grid, hu=np.zeros(LOOP_SHAPE), objectives=objectives,
                         structures=structures, iso=np.zeros(3))  # fmt: skip
        rng = np.random.default_rng(9)
        n = int(np.prod(LOOP_SHAPE))
        self.full = sp.random(n, N_SEG, density=0.7, random_state=rng, format="csc")
        self.edges = rng.normal(size=(n, N_SEG * N_PAIRS * 2)) * 1e-3
        self.unit, self.seed, self.n_segments = 1.0, 1, N_SEG
        self.engine = SimpleNamespace(device="cpu")

    def set_tips(self, tips) -> None:
        """No apertures: the matrices are fixed."""

    def segment_doses(self, n: int) -> sp.csc_matrix:
        """Return the fixed matrix (every iteration a full run, on the host loop)."""
        return self.full.copy()

    def tip_gradient(self, weights, grad_dose, n: int) -> np.ndarray:
        """Return the fixed contraction of the whole gradient."""
        values = self.edges.T @ grad_dose.ravel()
        return weights[:, None, None] * values.reshape(N_SEG, N_PAIRS, 2)

    def contract(self, weights, voxel_weights, scoring, n: int) -> np.ndarray:
        """Return the contraction of a gradient cropped to ``scoring``."""
        crop = voxel_weights.numpy() if isinstance(voxel_weights, wp.array) else voxel_weights
        grid = self.case.grid
        low = np.rint((np.asarray(scoring.origin) - grid.origin) / grid.spacing).astype(int)
        full = np.zeros(LOOP_SHAPE)
        full[tuple(slice(a, a + s) for a, s in zip(low, crop.shape, strict=True))] = crop
        return self.tip_gradient(weights, full, n)


class _FixedSplit:
    """A split model whose doses do not depend on the tips; it records the tips it is given."""

    def __init__(self, plan: _FixedPlan) -> None:
        from gpu_dose import DeviceSegmentDoses

        self.doses = DeviceSegmentDoses(plan.full.shape[0], N_SEG, device="cpu")
        self.doses.set_csc(plan.full.indptr, plan.full.indices, plan.full.data, 1.0)
        self.tips: list[np.ndarray] = []

    def update(self, tips) -> None:
        """Record the tips."""
        self.tips.append(np.array(tips))

    def dose(self, weights):
        """``D w`` on the device."""
        return self.doses.dose(weights)

    def transpose_dot(self, grad) -> np.ndarray:
        """``D^T g`` on the host."""
        return self.doses.transpose_dot(grad)


def _loop(**options):
    from plan import LeafProjection, optimize

    tips = np.zeros((N_SEG, N_PAIRS, 2))
    tips[..., 0], tips[..., 1] = -1.0, 1.0
    return optimize(_FixedPlan(), tips, np.full(N_SEG, 1.0), 1e9, lambda k: (1000, 100), 0.03,
                    LeafProjection(N_SEG, 0.5, tol=1e-9, limit=TIP_LIMIT), max_iterations=6,
                    log_every=1000, **options)  # fmt: skip


def test_the_split_loop_follows_the_host_loop():
    """Fixed doses: the split loop's trajectory is the host loop's; it is shown each iterate."""
    split = _FixedSplit(_FixedPlan())
    tips, weights, log = _loop(split=split, device=True)
    host_tips, host_weights, host_log = _loop()
    np.testing.assert_allclose(log[:, 0], host_log[:, 0], rtol=1e-5)
    np.testing.assert_allclose(weights, host_weights, rtol=1e-5)
    np.testing.assert_allclose(tips, host_tips, atol=1e-6)
    assert len(split.tips) == 6 and not np.array_equal(split.tips[0], split.tips[-1])
    np.testing.assert_array_equal(split.tips[0][..., 1], 1.0)  # the start, before any step


@pytest.mark.parametrize("option", [{"dose_steps": {"histories": 10, "refresh": 0}},
                                    {"dose_average": 0.9}, {"device": False}])  # fmt: skip
def test_the_split_loop_refuses_what_it_does_not_combine_with(option):
    """Dose steps, dose averaging, a line search or the host loop do not go with it."""
    options = {"device": True, **option}
    with pytest.raises(ValueError, match="split"):
        _loop(split=_FixedSplit(_FixedPlan()), **options)


def test_run_builds_the_split_model_and_iterates_on_it():
    """``run.split_model`` and two device-loop iterations on the phantom, end to end."""
    from plan import LeafProjection, optimize
    from pyRadPlan.optimization.objectives import SquaredDeviation
    from run import make_parser, split_model

    from pyradmc.backends.warp.engine import WarpEngine
    from pyradmc.data.analytic import AnalyticCrossSections

    case = dataclasses.replace(
        _phantom(), objectives=[("OuterTarget", SquaredDeviation(d_ref=2.0, priority=1.0))]
    )
    xs = AnalyticCrossSections(geometry_densities=case.grid.max_density_by_material())
    engine = WarpEngine(grid=case.grid, cross_sections=xs, device="cpu")
    args = make_parser().parse_args(["arc", "--device-loop", "--dose-model", "split",
                                     "--split-histories", "100", "--split-dij-histories",
                                     "200", "--dao-margin", "0.5"])  # fmt: skip
    tips = _segment_tips()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(plan_module, "make_stack", _water_stack)
        patch.setattr(fmo, "make_stack", _water_stack)
        ctx = {"case": case, "xs": xs, "engine": engine, "spectrum": beam_spectrum()}
        plan = SegmentPlan(engine, xs, ctx["spectrum"], case, ANGLES, tips, aperture=APERTURE)
        split, record = split_model(ctx, args, plan)
        final, _, log = optimize(
            plan, tips, np.ones(2), 1e9, lambda k: (1000, 100), 0.03,
            LeafProjection(2, None), max_iterations=2, log_every=1000, device=True, split=split,
        )  # fmt: skip
    assert record["split_truncation"] == "stochastic" and record["split_dij_histories"] == 200
    assert len(split.log) == 2 and all(row[3] > 0 for row in split.log)
    assert np.isfinite(log[:, 0]).all() and not np.array_equal(final, tips)
