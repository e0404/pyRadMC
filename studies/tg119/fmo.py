"""Low-statistics Monte Carlo fluence-map optimization (FMO) on TG119.

Beamlets: at every beam angle, every leaf row x ``BIXEL`` along the leaf travel whose
rectangle (grown by ``margin``) the target's beam's-eye view reaches; each a fan clipped
to its bixel with the MLC retracted (no leakage, no tip). All beamlets are segments of
one ``SegmentedFanSource`` and one ``run_dij`` (independent sampling, the default
relative truncation). The FMO minimizes the case objective over non-negative bixel
weights (fluence units, as the segment weights) by L-BFGS-B.
"""

from __future__ import annotations

import time

import numpy as np
import scipy.sparse as sp
from case import (
    BIXEL,
    DOSE_UNIT,
    FIELD_U,
    FIELD_V,
    LEAF_EDGES,
    N_PAIRS,
    TIP_LIMIT,
    TO_MID,
    bev_coordinates,
    make_fan,
    make_stack,
    voxel_centres,
)

from pyradmc.geometry.segments import SegmentedFanSource

RETRACT = 1.0  # cm beyond the tip range (mid-plane): tips clear of every beamlet ray
N_U = round(FIELD_U / BIXEL)
U_EDGES = np.linspace(-0.5 * FIELD_U, 0.5 * FIELD_U, N_U + 1)  # bixel edges at the isocentre


def beamlet_layout(case, angles, margin: float = 0.5) -> np.ndarray:
    """``(beam, row, column)`` of every beamlet the target's beam's-eye view reaches."""
    target = voxel_centres(case.grid, case.structures[case.target])
    rows = np.asarray(LEAF_EDGES) / TO_MID
    layout = []
    for b, angle in enumerate(angles):
        bev = bev_coordinates(case, target, angle)
        hit = np.zeros((N_PAIRS, N_U), dtype=bool)
        # grow by the margin: mark every bixel within ``margin`` of a projected voxel
        for dv in (-margin, 0.0, margin):
            for du in (-margin, 0.0, margin):
                r = np.searchsorted(rows, bev[:, 1] + dv) - 1
                c = np.searchsorted(U_EDGES, bev[:, 0] + du) - 1
                ok = (r >= 0) & (r < N_PAIRS) & (c >= 0) & (c < N_U)
                hit[r[ok], c[ok]] = True
        layout.extend((b, i, j) for i, j in np.argwhere(hit))
    return np.array(layout)


def beamlet_source(case, xs, spectrum, angles, layout) -> SegmentedFanSource:
    """One segment per beamlet of ``layout``, each its bixel's fan, MLC retracted."""
    rows = np.asarray(LEAF_EDGES) / TO_MID
    open_tips = np.tile([[-TIP_LIMIT - RETRACT, TIP_LIMIT + RETRACT]], (N_PAIRS, 1))
    frames = [make_stack(case, angle, open_tips).frame for angle in angles]
    fans = [
        make_fan(
            case, spectrum, angles[b],
            centre_uv=(0.5 * (U_EDGES[j] + U_EDGES[j + 1]), 0.5 * (rows[i] + rows[i + 1])),
            size_uv=(U_EDGES[j + 1] - U_EDGES[j], rows[i + 1] - rows[i]),
        )
        for b, i, j in layout
    ]  # fmt: skip
    n = len(layout)
    return SegmentedFanSource(
        fans, make_stack(case, angles[0], open_tips), xs,
        frames=[frames[b] for b in layout[:, 0]],
        tips_neg=np.full((n, N_PAIRS), -TIP_LIMIT - RETRACT),
        tips_pos=np.full((n, N_PAIRS), TIP_LIMIT + RETRACT),
    )  # fmt: skip


def beamlet_dij(
    engine, source, n_per_beamlet: int, seed: int, truncation_mode: str = "hard", *,
    truncation: float | None = None, scoring_grid=None, transport: dict | None = None,
) -> tuple[sp.csc_matrix, float]:  # fmt: skip
    """``(voxels, beamlets)`` Gy per unit fluence, independent sampling; and its wall time.

    The default relative truncation threshold; ``truncation_mode`` is ``run_dij``'s
    (``"hard"``, the engine's default, or ``"stochastic"``). The keyword-only options are
    passed to ``run_dij`` only when given (the defaults reproduce the call without them):
    ``truncation`` (the relative threshold), ``scoring_grid`` and ``transport``
    (keywords such as a case's ``transport``), so that a Dij can share a
    ``SegmentPlan``'s dose grid and transport settings.
    """
    options = {} if truncation is None else {"truncation": truncation}
    if scoring_grid is not None:
        options["scoring_grid"] = scoring_grid
    options.update(transport or {})
    t0 = time.perf_counter()
    dij = engine.run_dij(source, n_histories_per_beamlet=n_per_beamlet, n_batches=2, seed=seed,
                         correlated=False, truncation_mode=truncation_mode, **options)  # fmt: skip
    wall = time.perf_counter() - t0
    unit = BIXEL * (LEAF_EDGES[1] - LEAF_EDGES[0]) / TO_MID * DOSE_UNIT  # x bixel area
    dose = dij.dose
    dose *= unit  # in place: a second copy of every nonzero failed once (2.4 GiB, 1THA232)
    dij = sp.csc_matrix((dose, dij.indices, dij.indptr), shape=(dij.n_voxels, dij.n_beamlets))
    return dij, wall


def field_dij(
    engine, case, xs, spectrum, angles, n_per_angle: int, seed: int, truncation_mode: str = "hard"
) -> sp.csc_matrix:
    """``(voxels, angles)`` Gy per unit fluence of each angle's open field, MLC retracted.

    ``truncation_mode`` as in :func:`beamlet_dij`.
    """
    open_tips = np.tile([[-TIP_LIMIT - RETRACT, TIP_LIMIT + RETRACT]], (N_PAIRS, 1))
    n = len(angles)
    source = SegmentedFanSource(
        [make_fan(case, spectrum, a) for a in angles], make_stack(case, angles[0], open_tips), xs,
        frames=[make_stack(case, a, open_tips).frame for a in angles],
        tips_neg=np.full((n, N_PAIRS), -TIP_LIMIT - RETRACT),
        tips_pos=np.full((n, N_PAIRS), TIP_LIMIT + RETRACT),
    )  # fmt: skip
    dij = engine.run_dij(source, n_histories_per_beamlet=n_per_angle, n_batches=2, seed=seed,
                         correlated=False, truncation_mode=truncation_mode)  # fmt: skip
    unit = FIELD_U * FIELD_V * DOSE_UNIT
    return sp.csc_matrix((dij.dose * unit, dij.indices, dij.indptr), shape=(dij.n_voxels, n))


def row_field_dij(
    engine, case, xs, spectrum, angles, n_per_angle: int, seed: int, truncation_mode: str = "hard"
) -> sp.csc_matrix:
    """``(voxels, angles * N_PAIRS)`` Gy per unit fluence of each row's open field, per angle.

    Column ``angle * N_PAIRS + row``: the open fan clipped to the row, MLC retracted, at
    ``n_per_angle`` histories per angle shared evenly by its rows; the rows of an angle sum
    to its :func:`field_dij` column. Tracking jaws shadow whole rows, so the beamlet model
    needs the transmitted field per row behind them. ``truncation_mode`` as in
    :func:`beamlet_dij`.
    """
    rows = np.asarray(LEAF_EDGES) / TO_MID
    open_tips = np.tile([[-TIP_LIMIT - RETRACT, TIP_LIMIT + RETRACT]], (N_PAIRS, 1))
    fans = [make_fan(case, spectrum, a, centre_uv=(0.0, 0.5 * (rows[i] + rows[i + 1])),
                     size_uv=(FIELD_U, rows[i + 1] - rows[i]))
            for a in angles for i in range(N_PAIRS)]  # fmt: skip
    n = len(fans)
    frames = [make_stack(case, a, open_tips).frame for a in angles]
    source = SegmentedFanSource(
        fans, make_stack(case, angles[0], open_tips), xs,
        frames=[frames[c // N_PAIRS] for c in range(n)],
        tips_neg=np.full((n, N_PAIRS), -TIP_LIMIT - RETRACT),
        tips_pos=np.full((n, N_PAIRS), TIP_LIMIT + RETRACT),
    )  # fmt: skip
    per_row = max(2, 2 * (n_per_angle // (2 * N_PAIRS)))  # two equal batches
    dij = engine.run_dij(source, n_histories_per_beamlet=per_row, n_batches=2, seed=seed,
                         correlated=False, truncation_mode=truncation_mode)  # fmt: skip
    unit = FIELD_U * (LEAF_EDGES[1] - LEAF_EDGES[0]) / TO_MID * DOSE_UNIT  # x row area
    return sp.csc_matrix((dij.dose * unit, dij.indices, dij.indptr), shape=(dij.n_voxels, n))


def fmo(case, dij: sp.csc_matrix, max_iter: int = 500):
    """Minimize the case objective over non-negative beamlet weights (convex), L-BFGS-B."""
    from scipy.optimize import minimize

    shape = case.grid.shape
    dij_t = dij.T.tocsr()
    target = case.structures[case.target].ravel()
    x0 = np.full(dij.shape[1], case.prescription / (dij @ np.ones(dij.shape[1]))[target].mean())

    def fg(x):
        loss, grad = case.objective((dij @ x).reshape(shape))
        return loss, dij_t @ grad.ravel()

    return minimize(fg, x0, jac=True, method="L-BFGS-B", bounds=[(0.0, None)] * dij.shape[1],
                    options=dict(maxiter=max_iter, maxfun=2 * max_iter))  # fmt: skip


def fluence_maps(x: np.ndarray, layout: np.ndarray, n_beams: int) -> np.ndarray:
    """``(beams, N_PAIRS, N_U)`` fluence maps (rows: leaf pairs) from the beamlet weights."""
    maps = np.zeros((n_beams, N_PAIRS, N_U))
    maps[layout[:, 0], layout[:, 1], layout[:, 2]] = x
    return maps
