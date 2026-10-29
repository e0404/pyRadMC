"""Siochi leaf sequencing of FMO fluence maps into one-opening-per-row apertures.

Uses the rod pushing (with tongue-and-groove correction) of pyRadPlan's
``SiochiLeafSequencer`` (branch ``feature/vmat``, c29a3cc5) on our own bixel grid,
rows = leaf pairs:

- step-and-shoot (IMRT): the map stratified at ``levels`` levels, consecutive levels
  of equal opening merged into one segment;
- arc (VMAT, SmartArc-style as in that branch's ``_sequence_dynamic``): each sector's
  map stratified at a rising number of levels until it yields at least as many
  segments as the sector has control points, the surplus discarded by dose-area
  product (the rest rescaled), the apertures placed on the sector's control points in
  level order, reversed in every other sector so the sweep alternates.

Segment weights are in the map's fluence units. Rows a shape leaves closed are parked
beyond the fan's edge (``case.park``), on the side of the nearest open aperture of the
same leaf pair in the sequence (the left side for a pair never open).
"""

from __future__ import annotations

import numpy as np
from case import TO_MID, park
from fmo import U_EDGES


def _sequencer():
    from pyRadPlan.sequencing.sequencer import SiochiLeafSequencer

    return SiochiLeafSequencer()


def _decompose(seq, fluence: np.ndarray, levels: int) -> tuple[np.ndarray, np.ndarray]:
    """Shapes ``(k, rows, cols)`` and weights (fluence units) at ``levels`` levels."""
    cal = float(fluence.max())
    if cal <= 0.0:
        return np.zeros((0, *fluence.shape)), np.zeros(0)
    dk = np.round(fluence / cal * levels).astype(int)
    tops, bases = seq._decompose_port(dk, fluence.shape[0], fluence.shape[1])
    shapes, counts = seq._segments_from_port(tops, bases)
    return np.stack(shapes).astype(float), np.asarray(counts, dtype=float) / levels * cal


def imrt(maps: np.ndarray, levels: int = 5) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Step-and-shoot segments of every beam's map: per beam, shapes and weights."""
    seq = _sequencer()
    out = [_decompose(seq, fluence, levels) for fluence in maps]
    return [s for s, _ in out], [w for _, w in out]


def arc(maps: np.ndarray, per_sector: int, levels: int = 5, max_levels: int = 50):
    """One aperture per control point: ``per_sector`` per sector, alternating sweep."""
    seq = _sequencer()
    shapes, weights = [], []
    for k, fluence in enumerate(maps):
        n = levels
        while True:
            s, w = _decompose(seq, fluence, n)
            if len(w) >= per_sector or n >= max_levels:
                break
            n += 1
        if len(w) < per_sector:
            raise ValueError(f"sector {k}: {len(w)} segments at {n} levels for {per_sector} "
                             "control points")  # fmt: skip
        s, w = seq.discard_apertures(s, w, per_sector)
        if k % 2:
            s, w = s[::-1], w[::-1]
        shapes.append(s)
        weights.append(np.asarray(w, dtype=float))
    return np.concatenate(shapes), np.concatenate(weights)


def shapes_to_tips(shapes: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """Convert a sequence of shapes to mid-plane tips ``(k, rows, 2)``.

    Also returns which pairs are open and the count of rows whose opening was not
    contiguous (replaced by its hull).
    """
    k, rows, _ = shapes.shape
    tips = np.zeros((k, rows, 2))
    is_open = np.zeros((k, rows), dtype=bool)
    split = 0
    for s in range(k):
        for r in range(rows):
            cols = np.flatnonzero(shapes[s, r] > 0)
            if cols.size == 0:
                continue
            split += int(cols[-1] - cols[0] + 1 != cols.size)
            tips[s, r] = (U_EDGES[cols[0]] * TO_MID, U_EDGES[cols[-1] + 1] * TO_MID)
            is_open[s, r] = True
    side = -np.ones((k, rows))
    for r in range(rows):  # each closed pair towards its nearest open aperture
        opened = np.flatnonzero(is_open[:, r])
        for s in np.flatnonzero(~is_open[:, r]) if opened.size else []:
            nearest = opened[np.abs(opened - s).argmin()]
            side[s, r] = np.sign(tips[nearest, r].mean()) or -1.0
    return park(tips, ~is_open, side), is_open, split
