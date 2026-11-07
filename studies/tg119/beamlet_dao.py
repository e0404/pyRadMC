"""Conventional direct aperture optimization on a beamlet Dij (the study's baseline).

The dose of an aperture is the sum of the beamlet columns of its angle, each weighted
by the fraction of its bixel the leaf pair leaves open (linear in the tip inside the
tip's bixel, as in matRad's DAO). Optionally, as a commissioned planning system does,
every tip is shifted outward by half a dosimetric leaf gap ``dlg`` and a fraction
``transmission`` of the open field passes under the leaves::

    dose = w [T D_field(angle) + (1 - T) sum_j f_j(neg - dlg / 2, pos + dlg / 2) D_j]

(``calibrate_mlc.py`` measures both on the MC machine). The tip gradient is that
fraction's derivative, analytic and noise-free for a given Dij. ``BeamletPlan`` has
``SegmentPlan``'s interface, so the same projected Adam (``plan.optimize``) and
leaf-speed projection drive it.

Tracking jaws across the leaf travel (``machine`` ``y``) sit where the MC arm puts them
(``Machine.jaw_settings``) and shadow whole rows: a row's bixels and its share of the
transmitted field count by the row's fraction inside the jaw opening, so the open-field
columns are then per row. The jaws' own transmission is neglected (a shadowed row's
leaves are shut too), and, as in the MC arm, the jaws are held fixed in the gradient.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from case import BIXEL, LEAF_EDGES, MACHINES, N_PAIRS, SINGLE_LAYER, TO_MID
from fmo import N_U, U_EDGES
from scipy.sparse.linalg import LinearOperator


class BeamletPlan:
    """Segment doses and tip gradients from a beamlet Dij at the segments' angles.

    ``field`` holds the open field's dose per unit fluence, one column per Dij angle or
    one per (angle, row) at column ``angle * N_PAIRS + row`` (``fmo.row_field_dij``, needed
    behind jaws); it is needed only for a non-zero ``transmission``. ``dlg`` is at the
    isocentre (cm).
    """

    def __init__(self, case, dij: sp.csc_matrix, layout: np.ndarray, dij_angles, angles,
                 field: sp.csc_matrix | None = None, dlg: float = 0.0,
                 transmission: float = 0.0, machine=MACHINES["mlc"]) -> None:  # fmt: skip
        if transmission and field is None:
            raise ValueError("leaf transmission needs the open-field columns")
        if machine.layers != (SINGLE_LAYER,) or any(j.axis != "v" for j in machine.jaws):
            raise ValueError(f"the beamlet model has the single MLC and v jaws, not {machine.name}")
        self.per_row = field is not None and field.shape[1] == len(dij_angles) * N_PAIRS
        if machine.jaws and transmission and not self.per_row:
            raise ValueError("transmission behind jaws needs per-row open-field columns")
        self.case, self.dij, self.field, self.machine = case, dij, field, machine
        self.half_gap, self.transmission = 0.5 * dlg, transmission
        self.angles = np.asarray(angles, dtype=float)
        beam = {float(a): b for b, a in enumerate(dij_angles)}
        self.beam = np.array([beam[float(a)] for a in self.angles])
        index = -np.ones((len(dij_angles), N_PAIRS, N_U), dtype=np.int64)
        index[layout[:, 0], layout[:, 1], layout[:, 2]] = np.arange(len(layout))
        self.index = index[self.beam]  # (segments, rows, columns)
        self.valid = self.index >= 0
        self.tips = None
        self._cached = (None, None, None)

    @property
    def n_segments(self) -> int:
        """Number of segments."""
        return len(self.angles)

    def set_tips(self, tips: np.ndarray) -> None:
        """Re-target the plan to new tips (mid-plane cm)."""
        self.tips = np.array(tips, dtype=float)
        lo, hi = U_EDGES[:-1], U_EDGES[1:]
        self.edges = self.tips / TO_MID + np.array([-self.half_gap, self.half_gap])  # iso cm
        neg, pos = self.edges[..., 0, None], self.edges[..., 1, None]
        self.rows = self._jaw_rows()
        open_part = np.clip((np.minimum(pos, hi) - np.maximum(neg, lo)) / BIXEL, 0.0, 1.0)
        self.fractions = open_part * self.rows[..., None]

    def _jaw_rows(self) -> np.ndarray:
        """``(segments, rows)``: each row's fraction inside the jaw opening (1 without jaws)."""
        rows = np.ones(self.tips.shape[:2])
        jaws = self.machine.jaw_settings(self.tips)
        if jaws is None:
            return rows
        edges = np.asarray(LEAF_EDGES) / TO_MID
        lo, hi = edges[:-1], edges[1:]
        for k, jaw in enumerate(self.machine.jaws):
            a, b = jaws[0][:, k, None] / jaw.to_mid, jaws[1][:, k, None] / jaw.to_mid
            rows *= np.clip((np.minimum(b, hi) - np.maximum(a, lo)) / (hi - lo), 0.0, 1.0)
        return rows

    def fluence(self, weights: np.ndarray) -> np.ndarray:
        """Beamlet weights (fluence units) of the plan's open part."""
        x = np.zeros(self.dij.shape[1])
        open_part = (1.0 - self.transmission) * weights[:, None, None] * self.fractions
        np.add.at(x, self.index[self.valid], open_part[self.valid])
        return x.astype(self.dij.dtype)  # a mixed-dtype product upcasts the whole Dij per call

    def _field_weights(self, weights: np.ndarray) -> np.ndarray:
        x = np.zeros(self.field.shape[1])
        if self.per_row:
            columns = self.beam[:, None] * N_PAIRS + np.arange(N_PAIRS)
            np.add.at(x, columns, self.transmission * weights[:, None] * self.rows)
        else:
            np.add.at(x, self.beam, self.transmission * weights)
        return x.astype(self.field.dtype)

    def transmitted(self, weights: np.ndarray) -> np.ndarray:
        """Return the dose under the leaves (flat; zero without transmission)."""
        if not self.transmission:
            return np.zeros(self.dij.shape[0])
        return self.field @ self._field_weights(weights)

    def _apply(self, weights: np.ndarray) -> np.ndarray:
        return self.dij @ self.fluence(weights) + self.transmitted(weights)

    def _gradients(self, grad: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """dL/d(beamlet weight) on ``(segments, rows, columns)``; dL/d(field) per segment.

        The field part is ``(segments, rows)`` for per-row columns, ``(segments, 1)``
        otherwise; it does not depend on the tips, so the cache holds across them.
        """
        if self._cached[0] is None or not np.array_equal(self._cached[0], grad):
            gx = self.dij.T @ grad.astype(self.dij.dtype)
            gf = np.zeros((self.n_segments, 1))
            if self.transmission:
                gc = self.field.T @ grad.astype(self.field.dtype)
                gf = gc.reshape(-1, N_PAIRS)[self.beam] if self.per_row else gc[self.beam, None]
            self._cached = (grad.copy(), np.where(self.valid, gx[self.index], 0.0), gf)
        return self._cached[1], self._cached[2]

    def _weight_gradient(self, grad: np.ndarray) -> np.ndarray:
        g, gf = self._gradients(grad)
        t = self.transmission
        shown = self.rows if self.per_row else 1.0
        return (1.0 - t) * (g * self.fractions).sum((1, 2)) + t * (gf * shown).sum(axis=1)

    def segment_doses(self, n_per_segment: int = 0) -> LinearOperator:
        """``(voxels, segments)`` dose operator of the current apertures (``n`` unused)."""
        return LinearOperator(
            (self.dij.shape[0], self.n_segments),
            matvec=lambda w: self._apply(np.ravel(w)),
            rmatvec=lambda g: self._weight_gradient(np.ravel(g)),
            dtype=float,
        )

    def dose(self, weights: np.ndarray, n_per_segment: int = 0) -> np.ndarray:
        """Return the plan dose (Gy) on the grid."""
        return self._apply(weights).reshape(self.case.grid.shape)

    def tip_gradient(self, weights, grad_dose: np.ndarray, n_per_edge: int = 0) -> np.ndarray:
        """dL/d(tip), ``(segments, N_PAIRS, 2)``: the (shifted) tip bixel's fraction moves."""
        g, _ = self._gradients(grad_dose.ravel())
        out = np.zeros_like(self.tips)
        for side, sign, how in ((0, -1.0, "right"), (1, 1.0, "left")):
            col = np.searchsorted(U_EDGES, self.edges[..., side], side=how) - 1  # tip's bixel
            inside = (col >= 0) & (col < N_U)
            picked = np.take_along_axis(g, np.clip(col, 0, N_U - 1)[..., None], axis=-1)[..., 0]
            out[..., side] = np.where(inside, sign * picked, 0.0) * self.rows
        scale = (1.0 - self.transmission) / (BIXEL * TO_MID)
        return weights[:, None, None] * out * scale
