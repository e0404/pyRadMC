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

The stacked layers (machine ``dual``) have ``StackedBeamletPlan``: both layers' leaves
optimized, each with its own DLG and transmission (``calibrate_mlc.py --machine dual``).
Its open-field term is the part under both layers; under one layer only, a bixel outside
the beamlet layout passes nothing in the model (the single MLC's model passes ``T`` there).

``device`` holds the Dij and the open-field columns on a Warp device (``gpu_fmo.DeviceDij``:
float32 values, float64 sums), and ``plan.optimize`` then evaluates the objective there too
(``objective_gradients``); the aperture model stays on the host, so only the beamlet
weights and ``D^T g`` cross.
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
                 transmission: float = 0.0, machine=MACHINES["mlc"],
                 device=None) -> None:  # fmt: skip
        if transmission and field is None:
            raise ValueError("leaf transmission needs the open-field columns")
        self._check_machine(machine)
        self.per_row = field is not None and field.shape[1] == len(dij_angles) * N_PAIRS
        if machine.jaws and transmission and not self.per_row:
            raise ValueError("transmission behind jaws needs per-row open-field columns")
        self.case, self.dij, self.field, self.machine = case, dij, field, machine
        self.half_gap, self.transmission = 0.5 * dlg, transmission
        self.open_weight = 1.0 - transmission  # of the beamlet columns' fractions
        self.angles = np.asarray(angles, dtype=float)
        beam = {float(a): b for b, a in enumerate(dij_angles)}
        self.beam = np.array([beam[float(a)] for a in self.angles])
        index = -np.ones((len(dij_angles), N_PAIRS, N_U), dtype=np.int64)
        index[layout[:, 0], layout[:, 1], layout[:, 2]] = np.arange(len(layout))
        self.index = index[self.beam]  # (segments, rows, columns)
        self.valid = self.index >= 0
        self.tips = None
        self._cached = (None, None, None)
        self.on = {}  # name -> DeviceDij; empty on the host
        self._objective = None  # gpu_dose.DeviceObjective, built on first use
        if device is not None:
            from gpu_fmo import DeviceDij

            self.on = {"dij": DeviceDij(dij, device)}
            if field is not None:
                self.on["field"] = DeviceDij(field, device)

    def _times(self, name: str, x: np.ndarray) -> np.ndarray:
        """``M x`` of ``dij`` or ``field``, on the device if the plan has one."""
        if name in self.on:
            return self.on[name].dot(x).numpy()
        m = getattr(self, name)
        return m @ x.astype(m.dtype)  # a mixed-dtype product upcasts the whole matrix per call

    def _transpose_times(self, name: str, g: np.ndarray) -> np.ndarray:
        """``M^T g`` of ``dij`` or ``field``, on the device if the plan has one."""
        if name in self.on:
            return self.on[name].rdot(g)
        m = getattr(self, name)
        return m.T @ g.astype(m.dtype)

    @staticmethod
    def _check_machine(machine) -> None:
        if machine.layers != (SINGLE_LAYER,) or any(j.axis != "v" for j in machine.jaws):
            raise ValueError(f"the beamlet model has the single MLC and v jaws, not {machine.name}")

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
        """Beamlet weights (fluence units) of the plan's open part, in the Dij's dtype."""
        return self._fluence(weights).astype(self.dij.dtype)

    def _fluence(self, weights: np.ndarray) -> np.ndarray:
        x = np.zeros(self.dij.shape[1])
        open_part = self.open_weight * weights[:, None, None] * self.fractions
        np.add.at(x, self.index[self.valid], open_part[self.valid])
        return x

    def _field_weights(self, weights: np.ndarray) -> np.ndarray:
        x = np.zeros(self.field.shape[1])
        if self.per_row:
            columns = self.beam[:, None] * N_PAIRS + np.arange(N_PAIRS)
            np.add.at(x, columns, self.transmission * weights[:, None] * self.rows)
        else:
            np.add.at(x, self.beam, self.transmission * weights)
        return x

    def transmitted(self, weights: np.ndarray) -> np.ndarray:
        """Return the dose under the leaves (flat; zero without transmission)."""
        if not self.transmission:
            return np.zeros(self.dij.shape[0])
        return self._times("field", self._field_weights(weights))

    def _apply(self, weights: np.ndarray) -> np.ndarray:
        return self._times("dij", self._fluence(weights)) + self.transmitted(weights)

    def _gradients(self, grad: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """dL/d(beamlet weight) on ``(segments, rows, columns)``; dL/d(field) per segment.

        The field part is ``(segments, rows)`` for per-row columns, ``(segments, 1)``
        otherwise; it does not depend on the tips, so the cache holds across them.
        """
        if self._cached[0] is None or not np.array_equal(self._cached[0], grad):
            gc = self._transpose_times("field", grad) if self.transmission else None
            self._cached = (grad.copy(), *self._spread(self._transpose_times("dij", grad), gc))
        return self._cached[1], self._cached[2]

    def _spread(self, gx: np.ndarray, gc: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
        """``D^T g`` per bixel of each segment, ``F^T g`` per segment (``_gradients``)."""
        gf = np.zeros((self.n_segments, 1))
        if gc is not None:
            gf = gc.reshape(-1, N_PAIRS)[self.beam] if self.per_row else gc[self.beam, None]
        return np.where(self.valid, gx[self.index], 0.0), gf

    def _weight_gradient(self, grad: np.ndarray) -> np.ndarray:
        return self._weights_from(*self._gradients(grad))

    def _weights_from(self, g: np.ndarray, gf: np.ndarray) -> np.ndarray:
        t = self.transmission
        shown = self.rows if self.per_row else 1.0
        return self.open_weight * (g * self.fractions).sum((1, 2)) + t * (gf * shown).sum(axis=1)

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
        return self._tips_from(weights, self._gradients(grad_dose.ravel())[0])

    def _tips_from(self, weights: np.ndarray, g: np.ndarray) -> np.ndarray:
        out = edge_pick(g, self.edges) * self.rows[..., None]
        scale = (1.0 - self.transmission) / (BIXEL * TO_MID)
        return weights[:, None, None] * out * scale

    @property
    def objective_on_device(self) -> bool:
        """Whether ``plan.optimize`` takes :meth:`objective_gradients` (a device plan)."""
        return bool(self.on)

    def objective_gradients(self, weights: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        """Loss, dL/d(tip) and dL/d(weight) at ``weights``, the objective on the device.

        ``gpu_dose.DeviceObjective`` (``Case.objective``'s terms): the dose and its
        gradient stay on the device; the beamlet weights go up and ``D^T g`` comes back.
        """
        if self._objective is None:
            from gpu_dose import DeviceObjective

            self._objective = DeviceObjective(self.case, self.on["dij"].device)
        field = None
        if self.transmission:
            field = self.on["field"].dot(self._field_weights(weights))
        loss, grad = self._objective(self.on["dij"].dot(self._fluence(weights), add=field))
        gc = self.on["field"].rdot(grad) if self.transmission else None
        g, gf = self._spread(self.on["dij"].rdot(grad), gc)
        return loss, self._tips_from(weights, g), self._weights_from(g, gf)


def edge_pick(g: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Return ``d(sum_j g_j f_j) / d(edge)`` x ``BIXEL``, ``(segments, rows, 2)``.

    ``g`` is ``(segments, rows, N_U)`` per bixel; a bixel's open fraction ``f`` moves
    with an edge only in the edge's own bixel (inward from the negative edge, outward
    from the positive one); an edge off the bixel grid moves nothing.
    """
    out = np.zeros(edges.shape)
    for side, sign, how in ((0, -1.0, "right"), (1, 1.0, "left")):
        col = np.searchsorted(U_EDGES, edges[..., side], side=how) - 1  # the edge's bixel
        inside = (col >= 0) & (col < N_U)
        picked = np.take_along_axis(g, np.clip(col, 0, N_U - 1)[..., None], axis=-1)[..., 0]
        out[..., side] = np.where(inside, sign * picked, 0.0)
    return out


def open_fractions(edges: np.ndarray) -> np.ndarray:
    """Return each bixel's open fraction between ``edges`` (isocentre cm), ``(..., N_U)``."""
    lo, hi = U_EDGES[:-1], U_EDGES[1:]
    neg, pos = edges[..., 0, None], edges[..., 1, None]
    return np.clip((np.minimum(pos, hi) - np.maximum(neg, lo)) / BIXEL, 0.0, 1.0)


class StackedBeamletPlan(BeamletPlan):
    """The beamlet model of two stacked MLC layers (machine ``dual``), each leaf optimized.

    Every row lies under one leaf of each layer (``Machine.row_leaves``). A bixel's
    fluence is 1 where both layers are open, ``T_P`` or ``T_D`` under one layer, and
    ``T_P T_D`` under both; with ``f_P``, ``f_D`` each layer's open fraction (its tips
    shifted by its own half DLG) and ``f_B`` their overlap's::

        fluence = T_P T_D + (T_D - T_P T_D) f_P + (T_P - T_P T_D) f_D
                  + (1 - T_P - T_D + T_P T_D) f_B

    The constant term is the open-field column's. ``layers`` holds each layer's
    ``(dlg, transmission)``, proximal first; the overlap's edge moves with the layer
    that sets it.
    """

    def __init__(self, case, dij: sp.csc_matrix, layout: np.ndarray, dij_angles, angles,
                 field: sp.csc_matrix | None, layers, machine, device=None) -> None:  # fmt: skip
        (dlg_p, t_p), (dlg_d, t_d) = layers
        super().__init__(case, dij, layout, dij_angles, angles, field=field,
                         transmission=t_p * t_d, machine=machine, device=device)  # fmt: skip
        self.open_weight = 1.0  # the coefficients are in the fractions
        self.half_gaps = 0.5 * np.array([dlg_p, dlg_d])
        self.coefficients = np.array([t_d - t_p * t_d, t_p - t_p * t_d])
        self.overlap = 1.0 - t_p - t_d + t_p * t_d
        self.leaves = machine.row_leaves()  # (2, rows)
        self.scales = machine.to_mid[self.leaves]  # (2, rows)
        # (2, rows, leaves): adds a row's tip gradient onto its leaf in each layer
        self.gather = np.stack([np.eye(machine.n_pairs)[self.leaves[k]] for k in (0, 1)])

    @staticmethod
    def _check_machine(machine) -> None:
        if len(machine.layers) != 2 or machine.jaws:
            raise ValueError(f"the stacked beamlet model has two layers and no jaws, "
                             f"not {machine.name}")  # fmt: skip

    def set_tips(self, tips: np.ndarray) -> None:
        """Re-target the plan to new tips (mid-plane cm, both layers' leaves)."""
        self.tips = np.array(tips, dtype=float)
        shift = self.half_gaps[:, None, None, None] * np.array([-1.0, 1.0])
        through = np.stack([self.tips[:, self.leaves[k]] / self.scales[k][None, :, None]
                            for k in (0, 1)]) + shift  # (2, segments, rows, 2)  # fmt: skip
        self.layer_edges = through
        self.both = np.stack([through[..., 0].max(axis=0), through[..., 1].min(axis=0)], -1)
        self.setter = np.stack([through[..., 0].argmax(axis=0), through[..., 1].argmin(axis=0)], -1)
        self.rows = np.ones(self.both.shape[:2])  # no jaws
        mixed = sum(c * open_fractions(e) for c, e in zip(self.coefficients, through, strict=True))
        self.fractions = (mixed + self.overlap * open_fractions(self.both)) * self.rows[..., None]

    def _tips_from(self, weights: np.ndarray, g: np.ndarray) -> np.ndarray:
        """dL/d(tip), ``(segments, n_pairs, 2)``: each layer's own and its overlap edges."""
        overlap = edge_pick(g, self.both) * (self.both[..., 1:] > self.both[..., :1])
        out = np.zeros_like(self.tips)
        for k in (0, 1):
            rows = self.coefficients[k] * edge_pick(g, self.layer_edges[k])
            rows += self.overlap * overlap * (self.setter == k)
            rows *= self.rows[..., None] / (BIXEL * self.scales[k][None, :, None])
            out += np.einsum("sre,rp->spe", rows, self.gather[k])
        return weights[:, None, None] * out
