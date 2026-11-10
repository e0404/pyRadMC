"""Estimate how an arc would be delivered: MU, dose rate, gantry speed and leaf speed.

An estimate, not part of the optimization (the DAOs bound the leaf travel per degree
only). Each segment is delivered over its control point's sector (the arc's spacing)
while its leaves move to the next segment's. A sector takes the longest of its MU at the
maximum dose rate, its angle at the maximum gantry speed and its largest leaf travel (any
leaf of any layer, at the isocentre) at the maximum leaf speed. With a fixed dose rate
(the Unity-like head) the MU set the time, and a sector whose gantry or leaves would then
have to outrun their limit cannot be delivered; it is flagged, not stretched.

MU: a segment's weight x the plan's normalization (D95 = the prescription) x its beam's
dose per unit weight at the reference point, per 1 cGy (``beam_reference.py``: 1 cGy/MU
at 10 cm depth, SSD 90 cm, 10 x 10 cm^2), per fraction of ``FRACTIONS``.

The machines' limits are the person directing's (2026-11-08): the C-arm generic, the
Ethos-like one as Ethos's delivery, the Unity-like one from Unity's specification
(Table 1 of the Unity workflow paper, PMC10613593).
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
from apertures import Aperture, open_area
from case import beam_reference_path
from report import INK, MUTED

FRACTIONS = 30  # 60 Gy in 2 Gy fractions: MU and times are per fraction
SMALL_OPENING = 1.0  # cm: an open row narrower than this counts as a small opening
REVERSAL_MOVE = 0.1  # cm: a reversal needs moves of at least this either side of the turn


@dataclass(frozen=True)
class Delivery:
    """A machine's delivery limits: its maximum (or fixed) dose rate and speeds."""

    name: str
    dose_rate: float  # MU/min
    gantry_speed: float  # deg/s
    leaf_speed: float  # cm/s at the isocentre
    fixed_rate: bool = False


DELIVERIES = {
    "c-arm": Delivery("generic C-arm", 600.0, 6.0, 2.5),  # 1 rpm
    "ethos": Delivery("Ethos-like", 600.0, 12.0, 5.0),  # 2 rpm
    "unity": Delivery("Unity-like", 425.0, 36.0, 6.0, fixed_rate=True),  # 6 rpm, 60 mm/s
}


def delivery_of(head: str, machine: str) -> Delivery:
    """Return the delivery limits of a plan's head and machine."""
    if head == "unity":
        return DELIVERIES["unity"]
    return DELIVERIES["ethos"] if machine == "dual" else DELIVERIES["c-arm"]


def mu_per_weight(beam: str) -> float:
    """Return the MU per unit segment weight of a beam (its reference dose over 1 cGy)."""
    with open(beam_reference_path(beam)) as f:
        return json.load(f)["gy_per_weight"] / 0.01


def segment_mu(weights: np.ndarray, normalization: float, beam: str,
               fractions: int = FRACTIONS) -> np.ndarray:  # fmt: skip
    """Return each segment's MU per fraction."""
    return np.asarray(weights) * normalization * mu_per_weight(beam) / fractions


RATE_MARGIN = 0.95  # of each speed limit the optimizer may use: the normalization after it
#                     (D95 = the prescription) scales the MU by a few per cent


@dataclass(frozen=True)
class RateLimit:
    """What a fixed dose rate makes of an arc's sectors, in segment weights.

    A sector lasts its MU at the fixed rate, so its leaves may travel ``travel_per_weight``
    (isocentre cm) per unit of its weight, and its weight must reach ``min_weight`` for the
    gantry to stay within its speed. ``to_mid`` (per pair) turns the travel into the tips'
    mid-plane cm. ``plan.optimize`` holds every iterate to both.
    """

    travel_per_weight: float
    min_weight: float
    to_mid: np.ndarray

    def caps(self, weights: np.ndarray) -> np.ndarray:
        """Return each pair's travel cap per interval (mid-plane cm), ``(pairs, n_cp - 1)``.

        The leaves move to the next segment during a segment's own sector, as in
        :func:`schedule`.
        """
        return self.to_mid[:, None] * (self.travel_per_weight * np.asarray(weights)[:-1])[None, :]


def rate_limit(machine, head: str, beam: str, spacing: float,
               margin: float = RATE_MARGIN) -> RateLimit | None:  # fmt: skip
    """Return the fixed-rate limits of a plan's machine at ``spacing`` degrees per sector.

    ``None`` for a variable dose rate, which stretches a sector instead.
    """
    limits = delivery_of(head, machine.name)
    if not limits.fixed_rate:
        return None
    seconds = mu_per_weight(beam) / FRACTIONS / (limits.dose_rate / 60.0)  # per unit weight
    return RateLimit(travel_per_weight=margin * limits.leaf_speed * seconds,
                     min_weight=spacing / (margin * limits.gantry_speed) / seconds,
                     to_mid=np.asarray(machine.to_mid, dtype=float))  # fmt: skip


def leaf_travel(ap: Aperture) -> np.ndarray:
    """Return each sector's largest leaf travel (cm, isocentre) to the next segment.

    Over every tip of every layer; the arc's last sector moves nothing.
    """
    moves = [np.abs(np.diff(e, axis=0)).max(axis=(1, 2)) for e in ap.edges]
    return np.append(np.max(moves, axis=0), 0.0)


def schedule(ap: Aperture, mu: np.ndarray, machine: Delivery) -> dict[str, np.ndarray]:
    """Return each sector's time (s), dose rate, gantry and leaf speed, and deliverability.

    Also the arc's total time (s), its MU, the sector width (deg) and the angles.
    """
    spacing = np.min(np.diff(ap.angles)) if len(ap.angles) > 1 else 360.0
    travel = leaf_travel(ap)
    beam_time = mu / (machine.dose_rate / 60.0)
    if machine.fixed_rate:
        time = beam_time
    else:
        time = np.maximum.reduce([beam_time, np.full_like(mu, spacing / machine.gantry_speed),
                                  travel / machine.leaf_speed])  # fmt: skip
    gantry, leaves = spacing / time, travel / time
    feasible = (gantry <= machine.gantry_speed * (1 + 1e-9)) & (
        leaves <= machine.leaf_speed * (1 + 1e-9))  # fmt: skip
    return {"time": time, "dose_rate": mu / time * 60.0, "gantry": gantry, "leaves": leaves,
            "feasible": feasible, "total": float(time.sum()), "mu": mu, "spacing": spacing,
            "angles": ap.angles}  # fmt: skip


def modulation(ap: Aperture, mu: np.ndarray) -> dict[str, float]:
    """Return the plan's aperture metrics.

    The MU-weighted mean open area (cm^2), the total leaf travel (cm, isocentre), the
    open rows narrower than ``SMALL_OPENING`` (fraction) and McNiven's modulation
    complexity score (1: no modulation, lower: more).

    The arc's smoothness, from each row's edges at three neighbouring control points
    where the row is open at all three (a shut pair delivers nothing): ``reversals``, the
    fraction of those where the edge turns back, moving at least ``REVERSAL_MOVE`` either
    side of the turn, and ``arc_roughness``, the mean bend ``|e[k+1] - 2 e[k] + e[k-1]|``
    (cm, isocentre). A steady sweep scores 0 in both.
    """
    rows = ap.rows
    width = rows[..., 1] - rows[..., 0]
    area = open_area(rows, ap.width)
    is_open = width > 1e-6
    travel = sum(float(np.abs(np.diff(e, axis=0)).sum()) for e in ap.edges)
    small = float((is_open & (width < SMALL_OPENING)).sum() / max(is_open.sum(), 1))
    # McNiven et al. 2010: AAV, each segment's open widths over the arc's widest per row;
    # LSV, each bank's neighbouring open rows' position differences over the bank's span
    widest = np.where(is_open, width, 0.0).max(axis=0)
    aav = np.where(is_open, width, 0.0).sum(axis=1) / max(widest.sum(), 1e-12)
    lsv = np.ones(len(rows))
    for s in range(len(rows)):
        open_rows = np.flatnonzero(is_open[s])
        if len(open_rows) < 2:
            continue
        for side in (0, 1):
            pos = rows[s, open_rows, side]
            span = pos.max() - pos.min()
            if span > 0:
                lsv[s] *= np.sum(span - np.abs(np.diff(pos))) / ((len(pos) - 1) * span)
    steps = np.diff(rows, axis=0)
    before, after = steps[:-1], steps[1:]  # (segments - 2, rows, 2): into and out of each
    kept = np.broadcast_to((is_open[:-2] & is_open[1:-1] & is_open[2:])[..., None], before.shape)
    moving = (np.abs(before) >= REVERSAL_MOVE) & (np.abs(after) >= REVERSAL_MOVE)
    turns = (moving & (before * after < 0.0))[kept]
    bends = np.abs(after - before)[kept]
    return {"mean_area": float(np.average(area, weights=mu)), "leaf_travel": travel,
            "small_openings": small, "mcs": float(np.average(aav * lsv, weights=mu)),
            "reversals": float(turns.mean()) if turns.size else 0.0,
            "arc_roughness": float(bends.mean()) if bends.size else 0.0}  # fmt: skip


def delivery_panels(axes, plans: list[tuple[dict, str, str]], machine: Delivery) -> None:
    """Draw MU per degree, dose rate, gantry speed and leaf speed over the gantry angle.

    ``plans`` hold ``(schedule, label, style)`` with the angles under ``"angles"``; each
    machine limit is a dotted line, an undeliverable sector a shaded band.
    """
    rows = (("mu", "MU per degree", None), ("dose_rate", "dose rate (MU/min)", machine.dose_rate),
            ("gantry", "gantry speed (°/s)", machine.gantry_speed),
            ("leaves", "fastest leaf (cm/s)", machine.leaf_speed))  # fmt: skip
    for ax, (key, label, limit) in zip(axes, rows, strict=True):
        for plan, name, style in plans:
            values = plan[key] / plan["spacing"] if key == "mu" else plan[key]
            ax.step(plan["angles"], values, where="mid", color=INK, ls=style, lw=1.1,
                    label=f"{name}: {plan['total'] / 60.0:.2f} min, "
                          f"{plan['mu'].sum():.0f} MU")  # fmt: skip
            for angle in plan["angles"][~plan["feasible"]]:
                ax.axvspan(angle - 0.5 * plan["spacing"], angle + 0.5 * plan["spacing"],
                           color=MUTED, alpha=0.25, lw=0)  # fmt: skip
        if limit is not None:
            ax.axhline(limit, color=MUTED, ls=":", lw=1.0)
        ax.set_ylabel(label, fontsize=8), ax.set_xlim(0.0, 360.0), ax.set_ylim(0.0, None)
        ax.tick_params(labelsize=7)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.25, lw=0.5)
    axes[0].legend(fontsize=7, frameon=False, loc="upper right")
    axes[-1].set_xlabel("gantry angle (°)")
    axes[0].set_title(f"delivery estimate, {machine.name}: {machine.dose_rate:g} MU/min"
                      f"{' fixed' if machine.fixed_rate else ''}, "
                      f"{machine.gantry_speed:g} °/s, {machine.leaf_speed:g} cm/s; "
                      "dotted: limits, shaded: not deliverable", fontsize=9, color=INK,
                      loc="left")  # fmt: skip


def sinogram_panels(axes, ap: Aperture, plan: dict, title: str, limit: float) -> None:
    """Draw the arc's leaf sinograms: each layer's and the rows' opening, and leaf speed.

    Opening width (cm, isocentre) per row or leaf over the gantry angle, and each row's
    fastest tip (cm/s) as a fraction of the machine's ``limit``.
    """
    layers = [] if len(ap.edges) == 1 else list(range(len(ap.edges)))
    panels = [(f"layer {k + 1} opening (cm)", ap.edges[k], ap.strips[k]) for k in layers]
    rows = ap.rows
    centres = ap.row_centres
    strips = np.stack([centres - 0.5 * ap.width, centres + 0.5 * ap.width], axis=1)
    panels.append(("opening (cm)" if not layers else "opening through all layers (cm)",
                   rows, strips))  # fmt: skip
    top = max(float((p[1][..., 1] - p[1][..., 0]).max()) for p in panels)
    half = 0.5 * plan["spacing"]
    edges_angle = np.append(ap.angles - half, ap.angles[-1] + half)
    for ax, (label, edges, strip) in zip(axes, panels, strict=False):
        v = np.append(strip[:, 0], strip[-1, 1])
        mesh = ax.pcolormesh(edges_angle, v, (edges[..., 1] - edges[..., 0]).T, cmap="Blues",
                             vmin=0.0, vmax=top, rasterized=True)  # fmt: skip
        plt.colorbar(mesh, ax=ax, pad=0.01).set_label(label, fontsize=7)
    speed = np.abs(np.diff(rows, axis=0)).max(axis=2) / plan["time"][:-1, None]
    ax = axes[len(panels)]
    mesh = ax.pcolormesh(edges_angle[:-1], np.append(strips[:, 0], strips[-1, 1]),
                         speed.T / limit, cmap="Oranges", vmin=0.0, vmax=1.0,
                         rasterized=True)  # fmt: skip
    plt.colorbar(mesh, ax=ax, pad=0.01).set_label("row's fastest tip / limit", fontsize=7)
    for ax in axes:
        ax.set_ylabel("across the leaves (cm)", fontsize=7), ax.tick_params(labelsize=7)
    axes[-1].set_xlabel("gantry angle (°)")
    axes[0].set_title(title, fontsize=9, color=INK, loc="left")
