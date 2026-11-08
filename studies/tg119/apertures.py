"""Draw the arcs' apertures for the abstract's figures, each MLC layer in its own colour.

The open area, the row through the isocentre and beam's-eye views.

An ``Aperture`` holds a plan's leaves at the isocentre as its machine and head have them:
every layer's strips (across the leaves) and tip edges (along the leaf travel), the row
width, the tracking jaws' edges, and the head's collimator turn, so a plan of any head
draws in any process. ``aperture`` builds one from a saved plan's tips.
"""

from __future__ import annotations

from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
from case import JAW_MARGIN, OPEN_GAP, TO_MID, bev_coordinates, voxel_centres
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from report import INK, MUTED

# the reference palette's orange and violet (CVD separation 29): the stacked MLC's
# proximal and distal layer; a single MLC is drawn in ink
LAYER_COLOURS = ("#eb6834", "#6250d6")
LAYER_NAMES = ("proximal layer", "distal layer")
SNAPSHOTS = (0.0, 90.0, 180.0, 270.0)  # gantry angles of the beam's-eye views (nearest)
OUTLINE_BIN = 0.25  # cm: the target projection's raster in the beam's-eye views


@dataclass
class Aperture:
    """A plan's leaves at the isocentre (cm), per layer, over its arc."""

    angles: np.ndarray  # (segments,) gantry degrees
    strips: list[np.ndarray]  # per layer (leaves, 2): each leaf's extent across the leaves
    edges: list[np.ndarray]  # per layer (segments, leaves, 2): its tips along the travel
    width: float  # a row's width: the single MLC's leaf, half the stacked leaf
    jaws: np.ndarray | None = None  # (segments, 2) the tracking jaws' edges across the leaves
    collimator: float = 0.0  # the head's turn (deg)

    @property
    def row_centres(self) -> np.ndarray:
        """Each row's centre across the leaves: the rows tile the strips' common extent."""
        low = max(strips[0, 0] for strips in self.strips)
        high = min(strips[-1, 1] for strips in self.strips)
        n = round((high - low) / self.width)
        return low + (np.arange(n) + 0.5) * self.width

    def leaf_over(self, layer: int, centre: float) -> int:
        """Return the leaf of ``layer`` over the row centred at ``centre``."""
        return int(np.searchsorted(self.strips[layer][:, 0], centre + 1e-9) - 1)

    @property
    def rows(self) -> np.ndarray:
        """``(segments, rows, 2)``: each row's opening through every layer (shut: no width)."""
        out = []
        for centre in self.row_centres:
            through = np.stack([e[:, self.leaf_over(k, centre)] for k, e in enumerate(self.edges)])
            neg = through[..., 0].max(axis=0)
            out.append(np.stack([neg, np.maximum(through[..., 1].min(axis=0), neg)], axis=-1))
        return np.stack(out, axis=1)

    @property
    def colours(self) -> tuple[str, ...]:
        """The layers' colours: ink for a single MLC."""
        return (INK,) if len(self.edges) == 1 else LAYER_COLOURS[: len(self.edges)]


def centred_strips(n: int, width: float) -> np.ndarray:
    """Return ``n`` strips of ``width`` centred on the axis, ``(n, 2)``."""
    edges = (np.arange(n + 1) - 0.5 * n) * width
    return np.stack([edges[:-1], edges[1:]], axis=1)


def aperture(machine, angles: np.ndarray, tips: np.ndarray, width: float,
             collimator: float = 0.0) -> Aperture:  # fmt: skip
    """Return the ``Aperture`` of mid-plane ``tips`` on ``machine`` in a head of row ``width``.

    The stacked layers have their own strips; a single MLC's leaves are rows of the head's
    ``width``. Tracking jaws across the leaves (machine ``y``) clear the open rows by
    ``JAW_MARGIN``, as ``Machine.jaw_settings`` sets them.
    """
    strips, edges, start = [], [], 0
    stacked = len(machine.layers) > 1
    for layer in machine.layers:
        n = layer.n_pairs if stacked else tips.shape[1]
        part = tips[:, start : start + n] / layer.to_mid
        strips.append(np.stack([layer.edges[:-1], layer.edges[1:]], 1) if stacked
                      else centred_strips(n, width))  # fmt: skip
        edges.append(part)
        start += n
    jaws = None
    if any(jaw.axis == "v" for jaw in machine.jaws):
        rows = strips[0]
        is_open = edges[0][..., 1] - edges[0][..., 0] > OPEN_GAP / TO_MID
        low = np.where(is_open, rows[:, 0], np.inf).min(axis=1)
        high = np.where(is_open, rows[:, 1], -np.inf).max(axis=1)
        shut = ~(low <= high)
        jaws = np.stack([np.where(shut, 0.0, low) - JAW_MARGIN,
                         np.where(shut, 0.0, high) + JAW_MARGIN], axis=1)  # fmt: skip
    return Aperture(np.asarray(angles, dtype=float), strips, edges, width, jaws, collimator)


def open_area(openings: np.ndarray, width: float) -> np.ndarray:
    """Return each segment's open area (cm^2) from its rows' ``openings`` (isocentre cm).

    ``width`` is a row's at the isocentre (the plan's head's). A row narrower than
    ``OPEN_GAP`` is shut, as the tracking jaws read it; every open row lies inside the
    jaws, which clear the opening's bounding box.
    """
    gap = openings[..., 1] - openings[..., 0]
    return np.where(gap > OPEN_GAP / TO_MID, gap, 0.0).sum(axis=-1) * width


def _around(angles: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return gantry radians and values, closed on the first angle if the arc goes round."""
    theta, values = np.radians(angles), np.asarray(values)
    step = np.min(np.diff(angles)) if len(angles) > 1 else 360.0
    if angles[-1] - angles[0] + step >= 360.0 - 1e-6:
        theta, values = np.append(theta, theta[0] + 2.0 * np.pi), np.append(values, values[0])
    return theta, values


def _gantry(ax, title: str) -> None:
    """Set a polar axis to gantry angles: 0 at the top, clockwise."""
    ax.set_theta_zero_location("N"), ax.set_theta_direction(-1)
    ax.set_title(title, fontsize=10, color=INK, pad=14)
    ax.tick_params(labelsize=7, colors=INK)
    ax.grid(alpha=0.3, lw=0.5)


def area_panel(ax, plans: list[tuple[Aperture, str, str]], title: str) -> None:
    """Draw each plan's open area (cm^2) per gantry angle.

    ``plans`` hold ``(aperture, label, style)``.
    """
    for ap, label, style in plans:
        area = open_area(ap.rows, ap.width)
        ax.plot(*_around(ap.angles, area), color=INK, ls=style, lw=1.4,
                label=f"{label}, mean {area.mean():.0f} cm²")  # fmt: skip
    ax.set_ylim(0.0, None)
    ax.yaxis.set_major_locator(plt.MaxNLocator(3))
    ax.set_rlabel_position(202.5)  # the lower left, where the labels cross the fewest curves
    _gantry(ax, title)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.06), fontsize=7, frameon=False)


def leaf_panel(ax, plans: list[tuple[Aperture, str, str]], title: str) -> None:
    """Draw the row through the isocentre around a ring at the axis, every layer's leaves.

    The ring, 1 cm beyond the widest tip, is the central axis; inward is the negative tip,
    outward the positive, in cm at the isocentre. Each layer's leaf over the row is drawn
    in its colour, the method by line style; the row's opening through all layers is
    shaded, darker where the plans agree.
    """
    tips = []
    for ap, *_ in plans:
        centre = ap.row_centres[np.argmin(np.abs(ap.row_centres))]
        tips.append([e[:, ap.leaf_over(k, centre)] for k, e in enumerate(ap.edges)])
    ring = np.ceil(max(np.abs(t).max() for layers in tips for t in layers)) + 1.0
    for (ap, _, style), layers in zip(plans, tips, strict=True):
        rows = ap.rows[:, np.argmin(np.abs(ap.row_centres))]
        theta, lo = _around(ap.angles, ring + rows[:, 0])
        ax.fill_between(theta, lo, _around(ap.angles, ring + rows[:, 1])[1], color=INK,
                        alpha=0.15, lw=0)  # fmt: skip
        for layer, colour in zip(layers, ap.colours, strict=True):
            for side in (0, 1):
                ax.plot(theta, _around(ap.angles, ring + layer[:, side])[1], color=colour,
                        ls=style, lw=1.1)  # fmt: skip
    ax.plot(np.linspace(0.0, 2.0 * np.pi, 361), np.full(361, ring), color=MUTED, lw=0.7, ls=":")
    ticks = np.array([1.0 - ring, 0.0, ring - 1.0])
    ax.set_yticks(ring + ticks, [f"{t:+g} cm" if t else "axis" for t in ticks])
    ax.set_ylim(0.0, 2.0 * ring)
    ax.set_rlabel_position(202.5)
    _gantry(ax, title)
    ax.legend(handles=_legend(plans), loc="upper center", bbox_to_anchor=(0.5, -0.06),
              fontsize=7, frameon=False, ncol=2)  # fmt: skip


def _legend(plans: list[tuple[Aperture, str, str]], filled: bool = False) -> list:
    """Return the handles naming the methods (ink line styles) and a stack's layers."""
    handles = [Line2D([], [], color=INK, ls=style, lw=1.2, label=label)
               for _, label, style in plans]  # fmt: skip
    layered = next((ap for ap, *_ in plans if len(ap.edges) > 1), None)
    if layered is not None:
        for colour, name in zip(layered.colours, LAYER_NAMES, strict=False):
            handles.append(Patch(color=colour, alpha=0.5, label=name) if filled
                           else Line2D([], [], color=colour, lw=1.6, label=name))  # fmt: skip
    return handles


def nearest(angles: np.ndarray, gantry: float) -> int:
    """Return the segment whose gantry angle is nearest ``gantry``."""
    return int(np.argmin(np.abs((angles - gantry + 180.0) % 360.0 - 180.0)))


def target_outline(ax, case, angle: float, collimator: float, reach: float) -> None:
    """Outline the target's projection at the isocentre (beam's-eye view)."""
    points = voxel_centres(case.grid, case.structures[case.target])
    jitter = np.random.default_rng(0).uniform(-0.5, 0.5, (4, *points.shape))
    spread = (points[None] + jitter * np.asarray(case.grid.spacing)).reshape(-1, 3)
    bev = bev_coordinates(case, spread, angle, collimator)
    bins = np.arange(-reach, reach + OUTLINE_BIN, OUTLINE_BIN)
    counts, _, _ = np.histogram2d(bev[:, 0], bev[:, 1], bins=(bins, bins))
    centres = 0.5 * (bins[1:] + bins[:-1])
    ax.contour(centres, centres, (counts > 0).T.astype(float), levels=[0.5], colors=INK,
               linewidths=1.4)  # fmt: skip


def bev_panel(ax, case, ap: Aperture, segment: int, title: str) -> None:
    """Draw one segment in the beam's eye: every layer's leaf banks, jaws, target outline."""
    reach = max(np.abs(e).max() for e in ap.edges)
    for strips, edges, colour in zip(ap.strips, ap.edges, ap.colours, strict=True):
        centre, height = strips.mean(axis=1), strips[:, 1] - strips[:, 0]
        neg, pos = edges[segment, :, 0], edges[segment, :, 1]
        style = {"height": height, "color": colour, "alpha": 0.35, "edgecolor": colour,
                 "linewidth": 0.5}  # fmt: skip
        ax.barh(centre, neg + reach, left=-reach, **style)
        ax.barh(centre, reach - pos, left=pos, **style)
    low = min(s[0, 0] for s in ap.strips)
    high = max(s[-1, 1] for s in ap.strips)
    if ap.jaws is not None:
        for a, b in ((low, ap.jaws[segment, 0]), (ap.jaws[segment, 1], high)):  # hatched: the
            ax.axhspan(a, b, fill=False, hatch="///", edgecolor=MUTED, lw=0.6)  # leaves are grey
    target_outline(ax, case, ap.angles[segment], ap.collimator, reach)
    ax.set_xlim(-reach, reach), ax.set_ylim(low, high), ax.set_aspect("equal")
    travel = "leaf travel = gantry axis" if ap.collimator else "leaf travel"
    ax.set_xlabel(f"{travel} (cm)", fontsize=8), ax.set_ylabel("across the leaves (cm)", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.set_title(f"{title}, gantry {ap.angles[segment]:g}°", fontsize=9, color=INK, loc="left")


def bev_legend(ax, plans: list[tuple[Aperture, str, str]]) -> None:
    """Name the beam's-eye views' layers, jaws and the target outline below ``ax``."""
    handles = [Patch(color=c, alpha=0.5, label=n) for ap, *_ in plans[:1]
               for c, n in zip(ap.colours, LAYER_NAMES if len(ap.edges) > 1 else ("leaves",),
                               strict=False)]  # fmt: skip
    if any(ap.jaws is not None for ap, *_ in plans):
        handles.append(Patch(fill=False, hatch="///", edgecolor=MUTED, label="tracking jaws"))
    handles.append(Line2D([], [], color=INK, lw=1.4, label="target (PTV) projection"))
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=7,
              frameon=False, ncol=len(handles))  # fmt: skip
