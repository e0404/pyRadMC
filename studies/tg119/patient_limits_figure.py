"""Draw a patient plan against its limits, and the target's dose against depth and density.

Renders ``results/<case>/limits_<plan>.png`` at D95 = the prescription. The stored matRad plan,
its own pencil-beam dose, is a baseline for the limits, not a reference for plan quality::

    TG119_OBJECTIVES=1THA225 python studies/tg119/patient_limits_figure.py arc_under_s1
"""

from __future__ import annotations

import sys

import matplotlib.pyplot as plt
import numpy as np
from case import OBJECTIVES, RESULTS, load_case, synthrad_stored_dose
from matplotlib.gridspec import GridSpec
from patient_figure import LOWEST, map_panel, on_plane, scaled
from patient_report import LIMITS, TARGET_HOT, saved_dose
from report import INK, MUTED, dvh
from scipy.ndimage import distance_transform_edt

# colour and line style both name the plan, so print and colour-blind readers keep them apart
ARC = ("arc, Monte Carlo", "#1baf7a", "-")
BASELINE = ("matRad class solution, pencil beam", "#2a78d6", "--")
HOT_LINE = "#35d0e0"  # the hot limit's isodose, against the wash's warm colours
ORGANS = (("Target", "target"), ("Lungs", "lungs"), ("Heart", "heart"), ("Esophagus", "esophagus"))
MARGIN = 1.5  # cm around the target in the zoomed maps
SHELL = 0.3  # cm, the width of a depth bin: one voxel


def depth_profile(values: np.ndarray, target: np.ndarray, spacing) -> tuple:
    """Return the shells' mean depths inside ``target`` and the mean of ``values`` in each."""
    depth = distance_transform_edt(target, sampling=spacing)[target]
    shell = (depth / SHELL).astype(int)
    filled = np.unique(shell)
    means = [values[target][shell == s].mean() for s in filled]
    return (filled + 0.5) * SHELL, np.array(means)


def zoom_to(ax, case, plane: str = "axial") -> None:
    """Limit a map to the target's extent in its slice, with a margin."""
    mask, _, xc, yc = on_plane(case, case.structures[case.target], plane)
    ys, xs = np.nonzero(mask)
    ax.set_xlim(xc[xs.min()] - MARGIN, xc[xs.max()] + MARGIN)
    ax.set_ylim(yc[ys.max()] + MARGIN, yc[ys.min()] - MARGIN)


def limits_on(organ: str, case) -> list[tuple[float, float, str]]:
    """Return the ``(Gy, percent, marker)`` volume limits on one organ's DVH."""
    if organ == case.target:
        return [(case.prescription, 95.0, "^"), (*TARGET_HOT, "v")]
    return [(metric[1], limit, "v") for name, metric, limit in LIMITS
            if name == organ and metric[0] == "V"]  # fmt: skip


def main() -> None:
    """Draw one arc plan with the stored plan as the limits' baseline."""
    name = sys.argv[1]
    case = load_case()
    rx = case.prescription
    target = case.structures[case.target]
    patient = np.any(list(case.structures.values()), axis=0)  # air's dose is noise (1/density)
    arc = scaled(case, saved_dose(name, case))
    baseline = scaled(case, synthrad_stored_dose(OBJECTIVES))
    density = case.grid.density
    plans = ((ARC, arc), (BASELINE, baseline))

    fig = plt.figure(figsize=(14, 12.5))
    grid = GridSpec(3, 13, figure=fig, height_ratios=[1.0, 0.9, 0.8],
                    width_ratios=[1.0] * 12 + [0.2], left=0.05, right=0.95, top=0.94, bottom=0.05,
                    hspace=0.24, wspace=0.7)  # fmt: skip
    cc = target.sum() * np.prod(case.grid.spacing)
    fig.suptitle(f"{OBJECTIVES}: target {cc:.0f} cc, {name}, plans at D95 = {rx:.0f} Gy",
                 color=INK, x=0.05, ha="left", fontsize=12)  # fmt: skip

    def wash_of(dose: np.ndarray) -> np.ndarray:
        return np.where(patient & (dose >= LOWEST * rx), dose, np.nan)

    panels = (("arc: axial", arc, "axial"), ("arc: coronal", arc, "coronal"),
              ("matRad baseline: axial", baseline, "axial"))  # fmt: skip
    for p, (title, dose, plane) in enumerate(panels):
        im = map_panel(fig.add_subplot(grid[0, 4 * p : 4 * (p + 1)]), case, wash_of(dose), title,
                       plane=plane, vmax=1.3 * rx)  # fmt: skip
    fig.colorbar(im, cax=fig.add_subplot(grid[0, 12]), label="dose (Gy)")

    ax = fig.add_subplot(grid[1, 0:3])
    map_panel(ax, case, wash_of(arc), f"arc in the target: {TARGET_HOT[0]:.0f} Gy line in cyan",
              vmax=1.3 * rx)  # fmt: skip
    cut, _, xc, yc = on_plane(case, arc, "axial")
    ax.contour(xc, yc, np.where(on_plane(case, patient, "axial")[0], cut, 0.0),
               levels=[TARGET_HOT[0]], colors=HOT_LINE, linewidths=1.0)  # fmt: skip
    zoom_to(ax, case)

    ax = fig.add_subplot(grid[1, 3:6])
    shown = np.where(patient, density, np.nan)
    im = map_panel(ax, case, shown, "density (g/cm³), same view", cmap="viridis", vmax=1.2)
    zoom_to(ax, case)
    fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.046, pad=0.03)

    ax = fig.add_subplot(grid[1, 6:9])
    for (label, colour, style), dose in plans:
        x, mean = depth_profile(dose, target, case.grid.spacing)
        ax.plot(x, mean, color=colour, ls=style, lw=2, label=label)
    ax.axhline(TARGET_HOT[0], color=MUTED, lw=0.8)
    ax.text(0.01, TARGET_HOT[0], f"{TARGET_HOT[0]:.0f} Gy", color=MUTED, fontsize=8, va="bottom",
            transform=ax.get_yaxis_transform())  # fmt: skip
    ax.set_xlabel("depth inside the target's edge (cm)"), ax.set_ylabel("mean dose (Gy)")
    ax.set_title("target dose by depth", fontsize=9, color=INK, loc="left")
    ax.legend(frameon=False, fontsize=8, loc="lower right")

    ax2 = fig.add_subplot(grid[1, 9:12])
    x, mean = depth_profile(density, target, case.grid.spacing)
    ax2.plot(x, mean, color=INK, lw=2)
    ax2.set_ylim(0.0, None)
    ax2.set_xlabel("depth inside the target's edge (cm)"), ax2.set_ylabel("mean density (g/cm³)")
    ax2.set_title("target density by depth", fontsize=9, color=INK, loc="left")
    for each in (ax, ax2):
        each.spines[["top", "right"]].set_visible(False)
        each.grid(alpha=0.25, lw=0.5)

    for a, (organ, label) in enumerate(ORGANS):
        ax = fig.add_subplot(grid[2, 3 * a : 3 * (a + 1)])
        mask = target if organ == case.target else case.whole[organ]
        low, top = (0.8 * rx, 1.3 * rx) if organ == case.target else (0.0, 1.3 * rx)
        levels = np.linspace(low, top, 300)
        for (_, colour, style), dose in plans:
            ax.plot(levels, dvh(dose, mask, levels), color=colour, ls=style, lw=2)
        for gy, percent, marker in limits_on(organ, case):
            ax.plot(gy, percent, marker, color=INK, ms=8, mec="white", mew=0.8, zorder=5)
            # the target's falling curves pass right of its hot limit; the space left of it is free
            left = organ == case.target and marker == "v"
            ax.annotate(f"V{gy:.0f} {'≥' if marker == '^' else '≤'} {percent:g} %", (gy, percent),
                        xytext=(-6 if left else 6, 5), textcoords="offset points", fontsize=8,
                        color=INK, ha="right" if left else "left")  # fmt: skip
        ax.set_ylim(0.0, 102.0)
        ax.set_xlabel("dose (Gy)"), ax.set_title(label, fontsize=9, color=INK, loc="left")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.25, lw=0.5)
        if a == 0:
            ax.set_ylabel("volume (%)")
    out = RESULTS / f"limits_{name}.png"
    fig.savefig(out, dpi=110)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
