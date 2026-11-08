"""Draw a patient case's plans: doses on the CT, their differences and DVHs, at D95 = prescription.

Renders ``results/<case>/patient_plan.png``. The stored plan's Monte Carlo dose comes from
``recalc_stored.py``, the arc's from ``rescore.py --check``::

    TG119_OBJECTIVES=1THA006 python studies/tg119/patient_figure.py arc_pilot
"""

from __future__ import annotations

import sys

import matplotlib.pyplot as plt
import numpy as np
from case import OBJECTIVES, RESULTS, load_case, synthrad_stored_dose
from matplotlib.gridspec import GridSpec
from report import INK, MUTED, dvh

# colour and line style both name the plan, so print and colour-blind readers keep them apart
PLANS = (("matRad 9 beams, pencil beam", "#2a78d6", "--"),
         ("matRad 9 beams, Monte Carlo", "#eb6834", "-"),
         ("arc, Monte Carlo", "#1baf7a", "-"))  # fmt: skip
ORGANS = (("Target", "target"), ("Lungs", "lungs"), ("Heart", "heart"), ("Esophagus", "esophagus"))
ZOOM = 5.0  # cm around the isocentre in the zoomed maps
LOWEST = 0.1  # of the prescription: less stays out of the dose wash
DIFFERENCE = 15.0  # Gy at the ends of the difference maps


def scaled(case, dose: np.ndarray) -> np.ndarray:
    """Return ``dose`` scaled so the target's D95 is the prescription."""
    return dose * case.prescription / np.percentile(dose[case.structures[case.target]], 5)


def on_plane(
    case, cube: np.ndarray, plane: str
) -> tuple[np.ndarray, tuple, np.ndarray, np.ndarray]:
    """Return a cube's slice through the isocentre, its extent and voxel centres (cm)."""
    sx, sy, sz = case.grid.spacing
    j, k = int(case.iso[1] / sy), int(case.iso[2] / sz)
    if plane == "axial":
        cut, first, second = cube[:, :, k].T, sx, sy
    elif plane == "coronal":
        cut, first, second = cube[:, j, :].T, sx, sz
    else:
        raise ValueError(plane)
    ny, nx = cut.shape
    extent = (0.0, nx * first, ny * second, 0.0)
    return cut, extent, (np.arange(nx) + 0.5) * first, (np.arange(ny) + 0.5) * second


def map_panel(ax, case, shown: np.ndarray, title: str, plane: str = "axial", zoom: bool = False,
              cmap: str = "inferno", vmin: float = 0.0, vmax: float | None = None,
              alpha: float = 0.85):  # fmt: skip
    """Draw a wash over the CT with the target's and the organs' outlines."""
    hu, extent, xc, yc = on_plane(case, case.hu, plane)
    ax.imshow(hu, cmap="gray", vmin=-1000.0, vmax=800.0, extent=extent)
    wash, *_ = on_plane(case, shown, plane)
    im = ax.imshow(wash, cmap=cmap, vmin=vmin, vmax=vmax, extent=extent, alpha=alpha)
    for name, _ in ORGANS:
        if name not in case.structures:
            continue
        mask, *_ = on_plane(case, case.structures[name], plane)
        if mask.any():
            line = (1.2, "white") if name == case.target else (0.5, "#c3c2b7")
            ax.contour(xc, yc, mask.astype(float), levels=[0.5], linewidths=line[0], colors=line[1])
    if zoom:
        centre = (case.iso[0], case.iso[1] if plane == "axial" else case.iso[2])
        ax.set_xlim(centre[0] - ZOOM, centre[0] + ZOOM)
        ax.set_ylim(centre[1] + ZOOM, centre[1] - ZOOM)
    ax.set_title(title, fontsize=9, color=INK, loc="left")
    ax.set_xticks([]), ax.set_yticks([])
    return im


def main() -> None:
    """Draw the figure of one arc plan against the stored plan."""
    name = sys.argv[1]
    case = load_case()
    rx = case.prescription
    with np.load(RESULTS / f"{name}.npz") as saved:
        arc = saved["final_dose_32M"].astype(float).reshape(case.grid.shape)
    with np.load(RESULTS / "stored_mc.npz") as saved:
        mc = saved["dose"].astype(float)
    doses = [scaled(case, d) for d in (synthrad_stored_dose(OBJECTIVES), mc, arc)]
    # air's dose is noise (1/density): the washes stay on the patient
    patient = np.any(list(case.structures.values()), axis=0)
    fig = plt.figure(figsize=(14, 16.5))
    grid = GridSpec(4, 13, figure=fig, height_ratios=[1.0, 1.25, 1.0, 0.95],
                    width_ratios=[1.0] * 12 + [0.2], left=0.04, right=0.95, top=0.97, bottom=0.05,
                    hspace=0.18, wspace=0.5)  # fmt: skip
    im = None
    for p, ((label, *_), dose) in enumerate(zip(PLANS, doses, strict=True)):
        wash = np.where(patient & (dose >= LOWEST * rx), dose, np.nan)
        cell = grid[0, 4 * p : 4 * (p + 1)]
        im = map_panel(fig.add_subplot(cell), case, wash, f"{label}: axial", vmax=1.3 * rx)
        cell = grid[1, 4 * p : 4 * (p + 1)]
        map_panel(fig.add_subplot(cell), case, wash, "around the target", zoom=True, vmax=1.3 * rx)
    fig.colorbar(im, cax=fig.add_subplot(grid[0:2, 12]), label="dose (Gy)")
    pb, stored, plan = doses
    significant = patient & (np.maximum.reduce(doses) >= LOWEST * rx)
    wash = np.where(patient & (plan >= LOWEST * rx), plan, np.nan)
    map_panel(fig.add_subplot(grid[2, 0:4]), case, wash, "arc, Monte Carlo: coronal",
              plane="coronal", vmax=1.3 * rx)  # fmt: skip
    differences = (("matRad: Monte Carlo minus pencil beam", stored - pb),
                   ("arc minus matRad, both Monte Carlo", plan - stored))  # fmt: skip
    for p, (title, difference) in enumerate(differences, start=1):
        wash = np.where(significant, difference, np.nan)
        cell = grid[2, 4 * p : 4 * (p + 1)]
        diff_im = map_panel(fig.add_subplot(cell), case, wash, title, cmap="RdBu_r",
                            vmin=-DIFFERENCE, vmax=DIFFERENCE)  # fmt: skip
    fig.colorbar(diff_im, cax=fig.add_subplot(grid[2, 12]), label="dose difference (Gy)")
    for a, (organ, label) in enumerate(ORGANS):
        ax = fig.add_subplot(grid[3, 3 * a : 3 * (a + 1)])
        top = 1.3 * rx if organ == case.target else 0.8 * rx
        low = 0.8 * rx if organ == case.target else 0.0
        levels = np.linspace(low, top, 300)
        for (plan_label, colour, style), dose in zip(PLANS, doses, strict=True):
            ax.plot(levels, dvh(dose, case.structures[organ], levels), color=colour, ls=style,
                    lw=2, label=plan_label)  # fmt: skip
        if organ == case.target:
            ax.axvline(rx, color=MUTED, lw=0.8)
        ax.set_xlabel("dose (Gy)"), ax.set_title(label, fontsize=9, color=INK, loc="left")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.25, lw=0.5)
        if a == 0:
            ax.set_ylabel("volume (%)")
        if a == 1:  # the target's curves fill its panel; this one has room
            ax.legend(frameon=False, fontsize=8, loc="upper right")
    out = RESULTS / "patient_plan.png"
    fig.savefig(out, dpi=110)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
