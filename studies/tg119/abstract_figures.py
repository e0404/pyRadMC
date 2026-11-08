"""Draw one patient's abstract plans: an axial slice per plan and the organs' DVHs.

Renders ``results/<patient>/abstract_figure.png`` after ``abstract_score.sh``: the stored
matRad plan (a baseline for the limits, not a reference for plan quality), the MC DAO's
seed 1 and the beamlet DAO, each at 0 T and 1.5 T, every plan at D95 = the prescription
on its own dose. The DVH markers are the limits of ``patient_report.py``; the lungs' are
read on lungs minus PTV. ``key=plan`` replaces a default plan name, as for the reference::

    TG119_OBJECTIVES=1THA210 python abstract_figures.py mc0=arc_dly0_s1 b0=arc_bly0_beamlet_dlg
"""

from __future__ import annotations

import sys

import matplotlib.pyplot as plt
import numpy as np
from case import LIMITS_MINUS_TARGET, OBJECTIVES, RESULTS, load_case, synthrad_stored_dose
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from patient_figure import map_panel, on_plane, scaled
from patient_limits_figure import limits_on
from patient_report import LIMITS, TARGET_HOT, saved_dose
from report import INK, MUTED, dvh

MC, BEAMLET = "#1baf7a", "#2a78d6"
# key, label, colour (the method), line style (the field)
PLANS = (("matrad", "matRad class solution, pencil beam", MUTED, ":"),
         ("mc0", "MC DAO, 0 T", MC, "-"), ("b0", "beamlet DAO, 0 T", BEAMLET, "-"),
         ("mc15", "MC DAO, 1.5 T", MC, "--"),
         ("b15", "beamlet DAO, 1.5 T", BEAMLET, "--"))  # fmt: skip
DEFAULT_NAMES = {"mc0": "arc_m0_s1", "b0": "arc_b0_beamlet_dlg", "mc15": "arc_m15_s1",
                 "b15": "arc_b15_beamlet_dlg"}  # fmt: skip
ORGANS = (("Target", "target (PTV)"), ("Lungs", "lungs"), ("Heart", "heart"),
          ("Esophagus", "oesophagus"), ("SpinalCord", "spinal cord"))  # fmt: skip
TOP = 1.2  # of the prescription: the top of the DVHs' dose axis
HALF_VIEW = 13.0  # cm either side of the isocentre in the slices: both lungs, cord and heart
# the dose maps (the person directing's convention): continuous jet, one window for every
# plan with the prescription at 90 % of it so hot spots read alike, no wash below 5 % of
# the prescription, isodose lines at 50, 80 and 100 % and the target's goals beyond those
CUTOFF = 0.05
PRESCRIPTION_AT = 0.9
ISODOSES = (50.0, 80.0, 100.0)


def isodose_levels(rx: float) -> list[float]:
    """Return the isodose lines in percent of ``rx``: ``ISODOSES`` and the target's hot limit."""
    return sorted({*ISODOSES, round(100.0 * TARGET_HOT[0] / rx, 1)})


def colour_window(rx: float) -> tuple[float, float]:
    """Return the dose maps' ``(vmin, vmax)``: ``rx`` at ``PRESCRIPTION_AT`` of the scale."""
    return 0.0, rx / PRESCRIPTION_AT


def _organ_mask(case, organ: str) -> np.ndarray | None:
    """Return the mask a limit reads (the target's own), or ``None`` if the patient lacks it."""
    mask = case.structures[case.target] if organ == case.target else (case.whole or {}).get(organ)
    return mask if mask is not None and mask.any() else None


def _near_max_limits(organ: str) -> list[float]:
    """Return the Gy of the near-maximum (``D0.03 cc``) limits on one organ."""
    return [limit for name, metric, limit in LIMITS if name == organ and metric[0] == "D"]


def draw(case, doses: dict[str, np.ndarray], title: str, out) -> list[str]:
    """Draw the slices and DVHs of ``doses`` (keys of ``PLANS``) to ``out``; return the organs."""
    rx = case.prescription
    plans = [(key, label, colour, style) for key, label, colour, style in PLANS if key in doses]
    organs = [(o, label) for o, label in ORGANS if _organ_mask(case, o) is not None]
    patient = np.any(list(case.structures.values()), axis=0)  # air's dose is noise (1/density)
    n = max(len(plans), len(organs))
    fig = plt.figure(figsize=(4.2 * n + 0.6, 8.6))
    grid = GridSpec(2, n + 1, figure=fig, width_ratios=[1.0] * n + [0.05],
                    height_ratios=[1.2, 0.8], left=0.035, right=0.96, top=0.93, bottom=0.12,
                    hspace=0.22, wspace=0.22)  # fmt: skip
    fig.suptitle(title, color=INK, x=0.04, ha="left", fontsize=12)
    vmin, vmax = colour_window(rx)
    percents = isodose_levels(rx)
    for p, (key, label, *_) in enumerate(plans):
        ax = fig.add_subplot(grid[0, p])
        wash = np.where(patient & (doses[key] >= CUTOFF * rx), doses[key], np.nan)
        im = map_panel(ax, case, wash, label, cmap="jet", vmin=vmin, vmax=vmax)
        cut, _, xc, yc = on_plane(case, doses[key], "axial")
        inside = on_plane(case, patient, "axial")[0]
        lines = ax.contour(xc, yc, np.where(inside, cut, 0.0) * 100.0 / rx, levels=percents,
                           colors=INK, linewidths=0.7)  # fmt: skip
        ax.clabel(lines, fmt="%g%%", fontsize=6, inline_spacing=2)
        ax.set_xlim(max(case.iso[0] - HALF_VIEW, 0.0), min(case.iso[0] + HALF_VIEW, xc[-1] + xc[0]))
    bar = fig.colorbar(im, cax=fig.add_subplot(grid[0, n]), label="dose (Gy)")
    bar.ax.axhline(rx, color=INK, lw=1.2)  # the prescription, at PRESCRIPTION_AT of the scale
    for a, (organ, label) in enumerate(organs):
        ax = fig.add_subplot(grid[1, a])
        mask = _organ_mask(case, organ)
        low = 0.8 * rx if organ == case.target else 0.0
        levels = np.linspace(low, TOP * rx, 300)
        for key, _, colour, style in plans:
            ax.plot(levels, dvh(doses[key], mask, levels), color=colour, ls=style, lw=1.6)
        for gy, percent, marker in limits_on(organ, case):
            ax.plot(gy, percent, marker, color=INK, ms=7, mec="white", mew=0.8, zorder=5)
        for gy in _near_max_limits(organ):
            ax.axvline(gy, color=INK, lw=0.8, ls=(0, (2, 2)))
            ax.text(gy, 96.0, " D0.03 cc", color=INK, fontsize=7, va="top")
        name = label + (" minus PTV" if organ in LIMITS_MINUS_TARGET else "")
        ax.set_title(name, fontsize=9, color=INK, loc="left")
        ax.set_ylim(0.0, 102.0), ax.set_xlabel("dose (Gy)")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.25, lw=0.5)
        if a == 0:
            ax.set_ylabel("volume (%)")
    handles = [Line2D([], [], color=c, ls=s, lw=1.6, label=lab) for _, lab, c, s in plans]
    handles.append(Line2D([], [], color=INK, marker="v", ls="none", label="volume limit"))
    fig.legend(handles=handles, loc="lower left", ncol=len(handles), frameon=False, fontsize=8,
               bbox_to_anchor=(0.04, 0.01))  # fmt: skip
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return [organ for organ, _ in organs]


def main() -> None:
    """Draw the patient's abstract plans that exist, ``key=plan`` overriding a default."""
    names = dict(DEFAULT_NAMES)
    for arg in sys.argv[1:]:
        key, _, name = arg.partition("=")
        if key not in names:
            raise SystemExit(f"unknown plan {key!r}: one of {', '.join(names)}")
        names[key] = name
    case = load_case()
    doses = {"matrad": scaled(case, synthrad_stored_dose(OBJECTIVES))}
    for key, name in names.items():
        if (RESULTS / f"{name}.npz").exists():
            doses[key] = scaled(case, saved_dose(name, case))
        else:
            print(f"no {name}: {key} left out")
    cc = case.structures[case.target].sum() * np.prod(case.grid.spacing)
    title = f"{OBJECTIVES}: target {cc:.0f} cc, plans at D95 = {case.prescription:.0f} Gy"
    out = RESULTS / "abstract_figure.png"
    draw(case, doses, title, out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
