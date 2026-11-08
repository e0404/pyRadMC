"""Draw one patient's abstract plans: dose slices, DVHs and the arcs' apertures.

Renders after ``abstract_score.sh`` an overview, ``results/<patient>/abstract_figure.png``
and ``.pdf``, and every panel on its own in ``results/<patient>/abstract_figures/``: the
line plots (DVHs, apertures) as vector PDF and SVG, the slices as PDF (CT and dose wash
embedded as images, isodose lines vector) and 300 dpi PNG. The plans are the MC DAO's
seed 1 and the beamlet DAO, each at 0 T and 1.5 T, every plan at D95 = the prescription
on its own dose; the stored matRad class solutions are no plan reference and are left
out. One DVH per field holds the target and the organs, the structures by colour and the
methods by line style, with the limits of ``patient_report.py`` marked (the lungs' on
lungs minus PTV). The apertures, per gantry angle on a polar axis: the open area at the
isocentre, and the opening of the row through the isocentre, both from each row's opening
through every layer (``Machine.row_openings``; the plan's own machine). ``key=plan``
replaces a default plan name::

    TG119_OBJECTIVES=1THA210 python abstract_figures.py mc0=arc_dly0_s1 b0=arc_bly0_beamlet_dlg
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from case import (
    HEADS,
    LEAF_WIDTH,
    LIMITS_MINUS_TARGET,
    MACHINES,
    OBJECTIVES,
    OPEN_GAP,
    RESULTS,
    TO_MID,
    load_case,
)
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from patient_figure import map_panel, on_plane, scaled
from patient_limits_figure import limits_on
from patient_report import LIMITS, TARGET_HOT, saved_dose
from report import INK, MUTED, dvh

# key prefix, label, line style: the method; the structures carry the colours
METHODS = (("mc", "MC DAO", "-"), ("b", "beamlet DAO", "--"))
FIELDS = (("0", "0 T", "0T"), ("15", "1.5 T", "1.5T"))  # key suffix, label, file name part
LABELS = {m + field: f"{label}, {name}" for field, name, _ in FIELDS
          for m, label, _ in METHODS}  # fmt: skip
# the plan sets: option A (machine y at both fields) and C (the stacked MLC at 0 T, the
# turned head at 1.5 T), each with its overview's name; its panels go to the "figures" folder
SETS = {
    "a": ("abstract_figure", {"mc0": "arc_m0_s1", "b0": "arc_b0_beamlet_dlg",
                              "mc15": "arc_m15_s1", "b15": "arc_b15_beamlet_dlg"}),
    "c": ("abstract_figure_c", {"mc0": "arc_c0_s1", "b0": "arc_cb0_beamlet_dlg",
                                "mc15": "arc_c15_s1", "b15": "arc_cb15_beamlet_dlg"}),
}  # fmt: skip
MACHINE_LABELS = {("standard", "mlc"): "x MLC", ("standard", "y"): "x MLC, tracking y jaws",
                  ("standard", "dual"): "stacked MLC", ("unity", "y"): "turned MLC, x diaphragms",
                  ("unity", "mlc"): "turned MLC"}  # fmt: skip
# the reference palette's red, blue, yellow and aqua and ink; deutan red/aqua is 6.9, below
# the 8 target, so the legend names every structure (and the target's curve is its own shape)
ORGANS = (("Target", "PTV", "#e34948"), ("Lungs", "lungs", "#2a78d6"),
          ("Heart", "heart", "#eda100"), ("Esophagus", "oesophagus", "#1baf7a"),
          ("SpinalCord", "spinal cord", INK))  # fmt: skip
PANELS = "abstract_figures"  # the folder of the single panels, next to the overview
VECTOR, IMAGE = ("pdf", "svg"), ("pdf", "png")  # line plots; slices (an image under vectors)
TOP = 1.25  # of the prescription: the top of the DVHs' dose axis (the oesophagus' 73.5 Gy)
HALF_VIEW = 13.0  # cm either side of the isocentre in the slices: both lungs, cord and heart
# the dose maps (the person directing's convention): continuous jet, one window for every
# plan with the prescription at 90 % of it so hot spots read alike, no wash below 10 % of
# the prescription, isodose lines at 50, 80 and 100 % and the target's goals beyond those
CUTOFF = 0.10
PRESCRIPTION_AT = 0.9
ISODOSES = (50.0, 80.0, 100.0)


def isodose_levels(rx: float) -> list[float]:
    """Return the isodose lines in percent of ``rx``: ``ISODOSES`` and the target's hot limit."""
    return sorted({*ISODOSES, round(100.0 * TARGET_HOT[0] / rx, 1)})


def colour_window(rx: float) -> tuple[float, float]:
    """Return the dose maps' ``(vmin, vmax)``: ``rx`` at ``PRESCRIPTION_AT`` of the scale."""
    return 0.0, rx / PRESCRIPTION_AT


def wash(dose: np.ndarray, rx: float, patient: np.ndarray) -> np.ndarray:
    """Return ``dose`` where it is washed: in the patient and from ``CUTOFF`` of ``rx``."""
    return np.where(patient & (dose >= CUTOFF * rx), dose, np.nan)


def open_area(openings: np.ndarray, width: float = LEAF_WIDTH) -> np.ndarray:
    """Return each segment's open area (cm^2) from its rows' ``openings`` (isocentre cm).

    ``width`` is a row's at the isocentre (the plan's head's). A row narrower than
    ``OPEN_GAP`` is shut, as the tracking jaws read it; every open row lies inside the
    jaws, which clear the opening's bounding box.
    """
    gap = openings[..., 1] - openings[..., 0]
    return np.where(gap > OPEN_GAP / TO_MID, gap, 0.0).sum(axis=-1) * width


def _organs(case) -> list[tuple[str, str, str, np.ndarray]]:
    """Return ``(organ, label, colour, mask)`` of the structures the patient has."""
    found = []
    for organ, label, colour in ORGANS:
        own = organ == case.target
        mask = case.structures[case.target] if own else (case.whole or {}).get(organ)
        if mask is not None and mask.any():
            label += " minus PTV" if organ in LIMITS_MINUS_TARGET else ""
            found.append((organ, label, colour, mask))
    return found


def _methods(field: str, present) -> list[tuple[str, str, str]]:
    """Return ``(key, label, style)`` of the methods of one field that are in ``present``."""
    return [(m + field, label, style) for m, label, style in METHODS if m + field in present]


def slice_panel(ax, case, dose: np.ndarray, title: str):
    """Draw an axial dose wash with its isodose lines; return the wash's image."""
    rx = case.prescription
    patient = np.any(list(case.structures.values()), axis=0)  # air's dose is noise (1/density)
    vmin, vmax = colour_window(rx)
    im = map_panel(ax, case, wash(dose, rx, patient), title, cmap="jet", vmin=vmin, vmax=vmax)
    cut, _, xc, yc = on_plane(case, dose, "axial")
    inside = on_plane(case, patient, "axial")[0]
    lines = ax.contour(xc, yc, np.where(inside, cut, 0.0) * 100.0 / rx,
                       levels=isodose_levels(rx), colors=INK, linewidths=0.7)  # fmt: skip
    ax.clabel(lines, fmt="%g%%", fontsize=6, inline_spacing=2)
    ax.set_xlim(max(case.iso[0] - HALF_VIEW, 0.0), min(case.iso[0] + HALF_VIEW, xc[-1] + xc[0]))
    return im


def colour_bar(fig, im, rx: float, **where) -> None:
    """Add the dose scale with the prescription marked, at ``PRESCRIPTION_AT`` of it."""
    bar = fig.colorbar(im, label="dose (Gy)", **where)
    bar.ax.axhline(rx, color=INK, lw=1.2)


def dvh_panel(ax, case, plans: list[tuple[np.ndarray, str, str]], title: str) -> None:
    """Draw every structure's DVH for ``plans`` (dose, label, style) with the limits."""
    rx = case.prescription
    levels = np.linspace(0.0, TOP * rx, 400)
    for organ, _, colour, mask in _organs(case):
        for dose, _, style in plans:
            ax.plot(levels, dvh(dose, mask, levels), color=colour, ls=style, lw=1.5)
        for gy, percent, marker in limits_on(organ, case):
            ax.plot(gy, percent, marker, color=colour, ms=7, mec=INK, mew=0.7, zorder=5)
        for name, metric, gy in LIMITS:
            if name == organ and metric[0] == "D":
                ax.axvline(gy, color=colour, lw=0.9, ls=":")
    ax.set_xlim(0.0, TOP * rx), ax.set_ylim(0.0, 102.0)
    ax.set_xlabel("dose (Gy)"), ax.set_ylabel("volume (%)")
    ax.set_title(title, fontsize=10, color=INK, loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.25, lw=0.5)
    handles = [Line2D([], [], color=colour, lw=2.0, label=label)
               for _, label, colour, _ in _organs(case)]  # fmt: skip
    handles += [Line2D([], [], color=INK, ls=style, lw=1.5, label=label)
                for _, label, style in plans]  # fmt: skip
    handles += [Line2D([], [], color=INK, marker="v", ls="none", label="volume limit"),
                Line2D([], [], color=INK, ls=":", lw=0.9, label="D0.03 cc limit")]  # fmt: skip
    # between the organs' shoulders and the target's falloff, which crosses the upper right
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.47, 1.0), fontsize=7,
              frameon=False)  # fmt: skip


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


def area_panel(ax, apertures: list[tuple], title: str) -> None:
    """Draw each plan's open area (cm^2) per gantry angle.

    ``apertures`` holds ``(angles, openings, row width, label, style)``.
    """
    for angles, openings, width, label, style in apertures:
        area = open_area(openings, width)
        ax.plot(*_around(angles, area), color=INK, ls=style, lw=1.4,
                label=f"{label}, mean {area.mean():.0f} cm²")  # fmt: skip
    ax.set_ylim(0.0, None)
    ax.yaxis.set_major_locator(plt.MaxNLocator(3))
    ax.set_rlabel_position(202.5)  # the lower left, where the labels cross the fewest curves
    _gantry(ax, title)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.06), fontsize=7, frameon=False)


def leaf_panel(ax, apertures: list[tuple], title: str) -> None:
    """Draw the opening of the row through the isocentre around a ring at the axis.

    The ring, 1 cm beyond the widest edge, is the central axis; inward is the negative
    edge, outward the positive, in cm at the isocentre. The opening is shaded, darker
    where the plans agree.
    """
    rows = [openings[:, openings.shape[1] // 2] for _, openings, *_ in apertures]
    ring = np.ceil(max(np.abs(row).max() for row in rows)) + 1.0
    for row, (angles, _, _, label, style) in zip(rows, apertures, strict=True):
        theta, lo = _around(angles, ring + row[:, 0])
        hi = _around(angles, ring + row[:, 1])[1]
        ax.fill_between(theta, lo, hi, color=INK, alpha=0.15, lw=0)
        ax.plot(theta, lo, color=INK, ls=style, lw=1.2, label=label)
        ax.plot(theta, hi, color=INK, ls=style, lw=1.2)
    ax.plot(np.linspace(0.0, 2.0 * np.pi, 361), np.full(361, ring), color=MUTED, lw=0.7, ls=":")
    ticks = np.array([1.0 - ring, 0.0, ring - 1.0])
    ax.set_yticks(ring + ticks, [f"{t:+g} cm" if t else "axis" for t in ticks])
    ax.set_ylim(0.0, 2.0 * ring)
    ax.set_rlabel_position(202.5)
    _gantry(ax, title)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.06), fontsize=7, frameon=False)


def draw(case, doses: dict[str, np.ndarray], apertures: dict[str, tuple[np.ndarray, np.ndarray]],
         title: str, out: Path) -> list[Path]:  # fmt: skip
    """Draw the overview ``out`` (and its PDF) and every panel alone; return the files.

    ``doses`` and ``apertures`` (``(angles, row openings, row width)``, isocentre cm) are
    keyed ``mc0``, ``b0``, ``mc15``, ``b15``; a missing key leaves its panels out. The
    panels go to the folder named for ``out`` (``abstract_figure_c``: ``abstract_figures_c``).
    """
    rx = case.prescription
    folder = Path(out).parent / Path(out).stem.replace("abstract_figure", PANELS)
    folder.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    def save(fig, stem: str, forms) -> None:
        for form in forms:  # not with_suffix: "1.5T" would lose its ".5T"
            fig.savefig(folder / f"{stem}.{form}", dpi=300, bbox_inches="tight")
            written.append(folder / f"{stem}.{form}")
        plt.close(fig)

    def panels(field: str, name: str):
        plans = _methods(field, doses)
        shapes = [(*apertures[key], lab, style) for key, lab, style in _methods(field, apertures)]
        return ([(doses[key], lab, style) for key, lab, style in plans], shapes,
                (f"DVH, {name}", f"open area at the isocentre (cm²), {name}",
                 f"row through the isocentre, {name}"))  # fmt: skip

    with plt.rc_context({"pdf.fonttype": 42, "svg.fonttype": "none"}):  # editable text
        for key, dose in doses.items():
            fig, ax = plt.subplots(figsize=(4.8, 4.4))
            colour_bar(fig, slice_panel(ax, case, dose, LABELS[key]), rx, ax=ax, shrink=0.85)
            save(fig, f"slice_{key}", IMAGE)
        for field, name, part in FIELDS:
            plans, shapes, titles = panels(field, name)
            if plans:
                fig, ax = plt.subplots(figsize=(6.0, 4.4))
                dvh_panel(ax, case, plans, titles[0])
                save(fig, f"dvh_{part}", VECTOR)
            for kind, draw_panel, heading in (("area", area_panel, titles[1]),
                                              ("leaf", leaf_panel, titles[2])):  # fmt: skip
                if shapes:
                    fig = plt.figure(figsize=(4.6, 5.0))
                    draw_panel(fig.add_subplot(projection="polar"), shapes, heading)
                    save(fig, f"{kind}_{part}", VECTOR)

        # the overview: 0 T in the left half, 1.5 T in the right, the same panels per row
        fig = plt.figure(figsize=(18.0, 14.0))
        grid = GridSpec(3, 5, figure=fig, width_ratios=[1.0] * 4 + [0.04],
                        height_ratios=[0.8, 0.9, 1.0], left=0.04, right=0.96, top=0.93,
                        bottom=0.05, hspace=0.3, wspace=0.28)  # fmt: skip
        fig.suptitle(title, color=INK, x=0.04, ha="left", fontsize=13)
        im = None
        for column, key in enumerate(LABELS):
            if key in doses:
                ax = fig.add_subplot(grid[0, column])
                im = slice_panel(ax, case, doses[key], LABELS[key])
        if im is not None:
            ax.apply_aspect()  # the bar as tall as the slices, not as their grid cell
            cax = fig.add_subplot(grid[0, 4])
            box, own = ax.get_position(), cax.get_position()
            cax.set_position((own.x0, box.y0, own.width, box.height))
            colour_bar(fig, im, rx, cax=cax)
        for half, (field, name, _) in enumerate(FIELDS):
            plans, shapes, titles = panels(field, name)
            if plans:
                dvh_panel(fig.add_subplot(grid[1, 2 * half : 2 * half + 2]), case, plans, titles[0])
            for offset, draw_panel in enumerate((area_panel, leaf_panel) if shapes else ()):
                ax = fig.add_subplot(grid[2, 2 * half + offset], projection="polar")
                draw_panel(ax, shapes, titles[1 + offset])
        out = Path(out)
        for form in ("png", "pdf"):
            fig.savefig(out.with_suffix(f".{form}"), dpi=150 if form == "png" else 300)
            written.append(out.with_suffix(f".{form}"))
        plt.close(fig)
    return written


def main() -> None:
    """Draw the patient's plans of a set that exist, ``key=plan`` overriding a default."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--set", choices=tuple(SETS), default="a", help="the plan set")
    parser.add_argument("plans", nargs="*", help="key=plan replacing a default plan name")
    args = parser.parse_args()
    stem, names = SETS[args.set][0], dict(SETS[args.set][1])
    for arg in args.plans:
        key, _, name = arg.partition("=")
        if key not in names:
            raise SystemExit(f"unknown plan {key!r}: one of {', '.join(names)}")
        names[key] = name
    case = load_case()
    doses, apertures, machines = {}, {}, {}
    for key, name in names.items():
        if not (RESULTS / f"{name}.npz").exists():
            print(f"no {name}: {key} left out")
            continue
        doses[key] = scaled(case, saved_dose(name, case))
        with open(RESULTS / f"{name}.json") as f:
            info = json.load(f)
        head, machine = info.get("head", "standard"), MACHINES[info.get("machine", "mlc")]
        machines[key] = MACHINE_LABELS.get((head, machine.name), f"{machine.name} ({head})")
        with np.load(RESULTS / f"{name}.npz") as saved:
            angles, tips = saved["angles"], saved["final_tips"]
        apertures[key] = (angles, machine.row_openings(tips), HEADS[head][1])
    cc = case.structures[case.target].sum() * np.prod(case.grid.spacing)
    title = f"{OBJECTIVES}: target {cc:.0f} cc, plans at D95 = {case.prescription:.0f} Gy"
    for field, name, _ in FIELDS:
        label = machines.get("mc" + field, machines.get("b" + field))
        title += f"; {name}: {label}" if label else ""
    out = RESULTS / f"{stem}.png"
    files = draw(case, doses, apertures, title, out)
    print(f"wrote {out} (and .pdf), {len(files) - 2} panel files in {files[0].parent}")


if __name__ == "__main__":
    main()
