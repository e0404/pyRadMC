"""ESTRO 2027 abstract, Figure 1: one 400 x 800 px portrait image (study output, not shared code).

    cd studies/tg119; python results/estro2027/estro_figure.py <case> [out.png]

(a) DVH of the example case, all four scenarios, with the dataset's limits; (b, c) axial
isocentre dose of dMC-DAO at 0 T and 1.5 T on a lung-window CT; (d, e) per gantry angle at
0 T and 1.5 T, dMC-DAO against MC-beamlet DAO (Dij): the leaf pair through the isocentre
(inner ring), the MU per degree (middle ring) and the gantry speed of the delivery estimate
(outer ring); (f-h) leaf travel, arc roughness and estimated delivery time of every scored
case. Reads the scored option A production plans (32M dose), each at D95 = 60 Gy on its
own dose, and results/abstract_cohort.csv.
"""
import csv
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ["TG119_PTV_OVERRIDE_HU"] = "0"
CASE = sys.argv[1] if len(sys.argv) > 1 else "1THA232"
os.environ["TG119_OBJECTIVES"] = CASE
sys.path.insert(0, os.getcwd())

import case as case_module  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from abstract_figures import (CMAP, CUTOFF, _organs, colour_window,  # noqa: E402
                              isodose_colours, isodose_levels)
from apertures import aperture  # noqa: E402
from case import HEADS, MACHINES, load_case  # noqa: E402
from delivery import delivery_of, schedule, segment_mu  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from patient_figure import on_plane  # noqa: E402
from patient_limits_figure import limits_on  # noqa: E402
from patient_report import LIMITS, near_max, saved_dose  # noqa: E402
from report import dvh  # noqa: E402

# ESTRO_SET=c: option C heads, the Ethos-like stacked MLC at 0 T and the Unity-like turned
# head at 1.5 T; (f-h) then read results/abstract_cohort_c.csv (cohort_c.py)
SET = os.environ.get("ESTRO_SET", "a")
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(
    "results/estro2027/estro_figure1" + ("_c" if SET == "c" else "") + ".png")
RESULTS = Path("results")
INK, GREY = "#222222", "#8a8a8a"
MC, DIJ = "#c0392b", "#2c3e50"  # dMC-DAO, MC-beamlet DAO (Dij)
MU_BAND, MU_INK = "#e1ecf7", "#1f5f99"  # polar MU-per-degree band
SP_BAND, SP_INK = "#e4f2e1", "#2e7d32"  # polar gantry-speed band
FS = 8.0
plt.rcParams.update({"font.size": FS, "axes.titlesize": FS + 0.5, "axes.labelsize": FS,
                     "xtick.labelsize": FS - 0.5, "ytick.labelsize": FS - 0.5,
                     "legend.fontsize": FS - 0.5, "font.family": "DejaVu Sans",
                     "axes.titlepad": 2.5})
# scenario key, plan tag, label, DVH line style
SCEN = (("mc0", "arc_m0_s1", "dMC-DAO 0 T", "-"),
        ("mc15", "arc_m15_s1", "dMC-DAO 1.5 T", ":"),
        ("b0", "arc_b0_beamlet_dlg", "Dij 0 T", "--"),
        ("b15", "arc_b15_beamlet_dlg", "Dij 1.5 T", "-."))
if SET == "c":
    SCEN = (("mc0", "arc_c0_s1", "dMC-DAO 0 T", "-"),
            ("mc15", "arc_c15_s1", "dMC-DAO 1.5 T", ":"),
            ("b0", "arc_cb0_beamlet_dlg", "Dij 0 T", "--"),
            ("b15", "arc_cb15_beamlet_dlg", "Dij 1.5 T", "-."))
HEAD_NAME = ({"0": "Ethos-like", "15": "Unity-like"} if SET == "c"
             else {"0": "C-arm", "15": "C-arm"})
# limits left out of the DVH per case: (structure, dose Gy); 1THA232 cannot meet lung V5
HIDDEN = {"1THA232": {("lungs minus PTV", 5.0)}}
SHORT = {"PTV": "PTV", "lungs minus PTV": "lungs−PTV", "heart": "heart",
         "oesophagus": "oesophagus", "spinal cord": "cord"}
LUNG_WINDOW = (-1000.0, 300.0)  # HU: W 1300 / L -350, lung tissue and the soft-tissue tumour
WASH_ALPHA = 0.42  # lighter than the patient figures' 0.6, still above a clinical wash
HALF_X, HALF_Y = 12.0, 7.75  # cm around the isocentre shown in the slices
LEG_GY, LEG_TOP = 67.0, 0.80  # right edge (Gy) and top (axes) of the DVH's legend

case = load_case()
target = case.structures[case.target]
rx = case.prescription
cc = target.sum() * np.prod(case.grid.spacing)
case_module.SYNTHRAD_OVERRIDE_HU = None  # the true CT under the wash (plans saw HU 0 in the PTV)
ct = load_case().hu
doses, apertures, plans = {}, {}, {}
for key, tag, *_ in SCEN:
    raw = saved_dose(tag, case)
    norm = rx / np.percentile(raw[target], 5)
    doses[key] = raw * norm
    info = json.load(open(RESULTS / CASE / f"{tag}.json"))
    head, machine = info.get("head", "standard"), MACHINES[info.get("machine", "mlc")]
    with np.load(RESULTS / CASE / f"{tag}.npz") as saved:
        angles, tips, weights = saved["angles"], saved["final_tips"], saved["final_weights"]
    collimator, width = HEADS[head]
    apertures[key] = aperture(machine, angles, tips, width, collimator)
    limits = delivery_of(head, machine.name)
    plans[key] = (schedule(apertures[key], segment_mu(weights, norm, info.get("beam", "6x")),
                           limits), limits)

fig = plt.figure(figsize=(4.0, 8.0), dpi=100)


def letter(ax, text):
    ax.set_title(text, loc="left", color=INK, fontsize=FS + 0.5)


# (a) DVH with the limits
ax = fig.add_axes((0.115, 0.79, 0.87, 0.162))
organs = _organs(case)
names = {o for o, *_ in organs}
# the dose axis reaches every shown organ's D0.03 cc limit
XMAX = max([1.13 * rx] + [gy + 1.5 for n, m, gy in LIMITS if n in names and m[0] == "D"])
levels = np.linspace(0.0, XMAX, 400)
for key, _, _, style in SCEN:
    for _, name, colour, mask in organs:
        ax.plot(levels, dvh(doses[key], mask, levels), color=colour, ls=style, lw=0.9)
mask_of = {o: m for o, _, _, m in organs}
voxel_cc = float(np.prod(case.grid.spacing))
for organ, name, colour, _ in organs:
    for gy, percent, marker in limits_on(organ, case):
        if (name, float(gy)) in HIDDEN.get(CASE, ()):
            continue
        ax.plot(gy, percent, marker, color=colour, ms=4.5, mec=INK, mew=0.5, zorder=5,
                clip_on=False)
    for name, metric, gy in LIMITS:
        if name == organ and metric[0] == "D":
            ax.axvline(gy, color=colour, lw=0.8, ls=(0, (1, 1.5)))
            # each plan's D0.03 cc on the zero line: left of its limit line passes
            for key, *_ in SCEN:
                near = near_max(doses[key][mask_of[organ]], voxel_cc)
                ax.plot(near, 0.0, "D", color=colour, ms=3.6, mec="white", mew=0.5,
                        zorder=6, clip_on=False)
ax.set_xlim(0, XMAX), ax.set_ylim(0, 102)
ax.set_xlabel("dose (Gy)", labelpad=1), ax.set_ylabel("volume (%)", labelpad=1)
ax.set_title(f"(a) DVH, example case ({cc:.0f} cc PTV), at D95 = 60 Gy", loc="left", color=INK,
             fontsize=FS + 0.5, pad=13)
ax.spines[["top", "right"]].set_visible(False)
ax.grid(alpha=0.25, lw=0.4)
h1 = [Line2D([], [], color=c, lw=1.4, label=SHORT.get(n, n)) for _, n, c, _ in organs]
vol = Line2D([], [], color=INK, marker="v", ls="none", ms=4, mew=0.5, mfc="white",
             label="volume limit")
d003 = Line2D([], [], color=INK, ls=(0, (1, 1.5)), lw=0.8, marker="D", ms=3.2, mfc=INK,
              mec="white", mew=0.5, markevery=[0], label="D0.03 cc: limit, plan")
scen = [Line2D([], [], color=INK, lw=0.9, ls=s, label=lab) for _, _, lab, s in SCEN]
h2 = [scen[0], scen[1], vol, scen[2], scen[3], d003]  # 2 columns of 3, filled down
leg = ax.legend(handles=h1, loc="lower left", bbox_to_anchor=(-0.02, 0.99), frameon=False,
                handlelength=1.2, borderaxespad=0.0, ncol=5, columnspacing=0.8,
                handletextpad=0.35, fontsize=FS - 1)
ax.add_artist(leg)
# the scenarios and limit symbols between the oesophagus and the PTV curves
ax.legend(handles=h2, loc="upper right", bbox_to_anchor=(LEG_GY / XMAX, LEG_TOP),
          ncol=2, frameon=True, framealpha=0.85, edgecolor="none", handlelength=1.8,
          labelspacing=0.15, columnspacing=0.8, borderaxespad=0.0, borderpad=0.25,
          handletextpad=0.4, fontsize=FS - 1)

# (b, c) dMC-DAO slices on a lung window
patient = np.any(list(case.structures.values()), axis=0)
vmin, vmax = colour_window(rx)
im = None
for col, (field, name, lab) in enumerate((("0", "0 T", "b"), ("15", "1.5 T", "c"))):
    ax = fig.add_axes((0.01 + 0.5 * col, 0.565, 0.48, 0.155))
    hu, extent, xc, yc = on_plane(case, ct, "axial")
    ax.imshow(hu, cmap="gray", vmin=LUNG_WINDOW[0], vmax=LUNG_WINDOW[1], extent=extent)
    dose = doses["mc" + field]
    shown = np.where(patient & (dose >= CUTOFF * rx), dose, np.nan)
    im = ax.imshow(on_plane(case, shown, "axial")[0], cmap=CMAP, vmin=vmin, vmax=vmax,
                   extent=extent, alpha=WASH_ALPHA)
    cut = on_plane(case, dose, "axial")[0]
    inside = on_plane(case, patient, "axial")[0]
    ax.contour(xc, yc, np.where(inside, cut, 0.0) * 100.0 / rx, levels=isodose_levels(rx),
               colors=isodose_colours(rx), linewidths=0.8)
    for organ, _, colour, mask in organs:
        own = organ == case.target
        m = on_plane(case, mask, "axial")[0]
        if m.any():
            ax.contour(xc, yc, m.astype(float), levels=[0.5], colors="white" if own else colour,
                       linewidths=0.9 if own else 0.6)
    ax.set_xlim(case.iso[0] - HALF_X, case.iso[0] + HALF_X)
    y_lo = max(case.iso[1] - HALF_Y, extent[3] if extent[3] < extent[2] else extent[2])
    y_hi = min(case.iso[1] + HALF_Y, max(extent[2], extent[3]))
    ax.set_ylim(y_hi, y_lo)
    ax.set_xticks([]), ax.set_yticks([])
    letter(ax, f"({lab}) dMC-DAO, {name}" + (f", {HEAD_NAME[field]}" if SET == "c" else ""))
cax = fig.add_axes((0.1, 0.551, 0.8, 0.007))
bar = fig.colorbar(im, cax=cax, orientation="horizontal")
bar.solids.set_alpha(1.0)
bar.ax.tick_params(labelsize=FS - 1, pad=1, length=2)
bar.ax.axvline(rx, color=INK, lw=1.0)
bar.ax.text(1.01, 0.5, "Gy", transform=bar.ax.transAxes, va="center", fontsize=FS - 1)
bar.ax.text(-0.01, 0.5, "dose", transform=bar.ax.transAxes, va="center", ha="right",
            fontsize=FS - 1)


# (d, e) per gantry angle: leaves through the isocentre, MU per degree, gantry speed
def closed(angles, values):
    return (np.radians(np.append(angles, angles[0] + 360.0)), np.append(values, values[0]))


def polar(ax, field, title):
    ax.set_theta_zero_location("N"), ax.set_theta_direction(-1)
    pair = [("mc" + field, MC, "-", "dMC-DAO"), ("b" + field, DIJ, "--", "Dij")]
    rows = {}
    for key, *_ in pair:
        ap = apertures[key]
        rows[key] = ap.rows[:, np.argmin(np.abs(ap.row_centres))]
    reach = np.ceil(max(np.abs(r).max() for r in rows.values()))
    ring = reach + 0.6  # the central axis: leaves inward (negative) and outward (positive)
    mu_lo = 2.0 * ring + 0.5
    mu_hi = mu_lo + 1.3 * reach
    sp_lo = mu_hi + 0.4
    sp_hi = sp_lo + 0.9 * reach
    mu_max = max((plans[k][0]["mu"] / plans[k][0]["spacing"]).max() for k, *_ in pair)
    g_max = plans[pair[0][0]][1].gantry_speed
    g_min = 0.5 * g_max
    for key, colour, style, _ in pair:
        ap, (sc, _) = apertures[key], plans[key]
        theta, lo = closed(ap.angles, ring + rows[key][:, 0])
        hi = closed(ap.angles, ring + rows[key][:, 1])[1]
        if key.startswith("mc"):
            ax.fill_between(theta, lo, hi, color=colour, alpha=0.18, lw=0)
        ax.plot(theta, lo, color=colour, ls=style, lw=0.8)
        ax.plot(theta, hi, color=colour, ls=style, lw=0.8)
        mu = sc["mu"] / sc["spacing"]
        t, r = closed(ap.angles, mu_lo + (mu_hi - mu_lo) * mu / mu_max)
        if key.startswith("mc"):
            ax.fill_between(t, mu_lo, r, step="mid", color=colour, alpha=0.35, lw=0)
        ax.step(t, r, where="mid", color=colour, ls=style, lw=0.7)
        g = np.clip(sc["gantry"], g_min, g_max)
        t, r = closed(ap.angles, sp_lo + (sp_hi - sp_lo) * (g - g_min) / (g_max - g_min))
        ax.step(t, r, where="mid", color=colour, ls=style, lw=0.7)
    full = np.linspace(0, 2 * np.pi, 361)
    ax.fill_between(full, mu_lo, mu_hi, color=MU_BAND, lw=0, zorder=0)
    ax.fill_between(full, sp_lo, sp_hi, color=SP_BAND, lw=0, zorder=0)
    ax.plot(full, np.full(361, ring), color=GREY, lw=0.6, ls=":")
    ax.set_ylim(0, sp_hi + 0.1)
    ax.set_yticks([]), ax.grid(False)
    ax.set_xticks(np.radians([0, 270]), ["0°", "270°"])
    ax.tick_params(axis="x", pad=-1, labelsize=FS - 1)
    ax.spines["polar"].set_visible(False)
    # band labels along the ring at 90 deg, in the band's colour
    for r, text, colour, back in ((ring + 0.55 * reach, "leaves", INK, "white"),
                                  (0.5 * (mu_lo + mu_hi), f"MU/° 0–{mu_max:.1f}", MU_INK, MU_BAND),
                                  (0.5 * (sp_lo + sp_hi), f"{g_min:g}–{g_max:g} °/s", SP_INK,
                                   SP_BAND)):
        ax.text(np.radians(90), r, text, fontsize=FS - 1.5, color=colour, ha="center",
                va="center", rotation=-90, fontweight="bold", zorder=6,
                bbox=dict(fc=back, ec="none", pad=0.5, alpha=0.9))
    ax.set_title(title, loc="left", color=INK, fontsize=FS + 0.5, pad=7)
    times = " vs ".join(f"{plans[k][0]['total'] / 60:.2f}" for k, *_ in pair)
    ax.text(0.5, -0.02, f"delivery {times} min", transform=ax.transAxes, ha="center",
            va="top", fontsize=FS - 1)
    return mu_max, g_min, g_max


for col, (field, name, lab) in enumerate((("0", "0 T", "d"), ("15", "1.5 T", "e"))):
    ax = fig.add_axes((0.025 + 0.5 * col, 0.287, 0.45, 0.193), projection="polar")
    mu_max, g_min, g_max = polar(ax, field, f"({lab}) per gantry angle, {name}" if SET != "c"
                                 else f"({lab}) {name}, {HEAD_NAME[field]}")
fig.legend(handles=[Line2D([], [], color=MC, ls="-", lw=1.0, label="dMC-DAO"),
                    Line2D([], [], color=DIJ, ls="--", lw=1.0, label="MC-beamlet DAO (Dij)")],
           loc="center", bbox_to_anchor=(0.5, 0.258), ncol=2, frameon=False, fontsize=FS - 1,
           handlelength=2.0, columnspacing=1.2)
fig.text(0.5, 0.246, "rings, inside out: leaf pair at the isocentre (dotted: axis), MU per degree "
         "(blue),\ngantry speed (green; slower where leaves set the pace); delivery dMC-DAO vs Dij",
         ha="center", va="top", fontsize=FS - 1.5, color=INK)

# (f-h) every scored case: Dij against dMC-DAO, joined per case
COHORT = "abstract_cohort_c.csv" if SET == "c" else "abstract_cohort.csv"  # c: cohort_c.py
rows = list(csv.DictReader(open(RESULTS / COHORT, encoding="utf-8")))
pairs = {}
for r in rows:
    pairs.setdefault((r["patient"], r["field"]), {})[r["arm"]] = r
pairs = {k: v for k, v in pairs.items() if len(v) == 2}  # both arms of the field scored
cases = sorted({p for p, _ in pairs})
n_of = {f: sum(1 for _, g in pairs if g == f) for f in ("0 T", "1.5 T")}
metrics = (("leaf travel (cm)", "(f) leaf travel", "cm"),
           ("arc roughness (cm)", "(g) arc roughness", "cm"),
           ("delivery (min)", "(h) delivery", "min"))
for k, (metric, title, unit) in enumerate(metrics):
    ax = fig.add_axes((0.12 + 0.325 * k, 0.045, 0.2, 0.13))
    for field, x0 in (("0 T", 0.0), ("1.5 T", 1.0)):
        have = [p for p in cases if (p, field) in pairs]
        b = np.array([float(pairs[(p, field)]["beamlet DAO"][metric]) for p in have])
        m = np.array([float(pairs[(p, field)]["MC DAO"][metric]) for p in have])
        for bb, mm in zip(b, m):
            ax.plot([x0 - 0.17, x0 + 0.17], [bb, mm], color=GREY, lw=0.5, zorder=1)
        ax.plot(np.full(len(b), x0 - 0.17), b, "o", ms=2.3, color=DIJ, zorder=2)
        ax.plot(np.full(len(m), x0 + 0.17), m, "o", ms=2.3, color=MC, zorder=2)
        for xx, v, c in ((x0 - 0.17, b, DIJ), (x0 + 0.17, m, MC)):
            ax.plot([xx - 0.12, xx + 0.12], [np.median(v)] * 2, color=c, lw=1.6, zorder=3)
    ax.set_xticks([0, 1], ["0 T", "1.5 T"])
    ax.set_xlim(-0.5, 1.5)
    ax.set_ylabel(unit, labelpad=1)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25, lw=0.4)
    ax.set_title(title, loc="left", color=INK, fontsize=FS + 0.5, pad=7)
n_text = (f"{n_of['0 T']} cases" if n_of["0 T"] == n_of["1.5 T"]
          else f"{n_of['0 T']}/{n_of['1.5 T']} cases (0/1.5 T)")
fig.text(0.5, 0.004, n_text + "; per field left Dij, right dMC-DAO; bar: median",
         ha="center", va="bottom", fontsize=FS - 1, color=INK)
fig.savefig(OUT, dpi=100)
print("wrote", OUT, "cases", cases)
