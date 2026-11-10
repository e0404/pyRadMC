"""ESTRO 2027 abstract, Figure 1: one 400 x 800 px portrait image (study output, not shared code).

    cd studies/tg119; python results/estro2027/estro_figure.py <case> [out.png]

Rows: (a) one DVH of the example case, all four scenarios; (b) axial isocentre slices of
dMC-DAO at 0 T and 1.5 T; (c) below each slice, the leaf row through the isocentre per
gantry angle, dMC-DAO against MC-beamlet DAO (Dij) at that field; (d) optimization time of
every case with both arms scored. Reads the scored option A production plans (32M dose),
each at D95 = 60 Gy on its own dose.
"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ["TG119_PTV_OVERRIDE_HU"] = "0"
CASE = sys.argv[1] if len(sys.argv) > 1 else "2THA072"
os.environ["TG119_OBJECTIVES"] = CASE
sys.path.insert(0, os.getcwd())

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from abstract_figures import HALF_VIEW, _organs, colour_window, slice_panel  # noqa: E402
from apertures import aperture, leaf_panel  # noqa: E402
from case import HEADS, MACHINES, load_case  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from patient_report import saved_dose  # noqa: E402
from report import dvh  # noqa: E402

OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("results/estro2027/estro_figure1.png")
RESULTS = Path("results")
INK = "#222222"
FS = 6.5
plt.rcParams.update({"font.size": FS, "axes.titlesize": FS + 0.5, "axes.labelsize": FS,
                     "xtick.labelsize": FS - 0.5, "ytick.labelsize": FS - 0.5,
                     "legend.fontsize": FS - 0.5, "font.family": "DejaVu Sans"})
# scenario key, plan tag, label, DVH line style, runtime colour
SCEN = (("mc0", "arc_m0_s1", "dMC-DAO 0 T", "-", "#c0392b"),
        ("mc15", "arc_m15_s1", "dMC-DAO 1.5 T", ":", "#e67e73"),
        ("b0", "arc_b0_beamlet_dlg", "MC-beamlet DAO (Dij) 0 T", "--", "#2c3e50"),
        ("b15", "arc_b15_beamlet_dlg", "MC-beamlet DAO (Dij) 1.5 T", "-.", "#7f8c9d"))
SHORT = {"PTV": "PTV", "lungs minus PTV": "lungs−PTV", "heart": "heart",
         "oesophagus": "oesophagus", "spinal cord": "cord"}

case = load_case()
target = case.structures[case.target]
rx = case.prescription
doses, apertures = {}, {}
for key, tag, *_ in SCEN:
    d = saved_dose(tag, case)
    doses[key] = d * rx / np.percentile(d[target], 5)
    info = json.load(open(RESULTS / CASE / f"{tag}.json"))
    head, machine = info.get("head", "standard"), MACHINES[info.get("machine", "mlc")]
    with np.load(RESULTS / CASE / f"{tag}.npz") as saved:
        angles, tips = saved["angles"], saved["final_tips"]
    width, collimator = HEADS[head][1], HEADS[head][0]
    apertures[key] = aperture(machine, angles, tips, width, collimator)

fig = plt.figure(figsize=(4.0, 8.0), dpi=100)
gs = fig.add_gridspec(4, 2, height_ratios=[1.0, 0.95, 0.9, 0.7], left=0.13, right=0.9,
                      top=0.975, bottom=0.05, hspace=0.45, wspace=0.25)

# (a) DVH
ax = fig.add_subplot(gs[0, :])
levels = np.linspace(0.0, 1.15 * rx, 300)
organs = _organs(case)
for key, _, _, style, _ in SCEN:
    for _, name, colour, mask in organs:
        ax.plot(levels, dvh(doses[key], mask, levels), color=colour, ls=style, lw=0.9)
ax.set_xlim(0, 1.15 * rx), ax.set_ylim(0, 102)
ax.set_xlabel("dose (Gy)", labelpad=1), ax.set_ylabel("volume (%)", labelpad=1)
ax.set_title("(a) DVH, example case (147 cc PTV)", loc="left", color=INK)
ax.spines[["top", "right"]].set_visible(False)
ax.grid(alpha=0.25, lw=0.4)
h1 = [Line2D([], [], color=c, lw=1.4, label=SHORT.get(n, n)) for _, n, c, _ in organs]
h2 = [Line2D([], [], color=INK, lw=0.9, ls=s, label=lab) for _, _, lab, s, _ in SCEN]
leg = ax.legend(handles=h1, loc="upper left", bbox_to_anchor=(0.28, 1.0), frameon=False,
                handlelength=1.4, labelspacing=0.2, borderaxespad=0.1)
ax.add_artist(leg)
ax.legend(handles=h2, loc="upper left", bbox_to_anchor=(0.47, 1.0), frameon=False,
          handlelength=2.2, labelspacing=0.2, borderaxespad=0.1)

# (b) slices of dMC-DAO; (c) leaf rows below them
for col, (field, name) in enumerate((("0", "0 T"), ("15", "1.5 T"))):
    ax = fig.add_subplot(gs[1, col])
    im = slice_panel(ax, case, doses["mc" + field], f"({'b'}) dMC-DAO, {name}")
    ax.set_title(f"(b) dMC-DAO, {name}", loc="left", color=INK, fontsize=FS + 0.5)
    body = np.argwhere(np.any(list(case.structures.values()), axis=0)[:, :, round(case.iso[2] / case.grid.spacing[2] - 0.5)])
    sx, sy = case.grid.spacing[:2]
    (x0, y0), (x1, y1) = body.min(0) * (sx, sy), (body.max(0) + 1) * (sx, sy)
    ax.set_xlim(max(x0, case.iso[0] - 12.5), min(x1, case.iso[0] + 12.5))
    ax.set_ylim(min(y1, case.iso[1] + 11.0), max(y0, case.iso[1] - 11.0))
    for t in ax.texts:  # isodose labels: too small to read at this size
        t.set_visible(False)
    pax = fig.add_subplot(gs[2, col], projection="polar")
    leaf_panel(pax, [(apertures["mc" + field], "dMC-DAO", "-"),
                     (apertures["b" + field], "MC-beamlet DAO", "--")],
               f"(c) leaves, isocentre row, {name}")
    pax.title.set_fontsize(FS + 0.5)
    pax.title.set_position((0.5, 1.0))
    pax.tick_params(labelsize=FS - 1.5, pad=-2)
    pax.set_xticks(np.radians([0, 90, 180, 270]), ["0°", "90°", "180°", "270°"])
    pax.set_yticklabels([])
    b = pax.get_position()
    pax.set_position((b.x0 + 0.06 * b.width, b.y0 + 0.08 * b.height, 0.88 * b.width, 0.88 * b.height))
    if pax.get_legend():
        pax.get_legend().remove()
cax = fig.add_axes((0.925, 0.535, 0.015, 0.165))
bar = fig.colorbar(im, cax=cax)
bar.solids.set_alpha(1.0)
bar.ax.tick_params(labelsize=FS - 1.5, pad=1)
bar.set_label("Gy", fontsize=FS - 1, labelpad=1)
fig.legend(handles=[Line2D([], [], color=INK, ls="-", lw=1.0, label="dMC-DAO"),
                    Line2D([], [], color=INK, ls="--", lw=1.0, label="MC-beamlet DAO (Dij)")],
           loc="center", bbox_to_anchor=(0.52, 0.247), ncol=2, frameon=False,
           fontsize=FS - 0.5)

# (d) optimization time of every case with all four scenarios
times = {k: [] for k, *_ in SCEN}
cases = []
for folder in sorted(RESULTS.iterdir()):
    log = folder / "abstract_plans.log"
    if not log.exists() or not all((folder / f"{t}.json").exists() for _, t, *_ in SCEN):
        continue
    cases.append(folder.name)
    lines = log.read_text().splitlines()
    for key, tag, *_ in SCEN:
        if key.startswith("mc"):
            f = key[2:]
            el = [int(l.split()[-2]) for l in lines if l.startswith(f"m{f}_s") and " elapsed " in l]
            times[key].append(float(np.median(el)) / 60)
        else:
            j = json.load(open(folder / f"{tag}.json"))
            times[key].append(sum(j[k] for k in ("beamlet_build", "dij", "field_columns",
                                                 "dao_wall")) / 60)
ax = fig.add_subplot(gs[3, :])
box = ax.get_position()
ax.set_position((0.33, box.y0, 0.62, box.height))
order = ("mc0", "b0", "mc15", "b15")
lab = {k: l for k, _, l, *_ in SCEN}
col = {k: c for k, *_, c in SCEN}
y = np.arange(len(order))[::-1]
for yy, key in zip(y, order):
    v = np.array(times[key])
    ax.barh(yy, np.median(v), 0.6, color=col[key], alpha=0.85)
    ax.plot(v, np.full(len(v), yy), "o", ms=2.5, color=INK, mfc="white", mew=0.6, zorder=3)
    ax.text(v.max() * 1.15, yy, f"{np.median(v):.1f}" if np.median(v) < 10 else
            f"{np.median(v):.0f}", va="center", fontsize=FS - 1)
ax.set_xscale("log")
ax.set_yticks(y, [lab[k] for k in order])
ax.set_xlabel("optimization time (min); bar: median, dots: cases", labelpad=1)
ax.set_title(f"(d) optimization time, {len(cases)} cases", loc="left", color=INK)
ax.spines[["top", "right"]].set_visible(False)
ax.set_xlim(0.8, 80)
ax.set_xticks([1, 2, 5, 10, 20, 50], ["1", "2", "5", "10", "20", "50"])
ax.tick_params(axis="y", labelsize=FS - 0.5)
fig.savefig(OUT, dpi=100)
print("wrote", OUT, "cases", cases, {k: [round(t, 1) for t in v] for k, v in times.items()})
