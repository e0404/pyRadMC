"""ESTRO 2027 abstract, Figure 1: one 400 x 800 px portrait image (scratch, not shared code).

Run from studies/tg119 with the venv; reads the scored production plans (32M dose).
"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ["TG119_PTV_OVERRIDE_HU"] = "0"
DVH_PATIENT = sys.argv[1] if len(sys.argv) > 1 else "2THA072"
os.environ["TG119_OBJECTIVES"] = DVH_PATIENT
sys.path.insert(0, os.getcwd())

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from abstract_figures import _organs  # noqa: E402
from case import load_case  # noqa: E402
from patient_report import normalized, saved_dose  # noqa: E402
from report import dvh  # noqa: E402

OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("estro_figure1.png")
RESULTS = Path("results")
PATIENTS = ("1THA210", "2THA072")
INK = "#222222"
MC, BL = "#c0392b", "#2c3e50"  # runtime bars
FS = 7
plt.rcParams.update({"font.size": FS, "axes.titlesize": FS + 0.5, "axes.labelsize": FS,
                     "xtick.labelsize": FS - 0.5, "ytick.labelsize": FS - 0.5,
                     "legend.fontsize": FS - 0.5, "font.family": "DejaVu Sans"})

case = load_case()
target = case.structures[case.target]
rx = case.prescription
levels = np.linspace(0.0, 1.2 * rx, 300)
organs = _organs(case)
SHORT = {"PTV": "PTV", "lungs minus PTV": "lungs−PTV", "heart": "heart",
         "oesophagus": "oesophagus", "spinal cord": "cord"}


def plan_dose(name):
    d = saved_dose(name, case)
    return normalized(d, d, target, rx)


fig = plt.figure(figsize=(4.0, 8.0), dpi=100)
gs = fig.add_gridspec(3, 1, height_ratios=[1.0, 1.0, 0.78], left=0.2, right=0.97,
                      top=0.965, bottom=0.06, hspace=0.36)

for row, (field, label) in enumerate((("0", "0 T"), ("15", "1.5 T"))):
    ax = fig.add_subplot(gs[row])
    for key, style in ((f"arc_m{field}_s1", "-"), (f"arc_b{field}_beamlet_dlg", "--")):
        dose = plan_dose(key)
        for _, name, colour, mask in organs:
            ax.plot(levels, dvh(dose, mask, levels), color=colour, ls=style, lw=1.1)
    ax.set_xlim(0, 1.2 * rx), ax.set_ylim(0, 102)
    ax.set_ylabel("volume (%)")
    ax.set_xlabel("dose (Gy)", labelpad=1)
    ax.set_title(f"({'ab'[row]}) DVH, lung case, {label}", loc="left", color=INK)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.25, lw=0.4)
    if row == 0:
        from matplotlib.lines import Line2D
        h = [Line2D([], [], color=c, lw=1.6, label=SHORT.get(n, n)) for _, n, c, _ in organs]
        h += [Line2D([], [], color=INK, lw=1.1, ls="-", label="MC DAO"),
              Line2D([], [], color=INK, lw=1.1, ls="--", label="beamlet DAO")]
        ax.legend(handles=h, loc="upper left", bbox_to_anchor=(0.4, 1.0), frameon=False, ncol=1, handlelength=1.8,
                  borderaxespad=0.1, labelspacing=0.25)

# (c) optimization time per patient and field
rows = []
for p in PATIENTS:
    log = (RESULTS / p / "abstract_plans.log").read_text().splitlines()
    for field, label in (("0", "0 T"), ("15", "1.5 T")):
        mc = [int(l.split()[-2]) for l in log
              if l.startswith(f"m{field}_s") and " elapsed " in l]
        j = json.load(open(RESULTS / p / f"arc_b{field}_beamlet_dlg.json"))
        bl = sum(j[k] for k in ("beamlet_build", "dij", "field_columns", "dao_wall"))
        rows.append((f"case {PATIENTS.index(p) + 1}, {label}", float(np.median(mc)), bl))
ax = fig.add_subplot(gs[2])
y = np.arange(len(rows))[::-1]
ax.barh(y + 0.19, [r[2] / 60 for r in rows], 0.36, color=BL, label="beamlet DAO (incl. Dij)")
ax.barh(y - 0.19, [r[1] / 60 for r in rows], 0.36, color=MC, label="MC DAO (median, 3 seeds)")
for yy, r in zip(y, rows):
    ax.text(r[2] / 60 + 0.4, yy + 0.19, f"{r[2] / 60:.0f}", va="center", fontsize=FS - 1)
    ax.text(r[1] / 60 + 0.4, yy - 0.19, f"{r[1] / 60:.1f}", va="center", fontsize=FS - 1)
ax.set_yticks(y, [r[0] for r in rows])
ax.set_xlabel("optimization time (min), one GPU", labelpad=1)
ax.set_xlim(0, max(r[2] for r in rows) / 60 * 1.12)
ax.set_title("(c) optimization time", loc="left", color=INK)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(loc="upper right", frameon=False, borderaxespad=0.1)
fig.savefig(OUT, dpi=100)
print("wrote", OUT, [(r[0], round(r[1]), round(r[2])) for r in rows])
