"""Limits met, failures and lung medians per plan over the cohort, from the patient reports.

    python results/estro2027/limits_summary.py a|c
Reads results/<patient>/abstract_report.txt (option A) or abstract_c_report.txt (option C).
"""
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
RESULTS = Path(__file__).resolve().parents[1]
PATIENTS = ("1THA210", "2THA072", "1THA232", "1THA225", "1THA233", "1THA241", "1THB065",
            "1THA245", "1THB116")
SET = sys.argv[1] if len(sys.argv) > 1 else "a"
NAME = "abstract_c_report.txt" if SET == "c" else "abstract_report.txt"
TAGS = ({"c0_s1": "dMC 0 T", "cb0_beamlet_dlg": "Dij 0 T", "c15_s1": "dMC 1.5 T",
         "cb15_beamlet_dlg": "Dij 1.5 T"} if SET == "c" else
        {"m0_s1": "dMC 0 T", "b0_beamlet_dlg": "Dij 0 T", "m15_s1": "dMC 1.5 T",
         "b15_beamlet_dlg": "Dij 1.5 T"})
met, fails, values = Counter(), {k: Counter() for k in TAGS.values()}, {}
for p in PATIENTS:
    lines = (RESULTS / p / NAME).read_text(encoding="utf-8").splitlines()
    header = lines[1].split()
    cols = [h.removeprefix("arc_") for h in header if h.startswith("arc_")]

    ok = {c: True for c in cols}
    for line in lines[2:]:
        label = line[:31].strip()
        rest = line[31:]
        pairs = re.findall(r"(-?\d+\.\d+)(?: (ok|NO))?", rest)
        plan_vals = pairs[-len([h for h in header if h.startswith("arc_")]):]
        plan_names = [h.removeprefix("arc_") for h in header if h.startswith("arc_")]
        for name, (v, flag) in zip(plan_names, plan_vals):
            if name not in TAGS:
                continue
            values.setdefault((TAGS[name], label), []).append(float(v))
            if flag == "NO":
                ok[name] = False
                fails[TAGS[name]][label] += 1
    for c in cols:
        if c in TAGS and ok[c]:
            met[TAGS[c]] += 1
for k in TAGS.values():
    v5 = values[(k, "Lungs-PTV V5 Gy (%)")]
    mld = values[(k, "Lungs-PTV mean (Gy)")]
    print(f"{k:10} limits met {met[k]}/{len(v5)}; lung V5 median {np.median(v5):.1f} %, "
          f"MLD median {np.median(mld):.1f} Gy; failures {dict(fails[k])}")
