"""Grade every arm's final plan on TG-119's C-shape goals after rescaling to D95 = 50 Gy.

A photon plan's monitor units can be scaled to the prescription, so the question is
whether the organ goals survive that scaling: each plan's 32M dose (``rescore.py
--check``) is scaled to target D95 = 50 Gy and checked against target D10 <= 55 Gy and
core D10 <= 25 Gy (the "easier" goal; < 10 Gy is the harder one). Reads ``RESULTS`` (so
``TG119_OBJECTIVES`` picks the objective set)::

    TG119_OBJECTIVES=tg119 python studies/tg119/goals.py [names, default imrt vmat arc]
"""

from __future__ import annotations

import json
import sys

import numpy as np
from case import OBJECTIVES, RESULTS, load_case

ARMS = {"MC DAO": "", "conventional DLG": "_beamlet_dlg", "hybrid": "_hybrid"}
GOALS = {"target D10": 55.0, "core D10": 25.0}


def main() -> None:
    """Print the graded table."""
    cases: dict[float, object] = {}
    print(f"objectives: {OBJECTIVES}; doses at 32M, scaled to target D95 = 50 Gy")
    print(f"{'':6s} {'arm':17s} {'loss':>7s} {'scale':>6s} {'tgt D10':>8s} {'core D10':>9s} "
          f"{'core mean':>10s} {'body mean':>10s}  goals")  # fmt: skip
    for setting in sys.argv[1:] or ("imrt", "vmat", "arc"):
        for arm, suffix in ARMS.items():
            name = setting + suffix
            if not (RESULTS / f"{name}.npz").exists():
                continue
            with np.load(RESULTS / f"{name}.npz") as saved:
                if "final_dose_32M" not in saved:
                    continue
                dose = saved["final_dose_32M"].astype(float)
            with open(RESULTS / f"{name}.json") as f:
                info = json.load(f)
            loss = info["final_rescored"]["loss_8M_32M"]
            air_margin = info.get("air_margin", 0.0)
            if air_margin not in cases:
                cases[air_margin] = load_case(air_margin=air_margin)
            structures = cases[air_margin].structures
            target, core = structures["OuterTarget"], structures["Core"]
            body = structures["BODY"]
            scale = 50.0 / np.percentile(dose[target], 5)
            dose *= scale
            values = {"target D10": np.percentile(dose[target], 90),
                      "core D10": np.percentile(dose[core], 90)}  # fmt: skip
            failed = [k for k, v in values.items() if v > GOALS[k]]
            verdict = f"{len(GOALS) - len(failed)}/{len(GOALS)}"
            if failed:
                verdict += f" (fails {', '.join(failed)})"
            print(f"{setting:6s} {arm:17s} {loss:7.0f} {scale:6.3f} {values['target D10']:8.1f} "
                  f"{values['core D10']:9.1f} {dose[core].mean():10.1f} {dose[body].mean():10.2f}"
                  f"  {verdict}")  # fmt: skip


if __name__ == "__main__":
    main()
