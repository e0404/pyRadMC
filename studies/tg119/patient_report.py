"""Clinical acceptability of a patient's plans at D95 = the prescription.

Reads ``final_dose_32M`` (``rescore.py --check``) of the named plans in ``RESULTS``, so
``TG119_OBJECTIVES`` picks the patient. Limits: the patient files' stored objectives, with the
means and V5 of the challenge's table, whose V60 < 33 % differs from the files' V35 < 33 %,
V60 < 5 %; the lungs' limits apply to lungs minus PTV. The stored matRad plan is a class
solution on pencil-beam beamlets, its own dose: a baseline for the limits, not a reference
for plan quality. ``plan@reference`` scales a plan
with the factor of another dose, such as a true-CT recalculation of a plan normalized on its
overridden PTV::

    TG119_OBJECTIVES=1THA225 python studies/tg119/patient_report.py arc_ovr arc_ovrtrue@arc_ovr
"""

from __future__ import annotations

import json
import sys

import numpy as np
from case import (
    LIMITS_MINUS_TARGET,
    OBJECTIVES,
    RESULTS,
    crop_air,
    load_case,
    synthrad_stored_dose,
)

# organ, metric, limit; metrics: ("V", Gy) percent of the organ, ("D", cc), ("mean",)
LIMITS = (
    ("SpinalCord", ("D", 0.03), 50.5),
    ("Plexus", ("D", 0.03), 66.0),
    ("Esophagus", ("D", 0.03), 73.5),
    ("Esophagus", ("V", 60.0), 15.3),
    ("Esophagus", ("mean",), 30.6),
    ("Lungs", ("V", 35.0), 33.0),
    ("Lungs", ("V", 60.0), 5.0),
    ("Lungs", ("V", 5.0), 33.0),
    ("Lungs", ("mean",), 18.0),
    ("Heart", ("V", 30.0), 30.0),
)
TARGET_HOT = (66.0, 2.5)  # at most this percent of the target above this dose (Gy)


def near_max(values: np.ndarray, voxel_cc: float, cc: float = 0.03) -> float:
    """Return the lowest dose in the hottest ``cc`` of an organ."""
    n = min(int(np.ceil(cc / voxel_cc)), values.size)
    return float(np.partition(values, values.size - n)[values.size - n])


def acceptance(dose: np.ndarray, whole: dict, voxel_cc: float) -> list[tuple]:
    """Return ``(organ, metric, value, limit, met)`` of every limit on the patient's organs."""
    rows = []
    for organ, metric, limit in LIMITS:
        if organ not in whole or not whole[organ].any():
            continue
        values = dose[whole[organ]]
        if metric[0] == "V":
            label, value = f"V{metric[1]:.0f} Gy (%)", 100.0 * float((values >= metric[1]).mean())
        elif metric[0] == "D":
            label, value = f"D{metric[1]} cc (Gy)", near_max(values, voxel_cc, metric[1])
        else:
            label, value = "mean (Gy)", float(values.mean())
        rows.append((organ, label, value, limit, value <= limit))
    return rows


def plan_and_reference(name: str) -> tuple[str, str]:
    """Split ``plan@reference``; a plan without a reference takes its scale from itself."""
    plan, _, reference = name.partition("@")
    return plan, reference or plan


def normalized(dose: np.ndarray, reference: np.ndarray, target: np.ndarray, rx: float):
    """Return ``dose`` with the factor that brings ``reference``'s target D95 to ``rx``."""
    return dose * rx / np.percentile(reference[target], 5)


def saved_dose(name: str, case) -> np.ndarray:
    """Return a plan's 32M dose on ``case``'s grid, without the air margin it was planned with."""
    with open(RESULTS / f"{name}.json") as f:
        margin = json.load(f).get("air_margin", 0.0)
    nx, ny, nz = case.grid.shape
    pad = [2 * round(margin / s) for s in case.grid.spacing[:2]]
    with np.load(RESULTS / f"{name}.npz") as saved:
        dose = saved["final_dose_32M"].astype(float).reshape(nx + pad[0], ny + pad[1], nz)
    return crop_air(dose, case.grid.spacing, margin)


def main() -> None:
    """Print the target's metrics and each limit, one column per plan."""
    case = load_case()
    target = case.structures[case.target]
    rx = case.prescription
    stored = synthrad_stored_dose(OBJECTIVES)
    plans = {"matRad (PB)": normalized(stored, stored, target, rx)}
    for name in sys.argv[1:]:
        plan, reference = plan_and_reference(name)
        plans[name] = normalized(saved_dose(plan, case), saved_dose(reference, case), target, rx)
    print(f"{OBJECTIVES}: target {target.sum() * np.prod(case.grid.spacing):.0f} cc; D95 = "
          f"{rx:.0f} Gy on each plan's own dose, or on the dose after @")  # fmt: skip
    limit_table(case, plans)


def limit_table(case, plans: dict[str, np.ndarray]) -> None:
    """Print the target's metrics and each limit, one column per (normalized) plan dose."""
    voxel_cc = float(np.prod(case.grid.spacing))
    target = case.structures[case.target]
    rx = case.prescription
    patient = np.any(list(case.structures.values()), axis=0)  # air's dose is noise (1/density)
    print(f"{'':28s} {'limit':>7s} " + " ".join(f"{k[-26:]:>27s}" for k in plans))
    lines = {
        ("target D95 (Gy)", ""): [np.percentile(d[target], 5) for d in plans.values()],
        (f"target V{rx:.0f} Gy (%)", ""): [
            100.0 * float((d[target] >= rx).mean()) for d in plans.values()
        ],
        ("target D98 (Gy)", ""): [np.percentile(d[target], 2) for d in plans.values()],
        ("target D2 (Gy)", ""): [np.percentile(d[target], 98) for d in plans.values()],
        ("target CI (Paddick)", ""): [
            float((d[target] >= rx).sum()) ** 2 / (target.sum() * float((d[patient] >= rx).sum()))
            for d in plans.values()
        ],
    }
    for (label, _), values in lines.items():
        print(f"{label:28s} {'':>7s} " + " ".join(f"{v:27.2f}" for v in values))
    hot = [100.0 * float((d[target] >= TARGET_HOT[0]).mean()) for d in plans.values()]
    marks = " ".join(f"{v:25.2f} {'ok' if v <= TARGET_HOT[1] else 'NO'}" for v in hot)
    print(f"{f'target V{TARGET_HOT[0]:.0f} Gy (%)':28s} {TARGET_HOT[1]:7.1f} {marks}")
    columns = [acceptance(d, case.whole, voxel_cc) for d in plans.values()]
    for rows in zip(*columns, strict=True):
        organ, label, _, limit, _ = rows[0]
        organ += "-PTV" if organ in LIMITS_MINUS_TARGET else ""
        marks = " ".join(f"{r[2]:25.2f} {'ok' if r[4] else 'NO'}" for r in rows)
        print(f"{organ + ' ' + label:28s} {limit:7.1f} {marks}")


if __name__ == "__main__":
    main()
