"""Gather the abstract's cohort table from each patient's scored and timed plans.

Per patient, field and arm: the aperture metrics of ``abstract_figures.py``
(``results/<patient>/abstract_figures/metrics.csv``: MCS, leaf travel, the arc's leaf
reversals and roughness), the wall time of ``abstract_plans.sh`` (its log; the MC arm's
median over its seeds), and for the beamlet DAO its fit to its own Dij's noise: the loss
of the final apertures on an independent Dij of equal histories over the loss it
optimized, minus one, the target D95 shift between the two, and its optimization's own
seconds (Dij, open-field columns, upload, DAO). Writes ``results/abstract_cohort.csv``
and prints the medians per field and arm::

    python abstract_cohort.py 1THA210 2THA072 1THA232
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
FIELDS = (("0", "0 T"), ("15", "1.5 T"))  # file suffix, label as in metrics.csv
ARMS = (("m", "MC DAO"), ("b", "beamlet DAO"))  # log tag prefix, label as in metrics.csv
ELAPSED = re.compile(r"^(\S+) elapsed (\d+(?:\.\d+)?) s$", re.MULTILINE)


def plan_times(log: str) -> dict[str, float]:
    """Return each tag's wall time (s) from an ``abstract_plans.log``."""
    return {tag: float(seconds) for tag, seconds in ELAPSED.findall(log)}


def noise_fit(summary: dict) -> dict:
    """Return a beamlet DAO's fit to its Dij's noise and its optimization's seconds."""
    fitted, fresh = summary["final_in_sample"], summary["final_out_of_sample"]
    seconds = sum(summary.get(k, 0.0) for k in
                  ("dij", "beamlet_build", "field_columns", "dij_upload", "dao_wall"))  # fmt: skip
    return {"noise_fit": fresh["loss"] / fitted["loss"] - 1.0,
            "d95_shift": fresh["target_D95"] - fitted["target_D95"],
            "optimization_s": seconds, "dij_histories": summary.get("dij_histories")}  # fmt: skip


def _metrics(path: Path) -> dict[str, dict[str, float]]:
    """Return ``metrics.csv`` per plan label; the label holds a comma ("MC DAO, 0 T")."""
    lines = path.read_text(encoding="utf-8").splitlines()
    header = lines[0].split(",")[1:]
    out = {}
    for line in lines[1:]:
        parts = line.split(",")
        label, values = ",".join(parts[:2]), parts[2:]
        out[label] = {k: v for k, v in zip(header, values, strict=True)}
    return out


def _number(value: str):
    try:
        return float(value)
    except ValueError:
        return value


def cohort_rows(results: Path, patients: list[str]) -> list[dict]:
    """Return one row per patient, field and arm that has its aperture metrics."""
    rows = []
    for patient in patients:
        folder = results / patient
        path = folder / "abstract_figures" / "metrics.csv"
        if not path.exists():
            print(f"{patient}: no {path.relative_to(results)} (not scored yet), left out")
            continue
        metrics = _metrics(path)
        log = folder / "abstract_plans.log"
        times = plan_times(log.read_text(encoding="utf-8")) if log.exists() else {}
        for suffix, field in FIELDS:
            for prefix, arm in ARMS:
                label = f"{arm}, {field}"
                if label not in metrics:
                    continue
                row = {"patient": patient, "field": field, "arm": arm}
                row.update({k: _number(v) for k, v in metrics[label].items()})
                tag = f"{prefix}{suffix}"  # b0; the MC arm's seeds m0_s1, m0_s2, ...
                own = [t for k, t in times.items() if k == tag or k.startswith(f"{tag}_s")]
                row["elapsed_s"] = float(np.median(own)) if own else None
                summary = folder / f"arc_b{suffix}_beamlet_dlg.json"
                if prefix == "b" and summary.exists():
                    row.update(noise_fit(json.loads(summary.read_text(encoding="utf-8"))))
                rows.append(row)
    return rows


def summary(rows: list[dict]) -> dict[tuple[str, str], dict]:
    """Return the medians of every numeric column per ``(field, arm)``, with ``n``."""
    table = {}
    for _, field in FIELDS:
        for _, arm in ARMS:
            group = [r for r in rows if r["field"] == field and r["arm"] == arm]
            if not group:
                continue
            keys = [k for k, v in group[0].items() if isinstance(v, float)]
            medians = {}
            for k in keys:
                values = [r[k] for r in group if isinstance(r.get(k), float)]
                medians[k] = float(np.median(values)) if values else None
            table[(field, arm)] = {"n": len(group), **medians}
    return table


def main() -> None:
    """Write the cohort table of the given patients and print its medians."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("patients", nargs="+")
    args = parser.parse_args()
    results = HERE / "results"
    rows = cohort_rows(results, args.patients)
    if not rows:
        raise SystemExit("no scored patient")
    columns = list(dict.fromkeys(k for r in rows for k in r))
    out = results / "abstract_cohort.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, columns)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {out} ({len(rows)} rows)")
    shown = ("MCS", "leaf travel (cm)", "leaf reversals", "arc roughness (cm)", "elapsed_s",
             "optimization_s", "noise_fit", "d95_shift")  # fmt: skip
    for (field, arm), medians in summary(rows).items():
        values = ", ".join(f"{k} {medians[k]:.3g}" for k in shown
                           if medians.get(k) is not None)  # fmt: skip
        print(f"{field}, {arm} (n = {medians['n']}): medians {values}")


if __name__ == "__main__":
    main()
