"""Option C cohort table (Ethos-like 0 T, Unity-like 1.5 T) for the ESTRO 2027 figure.

abstract_cohort.py reads only the option A files (abstract_figures/metrics.csv, arc_b*_beamlet_dlg);
this study script reuses its parsers on the option C files (abstract_figures_c/metrics.csv,
abstract_c_plans.log, arc_cb*_beamlet_dlg.json) and writes results/abstract_cohort_c.csv.

    python results/estro2027/cohort_c.py 1THA210 2THA072 ...
"""
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HERE))
from abstract_cohort import _metrics, _number, noise_fit, plan_times, summary  # noqa: E402

FIELDS = (("0", "0 T"), ("15", "1.5 T"))
ARMS = (("c", "MC DAO"), ("cb", "beamlet DAO"))  # log tags c0_s1, cb0, c15_s1, cb15


def main() -> None:
    results = HERE / "results"
    rows = []
    for patient in sys.argv[1:]:
        folder = results / patient
        path = folder / "abstract_figures_c" / "metrics.csv"
        if not path.exists():
            print(f"{patient}: no option C metrics, left out")
            continue
        metrics = _metrics(path)
        log = folder / "abstract_c_plans.log"
        times = plan_times(log.read_text(encoding="utf-8")) if log.exists() else {}
        for suffix, field in FIELDS:
            for prefix, arm in ARMS:
                label = f"{arm}, {field}"
                if label not in metrics:
                    print(f"{patient}: no {label}")
                    continue
                row = {"patient": patient, "field": field, "arm": arm}
                row.update({k: _number(v) for k, v in metrics[label].items()})
                tag = f"{prefix}{suffix}" + ("_s1" if prefix == "c" else "")
                row["elapsed_s"] = times.get(tag)  # the last run of the tag: a successful retry
                js = folder / f"arc_cb{suffix}_beamlet_dlg.json"
                if prefix == "cb" and js.exists():
                    row.update(noise_fit(json.loads(js.read_text(encoding="utf-8"))))
                rows.append(row)
    out = results / "abstract_cohort_c.csv"
    columns = list(dict.fromkeys(k for r in rows for k in r))
    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, columns)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {out} ({len(rows)} rows)")
    shown = ("MU per fraction", "delivery (min)", "leaf travel (cm)", "MCS",
             "arc roughness (cm)", "elapsed_s", "noise_fit")
    for (field, arm), med in summary(rows).items():
        print(f"{field}, {arm} (n = {med['n']}): "
              + ", ".join(f"{k} {med[k]:.3g}" for k in shown if med.get(k) is not None))


if __name__ == "__main__":
    main()
