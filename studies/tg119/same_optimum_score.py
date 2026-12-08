"""Paper evidence E3: score every plan of ``same_optimum.py`` with one Monte Carlo evaluation.

Each plan (the shared start, the conventional arms' final tips and weights as optimized,
the Monte Carlo arm's finals) is recomputed by the same forward Monte Carlo model (the
tungsten MLC of ``case.make_stack``, uniform fan sampling, ``rescore.py``'s engine) at two
history counts per segment on fresh seeds, and the objective is extrapolated to infinite
histories as ``rescore.py`` does: the losses are quadratic in a noisy dose, so a loss at N
histories is biased up by about c / N, and ``L_inf = (r L_hi - L_lo) / (r - 1)`` with
``r = N_hi / N_lo``. Every plan is scored on the same seeds, ``--replicates`` times on
independent ones, so each number carries a standard error and plan differences are paired.

Writes ``<out>/e3_scores.csv`` (per plan and replicate) and ``<out>/e3_summary.csv``::

    TG119_OBJECTIVES=tg119 python studies/tg119/same_optimum_score.py --out <dir>

Added 2026-11-23 (defaults reproduce the first version's plan set):
``--beamlet-labels`` adds conventional variants ``arc<tag><label>_beamlet_dlg`` (seeds,
Dij statistics, cross-restart), ``--mc-seeds label=1,2`` sets a MC variant's seeds;
a plan whose record names ``start_from`` is checked against that plan's final tips and
weights instead of the shared start, and its rms tip change from that start is reported;
``--reuse <csv>`` takes the rows of plans already in an earlier ``e3_scores.csv`` instead
of recomputing them (the scoring is deterministic on its seeds; ``--rescore`` names plans
to recompute anyway, as a reproducibility check against the reused rows).

Added 2026-11-26 (every earlier column unchanged): four more DVH points of the same
high-count dose, ``target_D2`` (Gy), ``core_mean`` (Gy) and ``core_V5`` / ``core_V20``
(% of the core structure at or above 5 / 20 Gy; the core is the lungs on a patient). A
reused row from an earlier CSV lacks them; they are summarized only over plans whose
rows all carry them.

Added 2026-12-05 (opt-in, every earlier column unchanged): ``--acceptance`` evaluates the
patient acceptance limits of ``patient_report.py`` (``acceptance``: its ``LIMITS`` on
``case.whole``, the lungs minus PTV; and ``TARGET_HOT``, target V66 Gy) on each replicate's
high-count dose after scaling it to target D95 = the prescription, as ``patient_report.py``
normalizes a plan on its own dose. Columns ``acc|<organ>|<metric>`` (value) per replicate.

Added 2026-12-08 (0 T plans score exactly as before): the magnetic field and the air margin
come from the plan records, as in ``rescore.py`` (``field``, ``air_margin``; a snapshot's
from the record of the run it was taken from, ``snapshot_of``; a record without them means
0 T, no margin). One session scores one setting: records that disagree with each other, or
whose ``machine`` is not ``--machine``, or whose head / beam (default ``standard`` / ``6x``)
is not this process's ``TG119_HEAD`` / ``TG119_BEAM``, stop the scorer; the shared start
is scored in the session's setting. ``--reuse`` keeps an empty cell of the earlier csv
empty (an earlier row without the extra columns) instead of failing on it.
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import time
from pathlib import Path

import numpy as np
from case import BEAM, HEAD, MACHINES, RESULTS, beam_spectrum, load_case, xs_energy_limit
from plan import SegmentPlan
from run import metrics

SEED = 70_000_000  # replicate r: SEED + 1000 r (low count), + 500 more (high count)
CONVENTIONAL = "beamlet_dlg"  # seed 1; its seed variants are beamlet_dlg_s<k>


def clocks() -> str:
    """Return the GPU's clock and throttle reason, as nvidia-smi prints them."""
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=clocks.gr,clocks_throttle_reasons.active",
         "--format=csv,noheader"], capture_output=True, text=True, check=False,
    )  # fmt: skip
    return out.stdout.strip()


def plans(
    tag: str,
    seeds: list[int],
    labels: list[str],
    beamlet_labels=("",),
    mc_seeds: dict | None = None,
) -> dict:
    """Return ``name -> (angles, tips, weights, info, start_tips)`` of the plans that exist."""
    found = {}
    with np.load(RESULTS / f"arc{tag}_start.npz") as s:
        found["start"] = (s["angles"], s["tips"], s["weights"], {}, s["tips"])
    names = {"beamlet_dlg": f"arc{tag}_beamlet_dlg", "beamlet_ideal": f"arc{tag}_beamlet"}
    names.update({f"beamlet_dlg{label}": f"arc{tag}{label}_beamlet_dlg"
                  for label in beamlet_labels if label})  # fmt: skip
    names.update({f"mc{label}_s{seed}": f"arc{tag}_mc{label}_s{seed}"
                  for label in labels for seed in (mc_seeds or {}).get(label, seeds)})  # fmt: skip
    for name, stem in names.items():
        if not (RESULTS / f"{stem}.npz").exists():
            print(f"missing {stem}", flush=True)
            continue
        with open(RESULTS / f"{stem}.json") as f:
            info = json.load(f)
        if info.get("start_from"):  # cross-restart: the other plan's final is the start
            with np.load(RESULTS / f"{info['start_from']}.npz") as other:
                tips0, weights0 = other["final_tips"], other["final_weights"]
        else:
            tips0, weights0 = found["start"][1], found["start"][2]
        with np.load(RESULTS / f"{stem}.npz") as s:
            if not np.array_equal(s["start_tips"], tips0):
                raise SystemExit(f"{stem} did not start from its recorded start's tips")
            found[name] = (s["angles"], s["final_tips"], s["final_weights"], info, tips0)
            start_weights = s["start_weights"]
        # run_dao saves the weights its DAO started from; both arms: the recorded ones
        if not np.array_equal(start_weights, weights0):
            raise SystemExit(f"{stem} did not start from its recorded start's weights")
    return found


def session_setting(infos: dict, machine: str, results: Path = RESULTS) -> tuple[float, float]:
    """Return the ``(field, air_margin)`` every plan record of the session agrees on.

    ``infos`` maps plan name to its record (``{}`` for the shared start). A snapshot's record
    names the run it was taken from (``snapshot_of``), whose record is read instead. Missing
    keys mean 0 T and no air margin (records written before the field existed).
    """
    settings, machines = {}, {}
    for name, info in infos.items():
        if info.get("snapshot_of"):
            with open(results / f"{info['snapshot_of']}.json") as f:
                info = json.load(f)
        if not info:
            continue  # the shared start: the session's setting
        settings[name] = (float(info.get("field", 0.0)), float(info.get("air_margin", 0.0)))
        if "machine" in info:
            machines[name] = info["machine"]
        head, beam = info.get("head", "standard"), info.get("beam", "6x")
        if (head, beam) != (HEAD, BEAM):
            raise SystemExit(f"{name} was planned on the {head} head with the {beam} beam; this "
                             f"process has {HEAD} / {BEAM} (TG119_HEAD / TG119_BEAM)")  # fmt: skip
    if len(set(settings.values())) > 1:
        raise SystemExit(f"plans of different fields / air margins in one session: {settings}")
    if any(m != machine for m in machines.values()):
        raise SystemExit(f"plans saved on other machines than --machine {machine}: {machines}")
    return next(iter(settings.values()), (0.0, 0.0))


def engine_options(field: float) -> dict:
    """Return the scoring engine's keywords at ``field`` T (none at 0 T, as before)."""
    from pyradmc.geometry.field import MagneticField

    magnetic = MagneticField.uniform((0.0, 0.0, field)) if field else None
    return {"magnetic_field": magnetic, "exterior_air": None}


def parse_reused(row: dict) -> dict:
    """One row of an earlier ``e3_scores.csv``: numbers parsed, empty cells left empty."""
    return {k: (v if k == "plan" or v == "" else float(v) if "." in v or "e" in v else int(v))
            for k, v in row.items()}  # fmt: skip


EXTRA = ("target_D2", "core_mean", "core_V5", "core_V20")


def extra_points(case, dose: np.ndarray) -> dict:
    """Return the DVH points added on 2026-11-26 (see the module docstring)."""
    target, core = dose[case.structures[case.target]], dose[case.structures[case.core]]
    return {
        "target_D2": float(np.percentile(target, 98)),
        "core_mean": float(core.mean()),
        "core_V5": float(100.0 * np.mean(core >= 5.0)),
        "core_V20": float(100.0 * np.mean(core >= 20.0)),
    }


def acceptance_points(case, dose: np.ndarray) -> dict:
    """Return the patient acceptance values (``patient_report.py``) at D95 = prescription."""
    from case import LIMITS_MINUS_TARGET
    from patient_report import TARGET_HOT, acceptance

    target = case.structures[case.target]
    d = np.asarray(dose, dtype=float) * case.prescription / np.percentile(dose[target], 5)
    out = {
        f"acc|target|V{TARGET_HOT[0]:.0f} Gy (%)": 100.0
        * float((d[target] >= TARGET_HOT[0]).mean())
    }
    for organ, label, value, _, _ in acceptance(d, case.whole, float(np.prod(case.grid.spacing))):
        organ += "-PTV" if organ in LIMITS_MINUS_TARGET else ""
        out[f"acc|{organ}|{label}"] = value
    return out


def write(path: Path, rows: list) -> None:
    """Write ``rows`` as csv, the columns in order of first appearance."""
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    """Score the plans, print and write the tables."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tag", default="_e3")
    parser.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3], help="MC arm's")
    parser.add_argument("--labels", nargs="+", default=[""], help="MC arm variants")
    parser.add_argument(
        "--mc-seeds", nargs="*", default=[], help="label=1,2,3 for a MC variant with other seeds"
    )
    parser.add_argument(
        "--beamlet-labels",
        nargs="*",
        default=[""],
        help="conventional variants (label '' = the seed-1 arm)",
    )
    parser.add_argument("--low", type=int, default=8_000_000, help="histories per segment")
    parser.add_argument("--high", type=int, default=32_000_000)
    parser.add_argument("--replicates", type=int, default=3)
    parser.add_argument("--reuse", type=Path, default=None, help="earlier e3_scores.csv")
    parser.add_argument("--rescore", nargs="*", default=[], help="recompute these anyway")
    parser.add_argument("--machine", default="mlc", help="the plans' study machine")
    parser.add_argument("--out", type=Path, default=RESULTS)
    parser.add_argument("--acceptance", action="store_true",
                        help="patient acceptance values at D95 = prescription")  # fmt: skip
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    mc_seeds = {}
    for item in args.mc_seeds:
        label, values = item.split("=")
        mc_seeds[label] = [int(v) for v in values.split(",")]

    reused: dict[str, list[dict]] = {}
    if args.reuse is not None:
        with args.reuse.open() as handle:
            for row in csv.DictReader(handle):
                if (
                    int(row["histories_low"]) == args.low
                    and int(row["histories_high"]) == args.high
                ):
                    reused.setdefault(row["plan"], []).append(parse_reused(row))

    found = plans(args.tag, args.seeds, args.labels, args.beamlet_labels, mc_seeds)
    field, air_margin = session_setting({n: v[3] for n, v in found.items()}, args.machine)
    todo = [n for n in found if n not in reused or n in args.rescore]
    engine = xs = spectrum = case = None
    if todo:
        from pyradmc.backends.warp.engine import WarpEngine
        from pyradmc.data.tabulated.build import download_library
        from pyradmc.data.tabulated.precompile import compile_materials
        from pyradmc.data.tabulated.source import TabulatedCrossSections

        data = compile_materials(
            download_library("epdl").read_text(encoding="latin-1"),
            download_library("eedl").read_text(encoding="latin-1"),
            e_max=xs_energy_limit(),
        )
        case = load_case(air_margin=air_margin)
        xs = TabulatedCrossSections(data, geometry_densities=case.grid.max_density_by_material())
        engine = WarpEngine(
            grid=case.grid, cross_sections=xs, device="cuda:0", **engine_options(field)
        )
        spectrum = beam_spectrum()
    ratio = args.high / args.low
    print(f"field {field} T, air margin {air_margin} cm (from the plan records)", flush=True)
    print(f"clocks {clocks()}", flush=True)
    print(f"reused: {[n for n in found if n not in todo]}", flush=True)
    print(f"scoring: {todo}", flush=True)
    rows, checks = [], []
    for name, (angles, tips, weights, _, _) in found.items():
        if name not in todo:
            rows.extend(reused[name])
            continue
        plan = SegmentPlan(engine, xs, spectrum, case, angles, tips, machine=MACHINES[args.machine])
        for r in range(args.replicates):
            t0 = time.perf_counter()
            plan.seed = SEED + 1000 * r
            low = case.objective(plan.dose(weights, args.low))[0]
            plan.seed = SEED + 1000 * r + 500
            dose = plan.dose(weights, args.high)
            m = metrics(case, dose)
            high = m["loss"]
            rows.append({"plan": name, "replicate": r, "loss_low": low, "loss_high": high,
                         "loss_inf": (ratio * high - low) / (ratio - 1.0),
                         "target_D95": m["target_D95"], "target_D10": m["target_D10"],
                         "core_D10": m["core_D10"], "body_mean": m["body_mean"],
                         "histories_low": args.low, "histories_high": args.high,
                         **extra_points(case, dose),
                         **(acceptance_points(case, dose) if args.acceptance else {})})  # fmt: skip
            print(f"{name:16s} r{r}: low {low:10.1f}  high {high:10.1f}  -> "
                  f"{rows[-1]['loss_inf']:10.1f}   target D95 {m['target_D95']:5.2f} D10 "
                  f"{m['target_D10']:5.2f}  core D10 {m['core_D10']:5.2f}   "
                  f"({time.perf_counter() - t0:.0f} s)", flush=True)  # fmt: skip
            if name in reused:
                old = [row for row in reused[name] if int(row["replicate"]) == r]
                if old:
                    checks.append((name, r, float(old[0]["loss_inf"]), rows[-1]["loss_inf"]))
            write(args.out / "e3_scores.csv", rows)
    write(args.out / "e3_scores.csv", rows)
    print(f"clocks {clocks()}", flush=True)
    for name, r, old, new in checks:
        print(
            f"reproducibility {name} r{r}: reused {old:.6f}, recomputed {new:.6f}, "
            f"difference {new - old:+.3e}",
            flush=True,
        )

    def column(name: str, key: str) -> np.ndarray:
        ordered = sorted(
            (row for row in rows if row["plan"] == name), key=lambda row: int(row["replicate"])
        )
        return np.array([float(row[key]) for row in ordered])

    def mean_se(values: np.ndarray) -> tuple[float, float]:
        se = values.std(ddof=1) / np.sqrt(values.size) if values.size > 1 else float("nan")
        return float(values.mean()), float(se)

    reference = CONVENTIONAL if CONVENTIONAL in found else None
    summary = []
    for name, (_, tips, weights, info, tips0) in found.items():
        entry = {
            "plan": name,
            "iterations": info.get("iterations", 0),
            "start_from": info.get("start_from", ""),
        }
        for key in ("loss_low", "loss_high", "loss_inf", "target_D95", "target_D10", "core_D10",
                    "body_mean"):  # fmt: skip
            entry[key], entry[f"se_{key}"] = mean_se(column(name, key))
        if all(row.get(key, "") != "" for row in rows if row["plan"] == name for key in EXTRA):
            for key in EXTRA:
                entry[key], entry[f"se_{key}"] = mean_se(column(name, key))
        if reference is not None:  # paired on the replicates' shared seeds
            rel = column(name, "loss_inf") / column(reference, "loss_inf") - 1.0
            entry["rel_to_beamlet_dlg"], entry["se_rel_to_beamlet_dlg"] = mean_se(rel)
        entry["tips_rms_from_start_cm"] = float(np.sqrt(np.mean((tips - found["start"][1]) ** 2)))
        if reference is not None:
            entry["tips_rms_from_beamlet_dlg_cm"] = float(
                np.sqrt(np.mean((tips - found[reference][1]) ** 2)))  # fmt: skip
        entry["tips_rms_from_own_start_cm"] = float(np.sqrt(np.mean((tips - tips0) ** 2)))
        entry["weight_mean"] = float(np.mean(weights))
        summary.append(entry)

    def group_mean(label: str, members: list[dict]) -> None:
        values = np.array([e["loss_inf"] for e in members])
        entry = {"plan": label, "iterations": members[0]["iterations"],
                 "loss_inf": float(values.mean()),
                 "se_loss_inf": float(values.std(ddof=1) / np.sqrt(values.size))}  # fmt: skip
        if reference is not None:
            rel = np.array([e["rel_to_beamlet_dlg"] for e in members])
            entry["rel_to_beamlet_dlg"] = float(rel.mean())
            entry["se_rel_to_beamlet_dlg"] = float(rel.std(ddof=1) / np.sqrt(rel.size))
        summary.append({key: entry.get(key, "") for key in summary[0]})

    conventional = [
        e
        for e in summary
        if e["plan"] == CONVENTIONAL
        or (e["plan"].startswith(CONVENTIONAL + "_s") and not e["start_from"])
    ]
    if len(conventional) >= 2:
        group_mean("beamlet_dlg_mean_over_seeds", conventional)
    for label in args.labels:  # each MC variant's mean over its optimizer seeds, with their spread
        mc = [e for e in summary if e["plan"].startswith(f"mc{label}_s")]
        if len(mc) < 2:
            continue
        group_mean(f"mc{label}_mean_over_seeds", mc)
    write(args.out / "e3_summary.csv", summary)
    for e in summary:
        rel = e.get("rel_to_beamlet_dlg", "")
        shown = "" if rel == "" else f"   vs beamlet DLG {100 * rel:+7.2f} +- " \
                                     f"{100 * e['se_rel_to_beamlet_dlg']:.2f} %"  # fmt: skip
        print(f"{e['plan']:28s} L_inf {e['loss_inf']:10.1f} +- {e['se_loss_inf']:7.1f}{shown}")


if __name__ == "__main__":
    main()
