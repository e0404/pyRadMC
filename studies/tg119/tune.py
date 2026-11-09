"""Tune a patient's objectives on a beamlet FMO before the DAO arms run on them.

The first call builds the MC beamlet Dij of the arc's ``--spacing`` angles (every bixel
the target's beam's-eye view reaches, grown by ``--margin``; ``--histories`` per beamlet,
the field of ``run.py``'s ``--field`` / ``--air-margin``) and caches it in
``results/<patient>/tune_dij.npz``; it is rebuilt only when those settings change. Each
call then minimizes the candidate objectives over non-negative bixel weights
(``fmo.fmo``), normalizes the dose to D95 = the prescription, and prints each objective
row's share of the loss, the stored matRad plan's and the FMO's limits
(``patient_report.limit_table``) and a DVH (``results/<patient>/tune_dvh.png``).
``--save`` writes the candidate to ``objectives/<patient>.json``, which every later run
of the patient then uses (``case.objective_spec``).

The FMO runs on ``--device`` (``gpu_fmo``: the Dij and the objective on the GPU; ``host``:
``fmo.fmo`` with scipy alone). It has no leaves: it shows what the objectives ask for, not
what an arc delivers.
A candidate file has the objective files' format, ``{"objectives": [[structure, kind,
dose, priority], ...]}``, for a kind of ``SquaredDeviation`` / ``SquaredOverdosing`` /
``SquaredUnderdosing``; a ``MaxDVH`` / ``MinDVH`` row has the volume (percent) before the
priority, ``[structure, "MaxDVH", dose, volume, priority]`` (pyRadPlan's ``d``, ``v_max``
/ ``v_min``, ``priority``): ``["Lungs", "MaxDVH", 20, 30, 300]`` asks for at most 30 %
of the lungs at 20 Gy or more, ``["Target", "MinDVH", 60, 95, 5000]`` for at least 95 %
of the target at 60 Gy (``case.OBJECTIVE_PARAMETERS``). Without ``--objectives`` the
patient's current set is used::

    TG119_OBJECTIVES=1THA232 TG119_PTV_OVERRIDE_HU=0 python tune.py --objectives try.json
    TG119_OBJECTIVES=1THA232 TG119_PTV_OVERRIDE_HU=0 python tune.py --objectives try.json --save
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import fmo
import numpy as np
import scipy.sparse as sp
from case import (
    OBJECTIVE_DIR,
    OBJECTIVE_PARAMETERS,
    OBJECTIVES,
    RESULTS,
    SYNTHRAD_OVERRIDE_HU,
    check_objective_row,
    collimator_record,
    load_case,
    objective_spec,
    objective_terms,
    synthrad_stored_dose,
)
from patient_report import limit_table, normalized

KINDS = tuple(OBJECTIVE_PARAMETERS)


def cached_dij(path: Path, key: dict, build) -> sp.csc_matrix:
    """Return the Dij saved at ``path`` if it was built with ``key``, else ``build()`` it there."""
    if path.exists():
        with np.load(path) as saved:
            if json.loads(str(saved["key"])) == key:
                return sp.csc_matrix((saved["data"], saved["indices"], saved["indptr"]),
                                     shape=tuple(saved["shape"]))  # fmt: skip
    dij = build()
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, data=dij.data, indices=dij.indices, indptr=dij.indptr,
             shape=np.array(dij.shape), key=json.dumps(key))  # fmt: skip
    return dij


def term_losses(case, dose: np.ndarray) -> list[tuple[str, str, float]]:
    """``(structure, kind, priority x f)`` of each of the case's objective terms."""
    return [(name, type(obj).__name__,
             obj.priority * float(obj.compute_objective(dose[case.structures[name]])))
            for name, obj in case.objectives]  # fmt: skip


def read_candidate(path: Path) -> tuple:
    """Return the rows of an objective file: ``(structure, kind, dose, [volume %,] priority)``.

    Four fields for a squared kind, five for ``MaxDVH`` / ``MinDVH``; a row of a kind not in
    ``KINDS``, of the wrong length or with a volume outside 0 to 100 % is refused.
    """
    rows = json.loads(Path(path).read_text())["objectives"]
    for row in rows:
        check_objective_row(row)
    return tuple((str(row[0]), str(row[1]), *(float(x) for x in row[2:])) for row in rows)


def row_label(row) -> str:
    """Format a row's dose, volume (DVH kinds; else blank) and priority for the share table."""
    volume = f"{row[3]:5.1f} %" if len(row) == 5 else " " * 7
    return f"{row[2]:5.1f} Gy {volume} x {row[-1]:7.0f}"


def dvh(values: np.ndarray, doses: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Cumulative DVH: percent of ``values`` at or above each dose of ``doses``."""
    ordered = np.sort(values)
    above = ordered.size - np.searchsorted(ordered, doses, side="left")
    return doses, 100.0 * above / ordered.size


def plot_dvh(case, dose: np.ndarray, path: Path) -> None:
    """Write the target's and every limited organ's DVH (one axis, a legend)."""
    import matplotlib.pyplot as plt

    organs = {case.target: case.structures[case.target], **(case.whole or {})}
    doses = np.linspace(0.0, 1.25 * case.prescription, 300)
    fig, ax = plt.subplots(figsize=(7.0, 4.5))
    for name, mask in organs.items():
        if mask.any():
            ax.plot(*dvh(dose[mask], doses), linewidth=2, label=name)
    ax.axvline(case.prescription, color="0.6", linewidth=1, linestyle=":")
    ax.set(xlabel="dose (Gy)", ylabel="volume (%)", xlim=(0, doses[-1]), ylim=(0, 102),
           title=f"{OBJECTIVES}: FMO at D95 = {case.prescription:.0f} Gy")  # fmt: skip
    ax.grid(color="0.9")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main() -> None:
    """Build or load the Dij, run the FMO on the candidate, report it; save if asked."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--objectives", type=Path, help="candidate file (default: current set)")
    parser.add_argument("--save", action="store_true", help="write it to objectives/<patient>.json")
    parser.add_argument("--spacing", type=float, default=8.0, help="arc angles (deg)")
    parser.add_argument("--margin", type=float, default=1.0, help="beamlets around the BEV (cm)")
    parser.add_argument("--histories", type=int, default=20_000, help="per beamlet")
    parser.add_argument("--max-iter", type=int, default=500, help="L-BFGS-B iterations")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--device", default="cuda:0",
                        help="Warp device of the FMO (gpu_fmo); 'host': scipy alone")  # fmt: skip
    args, run_args = parser.parse_known_args()

    from run import make_parser, setup

    run = make_parser().parse_args(["arc", *run_args])  # --field, --air-margin, ...
    air_margin = run.air_margin if run.air_margin is not None else (3.0 if run.field else 0.0)
    spec = read_candidate(args.objectives) if args.objectives else objective_spec(OBJECTIVES)
    case = load_case(air_margin=air_margin)
    angles = np.arange(0.0, 360.0, args.spacing) + 0.5 * args.spacing
    key = {"angles": angles.tolist(), "margin": args.margin, "histories": args.histories,
           "seed": args.seed, "field": run.field, "air_margin": air_margin,
           "override_hu": SYNTHRAD_OVERRIDE_HU, **collimator_record()}  # fmt: skip

    def build() -> sp.csc_matrix:
        ctx = setup(run)
        layout = fmo.beamlet_layout(case, angles, margin=args.margin)
        source = fmo.beamlet_source(case, ctx["xs"], ctx["spectrum"], angles, layout)
        dij, wall = fmo.beamlet_dij(ctx["engine"], source, args.histories, seed=args.seed)
        print(f"  beamlet Dij: {len(layout)} beamlets on {len(angles)} angles, "
              f"{args.histories:,} each: {wall:.1f} s ({dij.nnz:,} nnz)", flush=True)  # fmt: skip
        return dij.astype(np.float32)  # what the device keeps; half the file

    t0 = time.perf_counter()
    dij = cached_dij(RESULTS / "tune_dij.npz", key, build)
    tuning = replace(case, objectives=objective_terms(spec, case.structures))
    t1 = time.perf_counter()
    if args.device == "host":
        result = fmo.fmo(tuning, dij, max_iter=args.max_iter)
    else:
        from gpu_fmo import fmo_device

        result = fmo_device(tuning, dij, args.device, max_iter=args.max_iter)
    t2 = time.perf_counter()
    target = case.structures[case.target]
    dose = (dij @ result.x).reshape(case.grid.shape)
    scaled = normalized(dose, dose, target, case.prescription)
    print(f"{OBJECTIVES}: Dij {t1 - t0:.0f} s, FMO {t2 - t1:.0f} s ({result.nit} iterations); "
          f"normalization factor {scaled.sum() / dose.sum():.3f}")  # fmt: skip
    print(f"{'objective (at D95 = prescription)':48s} {'share':>8s}")
    terms = term_losses(tuning, scaled)
    total = sum(v for _, _, v in terms)
    present = [r for r in spec if r[0] in case.structures and case.structures[r[0]].any()]
    for (name, kind, value), row in zip(terms, present, strict=True):
        share = 100.0 * value / total
        print(f"  {name:12s} {kind:20s} {row_label(row)} {share:7.1f} %")
    plans = {"FMO": scaled}
    if air_margin == 0.0:  # the stored plan is on the grid without air
        stored = synthrad_stored_dose(OBJECTIVES)
        plans = {"matRad (PB)": normalized(stored, stored, target, case.prescription), **plans}
    limit_table(case, plans)
    plot_dvh(case, scaled, RESULTS / "tune_dvh.png")
    if args.save:
        OBJECTIVE_DIR.mkdir(exist_ok=True)
        out = OBJECTIVE_DIR / f"{OBJECTIVES}.json"
        out.write_text(json.dumps({"objectives": [list(r) for r in spec]}, indent=1) + "\n")
        print(f"saved -> {out}")


if __name__ == "__main__":
    sys.exit(main())
