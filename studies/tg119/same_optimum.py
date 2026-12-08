"""Paper evidence E3: one start, one objective, three planning models, one arm per process.

The end-to-end arc of ``run.py`` on control points every 8 deg (45 of them), single-layer
MLC, 0 T. Every arm starts from the same tips and weights (``run.arc`` on seed 1: the
beam's-eye-view start on the leaf-speed limit; the start is saved by the first process
and every later one must reproduce it bit for bit) and runs the same projected Adam
(``plan.optimize``) under the same leaf-speed projection:

- ``beamlet-dlg``: the conventional DAO on a Monte Carlo beamlet Dij with the
  commissioned leaf model (dosimetric leaf gap and transmission, ``calibrate_mlc.py``);
- ``beamlet-ideal``: the same with ideal leaves (no gap, no transmission);
- ``mc``: the Monte Carlo DAO (edge-sampling leaf gradients), with the settings of
  ``pipeline.py``'s 8 deg stage: doses carried by edge steps on the device, a fixed
  number of forward histories, aperture importance sampling 0.1 / 0.25 cm. Unlike
  ``run.py`` it starts from the given weights (no Monte Carlo segment weights first), so
  the start is the conventional arms' exactly.

Nothing is scored here (``--evaluate 0``); ``same_optimum_score.py`` scores every saved
plan with one Monte Carlo evaluation. Results go to ``results/<objectives>/arc_e3*``::

    TG119_OBJECTIVES=tg119 python studies/tg119/same_optimum.py --arm beamlet-dlg
    TG119_OBJECTIVES=tg119 python studies/tg119/same_optimum.py --arm mc --seed 2

Added 2026-11-23: ``--label`` also names a conventional arm's results
(``arc<tag><label>_beamlet_dlg``; default "" as before), and ``--start-from <stem>``
starts the arm from another saved plan's final tips and weights instead of the shared
start (cross-restart). The shared start is still rebuilt and checked bit for bit.

Added 2026-11-26 (defaults reproduce the earlier behaviour): ``--dij-truncation-mode``
passes ``run.py``'s option of that name to the conventional arm (every Dij it builds;
default ``hard``). ``--saved-start``: when the rebuilt start differs from the saved one,
take the saved start's tips and weights instead of stopping, after printing the largest
relative difference (an engine change after the saved start, such as the ESTAR anchor fix
of PR #16, moves the start's MC weights by ~1e-5; every recorded plan started from the
saved start, so the reruns must too). Without it a difference still stops the run.

Added 2026-11-27 (defaults reproduce the earlier behaviour), MC arm only, each passed to
the ``run.py`` option of the same budget: ``--edge-histories`` (histories per leaf edge per
iteration, default 1000: ``--edge-divisor`` is ``--mc-forward`` divided by it),
``--dose-steps`` (histories per dose-step column per iteration, default 30000) and
``--dose-refresh`` (a full forward run every that many iterations; default 0: the first
iteration only).

Added 2026-11-27 (defaults reproduce the earlier behaviour): ``--arm mc-split``, the MC
arm's settings (aperture sampling, device loop, edge histories, iterations) on the split
dose model (``run.py --dose-model split``, ``split_dose.py``) instead of carried doses:
fully open beamlets from a beamlet Dij built once (the conventional arm's call at
``--dao-histories`` and ``--split-truncation``, default stochastic), the rest of each
segment simulated afresh every iteration at ``--split-histories`` per cm^2
(``--split-guard``: run.py's). Works with ``--start-from`` and ``--saved-start``; results
``arc<tag>_mcsplit<label>_s<seed>``.

Added 2026-12-04 (defaults reproduce the earlier behaviour; each passed to run.py only
when given): ``--lr``, ``--lr-start``, ``--lr-decay`` (the tip step and its warm schedule,
``plan.warm_lr``), ``--weight-lr-follows``, ``--movement-log`` and ``--snapshot-every``
(``run.py``'s options of these names), MC arms only.

Added 2026-12-08 (defaults reproduce the earlier behaviour; passed to run.py only when
given): ``--field`` (T) and ``--air-margin`` (cm), ``run.py``'s options of these names, for
every arm and for the shared start, so the arms can be planned in a magnetic field.
"""

from __future__ import annotations

import argparse
import subprocess
import time

import numpy as np
from case import RESULTS
from run import arc, make_parser, run_beamlet_dao, run_dao, setup

COMMON = ("arc", "--cp-spacing", "8", "--machine", "mlc", "--evaluate", "0")  # --machine: see main
BASE_COMMON = COMMON  # main rebuilds COMMON from this (machine, field options)


def clocks() -> str:
    """Return the GPU's clock and throttle reason, as nvidia-smi prints them."""
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=clocks.gr,clocks_throttle_reasons.active",
         "--format=csv,noheader"], capture_output=True, text=True, check=False,
    )  # fmt: skip
    return out.stdout.strip()


def main() -> None:
    """Run one arm from the shared start."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--arm", required=True,
                        choices=("beamlet-dlg", "beamlet-ideal", "mc", "mc-split"))  # fmt: skip
    parser.add_argument("--seed", type=int, default=1, help="the arm's seed (start: always 1)")
    parser.add_argument("--beamlet-iterations", type=int, default=1000)
    parser.add_argument("--dao-histories", type=int, default=40_000, help="per beamlet")
    parser.add_argument("--mc-iterations", type=int, default=300)
    parser.add_argument("--mc-forward", type=int, default=2_000_000, help="per segment")
    parser.add_argument("--label", default="", help="suffix of the results name")
    parser.add_argument("--tag", default="_e3")
    parser.add_argument(
        "--start-from", default=None, help="results stem whose final tips and weights are the start"
    )
    parser.add_argument("--machine", default="mlc", help="study machine (mlc as before; y)")
    parser.add_argument("--dij-truncation-mode", default="hard", choices=("hard", "stochastic"),
                        help="conventional arm: run.py's --dij-truncation-mode")  # fmt: skip
    parser.add_argument(
        "--saved-start",
        action="store_true",
        help="take the saved start if the rebuilt one differs (see docstring)",
    )
    parser.add_argument("--edge-histories", type=int, default=1000, help="MC arm, per edge")
    parser.add_argument("--dose-steps", type=int, default=30_000, help="MC arm, per column")
    parser.add_argument("--dose-refresh", type=int, default=0, help="MC arm (0: first only)")
    parser.add_argument("--split-histories", type=float, default=500.0,
                        help="mc-split arm: remainder histories per cm^2, iteration")  # fmt: skip
    parser.add_argument("--split-truncation", default="stochastic",
                        choices=("stochastic", "none"),
                        help="mc-split arm: its Dij's truncation (run.py's)")  # fmt: skip
    parser.add_argument("--split-guard", type=float, default=None,
                        help="mc-split arm: run.py's --split-guard (default derived)")  # fmt: skip
    parser.add_argument("--lr", type=float, default=None, help="MC arms: run.py's --lr")
    parser.add_argument("--lr-start", type=float, default=None, help="MC arms: run.py's")
    parser.add_argument("--lr-decay", type=float, default=None, help="MC arms: run.py's")
    parser.add_argument("--weight-lr-follows", action="store_true", help="MC arms: run.py's")
    parser.add_argument("--movement-log", action="store_true", help="MC arms: run.py's")
    parser.add_argument("--snapshot-every", type=int, default=0, help="MC arms: run.py's")
    parser.add_argument("--field", type=float, default=None,
                        help="run.py's --field (T): every arm and the start")  # fmt: skip
    parser.add_argument("--air-margin", type=float, default=None,
                        help="run.py's --air-margin (cm): every arm and the start")  # fmt: skip
    own = parser.parse_args()
    if own.mc_forward % own.edge_histories:
        parser.error("--mc-forward must be a multiple of --edge-histories")
    global COMMON
    COMMON = (*BASE_COMMON[:4], own.machine, *BASE_COMMON[5:])
    for flag, value in (("--field", own.field), ("--air-margin", own.air_margin)):
        if value is not None:  # only when given: without them run.py's defaults, as before
            COMMON = (*COMMON, flag, str(value))
    run_parser = make_parser()
    if own.arm in ("mc", "mc-split"):
        model = ["--dose-steps", str(own.dose_steps), "--dose-refresh", str(own.dose_refresh)]
        if own.arm == "mc-split":
            model = ["--dose-model", "split", "--split-histories", str(own.split_histories),
                     "--split-dij-histories", str(own.dao_histories),
                     "--split-truncation", own.split_truncation]  # fmt: skip
            if own.split_guard is not None:
                model += ["--split-guard", str(own.split_guard)]
        for flag, value in (("--lr", own.lr), ("--lr-start", own.lr_start),
                            ("--lr-decay", own.lr_decay)):  # fmt: skip
            if value is not None:
                model += [flag, str(value)]
        if own.snapshot_every:
            model += ["--snapshot-every", str(own.snapshot_every)]
        model += ["--weight-lr-follows"] if own.weight_lr_follows else []
        model += ["--movement-log"] if own.movement_log else []
        args = run_parser.parse_args([
            *COMMON, "--seed", str(own.seed), "--budget", "20000",
            "--aperture-sampling", "0.1", "--aperture-margin", "0.25", "--device-loop",
            "--forward", str(own.mc_forward), "--forward-max", str(own.mc_forward),
            "--edge-divisor", str(own.mc_forward // own.edge_histories),
            *model, "--iterations", str(own.mc_iterations),
        ])  # fmt: skip
    else:
        args = run_parser.parse_args([
            *COMMON, "--seed", str(own.seed), "--dao", "beamlet", "--beamlet-device",
            "--leaf-model", own.arm.split("-")[1], "--dao-histories", str(own.dao_histories),
            "--beamlet-iterations", str(own.beamlet_iterations), "--tag", own.tag + own.label,
            "--dij-truncation-mode", own.dij_truncation_mode,
        ])  # fmt: skip
    print(f"clocks {clocks()}", flush=True)
    t0 = time.perf_counter()
    ctx = setup(args)
    start_args = run_parser.parse_args([*COMMON, "--seed", "1"])
    angles, tips, weights, projection, extra = arc(ctx, start_args)
    RESULTS.mkdir(parents=True, exist_ok=True)
    start = RESULTS / f"arc{own.tag}_start.npz"
    if start.exists():
        with np.load(start) as saved:
            same = (np.array_equal(saved["tips"], tips)
                    and np.array_equal(saved["weights"], weights)
                    and np.array_equal(saved["angles"], angles))  # fmt: skip
            if not same and own.saved_start:
                if not (np.array_equal(saved["tips"], tips)
                        and np.array_equal(saved["angles"], angles)):  # fmt: skip
                    raise SystemExit(f"this process's start tips differ from {start}")
                rel = np.max(np.abs(weights - saved["weights"]) / np.abs(saved["weights"]))
                print(f"  start: rebuilt weights differ from the saved ones by at most "
                      f"{rel:.3e} (relative); using the saved start", flush=True)  # fmt: skip
                weights = np.array(saved["weights"], dtype=weights.dtype)
                same = None  # replaced by the saved start
        if same is False:
            raise SystemExit(f"this process's start differs from {start}")
        if same:
            print("  start: identical to the saved one", flush=True)
    else:
        np.savez_compressed(start, angles=angles, tips=tips, weights=weights)
        print(f"  start: saved {start}", flush=True)
    extra = dict(extra)
    if own.start_from:
        with np.load(RESULTS / f"{own.start_from}.npz") as other:
            if not np.array_equal(other["angles"], angles):
                raise SystemExit(f"{own.start_from} has other control points")
            tips = np.array(other["final_tips"], dtype=tips.dtype)
            weights = np.array(other["final_weights"], dtype=weights.dtype)
        extra["start_from"] = own.start_from
        print(f"  start: final tips and weights of {own.start_from}", flush=True)
    if own.arm in ("mc", "mc-split"):
        kind = "mc" if own.arm == "mc" else "mcsplit"
        run_dao(ctx, args, "arc", angles, tips, weights, projection, dict(extra),
                out=f"arc{own.tag}_{kind}{own.label}_s{own.seed}", swo=False)  # fmt: skip
    else:
        run_beamlet_dao(ctx, args, "arc", angles, tips, weights, projection, dict(extra))
    print(f"elapsed {time.perf_counter() - t0:.0f} s   clocks {clocks()}", flush=True)


if __name__ == "__main__":
    main()
