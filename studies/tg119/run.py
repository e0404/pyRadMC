"""TG119 Monte Carlo planning study: three settings, one geometry, one objective.

- ``imrt``: low-statistics MC FMO on 9 equidistant beams -> Siochi step-and-shoot ->
  MC recalculation -> MC direct aperture optimization (segment shapes and weights).
- ``vmat``: low-statistics MC FMO every 12 deg of a 360 deg arc -> Siochi arc
  sequencing onto control points every 4 deg (3 per sector, SmartArc-style) ->
  projected onto the leaf-speed limit -> MC DAO under that limit.
- ``arc``: end-to-end MC DAO of the same 90 control points from the beam's-eye-view
  start (target minus core), under the same limit; ``arc_closed``: the same from closed
  leaves.

The DAO is projected Adam with a constant step and forward histories per segment
growing geometrically (``examples/vmat_arc_dao.py``), for ``--budget`` seconds. Plans
are re-scored at ``--evaluate`` histories per segment on a fixed seed. Writes
``results/<setting>.npz`` and ``results/<setting>.json`` beside this script; ``report.py``
draws them. ``--dao beamlet`` (or ``both``, from one start) runs the conventional
baseline instead: the same projected Adam on a beamlet Dij (``beamlet_dao.py``), then
MC recalculation and MC segment weights, into ``results/<setting>_beamlet_dlg.*``
(``--leaf-model ideal``: ``results/<setting>_beamlet.*``).
Needs pyRadPlan (TG119, objectives, Siochi; not a pyRadMC dependency), a CUDA device
and the EPICS libraries::

    python studies/tg119/run.py imrt vmat arc
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace

import fmo
import numpy as np
import sequencing
from beamlet_dao import BeamletPlan, StackedBeamletPlan
from case import (
    BEAM,
    HEAD,
    MACHINES,
    RESULTS,
    TO_MID,
    avoiding_tips,
    beam_spectrum,
    calibration_path,
    check_collimator_field,
    coarsen_case,
    coarsen_ct,
    collimator_record,
    load_case,
    objective_record,
    xs_energy_limit,
)
from plan import (
    LeafProjection,
    MovementLog,
    NormTest,
    SegmentPlan,
    histories,
    make_dose_filter,
    optimize,
    segment_weights,
    warm_lr,
)

EVAL_SEED = 10_000_000
METRICS = ("loss", "target_D95", "target_D10", "target_mean", "core_D10", "core_mean", "body_mean")


def metrics(case, dose: np.ndarray) -> dict:
    """Return the objective and TG-119's C-shape goals (Gy): target D95 / D10, core D10."""
    target, core = dose[case.structures[case.target]], dose[case.structures[case.core]]
    return {
        "loss": case.objective(dose)[0],
        "target_D95": float(np.percentile(target, 5)),
        "target_D10": float(np.percentile(target, 90)),
        "target_mean": float(target.mean()),
        "core_D10": float(np.percentile(core, 90)),
        "core_mean": float(core.mean()),
        "body_mean": float(dose[case.structures[case.body]].mean()),
    }


def evaluate(plan: SegmentPlan, tips, weights, n: int) -> tuple[np.ndarray, dict, float]:
    """Return the plan dose at ``n`` histories per segment on the fixed evaluation seed.

    ``n=0`` runs nothing (a timed run; ``rescore.py`` scores the saved plan).
    """
    if n == 0:
        return np.zeros(0), dict.fromkeys(METRICS, float("nan")), 0.0
    t0 = time.perf_counter()
    plan.set_tips(tips)
    plan.seed = EVAL_SEED
    dose = plan.dose(weights, n)
    return dose, metrics(plan.case, dose), time.perf_counter() - t0


def report(label: str, m: dict) -> None:
    """Print one stage's metrics."""
    print(f"  {label:28s} loss {m['loss']:9.2f}   target D95 {m['target_D95']:5.1f} "
          f"D10 {m['target_D10']:5.1f}   core D10 {m['core_D10']:5.1f}   body mean "
          f"{m['body_mean']:5.2f} Gy", flush=True)  # fmt: skip


def run_fmo(ctx, args, angles):
    """Beamlet Dij at ``--fmo-histories`` per beamlet and the FMO.

    Returns the fluence maps, the layout, the independent check Dij (10x histories), a
    dict of times and metrics, and the FMO plan's out-of-sample dose.
    """
    case = ctx["case"]
    t0 = time.perf_counter()
    layout = fmo.beamlet_layout(case, angles)
    source = fmo.beamlet_source(case, ctx["xs"], ctx["spectrum"], angles, layout)
    t_build = time.perf_counter() - t0
    dij, t_dij = fmo.beamlet_dij(ctx["engine"], source, args.fmo_histories, seed=args.seed)
    t0 = time.perf_counter()
    res = fmo.fmo(case, dij, max_iter=args.fmo_iterations)
    t_fmo = time.perf_counter() - t0
    nnz = dij.nnz
    in_sample = metrics(case, (dij @ res.x).reshape(case.grid.shape))
    print(f"  FMO: {len(layout)} beamlets on {len(angles)} beams, {args.fmo_histories:,} histories "
          f"each: Dij {t_dij:.1f} s ({dij.nnz:,} nnz), L-BFGS-B {res.nit} iterations "
          f"{t_fmo:.1f} s", flush=True)  # fmt: skip
    report("FMO (in-sample)", in_sample)
    del dij
    # the same fluence on an independent beamlet Dij at 10x the histories: its true quality
    check, _ = fmo.beamlet_dij(ctx["engine"], source, 10 * args.fmo_histories, seed=EVAL_SEED)
    dose = (check @ res.x).reshape(case.grid.shape)
    out_of_sample = metrics(case, dose)
    report("FMO (out-of-sample)", out_of_sample)
    times = {"beamlet_build": t_build, "dij": t_dij, "fmo": t_fmo, "fmo_iterations": int(res.nit),
             "beamlets": len(layout), "dij_nnz": int(nnz), "in_sample": in_sample,
             "out_of_sample": out_of_sample}  # fmt: skip
    return fmo.fluence_maps(res.x, layout, len(angles)), layout, check, times, dose


def sequenced_on_beamlets(case, check, layout, maps) -> dict:
    """Score the sequenced fluence on the check Dij: the sequencing's loss alone."""
    x = maps[layout[:, 0], layout[:, 1], layout[:, 2]]
    return metrics(case, (check @ x).reshape(case.grid.shape))


def jaw_travel(machine, tips: np.ndarray) -> float | None:
    """Largest jaw edge move between consecutive segments (isocentre cm); not limited."""
    settings = machine.jaw_settings(tips)
    if settings is None:
        return None
    scale = np.array([jaw.to_mid for jaw in machine.jaws])
    return float(max(np.abs(np.diff(edge / scale, axis=0)).max() for edge in settings))


def arc_rate(machine, angles: np.ndarray, projection):
    """Return an arc's fixed-dose-rate limits (``delivery.rate_limit``), or ``None``.

    ``None`` too for static fields (no leaf travel limit) and a variable dose rate.
    """
    from delivery import rate_limit

    if projection.delta is None or len(np.unique(angles)) < 2:
        return None
    return rate_limit(machine, HEAD, BEAM, float(np.min(np.diff(np.unique(angles)))))


def rate_record(rate) -> dict:
    """Return the summary's fixed-rate limits (``None`` without them)."""
    if rate is None:
        return {"rate_limit": None}
    return {"rate_limit": {"travel_per_weight": rate.travel_per_weight,
                           "min_weight": rate.min_weight}}  # fmt: skip


def device_projection(projection, device):
    """Return the leaf-speed projection on ``device`` (unchanged without a speed limit)."""
    if projection.delta is None:
        return projection
    from gpu_projection import DeviceLeafProjection

    return DeviceLeafProjection(projection.n_cp, projection.delta, projection.tol,
                                projection.limit, device=device)  # fmt: skip


def split_model(ctx, args, plan: SegmentPlan):
    """Return the split dose model of ``--dose-model split`` and its summary entries.

    Its beamlet Dij is the conventional arm's call (``run_beamlet_dao``: layout margin
    ``--dao-margin``, seed + 3, independent sampling) at ``--split-dij-histories`` (default
    ``--dao-histories``) per beamlet and ``--split-truncation``, on the plan's scoring grid
    and transport settings (the same matrix, bit for bit, when those agree).
    """
    from split_dose import SplitDoses

    case = ctx["case"]
    dij_angles = np.unique(plan.angles)
    layout = fmo.beamlet_layout(case, dij_angles, margin=args.dao_margin)
    source = fmo.beamlet_source(case, ctx["xs"], ctx["spectrum"], dij_angles, layout)
    n = args.split_dij_histories or args.dao_histories
    none = args.split_truncation == "none"
    dij, t_dij = fmo.beamlet_dij(
        ctx["engine"], source, n, seed=args.seed + 3,
        truncation_mode="hard" if none else "stochastic", truncation=0.0 if none else None,
        scoring_grid=case.scoring, transport=case.transport,
    )  # fmt: skip
    split = SplitDoses(plan, dij, layout, dij_angles, args.split_histories, guard=args.split_guard)
    print(f"  split doses: {len(layout)} beamlets, {n:,} histories each, "
          f"{args.split_truncation} truncation: {t_dij:.1f} s ({dij.nnz:,} nnz); remainder "
          f"{args.split_histories:g} histories/cm^2, guard {split.guard:.4f} cm",
          flush=True)  # fmt: skip
    record = {"split_beamlets": len(layout), "split_dij": t_dij, "split_dij_nnz": int(dij.nnz),
              "split_dij_histories": n, "split_truncation": args.split_truncation,
              "split_histories": args.split_histories, "split_guard": split.guard}  # fmt: skip
    return split, record


def run_dao(ctx, args, name, angles, tips, weights, projection, extra, out=None,
            swo: bool = True) -> dict:  # fmt: skip
    """Recalculate the start, run the DAO, re-score, save as ``out`` (default ``name``).

    ``swo=False`` starts the DAO from the given weights (no MC segment weights first).
    """
    case = ctx["case"]
    fmo_dose = extra.pop("_fmo_dose", np.zeros(0))
    aperture = None
    if args.aperture_sampling is not None:
        aperture = {"aperture_sampling": args.aperture_sampling}
        if args.aperture_margin is not None:
            aperture["aperture_margin"] = args.aperture_margin
    machine = ctx["machine"]
    plan = SegmentPlan(ctx["engine"], ctx["xs"], ctx["spectrum"], case, angles, tips,
                       seed=args.seed, aperture=aperture, machine=machine)  # fmt: skip
    start_dose, recalculated, t_eval = evaluate(plan, tips, weights, args.evaluate)
    report("start (MC recalculation)", recalculated)
    start, t_swo = recalculated, 0.0
    if swo:
        t0 = time.perf_counter()
        plan.seed = args.seed + 2
        weights, res = segment_weights(plan, tips, weights, args.swo_histories)
        t_swo = time.perf_counter() - t0
        start_dose, start, _ = evaluate(plan, tips, weights, args.evaluate)
        report(f"MC segment weights ({res.nit} it, {t_swo:.0f} s)", start)
    print(f"  DAO: {plan.n_segments} segments, {2 * machine.n_pairs * plan.n_segments} leaf edges, "
          f"{args.budget:.0f} s budget", flush=True)  # fmt: skip
    plan.seed = args.seed + 1
    if args.device_loop:
        projection = device_projection(projection, ctx["engine"].device)
    projection.state = None
    if args.schedule == "norm":
        schedule = NormTest(args.forward, args.forward_max, args.per_edge, theta=args.theta)
    else:
        schedule = lambda k: histories(  # noqa: E731
            k, args.forward, args.forward_max, args.growth, args.per_edge, args.edge_divisor
        )
    lr = args.lr if args.lr_start is None else warm_lr(args.lr_start, args.lr, args.lr_decay)
    search = (
        None
        if not args.backtrack
        else {"grow": args.grow_step, "shrink": 0.25, "max_scale": args.max_scale, "backtracks": 2}
    )
    trace: list = []
    secant: list = []
    stationary = (
        {"window": args.stationary_window, "factor": args.stationary_factor}
        if args.stationary
        else None
    )
    dose_filter = None
    if args.dose_filter:
        dose_filter = make_dose_filter(args.dose_filter, case.grid.spacing)
    rate = arc_rate(machine, angles, projection)
    split, split_record = None, {}  # a carried run's summary stays as it was
    if args.dose_model == "split":
        split, record = split_model(ctx, args, plan)
        split_record = {"dose_model": "split", **record}
    movement = MovementLog(tips, weights) if args.movement_log or args.snapshot_every else None
    snapshot = None
    if args.snapshot_every:
        stem = out or name
        prefix, found, seed_part = stem.rpartition("_s")

        def snapshot(k, snap_tips, snap_weights, log_now):
            """Save iterate ``k`` as a plan ``<prefix>it<k>_s<seed>``, its EMA in the same file."""
            snap = f"{prefix}it{k:04d}_s{seed_part}" if found else f"{stem}_it{k:04d}"
            RESULTS.mkdir(parents=True, exist_ok=True)
            with open(RESULTS / f"{snap}.json", "w") as f:
                json.dump({"snapshot_of": stem, "iterations": k, "kind": "last iterate",
                           "ema_alpha": log_now.alpha, "start_from": extra.get("start_from", "")},
                          f, indent=1)  # fmt: skip
            np.savez_compressed(
                RESULTS / f"{snap}.npz", angles=angles, start_tips=tips, start_weights=weights,
                final_tips=snap_tips, final_weights=snap_weights,
                ema_tips=log_now.ema_tips, ema_weights=log_now.ema_weights,
            )  # fmt: skip

    final_tips, final_weights, log = optimize(
        plan, tips, weights, args.budget, schedule, lr, projection, weight_lr=args.weight_lr,
        weight_hold=args.weight_hold, max_iterations=args.iterations, search=search,
        trace=trace, secant=secant, stationary=stationary, dose_average=args.dose_average,
        dose_filter=dose_filter,
        dose_steps=None if args.dose_steps is None else {"histories": args.dose_steps,
                                                         "refresh": args.dose_refresh},
        device=args.device_loop, rate=rate, split=split, movement=movement,
        snapshot=snapshot, snapshot_every=args.snapshot_every,
        weight_follows_lr=args.weight_lr_follows,
    )  # fmt: skip
    movement_record = {}  # only when asked for, so a default run's summary stays as it was
    if movement is not None:
        movement_record = {"movement_alpha": movement.alpha, "movement_window": movement.window,
                           "snapshot_every": args.snapshot_every}  # fmt: skip
    if args.weight_lr_follows:
        movement_record["weight_lr_follows"] = True
    split_log = np.zeros((0, 4), dtype=np.int64)
    if split is not None:  # per iteration: switched columns, pieces, engine calls, histories
        split_log = np.asarray(split.log, dtype=np.int64)
        print(f"  split doses: median {np.median(split_log[:, 3]):,.0f} remainder histories, "
              f"{np.median(split_log[:, 1]):.0f} pieces in {np.median(split_log[:, 2]):.0f} "
              f"calls, {np.median(split_log[:, 0]):.0f} columns switched per iteration",
              flush=True)  # fmt: skip
        split_record["split_median_histories"] = float(np.median(split_log[:, 3]))
        del split
    if trace:
        trace = np.array(trace)
        print(f"  line search: {np.mean(trace[:, 1] == 1.0):.0%} full steps, "
              f"{np.mean(trace[:, 1] == 0.0):.0%} rejected, {trace[:, 2].mean():.2f} trials "
              f"per iteration, final scale {trace[-1, 0]:.2f}", flush=True)  # fmt: skip
    secant = np.asarray(secant)
    if len(secant) > 1:
        for part, (s0, s1) in (("all", secant[:, :2].T), ("tips", secant[:, 2:].T)):
            late = slice(len(s0) // 2, None)  # minimum along the line, pooled over steps
            print(f"  secant ({part}): line minimum at {s0.sum() / (s0 - s1).sum():.2f} of the "
                  f"step, late half {s0[late].sum() / (s0[late] - s1[late]).sum():.2f}",
                  flush=True)  # fmt: skip
    events = np.asarray(
        [(k, block == "tips", f) for k, block, f in (stationary or {}).get("events", [])]
    ).reshape(-1, 3)  # iteration, tips (1) or weights (0), step factor after it
    if stationary is not None:
        for flag, block in ((1, "tips"), (0, "weights")):
            at = events[events[:, 1] == flag, 0].astype(int).tolist()
            print(f"  stationary {block}: step halved at {at or 'never'}", flush=True)
    final_dose, final, _ = evaluate(plan, final_tips, final_weights, args.evaluate)
    report("after MC DAO" + (" (averaged)" if len(events) else ""), final)
    print(f"  {len(log)} iterations, median forward {np.median(log[:, 3]):.2f} s, gradient "
          f"{np.median(log[:, 4]):.2f} s, projection {np.median(log[:, 5]):.3f} s; "
          f"evaluation {t_eval:.1f} s", flush=True)  # fmt: skip
    summary = {"setting": name, "segments": plan.n_segments, "recalculated": recalculated,
               "segment_weights": t_swo, "start": start, "final": final,
               "iterations": len(log), "dao_wall": float(log[:, 3:].sum()), "evaluation": t_eval,
               "max_travel_iso": LeafProjection.max_travel(final_tips) / TO_MID,
               "lr": args.lr, "weight_lr": args.weight_lr, "forward": args.forward,
               "forward_max": args.forward_max, "budget": args.budget,
               "lr_start": args.lr_start, "lr_decay": args.lr_decay,
               "schedule": args.schedule, "theta": args.theta, "weight_hold": args.weight_hold,
               "iteration_cap": args.iterations, "backtrack": args.backtrack,
               "grow_step": args.grow_step, "max_scale": args.max_scale,
               "stationary": stationary and {"window": args.stationary_window,
                                             "factor": args.stationary_factor},
               "aperture_sampling": args.aperture_sampling,
               "aperture_margin": args.aperture_margin,
               "machine": machine.name, "field": args.field, "air_margin": ctx["air_margin"],
               "score_coarsen": args.score_coarsen, "dose_average": args.dose_average,
               "dose_filter": args.dose_filter, "edge_divisor": args.edge_divisor,
               "ct_coarsen": args.ct_coarsen, "ecut": args.ecut,
               "dose_steps": args.dose_steps, "dose_refresh": args.dose_refresh,
               "device_loop": args.device_loop,
               "jaw_travel_iso": jaw_travel(machine, final_tips), **rate_record(rate),
               "averaged_from": int(events[events[:, 1] == 1, 0].min())
               if (events[:, 1] == 1).any() else None,
               **split_record, **movement_record, **collimator_record(), **objective_record(),
               **extra}  # fmt: skip
    RESULTS.mkdir(parents=True, exist_ok=True)
    out = out or name
    with open(RESULTS / f"{out}.json", "w") as f:
        json.dump(summary, f, indent=1)
    np.savez_compressed(
        RESULTS / f"{out}.npz", angles=angles, start_tips=tips, start_weights=weights,
        final_tips=final_tips, final_weights=final_weights, log=log,
        start_dose=start_dose.astype(np.float32), final_dose=final_dose.astype(np.float32),
        fmo_dose=fmo_dose.astype(np.float32), search=np.asarray(trace), secant=secant,
        events=events, **({"split_log": split_log} if len(split_log) else {}),
        **({"movement": np.asarray(movement.rows)} if movement is not None else {}),
    )  # fmt: skip
    if summary["averaged_from"] is not None:  # the last iterate too, for comparison
        last_tips, last_weights = stationary["last"]
        last_dose, last, _ = evaluate(plan, last_tips, last_weights, args.evaluate)
        report("last iterate", last)
        with open(RESULTS / f"{out}_last.json", "w") as f:
            json.dump({**summary, "final": last, "iterate": "last"}, f, indent=1)
        np.savez_compressed(
            RESULTS / f"{out}_last.npz", angles=angles, start_tips=tips, start_weights=weights,
            final_tips=last_tips, final_weights=last_weights, log=log,
            start_dose=start_dose.astype(np.float32), final_dose=last_dose.astype(np.float32),
            fmo_dose=fmo_dose.astype(np.float32), events=events,
        )  # fmt: skip
    return summary


def beamlet_stop(budget: float, iterations: int | None) -> tuple[float, int | None]:
    """Return the conventional DAO's ``(seconds, iterations)``: a cap lifts the wall clock."""
    return (budget, None) if iterations is None else (np.inf, iterations)


def tail_drop(losses: np.ndarray, fraction: float = 0.2) -> float:
    """Return the relative fall of the best loss so far over the run's last ``fraction``."""
    before = float(np.min(losses[: max(1, round((1.0 - fraction) * len(losses)))]))
    return (before - float(np.min(losses))) / before


def leaf_record(layers: list[tuple[float, float]]) -> dict:
    """Return the summary's leaf model: scalars for the single MLC, per layer if stacked."""
    if len(layers) == 1:
        return {"dlg": layers[0][0], "transmission": layers[0][1]}
    return {"dlg": [d for d, _ in layers], "transmission": [t for _, t in layers]}


def run_beamlet_dao(ctx, args, name, angles, tips, weights, projection, extra) -> dict:
    """Run the conventional route: DAO on a beamlet Dij, MC recalculation, MC weights.

    On the machine of ``--machine`` (``mlc`` or ``y``: tracking jaws then shadow rows in
    the beamlet model and collimate the MC recalculation; ``dual``: ``StackedBeamletPlan``
    with each layer's calibration); writes
    ``results/<setting><tag>_beamlet_dlg.*`` (``_beamlet`` with ideal leaves).
    """
    case, machine = ctx["case"], ctx["machine"]
    fmo_dose = extra.pop("_fmo_dose", np.zeros(0))
    dij_angles = np.unique(angles)
    t0 = time.perf_counter()
    layout = fmo.beamlet_layout(case, dij_angles, margin=args.dao_margin)
    source = fmo.beamlet_source(case, ctx["xs"], ctx["spectrum"], dij_angles, layout)
    mode = args.dij_truncation_mode
    dij, t_dij = fmo.beamlet_dij(ctx["engine"], source, args.dao_histories, seed=args.seed + 3,
                                 truncation_mode=mode)  # fmt: skip
    t_build = time.perf_counter() - t0 - t_dij
    print(f"  beamlet Dij: {len(layout)} beamlets on {len(dij_angles)} angles, "
          f"{args.dao_histories:,} histories each, {mode} truncation: {t_dij:.1f} s "
          f"({dij.nnz:,} nnz)", flush=True)  # fmt: skip
    dij_nnz = dij.nnz
    stacked = len(machine.layers) > 1
    layers = [(0.0, 0.0)] * len(machine.layers)  # each layer's (dlg, transmission)
    field, t_field = None, 0.0
    if args.leaf_model == "dlg":
        with open(calibration_path(machine.name)) as f:
            calibration = json.load(f)
        layers = [(c["dlg"], c["transmission"]) for c in calibration.get("layers", [calibration])]
        t1 = time.perf_counter()
        columns = fmo.row_field_dij if machine.jaws else fmo.field_dij
        field = columns(ctx["engine"], case, ctx["xs"], ctx["spectrum"], dij_angles,
                        args.field_histories, seed=args.seed + 6, truncation_mode=mode)  # fmt: skip
        t_field = time.perf_counter() - t1
        shown = ", ".join(f"DLG {10 * d:.2f} mm, transmission {100 * t:.2f} %" for d, t in layers)
        print(f"  leaf model: {shown}; open-field columns {t_field:.1f} s", flush=True)
    device = ctx["engine"].device if args.beamlet_device else None
    t1 = time.perf_counter()
    if stacked:
        plan = StackedBeamletPlan(case, dij, layout, dij_angles, angles, field=field,
                                  layers=layers, machine=machine, device=device)  # fmt: skip
    else:
        ((dlg, transmission),) = layers
        plan = BeamletPlan(case, dij, layout, dij_angles, angles, field=field, dlg=dlg,
                           transmission=transmission, machine=machine, device=device)  # fmt: skip
    t_upload = time.perf_counter() - t1
    if device is not None:
        print(f"  Dij on {device}: {t_upload:.1f} s", flush=True)
    plan.set_tips(tips)
    start = metrics(case, plan.dose(weights))
    report("start (beamlet model)", start)
    if device is not None:  # as the MC arm's device loop
        projection = device_projection(projection, device)
    projection.state = None
    budget, cap = beamlet_stop(args.beamlet_budget, args.beamlet_iterations)
    rate = arc_rate(machine, angles, projection)
    final_tips, final_weights, log = optimize(
        plan, tips, weights, budget, lambda k: (0, 0), args.lr, projection,
        log_every=100, keep_best=True, max_iterations=cap, rate=rate,
    )  # fmt: skip
    plan.set_tips(final_tips)
    x, transmitted = plan.fluence(final_weights), plan.transmitted(final_weights)
    in_sample = metrics(case, plan.dose(final_weights))
    report("after beamlet DAO (in-sample)", in_sample)
    del plan, dij
    # the same apertures on an independent beamlet Dij: the beamlet model's own verdict
    check, _ = fmo.beamlet_dij(ctx["engine"], source, args.dao_histories, seed=EVAL_SEED,
                               truncation_mode=mode)  # fmt: skip
    beamlet_dose = (check @ x + transmitted).reshape(case.grid.shape)
    del check
    out_of_sample = metrics(case, beamlet_dose)
    report("after beamlet DAO (out-of-sample)", out_of_sample)
    mc = SegmentPlan(ctx["engine"], ctx["xs"], ctx["spectrum"], case, angles, final_tips,
                     seed=args.seed + 4, machine=machine)  # fmt: skip
    final_dose, final, t_eval = evaluate(mc, final_tips, final_weights, args.evaluate)
    report("MC recalculation", final)
    t1 = time.perf_counter()
    mc.seed = args.seed + 5
    swo_weights, res = segment_weights(mc, final_tips, final_weights, args.swo_histories)
    t_swo = time.perf_counter() - t1
    swo_dose, swo, _ = evaluate(mc, final_tips, swo_weights, args.evaluate)
    report(f"MC segment weights ({res.nit} it, {t_swo:.0f} s)", swo)
    print(f"  {len(log)} iterations, median step {np.median(log[:, 3:].sum(axis=1)):.3f} s; "
          f"beamlet loss fell {100 * tail_drop(log[:, 0]):.2f} % over the last fifth",
          flush=True)  # fmt: skip
    summary = {"setting": name, "segments": len(angles), "beamlets": len(layout),
               "leaf_model": args.leaf_model, **leaf_record(layers),
               "field_columns": t_field, "dij": t_dij, "beamlet_build": t_build,
               "beamlet_device": args.beamlet_device, "dij_upload": t_upload,
               "dij_histories": args.dao_histories, "dij_nnz": int(dij_nnz),
               "dij_truncation_mode": mode, "dij_margin": args.dao_margin, "start_beamlets": start,
               "final_in_sample": in_sample, "final_out_of_sample": out_of_sample,
               "final": final, "swo": swo, "segment_weights": t_swo, "iterations": len(log),
               "dao_wall": float(log[:, 3:].sum()), "evaluation": t_eval,
               "beamlet_budget": args.beamlet_budget, "iteration_cap": args.beamlet_iterations,
               "tail_drop": tail_drop(log[:, 0]),
               "max_travel_iso": LeafProjection.max_travel(final_tips) / TO_MID,
               "machine": machine.name, "field": args.field, "air_margin": ctx["air_margin"],
               "seed": args.seed, **rate_record(rate), **collimator_record(),
               **objective_record(), **extra}  # fmt: skip
    RESULTS.mkdir(parents=True, exist_ok=True)
    suffix = "_beamlet" if args.leaf_model == "ideal" else "_beamlet_dlg"
    out = f"{name}{args.tag}{suffix}"
    with open(RESULTS / f"{out}.json", "w") as f:
        json.dump(summary, f, indent=1)
    np.savez_compressed(
        RESULTS / f"{out}.npz", angles=angles, start_tips=tips, start_weights=weights,
        final_tips=final_tips, final_weights=final_weights, swo_tips=final_tips,
        swo_weights=swo_weights, log=log, beamlet_dose=beamlet_dose.astype(np.float32),
        final_dose=final_dose.astype(np.float32), swo_dose=swo_dose.astype(np.float32),
        fmo_dose=fmo_dose.astype(np.float32),
    )  # fmt: skip
    return summary


def run_hybrid(ctx, args, name) -> dict:
    """MC DAO from the conventional DLG plan (before its MC segment weights, which overfit).

    The conventional plan is already leaf-speed feasible, so the MC DAO starts from its
    tips and weights as they are, with no MC segment weights first.
    """
    source = args.refine_from or f"{name}_beamlet_dlg"
    with open(RESULTS / f"{source}.json") as f:
        check_collimator_field(json.load(f))
    with np.load(RESULTS / f"{source}.npz") as warm:
        angles, tips = warm["angles"], warm["final_tips"]
        weights = warm["final_weights"]
    delta = None if name == "imrt" else control_points(args, ctx["machine"])[2]
    projection = LeafProjection(len(angles), delta, limit=ctx["machine"].limit)
    print(f"  MC DAO from {source}: lr {args.lr}, weight lr "
          f"{args.weight_lr}, forward {args.forward:,} -> {args.forward_max:,}",
          flush=True)  # fmt: skip
    return run_dao(ctx, args, name, angles, tips, weights, projection,
                   {"warm_start": source},
                   out=name + args.tag if args.refine_from else f"{name}_hybrid{args.tag}",
                   swo=False)  # fmt: skip


def imrt(ctx, args):
    """Start of setting 1: FMO on 9 beams, Siochi step-and-shoot."""
    angles = np.arange(0.0, 360.0, 40.0)
    maps, layout, check, times, fmo_dose = run_fmo(ctx, args, angles)
    t0 = time.perf_counter()
    shapes, weights = sequencing.imrt(maps, levels=args.levels)
    delivered = np.stack([np.tensordot(w, s, 1) for s, w in zip(shapes, weights, strict=True)])
    tips, seg_angles, split = [], [], 0
    for b, s in enumerate(shapes):
        t, _, n_split = sequencing.shapes_to_tips(s)
        tips.append(t), seg_angles.extend([angles[b]] * len(s))
        split += n_split
    tips, weights = np.concatenate(tips), np.concatenate(weights)
    t_seq = time.perf_counter() - t0
    print(f"  Siochi ({args.levels} levels): {len(weights)} segments "
          f"({', '.join(str(len(s)) for s in shapes)} per beam), {split} split rows, "
          f"{t_seq:.2f} s", flush=True)  # fmt: skip
    seq_beamlets = sequenced_on_beamlets(ctx["case"], check, layout, delivered)
    report("sequenced (beamlet model)", seq_beamlets)
    del check
    extra = {"fmo": times, "sequencing": t_seq, "split_rows": split, "_fmo_dose": fmo_dose,
             "sequenced_beamlets": seq_beamlets}  # fmt: skip
    return np.asarray(seg_angles), tips, weights, LeafProjection(len(weights), None), extra


def control_points(args, machine=MACHINES["mlc"]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """FMO sector centres, control points, and the leaf travel limit per control point."""
    sectors = np.arange(0.0, 360.0, args.fmo_spacing) + 0.5 * args.fmo_spacing
    cps = np.arange(0.0, 360.0, args.cp_spacing) + 0.5 * args.cp_spacing
    delta = args.leaf_speed * args.cp_spacing * machine.to_mid if args.leaf_speed > 0 else None
    return sectors, cps, delta


def vmat(ctx, args):
    """Start of setting 2: FMO per sector, Siochi arc sequencing, projected on the limit."""
    sectors, cps, delta = control_points(args)
    per_sector = round(args.fmo_spacing / args.cp_spacing)
    maps, layout, check, times, fmo_dose = run_fmo(ctx, args, sectors)
    t0 = time.perf_counter()
    shapes, weights = sequencing.arc(maps, per_sector, levels=args.levels)
    delivered = np.tensordot(weights.reshape(-1, per_sector)[..., None, None]
                             * shapes.reshape(-1, per_sector, *shapes.shape[1:]),
                             np.ones(per_sector), axes=([1], [0]))  # fmt: skip
    tips, is_open, split = sequencing.shapes_to_tips(shapes)
    seq_beamlets = sequenced_on_beamlets(ctx["case"], check, layout, delivered)
    del check
    unprojected = tips.copy()
    projection = LeafProjection(len(cps), delta)
    sequenced = projection.max_travel(tips) / TO_MID
    # closed pairs absorb the travel limit: cheap to move, the apertures barely change
    tips = projection(tips, np.where(is_open, 1.0, 1e-3)[..., None].repeat(2, axis=-1))
    projection.state = None
    t_seq = time.perf_counter() - t0
    limit = "none" if delta is None else f"{delta[0] / TO_MID:.2f}"
    print(f"  Siochi arc: {len(weights)} apertures, {split} split rows; max leaf travel "
          f"{sequenced:.2f} cm per control point before projection, limit {limit}; "
          f"{t_seq:.2f} s", flush=True)  # fmt: skip
    report("sequenced (beamlet model)", seq_beamlets)
    plan = SegmentPlan(ctx["engine"], ctx["xs"], ctx["spectrum"], ctx["case"], cps, unprojected,
                       machine=ctx["machine"])  # fmt: skip
    _, seq_mc, _ = evaluate(plan, unprojected, weights, args.evaluate)
    report("sequenced, unprojected (MC)", seq_mc)
    extra = {"fmo": times, "sequencing": t_seq, "split_rows": split, "_fmo_dose": fmo_dose,
             "sequenced_max_travel_iso": sequenced, "sequenced_beamlets": seq_beamlets,
             "sequenced_unprojected_mc": seq_mc}  # fmt: skip
    return cps, tips, weights, projection, extra


def arc(ctx, args):
    """Start of setting 3: the beam's-eye-view start (target minus core) on the limit."""
    case, machine = ctx["case"], ctx["machine"]
    _, cps, delta = control_points(args, machine)
    projection = LeafProjection(len(cps), delta, limit=machine.limit)
    tips = projection(machine.from_rows(avoiding_tips(case, cps)))
    projection.state = None
    plan = SegmentPlan(ctx["engine"], ctx["xs"], ctx["spectrum"], case, cps, tips, seed=args.seed,
                       machine=machine)  # fmt: skip
    unit = plan.dose(np.ones(len(cps)), 200_000)
    weights = np.full(len(cps), case.prescription / unit[case.structures[case.target]].mean())
    return cps, tips, weights, projection, {}


def arc_closed(ctx, args):
    """Start the end-to-end arc from closed leaves (PyDoseRT's start), shut on the axis.

    The weights stay the beam's-eye-view start's: the update is multiplicative, so a zero
    weight never moves, and the tip gradient scales with the weight.
    """
    cps, tips, weights, projection, extra = arc(ctx, args)
    return cps, np.zeros_like(tips), weights, projection, {**extra, "start": "closed"}


def make_parser() -> argparse.ArgumentParser:
    """Return the study's command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("settings", nargs="+", choices=("imrt", "vmat", "arc", "arc_closed"))
    parser.add_argument("--fmo-histories", type=int, default=2000, help="per beamlet")
    parser.add_argument("--fmo-iterations", type=int, default=500)
    parser.add_argument("--levels", type=int, default=5, help="Siochi stratification levels")
    parser.add_argument("--fmo-spacing", type=float, default=12.0, help="VMAT sector (deg)")
    parser.add_argument("--cp-spacing", type=float, default=4.0, help="control points (deg)")
    parser.add_argument("--leaf-speed", type=float, default=2.5 / 4.8,
                        help="cm at the isocentre per degree (2.5 cm/s at 4.8 deg/s); "
                             "0: none")  # fmt: skip
    parser.add_argument("--swo-histories", type=int, default=500_000,
                        help="per segment, for the MC segment-weight optimization")  # fmt: skip
    parser.add_argument("--budget", type=float, default=300.0, help="DAO seconds")
    parser.add_argument("--forward", type=int, default=100_000)
    parser.add_argument("--forward-max", type=int, default=2_000_000)
    parser.add_argument("--growth", type=float, default=1.03)
    parser.add_argument("--per-edge", type=int, default=500)
    parser.add_argument("--lr", type=float, default=0.03, help="Adam step on tips (mid-plane cm)")
    parser.add_argument("--lr-start", type=float, default=None,
                        help="MC DAO first step, relaxing to --lr (default: constant)")  # fmt: skip
    parser.add_argument("--lr-decay", type=float, default=50.0,
                        help="iterations over which --lr-start relaxes (e-folding)")  # fmt: skip
    parser.add_argument("--schedule", choices=("geometric", "norm"), default="geometric",
                        help="MC DAO forward histories: grown by --growth per iteration, or "
                             "when the tip gradient fails the norm test")  # fmt: skip
    parser.add_argument("--theta", type=float, default=1.0, help="norm test tolerance")
    parser.add_argument("--iterations", type=int, default=None,
                        help="MC DAO iteration cap (the budget still applies)")  # fmt: skip
    parser.add_argument(
        "--backtrack",
        action="store_true",
        help="MC DAO: line search on the iteration's own (correlated) seed",
    )
    parser.add_argument("--grow-step", type=float, default=1.2,
                        help="line search: step scale growth after a full step")  # fmt: skip
    parser.add_argument("--max-scale", type=float, default=10.0,
                        help="line search: largest step scale (times --lr)")  # fmt: skip
    parser.add_argument("--weight-hold", type=int, default=0,
                        help="MC DAO iterations with the segment weights held")  # fmt: skip
    parser.add_argument(
        "--stationary",
        action="store_true",
        help="halve each block's step when a Pflug-type test finds it "
        "stationary; average the iterates from the first tips detection",
    )
    parser.add_argument(
        "--stationary-window", type=int, default=30, help="steps the stationarity test sums over"
    )
    parser.add_argument(
        "--stationary-factor", type=float, default=0.5, help="step factor at each detection"
    )
    parser.add_argument(
        "--aperture-sampling",
        type=float,
        default=None,
        help="defensive uniform share of the MC DAO's aperture importance "
        "sampling (rescoring stays uniform); default off",
    )
    parser.add_argument(
        "--aperture-margin",
        type=float,
        default=None,
        help="mid-plane cm around the leaf openings (default: the engine's)",
    )
    parser.add_argument("--tag", default="", help="suffix of the MC DAO's results files")
    parser.add_argument("--evaluate", type=int, default=1_000_000, help="histories per segment")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument(
        "--dao",
        choices=("mc", "beamlet", "both", "hybrid"),
        default="mc",
        help="MC DAO, the conventional beamlet-Dij DAO, both from one start, or the MC "
        "DAO warm-started from the conventional DLG plan (results/<setting>_hybrid.*)",
    )
    parser.add_argument("--weight-lr", type=float, default=0.05,
                        help="relative Adam step on the segment weights")  # fmt: skip
    parser.add_argument("--weight-lr-follows", action="store_true",
                        help="MC DAO: weight step times lr(k) / lr(1)")  # fmt: skip
    parser.add_argument("--movement-log", action="store_true",
                        help="MC DAO: log the iterates' smoothed movement")  # fmt: skip
    parser.add_argument("--snapshot-every", type=int, default=0,
                        help="MC DAO: save the iterate and its EMA every this many")  # fmt: skip
    parser.add_argument(
        "--dao-histories",
        type=int,
        default=20_000,
        help="per beamlet, for the conventional DAO's Dij",
    )
    parser.add_argument(
        "--dij-truncation-mode",
        choices=("hard", "stochastic"),
        default="hard",
        help="run_dij's truncation_mode for every Dij of the conventional DAO (beamlet "
        "columns, open-field columns, out-of-sample check) at the default threshold: "
        "hard (the engine's default) or stochastic (Russian roulette on the tail)",
    )
    parser.add_argument(
        "--dao-margin",
        type=float,
        default=1.0,
        help="cm around the target's beam's-eye view covered by beamlets",
    )
    parser.add_argument(
        "--leaf-model",
        choices=("dlg", "ideal"),
        default="dlg",
        help="conventional DAO's MLC: commissioned leaf gap and transmission "
        "(calibrate_mlc.py; results/<setting>_beamlet_dlg.*) or ideal "
        "leaves (results/<setting>_beamlet.*)",
    )
    parser.add_argument(
        "--field-histories",
        type=int,
        default=1_000_000,
        help="per angle, for the open-field (transmission) columns",
    )
    parser.add_argument("--beamlet-budget", type=float, default=600.0,
                        help="conventional DAO seconds (after its Dij)")  # fmt: skip
    parser.add_argument("--beamlet-iterations", type=int, default=None,
                        help="conventional DAO iterations, replacing its budget")  # fmt: skip
    parser.add_argument("--beamlet-device", action="store_true",
                        help="conventional DAO's Dij, objective and projection on GPU")  # fmt: skip
    parser.add_argument("--score-coarsen", type=int, default=1,
                        help="dose and objective on voxels this many times larger")  # fmt: skip
    parser.add_argument("--ct-coarsen", type=int, default=1,
                        help="transport and objective on voxels this much larger")  # fmt: skip
    parser.add_argument("--ecut", type=float, default=None,
                        help="optimizer ECUT (MeV); re-scoring keeps the default")  # fmt: skip
    parser.add_argument("--dose-steps", type=int, default=None,
                        help="carry the doses by edge steps: histories per column")  # fmt: skip
    parser.add_argument("--dose-refresh", type=int, default=0,
                        help="a full forward run every this many iterations; 0: once")  # fmt: skip
    parser.add_argument("--device-loop", action="store_true",
                        help="doses, objective, projection on the GPU (with steps)")  # fmt: skip
    parser.add_argument(
        "--dose-model",
        choices=("carried", "split"),
        default="carried",
        help="MC DAO segment doses: carried by Monte Carlo (a full run, then dose steps; "
        "the default) or split (split_dose.py): fully open beamlets from a beamlet Dij "
        "built once, the rest of each segment simulated afresh every iteration; needs "
        "--device-loop, excludes --dose-steps",
    )
    parser.add_argument(
        "--split-histories",
        type=float,
        default=500.0,
        help="split model: remainder histories per cm^2 of field at the isocentre, per "
        "iteration (uniform per unit area over the pieces)",
    )
    parser.add_argument(
        "--split-dij-histories",
        type=int,
        default=None,
        help="split model: histories per beamlet of its Dij (default --dao-histories)",
    )
    parser.add_argument(
        "--split-truncation",
        choices=("stochastic", "none"),
        default="stochastic",
        help="split model's Dij: stochastic truncation at the default threshold, or none",
    )
    parser.add_argument(
        "--split-guard",
        type=float,
        default=None,
        help="split model: mid-plane cm a bixel counted open clears each tip by "
        "(default: the tangent bound of split_dose.default_guard)",
    )
    parser.add_argument("--dose-filter", default=None,
                        help="objective dose filter: gauss:<sigma cm> or sg:<window>")  # fmt: skip
    parser.add_argument("--edge-divisor", type=int, default=200,
                        help="histories per edge: forward's divided by this")  # fmt: skip
    parser.add_argument("--refine-from", default=None,
                        help="MC DAO warm-started from results/<name>.npz")  # fmt: skip
    parser.add_argument("--dose-average", type=float, default=None,
                        help="objective at an exponentially averaged dose: its decay")  # fmt: skip
    parser.add_argument("--machine", choices=tuple(MACHINES), default="mlc",
                        help="mlc alone, xy or y tracking jaws, or a dual-layer MLC")  # fmt: skip
    parser.add_argument("--field", type=float, default=0.0,
                        help="magnetic flux density along the gantry axis (T)")  # fmt: skip
    parser.add_argument("--air-margin", type=float, default=None,
                        help="cm of air around the body (default 3 with a field)")  # fmt: skip
    return parser


def setup(args: argparse.Namespace) -> dict:
    """Load TG119 and build the engine: the context the stages share."""
    if HEAD != "standard" and args.machine not in ("mlc", "y"):
        raise SystemExit(f"the {HEAD} head has the single MLC, with (y) or without diaphragms")
    air_margin = args.air_margin if args.air_margin is not None else (3.0 if args.field else 0.0)

    from pyradmc.backends.warp.engine import WarpEngine
    from pyradmc.data.tabulated.build import download_library
    from pyradmc.data.tabulated.precompile import compile_materials
    from pyradmc.data.tabulated.source import TabulatedCrossSections
    from pyradmc.geometry.field import MagneticField

    t0 = time.perf_counter()
    case = load_case(air_margin=air_margin)
    data = compile_materials(
        download_library("epdl").read_text(encoding="latin-1"),
        download_library("eedl").read_text(encoding="latin-1"),
        e_max=xs_energy_limit(),
        **({} if args.ecut is None else {"ecut": args.ecut}),
    )
    if args.ct_coarsen > 1:
        case = coarsen_ct(case, args.ct_coarsen)
    case = replace(case, ecut=args.ecut)
    xs = TabulatedCrossSections(data, geometry_densities=case.grid.max_density_by_material())
    field = MagneticField.uniform((0.0, 0.0, args.field)) if args.field else None
    engine = WarpEngine(grid=case.grid, cross_sections=xs, device="cuda:0", magnetic_field=field)
    if args.score_coarsen > 1:
        case = coarsen_case(case, args.score_coarsen)
    ctx = {"case": case, "xs": xs, "engine": engine, "spectrum": beam_spectrum(),
           "machine": MACHINES[args.machine], "air_margin": air_margin}  # fmt: skip
    print(f"TG119 on {case.grid.shape} voxels of {case.grid.spacing} cm, setup "
          f"{time.perf_counter() - t0:.1f} s", flush=True)  # fmt: skip
    return ctx


def main() -> None:
    """Set up TG119 and run the requested settings."""
    parser = make_parser()
    args = parser.parse_args()
    if args.machine not in ("mlc", "y", "dual") and args.dao not in ("mc", "hybrid"):
        parser.error("the conventional arm models the single MLC (with or without y jaws) "
                     "or the stacked layers")  # fmt: skip
    end_to_end = args.dao in ("mc", "beamlet") and set(args.settings) <= {"arc", "arc_closed"}
    if args.machine == "dual" and not end_to_end:
        parser.error("the dual-layer machine runs the end-to-end arc only (no row-wise sequencing)")
    if args.score_coarsen > 1 and args.dao != "mc":
        parser.error("--score-coarsen is for the MC DAO only")
    if args.dose_model == "split":
        if not args.device_loop or args.dose_steps is not None:
            parser.error("--dose-model split runs on --device-loop, without --dose-steps")
        if args.machine not in ("mlc", "y") or args.dao not in ("mc", "hybrid"):
            parser.error("--dose-model split is for the MC DAO on the single MLC (mlc, y)")
        if args.backtrack or args.dose_average is not None or args.dose_filter:
            parser.error("--dose-model split takes no line search, dose average or filter")
    ctx = setup(args)
    for name in args.settings:
        print(f"-- {name} --", flush=True)
        if args.dao == "hybrid" or args.refine_from:
            run_hybrid(ctx, args, name)
            continue
        starts = {"imrt": imrt, "vmat": vmat, "arc": arc, "arc_closed": arc_closed}
        angles, tips, weights, projection, extra = starts[name](ctx, args)
        RESULTS.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(RESULTS / f"{name}_start.npz", angles=angles, tips=tips,
                            weights=weights)  # fmt: skip
        if args.dao in ("beamlet", "both"):
            print("  conventional: beamlet DAO", flush=True)
            run_beamlet_dao(ctx, args, name, angles, tips, weights, projection, dict(extra))
        if args.dao in ("mc", "both"):
            print("  MC DAO", flush=True)
            run_dao(ctx, args, name, angles, tips, weights, projection, dict(extra),
                    out=name + args.tag)  # fmt: skip


if __name__ == "__main__":
    main()
