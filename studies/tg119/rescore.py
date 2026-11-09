"""Re-score the saved TG119 plans with the dose noise extrapolated away.

The objectives are quadratic in a noisy dose, so a loss scored at N histories per
segment is biased up by ~1/N. Each start and final plan of ``results/<setting>.npz`` is
scored on fresh seeds at 2M and 8M histories per segment and extrapolated,
``L_inf = (4 L_8M - L_2M) / 3``; the metrics and doses at 8M are added to the results
(``*_rescored`` in the JSON, ``*_dose_8M`` in the NPZ) for ``report.py``. ``--arm
beamlet`` / ``dlg`` re-scores the conventional baseline's ``results/<setting>_beamlet.*``
/ ``_beamlet_dlg.*`` instead: its MC recalculation (``final``) and MC segment weights
(``swo``); ``--arm hybrid`` the MC DAO warm-started from it (``_hybrid.*``, whose start
is the conventional ``final``).

``--check`` tests the 1/N model behind the extrapolation instead: it scores the
already re-scored stages once more at 32M on a fresh seed and records ``loss_32M``, the
32M loss the 2M/8M fit predicts, ``L_inf + (L_8M - L_inf) / 4``, and the independent
extrapolation ``(4 L_32M - L_8M) / 3`` (``*_dose_32M`` in the NPZ); ``loss`` is left
as it was::

    python studies/tg119/rescore.py imrt vmat arc [--arm beamlet|dlg|all]
    python studies/tg119/rescore.py imrt arc --arm all --stage final --check
"""

from __future__ import annotations

import argparse
import json

import numpy as np
from case import (
    MACHINES,
    beam_spectrum,
    check_collimator_field,
    check_objective_spec,
    load_case,
    xs_energy_limit,
)
from plan import SegmentPlan
from run import RESULTS, metrics

SEEDS = {2_000_000: 20_000_000, 8_000_000: 30_000_000}
CHECK = (32_000_000, 40_000_000)  # histories per segment, seed
STAGES = {
    "mc": ("", ("start", "final")),
    "beamlet": ("_beamlet", ("final", "swo")),
    "dlg": ("_beamlet_dlg", ("final", "swo")),
    "hybrid": ("_hybrid", ("final",)),
}


def main() -> None:
    """Re-score the requested settings in place."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("settings", nargs="+",
                        help="results names (imrt, vmat, arc, arc_closed, ...)")  # fmt: skip
    parser.add_argument("--arm", choices=(*STAGES, "all"), default="mc")
    parser.add_argument("--stage", choices=("start", "final", "swo"), help="only this stage")
    parser.add_argument("--check", action="store_true", help="add a 32M point (see above)")
    args = parser.parse_args()

    from pyradmc.backends.warp.engine import WarpEngine
    from pyradmc.data.tabulated.build import download_library
    from pyradmc.data.tabulated.precompile import compile_materials
    from pyradmc.data.tabulated.source import TabulatedCrossSections
    from pyradmc.geometry.field import MagneticField

    data = compile_materials(
        download_library("epdl").read_text(encoding="latin-1"),
        download_library("eedl").read_text(encoding="latin-1"),
        e_max=xs_energy_limit(),
    )
    setups = {}

    def setup(field: float, air_margin: float):
        """Case, cross sections and engine of a plan's field and grid, built once."""
        if (field, air_margin) not in setups:
            case = load_case(air_margin=air_margin)
            xs = TabulatedCrossSections(
                data, geometry_densities=case.grid.max_density_by_material()
            )
            magnetic = MagneticField.uniform((0.0, 0.0, field)) if field else None
            engine = WarpEngine(grid=case.grid, cross_sections=xs, device="cuda:0",
                                magnetic_field=magnetic, exterior_air=None)  # fmt: skip
            setups[field, air_margin] = (case, xs, engine)
        return setups[field, air_margin]

    spectrum = beam_spectrum()
    arms = tuple(STAGES) if args.arm == "all" else (args.arm,)
    for setting, arm in [(s, a) for s in args.settings for a in arms]:
        suffix, stages = STAGES[arm]
        name = setting + suffix
        saved = dict(np.load(RESULTS / f"{name}.npz"))
        with open(RESULTS / f"{name}.json") as f:
            info = json.load(f)
        check_collimator_field(info)
        check_objective_spec(info)
        case, xs, engine = setup(info.get("field", 0.0), info.get("air_margin", 0.0))
        machine = MACHINES[info.get("machine", "mlc")]
        for stage in [s for s in stages if args.stage in (None, s)]:
            if args.check:
                _check(engine, xs, spectrum, case, name, stage, saved, info, machine)
                continue
            tips, weights = saved[f"{stage}_tips"], saved[f"{stage}_weights"]
            plan = SegmentPlan(engine, xs, spectrum, case, saved["angles"], tips, machine=machine)
            losses = {}
            for n, seed in SEEDS.items():
                plan.seed = seed
                dose = plan.dose(weights, n)
                losses[n] = case.objective(dose)[0]
            m = metrics(case, dose)  # at 8M
            m["loss_2M"], m["loss_8M"] = losses[2_000_000], losses[8_000_000]
            m["loss"] = (4.0 * losses[8_000_000] - losses[2_000_000]) / 3.0
            info[f"{stage}_rescored"] = m
            saved[f"{stage}_dose_8M"] = dose.astype(np.float32)
            print(f"{name:12s} {stage:5s}: loss 2M {m['loss_2M']:9.0f}  8M {m['loss_8M']:9.0f}  "
                  f"-> {m['loss']:9.0f}   target D95 {m['target_D95']:5.1f} D10 "
                  f"{m['target_D10']:5.1f}   core D10 {m['core_D10']:5.1f}",
                  flush=True)  # fmt: skip
        with open(RESULTS / f"{name}.json", "w") as f:
            json.dump(info, f, indent=1)
        np.savez_compressed(RESULTS / f"{name}.npz", **saved)


def _check(engine, xs, spectrum, case, name: str, stage: str, saved, info, machine) -> None:
    """Score one re-scored stage at 32M and compare with its 2M/8M extrapolation."""
    m = info[f"{stage}_rescored"]
    plan = SegmentPlan(engine, xs, spectrum, case, saved["angles"], saved[f"{stage}_tips"],
                       machine=machine)  # fmt: skip
    n, plan.seed = CHECK
    dose = plan.dose(saved[f"{stage}_weights"], n)
    m["loss_32M"] = case.objective(dose)[0]
    m["loss_32M_predicted"] = m["loss"] + 0.25 * (m["loss_8M"] - m["loss"])
    m["loss_8M_32M"] = (4.0 * m["loss_32M"] - m["loss_8M"]) / 3.0
    m["metrics_32M"] = metrics(case, dose)
    saved[f"{stage}_dose_32M"] = dose.astype(np.float32)
    print(f"{name:12s} {stage:5s}: 2M {m['loss_2M']:8.0f}  8M {m['loss_8M']:8.0f}  32M "
          f"{m['loss_32M']:8.0f} (2M/8M fit predicts {m['loss_32M_predicted']:8.0f})   "
          f"extrapolated 2M/8M {m['loss']:8.0f}  8M/32M {m['loss_8M_32M']:8.0f}",
          flush=True)  # fmt: skip


if __name__ == "__main__":
    main()
