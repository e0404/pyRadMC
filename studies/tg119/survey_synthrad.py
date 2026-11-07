"""Survey the SynthRAD thorax patients for the study's machine and objectives.

Per patient, on the full matRad grid: the target (as ``load_synthrad`` builds it), its
volume, its beam's-eye-view extent over a full arc at the isocentre plane (divergent, every
4 deg, isocentre at the target's centre of mass) as widths and as half-extents about the
isocentre, the field ``case.field_size`` gives it, the fractions of it below -500 HU and
-700 HU (about 0.5 and 0.3 g/cm3) and inside the lungs, and which organs of
``SYNTHRAD_OBJECTIVES`` exist. Writes ``results/synthrad_survey.csv`` and prints the
patients whose field fits ``DEFAULT_FIELD``, lung-like first. ``--fields`` prints the
``SYNTHRAD_FIELDS`` entries of the lung-like patients instead (``LUNG_LIKE``).

    python survey_synthrad.py [--workers 4] [--fields]
"""

from __future__ import annotations

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from case import (
    DEFAULT_FIELD,
    FIELD_MARGIN,
    SAD,
    SYNTHRAD_NAME,
    SYNTHRAD_ROOT,
    _read_synthrad,
    beam_axes,
    field_size,
)

RESULTS_ROOT = Path(__file__).parent / "results"
ANGLES = np.arange(0.0, 360.0, 4.0)
ORGANS = ("SpinalCord", "Esophagus", "Heart", "Lungs")
LUNG_LIKE = {"target_cc": 20.0, "in_lung": 0.4}  # minima, with every organ of ORGANS
COLUMNS = ["case", "target_cc", "bev_u_cm", "bev_v_cm", "half_u_cm", "half_v_cm", "field_u_cm",
           "field_v_cm", "below_m500", "below_m700", "in_lung", "organs", "error"]  # fmt: skip


def survey(name: str) -> dict:
    """Return the survey row of one patient (an ``error`` row if it cannot be read)."""
    try:
        hu, masks, resolution = _read_synthrad(name)
    except Exception as error:  # one unreadable patient must not stop the survey
        return {"case": name, "error": f"{type(error).__name__}: {error}"}
    target = masks["Target"].transpose(1, 0, 2)  # matRad (y, x, z) -> engine (x, y, z)
    index = np.argwhere(target)
    if not len(index):
        return {"case": name, "error": "no target"}
    centres = (index + 0.5) * np.asarray(resolution)
    rel = centres - centres.mean(axis=0)
    width_u = half_u = 0.0
    for angle in ANGLES:
        u, _, w = beam_axes(angle)
        scale = SAD / (SAD + rel @ w)  # to the isocentre plane, through the focal spot
        bev_u = rel @ u * scale
        width_u = max(width_u, float(bev_u.max() - bev_u.min()))
        half_u = max(half_u, float(np.abs(bev_u).max()))
    # v is the gantry axis: its divergent extent peaks where the target is nearest the source
    reach = np.linalg.norm(rel[:, :2], axis=1)
    bev_v = rel[:, 2] * SAD / (SAD - reach)
    half_u += 0.5 * resolution[0]
    half_v = float(np.abs(bev_v).max()) + 0.5 * resolution[2]
    field_u, field_v = field_size(half_u, half_v)
    target_hu = hu.transpose(1, 0, 2)[target]
    lungs = masks.get("Lungs")
    in_lung = float(lungs.transpose(1, 0, 2)[target].mean()) if lungs is not None else 0.0
    voxel_cc = float(np.prod(resolution))
    return {
        "case": name,
        "target_cc": round(len(index) * voxel_cc, 1),
        "bev_u_cm": round(width_u + resolution[0], 2),
        "bev_v_cm": round(float(bev_v.max() - bev_v.min()) + resolution[2], 2),
        "half_u_cm": round(half_u, 2),
        "half_v_cm": round(half_v, 2),
        "field_u_cm": field_u,
        "field_v_cm": field_v,
        "below_m500": round(float((target_hu < -500).mean()), 3),
        "below_m700": round(float((target_hu < -700).mean()), 3),
        "in_lung": round(in_lung, 3),
        "organs": " ".join(o for o in ORGANS if o in masks and masks[o].any()),
        "error": "",
    }


def lung_like(row: dict) -> bool:
    """Return whether a patient is readable, ``LUNG_LIKE`` and has every organ of ``ORGANS``."""
    return (not row["error"] and row["target_cc"] >= LUNG_LIKE["target_cc"]
            and row["in_lung"] >= LUNG_LIKE["in_lung"]
            and set(ORGANS) <= set(row["organs"].split()))  # fmt: skip


def main() -> None:
    """Survey every thorax patient, write the table and list those that fit."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--fields", action="store_true",
                        help="print SYNTHRAD_FIELDS entries of the lung-like patients")  # fmt: skip
    args = parser.parse_args()
    names = sorted(p.name for folder in ("1TH", "2TH") for p in (SYNTHRAD_ROOT / folder).iterdir()
                   if p.is_dir() and SYNTHRAD_NAME.fullmatch(p.name))  # fmt: skip
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(survey, names))
    out = RESULTS_ROOT / "synthrad_survey.csv"
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} patients -> {out}")
    if args.fields:
        print(f"# lung-like ({LUNG_LIKE}), field margin {FIELD_MARGIN} cm a side")
        for r in sorted(filter(lung_like, rows), key=lambda r: r["case"]):
            print(f'    "{r["case"]}": ({r["field_u_cm"]}, {r["field_v_cm"]}),  '
                  f'# {r["target_cc"]:.0f} cc')  # fmt: skip
        return
    for row in rows:
        if row["error"]:
            print(f"  {row['case']}: {row['error']}")
    fits = [r for r in rows if not r["error"] and r["field_u_cm"] <= DEFAULT_FIELD[0]
            and r["field_v_cm"] <= DEFAULT_FIELD[1]]  # fmt: skip
    print(f"{len(fits)} fit {DEFAULT_FIELD[0]:g} x {DEFAULT_FIELD[1]:g} cm "
          f"({FIELD_MARGIN} cm margin a side):")  # fmt: skip
    head = ("cc", 7), ("u", 6), ("v", 6), ("<-500", 6), ("<-700", 6), ("lung", 5)
    print(f"  {'case':8s} " + " ".join(f"{h:>{w}s}" for h, w in head) + "  organs")
    for r in sorted(fits, key=lambda r: -r["in_lung"]):
        print(
            f"  {r['case']:8s} {r['target_cc']:7.1f} {r['field_u_cm']:6.1f} {r['field_v_cm']:6.1f} "
            f"{r['below_m500']:6.3f} {r['below_m700']:6.3f} {r['in_lung']:5.2f}  {r['organs']}"
        )


if __name__ == "__main__":
    main()
