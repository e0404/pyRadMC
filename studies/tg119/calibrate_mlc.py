"""Commission the conventional beamlet model's MLC: leaf transmission and leaf gap.

The baseline's fluence model (``beamlet_dao.py``) shifts every tip outward by half a
dosimetric leaf gap (DLG) and passes a fraction ``T`` of the open fluence under the
leaves. Both are measured on the study's own MC machine, as a clinic commissions a
planning system: a 6 MV gantry-0 beam on a water box, isocentre at 10 cm depth, dose
integrated over the 1 cm slab at the isocentre's depth (the whole plane, so lateral
scatter integrates out).

- ``T``: every pair covering the field (both tips at the far side), over the open field.
- DLG: centred slits of width ``d`` across all pairs (the static equivalent of LoSasso's
  sweeping gap); the integral is ``T S_open + (1 - T) c (d + DLG)``, so a line through
  ``S(d) - T S_open`` gives ``DLG = intercept / slope``. Off-axis slits check how far a
  single DLG holds across the field.

The stacked layers (``--machine dual``) are measured one layer at a time, the other
parked open, as ``StackedBeamletPlan`` composes them; both layers shut checks that their
transmissions multiply. ``TG119_HEAD`` picks the head; its box turns with the leaves.
Writes ``case.calibration_path(machine)``, which ``run.py --leaf-model dlg`` reads::

    python studies/tg119/calibrate_mlc.py [--machine dual]
"""

from __future__ import annotations

import argparse
import json
from types import SimpleNamespace

import numpy as np
import scipy.sparse as sp
from case import (
    COLLIMATOR,
    FIELD_U,
    FIELD_V,
    HEAD,
    MACHINES,
    calibration_path,
    make_fan,
    make_stack,
)

from pyradmc.adapters.ct import grid_from_hu
from pyradmc.geometry.segments import SegmentedFanSource

BOX = (30.0, 20.0, 16.0)  # cm: leaf travel (x, z if the head is turned), depth (y), across
SPACING = (0.25, 0.5, 0.5)
DEPTH = 10.0
SLITS = (0.2, 0.4, 0.6, 1.0, 1.4, 2.0)  # cm at the isocentre, centred
OFF_AXIS = ((-3.0, 1.0), (3.0, 1.0), (-5.0, 1.0), (5.0, 1.0))  # (centre, width) cm


def layer_segments(machine, layer: int | None) -> dict[str, np.ndarray]:
    """Return the measured apertures, ``(n_pairs, 2)`` mid-plane each, of one layer.

    ``layer`` (an index into ``machine.layers``) takes the apertures, every other layer
    parked open; ``None`` moves every layer together.
    """
    limit, scale = machine.limit / machine.to_mid, machine.to_mid
    start = np.cumsum([0] + [lay.n_pairs for lay in machine.layers])
    moving = np.ones(machine.n_pairs, dtype=bool)
    if layer is not None:
        moving[:] = False
        moving[start[layer] : start[layer + 1]] = True

    def pair(lo: float, hi: float) -> np.ndarray:
        iso = np.where(moving[:, None], [lo, hi], np.stack([-limit, limit], axis=1))
        return iso * scale[:, None]

    top = limit.max()
    segments = {"open": pair(-top, top), "covered": pair(top, top)}
    segments |= {f"slit {d}": pair(-0.5 * d, 0.5 * d) for d in SLITS}
    segments |= {f"slit {d} at {u}": pair(u - 0.5 * d, u + 0.5 * d) for u, d in OFF_AXIS}
    return segments


def fit(s: dict[str, float], c: dict[str, float], label: str) -> dict:
    """Fit T and the DLG to the slab integrals ``s`` (central-axis doses ``c``) and print them."""
    t = s["covered"] / s["open"]
    widths = np.array(SLITS)
    net = np.array([s[f"slit {d}"] for d in SLITS]) - t * s["open"]
    slope, intercept = np.polyfit(widths, net, 1)
    dlg = intercept / slope
    residual = net - (slope * widths + intercept)
    print(f"{label}: transmission T = {t:.4f} (plane integral), "
          f"{c['covered'] / c['open']:.4f} (central axis)")  # fmt: skip
    print(f"{label}: DLG = {10 * dlg:.2f} mm at the isocentre; slit fit residuals "
          f"{np.round(100 * residual / net, 2)} %")  # fmt: skip
    print(f"{label}: open field per unit width {s['open'] / FIELD_U:.4g} vs slit slope "
          f"{slope / (1 - t):.4g}")  # fmt: skip
    off = {}
    for u, d in OFF_AXIS:
        off[f"{u:+.0f}"] = float((s[f"slit {d} at {u}"] - t * s["open"]) / slope - d)
        print(f"{label}: slit {d} cm at u = {u:+.0f} cm: "
              f"effective DLG {10 * off[f'{u:+.0f}']:.2f} mm")  # fmt: skip
    return {"dlg": float(dlg), "transmission": float(t),
            "transmission_central_axis": float(c["covered"] / c["open"]),
            "slits": list(SLITS), "slit_net": net.tolist(), "slope": float(slope),
            "intercept": float(intercept), "off_axis_dlg": off}  # fmt: skip


def main() -> None:
    """Measure T and the DLG of the machine's leaves and write them."""
    from pyradmc.backends.warp.engine import WarpEngine
    from pyradmc.data.tabulated.build import download_library
    from pyradmc.data.tabulated.precompile import compile_materials
    from pyradmc.data.tabulated.source import TabulatedCrossSections
    from pyradmc.geometry.spectrum import ali_rogers_mv

    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--machine", choices=["mlc", "dual"], default="mlc",
                        help="the single MLC (any jaws) or the stacked layers")  # fmt: skip
    args = parser.parse_args()
    if args.machine == "dual" and HEAD != "standard":
        parser.error("the stacked layers are on the standard head")
    machine = MACHINES[args.machine]
    box_cm = BOX if not COLLIMATOR else (BOX[2], BOX[1], BOX[0])  # the leaves travel along z
    spacing = SPACING if not COLLIMATOR else (SPACING[2], SPACING[1], SPACING[0])
    shape = tuple(round(b / s) for b, s in zip(box_cm, spacing, strict=True))
    grid = grid_from_hu(np.zeros(shape), spacing)
    box = SimpleNamespace(iso=np.array([0.5 * box_cm[0], DEPTH, 0.5 * box_cm[2]]))
    data = compile_materials(
        download_library("epdl").read_text(encoding="latin-1"),
        download_library("eedl").read_text(encoding="latin-1"),
        e_max=7.0,
    )
    xs = TabulatedCrossSections(data, geometry_densities=grid.max_density_by_material())
    engine = WarpEngine(grid=grid, cross_sections=xs, device="cuda:0")
    spectrum = ali_rogers_mv("varian-6mv")

    layers = [None] if len(machine.layers) == 1 else list(range(len(machine.layers)))
    segments = {}
    for layer in layers:
        prefix = "" if layer is None else f"layer {layer}: "
        segments |= {prefix + k: v for k, v in layer_segments(machine, layer).items()}
    if len(layers) > 1:
        segments["all covered"] = layer_segments(machine, None)["covered"]
    tips = np.stack(list(segments.values()))
    fan = make_fan(box, spectrum, 0.0)
    source = SegmentedFanSource(
        [fan] * len(tips), make_stack(box, 0.0, tips[0], machine), xs,
        tips_neg=tips[..., 0], tips_pos=tips[..., 1],
    )  # fmt: skip
    dij = engine.run_dij(source, n_histories_per_beamlet=20_000_000, n_batches=2, seed=7,
                         truncation=0.0)  # fmt: skip
    dose = sp.csc_matrix((dij.dose, dij.indices, dij.indptr),
                         shape=(dij.n_voxels, dij.n_beamlets)).toarray()  # fmt: skip
    dose = dose.reshape(*shape, len(tips)) * FIELD_U * FIELD_V  # per unit fluence (arb.)
    j = round(DEPTH / spacing[1])
    slab = dose[:, j - 1 : j + 1].sum(axis=(0, 1, 2))  # 1 cm slab around the depth
    centre = dose[shape[0] // 2 - 2 : shape[0] // 2 + 2, j - 1 : j + 1,
                  shape[2] // 2 - 2 : shape[2] // 2 + 2].mean(axis=(0, 1, 2))  # fmt: skip
    s, c = dict(zip(segments, slab, strict=True)), dict(zip(segments, centre, strict=True))

    if layers == [None]:
        out = fit(s, c, args.machine)
    else:
        out = {"layers": []}
        for layer in layers:
            prefix = f"layer {layer}: "
            part = {k[len(prefix) :]: v for k, v in s.items() if k.startswith(prefix)}
            axis = {k[len(prefix) :]: v for k, v in c.items() if k.startswith(prefix)}
            out["layers"].append(fit(part, axis, f"layer {layer}"))
        both = s["all covered"] / s["layer 0: open"]
        product = np.prod([lay["transmission"] for lay in out["layers"]])
        print(f"all layers covered: T = {both:.2e}, the layers' product {product:.2e}")
        out["transmission_all_covered"] = float(both)
    out |= {"machine": args.machine, "head": HEAD, "field": [FIELD_U, FIELD_V],
            "histories_per_segment": 20_000_000}  # fmt: skip
    path = calibration_path(args.machine)
    path.parent.mkdir(exist_ok=True)
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
