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

Writes ``results/mlc_calibration.json``, which ``run.py --leaf-model dlg`` reads::

    python studies/tg119/calibrate_mlc.py
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import scipy.sparse as sp
from case import CALIBRATION, FIELD_U, FIELD_V, N_PAIRS, TIP_LIMIT, TO_MID, make_fan, make_stack

from pyradmc.adapters.ct import grid_from_hu
from pyradmc.geometry.segments import SegmentedFanSource

BOX = (30.0, 20.0, 16.0)  # cm: leaf travel (x), depth (y), gantry axis (z)
SPACING = (0.25, 0.5, 0.5)
DEPTH = 10.0
SLITS = (0.2, 0.4, 0.6, 1.0, 1.4, 2.0)  # cm at the isocentre, centred
OFF_AXIS = ((-3.0, 1.0), (3.0, 1.0), (-5.0, 1.0), (5.0, 1.0))  # (centre, width) cm


def main() -> None:
    """Measure T and the DLG and write them."""
    from pyradmc.backends.warp.engine import WarpEngine
    from pyradmc.data.tabulated.build import download_library
    from pyradmc.data.tabulated.precompile import compile_materials
    from pyradmc.data.tabulated.source import TabulatedCrossSections
    from pyradmc.geometry.spectrum import ali_rogers_mv

    shape = tuple(round(b / s) for b, s in zip(BOX, SPACING, strict=True))
    grid = grid_from_hu(np.zeros(shape), SPACING)
    box = SimpleNamespace(iso=np.array([0.5 * BOX[0], DEPTH, 0.5 * BOX[2]]))
    data = compile_materials(
        download_library("epdl").read_text(encoding="latin-1"),
        download_library("eedl").read_text(encoding="latin-1"),
        e_max=7.0,
    )
    xs = TabulatedCrossSections(data, geometry_densities=grid.max_density_by_material())
    engine = WarpEngine(grid=grid, cross_sections=xs, device="cuda:0")
    spectrum = ali_rogers_mv("varian-6mv")

    def pair(lo: float, hi: float) -> np.ndarray:
        return np.tile([[lo * TO_MID, hi * TO_MID]], (N_PAIRS, 1))

    segments = {"open": pair(-TIP_LIMIT / TO_MID, TIP_LIMIT / TO_MID),
                "covered": pair(TIP_LIMIT / TO_MID, TIP_LIMIT / TO_MID)}  # fmt: skip
    segments |= {f"slit {d}": pair(-0.5 * d, 0.5 * d) for d in SLITS}
    segments |= {f"slit {d} at {u}": pair(u - 0.5 * d, u + 0.5 * d) for u, d in OFF_AXIS}
    tips = np.stack(list(segments.values()))
    fan = make_fan(box, spectrum, 0.0)
    source = SegmentedFanSource(
        [fan] * len(tips), make_stack(box, 0.0, tips[0]), xs,
        tips_neg=tips[..., 0], tips_pos=tips[..., 1],
    )  # fmt: skip
    dij = engine.run_dij(source, n_histories_per_beamlet=20_000_000, n_batches=2, seed=7,
                         truncation=0.0)  # fmt: skip
    dose = sp.csc_matrix((dij.dose, dij.indices, dij.indptr),
                         shape=(dij.n_voxels, dij.n_beamlets)).toarray()  # fmt: skip
    dose = dose.reshape(*shape, len(tips)) * FIELD_U * FIELD_V  # per unit fluence (arb.)
    j = round(DEPTH / SPACING[1])
    slab = dose[:, j - 1 : j + 1].sum(axis=(0, 1, 2))  # 1 cm slab around the depth
    s = dict(zip(segments, slab, strict=True))
    centre = dose[shape[0] // 2 - 2 : shape[0] // 2 + 2, j - 1 : j + 1,
                  shape[2] // 2 - 2 : shape[2] // 2 + 2].mean(axis=(0, 1, 2))  # fmt: skip
    c = dict(zip(segments, centre, strict=True))

    t = s["covered"] / s["open"]
    widths = np.array(SLITS)
    net = np.array([s[f"slit {d}"] for d in SLITS]) - t * s["open"]
    slope, intercept = np.polyfit(widths, net, 1)
    dlg = intercept / slope
    residual = net - (slope * widths + intercept)
    print(f"transmission T = {t:.4f} (plane integral), {c['covered'] / c['open']:.4f} "
          f"(central axis)")  # fmt: skip
    print(f"DLG = {10 * dlg:.2f} mm at the isocentre; slit fit residuals "
          f"{np.round(100 * residual / net, 2)} %")  # fmt: skip
    print(f"open field per unit width {s['open'] / FIELD_U:.4g} vs slit slope "
          f"{slope / (1 - t):.4g}")  # fmt: skip
    off = {}
    for u, d in OFF_AXIS:
        net_u = s[f"slit {d} at {u}"] - t * s["open"]
        off[f"{u:+.0f}"] = float(net_u / slope - d)
        print(f"slit {d} cm at u = {u:+.0f} cm: effective DLG {10 * off[f'{u:+.0f}']:.2f} mm")
    CALIBRATION.parent.mkdir(exist_ok=True)
    out = {"dlg": float(dlg), "transmission": float(t),
           "transmission_central_axis": float(c["covered"] / c["open"]),
           "slits": list(SLITS), "slit_net": net.tolist(), "slope": float(slope),
           "intercept": float(intercept), "off_axis_dlg": off,
           "histories_per_segment": 20_000_000}  # fmt: skip
    with open(CALIBRATION, "w") as f:
        json.dump(out, f, indent=1)
    print(f"wrote {CALIBRATION}")


if __name__ == "__main__":
    main()
