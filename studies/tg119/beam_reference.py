"""Measure a beam's quality and its MU calibration on the study's MC machine.

Both on the central axis of a water box at gantry 0, 10 x 10 cm^2 at the isocentre (SAD
100 cm), the dose averaged over 3 x 3 cm^2 around the axis and 1 cm in depth around it:

- MU: 1 cGy per MU at 10 cm depth, SSD 90 cm (the isocentre at that depth);
  ``gy_per_weight`` is that dose per unit segment weight (``case.FLUENCE_UNIT``), so a
  segment's MU are its weight x ``gy_per_weight`` / 0.01 Gy;
- TPR20,10: the same point at 20 cm depth (SSD 80 cm) over the one at 10 cm.

Two independent seeds give the spread. Writes ``case.beam_reference_path(beam)``. The
7x-fff filtration was fitted by scanning ``--c2`` at 7.4 MeV to Unity's TPR20,10 = 0.705::

    TG119_BEAM=7x-fff python studies/tg119/beam_reference.py [--endpoint 7.4 --c2 6.5 --no-save]
"""

from __future__ import annotations

import argparse
import json
from types import SimpleNamespace

import numpy as np
import scipy.sparse as sp
from case import (
    BEAM,
    DOSE_UNIT,
    MACHINES,
    N_PAIRS,
    TIP_LIMIT,
    beam_parameters,
    beam_reference_path,
    make_fan,
    make_stack,
)

from pyradmc.adapters.ct import grid_from_hu
from pyradmc.geometry.segments import SegmentedFanSource

BOX = (30.0, 35.0, 30.0)  # cm: x, depth (y, the gantry-0 beam), z
SPACING = 0.5
FIELD = 10.0  # cm at the isocentre, square
DEPTHS = (10.0, 20.0)  # cm: the isocentre's depth in each segment
HISTORIES = 1_000_000_000  # per segment and seed
LATERAL = 1.5  # cm either side of the axis in the scored volume (1 cm^3 measured 0.7 % noise)
SEEDS = (11, 12)


def reference_doses(engine, xs, spectrum, seed: int) -> np.ndarray:
    """Return the dose per unit weight (Gy) at the isocentre, one per ``DEPTHS``."""
    shape = tuple(round(b / SPACING) for b in BOX)
    boxes = [SimpleNamespace(iso=np.array([0.5 * BOX[0], d, 0.5 * BOX[2]])) for d in DEPTHS]
    open_tips = np.tile([[-TIP_LIMIT, TIP_LIMIT]], (N_PAIRS, 1))
    stacks = [make_stack(box, 0.0, open_tips, MACHINES["mlc"]) for box in boxes]
    fans = [make_fan(box, spectrum, 0.0, size_uv=(FIELD, FIELD)) for box in boxes]
    tips = np.stack([open_tips] * len(boxes))
    source = SegmentedFanSource(fans, stacks[0], xs, frames=[s.frame for s in stacks],
                                tips_neg=tips[..., 0], tips_pos=tips[..., 1])  # fmt: skip
    dij = engine.run_dij(source, n_histories_per_beamlet=HISTORIES, n_batches=2, seed=seed,
                         truncation=0.0)  # fmt: skip
    dose = sp.csc_matrix((dij.dose, dij.indices, dij.indptr),
                         shape=(dij.n_voxels, dij.n_beamlets)).toarray()  # fmt: skip
    dose = dose.reshape(*shape, len(boxes)) * FIELD * FIELD * DOSE_UNIT  # Gy per unit weight
    out = []
    side = round(LATERAL / SPACING)
    for k, box in enumerate(boxes):  # voxel edges fall on the isocentre
        i, j, m = (round(c / SPACING) for c in box.iso)
        out.append(dose[i - side : i + side, j - 1 : j + 1, m - side : m + side, k].mean())
    return np.array(out)


def main() -> None:
    """Measure the process's beam (``TG119_BEAM``) and write its reference file."""
    from pyradmc.backends.warp.engine import WarpEngine
    from pyradmc.data.tabulated.build import download_library
    from pyradmc.data.tabulated.precompile import compile_materials
    from pyradmc.data.tabulated.source import TabulatedCrossSections
    from pyradmc.geometry.spectrum import ali_rogers_mv

    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--endpoint", type=float, default=None,
                        help="MeV: replace the beam's endpoint")  # fmt: skip
    parser.add_argument(
        "--c2",
        type=float,
        default=None,
        help="replace the aluminium-equivalent filtration (to fit 7x-fff's)",
    )
    parser.add_argument("--no-save", action="store_true", help="print only (a fit's scan)")
    args = parser.parse_args()
    beam = beam_parameters(BEAM)
    if args.endpoint is not None:
        beam = beam._replace(e_e=args.endpoint)
    if args.c2 is not None:
        beam = beam._replace(c2=args.c2)
    spectrum = ali_rogers_mv(beam)
    shape = tuple(round(b / SPACING) for b in BOX)
    grid = grid_from_hu(np.zeros(shape), (SPACING,) * 3)
    data = compile_materials(
        download_library("epdl").read_text(encoding="latin-1"),
        download_library("eedl").read_text(encoding="latin-1"),
        e_max=float(max(7.0, np.ceil(spectrum.max_energy))),
    )
    xs = TabulatedCrossSections(data, geometry_densities=grid.max_density_by_material())
    engine = WarpEngine(grid=grid, cross_sections=xs, device="cuda:0")
    runs = np.array([reference_doses(engine, xs, spectrum, seed) for seed in SEEDS])
    tpr = runs[:, 1] / runs[:, 0]
    gy = runs[:, 0]
    print(f"{BEAM} (endpoint {beam.e_e:.2f} MeV, C2 {beam.c2:.3f}, "
          f"mean energy {spectrum.mean_energy:.3f} MeV): "
          f"TPR20,10 {tpr.mean():.4f} (seeds {np.round(tpr, 4)}), "
          f"{gy.mean():.4e} Gy per unit weight at the reference point "
          f"(seeds differ {100 * abs(gy[1] / gy[0] - 1):.2f} %)")  # fmt: skip
    if args.no_save:
        return
    out = {"beam": BEAM, "parameters": beam._asdict(), "mean_energy": spectrum.mean_energy,
           "tpr20_10": float(tpr.mean()), "tpr20_10_seeds": tpr.tolist(),
           "gy_per_weight": float(gy.mean()), "gy_per_weight_seeds": gy.tolist(),
           "reference": "1 cGy/MU at 10 cm depth, SSD 90 cm, 10 x 10 cm^2, 0 T",
           "histories_per_seed": HISTORIES}  # fmt: skip
    path = beam_reference_path(BEAM)
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
