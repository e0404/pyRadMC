"""Recalculate a patient case's stored matRad plan with the study's Monte Carlo.

Every stored bixel becomes a fan through its square at the isocentre, with no MLC: matRad's
plan is an ideal fluence, not sequenced apertures. Absolute dose is not compared (matRad's
machine has its own calibration): plans are compared at D95 = the prescription. Writes
``results/<case>/stored_mc.npz``, read by ``patient_report.py``::

    TG119_OBJECTIVES=1THA006 python studies/tg119/recalc_stored.py
"""

from __future__ import annotations

import time

import numpy as np
import scipy.sparse as sp
from case import (
    DOSE_UNIT,
    N_PAIRS,
    OBJECTIVES,
    RESULTS,
    SYNTHRAD_ROOT,
    TIP_LIMIT,
    load_case,
    make_fan,
    make_stack,
    synthrad_stored_dose,
)

from pyradmc.geometry.segments import SegmentedFanSource

SEEDS = {400_000: 20_000_000, 1_600_000: 30_000_000}
RETRACT = 1.0  # cm beyond the tip limit: the MLC is out of every fan


def stored_bixels(stf) -> np.ndarray:
    """Return ``(gantry deg, u cm, v cm)`` of each bixel, in the stored weights' order.

    matRad's beam's-eye x is ``(cos, sin, 0)`` at its gantry angle, the opposite of the
    study's leaf axis ``u``; its z is the study's gantry axis ``v``; its millimetres are cm/10.
    """
    bixels = []
    for beam in stf:
        for ray in np.atleast_1d(beam.ray):
            x, _, z = np.asarray(ray.rayPos_bev, dtype=float)
            bixels.append((float(beam.gantryAngle), -x / 10.0, z / 10.0))
    return np.array(bixels)


def source(case, xs, spectrum, bixels: np.ndarray, width: float) -> SegmentedFanSource:
    """One segment per bixel: its fan, the MLC retracted."""
    tips = np.tile([[-TIP_LIMIT - RETRACT, TIP_LIMIT + RETRACT]], (N_PAIRS, 1))
    fans = [
        make_fan(case, spectrum, angle, centre_uv=(u, v), size_uv=(width, width))
        for angle, u, v in bixels
    ]
    frames = {angle: make_stack(case, angle, tips).frame for angle in np.unique(bixels[:, 0])}
    n = len(bixels)
    return SegmentedFanSource(
        fans,
        make_stack(case, bixels[0, 0], tips),
        xs,
        frames=[frames[angle] for angle in bixels[:, 0]],
        tips_neg=np.full((n, N_PAIRS), -TIP_LIMIT - RETRACT),
        tips_pos=np.full((n, N_PAIRS), TIP_LIMIT + RETRACT),
    )


def main() -> None:
    """Recalculate at two statistics and report the agreement with the stored dose."""
    from scipy.io import loadmat

    from pyradmc.backends.warp.engine import WarpEngine
    from pyradmc.data.tabulated.build import download_library
    from pyradmc.data.tabulated.precompile import compile_materials
    from pyradmc.data.tabulated.source import TabulatedCrossSections
    from pyradmc.geometry.spectrum import ali_rogers_mv

    case = load_case()
    data = compile_materials(
        download_library("epdl").read_text(encoding="latin-1"),
        download_library("eedl").read_text(encoding="latin-1"),
        e_max=7.0,
    )
    xs = TabulatedCrossSections(data, geometry_densities=case.grid.max_density_by_material())
    engine = WarpEngine(grid=case.grid, cross_sections=xs, device="cuda:0", exterior_air=None)
    path = SYNTHRAD_ROOT / OBJECTIVES[:3] / OBJECTIVES / f"{OBJECTIVES}_photons_plan.mat"
    saved = loadmat(path, struct_as_record=False, squeeze_me=True)
    weights = np.asarray(saved["resultGUI"].w, dtype=np.float64)
    width = float(saved["pln"].propStf.bixelWidth) / 10.0
    bixels = stored_bixels(np.atleast_1d(saved["stf"]))
    print(f"{len(bixels)} bixels, |u| <= {np.abs(bixels[:, 1]).max():.2f}, "
          f"|v| <= {np.abs(bixels[:, 2]).max():.2f} cm", flush=True)  # fmt: skip
    fans = source(case, xs, ali_rogers_mv("varian-6mv"), bixels, width)
    stored = synthrad_stored_dose(OBJECTIVES)
    target = case.structures[case.target]
    results = {}
    for n, seed in SEEDS.items():
        t0 = time.perf_counter()
        dij = engine.run_dij(fans, n_histories_per_beamlet=n, n_batches=2, seed=seed,
                             correlated=False, truncation=0.0)  # fmt: skip
        columns = sp.csc_matrix(
            (dij.dose * width**2 * DOSE_UNIT, dij.indices, dij.indptr),
            shape=(dij.n_voxels, dij.n_beamlets),
        )
        dose = (columns @ weights).reshape(case.grid.shape)
        dose *= case.prescription / np.percentile(dose[target], 5)
        results[n] = dose
        print(f"{n:,} per bixel: {time.perf_counter() - t0:.0f} s, {columns.nnz:,} nnz, loss at "
              f"D95 {case.objective(dose)[0]:.0f}", flush=True)  # fmt: skip
    low, high = SEEDS
    loss = (4.0 * case.objective(results[high])[0] - case.objective(results[low])[0]) / 3.0
    reference = stored * case.prescription / np.percentile(stored[target], 5)
    body = np.ones(stored.shape, dtype=bool) & (reference > 0.1 * case.prescription)
    print(f"loss at D95, noise-extrapolated: {loss:.0f}; "
          f"stored dose's own {case.objective(reference)[0]:.0f}")  # fmt: skip
    print(f"correlation with the stored dose above 10 %: "
          f"{np.corrcoef(results[high][body], reference[body])[0, 1]:.4f}")  # fmt: skip
    for mirror, label in ((results[high][::-1], "mirrored x (should be far worse)"),):
        print(f"{label}: {np.corrcoef(mirror[body], reference[body])[0, 1]:.4f}")
    np.savez_compressed(RESULTS / "stored_mc.npz", dose=results[high].astype(np.float32),
                        low=results[low].astype(np.float32), loss=loss)  # fmt: skip


if __name__ == "__main__":
    main()
