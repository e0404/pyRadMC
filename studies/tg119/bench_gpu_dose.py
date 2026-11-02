"""Per-iteration dose bookkeeping: the device path (``gpu_dose``) against the scipy one.

``python bench_gpu_dose.py`` from ``studies/tg119`` (``PYTHONPATH=.``). Synthetic but
TG-119-sized: a ``(100, 100, 120)`` grid (1.2M voxels), 90 segments, matRad's three
objectives on an elliptic body, a C-shaped target and a core. Assumed sparsity (the
Dij is untruncated): a full run fills ``--full-density`` of the voxels per segment
(scatter reaches most of the body), a step column ``--step-density`` (few histories,
in the swept strips only). Both are guesses; the scatter cost scales with nnz.

Times one carried iteration as ``optimize`` runs it with ``dose_steps``: the step
add, ``D w``, the objective, the gradient box and ``D^T g``; the device inputs are
already on the device, as the engine will hand them over. Also measures the float32
storage error after one set and ``--adds`` step adds against a float64 reference.
Timings on a shared laptop GPU are tentative: check the clocks (``nvidia-smi``).
"""

from __future__ import annotations

import argparse
import time
from types import SimpleNamespace

import numpy as np
import scipy.sparse as sp
import warp as wp
from case import Case
from gpu_dose import DeviceGradientBox, DeviceObjective, DeviceSegmentDoses, step_targets
from plan import SegmentPlan
from pyRadPlan.optimization.objectives import SquaredDeviation, SquaredOverdosing

from pyradmc.adapters.ct import grid_from_hu

SHAPE = (100, 100, 120)


def make_case() -> Case:
    """TG-119-like masks and matRad's objectives on a 1.2M-voxel grid of water."""
    x, y, z = np.meshgrid(*(np.arange(n) for n in SHAPE), indexing="ij")
    body = ((x - 50) / 48) ** 2 + ((y - 50) / 35) ** 2 <= 1.0
    r = np.hypot(x - 50, y - 50)
    slab = (z >= 30) & (z < 90)
    core = (r < 8) & slab
    target = (r >= 10) & (r < 22) & (y >= 45) & slab  # a C, open towards -y
    hu = np.where(body, 0.0, -1000.0)
    grid = grid_from_hu(hu, (0.25, 0.25, 0.25))
    objectives = [
        ("target", SquaredDeviation(d_ref=50.0, priority=1000.0)),
        ("core", SquaredOverdosing(d_max=25.0, priority=300.0)),
        ("body", SquaredOverdosing(d_max=30.0, priority=100.0)),
    ]
    structures = {"target": target, "core": core & ~target, "body": body & ~target & ~core}
    return Case(grid=grid, hu=hu, structures=structures, objectives=objectives, iso=None)


def random_columns(rng, n_rows, n_cols, density, scale, signed) -> sp.csc_matrix:
    """Canonical CSC, each column ``density`` of the rows (sorted), lognormal values."""
    indices, indptr = [], [0]
    for _ in range(n_cols):
        rows = np.flatnonzero(rng.random(n_rows) < density)
        indices.append(rows)
        indptr.append(indptr[-1] + len(rows))
    nnz = indptr[-1]
    data = scale * rng.lognormal(0.0, 1.0, nnz)
    if signed:
        data *= rng.choice([-1.0, 1.0], nnz)
    return sp.csc_matrix((data, np.concatenate(indices), np.array(indptr)), shape=(n_rows, n_cols))


def device_csc(m: sp.csc_matrix, device):
    """Hand the CSC over as the engine will: int64 indices, float64 data, on the device."""
    return (
        wp.array(m.indptr.astype(np.int64), dtype=wp.int64, device=device),
        wp.array(m.indices.astype(np.int64), dtype=wp.int64, device=device),
        wp.array(m.data, dtype=wp.float64, device=device),
    )


def timed(fn, device=None, repeat: int = 1):
    """Median and minimum seconds of ``fn`` (device synchronized), and its last result."""
    times, out = [], None
    for _ in range(repeat):
        if device is not None:
            wp.synchronize_device(device)
        t0 = time.perf_counter()
        out = fn()
        if device is not None:
            wp.synchronize_device(device)
        times.append(time.perf_counter() - t0)
    return float(np.median(times)), float(np.min(times)), out


def main() -> None:
    """Run the benchmark and the accumulation-error measurement."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--segments", type=int, default=90)
    p.add_argument("--full-density", type=float, default=0.4)
    p.add_argument("--step-density", type=float, default=0.05)
    p.add_argument("--adds", type=int, default=60)
    p.add_argument("--repeat", type=int, default=20)
    p.add_argument("--host-repeat", type=int, default=3)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    device = wp.get_device(args.device)
    rng = np.random.default_rng(1)
    case = make_case()
    n_vox, n_seg = int(np.prod(SHAPE)), args.segments
    print(f"{n_vox:,} voxels x {n_seg} segments on {device}; full density "
          f"{args.full_density}, step density {args.step_density}")  # fmt: skip

    full = random_columns(rng, n_vox, n_seg, args.full_density, 1e-3, signed=False)
    steps = [random_columns(rng, n_vox, 2 * n_seg, args.step_density, 5e-5, signed=False)
             for _ in range(4)]  # fmt: skip
    print(f"nnz: full {full.nnz:,}, step {steps[0].nnz:,}")
    weights = rng.uniform(0.5, 2.0, n_seg) * 50.0 / (full.sum() / n_vox / 1.0)
    target, sign = step_targets(n_seg)

    # --- the device path ------------------------------------------------------------
    doses = DeviceSegmentDoses(n_vox, n_seg, device=device)
    objective = DeviceObjective(case, device=device)
    box = DeviceGradientBox(case, device=device)
    full_dev = device_csc(full, device)
    t_set = timed(lambda: doses.set_csc(*full_dev, 1.0), device, 5)
    full_dev = None  # free the device input
    step_dev = device_csc(steps[0], device)
    doses.add_csc(*step_dev, 1.0, target, sign)  # warm up every kernel
    _, g = objective(doses.dose(weights))
    box(g)
    doses.transpose_dot(g)

    parts = {}

    def iteration():
        out = {}
        for name, fn in (
            ("add", lambda: doses.add_csc(*step_dev, 1.0, target, sign)),
            ("dose", lambda: doses.dose(weights)),
            ("objective", lambda: objective(out["dose"])),
            ("box", lambda: box(out["objective"][1])),
            ("transpose", lambda: doses.transpose_dot(out["objective"][1])),
        ):
            wp.synchronize_device(device)
            t0 = time.perf_counter()
            out[name] = fn()
            wp.synchronize_device(device)
            parts.setdefault(name, []).append(time.perf_counter() - t0)
        return out

    whole = timed(iteration, device, args.repeat)
    t_upload = timed(lambda: doses.add_csc(steps[0].indptr, steps[0].indices, steps[0].data,
                                           1.0, target, sign), device, 5)  # fmt: skip
    print("\ndevice path (median / min ms over", args.repeat, "iterations):")
    for name, ts in parts.items():
        print(f"  {name:10s} {1e3 * np.median(ts):7.2f} / {1e3 * np.min(ts):7.2f}")
    print(f"  {'total':10s} {1e3 * whole[0]:7.2f} / {1e3 * whole[1]:7.2f}")
    print(f"  set_csc (a full run, every refresh) {1e3 * t_set[0]:7.2f} ms")
    print(f"  add_csc from host arrays (upload)   {1e3 * t_upload[0]:7.2f} ms")
    step_dev = None

    # --- the host path, as optimize runs it -----------------------------------------
    stub = SimpleNamespace(case=case, box=None)
    dij = full.copy()

    def host_iteration():
        nonlocal dij
        out = {}
        t = [time.perf_counter()]
        diff = (steps[0][:, ::2] - steps[0][:, 1::2]).tocsc()
        t.append(time.perf_counter())
        dij = dij + diff
        t.append(time.perf_counter())
        dose = dij @ weights
        t.append(time.perf_counter())
        out["loss"], grad = case.objective(dose.reshape(SHAPE))
        t.append(time.perf_counter())
        SegmentPlan.gradient_box(stub, grad)
        t.append(time.perf_counter())
        dij.T @ grad.ravel()
        t.append(time.perf_counter())
        return np.diff(t)

    host = np.array([host_iteration() for _ in range(args.host_repeat)])
    print("\nhost path (median ms over", args.host_repeat, "iterations):")
    for name, t in zip(("column diff", "csc add", "dose", "objective", "box", "transpose"),
                       np.median(host, axis=0), strict=True):  # fmt: skip
        print(f"  {name:11s} {1e3 * t:8.1f}")
    print(f"  {'total':11s} {1e3 * np.median(host.sum(axis=1)):8.1f}")

    # --- float32 storage after one set and many adds --------------------------------
    doses.set_csc(full.indptr, full.indices, full.data, 1.0)
    ref = np.ascontiguousarray(full.toarray().T)  # (segments, voxels) float64
    for a in range(args.adds):
        step = steps[a % len(steps)]
        scale = 1.0 + 0.1 * a  # varied, so the cycled steps do not repeat their roundings
        doses.add_csc(step.indptr, step.indices, step.data, scale, target, sign)
        for c in range(step.shape[1]):
            lo, hi = step.indptr[c], step.indptr[c + 1]
            ref[target[c], step.indices[lo:hi]] += sign[c] * scale * step.data[lo:hi]
    stored = doses.matrix.numpy()
    error = np.abs(stored.astype(np.float64) - ref)
    top = np.abs(ref).max()
    print(f"\nfloat32 storage after 1 set + {args.adds} step adds (vs float64):")
    print(f"  max |error| / max |D|            {error.max() / top:.2e}")
    nonzero = ref != 0.0
    relative = error[nonzero] / np.abs(ref[nonzero])
    print(f"  median |error| / |D| (D != 0)    {np.median(relative):.2e}")
    floored = (error / np.maximum(np.abs(ref), 1e-3 * top)).max()
    print(f"  max |error| / max(|D|, 1e-3 max |D|)  {floored:.2e}")
    dose = doses.dose(weights).numpy()
    dose_ref = ref.T @ weights
    big = dose_ref > 0.01 * dose_ref.max()
    print(f"  dose D w: max rel error (> 1 % of max) "
          f"{(np.abs(dose - dose_ref)[big] / dose_ref[big]).max():.2e}")  # fmt: skip
    _, g = objective(dose)
    g_host = g.numpy()
    out = doses.transpose_dot(g)
    out_ref = ref @ g_host
    worst = (np.abs(out - out_ref) / np.abs(out_ref)).max()
    print(f"  D^T g: max rel error            {worst:.2e}")


if __name__ == "__main__":
    main()
