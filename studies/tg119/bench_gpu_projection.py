"""CPU vs device leaf projection: median seconds per call on optimizer-like sequences.

Starts from a stored plan's final tips (read only) and replays projected Adam on a noisy
synthetic gradient: steps of ~``--lr`` cm, a metric spread over orders of magnitude, each
call warm from the last. Both projections see the same inputs (the CPU iterate drives the
sequence). Run from ``studies/tg119``::

    python bench_gpu_projection.py [--steps 40] [--repeats 3]
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import warp as wp
from case import MACHINES
from gpu_projection import DeviceLeafProjection
from plan import LeafProjection

DATA = Path("D:/Python/pyRadMC/studies/tg119/results/1THA225")
LEAF_SPEED = 2.5 / 4.8  # run.py's default, cm per degree at the isocentre


def sequence(tips: np.ndarray, steps: int, lr: float, seed: int):
    """Adam inputs ``(y, metric)`` along a projected run on a noisy synthetic gradient."""
    rng = np.random.default_rng(seed)
    scale = np.exp(2.0 * rng.normal(size=tips.shape))  # per-tip gradient scale
    m, v = np.zeros_like(tips), np.zeros_like(tips)
    x = tips
    for k in range(1, steps + 1):
        g = scale * (0.3 + rng.normal(size=tips.shape))
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * g * g
        metric = np.sqrt(v / (1 - 0.999**k)) + 1e-12
        x = yield x - lr * (m / (1 - 0.9**k)) / metric, metric


def run(name: str, spacing: float, args) -> None:
    """Time both projections on one stored arc."""
    tips = np.load(DATA / name)["final_tips"]
    machine = MACHINES["mlc"]
    delta = LEAF_SPEED * spacing * machine.to_mid
    cpu = LeafProjection(len(tips), delta, limit=machine.limit)
    x = cpu(tips)
    inputs = []
    gen = sequence(x, args.steps, args.lr, args.seed)
    y = next(gen)
    try:
        while True:
            inputs.append(y)
            y = gen.send(cpu(*y))
    except StopIteration:
        pass
    timings = {"cpu": [], "device": []}
    iterations = {"cpu": [], "device": []}
    for repeat in range(args.repeats):
        for kind in ("cpu", "device"):
            if kind == "cpu":
                proj = LeafProjection(len(tips), delta, limit=machine.limit)
            else:
                proj = DeviceLeafProjection(len(tips), delta, limit=machine.limit)
            proj(x)  # cold start (and the kernel's first load), not timed
            for y, metric in inputs:
                t = time.perf_counter()
                proj(y, metric)
                timings[kind].append(time.perf_counter() - t)
                if repeat == 0:
                    iterations[kind].append(proj.iterations)
    for kind in ("cpu", "device"):
        t = np.array(timings[kind]).reshape(args.repeats, -1)
        its = np.array(iterations[kind])
        print(f"{name} ({len(tips)} cp) {kind:6s}: median {1e3 * np.median(t):7.2f} ms/call "
              f"(per repeat {', '.join(f'{1e3 * np.median(r):.2f}' for r in t)}), "
              f"iterations median {np.median(its):.0f} max {its.max()}")  # fmt: skip


def main() -> None:
    """Parse the options and time both arcs."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--lr", type=float, default=0.03)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    wp.init()
    print(f"device {wp.get_device()}")
    for name, spacing in (("arc_ovr_s1_c.npz", 8.0), ("arc_ovr_s1.npz", 4.0)):
        run(name, spacing, args)


if __name__ == "__main__":
    main()
