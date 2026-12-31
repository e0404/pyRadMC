"""Throughput of the ion engine: medians of three interleaved runs after a warm-up.

Usage: ``python perf.py [--no-neutrons] [--no-let] [--no-biology] [NAME...]``, where only
cases whose name contains one of the words run (``forward``, ``dij``, ``"1 mm"``); all by
default.
Needs the GPU to itself.
"""

from __future__ import annotations

import statistics
import sys
import time
from collections.abc import Callable
from functools import partial

import numpy as np
import warp as wp

from pyradmc.backends.warp.ion_engine import IonWarpEngine
from pyradmc.data.ions import AnalyticIonData, WedenbergModel, build_ion_tables
from pyradmc.data.materials import WATER
from pyradmc.geometry.grid import VoxelGrid
from pyradmc.geometry.ion_spot import IonSpotBeamletSource
from pyradmc.scoring.ions import LETd, LinearQuadratic

FORWARD = ((3, 150.0), (2, 100.0), (2, 150.0), (2, 230.0), (1, 150.0))  # voxel mm, MeV
N_FORWARD = 4_000_000


def main() -> None:
    """Time the cases of the speed table in ``docs/proton-prototype.md``."""
    wp.config.quiet = True
    words = [word for word in sys.argv[1:] if not word.startswith("--no-")]
    scorers = {"--no-let": LETd(), "--no-biology": LinearQuadratic(WedenbergModel(0.1, 0.05))}
    options = {
        "neutrons": "--no-neutrons" not in sys.argv,
        "scorers": [scorer for flag, scorer in scorers.items() if flag not in sys.argv],
    }
    tables = build_ion_tables(AnalyticIonData(), 240.0, materials=[WATER])

    def engine(mm: int) -> IonWarpEngine:
        shape = (200 // mm, 200 // mm, 400 // mm)
        grid = VoxelGrid.uniform_water(shape, (0.1 * mm,) * 3, (-10.0, -10.0, 0.0))
        return IonWarpEngine(grid, tables, **options)

    engines = {mm: engine(mm) for mm in (1, 2, 3)}
    cases: dict[str, tuple[Callable[[], object], int]] = {}
    for mm, energy in FORWARD:
        spot = IonSpotBeamletSource(energy, [[0.0, 0.0, -1.0]], 0.4, 0.4).field()
        run = partial(engines[mm].run, spot, N_FORWARD, 2, 3)
        cases[f"forward {mm} mm {energy:.0f} MeV"] = (run, N_FORWARD)
    axis = np.arange(-4.0, 4.1, 0.5)
    centers = [[x, y, -1.0] for x in axis for y in axis]
    layers = [110.0, 130.0, 150.0, 170.0]
    spots = IonSpotBeamletSource(np.repeat(layers, len(centers)), centers * len(layers), 0.4, 0.4)
    for n in (2_000, 20_000):
        run = partial(engines[2].run_dij, spots, n, 10, 3)
        cases[f"dij {spots.n_beamlets} spots x {n}"] = (run, n * spots.n_beamlets)
    if words:
        cases = {k: v for k, v in cases.items() if any(word in k for word in words)}

    times: dict[str, list[float]] = {name: [] for name in cases}
    for _ in range(4):
        for name, (run, _) in cases.items():
            start = time.perf_counter()
            run()
            times[name].append(time.perf_counter() - start)
    for name, (_, n) in cases.items():
        median = statistics.median(times[name][1:])
        print(f"{name:28s} {median:7.2f} s  {n / median / 1e6:5.2f} M protons/s")


if __name__ == "__main__":
    main()
