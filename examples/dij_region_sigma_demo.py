"""A plan's region uncertainty from a correlated Dij: region tallies against quadrature.

A correlated Dij (the shipped default) replays every beamlet's histories, so its
columns' contributions to a region fluctuate together and a region aggregate (a mean
dose, an integral) is far noisier than the per-voxel variances suggest (AGENTS.md
section 8; ``examples/dij_plan_sigma_demo.py`` measures the per-voxel side). The route
that gets it right is ``run_dij(..., region_masks={...})``: the engine keeps every
column's per-batch dose summed over each region, the batches are independent
realizations of the whole matrix in either sampling mode, and
``DijResult.region_dose(region, weights)`` returns the plan's region mean with a sigma
from their spread, every covariance included.

This script computes a 6 MeV photon field of 5 mm beamlets (8 x 8 cm, 256 beamlets)
on a 20 cm water cube, 0.4 cm voxels, with a 4 cm target cube at 6-10 cm depth, once
per seed in both sampling modes, and compares three sigmas of the target's mean dose
under a wedged weight vector:

- the **truth**, the seed-to-seed spread of the estimate;
- **region_dose**, from one Dij's batches (the mean over seeds is shown);
- the **quadrature** of ``variance_csc() @ w**2`` propagated to the mean with
  independent voxels, the obvious route without the tallies.

Renders ``dij_region_sigma_demo.png`` beside this script:

- **Left**: the three sigmas per mode, in % of the target mean (log scale). For the
  independent Dij all three are within a factor of about 2 (the quadrature misses
  only the covariance between voxels that one history spans). For the correlated Dij
  the truth is several times larger, region_dose follows it, and the quadrature
  stays where it was for the independent Dij: it cannot see the shared noise.
- **Right**: each correlated seed's estimate with its region_dose error bar (1 sigma)
  around the mean over seeds: the bars cover the scatter as 1-sigma bars should.

Measured (RTX A6000, 16 seeds per mode, 31248 histories per beamlet, 8 batches), sigma
of the target mean in % of it, truth / region_dose / quadrature: independent 0.17 /
0.20 / 0.10, correlated 1.50 / 1.64 / 0.10. The tally is taken *before* truncation,
so it estimates the untruncated dose; the stored matrix's region mean differs from it
by the truncation's bias, -0.009 % here at the shipped hard 1e-4 (the last column of
the printed table). region_dose's sigma comes from 8 batches, so each one is itself
uncertain by about 25 %.

Run it from the repository root (requires the ``examples`` and ``warp`` extras)::

    python examples/dij_region_sigma_demo.py

Runtime is under a minute on a laptop GPU; without CUDA it falls back to Warp-CPU with
fewer histories, and the sigmas become correspondingly noisier.
"""

from __future__ import annotations

import time
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import warp as wp
from matplotlib.axes import Axes

from pyradmc.backends.warp.engine import WarpEngine
from pyradmc.data.analytic import AnalyticCrossSections
from pyradmc.geometry.grid import VoxelGrid
from pyradmc.geometry.source import BeamletGridSource

SEED = 20261210

# Reference dataviz palette (validated): categorical slots 1 and 3, neutral ink.
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
GRID_LINE = "#e5e4e0"
MODE_COLOR = {False: "#2a78d6", True: "#eda100"}
MODE_LABEL = {False: "independent columns", True: "correlated columns (default)"}

N = 50
H = 0.4  # cm
FIELD = (6.0, 14.0)
PITCH = 0.5
N_BATCHES = 8
N_SEEDS = 16


def target_mask() -> np.ndarray:
    """Return a 4 cm cube on the axis at 6-10 cm depth."""
    c = (np.arange(N) + 0.5) * H
    x, y, z = np.meshgrid(c, c, c, indexing="ij")
    return (abs(x - 10.0) < 2.0) & (abs(y - 10.0) < 2.0) & (z > 6.0) & (z < 10.0)


def wedge_weights(n_side: int) -> np.ndarray:
    """Weights 0.5 to 1.5 across x (beamlet index x-major)."""
    return np.repeat(np.linspace(0.5, 1.5, n_side), n_side)


def run_mode(engine: WarpEngine, correlated: bool, n_per: int, mask: np.ndarray) -> dict:
    """Per seed: region_dose estimate and sigma, the quadrature sigma, the stored mean."""
    n_side = round((FIELD[1] - FIELD[0]) / PITCH)
    lattice = BeamletGridSource(
        energy=6.0, z=-1.0, x_range=FIELD, y_range=FIELD, n_x=n_side, n_y=n_side
    )
    w = wedge_weights(n_side)
    flat = mask.ravel()
    out: dict = {"estimate": [], "sigma": [], "quadrature": [], "stored": [], "seconds": 0.0}
    for s in range(N_SEEDS):
        t0 = time.perf_counter()
        dij = engine.run_dij(
            lattice,
            n_histories_per_beamlet=n_per,
            n_batches=N_BATCHES,
            seed=SEED + 1000 * correlated + s,
            correlated=correlated,
            region_masks={"target": mask},
        )
        out["seconds"] += time.perf_counter() - t0
        estimate, sigma = dij.region_dose("target", w)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # the caveat this script demonstrates
            q = np.asarray(dij.variance_csc() @ w**2)
        out["estimate"].append(estimate)
        out["sigma"].append(sigma)
        out["quadrature"].append(float(np.sqrt(q[flat].sum()) / flat.sum()))
        out["stored"].append(float(dij.dose_for_weights(w)[mask].mean()))
    return {k: np.asarray(v) if k != "seconds" else v for k, v in out.items()}


def _style(ax: Axes) -> None:
    ax.set_facecolor(SURFACE)
    ax.tick_params(colors=INK_SECONDARY, labelsize=8)
    for spine in ax.spines.values():
        spine.set_color(GRID_LINE)
    ax.grid(color=GRID_LINE, lw=0.6)
    ax.set_axisbelow(True)


def sigma_panel(ax: Axes, results: dict) -> None:
    """Plot the three sigmas per mode, % of the target mean, as dots on one log axis."""
    rows = ["seed-to-seed spread (truth)", "region_dose (batches)", "variance_csc quadrature"]
    for correlated in (False, True):
        r = results[correlated]
        mean = r["estimate"].mean()
        values = [
            r["estimate"].std(ddof=1) / mean,
            np.sqrt(np.mean(r["sigma"] ** 2)) / mean,
            np.sqrt(np.mean(r["quadrature"] ** 2)) / mean,
        ]
        offset = 0.12 if correlated else -0.12
        for row, value in enumerate(values):
            ax.annotate(
                f"{100 * value:.2f} %",
                (100 * value, row + offset),
                xytext=(8, 0),
                textcoords="offset points",
                va="center",
                fontsize=7.5,
                color=INK_SECONDARY,
            )
        ax.scatter(
            np.asarray(values) * 100.0,
            np.arange(len(rows)) + offset,
            s=48,
            color=MODE_COLOR[correlated],
            edgecolor=SURFACE,
            linewidth=2,
            zorder=3,
            label=MODE_LABEL[correlated],
        )
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(rows, fontsize=8.5, color=INK)
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xlim(0.07, 4.0)  # room for the value labels
    ax.set_xlabel("sigma of the target's mean dose (% of the mean)", fontsize=9, color=INK)
    ax.set_title(
        "region_dose follows the truth in both modes;\nthe quadrature misses the shared noise",
        fontsize=10,
        color=INK,
    )
    ax.legend(frameon=False, fontsize=8, labelcolor=INK, loc="lower right")


def coverage_panel(ax: Axes, r: dict) -> None:
    """Each correlated seed's estimate with its region_dose 1-sigma bar."""
    mean = r["estimate"].mean()
    rel = (r["estimate"] / mean - 1.0) * 100.0
    err = r["sigma"] / mean * 100.0
    seeds = np.arange(1, rel.size + 1)
    ax.axhline(0.0, color=INK_SECONDARY, lw=0.8, ls="--")
    ax.errorbar(
        seeds,
        rel,
        yerr=err,
        fmt="o",
        ms=5,
        color=MODE_COLOR[True],
        ecolor=MODE_COLOR[True],
        elinewidth=1.4,
        capsize=0,
    )
    ax.set_xlabel("seed", fontsize=9, color=INK)
    ax.set_ylabel("target mean dose, % from the mean over seeds", fontsize=9, color=INK)
    ax.set_title(
        "correlated Dij: one estimate per seed, region_dose 1-sigma bars",
        fontsize=10,
        color=INK,
    )


def main() -> None:
    """Run both modes, save the figure, print the table."""
    grid = VoxelGrid.uniform_water(shape=(N, N, N), spacing=(H, H, H))
    xs = AnalyticCrossSections(geometry_densities=grid.max_density_by_material())
    cuda = wp.is_cuda_available()
    device = "cuda:0" if cuda else "cpu"
    n_beamlets = round((FIELD[1] - FIELD[0]) / PITCH) ** 2
    total = 8_000_000 if cuda else 200_000
    n_per = max(N_BATCHES, total // n_beamlets // N_BATCHES * N_BATCHES)
    engine = WarpEngine(grid=grid, cross_sections=xs, device=device)
    mask = target_mask()
    warm = BeamletGridSource(energy=6.0, z=-1.0, x_range=FIELD, y_range=FIELD, n_x=2, n_y=2)
    engine.run_dij(warm, n_histories_per_beamlet=8, n_batches=8, seed=1, region_masks={"t": mask})

    results = {c: run_mode(engine, c, n_per, mask) for c in (False, True)}

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.3), facecolor=SURFACE)
    for ax in axes:
        _style(ax)
    sigma_panel(axes[0], results)
    coverage_panel(axes[1], results[True])
    fig.tight_layout()
    out = Path(__file__).with_suffix(".png")
    fig.savefig(out, dpi=160, facecolor=SURFACE)
    print(f"saved {out}")

    print(f"  device: {device}; {n_beamlets} beamlets x {n_per} histories, {N_SEEDS} seeds")
    print("  mode          truth %   region_dose %   quadrature %   stored-truncated / tally")
    for correlated in (False, True):
        r = results[correlated]
        mean = r["estimate"].mean()
        print(
            f"  {'correlated' if correlated else 'independent':<12}"
            f"  {100 * r['estimate'].std(ddof=1) / mean:7.3f}"
            f"   {100 * np.sqrt(np.mean(r['sigma'] ** 2)) / mean:13.3f}"
            f"   {100 * np.sqrt(np.mean(r['quadrature'] ** 2)) / mean:12.3f}"
            f"   {np.mean(r['stored'] / r['estimate']):.5f}"
            f"   ({r['seconds']:.1f} s for {N_SEEDS} Dijs)"
        )


if __name__ == "__main__":
    main()
