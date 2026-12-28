"""The air between a VHEE nozzle and the patient: vacuum, analytic crossing, transported.

A 100 MeV electron spot (sigma 3 mm) leaves the nozzle 50 cm above a 20 cm water
phantom. The space in between is an ``AirGap`` of dry air, crossed under each of the
``air_gap`` models (``PhysicsOptions(air_gap=...)``):

- ``"vacuum"`` ignores it: the spot reaches the skin as it left the nozzle.
- ``"analytic"`` (what ``"auto"`` resolves to in ``run_dij``) moves each electron
  across in one sampled Fermi-Eyges step with the CSDA loss.
- ``"transport"`` (what ``"auto"`` resolves to in ``run``) transports everything
  through the air with the voxels' physics: delta rays and bremsstrahlung made in
  the air reach the patient, and scatter can come back out of it.

Renders ``air_gap_demo.png`` beside this script: the lateral profile in the first
2 mm of water (the skin), the central-axis depth dose, and the transported over the
analytic dose along both, with one-sigma bands. The printed numbers are what a plan
optimized on an analytic Dij and recalculated forward would differ by in this beam.

What it shows (GPU, 400 000 primaries per model, 2026-12-04): the air lowers the
skin peak by 6 to 9 % against vacuum under both models and lowers the depth dose
alike. Between the two, the transported air puts 2 % more dose on the axis at the
skin and 5 to 10 % less 0.5 cm off it, and 0.5 % of the skin dose lies beyond 1.5 cm
(0.06 % analytic): the Goudsmit-Saunderson angle has a narrower core and a longer
single-scattering tail than the analytic crossing's Gaussian of the same variance,
and the delta rays made in the air widen the tail further. On the axis the
transported dose is 0.6 % lower in the first centimetres and 0.5 to 0.8 % higher
beyond 10 cm.

Run it from the repository root (requires the ``examples`` and ``warp`` extras)::

    python examples/air_gap_demo.py

Runs on the GPU when one is available, else on the CPU with fewer histories; under a
minute either way once the kernels are compiled. Electron beams are research output,
not certified (AGENTS.md section 8).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import warp as wp

from pyradmc import AirGap, PhysicsOptions
from pyradmc.backends.warp.engine import WarpEngine
from pyradmc.data.analytic import AnalyticCrossSections
from pyradmc.data.materials import WATER
from pyradmc.geometry.electron_spot import GaussianElectronSpotSource
from pyradmc.geometry.grid import VoxelGrid

SEED = 20260711
ENERGY_MEV = 100.0
NOZZLE_CM = 50.0
SPOT_SIGMA_CM = 0.3
MODELS = ("vacuum", "analytic", "transport")


def main() -> None:
    """Run the three air models and render the comparison."""
    device = "cuda:0" if wp.is_cuda_available() else "cpu"
    n_histories = 400_000 if device.startswith("cuda") else 40_000
    # 20 x 20 cm lateral at 2 mm, 20 cm deep at 2 mm along the axis.
    grid = VoxelGrid.uniform_water(
        shape=(100, 100, 100), spacing=(0.2, 0.2, 0.2), origin=(-10.0, -10.0, 0.0)
    )
    xs = AnalyticCrossSections(geometry_densities=((WATER, 1.0),))
    gap = AirGap(lower=(-40.0, -40.0, -NOZZLE_CM - 1.0), upper=(40.0, 40.0, 30.0))
    engine = WarpEngine(grid=grid, cross_sections=xs, device=device, air_gap=gap)
    spot = GaussianElectronSpotSource(
        energy=ENERGY_MEV,
        center=(0.0, 0.0, -NOZZLE_CM),
        sigma_u=SPOT_SIGMA_CM,
        sigma_v=SPOT_SIGMA_CM,
    )
    results = {
        model: engine.run(
            spot,
            n_histories=n_histories,
            n_batches=10,
            seed=SEED,
            physics=PhysicsOptions(air_gap=model),
        )
        for model in MODELS
    }

    x = np.linspace(-10.0 + 0.1, 10.0 - 0.1, 100)
    z = np.linspace(0.1, 20.0 - 0.1, 100)
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), constrained_layout=True)
    norm = results["transport"].dose[45:55, 45:55, :].mean(axis=(0, 1)).max()
    for model, result in results.items():
        skin = result.dose[:, 45:55, 0].mean(axis=1) / norm
        depth = result.dose[45:55, 45:55, :].mean(axis=(0, 1)) / norm
        axes[0, 0].plot(x, skin, label=model)
        axes[0, 1].plot(z, depth, label=model)
        layer = result.dose[:, :, 0].sum(axis=1)
        tail = layer[np.abs(x) > 1.5].sum() / layer.sum()
        core = skin[np.abs(x) < 0.15].mean()
        print(
            f"{model:>9}: skin dose on the axis {core:.3f}, skin dose beyond 1.5 cm "
            f"{100 * tail:.2f} %, axis dose at 1 cm {depth[5]:.4f}"
        )
    for ax, key, title, coordinate, label in (
        (axes[1, 0], "skin", "transported / analytic, skin", x, "x (cm)"),
        (axes[1, 1], "depth", "transported / analytic, central axis", z, "depth (cm)"),
    ):
        a, b = results["transport"], results["analytic"]
        if key == "skin":
            num, den = a.dose[:, 45:55, 0].sum(axis=1), b.dose[:, 45:55, 0].sum(axis=1)
            snum = np.sqrt((a.dose_sigma[:, 45:55, 0] ** 2).sum(axis=1))
            sden = np.sqrt((b.dose_sigma[:, 45:55, 0] ** 2).sum(axis=1))
        else:
            num = a.dose[45:55, 45:55, :].sum(axis=(0, 1))
            den = b.dose[45:55, 45:55, :].sum(axis=(0, 1))
            snum = np.sqrt((a.dose_sigma[45:55, 45:55, :] ** 2).sum(axis=(0, 1)))
            sden = np.sqrt((b.dose_sigma[45:55, 45:55, :] ** 2).sum(axis=(0, 1)))
        keep = den > 0.05 * den.max()
        ratio = np.where(keep, num / np.where(den > 0, den, 1.0), np.nan)
        sigma = ratio * np.sqrt(
            (snum / np.where(num > 0, num, 1.0)) ** 2 + (sden / np.where(den > 0, den, 1.0)) ** 2
        )
        ax.plot(coordinate, ratio, color="C2")
        ax.fill_between(coordinate, ratio - sigma, ratio + sigma, color="C2", alpha=0.3)
        ax.axhline(1.0, color="k", lw=0.5)
        ax.set_title(title)
        ax.set_xlabel(label)
        if key == "depth":
            print(
                f"transported / analytic on the axis: first 1 cm {np.nanmean(ratio[:5]):.4f}, "
                f"5-15 cm {np.nanmean(ratio[25:75]):.4f}"
            )
    axes[0, 0].set_title(f"{ENERGY_MEV:g} MeV spot after {NOZZLE_CM:g} cm of air: skin profile")
    axes[0, 0].set_xlabel("x (cm)")
    axes[0, 1].set_title("central-axis depth dose")
    axes[0, 1].set_xlabel("depth (cm)")
    for ax in axes[0]:
        ax.set_ylabel("dose / transported maximum")
        ax.legend()
    out = Path(__file__).with_suffix(".png")
    fig.savefig(out, dpi=120)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
