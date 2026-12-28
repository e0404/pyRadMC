"""A very-high-energy electron (VHEE) plan from influence matrices.

Four crossing 200 MeV beams of scanned spots treat a small lung tumour in a thorax-like
phantom. Each beam gives one influence matrix, stored compactly and only inside the body
(``voxel_mask``, ``storage="compact"``), and a small optimizer picks the spot weights.
Renders one figure (``vhee_dij_demo.png``, saved beside this script):

- **Left**: one spot's dose column, side view on a log scale. The electrons cross the
  whole body, and the spot widens with depth.
- **Middle**: the optimized plan dose in the plane of the beams, in percent of the
  prescription. The tumour outline is dashed.
- **Right**: the dose-volume histograms of the tumour, the lungs and the spine.

It prints what the two storage options save. The electrons start 50 cm from the
isocentre and cross the air analytically, the default of ``run_dij``.

Run it from the repository root (requires the ``examples`` and ``warp`` extras)::

    python examples/vhee_dij_demo.py

Runtime is well under a minute on a CUDA GPU; without one it falls back to Warp-CPU with
far fewer histories, and a noisier plan.
"""

from __future__ import annotations

import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import warp as wp
from matplotlib.axes import Axes
from matplotlib.colors import LogNorm
from scipy.sparse import csc_array, hstack

from pyradmc.backends.warp.engine import WarpEngine
from pyradmc.data.analytic import AnalyticCrossSections
from pyradmc.data.materials import AIR, CORTICAL_BONE, LUNG, WATER
from pyradmc.geometry.air_gap import AirGap
from pyradmc.geometry.electron_spot import GaussianElectronSpotBeamletSource
from pyradmc.geometry.grid import VoxelGrid

SEED = 20261224

# Reference dataviz palette (validated): categorical slots 1-3, neutral ink.
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
GRID_LINE = "#e5e4e0"
SERIES = ["#2a78d6", "#1baf7a", "#eda100"]  # blue, aqua, yellow

SHAPE = (120, 48, 80)  # x: left-right, y: along the patient, z: front-back
VOXEL_CM = 0.3
SIZE = tuple(n * VOXEL_CM for n in SHAPE)
TUMOUR = (10.5, SIZE[1] / 2, 11.0)  # cm, in the left lung; also the isocentre
TUMOUR_RADIUS_CM = 1.5
ENERGY_MEV = 200.0
SPOT_SIGMA_CM = 0.3
SPOT_PITCH_CM = 0.5
SPOTS_PER_SIDE = 9
SOURCE_DISTANCE_CM = 50.0
BEAMS = {  # name: beam axis
    "front": (0.0, 0.0, 1.0),
    "back": (0.0, 0.0, -1.0),
    "left": (1.0, 0.0, 0.0),
    "right": (-1.0, 0.0, 0.0),
}


def phantom() -> tuple[VoxelGrid, dict[str, np.ndarray]]:
    """Build an elliptical body with lungs, spine and tumour, and its structure masks."""
    x, y, z = np.meshgrid(*((np.arange(n) + 0.5) * VOXEL_CM for n in SHAPE), indexing="ij")
    cx, cz = SIZE[0] / 2, SIZE[2] / 2
    body = ((x - cx) / 16.0) ** 2 + ((z - cz) / 10.5) ** 2 <= 1.0
    lungs = np.zeros(SHAPE, dtype=bool)
    for side in (-1.0, 1.0):
        lungs |= ((x - cx - side * 7.5) / 5.5) ** 2 + ((z - 11.0) / 6.5) ** 2 <= 1.0
    spine = ((x - cx) / 1.5) ** 2 + ((z - 18.5) / 1.5) ** 2 <= 1.0
    r2 = sum((c - t) ** 2 for c, t in zip((x, y, z), TUMOUR, strict=True))
    tumour = r2 <= TUMOUR_RADIUS_CM**2
    lungs &= ~tumour

    density = np.full(SHAPE, 0.0012)
    material = np.full(SHAPE, AIR, dtype=np.int32)
    for mask, medium, rho in (
        (body, WATER, 1.0),
        (lungs, LUNG, 0.26),
        (spine, CORTICAL_BONE, 1.85),
    ):
        density[mask], material[mask] = rho, medium
    grid = VoxelGrid(shape=SHAPE, spacing=(VOXEL_CM,) * 3, density=density, material=material)
    return grid, {"body": body, "tumour": tumour, "lungs": lungs, "spine": spine}


def spot_field(axis: tuple[float, float, float]) -> GaussianElectronSpotBeamletSource:
    """Place a square of parallel spots centred on the tumour, 50 cm upstream of it."""
    w, v = np.array(axis), np.array([0.0, 1.0, 0.0])
    u = np.cross(v, w)
    offsets = (np.arange(SPOTS_PER_SIDE) - (SPOTS_PER_SIDE - 1) / 2) * SPOT_PITCH_CM
    plane = np.array(TUMOUR) - SOURCE_DISTANCE_CM * w
    centers = [tuple(plane + a * u + b * v) for a in offsets for b in offsets]
    return GaussianElectronSpotBeamletSource(
        ENERGY_MEV, centers, SPOT_SIGMA_CM, SPOT_SIGMA_CM, direction=w, u_axis=u, v_axis=v
    )


def optimize(dose: csc_array, masks: dict[str, np.ndarray]) -> np.ndarray:
    """Non-negative spot weights: 1 in the tumour, as little as possible elsewhere."""
    target = masks["tumour"].ravel()
    rest = masks["body"].ravel() & ~target
    d_target, d_rest = dose.tocsr()[target], dose.tocsr()[rest]
    scale = 1.0 / d_target.sum(axis=1).mean()  # equal weights give a mean of 1
    d_target, d_rest = d_target * scale, d_rest * scale
    hessian = (d_target.T @ d_target).toarray() / target.sum()
    hessian += 0.3 * (d_rest.T @ d_rest).toarray() / rest.sum()
    gradient_0 = np.asarray(d_target.sum(axis=0)).ravel() / target.sum()
    step = 1.0 / np.linalg.eigvalsh(hessian)[-1]
    weights = np.ones(dose.shape[1])
    for _ in range(3000):  # projected gradient descent on a small quadratic
        weights = np.maximum(0.0, weights - step * (hessian @ weights - gradient_0))
    return weights * scale


def run_all() -> dict:
    """Compute one matrix per beam and optimize the spot weights."""
    grid, masks = phantom()
    xs = AnalyticCrossSections(geometry_densities=grid.max_density_by_material())
    margin = SOURCE_DISTANCE_CM + 5.0
    gap = AirGap(lower=tuple(t - margin for t in TUMOUR), upper=tuple(t + margin for t in TUMOUR))
    cuda = wp.is_cuda_available()
    engine = WarpEngine(
        grid=grid, cross_sections=xs, device="cuda:0" if cuda else "cpu", air_gap=gap
    )
    settings = {"n_histories_per_beamlet": 50_000 if cuda else 400, "n_batches": 10}
    fields = {name: spot_field(axis) for name, axis in BEAMS.items()}
    engine.run_dij(fields["front"], n_histories_per_beamlet=100, n_batches=10, seed=SEED)  # warm

    start = time.perf_counter()
    # One seed per beam: calls that share a seed share their noise.
    dijs = {
        name: engine.run_dij(
            field, seed=SEED + i, voxel_mask=masks["body"], storage="compact", **settings
        )
        for i, (name, field) in enumerate(fields.items())
    }
    seconds = time.perf_counter() - start
    plain = engine.run_dij(fields["front"], seed=SEED, **settings)  # for the size comparison

    dose = csc_array(hstack([d.dose_csc() for d in dijs.values()]))
    weights = optimize(dose, masks)
    plan = (dose @ weights).reshape(SHAPE)
    return {
        "masks": masks,
        "dijs": dijs,
        "plain": plain,
        "plan": 100.0 * plan / plan[masks["tumour"]].mean(),
        "seconds": seconds,
        "device": str(engine.device),
        "histories": settings["n_histories_per_beamlet"],
    }


def _bytes(dij) -> int:
    return dij.indices.nbytes + dij.dose.nbytes + dij.sigma.nbytes


def _style(ax: Axes) -> None:
    """Recessive panel styling shared by all axes."""
    ax.set_facecolor(SURFACE)
    ax.tick_params(colors=INK_SECONDARY, labelsize=8)
    for spine in ax.spines.values():
        spine.set_color(GRID_LINE)
    ax.set_axisbelow(True)


def _slice_panel(ax: Axes, image: np.ndarray, masks: dict[str, np.ndarray], label: str, **kwargs):
    """Show one x-z plane with the structure outlines, front of the patient on top."""
    j = int(TUMOUR[1] / VOXEL_CM)
    extent = (0.0, SIZE[0], SIZE[2], 0.0)
    shown = ax.imshow(np.ma.masked_less_equal(image[:, j, :].T, 0.0), extent=extent, **kwargs)
    centres = [(np.arange(n) + 0.5) * VOXEL_CM for n in (SHAPE[0], SHAPE[2])]
    for name, style in (("body", "-"), ("lungs", "-"), ("spine", "-"), ("tumour", "--")):
        outline = masks[name][:, j, :].T.astype(float)
        dark = name == "tumour"
        ax.contour(*centres, outline, levels=[0.5], linestyles=style,
                   colors=[INK if dark else INK_SECONDARY],
                   linewidths=1.4 if dark else 0.7)  # fmt: skip
    ax.set_xlabel("x (cm)", fontsize=9, color=INK)
    ax.set_ylabel("z (cm)", fontsize=9, color=INK)
    bar = plt.colorbar(shown, ax=ax, fraction=0.03, pad=0.03)
    bar.set_label(label, fontsize=8, color=INK)
    bar.ax.tick_params(labelsize=7, colors=INK_SECONDARY)


def dvh_panel(ax: Axes, data: dict) -> None:
    """Cumulative dose-volume histograms."""
    ax.grid(color=GRID_LINE, lw=0.6)
    levels = np.linspace(0.0, 120.0, 241)
    for name, color in zip(("tumour", "lungs", "spine"), SERIES, strict=True):
        values = np.sort(data["plan"][data["masks"][name]])
        volume = 100.0 * (1.0 - np.searchsorted(values, levels) / values.size)
        ax.plot(levels, volume, color=color, lw=2.0, label=name)
    ax.set_xlim(0.0, 120.0)
    ax.set_ylim(0.0, 102.0)
    ax.set_xlabel("dose (% of prescription)", fontsize=9, color=INK)
    ax.set_ylabel("volume (%)", fontsize=9, color=INK)
    ax.set_title("dose-volume histograms", fontsize=10, color=INK)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK, loc="center right")


def main() -> None:
    """Run everything and save the figure beside this script."""
    data = run_all()
    masks, dijs = data["masks"], data["dijs"]

    fig, axes = plt.subplots(
        1, 3, figsize=(15.0, 4.2), facecolor=SURFACE, width_ratios=(1.25, 1.25, 1.0)
    )
    for ax in axes:
        _style(ax)
    column = dijs["front"].column_dense(SPOTS_PER_SIDE**2 // 2)
    peak = column.max()
    _slice_panel(axes[0], 100.0 * column / peak, masks, "% of the spot's maximum",
                 cmap="Blues", norm=LogNorm(vmin=0.01, vmax=100.0))  # fmt: skip
    axes[0].set_title("one 200 MeV spot from the front (log scale)", fontsize=10, color=INK)
    _slice_panel(axes[1], data["plan"], masks, "% of prescription",
                 cmap="Blues", vmin=0.0, vmax=110.0)  # fmt: skip
    axes[1].set_title("optimized plan, four beams", fontsize=10, color=INK)
    dvh_panel(axes[2], data)
    fig.tight_layout()
    out = Path(__file__).with_suffix(".png")
    fig.savefig(out, dpi=160, facecolor=SURFACE)
    print(f"saved {out}")

    spots = sum(d.n_beamlets for d in dijs.values())
    small, plain = _bytes(dijs["front"]), _bytes(data["plain"])
    tumour = data["plan"][masks["tumour"]]
    print(f"  device          : {data['device']}")
    print(f"  spots           : {spots} in {len(dijs)} beams, {data['histories']:,} electrons each")
    print(f"  Dij wall clock  : {data['seconds']:.1f} s")
    print(
        f"  one beam's Dij  : {small / 1e6:.0f} MB masked and compact, {plain / 1e6:.0f} MB plain"
    )
    print(f"  tumour D98 / D2 : {np.percentile(tumour, 2):.0f} / {np.percentile(tumour, 98):.0f} %")
    print(f"  mean lung dose  : {data['plan'][masks['lungs']].mean():.1f} %")


if __name__ == "__main__":
    main()
