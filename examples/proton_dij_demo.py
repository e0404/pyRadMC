"""A scanned proton plan with dose, LET and RBE from influence matrices (prototype).

Two fields of scanned proton spots, each a stack of energy layers, treat a tumour against
the spine in a body phantom with a lung. The ion engine computes one influence matrix per
field; an optimizer picks the spot weights on physical dose; the same matrices then give
the plan's dose-averaged LET and its RBE-weighted dose. Renders one figure
(``proton_dij_demo.png``, saved beside this script):

- **Top left**: three single spots forward-calculated on their own, side view.
- **Top right**: the optimized plan's physical dose, in percent of the prescription.
- **Bottom left**: the plan's dose-averaged LET, where the dose is above 5 %.
- **Bottom right**: dose-volume histograms of the tumour, a 1 cm rim around it and the
  spine, physical (solid) and with a variable RBE (dashed; Wedenberg's model for
  alpha/beta = 2 Gy, relative to 1.1 times the dose).

Proton transport is a prototype (``docs/proton-prototype.md``) and not validated.

Run it from the repository root (requires the ``examples`` and ``warp`` extras)::

    python examples/proton_dij_demo.py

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
from scipy.sparse import csc_array, hstack

from pyradmc.backends.ion_results import MEV_PER_G_TO_GY, IonDijResult, rbe_weighted_dose
from pyradmc.backends.warp.ion_engine import IonWarpEngine
from pyradmc.data.ions import PROTON, AnalyticIonData, IonTables, WedenbergModel, build_ion_tables
from pyradmc.data.materials import AIR, CORTICAL_BONE, LUNG, WATER
from pyradmc.geometry.grid import VoxelGrid
from pyradmc.geometry.ion_spot import IonSpotBeamletSource
from pyradmc.scoring.ions import LETd, LinearQuadratic

SEED = 20261228

# Reference dataviz palette (validated): categorical slots 1-3, neutral ink.
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
GRID_LINE = "#e5e4e0"
SERIES = ["#2a78d6", "#1baf7a", "#eda100"]  # blue, aqua, yellow

SHAPE = (128, 40, 88)  # x: left-right, y: along the patient, z: front-back
VOXEL_CM = 0.25
SIZE = tuple(n * VOXEL_CM for n in SHAPE)
TUMOUR = (17.6, SIZE[1] / 2, 13.6)
TUMOUR_RADIUS_CM = 1.75
SPOT_PITCH_CM = 0.5
LAYER_PITCH_CM = 0.4  # water
MARGIN_CM = 0.5
PRESCRIPTION_GY = 2.0  # per fraction, physical dose
ALPHA_X, BETA_X = 0.1, 0.05
BEAMS = {"front": 20.0, "left": 105.0}  # gantry angles, degrees from the front (+z)


def phantom() -> tuple[VoxelGrid, dict[str, np.ndarray]]:
    """Build an elliptical body with a lung, the spine and a tumour beside it."""
    x, y, z = np.meshgrid(*((np.arange(n) + 0.5) * VOXEL_CM for n in SHAPE), indexing="ij")
    cx, cz = SIZE[0] / 2, SIZE[2] / 2
    body = ((x - cx) / 15.0) ** 2 + ((z - cz) / 10.0) ** 2 <= 1.0
    lung = ((x - 9.0) / 4.5) ** 2 + ((z - 11.0) / 6.0) ** 2 <= 1.0
    spine = ((x - cx) / 1.3) ** 2 + ((z - 16.5) / 1.3) ** 2 <= 1.0
    r2 = sum((c - t) ** 2 for c, t in zip((x, y, z), TUMOUR, strict=True))
    tumour = r2 <= TUMOUR_RADIUS_CM**2
    rim = (r2 <= (TUMOUR_RADIUS_CM + 1.0) ** 2) & ~tumour & ~spine

    density = np.full(SHAPE, 0.0012)
    material = np.full(SHAPE, AIR, dtype=np.int32)
    for mask, medium, rho in ((body, WATER, 1.0), (lung, LUNG, 0.26), (spine, CORTICAL_BONE, 1.85)):
        density[mask], material[mask] = rho, medium
    grid = VoxelGrid(shape=SHAPE, spacing=(VOXEL_CM,) * 3, density=density, material=material)
    return grid, {"body": body, "tumour": tumour, "lung": lung, "spine": spine, "rim": rim}


def spot_field(angle: float, grid: VoxelGrid, tables: IonTables) -> IonSpotBeamletSource:
    """Energy layers over the tumour, one spot grid per layer.

    Depths are water-equivalent, ray-traced on each spot's axis with the density alone,
    which is what a planning system refines with stopping-power ratios.
    """
    a = np.radians(angle)
    w = np.array([-np.sin(a), 0.0, np.cos(a)])
    v = np.array([0.0, 1.0, 0.0])
    u = np.cross(v, w)
    energies = np.linspace(40.0, tables.e_max / 1.05, 400)
    ranges = np.array([tables.column(PROTON, WATER, float(e), "range") for e in energies])
    reach = TUMOUR_RADIUS_CM + MARGIN_CM
    offsets = np.arange(-reach, reach + 1e-6, SPOT_PITCH_CM)
    s = np.arange(0.0, 60.0, 0.05)
    centers, picked = [], []
    for a_u in offsets:
        for a_v in offsets:
            half = np.sqrt(max(0.0, reach**2 - a_u**2 - a_v**2))
            if half == 0.0:
                continue
            start = np.array(TUMOUR) - 30.0 * w + a_u * u + a_v * v
            ijk = np.floor((start + s[:, None] * w) / VOXEL_CM).astype(int)
            inside = np.all((ijk >= 0) & (ijk < SHAPE), axis=1)
            density = np.zeros(s.size)
            density[inside] = grid.density[tuple(ijk[inside].T)]
            water = np.cumsum(density) * 0.05
            near, far = np.interp([30.0 - half, 30.0 + half], s, water)
            # Whole layers of the machine, shared by all spots of the field.
            layers = np.arange(np.ceil(near / LAYER_PITCH_CM), far / LAYER_PITCH_CM)
            for energy in np.interp(layers * LAYER_PITCH_CM, ranges, energies):
                centers.append(start)
                picked.append(energy)
    e = np.array(picked)
    # Spots shrink with energy, converge slightly and have about 0.8 % energy spread.
    return IonSpotBeamletSource(
        e, np.array(centers), 0.35 + 15.0 / e, 0.35 + 15.0 / e,
        divergence_u=0.003, divergence_v=0.003, correlation_u=-0.5, correlation_v=-0.5,
        energy_spread=0.008 * e, direction=w, u_axis=u, v_axis=v,
    )  # fmt: skip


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
    weights = point = np.ones(dose.shape[1])
    momentum = 1.0
    for _ in range(1500):  # accelerated projected gradient on a small quadratic
        new = np.maximum(0.0, point - step * (hessian @ point - gradient_0))
        following = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * momentum**2))
        point = new + (momentum - 1.0) / following * (new - weights)
        weights, momentum = new, following
    return weights * scale


def run_all() -> dict:
    """Forward spots, one matrix per field, the plan, and its LET and RBE."""
    grid, masks = phantom()
    tables = build_ion_tables(AnalyticIonData(), 200.0, materials=[WATER, AIR, LUNG, CORTICAL_BONE])
    cuda = wp.is_cuda_available()
    scorers = [LETd(), LinearQuadratic(WedenbergModel(ALPHA_X, BETA_X))]
    engine = IonWarpEngine(grid, tables, device="cuda:0" if cuda else "cpu", scorers=scorers)
    histories = 20_000 if cuda else 500

    y = SIZE[1] / 2
    singles = IonSpotBeamletSource(
        [90.0, 125.0, 155.0], [[12.0, y, -5.0], [18.5, y, -5.0], [23.0, y, -5.0]], 0.35, 0.35
    )
    forward = [
        engine.run(singles.field(np.eye(3)[k]), 100 * histories, 10, SEED + k) for k in range(3)
    ]

    fields = {name: spot_field(angle, grid, tables) for name, angle in BEAMS.items()}
    start = time.perf_counter()
    dijs: dict[str, IonDijResult] = {
        name: engine.run_dij(field, histories, 10, SEED + 10 + k)
        for k, (name, field) in enumerate(fields.items())
    }
    seconds = time.perf_counter() - start

    weights = optimize(csc_array(hstack([d.matrix("dose") for d in dijs.values()])), masks)
    split = np.cumsum([d.dose.n_beamlets for d in dijs.values()])[:-1]
    # The scorers' sums add over fields; the averages are formed from the totals.
    total: dict[str, np.ndarray] = {}
    for dij, w in zip(dijs.values(), np.split(weights, split), strict=True):
        for name in ("dose", *dij.sums):
            total[name] = total.get(name, 0.0) + (dij.matrix(name) @ w).reshape(SHAPE)
    unit = PRESCRIPTION_GY / total["dose"][masks["tumour"]].mean()
    dose = unit * total["dose"]
    hit = np.maximum(total["dose"], 1e-300)
    rbe_dose = rbe_weighted_dose(
        dose, total["alpha_sum"] / hit, total["sqrt_beta_sum"] / hit, ALPHA_X, BETA_X
    )
    return {
        "masks": masks,
        "forward": sum(r.dose / r.dose.max() for r in forward),
        "dijs": dijs,
        "dose": 100.0 * dose / PRESCRIPTION_GY,
        "rbe_dose": 100.0 * rbe_dose / (1.1 * PRESCRIPTION_GY),
        "let": total["let_d_sum"] / np.maximum(total["let_d_norm"], 1e-300),
        "protons": unit / MEV_PER_G_TO_GY * weights.sum(),
        "seconds": seconds,
        "histories": histories,
        "device": engine.device,
    }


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
    shown = ax.imshow(image[:, j, :].T, extent=(0.0, SIZE[0], SIZE[2], 0.0), **kwargs)
    centres = [(np.arange(n) + 0.5) * VOXEL_CM for n in (SHAPE[0], SHAPE[2])]
    for name in ("body", "lung", "spine", "tumour"):
        dark = name == "tumour"
        ax.contour(*centres, masks[name][:, j, :].T.astype(float), levels=[0.5],
                   linestyles="--" if dark else "-", colors=[INK if dark else INK_SECONDARY],
                   linewidths=1.4 if dark else 0.7)  # fmt: skip
    ax.set_xlabel("x (cm)", fontsize=9, color=INK)
    ax.set_ylabel("z (cm)", fontsize=9, color=INK)
    bar = plt.colorbar(shown, ax=ax, fraction=0.03, pad=0.03)
    bar.set_label(label, fontsize=8, color=INK)
    bar.ax.tick_params(labelsize=7, colors=INK_SECONDARY)


def dvh_panel(ax: Axes, data: dict) -> None:
    """Cumulative histograms: physical dose solid, RBE-weighted dose dashed."""
    ax.grid(color=GRID_LINE, lw=0.6)
    levels = np.linspace(0.0, 140.0, 281)
    for name, color in zip(("tumour", "rim", "spine"), SERIES, strict=True):
        for quantity, style in (("dose", "-"), ("rbe_dose", "--")):
            values = np.sort(data[quantity][data["masks"][name]])
            volume = 100.0 * (1.0 - np.searchsorted(values, levels) / values.size)
            label = name if style == "-" else f"{name}, variable RBE"
            ax.plot(levels, volume, color=color, lw=2.0, ls=style, label=label)
    ax.set_xlim(0.0, 140.0)
    ax.set_ylim(0.0, 102.0)
    ax.set_xlabel("dose (% of prescription)", fontsize=9, color=INK)
    ax.set_ylabel("volume (%)", fontsize=9, color=INK)
    ax.set_title("dose-volume histograms", fontsize=10, color=INK)
    ax.legend(
        frameon=False, fontsize=8, labelcolor=INK, loc="lower left", bbox_to_anchor=(0.03, 0.08)
    )


def main() -> None:
    """Run everything and save the figure beside this script."""
    data = run_all()
    masks = data["masks"]
    fig, axes = plt.subplots(2, 2, figsize=(12.0, 8.2), facecolor=SURFACE)
    for ax in axes.flat:
        _style(ax)
    percent = {"cmap": "Blues", "vmin": 0.0}
    _slice_panel(axes[0, 0], 100.0 * data["forward"], masks, "% of each spot's maximum",
                 vmax=100.0, **percent)  # fmt: skip
    axes[0, 0].set_title("single spots of 90, 125 and 155 MeV", fontsize=10, color=INK)
    _slice_panel(axes[0, 1], data["dose"], masks, "% of prescription", vmax=110.0, **percent)
    axes[0, 1].set_title("optimized plan, two fields", fontsize=10, color=INK)
    let = np.where(data["dose"] > 5.0, data["let"], np.nan)
    _slice_panel(axes[1, 0], let, masks, "dose-averaged LET (keV/um)", vmax=12.0, **percent)
    axes[1, 0].set_title("dose-averaged LET above 5 % dose", fontsize=10, color=INK)
    dvh_panel(axes[1, 1], data)
    fig.tight_layout()
    out = Path(__file__).with_suffix(".png")
    fig.savefig(out, dpi=140, facecolor=SURFACE)
    print(f"saved {out}")

    spots = [d.dose.n_beamlets for d in data["dijs"].values()]
    tumour = data["dose"][masks["tumour"]]
    rbe_tumour = data["rbe_dose"][masks["tumour"]]
    print(f"  device            : {data['device']}")
    print(
        f"  spots             : {' + '.join(map(str, spots))}, {data['histories']:,} protons each"
    )
    print(
        f"  Dij wall clock    : {data['seconds']:.1f} s for dose, LET and RBE matrices "
        f"({sum(spots) * data['histories'] / data['seconds'] / 1e6:.1f} M protons/s)"
    )
    print(f"  protons per 2 Gy  : {data['protons']:.2e}")
    print(
        f"  tumour D98 / D2   : {np.percentile(tumour, 2):.0f} / {np.percentile(tumour, 98):.0f} %"
    )
    print(f"  tumour mean, RBE  : {rbe_tumour.mean():.0f} % of the dose at a constant RBE of 1.1")
    for name in ("tumour", "spine"):
        hot = masks[name] & (data["dose"] > 5.0)
        print(f"  mean LETd, {name:6s} : {data['let'][hot].mean():.1f} keV/um")


if __name__ == "__main__":
    main()
