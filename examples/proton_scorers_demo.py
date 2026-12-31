"""Three definitions of LET, and a scorer of one's own, in one proton run (prototype).

A 150 MeV proton beam in water, scored in one pass with built-in scorers and with one written
here in a dozen lines: the mean quality factor of ICRP Publication 60 (kept in Publication 103),
a function of LET that the engine knows nothing about. Renders one figure
(``proton_scorers_demo.png``, saved beside this script), all quantities over the central 2 cm:

- **Left**: depth dose.
- **Middle**: LET averaged over dose, for protons and for all particles, and over track length.
- **Right**: the custom quantity.

The quality factor belongs to radiation protection; it is here because it is a published
function that is not built in, not as a biological effect in therapy. Proton transport is a
prototype (``docs/proton-prototype.md``) and not validated.

Run it from the repository root (requires the ``examples`` and ``warp`` extras)::

    python examples/proton_scorers_demo.py

Runtime is a few seconds on a CUDA GPU; without one it falls back to Warp-CPU with fewer
histories, and noisier curves.
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import warp as wp

from pyradmc.backends.warp.ion_engine import IonWarpEngine
from pyradmc.data.ions import AnalyticIonData, build_ion_tables
from pyradmc.data.materials import WATER
from pyradmc.geometry.grid import VoxelGrid
from pyradmc.geometry.ion_spot import IonSpotBeamletSource
from pyradmc.scoring.ions import Channel, LETd, LETt, Quantity, TrackPoint

SEED = 20261231
ENERGY_MEV = 150.0
SHAPE, SPACING_CM = (15, 15, 180), (0.4, 0.4, 0.1)

# Reference dataviz palette (validated): categorical slots 1-3, neutral ink.
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
GRID_LINE = "#e5e4e0"
SERIES = ["#2a78d6", "#1baf7a", "#eda100"]  # blue, aqua, yellow


class QualityFactor:
    """Dose-averaged quality factor Q(L), ICRP Publication 60, over all particles."""

    def channels(self) -> tuple[Channel, ...]:
        """One sum: energy times Q."""
        return (Channel("quality_sum", self._value),)

    def quantities(self) -> tuple[Quantity, ...]:
        """Divided by the dose."""
        return (Quantity("quality", "quality_sum", "dose"),)

    @staticmethod
    def _value(point: TrackPoint) -> float:
        if point.let < 10.0:
            return 1.0
        if point.let <= 100.0:
            return 0.32 * point.let - 2.2
        return 300.0 / math.sqrt(point.let)

    def __repr__(self) -> str:
        """Name it for the result's provenance."""
        return "QualityFactor(ICRP 60)"


def simulate() -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Run once; return depths and the curves over the central five by five columns."""
    cuda = wp.is_cuda_available()
    grid = VoxelGrid.uniform_water(SHAPE, SPACING_CM, (-3.0, -3.0, 0.0))
    tables = build_ion_tables(AnalyticIonData(), 160.0, materials=[WATER])
    engine = IonWarpEngine(
        grid, tables, device="cuda:0" if cuda else "cpu",
        scorers=[LETd(), LETd("all", name="let_d_all"), LETt(), QualityFactor()],
    )  # fmt: skip
    spot = IonSpotBeamletSource(ENERGY_MEV, [[0.0, 0.0, -1.0]], 0.3, 0.3, energy_spread=0.8)
    result = engine.run(spot.field(), 4_000_000 if cuda else 20_000, 10, SEED)
    assert result.provenance is not None
    print(f"  scored: {', '.join(result.provenance.scorers)}")
    centre = np.s_[5:10, 5:10]
    dose = result.dose[centre]
    curves = {"dose": dose.sum(axis=(0, 1)) / dose.sum(axis=(0, 1)).max() * 100.0}
    for name, values in result.maps.items():
        # Weighted with the dose: close to, not exactly, the average over the whole region.
        curves[name] = np.average(values[centre], axis=(0, 1), weights=np.maximum(dose, 1e-300))
    return SPACING_CM[2] * (np.arange(SHAPE[2]) + 0.5), curves


def main() -> None:
    """Run and save the figure beside this script."""
    depth, curves = simulate()
    shown = curves["dose"] > 2.0
    panels = [
        ("depth dose", "dose (% of maximum)", [("dose", "")]),
        ("LET in water", "LET (keV/um)", [("let_d_all", "dose-averaged, all particles"),
                                          ("let_d", "dose-averaged, protons"),
                                          ("let_t", "track-averaged, protons")]),
        ("a scorer of one's own", "mean quality factor (ICRP 60)", [("quality", "")]),
    ]  # fmt: skip
    fig, axes = plt.subplots(1, 3, figsize=(13.0, 4.0), facecolor=SURFACE)
    for ax, (title, label, series) in zip(axes, panels, strict=True):
        ax.set_facecolor(SURFACE)
        ax.grid(color=GRID_LINE, lw=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(colors=INK_SECONDARY, labelsize=8)
        for spine in ax.spines.values():
            spine.set_color(GRID_LINE)
        for (name, text), color in zip(series, SERIES, strict=False):
            ax.plot(depth[shown], curves[name][shown], color=color, lw=2.0, label=text)
        ax.set_xlim(0.0, 17.0)
        ax.set_ylim(bottom=0.0)
        ax.set_xlabel("depth (cm)", fontsize=9, color=INK)
        ax.set_ylabel(label, fontsize=9, color=INK)
        ax.set_title(title, fontsize=10, color=INK)
        if len(series) > 1:
            ax.legend(frameon=False, fontsize=8, labelcolor=INK, loc="upper left")
    fig.tight_layout()
    out = Path(__file__).with_suffix(".png")
    fig.savefig(out, dpi=140, facecolor=SURFACE)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
