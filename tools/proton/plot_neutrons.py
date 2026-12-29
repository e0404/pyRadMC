"""Draw the neutron dose of the five cases against TOPAS, and what it does to the halo.

Usage: ``python plot_neutrons.py TOPAS_DIR OUTPUT.png``, with the ``cases`` and ``neutrons``
runs of ``topas/make_inputs.py`` in one folder. Needs a GPU.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import warp as wp
from compare_topas import CASES, read_cylinder, read_topas, simulate

TITLES = {
    "p100_water": "100 MeV, water",
    "p150_water": "150 MeV, water",
    "p200_water": "200 MeV, water",
    "p150_bone": "150 MeV, bone at 3 to 6 cm",
    "p150_lung": "150 MeV, lung at 3 to 9 cm",
}
HISTORIES = 3_000_000
TOPAS_HISTORIES = 1.0e5  # of the neutrons group
ON, OFF, INK, MUTED = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e"
STYLE = {
    "axes.axisbelow": True, "axes.edgecolor": "#c3c2b7", "axes.grid": True,
    "axes.labelcolor": MUTED, "axes.spines.right": False, "axes.spines.top": False,
    "grid.color": "#e1e0d9", "grid.linewidth": 0.6, "text.color": INK, "xtick.color": MUTED,
    "ytick.color": MUTED,
}  # fmt: skip


def draw(column: np.ndarray, case: str, folder: Path) -> None:
    """Fill one column: dose by depth in 5 mm bins, 98 % radius in 1 cm bins."""
    on, off = (simulate(case, HISTORIES, neutrons=flag) for flag in (True, False))
    topas = read_topas(folder, case)
    reference = read_cylinder(folder / f"neutrons_{case}_Neu.csv") / TOPAS_HISTORIES
    n = on.energy.shape[0] // 5 * 5

    def per_mm(energy: np.ndarray) -> np.ndarray:
        """Return keV per proton and mm of depth."""
        return np.asarray(1.0e3 * energy.sum(1)[:n].reshape(-1, 5).mean(1))

    dose, halo = column
    z = np.arange(2.5, n, 5.0) / 10.0
    dose.plot(z, per_mm(reference), "o", mfc="none", mec=INK, ms=4, mew=0.9, label="TOPAS")
    dose.plot(z, per_mm(on.energy - off.energy), color=ON, lw=2, label="this engine")
    dose.set_title(TITLES[case], loc="left", fontsize=11)
    dose.set_ylim(0.0, 1.25 * per_mm(reference).max())

    peak = int(topas.energy.sum(1).argmax())
    spans = [(start, start + 10) for start in range(5, peak - 14, 10)]
    expected = np.array([topas.radius(0.98, *span) for span in spans])
    halo.axhline(0.0, color=INK, lw=1)
    for maps, color, label in ((off, OFF, "without neutrons"), (on, ON, "with neutrons")):
        radius = np.array([maps.radius(0.98, *span) for span in spans])
        centres = [(start + 5) / 10.0 for start, _ in spans]
        halo.plot(centres, 100.0 * (radius / expected - 1.0), color=color, lw=2, label=label)
    halo.set_ylim(-20.0, 10.0)
    halo.set_xlabel("depth (cm)")
    slab = CASES[case][2]
    for ax in column:
        ax.set_xlim(0.0, n / 10.0)
        if slab is not None:
            ax.axvspan(0.1 * slab[2], 0.1 * slab[3], color="#efeee9", zorder=0)


def main() -> None:
    """Draw every case."""
    folder, output = Path(sys.argv[1]), Path(sys.argv[2])
    wp.config.quiet = True
    plt.rcParams.update(STYLE)
    fig, axes = plt.subplots(2, len(TITLES), figsize=(17, 7.2))
    for column, case in zip(axes.T, TITLES, strict=True):
        draw(column, case, folder)
    axes[0, 0].set_ylabel("neutron dose\n(keV per proton and mm)")
    axes[1, 0].set_ylabel("98 % radius,\ndifference from TOPAS (%)")
    axes[0, 0].legend(frameon=False, loc="upper left")
    axes[1, 0].legend(frameon=False, loc="lower right")
    fig.tight_layout(h_pad=2.0)
    fig.savefig(output, dpi=120)


if __name__ == "__main__":
    main()
