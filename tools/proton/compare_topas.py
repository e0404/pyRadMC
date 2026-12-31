"""Compare the proton prototype with the TOPAS runs of ``topas/make_inputs.py``.

Prints, per case, the figures quoted in ``docs/proton-prototype.md``: R80, peak height,
integral depth dose up to 1 cm before the peak, the radii holding half and 98 % of the
dose, and plane-averaged LETd. ``--emission`` swaps the emission model, ``--plot`` draws
the depth curves and the 150 MeV lateral spread.

Usage: ``python compare_topas.py TOPAS_DIR [--emission endf --tables DIR] [--plot DIR]``.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import emission_tables
import numpy as np

from pyradmc.backends.warp.ion_engine import IonWarpEngine
from pyradmc.data.ions import AnalyticIonData, InelasticModel, build_ion_tables
from pyradmc.data.materials import CORTICAL_BONE, LUNG, WATER
from pyradmc.geometry.grid import VoxelGrid
from pyradmc.geometry.ion_spot import IonSpotBeamletSource
from pyradmc.scoring.cylinder import CylindricalScoringGrid

CASES: dict[str, tuple[float, int, tuple[int, float, int, int] | None]] = {
    # energy in MeV, depth in mm, slab: material, density, first and last mm
    "p100_water": (100.0, 120, None),
    "p150_water": (150.0, 200, None),
    "p200_water": (200.0, 320, None),
    "p150_bone": (150.0, 200, (CORTICAL_BONE, 1.85, 30, 60)),
    "p150_lung": (150.0, 240, (LUNG, 0.26, 30, 90)),
}
R_EDGES = np.linspace(0.0, 9.5, 96)  # cm
# Depth windows for the halo, as fractions of the depth of the peak.
WINDOWS = ((0.05, 0.15), (0.15, 0.3), (0.3, 0.5), (0.5, 0.7), (0.7, 0.85), (0.85, 0.95))
READERS = {
    "geant4": emission_tables.geant4,
    "icru63": emission_tables.icru63,
    "endf": emission_tables.endf,
}


@dataclass
class Maps:
    """One code's result, ``[depth mm, ring mm]``."""

    energy: np.ndarray
    """Deposit per primary, MeV."""
    let_d: np.ndarray
    """Dose-averaged LET, keV/um."""

    def r80(self) -> float:
        """Distal 80 % depth of the laterally integrated dose, mm."""
        depth_dose = self.energy.sum(1)
        level = 0.8 * depth_dose.max()
        k = int(depth_dose.argmax())
        j = k + int(np.argmax(depth_dose[k:] < level))
        above, below = depth_dose[j - 1], depth_dose[j]
        return float(j - 0.5 + (above - level) / (above - below))

    def radius(self, share: float, start: int, stop: int) -> float:
        """Radius holding ``share`` of the dose between two depths, mm."""
        rings = self.energy[start:stop].sum(0)
        cdf = np.concatenate(([0.0], np.cumsum(rings))) / rings.sum()
        return float(10.0 * np.interp(share, cdf, R_EDGES))

    def plane_let(self) -> np.ndarray:
        """LETd per depth, weighted by total dose, keV/um."""
        total = np.maximum(self.energy.sum(1), 1.0e-30)
        return np.asarray((self.let_d * self.energy).sum(1) / total)


def read_cylinder(path: Path) -> np.ndarray:
    """Read a TOPAS cylinder scorer's CSV into ``[depth, ring]``."""
    rows = np.loadtxt(path, delimiter=",", comments="#")
    ring, depth = rows[:, 0].astype(int), rows[:, 2].astype(int)
    out = np.zeros((depth.max() + 1, ring.max() + 1))
    out[depth, ring] = rows[:, 3]
    return out


def read_topas(folder: Path, case: str) -> Maps:
    """Read one case, normalized with the history count of its input file."""
    lines = (folder / f"{case}.txt").read_text().splitlines()
    histories = next(line for line in lines if "NumberOfHistoriesInRun" in line)
    return Maps(
        read_cylinder(folder / f"{case}_Edep.csv") / int(histories.split("=")[1]),
        read_cylinder(folder / f"{case}_LETd.csv"),
    )


def simulate(
    case: str, histories: int, inelastic: InelasticModel | None = None, neutrons: bool = True
) -> Maps:
    """Run the Warp engine on one case, water with TOPAS's I = 78 eV."""
    energy, depth, slab = CASES[case]
    grid = VoxelGrid.uniform_water((50, 50, depth), (0.4, 0.4, 0.1), (-10.0, -10.0, 0.0))
    edges = np.linspace(0.0, 0.1 * depth, depth + 1)
    # Built before the slab goes in: its masses stay those of water, and only energies are used.
    cylinder = CylindricalScoringGrid.for_grid(grid, R_EDGES, (0.0, 0.0), edges)
    materials = [WATER]
    if slab is not None:
        material, density, first, last = slab
        grid.density[:, :, first:last] = density
        grid.material[:, :, first:last] = material
        materials.append(material)
    data = AnalyticIonData(mean_excitation_ev={WATER: 78.0}, inelastic_model=inelastic)
    tables = build_ion_tables(data, 1.01 * energy, materials=materials)
    spot = IonSpotBeamletSource(energy, [[0.0, 0.0, -0.01]], 0.0, 0.0).field()
    engine = IonWarpEngine(grid, tables, scoring=cylinder, neutrons=neutrons)
    result = engine.run(spot, histories, 10, seed=7)
    return Maps(result.dose * np.asarray(cylinder.voxel_mass), result.let_d)


def report(case: str, ours: Maps, topas: Maps) -> None:
    """Print one case."""
    a, b = ours.energy.sum(1), topas.energy.sum(1)
    peak = int(b.argmax())
    off = 100.0 * (a / b - 1.0)[: peak - 9]
    depths = [2, peak // 4, peak // 2, 3 * peak // 4, peak - 10, peak]
    spans = [(int(lo * peak), int(hi * peak)) for lo, hi in WINDOWS]
    halo = [100.0 * (ours.radius(0.98, *s) / topas.radius(0.98, *s) - 1.0) for s in spans]
    print(f"{case}: this engine / TOPAS")
    print(f"  R80 {ours.r80():.2f} / {topas.r80():.2f} mm, peak ratio {a.max() / b.max():.3f}")
    print(f"  deposit {a.sum():.2f} / {b.sum():.2f} MeV")
    print(f"  depth dose rms {np.sqrt((off**2).mean()):.2f} %, at most {abs(off).max():.2f} %")
    core = [m.radius(0.5, peak - 10, peak - 9) for m in (ours, topas)]
    print(f"  half the dose, 1 cm before the peak: {core[0]:.2f} / {core[1]:.2f} mm")
    print("  98 % radius, difference in % by share of the depth of the peak:")
    print("   ", "  ".join(f"{100 * lo:.0f}-{100 * hi:.0f}: {h:+.1f}" for (lo, hi), h in
                            zip(WINDOWS, halo, strict=True)))  # fmt: skip
    let = [m.plane_let()[depths] for m in (ours, topas)]
    print("  LETd (keV/um):", "  ".join(f"{z} mm {p:.2f}/{q:.2f}" for z, p, q in
                                         zip(depths, *let, strict=True)))  # fmt: skip


def plot(results: dict[str, tuple[Maps, Maps]], folder: Path) -> None:
    """Draw depth dose, difference and LETd per case, and the lateral spread at 150 MeV."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    folder.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"axes.grid": True, "grid.color": "#e7e7e7", "axes.axisbelow": True,
                         "axes.spines.top": False, "axes.spines.right": False})  # fmt: skip
    dots = {"ls": "", "marker": "o", "ms": 3, "mfc": "none", "mec": "#191919", "mew": 0.7}
    line = {"color": "#257de0", "lw": 1.8}
    fig, axes = plt.subplots(3, len(results), figsize=(3 * len(results), 8), squeeze=False)
    for column, (case, (ours, topas)) in zip(axes.T, results.items(), strict=True):
        a, b = ours.energy.sum(1), topas.energy.sum(1)
        z, peak = 0.1 * (np.arange(b.size) + 0.5), int(b.argmax())
        column[0].plot(z, 10.0 * b, **dots, label="TOPAS")
        column[0].plot(z, 10.0 * a, **line, label="pyradmc prototype")
        column[0].set_title(case, loc="left")
        column[1].plot(z[: peak - 9], 100.0 * (a / b - 1.0)[: peak - 9], **line)
        column[1].set_ylim(-4, 4)
        column[2].semilogy(z[: peak + 3], topas.plane_let()[: peak + 3], **dots)
        column[2].semilogy(z[: peak + 3], ours.plane_let()[: peak + 3], **line)
        column[2].set_xlabel("depth (cm)")
        for ax in column:
            ax.set_xlim(0, z[min(peak + 15, z.size - 1)])
            if CASES[case][2] is not None:
                ax.axvspan(*(0.1 * v for v in CASES[case][2][2:]), color="#efefef", zorder=0)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper right", ncols=2, frameon=False)
    labels = ("energy per depth (MeV/cm)", "dose difference (%)", "LETd (keV/um)")
    for ax, label in zip(axes[:, 0], labels, strict=True):
        ax.set_ylabel(label)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.97))
    fig.savefig(folder / "depth.png", dpi=130)

    if "p150_water" in results:
        ours, topas = results["p150_water"]
        peak = int(topas.energy.sum(1).argmax())
        mid, area = 0.5 * (R_EDGES[1:] + R_EDGES[:-1]), np.pi * np.diff(R_EDGES**2)
        fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.8))
        for k, tint in ((49, "#84b9f3"), (99, "#338ced"), (peak - 3, "#1757ac")):
            window = slice(k - 1, k + 2)
            left.semilogy(mid, 10.0 * topas.energy[window].mean(0) / area, **dots)
            left.semilogy(mid, 10.0 * ours.energy[window].mean(0) / area, color=tint, lw=1.8,
                          label=f"{(k + 0.5) / 10:.1f} cm deep")  # fmt: skip
        left.set(xlim=(0, 6), ylim=(1e-4, 300), xlabel="distance from the axis (cm)",
                 ylabel="dose per proton (MeV/cm^3)")  # fmt: skip
        left.legend(frameon=False)
        z = 0.1 * (np.arange(peak + 1) + 0.5)
        for share in (0.5, 0.9, 0.98):
            for maps, style in ((topas, dots), (ours, line)):
                right.plot(z, [maps.radius(share, k, k + 1) for k in range(peak + 1)], **style)
        right.set(xlabel="depth (cm)", ylabel="radius holding 50, 90 and 98 % (mm)")
        fig.tight_layout()
        fig.savefig(folder / "lateral.png", dpi=130)


def main() -> None:
    """Command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("topas", type=Path, help="folder with the TOPAS inputs and results")
    parser.add_argument("--case", choices=CASES, action="append", help="default: all five")
    parser.add_argument("--histories", type=int, default=2_000_000)
    parser.add_argument("--emission", choices=READERS, help="default: the package's closed form")
    parser.add_argument("--tables", type=Path, help="folder of the emission tables")
    parser.add_argument("--no-neutrons", action="store_true", help="drop the neutron dose")
    parser.add_argument("--plot", type=Path, help="folder for depth.png and lateral.png")
    args = parser.parse_args()
    if (args.emission is None) != (args.tables is None):
        parser.error("--emission and --tables go together")
    model = READERS[args.emission](args.tables) if args.emission else None
    results = {}
    for case in args.case or CASES:
        results[case] = (
            simulate(case, args.histories, model, not args.no_neutrons),
            read_topas(args.topas, case),
        )
        report(case, *results[case])
    if args.plot:
        plot(results, args.plot)


if __name__ == "__main__":
    main()
