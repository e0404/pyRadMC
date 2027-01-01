"""Materials beyond the built-in ones: changed values and bare compositions.

Writes one ASCII material table that changes single values of named materials (water with
another mean excitation energy, lung with the density effect of its bulk density) and gives
others by composition only (PTFE, titanium). It then shows what that does:

- the density effect of the two compositions, derived here, against NIST ESTAR's;
- the collision stopping power of the changed rows relative to the built-in ones;
- a 15 MeV electron depth dose through a lung slab, with lung's density effect at its
  reference density (1.05 g/cm^3) and at the density of the voxels (0.26 g/cm^3).

Needs no downloads (analytic cross-sections, which answer for the changed rows; the two
compositions need a table compiled from EPICS to be transported). Run from the repository
root::

    python examples/derived_materials_demo.py [--histories N] [--device cpu|cuda:0]

Renders ``derived_materials_demo.png`` beside this script.
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from pyradmc import (
    ELECTRON_MASS_MEV,
    AnalyticCrossSections,
    PencilBeamSource,
    VoxelGrid,
    WarpEngine,
)
from pyradmc.data.berger_seltzer import density_effect, restricted_collision_stopping
from pyradmc.data.material_table import NAMED_MATERIALS, MaterialTable, read_material_table

TABLE = """\
name         material  density  I_eV   C        F        Ti
water        -         -        -      -        -        -
water_78     water     -        78     -        -        -
lung         -         -        -      -        -        -
lung_bulk    lung      0.26     -      -        -        -
ptfe         -         2.2      99.1   24.0183  75.9817  -
titanium     -         4.54     -      -        -        100
"""
# NIST ESTAR (doi:10.18434/T4NC7P), density-effect parameter, retrieved 2027-01-01.
ESTAR_ENERGY = (0.1, 0.5, 1.0, 2.0, 6.0, 10.0, 20.0, 50.0, 200.0)
ESTAR_DELTA = {
    "ptfe": (0.0, 0.04753, 0.3541, 0.9383, 2.294, 3.039, 4.155, 5.814, 8.531),
    "titanium": (0.02987, 0.208, 0.427, 0.8184, 1.806, 2.402, 3.388, 4.939, 7.529),
}
LUNG_SLAB = (8, 32)  # voxels of 0.25 cm


def depth_dose(table: MaterialTable, lung: str, histories: int, device: str) -> np.ndarray:
    """Return the laterally integrated dose behind water, lung (row ``lung``) and water."""
    shape = (1, 1, 52)
    density, material = np.ones(shape), np.full(shape, table.index("water"), dtype=np.int32)
    density[..., slice(*LUNG_SLAB)] = 0.26
    material[..., slice(*LUNG_SLAB)] = table.index(lung)
    grid = VoxelGrid(shape, (40.0, 40.0, 0.25), density, material, (-20.0, -20.0, 0.0), table)
    source = AnalyticCrossSections(grid.max_density_by_material(), material_table=table)
    beam = PencilBeamSource(15.0, (0.0, 0.0, -1.0), (0.0, 0.0, 1.0))
    engine = WarpEngine(grid, source, device=device)
    result = engine.run(beam, n_histories=histories, n_batches=10, seed=3, primary_kind="electron")
    return result.dose.ravel()


def main() -> None:
    """Read the table, compare the rows, and draw the figure."""
    import warp as wp

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--histories", type=int, default=200_000)
    parser.add_argument("--device", default="cuda:0" if wp.is_cuda_available() else "cpu")
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "materials.txt"
        path.write_text(TABLE, encoding="utf-8")
        table = read_material_table(path)
    for row in table:
        print(f"{row.name:10} I = {row.mean_excitation_mev * 1e6:5.1f} eV  {row.source}")

    energies = np.geomspace(0.1, 250.0, 80)
    figure, (left, middle, right) = plt.subplots(1, 3, figsize=(14, 4.2), layout="constrained")
    for name, colour in (("ptfe", "tab:blue"), ("titanium", "tab:orange")):
        row = table[table.index(name)]
        delta = [density_effect(e / ELECTRON_MASS_MEV, row.sternheimer) for e in energies]
        left.semilogx(energies, delta, color=colour, label=f"{name}, derived")
        left.plot(ESTAR_ENERGY, ESTAR_DELTA[name], "o", color=colour, label=f"{name}, ESTAR")
    left.set(
        xlabel="Electron energy / MeV", ylabel="Density effect δ", title="Given by composition"
    )
    left.legend(frameon=False)

    for name, base in (("water_78", "water"), ("lung_bulk", "lung")):
        ratio = [
            restricted_collision_stopping(e, table[table.index(name)], e / 2.0)
            / restricted_collision_stopping(e, NAMED_MATERIALS[base], e / 2.0)
            for e in energies
        ]
        middle.semilogx(energies, 100.0 * (np.array(ratio) - 1.0), label=f"{name} / {base}")
    middle.axhline(0.0, color="0.7", linewidth=0.8)
    middle.set(
        xlabel="Electron energy / MeV",
        ylabel="Collision stopping power change / %",
        title="One value changed",
    )
    middle.legend(frameon=False)

    depth = 0.25 * (np.arange(52) + 0.5)
    doses = {
        name: depth_dose(table, name, args.histories, args.device) for name in ("lung", "lung_bulk")
    }
    for name, label in (("lung", "at 1.05 g/cm³ (built-in)"), ("lung_bulk", "at 0.26 g/cm³")):
        right.plot(depth, doses[name] / doses["lung"].max(), label=label)
    right.axvspan(*(0.25 * k for k in LUNG_SLAB), color="0.92", zorder=0)
    right.set(
        xlabel="Depth / cm",
        ylabel="Dose / maximum",
        title="15 MeV electrons, lung's density effect",
        ylim=(0.0, None),
    )
    right.legend(frameon=False, loc="lower left")
    inside = slice(*LUNG_SLAB)
    gain = doses["lung_bulk"][inside].sum() / doses["lung"][inside].sum() - 1.0
    print(f"mean lung dose with the density effect of the voxel density: {100.0 * gain:+.1f} %")

    target = Path(__file__).with_suffix(".png")
    figure.savefig(target, dpi=150)
    print(f"wrote {target}")


if __name__ == "__main__":
    main()
