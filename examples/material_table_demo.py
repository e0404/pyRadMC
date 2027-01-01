"""A CT with a material table of its own, read from a text file.

Writes a small ASCII material table, air first and under names of its own, and maps a
synthetic CT slab (soft tissue, fat, lung, bone) onto it. A 6 MeV photon beam is then
transported twice: once over this table and once over the built-in registry. The indices
in the voxels differ, the materials do not, so the two depth-dose curves are the same bit
for bit, which the script checks. The table with every value filled in is written beside
the figure, the form to archive with a plan. Mixing the two tables is refused.

Needs no downloads (analytic cross-sections). Run from the repository root::

    python examples/material_table_demo.py [--histories N] [--device cpu|cuda:0]

Renders ``material_table_demo.png`` and ``material_table_demo.json`` beside this script.
"""

from __future__ import annotations

import argparse
import dataclasses
import tempfile
from itertools import pairwise
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from pyradmc import AnalyticCrossSections, ParallelBeamSource, WarpEngine
from pyradmc.adapters.ct import DEFAULT_CALIBRATION, HounsfieldCalibration, grid_from_hu
from pyradmc.data.material_table import read_material_table, write_material_table

TABLE = """\
# the materials of this CT; "-" takes the material of the row's own name
name          material
outside       air
lung          -
fat           adipose
soft_tissue   water
bone          cortical_bone
"""
# HU of each slab and its thickness in voxels of 2.5 mm.
SLABS = ((20.0, 12), (-100.0, 8), (900.0, 6), (-750.0, 28), (20.0, 26))
SPACING_CM = (0.5, 0.5, 0.25)


def depth_dose(calibration: HounsfieldCalibration, histories: int, device: str):
    """Transport the beam through the slab phantom; return the grid and its depth dose."""
    column = np.concatenate([np.full(n, hu) for hu, n in SLABS])
    hu = np.broadcast_to(column, (20, 20, column.size))
    grid = grid_from_hu(hu, SPACING_CM, calibration=calibration, origin=(-5.0, -5.0, 0.0))
    source = AnalyticCrossSections(
        grid.max_density_by_material(), material_table=grid.material_table
    )
    beam = ParallelBeamSource(energy=6.0, x_range=(-3.0, 3.0), y_range=(-3.0, 3.0), z=-1.0)
    engine = WarpEngine(grid, source, device=device)
    result = engine.run(beam, n_histories=histories, n_batches=10, seed=7)
    return grid, result.dose[7:13, 7:13].mean(axis=(0, 1))


def main() -> None:
    """Run both tables, compare them, and draw the figure."""
    import warp as wp

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--histories", type=int, default=1_000_000)
    parser.add_argument("--device", default="cuda:0" if wp.is_cuda_available() else "cpu")
    args = parser.parse_args()
    here = Path(__file__).resolve().parent

    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "ct_materials.txt"
        path.write_text(TABLE, encoding="utf-8")
        table = read_material_table(path)
    # The default HU bins, low to high, now point at rows of this table.
    bins = ("outside", "lung", "fat", "soft_tissue", "bone")
    calibration = dataclasses.replace(
        DEFAULT_CALIBRATION,
        material_indices=tuple(table.index(name) for name in bins),
        material_table=table,
    )
    grid, dose = depth_dose(calibration, args.histories, args.device)
    _, registry_dose = depth_dose(DEFAULT_CALIBRATION, args.histories, args.device)
    print("same dose, bit for bit:", np.array_equal(dose, registry_dose))
    print("wrote", write_material_table(table, here / "material_table_demo.json"))
    try:
        WarpEngine(grid, AnalyticCrossSections(), device=args.device)
    except ValueError as error:
        print("mixing the tables is refused:", error)

    depth = (np.arange(dose.size) + 0.5) * SPACING_CM[2]
    figure, axis = plt.subplots(figsize=(8, 4.5), layout="constrained")
    rows = grid.material[0, 0]
    edges = np.flatnonzero(np.diff(rows, prepend=-1, append=-1))
    colors = {"lung": "#dbe9f6", "fat": "#fdf0c8", "soft_tissue": "#f6dcd6", "bone": "#dddddd"}
    top = 1.18 * dose.max()
    for start, stop in pairwise(edges):
        name = table.names[rows[start]]
        axis.axvspan(start * SPACING_CM[2], stop * SPACING_CM[2], color=colors[name], lw=0)
        middle = 0.5 * (start + stop) * SPACING_CM[2]
        axis.text(middle, 0.96 * top, f"{name}\nindex {rows[start]}", ha="center", va="top")
    axis.plot(depth, dose, color="C0", lw=2, label="table read from the text file")
    axis.plot(depth[::3], registry_dose[::3], "k.", label="built-in registry")
    axis.set(xlim=(0.0, depth[-1]), ylim=(0.0, top), xlabel="depth (cm)")
    axis.set_ylabel("dose per history (Gy)")
    axis.set_title("Own material table, same materials: 6 MeV photons, 6 x 6 cm")
    axis.legend(loc="lower right")
    figure.savefig(here / "material_table_demo.png", dpi=150)
    print("wrote", here / "material_table_demo.png")


if __name__ == "__main__":
    main()
