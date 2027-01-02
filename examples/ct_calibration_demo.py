"""Your own CT calibration, by material name, and what the tissue compositions change.

A calibration is two small ASCII files: CT number to material, and CT number to density. This
script writes them for a scanner of its own with the built-in tissues, reads them back, and
puts them beside the 24-tissue conversion of Schneider, Bortfeld & Schlegel (2000), which
ships with pyRadMC. The figure shows

- the two density curves;
- carbon, oxygen and calcium by CT number, in steps, one per material;
- the depth dose of 12 MeV electrons through soft tissue, spongy bone, lung and dense bone,
  once per conversion and at the **same densities**, so that only the compositions differ;
- the same with a titanium plate in the dense bone, which no CT number describes: its voxels
  are set by hand.

The 24 tissues are given by composition and need the EPICS set. On first run this
**downloads the ~120 MB EPDL/EEDL libraries** into ``~/.cache/pyradmc/epics``. The run uses
the Gaussian multiple-scattering model, because the default model first builds a table of
about half a minute for each new composition. Run from the repository root::

    python examples/ct_calibration_demo.py [--histories N] [--device cpu|cuda:0]

Renders ``ct_calibration_demo.png`` beside this script.
"""

from __future__ import annotations

import argparse
import dataclasses
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from pyradmc import PencilBeamSource, TabulatedCrossSections, WarpEngine
from pyradmc.adapters.ct import (
    HounsfieldCalibration,
    grid_from_hu,
    read_calibration,
    schneider_calibration,
)
from pyradmc.data.derive import derive_material
from pyradmc.data.material_table import MaterialTable
from pyradmc.data.tabulated import build
from pyradmc.data.tabulated.precompile import compile_materials
from pyradmc.geometry.grid import override_region

MATERIAL = """\
HU_from  material
-        air             # everything below the next row
-950     lung
-120     adipose
-20      water
125      cortical_bone
"""
DENSITY = """\
# g/cm^3, from a phantom measurement on this scanner
HU     density
-1000  0.00121
-700   0.29
-90    0.95
0      1.0
240    1.15
1200   1.75
3000   2.85
"""
# CT number of each slab and its thickness in voxels of 1 mm.
SLABS = (
    (30.0, 10, "soft"),
    (300.0, 10, "spongy\nbone"),
    (-750.0, 50, "lung"),
    (1200.0, 10, "bone"),
)
TAIL = (30.0, 20, "soft")
VOXEL_CM = 0.1
PLATE = slice(72, 76)  # voxels of the titanium plate, in the dense bone
OWN, SCHNEIDER, IMPLANT = "#257de0", "#f47230", "#00b894"
ELEMENTS = (("C", 6, "#008a17"), ("O", 8, "#ee7fac"), ("Ca", 20, "#6a4ce2"))


def depth_dose(
    calibration: HounsfieldCalibration, data, histories: int, device: str, implant: bool
):
    """Return the laterally integrated depth dose of 12 MeV electrons through the slabs."""
    column = np.concatenate([np.full(n, hu) for hu, n, _ in (*SLABS, TAIL)])
    grid = grid_from_hu(
        column.reshape(1, 1, -1),
        (40.0, 40.0, VOXEL_CM),
        calibration=calibration,
        origin=(-20.0, -20.0, 0.0),
    )
    if implant:
        mask = np.zeros(grid.shape, dtype=bool)
        mask[:, :, PLATE] = True
        grid = override_region(grid, mask, material="titanium", density=4.54)
    source = TabulatedCrossSections(data, grid.max_density_by_material())
    beam = PencilBeamSource(12.0, (0.0, 0.0, -1.0), (0.0, 0.0, 1.0))
    engine = WarpEngine(grid, source, device=device)
    result = engine.run(
        beam,
        n_histories=histories,
        n_batches=10,
        seed=5,
        primary_kind="electron",
        msc_model="gaussian",
    )
    return result.dose.ravel()


def main() -> None:
    """Read both calibrations, transport through both, and draw the figure."""
    import warp as wp

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--histories", type=int, default=400_000)
    parser.add_argument("--device", default="cuda:0" if wp.is_cuda_available() else "cpu")
    parser.add_argument("--cache-dir", type=Path, default=None, help="EPICS library cache")
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as folder:
        material, density = Path(folder) / "hu_material.txt", Path(folder) / "hu_density.txt"
        material.write_text(MATERIAL, encoding="utf-8")
        density.write_text(DENSITY, encoding="utf-8")
        own = read_calibration(material, density)
    schneider = schneider_calibration()
    # The paper's tissues with this scanner's densities: how to use them on your own CT.
    tissues = dataclasses.replace(
        schneider,
        density_hu=own.density_hu,
        density_values=own.density_values,
        material_table=MaterialTable(
            (*schneider.material_table, derive_material("titanium", 4.54, ((22, 1.0),)))
        ),
    )

    libraries = [
        build.download_library(which, args.cache_dir).read_text(encoding="latin-1")
        for which in ("epdl", "eedl")
    ]
    data = {
        calibration.material_table: compile_materials(
            *libraries, material_table=calibration.material_table, e_max=15.0
        )
        for calibration in (tissues, own)
    }
    doses = {
        label: depth_dose(
            calibration, data[calibration.material_table], args.histories, args.device, implant
        )
        for label, calibration, implant in (
            ("24 tissues", tissues, False),
            ("5 built-in tissues", own, False),
            ("24 tissues, titanium plate", tissues, True),
        )
    }

    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False})
    figure, (left, middle, right) = plt.subplots(1, 3, figsize=(15, 4.4), layout="constrained")
    hu = np.arange(-1000, 1601)
    left.plot(hu, own.density(hu), color=OWN, lw=2, label="this scanner, from the file")
    left.plot(own.density_hu[:-1], own.density_values[:-1], "o", color=OWN, ms=7)
    left.plot(hu, schneider.density(hu), color=SCHNEIDER, lw=2, label="Schneider et al. 2000")
    left.set(xlabel="CT number / HU", ylabel="Density / (g/cm³)", title="CT number to density")
    left.legend(frameon=False)

    for symbol, z, colour in ELEMENTS:
        for calibration, style, width in ((own, ":", 1.6), (schneider, "-", 2.0)):
            rows = calibration.material_table
            weight = np.array([100.0 * dict(row.composition).get(z, 0.0) for row in rows])
            weight = weight[calibration.material(hu)]
            middle.plot(hu, weight, color=colour, ls=style, lw=width)
        middle.text(1630, weight[-1], symbol, va="center", weight="bold")
    middle.plot([], [], color="0.3", lw=2, label="24 tissues")
    middle.plot([], [], color="0.3", lw=1.6, ls=":", label="5 built-in tissues")
    middle.set(xlabel="CT number / HU", ylabel="Weight / %", title="CT number to composition")
    middle.legend(frameon=False, loc="upper right")

    depth = VOXEL_CM * (np.arange(len(doses["24 tissues"])) + 0.5)
    top = doses["24 tissues"].max()
    for (label, dose), colour, style in zip(
        doses.items(), (SCHNEIDER, OWN, IMPLANT), ("-", "--", "-."), strict=True
    ):
        right.plot(depth, 100 * dose / top, color=colour, lw=2, ls=style, label=label)
    start = 0.0
    for index, (_, voxels, name) in enumerate((*SLABS, TAIL)):
        if index % 2:
            right.axvspan(start, start + VOXEL_CM * voxels, color="0.94", zorder=0)
        right.text(
            start + 0.5 * VOXEL_CM * voxels,
            112,
            name,
            ha="center",
            va="top",
            fontsize=8,
            color="0.3",
        )
        start += VOXEL_CM * voxels
    right.set(
        xlabel="Depth / cm",
        ylabel="Dose to medium / % of maximum without plate",
        title="12 MeV electrons, same densities",
        xlim=(0, start),
        ylim=(0, 115),
    )
    right.legend(frameon=False, loc="lower left")

    target = Path(__file__).with_suffix(".png")
    figure.savefig(target, dpi=150)
    print(f"wrote {target}")
    start = 0
    for _, voxels, name in SLABS:
        part = slice(start, start + voxels)
        ratio = doses["24 tissues"][part].mean() / doses["5 built-in tissues"][part].mean()
        label = name.replace("\n", " ")
        print(f"{label:12} mean dose, 24 tissues against 5: {100 * (ratio - 1):+.1f} %")
        start += voxels


if __name__ == "__main__":
    main()
