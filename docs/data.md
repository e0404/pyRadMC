# Cross-section data

pyRadMC ships **no evaluated cross-section libraries**. There are two sources of
interaction data, and which one you use is a deliberate accuracy decision.

## Analytic

Closed forms anchored to NIST data, no data files, for the low-Z registry media (water,
air, lung, adipose tissue, cortical bone) from 25 keV to 1 GeV. Klein-Nishina without
electron binding; a photoelectric power law per material through XCOM at 50 and 150 keV;
pair production as the material's complete-screening limit times a ratio interpolated
through XCOM anchors up to 1 GeV; no coherent channel. The total attenuation is within
1 % of XCOM above 150 keV and within 7 % below it, where neglecting binding dominates.
Electron stopping is Berger-Seltzer with ESTAR radiative stopping to 1 GeV. Tungsten
has no analytic data: its K edge sits above the photon cutoff.

Good for standing up a calculation, development, and anything where a few percent in the
soft spectrum does not matter. It reports itself honestly in `result.provenance`.

```python
from pyradmc import AnalyticCrossSections
xs = AnalyticCrossSections(geometry_densities=grid.max_density_by_material())
```

## Tabulated

Compiled from the IAEA EPICS 2023 evaluations: EPDL photon cross-sections (sub-percent
against NIST XCOM) including MF=27 coherent form factors, EEDL elastic scattering, and
ICRU-37 Berger-Seltzer electron stopping. Covers the whole material registry, or a
[material table of your own](#your-own-material-table).

```bash
python -m pyradmc.data.tabulated.build --output materials.npz
```

```python
from pyradmc import TabulatedCrossSections
from pyradmc.data.tabulated.format import load_tables

xs = TabulatedCrossSections(load_tables("materials.npz"),
                            geometry_densities=grid.max_density_by_material())
```

The build downloads `EPDL2023.ALL` and `EEDL2023.ALL` (~120 MB) from
[www-nds.iaea.org/epics](https://www-nds.iaea.org/epics/ENDF2023/) and caches them under
`~/.cache/pyradmc/epics`.

## Energy domain

Every source declares the highest energy its data is valid for, `xs.energy_max`, and
it is enforced fail-closed, like the material coverage below: a run whose source
emits above it, a table built above it, and a restricted-range query above it all
raise instead of answering.

- **Analytic:** 1 GeV, the top of its XCOM pair anchors and ESTAR radiative anchors.
- **Tabulated:** the compiled grid's top node, 30 MeV by default. A run above it is not
  refused: the engine runs it on the same table widened at launch (see
  [Widening a table at launch](#widening-a-table-at-launch)). To compile a wider table
  yourself, use `--e-max`, for example `--e-max 250`.

A wider compile only **appends** grid nodes. The grids take their spacing from the
30 MeV reference span, so a table compiled for 250 MeV holds every node and every
value of the 30 MeV table unchanged. A lower-energy run gives the same result bit for
bit, because the lookup takes its spacing from the 30 MeV reference span. The exception
is a run whose ceiling lies in the last 0.14 % below the narrower table's top. There,
the range integral reads the narrow table's clamped value above its top, and the two
answers differ by about 1e-9. Electron radiative stopping power is gated against ESTAR
up to 1 GeV for every registry medium.

## Widening a table at launch

A run's energy ceiling is the source's maximum energy, plus the annihilation-in-flight
margin for a positron source under `"bhabha-in-flight"`. When it lies above a tabulated
source's `energy_max`, both engines run it on **the same table, compiled wider**.
This applies to `run`, `run_dij` and `run_dij_device` alike. So a table compiled to the
default 30 MeV also serves a 50 or 250 MeV electron beam.

- **Same table.** Since this release a compiled file carries its build recipe:
  stopping strategy, cuts, node count and grid rule, `e_max`, materials, the SHA-256 of
  the EPICS files, dtype and compiling build. Only `e_max` changes. Before it is used,
  the widened table is checked to repeat every node and value of yours, bit for bit.
- **Rounded up.** The new top is the run's ceiling rounded up to 100, 300 or 1000 MeV,
  so nearby energies share one table. Nothing is widened above 1 GeV, where the
  ESTAR-anchored radiative stopping ends.
- **Compiled once, cached.** The widened table is written to
  `~/.cache/pyradmc/tables/table-<digest>.npz`, where the digest covers the whole
  recipe. Set `PYRADMC_TABLE_CACHE_DIR` to put the cache elsewhere. Entries are written
  atomically and never rewritten; deleting one only costs a recompile. A compile
  takes on the order of ten seconds, most of it reading the libraries.
- **Fetch first.** A run never downloads. Compiling a widened table needs the two
  libraries already in `~/.cache/pyradmc/epics` with their pinned SHA-256. Without
  them the run raises `TableExtensionError`, naming the command that fetches them:

  ```bash
  python -m pyradmc.data.tabulated.build --fetch-only
  ```

  (add `--force-download` to replace a copy that fails its checksum). Libraries kept
  elsewhere are found through `PYRADMC_EPDL_PATH` and `PYRADMC_EEDL_PATH`, each naming
  the file itself, as the validation tier reads them.

  Running the build tool once does the same. A cached widened table needs no library,
  so an offline machine can be given the `tables` cache directory instead.
- **What you see.** Your source object is not changed. The engine logs the widening at
  INFO, records it in the result's `provenance.cross_section_extension`, and keeps the
  widened tables for its later runs.

Some tables cannot be widened: one compiled before recipes existed, one compiled from
unverified libraries, and one compiled with `compile_materials` without its
`libraries=` argument. The run then raises the energy-domain error, which names the
`--e-max` to recompile with.

## Integrity

**Every library is verified against a pinned SHA-256 before it is used** — freshly
downloaded or served from the cache. These bytes *are* the cross-sections: a truncated
transfer, a corrupted cache entry, or a silent upstream revision would otherwise
propagate into every dose the engine computes, and would surface as unexplained drift in
a dose gate rather than as an error.

The check is fail-closed and deliberately awkward to bypass:

- Downloads are hashed **as they stream** and verified **before** the temporary file is
  renamed, so a bad transfer never becomes a cache entry.
- Cache hits are re-hashed, because a file that was correct when written may not be
  correct now.
- `--allow-unverified-library` exists for the case where the IAEA has legitimately
  revised a library. Using it means your tables are not the ones this release validated,
  and the tool says so.

Updating a pinned digest is not maintenance — it changes the cross-sections. Re-run the
validation tier against the new library and record the outcome first.

## Multiple-scattering table cache

Reference and Warp transport share the deterministic Goudsmit-Saunderson grid at
`~/.cache/pyradmc/gs-grid`. Warp precomputes its reachable rectangle; the reference
sampler reads that file on its first node request and retains it in memory. With no
stored coverage, it builds the smallest rectangle containing the requested nodes and
the stored window, reusing every existing node. Short reference runs therefore do
not initialize the full reachable grid. A rectangle can include unrequested interior
nodes; the tradeoff preserves the existing dense format and its eager-grid reader.
The reference sampler requests its four interpolation rows together, extending and
saving once per bracket. Both builders use the same column workers when an extension
adds at least 256 nodes; smaller extensions stay serial.

The cache itself changes startup cost only. Its construction version, build
constants and NumPy feature version identify the file, including the inverse-CDF
resolution, planar constants and clinical angular boundary. Version 3 (2026-12-10)
adopts bounded planar clinical composition and fits the widest-bin tail on
remaining legacy nodes; this construction change moves clinical dose, as recorded
in the [measurement and integration decision](decisions.md#clinical-screening-gs-integration-2026-12-10).
Version 4 (2027-01-01) shares the costly integrals between nodes and materials and moves no
dose measurably ([decision](decisions.md#shared-terms-in-the-gs-table-build-2027-01-01)).
Files of earlier versions are not reused, so the first run after an update builds fresh
tables. Geometry and source changes then extend the window.
Builds made through build_gs_grid with explicit grid-constant overrides remain
in memory. A
cache write failure in either backend logs a warning and retains the tables in memory.

The tabulated (EPICS) source shapes its tables with EEDL's spin factor, one law per
material composition (see the
[decision](decisions.md#spin-factor-in-the-tabulated-gs-shape-2026-12-18)). Each law
has its own file beside the screened-Rutherford one, keyed by the same identity plus
the law's construction version and composition; the analytic source's file is
unchanged. A first tabulated run therefore builds one grid per distinct material
present: for a 20 MeV window with 16 workers, about 30 s for water alone and 75 s for
water, cortical bone and lung, 22 MB per law on disk.
Warp uploads one block of eta columns per law.

**When a table is built.** On the tabulated source, once for every elemental composition
the cache has not seen. The composition must match exactly: a changed weight fraction is a
new law and a new file. A new element matters only through the composition it is part of.
Mass density, mean excitation energy and the geometry are not part of the identity. The analytic
source has one grid for all materials. A higher beam energy, a lower cutoff or longer
steps can widen the window; then only the missing nodes are built.

**Nothing evicts a superseded identity.** A changed construction version, build
constant or NumPy feature release writes a new file and leaves the previous one in
place, so the directory accumulates one grid per identity a machine has ever used.
A grid is as large as the coverage asked of it — about 20 MB in the measured
workload, potentially larger as materials, energies or step lengths widen the
window. Delete any `gs-grid-*.npz` at any time: the only cost is rebuilding the
nodes a later run asks for. Reading a stale file is not a risk, because a grid is
only ever read back under the identity that wrote it.

Writes share the eager builder's thread lock and use atomic replacement, with temporary
files removed after failed saves. Concurrent processes can duplicate deterministic
work, with the last completed file winning;
this affects cache coverage, never node values. CI caches `~/.cache/pyradmc` under the
construction identity and source hash, separated by OS and Python version.
Ordinary reference tests also use this home-directory cache; only tests that redirect
the private cache directory are isolated. Warm-suite timings therefore depend on its
stored coverage.
The [startup measurements](decisions.md#reference-gs-startup) document coverage and
the tradeoff between lazy and eager initialization.

## Licence and provenance

The EPICS libraries are the IAEA's. Their terms of use apply to you as the person who
downloads them, and are not granted by pyRadMC's licence. Nothing derived from them is
redistributed here; the compiled `.npz` is produced on your machine.

Published reference data reproduced in the source — NIST XCOM and ESTAR anchors, ICRU-37
formulations, ICRP/ICRU tissue compositions, Sternheimer coefficients, IUPAC atomic
weights, the Ali & Rogers MV spectrum parameters — is cited at each point of use, and
collected in the repository's `NOTICE` file.

## Materials

The registry carries water, air, lung, adipose tissue, cortical bone (the ICRP/ICRU
reference formulations, so every number is independently checkable), tungsten, and the
W95/Ni3.5/Cu1.5 heavy alloy that MLC leaves are actually made of. Each entry has
elemental mass fractions, an ICRU-37 I-value, exact Sternheimer density-effect
coefficients, and per-material ESTAR radiative anchors: three for the 1–20 MeV fit, and six from 30 MeV to 1 GeV above it.

```python
from pyradmc import MATERIALS, WATER, LUNG, CORTICAL_BONE
```

The analytic source answers for the low-Z media and raises for tungsten — a source that
silently answered for a material it has no data for would be a silent transport bias.

### Your own material table

A voxel names its material by an index into an ordered table. The registry is the default
table. Another one is a text file, one named material per row, in the order you want:

```text
name          material
outside       air
lung          -           # "-": the material of the row's own name
soft_tissue   water
bone          cortical_bone
```

Columns are separated by blanks or commas. A `.json` file with the same two fields works as
well: `{"materials": [{"name": "outside", "material": "air"}, ...]}`.

```python
from pyradmc.data.material_table import read_material_table

table = read_material_table("ct_materials.txt")
grid = VoxelGrid(..., material=indices, material_table=table)
xs = AnalyticCrossSections(grid.max_density_by_material(), material_table=table)
```

A CT calibration takes the same argument ([below](#ct-numbers-to-materials-and-densities)) and
hands the table to its grids. For the EPICS set, compile the table; the file then carries
its materials and `TabulatedCrossSections` needs no further argument:

```bash
python -m pyradmc.data.tabulated.build --output ct.npz --materials ct_materials.txt
```

Everything that holds an index carries its table, and mixing two is refused: the engines
compare the grid's with the source's and with an `AirGap`'s. Jaws, leaves and the air of a
machine head keep the registry's indices, so give the head a source over the registry. Dose
to water needs a row called `water`. Each result records the table
(`result.provenance.material_table`), and `write_material_table` saves it with every value
in full. The order of the rows does not move a dose, apart from float32 rounding in the
angular table keys on the Warp backend with the EPICS set
(`examples/material_table_demo.py`).

#### Change a value, or give a composition

Further columns change single values of a named material, or define one by its elements:

```text
name       material  density  I_eV   H       C        O        F        Ti
water      -         -        78     -       -        -        -        -     # water, I = 78 eV
lung_bulk  lung      0.26     -      -       -        -        -        -     # density effect at 0.26
pmma       -         1.19     74     8.0538  59.9848  31.9614  -        -
ptfe       -         2.2      -      -       24.0183  -        75.9817  -     # I derived
titanium   -         4.54     -      -       -        -        -        100
```

- **Beside a named material**, a filled field replaces the published value and the rest stays.
  If `density` or `I_eV` changes, the density effect follows.
- **Element columns** hold mass fractions or per cent and need a `density`. What is left empty
  is derived. The elements are H, C, N, O, F, Na, Mg, Al, P, S, Cl, Ar, K, Ca, Ti, Fe, Ni, Cu,
  Zn and W.
- **`density`** is the density in g/cm³ at which the density effect is evaluated. It does not
  set the density of a voxel, which comes from the grid.
- **`I_eV`** is the mean excitation energy in eV.
- **`estar`** names a table downloaded from [NIST ESTAR](https://physics.nist.gov/PhysRefData/Star/Text/ESTAR.html),
  relative to the material file. Its radiative stopping power replaces the row's.

How a value is derived, and how well that reproduces ESTAR for 33 elements and compounds:

| Value | Rule | Against ESTAR |
|---|---|---|
| mean excitation energy | additivity with ICRU 37's constituent values | the same number ESTAR derives |
| density effect | Sternheimer's oscillator model, fitted to the usual coefficients | collision stopping within 0.3 %, 0.1–250 MeV |
| radiative stopping | sum of ESTAR's element values by mass | 0.07 % at the tabulated energies |
| changed density or I of a named material | the published curve, shifted | see `shifted_density_effect` |

Additivity is not a measurement. For PMMA, PTFE and calcium fluoride it is 4 to 5 % from the
published mean excitation energy, which moves the collision stopping power by up to 0.8 %. Put
the published value in `I_eV` where there is one.

Photon data of a composition come from EPICS, so such a row needs a compiled table. The analytic
source still answers for a named material with changed values. `row.source` says what was derived
or changed, and `write_material_table` stores the results. `derive_material` in
`pyradmc.data.derive` does the same from Python. See `examples/derived_materials_demo.py`.

A JSON file takes the same rows with the field names of `MaterialData`
(`mean_excitation_mev`, in MeV, and `composition` by element symbol), including its
`sternheimer` coefficients and anchors. To keep such materials for several tables, put them in
a file of their own: `read_named_materials("mine.json")` returns them with the built-in ones, for
`read_material_table(path, named)` or the build's `--named-materials mine.json`. It cannot
redefine a built-in name. Radiative anchors of your own must continue to 1 GeV
(`radiative_high_anchors`), because the range tables integrate past 20 MeV even for a 6 MeV
run. Pair anchors must reach 1 GeV too, or be left out for a material used with the EPICS set
only.

### CT numbers to materials and densities

`read_ct` and `grid_from_hu` take a calibration: CT number to material, in bins, and CT number to
density, as a curve. Each is a small text file. The first one refers to materials by name:

```text
HU_from  material
-        air              # everything below the next row
-950     lung
-120     adipose
-20      water
125      cortical_bone
```

```text
HU     density            # g/cm³, linear between the rows, constant outside
-1000  0.00121
0      1.0
1000   1.6
3000   2.8
```

```python
from pyradmc.adapters.ct import read_calibration, read_ct

calibration = read_calibration("hu_material.txt", "hu_density.txt")
grid = read_ct("ct.nrrd", calibration=calibration)
```

These two files are the default calibration, which is illustrative. Use the density curve
measured on your scanner. Names refer to the built-in materials, or to your own table with
`read_calibration(..., material_table=table)`. A material holds from its number up to the next
row's, and the first row also below its own.

From Python, without files:

```python
calibration = HounsfieldCalibration.from_names(
    density_hu=(-1000, 0, 1200, 3000), density_values=(0.00121, 1.0, 1.75, 2.85),
    material_thresholds=(-950, -120, -20, 125),
    material_names=("air", "lung", "adipose", "water", "cortical_bone"),
)
```

#### The 24 tissues of Schneider et al.

`schneider_calibration()` is the conversion of
[Schneider, Bortfeld & Schlegel (2000)](https://doi.org/10.1088/0031-9155/45/2/314): air, lung,
five steps from fat to soft tissue, mean soft tissue, connective tissue, and fifteen steps of bone. Bone
then gains calcium gradually, where the default calls everything above 125 HU cortical bone.

```python
from dataclasses import replace
from pyradmc.adapters.ct import schneider_calibration

calibration = replace(                     # the paper's tissues, your scanner's densities
    schneider_calibration(),
    density_hu=(-1000, 0, 1200, 3000),
    density_values=(0.00121, 1.0, 1.75, 2.85),
)
data = compile_materials(epdl_text, eedl_text, material_table=calibration.material_table)
```

- **The density curve** of the paper was measured on one scanner. It ends at 1600 HU and holds
  1.964 g/cm³ above, so it does not describe metal (see below).
- **It needs the EPICS set**, because the tissues are given by composition. All rows compile in
  under 10 s. The first run with the default scattering model then builds one table for each
  composition present in the CT, about half a minute each and about 10 minutes for all of them,
  and keeps it on disk.
- **Lung** has its density effect evaluated at 1.05 g/cm³, the density of the tissue, like the
  built-in lung.
- **Against the default**, at the same densities, the mean dose to medium in slabs of a layered phantom
  changes by 0.3 to 1.8 % for 6 MeV photons, and for 12 MeV electrons by 0.5 to 2.3 % except in
  spongy bone at 300 HU, where it is 7 %.

For patient calculations we recommend these tissues with your own density curve. The default
stays the simple one because it needs no EPICS data and no table build.

The three files are in `pyradmc/adapters/schneider2000` and can be copied as templates.

#### Metal and other regions set by hand

A CT number does not tell which metal a voxel holds, and scanners often saturate at 3071 HU. Voxels
above the end of the density curve get its last density, and a warning says how many there are.
Set such a region on the grid, with a mask in the grid's axis order (x, y, z):

```python
from pyradmc.data.derive import derive_material
from pyradmc.data.material_table import MaterialTable
from pyradmc.geometry.grid import override_region

titanium = derive_material("titanium", 4.54, ((22, 1.0),))
calibration = replace(
    calibration, material_table=MaterialTable((*calibration.material_table, titanium))
)
grid = grid_from_hu(hu, spacing, calibration=calibration)
grid = override_region(grid, implant_mask, material="titanium", density=4.54)
```

Either value can be left out, for example for a density override of a target. Build the
cross-section source after the override.

If a CT already has metal painted in with a number of its own, a calibration can name it: a row
`20000 titanium`, and density rows at 19999 and 20000 HU for the step. Do not resample such an image:
a voxel with a tenth of metal would come out at about 2000 HU, which is dense bone.

See `examples/ct_calibration_demo.py`.
