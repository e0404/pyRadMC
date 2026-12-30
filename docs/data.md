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
ICRU-37 Berger-Seltzer electron stopping. Covers the whole material registry.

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
Neither version-1 nor version-2 files are reused. The first run builds fresh
tables: the measured 51 x 153 node clinical window took about 55 s with 16 workers
and occupied 32 MB. Geometry and source changes then extend its window.
Builds made through build_gs_grid with explicit grid-constant overrides remain
in memory. A
cache write failure in either backend logs a warning and retains the tables in memory.

The tabulated (EPICS) source shapes its tables with EEDL's spin factor, one law per
material composition (see the
[decision](decisions.md#spin-factor-in-the-tabulated-gs-shape-2026-12-18)). Each law
has its own file beside the screened-Rutherford one, keyed by the same identity plus
the law's construction version and composition; the analytic source's file is
unchanged. A first tabulated run therefore builds one grid per distinct material
present: for a 20 MeV window, 82 s with 16 workers for water alone (37 s for the
spin-free grid) and 254 s for water, cortical bone and lung, 22 MB per law on disk.
Warp uploads one block of eta columns per law.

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

## Nuclear data for protons and ions

The same rule holds for nuclear data (maintainer decision, 2026-12-29): evaluated libraries
are not shipped. A library that can be downloaded is to be fetched, verified and cached on
your machine like EPICS; one you already have is to be named by an argument or an environment
variable. The proton prototype runs on its analytic source by default. **One route is built:**
`Geant4IonData` reads nucleon cross-sections from a local `G4PARTICLEXS` folder, given as an
argument or by Geant4's own variable `G4PARTICLEXSDATA`. The candidates:

| Source | Route | What it offers |
|---|---|---|
| ENDF/B-VIII.0, proton sublibrary | download from NNDC (14 MB) | cross-sections and emission spectra up to 150 MeV, independent of Geant4 |
| Geant4 data sets (G4PARTICLEXS, G4NDL) | an installed Geant4 (G4PARTICLEXS built), or CERN's download | proton and neutron cross-sections |
| Emission spectra sampled from Geant4 | generated with an installed Geant4 (`tools/proton/geant4`) | up to 250 MeV; what the built-in formula is fitted to |

The analytic source itself holds formulas and constants, and one small table where no formula
works: neutron cross-sections of five elements below 20 MeV, averaged from ENDF/B-VIII.0 onto 12
energies. The comment at each fit and at the table names the data, the date and the script in
`tools/proton/` that makes it again.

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
