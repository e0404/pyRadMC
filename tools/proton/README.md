# Proton prototype: comparison and fit scripts

These scripts produced the numbers in [`docs/proton-prototype.md`](../../docs/proton-prototype.md)
and the constants in `pyradmc/data/ions/`. They are not part of the package and no
test runs them.

| Script | What it does | Needs |
|---|---|---|
| `topas/make_inputs.py`, `topas/run.sh` | write and run the TOPAS cases | TOPAS |
| `compare_topas.py` | range, depth dose, halo and LETd against those runs; plots | TOPAS results, a GPU |
| `plot_neutrons.py` | neutron dose and its effect on the halo, as a figure | TOPAS results, a GPU |
| `geant4/run.sh` | dump cross-sections, reaction products and elastic angles of protons and neutrons | Geant4, CMake |
| `fit_emission.py` | the constants of `ExponentialCascade` | Geant4 dump |
| `fit_elastic.py` | the constants of `elastic_shape` | Geant4 dump |
| `fit_cross_sections.py` | the constants of the nucleon cross-sections | Geant4 dump |
| `average_neutrons.py` | the table of slow neutrons | network |
| `fit_stopping.py` | the constants of the stopping power | network |
| `emission_tables.py` | read Geant4, ICRU 63 or ENDF emission as a `HistogramModel` | the tables |
| `perf.py` | the speed table | a GPU |

The `.sh` scripts are for Linux or WSL; the Python ones run anywhere, from this folder, with
pyradmc installed. The numbers in the document come from OpenTOPAS 4.3 and Geant4 11.4.2.

## Reproduce the comparison

`local_*` folders are git-ignored, so results can stay in the repository's folder:

```bash
python topas/make_inputs.py ../../local_topas cases
sh topas/run.sh ../../local_topas
python compare_topas.py ../../local_topas --plot ../../local_topas
```

`--no-neutrons` drops the neutron dose. The `neutrons` group of `make_inputs.py` gives the dose
with a neutron among its ancestors, for all five cases.

The `origins` and `let` groups of `make_inputs.py` are the runs behind the statements on where
the halo comes from and on TOPAS's two LETd definitions. Run `origins` with `JOBS` set to
the number of cores: those inputs must stay single-threaded, because TOPAS's process filters
miss most of the split otherwise. Splitting this engine's own dose by origin took a patched
kernel, which is not included.

## Reproduce the constants

```bash
sh geant4/run.sh ../../local_geant4
python fit_emission.py ../../local_geant4
python fit_elastic.py ../../local_geant4
python fit_cross_sections.py ../../local_geant4
python fit_stopping.py
python average_neutrons.py ../../local_endf
```

The constants in the code are these results, rounded. The fits call the package's own formulas
with trial constants. `fit_stopping.py` downloads PSTAR from NIST and stores nothing;
`average_neutrons.py` downloads five evaluations from NNDC into the folder it is given.

## Other emission data

```bash
python compare_topas.py ../../local_topas --emission endf --tables DIR
```

`DIR` is the Geant4 dump for `geant4`, MCsquare's `Materials` folder for `icru63`
([source](https://gitlab.com/openmcsquare/MCsquare)), and the unpacked proton sublibrary for
`endf` ([download](https://www.nndc.bnl.gov/endf-b8.0/download.html)). None of these data are
committed: MCsquare is Apache 2.0, but whether that covers the ICRU numbers is unclear, and
the Geant4 licence says nothing about derived tables.
