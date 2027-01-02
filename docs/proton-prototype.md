# Proton transport prototype

**Status: a prototype on a branch, not a supported feature and not certified.** Proton and
ion beams have been in scope since 2026-12-29 (`AGENTS.md` section 1); this page is the study
that decision was based on. Nothing here is validated for any clinical use.

## Where it stands

A dedicated Warp engine transports protons (and, electromagnetically only, heavier ions)
through voxel grids, forward and beamlet by beamlet, and scores dose and any list of
[scorers](#scorers) in one pass: LET, linear-quadratic parameters, a table of your own.

- **Range** is within 0.3 mm of TOPAS (Geant4 11.4.2) from 100 to 200 MeV, in water and
  behind bone and lung slabs. Nothing was fitted to a depth dose.
- **Integral depth dose** up to 1 cm before the peak differs by 0.3 to 0.6 % rms, about
  2 % at most; within the last centimetre by up to 2.9 %. The peak is up to 2 % high.
- **Speed** on a laptop RTX 4070: 13 million protons per second at 150 MeV on 2 mm voxels; an
  influence matrix of 100 spots with 20,000 protons each takes 0.32 s, LET and alpha/beta
  included. See [Speed](#speed).
- **Halo**, neutron dose included: the radius holding 98 % of the dose is within 7 % of TOPAS
  in six depth windows, mostly within 5 %; in single centimetres it is up to 9 % off.
- **What limits accuracy is nuclear and scattering data, not the transport.** The gaps
  below are mostly work on data and validation.

## How it fits the package

It follows the electron path: a spot source, a condensed-history loop in `transport/`
that is the reference, a Warp mirror on the same scalar physics, fixed-point tallies and
the existing Dij assembler.

| Part | Where | Reuses |
|---|---|---|
| Species, stopping, nuclear data, tables | `pyradmc/data/ions/` | material registry |
| Sampling routines | `pyradmc/physics/ion.py` | direction rotation, RNG shim |
| Bi-Gaussian spots and spectra | `pyradmc/geometry/ion_spot.py` | `Source`, `BeamletSource`, `Spectrum` |
| Reference loop and engine | `transport/ion.py`, `backends/ref/ion_engine.py` | voxel stepping |
| Warp kernel and engine | `backends/warp/ion_kernels.py`, `ion_engine.py` | scoring index |
| Tallies, folding, truncation | `backends/warp/ion_scoring.py` | the package's truncation rules, hard and stochastic |
| Scorers | `scoring/ions.py`; biological models in `data/ions/biology.py` | the ion tables' energy grid |
| Results | `backends/ion_results.py` | `DijResult`, `DijAssembler` |

The photon and electron kernels are untouched. The only edit to an existing module
registers `physics/ion.py` with the Warp physics loader. The existing engines refuse a
proton source.

```python
from pyradmc.backends.warp.ion_engine import IonWarpEngine
from pyradmc.data.ions import AnalyticIonData, WedenbergModel, build_ion_tables
from pyradmc.geometry.ion_spot import IonSpotBeamletSource
from pyradmc.scoring.ions import LETd, LinearQuadratic

tables = build_ion_tables(AnalyticIonData(), 200.0)
spots = IonSpotBeamletSource(energies, centers, sigma_u=0.4, sigma_v=0.4,
                             divergence_u=0.003, divergence_v=0.003, energy_spread=1.0)
engine = IonWarpEngine(grid, tables, scorers=[LETd(), LinearQuadratic(WedenbergModel(0.1, 0.05))])
forward = engine.run(spots.field(weights), 1_000_000, 10, seed=1)  # dose, maps["let_d"], ...
dij = engine.run_dij(spots, 20_000, 10, seed=1)                    # sparse matrices
plan = dij.plan(weights)                                        # dose, let_d, alpha, ...
```

`examples/proton_dij_demo.py` runs forward spots, a two-field plan, and its LET and RBE, on a
synthetic phantom:

![Three single spots, an optimized two-field plan, its dose-averaged LET and its dose-volume histograms](assets/proton_dij_demo.png)

## Scorers

**Status: a draft interface.** Dose and its error are always scored. Everything else is a list of
scorers given to the engine, and none of them changes the dose by a bit.

| Scorer | Gives |
|---|---|
| `LETd(particles="source")` | dose-averaged LET; the default, over protons of every generation |
| `LETt(particles="source")` | track-averaged LET |
| `LinearQuadratic(model)` | `alpha`, `sqrt_beta`; `prefix` allows several models in one run |
| `TabulatedScorer(name, table, weight, particles, average)` | any quantity tabulated by element and energy per nucleon |
| a class of your own | whatever its channels and quantities say |

A scorer is two short lists. A **channel** is a sum over track segments of a weight times a
value, `q(ion, energy, LET, tissue)`; the weight is the deposited energy or the path length, and a
filter says which particles count. A **quantity** is a channel over the dose, over another
channel, or per gram. The engine tabulates the values once, and the kernel adds up numbered
columns, so a new quantity needs no kernel code. Channels are linear in the spot weights, so an
influence matrix stores them (`dij.sums`, `dij.matrix(name)`) and `dij.plan(weights)` forms the
quantities.

```python
from pyradmc.data.ions import ElementTable, TabulatedModel
from pyradmc.scoring.ions import LETd, LinearQuadratic, TabulatedScorer

# {Z: (MeV per nucleon, values)}; isotopes share their element's row
z_star = ElementTable({1: (energies, z_h), 2: (energies, z_he)})
engine = IonWarpEngine(grid, tables, tissue=tissue_index, scorers=[
    LETd(),
    LETd("all", name="let_all"),
    LinearQuadratic((tumour_model, TabulatedModel(alpha_table, beta_table))),  # one per tissue
    TabulatedScorer("z_star", z_star),                                     # dose average
    TabulatedScorer("clusters", clusters, weight="path", average=False),   # per gram and proton
])
```

`examples/proton_scorers_demo.py` scores three definitions of LET and a quantity written in the
script, the quality factor of ICRP 60:

![Depth dose, three definitions of LET, and the mean quality factor of a 150 MeV beam](assets/proton_scorers_demo.png)

What fits:

- **LEM and MKM:** alpha and beta tables as `TabulatedModel`, or the saturation-corrected
  dose-mean specific energy as a `TabulatedScorer`, from which alpha follows after the run.
- **Models on lineal-energy spectra (MCF-MKM):** with their value for one ion at one energy
  averaged over its spectrum beforehand. In the MCF MKM (Parisi et al., Int. J. Mol. Sci. 23 (2022)
  12491, doi:10.3390/ijms232012491, equations 3 and 4) alpha is a mean over the dose spectrum d(y)
  and beta is beta_0 times the square of the mean of its correction c(y). Both means are linear in
  d(y), so `LinearQuadratic`, which averages alpha and sqrt(beta) over dose, is that model's own
  rule. Its `sqrt_beta` table is sqrt(beta_0) times the mean of c(y). The spectra are not shipped.
- **Spectra per voxel:** ask the engine for the energy spectrum and form them afterwards, see
  below. As direct channels, one per bin, they cost a deposit each.
- **Nanodosimetry:** cluster yields per path length, as a sum or a track average.

Limits:

- **Recoils and fragments that are not transported** are scored as stopping alphas.
  `build_ion_tables(..., recoil=ion)` takes another ion, but one for all of them. Proton LET does not
  see them; z\* and cluster yields do, and with an alpha they are a rough estimate.
- **Path weighting** divides by the stopping power in the table and weights with the energy: right
  on average, with the straggling of each loss as extra noise. The fluence of a beam is
  reproduced to 0.5 % per plane (test-pinned).
- **Fine spectra** cost 8 bytes per bin, voxel and beamlet in a matrix.
- **A value depends on ion, energy, LET and tissue only,** not on dose, dose rate, direction or the
  particle's history.
- **No error for the sums of a matrix.** Forward runs give one for every quantity.
- **Primaries cannot be told from secondaries** of the same kind.

The provenance holds each scorer's `repr` and a hash of the numbers it gave.

### Energy spectra, and scorers applied after the run

A run can keep the deposited energy of every voxel, or of every entry of an influence matrix, by
particle and energy. Every scorer is a mean over deposits of a function of just these two, so any of
them can be applied to the result, with any parameters and without another run:

```python
from pyradmc.scoring.ion_spectrum import EnergySpectrum

engine = IonWarpEngine(grid, tables, spectrum=EnergySpectrum())
result = engine.run(source, n_histories=10_000_000, n_batches=10, seed=1)

for model in (WedenbergModel(0.1, 0.05), TabulatedModel(alpha_table, beta_table)):
    maps = result.apply(LinearQuadratic(model))   # {"alpha": ..., "sqrt_beta": ...}

result.spectrum.mean(target)   # (particle, passing or stopped, energy node), MeV/g per ion
result.spectrum.matrix         # all voxels, sparse

dij = engine.run_dij(spots, 50_000, 10, seed=1)
dij.apply(LinearQuadratic(model))    # a matrix with these scorers' sums instead
dij.plan_spectrum(weights)           # the spectrum of a plan, as a forward run's
```

`apply` takes the scorers the engine takes, a class of your own included. The dose, its error and
the engine's own scorers do not change by a bit. Both backends keep forward spectra; matrices come
from Warp only.

**Lineal energy.** A `LinealEnergyTable` holds the dose spectrum d(y) of single ions by element and
energy. It serves a microdosimetric model in two ways: averaged over each ion's spectrum beforehand,
or as the spectrum of every voxel, from which the model computes alpha and beta locally:

```python
from pyradmc.data.ions import LinealEnergyTable, TabulatedModel, read_lineal_energy
from pyradmc.scoring.ions import LinealEnergySpectrum

table = read_lineal_energy("spectra.csv")
# or from any code's densities: {Z: (MeV per nucleon, [(y, d), ...])}
table = LinealEnergyTable.from_densities(edges, {1: (e_h, d_h), 2: (e_he, d_he)}, site="...")

model = TabulatedModel(table.mean(alpha_of_y), table.mean(sqrt_beta_of_y))   # two maps
dy = result.apply(LinealEnergySpectrum(table))       # y_0, y_1, ...: the dose in each bin of y
```

The bins of a voxel sum to one. Alpha from the voxel's d(y) equals the scorer that averages each
ion's alpha, to rounding (test-pinned): the model is linear in d(y). The direct one needs two maps instead of one per bin. Energy is kept rather than y because a
deposit has one energy but a whole distribution of y, and because y depends on the site size.

The file is a CSV that a spreadsheet opens. One comment line of JSON carries the bin edges and
where the numbers come from; each row is an ion at an energy and the part of its dose in every bin:

```text
# pyradmc-spectra: {"quantity": "y", "unit": "keV/um", "edges": [0.1, 1, 10, 100], "site": "sphere, r = 0.28 um", "source": "..."}
Z,energy_MeV_u,d1,d2,d3
1,1.0,0.01,0.19,0.8
1,100.0,0.62,0.37,0.01
```

Energies below the table take its first row, those above are refused. `write_lineal_energy` writes
the format. No spectra are shipped. `examples/proton_mcf_mkm_demo.py` makes some with pyRadBio's
`SatoLinealEnergyEngine` and runs its MCF MKM on a proton matrix, with two sizes of the subcellular domain from one run. The
spectra are approximate, and all of it is unvalidated:

![Depth dose, lineal-energy spectra at three depths, and alpha for two domain sizes](assets/proton_mcf_mkm_demo.png)

Against pyRadBio's own evaluation with the same spectra, alpha agrees to 0.2 % and beta to 0.7 % for
single protons and alphas at 37 energies from 0.05 to 180 MeV per nucleon (80 bins, 70 rows), and to
0.06 % and 0.01 % when its model is given the d(y) of 300 voxels of a random plan. That checks the
bookkeeping, not the spectra.

**How it is kept.** 32 energy nodes by default for each particle, passing and stopped tracks apart,
evenly spaced in log energy. A deposit is shared by the two nodes around it, so the transport does
not see how many there are. On the device the nodes live in small pages that are made where the beam
deposits; on the host in a sparse matrix.

**Accuracy.** A scorer's table is replaced by its least-squares fit, linear between nodes. Against
the same scorers in the same run, a 150 MeV spot in water, 2 mm voxels, 1 M protons, voxels above
1 % of the maximum dose, largest error of any voxel (the mean over voxels is below 0.01 % at 32
nodes). Saturating LET is a stand-in for y\*:

| nodes | LETd | LETt | alpha (Wedenberg) | saturating LET | run | device memory used |
|---|---|---|---|---|---|---|
| none | | | | | 0.07 s | |
| 16 | 1.13 % | 0.99 % | 0.18 % | 0.84 % | 0.21 s | 46 MB |
| 24 | 0.46 % | 0.39 % | 0.08 % | 0.34 % | 0.23 s | 56 MB |
| 32 | 0.26 % | 0.20 % | 0.03 % | 0.17 % | 0.25 s | 66 MB |
| 48 | 0.11 % | 0.08 % | 0.01 % | 0.07 % | 0.30 s | 88 MB |

A field of 2028 spots with 10 M protons on 2.1 million voxels takes 2.0 s instead of 0.44 s, uses
0.5 GB of pages (4.3 GB if every node had its memory) and comes home as 0.17 GB (RTX 4070 Laptop).

**In a matrix** the spectra share the dose's voxel indices. Each stored entry has a short list of
nodes, 6 bytes each, whose energies sum to its dose, after roulette too. 32 nodes, 10 batches, same
GPU, hard truncation at 1e-4:

| matrix | without | with spectra | nodes per entry | bytes per entry, dose and error 24 | spectra |
|---|---|---|---|---|---|
| 405 spots, 1e5 protons each, 0.3 M voxels | 2.4 s | 5.2 s | 9.5 | +65 | 1.3 GB |
| 484 spots, 5e4 protons each, 2.1 M voxels | 2.1 s | 4.0 s | 7.6 | +54 | 1.2 GB |

Against scorers given to the engine in the same run, a plan's voxels above 1 % of the maximum dose
differ by at most 0.12 % in LETd and 0.04 % in alpha. A group of spots whose spectra do not fit the
device is run again in halves, which changes no result.

Limits:

- **No error estimate** for what is applied afterwards. Scorers given to the engine have one.
- **Features narrower than the node distance** (a factor of 1.3 in energy with 32 nodes) are smoothed,
  so a sharp bin in LET or y rings a little into its neighbours and can be slightly negative.
- **On a dose grid of its own** a voxel can hold several materials and tissues. Pass `tissue=` to
  `apply`; path-weighted scorers are refused there unless the phantom has one material.
- The run stops with an error if the pages do not fit half of the device's free memory, a matrix if
  those of a single spot do not. The entries used, not the number of voxels, decide.
- **The host's memory** limits a matrix: the spectra take two to three times what dose and error do.
- **Lineal energy by element:** isotopes share a row at the same energy per nucleon, and recoils that
  are not transported count as stopping alphas.
- The rough treatment of untransported recoils is that of the scorers above.

## Physics

| Process | Model | Source |
|---|---|---|
| Stopping power | water with I = 78 eV (ICRU 90), other media as in ICRU 37; Bethe with density effect and a shell correction; Varelas-Biersack form below 1 MeV; Barkas effective charge for ions | closed form, two constants per medium fitted to PSTAR |
| Straggling | shifted log-normal with the exact mean, variance and third cumulant of the collision spectrum | analytic |
| Coulomb scattering | small angles condensed, large angles as discrete screened Rutherford events | analytic |
| Elastic on hydrogen | isotropic in the centre of mass; both protons are followed | closed form fitted to an evaluation |
| Elastic on nuclei | two exponentials in momentum transfer, diffraction peak and wide angles; the recoil stays | closed forms; cross-section fitted to an evaluation, shape to Geant4, for C, N, O, P and Ca |
| Inelastic | cross-section fitted for nucleons, Tripathi's formula for heavier ions; inclusive emission of protons, deuterons, alphas and neutrons | closed form fitted to Geant4's binary cascade for C, N, O, P and Ca, or histograms |
| Neutrons | free flights; elastic on hydrogen and nuclei, reactions | published formulas on hydrogen; on nuclei averaged ENDF/B-VIII.0 below 20 MeV, the nucleon fits above; same emission |

Two interfaces keep the data open. `IonDataSource` supplies stopping, scattering and
cross-sections per species and material. `InelasticModel` supplies emission as histograms
per projectile, product, energy and target; `HistogramModel` reads them from tables.

The energy grid is in equivalent proton energy, so one grid serves every ion.

### Tables or formulas in the kernel

**One kernel, which reads tables only.** Whatever the source, `build_ion_tables` flattens it
once on the host and the kernel interpolates. A formula is a way to fill a table, not a second
backend. Measured on 2026-12-30:

- **Building is cheap:** 0.06 s for water, about 1 s for all seven registry materials. It is not
  worth a cache on disk.
- **Interpolation is exact enough:** within 6e-5 for the stopping power of protons in water from
  1 to 235 MeV, 4e-6 for straggling and 3e-5 for the reaction cross-section. The largest error,
  0.14 %, is on hydrogen scattering, at the kink at 10 MeV below which the formula is held.
- **Formulas would hardly be faster.** Stopping power, straggling and the Coulomb split of water
  take 24 ps as formulas in a kernel and 31 ps from the table (RTX 4070 laptop). A step takes about
  200 ps and needs at most two evaluations, so a formula kernel could save about 7 % at best.
- **Formulas cannot replace every column:** range and track-end averages are integrals,
  emission spectra are inverted histograms, and evaluated data have no formula.

A second kernel would add a second path to validate for those few percent.

### Where data can come from

A source answers four questions (`IonDataSource`) and names an `InelasticModel` for the products.
Sources can be mixed by subclassing: override the channels a data set has, inherit the rest.

| Source | Gives | Route | State |
|---|---|---|---|
| `AnalyticIonData` | everything | built in | default |
| Geant4 `G4PARTICLEXS` | p and n reactions, n elastic, per element | local folder, `G4PARTICLEXSDATA` | `Geant4IonData`, opt-in |
| The same set, d, t, He-3 and alpha reactions | reactions of secondaries and ion beams | same folder | needs emission constants for those projectiles first |
| ENDF/B-VIII.0 proton sublibrary | cross-sections and emission, up to 150 MeV | download, checksum, cache, as for EPICS | read in `tools/proton`, not in the package |
| TENDL, JENDL-5 | as ENDF, other evaluations and energy limits | same ENDF-6 reader | idea; licence to check |
| Spectra sampled from an installed Geant4 | emission up to 250 MeV | `tools/proton/geant4`, then `HistogramModel` | works by script |
| MCsquare `Materials` folder | ICRU 63 emission; stopping powers per material | local folder | emission read in `tools/proton` |
| PSTAR and ASTAR, SRIM, a measured set | stopping power per material | a user's file | idea; a generic table reader would serve all three |

`Geant4IonData("/path/to/G4PARTICLEXS4.0")` replaces the nucleon cross-sections and nothing else;
the set has no proton elastic channel. At 180 MeV in water the integral depth dose moves by at most
0.12 % of its maximum against the default (2 million histories, same random streams). Next in
usefulness: the ENDF route, because it is independent of Geant4.

### Stated approximations

- Knock-on electrons are deposited where they are made.
- Cross-sections on nuclei are one fit in energy and mass number. From 30 to 250 MeV they are
  within 2 to 3 % rms of the evaluation for proton reactions and 3 to 5 % for proton elastic
  scattering, up to 9 % at single energies. At 10 MeV proton reactions are up to 32 % off, where
  ENDF and that evaluation differ by up to a factor of two. Below 20 MeV neutrons use averaged
  evaluated data instead. See `pyradmc/data/ions/nuclear.py`.
- Photons from reactions leave without a dose; their energy is booked. Neutrons are followed
  down to 0.5 MeV; see [Neutron dose](#neutron-dose) for their approximations.
- The elastic shape does not depend on energy: fitted at 70 to 250 MeV, rough below 50.
- Emission is inclusive: every mean is right, but one event conserves energy only on average.
- The emission constants hold for incident protons and neutrons only, and are rough below
  50 MeV. Beyond calcium the yields are held.
- Outside the grid is vacuum. There is no air gap, range shifter or magnetic field.
- Recoils and fragments that are not transported are scored as stopping alphas; see
  [Scorers](#scorers).
- LET is that of unit-density water. For protons, LETd covers primary and secondary protons.

## Comparison with TOPAS

The scripts behind this section, and those that fitted the constants, are in `tools/proton/`.

OpenTOPAS 4.3 with `g4em-standard_opt4`, `QGSP_BIC_HP` and high-precision elastic
scattering, 0.05 mm cuts, water with I = 78 eV on both sides; a zero-width monoenergetic
beam, 1 mm bins, 1 to 2 x 10^5 TOPAS histories and 2 x 10^6 of ours.

| Case | R80, this engine | R80, TOPAS | Peak ratio | Radius holding half the dose, 1 cm before the peak |
|---|---|---|---|---|
| 100 MeV, water | 77.54 mm | 77.60 mm | 1.017 | 1.75 / 1.70 mm |
| 150 MeV, water | 158.42 mm | 158.67 mm | 1.016 | 4.08 / 4.00 mm |
| 200 MeV, water | 260.68 mm | 260.82 mm | 1.003 | 7.12 / 7.01 mm |
| 150 MeV, 3 cm bone at 3 cm | 138.25 mm | 138.44 mm | 1.007 | 4.12 / 4.02 mm |
| 150 MeV, 6 cm lung at 3 cm | 202.86 mm | 203.03 mm | 1.002 | 4.77 / 4.68 mm |

Depth dose, its difference and LETd for the five cases (slabs shaded):

![Depth dose, dose difference and LETd against TOPAS for five cases](assets/proton_topas_depth.png)

Lateral spread at 150 MeV in water:

![Lateral dose profiles at three depths, and the radii holding 50, 90 and 98 % of the dose, against TOPAS](assets/proton_topas_lateral.png)

What the differences come from, tested one at a time at 150 MeV:

- **Transport: converged.** R80 moves by 0.02 mm between steps of 2 % and 20 % of the energy.
- **Electromagnetic physics alone**, against an EM-only TOPAS run: same entrance dose
  (0.545 MeV/mm), peak within 0.5 %, R80 0.2 mm short.
- **Scattering:** the beam core is 2 to 4 % wider than Geant4's, with or without nuclear
  reactions, so it is the Coulomb model. A generalized Highland estimate lies below our
  width at mid-range and above it near the end, so it does not say which is right.
- **Peak height:** the excess appears only with nuclear reactions switched on.
- **Emission spectra** decide the halo and part of the depth dose; see the next section.
- **Halo:** without neutrons the radius holding 98 % of the dose is 2 to 12 % short, with them
  0 to 7 %; see [Neutron dose](#neutron-dose). What is left at 150 MeV in water, 2 to 3 %, is
  mostly the primary's own tail (15.2 against 15.9 mm, 8 to 11 cm deep). Elastic recoils agree.
- **Wide-angle elastic scattering** is what gives the primary that tail. With a single
  exponential the primary's radius was 14.8 mm. The second term was fitted to scattering
  angles sampled from Geant4, not to these doses. A shape tuned to oxygen alone comes
  closer in water (15.7 mm), but has not been checked for other elements.
- **LETd, plateau:** the gap is in TOPAS's default scorer, not in this engine. That scorer
  averages (step deposit)^2 / step length, so straggling adds about T2 / (S l), with T2 the
  energy variance per path and l the step mass. The result depends on the step: for primaries at
  2 to 5 cm it reads 0.74, 0.97 and 1.60 keV/um with no step limit, 0.2 and 0.05 mm. It is larger
  in lung, where steps are light. TOPAS's own `UsePreStepLookup` scores the stopping power
  and reads 0.62 to 0.63 throughout; this engine reads 0.624. In lung the two agree as well
  (0.626 and 0.628). In bone this engine is 11 % higher because it reports LET in water.
- **LETd, peak:** the 7 to 11 % excess is mostly the 0.3 mm shorter range, in a region where
  LETd rises by about 1.7 keV/um per mm. The rest is how a stopping track is averaged:
  over energy here, over length in TOPAS. With both removed the difference is within 2 %.
- An experiment gating LETd should therefore use the stopping-power scorer, with short
  steps near the end of range, where its pre-step value lags.

### Choice of emission spectra

`ExponentialCascade` was refitted to Geant4's proton spectra and mean cosines, not to any
dose: 16 constants for C, N, O, P and Ca. Its first version had angles that ignored the beam
energy, which made the halo 16 to 22 % too wide near the entrance, and no shelf of protons
knocked out near full energy, which made it 6 to 13 % too narrow deeper in. The alternatives,
run through the same five cases without neutrons, and with cross-sections still interpolated
from the evaluation (difference in the radius holding 98 % of the dose):

| Emission model | 5 to 15 % of the range | 50 to 85 % of the range | Depth dose, rms |
|---|---|---|---|
| First closed form | +16 to +22 % | -6 to -13 % | 0.4 to 1.1 % |
| **Refitted closed form (now the default)** | -5 to -13 % | -2 to -9 % | 0.3 to 0.7 % |
| Geant4's own histograms | -4 to -11 % | -3 to -10 % | 0.3 to 0.7 % |
| ICRU 63, from MCsquare's files | -13 to -35 % | -2 to -8 % | 0.5 to 1.0 % |
| ENDF/B-VIII.0, up to 150 MeV | -20 to -39 % | -2 to -12 % | 0.3 to 0.6 % |

The refit does as well as the tables it was fitted to, so a better halo needed the
neutron dose, not a better formula. TOPAS uses the same cascade, which favours the
Geant4-based rows: the spread to ICRU 63 and ENDF is a measure of how uncertain the halo is,
and only measurements can say which is right. The two evaluations agree with each other and
emit far more deuterons from oxygen than Geant4 (10 against 0.1 % of the energy at 150 MeV).

Other codes: MCsquare samples ICRU 63 tables
([source](https://gitlab.com/openmcsquare/MCsquare)); gPMC uses an empirical form with an
angle constant fitted to ICRU data
([Qin et al. 2016](https://pmc.ncbi.nlm.nih.gov/articles/PMC5378691/)); ARCHER tabulates 10^8
simulated Geant4 events
([Li et al. 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC10795429/)); the Mayo Clinic code
runs a cascade on the GPU ([Wan Chan Tseung et al. 2015](https://arxiv.org/pdf/1409.8336)).
ARCHER and the Mayo code neglect neutrons.

### Neutron dose

Neutrons and photons from reactions deposit 0.37 % of the energy at 150 MeV in water (0.46 and
0.07 MeV per proton in TOPAS), but far from the axis, so they matter for the halo. Neutrons are
followed by default; `IonWarpEngine(..., neutrons=False)` drops them and leaves every other
deposit as it was. Photons are not followed: a seventh of the neutron dose.

A neutron is one more queued species. It flies straight between collisions (Woodcock's method,
so voxel faces cost nothing) and knocks a proton out of hydrogen, scatters on a nucleus, or
reacts. Its charged products are transported by the code that was already there.

- **Cross-sections:** on hydrogen effective-range theory and, from 20 MeV, the formula of Charagi
  and Gupta, neither fitted here; at 20 MeV they are 1.4 % below ENDF/B-VIII.0. On nuclei
  ENDF/B-VIII.0 for C, N, O, P and Ca averaged onto 12 energies from 0.5 to 20 MeV, which keeps
  the broad structure and drops the resonances, and from 30 MeV the fits that protons use.
- **Emission:** 17 more constants, fitted to the same Geant4 cascade. Fast neutrons from
  neutrons follow the proton formula unchanged, by charge symmetry; only protons turning into
  neutrons and the reverse, and the evaporation yields, needed new ones.
- **Approximations:** neutron-proton scattering is isotropic in the centre of mass; elastic
  scattering on nuclei takes the protons' momentum transfer; below 0.5 MeV a neutron
  deposits its energy where it is; no radiative capture.

Dose with a neutron among its ancestors, MeV per proton, against separate TOPAS runs:

| Case | TOPAS | This engine | With Geant4's emission tables |
|---|---|---|---|
| 100 MeV, water | 0.140 | 0.154 (+10 %) | 0.141 (+1 %) |
| 150 MeV, water | 0.466 | 0.499 (+7 %) | 0.458 (-2 %) |
| 200 MeV, water | 0.991 | 1.080 (+9 %) | 1.012 (+2 %) |
| 150 MeV, bone slab | 0.557 | 0.560 (0 %) | 0.519 (-7 %) |
| 150 MeV, lung slab | 0.403 | 0.439 (+9 %) | 0.403 (0 %) |

The last column shows that the transport is right and the excess is the emission formula's. In
five rings out to 9.5 cm the closed form is between 3 % low and 18 % high. By depth, in 2 cm
windows, it is at most 18 % high, except in the first 4 cm: up to 56 % there, on a small dose.

![Neutron dose by depth against TOPAS, and the error of the 98 % radius with and without neutrons](assets/proton_topas_neutrons.png)

What it does to the comparison above (difference in the radius holding 98 % of the dose, over
six depth windows from 5 to 95 % of the range, and depth dose rms):

| Case | 98 % radius, without | with | Depth dose, without | with |
|---|---|---|---|---|
| 100 MeV, water | -5.7 to -2.2 % | -4.4 to +1.6 % | 0.32 % | 0.31 % |
| 150 MeV, water | -9.6 to -6.9 % | -4.5 to -2.6 % | 0.36 % | 0.40 % |
| 200 MeV, water | -11.1 to -5.8 % | -6.7 to +1.2 % | 0.76 % | 0.48 % |
| 150 MeV, bone slab | -12.3 to -4.6 % | -4.7 to -0.9 % | 0.49 % | 0.48 % |
| 150 MeV, lung slab | -8.8 to -2.3 % | -4.4 to +1.1 % | 0.49 % | 0.54 % |

The depth dose improves at 200 MeV and hardly changes in the other cases.

Cost: 2 to 3 % more time forward, 1.5 % for the 1156-spot matrix, which gets 6 % more entries.
About one proton in ten makes a neutron at 150 MeV, and a neutron needs a handful of flights
where a proton needs hundreds of steps.

### What carries over to heavier ions

The refit does not stand in the way of ions, but its constants are not a model for them.

- **Reused as it is:** the reactions of the secondary protons an ion beam produces, and the
  histogram format, which can hold a fragment peak at the beam velocity (`x = A_fragment /
  A_projectile`).
- **Reusable in form, with new constants:** evaporation from the target nucleus.
- **New:** the projectile's own fragments, which keep its velocity and carry the dose tail
  behind the Bragg peak. They need a yield per fragment and a narrow momentum spread.
- **Interface:** `InelasticModel.emission` and the emission tables have known the projectile
  since neutrons came in, so an ion is one more block of rows. The angular form must still
  allow narrower cones: it is capped at a mean cosine of 0.995, about 6 degrees rms, too wide
  for heavy fragments.

## Speed

RTX 4070 laptop, water phantom of 20 x 20 x 40 cm, 150 MeV forward, 100 spots of 110 to 170 MeV for
the matrices, all five quantities and neutrons on. Medians of three runs after a warm-up, before and
after the changes of 2026-12-30, as interleaved processes:

| Run | Before | After | |
|---|---|---|---|
| Forward, 2 M protons, 2 mm, 2 batches | 0.67 s | 0.15 s | 4.4x |
| Forward, 1 M, 2 mm, 10 batches | 1.7 s | 0.11 s | 15x |
| Forward, 0.5 M, 1 mm, 2 batches | 3.4 s | 0.27 s | 13x |
| Dij, 100 spots x 2,000, 2 mm | 2.1 s | 0.14 s | 15x |
| Dij, 100 spots x 20,000, 2 mm | 2.1 s | 0.32 s | 6.5x |

What changed, by effect:

- **Folding visits touched voxels only.** A deposit marks its block of 32 voxels; folding, truncation
  and clearing skip the rest. In a matrix the scorers' sums add up as integers over the batches
  and are not folded at all. Dense passes were most of a small matrix's time.
- **Forward batches are folded on the device,** and only touched blocks are copied to the host.
- **The transport kernel is 3x faster** (2 M protons: 255 to 85 ms). The random state and the energy
  books of a particle are local to its thread instead of in global memory; before, every deposit of every
  thread added to one shared address.
- **LETd's denominator** is filed for the rare deposits that do not count, not for the many that do.

No result changed. With strict floating-point arithmetic on both sides, dose, LETd, the sparsity
pattern and the energy books are identical to the bit, and the other maps to about 1e-14. In the
normal build (`fast_math`) the compiler orders float32 operations differently in the new kernel, so a
few histories take another path: a difference within the noise.

The price is device memory in forward runs: 24 bytes per voxel for dose, 80 with LETd, 144 with alpha
and beta too, against 40 before. A beamlet of a matrix takes 56 bytes per voxel with all of them,
instead of 88, so its groups are larger.

Older numbers for the first version on an RTX A6000, not repeated since: 4.0 M protons per second
forward at 150 MeV on 2 mm, and 11.4 s for 1156 spots x 20,000.

### Truncating the matrix

`run_dij` drops entries below 1e-4 of their column's maximum dose, as for photons and electrons.
For protons this was measured and confirmed as the default on 2027-01-01 (`docs/decisions.md`,
"Proton Dij truncation"): at 1e5 protons per spot the target dose moves by at most 0.01 % of the
prescription, the dose between 1 and 10 % of it by 0.4 %, and LETd there by 0.8 %. It stores 80 to
84 % of the entries.

`truncation_mode="stochastic"` plays Russian roulette on the small entries instead, which keeps the
expectation of dose and of every scorer's channel. With `truncation=1e-3` a matrix is a third smaller
than the default one and unbiased; the added noise is below the Monte Carlo noise wherever the dose is
above 1 % of the prescription.

### What each quantity costs

Wall time relative to dose alone, which does not change by a bit. RTX 4070 laptop, 2 mm voxels,
2026-12-31, medians of interleaved rounds; they vary by about 5 % from process to process.

| Scored | Channels | Forward, 4 M | Dij, 100 x 2,000 | Dij, 100 x 20,000 |
|---|---|---|---|---|
| Dose and its error | 0 | 1: 0.16 s | 1: 0.08 s | 1: 0.19 s |
| + LETd | 2 | 1.3 | 1.6 | 1.4 |
| + alpha and sqrt(beta), Wedenberg | 2 | 1.4 | 1.6 | 1.4 |
| + LETd, alpha and sqrt(beta) | 4 | 1.7 | 2.4 | 2.0 |
| + one tabulated average | 1 | 1.2 | 1.4 | 1.1 |
| + eight tabulated averages | 8 | 3.9 | 4.3 | 4.0 |

So a channel costs 10 to 40 % of a dose-only run, and 8 bytes per voxel and beamlet of device
memory next to 24 for dose. A channel that has one value for the source's ion, such as LETd's
denominator or Wedenberg's sqrt(beta), is filed only where another particle deposits.

Replacing the fixed LET and alpha/beta columns by scorers left the dose, its error, the sparsity
pattern and the energy books identical to the bit. LETd and alpha moved by about 1e-6 of their
maximum, sqrt(beta) by up to 5e-5, because the sums are kept in finer units. Matrices take as long as before; a forward
run with LETd, alpha and beta takes 10 % longer, because alpha and beta now have an error.

For scale: FRED reports about 10^7 primaries per second on one card
([Schiavi et al. 2017](https://iris.uniroma1.it/handle/11573/1084677)) and 2.9 x 10^5 per
second for clinical plans on CT
([Gajewski et al. 2021](https://www.frontiersin.org/articles/10.3389/fphy.2020.567300/pdf));
hardware and scoring differ. The CPU code MCsquare uses the same class of algorithm for
protons, deuterons and alphas and reports agreement with Geant4 within 2 % / 1 mm
([Souris et al. 2016](https://www.osti.gov/biblio/22620839)). This prototype has not been
run on a patient CT.

## What is missing

In the order that seems most useful. Size is relative to this prototype.

| Work | Size | Why |
|---|---|---|
| Settle the residuals above: scattering width, peak height, halo | medium | needs measured data, not only another code |
| Data route: ENDF/B-VIII.0 downloaded, verified and cached | small to medium | independent of Geant4; read and run once outside the package. It ends at 150 MeV. The Geant4 route exists for nucleon cross-sections (`Geant4IonData`) |
| Material conversion for CT: more tissues, stopping-power ratios | medium | decides range accuracy in patients; registry has few materials |
| Air gap and range shifter | small | the electron air gap is a template |
| Beam model fitted to measured spots and depth doses | medium | source and spectra exist, a fitting tool does not |
| Scorers: an ion of its own for each recoil and fragment, spectra by region, errors in a matrix | medium | z\* and nanodosimetry depend on the heavy particles |
| Dij options of the main engine: masks, compact storage, region sums | small | already written for photons and electrons |
| Validation tier against measurements and TOPAS on CT | large | the bulk of the work for a supported feature |
| Magnetic field | small to medium | electron rotation can be reused |
| Heavy ions: total cross-sections and fragmentation | large | species, stopping, scattering, queue and biology already handle any ion; carbon runs today without reactions. Needs projectile fragments |

## Decisions

Taken by the maintainer on 2026-12-29 (`docs/decisions.md`):

1. Protons and ions are in scope.
2. The arm is validated against general-purpose Monte Carlo codes, and against measurements where
   available. Certification needs both.
3. Nuclear data are not shipped: they are downloaded and cached, or found on the system
   ([data](data.md)).

4. **LET** is unrestricted and dose-averaged, in unit-density water, with each step's LET from the
   stopping power. This is the harmonised definition of a European multi-centre study (Hahn et
   al., Acta Oncol. 61 (2022) 206, doi:10.1080/0284186X.2021.1992007), which leaves the last
   point open; Cortes-Giraldo and Carabe (Phys. Med. Biol. 60 (2015) 2645,
   doi:10.1088/0031-9155/60/7/2645) recommend the stopping power because the result does not
   depend on simulation parameters. The other conventions become options, see below.
5. **The analytic source holds formulas and fitted constants,** and a table only where a formula
   cannot do the job. There is one: slow neutrons on nuclei, 12 energies averaged from
   ENDF/B-VIII.0.

### LET options

| Option | Default | Built | Not yet |
|---|---|---|---|
| Averaging | dose, `LETd` | track, `LETt` | |
| Medium | unit-density water | | the local medium |
| LET of a step | stopping power | | energy deposited over step length, to compare with codes that score it; depends on the step size |
| Particles | protons of every generation (the harmonised definition) | all charged, `particles="all"`; species by name | primaries only |

The particle option matters most. Reference engine, 150 MeV in water, dose-averaged LET in
keV/um:

| Depth | Primaries only | All protons | All charged | All protons, track-averaged |
|---|---|---|---|---|
| 7.5 to 8.5 cm | 0.73 | 1.17 | 2.80 | 0.77 |
| 14.5 to 15 cm | 1.81 | 2.19 | 3.25 | 1.88 |
| 15.5 to 16 cm | 9.18 | 9.32 | 9.63 | 5.32 |

"Primaries only" is a run without nuclear reactions. Heavier fragments are not transported, so
"all charged" takes their LET from the table where they are made. When it is selected, alpha and
beta must keep their own particle set, because RBE models such as Wedenberg's are fitted to LETd
of protons; and the recoils and fragments, which then carry more than half of the plateau's
LETd, have been compared with no other code.
