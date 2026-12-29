# Proton transport prototype

**Status: a prototype on a branch, not a supported feature.** Hadron beams are out of
scope under `AGENTS.md` section 6; this page is what the maintainer asked for in order to
judge whether that should change. Nothing here is validated for any clinical use.

## Where it stands

A dedicated Warp engine transports protons (and, electromagnetically only, heavier ions)
through voxel grids, forward and beamlet by beamlet, and scores dose, dose-averaged LET
and linear-quadratic parameters in one pass.

- **Range** is within 0.3 mm of TOPAS (Geant4 11.4.2) from 100 to 200 MeV, in water and
  behind bone and lung slabs. Nothing was fitted to a depth dose.
- **Integral depth dose** up to 1 cm before the peak differs by 0.3 to 0.7 % rms, about
  2 % at most; within the last centimetre by up to 2.9 %. The peak is up to 2 % high.
- **Speed** on an RTX A6000: 4 million protons per second at 150 MeV on 2 mm voxels; an influence
  matrix of 1156 spots with 20,000 protons each takes 11 s, LET and alpha/beta included.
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
| Warp kernel and engine | `backends/warp/ion_kernels.py`, `ion_engine.py` | scoring index, batch folding, truncation kernels |
| Results | `backends/ion_results.py` | `DijResult`, `DijAssembler` |

The photon and electron kernels are untouched. The only edit to an existing module
registers `physics/ion.py` with the Warp physics loader. The existing engines refuse a
proton source.

```python
from pyradmc.backends.warp.ion_engine import IonWarpEngine
from pyradmc.data.ions import AnalyticIonData, WedenbergModel, build_ion_tables
from pyradmc.geometry.ion_spot import IonSpotBeamletSource

tables = build_ion_tables(AnalyticIonData(), 200.0, biology=WedenbergModel(0.1, 0.05))
spots = IonSpotBeamletSource(energies, centers, sigma_u=0.4, sigma_v=0.4,
                             divergence_u=0.003, divergence_v=0.003, energy_spread=1.0)
engine = IonWarpEngine(grid, tables)
forward = engine.run(spots.field(weights), 1_000_000, seed=1)   # dose, let_d, alpha, ...
dij = engine.run_dij(spots, 20_000, seed=1)                     # sparse matrices
plan = dij.plan(weights)                                        # dose, let_d, alpha, ...
```

`examples/proton_dij_demo.py` runs forward spots, a two-field plan, and its LET and RBE.

## Physics

| Process | Model | Source |
|---|---|---|
| Stopping power | Bethe with density effect, scaled to PSTAR at anchor energies; PSTAR's shape below 1 MeV; Barkas effective charge for ions | analytic |
| Straggling | shifted log-normal with the exact mean, variance and third cumulant of the collision spectrum | analytic |
| Coulomb scattering | small angles condensed, large angles as discrete screened Rutherford events | analytic |
| Elastic on hydrogen | isotropic in the centre of mass; both protons are followed | cross-section table |
| Elastic on nuclei | two exponentials in momentum transfer, diffraction peak and wide angles; the recoil stays | cross-section table; shape fitted to Geant4 for C, N, O, P and Ca |
| Inelastic | Tripathi's formula scaled to evaluated values; inclusive emission of protons, deuterons and alphas | closed form fitted to Geant4's binary cascade for C, N, O, P and Ca, or histograms |

Two interfaces keep the data open. `IonDataSource` supplies stopping, scattering and
cross-sections per species and material. `InelasticModel` supplies emission as histograms
per product, energy and target; `HistogramModel` reads them from tables.

The energy grid is in equivalent proton energy, so one grid serves every ion.

### Stated approximations

- Knock-on electrons are deposited where they are made.
- Neutrons and photons leave without a dose; their energy is booked. TOPAS deposits
  0.2 to 1.2 MeV more per proton in a 20 cm wide phantom.
- The elastic shape does not depend on energy: fitted at 70 to 250 MeV, rough below 50.
- Emission is inclusive: every mean is right, but one event conserves energy only on average.
- The emission constants hold for incident protons only, and are rough below 50 MeV. Beyond
  calcium the proton yields are held.
- Outside the grid is vacuum. There is no air gap, range shifter or magnetic field.
- One tissue type per run for alpha and beta.
- LET is that of unit-density water. For protons, LETd covers primary and secondary protons.

## Comparison with TOPAS

The scripts behind this section, and those that fitted the constants, are in `tools/proton/`.

OpenTOPAS 4.3 with `g4em-standard_opt4`, `QGSP_BIC_HP` and high-precision elastic
scattering, 0.05 mm cuts, water with I = 78 eV on both sides; a zero-width monoenergetic
beam, 1 mm bins, 1 to 2 x 10^5 TOPAS histories and 2 x 10^6 of ours.

| Case | R80, this engine | R80, TOPAS | Peak ratio | Radius holding half the dose, 1 cm before the peak |
|---|---|---|---|---|
| 100 MeV, water | 77.53 mm | 77.60 mm | 1.018 | 1.75 / 1.70 mm |
| 150 MeV, water | 158.35 mm | 158.67 mm | 1.016 | 4.11 / 4.00 mm |
| 200 MeV, water | 260.60 mm | 260.82 mm | 1.004 | 7.13 / 7.01 mm |
| 150 MeV, 3 cm bone at 3 cm | 138.18 mm | 138.44 mm | 1.006 | 4.13 / 4.02 mm |
| 150 MeV, 6 cm lung at 3 cm | 202.83 mm | 203.03 mm | 0.999 | 4.78 / 4.68 mm |

What the differences come from, tested one at a time at 150 MeV:

- **Transport: converged.** R80 moves by 0.02 mm between steps of 2 % and 20 % of the energy.
- **Electromagnetic physics alone**, against an EM-only TOPAS run: same entrance dose
  (0.545 MeV/mm), peak within 0.5 %, R80 0.2 mm short.
- **Scattering:** the beam core is 2 to 4 % wider than Geant4's, with or without nuclear
  reactions, so it is the Coulomb model. A generalized Highland estimate lies below our
  width at mid-range and above it near the end, so it does not say which is right.
- **Peak height:** the excess appears only with nuclear reactions switched on.
- **Emission spectra** decide the halo and part of the depth dose; see the next section.
- **Halo:** the radius holding 98 % of the dose is 5 to 9 % short between 50 and 85 % of the
  range (2 to 4 % at 100 MeV) and 5 to 13 % short near the entrance. At 150 MeV in water,
  8 to 11 cm deep, it is 26.9 against 29.0 mm. Most of the rest is the neutron and gamma dose
  this engine does not score: adding TOPAS's own leaves 2 to 3 % at every depth there. What
  is left is the primary's own tail (15.2 against 15.9 mm). Elastic recoils agree.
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
run through the same five cases (difference in the radius holding 98 % of the dose):

| Emission model | 5 to 15 % of the range | 50 to 85 % of the range | Depth dose, rms |
|---|---|---|---|
| First closed form | +16 to +22 % | -6 to -13 % | 0.4 to 1.1 % |
| **Refitted closed form (now the default)** | -5 to -13 % | -2 to -9 % | 0.3 to 0.7 % |
| Geant4's own histograms | -4 to -11 % | -3 to -10 % | 0.3 to 0.7 % |
| ICRU 63, from MCsquare's files | -13 to -35 % | -2 to -8 % | 0.5 to 1.0 % |
| ENDF/B-VIII.0, up to 150 MeV | -20 to -39 % | -2 to -12 % | 0.3 to 0.6 % |

The refit does as well as the tables it was fitted to, so a better halo now needs neutral
dose or better data, not a better formula. TOPAS uses the same cascade, which favours the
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
ARCHER and the Mayo code neglect neutrons, as this engine does.

### What carries over to heavier ions

The refit does not stand in the way of ions, but its constants are not a model for them.

- **Reused as it is:** the reactions of the secondary protons an ion beam produces, and the
  histogram format, which can hold a fragment peak at the beam velocity (`x = A_fragment /
  A_projectile`).
- **Reusable in form, with new constants:** evaporation from the target nucleus.
- **New:** the projectile's own fragments, which keep its velocity and carry the dose tail
  behind the Bragg peak. They need a yield per fragment and a narrow momentum spread.
- **Interface changes:** `InelasticModel.emission` must be told the projectile, the emission
  tables need an index for it, and the angular form must allow narrower cones. It is capped at
  a mean cosine of 0.995, about 6 degrees rms, too wide for heavy fragments.

## Speed

RTX A6000, water phantom of 20 x 20 x 40 cm, medians of three runs after a warm-up, all five
tallies on:

| Run | Time | Protons per second |
|---|---|---|
| Forward, 4 M protons, 150 MeV, 3 mm voxels | 0.66 s | 6.0 M |
| Forward, 4 M, 100 MeV, 2 mm | 0.82 s | 4.9 M |
| Forward, 4 M, 150 MeV, 2 mm | 1.0 s | 4.0 M |
| Forward, 4 M, 230 MeV, 2 mm | 1.5 s | 2.7 M |
| Forward, 4 M, 150 MeV, 1 mm | 4.9 s | 0.8 M |
| Dij, 1156 spots x 20,000, 110 to 170 MeV, 2 mm | 11.4 s | 2.0 M |
| Dij, 1156 spots x 2,000 | 7.6 s | 0.3 M |
| Forward, 150 MeV, 2 mm, Warp on one CPU thread | | 7,500 |

Nothing has been tuned. The two Dij rows put the cost of folding and compacting the dense
maps at about 7 s, whatever the number of protons: the first thing to optimize. Forward runs
fold their batches on the host, which dominates at 1 mm.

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
| ENDF/B-VIII.0 emission as an optional second model, built locally | small | independent of Geant4; read and run once outside the package. Ends at 150 MeV |
| Material conversion for CT: more tissues, stopping-power ratios | medium | decides range accuracy in patients; registry has few materials |
| Air gap and range shifter | small | the electron air gap is a template |
| Beam model fitted to measured spots and depth doses | medium | source and spectra exist, a fitting tool does not |
| Tissue-wise alpha/beta, further RBE models | small | the columns exist; needs a tissue index |
| Dij options of the main engine: stochastic truncation, masks, compact storage, region sums | small | already written for photons and electrons |
| Validation tier against measurements and TOPAS on CT | large | the bulk of the work for a supported feature |
| Magnetic field | small to medium | electron rotation can be reused |
| Neutron dose | small to medium | tested outside the package, see below: accurate enough and about 2 % slower |
| Heavy ions: total cross-sections and fragmentation | large | species, stopping, scattering, queue and biology already handle any ion; carbon runs today without reactions. Needs projectile fragments and the interface changes listed above |

### Neutron dose, tested

Neutrons and photons from reactions deposit 0.37 % of the energy at 150 MeV in water (0.46 and
0.07 MeV per proton in TOPAS), but far from the axis, so they matter for the halo. A patched
copy of the engine followed the neutrons as one more queued species: free flights between
collisions, no condensed history. A collision knocks out a proton from hydrogen, which the
existing code transports, scatters on oxygen, or reacts with it. Water only, with cross-sections
and reaction products from Geant4, isotropic neutron-proton scattering, and neutrons below
3 MeV deposited on the spot.

- **Dose:** 0.466 against 0.460 MeV per proton, within 7 % in every depth window; between 1 and
  9.5 cm from the axis within 6 %, inside 1 cm 15 % high.
- **Halo:** at 150 MeV the 98 % radius goes from 6 to 10 % short to 2 to 4 % short; at 200 MeV
  from 6 to 11 % to 0 to 7 %; at 100 MeV from 2 to 6 % to within 3 %.
- **Cost:** 1 to 2.5 % more time forward, 1.5 % for the 1156-spot matrix, which gets 5 % more
  entries. Few protons make a neutron (roughly one in ten at 150 MeV), and a neutron
  needs a handful of flights where a proton needs hundreds of steps.

Still needed: other elements than oxygen, closed forms or tables for the neutron data, the
reference engine, and tests. Photons are not worth it: a seventh of the neutron dose.

## Decisions for the maintainer

1. Whether hadrons enter `AGENTS.md` section 6, and as protons only or as ions.
2. Which definition of LETd to gate against.
3. Which reference to validate against: measurements, TOPAS, or both.
4. Whether nuclear data may be shipped, or are built locally like the EPICS tables. The
   default needs neither: it is constants fitted to Geant4. The licence of the ICRU 63 numbers
   in MCsquare's files is unclear, and Geant4's says nothing about derived tables.
