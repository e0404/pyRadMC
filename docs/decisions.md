# Decision record

Why the engine is the way it is. Most of these are **negative results** — things built,
measured, and then not shipped — which are the expensive kind to rediscover.

This is a record, not a specification. Where it disagrees with `AGENTS.md` or the code,
they are right and this is stale. Live constraints that still bind are in `AGENTS.md`
section 8, not here.

## Sampling and variance reduction

**Correlated sampling across beamlets is the default.** Keying each beamlet's histories
on the within-beamlet index rather than the global history index makes corresponding
histories replay the same interaction sequence, differing only in entry position. It
roughly **halves** the renormalized plan-dose error at matched per-beamlet sigma, and is
never worse on raw plan quality. Established by optimizing on one noisy Dij and scoring
on a second, independent ground truth across six statistics levels, in water and through
a heterogeneity (`examples/noise_bias_study.py`). `correlated=False` survives only as a
test instrument.

**Correlated sampling makes plan sums noisier, not only differences quieter.** The
covariance that collapses the variance of a column difference is positive, so it adds to
the variance of a plan sum — and the quadrature of the column variances,
`variance @ w**2`, cannot see it. Measured against the seed-to-seed spread of an
open-field plan at uniform weights (`examples/dij_plan_sigma_demo.py`, 6 MeV, water,
0.4 cm voxels): true variance / quadrature = 1.02 at 2 cm beamlets, 1.07 at 1 cm, 1.4 at
0.5 cm; 1.00 at every pitch for independent columns, where the quadrature also equals a
direct forward run's batch variance. The quadrature is numerically the *same* number in
both modes (marginal column variances are mode-invariant); only its meaning changes. The
library exports the column variances with a warning and leaves the plan-sigma route to
the adapter: an independent Dij, a direct forward run, or batch-resolved scoring.
Those factors are per voxel. A region aggregate (a mean dose, an integral, a DVH
point) is hit far harder: at 5 mm beamlets its variance is about 100 times an
independent Dij's ("Correlated sampling and region aggregates", 2026-12-10).

**Compton splitting ships off** (`PHOTON_SPLIT_N = 1`). Built, unbiased, test-pinned at
N = 2 — and dormant. Efficiency `1/(σ²·time)` came out below 1 on the analytic-water Dij,
then again on a phase-space source at **0.75 / 0.48 / 0.28 for N = 2 / 4 / 8** — worse,
monotonically. Splitting at the first Compton lets copies decorrelate only *after* that
scatter, so variance reduction saturates far below 1/N while cost grows linearly. It also
cannot reach the low-dose tail, which is fed by rare wide-angle scatters that uniform
splitting cannot target. Turning it on needs a new measurement, not an argument.

**Russian roulette on sub-0.5 MeV photons is always on.** The threshold sits just below
the 511 keV annihilation line so annihilation photons stay analog. Unbiased by
construction and test-pinned against a roulette-free run.

**Weight linearity holds only above the roulette weight cap.** Below it, a boost chain
that crosses the cap in one run but not another diverges that history's stream — and
correlated sampling then replays the divergence into every column. Fair per run, pinned
statistically below the cap, bit-pinned above it.

## Electron transport

**Goudsmit-Saunderson is the shipped multiple-scattering model**, with a substep energy
fraction of 0.20. The Gaussian small-angle model remains as the `"gaussian"` instrument —
a model whose approximations differ from the default's is what makes the default's error
visible.

**GS was adopted for accuracy, not speed.** The speed premise was measured and
**falsified**: at the previously shipped substep fraction the angular cap was inert
throughout soft tissue, so larger steps were never available there.

**The multiple-scattering strength is the Class-II first transport moment of the
Moliere-screened Rutherford law**, replacing the
Rossi-Greisen/Highland core width `(14.1/pv)^2 / X_0` on 2026-09-04. Goudsmit-Saunderson
pins `<cos theta> = exp(-s N sigma_tr)` exactly, so the retained strength is
`2(N_A/A)[Z^2 sigma_tr + Z(sigma_tr - sigma_tr,M^hard(E, ECUT))]`: nuclear elastic plus
subthreshold electron scattering. The above-ECUT Moller moment is removed because the
transport loop applies those deflections explicitly. This preserves the soft e-e
component that no other part of the loop supplies while eliminating the Class-II double
count exactly. Highland lacks the energy-growing `ln(1/eta) - 1` factor: the restricted
moment is 1.25x Highland at 1 MeV, 1.68x at 10 MeV and 1.77x at 15 MeV in water. The
hard correction is 0.4-4.2 % of the unrestricted `Z(Z+1)` strength over 0.5-15 MeV,
versus about 13 % removed at all energies by a nuclear-only `Z^2` approximation in water.
Measured on monoenergetic pencil kernels in water against EGSnrc and TOPAS (1 mm voxels,
1 mm axial shell): the integrated build-up at half dmax went from 0.95-0.97 of EGSnrc to
0.99-1.01 and the central-ray excess from +4 / +14 / +19 % (1 / 6 / 15 MeV) to +3 / +2 /
+7 %, inside the TOPAS-vs-EGSnrc spread; beyond dmax nothing moved (CPE). Broad-beam
electron R50 now matches EGS4 (Rogers & Bielajew, Med. Phys. 13, 687 (1986), Table III)
to +0.4-0.9 % at 5-20 MeV and +2.3 % at 3 MeV, where Highland read 8-9 % long — note that
E0 = 2.33 R50 is the AAPM/ETRAN approximation, not the EGS relation, and would mis-set a
gate by 3-8 % at 5-10 MeV. The tabulated
implementation combines EEDL nuclear scattering with the same analytic subthreshold
electron moment (its 15 MeV axial excess fell from +11 % to +8 %; at 6 MeV it now
overscatters slightly, build-up 1.03, because EEDL's nuclear moment is interpolated
across its 0.256-10 MeV shape gap and sits 1.1-1.3x the closed form at 1-6 MeV;
fixed 2026-12-17, see "EEDL's angular gap in the tabulated scattering power").
Stated omission: no Mott (spin-relativistic) factor on the
closed-form moment, a few percent at `beta -> 1` in low-Z media.

**Each electron substep is capped at the next voxel face, and so is each hinge chord.**
Without the cap a step carried one medium's stopping power across a boundary into the
neighbour's mass, producing a single-voxel interface spike — **1.95x before, under 1.4x
after** at a pure density step. The cap alone left the hinge's second chord free to cross
the face after the deflection; that residual, dominant at air contrast, was closed on
2026-10-18 (see "The random hinge's second chord" below). What remains is step-size
convergence of the hinge at an interface plus genuine interface dosimetry.

**Positrons stay Møller-approximated** — no Bhabha, annihilation at rest. If upgraded,
both land together as one positron model, with a test showing the dosimetric effect.

**Physics models are selectable per process, and `"auto"` is the certified path.** The
engines take `physics="auto"` or a `PhysicsOptions` naming a model for bremsstrahlung,
pair production or positrons. This replaces the earlier rule that physics is never a
per-run option: higher-energy work needs models the clinical range does not, and they
must stay optional for clinical runs. The cost of that rule's removal is contained
rather than denied — `"auto"` is resolved from the source's maximum energy and primary
kinds by one function reading one table, only what `"auto"` resolves to is certified,
every registered model is validated reference-against-backend on its own, and an
explicit override is the user's responsibility. The selector shipped first with one
model per process (`thin-target`, `uniform-split`, `moller-at-rest`), so introducing it
moved no result: fixed-seed dose is byte-identical before and after on the reference
backend, Warp CPU and Warp CUDA. The 30 MeV threshold above which `"auto"` selects
high-energy models is the default table ceiling and is provisional.

**Screened Bethe-Heitler bremsstrahlung is the second model, and `"auto"` takes it above
30 MeV.** `bethe-heitler` samples the photon energy from the screened Bethe-Heitler
cross-section (Tsai's Thomas-Fermi fits, Davies-Bethe-Maximon Coulomb correction) and the
emission angle from a Lorentz-boosted isotropic law; photons above PCUT are a discrete
channel distance-sampled with Møller, and only the radiative stopping power below PCUT
stays continuous. It is normalized to the radiative stopping power the data layer already
carries, so it radiates what `thin-target` radiates. Un-normalized, the model needs a
rescaling of 0.984 to 1.006 against every ESTAR node from 30 MeV to 1 GeV in all seven
registry media, and it singled out the water 20 MeV anchor before that was corrected
(0.979 with the transcription error, 0.998 after). Its named approximations:

- no Landau-Pomeranchuk-Migdal and no dielectric suppression (they matter well above
  1 GeV in condensed media);
- the electron is not deflected by the emission;
- the emission angle does not depend on the photon energy or on Z (until 2026-12-24; since
  then it follows formula 2BS, see "The 2BS photon angle");
- the Coulomb correction, a high-energy result, is applied at every energy — the total
  is unaffected, being imposed by the normalization, but the shape below 1-2 MeV is
  the Born shape, not a partial-wave one;
- one averaged set of screening parameters per compound instead of a sum over its
  elements (within 0.17 percent of the element sum for every registry material).

In a long exterior-air step the model's rates are the start voxel's, like every other
rate of that step, and its photon leaves from the end of the step. Compared with the
ordinary stepping of the same half-turn (15 MeV, 0.35 T, water at 0.009 g/cm³, 6000
electrons a side): photons per electron 0.0775 ± 0.0036 against 0.0702 ± 0.0035, radiated
energy 0.127 ± 0.010 against 0.123 ± 0.011 MeV, local deposit 0.6971 ± 0.0019 against
0.6998 ± 0.0024 MeV. A negative-weight history mirrors its positive twin bit for bit on
the reference engine and to the fixed-point quantum on Warp.

**The two bremsstrahlung models give measurably different doses at every energy.** Same
radiated energy, different straggling: the 1/k spectrum puts half the radiated energy
into photons above half the electron energy, the screened shape less, so under
`bethe-heitler` fewer electrons stop early and fewer run long. Measured in water with
8 x 10^6 histories per model (analytic data), the depth of half-maximum dose of an
electron beam moves shallower by 0.10 ± 0.01 mm at 6 MeV and 1.03 ± 0.01 mm at 20 MeV,
with up to 0.8 and 2.7 percent of the maximum dose in the falloff; the bremsstrahlung
tail rises 3 and 6 percent; an 18 MeV photon depth dose changes by 0.61 ± 0.06 percent
of the maximum. On water compiled to 250 MeV from EPICS 2023 the shift at 40 MeV is
2.83 ± 0.07 mm. `"auto"` keeps `thin-target` up to 30 MeV, so no clinical result moved.
Which model is right below 30 MeV is **not decided by this measurement** — it needs an
external benchmark — and neither is the threshold.

**One compiled electron kernel per bremsstrahlung model, because a run-time branch costs
the GPU 7 to 8 percent on the path that never takes it.** Develop b858f86 against the
branch, thin-target, interleaved, eight rounds of best-of-five, per-round ratios for
12 MeV electrons, 6 MeV photons and 18 MeV photons on CUDA (RTX 4070, 2026-11-14):

| Kernel | electrons | 6 MeV photons | 18 MeV photons |
|---|---|---|---|
| selector only (three ints on `Tables`) | 0.990 | 0.987 | 0.989 |
| run-time branch on `tab.brems_model` | 1.067 | 1.072 | 1.081 |
| per-model kernel, model arrays on `Tables` | 1.011 | — | 1.016 |
| per-model kernel, arrays in a struct argument | 0.996 | 1.001 | 1.000 |
| per-model kernel, `int` placeholder (shipped) | 0.990 | 0.989 | 0.989 |

Spreads are 0.001 to 0.004. Results are byte-identical in every row. The cost of the
branch is not executed work: the generated code of the per-model thin-target kernel
differs from develop's by one float copy and an unused `int` argument. Two smaller costs turned up on the way and set
the shape of the mechanism. Three more array fields on `Tables` cost every kernel 2 to
2.7 percent with nothing reading them, because that struct is copied into the helper
calls; and the same arrays as an unused struct argument of the electron kernel still
cost 1 percent. So the model is a `wp.static` constant of a kernel factory
(`kernels.make_electron_kernel`), the default kernel stays in the shared module and
takes an `int` where a model's kernel takes its `ElectronModelTables`, and a
non-default kernel is compiled in a module of its own on first use. The CPU resolves
none of this (1.00, spread 0.01 to 0.04). A further model, for pair production or the
positron, is one more argument of the factory (and a `photon_kernel` factory of the
same shape); a model's tables never go on `Tables`.

**The batched chi-squared is anticonservative for electron beams, on a lattice and on a
column.** Measured with both sides the same backend: on a 10 x 10 voxel lattice 6 of
100 pairs fall below a nominal p of 0.01 for a 15 MeV broad beam and 16 of 100 for a
pencil beam, because voxels along a column share the number of primaries that entered
it. A pencil beam binned in depth only removes that, and the statistic then has the
right mean (1.008 of its null mean over 1000 pairs), but with 15 bins its upper tail is
heavier than the oracle's normal approximation: 5.1 percent of pairs below a nominal
0.01, 9.6 percent below 0.05, 99 percent quantile 2.45 times the null mean. (An earlier
measurement on a stale base, 1 of 100, was a small sample.) The Bethe-Heitler
cross-backend tests use the column and read their verdict against that measured null:
1.28 at 15 MeV (empirical p = 0.20), with the two wiring mutants at 8.5 and 79. At
40 MeV on tabulated data a single pair gave 1.47 (nominal p = 0.034); 40 replicates a
side resolved no difference (chi-squared 44.7 on 33 bins, p = 0.085; R50 16.371 ± 0.014
against 16.354 ± 0.009 cm).

**The Fano gates pass under either bremsstrahlung model and do not tell them apart.**
All 22 gates of `tests/validation/test_fano_magnetic.py` and
`test_fano_exterior_air.py` were run unmodified with `bethe-heitler` forced for every
run (CUDA, 2026-11-14, by replacing what `"auto"` resolves to from outside the test
files); all pass, as they do under `thin-target`. Gap-to-wall dose ratios, thin-target
then bethe-heitler, at 0.5 / 1 MeV: 2 cm gap at a tenth of the wall density, 0 T,
0.9999 / 0.9981 then 1.0008 / 0.9973; 0.2 cm air gap, 0 T, 0.9703 / 0.9777 then
0.9795 / 0.9747, and at 1.5 T 0.9960 / 0.9951 then 0.9999 / 0.9901; 2 cm air gap, 0 T,
0.9993 / 0.9971 then 0.9946 / 0.9965, and at 1.5 T 0.9918 / 0.9918 then 0.9894 /
0.9912; exterior-air cavity on the long-step path at 1.5 T, 0.9865 / 0.9895 then
0.9899 / 0.9894. Over the 58 reported ratios the model moves a ratio by at most 0.9 %
and by 0.30 % in the root mean square, 1.8 times what the quoted sigmas allow — but the
quoted sigmas understate the scatter: five further seeds of the case that moved most
significantly (exterior cavity, 1 MeV, 1.5 T, current stepping; 0.9912 then 0.9864 at
the gate's seed) give 0.9869 ± 0.0006 under thin-target and 0.9884 ± 0.0004 under
bethe-heitler, a seed-to-seed spread of 0.0014 against a quoted 0.0009 and a model
difference of +0.15 ± 0.07 %. The nearest approach to a gate is the field's movement of
the 2 cm air gap on the long-step path at 0.5 MeV and 1.5 T: −0.96 % under
bethe-heitler against a 1 % gate (−0.76 % under thin-target). The fast-tier air-gap
check, the signed-weight mirrors and the field and exterior-air transport tests also
pass with the model forced (118 tests).

**Above 30 MeV the data decides whether a run exists.** The analytic source declares a
20 MeV domain and both engines refuse a 40, 80 or 200 MeV source on it before any
transport, whatever the model. A source with the interface's unbounded default domain
(a test instrument) runs at 40 MeV and is refused at 80 and 200 MeV by the
restricted-range lookup, whose reference grid ends at 64 MeV. A source that *declares*
a wider domain gets its range, table and bremsstrahlung grids extended to it: a
tabulated water compile to 250 MeV (six seconds from EPICS 2023) runs at all three
energies on the reference backend, Warp CPU and Warp CUDA with closed books, and its
entrance bin holds 1.11 times the restricted collision loss across it. The 16 MeV an
80 MeV electron used to leave at the surface, with the range map clamped at 64 MeV, is
gone. What remains unvalidated above 30 MeV is everything an external benchmark would
check; since the pair and positron models below, all three processes run their detailed
model there.

**Pair production and the positron each get a second model; both stay optional
(2026-11-14).** `pair="bethe-heitler"` samples the pair's energy sharing from the
screened Bethe-Heitler cross-section (Butcher-Messel screening functions, the EGS4 and
Geant4 `G4BetheHeitlerModel` form) and gives each lepton its own leading-order polar
angle. `positron="bhabha-in-flight"` gives a positron its own restricted collision
stopping power and range, Bhabha delta rays, and two-photon annihilation in flight as a
second discrete channel; the two are one option because the discrete cross-sections are
only consistent together (AGENTS.md 2.10). `"auto"` takes both above the 30 MeV
threshold and keeps `uniform-split` and `moller-at-rest` at or below it, by maintainer
decision: fixed-seed dose, sigma, energy books and Dij of every clinical configuration
are byte-identical to develop b858f86 on the reference backend, Warp CPU and Warp CUDA,
with no `physics` argument, with `"auto"` and with the clinical models named (16 cases
on the reference, 19 on each device: 6 and 18 MeV photons, 12 and 20 MeV electrons, a
mixed photon/electron/positron phase space, dose to water, correlated and independent
Dij, 1.5 T with and without exterior-air stepping, `run_dij_device`, concurrent lanes).
The pair cross-section is the source's under either pair model: the model distributes a
pair's energy and directions, it does not decide how often one is made.

Named approximations of the pair model, each also stated where it is implemented:

- **below 2 MeV the sharing is uniform.** The screened Born expression is negative over
  the whole kinematic interval near threshold; EGS4 (2.1 MeV) and Geant4 (2 MeV) make
  the same substitution. The lepton angles are the model's at every energy;
- **triplet production is not distinguished**: the source's pair channel is the sum of
  the nuclear and electron fields and every event is sampled as nuclear;
- **one effective Z per material** for the screening variable, the EGS4 mixture rule
  (weights `p Z (Z + xi)`), exact for an element;
- **the two leptons' polar angles and azimuths are independent** and the nuclear recoil
  is not modelled, so a pair conserves energy but not the photon's momentum;
- **the Coulomb correction is applied at and above 50 MeV only** (EGS4 convention), a
  step of the sampled shape of at most 0.08 percent in water and 6 percent in tungsten.
  It is one constant (`PAIR_COULOMB_ENERGY_MEV` in `pyradmc/physics/pair.py`, mirrored
  in the data module's oracle); whether to apply it at all energies, as the
  bremsstrahlung model does, is an open maintainer question;
- symmetric sharing (the Born approximation does not tell the charges apart) and no
  Landau-Pomeranchuk-Migdal suppression.

Named approximations of the positron model:

- **the substep length is still set by the electron's CSDA range**, and the multiple
  scattering (scattering power and the Goudsmit-Saunderson law) is the electron's;
- **radiative stopping is the electron's**, under either bremsstrahlung model (it
  overestimates positron bremsstrahlung where bremsstrahlung is a minor loss);
- **the dose-to-water stopping-power ratio is the electron's**;
- **two-photon annihilation only**, on free electrons at rest: one-photon annihilation
  (of order alpha^4 Z^5 per atom) and three-photon annihilation (1/372) are neglected;
- a positron that reaches ECUT annihilates at rest where it stops, as before;
- the mean excitation energy and density effect are the electron's, and shell
  corrections are neglected, as for electrons.

The duplicated screening helpers of the two Bethe-Heitler data modules (fine-structure
constant, Coulomb correction, Tsai's radiation logarithms and fit constants) are one
implementation now, `pyradmc/data/screening.py`; no number of either model moved (hex
dump of every element and every registry material identical before and after). The
mixture rules and screening functions are different quantities and stay apart.

**What the reference loop measures for the two models (water, analytic data).** Pair, 40 000
photons of 18 MeV: the pair fraction of first interactions is 0.4079 under
`bethe-heitler` and 0.4090 under `uniform-split` against 0.4096 from the interface
(z = -0.7 and -0.2); the electron's share follows the screened DCS (p = 0.88) and
rejects the uniform law (p = 4e-130), and the uniform split rejects the DCS (p = 7e-244);
each lepton's angle follows the law at its own energy (p = 0.76, 0.89) and rejects it
at the other lepton's energy; the relative azimuth is uniform (p = 0.43). Positron:
delta rays over 0.5 cm at 10 MeV, 0.1773 +- 0.0038 per positron against 0.1842 from the
Bhabha cross-section (z = -1.8) with the Bhabha spectrum at p = 0.59, where the clinical
model gives 0.2111 against Moller's 0.2093 and fails the Bhabha spectrum at p = 4e-14
(Bhabha throws 12 percent fewer delta rays above 200 keV, and they reach the full
kinetic energy instead of half). The fraction annihilating in flight, on an instrument
with continuous loss only so that the expectation is exactly
`1 - exp(-int sigma_ann / S+ dE)`: 0.0314 for 0.0303 at 1 MeV and 0.1022 for 0.1040 at
5 MeV. With all physics on it is 0.030 +- 0.003, 0.095 +- 0.005 and 0.130 +- 0.005 at 1,
5 and 10 MeV against a CSDA estimate of 0.029, 0.096 and 0.132; the estimate integrates
from ECUT up, because below it a positron annihilates at rest by construction (from
10 keV up it would read 0.036, 0.10, 0.14). A 10 MeV positron stops 2.6 +- 0.5 percent
deeper than under the electron-like model, for a CSDA range ratio of 1.025. Every
history's books close to rounding whether the positron ends in flight, at rest or
outside the grid: its 2 m_e c^2 is booked once.

**Annihilation in flight is the one secondary that can exceed the source energy.** The
harder photon carries up to `(T + 2m)/2 + sqrt(T (T + 2m))/2`, 0.51 to 0.77 MeV above
the positron's kinetic energy. A pair-born positron stays below its photon, so this
only matters for positrons the source starts; `run_energy_ceiling` is what both engines
size tables to and check the energy domain against for such a run, and it is the
source energy, unchanged, for every other.

**One compiled photon kernel per pair model and one electron kernel per
(bremsstrahlung, positron) pair.** The mechanism of the bremsstrahlung model, extended:
`make_photon_kernel(pair_model)` and `make_electron_kernel(brems_model,
positron_model)`, the default kernels in the shared module with an `int` placeholder,
every other combination in a module of its own, the model read through `wp.static`.
The positron arm is additionally guarded by `is_positron`, because the particle kind
is run-time data; an electron run through the model's kernel gives the default
kernel's bits. Default path against develop b858f86 on CUDA, interleaved, ten rounds of
best-of-three in fresh processes (RTX 4070, 2520 MHz, no throttle reason under load):
0.991 (sd 0.002) for 12 MeV electrons, 0.992 (0.005) for 6 MeV photons and 0.990 (0.002)
for 18 MeV photons, where the bremsstrahlung model left it (0.990, 0.989, 0.989); the
photon cases are the ones that run the new photon-kernel factory's default kernel. The
statements of the default arms are unchanged; only an unused `int` argument was added
to the photon kernel.

**Reference against Warp with the models forced, and what the comparison is worth.**
Positron pencil of 12 MeV in the water/lung column, 3000 histories a side, 13 depth
bins above half the maximum. Null from 1000 same-backend pairs: mean 1.011 (sd 0.48),
5.3 percent below a nominal p of 0.01, 99 percent quantile 2.41, maximum 4.2. Reference
against Warp: 0.67 on CPU and CUDA under `bhabha-in-flight` alone (nominal p = 0.79,
empirical 0.72) and 1.07 / 1.08 with all three detailed models (null mean 0.987,
4.1 percent below a nominal 0.01; nominal p = 0.43, empirical 0.35). Energy-conserving
mutants on the Warp side: no annihilation channel 7.9 and 8.6; the clinical positron
model in the model's place 20 and 18; no discrete bremsstrahlung for the positron in
the combined kernel 7.0 (total radiative stopping power on top of the photons: 67); all
beyond every null pair. Not resolved at this size: the electron's Moller rate and range
map in the positron's tables (2.2 and 3.5, above 98 and 99.9 percent of the null), and
the electron's range map alone (0.65 and 1.27; it moves the depth of half-maximum dose
by 0.09 mm, the Moller rate with it by 0.85 mm). Those are pinned node by node against
the interface and through the reference loop instead. A rest mass booked twice is not
an energy-conserving mutant: it opens the books by 1 percent against a 1e-6 gate.
For the pair model no dose comparison of this size has power: its largest effect is
1.4 percent of the maximum dose in the build-up of an 18 MeV beam, which needs millions
of histories a side. Its equivalence across backends rests on the compiled samplers
passing the host oracles in float32 on both devices (sharing, angle, and the rotation
keeping the angle) and on the kernel reading the interface's screening scalars.

All eight combinations of the three options close their books on the reference, Warp
CPU and Warp CUDA (run, `run_dij` and `run_dij_device`), and agree with the reference
on a mixed photon/electron/positron pencil at 3000 histories a side: 0.47 to 0.76 times
the null mean (empirical p 0.48 to 0.78). That source makes the oracle more
anticonservative (8 to 11 percent below a nominal 0.01), because the number of charged
primaries per batch moves every bin together.

**The Fano gates do not exercise either model; a positron Fano cavity does.**
The 22 gates of `tests/validation/test_fano_magnetic.py` and `test_fano_exterior_air.py`
start 0.5 and 1 MeV electrons: no photon can make a pair and no positron exists. Run
unmodified with `bethe-heitler` pair and `bhabha-in-flight` forced (CUDA, 2026-11-14, by
replacing what `"auto"` resolves to from outside the test files; 50 resolutions, all to
the forced models) all 22 pass, and every one of the 26 reported gap-to-wall lines is
identical, digit for digit, to the default run. That is an empty pass and is recorded as
one. The positron-sensitive equivalent was run instead, outside the gate files: the
same phantom, regions and analysis with a per-mass isotropic *positron* source of 1 MeV,
ECUT at the gates' 0.05 MeV and PCUT raised to 0.99 MeV, so that an annihilation
deposits its photons where it happens (a source uniform per unit mass, which keeps the
Fano conditions; with photons transported the phantom is far too small for photon
equilibrium). Gap-to-wall dose ratio under `bhabha-in-flight`, then `moller-at-rest`,
then an electron source at the same cuts:

| Gap | Field | `bhabha-in-flight` | `moller-at-rest` | electrons |
|---|---|---|---|---|
| 2 cm at a tenth of the wall density | 0 T | 0.9983 ± 0.0010 | 0.9989 ± 0.0010 | 0.9980 ± 0.0007 |
| | 1.5 T | 0.9992 ± 0.0010 | 1.0005 ± 0.0010 | 0.9997 ± 0.0007 |
| 0.2 cm at air density | 0 T | 0.998 ± 0.014 | 0.973 ± 0.013 | 0.9751 ± 0.0018 |
| | 1.5 T | 1.018 ± 0.014 | 0.967 ± 0.014 | 0.9955 ± 0.0019 |
| 2 cm at air density | 0 T | 1.009 ± 0.005 | 1.005 ± 0.005 | 0.9971 ± 0.0008 |
| | 1.5 T | 1.000 ± 0.005 | 0.991 ± 0.005 | 0.9924 ± 0.0009 |
| 2 cm at air density, long steps | 1.5 T | 1.000 ± 0.005 | 0.998 ± 0.005 | 0.9942 ± 0.0009 |

Upstream and downstream walls agree within 0.12 percent in every run and the books close
to 1.5e-8. At a tenth of the wall density the model sits within 0.2 percent of unity
with and without the field, inside the electron gates' 1 percent. At air density a
positron source is five to eight times noisier than an electron source at the same
40 to 60 million histories (the rare positron that stops in the gap deposits 1.022 MeV
there), so those rows say only that nothing is off by more than about a percent, or
three in the thin gap; the model is consistent with unity within 1.8 sigma everywhere.
This is a one-off measurement, not a gate: making it one needs a decision on the
raised PCUT as an instrument and several times the histories at air density.

**Dosimetric effect of an explicit choice below the threshold**
(`examples/pair_positron_model_demo.py`, eight replicates of 3 to 4 million photons, in
percent of the maximum dose): the pair model raises the build-up, by up to 0.82 +- 0.07
at 6 MeV and 1.40 +- 0.07 at 18 MeV, and leaves the dose beyond the maximum within
0.02 +- 0.06; the positron model lowers the dose at every depth, by 0.16 +- 0.03 at
6 MeV and 0.83 +- 0.06 at 18 MeV (up to 1.1 near the maximum); with a lung slab in an
18 MeV beam the same two numbers are +1.40 and -0.89 +- 0.07. For a 12 MeV positron
beam the positron model is not a small effect: the plateau drops by 2 to 8 percent, the
dose integral by 3.4 percent, and the photon tail beyond the range rises by 30 to 40
percent of itself. Which model is closer to a benchmark is not decided by any of this.
**Above 30 MeV `"auto"` now runs all three detailed models, on data that reaches there.**
Water compiled to 250 MeV from EPICS 2023 reports EPDL's total pair production (nuclear
plus triplet, MT 516) as its pair channel, not a fit: 0.0109, 0.0137 and 0.0167 cm²/g at
40, 80 and 200 MeV, which is 65, 81 and 92 percent of the total attenuation and 51, 64
and 78 percent of the complete-screening limit (7/9)/X0; the totals (0.01675, 0.01699,
0.01826 cm²/g) are the library's. The analytic source's pair channel is a least-squares
fit to NIST/XCOM water totals that include coherent scattering, and ends at 20 MeV
(0.00811 against the library's 0.00797 there). Photon and positron beams at 40, 80 and
200 MeV resolve to the three models on both backends with closed books (1e-13 on the
reference, 2e-9 on Warp, a source positron's rest mass included). Reference against Warp
on a positron pencil, 2000 histories a side, each against the null of its own geometry
(300 same-backend pairs; 5.3, 6.7 and 9.3 percent below a nominal 0.01): 0.74, 0.64 and
0.90 times the null mean (empirical p = 0.77, 0.85, 0.56). The switch itself, for a
photon depth dose in percent of the maximum against the same run with the clinical pair
and positron models: at 40 MeV -0.57 over the build-up and -1.16 behind the maximum
(largest -1.66 ± 0.12), of which the positron model alone is -1.40 and -1.32 and the
pair model alone +0.75 and +0.07; at 80 MeV -0.92 and -1.05 (largest -1.78 ± 0.09). The
bremsstrahlung gate of the same tier is unmoved by the new set (R50 shift at 40 MeV
-2.83 ± 0.07 mm). No external benchmark exists for any of it.

## Cross-section data

**Berger-Seltzer ICRU-37 stopping is the default even where EEDL data exists.** The EEDL
route is provenance-consistent but sits ~4 % from ESTAR; the analytic form is
ESTAR-exact. Provenance purity lost to accuracy.

**Coherent scattering uses EPDL form factors**, replacing a Thomson-limit angular model.

**Enabling a coherent channel requires refitting pair production.** The analytic pair
channel is calibrated against water totals that *already include* coherent scattering, so
adding a real coherent channel without recalibrating against coherent-free totals
double-counts attenuation. Channels must come from one consistent decomposition of one
library.

**2 %/2 mm on the depth-dose gate is not reachable, and the benchmark is the limiter.**
The tabulated backend barely differs from the analytic one here — the analytic photon
*total* was already NIST-calibrated, so a more accurate channel split moves the shape
little. Decisively: *widening* the phantom toward the infinite-field limit makes the
deep-tail residual **worse**, which is the lateral-integrated pencil beam overestimating
the benchmark's finite-field, 6 mm-tube scoring at depth. The gate stays 5 %/3 mm until a
fully specified benchmark exists. See `AGENTS.md` section 8.

**Cross-section libraries are pinned by SHA-256 and verified fail-closed.** These bytes
*are* the cross-sections; a corrupted cache or a silent upstream revision would surface as
unexplained drift in a dose gate rather than as an error.

## Reference GS startup

**The reference sampler shares the existing persisted GS grid, growing its requested
rectangle on demand.** On 2026-09-05, the existing 21 MB, 5,148-node Warp cache covered
all 494 nodes requested by the collimated Dij ledger test and all 914 requested by the
boundary-truncation test. Loading it solves their repeated construction cost without a
new format or construction-version bump. Cold reference runs grow a dense rectangle;
this can build unrequested interior nodes, but preserves compatibility with the eager
reader. Owned, immutable rows enter the existing node memo so source caches do not
retain obsolete grid allocations. Both grid writers share the existing thread lock.

**Eager reference initialization loses badly on short cold runs.** Interleaved lazy /
eager / lazy / eager measurements on Windows, Python 3.13.14, NumPy 2.4.6, using the
6 MeV analytic-water window and unchanged production build constants:

| Cold workload | Lazy persistence | Eager initialization | Nodes, lazy / eager |
|---|---:|---:|---:|
| One GS sample at 1 MeV, theta-squared 0.003 | 0.587 / 0.613 s | 30.27 / 32.49 s | 4 / 3,562 |
| Collimated Dij, 900 histories | 93.95 / 96.73 s | 32.30 / 31.17 s | 777 / 3,562 |

These initial measurements predate the shared rectangle filler described below.
The lazy rectangle adds some first-run cost relative to the original memory-only
constructor, but avoids a mandatory roughly 31-second startup for even one sample.
This favors lazy persistence (option b); a separate node-store format is unnecessary.

**Sharing column parallelism does not by itself accelerate incremental cold fills.**
The review follow-up factors both builders through `_fill_rectangle`, preserving the
existing threshold of 256 **new** nodes per fill and the 16-worker cap. The reference
sampler requests a whole 2x2 bracket under one lock and saves once. It also returns
immediately when a defensive disk re-read finds coverage. Both writers recover from
save failures and clean up temporary files. Inverse-CDF resolution now participates
in disk and memory identities; existing version-1 grids remain readable only at their
historical 4096-bin resolution. Construction and format are unchanged, so version 1
remains appropriate.

Interleaved before/after/before/after cold measurements against the initial persisted
implementation, with the same production constants and 900-history Dij:

| Cold workload | Before review fixes | After review fixes |
|---|---:|---:|
| One GS sample | 0.615 / 0.599 s | 0.592 / 0.595 s |
| Collimated Dij, 900 histories | 91.81 / 93.30 s | 95.91 / 93.75 s |
| Dij nodes built | 777 | 777 |
| Dij saves / bytes written | 14 / 18,163,256 | 11 / 18,032,692 |

The largest revised extension adds 180 nodes, so **none starts a pool**. These results
do not demonstrate a cold transport speedup and do not recover eager initialization's
roughly 31-second result. A single sample drops from three saves to one; most later
growth events already extend only one axis. Larger extensions now share eager
parallelism, with serial/parallel reconstruction pinned byte-equal after clearing
the node memo. Changing worker-selection policy would need a separate measurement.

Warm review comparisons also ran before/after/before/after in fresh processes against
the same stored grid. Direct 900-history Dij invocations took 1.014/0.982 s before and
1.006/0.997 s after; direct calls to `test_interface_voxel_is_not_spiked` took
61.69/61.12 s before and 60.83/60.92 s after. All made zero node builds and zero saves.
These direct timings exclude pytest initialization and are distinct from the original
pytest timings below.

The review's full fast-suite comparison ran A/B/A: 193.70 s (A), 200.13 s (B),
191.81 s (A), all passing. A runs the 1,292 common tests, excluding the cache-specific
test files; B runs all 1,312 tests, including the twenty cache cases (ten added by
this review). These wall times include pytest startup. Windows reported 2,200 MHz;
they remain laptop measurements with warm transport-grid coverage. Production-dose,
column-sigma and CSC bytes also matched each target's prior result on reference,
Warp CPU and CUDA independently.
The Warp CPU check also extended a four-node reference cache by 3,558 nodes through
the shared parallel filler, then CUDA read that completed grid without rebuilding;
both reproduced their own baseline dose, sigma and CSC bytes.

**Fresh processes reuse the cached nodes without changing dose.** A restores the
original `gs_scaled_deflection_table(exp(i / bins), exp(j / bins), n_u=nodes)` reference
lookup; B uses the persistent lookup. Each measurement starts a fresh interpreter,
with the same existing grid available to Warp in both cases. Times below measure
`pytest.main`, including its initialization. Histories, seeds and tolerances are
unchanged. The named tests ran A/B/A/B; successful full-suite runs ran B/A/B. An earlier
full baseline affected by a competing solve and a pytest-cache shutdown permission
error was excluded. Windows reported nominal clock states of 1,466–2,200 MHz; these
interleaved measurements are not controlled-power hardware baselines.

| Fast workload | Before | After |
|---|---:|---:|
| Full suite | 330.17 s, 1,292 passed | 214.33 s, 1,292 passed; 219.70 s, 1,302 passed |
| `test_weighted_column_ledger_closes` | 76.67 / 91.90 s | 1.606 / 1.451 s |
| `test_interface_voxel_is_not_spiked` | 195.24 / 171.28 s | 67.23 / 63.50 s |

The last full run includes all ten added cache tests. Named-test median paired speedups
are 55.5x and 2.80x, with zero node rebuilds in either cached test. These are standalone
test timings: the boundary test's earlier roughly 84-second *in-suite* profile could
reuse nodes from preceding tests; a standalone cold process builds all 914.

The production 900-history Dij's dose, column sigma and CSC structure were byte-equal
between uncached reference construction, a warm grid, and both cold grid strategies.
Warp CPU and CUDA each reproduced their own prior dose, sigma and CSC bytes when
reading a reference-generated grid; the CPU check extended its partial rectangle
before upload. No comparison requires equality across targets. The fast suite,
strict mypy, ruff, pre-commit and strict documentation build passed. Cutoffs, step
fractions, truncation and node construction are unchanged.

## Scoring and interfaces

**The dose grid is decoupled from the transport grid.** Any origin, spacing or shape,
including subregions, with **no coverage requirement in either direction**: a deposit
inside the CT but outside the dose grid goes to an *unscored* ledger bucket, never a
clamped edge voxel — clamping would corrupt edge dose. Per-voxel mass is rebinned by exact
separable voxel overlap, which is also what *defines* dose-to-medium for a mixed voxel.
Scoring a 2 mm CT on a 3 mm grid is ~0.30x the memory, the largest plan-calculation lever.

**`dose_to_water` is a scoring-output selection, not a physics toggle.** Transport, RNG
streams and the energy books are identical in both modes; only the per-deposit tally
weighting differs. It is refused in KERMA mode, where there is no tracked electron to
evaluate the stopping-power ratio on.

**Sources take engine-frame geometry only.** Gantry and couch rotation stay out of the
core — adapters map frames, for beam sources exactly as for the CT adapter.

**Collimation wrappers consume zero random numbers.** Deterministic Beer-Lambert
transmission weights preserve correlated Dij replay; a sampling implementation would not.

## Rejected

**Track-repeating / macro-MC: rejected on two independent grounds.** Its accuracy failure
modes — air, interfaces, bone, lung, penumbra — are precisely where Monte Carlo on CT
earns its keep, and both known fixes destroy the speed premise. Independently, the Dij is
not transport-bound enough for it to pay.

**Dij denoising: out of scope, permanently.** The optimizer exploits statistical noise; it
exploits denoising bias too, and that bias is spatially correlated and therefore worse.

**Quasi-Monte Carlo source sampling: measured neutral.** Built and unbiased, variance
reduction factor ≈ 1.0 over 48 seeds. Per-voxel Dij dose is transport-dominated counting,
which source-side QMC cannot help.

**A non-radial primary fluence envelope: measured negative.** A fixed-collimator term
C(x, y) on top of the radial fluence is the one extra degree of freedom the virtual-source
literature suggests when diagonals disagree, and the Halcyon beam data does show its
diagonal reading 0.2 to 1.0 per cent above the crossline at equal radius over r = 7-11 cm.
It is not a fluence structure. The differential is flat in measurement-plane coordinates
and grows with depth at fixed fan angle, where anything fixed in the collimator would
scale with divergence and dilute with depth; and the simulation, whose fluence is radial
by construction, already reproduces it (4.0 against 4.3 per cent at the strongest bin). It
is phantom scatter asymmetry near the crossline's field edge, transported for free in both
channels. The model-minus-measurement azimuthal residual is not coherent above its ~1 per
cent noise floor, so there is nothing to fit. Keep the diagnostic: plane-coordinate
flatness plus depth growth reads "scatter"; fan-coordinate constancy would read "fluence".

**Single-GPU micro-optimization is exhausted.** Persistent threads, register and occupancy
tuning, texture-memory reads and step-fraction changes all measured neutral or negative.
The kernel is divergence- and latency-bound. What remains is multi-GPU or algorithmic.

## Magnetic field (MR-linac dose), 2026-10-17

**The field is engine data, not a run option.** `MagneticField` goes to the engine
constructor next to the grid and the cross-sections, is uploaded once per device inside
the kernels' `GridInfo` struct (no kernel signature changed), and is recorded in the
result's provenance. AGENTS.md 2.10: there is no switch; the only way to transport without
a field is to not supply one. A gridded map must cover the transport grid — a zero fringe
inside the grid would be a silent bias, so it is refused rather than clamped.

**Each hinge chord follows the arc to second order: rotate by half the gyration angle,
drift, rotate by the other half**, with the gyroradius at the chord's mid-energy. The
chord of a circular arc lies along its midpoint direction, so this reproduces Bielajew's
(1988) first-order displacement exactly and is closer to the arc at second order (end
point within s theta^2/24), with the direction exact and the component along B conserved
by construction — the property EGSnrc enforces by hand in its renormalisation (Malkov &
Rogers 2016, Appendix A). No separate displacement term is added; it is already in the
chord. Multiple scattering and the field stay decoupled within a substep, as in every
production code.

**The gyration-angle cap is 0.2 rad per substep** (`LORENTZ_STEP_ANGLE_MAX`), the value
Malkov & Rogers validated against the Fano test for their higher-order scheme (stable to
0.4; the historical first-order scheme needed 0.02 at two to three times the cost). It is
gated here by the Fano test in a field and recorded as accuracy-defining. The voxel-face
cap is still taken along the pre-rotation direction, so under a field a chord can end up to
s theta/2 (tens of microns at 1 MeV, 1.5 T) off its straight-line prediction; the next
substep re-reads its voxel. Stated at the cap.

**The field plumbing alone preserves field-free results.** The
kernel branches once per substep on the field mode (the `msc_model_gs` precedent) and the
field-free path executes no new floating-point operation and draws no random number.
Measured interleaved on the RTX 4070 at healthy clocks: a uniform zero field or a zero
trilinear map against no field 0.98 / 1.01 (noise); a 1.5 T field in water 1.05. The
before/after dose bytes of a 6 MeV open field, an electron beam and a 2x2 Dij matched on
the reference engine, Warp CPU and Warp CUDA after every slice. `wp.static`
specialisation was kept as the fallback and was not needed. This measurement predates
the hinge-boundary and inverse-range fixes below, which also change field-free dose.
The standing bit-identity tests compare an explicit zero field with no field within
the current implementation; they do not assert equality with an earlier release.

**Air is the cost.** In air the energy-limited step is metres and the voxel face used to
bound the substep; under a field the gyration cap does, several times per voxel.
Measured on a water / air / water slab, 6 MeV, 10x10 cm: 1.20x wall at 0.35 T and 2.27x
at 1.5 T against the field-free run (Malkov & Rogers report +76 % with half the phantom
air). An exact-helix low-density path (chord substeps without multiple-scattering or
deposit work, the EGSnrc single-scattering-mode precedent) is the lever if this matters;
it needs the Fano-in-field gate and a realistic-geometry measurement, not a guess.

**Outside the transport grid there is no field.** The world beyond the grid stays vacuum,
a charged particle born outside flies straight to the entry face, and one that leaves does
not return. MR-linac setups extend the grid with real air voxels to the phase-space or head
exit plane (the commissioning example's air-gap pattern). The head pre-solve's straight
slide of contaminant electrons and the fringe field in the head are documented
limitations, not loop code.

## Aperture gradients, 2026-10-21

`pyradmc/geometry/aperture_gradient.py`, `examples/aperture_gradient_demo.py`. The
question: can a Monte Carlo gradient of the dose
with respect to a leaf tip or jaw edge, perhaps via Warp's autodiff, beat the bixel-Dij
chain rule that direct aperture optimization uses?

**Do not tape the transport.** Pathwise autodiff of the transport kernels is the wrong
tool on three independent grounds: discrete decisions (interaction channel, voxel index,
rejection loops) have zero derivative almost everywhere, so the gradient is silently
biased rather than noisy; the step loop is a data-dependent `while` loop and secondaries
move through atomic-append queues and reused buffers, none of which a tape can replay;
and the engine compiles with `enable_backward=False` on purpose (3x compile time). Under
attenuation-only collimation it is also unnecessary: an edge coordinate enters a history
only through its primary weight, the transport after the stack never sees it, and the
dose is linear in the weights, so `dD/dx = E[dT/dx K]`. Every gradient estimator is
then an ordinary `Source` with no engine change. For fluence or transmission-mask
parameters the Dij already *is* the Jacobian.

**The tape fits only the geometry, and there it is blind to edges.** Taping the scalar
collimation twins (`backends/warp/aperture_ad.py`) gives each ray's `d(chord)/dx` exactly
(matches the float64 host central difference). That pathwise derivative is the whole of
what autodiff of a fully taped run could return, and it fails twice:

- A straight face hit end-on makes `T` jump, so the derivative is a point mass on the
  edge line, which no sampled ray ever lies on: the tape returns **exactly zero** for a
  jaw under a parallel beam (chi2/ndf 658 against the oracle). This is the boundary-term
  failure known from differentiable rendering (Li et al. 2018, edge sampling).
- At a rounded tip the chord grows like `sqrt(delta)` from the apex, so the per-ray
  derivative goes like `1/sqrt(delta)` and its variance diverges logarithmically (cut
  off only by the float32 ray position). The mean is right: the derivative mass per
  bin across the tip matches the exact estimator to within 1.2 sigma, down to 0.1 um
  from the apex. The estimate is not usable: the top 0.1 % of rays carry 14 % of the sum,
  so a typical run comes out low and its batch sigma does not see what it missed.
  Independent pathwise runs agree with each other (chi2/ndf 1.06 and 1.16) and all
  disagree with the exact estimator (2.4 to 3.4). Efficiency is 1/1000 of it.

**Sampling rays from `|dT/dx|` is exact and cheap.** For a translated edge,
`T(q; x) = T0(q - x)` along the leaf-travel coordinate, so `|dT/dx|` is the total-variation
measure of `T0`, of finite mass `1 - T_min`, sampled by inverting the monotone profile
(`EdgeDerivativeSource`). A jump inverts onto the edge line, a rounded tip onto its
penumbra, and the weight is a constant times the transmission through the rest of the
stack. Against the common-random-number central difference (the oracle) on 1 mm voxels,
2 MeV, real tungsten, electron transport on: chi2/ndf 1.20 (tip, ndf 113) and 1.02 (jaw,
ndf 96), at 76x and 130x the oracle's efficiency. That oracle is already restricted to the
slice of field its weights live on; over the whole field it is about 8x worse again.

**The oracle needed its own care.** At a 0.5 mm finite-difference step the oracle was
biased: chi2/ndf 11.7 (jaw) and 12.4 (tip) against the exact estimator, falling to 1.55
and 1.63 at 0.25 mm and 1.00 and 0.69 at 0.1 mm, about as h^4 (a squared O(h^2) bias).
The integrated sums agreed at every step to within 0.4 %. The per-ray response varies within
a 1 mm voxel column, and a window of +-h averages over it. At low statistics the bias hid
in the noise (chi2/ndf 1.3 at a tenth of the histories).

**A Dij gives correct leaf gradients only with fine bixels *and* the right leaf
model.** The DAO chain rule (`BixelChainRuleSource`, Shepard et al. 2002) spreads the
derivative mass uniformly over the bixel holding the tip, as for a sharp leaf end; the
true mass of a rounded tip lies in its ~6 mm penumbra on the blocked side. The
profile-aware chain rule (`ProfileChainRuleSource`) keeps the same bixel Dij but takes
each bixel's `dw_k/dx` from the transmission drop across it, which converges to the exact
estimator as the pitch shrinks. Measured on the leaf gradient of the dose summed over a
structure whose edge lies a distance from the tip (tip at 5.15 cm, ratio to exact):

| chain rule | at 0 cm | at +0.5 cm | at +1 cm | voxel chi2/ndf vs oracle |
|---|---|---|---|---|
| DAO, 5 mm | 0.98 | 1.86 | 1.04 | 393 |
| DAO, 2.5 mm | 0.74 | 0.57 | 0.90 | 285 |
| DAO, 1 mm | 0.92 | 0.58 | 0.94 | 75 |
| profile, 5 mm | 0.98 | 2.16 | 1.15 | 400 |
| profile, 2.5 mm | 0.79 | 1.07 | 0.94 | 209 |
| profile, 1 mm | 0.97 | 1.00 | 1.03 | 8 |

At 5 mm the error is the bixel resolution and the leaf model does not matter: swept
through one bixel, the worst structure-gradient ratio is 0.24 to 4.8 for DAO and 1.6 to
4.9 for the profile rule. Below the penumbra width the leaf model takes over: the DAO
rule stalls at -43 % with the structure edge 5 mm past the tip however fine the bixels,
while the profile rule converges (within 3-6 % at 1 mm). At a straight jaw face there is
no penumbra and the two rules coincide, both converging with pitch (chi2/ndf 3.2 and 3.5
at 1 mm). An earlier version of this entry read the 5 mm result as a leaf-model
effect; the 1 mm runs show it was resolution.

So a Dij-based direct aperture optimization needs about 1 mm bixels along leaf travel
near the tips plus profile-derived bixel weights to get leaf gradients right in the
penumbra region. The edge-sampled estimator needs neither: its "columns" are the leaf
edges themselves, and every history it spends is on the gradient.

**Feasibility inside an optimizer loop (measured 2026-10-21).** An optimizer needs
not the Jacobian but `g_e = sum_v dL/dD_v dD_v/dx_e`, one number per edge. Measured on
400 edges (20-pair tungsten MLC, 10 step-and-shoot segments with MU weights, C-shaped
PTV around an OAR, 46k voxels of 2.5 x 2.5 x 5 mm, 2 MeV, electrons on, quadratic
objective at a mid-optimization iterate), all edges as beamlets of one `run_dij` and the
columns contracted with `dL/dD` afterwards, six replicas per point against a reference
at 2e5 histories per edge (0.15 % noise):

| histories / edge | error of the gradient vector | cosine to reference |
|---|---|---|
| 300 | 9 % | 0.998 |
| 1 000 | 8 % | 0.999 |
| 3 000 | 3.5 % | 0.9998 |
| 10 000 | 2.4 % | 0.9999 |
| 30 000 | 0.9 % | 1.0000 |

The error falls as 1/sqrt(N); correlated and independent sampling are equivalent (the
correlated mapping gives a slightly better direction at the lowest counts). So a few
hundred to a thousand histories per edge already point the gradient within a few
degrees, which is the stochastic-optimizer regime. A clinical arc of ~15 000 moving
edges then needs roughly 5e6 to 1.5e7 histories per gradient, a second or two of GPU
transport. The relative noise grows as the gradient shrinks near the optimum, so late
iterations will need more histories than early ones.

**The host is the bottleneck, not transport.** An open beam transports 2e6 histories
in 0.04 s on the RTX 4070 (healthy clocks), but weighting rays through the 20-pair MLC in
NumPy costs 5.7 us each: the forward dose of the 10 segments took 100 s, and the first
gradient reference run 470 s. Evaluating the rest-of-stack transmission on the edge's own
leaf pair only (exact under a parallel beam, pinned bit-identical) cut the reference run
to 40 s, of which host ray sampling is still 31 s. Below ~3 000 histories per edge a
fixed ~0.5 s per run dominates, which a profile later showed is not Dij assembly but
the host pre-sampling route seeding and draining the transport queues once per beamlet
(~1.4 ms per edge); scoring the contraction instead of the Dij changed nothing at this
grid size (0.58 s both, matched batch counts).

**A Monte Carlo direct aperture optimization runs at seconds per iteration**
(`examples/aperture_gradient_feasibility.py`, same problem): projected Adam on all 400
tips and the 10 MU weights, each iteration a fresh forward dose (3e5 histories per
segment) and a fresh gradient (1 000 per edge), 1.8 s per iteration on the RTX 4070
with host ray sampling still in the loop. With a `1/sqrt(k)` step the loss fell
monotonically from 1.61 to 0.34 in 25 iterations; at a constant 0.5 mm step it stalled
after ~10 and drifted back up, the stochastic-gradient noise floor. Building the 400
edge sources once per iteration costs 0.1 s, because the mu(E) tables and the inverse
edge profiles do not depend on the leaf positions and are shared (bit-identical to a
fresh build, pinned). The first run of this study also surfaced an engine bug: the Warp
engine chose its built-in generators for `PencilBeamSource`, `ParallelBeamSource` and
`BeamletGridSource` by `isinstance`, so a reweighting subclass silently transported as
the open field (fixed: exact type, as `SpectralBeamSource` already did).

**The fan beam and the GPU route (2026-10-21).** Under a divergent fan an edge move is
not a ray translation, so `FanEdgeDerivativeSource` importance-samples: rays along the
edge from a proposal tabulated in `s = sqrt(|q - q0|)`, each weighted by its exact
`dT/dx` from the chord edge-derivative twins (Hadamard: an endpoint on a surface moving
with velocity `V` moves by `(n.V)/(n.d)`), energies from the beam's own spectrum, the
focused-jaw jump on the edge line. Two fan-specific facts carried weight. The ray tangent
to a rounded tip crosses the mid-plane short of the apex, by `R alpha^2 / 2` (measured
0.095 mm at 2.6 cm off axis against 0.096 predicted), and that sliver holds about a
quarter of the derivative mass: a proposal anchored at the apex was caught as a -27 %
bias (z = -231); the support start is now the tangent in closed form. And near that
tangent the float32 circle test cancels (`|p - c|^2 - R^2 ~ 1e-5` against an ulp of
8e-6) and the kernel dropped exactly the rays carrying the largest weights, a 1-2 % bias
that source-level means over 2e5 rays flagged at 7 sigma (a transport-level chi-squared
over three edges had not); there the ray-circle gap factorizes without cancellation and
the chord is closed-form. Unbiased against quadrature for both tip sides, straight and
focused jaws; agrees with the CRN oracle through transport.

The device route (`backends/warp/aperture.py`) uploads a whole edge set — every
segment's stack in one device table, mu(E) rows per material, the per-edge geometry —
builds the proposals on the device and generates the rays in-kernel; the contraction
(`run_beamlet_contraction`, on both engines) scores `g_j = sum_v a_v D_vj` per column
and batch without a Dij, in a fixed reduction order. A 400-edge fan gradient (6 MV,
electrons on, 10 segments, 1 000 histories per edge) took 0.04 s against 2.67 s on the
host route; rebuilding the 400 edge sources after a leaf move fell from 3.94 s to 0.04 s
with the closed-form support start and device-built tables.

**A Monte Carlo direct aperture optimization on a 6 MV fan runs at 0.6 s per
iteration, fully on the GPU** (`examples/aperture_gradient_fan_dao.py`, RTX 4070 at
healthy clocks): per iteration a device head pre-solve in attenuation mode plus transport
for each of the 10 segments (4e5 histories each, one primary sample shared by the
segments: 0.52 s) and the 400-edge gradient (2 000 histories per edge: 0.09 s). The loss
fell from 1.65 to 0.26 in 40 iterations, about 25 s in all. The forward dose is now the
cost; the gradient no longer is.

Correlated sampling, the shipped Dij default, makes the columns share their
fluctuations, so a chi-squared across columns is inflated (AGENTS.md 8): one fan
comparison failed for exactly that reason before any kernel existed, and an earlier
contraction test had passed only by the luck of its seed. Cross-column comparisons
use the independent mapping.

Open, stated: the parallel-beam sources stay monoenergetic and parallel-only; the fan
estimator needs focused leaf sides, the focal spot at the stack frame's origin and the
aperture axes on the frame's axes (a gantry angle is the adapter's frame rotation, as
for every source). Leaf scatter (the first-Compton pre-solve) moves photons when the
edge moves and is not covered; the attenuation configuration is.

## Exterior air under a uniform field, 2026-10-30

**The problem.** At 1.5 T with 3 cm of air kept around a TG-119 plan, about 70 % of the wall
was field-in-air: the gyration cap binds on every air substep, about 31 per gyration, while
almost nothing physical happens there. The air cannot just be removed: without it the body's
outer shell is 1.8 % low at 1.5 T and 4.2 % low at 0.35 T, because electrons must be able to
curve back.

**What was built, and what is not decided.** `ExteriorAirMap`: the air face-connected to the
grid boundary, with an exact box-to-box safety distance per voxel. Where it is at least
0.5 cm a substep takes exact helix chords limited by that safety and the energy fraction,
because path bounds displacement. Data, not a flag (AGENTS.md 2.10): the map is derived
from the grid, sits next to the grid and the field, and `exterior_air=None` is the current
stepping. The default and the 0.25 cm minimum are recorded below.

**Default-on, by the maintainer, with the shift unexplained (2026-10-31).** The evaluation
below was at a 0.5 cm minimum and recommended waiting until the 0.35 T Fano shift was
explained and the plan itself measured. The maintainer decided otherwise: "keep it on and warn
about the shift, since there's basically no relevant dose change within the relevant regions of
the body", and "I'm okay for a shorter minimum. Performance here is critical." So under a
uniform non-zero field the engines derive the map themselves and warn once per engine, at
construction, so that an optimization loop is not flooded. The shift remains unexplained and
the TG-119 plan's own wall and shell dose remain unmeasured on this branch. Once-at-
construction also means an engine built and never run still warns.

**At the 0.25 cm minimum.** Rerun in full, same statistics. Wall, new over old, 100 M, best of 3,
2520 MHz: 0 T 1.01, 1.01, 0.99 at 0, 3, 6 cm (noise); 0 cm 0.99 and 0.91; 3 cm 0.64 (0.35 T),
0.48 (1.5 T, 6.01 to 2.89 s) and 0.30 across the body (10.0 to 2.98 s); 6 cm 0.45 and 0.38.
Absolute times in that session ran about 20 % above the 0.5 cm table at the same clocks, kernel
unchanged and unexplained, so compare ratios. Realistic: shell -0.039 +- 0.050, -0.045 +- 0.060,
+0.015 +- 0.066, -0.058 +- 0.050 %, body within 0.003 +- 0.018 %, block p 0.10 to 0.57; 6 cm and
noisy CT air the same within noise. Power rose: 4x inflated safety moves the shell -1.13 to
-7.1 % (0.5 cm: -0.46 to -6.7 %), block p at most 1e-210 (0.5 cm: about 1e-6); 1.5x is still
caught only at 0.35 T (-0.70 %). The wrong chord is still invisible in the realistic comparison
(shell at most +0.11 +- 0.07 %).
Fano, map against current: +0.13, +0.02, +0.18, -0.07 % (cavity) and +0.26, -0.03, +0.34, -0.07 %
(long-step voxels), against 1.5x (-1.5 / -1.6 %), 4x (-4.0 / -11.9 %) and the wrong chord (cavity
-7.5 to -24 %, long-step voxels -9 to -44 %). The shift: +0.23 +- 0.04 % and +0.39 +- 0.04 % over
three seeds at 1 MeV, 0.35 T; worst tested +0.57 +- 0.22 and +0.75 +- 0.22 % at 0.5 MeV, 0.35 T with
a 2 cm wall. Not larger than at 0.5 cm, and still not explained. The base Fano gates hold on the
new path at unchanged tolerance when a 2 cm air gap is declared exterior.

The rest of this section is the evaluation at the original 0.5 cm minimum.

**Who is in the air.** Counted on the reference loop (100k histories, 6 MV 10 x 10 cm AP,
3 cm margin, no kernel change): air is only 5 to 11 % of mean substeps. Of those at 1.5 T,
along the body axis, 62 % belong to electrons that never reach the body, 35 % to returning
ones and 4 % to ones that left for good; across the body 31, 17 and 51 %. At 0.35 T across
the body it is 9, 44 and 46 %. So at 1.5 T the cost is mostly *not* the electrons that had
to be kept. The longest single electron is the telling number: 3667 and 8630 substeps fall to
1371 and 2270, while the mean per history falls only from 7.26 to 7.08 and 7.74 to 7.16.
Wall follows the lanes that last, as expected of a width-bound kernel; this was not measured
in the kernel itself, so it is an inference from the reference counters and the wall.

**Wall.** RTX 4070 at 2520 MHz, interleaved, best of 3, one engine alive, 100 M histories,
tabulated body of 3 mm voxels, ratio new over old: 0 T 1.00 at every margin; 0 cm 0.99 and
0.95; 3 cm 0.64 at 0.35 T and 0.65 at 1.5 T along the body (5.89 to 3.80 s), 0.43 at 1.5 T
across it (10.0 to 4.26 s); 6 cm 0.49 and 0.50. At 10 M histories, best of 5, a minimum safety
of 0.25 cm gives 0.63, 0.49, 0.30 and 0.49, 0.40 at the same points, and 1.0 cm gives 0.81,
0.84, 0.67 and 0.61, 0.69. The 0.25 cm map passes the same Fano and realistic comparisons
(shell within 0.06 +- 0.05 %; Fano map against current at most +0.34 +- 0.12 %), without its
own mutant runs.

**Accuracy.** Tabulated, 6 MV, 8 seeds of 40 M per arm, new against old, shell the outer two
voxels: at 3 cm shell -0.039 +- 0.049, -0.046 +- 0.057, +0.005 +- 0.067 and -0.062 +- 0.051 %
(1.5 T along AP, across AP, along LAT, 0.35 T along AP), body within 0.003 +- 0.018 %, block
chi-squared p 0.11 to 0.59. A 6 cm margin and noisy CT air (log-normal, up to 8x density
contrast inside the region) are the same within noise. Power: a 4x inflated safety is caught
everywhere (shell -0.46 to -6.7 %, block p near 1e-6 or below); 1.5x only at 0.35 T
(-0.70 %).

**A wrong chord is invisible in body dose.** The small-step chord put in the long steps moves
the shell by at most +0.07 % at those statistics, so the realistic comparison gives it no
protection. The Fano cavity sees it at once (cavity -7 to -18 %, long-step voxels -10 to
-47 %), the fast twin check at 1.5 T, and the analytic orbit test directly.

**Fano.** Field-free the new cavity is within 0.25 %. Map against current stepping moves it by
+0.07, -0.09, +0.28, -0.14 % (cavity) at 0.5 / 1 MeV and 0.35 / 1.5 T, all inside the 1 % gate.
The +0.28 % is real: over three more seeds at 100 M, 1 MeV and 0.35 T, it is +0.25 +- 0.03 %
(cavity) and +0.47 +- 0.04 % (long-step voxels), and +0.54 / +0.82 % at 0.5 MeV with a 2 cm
wall, always toward unity. Not explained. The current stepping's own -1.3 to -1.4 % on this
cavity is in AGENTS.md section 8.

## Hazards learned the hard way

**Kernel compilation could leak into host modules.** Loading the Warp physics patched
`sys.modules`, and any module first imported inside that window bound the kernel-side
`uniform` permanently — silently breaking the *reference* backend for the rest of the
process. Fixed by evicting modules first imported in the window; regression-pinned in a
subprocess test, because an in-process test cannot reproduce the import ordering.

**Verify GPU clocks before believing any timing on the development laptop.** Its power
state has been observed drifting several-fold, and once ran at 210 MHz under full load —
faking a uniform multi-fold regression across every CUDA benchmark. The tell is CPU rows
getting *faster* while GPU rows get uniformly slower. Only interleaved-median ratios are
trustworthy there.

**Micro-optimizing kernel arithmetic measures zero.** Shared logarithm nodes and float
quantization changed nothing: nvcc already eliminates the redundancy. The bottleneck was
never arithmetic.

**A phase space must be normalized per original primary**, not per stored record. Caught
by a demo whose absolute dose was wrong, not by a unit test; now regression-pinned.

**The random hinge's second chord stops at a voxel face; the nudge across a face is a
free move charged by the next substep in the new voxel.** Found 2026-10-17 by the Fano
test in a field, at *zero* field: a water / air-density / water slab showed gap-to-wall
dose-per-mass of 5.1 and 2.9 for 0.1 and 0.2 cm gaps at 0.5 MeV, and a 2 cm gap at a
hundredfold contrast still +7.9 % (0.5 MeV, ECUT 0.05). Three mechanisms, all in the
boundary handling and all predating the field: (1) the voxel-face cap is taken along the
pre-hinge direction, so after the deflection the second chord could end in the
neighbouring voxel and file its share of the substep's loss — computed with the start
voxel's density — there, with range-out terminations landing there too; (2) the chords
split the full capped length *including* the nudge past the face, so on short final steps
the first chord overshot the face and the second ran inside the neighbour; (3) the nudge
itself was transported path charged at the old voxel's density, so an electron ranging
out in the last micron before an air face was carried into the air with a sliver above
ECUT and terminated there. The fix (2026-10-18, reference loop and Warp twin alike): a
chord that reaches a face stops on it, with its loss scaled to the shortened length and a
Møller event sampled beyond the face not reached (the flight is memoryless and re-sampled
in the next voxel) — PENELOPE's rule for an interface met on the second leg; under a
field the first chord is cut the same way, since it bends off the pre-rotation cap; the
chords split only the path inside the voxel; the particle is carried across by a
geometric nudge that the next substep charges at the new voxel's density (a ``carry``
length), or left just inside the face if it is terminal there; and a face-limited
substep whose second chord ends within a nudge of the face counts as reaching it, else a
rounding residue leaves the particle a zero-length step short of the face for ever (that
infinite loop was found the hard way, by a test hanging 15 hours). Measured on the
embedded Fano phantom at ECUT 0.05 (test instrument), 0.5 MeV, 0.2 cm gap, CUDA and Warp
CPU agreeing: **air contrast 2.9x -> 0.98 +- 0.003; hundredfold +7.9 % -> -0.9 %; tenth
-0.6 % -> +0.9 %**, all for a 0.2 cm gap, while a 2 cm gap is within 0.4 % at every
contrast; the thin gap's residual halves at a substep fraction of 0.03 (-1.1 / -0.9 %)
and is within 1 % at 0.02 (-0.2 / -0.6 % at 0.5 / 1 MeV; -0.8 / -0.4 % under 1.5 T,
which shortens its substeps), so the remaining -2 % at the shipped GS fraction of 0.20
(0.987 at 0.10) is step-size convergence of the hinge at an interface, not bookkeeping,
and the validation tier now gates all three statements (field moves the ratio < 1 %,
field-free residual < 1 % at a tenth and < 3 % to air, converged < 1.5 % at 0.02 with
and without the field). The shipped GS fraction stays 0.20 (AGENTS.md section 8: an
accuracy-defining change needs the realistic-geometry measurement); an earlier draft of
this entry called the baseline fraction 0.05, which is the Gaussian hinge's default,
not the one these runs used. (Building the gate taught a second lesson: a light slab
open to the phantom's lateral faces loses electrons sideways over their metre-scale
range with nothing replacing them — a 17-23 % field-free deficit at a hundredfold
contrast on an 8 cm wide phantom — so the slab is embedded laterally in water.) Dose
effect in the electron return effect's slab (6 MeV, 1.5 T): the air voxels adjacent to
water drop about threefold, the water side within 2 %; field-free water-only results
move at the 1e-4 level (deposited energy 1.7348e6 -> 1.7342e6 MeV on the 64^3 open field).

**A particle that has reached a voxel face is carried across along the face normal, and a
chord cut at a face turns by the cut chord's gyration angle.** Two corrections to the
chord-cut rule above, both found by its first perf A/B (2026-10-18). (1) The nudge across
a face was a micron along the *direction*; at grazing incidence its normal component is
below one float32 ulp of a coordinate near 10 cm, the position does not move, and a bent
chord cut at the face with no in-voxel path left is cut again next substep with
zero-length chords — the cut path has no hinge and no rotation to turn it away — so the
lane sits on the face charging one carry micron per iteration until its energy is gone.
The water / air slab at 1.5 T ran **7.6x slower on the GPU** and not at all slower in the
float64 reference loop (substeps per history 1615 with the cut, 1606 without). The nudge
is now a micron along the normal of the face the chord reached (``voxel_face_axis``,
``nudge_across_face``), always resolvable, the same micron geometrically; it applies to
every crossing, field or not. (2) Both half-rotations of a chord used the full chord's
gyration angle even when the chord was truncated at a face, so every cut over-turned the
direction without the matching path; the second half-turn is now the cut chord's whole
angle minus the first half-turn, so direction and path stay on one arc. Gated by the
Fano-in-field tier and the slab throughput in the perf tier.

**The Warp kernel takes both ends of a substep's continuous loss through the same
inverse-range table.** The reference loop evaluates ``E_end = r^-1(r(E) - rho s)`` on
one piecewise-linear range grid, whose forward and inverse interpolations are exact
inverses of each other. The kernel tabulates range-of-energy and energy-of-range on two
different log grids, and until 2026-10-18 computed ``de = e - E(R(e) - rho s)``: the
round trip ``E(R(e)) - e`` is a fixed error of order 1e-6 MeV per substep, invisible
against a 5 % step but comparable to the tens of micro-eV a gyration-capped substep in
air loses, and because the kernel clamps ``e_end <= e`` every substep whose loss fell
below the error lost *nothing*. Found by the Fano test in a field at air density, where
the gyration cap makes the substeps short: gap-to-wall dose per mass 0.984 at the shipped
cap of 0.2 rad and 0.855 at 0.05 (1 MeV, 1.5 T, 2 cm gap), 1.004 and 1.000 with
``de = E(R(e)) - E(R(e) - rho s)``; field-free the same gap moved 0.9947 -> 0.9995.
One extra table lookup per substep. The lesson generalises: any per-substep quantity
with a fixed absolute error is a bias that scales with the substep *count*, and the
field, by capping the substep in air, multiplies that count a thousandfold relative to
the loss.

**Flipping a validated default re-rolls every fixed-seed statistical test.** Expect around
a 1 % trip rate across the suite, and repair those by fixing the oracle, never by
loosening the tolerance.


## Head pre-solve setup cost, 2026-10-22

`presolve_head_device` was paying a fixed host cost on every call that has nothing to do
with the head physics: a scalar-query loop over the energy grid for every device
material (`_MuTables`, 512 nodes x total and Compton x each material, through
`TabulatedCrossSections.mu_over_rho`), a fresh flatten and 19 small `wp.array` uploads
of the stack, a re-upload of the log-mu tables, and an `astype(np.float32)` copy of
eight primary columns that `sample_batch` already emits as float32. An aperture
optimizer repeats the call hundreds of times with the same materials.

**Decision.** Memoise at the interface boundary, not by vectorising the lookup. The
curves are pure functions of `(source, material, grid)`, so `geometry/mucache.py` keeps
them per source object (weak reference, entry dies with the source, keyed by identity),
returning the very arrays the removed loops built, element for element. Density is not in
the key, so a retuned leaf density reuses the curve and only re-scales and re-logs.
`geometry.head.mu_tables` also memoises the assembled `_MuTables` (bounded at 32 per
source), and the Warp pre-solve keeps the device upload of the tables on that object and
of the stack per stack *object* (identity rather than value keys because `-0.0 == 0.0`; the
object is frozen and `MLC` now coerces its leaf arrays to tuples of floats and the stack its
devices to a tuple, so neither can be mutated in place under the cache; a test pins both
the key and the lock-free weakref eviction, which deadlocked under cyclic GC when it took
the cache lock). The same curve memo serves `_StackTransmission`. Primary columns
go up through `np.ascontiguousarray(..., float32)`, a no-op when they already are.
Vectorised array-valued lookup was rejected: `np.log` and `math.log` may differ in the
last bit, so it could not promise the bit-identity the memo gives for free, and the cold
build is paid once per source.

**Measured** (2026-10-22, RTX 4070 laptop shared with three other agents, so GPU rows
are contended; best-of-N, old and new alternated in separate processes, 3 rounds, all
within 5 % between rounds). 2-tungsten-device stack with a 60-pair MLC and an air-free
attenuation pre-solve:

| quantity | before | after |
|---|---|---|
| `_MuTables` build, tabulated, 3 rows x 512 | 4.6 ms | 0.058 ms warm (cold unchanged) |
| whole pre-solve at 2000 histories (setup-dominated) | 5.1 ms | 1.05 ms |
| pre-solve at 400k histories | 101 ms | 98 ms (primary sampling is 84 ms of it) |
| `BeamFrame` construction | 40 us | 27 us |
| `MLC` (60 pairs) / `BeamLimitingStack` | 10 us / 1 us | unchanged |

A collimator object costs 10 us (`MLC`, 60 pairs) and 1 us (`BeamLimitingStack`) here, already
far under the 0.2 ms target, so their validators were left as they were (a vectorised
rewrite measured no gain and was not exactly equivalent on contrived inputs). Only
`BeamFrame` changed: `np.allclose` written out as the same inequality, identical
decisions. `np.linalg.norm` in `_as_unit` was left alone because replacing it can move the
last bit of every axis.

**Bit identity** was checked on saved outputs of the unchanged code: the three log-mu
tables (analytic water; EPICS tungsten + air) and the seeded pre-solve exit phase space
in attenuation and first-Compton mode on cpu and cuda separately (records sorted, since
the atomic append order is not deterministic) are `np.array_equal` before and after.
Pinned in `tests/unit/test_presolve_setup.py` (against the scalar loops reproduced as
oracles) and `tests/physics/test_warp_presolve_setup.py` (warm call equals cold call).
Not changed: `StackArrays`/`upload_stack` layout, the engine, any kernel, any default.
The memo assumes a `CrossSectionSource` is immutable after construction, as every
shipped source is (stated on the interface; `mucache.clear()` is the escape hatch).
Bit-identity holds for Python-float densities. A numpy `float32` density used to build
float32 tables under NEP 50 scalar rules; densities are now coerced with `float()` where the
pre-solve builds its table key, so such inputs get float64 tables (a deliberate behaviour
change, pinned in `tests/physics/test_warp_presolve_setup.py`).

## Resident Warp device state, 2026-10-22

**The Warp engine keeps its device state between calls; a plan-optimization loop was
paying setup, not transport.** Profiling ten consecutive `run` calls (48x40x24 water,
400k histories each through a mostly closed 6 MV transmission mask, RTX 4070 Laptop)
showed per call about 5 ms re-uploading the cross-section tables — mostly `astype` and
copy of the 12 MB float32 Goudsmit-Saunderson grid, although the host build was already
cached — about 2 ms allocating and zeroing four queues of twelve columns plus RNG slots
and counters, and a `synchronize_device` plus three or four synchronizing readbacks per
batch. Transport kernels were a small fraction of the wall.

Now kept per engine and device: the tables per `(ecut, pcut, e_max, with_gs)` (the GS
grid shared across `pcut`; the four most recently used keys, so an ECUT sweep does not
park a 12 MB grid per cut), the transport grid and field, the last scoring geometry and
up to eight spectra, and a pool of transport workspaces — queues, slots, the counters in
one array, lane streams — shared by `run` and `run_dij`. Two kinds of key:

- **Engine fields** (grid, field, cross-section source) are frozen dataclass fields, so
  a different one is a different engine; in-place mutation of their arrays is
  unsupported, as it already was for the host table cache.
- **Per-call arguments** (the scoring grid, the spectrum) are matched by identity with
  a strong reference held. That is only sound because their arrays are read-only:
  `Spectrum` already was, and `ScoringGrid` / `CylindricalScoringGrid` now copy
  `voxel_mass` and mark it read-only (a review probe showed `sg.voxel_mass *= 2` between
  two calls silently doubling the dose of the second).

**Memory policy: the pool holds what the last call needed, never the largest so far.**
Every call refits its workspaces exactly, growing or shrinking. A steady workload — an
optimizer's loop of equal calls — reuses them untouched; an alternating big/small
workload reallocates on each change, as every call did before. A first version kept the
largest-ever size: it parked 864 MiB behind tiny calls after one 300k run (1760 MiB
after a two-lane run) and let a Dij's dense group maps ride on a big run's queues (peak
1325 -> 2054 MB, 64x64x48 water, 256 beamlets). With the exact refit, peak memory equals
the pre-change engine in every sequence measured (run, dij, run+dij, dij+run, run+run).
What stays held between calls is the tables and voxel maps plus the last call's queues
(about 0.9 GB after a full-width `run` on this card, per lane);
`WarpEngine.release_device_memory()` hands it back. The Dij auto group size counts idle
pooled bytes as free (each is released or reused by the shard), so it is the size a
fresh engine gets — pinned with a simulated device in the test file below.

**Dense dose maps stay per call** — not to spare memory in general (the pool holds the
last call's queues, which are of the same order), but because parking them buys little
and costs a lot: a `run`'s five voxel-sized maps took about 0.1 ms to allocate and zero
on the 48x40x24 grid (profiled, ~25 us each) against ~2 ms for the queues, while holding
them would add 48 bytes per scoring voxel between calls (2.5 GB on a 512x512x200 CT). A
Dij's group maps are sized per call from free memory and stay per call for that reason.

**Books read in one transfer, majorant checked in the same readback.** The int64
counters share one array (one 128-byte line each) and are still cleared and read per
batch (`run`) or per group (Dij), so no int64 sum spans more than before. The kernels'
int32 majorant-violation counter is aliased onto the low half of a zeroed int64 slot of
that array (little-endian on every Warp target; `kernels.py` untouched), so the per-pass
readback raises in the pass that made the violation at no extra transfer. The explicit
`synchronize_device` in front of default-stream readbacks is gone (kept after
concurrent lanes).

Pinned in `tests/integration/test_warp_resident_session.py`: every call on a warmed
engine equals the same call on a fresh one (run routes incl. pre-sampled, dose-to-water,
KERMA, scoring grid, Dij incl. `devices=[...]`, lanes on cuda, a field engine); calls
after an aborted one (a source failing mid-run, a queue overflow) equal a fresh engine's,
and an overflow on a pool fitted to a larger call raises the same error as on a fresh
engine; the pool's size after each call; the bounded table cache; the early majorant
raise. Pre-change golden arrays matched exactly on cpu and cuda:0 after every commit.

Measured, interleaved A/B against the pre-change code in separate processes on a GPU
shared with other jobs (clock checked under load at 2.27 GHz, no power cap); ranges are
the best-of values over three alternations (cuda) or two (cpu), best of 3 loops, 30 tiny
runs, 15 tiny Dij each:

| | cuda before | cuda after | cpu before | cpu after |
|---|---|---|---|---|
| ten collimated runs (400k histories each on cuda, 40k on cpu) | 111-120 ms | 20-22 ms | 395-423 ms | 72 ms |
| tiny `run` (64 histories) | 7.4-8.7 ms | 0.88-0.92 ms | 7.4-7.7 ms | 0.94-0.98 ms |
| tiny `run_dij` (16 beamlets x 16) | 8.4-8.7 ms | 1.62-1.69 ms | 23-24 ms | 15.5-16.6 ms |

Recorded in `tests/perf/test_warp_setup_overhead.py`. What remains of a tiny call is
mostly the drain loop's per-round count readbacks and launch overhead, which this change
left alone.

## Warp drain schedule, 2026-10-22

**The queue drain launches blind rounds and reads the counts back once per block.**
The drain loop used to read every queue count to the host before launching on it — 8-10
synchronizations per drain on a 6 MV-class chunk, which needs 3-5 rounds (primary photons,
their electrons, then bremsstrahlung and delta generations of a few hundred and a few
dozen particles). Rounds are now launched at queue capacity, the transport kernels guard
`tid` against the device-side count, a one-thread kernel retires each consumed queue
(booking overflow and the last busy round on the device), and one status readback per
block of `k` rounds decides whether another block is needed. `k` adapts to the round
count of the previous drain on the device, so a steady workload drains with one readback.
`WarpEngine(drain_rounds=0)` keeps the host-sized schedule, and cpu uses it by default:
there a readback is a memory read and a capacity-wide launch loops over every slot.
**Bit-identical by construction and verified**: a run is a function of the multiset of
particles each launch consumes, and an empty launch consumes nothing; 94 saved pre-change
outputs (every host- and in-kernel-generated run route, Dij routes, run and Dij lanes, a
1.5 T field) matched bit for bit on cpu and cuda. The device phase-space route was checked
in process only — one buffer transported under each schedule — because the device
pre-solve that fills the buffer is itself order-nondeterministic.

**The gain is 3-7 %, not the readback count.** Interleaved in-process A/B, 16 pairs, on
the shared 4070 (clocks checked at 2535 MHz, other jobs at ~60 % utilization): ten
48x40x24 collimated 4e5-history runs 0.934x wall, the 64^3 open field 0.968x. Most of the
time inside the old readbacks was waiting for transport that has to happen anyway, as the
2026-07 replay measurement found. On the collimated optimizer-loop workload the transport
kernels are only ~1.3 of ~15-18 ms per call (Warp kernel timing); the rest is per-run
setup — memsets of freshly allocated queues (~4.1 ms), table and grid uploads (~1.4 ms) —
and the per-batch book readbacks and `synchronize_device` in `run()`. Those, not the
drain, are the next levers for small runs.

**A blind launch's grid is one chunk wide, not the capacity and not one device-full.**
Warp's grid-stride loop walks the empty capacity behind the count guard. A capacity-wide
grid (16x the blocks) cost ~2-3 % against the chunk-wide one; grids of 2-16 blocks per SM
were 1-8 % slower than chunk-wide, because the first round's work then runs serially per
thread — the persistent-threads result again.

**CUDA graph capture of a block: not built, bounded at near zero.** Per drain the host
enqueues a whole block in 0.49 ms (collimated) / 0.67 ms (open) while the block's GPU
work takes 1.5 / 2.3 ms more after that, so the GPU is never starved inside a drain;
replaying a captured graph could save only the first launch's issue latency. Against it:
at the time the queues were reallocated per run (so a capture per run; the resident
workspaces since remove that objection), the round index is baked into the retire
launches, and cpu has no graphs. Revisit only if a workload's per-drain GPU time falls
below its host enqueue time. The drain's status array and pinned readback element live
in the pooled lane workspace, made on first use and kept across refits.

**Review fix (integration):** the sequential `run()` routes now pass the lane's pooled workspace to every chunk transport; before, `_drain_queues` built a throwaway `_Workspace` (fresh status storage) per chunk on that path. A test counts workspace constructions during a warmed sequential run and requires zero.

## Segmented fans in one launch, 2026-10-22

**A plan's segments are the beamlets of one source.** An aperture-optimization loop
evaluated 10 segments of a 6 MV fan per iteration as 10 attenuation-mode device
pre-solves plus 10 `run()` calls: 20 launches with their own buffers, drains and syncs,
GPU utilization 0-35 %. `SegmentedFanSource` (`geometry/segments.py`) makes segment `s`
beamlet `s`: a history samples the `SpectralBeamSource` fan and carries
`exp(-sum_j mu_j(E) L_{s,j})`, the stack transmission at segment `s`'s settings. That is
the pre-solve's `mode="attenuation"` **with `air=None`**, and `CollimatedSource`: no head
scatter, no leaf-scattered photons, no contaminant electrons, and **no air attenuation**
(the pre-solve's optional `AirColumn` has no counterpart — a stated approximation of
this source). One bookkeeping difference: the pre-solve drops primaries below `PCUT`
or of zero weight when it slides them to its exit plane, while here every fan photon
reaches transport, which ends a sub-cutoff photon at once; the routes agree for spectra
above `PCUT` (every shipped MV spectrum; the Ali-Rogers floor is 0.15 MeV). `run_dij`
returns one column per segment. `plan(weights)` is a `Source` whose histories pick
segment `s` with probability `w_s / W` and carry `exp(-tau_s)`, so one `run()` returns
`sum_s (w_s / W) column_s` per history and the caller scales by `total_weight` `W` —
no Dij, no dense per-segment maps, no truncation. The weight is normalized on purpose:
the emitted and deposited books are int64 fixed point (1e-9 MeV quantum, ceiling about
9.2e9 MeV), and a primary weighted by `W` of hundreds of MU wraps them silently after
about 1e7 histories.

**Layout: one stack, per-segment columns.** Segments share the fan, the frame and the
stack structure; they differ in jaw edges and leaf tips only. The device keeps the
pre-solve's `StackArrays` unchanged plus a `SegmentArrays` of edges indexed
`segment * n_devices + device` and tips `segment * n_tips + tip`, so the chord is the
existing `jaw_path_length`/`mlc_path_length` twin at that segment's settings and the
attenuation is the pre-solve's `MuArrays` table built from the same host `_MuTables`. The
constructor takes the settings as arrays over a template stack, so an optimizer builds no
`MLC` per segment (`with_settings`, 0.1 ms for 10 x 20 pairs, also reuses the attenuation
table and keeps this source's settings for anything not given; ten validated `MLC`
stacks cost 1.0 ms); the arrays are stored read-only so the lazily built host stacks
cannot drift from a device upload. Routing is exact-type: `SegmentedFanSource` with an
exact `SpectralBeamSource` fan (and `SegmentedPlanSource` over both) generate in-kernel;
any subclass is host pre-sampled.

**One fan sampler for every generator.** The spectral fan's CDF inversion and ray were
written out in each of three kernels, and this source would have added two more copies
plus a discrete segment selection — sampling code in `backends/`. They now live once in
`pyradmc/geometry/fan.py` as single-source scalar functions (`fan_primary`,
`cdf_lower_bound`, `select_by_cdf`, compiled through `_KERNEL_MODULES`, runnable on the
host and test-pinned there against the fan's own `emit`). The existing generators'
queue output (energy, position, direction, weight, tag, RNG slot, emitted book) was
saved before the refactor and is bit-identical after it on cpu and cuda; the segments
module compiles with the transport kernels' options (`fast_math`), so a segmented
history's energy and direction are bit-identical to `generate_spectral_beamlets`' for
the same `(seed, key)` on one device (test-pinned).

**Statistical evidence, and why the first version of it was empty.** The equivalence
tests as first written compared 1 cm voxels at 2.4k histories per column in KERMA mode.
There, most masked voxels hold about one deposit per batch, so each voxel's z^2 is
bounded near or below 1 while the batched null mean is 1.2-1.4: the statistic sits below
its null *regardless of bias*, and the tests had no power. An independent review showed
it: a column permutation, a missing MLC, a missing jaw, a mean-energy attenuation and
mirrored tips all passed at p = 1.0 (chi-squared/null about 0.5 for every one, the same
as the unbiased control). The tests now score on coarse profile bins through the engines
themselves (1 cm along the leaf travel, 4 cm across, two depth halves: true batch sigma,
tens of events per bin per batch) and mask on the *pooled* dose, not on one side's
upward fluctuations. Calibrated: 60 unbiased seed pairs give KS p 0.68 / 0.29 / 0.50 per
column. Power, reviewer's host-route mutants at 12k histories per column, independent:
column permutation, missing jaw, missing MLC, mirrored tips and bin-low-edge energies
caught; the mean-energy mutant at p = 0.011 (caught at 40k, correlated, together with all
the others). Swapping the two devices' attenuation rows is invisible by construction (both
are the same water). In-kernel mutants — stream key from the group-local index, tag
always 0, weight from the wrong segment, every segment reading segment 0's tips or jaws,
plan weight doubled, plan always segment 0 — are each caught by at least two tests, the
deterministic generator pins among them (queue read back: bit-equality with the spectral
generator, tag `t // per_batch` at `group_start > 0`, weight equal to the host
transmission within the float32 chord tolerance of `test_warp_compiled_stack`, plan
segment from the replayed first uniform) and a correlation pin (identical segments give
bit-identical columns when correlated and different ones when not).

**A fixed-seed re-roll, not a tolerance change.** With the strengthened oracle the
reference comparison at `SEED` lands at p = 0.006 on segment 1. It is a fluctuation:
10 further seed pairs give uniform p-values (KS p 0.18); the Warp in-kernel and host
routes agree at 400k histories per column; and over 12 seed pairs on segment 1's stack
the existing `CollimatedBeamletSource` shows the same ref-vs-Warp low-p rate as this
source (8 % below 0.05 each, one reference seed driving every comparison it enters
low). The test runs at `SEED + 1`. Warp cpu and cuda draw the same counter-based
streams, so their columns differ only by float rounding (about 1e-5 relative): the two
device parametrizations of a test are one statistical trial, not two.

**The device pre-solve route cannot be a fixed-seed oracle on cuda, and a pre-solved
phase space hides variance.** After the integration merge, the comparison against
`presolve_head_device` + `run()` failed about 2 cuda executions in 12. Two causes, neither
a bias. (1) The device pre-solve appends its exit phase space with atomics, so on cuda
the same seed yields the same population in a different order (weight sum identical to
the last digit) and the run, which resamples records by index, a different dose: the
fixed-seed p-value of one segment came out 0.38, 0.0000 and 0.40 on three identical runs
— the seed is not load-bearing there. (2) A run that resamples an `n`-record phase space
with replacement reports a batch sigma blind to that phase space's own sampling error
(the latent variance `geometry.phasespace` already warns about). With records = run
histories (40k), 100 reseeded pairs per segment on cuda gave 10 of 300 p-values below
0.01 and 28 below 0.05 (3 and 15 expected), against 1 and 10 for a Dij-vs-Dij null on
the same oracle; yet the signed masked-dose difference was 0.0 +- 0.1, +0.1 +- 0.15 and
+0.3 +- 0.16 % and no profile bin showed a consistent offset (max per-bin |t| 2.6 / 1.9 /
2.1, null 2.6 / 2.6 / 2.3). The test now pre-solves on the host (`presolve_head`, the
device route's oracle, bit-reproducible: the same p-values on three runs per device)
with 20x the run's histories in records: 5 of 300 below 0.01 and 14 below 0.05, signed
differences +0.06 +- 0.11, -0.06 +- 0.12 and -0.02 +- 0.16 %. The pre-merge branch
(bce9016) gives bit-identical numbers in every one of these sweeps: the merged engine
changed nothing here. The batched oracle's p-values are skewed toward 1 in their bulk
(KS p = 0.003 on the Dij-vs-Dij null), so a KS test against uniform is not the yardstick
for it; the low-tail counts are.

**Measured.** RTX 4070 laptop at 2535 MHz, no throttle reason, the GPU shared with other
jobs, interleaved best of 7, the DAO workload (`tests/perf/test_segmented_fan_throughput.py`):
ten pre-solve + runs 1085 ms; the same sharing one host fan sample (the DAO example's
trick) 469 ms; one `run_dij` 78 ms (**6.0x**); one plan `run` 67 ms (**7.0x**). A single
400k-history `run()` of a device phase space alone costs 39 ms, so the gain is the per-run
fixed cost and the nine extra drains, not the generator.

**Not done.** History allocation in the Dij route stays equal per segment (the `run_dij`
contract); allocation in proportion to MU exists only in the plan view, and is
multinomial, because `emit` never sees the history index. Stratified allocation needs
either a per-column history count in `run_dij` on both engines or an index-aware emit.

**Review fix (integration):** the plan view's host batch (`SegmentedPlanSource.sample_batch`) is built from the segment source's `sample_beamlet_batch`, one batch per distinct segment, not from the bare fan. A segment subclass that reweights its primaries now reaches the Warp host route exactly as it reaches the reference engine through `emit` (reproduced before the fix: the reference halved, Warp did not). Voxel doses are not exactly proportional under reweighting because the photon roulette weight cap changes a few decisions; the test pins the emitted energy exactly and the total dose loosely.

## Vectorized edge sets, 2026-10-22

**An aperture gradient's edges are built from the segments' arrays, not one object per
edge.** The DAO example built 400 `FanEdgeDerivativeSource` objects per iteration
(validation, isolated and retracted stacks and their transmission models) in about
80 ms, then spent another 12 ms in `upload_edge_set` on per-edge records, a scalar
mu-curve loop over 512 energies and 53 small uploads. That is against a 0.1 s
iteration, and an arc's ~15 000 edges would have cost seconds. `SegmentedEdgeSource`
(`geometry/segment_edges.py`) lists every tip and jaw edge of a `SegmentedFanSource`:
segment-major, then device in stack order (or a given selection), then leaf pair,
then side (`neg`, `pos`). It builds the device columns with array arithmetic. The
position-free part comes from the per-edge source's own helper (`_fan_edge_geometry`,
now shared): mid-plane field, edge extent, `L_r / A`, span, `s` grid and isolated
slab, evaluated once per (device, pair, side) slot. It is tiled over the segments and
memoised per (fan, template, selection, segment count), all of which `with_settings`
keeps. The positions come straight from the settings arrays, and `q0` from vectorized
closed forms. On a host route, beamlet `k` builds the equivalent per-edge source on
first use and delegates to it (the oracle). The Warp engine generates the exact type
over an exact `SegmentedFanSource` in-kernel through the existing generator; any
subclass of either takes the host route (test-pinned with a reweighting subclass). The
fan's type is not checked: an edge source reads only the fan's spectrum and geometry,
on both routes.

**One contract, two builders, pinned equal.** `FanEdgeColumns` is the plain-data form
of an edge set (float64 and int32, before the device cast). `fan_edge_columns(records)`
builds it from per-edge records, with the old `upload_edge_set` body's arithmetic
unchanged; `SegmentedEdgeSource.device_columns()` builds it vectorized. The fixture has
focused and straight jaws on both axes; open, nearly closed (1e-6 cm) and closed pairs;
tips on the field limit; and tips whose support start needs the bisection. On it every
column is `np.array_equal` in float64, every uploaded device array (the device-built
proposal tables included) is equal, and `run_beamlet_contraction` (values, sigma,
energy books) is bit-identical, on cpu and on cuda separately, correlated and
independent. Two numerical points carried weight:

- `np.hypot` and `math.hypot` differ by one ulp on 18 % of inputs (measured). The
  vectorized tangent-point slab test therefore re-decides every point within 1e-12
  (relative) of a slab face with the scalar definition. A test that places slab faces
  exactly on the tangent point fails without that guard. `q0` itself uses only `sqrt`
  and arithmetic, both correctly rounded, so it is bit-equal without any guard.
- The bisection fallback is vectorized over the edges that need it, using
  `MLC.path_lengths`' interval primitives in its expression order, so every halving
  takes the per-edge loop's branch.

**Upload.** Every column goes up in one float32 and one int32 transfer, sliced into
the `EdgeSet` fields: a small cuda upload costs ~50 us, a view ~7 us. The mu rows come
from the per-source curve memo (`geometry.mucache`: the same scalar queries, element
for element). A new `s_row` index lets edges share `s` grids, one per slot instead of
one per edge, which saves 30 MB of device memory at 15 000 edges; the per-edge route
keeps `s_row == table`. The proposal tabulation can run its 513 chord evaluations per
edge in a node-parallel kernel before the unchanged per-edge sums. That pays only
while the one-thread-per-edge kernel starves the card (interleaved, same edge set):
400 edges 1.53 -> 0.69 ms, 4 000 edges 1.23 -> 0.83 ms, even at 8 000, and worse at
15 000 (2.29 -> 2.95 ms). So it is taken below 128 edges per SM, on cuda only, and
both forms give the same bits (test-pinned). Before any change, a snapshot was taken
of the per-edge route's uploaded arrays and contractions (256 arrays, cpu and cuda);
it was bit-identical after every step.

**Found and fixed: the in-kernel near-tangent chord was wrong outside its regime.**
`_block_terms` took its closed-form near-tangent chord whenever `s^2 < 2e-3`. That
chord is exact only where `q0` is the tangent ray and the bare disc chord lies inside
the slab. A support start found by bisection is not a tangent ray (it is a ray
clipping a slab corner), and a tangent point close to a slab face has its disc chord
cut by the face. On the fixture (2 cm slab, `R` = 20 cm, off-axis field, 16 000
histories per edge) the host and device routes disagreed on every bisected edge
(+15 to +30 %, z up to 14) and on a closed-form tip whose tangent point is 2.5 mm
inside a face (z = -7.4). Per ray in the near-tangent band, the chord came out 4-170x
too long on the bisected edge, and the chord and rate up to 1.9x and 2x too large
near the face. The per-edge device route had the same defect (the two routes are
bit-identical). The DAO example's geometry (6 cm slab, `R` = 8 cm, tips within
2.7 cm of the axis) was clear of it.

The fix brings the device route back to its host oracle without giving up the
branch's purpose, which is to avoid the float32 cancellation of the twin's circle test
at a genuine tangent:

- **The tangent ray, always.** Every rounded tip carries its closed-form tangent ray
  `q_t` (defined whether or not the tangent point lies in the slab) and
  `t_off = sign (q0 - q_t)`, both from the host in float64. `t_off` is zero when `q0`
  is the tangent ray and is a bisected start's lead otherwise (`FanEdgeRecord.q_tangent`,
  from both builders).
- **The branch condition.** The closed form is taken on a ray's distance from the
  tangent ray, `s_t^2 = s^2 + t_off < 2e-3`, with `q_t` in the gap formula. For a
  tangent start this is the old `s^2 < 2e-3` and the old arithmetic, bit for bit.
- **Inside the slab.** Where the bare disc chord lies inside the slab, checked per ray
  from the tip centre's projection `t_c` on the ray, the closed form is unchanged.
- **Cut by a face.** Where a face cuts the chord, it is clipped there in closed form.
  A clipped end does not move with the edge; an open one moves at `cu +- dhalf/dx`.
  Both faces may cut it, and a chord wholly outside the slab gives zero.
- **The twin only away from the tangent ray.** Bisected starts far from it
  (`t_off >= 2e-3`) and every ray beyond the band take the twin.

A first version gated on a host flag ("`q0` is the tangent ray") and sent every
bisected start to the twin. An independent review found the gap in it (2026-10-23):
a tangent point just *outside* a face makes the bisected corner ray almost tangent,
and the twin cancels exactly as at a tangent start. Integrated derivative mass,
device against host: 0.986 (cpu) / 1.031 (cuda) at 1e-4 cm outside, about 22 000 of
40 000 rays dropped on cpu, and a gradient jump as the flag flipped over ~0.08 mm of
leaf travel. Gating on the distance from `q_t` closes it: across a sweep from 1e-3 cm
inside to 1e-1 cm outside a face, and on every fixture edge, the mass ratio is within
2.5e-4 on both devices.

After the fix all 36 resolved edges agree with the host route: max |z| 2.69, on a
straight-jaw edge the fix does not touch (2.69 before too), and mean z^2 1.49. The
edges that were biased, before -> after (16 000 histories per edge, which cannot
resolve the review finding's 0.2-3 % mass effects; the quadrature test below does):

| edge | z before | z after |
|---|---|---|
| bisected, x = 3.3 | +13.97 | +0.95 |
| bisected, x = 3.0 (closed pair) | -7.92 / +8.74 | -0.69 / -1.42 |
| bisected, x = 3.1 / 3.9 | -8.68 / +9.67 | +0.67 / -2.42 |
| bisected, x = 2.7 (closed pair) | -6.24 / +7.45 | +1.09 / +0.62 |
| near-face tangent, x = 2.5 (closed pair) | -7.38 / +3.00 | -0.62 / -1.03 |

The former xfail now passes, on cpu and cuda. The per-ray tests run on cpu and cuda
against the float64 host chord and rate in the band `s^2` in [1e-4, 2e-3), each ray
classified as the kernel classifies it:

- **Closed-form rays** (whole or clipped): within the repo's float32 chord tolerance of
  2e-3. Measured up to ~1e-3 in rate across the reviewer's geometries (4.9e-4 on the
  near-face fixture edge).
- **Twin rays:** within a bound derived from the twin's arithmetic. Its ray-circle
  discriminant `D = 4 h^2` carries a rounding error of `k eps b^2` (`b ~ 2 t_c`), so
  the rate carries `k eps t_c^2 / (2 h^2)`. A first-order worst-case count of the
  roundings in `b^2 - 4ac` gives `k ~ 6`; the test uses 8. Measured at most 2.7; the
  pre-fix error is at least 840x the bound.

The same model predicts up to 1.9e-2 for the twin on the near-face tangent. That is
the cancellation the closed form avoids.

A deterministic quadrature test integrates `mu exp(-mu l) |dl/dx|` over the proposal
range, kernel against float64 host on the same nodes. It runs on every smooth fixture
edge and the face sweep, on cpu and cuda, and accepts a ratio within 1e-3 of 1:

| gate | worst mass ratio | verdict |
|---|---|---|
| fixed | within 2.5e-4 of 1 | passes |
| tangent-flag gate | 0.9964 (fixture), 0.986-1.031 (sweep) | fails |
| original `s^2`-only gate | up to 1.34 | fails |

Every snapshot stayed bit-identical, so no edge where the closed form held moved.
That covers the 256-array snapshot (proposal tables and contractions, cpu and cuda)
and the DAO example's own geometry (tungsten, 400 edges, proposal tables and
contractions, both sampling modes, cpu and cuda), against both the pre-fix code and
the tangent-flag gate.

The same review found a cache bug, fixed with a test. The layout memo of
`SegmentedEdgeSource` is keyed on fan, template, selection and segment count, but it
also stored the cross-section source. A second segmented fan sharing those but with
other cross sections would have uploaded the first one's mu rows. The cross sections
now come from each source's own segments.

**The reference check and its power.** The reference engine was run against the
in-kernel route in the DAO regime: two segments of a focused jaw over a 6 cm two-pair
MLC, 12 edges, KERMA, independent sampling, 8 batches. The reference ran 1 000
histories per edge (it costs ~1.2 ms per history on this source) and Warp 16 000.
Each compared value is an edge's whole contraction, hundreds of histories' deposits
per batch, so the batched chi-squared sits at its null here rather than below it as
on sparse voxels: over 10 seed pairs, 0 rejections at alpha = 0.01, median p 0.64.
In-kernel mutants on the uploaded columns over the same pairs:

| mutant | caught at alpha = 0.01 |
|---|---|
| one edge's sign flipped | 10/10 (chi2 870-2 400 against a null of 16) |
| one edge +10 % | 0/10 |
| one edge +5 % | 0/10 |
| every edge +2 % | 0/10 |

The reference's per-edge sigma (2-16 %) limits this oracle to gross errors: signs,
mapping, a missing factor. Fine-grained equivalence rests on bit-identity with the
per-edge route, whose own statistics are pinned in `test_fan_edge_inkernel_warp.py`.

**Measured.** RTX 4070 laptop; clocks 1980-2535 MHz under load with no power-cap
reason. The CPU was saturated by another agent's jobs and the GPU shared, so absolute
times drift: the tables give interleaved best-of-9 values, with ranges over three
alternations. One DAO gradient step (tungsten MLC, 10 segments x 20 pairs = 400
edges, 2 000 histories per edge, 2 batches, electrons on), the tree before the change
against the tree after it in alternating processes:

| | build the edges | contraction | step |
|---|---|---|---|
| per-edge objects, before | 82-102 ms | 38-41 ms | 126-151 ms |
| `SegmentedEdgeSource` | 0.37-0.44 ms | 22.7-24.2 ms | 23.4-24.6 ms |

On an idle machine before the change the per-edge step was 51 + 12 (upload) + 18 ms.
Build plus upload of the edge set alone:

| edges | host time | proposal kernels (device) |
|---|---|---|
| 400 | 0.2 ms build, 0.1 ms columns, 1.0-1.7 ms upload | 0.7-0.8 ms |
| 15 000 (125 segments x 60 pairs) | 1.0 ms build, 0.9 ms columns, ~4 ms upload | 2.7 ms |

At 15 000 edges the device holds about 63 MB, nearly all of it the per-edge proposal
tables. The upload's remaining host time is Warp object overhead: ~56 slice views and
~72 struct field assignments, 0.55 ms at 400 edges, the price of the `EdgeSet` field
layout. The DAO example (`tip_gradient` now builds a `SegmentedEdgeSource` over a
`with_settings` iterate) measured 0.03 s per gradient against 0.09 s recorded on
2026-10-21.

**Where a 400-edge contraction's time goes** (Warp activity timing, one call, ~24 ms
wall; 17.4 ms of GPU activity):

| activity | GPU time |
|---|---|
| transport kernels (electron 5.3, photon 1.9) | 7.2 ms |
| contraction reduction (`contract_dij_batch`, 2 batches) | 3.5 ms |
| edge generator, 4 launches | 2.4 ms |
| memsets and fills of the dense group map (400 x 46 080 int64 per batch) | 1.8 ms |
| proposal tables (since reduced to 0.7 ms) | 1.6 ms |
| host-device copies | 0.5 ms |

The remaining ~7 ms is host time: 69 kernel launches per call (Warp's argument
packing of the large structs) and the drain's synchronizing readbacks. Only the
proposals and the upload were inside this change. The next levers belong to the
engine:

- the dense per-group quanta map that the contraction route still fills, zeroes and
  reduces (5.3 ms together). Contracting deposits directly would need a fixed-point
  per-column accumulator to stay deterministic;
- the launch count (69 per call).

Recorded as the next engine lever, deferred: with the gradient at ~24 ms a DAO
iteration should come to ~80 ms, under the 0.1 s target.

**Not done: one upload shared by the forward pass and the gradient.** Letting the edge
kernel read the segmented fan's `StackArrays` + `SegmentArrays` would save the
combined stack's share of one packed transfer (tens of microseconds). It would also
need a second chord path in the generator: the per-edge route allows any stack and
frame per segment, which one template cannot express. Sharing the forward's
attenuation table would not be bit-preserving either. `MuArrays` interpolates
`log(rho mu/rho)` with `inv_dlog` taken from `np.log(geomspace)`, while the edge
kernel interpolates `log(mu/rho)` and multiplies by the density after `exp`, so every
edge weight would move at float32 rounding. The forward `run_dij` also re-uploads its
`SegmentedFanUpload` per call, so there is no resident upload to share yet.

**Open.** A leaf pair with no extent in the field is refused, as the per-edge source
refuses it; an arc whose outer pairs leave the field needs a pair selection (not
built). The tables still hold one proposal row per edge, as the generator requires.

**Single-source sampler, 2026-11-03.** The in-kernel generator implemented the proposal
inversion, the ray geometry, the weight and the near-tangent chord itself, next to the
host's `FanEdgeDerivativeSource._rays`: a sampling routine in `backends/`, against
AGENTS.md 3, and the cancellation-sensitive arithmetic in two places (review of PR #13).
It now lives in `geometry/edge_rays.py`, pure scalar functions that the physics loader
compiles as it compiles `geometry/fan.py` and the collimation twins, and that the host
route calls ray by ray: the crossing (`edge_ray_point`, `edge_proposal_point`), its
place in the frame and field (`edge_ray_crossing`, `edge_in_field`), the twin
dispatch (`edge_chord`, `edge_chord_rate`), the weight (`edge_core`, `edge_weight`),
and the proposal's node density, cell mass and defensive mixture. The energy inversion
is `fan.spectrum_energy`, the edge step's pick `fan.select_by_cdf_at` (host and
kernel), the mu lookup the data layer's `lookup_loglinear_2d`. What the kernel alone
takes is there too, each pinned against the host's float64 value in
`tests/unit/test_edge_rays.py`: the near-tangent closed form (`edge_block_terms`,
`near_tangent_terms`; within 2e-10 of the float64 twin, which needs no such branch),
a focused jaw's slant chord and the rest-of-stack transmission by subtraction, the
proposal's sequential normalization (`edge_proposal_tables`; within 1.2e-14 of the
host's pairwise-renormalized table) and the frame rotation. `backends/warp/aperture.py`
keeps the uploads, the launches, the RNG keying, the loop over a segment's stack devices
and the queue writes. Two operations stay target-specific on purpose: the host divides
the ray by its norm and the kernel multiplies by the reciprocal, because the twin's
float32 circle test amplifies that ulp near a tangent (a dividing kernel moved its
proposal tables by up to 5e-4 and the fixture's contractions by up to 8e-4 relative);
and each route normalizes its own proposal, as before.

Measured before and after on seeded outputs: on the host and reference route every one
of 1 871 arrays (per-edge batches and emits, proposal tables, `FanEdgeColumns` of both
builders, edge-step picks, reference contractions and an edge-step Dij) is
`np.array_equal`. On Warp cpu one operation order changed, the defensive share now
`d (w / s_max)` as on the host: proposal cells and cdf entries moved by one float32
ulp (at most 1.5e-7 relative), 13 of 9 600 arc rays by an ulp in direction and one in
weight, every contraction value, sigma and Dij entry stayed bit-identical, and only
the arc's energy books moved (5e-9 relative). With the old order restored all 105 Warp
arrays were bit-identical, so the move itself changes nothing. CUDA was not
re-measured.

## DAO gradient consistency, 2026-10-22

`tests/dij/test_dao_gradient_consistency.py`, `tests/integration/test_signed_weights.py`,
`examples/aperture_gradient_consistency.py`.
The question: the fan DAO computes its forward dose through `SegmentedFanSource`
(`run_dij`, each primary weighted in-kernel by its segment's stack transmission) and its
leaf gradient through `EdgeGradientBeamletSource` of `FanEdgeDerivativeSource` edges
(in-kernel rays, `run_beamlet_contraction` with the adjoint `a = dL/dD`). The two share
no code for the transmission derivative. Is the second the derivative of the first, at
the demo's settings?

**Answer, as first measured: on the positive side of every pair, yes; on the negative
side, no — by a factor of 0.17 to 0.31, and the cause was transport, not the estimator.
After the transport fix of 2026-10-23 (below), yes on both sides.** Every weight of a
`neg`-side edge is negative (a closing edge lowers the dose), and both engines lose the
continuous-loss deposits of negative-weight electrons: the deposit guard tests the
*weighted* amount, `if amount <= 0.0: return` (`deposit_or_escape` in
`transport/electron.py`, `_deposit_or_escape` in `backends/warp/kernels.py`), and the
bremsstrahlung guard `photon_w > 0.0` drops their photons too. A 2 MeV beam of weight -0.5
in water deposits 0.22 times what its +0.5 twin deposits on the reference engine, Warp cpu
and Warp cuda alike; KERMA mode is exact (`tests/integration/test_signed_weights.py`, both
pinned; the electron case was a strict xfail until the fix). Every earlier transport-level check of an edge
estimator used `+` edges, or KERMA mode (the in-kernel route's tests), and so could not see
it. Fixed on 2026-10-23 with the maintainer's sign-off, reference engine included
(AGENTS.md 2.2; see "The fix" below): the guard decides on the unweighted energy, the
photon guard on `photon_w != 0`, and the roulette cap `w < PHOTON_ROULETTE_WEIGHT_CAP`,
which never stopped a negative weight (unbiased, a variance matter), compares `abs(w)`. A
fourth asymmetry, `_deposit` rounding with `int64(x + 0.5)` (a negative deposit truncated
toward zero, about one 1e-9 MeV quantum on average), was considered and rejected (below). The 400-edge
DAO runs recorded above (loss 1.65 to 0.26) ran with half their gradient components
under-estimated: signs right, magnitudes and therefore the gradient's direction wrong. The
DijAssembler's `row_dose > 0.0` keep rule already drops negative Dij entries (documented:
prefer the contraction).

**Method.** The oracle is the common-random-number central difference of the forward model
in the contracted quantity, `g_FD = a . (D(x + h) - D(x - h)) / 2h`, linear in dose, so
noise-free in `a`. The displaced tips are columns of one `SegmentedFanSource` run with
`run_dij(correlated=True, truncation=0, n_batches=1)`: the Warp segmented generator keys
the stream on the within-column history index only (`key = r`), so every column replays the
same ray and the same transport draws and differs only in its weight. The one
weight-dependent decision is the roulette cap: after `k` soft-photon survivals a weight
`T` has become `2^k T`, and the game is played only while that is below 4, so the two
columns of a ray diverge whenever `T(x - h)` and `T(x + h)` straddle a threshold
`4 * 2^-k` (for `k = 2`, `T = 1` against `T < 1`; for larger `k` any pair of
transmissions across `1/2`, `1/4`, ...). Each column's game is fair, so this costs
variance, not bias. Sigma from 40 independent replicate seeds (a column's batch sigma cannot see the
covariance of the two columns). CRN pays: with `correlated=False` the per-history sigma of
the difference is 10-13x larger at `h = 0.005` cm (variance x100-170). A closed pair, whose
tips may not cross, takes the second-order one-sided stencil `(-3 f0 + 4 f1 - f2) / 2h` in
the opening direction. Each edge's difference runs on the fan **narrowed** to its leaf strip
(+0.5 mm) and blocked side and is scaled by the area ratio: under CRN every other ray gives
bit-identical columns, so this is exact in expectation (the 0.3 cm margin against the
tip's ~0.01 cm reach past the apex, focused sides, uniform area sampling of the fan);
checked against the full fan on two edges (0.5,
1.0, 0.8 and 2.0 sigma apart for the two edges and adjoints, per-history sigma equal within
the noise). The gradient is the shipped in-kernel contraction, independent columns
(`correlated=False`), 40 batches.

Settings: the demo geometry (`examples/aperture_gradient_fan_dao.py`: water 12 x 10 x 12
cm on 2.5 x 2.5 x 5 mm, Varian 6 MV Ali-Rogers fan from 100 cm, tungsten MLC 50-56 cm with
focused sides and 8 cm tips, 20 pairs, EPICS 2023 tabulated data, electrons on, GS MSC,
shipped cutoffs). Plan: the demo's initial plan (`initial_tips`, `default_rng(7)`). Adjoints:
`real`, the demo objective's `dL/dD` at that plan (forward `run_dij` 10 x 2e6 histories,
seed 11, Rx = 1.1 x mean PTV dose, L = 1.589), and `a = 1` (integral dose: opening raises it,
so `+` edges are positive and `-` edges negative). Edges: 4e6 histories each, seed 424242.
Finite differences: 40 replicates x 4e6 histories per column, seeds `100000 (e + 1) + r`,
`h` = 0.002, 0.005, 0.02 cm at the MLC mid-plane, the table at 0.005. RTX 4070 laptop at
2535 MHz under load (throttle 0x1), GPU shared with another agent: about 5 minutes of
transport for the finite differences, under a minute for every edge run. Values are
`a . dD/dx` with `D` in MeV/g per fan history and `x` in cm at the mid-plane.

Before the fix (the shipped estimator on the shipped transport):

| edge | g_FD (real) | g_edge (real) | z | ratio | z, a = 1 | ratio, a = 1 |
|---|---|---|---|---|---|---|
| open-neg (seg 0, pair 9) | -1.3257 ± 0.0028 e-7 | -3.6927 ± 0.0042 e-8 | +338 | 0.279 | +435 | 0.310 |
| open-pos | +9.4135 ± 0.0921 e-10 | +9.4147 ± 0.0946 e-10 | +0.0 | 1.000 | -0.2 | 1.000 |
| near-closed-neg (0.16 cm gap) | -1.3712 ± 0.0039 e-8 | -4.1253 ± 0.0190 e-9 | +223 | 0.301 | +569 | 0.303 |
| near-closed-pos | +1.2662 ± 0.0027 e-8 | +1.2654 ± 0.0028 e-8 | -0.2 | 0.999 | +0.5 | 1.001 |
| closed-pos (seg 0, pair 17) | +2.2193 ± 0.0345 e-9 | +2.1987 ± 0.0113 e-9 | -0.6 | 0.991 | -3.1 | 0.993 |
| closed-outer-neg (seg 1, pair 0) | -2.9603 ± 0.1398 e-10 | -2.1854 ± 0.0510 e-10 | +5.2 | 0.738 | +222 | 0.314 |
| closed-ptv-row-pos (seg 3, pair 6) | +1.2788 ± 0.0098 e-8 | +1.3009 ± 0.0050 e-8 | +2.0 | 1.017 | +0.2 | 1.001 |
| limit-pos (tip at 2.65 cm) | +2.4255 ± 0.0266 e-10 | +2.3860 ± 0.0644 e-10 | -0.6 | 0.984 | +9.2 | 1.013 |
| near-limit-neg (tip at -2.55 cm) | -2.2815 ± 0.0334 e-10 | -2.0876 ± 0.0675 e-10 | +2.6 | 0.915 | +1260 | 0.308 |
| seg5-pos (pair 6) | +1.6419 ± 0.0161 e-9 | +1.6381 ± 0.0131 e-9 | -0.2 | 0.998 | -0.8 | 0.999 |
| seg7-neg (pair 13) | +6.0840 ± 0.0226 e-9 | +1.0729 ± 0.0096 e-9 | -204 | 0.176 | +567 | 0.306 |
| seg9-pos (pair 12) | +9.5822 ± 0.0941 e-10 | +9.4323 ± 0.1205 e-10 | -1.0 | 0.984 | +0.4 | 1.000 |
| seg5-near-closed-pos (pair 3) | +7.7515 ± 0.2093 e-10 | +7.3682 ± 0.1572 e-10 | -1.5 | 0.951 | +0.9 | 1.002 |

After the fix (2026-10-23, `examples/aperture_gradient_consistency.py --study`,
the same seeds and settings; all 13 edges are one contraction there, so the `+` rows are
a fresh, independent sample of the same estimator; the finite differences are the
forward model's and did not move):

| edge | g_FD (real) | g_edge (real) | z | ratio | z, a = 1 | ratio, a = 1 |
|---|---|---|---|---|---|---|
| open-neg | -1.3257 ± 0.0028 e-7 | -1.3241 ± 0.0015 e-7 | +0.5 | 0.999 | +0.2 | 1.000 |
| open-pos | +9.4135 ± 0.0921 e-10 | +9.1981 ± 0.1300 e-10 | -1.4 | 0.977 | -0.7 | 0.999 |
| near-closed-neg | -1.3712 ± 0.0039 e-8 | -1.3692 ± 0.0024 e-8 | +0.4 | 0.999 | +1.5 | 0.998 |
| near-closed-pos | +1.2662 ± 0.0027 e-8 | +1.2737 ± 0.0026 e-8 | +2.0 | 1.006 | +1.2 | 1.002 |
| closed-pos | +2.2193 ± 0.0345 e-9 | +2.2131 ± 0.0110 e-9 | -0.2 | 0.997 | -3.0 | 0.993 |
| closed-outer-neg | -2.9603 ± 0.1398 e-10 | -2.8932 ± 0.0560 e-10 | +0.5 | 0.977 | +0.7 | 0.998 |
| closed-ptv-row-pos | +1.2788 ± 0.0098 e-8 | +1.2919 ± 0.0053 e-8 | +1.2 | 1.010 | -0.1 | 1.000 |
| limit-pos | +2.4255 ± 0.0266 e-10 | +2.3980 ± 0.0620 e-10 | -0.4 | 0.989 | +7.9 * | 1.012 * |
| near-limit-neg | -2.2815 ± 0.0334 e-10 | -2.2475 ± 0.0770 e-10 | +0.4 | 0.985 | -1.2 | 1.001 |
| seg5-pos | +1.6419 ± 0.0161 e-9 | +1.6442 ± 0.0130 e-9 | +0.1 | 1.001 | -0.8 | 0.999 |
| seg7-neg | +6.0840 ± 0.0226 e-9 | +6.0696 ± 0.0190 e-9 | -0.5 | 0.998 | +1.5 | 0.998 |
| seg9-pos | +9.5822 ± 0.0941 e-10 | +9.6364 ± 0.0970 e-10 | +0.4 | 1.006 | -0.5 | 0.999 |
| seg5-near-closed-pos | +7.7515 ± 0.2093 e-10 | +7.3978 ± 0.1800 e-10 | -1.3 | 0.954 | +1.2 | 1.002 |

\* The finite difference's truncation at the field limit (below); a heuristic Richardson
extrapolation from (0.005, 0.02) gives 0.065554 against the edge's 0.065479 ± 0.000095,
z = -0.7. Over the
13 edges chi2 = 10.4/13 (p = 0.66, real; the five `-` edges alone 1.0/5) and, with the
field-limit edge extrapolated, 20.2/13 (p = 0.09, a = 1; `-` alone 6.3/5, p = 0.28). The
`closed-pos` row at a = 1 (-3.0) is the closure property below: the edge returns the
exact derivative at closure, the difference quotient the slope beyond the 0.5-micron
overlap. These match the sign-fold diagnosis below to within the noise, as they must:
the fold was the fix's effect done by hand.

**The fix, 2026-10-23** (maintainer sign-off, conditional on every positive-weight
result staying bit-identical; reference engine and Warp kernels in one commit, AGENTS.md
2.2). Three changes, each in both engines where both had it:

1. The electron deposit guard (`deposit_or_escape` in `transport/electron.py`,
   `_deposit_or_escape` in the Warp kernels, which now takes the particle's weight)
   skips unless the *unweighted* energy is positive, read from the signs of the
   weighted amount and the weight: `if w > 0: skip if amount <= 0; else: skip if
   amount >= 0`. For `w > 0` that is the old test, operation for operation; a
   zero-weight particle (`amount == 0`) is skipped as before.
2. The bremsstrahlung photon is spawned for any nonzero weight (`photon_w != 0`).
3. The photon roulette cap compares `abs(w)` (Compton in both photon loops, the soft
   bremsstrahlung photon in both electron loops): a negative weight used to stay in the
   game for ever; unbiased either way, a variance matter.

**Considered and rejected: symmetric deposit rounding.** The Warp fixed-point deposit
quantizes with `int64(x + 0.5)`, which truncates a negative amount toward zero, so a
negative-weight deposit keeps a bias of about +1 quantum (1e-9 MeV) on average, between
0.5 and 1.5 quanta per deposit (review measurement: mean 1.0005; `_escape` already rounds
with `floor`; the reference engine scores in float64). Correction: the revert's commit
message said "below one quantum"; the mean is one. `floor(x + 0.5)`
removes it and agrees with the cast for every x above -0.5 quanta, but it is not
bit-identical for positive weights: positive-weight electron transport files a few
negative float32 residues of its energy bookkeeping (tens of quanta; the reference
engine's float64 loop files them too, at about 1e-16 MeV), which then round differently.
On the golden arrays below: KERMA routes and the reference engine unchanged; with
electrons, 1 to 85 of 2304 voxels per dose map moved, by at most 4e-9 relative, the
energy books by at most 2e-7 MeV over 2e5 histories. Committed and reverted on the
research branch (neither commit is in this history): the sign-off's bit-identity condition outranks a one-quantum bias (about
5e-8 of the dose here: the Warp mirror residual). Also considered and **not** taken (review): rounding
conditioned on the weight's sign, `-int64(-x + 0.5)` for a negative weight, would keep
positive-weight bit-identity and make Warp's mirror exact, at the cost of threading the
weight into `_deposit` at every call site; the effect it removes is ~5e-8 relative.

Other weight-sign tests found and left alone, because they are not this defect: the
roulette game's `new_w == 0.0` kill tests (sign-symmetric); the head pre-solve's
`weight > 0` / `weight <= 0` tests (`geometry/head.py`, `backends/warp/presolve.py`),
which act on a physical beam's phase space, never on a signed estimator's history (none
is ever pre-solved), and which the record above documents as dropping zero-weight
primaries; source and spectrum validators refusing negative weights by contract; and the
DijAssembler's `row_dose > 0` keep rule (negative Dij entries; documented, use the
contraction).

**Bit-identity.** Seeded outputs of the unchanged code were saved first (31 arrays on the
reference engine, 54 on Warp cpu, 62 on Warp cuda; 227,883 values: dose, sigma and the
four energy books of open-field runs, Dij index/dose/sigma arrays and contractions)
across a 6 MeV pencil with lung- and bone-density slabs (electrons on and KERMA), a 15
MeV pencil (pair production), electron primaries, a uniform 1.5 T field, a host-route
custom source at weight 0.7, the spectral fan (dose to medium and to water), the
lattice Dij, a segmented fan's Dij (correlated and independent), its contraction and
plan view, a `+`-edge gradient contraction, a tabulated water/lung/bone/tungsten 6 MV run
(both scoring modes) and, on cuda, two batch lanes. With the three changes every array
compares exactly equal on all three targets (re-checked after the rounding revert:
0 of 147 arrays differ).

**Tests after the fix.** The strict xfails are gone. `test_signed_weights` pins:

- the in-engine mirror (`-D(-w)` against `D(w)`, two seeds) on all three targets, with
  electrons on and in KERMA mode;
- the mirror on one stream at `|w|` = 0.5 and at `|w|` = 4 = `PHOTON_ROULETTE_WEIGHT_CAP`
  (where every roulette site meets the cap; at 0.5 almost no lineage reaches it): exact
  on the reference engine (2000 histories, so the bremsstrahlung roulette fires), and
  on Warp cpu and cuda up to the rounding, `int64(x + 0.5) + int64(-x + 0.5)` being 0 or
  1 quantum per deposit pair, the summed absolute residual bounded by 1000 deposits per
  history (measured 8.2);
- closed energy books for signed runs (emitted = deposited + escaped + unscored at the
  project's 1e-4 balance tolerance; measured 1e-8) on all three targets;
- a negative-weight broad beam on Warp cpu against the reference engine, scored as a
  depth-dose curve (16 x 16 cm by 5 mm slabs, 16 batches) at **equal history counts**
  (3200 each; see the oracle note below). Calibrated over 30 seed pairs (2 p below 0.05,
  none below 0.01, KS p = 0.19); the old guard in Warp alone gives chi2 894 against a
  null of 23, in the reference engine alone 995 against 23. The first version compared
  3200 reference against 32,000 Warp histories; it was calibrated at its bin occupancy
  (20 seed pairs: 1/20 below 0.05, KS p = 0.12), but equal counts remove the question.
  An earlier version on 2 x 2 cm x 2 mm voxels had no power (the Warp mutant passed with
  mean z^2 1.09: a few deposits per voxel per batch, the trap recorded under "Segmented
  fans").

Mutants (each alone, all other fixes kept): the deposit guard in Warp fails the Warp
mirror tests and all four `-`-side DAO tests, in the reference engine both reference
mirror tests and the ref-vs-Warp check; the Warp bremsstrahlung guard (`photon_w > 0`,
which an independent review found passing every earlier test) fails the Warp one-stream
mirror (4 cases) and the Warp book closure (4 cases); the roulette cap reverted to `w <
CAP` fails, at `|w|` = 4, the reference mirror (Compton site and bremsstrahlung site) and
the Warp mirror (scattered-photon site at both weights, bremsstrahlung site at 4). The
Warp split-path cap site is compile-time dead code while `PHOTON_SPLIT_N = 1`. The
`-`-side DAO gradient tests pass on cpu and cuda.

**An oracle artifact, not an engine difference.** A positive-weight comparison seen on
the way first looked like a Warp/reference disagreement: water `VoxelGrid.uniform_water(
shape=(8, 8, 16), spacing=(0.5, 0.5, 0.5))`, analytic cross sections, a 2 MeV parallel
beam over x, y in [1, 3] cm starting at `z = 0` (the `_SignedBeam` of
`tests/integration/test_signed_weights.py`), electrons on, 8 batches, reference 1600
histories against Warp cpu 16,000: chi2 773 against a null mean of 369 (seed 20260711)
and 487 against 354 (seed 20260722). The review traced it to the oracle: the beam
entering from vacuum at `z0 = -1` fails the same way (770.8 against 368.6); the reference
engine at 1600 against itself at 16,000 fails on 3 of 3 seeds (737, 526, 680 against
~360; reproduced here: 692 against 358); Warp cpu 1600 against 16,000 fails on 6 of 7;
and the reference engine against Warp at **equal** counts (1600 / 1600 and 16,000 /
16,000) passes on both seeds (reproduced). `assert_chi2_consistent_batched` is
miscalibrated with ~200 histories per batch on sparse voxels set against ten times as
many on the other side: the sparse side's batch sigma misrepresents its own voxel
distribution. **Any test comparing unequal history counts on sparse voxels is suspect**;
equalize the counts, or calibrate over seed pairs at the test's own bin occupancy.

The negative-side ratio is not one factor: 0.31 for the integral dose, 0.17 to 0.92 for the
demo adjoint, whose mixed signs weight the lost electron dose differently per edge, so the
defect bends the gradient vector, not just its length.

**The cause, isolated.** A probe-only copy of the edge generator that writes `-w` (every
weight of a `-` edge is negative, so the run is all-positive) and negates the contraction
afterwards — a sign fold, linear in exact arithmetic, never committed — brings every `-`
edge into agreement: z = +0.5, +1.8, +0.1, +1.9, +0.0 (real) and +0.2, +1.9, +0.6, -0.8,
+1.8 (a = 1) for open, near-closed, closed-outer, near-limit and seg7. The copy without the
fold is bit-identical to the shipped kernel on the same seed (both edge sets, both adjoints).
The generator itself is sign-symmetric: mirroring a segment in u maps a `-` edge onto a
`+` edge, and the device mean weights of the pairs agree to 0.02-0.04 % (within 1.3 sigma,
2e7 rays each; the host route mirrors exactly). Over all 13 edges, `-` folded:
chi2 = 15.2/13 (p = 0.30, real) and, with the field-limit edge Richardson-corrected
(below), 19.6/13 (p = 0.10, a = 1).

**Transport-free, every edge** (mean edge weight from the in-kernel generator, 2e7 rays,
against the difference quotient of the mean forward transmission from the forward
kernel's own `segment_transmission`, 4e7 rays, h = 0.005 / 0.01 / 0.02): the open, nearly
closed and other-segment edges agree to 0.0-0.2 % (|z| <= 1.8), `open-neg` and `seg7-neg`
at 0.3-0.4 % (z 2-3, falling with h for seg7); `limit-pos` shows the truncation discussed
below (1.1 / 7 / 30 % at the three steps). **Closed pairs differ by 0.8-1.9 %** (z 3-8):
the edge gives less. Not a defect, the forward model's micron structure: the tangent rays
of two touching rounded tips cross the mid-plane short of the apex by `R alpha^2 / 2`
(2.6e-5 cm near the axis), so the two leaves' penumbrae overlap in a 5e-5 cm band only
while the pair is closed. 13 % of a tip's derivative mass lies within 1e-4 cm of its
tangent (the `1 / sqrt(q - q0)` density), the opposing leaf transmits 0.954 of it there,
and the exact derivative at closure is 1.7 % below the slope seen once the tip has moved
more than about half a micron (`closed-pos`: edge 9.258e-3; the same weights without
`T_rest` 9.432e-3; forward difference quotients 9.40-9.44e-3 on the device, 9.43e-3
± 0.09 on the host in float64). The edge estimator returns the derivative, which is
correct; any finite difference coarser than the overlap returns the secant. The
transport-level closed rows (ratios 0.991-1.017, |z| <= 3.1) are consistent with this
within their resolution. An optimizer stepping by tens of microns sees the secant: at a
closed pair the exact gradient understates the first step by ~1-2 %, a property of the
leaf model, not of the estimator.

**The finite-difference step.** Paired over the replicates, `g_FD(0.02) / g_FD(0.005) - 1`
is within 2 sigma of zero for every edge but one, at a = 1 to 0.1-0.4 % — except the tip at
the field limit, -20.4 ± 0.04 %. There the tangent ray sits `R alpha^2 / 2` = 0.1 mm inside
the field edge, `D(x)` has a nearby `(q_field - q0)^{3/2}` point, and the O(h^2) constant
is ~460 /cm^2: -1.1 % at 0.005, which is the z = +9.2 above. Richardson from (0.005, 0.02),
`(16 g(0.005) - g(0.02)) / 15`, gives 0.065553 ± 0.000041 against the edge's
0.065534 ± 0.000084 (z = -0.2) at a = 1 and z = -1.1 for the real adjoint. The
extrapolation is heuristic: it assumes an `h^2` law fitted from the same two steps, near
a `(q_field - q0)^{3/2}` point that the h = 0.02 stencil straddles. An independent
three-step check (review, 2026-10-23) predicts `g(0.002) / g(0.005) - 1` = +1.15 % from
that law and measures +0.99 ± 0.09 % (1.8 sigma), with the h = 0.002 point itself
contaminated by the float32 jitter below. At h = 0.002 the
difference quotient moves by up to 1.1 % at a = 1 with 3-6 sigma significance on some edges
(closed-pos -1.09 ± 0.19 %, closed-ptv-row-pos -0.73 ± 0.17 %, open-neg +0.25 ± 0.07 %),
with no consistent sign and nothing at 0.02 — not truncation, but float32. The forward
kernel's chord twin (`mlc_path_length`, float32, fast_math) keeps the near-tangent
cancellation that the edge generator's closed form removes (`aperture._NEAR_TANGENT_S2`,
below q - q0 = 2e-3 cm), so `D(x)` jitters on micron scales and a difference quotient
divides that by 2h. Transport-free, on the same rays, the device's difference quotient of
the mean transmission against the host's float64 one: `closed-pos` -1.0 % at h = 0.001 and
0.002 (24 sigma), -0.06 % at 0.005, -0.07 % at 0.02; `open-pos` -0.08, -0.07, +0.05,
+0.02 %. It matters to the oracle, not to the gradient: h = 0.005 is the compromise
(float32 below 0.1 %, truncation negligible), and the field-limit edge needs the
extrapolation. Whether the optimizer's loss should see a forward model with that closed
form too is open.

**Power** (the comparison must fail when it should). Study scale, chi2 over the 8 `+` edges
(and over all 13 with `-` folded), the real adjoint:

| mutant | `+` edges | all, `-` folded |
|---|---|---|
| none (control) | 7.9/8, p = 0.45 | 15.2/13, p = 0.30 |
| sign flipped | p = 0, max abs z 649 | p = 0 |
| wrong segment (same pair, next segment's tips) | p = 0, max abs z 458 | p = 0 |
| wrong pair (neighbouring pair) | p = 0, max abs z 594 | p = 0 |
| support at the apex (the 2026-10-21 sliver bug) | p = 0, max abs z 84 | p = 0 |
| mean energy in every mu | 76/8, p = 3e-13 | 90/13, p = 2e-13 |
| float32 near-tangent chord restored | 27/8, p = 8e-4 | 183/13, p = 3e-32 |
| T_rest dropped | 9.3/8, p = 0.32 (missed) | 16.8/13, p = 0.21 (missed) |
| shipped `-` edges (the transport defect) | — | 2.1e5/13, p = 0 |

Kernel mutants are probe-only copies of `generate_fan_edges` monkeypatched into the engine.
With a = 1 the same mutants are caught by larger margins. The one miss is physics, not
power: in an MLC-only stack the rest of the stack along a tip edge's rays is the opposing
leaf, which those rays miss unless the pair is closed, and there only in the apex sliver —
dropping `T_rest` moves `closed-pos` by 0.2 % and nothing else measurably. With a jaw in the
stack it matters, and the fast test has one (below).

**Variance and cost.** Per transported history, on the full fan at h = 0.005, the finite
difference's variance (two columns per estimate) is 2.5e3 to 3.3e4 times the edge
estimator's (median ~6e3, both adjoints); the edge estimator spends every history on the
derivative, the difference on the 1/20 of the fan in one leaf strip and the few millimetres
of it in the tip's penumbra, and its tangent-ray rays carry weights growing like h^{-1/2}.
GPU cost per history is similar (edge runs ~1.2-2.2e-8 s, difference columns ~2e-8 s with
read-back, shared GPU), so the efficiency ratio is of the same order. That is 30-300x more
than the parallel-beam figure above (76-130x, where the oracle was already restricted to a
slice).

**Fast tier** (`tests/dij/test_dao_gradient_consistency.py`, 8 s on Warp cpu, 2 s on cuda):
a 2 MeV +- 10 % fan, a focused dense-water jaw over a 2-pair dense-water MLC (the jaw's `+`
edge cuts every `+` tip's penumbra, so `T_rest` is far from 1), two segments; edges: an open
pair, a nearly closed pair (0.8 mm), a closed pair (one-sided), the jaw edge; electrons on;
adjoints `a = 1` and a mixed-sign one. Per edge Welch's t with its Welch-Satterthwaite dof,
mapped to a normal score, chi2 over the edges (calibrated at 8-16 replicates/batches, where
the batched helper's normal approximation over 4-5 terms is not). Both sides must pass
(the `-` side was a strict xfail until the fix); the oracle must reject a sign flip, the
wrong pair and the wrong segment (p < 1e-6). Calibration over 20 seed sets x 2 adjoints on
cuda: 3/40 p-values below 0.05 and 1/40 below 0.01, KS p = 0.003 (a bulk skew; the folded
`-` side, KS 0.28); 10 sets on cpu: 2/20 below 0.05, KS 0.19. An independent 12-seed cuda
calibration after the fix (review) finds no edge biased (per-edge mean z within ±0.42;
all z against N(0, 1): KS p = 0.63 and 0.85 for the two adjoints) but per-edge z
variances of 0.26 to 1.7: the bulk skew comes from per-edge sigmas that are
conservative for some edges, not from a bias. Test-scale power (cuda / cpu):
`T_rest` dropped p = 1e-58 / 7e-13; the transport defect p ~ 1e-110 / 1e-25; mean energy,
near-tangent chord and apex support are not caught at this size (a 0.4 MeV wide spectrum,
dense water instead of tungsten; apex p = 4e-3 on cuda only) — the example reproduces the
study for those.

Resolved and open, as of 2026-10-23: (1) the transport sign fix: done (above). (2) The
float32 forward chord at small h: not now — the edge kernel's own closed-form near-tangent
branch is being corrected first for bisection-fallback edges, separately; the forward
kernel keeps the twin. (3) At touching leaves the estimator keeps the exact derivative;
the 1.7 % gap to the secant a finite step sees is a property of the rounded-tip leaf
model, recorded above, not a defect. (4) The fast-tier oracle's mild bulk skew on cuda
(KS p = 0.003): diagnosed as conservative per-edge sigmas, not bias (above); seeds are
deliberately not tuned for it. (5) Open: leaf-scatter (first-Compton) collimation is not
covered by either path, as stated above. (6) Resolved: the apparent ref/Warp
disagreement for a beam starting on the phantom surface is the batched oracle at
unequal history counts (above). (7) Rejected: symmetric deposit rounding, and its
weight-conditioned variant (above). (8) Open: `run_dij` and `DijAssembler` drop
negative-weight Dij entries silently (the `row_dose > 0` keep rule); a warning when a
beamlet column holds negative dose would make that visible. Not now.

## DAO iteration at 0.1 s, 2026-10-23

**One Monte Carlo DAO iteration of the 6 MV fan example (10 segments x 20 leaf pairs, 400
edges, tungsten MLC, electrons on) now takes 68 ms on a laptop RTX 4070**, against 0.6 s on
2026-10-21 and 178 ms after the base engine items merged. Measured on the idle GPU at 2.5
GHz, best of 9 (median 69 ms), 400k histories per segment forward and 2000 per edge:

| part | ms |
|---|---|
| forward: one segmented `run_dij` (correlated columns) | 43 |
| edge contraction over a `SegmentedEdgeSource` | 20 |
| dense columns, plan dose, objective, weight gradient | 2 |
| `with_settings` + edge-source build | 0.4 |

The weight gradient needs no engine call: it is the adjoint's dot product with the forward
pass's Dij columns. The example now runs this route (`examples/aperture_gradient_fan_dao.py`,
100 iterations by default). It is also the first optimization on corrected gradients: before
the negative-weight transport fix (see "DAO gradient consistency"), every neg-side edge
gradient was 3-6x too small. On the corrected gradients the loss falls from 2.15 to 0.24 in
100 iterations (seed 7), with the OAR's dose clearly reduced against the PTV's. The earlier
2026-10-21 run (1.65 -> 0.26 in 40 iterations) used the defective gradients and is
superseded.

Next engine levers, deferred (not needed for the target): the dense per-group map in the
contraction route (5.3 ms) and the launch count per call (69); the forward pass is now the
larger share.

**History budget (measured 2026-10-23).** 100 iterations from the same initial plan, 4
forward x 4 per-edge history levels x 3 MC seeds; each final plan re-scored with 4e6
histories per segment, because the in-loop loss carries the forward noise (its quadratic
terms add the voxel variance, so the demo's printed 0.24 is a true 0.13). Initial true
loss 1.528.

| forward / segment | per edge 500 | 1000 | 2000 | 4000 | ms per iteration |
|---|---|---|---|---|---|
| 50k | 0.1886 | 0.1870 | 0.1851 | 0.1860 | 35-51 |
| 100k | 0.1651 | 0.1652 | 0.1637 | 0.1629 | 43-53 |
| 200k | 0.1448 | 0.1452 | 0.1432 | 0.1424 | 56-61 |
| 400k | 0.1309 | 0.1268 | 0.1260 | 0.1276 | 67-77 |

Seed-to-seed sd 0.0004-0.0041. Three readings:

- The edge-gradient histories do not limit the plan: 500 per edge is as good as 4000 at
  every forward level, and the contraction's cost barely depends on them (it is mostly
  fixed per call).
- The forward histories do, and the gain has not saturated at 400k: the true loss keeps
  falling with forward statistics. The likely mechanism (not isolated) is the one-sided
  OAR and normal-tissue terms: max(0, D + noise - limit) is biased upward by noise, so the
  optimizer converges to the optimum of a noise-inflated objective. A schedule that grows
  the forward histories as the optimizer converges, or a forward estimate averaged over
  iterations, are the natural next experiments.
- About 30 ms per iteration is fixed (two launches, drains, dense Dij columns), so cutting
  histories cannot reach far below that; at the quality end, forward cost is the trade.

The demo keeps 400k forward and 2000 per edge.

**The re-scored loss still carries a noise floor.** The loss is quadratic in the dose,
so any finite-statistics estimate of it is inflated by the voxel variance. Re-scoring
the demo's 500-iteration plan at 2e6 and at 1e7 histories per segment gives 0.092 and
0.077 for the final plan (1.588 and 1.475 for the initial one). Losses re-scored at
equal statistics compare fairly across configurations, as in the table above, but in
absolute terms they are upper bounds. An unbiased estimate needs two independent
forward runs multiplied term by term, (D1 - Rx)(D2 - Rx), which is exact for the PTV
term though not for the one-sided terms; not built.

## VMAT arc demonstrator, 2026-10-23

`examples/vmat_arc_dao.py` optimizes a coplanar arc with one aperture per gantry angle
(default 36 angles at 10 degrees, 10 leaf pairs, 720 edges) on a TG-119-like C-shaped
PTV around a cylindrical OAR, with the same projected Adam as the fan example. It uses
only public API: each angle is its own `SegmentedFanSource` (one segment) whose fan and
beam frame are rotated about the gantry axis, so an iteration is one plan `run` and one
edge contraction per angle.

- **Cost:** 72 launches per iteration, 0.29 s on a laptop RTX 4070 (forward 0.16 s,
  gradient 0.13 s), about 4 ms per launch at 100k forward histories per angle and 500
  per edge. Per-launch overhead, not transport, sets it. One launch for all control
  points (a source holding several fans, each with its own frame; the edge kernel
  already takes per-segment frames) is the engine lever that would remove it; not
  built.
- **Initialization decides the result (DAO is non-convex).** The plain conformal
  projection covers the OAR from every angle around a C, and it is a local minimum for
  the tips: closing a leaf towards the OAR first underdoses the PTV. Gradient descent
  from it only scaled every MU down (re-scored loss 0.50 -> 0.16, PTV and OAR on the
  same DVH). Cutting the OAR's projection out of each row and alternating sides between
  neighbouring angles where the OAR splits a row gives 0.037 -> 0.0067 (2e6 histories
  per angle), with the OAR traded up from ~0.1 to 0.2-0.5 Rx (unpenalized below 0.5)
  for PTV homogeneity.
- One full run showed a sudden 4x slowdown of both forward and gradient from iteration
  97 on; two later runs with a GPU clock logger did not reproduce it (steady 2.0-2.2
  GHz, no throttle flag). Treated as an external clock event, not a code effect.
- Not modelled: leaf-speed and MU-rate constraints between control points, couch and
  collimator rotation, more than one aperture per angle.

## Arc edge sets, 2026-10-23

**The edge-gradient source takes the arc too.** After the arc source landed on develop
("Arcs in one launch", below), `SegmentedEdgeSource` lists the edges of a `SegmentedFanSource` whose
segments carry their own fan and frame. The field-dependent columns (edge extent,
mid-plane field, `L_r / A`, central ray) are evaluated once per distinct (fan, frame)
pair and laid out per segment; each segment's origin and rotation come from its own
frame; the layout cache is keyed on every fan and frame. The in-kernel generator was
unchanged: it already read a per-segment origin and rotation, previously filled by
tiling the template frame.

- **Exact against the per-edge route** on an arc with a turned collimator, a
  non-coplanar beam and per-fan off-axis fields: every host column equal in float64,
  every uploaded device array and the contraction (values, sigma, energy books)
  bit-identical on cpu and cuda, correlated and independent. The single-fan path is
  unchanged (its existing pins pass).
- **Statistical oracle: the host sampler, not the reference engine.** Device against
  the reference engine at 800 histories per edge failed an unmutated run on 2 of 3
  seeds while 0.25 and 0.5 degree frame tilts passed: edge-derivative weights are
  heavy-tailed, and 100 histories per batch give skewed batch means. The test instead
  compares the in-kernel rays with a subclass's Warp host route (each edge's
  `FanEdgeDerivativeSource` sampling, which the reference engine also emits; same
  transport), 8000 histories per edge on each side, cpu, about 1 s. Calibration 3/3
  seed pairs pass on cpu and cuda (chi2/k 0.96-1.76); every frame mutant fails:

  | mutant (in-kernel columns only) | chi2/k, cpu 8k | chi2/k, cuda 40k |
  |---|---|---|
  | none (3 seed pairs) | 0.96-1.76, pass | 1.16-1.69, pass |
  | segment 0's frame everywhere (the pre-port behaviour) | 74.8 | 426 |
  | frames of segments 1 and 2 swapped | 113 | 613 |
  | segment 2 tilted 0.5 deg | 10.6 | 51.8 |
  | segment 2 tilted 0.25 deg | 3.59 | 13.6 |
  | segment 1 tilted 0.5 deg | 21.0 | 62.7 |
  | segment 1 focal spot moved 2 mm in y | 6.76 | 12.2 |

- **The VMAT demonstrator now runs one arc source:** forward one `run_dij` (the angles
  as columns), gradient one edge contraction, so two launches per iteration instead of
  72. At the defaults, GPU at 2535 MHz without throttle: 0.10 s per iteration (forward
  0.08 s, gradient 0.02 s) against 0.29 s; re-scored loss 0.0370 -> 0.0066 (2e6
  histories per angle), as with per-angle sources (0.037 -> 0.0067). The forward is
  now correlated across angles (same uniforms through each angle's fan), which is
  unbiased; the evaluation doses are too.

## Stochastic optimization of the arc: history schedules and ipax, 2026-10-24

The VMAT demonstrator (36 angles, one arc source, 0.06 s + 0.38 s per million forward
histories per angle per iteration on the RTX 4070 laptop) optimized at equal optimizer
wall time, evaluations excluded; every plan scored at one common evaluation seed with
2e6 histories per angle (an upper bound with a noise floor, comparable across rows);
three base seeds each. The study scripts and their data were not committed.

**The step decay, not the history count, held Adam back; with a constant step the
history count should grow.** True loss, mean (sd):

| projected Adam | 15 s | 30 s | 60 s |
|---|---|---|---|
| step 1/sqrt(k), 100k histories (the example) | 0.00719 | 0.00672 | 0.00657 (0.00009) |
| step 1/sqrt(k), 1M | 0.00727 | 0.00662 | 0.00590 |
| step 1/sqrt(k), geometric 100k -> 2M (x1.03 per iteration) | 0.00667 | 0.00642 | 0.00604 |
| step 1/sqrt(k), adaptive norm test (Byrd et al. 2012, theta 0.5) | 0.00731 | 0.00703 | 0.00652 |
| constant step, 100k | 0.00616 | 0.00597 | 0.00581 |
| constant step, 1M | 0.00523 | 0.00404 | 0.00370 |
| constant step, N ~ 100k sqrt(k) (Smith et al. 2018) | 0.00414 | 0.00376 | 0.00347 |
| **constant step, geometric 100k -> 2M** | **0.00398** | **0.00364** | **0.00346 (0.00008)** |

- With the decaying step every history schedule plateaus at 0.0058-0.0066: the step
  shrinks before the noise matters. The norm test grows the sample to its 2M cap
  within ~40 iterations (the forward noise is large against the gradient), so it
  spends its time on few, expensive iterations.
- With a constant step, a constant 100k sample stalls in its noise ball (0.0058,
  no better at 60 s than at 30 s); growing the sample shrinks the ball. Geometric
  growth leads at every time; the spread over seeds is small (sd 1e-5 at 30 s).
- Against the example's default this is -47 % true loss at equal time.

**ipax (interior point, L-BFGS, Breedveld line search and mu) on a fixed sample is
second.** 1M histories per angle: 0.00470 (0.00006) in 31 s; run to convergence
(about 62 iterations) 0.00452 (0.00012) in 44 s; 2M: 0.00461 (0.00017) in 67 s. More
histories do not help, because the limit is not the sample. On ipax's own 1M sample,
Adam's 60 s plan scores 0.00443 against ipax's converged 0.00492, and ipax restarted
from Adam's plan lowers the sample loss to 0.00399 while the true loss rises from
0.00336 to 0.00375. ipax converges to the nearest local minimum of a non-convex
problem; Adam's noisy, momentum-carried steps find a better one; and fitting one
sample costs ~0.0004 of true loss.

**Retrospective approximation with ipax (Pasupathy 2010) is negative as built.**
Stages of 15 iterations at 250k, 500k, 1M, 2M, each on a new fixed sample, warm-started
from the previous stage: 0.00817 (0.00078); x-only warm start 0.00830; initial barrier
1e-3 or 1e-5 on restart 0.0085-0.0091 (one seed 0.0061); longer stages 0.00585 at
151 s. Every restart costs the solver its L-BFGS curvature and recentres the barrier:
the first iterates of a stage jump (true loss 0.0084 -> 0.12 at the 2M switch). A
warm-startable quasi-Newton memory, or switching samples inside one solve, would be
needed; not pursued.

**Leaf-speed limits as linear inequalities work in ipax, given a feasible start and a
small initial barrier.** |tip(a+1) - tip(a)| <= delta per pair and side between
neighbouring control points (no wrap), 700 rows besides the 360 non-crossing rows:

| limit per 10 deg, at the isocentre | none | 2.0 cm | 1.0 cm | 0.5 cm |
|---|---|---|---|---|
| true loss, mean (sd) | 0.00504 (0.00025) | 0.00504 (0.00022) | 0.00521 (0.00004) | 0.00581 (0.00020) |

- Feasible to 0 cm in every run, at the same ~30 s.
- The example's OAR-avoiding start alternates the open side between neighbouring
  angles; no leaf-speed limit allows that. Its nearest feasible point (a QP solved by
  ipax in 0.4-0.7 s, no Monte Carlo) straddles the OAR from every angle (true loss
  4.6 at 2 cm, OAR mean 2 Rx), and the optimizer then stays in that minimum (0.12).
  Started infeasibly, the restoration phase ends in the same place (0.13). A start
  that keeps one side for every angle is as good unconstrained (0.0374: the opposed
  beams cover the other side) and nearly feasible (0.0367 projected even at 0.5 cm);
  the rows above start from it.
- With the default initial barrier (0.1, against an objective scaled to 1 at the
  start) the projected start, on many constraint faces, was pushed inward and the
  line search stalled (0.071, 527 forward runs in 27 iterations). mu_init = 1e-3 fixes
  it; so does projecting onto 0.9 delta (strictly interior), at 1.5x the forward runs.
- Realistic limits are looser: 2.5 cm/s leaves at 6 deg/s gantry allow ~4 cm per 10
  degrees. The tight rows stand in for finer control-point spacing.

**Projected Adam takes the same constraints, and beats ipax at every limit.** The
constraints decouple per leaf pair (72 variables: two tip trajectories along the arc),
so the projection after every Adam step is ten small QPs, solved together by a batched
ADMM in numpy (variables scaled by sqrt(D), OSQP-style residual balancing of rho):
15-40 ms in the Euclidean metric (exact to 1e-8 cm against ipax), 30-130 ms in Adam's
metric D = sqrt(v_hat) (within 1e-3 cm of ipax's solution there; that reference is
itself ill-conditioned), always feasible to 1e-7 cm. Run with the best schedule
(constant step, geometric 100k -> 2M) from the same projected one-sided start, the
projection's ~1-2 s per run counted:

| limit per 10 deg | none | 2.0 cm | 1.0 cm | 0.5 cm | 0.5 cm, Euclidean projection |
|---|---|---|---|---|---|
| projected Adam, 30 s | 0.00390 | 0.00392 | 0.00407 | 0.00465 | 0.00477 |
| projected Adam, 60 s | 0.00359 (0.00012) | 0.00353 (0.00010) | 0.00385 (0.00005) | 0.00437 (0.00007) | 0.00445 (0.00014) |
| ipax, fixed 1M sample, ~30 s | 0.00504 | 0.00504 | 0.00521 | 0.00581 | |

At equal time projected Adam is 20-23 % below ipax, and the constraint costs it about as
much in relative terms (+7 % at 1 cm, +22 % at 0.5 cm by 60 s). Projecting in Adam's
metric is slightly better than Euclidean (0.00437 vs 0.00445), within the spread.

**Optimality gap: the DAO plans are at about twice a fluence-map lower bound.** Beamlets
at every angle: each leaf row x 0.5 cm bixels along the leaf travel (6480 at 36 angles),
each a fan clipped to its bixel with the MLC retracted, so the free non-negative fluence
on them contains every one-aperture-per-angle plan up to the bixel discretization (a tip
inside a bixel), the hardened leakage spectrum and the rounded tips. All beamlets are
segments of one arc source with one fan and frame each: one untruncated, independent
`run_dij` of 6480 x 100k histories takes 9 s (121 M non-zeros). Area-weighted, one
angle's bixels reproduce its open field to 0.999 in the high-dose region and 1.000 in
total. The fluence optimum (L-BFGS-B, convex, 2500 iterations, 7 min on the CPU) on the
same objective and prescription:

| | true loss |
|---|---|
| FMO, in-sample on Dij A / on (A+B)/2 (fits the Dij noise: biased low) | 0.00127 / 0.00129 |
| FMO fluence scored on independent Dij B, C, (B+C)/2, extrapolated in 1/N | 0.00142 |
| DAO, projected Adam unconstrained, 60 s (3 seeds) | 0.00260 (sd 0.00020) |
| DAO, projected Adam, 2 cm per 10 deg, 60 s (3 seeds) | 0.00253 (sd 0.00003) |

The DAO values are extrapolated the same way, from fresh seeds at 2M and 8M histories
per angle: (4 L_8M - L_2M) / 3. The losses quoted so far at 2M per angle (0.0035-0.0037)
carry a noise floor of ~0.001, about 30 % of the number: the loss is quadratic in a noisy
dose. The bound has converged with statistics (0.00127 -> 0.00129 at twice the
histories), so the gap of ~0.0012 (DAO ~1.8-2.0x the bound) is real.

**A second aperture per angle closes about a third of it.** K apertures per angle as K
sub-arcs over the same 36 angles (one arc source of 36 K segments; sub-arc k starts
opening side k of the OAR, MU 1/K each; each sub-arc speed-limited and projected on its
own), projected Adam with the growing sample, 120 s, extrapolated true loss:

| | 1 aperture | 2 apertures | 2 apertures, 2 cm per 10 deg |
|---|---|---|---|
| true loss (sd), 3 seeds | 0.00240 (0.00020) | 0.00199 (0.00002) | 0.00192 (0.00003) |

The gap to the bound (0.0013) shrinks from ~0.0011 to ~0.0007; the leaf-speed limit
costs nothing here either. The rest is unattributed: more apertures, or a better
optimum for the same apertures (the starting point, the optimizer), or both; two
apertures ran fewer iterations (~135 against ~195) in the same time.

## Arcs in one launch, 2026-10-23

**A VMAT arc's control points are the segments of one source.** The arc demonstrator
built one `SegmentedFanSource` per gantry angle and paid one launch per angle per
evaluation: 36 angles, 100k histories each, about 4 ms per launch on the laptop RTX
4070, i.e. launch overhead rather than transport. `SegmentedFanSource` now also takes
**one fan and one beam frame per segment** (`SegmentedFanSource(fans, template, xs,
frames=..., tips_neg=..., ...)`, or `from_stacks(fans, stacks, xs)` taking each
stack's frame). Segment `s` is `fans[s]` through the template's structure placed in
`frames[s]` at its own settings: same physics, same approximations as the single fan
(attenuation mode, no air, no head scatter). `run_dij` returns one column per control
point and `plan(weights)` the MU-mixed arc dose from one `run`, unchanged in contract
(normalized shares, `total_weight`). Chosen over a sibling class because routing,
`with_settings`, the plan view and the device layout are all the same code; a single
fan is the case of one fan repeated.

**Contract per segment, refused by name otherwise.** Each frame's origin on its fan's
focal point (1e-6 cm), the field downstream along its `w`, and — on the per-segment path
only — the fan's aperture axes equal to the frame's `u`/`v` (1e-9 per component): a
rotated focal spot with an unrotated frame is the likeliest arc setup error, and only
the downstream check catches it, and only at large angles. The single-fan path keeps
exactly its old checks (no axis contract), so no existing input is newly refused. All
fans must draw from one spectrum (the same object, or equal edges and CDF): one machine,
one energy, one attenuation table. The structure check is unchanged. `fan` raises for
distinct fans; `fans`, `frames` and `spectrum` are per-segment/shared accessors.
`with_settings` keeps the fans and frames (0.44 ms at 180 segments, revalidation
included; 0.05 ms for a single fan).

**Device layout.** `SegmentArrays` gained the per-segment frame (origin, row-major
rotation, `flatten`'s layout) and fan (`FAN_STRIDE = 14`: focal point, field centre,
u and v axes, widths). The generators read the segment's fan for `fan_primary` and its
frame for the transmission; the stack's own origin/rotation are no longer read there.
A single-fan source uploads its fan and frame once per segment, so there is one kernel
for both. The fan scalars left the kernel signatures. **Bit identity of the single-fan
path:** 345 seeded arrays saved before the change — every primary queue the generators
handed to the drain, Dij (correlated, independent, `group_start > 0`), plan dose and the
energy books of four sources incl. a rotated frame, lanes on cuda, and the host routes
(reference Dij and plan, `sample_beamlet_batch`, plan `sample_batch`) — are
`np.array_equal` after it, on cpu and cuda:0.

**Correlated sampling across fans.** The fan's four uniforms are segment-blind, so a
correlated history `r` replays the same uniforms in every column: the same energy and
in-aperture offset fed to *each segment's own fan* — the same beam's-eye-view ray in
each frame when the apertures are congruent, not the same engine-frame ray. Keys are
unchanged (`r` correlated, `s * n_per + r` independent), independent of the chunk.
Consequence, pinned: on one device a correlated arc column is bit-identical to the Dij
column of that angle's single-fan source (same keys, fixed-point books, the group-size
invariance). The AGENTS.md section 8 caveat on quadrature sigmas of correlated columns
applies to arc columns as it does to beamlets.

**Statistical evidence, with power.** `tests/dij/test_segmented_arc_dij.py`: a plain
beam at gantry 0, a 90-degree gantry with the collimator at 30 degrees, and a
non-coplanar 225-degree beam (a couch-like 25-degree turn about +z) with its own
off-axis, narrower field; v-asymmetric leaf tips in every segment; 2 x 4 x 2 cm bins
(tens of KERMA events per batch), pooled-dose mask, equal histories per side. Arc
columns vs per-angle sources (40k per column), vs the reference engine (12k,
independent mode), the plan view vs the MU-weighted sum of per-angle plan runs (60k
per side, the per-angle runs allotted `N w_s / W`), and vs the reference. Unbiased
p-values at the pinned seeds 0.75-0.94 (per-angle), 0.16-0.98 (reference), 0.71 / 0.40
(plan). Chi-squared/null ratios of 0.66-0.92 on some columns are below 1 — the batched
oracle is conservative there — so power was measured, not assumed: device-upload
mutants applied to multi-segment sources only (scratch probe, cuda), each catch
reported where the mutant touches the column:

| mutant | per-angle columns | reference columns | plan vs per-angle | plan vs reference |
|---|---|---|---|---|
| every segment in segment 0's frame | p = 0 | p = 0 | p = 0 | p = 0 |
| fans of two segments swapped | p = 0 | p = 0 | p = 0 | 9e-288 |
| rotation missing (identity, origins kept) | p = 0 | p = 0 | p = 0 | p = 0 |
| segment 2's frame tilted 0.25 deg about +y | 1.3e-4 | 2.3e-3 | 3.8e-4 | 0.12 |
| segment 1's frame tilted 0.25 deg about +y | 0.010 | 0.83 | 0.60 | 0.32 |

(On the first, coplanar version of the arc — gantry 0/90/225 about +y, every field on
the isocentre — the same probe gave: segment 2 tilted 3 / 1 / 0.5 / 0.25 deg caught at
p = 0 / 0 / 2e-170 / 2e-14 per-angle and 0 / 5e-197 / 2e-31 / 5e-6 reference; segment 0
at 1 / 0.5 deg 0 / 4e-59 per-angle, 5e-43 / 0.046 reference. Sub-degree frame errors
are seen by the per-angle and reference column tests, not reliably by the plan tests.)

**Whole-array mutants are not the whole story: the first version of these tests missed
partial ones.** The mutants above replace a segment's entire frame or fan. An
independent review found that a kernel reading only *some components* from segment
0 — the frame origin's y, the rotation's v row and the fan's v axis
(`segs.origin[1]`, `segs.rotation[3..5]`, `segs.fan[9..11]`) — passed every one of the
43 arc and segment tests while giving device weights off by up to 0.997 on an arc
with collimator angles 0/45/90: every arc in them rotated about +y, so `v` = +y, the
origin's and focal spot's y and every field's centre and size were the same in every
segment. The physics arc now has a collimator-rotated segment and a rotated,
non-coplanar, off-axis, narrower one; the Dij arc the geometry above. Swept
2026-10-23: the review's mutant, its three reads separately, and each of the 26
per-segment components (origin 3, rotation 9, fan 14) replaced individually by
segment 0's — every one fails the deterministic pins (6-10 of 10 in
`tests/physics/test_warp_segment_arc.py`) and the Dij tests (2-9 of 12). With the
orientations but every fan still on the isocentre at one size, the five field-centre
and width mutants passed both files; the per-fan field closed that. The deterministic
pins are the bit-identity pin above and, in `tests/physics/test_warp_segment_arc.py`,
the arc generator against the per-angle generator row for row, the device
transmission per segment against the host, and a 90-degree segment with one leaf bank
closed (a kernel reading another segment's frame sees the slab edge-on and passes
every ray). Host mutants (template frame in `segment_stack`, segment 0's fan in
`emit`) fail 3-4 unit tests each.

**Measured** (`tests/perf/test_segmented_arc_throughput.py`; RTX 4070 laptop at 2535 MHz
under load, no throttle reason, GPU otherwise idle during these runs but shared with the
coordinator's experiments, best of 5 / 3 interleaved, two sessions; MLC of dense water,
electrons on, random apertures per round, re-targeting by `with_settings` included):

| control points | per-angle runs | one `run_dij` | one plan `run` |
|---|---|---|---|
| 36 x 100k | 141-144 ms | 74-78 ms (1.8-1.9x) | 36-37 ms (3.8-4.0x) |
| 180 x 100k | 645-749 ms | 299-331 ms (2.2-2.3x) | 169-171 ms (3.8-4.4x) |

The plan run is now transport-bound (3.6M histories in 36 ms, mostly rays through
closed leaves ending in the soft-photon roulette); the Dij's extra cost is its dense
per-column maps, fold and finalize. The per-angle route's ~4 ms per launch is its
fixed cost. `examples/segmented_arc_demo.py` shows the same on a conformal 36-point arc.

**Not done here.** The edge-gradient route (`SegmentedEdgeSource`, then not on develop;
since ported, see "Arc edge sets" above) needed, to consume per-segment frames: read `segs.origin`/`segs.rotation` at `seg * 3`/`seg * 9`
(or its own per-segment arrays filled from `source.frames`) for the edge-ray chords,
take each edge's ray from `source.fans[seg]` (focal point and aperture through
`segs.fan[seg * FAN_STRIDE ...]`), and drop the fan scalars from its launch the same
way. Per-control-point history allocation still equal in `run_dij` and multinomial by
MU in the plan view (as for one fan). Collimator rotation with a single shared fan is
expressible (per-segment frames, one fan) but the axis contract then forces the frames
to the fan's axes; a rotated collimator needs a fan per segment.

## Aperture importance sampling of segments, 2026-10-29

**Why.** A `SegmentedFanSource` segment samples its fan's whole field `F` uniformly and
carries the stack transmission as its weight. On the TG-119 direct-aperture study the
open aperture was 8-19 % of the fan area (IMRT segments 2-8 %), so 80-92 % of the
forward histories were transported in full at 1-2 % weight, and forward-dose noise
limited the optimization.

**What.** Opt-in, `SegmentedFanSource(..., aperture_sampling=delta, aperture_margin=m)`
(also `from_stacks`; `with_settings` keeps both and rebuilds the tables: +0.2 ms at
10 segments x 20 pairs, +0.8 ms at 180 x 60, vectorized). Segment `s` draws its
in-aperture offset from the defensive mixture `q_s = delta U(F) + (1 - delta) U(A_s)`
(Hesterberg 1995) and multiplies the weight by `p / q_s = 1 / (delta + (1 - delta)
|F| / |A_s| 1_A)`. Columns stay "dose per fan history"; no normalization changes; the
weight is bounded by `1 / delta`; any `A_s` inside `F` is unbiased, so this is variance
reduction, not an approximation. The default `None` is the old four-uniform draw: 164
seeded arrays saved before the change (host `emit` and batches, reference Dij, Warp cpu
and cuda Dij correlated and independent, plan doses, energy books, a rotated frame and
an arc) are `np.array_equal` after it.

**The region.** In the fan's aperture plane, by the per-segment contract (frame origin
on the focal point, aperture axes = frame `u`/`v`, now required on the single-fan path
too when sampling): a mid-plane setting `t` of device `j` maps to the offset
`t c_w / z_j - c_u` (`c` = field centre in frame coordinates). `A_s` = each leaf row's
`[tip_neg - m, tip_pos + m]` over its strip, cut by the jaw openings, clipped to `F`;
outside the bank no MLC constraint; an empty `A_s` falls back to uniform. Bands along
`v` at every mapped strip and jaw edge: a fixed band count per stack structure. Two
refinements of the original design, both derived:

- **Closed pairs keep their margin band.** Touching rounded tips leave a cusp: a ray at
  distance `x` from the contact cuts only `2 sqrt(2 R x)`, so a closed pair transmits
  like an open gap of `1 / (2 mu^2 R)` (0.08 cm at mid-plane for tungsten at 2 MeV,
  `R` = 8 cm), the stripe visible in `segmented_fan_demo.png`. Excluding closed rows
  would put that fluence at weight `1 / delta`; a back-of-envelope second moment for a
  2-row segment among 38 closed rows came out 5x *worse* than uniform.
- **Default margin from the tip geometry**: `R - sqrt(R^2 - (H / 2)^2)` per MLC (0.58 cm
  at `R` = 8, `H` = 6), beyond which a ray parallel to `w` cuts the full leaf. Jaw and
  leaf-side edges are taken exactly (focused: exact for focal rays; unfocused: the band
  they let through is below `exp(-mu H / 2)`).

**One sampler, five uniforms.** `geometry.fan.fan_primary_aperture` (spectrum bin,
within-bin, component by `select_by_cdf` over the per-segment shares with the whole
field first, then `u` and `v` in the chosen rectangle) serves `emit`, the vectorized
batch (`PCG64(seed)` advanced to `5 * offset`, pinned row for row to the scalar
sampler), both plan routes and both Warp generators (a runtime branch on the uploaded
flag; the uniform branch is the old code). Correlated columns still replay the same
uniforms, each through its own proposal, so their rays, and with them their
correlation, differ from the uniform route's. Exact `SpectralBeamSource` fans are
required: the sampler replaces the fan's draw, so a fan subclass is refused rather than
silently bypassed.

**Statistical evidence, with power.** Source level (`tests/unit`): `E_q[factor 1_R] =
|R| / |F|` over a 10 x 9 grid, one chi-squared with the full sample covariance; 280 null
pairs give 1.4 % below 0.01 (KS p 0.16); a 1 % inside-weight error is caught at
p < 1e-8 at 400k draws. Device pins: the queue against the host sampler on the replayed
uniforms; kernel mutants (segment 0's table, the next segment's table, factor dropped)
each fail. Transport (`tests/dij`, dense-water collimators at 3.5 mfp, KERMA, 1 x 4 x 8
cm bins, pooled-dose mask, **equal histories**, 1M per column): aperture vs uniform for
the fan, the arc, the host pre-sampling route and the plan view; reference vs Warp at
12k. Null over 30 reseeded pairs: fan 0-1 / 30 per column below 0.01, arc 0 / 30; mean
chi-squared/null 0.89-1.03 (uniform vs uniform 0.91-0.96, the oracle's own slight
conservatism). The pinned-seed fan ratios of 0.53-0.79 are one shared fluctuation of
correlated columns, so power was measured at those seeds: a 3 % inside-weight mutant
fails at p = 0.0096 / 2e-10 / 3e-8 (fan, three open segments), 1e-3 / 2e-4 (arc),
4e-4 / 4e-23 / 1e-5 (host route), 5e-4 (plan); a 5 % wrong component share at 7e-10 /
3e-12. At 12k the reference comparison sees only gross errors (factor dropped: p = 0);
its `emit` is pinned exactly to the scalar sampler instead. On **real tungsten** (6 MV,
2 x 2 cm segment, focused jaws, electrons on), 40 replicate pairs at 2M, `truncation=0`:
aperture / uniform region sums 1.0004 +- 0.0011 (open field), 0.9996 +- 0.0022
(2-20 %), 1.0019 +- 0.0022 (below 2 %), 1.0003 +- 0.0011 (total).

**Truncation is sampler-dependent in the low-dose tail.** With the default Dij
truncation (1e-3 of the column maximum) the same replicates give a below-2 % ratio of
0.9946 or 1.0130 +- 0.0026 for two definitions of the below-2 % mask (the sign and size
of the shift follow the mask, not the sampler alone): thresholding a noisy per-voxel
estimate is biased, and the bias depends on the per-voxel noise
distribution, which the sampler changes. Not a defect of either sampler, and nothing
was changed; but a uniform-vs-aperture comparison in the tail must use `truncation=0`,
and the AGENTS.md section 2.8 caveat on truncation applies with a sampler-dependent
sign.

**Measured.** RTX 4070 laptop at 2535 MHz under load, no throttle reason, GPU shared but
otherwise idle; interleaved best of 5; 6 MV Ali-Rogers, tungsten (EPICS), 12 x 10 x 12
cm water at 0.25 x 0.25 x 0.5 cm, electrons on, 1M histories per column; sigma = the
region RMS of the batch sigma relative to the column maximum; FOM gain =
`sigma_u^2 t_u / (sigma_a^2 t_a)`. Segments 1 x 1 / 2 x 2 off-axis / 5 x 5 cm in a
10 x 10 cm fan:

| setup | delta | margin (cm) | `|A|/|F|` | FOM gain, open field | FOM gain, 5-20 % |
|---|---|---|---|---|---|
| focused jaws tracking the segment | 0.1 | default 0.58 | 0.04 / 0.08 / 0.31 | 27 / 12 / 3.6 | 24 / 11 / 2.5 |
| | 0.1 | 0.25 | 0.03 / 0.07 / 0.30 | 37 / 16 / 3.8 | 26 / 13 / 2.7 |
| | 0.05 / 0.2 / 0.3 | 0.25 | | 41 / 34 / 30 (1 x 1) | 22 / 26 / 25 (1 x 1) |
| no jaws (closed pairs meet in the field) | 0.1 | default 0.58 | 0.23 / 0.26 / 0.47 | 5.1 / 4.2 / 2.5 | 4.3 / 3.8 / 1.9 |
| | 0.1 | 0.25 | 0.10 / 0.13 / 0.34 | 10.5 / 7.7 / 3.3 | 8.1 / 6.6 / 2.4 |
| | 0.1 | 0.1 | 0.05 / 0.08 / 0.29 | 21 / 12 / 4.0 | 2.6 / 3.4 / 2.4 |

Wall time per history is neutral on the GPU (ratio 0.97-1.04). The gain tracks the
region fraction; `delta` matters little between 0.05 and 0.3. A margin inside the tip
band (0.1 cm) helps the open field but loses the low-dose region, where tip and cusp
leakage then arrive at weight `1 / delta`. Jaws that track the segment matter: without
them every closed pair's band is sampled. `examples/aperture_sampling_demo.py` (2 x 2
cm, 2M, jaws): sigma ratio 0.29 open field, 0.29 at 2-20 %, 0.38 below 2 %; gain x12 /
x12 / x7.

**Not done.** The default margin stays geometric (material-free); 0.25 cm measured
better for tungsten at 6 MV in both regions and both setups, but on one MLC geometry.
No adaptive `delta`. The edge-gradient route (`SegmentedEdgeSource`) does not see the
option.

## First-order dose steps of a segmented fan, 2026-11-01

`SegmentedEdgeStepSource` (`geometry/segment_edge_steps.py`) estimates
`D_s(x + d) - D_s(x) = sum_e d_e dD_s/dx_e`, the derivative taken at the step's midpoint, from
the edge estimators of `SegmentedEdgeSource`: a history picks an edge with probability
`|d_e| / sum |d_e|` and carries the edge's ray times `sum |d_e|`. Histories then follow the
area the edges swept, not the aperture's. An optimizer keeps its segment doses and adds the
step, instead of re-simulating the plan each iteration.

**Two columns per segment.** Opening edges in `2 s`, closing ones in `2 s + 1`, each signed so
that its weights are non-negative, because the Dij's compaction keeps positive voxels only
(AGENTS 2.8 stays untouched). The step is the difference of the two columns.

**Batches.** The kernel stratifies the edge choice over a batch's histories of the column, not
over the column's: stratifying over the column gave each batch a slice of the edges and
inflated the batch sigma 30-fold on the test fixture, with the mean intact. `emit` draws
independently; both are unbiased.

**Validation.** Column contractions against the sum of the edges' own contractions times their
travel (`tests/dij/test_segmented_edge_steps_warp.py`; a 5 % factor error fails the oracle, and
a probe at 3-4M histories per column stays within |z| < 1.4), against the reference engine
through `emit`, and against the Dij's own sum (no voxel lost to compaction).

**On TG-119** (a direct-aperture study outside this repository, RTX 4070, seed 1 of the 4 deg finish of one 8 deg start, plans
scored on fresh 8M / 32M runs of the default engine, so that a biased carried dose cannot
flatter them): 30 iterations re-simulating 2M per segment 5320 at a forward of 2.9 s; carried
from an 8M start, 300k / 100k / 30k per column 5200 / 5222 / 5250 at 1.55 / 0.75 / 0.40 s. So
the noise of the start, frozen for the whole run, costs more than the steps' does: a 2M
start with 100k steps gives 6009. A full re-run half way adds nothing (5401).

**Not done.** Moves of jaws are not in the step (a jaw that tracks the leaves clears them by a
margin, so its effect is attenuation only); no refresh policy.

## Contraction by deposit fold, 2026-11-09

`run_beamlet_contraction` ran `run_dij`'s machinery and contracted each batch's dense
`group x n_scoring_voxels` int64 map with the weights. Its cost and memory scaled with
beamlets x scoring voxels and the group was memory-limited, which is why the TG-119 study
crops the scoring grid to a box around the voxels with nonzero objective gradient. On
1THA232 (78 edges per segment, a 0.6 M-voxel box) the gradient took 1.4 s at 4 deg against
0.23 s on 1THA210 (34 edges, 0.13 M voxels), at the same histories per edge. This was the
engine lever recorded under "Vectorized edge sets" above.

**The fold.** `_deposit` (the single routing point) now sends a deposit's tally quanta `q`,
under a fold scoring struct, through `_tally_index`: `round(q * K_b a_v / m_v)` is added with
an int64 atomic to its beamlet's accumulator. `K_0` is a power of two per call, chosen from
the exact octave `e` of `max|a/m|` (`max|a/m|` in `[2**(e-1), 2**e)`) so that
`2**(e-1) * per_batch * E_max / quantum * K_0` sits in `[2**55, 2**56)`: the largest weighted
sum a unit-weight batch could reach is then in `[2**55, 2**57)`, at least `2**5` below the
overflow guard. The octave is decided on the device by exact comparisons `|a_v| >= 2**k m_v`,
never from a quotient: the kernel module is compiled with `fast_math`, whose division need not
be correctly rounded, and a quotient one ulp short of a power of two moved the budget an
octave and gave host weights, and device weights on another device, different bits. The
coefficient `K_b a_v / m_v` is the target's `fast_math` quotient times a power of two:
deterministic per target and formed on the device that transports, which is all the fold's
bit reproducibility needs; it is not an exact scaling of a correctly rounded ratio. Integer
addition is associative, so the result is bit-reproducible on a device and bitwise inert to
group size, sub-accumulator count and batch lanes (test-pinned). The only departure from
the dense fold is the rounding of each weighted deposit, at most half of `1/K_b`. The same
integer `q` is booked as before, so the energy books are identical integers.

**Bands.** One `K` serves only the voxel of largest `|a/m|`. A scoring grid padded one voxel
past the transport grid (`ScoringGrid.rebin`) keeps an outer layer of float-overlap mass of
about 1.8e-15 g; with unit weights its `a/m` is 5e14 times the phantom's, `K` collapsed, every
real deposit was weighted below half a quantum and all nine beamlets of the test came back
exactly 0.0 (dense: 0.41), with no warning. Signed weights that cancel in one voxel do the
same: the tests' weights reach 5.6e-17, a `2**56` range. Deposits therefore fold in up to
`_FOLD_BANDS_MAX = 6` octave bands of `W = k + e + 10` octaves (`K_0 = 2**k`), band `b` at
`K_b = K_0 2**(bW)` with its own int64 accumulator: every band's top reaches the same budget
(the guard's bound covers all of them) and every band's floor keeps the resolution.
Guarantee, enforced in code by `_FOLD_RESOLUTION_BITS = 10`: in every scoring voxel with mass
and a nonzero weight `K_b |a/m| >= 2**-10`, i.e. a deposit's rounding is at most
`|a/m| x 0.51 eV`, about the float32 spacing of a 6 MeV energy, the precision the transport
carries its energies in. Zero weights score nothing and do not count. Bands are assigned on
the device by exact comparisons, like the octave search. A sub-accumulator is 4 int64 for one
or two bands (band 1 takes the pad of the 32-byte sector) and 8 for three to six: 48 or 80
bytes per beamlet on one lane. A range past six bands (about `2**150` at the study's 500
histories per batch and 6 MeV), or scales that would leave the normal float range (weights
near 1e-300 wanted `K` near the top of the float64 range: `OverflowError` at 1e-305, silent
zeros at 1e-302, a subnormal batch scale at 1e-300), run the dense fold for that call, logged
at WARNING; at 1e-290 the deposit fold still runs. Cost: one `uint8` band load per weighted
deposit and one more `GridInfo` array, timed with the other review fixes under "Re-measured,
2026-11-12" below.

**Headroom and guard.** Each sub-accumulator also keeps the positive and the negative tally
quanta, so a batch closes with `sum |q|` per beamlet, and `|A| <= (K_0 2**e + 1/2) sum |q|`
bounds every partial sum of every band's accumulator. Every pass is checked against its own
guard, and a pass whose largest such bound reaches `2**62` is never returned: it is rescaled
from the largest `sum |q|` any pass of the call measured, re-banded and rerun (logged), at
most `_FOLD_PASSES_MAX = 3` passes. After that, or when a rescale cannot be banded, the call
runs the dense fold, logged at WARNING. A deterministic source needs at most two passes (the
rerun measures the first pass's `sum |q|` and holds by construction). The third exists
because a source need not be run-to-run deterministic (the device pre-solve is
order-nondeterministic at a fixed seed), and a rerun that deposited more than the pass it
was scaled for could return silently wrapped accumulators. A rescale by `2**-h` coarsens the
global bound `2**-56 max|a/m| E_max` per deposit to `2**(h-56)`; the per-voxel `2**-10`
guarantee is unchanged. The a-priori budget leaves at least `2**5` for weights above one,
roulette and the dose-to-water factor. On the study's leaf edges the measured bound sat
`2**11` below the budget as it was first chosen (from `max|a/m|` itself, up to an octave
lower than now): every history's full energy in the voxel of largest `|a/m|` is far from what
an edge deposits. A first choice of `2**50` wasted those bits (agreement 1.4e-8 of the
largest value); at `2**56` it is 2e-10 to 5e-10, below 5e-5 of the sigma (original PR head).

**Remembered scale.** A source whose weights exceed the a-priori headroom on every call (edge
derivatives, MU-scaled weights, one contraction per optimizer iteration) transported every
call twice. The engine therefore remembers how many octaves below the a-priori `K_0` the last
call of the same kind (source type, beamlet count, scoring mode, electron transport) settled,
and starts the next such call there; the headroom is relative, so new voxel weights move the
start with their octave. It is a verified start guess: its pass is held to the scale a fresh
engine settles at from that pass's own `sum |q|` (the tally quanta before weighting,
independent of `K_0`) and rerun there if it differs. For a deterministic source the result is
therefore bit-identical to a fresh engine's whatever the call history (test-pinned); only the
number of transports changes. It follows the last call only (one outlier costs the next call
one extra transport and no resolution) and clears when a call settles at the a-priori scale
or runs dense.

**Groups and books.** An auto-sized call runs one group per device, and more only once a
group would hold more than `WarpEngine.fold_group_histories` histories (default 1e7,
`_FOLD_GROUP_HISTORIES`): `max(devices, ceil(histories / fold_group_histories))` groups,
rounded up to a multiple of the device count (`_shard_group_size`). At least one group per
device because one whole-call group left every device but one idle; no more than that at few
histories because a group has a fixed host-side cost; smaller groups at many histories because
they measured faster ("Group rule, 2026-11-13" below, which replaced a fixed four groups per
device that was chosen without a measurement). An explicit `beamlet_group_size` overrides the
rule. A group also stays within the int32 history index and the device memory, and is bounded so that its
unit-weight energy books (`total_q`, `escaped`, `unscored`, `deposited`, read once per group)
stay within `2**60` quanta (`_book_safe_group_size`): 7020 edges of 1e6 histories absorbing
about 1.3 MeV each book 9.1e18 quanta, at the int64 limit. The bound binds only past about
1.9e8 histories per group at 6 MeV, so the study stays one group (at its 1000 histories per
edge and the 5.76 MeV of its spectrum the bound allows 200 159 edges per group; it first
splits 1THA232's 7020 edges at 30 000 histories per edge, measured below). Group size is
bit-inert (test-pinned). The whole-call `emitted` and `dep_total` books keep an unguarded
int64 exposure on every path, the dense fold included (pre-existing; e.g. 7020 beamlets of 1e6
histories); it is documented in the `_BOOK` docstring and not changed here.

**Devices, progress, provenance.** The fold sets up only on the devices listed in
`devices=`: device weights not on a listed device are copied to the first listed one, host
weights go to the first listed one, and device weights are still validated where they lie.
Progress ticks once per batch of each group (a whole-call group would otherwise report
nothing until the call returned); across guard reruns `histories_done` is strictly increasing
and reaches the total exactly once. `RunProvenance` records `fold` (the fold that actually
ran, so a fallback reads `"dense"`), `fold_requested`, `fold_scale_exponent`, `fold_bands` and
`fold_band_width`; `fold` and `fold_requested` are `None` outside a contraction, the last
three unless the deposit fold ran; `summary()` shows them. The deposit and
dense folds, and the deposit fold at two scales or band layouts, agree only to rounding
(about 1e-10 relative), so two results with otherwise equal records are not interchangeable
without them.

**Contention** (measured at the first PR head). The fold costs two atomics per deposit (weighted sum, tally) to a few
addresses per beamlet, where the dense map took one to a scattered address. With thousands
of beamlets in flight their threads are spread already: on 1THA232 (7020 edges) one
sub-accumulator was fastest (0.153 s; 64: 0.156 s; 1024: 0.179 s). With one to four
beamlets of 2M histories on a 64^3 grid every thread hits the same addresses: 0.069 s at
one, 0.036 s at 256-1024, the dense fold 0.032 s. `_fold_subslots` therefore aims a group
at 4096 sub-accumulators in total, picked by the low bits of the scoring index. Warp- or
block-level reduction was not tried: the deposits come from divergent threads deep in the
transport loop.

**Cost to the other runs** (measured at the first PR head; with the band array added since,
re-measured below). The fold lives in the transport kernels every run compiles. As a
separate branch around its own atomics it cost plain `run` and `run_dij` 1.3-1.7 % (64^3
water, 6 MeV, alternating processes, best of 7; register use 223 -> 224, so not occupancy).
A variant without the branch but with the new struct fields matched the branch point, so
the cost was the branch. In the shipped form (`_tally_index`) both paths share the one
tally atomic and the fold only chooses its index: six alternating pairs gave `run`
0.0636-0.0638 s old against 0.0639-0.0645 s, `run_dij` 0.0869-0.0880 s against
0.0872-0.0885 s, a residual of about 0.5 % and 0.3 %. The study's forward runs (step and
segment Dij, device and host) were within their 10 % process-to-process noise. Removing the
residual would need two compiled variants of the transport kernels (struct-type overloads
through every deposit helper); not done.

**Measured** at the first PR head, before the review fixes (a record of that head, kept as
it was; re-measured below; RTX 4070 Laptop at 2535 MHz with no throttle reason, before and
after each process; old = the branch point in an alternating process; best of 5; 1000
histories per edge, 2 batches, as the pipeline runs; "deposit" alone in its process, as in
the study's loop, and in parentheses interleaved with the dense instrument, where it pays the
transport pool's refit to its wider groups each call):

| case | edges | box voxels | old | dense | deposit | deposit, full grid |
|---|---|---|---|---|---|---|
| 1THA232, 4 deg | 7020 | 628 524 | 1.39-1.42 s | 1.40-1.41 s | 0.171 s (0.19) | 0.177 s (0.19) |
| 1THA232, 8 deg | 3510 | 605 280 | 0.69-0.74 s | 0.70-0.73 s | 0.093 s (0.11) | 0.095 s (0.12) |
| 1THA210, 4 deg | 3060 | 128 340 | 0.23-0.28 s | 0.23-0.25 s | 0.081 s (0.08) | 0.082 s (0.10) |
| 1THA210, 8 deg | 1530 | 131 400 | 0.16-0.19 s | 0.15-0.17 s | 0.042 s (0.043) | 0.045 s (0.067) |

So the gradient no longer scales with edges x box: 1THA232 now costs 2.1x 1THA210, at
2.3x the edges. The full grid (1.22 M voxels) costs only its coefficient array, so the
study's box is no longer needed for speed. Full grid against box differ by 3e-5 of the
largest value (below 6e-4 of the sigma), identically on the dense fold (2.9035e-5 both): it
is the box's rebinned scoring geometry, not the fold. Deposit against dense on the same
grid: 5.6e-11 to 4.9e-10 of the largest value, at most 4.9e-5 of a sigma, energy books
equal.

Speed-up at the first head, by division from the table's own cells (ends of the old and
dense ranges over the deposit column): against the old code 8.1-8.3x (1THA232, 4 deg),
7.4-8.0x (1THA232, 8 deg), 2.8-3.5x (1THA210, 4 deg) and 3.8-4.5x (1THA210, 8 deg); against
the dense fold 8.2x, 7.5-7.9x, 2.8-3.1x and 3.6-4.0x. Over the four study cases that is
**2.8-8.3x** faster than the old code and 2.8-8.2x than the dense fold. (An earlier draft
of this entry said 3.4-8.2x, taking the top of 1THA210's old range, 0.28 s, as its figure.)

The figures above, and those under "Contention" and "Cost to the other runs", were taken at
the first head of this PR (07f74e0), before the review fixes (octave bands: one `uint8` band
load per weighted deposit and one `GridInfo` array; the exact octave moves `K_0` by up to one
octave). They are a record of that head. The shipped code was re-measured as follows.

**Re-measured, 2026-11-12** (after the review fixes, head 092920b; RTX 4070 Laptop, the
table in one session; 2520 MHz under load in every clock sample taken during the calls
without the idle reason, in every process, 1980 MHz idle; throttle reason idle (0x1) or none
before and after every process, never the power cap). Three engine states: old = the
branch point (b38708a), first head = 07f74e0, now = 092920b, the last both with the default
deposit fold and with `fold="dense"`. Each case ran five rounds of alternating processes
(old, first head, now, now dense); each process timed `run_beamlet_contraction` alone, five
calls at fixed seeds after a first call (compile and set-up) and a clock-sampling stretch;
1000 histories per edge, 2 batches. A cell is the range of the five per-process bests (best
of 5 each); the lower end is the session's best. The benchmark script behind the first
table was not kept, so the calls were rebuilt from the study (`study/option-c-mlcs`
82ada8e: machine `y`, 6 MV, 0 T, the class-solution objectives): saved plans, a full
forward run at the pipeline's 2M (8 deg) or 8M (4 deg) histories per segment, the objective
gradient, and the study's gradient box. The edge counts are the table's; the boxes were
padded with zero-weight voxels to the table's shapes where the plan's active voxels fit
(1THA232 both, 1THA210 4 deg); 1THA210 8 deg keeps its own box, 133 590 voxels. The plan
states differ from the first table's, so only same-session numbers compare:

| case | edges | box voxels | old | first head | now | now, dense | now, full grid |
|---|---|---|---|---|---|---|---|
| 1THA232, 4 deg | 7020 | 628 524 | 1.2613-1.2628 s | 0.1509-0.1517 s | 0.1552-0.1566 s | 1.2613-1.2640 s | 0.1589-0.1600 s |
| 1THA232, 8 deg | 3510 | 605 280 | 0.5942-0.5962 s | 0.0770-0.0776 s | 0.0796-0.0803 s | 0.5935-0.5952 s | 0.0813-0.0821 s |
| 1THA210, 4 deg | 3060 | 128 340 | 0.1651-0.1657 s | 0.0631-0.0636 s | 0.0647-0.0659 s | 0.1659-0.1672 s | 0.0683-0.0685 s |
| 1THA210, 8 deg | 1530 | 133 590 | 0.0848-0.0862 s | 0.0330-0.0336 s | 0.0344-0.0348 s | 0.0854-0.0860 s | 0.0365-0.0373 s |

The full grid (1.22 M voxels on 1THA232, 1.42 M on 1THA210) ran in the same process as the
box; at the first head it measured 0.1541-0.1548, 0.0790-0.0803, 0.0668-0.0670 and
0.0353-0.0361 s. Against the old code the deposit fold is 8.05-8.14x faster (1THA232, 4 deg),
7.40-7.49x (8 deg), 2.50-2.56x (1THA210, 4 deg) and 2.43-2.51x (8 deg); against the dense
fold 8.05-8.14x, 7.39-7.48x, 2.52-2.58x and 2.45-2.50x. Over the four study cases that is
**2.4-8.1x** faster than the old code (first head, same session: 2.5-8.4x). The dense fold
runs as fast as the old code and returns its values bitwise.

**The review fixes cost 1.2-5.7 %.** Against the first head the deposit fold is slower in
every cell, with ranges that do not overlap: +2.3 to +3.8 % (1THA232, 4 deg), +2.6 to +4.3 %
(8 deg), +1.8 to +4.5 % (1THA210, 4 deg) and +2.4 to +5.7 % (8 deg) on the box, +1.2 to
+5.6 % on the full grid. Which fix costs it (the band load, the band array, the changed
`K_0`) was not isolated in these sessions (it was later: "Cost of the review fixes, isolated
2026-11-13" below). Accepted or not is the maintainer's call; it does not change the
default's case, the speed-up above being measured with it.

Agreement at equal seeds (the first timed seed, all five rounds identical): deposit against
dense 1.1e-10 (1THA232, 8 deg), 1.1e-9 (4 deg), 1.3e-10 (1THA210, 8 deg) and 1.1e-10 (4 deg)
of the largest value (4 deg: at most 1.75e-9 of the largest sigma); energy books equal in
every round. Per beamlet the difference is a small share of the beamlet's own sigma (99th
percentile over beamlets with nonzero sigma: 3.2e-5 on 1THA232 and 8.8e-5 on 1THA210, 4
deg) except on a few edges that see almost no weighted dose: three on 1THA232 and four on
1THA210 (4 deg) exceed 0.01 of their sigma, up to 0.54 and 0.18, and their values are at most
2.1e-11 and 3.7e-11 of the largest; the 8 deg maxima are 0.011 and 0.085. That is the
per-deposit rounding bound (absolute, `|a/m| x 0.51 eV`) next to an edge's near-zero sigma,
not a loss on the edges that matter. Full grid against box: 5.0e-7 to 1.4e-5 of the largest
value. Repeated processes return bitwise the same values (each state). Provenance: scale
exponent 2 (1THA232) and 1 (1THA210), two bands of width 25. **Every call took one
transport**, the first call and every repeat, in every process.

**Plain `run` and `run_dij`** (64^3 water, 6 MeV; `run` a 10 x 10 cm field, `run_dij` a 10 x
10 lattice; alternating processes old, first head, now, best of 7 each; 2505-2520 MHz under
load, except six samples at 1980 MHz and 4-51 % utilization between the short calls). At
1e6 histories and 100 x 1e4 (7 rounds): `run` 0.0274-0.0288 s old, 0.0275-0.0287 first
head, 0.0276-0.0287 now; `run_dij` 0.0554-0.0564, 0.0552-0.0564, 0.0555-0.0569 s. At
ten times the histories (7 rounds): `run` 0.2077-0.2097, 0.2078-0.2107, 0.2108-0.2128 s;
`run_dij` 0.2782-0.2820, 0.2801-0.2831, 0.2812-0.2869 s; a second such session (10 rounds,
noisier host): `run` 0.2513-0.2613, 0.2525-0.2578, 0.2553-0.2866 s; `run_dij` 0.3649-0.3817,
0.3730-0.4221, 0.3034-0.3830 s. So no measurable difference for `run_dij`, nor for `run` in
two sessions of three; in the third, `run` at the current head sat above the old code by 0.5
to 2.5 % and just above the first head's range (0.2108 against 0.2107 s). The extra band
array costs plain runs at most of that order; the first head's 0.5 % / 0.3 % residual is
below what these sessions resolve.

**The book-bound split** (1THA232, 4 deg, box; one process, alternating; 2490-2520 MHz). The
source's 5.76 MeV allows 8006 edges per group at 25 000 histories per edge and 6671 at
30 000. At 25 000 (1.755e8 histories, one auto group) against `beamlet_group_size=3510` (two
groups, the split the bound makes at 30 000): 3.76-3.84 s auto, 3.78-3.84 s split, three
calls each, no measurable difference, values bitwise equal at all three seeds. At 30 000
(2.106e8, auto split into 6671 + 349): 4.57-4.59 s (two calls), 21.7-21.8 ns per history
against 21.4-21.9 ns unsplit at 25 000; an explicit 3510 split gave 4.57 s and the auto
split's bits.

**Settled scale in an optimizer** (transports counted per call from outside the engine).
`examples/vmat_arc_dao.py` at its defaults: 150 iterations, 150 contraction calls, all one
transport, all deposit fold, while the histories per edge grew from 500 to 10 000 (102
changes) and the a-priori scale moved between 2**24 and 2**29 (59 changes, one or two bands).
The study's device loop on 1THA232 (pipeline settings: dose steps of 30k histories per
column, 1000 per edge; no MC segment-weight step first): 40 iterations at 8 deg from the
beam's-eye-view start, scale 2**2 throughout, and 40 at 4 deg from the
interpolated plan, scale 2**2 or 2**3 (4 changes): 80 calls, all one transport. No call in
either loop exceeded the guard at its a-priori scale, so none reran, and the remembered scale
was never used: these loops do not exercise it.

**Several devices** (partial; only `["cuda:0", "cpu"]` exists here; 1THA210, 8 deg, one
process, three alternating rounds): `["cuda:0"]` 0.039-0.044 s; `["cuda:0", "cpu"]`
0.107-0.111 s at four groups per device (the fixed count then in force), 0.107-0.120 s at 2
and 0.107-0.113 s at 8 (monkeypatched). Counted per device, the cpu launched only the set-up kernels
(`build_proposals`, `fold_coefficients`) and no transport: the GPU emptied the group queue
before the cpu shard took a group, and the values are the GPU-only call's bits. The mixed set
therefore times the cpu shard's set-up, not the group scheduling, and says nothing about two
identical GPUs.

**Group rule, 2026-11-13.** Measured at bc11dcc (four groups per device) with
`tests/perf/bench_multi_gpu_contraction.py`: synthetic stand-ins for the study cases, `large`
(7020 edges, 631 488 scoring voxels) and `small` (3060 edges, 126 960 voxels), analytic
water, no data files. Times are the best of 5 in seconds (best of 3 at 100 000 per edge on
the laptop); only ratios within a block compare.

*Four Tesla V100-SXM2-32GB* (Warp 1.19.0, driver 580.178.04, 1530 MHz, no throttling), G =
groups per device. Every deposit-fold call on 2 to 4 GPUs returned the 1-GPU call's bits
(values, sigma, books; 370 deposit-fold calls in all), and the devices' shares were even.

| problem, histories per edge | 1 GPU | 2 GPUs | 3 GPUs | 4 GPUs | dense, 1 GPU |
|---|---|---|---|---|---|
| large, 1000 | 0.139 | 0.082 (G=1, 2) | 0.067 (G=1, 2) | 0.064 (G=1, 2); 0.088 (G=4); 0.196 (G=8) | 1.60 |
| large, 10 000 | 1.509 | 0.682 (G=4) | 0.471 (G=4) | 0.361 (G=4); 0.376 (G=2) | 2.28 |
| large, 100 000 | 18.14 | 8.06 (G=8) | 5.40 (G=8) | 3.40 (G=8); 4.08 (G=4); 4.53 (G=2) | 13.52 |
| small, 1000 | 0.062 | 0.041 (G=1) | 0.036 (G=1) | 0.041 (G=1); 0.055 (G=2); 0.108 (G=4) | 0.161 |
| small, 10 000 | 0.571 | 0.296 (G=2) | 0.209 (G=2) | 0.170 (G=2) | 0.631 |
| small, 100 000 | 5.75 | 2.83 (G=8) | 1.91 (G=8) | 1.46 (G=8); 1.50 (G=2) | 5.40 |

At 1000 per edge the cost follows the number of groups, whatever the device count, and the
former default (G=4) ran `small` on four GPUs at 0.58 of the one-GPU speed. Each shard's
set-up takes 3 ms on one GPU and 7-8, 12-13 and 16-18 ms on two, three and four, so at 1000
per edge four GPUs gain 2.2x on `large` and three GPUs (1.70x) beat four (1.52x) on `small`.
That growth of the set-up with the device count is not explained and not addressed here.

*One RTX 4070 Laptop* (2505-2535 MHz under load, no throttling; a slow host state, about 15 %
above earlier sessions), explicit `beamlet_group_size`, relative to the engine's choice then
(one group; four and two groups at 100 000 per edge, from the book bound):

| problem, histories per edge | 2 groups | 4 | 8 | 16 | 32 | 64 | dense |
|---|---|---|---|---|---|---|---|
| large, 1000 (0.174 s) | 0.99 | 1.03 | 1.11 | 1.22 | 1.67 | 2.93 | 8.04 |
| large, 10 000 (1.675 s) | 1.01 | 0.98 | 0.95 | 0.97 | 0.98 | 1.01 | 1.67 |
| large, 100 000 (17.31 s) | - | 1.00 | 0.97 | 0.97 | 0.90 | 0.90 | 0.94 |
| small, 1000 (0.083 s) | 1.03 | 1.14 | 1.19 | 1.66 | 3.06 | 6.88 | 2.82 |
| small, 10 000 (0.678 s) | 0.97 | 1.01 | 1.03 | 1.11 | 1.12 | 1.19 | 1.20 |
| small, 100 000 (6.69 s) | 1.00 | 1.01 | 1.00 | 1.00 | 1.01 | 1.05 | 0.96 |

All deposit arms are bitwise equal. On `large` the fastest groups hold 4e6 to 9e6 histories
at 10 000 per edge and 1e7 to 2e7 at 100 000 on both machines, where the deposit fold in 32
groups (15.60 s) is also faster than the dense fold (16.20 s); `small` is flat. Hence one
group per device and a target of 1e7 histories a group. The rule itself has not been timed on
either machine, only the group sizes it produces, and nothing was measured on other problems
or cards: `fold_group_histories` is an engine parameter for that reason. On `small` at 100 000
per edge the dense fold stays 4 % faster at every group size, unexplained; left, since the
study runs at 1000 per edge.

**Cost of the review fixes, isolated 2026-11-13** (commit snapshots and variants, alternating
processes, paired per round). Nearly all of the 1.2-5.7 % is the octave-band commit: the band
read `si.fold_band[v]` per weighted deposit (2.8-3.5 ms per call on 1THA232 at 4 deg, 0.2-0.5
ms on 1THA210 at 8 deg; a variant that reads the band and ignores it is as slow) and a heavier
per-call set-up (0.35-0.6 ms on both). In the laptop's normal host state the gap is 2.1-3.3 %
on both cases; the cells near 5 % are the small case in its slow host state, where the
host-bound set-up grows. 0.5-1.4 ms on 1THA232 is not attributed. No other commit made a
measurable difference. Not changed.

**Open.** The per-device growth of the shard set-up. The group rule's default on other
problems and cards. The remembered scale under a source that
does exceed the guard at its a-priori scale (no measured loop did). The old code at the full
grid (not run; it was not in the first table either).

`fold="dense"` is the verification instrument (AGENTS.md 2.10), the unrounded fold the
deposit fold is pinned against, and the call's own fallback when the deposit fold cannot
keep its guarantee (see above); it is not a supported second configuration. For the record,
at the first head and one to four beamlets of millions of histories on a small grid it
measured up to ~8 % faster than the deposit fold. The default is the deposit fold because the
study cases, which are what it is for, are 2.4-8.1x faster with it (re-measured after the
review fixes; 2.8-8.3x at the first head, on other plan states).

**Not done, suggested.** Separate Warp structs for scoring and transport grids, so that the
transport `GridInfo` loses its inert fold fields (the band array among them).

## Scope: photon and electron beams, VHEE included, 2026-12-02

Maintainer decision, on the `vhee-integration` branch: pyRadMC is a photon and electron
engine. Electron beams, up to VHEE scanned pencil beams of roughly 50 to 250 MeV, are a
modality, not only a range-validation instrument. Hadron and ion beams stay out of scope.
The physics this needs was already in place as optional models (Bethe-Heitler
bremsstrahlung and pair sharing, Bhabha and in-flight annihilation, energy domains to
1 GeV). What the scope change adds is the beam side (electron Dij, electron spot sources,
air-gap transport) and the validation (Fano gates at VHEE energies, an external
benchmark). Until that benchmark passes, electron-beam results are uncertified research
output (AGENTS.md section 8).

## Fano cavity at VHEE energies, 2026-12-04

`tests/validation/test_fano_vhee.py` puts 50 and 200 MeV electrons through the Fano
oracle of the low-energy gates, field-free, on the `"auto"` path. No engine code changed.
Every number below is the mean of five independent seeds with the standard error of that
mean; CUDA, shared GPU, 2e7 to 4e7 histories per seed.

**The low-energy phantom does not scale, because photons never reach equilibrium.** Walls
and lateral margins are sized to the CSDA range (19.8 cm at 50 MeV, 49.6 cm at 200 MeV),
with coarse lateral voxels since the gap is laterally uniform. That puts the electrons in
equilibrium, but a fifth (50 MeV) to a half (200 MeV) of the energy is radiated, into
photons with a 60 cm mean free path: the dose per mass falls from the centre to 0.51 of
it at the faces at 50 MeV. The resulting residual is not symmetric about the gap,
because along directions that run through the gap a gap point sees less mass between
itself and the vacuum than a wall point does. A control phantom with the gap at wall density takes out the dome's
curvature, but not this. Measured at 50 MeV, the gap's ratio to its control moves by
+0.13 % (a tenth of the density) and +0.27 % (air density) when the lateral margin goes
from 20 to 40 cm. That is geometry, not transport.

**Test instrument: PCUT at the source energy.** With PCUT equal to the source energy no
photon is made. All radiative loss is charged to the continuous loss and deposited along
the track. That is a per-mass process, so Fano still holds, and nothing reaches farther
than an electron range. The phantom is then in full equilibrium: the control reads
1.0001 +- 0.0003 / 1.0011 +- 0.0002 (two seed sets) at 50 MeV and 1.0006 +- 0.0005 /
0.9997 +- 0.0003 at 200 MeV. This is an existing run argument at a test value, like ECUT
0.05 in the low-energy gates and PCUT 0.99 MeV in the positron cavity above; it is not an
engine instrument. It skips the photon side of the auto path, so a second gate runs full
physics against its control, with the geometry residual above added to its gate. A
photon-killing instrument would make the full-physics gate exact too. It was not needed
for a meaningful test, so it is not proposed.

**Finding: at VHEE every gap is thin, and the hinge's step-size residual appears in a 2 cm
gap.** At 1 MeV a 2 cm gap is within 0.4 % of Fano at every contrast; only a 0.2 cm gap
shows the step-length residual of the hinge at an interface (`test_fano_magnetic`,
gate 2). At VHEE the water-side substep may reach 4 to 10 g/cm² (a fifth of the range)
against a gap of 0.2 or 0.002 g/cm², so a 2 cm gap is in the thin regime. Photon-free gap-to-wall
ratio, 2 cm gap, 0.5 cm z voxels, shipped fraction 0.20:

| Energy | 10 MeV | 20 MeV | 50 MeV | 100 MeV | 200 MeV |
|---|---|---|---|---|---|
| a tenth of the density | -0.44 ± 0.07 % | -0.69 ± 0.04 % | -0.78 ± 0.03 % | -0.95 ± 0.01 % | -0.99 ± 0.05 % |
| air density | -0.67 ± 0.09 % | -1.15 ± 0.12 % | -1.21 ± 0.01 % | -1.40 ± 0.06 % | -1.52 ± 0.09 % |

The residual shrinks with the substep fraction, toward zero, at both ends of the range:

| Fraction | 0.20 | 0.10 | 0.05 | 0.02 | 0.01 |
|---|---|---|---|---|---|
| 50 MeV, a tenth | -0.78 % | -0.49 % | -0.26 % | -0.12 ± 0.06 % | |
| 50 MeV, air | -1.21 % | | -0.47 % | -0.25 ± 0.06 % | |
| 200 MeV, a tenth | -0.99 % | | -0.72 % | -0.35 ± 0.04 % | -0.19 ± 0.03 % |
| 200 MeV, air | -1.52 % | | -0.90 % | -0.50 ± 0.07 % | -0.30 ± 0.05 % |

With the z voxel at 0.25 / 0.5 / 1.0 cm (50 MeV, a tenth) it reads -0.71 / -0.78 /
-0.97 %; a 0.5 cm air gap reads like the 2 cm one (-1.21 %). The deficit is uniform
across the gap, and the walls next to it show no matching excess. A second set of five
seeds reproduces every gated number within its error. No residual was found that does
not shrink with the substep, so no transport bias at VHEE is claimed. What this does
mean is that at VHEE energies a cavity of any clinical thickness (sinus, airway, lung) is
in the regime where the shipped fraction leaves a deficit of order 1 % per mass in the
light medium (measured at a tenth and a thousandth of water's density only). Changing the fraction needs the realistic-geometry measurement of AGENTS.md
section 8 and is not made here.

**Full physics** (photons, pairs and positrons transported, the gap's ratio over its
control's): -0.46 / -1.17 % at 50 MeV and -0.49 / -1.19 % at 200 MeV (a tenth / air). This
is less than photon-free, since part of the dose comes from photon-generated electrons.

**Gates.** Photon-free at 0.20: 1.5 % at a tenth of the density and 2 % at air density
(worst measured -0.99 and -1.52 %, margins of 10 and 5 standard errors). Photon-free at
0.02: 0.75 % (worst -0.50 +- 0.07 %). Full physics over its control: 1.5 / 2 %. Controls:
0.3 % photon-free, 0.5 % with photons (measured +0.18 % and +0.03 %). Each case is gated
on the mean of five seeds, never on one run.

**Statistics.** For these ROIs (the whole gap, and 2 cm of wall of the same lateral
extent) the in-run quadrature sigma is not an underestimate: the seed spread is 0.2 to
1.7 times it. The gate still uses the seed spread. The low-energy gates' 2-3x
underestimate (AGENTS.md section 8) is therefore not a general property of the quadrature,
and its cause is still not established.

**Cost.** At 50 MeV, 2e7 histories take about 8 s on the A6000 (a 1 MeV-style budget
of 1e8 histories is under a minute). GPU utilization read 4-9 % during these runs,
which points at the host pre-sampling of the per-mass source as the limit (not
profiled). At 200 MeV, 2e7 histories take 9 to 20 s, and 30 s at fraction 0.01. The
module runs about 20 minutes.

**The default queue overflowed at 200 MeV.** The Warp engine's former fixed
`queue_factor=16` raised `particle queue overflow` on the 200 MeV per-mass source: about
16.7 queued secondaries per chunk history. It raised, so nothing was lost silently, and
the test passed `queue_factor=64`. Fixed the same day by sizing the queues from the
run's energy (next section); the gates now run on the default engine.

## Substep fraction at VHEE energies, 2026-12-04 (awaiting the maintainer's decision)

The question left open above: should the GS substep fraction (0.20) be shortened at
50 to 250 MeV? Measured on the shared RTX A6000, CUDA, `"auto"` physics, shipped ECUT and
PCUT; nothing in `pyradmc/` changed. Scripts and raw results are local (`local_step/`).

**Outcome of the repeat with the fixed tables (2026-12-07, end of this section): keep
0.20.** Fractions 0.20 to 0.02 still agree within 0.03 % of the maximum in the regions;
below 0.02 the dose now moves by 0.05 to 0.25 % in the regions (was up to 0.6 %) and up
to 0.7 % at single central-axis voxels (was 2.5 %), still not monotonically, and at
100 MeV and at a bone entrance for reasons outside the GS tables.

**Recommendation as of 2026-12-04: keep 0.20. Fix the Goudsmit-Saunderson table at VHEE screening
first (below), then repeat the realistic part of this study.** In voxels of 2.5 mm the
fraction does not limit a VHEE electron's substep; the voxel face does. Fractions 0.20
and 0.02 give region doses within 0.03 % of the maximum (0.1 % on the central axis),
and 0.02 costs 1.7 to 2.3 times the run time. Below 0.02 the dose moves by 0.5 to 2.5 %
of the maximum, without converging. That movement comes from a defect in the GS tables,
not from the step.

**Fano at lung density** (photon-free, the instrument and fixture of
`test_fano_vhee.py`: walls of one CSDA range, lateral voxels 4 cm at 50 MeV and 12 cm at
200 MeV, 0.5 cm in z; gap / adjacent walls − 1, in %, mean of five seeds ± standard
error):

| Energy, gap | Gap density | 0.20 | 0.10 | 0.05 | 0.02 | 0.01 |
|---|---|---|---|---|---|---|
| 50 MeV, 2 cm | 0.26 | −0.55 ± 0.02 | −0.33 ± 0.04 | −0.15 ± 0.05 | −0.00 ± 0.04 | +0.05 ± 0.03 |
| 50 MeV, 2 cm | 0.10 | −0.80 ± 0.04 | −0.49 ± 0.03 | −0.31 ± 0.02 | −0.12 ± 0.06 | −0.05 ± 0.04 |
| 50 MeV, 5 cm | 0.26 | −0.57 ± 0.02 | −0.37 ± 0.05 | −0.18 ± 0.05 | −0.09 ± 0.05 | +0.02 ± 0.04 |
| 50 MeV, 5 cm | 0.10 | −0.84 ± 0.03 | −0.58 ± 0.01 | −0.31 ± 0.04 | −0.08 ± 0.03 | +0.05 ± 0.02 |
| 200 MeV, 2 cm | 0.26 | −0.73 ± 0.05 | −0.64 ± 0.08 | −0.48 ± 0.07 | −0.19 ± 0.07 | −0.07 ± 0.07 |
| 200 MeV, 2 cm | 0.10 | −0.99 ± 0.05 | −0.84 ± 0.04 | −0.72 ± 0.03 | −0.35 ± 0.04 | −0.19 ± 0.03 |
| 200 MeV, 5 cm | 0.26 | −0.80 ± 0.04 | −0.67 ± 0.06 | −0.48 ± 0.04 | −0.28 ± 0.05 | −0.11 ± 0.04 |
| 200 MeV, 5 cm | 0.10 | −1.09 ± 0.02 | −0.97 ± 0.04 | −0.70 ± 0.02 | −0.36 ± 0.02 | −0.17 ± 0.03 |

Lung density gives about two thirds of the residual at a tenth of water's density. The
5 cm gap reads like the 2 cm gap. In every row the residual shrinks toward zero as the
fraction shrinks.

**The residual belongs to the fixture's long substeps, not to VHEE stepping in a
clinical grid.** With lateral voxels of 4 to 12 cm, an electron running nearly parallel
to the gap takes a substep of up to a fifth of its range. In cubic voxels the face caps
every substep at about the voxel diagonal. The same cavity with cubic voxels (gap 20 cm
wide, or 40 cm at 200 MeV and 0.5 cm, where eight seeds were run; % as above):

| Energy, cubic voxel | 0.26 at 0.20 | 0.26 at 0.02 | 0.10 at 0.20 | 0.10 at 0.02 | 0.001 at 0.20 | 0.001 at 0.02 |
|---|---|---|---|---|---|---|
| 50 MeV, 0.25 cm | −0.16 ± 0.06 | −0.07 ± 0.05 | −0.21 ± 0.08 | −0.08 ± 0.04 | −0.26 ± 0.07 | −0.16 ± 0.06 |
| 50 MeV, 0.5 cm | −0.27 ± 0.05 | −0.03 ± 0.03 | −0.43 ± 0.06 | −0.21 ± 0.05 | −0.60 ± 0.07 | −0.34 ± 0.05 |
| 50 MeV, 1.0 cm | −0.61 ± 0.04 | +0.04 ± 0.04 | −0.65 ± 0.06 | +0.04 ± 0.03 | −1.01 ± 0.13 | −0.07 ± 0.06 |
| 100 MeV, 0.25 cm | −0.23 ± 0.09 | −0.18 ± 0.09 | −0.32 ± 0.08 | −0.18 ± 0.06 | | |
| 200 MeV, 0.5 cm | −0.31 ± 0.06 | −0.22 ± 0.06 | −0.58 ± 0.08 | −0.41 ± 0.07 | | |
| 200 MeV, 1.0 cm | −0.82 ± 0.13 | −0.56 ± 0.08 | −0.57 ± 0.07 | −0.25 ± 0.07 | −1.30 ± 0.28 | −0.59 ± 0.15 |

The residual follows the voxel size: −0.2 to −0.3 % at 2.5 mm and lung density. In
fine voxels it hardly responds to the fraction, because the face, not the fraction,
already limits the substep. The fraction matters only where 0.20 times the range
exceeds the voxel. Above about 30 MeV in water at 2.5 mm, that holds for every
fraction down to 0.02. The fine-voxel cavities have fewer histories in the gap, so their
seed scatter is larger (walls agree within 0.2 to 1.7 %).

**Realistic geometry.** Tabulated EPICS media (compiled to 210 MeV), 2.5 mm voxels, 1e7
histories per run, eight seeds per fraction. Two kinds of beam: a 3 x 3 cm field (7 x 7
parallel Gaussian spots, pitch 0.5 cm, sigma 3 mm) and a single sigma-3 mm spot. Three
phantoms:

- a slab phantom, 12 x 12 x 30 cm: water, then cortical bone at 3 to 5 cm, then lung of
  density 0.26 at 8 to 18 cm;
- the validation tier's synthetic thorax (`thorax_hu`) at 2.5 mm, with the field through
  one lung;
- the same thorax, with the field through the sternum and the spine.

Regions are taken in the beam core: lung more than 1 cm from an edge, 0.5 cm either side
of a lung or bone interface, bone, other soft tissue, and the central-axis depth dose
(1 x 1 cm). Every difference is seed-paired: same seed, other fraction. Paired, the
errors are 3 to 10 times smaller than for independent arms, because the source sampling
is shared. Differences are given as a % of D_max of the reference's depth dose, ±
standard error. The chi-squared statistic is over 0.5 cm blocks, with the seeds as
batches; the null is 1.

| Case, comparison | lung | lung at interface | tissue at lung | bone | tissue at bone | CAX, largest | blocks chi2/null |
|---|---|---|---|---|---|---|---|
| slab field 100 MeV, 0.20 vs 0.02 | +0.03 ± 0.00 | +0.03 ± 0.01 | +0.02 ± 0.00 | +0.01 ± 0.00 | +0.01 ± 0.00 | +0.09 ± 0.03 | 1.3 |
| slab field 100 MeV, 0.20 vs 0.01 | +0.26 ± 0.01 | +0.21 ± 0.01 | +0.20 ± 0.00 | +0.02 ± 0.00 | +0.02 ± 0.00 | +0.51 ± 0.04 | 7.8 |
| slab field 100 MeV, 0.20 vs 0.005 | +0.59 ± 0.01 | +0.52 ± 0.01 | +0.51 ± 0.01 | +0.03 ± 0.00 | +0.03 ± 0.01 | +1.29 ± 0.02 | 42 |
| slab field 200 MeV, 0.20 vs 0.02 | +0.02 ± 0.00 | +0.01 ± 0.00 | +0.02 ± 0.00 | +0.01 ± 0.00 | +0.00 ± 0.00 | +0.09 ± 0.01 | 1.3 |
| slab field 200 MeV, 0.20 vs 0.01 | +0.09 ± 0.01 | +0.07 ± 0.01 | +0.07 ± 0.00 | +0.01 ± 0.00 | +0.00 ± 0.01 | +0.20 ± 0.05 | 1.7 |
| slab field 200 MeV, 0.20 vs 0.005 | +0.21 ± 0.01 | +0.11 ± 0.01 | +0.08 ± 0.01 | +0.02 ± 0.01 | +0.01 ± 0.01 | +0.91 ± 0.04 | 74 |
| slab spot 100 MeV, 0.20 vs 0.01 | +0.18 ± 0.00 | +0.21 ± 0.00 | +0.21 ± 0.00 | +0.03 ± 0.00 | +0.05 ± 0.00 | +0.34 ± 0.01 | 115 |
| slab spot 200 MeV, 0.20 vs 0.01 | +0.07 ± 0.01 | +0.07 ± 0.01 | +0.07 ± 0.01 | +0.03 ± 0.00 | +0.03 ± 0.00 | +0.11 ± 0.01 | 14 |
| thorax lung field 100 MeV, 0.20 vs 0.01 | +0.02 ± 0.00 | +0.03 ± 0.00 | +0.02 ± 0.00 | | | −0.24 ± 0.13 | 1.3 |
| thorax lung field 200 MeV, 0.20 vs 0.01 | +0.01 ± 0.00 | +0.02 ± 0.00 | +0.02 ± 0.00 | | | −0.09 ± 0.08 | 1.3 |
| thorax mid field 100 MeV, 0.20 vs 0.02 | | | | +0.02 ± 0.00 | +0.01 ± 0.00 | −0.13 ± 0.11 | 1.3 |
| thorax mid field 100 MeV, 0.20 vs 0.01 | | | | +0.16 ± 0.01 | +0.11 ± 0.01 | +0.39 ± 0.12 | 2.5 |
| thorax mid field 100 MeV, 0.20 vs 0.005 | | | | +0.55 ± 0.02 | +0.38 ± 0.01 | +1.43 ± 0.15 | 12 |
| thorax mid field 200 MeV, 0.20 vs 0.01 | | | | +0.05 ± 0.00 | +0.03 ± 0.00 | +0.22 ± 0.09 | 1.7 |

Fractions 0.20, 0.10, 0.05 and 0.02 agree with one another within 0.03 % of D_max in
the region means and 0.1 % on the central axis. Those differences are resolved
(paired), but they are a tenth of what follows. The large difference appears only below
0.02, the first fraction that shortens a primary's substep below the 2.5 mm face. In the
slab it enters through the bone, where a substep of 0.01 of the range is 0.19 cm at
100 MeV. Without the bone, the slab reads +0.09 % in lung at 0.01; without the lung, it
still reads +0.50 % on the central axis. Total deposited energy agrees within 0.05 %.
What moves is the lateral spread: at 0.01 and below the core loses dose to the
penumbra.

**There is no converged reference.** From 0.005 to 0.0025 the dose moves again: +1.29 %
of D_max on the axis at 100 MeV, and −2.55 % at 200 MeV, which is the opposite sign. The
lateral rms of the 200 MeV slab field at 18 to 25 cm grows steadily: 1.5290, 1.5313,
1.5354 and 1.5399 cm (± 0.0001) at 0.20, 0.01, 0.005 and 0.0025.

**Cause: the GS deflection table is wrong at VHEE screening.** A 200 MeV pencil beam
crossed 3 cm of water and 30 cm of drift. In the lateral variance of the scored energy,
f ≥ 0.02 gave 0.436 cm² and 0.005 / 0.0025 gave 0.372 / 0.259. The reference loop gave
the same (0.438, 0.380, 0.272): the defect is in the shared data, not in the Warp port.
A host test isolates the table: compose GS deflections (`sample_gs_cos_theta`) over
those 3 cm and compare with direct single-scattering composition. The truth is a
windowed variance of 0.357 ± 0.005 cm². Steps of 3.0 and 0.5 cm reproduce it (0.354,
0.351); steps of 0.25 and 0.125 cm give 0.286 and 0.223. The node construction explains
it. A node with Lambda ≥ `_SERIES_MIN_LAMBDA` (300) is reconstructed from the Legendre
series, truncated at `_MOMENT_L_MAX` = 1024 orders. At 200 MeV the screening parameter
is 4.7e-10, a thousand times below 6 MeV. Lambda of 300 to 2600 is then a deflection of
<θ²> 1e-5 to 1e-4, and 1024 orders do not resolve it: the damping at l = 1024 is still
about 0.2. The reconstructed <1 − cos> is 2030, 567 and 43 times the exact value at
<θ²> 1.2e-5, 2e-5 and 4e-5. Normalizing the table to the exact first moment then
collapses the core. A sampled deflection's median θ² is 0.0006 of the requested <θ²>,
where about 0.3 is resolved. The moments themselves are correct (checked against direct
quadrature); the truncation is the fault. At Lambda = 520 the median scaled deflection
is 0.41 / 0.35 / 0.32 / 0.096 / 0.0005 at 6 / 20 / 50 / 100 / 200 MeV. The onset is
between 50 and 100 MeV, so the clinical range is not affected. Pinned as a strict xfail in
`tests/unit/test_gs_vhee_table.py`.

This affects the shipped default, not only short steps. At 2.5 mm voxels a
face-limited substep at 200 MeV has <θ²> ≈ 8e-5 in water and 2e-5 in lung, both inside
the band. The VHEE lateral spread at the shipped fraction therefore depends on voxel
size through this defect. The Fano numbers above are unaffected: the GS law is keyed on
the mass path, so it obeys Fano whatever its shape.

Two test-side prototypes of a fix, both on a local cache directory (the cache key
includes both constants):

- **More orders** (`_MOMENT_L_MAX` = 8192, converged against 16384) removes the
  collapse: the node means are 0.95 to 0.99. The composed spread then comes out
  *high*, 0.440 and 0.456 at 0.25 and 0.125 cm steps against 0.357. Warp shows the same
  trend: 0.464, 0.534 and 0.583 at 0.02, 0.005 and 0.0025.
- **Composition up to Lambda 1e5** fails differently. The doubling construction loses
  the tail above Lambda of about a thousand: node means of 0.68 to 0.91.

So the fix is a construction change. Two candidates are the order chosen from
`exp(-Lambda G_l)` together with the tail's representation in the 512 bin averages, or a
Molière-type law at small eta. It is a physics-data decision for the maintainer, with
its own failing test. It is not attempted here.

**Cost** (one process, seven interleaved rounds with the order rotated, 2e6 histories,
the 3 x 3 cm field; median time ratio to 0.20 within a round [interquartile range]; a
second engine at 0.20 is the null):

| Case | 0.10 | 0.05 | 0.02 | 0.01 | null | mass cap 0.5 | zone 0.5 cm / 0.1 g/cm² |
|---|---|---|---|---|---|---|---|
| slab, 100 MeV | 1.11 [1.10, 1.12] | 1.39 [1.37, 1.39] | 2.25 [2.23, 2.28] | 3.71 [3.66, 3.72] | 1.01 [1.00, 1.01] | 1.00 [0.99, 1.01] | 1.07 [1.06, 1.08] |
| slab, 200 MeV | 1.11 [1.10, 1.12] | 1.38 [1.36, 1.39] | 2.27 [2.25, 2.29] | 3.72 [3.69, 3.76] | 1.01 [1.00, 1.01] | 1.00 [1.00, 1.01] | 1.06 [1.05, 1.06] |
| thorax lung, 100 MeV | 1.03 [1.03, 1.04] | 1.21 [1.17, 1.21] | 1.74 [1.69, 1.76] | 2.68 [2.59, 2.71] | 0.99 [0.98, 1.02] | 0.99 [0.98, 1.01] | 1.02 [1.01, 1.05] |
| thorax lung, 200 MeV | 1.04 [1.03, 1.05] | 1.19 [1.16, 1.22] | 1.70 [1.68, 1.73] | 2.61 [2.57, 2.65] | 0.98 [0.97, 1.01] | 0.99 [0.98, 1.00] | 1.02 [1.01, 1.02] |

The shorter fractions cost run time even though they leave the primaries' substeps
alone at 2.5 mm: they shorten the secondaries' substeps. The two options were emulated
on the data side, so their ratios count the extra substeps only. A real implementation
adds its own per-substep work, which AGENTS.md section 8 says must be measured on CUDA.

**Options beyond a global fraction.** Each was emulated without touching the engine.
Warp sizes a substep from the `csda_range` table and reads that table nowhere else
outside the AirGap's analytic crossing, so the emulations edit that table:

- *Capping it at L / f* gives `s = min(f R, L) / rho`. That is a mass-length cap of L
  g/cm², and also exactly the energy-dependent fraction `min(f, L / R(E))`, so the two
  options are one.
- *A boundary-approach limit* was emulated by relabelling the voxels near a density
  change to a spare material row. The row is a byte copy of the original in every table
  (cross-section, Bethe-Heitler, positron, pair screening), but its csda row is capped.
  With no cap the relabelled run is byte-identical to the plain one, on the photon-free
  Fano and on the full-physics slab.

Coarse Fano fixture at 0.20 (% as above; the base value is in the lung table):

| Case | base | cap 1.0 g/cm² | cap 0.5 g/cm² | zone 1 cm, cap 0.25 g/cm² |
|---|---|---|---|---|
| 50 MeV, 0.26 | −0.55 | −0.26 ± 0.04 | −0.10 ± 0.05 | −0.26 ± 0.05 |
| 50 MeV, 0.10 | −0.80 | −0.58 ± 0.03 | −0.23 ± 0.05 | −0.39 ± 0.02 |
| 200 MeV, 0.26 | −0.73 | −0.35 ± 0.05 | −0.18 ± 0.07 | −0.48 ± 0.07 |
| 200 MeV, 0.10 | −0.99 | −0.57 ± 0.02 | −0.22 ± 0.05 | −0.51 ± 0.05 |

In the 0.25 cm cubic cavity at 50 MeV, a 0.5 cm zone capped at 0.1 g/cm² moves −0.16 to
−0.08 ± 0.04 (lung density) and −0.21 to −0.14 ± 0.06 (a tenth). That is within about
one standard error.

- **Mass cap, equivalently an energy-dependent fraction.** At 0.5 g/cm² it gives in the
  coarse fixture what a global 0.02 gives, at no measurable cost. It binds only where
  0.20 times the range exceeds L and the face is farther than L / rho, so in 2.5 mm
  voxels it changes nothing in water or lung. It is a one-line `min` against a constant
  in both loops; no `wp.static` branch is needed. It would change clinical results only
  in coarse grids (electrons above about 5 MeV, voxels above about 5 mm), and it is
  accuracy-defining: it would need the clinical gates and a timing of the default path
  on CUDA.
- **Boundary-approach limit (the PRESTA-II / EGSnrc skin-depth idea).** It targets the
  interface, but a 1 cm zone helps only half as much as the global cap in the coarse
  fixture, because long substeps that start outside the zone still hinge across. In
  fine voxels the gain is within noise. Cost was +2 to +7 % from substeps alone. It is
  the most invasive option: a per-voxel distance-to-interface map (world data, like
  the exterior-air map), an argument on both kernels (kept off `Tables`, section 8), a
  lookup per substep, and the same in the reference loop. Clinical photon and electron
  results would move wherever the zone binds.
- **A global fraction change** buys nothing measurable in 2.5 mm voxels between 0.20 and
  0.02. It costs 1.7 to 2.3 times the run time, and at 0.01 and below it runs into the GS
  defect.

**Trade-off in one sentence.** Keeping 0.20 leaves a Fano deficit in the light medium of
0.2 to 0.3 % at clinical voxel sizes (about 1 % only in coarse grids), against 1.7 to
3.7 times the run time for a shorter step whose dose cannot yet be called more accurate,
because the GS tables are not step-consistent at VHEE.

**Repeat with the fixed tables, 2026-12-07.** Same phantoms, beams and regions, 2.5 mm,
tabulated EPICS media compiled to 210 MeV, `"auto"` physics, CUDA, 1e7 histories per run,
eight seeds per fraction, fractions 0.20 / 0.10 / 0.05 / 0.02 / 0.01 / 0.005; seed-paired
differences in % of the reference's central-axis maximum ± standard error, against
0.02 (the plateau) and against 0.005 (the finest). Regions are in the beam core (|x|,
|y| < 1 cm for the field, 0.5 cm for the spot); "CAX, largest" is the depth of the
1 x 1 cm central-axis dose with the largest mean difference (a maximum over depths, so
biased upward); the block chi-squared is over 0.5 cm blocks above a tenth of the
maximum, seeds as batches, normalized to its null `(n-1)/(n-3)`.

| Case, comparison | lung | lung at interface | tissue at lung | bone | tissue at bone | CAX, largest | chi2/null |
|---|---|---|---|---|---|---|---|
| slab field 100 MeV, 0.20 vs 0.02 | +0.02 ± 0.00 | +0.01 ± 0.01 | +0.00 ± 0.00 | +0.01 ± 0.00 | −0.01 ± 0.00 | +0.08 ± 0.03 | 1.2 |
| slab field 100 MeV, 0.01 vs 0.02 | −0.10 ± 0.01 | −0.06 ± 0.01 | −0.07 ± 0.01 | −0.01 ± 0.00 | −0.02 ± 0.01 | −0.23 ± 0.03 | 1.7 |
| slab field 100 MeV, 0.005 vs 0.02 | +0.13 ± 0.01 | +0.08 ± 0.02 | +0.06 ± 0.02 | +0.00 ± 0.01 | −0.02 ± 0.01 | +0.29 ± 0.05 | 3.8 |
| slab field 200 MeV, 0.20 vs 0.02 | +0.03 ± 0.00 | +0.02 ± 0.01 | +0.02 ± 0.01 | +0.01 ± 0.00 | +0.00 ± 0.00 | +0.10 ± 0.02 | 1.3 |
| slab field 200 MeV, 0.01 vs 0.02 | −0.03 ± 0.01 | −0.02 ± 0.01 | −0.02 ± 0.01 | −0.00 ± 0.00 | −0.01 ± 0.01 | −0.14 ± 0.04 | 1.0 |
| slab field 200 MeV, 0.005 vs 0.02 | −0.08 ± 0.01 | −0.05 ± 0.02 | −0.05 ± 0.01 | −0.01 ± 0.01 | −0.02 ± 0.01 | −0.14 ± 0.05 | 1.1 |
| slab spot 100 MeV, 0.20 vs 0.02 | +0.01 ± 0.00 | +0.01 ± 0.00 | +0.01 ± 0.00 | +0.02 ± 0.00 | +0.02 ± 0.00 | +0.03 ± 0.01 | 3.1 |
| slab spot 100 MeV, 0.01 vs 0.02 | −0.06 ± 0.01 | −0.07 ± 0.01 | −0.07 ± 0.00 | −0.02 ± 0.00 | −0.01 ± 0.00 | −0.12 ± 0.01 | 7.9 |
| slab spot 100 MeV, 0.005 vs 0.02 | +0.02 ± 0.01 | +0.04 ± 0.01 | +0.05 ± 0.01 | −0.02 ± 0.00 | +0.02 ± 0.01 | +0.12 ± 0.01 | 6.3 |
| slab spot 200 MeV, 0.20 vs 0.02 | +0.01 ± 0.00 | +0.01 ± 0.00 | +0.01 ± 0.00 | +0.01 ± 0.00 | +0.01 ± 0.00 | +0.02 ± 0.01 | 2.5 |
| slab spot 200 MeV, 0.01 vs 0.02 | −0.01 ± 0.01 | −0.02 ± 0.01 | −0.01 ± 0.01 | −0.01 ± 0.00 | −0.02 ± 0.00 | −0.05 ± 0.01 | 1.3 |
| slab spot 200 MeV, 0.005 vs 0.02 | −0.05 ± 0.01 | −0.06 ± 0.01 | −0.05 ± 0.01 | −0.03 ± 0.00 | −0.05 ± 0.00 | −0.09 ± 0.01 | 3.4 |
| thorax lung field 100 MeV, 0.20 vs 0.02 | +0.01 ± 0.00 | +0.03 ± 0.00 | +0.02 ± 0.01 | | | −0.19 ± 0.17 | 1.3 |
| thorax lung field 100 MeV, 0.005 vs 0.02 | −0.01 ± 0.00 | −0.03 ± 0.01 | −0.03 ± 0.01 | | | −0.36 ± 0.11 | 1.0 |
| thorax lung field 200 MeV, 0.20 vs 0.02 | +0.01 ± 0.00 | +0.02 ± 0.00 | +0.02 ± 0.00 | | | +0.20 ± 0.10 | 1.2 |
| thorax lung field 200 MeV, 0.005 vs 0.02 | −0.01 ± 0.00 | −0.01 ± 0.00 | +0.00 ± 0.00 | | | +0.21 ± 0.13 | 1.1 |
| thorax mid field 100 MeV, 0.20 vs 0.02 | | | | +0.03 ± 0.01 | +0.00 ± 0.00 | −0.19 ± 0.15 | 1.2 |
| thorax mid field 100 MeV, 0.01 vs 0.02 | | | | −0.04 ± 0.02 | −0.04 ± 0.02 | +0.17 ± 0.04 | 1.3 |
| thorax mid field 100 MeV, 0.005 vs 0.02 | | | | +0.22 ± 0.02 | +0.15 ± 0.01 | +0.60 ± 0.15 | 3.4 |
| thorax mid field 200 MeV, 0.20 vs 0.02 | | | | +0.01 ± 0.00 | +0.00 ± 0.00 | −0.19 ± 0.09 | 1.2 |
| thorax mid field 200 MeV, 0.01 vs 0.02 | | | | −0.03 ± 0.00 | −0.02 ± 0.00 | −0.29 ± 0.07 | 1.1 |
| thorax mid field 200 MeV, 0.005 vs 0.02 | | | | −0.07 ± 0.01 | +0.00 ± 0.00 | −0.69 ± 0.01 | 13.3 |

Against 0.005, 0.20 reads −0.11 / −0.07 / −0.05 % (slab field 100 MeV, lung / interface /
tissue at lung), +0.11 / +0.07 / +0.06 % (200 MeV), −0.19 / −0.14 % in and next to the
sternum and spine at 100 MeV, +0.08 % at 200 MeV, and within 0.06 % in the thorax lung
field; on the axis up to −0.27 % (slab, 100 MeV) and +0.71 % (the first sternum voxel at
z = 3.12 cm, 200 MeV, ± 0.01, the same for every fraction from 0.20 to 0.01).

Findings:

- **The plateau holds.** 0.20, 0.10, 0.05 and 0.02 agree within 0.03 % of the maximum in
  every region, as before the fix, with block chi-squared near its null except the
  single-spot slab (2.5 to 3.1), where the paired errors are smallest.
- **Below 0.02 the dose moves five to ten times less than before, but it does not
  converge.** 0.01 and 0.005 move the regions by 0.05 to 0.25 % (before: 0.2 to 0.6 %,
  2.5 % on the axis), with opposite signs at 100 MeV in the slab (−0.10 then +0.13 % in
  lung). The first fraction to shorten a primary's substep below the 2.5 mm face is 0.005
  at 100 MeV (0.005 of the range is about 0.2 cm in water) and 0.01 in bone.
- **What is left at 200 MeV is the legacy composition nodes; at 100 MeV and at the bone
  entrance it is not the GS tables.** An experiment (not shipped) built the clinical-
  screening composition nodes (`eta` < 1e-6, `Lambda` < 300; secondaries and slowed
  electrons) in the planar form too, eight seeds, fractions 0.20 / 0.02 / 0.01 / 0.005.
  The 200 MeV slab field then converges: 0.01 and 0.005 against 0.02 within 0.01 % in
  every region (from −0.03 and −0.08 %), axis within its noise. The 100 MeV slab field
  does not change (0.005 against 0.02: +0.23 % in lung), nor does the −0.69 % at the
  first sternum voxel at 200 MeV and 0.005. Those follow the substep length near an
  interface, where the hinge and the face crossing have step-size behaviour of their
  own (the entrance-layer deficit of the Warp loop, recorded with the GS fix, is a
  candidate not investigated; since found to act only while a particle's range is in
  the top bin of the inverse-range table, about the first 0.7 % of its energy, so
  unlikely to reach an interface at depth: "Entrance layers of an electron beam on
  Warp, 2026-12-07").
- **Recommendation: keep 0.20.** 0.02 costs 1.7 to 2.3 times the run time (cost table
  above) and buys at most 0.03 % of the maximum; nothing below 0.02 is a converged
  reference yet. The GS tables no longer limit that question; the boundary handling and,
  at the 0.1 % level, the clinical composition nodes do.

## Goudsmit-Saunderson tables at VHEE screening, 2026-12-07

The fix the previous section asked for, approved by the maintainer on 2026-12-07.
Scripts and raw results are local (`local_gs/`).

**Decision: nodes whose 1024-order series is not converged are built in the planar
form, and their widest bin is sampled from a truncated Rutherford law. Every other
node is unchanged bit for bit.** `uses_planar_construction` decides per node: the
series' last coefficient `exp(-Lambda G_1024) - e^-Lambda` against the series cutoff
1e-12, tested at `max(Lambda, 300)`. Every node with screening below `eta` = 2.46e-8
qualifies for short enough steps (water above 27 MeV; adipose above 25 MeV, cortical
bone above 33 MeV), so no node a clinical electron keys is affected; the window reaches
`eta` 1.9e-11 at 1 GeV. The grid cache is at version 2 (rows carry the widest-bin
parameter, the planar constants are in the key); version-1 files are no longer read
and stay on disk.

**Diagnosis: four error sources in the series nodes, one of them dominant, and a fifth
below `Lambda` 300.** Water at 200 MeV, `eta` 4.69e-10, unless stated.

1. *The moments are right.* The quadrature `G_l` against the closed form
   `1 - l (Q_{l-1}(z) - z Q_l(z))`, `z = 1 + 2 eta` (Legendre functions of the second
   kind, 60-digit decimal recurrence): within 2e-9 relative for every `l` up to 16 384
   and `eta` from 4.5e-7 to 1.9e-11. `Lambda delta G` is below 1e-4 at every node.
2. *Truncation is the collapse.* The damping at the last order, `exp(-Lambda G_1024)`,
   is 0.3 / 0.15 / 0.02 / 2e-5 at `Lambda` 310 / 520 / 1040 / 3000 (100 MeV: 0.02 /
   2e-3 / 4e-6 at 310 / 520 / 1040; 50 MeV: 1e-5 at 310; 1 GeV: 0.5 to 0.9). The
   truncated series has a spurious wide tail: the reconstructed `<1 - cos>` is 553 times
   exact at `Lambda` 520. At 4096 orders the node is converged and its quantiles match
   explicit composition of single scatters within that oracle's noise (median scaled
   deflection 0.2752 against 0.2756).
3. *The reconstruction loses the extreme tail.* The 4096-point CDF grid in `1 - mu`
   from 1e-12 is adequate (the CDF's own first moment is exact to 1e-5), but the 2^19
   midpoint quantiles cannot represent the tail beyond the `2^-19` quantile: 3.0 % of
   `<1 - cos>` is lost at `Lambda` 520, 0.05 to 0.1 % where the legacy series is
   converged at VHEE.
4. *The normalization turns any first-moment error into a core-width error.* 553
   times too much `<1 - cos>` in a spurious tail becomes a core 553 times too narrow:
   median scaled deflection 0.0005 against 0.275. The brief's table of medians, with
   the fix (`Lambda` 100, 310, 520, 1040, 3000): 6 MeV 0.350 / 0.384 / 0.415 / 0.456 /
   0.519 (unchanged); 50 MeV 0.243 / 0.295 / 0.318 / 0.349 / 0.395; 100 MeV 0.225 /
   0.274 / 0.295 / 0.324 / 0.367; 200 MeV 0.210 / 0.255 / 0.275 / 0.302 / 0.342; 1 GeV
   0.182 / 0.220 / 0.238 / 0.261 / 0.296. The resolved median falls with `eta` because
   the single-scattering tail carries a larger share of `<1 - cos>`: a share
   `2 / (ln(1/eta) - 1)` per e-fold of angle, 15 % at 6 MeV and 10 % at 200 MeV.
5. *Below 300 the composition loses the tail.* Self-convolution replicates each base
   scatter `2^k` times, so the tail is sampled from only `2^19 Lambda_0` scatters: the
   raw first moment is 0.54 to 0.62 of exact at 200 MeV, and the normalized core too
   wide (median 0.340 against 0.210 at `Lambda` 100). **The "dip" at 50 MeV and
   `Lambda` 310 in the brief is this, not the onset of the series defect:** the series
   there is right (0.294 against 0.295); the composition value at `Lambda` 100 is high
   (0.340 against 0.243).

**Why 8192 orders overshot: the widest bin.** With 8192 orders the series nodes are
converged (item 2) and only 3 % off in the mean (item 3), yet composing 0.125 cm steps
over 3 cm gave a wide-window variance 21 % high and a 99th percentile of `theta^2`
1.9 times the truth. The cause is the table format. Its 512 equal-probability atoms put
everything beyond the `1 - 1/512` quantile into one atom at that bin's mean, and at
VHEE screening that bin holds about 40 % of `<1 - cos>` (four e-folds of tail at 10 %
each). Per step it is a kick of fixed size with probability 1/512; composed over many
short steps those kicks add up like diffusion, so the composed core widens, while the
true tail stays rare and wide. Exact nodes (the planar construction below) with an
atom there reproduce the overshoot: windowed variance (|x| < 3 cm) 0.407 against
0.339 cm² at 0.125 cm, median `theta^2` 39 % high at 0.01 cm. With the widest bin
sampled from its truncated Rutherford law every step agrees (table below).

**The planar construction.** Each screened-Rutherford scatter is represented by its
chord `v = 2 sin(theta/2)`, for which `1 - mu = v^2/2` exactly and the law is exactly
the planar `(1/pi)(1 + x^2)^-2` with `x = v / (2 sqrt(eta))` up to 180 degrees. Adding
the chords in one tangent plane, the deflection is compound Poisson with characteristic
function `exp(-Lambda'(1 - q K_1(q)))`; its CDF is a Hankel transform, computed by the
logarithmic FFT (the kernel's Mellin transform is an exact phase) with the leading
`x^-2` tail subtracted in closed form, and condensed into exact conditional bin means.
Named approximation: composition in the plane, relative error `O(<theta^2>)`. The
criterion keeps `<theta^2>` below 4e-4 wherever it applies (the series converges once
the deflection is wide enough), so the error is at most 1e-4 there. Checks:

- the transform against closed-form pairs: 1e-15 absolute, 1e-8 relative at `x` = 1e5;
- the single-scattering limit (`Lambda` 1e-4) to `O(Lambda)`;
- its bin means against the converged closed-form series: 1.3e-5 (200 MeV, `Lambda`
  520) to 9e-5 (`eta` 2e-8, `Lambda` 300), the widest bin included;
- the transition: just past the switch the legacy node and the planar node agree
  within 2.6e-4 (50 MeV) to 9.8e-4 (1 GeV) in every bin but the widest five;
- medians against explicit composition at `Lambda` 3 and 30, 50 to 1000 MeV, within 2 %;
- moments, sampler included, against `exp(-Lambda G_l)` from the closed form:
  `1 - <P_1>` to 7e-7, `1 - <P_2>` and `1 - <P_10>` 0.2 to 1.4 % high (an atom in the
  widest bin gives +5 and +20 %), and `<P_l>` at the order where it is 0.5 within
  4e-4 absolute (50, 200 and 1000 MeV, `Lambda` 1, 30 and 520).

A planar node takes 7 ms, against about 0.1 s for a legacy one.

**The widest bin.** Its law is `p(w) ~ w^-2` on `[a, a e^t]`, with `a` the bin's lower
edge and `t` such that the mean is the bin's exact conditional mean, capped at
180 degrees. The sampler draws it from the same uniform (its position inside the bin),
so the one-uniform contract and the exact first-moment anchor hold for every blend.
Beyond the `1 - 1/512` quantile the law is the single-scattering tail smeared by a far
narrower core, so the form is exact in that limit. Each grid row carries `t` after its
512 entries; legacy nodes carry 0, for which the sampler's arithmetic is unchanged.

**Step-length invariance.** 200 MeV, 3 cm of water at constant energy, random hinge,
30 cm drift; lateral variance inside |x| < 1.5 / 2 / 3 cm at the scoring plane (cm²),
and the median and 99th percentile of the final `theta^2`; 1e5 histories per row, the
truth from explicit single scattering, 4 x 1e5 histories:

| Step | 1.5 cm | 2 cm | 3 cm | median theta² | p99 theta² |
|---|---|---|---|---|---|
| single scattering | 0.2808 ± 0.0006 | 0.3116 ± 0.0011 | 0.3385 ± 0.0007 | 4.05e-4 | 5.92e-3 |
| 3 cm | 0.2800 | 0.3092 | 0.3356 | 4.04e-4 | 5.77e-3 |
| 0.5 cm | 0.2791 | 0.3098 | 0.3383 | 4.04e-4 | 6.07e-3 |
| 0.25 cm | 0.2795 | 0.3102 | 0.3352 | 4.05e-4 | 6.13e-3 |
| 0.125 cm | 0.2798 | 0.3111 | 0.3368 | 4.03e-4 | 6.25e-3 |
| 0.0625 cm | 0.2816 | 0.3126 | 0.3379 | 4.06e-4 | 6.08e-3 |
| 0.03 cm | 0.2814 | 0.3124 | 0.3397 | 4.02e-4 | 6.17e-3 |
| 0.01 cm | 0.2805 | 0.3122 | 0.3416 | 4.03e-4 | 6.42e-3 |
| before, 0.25 cm | 0.1951 | 0.2040 | 0.2260 | 2.70e-4 | 2.50e-2 |
| before, 0.125 cm | 0.0188 | 0.0310 | 0.0813 | 1.26e-5 | 2.07e-2 |

The windowed variances carry about ± 0.0012 to 0.0020 each. What remains is in the
99th percentile, 3 to 8 % high below 0.1 cm: the next-widest bins are still atoms.
Pinned in `tests/unit/test_gs_step_invariance.py` (3 / 0.125 / 0.03 cm against each
other) and `tests/validation/test_gs_vhee_step_invariance.py` (3 to 0.03 cm against
single scattering).

**Clinical results do not move.** Of the 9882 nodes of the version-1 grid on this
machine (`eta` 2.8e-10 to 9.1e-4, the full `theta^2` range), the 8449 the criterion
leaves to the legacy construction are bit-identical in version 2, with widest-bin
parameter 0; the other 1433 are the VHEE columns `eta` < 2.46e-8. 12 MeV electrons and
6 MV photons through a water / bone / lung slab (analytic data) give byte-identical
dose before and after, on the reference engine, Warp CPU and Warp CUDA.

**Cost on the default path (CUDA): none resolved.** The sampler's widest-bin branch and
the 513-entry rows are on every GS substep, clinical included. Identical clinical data
(64^3 voxels of 2.5 mm, water / bone / lung, analytic source), 6 MV photons (4e7
histories) and 12 MeV electrons (1e7), 0.35 to 0.37 s per run; each process warms up and
times fifteen runs, the variants interleaved with the order rotated, eight rounds; the
figure is the median over rounds of each round's ratio to the pre-change code:

| Variant | 12 MeV electrons | 6 MV photons |
|---|---|---|
| this change (branch, 513 entries), set 1 / set 2 | 0.9997 / 0.9971 | 0.9991 / 1.0000 |
| without the branch, 513 entries (set 1) | 0.9985 | 1.0003 |
| this change, rows padded to 544 on upload (set 1 / set 2) | 0.9921 / 0.9974 | 0.9925 / 0.9967 |

Per-round ratios scatter by 0.3 to 0.5 % (up to 3 % in single rounds). A first
measurement, four rounds of seven runs with two variants, read 1.014 for the electrons
and 1.007 for the photons; it did not reproduce in either longer set, and the branch and
the stride show no effect above about 0.5 %. Padding the rows was therefore not adopted.

**Reference against Warp.** The device grid sampler against the host one on a VHEE
window, every node planar, 2e5 draws, chi-squared over bins with six edges in the
widest 1 %: passes on CPU and CUDA (an atom instead of the tail law gives chi-squared
430 on nine bins). In transport, 200 MeV pencil, water and lung at 2.5 mm, 3000
histories a side: consistent below the first centimetre. **The first centimetre is not,
and that is not the GS tables:** Warp deposits 0.45 and 0.74 of the reference in the
first two 2.5 mm layers at 200 MeV (0.87 of the first at 40 MeV, 0.95 at 15 MeV), with
the Gaussian hinge as with GS, under every physics model, and at 8ee365e before this
change; the missing energy is booked as escaped. The reference's entrance dose is the
restricted collision loss (29.7 MeV/g per primary in the 2.5 mm voxel against about 30).
Pinned as a strict xfail in `tests/validation/test_gs_vhee_cross_backend.py`; not
investigated further here. (Resolved the same day: the flattened inverse-range table, not the
loop; see "Entrance layers of an electron beam on Warp, 2026-12-07".)

**Validation gates.** The GS validation tests pass (eta ladder, thorax cross-backend,
binning fidelity, the `Lambda` 500 composition check) and so do 28 of the 30 Fano gates.
Lung density, 2 cm gap, photon-free, five seeds: −0.54 ± 0.03 / +0.00 ± 0.03 % at
50 MeV and −0.74 ± 0.05 / −0.25 ± 0.03 % at 200 MeV (fractions 0.20 / 0.02), against
−0.55 / −0.00 and −0.73 / −0.19 % before: unchanged, as expected for a law keyed on the
mass path. The two that fail are not this change:

- `test_fano_magnetic[0.5-2cm-air]`: the field moves the ratio by −1.53 % against a 1 %
  gate. The run is bit-identical at 8ee365e (0.99853 field-free, 0.98329 at 1.5 T, every
  digit), clinical nodes being unchanged; it is the marginal case AGENTS.md section 8
  records, at a seed realization beyond the range measured there.
- `test_fano_vhee[200-air]` full physics: the mean, 0.98655, is inside its 2 % gate, but
  the seed spread gives 0.00124 against the 0.001 statistics guard (8ee365e on the same
  seeds: 0.9876 ± 0.0006). The second documented seed set (1000003 on) gives
  0.98650 ± 0.00050 after and 0.98702 ± 0.00066 before (four controls; see the next
  item), so the mean moved by −0.05 ± 0.08 % and the guard failure is the realization.
  Maintainer decision: that case and its control now run ten seeds of the same scheme
  (`N_SEEDS_FULL_200_AIR`): 0.98709 ± 0.00066 over a control of 1.00058 ± 0.00027,
  passing, in 165 s; none of the ten seeds meets the hang below.

**`test_vhee_pencil_through_air_is_fermi_eyges[gs]` fails after this change, and its
expectation is what is wrong (2026-12-08, reported to the maintainer; the test is
unchanged).** It compares the unwindowed lateral `<x^2>` of a 100 MeV pencil after 100 cm
of air with Fermi-Eyges, `T L^3 / 6`, at z = (mean − FE) / (std(x²)/sqrt(2N)). Under GS
it reads 0.798 FE (z = −5.72); at 8ee365e it read 1.019 FE. An independent oracle,
explicit screened-Rutherford single scattering in the same geometry (constant energy,
the unrestricted scattering power of the test, about 1000 scatters per history, the
test's 40 x 40 cm face and 60 x 60 cm box), gives 0.78 to 0.83 FE unwindowed: two
independent sets of 2e5 and 4e5 histories read 0.777 and 0.831, 3.6 of their own batch
standard errors apart, because `x^2` is tail-dominated up to the face's edge. Even
without the face the exact answer is not FE: Lewis's moments with the closed-form
`G_2` give 0.9475 FE, since `<sin^2 theta>` falls short of `2 <1 − cos theta>` by the
tail's `<(1 − cos)^2>` (`G_2 / 3G_1` = 0.948 at this screening). Fermi-Eyges is the
Gaussian hinge's own law, which is why `[gaussian]` passes (1.0004 FE).

Inside |x| < 2 sqrt(FE) the comparison is clean: the GS tables composed at 5, 1 and
0.25 cm steps give 0.4502 / 0.4506 / 0.4505 ± 0.0010 FE against the oracle's
0.4490 ± 0.0007; the reference loop with its Moller split and energy loss gives 0.443 to
0.450 (substep cap 5, 1 and 0.25 cm, no trend); at 8ee365e the same window (|x| < 2 cm)
read 36 % above the oracle, the composition nodes' widened core (`Lambda` about 50 per
5 cm of air). At 200 MeV and at 30 cm of air the GS unwindowed values (0.764, 0.843 FE)
also sit with the oracle (0.788 ± 0.026, 0.916 ± 0.099). So the GS law is right and the
test's expectation is not, for an exact angular law; and its z is not calibrated for a
tail-dominated `x^2` (the naive standard error 0.0088 against 0.0094 by bootstrap over
particles, and independent samples disagree by more than either). A sound gate would
compare a windowed `<x^2>` with single-scattering composition run in the test (about
30 s for 1e5 histories), or an unwindowed one with Lewis's `G_2` and a face large enough
to hold the tail.

**The maintainer chose the windowed comparison (2026-12-08).** The `[gaussian]` case
keeps Fermi-Eyges as `test_vhee_pencil_through_air_is_fermi_eyges`; under GS the test is
now `test_vhee_pencil_through_air_matches_single_scattering`: the lateral second moment
inside |x| < 2 sigma_FE per plane (1.0 cm, 97.9 % of the coordinates) against
screened-Rutherford single scattering through the same box onto the same face, 1e5
histories run in the test, from the transport's own source (its `elastic_screening`, and
the rate from its unrestricted `scattering_power`). Each arm's error is the ratio
estimator's over particles, which keeps the correlation of a particle's `x` and `y`.
Seed scan, 20 seeds per arm: the quoted errors are 0.94 (transport) and 0.81 (oracle) of
the seed spreads; over the 400 pairs z has standard deviation 0.90 and never passes 4
(5.8 % pass 3). Its mean is −1.52: the transport's core is 1.24 ± 0.17 % below single
scattering, so about 0.6 % of runs would cross 4; at the shipped seeds z = −2.44. That
offset is the transport's Class II partition, not the GS tables: composed alone, the
tables read +0.1 % against the oracle at the unrestricted strength and −3.6 % at the
ECUT-restricted strength without hard collisions (the restricted power is 0.957 of the
unrestricted in air at 100 MeV), and the explicit Moller deflections, rarer and wider
than a screened-Rutherford share of the same moment, return two thirds of that to the
core. Power: the tables of 8ee365e read z = +27, and a law whose widest bin carries a
quarter more of the first moment (the row renormalized) z = −14. No Warp variant of the
test exists; Z_BOUND stays 4.

**A pre-existing hang under GS at VHEE.** The full-physics control (water, no gap) of the
200 MeV Fano fixture never finishes at seed 1000003 with 2e7 histories in 10 batches on
CUDA (killed after 7.5 h; reproduced with a 300 s limit), at 8ee365e as with this change.
It completes with the Gaussian hinge, at 1e7 and 1.59e7 histories, and at every other
seed of both sets; with 1.625e7 it hangs. Not isolated further and not fixed here; any
long VHEE GPU run should carry a time limit until it is. (Resolved the same day: a Warp
random stream of period eight, not GS; see the next section.)

**Open, for the maintainer.**

- *The legacy composition nodes at clinical screening lose the tail too.* Their raw
  first moment is 0.69 to 1.12 of exact, varying node by node with the build seed
  (`eta` 4.5e-7 to 2.9e-8, `Lambda` 1 to 299), so the normalized core is too wide or
  too narrow by as much: the median scaled deflection reads 0.154 / 0.350 / 0.340
  against 0.172 / 0.318 / 0.380 by explicit composition at 6 MeV and `Lambda` 10 / 100 /
  299, and 0.341 against 0.272 at 20 MeV and `Lambda` 100. The planar construction
  matches explicit composition there too (within 1 % at 6 and 20 MeV; at 1 MeV and
  `Lambda` 299, `<theta^2>` 0.12, within 0.6 % in the median). Replacing those nodes
  would move clinical electron and photon doses and needs the clinical gates; it was
  not done.
- *The atom in the widest bin of every legacy node:* `1 - <P_2>` +5 % and `1 - <P_10>`
  +20 % at clinical screening too. Giving legacy nodes a tail parameter would move
  clinical results as well.
- The Warp entrance deficit above (resolved: "Entrance layers of an electron beam on
  Warp, 2026-12-07").
- The hang above (resolved; next section).
- *Building the clinical composition nodes in the planar form* (`eta` < 1e-6) removes the
  residual step-fraction dependence of the 200 MeV slab field below 0.02 (see the repeat
  in the previous section); it was an experiment, not shipped.

## A Warp stream of period eight: the VHEE hang, 2026-12-07

**The hang was a random stream, not multiple scattering.** The 200 MeV full-physics
Fano control at seed 1000003 (2e7 histories, CUDA) never finished because one primary
drew its uniforms from a stream that repeats every eight draws, and its first Moller
rejection loop met only rejected pairs.

**Narrowed deterministically.** A history's transport stream is
`init_slot(seed, history)` and its host-sampled position comes from a PCG64 stream
advanced to the history, so any sub-range of histories reruns exactly by shifting the
engine's history offset (scratch driver, not shipped). Chunk by chunk the run stopped in
the chunk from 15333338; in chunks of 2000 in [15950000, 15952000); in chunks of one at
history 15951234, which hangs alone (90 s limit) while its neighbour runs in 6 s.

**A kernel that never returns, not a host loop.** An iteration cap on the photon and
electron kernels' step loops never fired; a cap on each rejection sampler did:
`sample_moller_delta_energy` at 41.642 MeV (ECUT 0.2 MeV) rejected 1e7 rounds, and,
let through, the next Moller events at 37.4, 32.6, 27.0 and 20.1 MeV did the same, each
with the slot at 3043653478 and the same four uniforms. The GPU ran the one lane for
ever (99 % utilization), and the host thread at 100 % was the CUDA driver's spin-wait
in the drain's status readback. Warp CPU does the same: the stream is integer
arithmetic, and the trajectory agrees to float rounding (41.6402 against 41.6420 MeV at
the same substep).

**The particle.** The primary itself: a 200 MeV electron born at (98.50, 174.54,
3.70) cm with direction (-0.4389, -0.5106, 0.7394) and slot
`rand_init(1000003, 15951234)` = 3015203597. Its first Moller event came at substep
201, at (97.60, 103.34, 52.89) cm in water voxel (8, 8, 105), on a 1.907 cm substep
at 41.642 MeV, with nothing degenerate in position, direction, step or energy.

**Cause.** `wp.randf` computes `rand_pcg(state)` — one step of the 32-bit LCG followed
by the RXS-M-XS output permutation (Jarzynski and Olano, JCGT 9(3), 2020) — and stores
that *output* as the next state. The stream is therefore the orbit of the seed under a
fixed permutation of the 2^32 states, and a permutation's orbits can be short.
Enumerated over all 2^32 states on the GPU: the cycles up to length 256 have 4, 8, 10,
13, 19, 21, 32, 73, 148 and 206 states (534 in all). 3015203597 is on the 8-cycle,
whose uniforms are 0.5075, 0.6686, 0.1749, 0.8340, 0.5728, 0.9337, 0.7020, 0.7087.
The Moller sampler takes two per round and accepts when the second, times its bound
(2.25 here), is below the acceptance (about 1); in the phase the particle reached, the
second members are 0.6686, 0.8340, 0.9337 and 0.7087, so no round can accept. The
other phase would have accepted at 0.1749. Everything before that event had drawn
from the same eight values too. The earlier observations follow: 1.59e7 histories
never reach history 15951234; the Gaussian hinge, a gap of air density and another
seed each change how many draws come before the first Moller event, or which history
sits on a short cycle; the GS change of the same day had nothing to do with it. A
state lies on a cycle of length at most 256 with probability 534 / 2^32 = 1.2e-7, per
stream: per primary and per spawned secondary. Most such particles only transport
with a periodic stream (wrong, but finite and rare); a hang needs a phase in which a
sampler rejects every round.

**Fix: the shim draws PCG32.** `pyradmc/rng/warp_shim.py` keeps the LCG state in the
slot and returns the top 24 bits of its permutation (O'Neill, HMC-CS-2014-0905, 2014).
The LCG (odd increment, multiplier 1 mod 4) is one cycle through all 2^32 states, so
every seed has the full period; the arithmetic per draw is that of `wp.randf`, and the
first draw from a seed is `wp.randf`'s. Seeding (`wp.rand_init`) and
`keyed_uniform` (one draw from a fresh state) are unchanged; `spawn_stream` seeds a
child from the parent's next two words, as before. Pinned in
`tests/unit/test_warp_rng.py`: the device stream equals a host emulation bit for bit on
CPU and CUDA, from the trapped history among others; streams seeded on the 4- and
8-cycles give 4096 distinct draws in 4096; and the Moller sampler returns from the
recorded slot and energy. The reproducer now finishes in 30 s, gap over walls 0.99911
(walls 0.99958), within the control's seed spread (1.00058 +- 0.00027 over ten seeds).
The reference backend draws from NumPy's PCG64, a generator per history with period
2^128, and has no such orbit; the same particle state is an ordinary Moller event
there.

**What moved.** Every Warp result, CPU and CUDA, by a realization: from the second draw
of every particle on, the streams differ. The reference is untouched. Measured on
CUDA, sixteen seeds per version, deposited over emitted energy (after - before, in %
of before): 6 MV (Ali-Rogers `varian-6mv`, 10 x 10 cm, 4e6 histories) in water
-0.0001 +- 0.0167 and in a water / cortical bone / lung slab +0.0034 +- 0.0156; 12 MeV
electrons (10 x 10 cm, 4e6) in water -0.0012 +- 0.0015 and in the slab -0.0015 +-
0.0014; 200 MeV electrons (6 x 6 cm, 2e5) in water +0.0015 +- 0.0203. Dose maps of
one seed per version agree by the batched chi-squared over voxels above 10 % of the
maximum (p = 0.99, 0.95, 0.99, 0.99, 1.00). Repeat runs of either version are
bit-identical. Run time on CUDA, after over before, medians of four interleaved
rounds of one process per version each (12 MeV 4e7, 6 MV 1e8, 200 MeV 2e6, runs of
0.6 to 1.1 s): 0.993, 0.998 and 0.999, with rounds spread by 1 to 4 % because the test
suite shared the GPU; no cost is resolved, as the per-draw arithmetic is unchanged.

**The tests that failed on the new realization (maintainer decision, 2026-12-08: keep
the fix; answer with statistics, tolerances back to the maintainer).** Every Warp test
draws a different realization at its fixed seed, and four failed on it (CPU and CUDA
alike where both run: the two targets share the integer stream), with the 50 MeV
air-density Fano guard. Each was scanned over seeds `SEED + 104729 k`, both arms moving
together, to measure its false-alarm rate:

- *Electron return effect, lateral pin* (`test_electron_return_effect_on_warp`): the
  ratio's expectation is 1.189 on both paths (1e7 histories), 0.039 above the 1.15 pin;
  its seed spread was 0.048 at 1e5 histories, one realization in five failing before
  the fix and after. **Now 1.6e6 histories:** spread 0.0137 over 200 seeds at 1.4e6,
  so the pin sits 3.0 sd below the expectation, about one realization in 800 (100
  seeds at 1.6e6: none below 1.160). The four parameters take 19.6 s, about 15 s more.
- *50 MeV air-density full physics, Fano* (`test_fano_vhee.py`): twenty seeds give a
  per-seed spread of 0.00141 (gap over control) and 0.00092 (control); the 0.001 guard
  trips on 8.7 % of five-seed realizations and on none of 200000 simulated ten-seed
  ones. **Now ten seeds, as the 200 MeV case already had** (`N_SEEDS_FULL_AIR`): ten
  more 2e7-history runs in the validation tier.
- *Air-gap bath electrons* (`test_matches_the_reference[bath-electrons]`): **not
  changed; statistics do not make it honest.** Failures at alpha 0.01 were 3 of 50
  seeds at the shipped 1600 / 16000 histories, 2 of 50 at twice and 4 of 100 at four
  times both arms (about 25 s more per run of the two devices), the bulk of the p-values
  uniform (KS p 0.94 at four times) but with p = 1e-5 twice in 100. The outliers are
  single voxels on the faces of the 4 cm grid, next to the transported bath, where the
  reference's eight-batch sigma is a few times below the deviation, of either sign.
  Raising the histories does not shrink the rate; the oracle's treatment of those
  voxels (more replicates, or the grid-face voxels) is the maintainer's call.
  *Repeated after the entrance-table fix (merged 2026-12-08): unchanged, so not that
  defect.* 6 of 100 seeds fail at the shipped statistics (12 below 0.05, KS p 0.36) and
  4 of 100 at four times (8 below 0.05, KS p 0.70), with the same extreme seeds at the
  same p (1.3e-5, 1.4e-5). What remains, pooled over 30 seeds at four times: no bias
  (Warp over reference 0.9989 on the 56 face voxels, 1.0039 on the 8 interior ones;
  mean z +0.03 and +0.12), and the batch sigmas match the seed scatter on the median
  (ratio 0.99 reference, 1.01 Warp; at most 1.36). The excess is in the tails: 8 of
  1680 face voxel-samples beyond |z| = 4 against about 2 expected from the eight-batch
  t law, of both signs, from reference realizations scattering beyond their own batch
  sigma (Warp's values in those voxels repeat across seeds to 1 %). Two face voxels sit
  at pooled z +3.4 and +3.3 (Warp 4.5 and 4.0 % high), two at -2.8 and -2.7, which over
  64 voxels is not significant.
  *More batches, tried 2026-12-08 (maintainer decision), not shipped: they do not make it
  honest.* Joint scans of 100 seeds, alpha 0.01: 32 batches at the shipped histories
  fail 4 of 100 (95 % interval 1.1 to 9.9 %; 13 below 0.05, KS p 0.25), 32 batches at
  four times the histories 8 of 100 (3.5 to 15 %; KS p 0.24), against 4 of 100 at eight
  batches and four times. The extreme realizations are the same at every batch count
  (seeds 22878936, 25916077, 26963367 fail at 8 and 32 batches alike): a reference
  low in a sparse voxel by up to 30 % with a correspondingly low sample sigma (at
  25916077, voxel (2, 1, 1): 0.160 +- 0.011 against Warp 0.227 +- 0.005), the skewed
  per-history deposits that no batch count corrects. And the failure rate grows with
  power because there is a small real difference: pooled over 30 seeds at four times,
  with the seed scatter alone as the error, the 64 voxels give a sum of t^2 of 106
  against a null mean of 69 (p 0.006), 90 of it from the 56 grid-face voxels, the
  largest Warp over reference +4.5 and -3 %. The test stays as it is; aggregating the
  face voxels, or the face difference itself, is open.
  *Maintainer decision 2026-12-08:* the `bath-electrons` case is a strict xfail (CPU
  and CUDA; its fixed seed fails on both, p 7.5e-4) whose reason states the face
  difference and the skewed reference realizations; the face difference is open and
  under investigation (AGENTS.md section 8).
  *Investigated 2026-12-08: there is no face difference.* At 2.4e7 reference
  histories the face groups agree within 0.1 %, and the failures are the test
  statistic's ("The bath's grid faces, Warp against the reference", below).
  *2026-12-09:* the xfail is replaced by a calibrated block comparison with
  pre-declared retries ("Calibrated retries, and the bath compared by blocks").
- *Exterior air at 1.5 T* (`test_warp_matches_the_reference_through_the_path[1.5T]`):
  **not changed; more statistics expose a real difference.** At the shipped six
  replicates of 1500 histories the p-values are far from uniform on both trees (median
  0.13, KS p 1e-5 before and 4e-10 after; on 30 shared seeds, 1 and 4 failures at 0.01,
  paired Wilcoxon p 0.34, so not the stream). At twelve replicates of 3000 every seed
  fails, before the fix (6 of 6, p 1e-6 to 1e-13) as after (20 of 20, median p 7e-12):
  Warp deposits 2.9 % less than the reference in the exterior-air blocks (183 blocks,
  mean z -0.91), down to 0.63 to 0.80 of it in blocks on the grid's outer faces, while
  the water body agrees (24 blocks, 1.013, mean z +0.25). A pre-existing Warp/reference
  difference at the grid boundary, plausibly the entrance deficit of AGENTS.md section 8
  (energy booked as escaped at the outer faces); the shipped statistics pass it most of
  the time. Not a statistics question.
  *Repeated after the entrance-table fix (merged 2026-12-08): the difference was that
  defect.* At twelve replicates of 3000, 2 of 20 seeds fail at 0.01 (p 0.003, 0.008; 3
  below 0.05, median p 0.38, KS p 0.34) against 20 of 20 before; at the fixed seed the
  exterior-air blocks read 0.9856 of the reference with mean z -0.06 (was -0.91), the
  worst blocks at |z| 3.1 or less and of both signs, and the body 1.012 (mean z +0.25,
  as before). At the shipped six replicates of 1500: 2 of 50 fail (KS p 0.01, but skewed high: median p 0.69), one
  of them the fixed seed at p = 2e-6. That realization is noise, not shift: z of both
  signs in sparse air blocks and partial-body blocks (largest +8.4 and -5.6), mean z
  +0.03 over the air blocks, sum of z^2 2.2 per block where the six-replicate law gives
  about 1.3; it is the reference realization at that seed (the next-lowest seed,
  22460020, was also low before both fixes).
  *More replicates, tried 2026-12-08 (maintainer decision), not shipped: within the
  time budget they do not reach 1 %.* Joint scans of 100 seeds at 1.5 T, alpha 0.01:
  24 replicates of 375 histories (the same total) fail 4 of 100 (1.1 to 9.9 %, KS p
  0.04), 48 of 188 7 of 100 (2.9 to 13.9 %), 24 of 560 3 of 100 (0.6 to 8.5 %, KS p
  0.03); the shipped 6 of 1500 gave 2 of 50 (KS p 0.01). Together about 3 % (10 of
  300 in the 24-replicate designs, 1.6 to 6.0 %), with the bulk of the p-values skewed
  high (medians 0.55 to 0.63) and the excess in the tail. Only 24 of 750 (twice the
  histories) looks calibrated: 3 of 100 (0.6 to 8.5 %), KS p 0.80, 5 below 0.05; at
  0.35 T it gives 2 of 100 (KS p 0.40, against 1 of 100 and KS p 0.006 at 6 of 1500).
  It costs 48 s more on the 1.5 T CPU parameter (94.9 s against 46.8 s; the reference
  arm runs there) and 14 s on the 0.35 T one, beyond the 30 s allowance, so it waits
  for the maintainer. The fixed seed passes in every new design (p 0.12 to 0.56).
  *Maintainer decision 2026-12-08: 24 of 750 is shipped* for both field strengths, CPU
  and CUDA, alpha and seeds unchanged. Measured afterwards on a quieter machine, the
  comparison's CPU parameters take 64.7 s (1.5 T) and 19.4 s (0.35 T), the CUDA ones
  about 1 s each; the module runs in 121 s.
- *Arc generator, one grazing ray on CUDA* (`test_arc_generator_is_the_per_angle_generators[0-cuda:0]`):
  one ray of 4500 lies within 1e-8 rad of an attenuator face plane (tilting its
  direction by 1e-8 gives chords up to 0.0065 cm, by 1e-7 up to 0.039 cm); the float32
  device chord, 0.026 cm, exceeds the absolute chord tolerance where the host's is 0.
  Warp CPU passes. **Changed, maintainer approval 2026-12-08:** each attenuator's bound
  (`RTOL L + ATOL`) is widened by the host chord's own spread under a tilt of the
  float32 ray by four ulps along each axis (`_chord_spread` in
  `tests/physics/test_warp_segment_generators.py`, shared by the four callers). The
  float32 ray fixes a chord only to the offset at the attenuator over the sine of the
  grazing angle: about 1e-7 cm for the bulk (median spread 1e-7 to 4e-7 cm), the chord
  itself for a ray in a face plane (0 to 3 rays in 4000 to 4500 widened by more than
  `ATOL`, the trapped one by 0.027 cm). The bulk median check (1e-5) is unchanged. Test
  time, three segment modules, medians of three interleaved runs: CPU 2.22 to 2.35 s,
  CUDA 2.41 to 2.49 s, about 0.2 s in all.

**No guard added.** A per-particle iteration cap could not have caught this one: the
loop that spun was a rejection sampler in `pyradmc/physics/`, and a cap there truncates
the sampled distribution in a shared pure function, on the reference too. The step
loops' own termination needs no cap once every stream has the full period. Not
implemented; a maintainer decision if a belt-and-braces diagnostic is wanted.

## Entrance layers of an electron beam on Warp, 2026-12-07

A bug fix, no default changed. The "entrance deficit" recorded with the GS fix above
(Warp at 0.45 and 0.74 of the reference in the first two 2.5 mm water layers of a
200 MeV pencil) was in the flattened tables, not in the transport loop. Everything
here was measured on Warp CPU; no CUDA run was made (another measurement had the GPU).

**Cause.** Warp takes a substep's continuous loss as `E(R(e)) - E(R(e) - rho s)`, both
ends through `energy_of_restricted_range` (AGENTS.md section 8). That inverse table has
one log-range grid for all materials, topped by the *longest* material's range at the
table's `e_max`. Every other material's own top range `R_m(e_max)` falls inside a bin
`[r_j, r_j+1]` (0.67 % wide in range at 2048 nodes over six decades), and
`build_cross_section_tables` stored the host query's clamp, `e_max`, at every node
above it. A primary of a monoenergetic beam starts at `e_max`, so its first lookups
interpolate between `E(r_j)` and that clamped node: the slope over the reachable part
`[r_j, R_m]` was the fraction `(ln R_m - ln r_j) / (ln r_j+1 - ln r_j)` of the true one,
and so was the loss, until the range left the bin. The fraction depends on where `R_m`
falls, i.e. on the energy and on the material set; with the analytic source's five
materials, at a 1e-3 g/cm^2 substep from the top: water 0.66 / 0.14 / 0.64 / 0.23 at
6 / 15 / 40 / 200 MeV, air 0.10 / 0.56 / 0.19 / 0.34, cortical bone (the longest at
those energies) 0.997. The positron table (`build_positron_tables`) was built the same
way. The reference loop calls the host's `energy_after_mass_path` and never reads these
tables, which is why only Warp showed it, and why it did not depend on the angular law
or the physics models. Nothing in the kernel was wrong.

**Oracle, independent of both loops.** The primary's restricted collision loss across
a layer, `S_res(E0) rho dz`, is a lower bound on the energy in that layer (deltas
deposited there, sub-PCUT bremsstrahlung, backscatter and obliquity only add to it).
On the kernel's own arithmetic (host replay of the two lookups), the loss of the first
2.5 mm of water from 200 MeV was 0.1815 MeV against `S_res rho dz` = 0.4242 MeV (0.43),
from 15 MeV 0.4073 against 0.4196 (0.97); after the fix 0.4239 (0.999) and 0.4195
(1.000). In transport, the validation test's grid (tabulated EPICS data, 200 MeV, GS,
3000 histories a side, Warp on CPU), central entrance voxel in MeV/g per primary, against
the primary-only bound `S_res / dz^2` = 27.15:

| | layer 1 | layer 2 |
|---|---|---|
| reference (before = after, bit for bit) | 29.1 | 29.8 |
| Warp before | 12.8 (0.44 of ref) | 21.7 (0.73) |
| Warp after | 29.0 (0.996) | 29.7 (0.997) |

Warp before sat at 0.47 of a lower bound it cannot physically go below; the reference
sits 7 % above it, the secondaries' share. The strict xfail in
`tests/validation/test_gs_vhee_cross_backend.py` passes on this CPU replay (chi-squared
6707 on 2 voxels before), and the comparison below the first centimetre passes before
and after. The reference was right; it was not changed.

**Fix.** `pyradmc.data.tables._continue_above_own_top`, called for every electron and
positron row: the nodes above a material's own top range continue the straight line
(in `ln r`) through `(r_j, E(r_j))` and `(R_m, e_max)`. Inside `[r_j, R_m]` the lookup is
then the chord between two exact host values, like every other bin; the extended nodes
are never read by a particle at or below `e_max`, and a float32 rounding past `R_m`
reads the same line. No value at or below `R_m` changes, no `Tables` field is added and
no kernel changes, so every lookup outside the top bin is bit for bit what it was.
After it, a substep from the top loses the host loss within 0.4 % in every material at
6, 15, 40 and 200 MeV (the ordinary chord error of a bin), and the rows stay monotone.

**What moved (Warp CPU, seed-paired, analytic data unless stated).** Only particles
whose range is in a material's top bin, i.e. within roughly 0.7 % of the table top in
range, read a changed value; after the first such substep the random streams diverge,
so seed-paired runs differ voxel by voxel at the noise level everywhere downstream,
and the systematic part is what is quoted.

- Bit-identical: 6 MV photons (Ali-Rogers Varian spectrum, water and a water / lung /
  bone slab), 6 MeV monoenergetic photons, a photon `run_dij` (6 MeV beamlet grid),
  12 MeV positrons under `"bhabha-in-flight"` (their tables top out 0.77 MeV above the
  source), the analytic air gap (`run` and `run_dij`, 15 MeV after 100 cm of air: the
  primaries reach the water below its top bin), and the reference engine. Photons
  reach the top bin only through a photoelectron of a photon at the spectrum's top.
- Electron beams, water: the first 2.5 mm from 6 MeV gains 2.1 % of the primary's
  restricted loss (table replay: 0.4058 to 0.4144 MeV), the first 1 cm from 12 MeV
  0.12 %; measured in 1 cm voxels at 12 MeV, the first layer +0.18 % (source inside the
  grid), +0.09 % (from vacuum), +0.18 % (slab), deeper layers unchanged within noise,
  total deposited +0.007 / -0.001 / +0.023 %. Electron `run_dij` (12 MeV spots, from
  vacuum and inside): largest voxel change 0.23 / 0.28 % of the column maximum, column
  sums -0.002 / -0.003 %. A source with an energy spread moves only for its primaries in
  the top 0.7 %.
- Air: at 15 MeV a primary lost 0.56 of its restricted loss over the first 0.055 g/cm^2
  (45 cm of air at 1.205e-3 g/cm^3): 0.026 MeV of the 0.212 MeV a 100 cm air path
  takes. With an `AirGap` under `air_gap="transport"` (15 MeV spot 100 cm upstream of
  a 10 cm water cube, 1e5 histories), the escaped books (the air's share) gain
  0.037 MeV per primary (the replay above predicts 0.026 for the primary's continuous
  loss alone; the gap was not resolved, and the books' noise was not estimated), the
  water holds 0.32 % less in total, and the distal fall-off moves upstream: -0.68 +- 0.25 %
  and -0.31 +- 0.10 % of the maximum at 6.5 and 7.5 cm depth, the plateau unchanged
  within 0.4 %. Air voxels inside a grid (a CT's couch-side air, an MR-linac's
  extended air) behave the same way.

Why the deficit decayed over two layers at 200 MeV and was confined to the first
layer at 15 MeV: the top bin is 0.67 % of the range, about 0.8 g/cm^2 of water at
200 MeV and 0.06 at 15 MeV, and the reachable part of it shorter still.

Pinned by `tests/unit/test_range_tables.py` and `test_positron_tables.py` (a substep from
the top against the host loss, every material, 6 to 200 MeV, 1 % against a measured 0.4 %
chord error) and `tests/integration/test_entrance_dose_warp.py` (15 MeV, a 0.5 mm water
column and a 10 cm air column on Warp CPU, against the restricted-loss bound and the
reference: the water layer read 0.88 of the bound and z = -11.7, the air layers 0.58,
before the fix). The GPU comparison (`test_entrance_layers_agree_at_200_mev`, no longer an
xfail) was not run on CUDA here.

## The bath's grid faces, Warp against the reference, 2026-12-08

**No difference; the test statistic fails.** The `bath-electrons` comparison of
`tests/integration/test_air_gap_transport.py` (broad 10 MeV electrons from 1 cm
upstream in a 10 cm water `AirGap` under `air_gap="transport"`, through a 4 cm water
grid, ranging out behind it) was suspected of a Warp-only face difference (Warp over
reference up to +4.5 and -3 % in single face voxels, pooled over 30 seeds at 6400
reference histories each; "A Warp stream of period eight", above). Nothing was
changed in either backend.

**Method.** Independent runs, the error taken from their scatter, never from a batch
sigma: the reference in 50 000-history runs (30 processes), Warp in 4e6-history runs
on CUDA, seeds `7000003 + 104729 k`. The beam and grid are symmetric under the eight
reflections of the square, which gives twelve voxel classes (corner, edge and centre
column, per layer); the face groups are the upstream layer (z0), the downstream layer
(z3), the lateral ring of the two middle layers and the interior.

**Warp over reference, by face group** (sums over the group; scatter errors in the
last digits):

| case | ref histories | upstream z0 | downstream z3 | lateral z1-2 | interior | grid |
|---|---|---|---|---|---|---|
| bath, three independent sets | 2.4e7 | 1.0000(1) | 1.0006(3) | 1.0000(2) | 0.9998(3) | 1.0000(1) |
| grid in vacuum | 6e6 | 0.9998(1) | 0.9995(3) | 1.0000(3) | 0.9994(5) | 0.9997(1) |
| grid in voxelized water | 6e6 | 0.9997(2) | 1.0012(7) | 0.9996(4) | 0.9994(5) | 0.9998(1) |
| bath, 6 MeV | 3e6 | 0.9996(3) | 1.013(14) | 0.9993(9) | 1.0006(10) | 0.9997(2) |
| bath, 20 MeV | 3e6 | 0.9996(2) | 0.9997(3) | 0.9998(5) | 0.9995(7) | 0.9997(2) |
| bath, substep fraction 0.05 | 1.5e6 | 0.9996(3) | 0.9999(13) | 0.9996(6) | 1.0005(9) | 0.9998(3) |
| bath, `max_substep` 0.2 cm | 3e6 | 1.0001(3) | 0.9999(10) | 0.9995(4) | 1.0002(8) | 0.9999(2) |
| bath, ECUT 0.5 MeV | 3e6 | 0.9998(2) | 1.0006(11) | 0.9998(4) | 0.9995(8) | 0.9998(2) |
| bath, 2 MeV photons | 5.4e7 | 0.9998(7) | 1.0004(7) | 0.9993(7) | 0.9994(8) | 0.9997(4) |
| bath, Warp CPU (2e7) | 6e6 | 0.9997(2) | 1.0015(8) | 0.9998(4) | 0.9994(6) | 0.9998(2) |

The 6 MeV pencil beside the grid (`bath-beside`, whose dose all enters through the
bath and the lateral face x = 4 cm), 2.9e7 reference histories against 1e9: the
voxel layer on that face 1.0002 +- 0.0003, the grid 1.0002 +- 0.0003, escaped energy
0.88840 against 0.88837; a first set's +0.17 +- 0.06 % (6e6 histories) did not
repeat in the second (0.9998 +- 0.0004). One of the second set's 30 reference
processes ended without output and is missing; nothing selects it by its result.

Warp ran 2e8 histories per case (8e8 for the bath, 2.2e9 photons). Single voxels of
the pooled bath agree within 0.4 % at 0.1 to 0.2 % resolution (the largest |t| 2.7
of 64); the photons within 0.9 % at 0.2 to 0.4 %. The bath's own step-size effect
against voxels (the 0.4 to 0.7 % of section "Air outside the grid") is the same on
both: voxelized-to-bath class ratios agree between the backends within 0.05 %, e.g.
centre column z3 1.0076 on both, edge column z0 0.9987 on both. The vacuum and
voxelized cases, and the variants, share the source-sampling streams with the first
bath set (same seeds, same first two uniforms per history), so they are not
independent tests of each other; the three bath sets are.

What the suspected difference was: the per-voxel sum of t^2 is not a calibrated
statistic here. On the first two bath sets it reached 107.6 on 64 voxels, but the
same sum over each voxel's deviation from its own symmetry orbit, on the reference
alone, where no physics difference can exist, reached 100.7: neighbouring voxels
are correlated (adjacent voxels rho 0.17 on average, up to 0.54 along the beam),
which inflates the variance of the sum by 1.5. Over all three sets the sum is 83.4,
and with the run covariance the two-sample Hotelling T^2 gives p 0.28 on the 64
voxels and 0.044 on the twelve classes (largest: centre column z3, 1.0015 +-
0.0006). A lateral contrast seen in the first two sets (corner over centre column
1.0014 +- 0.0007) went away in the third (0.9997 +- 0.0007); pooled 1.0006 +-
0.0005. (The flattened scattering-power and range tables reproduce the host
functions in water within 1e-5.)

**Why the test fails: its statistic, measured by resampling.** 24 000 reference
batches of 200 histories and 24 000 Warp batches of 2000 (the test's batch sizes),
drawn into trials of the test, with the oracle, mask and alpha unchanged. Their
means agree (total 1.00004). Fraction of trials failing at alpha 0.01:

| design | trials | fail at 0.01 | below 0.05 | KS p |
|---|---|---|---|---|
| shipped: 8 batches, 1600 / 16000 | 3000 | 3.6 % | 8.8 % | 1.5e-5 |
| 8 batches, four times the histories | 750 | 2.9 % | 7.3 % | 0.01 |
| 32 batches, four times the histories | 750 | 4.3 % | 11.2 % | 8e-4 |
| Warp against Warp, 8 batches of 2000 | 1500 | 2.5 % | 6.9 % | 2e-16 |

These match the seed scans above (3 to 6, 4 and 8 of 100), so the scans' failures are
fully accounted for by the null. Two causes. The oracle's null variance assumes
independent voxels (the Warp-against-Warp line, nearly Gaussian batches, still fails
2.5 %). And the reference's sparse voxels are zero-inflated: at the worst seed,
25916077, voxel (2, 1, 1) took nothing from 88 % of the 1600 histories (mean 0.160
MeV, sd 0.54, largest 5.3), the source had put 157 primaries in its column against
178 expected, and its batch means ran from 0.106 to 0.200; a 200-history batch mean
has skewness 0.2 to 0.7, and over eight batches its mean and sigma correlate (0.15
to 0.46), so a low realization comes with a low sigma. The per-history skewness is
the same on both backends (0.97 of each other): nothing in the reference is wrong.
The design also cannot see what it was suspected of: injected into the Warp arm, a
+4.5 % bias on one lateral face voxel is flagged in 2 % of trials, +2 % on the whole
upstream face in 4 %, +1 % everywhere in 5 %, the false-alarm rate.

**Proposed, not implemented (block aggregation is not approved):** compare blocks,
not voxels, with the batch covariance. Eight blocks (four layers, each split into
its outer ring and its inner 2 x 2), summed over their voxels, tested by a two-sample
Hotelling T^2 on at least 32 batches per side; on the resampled data at four times
the histories, with the reference's degrees of freedom in the F law (conservative),
it fails 0.1 % at 0.01 and 2.8 % below 0.05 and detects +2 % on the upstream face in
41 % of trials and +1 % everywhere in 17 %. An unequal-covariance F (the modified
Nel and van der Merwe test of Krishnamoorthy and Yu, Stat. Probab. Lett. 66 (2004)
161) would calibrate it; not tried. Since Warp costs nothing here, a one-sample
variant against a high-statistics Warp mean is the other option. Summing the voxels
into the twelve symmetry classes or 27 face groups under the shipped normal
approximation does not help (4 % at 0.01). The maintainer chose the block design
(next section), which replaced the xfail.

## Calibrated retries, and the bath compared by blocks, 2026-12-09

Two maintainer decisions of 2026-12-09.

**A statistical test whose false-alarm rate is measured may retry, pre-declared.**
The maintainer's proposal: rather than buying a lower false-alarm rate with more
statistics per run, give a calibrated test a fixed number of attempts at seeds fixed in
advance; it fails only if every attempt fails, so for independent attempts its rate is
the measured per-run rate to the power of the attempts, aiming at about 1e-6.
Implemented in `tests/conftest.py`: `RetryPlan` (seeds `SEED + 104729 k`, the stride of
every seed scan in this record; the attempts from a measured per-run rate and a target,
or a retry count), `run_calibrated` (a retry only after a failure; each retried failure a
`StatisticalRetryWarning` naming the test, the seed and the statistic and p-value, shown
in pytest's warnings summary despite `filterwarnings = error`; a final failure lists
every attempt) and the decorator `calibrated_retry` (the test takes `attempt_seed`, is
marked `calibrated_retry`, carries its plan). The rules, and why this is not seed
shopping, are AGENTS.md 2.4. The cost is power: a detection probability `P` per run
becomes `P ** attempts`. Pinned in `tests/unit/test_calibrated_retry.py` with a fake
check of known failure probability: 20 000 plans of three attempts at 0.3 fail at
`0.3 ** 3`, the seeds are the declared ones, a retry warns with seed and p-value, a
first pass is one call, a final failure lists every attempt. Applied to one test only;
a survey of the others is shelved (the maintainer looks at a test when it fails).

**The bath's electron field is compared by blocks** (the design proposed in the
previous section). `test_bath_electrons_match_the_reference_by_blocks` replaces the
`bath-electrons` case of the voxel comparison and its strict xfail; the other three
cases are unchanged. Each side is 64 independent runs of one batch (reference 200
histories, Warp 2000; batch b of an attempt at seed s runs at s + 7919 b); each batch
gives eight block sums (per layer, the inner 2 x 2 and the outer ring), compared by the
two-sample Hotelling T^2 with the batch covariances and the Krishnamoorthy-Yu F law
(`hotelling_unequal_covariance`, `assert_hotelling_consistent_batched`), alpha 0.01. On
Gaussian batches with covariances unequal by a factor ten the oracle holds its nominal
rate (pinned, 4000 trials).

Calibration on this test, alpha 0.01:

| measurement | trials | fail at 0.01 | fail at 0.05 | KS p |
|---|---|---|---|---|
| joint seed scan, `SEED + 104729 k`, k = 0 to 419, Warp CUDA | 420 | 4 (0.95 %, 0.26 to 2.4 %) | 8.6 % | 0.55 |
| resampled measured batches (previous section's data) | 375 | 1.33 % | 6.9 % | 0.02 |
| 32 batches a side, resampled, for comparison | 750 | 1.07 % | 5.7 % | 0.21 |

Pooled at 64 batches, 9 of 795: a per-run rate of 1.13 %, nominal within its
uncertainty (the voxel design: 3.6 %). The rate below 0.05 runs somewhat high (8.6 %
and 6.9 %); the test runs at 0.01. Warp CPU on the scan's first 60 seeds gives the
CUDA p-values within 0.008 (no failures on either). At the fixed seeds the first
attempt passes on both targets (p 0.65); the other three attempt seeds give 0.26,
0.58 and 0.46 on CUDA.

Power per attempt, each bias put into the Warp arm of the 420 scan realizations:
+2 % on the upstream layer 96 %, +1 % everywhere 71 %, +4.5 % on one block 99 % (the
z1 outer ring, the z0 inner block) but 15 % on the downstream outer ring, the noisiest
block. Thirty-two batches of the same histories gave 55 %, 22 % and 66 % (resampled):
the batch count, through the covariance estimate, matters as much as the histories.

Retries: 1.13 % and a target of 1e-6 give four attempts, 1.6e-8 effective (three
would give 1.4e-6); four still meet 1e-6 at a per-run rate of 3.2 %, above the scan's
upper bound. With them the power is 87 % (+2 % upstream), 26 % (+1 % everywhere) and
94 to 95 % (+4.5 % on a high-dose block). A uniform 1 % bias is therefore not something
this test is there to catch; the voxelized-bath and validation comparisons see the
field's scale.

Cost: the reference arm (12 800 histories) is computed once per attempt seed and
shared by the CPU and CUDA parameters. The test takes 33.5 s for both targets (32.7 s
CPU, 0.9 s CUDA) against 10.0 s for the two xfailed voxel cases it replaces: +24 s in
the fast tier, while the first attempt passes. A retry would add a full attempt.

## Queue capacity from the run's energy, 2026-12-04

Maintainer decision: fix the overflow as a bug, sizing the default from measurement.
Each Warp launch transports a particle to the end of its track and queues every
secondary it makes, so a queue is fullest in the second round: every primary of the
chunk has queued all of its delta rays (above ECUT) and bremsstrahlung photons (above
PCUT), and the photon launch then adds those photons' Compton and pair electrons to the
delta rays before the electron queue is drained. Measured with the host-sized drain,
whose count readbacks are each queue's peak, on CUDA: peak occupancy per chunk history,
the mean over 20 chunks of 4096 histories, default cutoffs, shower contained in water
(60 x 60 x 150 cm above 25 MeV). Spot: Gaussian electron spot (sigma 3 mm); Fano: the
per-mass source of `test_fano_vhee.py`, photon-free at PCUT = E or with photons;
air: the spot 50 cm upstream in a transported `AirGap`; Dij: nine spots through
`run_dij`. The chunk-1 column is the largest single history of 1000.

| Energy | Source | Photon queue | Electron queue | Max, 64-history chunks | Max, one history |
|---|---|---|---|---|---|
| 6 MV | spectral 10 x 10 | 1.00 | 0.85 | 1.20 | 5 |
| 18 MV | spectral 10 x 10 | 1.00 | 0.93 | 1.34 | 7 |
| 6 MeV | spot | 0.13 | 1.17 | 1.59 | 6 |
| 20 MeV | spot | 0.68 | 4.20 | 4.91 | 11 |
| 30 MeV | spot | 1.11 | 6.56 | 7.42 | |
| 50 MeV | spot / air / Dij | 2.70 | 11.10 / 11.12 / 11.01 | 12.86 | 23 |
| 50 MeV | Fano, photons / photon-free | 2.17 / 0 | 7.35 / 6.37 | 9.03 | 20 |
| 75 MeV | spot | 3.99 | 15.62 | 17.36 | |
| 100 MeV | spot | 5.14 | 19.51 | 21.91 | 37 |
| 150 MeV | spot | 7.07 | 25.79 | 28.89 | |
| 200 MeV | spot / air / Dij | 8.65 | 30.72 / 30.69 / 30.60 | 35.30 | 65 |
| 200 MeV | Fano, photons / photon-free | 7.09 / 0 | 22.50 / 16.69 | 28.19 | 58 |
| 250 MeV | spot | 9.93 | 34.71 | 39.30 | 72 |

At 200 MeV (spot): lung 30.85 and cortical bone 31.20 instead of water; a photon pencil
of the same energy 30.84 (6, 18 and 50 MeV photon pencils: 1.12, 1.68, 10.00); PCUT
0.01 MeV 30.67; ECUT 0.1 / 0.05 MeV 52.3 / 94.1 (x1.7 / x3.1; at 0.05 MeV also x3.4 at
50 MeV and x3.9 at 20 MeV), ECUT 1 MeV 10.3. The peak is in the second round in every
case, and it is the electron queue except for photon beams up to 18 MV, whose fullest
queue is the primaries themselves.

**Rule.** `queue_factor=None` (the new default) takes, per run, 1.25 times the spot
row's peak at the run's energy ceiling, interpolated linearly in energy and extrapolated
in proportion to it beyond 250 MeV (the peak grows slower than the energy), scaled by
`ECUT_MEV / ecut` for a cutoff below the default, and never below 16: 16 up to about
60 MeV, then 20 at 75, 25 at 100, 33 at 150, 39 at 200 and 44 at 250 MeV. The primary
kinds do not enter (a photon beam peaks at or below an electron beam of the same
energy). The margin covers the media (+1.6 % for bone), the interpolation and the
chunk-to-chunk scatter, whose relative standard deviation is about 0.3 / sqrt(chunk)
above 50 MeV. A chunk of few histories scatters widely (one 200 MeV history queued up
to 65), so the auto capacity is never sized for fewer than 256 histories; at 256 the
margin is at least 13 standard deviations, and 64-history chunks already stayed under
it in every case measured. An explicit `queue_factor` is used as given, capacity
exactly chunk times factor. The auto chunk size is computed with the effective factor,
so a VHEE run gets a smaller chunk within the same memory budget, and its cache is
keyed on the factor.

**Bit-inert.** The capacity is scheduling: each particle carries its random-number
state and every tally is an integer atomic. Pinned per device: a 6 MeV run at factor 16,
auto (16 with the 256-history floor) and 64, under the host-sized and the blind drain;
a 200 MeV run at auto (39), 64 and 128 (`tests/integration/test_warp_queue_sizing.py`).
Photon beams and electron beams up to about 60 MeV keep factor 16 and, at any chunk of
256 histories or more, the capacity and auto chunk size they had, so their run time does
not change.

**Considered instead.** The overflow cannot be made recoverable without changing the
schedule: by the time a push overflows, its launch has already deposited dose and
advanced the random streams of the particles it consumed. Draining in slices, so that a
launch never consumes more than the free capacity can absorb, would be bit-inert too
(the run is a function of the multiset of particles each launch consumes), but no
per-particle bound on the secondaries exists, so it still needs a sizing rule, and it
adds a scheduler. Sizing the four queues separately (the photon queues peak at a third
of the electron queue's occupancy at 200 MeV) would save memory but breaks the blind
drain's one launch dimension. Neither was done.

## Performance at VHEE energies, and the default path on CUDA, 2026-12-04

Measured on the workstation's RTX A6000 (84 SMs, 48 GB, WDDM, driving the display;
other desktop processes held 3.3 GB and showed 7 to 23 % utilization while idle), SM
clock 1.86 to 1.92 GHz throughout, P2. Analytic cross-sections unless stated.

**Timing protocol, and what it showed about the noise.** Each version runs in its own
long-lived process, warmed and compiled, pinned to the P-cores; runs are interleaved
round-robin with the order rotated each round. A second process of the *same* code is
the null. On runs of 25 to 190 ms, two baseline processes differed by up to 3 % with
tight within-process IQRs (6 MV spectral: A2/A 1.031, 95 % CI 1.027 to 1.036), so a
one-process-per-version A/B cannot resolve 2 % however many rounds it has. Three
processes per version were then interleaved, and the process medians are the unit;
their spread was 0.05 to 1.6 % (1 sd). Identical *work* needs identical data: the
analytic water was recalibrated on the branch (888ccc1), so analytic runs differ in
workload, not only in code. A water table compiled from EPICS by f1d853e's builder and
by the branch's is identical, and runs on it give byte-identical output on both
versions; those are the pure code comparisons.

**Default path, f1d853e against the branch.** Ratios to f1d853e, mean of three process
medians +- 1 sd, 15 interleaved rounds each:

| Case | 2604af9 | branch, fixed | |
|---|---|---|---|
| 20 MeV electrons, 10 x 10 cm, tabulated, 1e7 | 1.015 +- 0.002 | **1.000 +- 0.001** | identical output |
| 6 MeV photons, 10 x 10 cm, tabulated, 1e7 | 1.011 +- 0.006 | 1.008 +- 0.006 | identical output |
| 6 MeV electrons, analytic, 1e7 | 1.025 +- 0.002 | 1.010 +- 0.002 | workload differs |
| 20 MeV electrons, analytic, 1e7 | 1.026 +- 0.003 | 1.010 +- 0.003 | workload differs |
| 6 MeV photons, analytic, 1e7 (`test_warp_throughput`'s field) | 1.020 +- 0.005 | 1.013 +- 0.008 | workload differs |
| 6 MV spectral, analytic, 2e7 | 1.028 +- 0.009 | 1.026 +- 0.011 | workload differs |
| 10 x 10 lattice Dij, analytic, 4e7 (`test_dij_throughput`) | 1.027 +- 0.006 | 1.016 +- 0.008 | workload differs |

The regression was real, and it is resolved: 1.5 to 2.0 % on the electron kernel, with
the null at 1.00. Bisected on the tabulated 20 MeV field, three processes per commit:
c7c6b7f 0.997, 68922e6 1.019, 2604af9 1.016. The one change in 68922e6 that the default
kernels see is the unread int `air_gap_model` added to `Tables` (the laptop timing of
that commit read 1.013 to 1.021 and could not resolve it). Removing that field alone
brought 2604af9 to 1.003 +- 0.002. It now rides beside the resident struct on the
host, and the struct's field list is pinned to f1d853e's
(`tests/unit/test_warp_tables_layout.py`). So the earlier finding that the three model
codes on `Tables` cost nothing does not extend to a fourth: every field is paid for.
What remains against f1d853e on the analytic runs, about 1 % on electrons and 1 to
2.6 % on photons, appears only where the recalibrated analytic data changes the
workload, and is not resolved from it on the photon cases; it was not attributed
further.

**VHEE throughput.** A Gaussian electron spot (sigma 3 mm) into a 60 x 60 x 150 cm water
phantom in 1 cm voxels, the queue measurement's geometry; the slab phantom puts 2 cm of
cortical bone at 3 to 5 cm and 10 cm of lung at 8 to 18 cm depth. Ten batches; auto
chunk 688,128 at every energy here; queue factor 16 / 25 / 39 / 44 at 50 / 100 / 200 /
250 MeV. Median wall, before (2604af9) and after this work, with nvidia-smi
utilization (which counts the display too) in brackets; histories/s and energy
transported per second after.

| Case | before | after | speed-up | histories/s | MeV/s |
|---|---|---|---|---|---|
| 6 MeV photons, 10 x 10 cm, 1e7 | 0.248 s (95 %) | 0.245 s | 1.01 | 4.1e7 | 2.45e8 |
| 50 MeV spot, 1e6 | 0.482 s (40 %) | 0.207 s (75 %) | 2.33 | 4.8e6 | 2.41e8 |
| 50 MeV spot, 7e6 | 2.99 s (32 %) | 1.17 s (70 %) | 2.55 | 6.0e6 | 2.98e8 |
| 100 MeV spot, 1e6 | 0.613 s (51 %) | 0.356 s (91 %) | 1.72 | 2.8e6 | 2.81e8 |
| 100 MeV spot, 7e6 | 3.87 s (42 %) | 2.05 s (85 %) | 1.88 | 3.4e6 | 3.41e8 |
| 200 MeV spot, 1e6 | 0.911 s (70 %) | 0.670 s (94 %) | 1.36 | 1.5e6 | 2.98e8 |
| 200 MeV spot, 7e6 | 5.47 s (88 %) | 3.82 s (87 %) | 1.43 | 1.8e6 | 3.67e8 |
| 250 MeV spot, 1e6 | 1.065 s (73 %) | 0.829 s (97 %) | 1.28 | 1.2e6 | 3.02e8 |
| 250 MeV spot, 7e6 | 6.33 s (92 %) | 4.59 s (95 %) | 1.38 | 1.5e6 | 3.82e8 |
| 200 MeV spot, bone/lung slabs, 1e6 | 0.936 s (70 %) | 0.697 s (95 %) | 1.34 | 1.4e6 | 2.87e8 |
| 9-spot Dij, 50 MeV, 1e6 | 0.477 s (47 %) | 0.167 s (69 %) | 2.85 | 6.0e6 | 2.99e8 |
| 9-spot Dij, 200 MeV, 1e6 | 1.057 s (76 %) | 0.566 s (97 %) | 1.87 | 1.8e6 | 3.53e8 |

Per MeV transported, a VHEE spot now runs at 1.0 to 1.6 times the 6 MeV photon field's
rate (2.4e8 MeV/s); before, at 0.4 to 1.1 times.

**Where the time went, before.** Wall time per run split by wrapping the engine's host
stages (no added synchronization): host sampling of the source 52 % (50 MeV, 1e6), 64 %
(50 MeV, 7e6), 42 % (100 MeV), 28 to 34 % (200 MeV), 23 % (250 MeV); uploads 2 to 4 %;
the drain (device time plus its one readback) the rest; per-batch book readbacks under
1 %. The device idled while the host sampled: the pre-sampled route sampled chunk k + 1
only after chunk k's drain came back. A `run_dij` drained every beamlet batch on its
own, 72 drains of 14k histories for the nine-spot 1e6-history Dij on a 688k chunk. The
host sampler itself took 25 ms per 1e5 histories, mostly in `(n, 3)` broadcasts.
Nsight Systems on the 7e6-history runs: the electron kernel is 88 % of device time and
the photon kernel 12 % at 200 MeV (93 / 7 % at 50 MeV); per 350k-history chunk at
200 MeV the primaries' launch takes 25 ms, the first secondary generation 89 + 10 ms,
the second 35 + 9 ms, then 6 ms and a tail of near-empty rounds. Host-to-device copies
are 14 ms per 7e6 histories, readbacks 1.4 ms.

**Fixed, all bit-inert** (42 saved outputs of 2604af9, every route, both air-gap models
and lanes, byte-identical on cpu and cuda; pinned in
`tests/unit/test_electron_spot_sources.py` and
`tests/integration/test_warp_presample_ahead.py`):

- The spot sampler works per component on contiguous columns, with the same float64
  operations in the same order (16 ms per 1e5). It fills a batch of more than two
  32k-history blocks on up to eight threads, each block advancing its own PCG64 (22
  instead of 72 ms per 3.5e5).
- The drain takes a hook that it calls once the first block is enqueued, before its
  first readback. The pre-sampled routes sample the next chunk there, across batch
  boundaries. The source sees the same calls in the same order on the same thread.
- A `run_dij` packs the group's batch into chunks that span beamlets, as the in-kernel
  routes do, and both routes cut a batch into even chunks. A full chunk followed by a
  sliver left the sliver's short drain to hide the next full chunk's sampling.

After: the device is busy 72 % of the 50 MeV run (Nsight; was 45 %) and 92 % of the
200 MeV run.

**Not done.** (1) An in-kernel generator for the spot sources (a `warp_sampler`,
Box-Muller from the per-history stream) would remove the host sampling altogether. It
is not bit-inert: the positions would come from the device stream, not PCG64, so
results change statistically (the reference's `emit` route already differs that way).
Expected from the device time measured above: 50 MeV, 7e6 histories, 1.17 s to about
0.85 s; about 1.15x at 100 MeV; under 1.1x at 200 MeV and above. (2) The remaining
idle time between chunks, 8 % at 200 MeV and 28 % at 50 MeV, is host work after each
readback (masks, key arrays, eleven pageable uploads, the emitted sum). Moving its
NumPy part into the hook is bit-inert and worth a few percent above 100 MeV.

**Air-gap cost at 200 MeV.** The spot plane 50 or 100 cm upstream of the phantom in an
`AirGap` box (10 cm lateral margin). The chunk is fixed at 688,128 so that the four
resident engines could not shrink each other's. 1e6 histories forward (ten batches),
nine spots x 111,112 through `run_dij` (eight batches); interleaved, five rounds, IQR
0.2 to 1.7 %. Time per history, and the ratio to `"vacuum"` on the same engine:

| Gap | Model | run | ratio | run_dij | ratio |
|---|---|---|---|---|---|
| 50 cm | vacuum | 0.79 us | 1.00 | 0.61 us | 1.00 |
| 50 cm | analytic | 0.78 us | 0.99 | 0.60 us | 0.99 |
| 50 cm | transport, 5 cm cap | 0.91 us | 1.15 | 0.72 us | 1.17 |
| 50 cm | transport, 20 cm cap | 0.91 us | 1.15 | 0.72 us | 1.18 |
| 100 cm | vacuum | 0.79 us | 1.00 | 0.61 us | 1.00 |
| 100 cm | analytic | 0.78 us | 0.99 | 0.61 us | 1.00 |
| 100 cm | transport, 5 cm cap | 0.92 us | 1.17 | 0.74 us | 1.21 |
| 100 cm | transport, 20 cm cap | 0.92 us | 1.16 | 0.73 us | 1.19 |

The analytic crossing costs nothing measurable. Transported air costs 15 to 21 %, and
the substep cap barely enters (5 against 20 cm within 2 %): the cost is the air's own
secondaries and the photons tracked through the box, not the primaries' substeps. The
absolute times are about 15 % above the water-phantom table's (a long run on a hotter
card); only the ratios are interleaved.

**8 GB cards.** The queue rule gives a 36-SM 8 GB card an auto chunk of 294,912 (the
SM bound) at 6 MeV, 212,585 at 200 MeV and 188,427 at 250 MeV (the memory bound).
Forced on the A6000, interleaved, five rounds, IQR under 2 %: at 200 MeV, 7e6
histories, chunks of 688,128 / 294,912 / 212,585 took 3.97 / 3.85 / 3.84 s, so the
smaller chunk is not slower (0.97). At 250 MeV, 6e6 histories, 688,128 / 188,427
took 3.94 / 4.00 s (1.015). 6 MeV photons, 3e7 histories, 688,128 / 294,912: 0.78 /
0.82 s (1.05). At VHEE energies each history queues 30 or more particles, so a
200k-history chunk still fills the device: the memory-bound chunk costs an 8 GB card
nothing measurable there. This emulates the chunk only, not the smaller card's compute.

**Perf tier.** `tests/perf/test_vhee_throughput.py` times the 50 and 200 MeV spot runs
and the nine-spot 200 MeV Dij at shipped defaults (adoption numbers in its docstring;
floor 5e7 MeV/s), plus a toy CPU spot run.

## Dij size and truncation at VHEE energies, 2026-12-04

The truncation rules of section 8 (hard and stochastic at 1e-3 of the column maximum)
were measured on photon plans only. This section measures VHEE spot columns, the
matrix a VHEE plan makes, and what the two rules cost there. **No default was
changed**: the threshold and the mode are maintainer decisions (AGENTS.md 2.8).

**Setup.** Warp on CUDA (RTX A6000, shared with another job, so no timing here is
precise), analytic cross-sections. Phantom 30 x 30 x 36 cm in 2.5 mm voxels (2.07e6
voxels): water, and a slab phantom with 2 cm cortical bone at 3-5 cm and 10 cm lung
(0.26 g/cm³) at 8-18 cm depth. Gaussian spots, sigma 3 mm, 70 cm upstream in an
`AirGap`, crossed by the `"analytic"` model that `"auto"` gives `run_dij`. The photon
comparison is a 6 MV (Ali-Rogers Varian) 5 mm `SpectralBeamletSource` from SSD 100 cm
on the same grid. Ten batches, correlated sampling. The engine ran at `truncation=0`
and both rules were applied on the host to the dense columns: the hard rule exactly as
`DijAssembler` applies it, and the stochastic rule through the assembler's own host
roulette, keyed on the global column. Scripts and raw results are kept out of the tree
(`local_dij/`).

**Column size** (one central beamlet; VHEE at 1e5 histories, photons at 1e6, about
what each needs for a 2 % column sigma, below). Stochastic is the expected count.
z99 / r99: depth and radius containing 99 % of the column's dose; r kept: largest
radius of a kept entry at 10 / 30 cm depth. Bytes are the stored format, 24 B per
entry (int64 index, float64 dose, float64 sigma).

| beam | medium | untrunc | hard | stoch | hard keeps | z99 | r99 | r kept 10 / 30 cm | bytes hard | bytes untrunc |
|---|---|---|---|---|---|---|---|---|---|---|
| 50 MeV | water | 644k | 209k | 345k | 0.963 | 31.9 cm | 10.1 cm | 10.1 / 13.8 cm | 5.0 MB | 15.5 MB |
| 100 MeV | water | 753k | 213k | 340k | 0.956 | 35.4 | 10.4 | 4.3 / 11.7 | 5.1 MB | 18.1 MB |
| 200 MeV | water | 638k | 123k | 205k | 0.967 | 35.6 | 7.8 | 3.1 / 7.4 | 3.0 MB | 15.3 MB |
| 250 MeV | water | 630k | 112k | 188k | 0.968 | 35.6 | 7.4 | 3.0 / 6.2 | 2.7 MB | 15.1 MB |
| 6 MV | water | 749k | 26k | 156k | 0.776 | 35.1 | 15.1 | 5.0 / 5.1 | 0.6 MB | 18.0 MB |
| 50 MeV | slabs | 954k | 388k | 596k | 0.955 | 31.6 | 13.2 | 15.3 / 12.9 | 9.3 MB | 22.9 MB |
| 100 MeV | slabs | 831k | 239k | 393k | 0.950 | 35.4 | 11.0 | 10.9 / 14.0 | 5.7 MB | 20.0 MB |
| 200 MeV | slabs | 667k | 132k | 234k | 0.958 | 35.6 | 8.3 | 4.3 / 6.4 | 3.2 MB | 16.0 MB |
| 250 MeV | slabs | 651k | 117k | 211k | 0.959 | 35.6 | 7.9 | 4.7 / 6.5 | 2.8 MB | 15.6 MB |

A VHEE column runs through the whole phantom (z99 at the far face above 100 MeV) and
keeps 1.1 to 3.9e5 entries after the hard cut, 3 to 15 times a 6 MV beamlet at
planning statistics. The lung slab widens it by up to 1.9 times at 50 MeV and by 7 %
at 200 MeV. The hard count is converged in the histories above 3e4 (200 MeV water:
137k / 124k / 123k / 122k at 1e4 / 3e4 / 1e5 / 3e5), and so is the dose it keeps (0.986
/ 0.971 / 0.967 / 0.965). The 6 MV beamlet is not: 35k / 65k / 49k / 26k kept, keeping
0.99 / 0.95 / 0.84 / 0.78 of its dose at 3e4 / 1e5 / 3e5 / 1e6. The untruncated count
grows without limit (1.0e6 at 3e5 histories): bremsstrahlung photons reach every
voxel.

**Histories per beamlet.** Median column sigma over the voxels above half the column
maximum, scaled as 1/sqrt(N) (measured at 1e5 and 3e5, which agree within 5 %), for
2 % (AGENTS.md section 1):

| | 50 MeV | 100 MeV | 200 MeV | 250 MeV | 6 MV |
|---|---|---|---|---|---|
| water | 1.4e5 | 6.3e4 | 4.5e4 | 4.5e4 | 8e5 |
| slabs | 1.3e5 | 6.3e4 | 4.7e4 | 4.5e4 | 6.3e5 |

A VHEE spot needs 5 to 18 times fewer histories than a 6 MV beamlet. At the
throughputs of the previous section (1 cm voxels), that is about 25 ms per spot at
200 MeV and 50 MeV against 20 ms per 6 MV beamlet. The 400-spot plan dose below has a
forward-run sigma of 0.54 to 0.63 % in the target at 1e5 histories per spot. The same
plan in 6 MV photons has 1.7 to 2.1 % at 1e6.

**Plan scale, measured.** 400 spots (10 x 10 cm at 5 mm pitch), uniform weights, 1e5
histories per spot. Matrix size, hard 1e-3: water 2.0 / 2.0 / 1.2 / 1.1 GB, slabs 3.7 /
2.3 / 1.3 / 1.1 GB at 50 / 100 / 200 / 250 MeV. Stochastic 1e-3 is 1.5 to 1.8 times
that, and the untruncated matrix 6 to 9 GB. Memory, per process, measured (Warp
mempool high-water mark, host peak working set) on the 200 MeV water plan:

| call | group | matrix | device peak | host peak |
|---|---|---|---|---|
| `run_dij`, hard | auto (400) | 1.18 GB | 26.4 GB | 3.35 GB |
| `run_dij`, untruncated | auto (400) | 5.98 GB | 31.2 GB | 13.0 GB |
| `run_dij`, untruncated | 50 | 5.98 GB | 7.4 GB | 13.0 GB |
| `run_dij_device`, hard | 50 | 1.18 GB | 7.6 GB | 1.1 GB |
| `run_dij_device`, untruncated | 50 | 5.98 GB | 15.9 GB | 1.1 GB |

So `run_dij` needs twice the matrix on the host (the per-group blocks and their
concatenation) plus about 1 GB. On the device it needs the dense group maps, which
the auto size sets to about half the free memory (19.9 GB here), 5.3 GB of resident
queues and tables at 200 MeV, and one group's block. The device does not limit it: a
smaller card gets a smaller group. `run_dij_device` keeps every block on the device,
then concatenates them into a fresh copy, so it peaks at twice the matrix plus the
resident state. **With the auto group size its dense maps already take half the free
memory while the blocks accumulate**, so it holds a matrix up to about 19 / 8 / 2 GB
on a 48 / 24 / 8 GB card (an explicit smaller `beamlet_group_size` lifts that toward
the concatenation bound). Nothing in the auto size budgets for the growing output:
past that size the call fails out of memory part-way, after the transport.

**Plan scale, extrapolated** from the measured per-spot hard nnz at 1e5 histories
(plan means; per-beam matrix in GB; `run_dij_device` fits on 48 / 24 / 8 GB: Y/n;
`run_dij` fits on any card and needs about twice the matrix in host RAM). The lung
target is a 5 cm tumour with margin and one spot ring: a 7 cm disc, 154 spots per
beam at 5 mm.

| plan | 50 MeV water | 200 MeV water | 250 MeV water | 50 MeV slabs | 200 MeV slabs | 6 MV water (1e6) |
|---|---|---|---|---|---|---|
| 10 x 10 cm, 1 beam | 2.0 [YYn] | 1.2 [YYY] | 1.1 [YYY] | 3.7 [YYn] | 1.3 [YYY] | 0.23 [YYY] |
| 10 x 10 cm, 5 beams | 10.0 [Ynn] | 5.9 [YYn] | 5.4 [YYn] | 18.5 [Ynn] | 6.3 [YYn] | 1.2 [YYY] |
| 10 x 10 cm, 9 beams | 18.1 [Ynn] | 10.6 [Ynn] | 9.7 [Ynn] | 33.4 [nnn] | 11.4 [Ynn] | 2.1 [YYn] |
| lung, 9 beams | 7.0 [YYn] | 4.1 [YYn] | 3.7 [YYn] | 12.8 [Ynn] | 4.4 [YYn] | 0.8 [YYY] |
| lung, 16 beams | 12.4 [Ynn] | 7.3 [YYn] | 6.6 [YYn] | 22.8 [nnn] | 7.8 [YYn] | 1.4 [YYY] |
| lung, 36 beams | 27.8 [nnn] | 16.4 [Ynn] | 14.9 [Ynn] | 51.4 [nnn] | 17.5 [Ynn] | 3.2 [YYn] |

The stochastic mode multiplies these by 1.5 to 1.8, a threshold of 1e-4 by 2.1 to 2.9
(below), and 2 mm voxels by about (2.5/2)³ = 1.95. A multi-beam VHEE plan at 2 mm
does not fit an 8 GB card on the device route, and 36-beam plans exceed 48 GB at
50 MeV. None of these approaches 2^31 entries in a 64-bit offset (`indptr` and
`indices` are int64 on both routes, so a 51 GB matrix's 2.1e9 entries are safe).

**The int32 limit that was reachable, fixed.** The dense group maps were indexed in
int32 throughout (deposit offset, fold, finalize, column maximum, truncation sweeps,
the compaction's int32 write cursors), with no cap on `group * n_voxels`. At 2.07e6
voxels the 1024 group cap keeps it at 2.12e9, just under 2^31 - 1. At 2 mm over
30 x 30 x 40 cm (4.5e6 voxels), 478 columns pass it: about 51 GB of dense maps, which
the auto size takes on a card with more than about 105 GB free (an H200 or B200), and
which an explicit group of that size reaches anywhere. The engine now caps the group
as it caps the history block. The cap is bit-inert and pinned in
`tests/dij/test_warp_dense_index_range.py`.

**Truncation on the 400-spot plan.** Rx is the untruncated mean dose in the target (a
6 x 6 x 6 cm box at 10-16 cm depth, in the lung slab on the slab phantom). Errors are
plan-dose differences in % of Rx, as the mean over a region, or as the region's
relative sum (rel). Normal-tissue regions are bands of untruncated dose outside the
target. The hard rule against the untruncated sum, at 1e5 histories per spot (6 MV
at 1e6):

| beam | medium | target mean (max) | D98 | NT 10-50 % Rx (rel) | NT 1-10 % rel | NT 0.1-1 % rel | body rel | NT V5 % |
|---|---|---|---|---|---|---|---|---|
| 50 MeV | water | -0.26 (0.62) | -0.26 | -0.43 (-1.8 %) | -18.4 % | -75 % | -3.6 % | -3.7 % |
| 100 MeV | water | -0.93 (1.45) | -0.91 | -0.96 (-3.9 %) | -26.6 % | -87 % | -4.3 % | -6.2 % |
| 200 MeV | water | -1.29 (2.01) | -1.06 | -1.12 (-4.4 %) | -25.9 % | -90 % | -3.3 % | -4.3 % |
| 250 MeV | water | -1.33 (2.03) | -1.20 | -1.10 (-4.5 %) | -25.5 % | -90 % | -3.1 % | -4.6 % |
| 50 MeV | slabs | -0.15 (0.65) | -0.12 | -0.50 (-2.1 %) | -22.1 % | -77 % | -4.3 % | -6.2 % |
| 100 MeV | slabs | -1.12 (1.63) | -1.21 | -1.15 (-4.5 %) | -30.5 % | -92 % | -4.9 % | -6.6 % |
| 200 MeV | slabs | -1.92 (2.70) | -1.75 | -1.32 (-5.3 %) | -32.3 % | -94 % | -4.1 % | -5.5 % |
| 250 MeV | slabs | -2.11 (3.09) | -1.86 | -1.33 (-5.4 %) | -32.7 % | -95 % | -4.0 % | -5.8 % |
| 6 MV | water | -11.6 (16.1) | -11.8 | -6.7 (-21.9 %) | -93.9 % | -100 % | -22.1 % | -30 % |
| 6 MV | slabs | -8.4 (12.8) | -8.5 | -6.1 (-19.5 %) | -89.3 % | -97 % | -19.3 % | -25 % |

Against the histories, 200 MeV, target mean in % of Rx (body rel):

| histories / spot | 1e4 | 3e4 | 1e5 | 3e5 |
|---|---|---|---|---|
| water | -0.53 (-1.4 %) | -1.11 (-2.9 %) | -1.29 (-3.3 %) | -1.34 (-3.4 %) |
| slabs | -0.72 (-1.5 %) | -1.59 (-3.6 %) | -1.92 (-4.1 %) | -2.03 (-4.3 %) |
| 6 MV water (1e5 / 3e5 / 1e6) | | | -2.4 / -7.6 / -11.6 | |

The hard rule's dependence on the histories transfers to VHEE, but it **saturates by
about 3e4 histories per spot**: the VHEE column converges fast, so the tail is dropped
whole well below planning statistics, and the bias is then a fixed property of the
geometry and energy. That fixed value is 1.1 to 2.1 % of Rx in the target at 100 to
250 MeV, larger in the lung target than in water, and smaller at 50 MeV (0.15 to
0.26 %), whose broader spots keep more of the plan inside 1e-3 of their own maxima.
Normal tissue loses 3 to 5 % of its integral dose and a quarter to a third of the
dose in the 1-10 % band. An optimizer on this matrix makes up the target deficit with
the weights, so a forward recalculation of the optimized plan delivers that much more
in the target and more again in the low-dose bands. The photon comparison on the same
grid is worse at its planning statistics (-8 to -12 % of Rx in the target at 1e6
histories per 5 mm beamlet), beyond the 0.983 above half the maximum that section 8
quotes for a 6 MeV field at 80k histories. The photon default has not been measured
at 2 % column statistics on a fine grid before this.

The stochastic rule against the untruncated sum, 1e5 histories (6 MV 1e6): every
region's mean is within 0.006 % of Rx of zero, and (stochastic minus untruncated)
over the analytic roulette sigma has a mean within 0.002 of zero and a standard
deviation of 0.998 to 1.002 over the body, in all 26 configurations. Its noise, median sigma over local dose, against the
forward run's Monte Carlo sigma of the same total histories:

| beam | medium | entries / hard | roulette: target / NT 1-10 % / 0.1-1 % | MC: target / 1-10 % / 0.1-1 % | D98 shift |
|---|---|---|---|---|---|
| 50 MeV | water | 1.6 | 0.03 / 2.1 / 14 % | 0.61 / 3.7 / 10.8 % | +0.01 |
| 200 MeV | water | 1.7 | 0.12 / 4.0 / 28 % | 0.54 / 3.1 / 9.5 % | -0.04 |
| 250 MeV | water | 1.7 | 0.13 / 4.0 / 29 % | 0.54 / 3.0 / 9.4 % | -0.03 |
| 50 MeV | slabs | 1.5 | 0.02 / 2.3 / 12 % | 0.63 / 3.7 / 10.1 % | -0.01 |
| 200 MeV | slabs | 1.8 | 0.15 / 4.8 / 28 % | 0.55 / 3.3 / 10.2 % | -0.03 |
| 250 MeV | slabs | 1.8 | 0.16 / 5.0 / 30 % | 0.55 / 3.3 / 10.1 % | -0.03 |
| 6 MV | water | 6.0 | 0.86 / 21 / 39 % | 1.71 / 9.8 / 17.9 % | -0.27 |

In the target the roulette adds under a third of the Monte Carlo sigma, 4 % in
quadrature. It exceeds the Monte Carlo sigma in the 1-10 % band from 100 MeV up, and
by up to three times in the 0.1-1 % band, where neither is small.

**Against a forward run** of the same plan (each history picks a spot by weight; same
analytic air; same total histories; independent seed), the untruncated and the
stochastic matrices agree in every configuration: VHEE target means within -0.53
to +0.18 % of Rx (per-voxel noise 0.4 to 2.5 % rms), body within 0.4 %; 6 MV within
1.5 % of Rx at its larger noise (2.6 to 10 % rms). The hard matrix sits below the forward dose by the amounts above (200 MeV
slabs, 1e5: target -1.75, body -4.1 %). The forward-over-Dij difference under the
shipped split of air models (`"transport"` forward) was not measured here.

**Threshold scan** (post hoc on the same untruncated columns, 1e5 histories, hard:
target mean % of Rx / NT 1-10 % rel / body rel; entries per column; stochastic:
roulette sigma over local dose in NT 1-10 % / 0.1-1 %):

| threshold | 200 MeV water hard | entries | stoch sigma | 200 MeV slabs hard | 50 MeV slabs hard | 6 MV water (1e6) hard |
|---|---|---|---|---|---|---|
| 1e-5 | -0.00 / -0.1 / -0.0 % | 555k | 0.01 / 0.2 % | -0.00 / -0.0 / -0.0 % | -0.00 / -0.0 / -0.0 % | -0.01 / -0.2 / -0.1 % |
| 3e-5 | -0.01 / -0.3 / -0.1 % | 480k | 0.06 / 0.7 % | -0.00 / -0.3 / -0.1 % | -0.00 / -0.0 / -0.0 % | -0.05 / -1.8 / -0.3 % |
| 1e-4 | -0.07 / -2.2 / -0.4 % | 345k | 0.31 / 3.3 % | -0.04 / -2.3 / -0.4 % | -0.00 / -0.4 / -0.1 % | -0.40 / -11.6 / -2.2 % |
| 3e-4 | -0.38 / -9.6 / -1.4 % | 209k | 1.2 / 11 % | -0.37 / -11.8 / -1.6 % | -0.01 / -3.0 / -0.7 % | -2.9 / -55 / -10.8 % |
| 1e-3 | -1.29 / -25.9 / -3.3 % | 123k | 4.0 / 28 % | -1.92 / -32.3 / -4.1 % | -0.15 / -22.1 / -4.3 % | -11.6 / -94 / -22 % |
| 3e-3 | -2.99 / -51.5 / -7.0 % | 71k | 10 / 53 % | -5.19 / -59.9 / -8.5 % | -1.48 / -58.1 / -11.3 % | -18.0 / -98 / -26.6 % |

Hard entries per column at 1e-4 against 1e-3: 2.8 (200 MeV water), 3.2 (slabs), 2.9 /
3.3 (250 MeV), 2.5 / 2.1 (50 MeV), 2.5 / 2.7 (100 MeV). Stochastic at 3e-4 keeps 2.6 to
3.0 times the hard 1e-3 count at 200 to 250 MeV.

**Do the photon-chosen defaults transfer?** Partly. Neither rule is changed by the
energy, and the stochastic rule's unbiasedness and its sigma hold exactly. What does
not transfer is the size of the hard rule's bias at planning statistics: a VHEE plan
has a fixed 1.1 to 2.1 % target underdose at 100 to 250 MeV (and 3 to 5 % of the
integral dose), larger than the 1.7 % above half the maximum that the photon record
quotes at 80k. The memory the threshold saves is the other side: a VHEE matrix is 4 to
15 times a 6 MV one per beamlet, so the room to lower the threshold is smaller.

**Decided 2026-12-04:** the maintainer made the hard rule at 1e-4 the default for
beamlets that start electrons or positrons (`DIJ_TRUNCATION_RELATIVE_CHARGED`,
resolved per call from the source's primary kinds, a mixed source taking the smaller
threshold), kept photons at 1e-3 until the 6 MV finding below is re-measured on a
clinical photon plan, and had `run_dij_device`'s output budget fixed. The
recommendation as it was made: for
VHEE plans, the hard rule at 1e-4 brings the target bias to 0.08 % of Rx or less and
the body to 0.4 %, deterministically and without added noise, at 2.1 to 3.3 times
the entries (the 400-spot 200 MeV field: 3.3 GB against 1.2 GB). Where that memory is
not available, the stochastic rule at 3e-4 is unbiased at 2.6 to 3.0 times the
entries, with roulette noise below the Monte Carlo sigma in the 1-10 % band (1.2 to
1.5 % against 3 %). The stochastic rule at the shipped 1e-3 is unbiased at 1.5 to
1.8 times, but its noise in the low-dose bands exceeds the Monte Carlo sigma from
100 MeV up. If one default must serve photons and electrons, the 6 MV numbers argue
for the lower threshold more strongly than the VHEE ones. A per-modality default
would need its own `"auto"`-style rule, which is a design decision too. Two
`DijResult` storage savings are possible: int32 `indices` while `n_voxels < 2^31`
saves a sixth, and float32 `sigma` saves another sixth. Both change a public dtype,
and float32 rounds the stored sigma, so neither is bit-inert; neither was done.
`run_dij_device` budgeting its own output in the auto group size would remove the
out-of-memory failure above; it is scheduling only, but it is not done here.

## Photon Dij truncation on a clinical plan, 2026-12-09

The VHEE record above left the photon default (`DIJ_TRUNCATION_RELATIVE` = 1e-3, hard)
open until it was measured on a clinical photon plan at realistic histories per beamlet.
This section is that measurement. **No default was changed**; the threshold and the mode
are maintainer decisions (AGENTS.md 2.8). Scripts and raw results are local
(`local_pdij/`, untracked).

**In brief.**

- The two earlier numbers lie on one curve. The TG-119 arc's −3.8 % (target, 160k
  histories per beamlet) and the water field's −11.6 % (1e6) differ mainly by the
  histories (a factor 6), then by the depth of the target. Arc against nine fields, and
  the normalization, change little.
- Realistic statistics for 5 mm photon beamlets on a 3 mm grid are 1e5 to 5e5 histories
  per beamlet, about 4e5 for a 1 % Monte Carlo sigma in the target of the optimized
  plan.
- There the hard 1e-3 rule removes 6 to 8 % of the target dose and 12 to 15 % of the
  body's. A plan optimized on that matrix delivers 5 to 6 % more to the target than the
  planner sees, and up to 4 times the dose the plan shows in the 1-10 % band.
- The photon bias saturates too, but late and high: at about −9.4 % of the target dose
  on TG-119 (−13.3 % in the water field), 90 % of it by 8e5 histories.
- Hard 1e-4 keeps the target and core within 0.25 % at realistic statistics (0.5 % at
  saturation), for 2.6 to 10 times the entries of hard 1e-3. Its low-dose bands still
  read 3 to 12 % low, more with more histories. The stochastic rule is unbiased. At 1e-3
  its noise exceeds the plan's Monte Carlo sigma in the 1-10 % band from 2e5 to 3e5; at
  3e-4 it stays below it up to 8e5.
- Recommendation (below): lower the photon default to the stochastic rule at 3e-4, with
  hard 1e-4 as the deterministic alternative. Both cost about 9 times the entries of
  hard 1e-3 at 4e5.

**Setup.** TG-119 C-shape: matRad's `TG119.mat` as pyRadPlan ships it (this repository
has no TG-119 definition of its own), CT numbers through the default HU calibration,
cropped as pyradmc-study's `studies/tg119/case.py` crops it (to the body in x and y, to
the target +- 7.5 cm in z): 104 x 53 x 93 voxels of 3 x 3 x 2.5 mm. matRad's phantom is
water with HU noise of about 20 HU. Inside the body the calibration makes 94 % of the
voxels water, 3.7 % adipose and 2.0 % lung (the noise tail and the skin's partial
volume). Structures and overlap priorities are matRad's: target 7458 voxels, core 1320,
body 468613. Isocentre at the target's centre of mass. Beams: the 6 MV Ali-Rogers Varian
spectrum from a point source at SAD 100 cm, nine coplanar fields at 0, 40, ..., 320
degrees (TG-119's IMRT arrangement), and a 36-beam arc at 10 degrees. Bixels are 5 x 5
mm at the isocentre, covering the target's beam's-eye view grown by 5 mm, and open (no
MLC in the transport): 2865 beamlets for the nine fields (256 to 355 per field), 11358
for the arc. Warp on CUDA (RTX A6000), analytic cross-sections, correlated sampling (the
shipped Dij), 8 batches, engine at `truncation=0`. Both rules were applied on the host
to the untruncated columns exactly as `DijAssembler` applies them: the stochastic one
through its keyed host roulette on the plan-wide column index, as one `run_dij` call
over the plan would draw it.

Every history count of the nine-field plan ran as two replicas with independent seeds.
Truncated and untruncated matrices of one replica share every transport stream, so their
difference is the truncation alone. Biases are the mean of the replicas, with half their
difference in brackets. The replicas' difference also gives the plan's Monte Carlo sigma
(median over the region of |a − b| / (√2 · 0.6745) over the local dose), which includes
the covariance a quadrature of a correlated Dij would miss.

Plans: "uniform" is every beamlet at unit weight, scaled to a 50 Gy target mean on the
untruncated matrix. "Optimized" is matRad's TG-119 objective (target squared deviation
from 50 Gy, penalty 1000; core squared overdose above 25 Gy, 300; body squared overdose
above 30 Gy, 100; each normalized by its voxel count) minimized over w >= 0 by scipy's
L-BFGS-B from the uniform start. The body term is evaluated on the body voxels above 20
% of Rx in the uniform plan. At most 3 voxels outside them exceeded 30 Gy (up to 33 Gy)
in any optimized plan; see the open items. The optimizer runs on each variant's matrix.
The resulting weights are recalculated on the same replica's untruncated matrix
("delivered") and on the other replica's (Monte Carlo noise). Stopping at 400 or 1000
iterations changed no bias below by more than 0.01 % of Rx. Regions: target, core, the
body without target and core ("NT"), and NT bands by untruncated dose: 10-50 %, 1-10 %
and 0.1-1 % of Rx. DVH points and means are in % of Rx (50 Gy); the body, the bands and
the matrix sizes are relative.

**Pipeline checks.** On a reduced case (6 x 6 x 10 cm water in 5 mm voxels, nine 6 MV
beamlets, 2000 histories), the post-hoc hard cut reproduced each engine's own
`truncation=1e-3` matrix exactly, on the reference and on Warp CUDA. The post-hoc
stochastic draw reproduced the reference engine's `truncation_mode="stochastic"` matrix
exactly. One 5 mm beamlet in a 10 x 10 x 12 cm water phantom, 8 seeds x 6000 histories
per engine, reference against CUDA: column integral z = +1.25; the fraction of the
column below 1e-3 and 1e-4 of its maximum z = −0.85 and −0.29; voxels above 1e-3 of the
maximum, rms z 1.04 over 2928 voxels. The water field's 1e5 / 3e5 / 1e6 numbers of the
VHEE record are reproduced: −2.43 / −7.78 / −11.62 % target, −22.1 % body at 1e6.

**1. Reconciliation: one curve, read at different histories.** The hard 1e-3 rule's
change of the target mean, uniform weights, in % of the untruncated target mean (= % of
Rx), on matrices that differ in one factor at a time:

| setup (6 MV, uniform weights) | 25k | 1e5 | 3e5 / 4e5 | 1e6 / 1.6e6 | plateau |
|---|---|---|---|---|---|
| water, one 10 x 10 cm field, 5 mm beamlets, 2.5 mm voxels, target 10-16 cm (the VHEE record's) | −0.38 | −2.43 | −7.78 (3e5) | −11.62 (1e6) | −13.3 (1e7 to 3e7) |
| same field, target box at 2-8 / 6-12 / 18-24 cm | | −1.5 / −2.0 / −3.1 | −4.2 / −6.1 / −11.3 (3e5) | −5.7 / −8.7 / −17.4 (1e6) | −6.3 / −9.9 / −20.0 |
| same field, 5 mm voxels | −3.98 | −9.78 | −11.93 (3e5) | −12.62 (1e6) | |
| same field, 1 cm beamlets (100) | −0.06 | −0.44 | −1.34 (3e5) | −3.31 (1e6) | |
| TG-119, nine fields, 3 x 3 x 2.5 mm | −0.56 | −3.40 | −7.58 (4e5) | −8.98 (1.6e6) | −9.3 (6.4e6) |
| TG-119, nine fields, 6 x 6 x 2.5 mm | −2.02 | −5.67 | −7.50 (4e5) | −8.02 (1.6e6) | |
| TG-119, field 0 alone / field 80 alone | | −2.39 / −3.86 | | | |
| TG-119, 36-beam arc | −0.41 (20k) | −2.57 (80k), −5.03 (160k) | −7.46 (4e5) | −8.57 (1e6) | |
| 2026-11-25 record, TG-119 arc | −0.3 (20k) | −2.0 (80k), −3.8 (160k) | | | |

- **Histories per beamlet carry most of it.** The two numbers sit a factor 6 apart in
  histories on a curve that rises steeply between 1e5 and 1e6. At 160k the water field
  reads about −4.7 % (interpolated) against the arc's −5.0 %. At 1e6 the arc reads −8.6
  %, the water field −11.6 %.
- **Target depth carries the rest.** The water target lies 10-16 cm deep under a single
  field; TG-119's lies 4 to 19 cm deep, depending on the field, reached from nine
  directions. In the same water field at 1e6 the bias runs from −5.7 % at 2-8 cm to
  −17.4 % at 18-24 cm. On TG-119 at 1e5 the anterior field alone gives −2.4 %, a lateral
  field −3.9 %. A deeper voxel takes more of its dose as scatter from beamlets whose own
  maximum lies at 1.5 cm, so more of it sits below 1e-3 of that maximum.
- **Plan geometry does not matter at equal histories.** The 36-beam arc and the nine
  fields agree within 0.2 % of Rx at every count, interpolating the nine-field curve
  (arc −5.03 against −5.07 at 160k, −7.46 against −7.58 at 4e5).
- **The grid enters through the hits per voxel.** Coarser voxels see more hits per
  history, so the tail converges at fewer histories. 4 times the voxel volume on TG-119
  shifts the curve by a factor 2 to 2.5 in histories (6 mm at 1e5 reads what 3 mm reads
  at 2e5). The plateau barely moves (−8.0 against −9.3 %). In water, 8 times the volume
  puts 1e5 at three quarters of its plateau, where 2.5 mm voxels are at a fifth.
- **Beamlet size is the strongest geometric factor.** 1 cm beamlets lose 3.3 % at 1e6,
  where 5 mm beamlets lose 11.6 %. At equal fluence (1 cm at 1e6 against 5 mm at 2.5e5,
  interpolated −6.9 %) the loss is still about half. A wider beamlet keeps more of its
  own scatter above 1e-3 of its maximum.
- **Normalization and optimization do not explain it.** For a uniform plan, % of Rx and
  the relative target mean are the same number. After optimization, the planner's target
  mean is low by 0.8 to 0.85 times the uniform plan's bias (−2.68 against −3.40 at 1e5,
  −6.23 against −7.58 at 4e5, −7.51 against −8.98 at 1.6e6). The optimizer moves some
  weight toward beamlets that lose less, which recovers only 15 to 20 % of the bias.
- **The earlier arc record is reproduced within the uncertainty of its setup.** Body:
  −0.8 / −1.9 / −5.1 / −10.3 % at 20k / 40k / 80k / 160k here, against the record's −0.8
  / −2.1 / −5.3 / −10.6 %. Target: about 1.3 times the record's at 80k and 160k. Its
  script is not in the repository. It probably used pyradmc-study's MLC-fan beamlets
  (`studies/tg119/fmo.py`) rather than open bixels; that difference is not resolved.

**2. Realistic histories per beamlet.** Criterion: **the optimized plan's Monte Carlo
sigma in the target reaches 1 %**, as the median per-voxel sigma over the local dose,
measured from the two replicas. The cross-check is AGENTS.md section 1's 2 to 3 % per
beamlet: the median, over columns, of each column's median sigma over its voxels above
half its maximum. The criterion is the planner's: the target DVH of the optimized plan
is the number they act on. The column criterion is the engine's accuracy target and is
stricter at the plan level, since every target voxel collects several beamlets. Nine
fields, 3 x 3 x 2.5 mm, 5 mm bixels:

| histories / beamlet | 25k | 50k | 100k | 200k | 400k | 800k | 1.6M |
|---|---|---|---|---|---|---|---|
| column sigma above half max | 9.0 % | 6.5 % | 4.5 % | 3.3 % | 2.3 % | 1.6 % | 1.2 % |
| plan sigma, target, uniform | 3.1 % | 2.2 % | 1.5 % | 1.3 % | 0.81 % | 0.62 % | 0.39 % |
| plan sigma, target, optimized | 3.3 % | 2.5 % | 1.8 % | 1.5 % | 0.97 % | 0.76 % | 0.52 % |
| plan sigma, NT 1-10 % band, optimized | 21 % | 14 % | 9.8 % | 7.0 % | 4.9 % | 3.5 % | 2.4 % |

**Realistic is therefore 1e5 to 5e5 histories per 5 mm beamlet on a 3 mm grid**: 2 % in
the target of the optimized plan at about 8e4 (1e5 is the lower end), 1 % at 4e5, and
the columns' 3 % / 2 % at 2.3e5 / 5.5e5. The water record's 1e6 histories lies above
that range by a factor 2; its column reaches 2 % at 8e5 on its smaller voxels. 4e5 is
the reference point below. These counts scale about inversely with the voxel volume, and
with the beamlet area at the same histories per unit area (a 1 cm beamlet needs about 4
times the histories of a 5 mm one). The correlated Dij's plan-wide fluctuations are much
larger than an independent Dij's at the same histories. The seed-to-seed spread of the
uniform plan's target mean was 0.91 / 0.43 / 0.11 % at 25k / 200k / 1.6M (16 seeds),
against 0.09 / 0.04 % for `correlated=False` at 25k / 200k (8 seeds); it falls as
1/sqrt(N) in both. The per-voxel sigma is the same in both modes within 10 %.

**3. The rules on the TG-119 plan.** Nine fields; mean of two replicas (their half
difference is at most 0.1 % of Rx for target and core and 0.4 % for the body, often
0.0). "Uniform" is truncated minus untruncated, same weights. "Optimized" is the plan
optimized on the truncated matrix: what it shows (planned) minus what its weights
deliver on the untruncated matrix. Target and core in % of Rx; body and bands relative:

| histories / beamlet | rule | uniform: target mean / core mean / body / NT 1-10 % | optimized, planned − delivered: target mean / D98 / core mean / body / NT 1-10 % / NT 0.1-1 % |
|---|---|---|---|
| 100k | hard 1e-3 | −3.40 / −3.31 / −6.7 / −32.6 | −2.68 / −2.75 / −2.71 / −6.8 / −34.6 / −50.8 |
| 100k | hard 3e-4 | −0.45 / −0.43 / −1.0 / −5.3 | −0.34 / −0.34 / −0.34 / −1.0 / −5.6 / −8.8 |
| 100k | hard 1e-4 | −0.06 / −0.06 / −0.1 / −0.8 | −0.05 / −0.05 / −0.05 / −0.1 / −0.8 / −1.3 |
| 200k | hard 1e-3 | −5.87 / −5.76 / −11.8 / −57.2 | −4.72 / −4.64 / −4.87 / −11.9 / −61.6 / −87.9 |
| 200k | hard 3e-4 | −0.91 / −0.88 / −2.4 / −13.1 | −0.68 / −0.70 / −0.70 / −2.4 / −14.2 / −22.9 |
| 200k | hard 1e-4 | −0.14 / −0.13 / −0.4 / −2.3 | −0.10 / −0.10 / −0.10 / −0.4 / −2.6 / −4.3 |
| 400k | hard 1e-3 | −7.58 / −7.50 / −14.4 / −67.8 | −6.23 / −6.16 / −6.49 / −14.6 / −74.5 / −99.2 |
| 400k | hard 3e-4 | −1.71 / −1.65 / −5.3 / −30.3 | −1.27 / −1.27 / −1.29 / −5.4 / −34.7 / −57.3 |
| 400k | hard 1e-4 | −0.24 / −0.23 / −0.9 / −5.7 | −0.17 / −0.17 / −0.17 / −1.0 / −6.6 / −11.9 |
| 800k | hard 1e-3 | −8.54 / −8.53 / −15.5 / −70.9 | −7.13 / −6.91 / −7.52 / −15.7 / −78.7 / −99.9 |
| 800k | hard 3e-4 | −2.42 / −2.36 / −8.0 / −46.4 | −1.78 / −1.76 / −1.81 / −8.2 / −54.3 / −87.7 |
| 800k | hard 1e-4 | −0.36 / −0.34 / −2.0 / −12.7 | −0.24 / −0.23 / −0.24 / −2.0 / −15.3 / −30.6 |
| 1.6M | hard 1e-3 | −8.98 / −9.02 / −15.9 / −71.9 | −7.51 / −7.18 / −8.00 / −16.2 / −81.8 / −100.0 |
| 1.6M | hard 3e-4 | −2.86 / −2.80 / −9.4 / −54.4 | −2.09 / −2.09 / −2.12 / −9.7 / −64.7 / −97.4 |
| 1.6M | hard 1e-4 | −0.44 / −0.42 / −3.3 / −22.3 | −0.28 / −0.29 / −0.28 / −3.4 / −27.9 / −59.9 |

The stochastic rule at 1e-3 and at 3e-4 is unbiased in every column at every count:
every mean within 0.01 % of Rx (or relative) of zero. D2 reads up to +0.11 % (1.6M,
uniform), the roulette's noise lifting a high percentile. Lower counts (25k / 50k)
follow the same pattern at a sixth / two fifths of the 1e5 values. D2 tracks the mean
within 0.9 % of Rx, core D10 within 1.3 %. At 1e-3 the D98 loses 10 to 20 % less than
the mean in the uniform plans and the same in the optimized ones.

What the planner gets, at the 4e5 reference: optimized on the hard 1e-3 matrix, the plan
shows a 50 Gy target mean and delivers 53.1 Gy (D98 likewise +6.2 % of Rx), the core 6.5
% of Rx (3.2 Gy) more than shown, the body 17 % more. The core's D10 reads 24.6 to 25.1
Gy in the plan, within TG-119's 25 Gy goal, and is 28.3 to 28.4 Gy delivered. In the
1-10 % band it delivers 3.9 times, and in the 0.1-1 % band more than 100 times, what the
plan shows. Against the plan optimized on the untruncated matrix (both delivered):
target +6.2 % of Rx, core mean +4.9 %, body +7.0 %, bands +7 to +9 %. The 1e-3 plan
therefore delivers more than intended everywhere, by about the target's overdose. Hard
1e-4: target +0.17, core +0.15, body +0.24 %. Stochastic 1e-3: target and D98 exact, but
core +0.64 % of Rx, body +1.0 %, 1-10 % band +3.1 % (at 1.6M: +1.6 / +2.5 / +8.3 %). The
optimizer finds the roulette's noise in the normal tissue and trades against it.
Stochastic 3e-4: core +0.14 (0.06), body +0.02 (0.10), 1-10 % band +0.1 (0.4) %, the
untruncated plan within its replica spread.

**4. Does the photon bias saturate? Yes, late and high.** Hard 1e-3, uniform weights,
target mean / body in % (one replica above 1.6M):

| histories / beamlet | 25k | 100k | 400k | 1.6M | 3.2M | 6.4M | 10M | 30M |
|---|---|---|---|---|---|---|---|---|
| TG-119, nine fields, 3 mm | −0.56 / −1.0 | −3.40 / −6.7 | −7.58 / −14.4 | −8.98 / −15.9 | −9.24 / −16.1 | −9.34 / −16.2 | | |
| water field, target 10-16 cm, 2.5 mm | −0.38 / −0.7 | −2.43 / −4.6 | −7.78 / −16.2 (3e5) | −11.62 / −22.1 (1e6) | −12.81 / −23.1 (3e6) | | −13.19 / −23.4 | −13.34 / −23.5 |

The curve is sigmoid in log N. On TG-119 it reaches half its plateau near 1.5e5, 80 % at
4e5 and 90 % at 8e5. At hard 1e-4 the target saturates at about −0.5 % (TG-119 −0.48 /
−0.50 % at 3.2M / 6.4M; water −0.55 / −0.54 / −0.50 % at 3e6 / 1e7 / 3e7), but the body
keeps falling (TG-119 −3.3 / −4.3 / −4.9 % at 1.6M / 3.2M / 6.4M; water −9.2 % at 3e7).
Unlike VHEE (about 96 % of a column above 1e-3, saturated by 3e4), a 5 mm photon beamlet
carries a broad scatter tail. At 1e-3 its converged tail is 9 to 13 % of the target dose
and 16 to 23 % of the body's, and it is reached only near or above realistic statistics.
The hard matrix *shrinks* as the statistics improve (18k → 8k entries per column from
1e5 to 1.6M at 1e-3), because lone tail hits stop clearing the threshold.

**5. What each rule stores, and the noise the stochastic rule adds.** Stored entries,
millions (thousands per column), and bytes at the stored 24 B per entry. Stochastic
counts are the expectation (exact over the draw). Nine fields, 2865 beamlets; the
36-beam arc (11358 beamlets) at 4e5 and 1e6:

| histories / beamlet | untruncated | hard 1e-3 | hard 3e-4 | hard 1e-4 | stochastic 1e-3 | stochastic 3e-4 | stochastic 1e-4 |
|---|---|---|---|---|---|---|---|
| 100k | 156M (54k) 3.7 GB | 53M (18k) 1.3 GB | 109M (38k) 2.6 GB | 137M (48k) 3.3 GB | 94M (33k) 2.3 GB | 131M (46k) 3.2 GB | 147M (51k) 3.5 GB |
| 200k | 263M (92k) 6.3 GB | 39M (14k) 0.9 GB | 143M (50k) 3.4 GB | 208M (73k) 5.0 GB | 112M (39k) 2.7 GB | 194M (68k) 4.7 GB | 234M (82k) 5.6 GB |
| 400k | 420M (147k) 10.1 GB | 29M (10k) 0.7 GB | 142M (50k) 3.4 GB | 285M (99k) 6.8 GB | 120M (42k) 2.9 GB | 253M (88k) 6.1 GB | 345M (120k) 8.3 GB |
| 800k | 625M (218k) 15.0 GB | 25M (9k) 0.6 GB | 120M (42k) 2.9 GB | 335M (117k) 8.0 GB | 123M (43k) 2.9 GB | 288M (100k) 6.9 GB | 458M (160k) 11.0 GB |
| 1.6M | 859M (300k) 20.6 GB | 23M (8k) 0.6 GB | 107M (37k) 2.6 GB | 336M (117k) 8.1 GB | 125M (44k) 3.0 GB | 307M (107k) 7.4 GB | 545M (190k) 13.1 GB |
| arc, 400k | 1668M (147k) 40.0 GB | 117M (10k) 2.8 GB | 568M (50k) 13.6 GB | 1133M (100k) 27.2 GB | 478M (42k) 11.5 GB | 1004M (88k) 24.1 GB | 1366M (120k) 32.8 GB |
| arc, 1e6 | 2771M (244k) 66.5 GB | 97M (9k) 2.3 GB | 458M (40k) 11.0 GB | 1349M (119k) 32.4 GB | 492M (43k) 11.8 GB | 1172M (103k) 28.1 GB | 1945M (171k) 46.7 GB |

At realistic statistics the hard 1e-3 matrix is a third (1e5) to a fifteenth (4e5) of
the untruncated one, and shrinks further. Hard 1e-4 costs 2.6 (1e5) to 10 (4e5) times
hard 1e-3, 13 to 15 times above (VHEE: 2.1 to 3.3). Stochastic 3e-4 costs 0.86 to 0.96
times hard 1e-4, stochastic 1e-3 1.8 to 5.4 times hard 1e-3. A 6 MV arc at 4e5 is 27 GB
at hard 1e-4: `run_dij` needs about twice that in host memory, and `run_dij_device`
holds it on a 48 GB card only.

Roulette sigma against the plan's Monte Carlo sigma, median per voxel over the local
dose, optimized plans. Stochastic 3e-4 was optimized at 4e5 only; its other rows are the
uniform plan, whose roulette sigma is 0.75 to 0.9 times the optimized plan's for
stochastic 1e-3:

| histories / beamlet | rule | target | NT 10-50 % | NT 1-10 % | NT 0.1-1 % |
|---|---|---|---|---|---|
| 100k | MC | 1.78 % | 3.43 % | 9.8 % | 18.4 % |
| 100k | stochastic 1e-3 | 0.14 % | 0.38 % | 4.0 % | 8.1 % |
| 100k | stochastic 3e-4 (uniform) | 0.03 % | 0.07 % | 0.72 % | 1.3 % |
| 200k | MC | 1.50 % | 2.35 % | 7.0 % | 13.1 % |
| 200k | stochastic 1e-3 | 0.19 % | 0.54 % | 5.9 % | 12.0 % |
| 200k | stochastic 3e-4 (uniform) | 0.04 % | 0.10 % | 1.2 % | 2.3 % |
| 400k | MC | 0.97 % | 1.70 % | 5.0 % | 9.5 % |
| 400k | stochastic 1e-3 | 0.24 % | 0.68 % | 7.3 % | 15.1 % |
| 400k | stochastic 3e-4 | 0.05 % | 0.18 % | 2.2 % | 4.9 % |
| 800k | MC | 0.76 % | 1.30 % | 3.5 % | 6.7 % |
| 800k | stochastic 1e-3 | 0.27 % | 0.76 % | 8.1 % | 16.7 % |
| 800k | stochastic 3e-4 (uniform) | 0.06 % | 0.21 % | 2.6 % | 5.1 % |
| 1.6M | MC | 0.52 % | 0.88 % | 2.4 % | 4.8 % |
| 1.6M | stochastic 1e-3 | 0.29 % | 0.80 % | 8.5 % | 17.5 % |
| 1.6M | stochastic 3e-4 (uniform) | 0.07 % | 0.24 % | 3.0 % | 6.0 % |

Stochastic 1e-3 stays below the Monte Carlo sigma in the target and the 10-50 % band
throughout; in quadrature it raises the target's sigma by 0.3 % (100k) to 15 % (1.6M).
In the 1-10 % band it reaches it between 2e5 and 3e5 and is 1.5 to 3.5 times it above.
Stochastic 3e-4 stays below the Monte Carlo sigma in every region up to 8e5 (2.2 against
5.0 % in the 1-10 % band at 4e5) and crosses it there near 1.6M. Its noise is roughly
sqrt(t): 3e-4 has about half the 1e-3 sigma. On the arc the roulette averages over four
times the beamlets: stochastic 1e-3 gives 3.2 / 5.6 % in the two low bands at 4e5 (nine
fields: 6.4 / 11.4 %).

**Recommendation, for the maintainer to decide: lower the photon default. Hard 1e-3 does
not hold at realistic statistics.** At 2e5 to 5e5 histories per 5 mm beamlet, a plan
optimized on the hard 1e-3 matrix shows the prescription and delivers 4.7 to 6.2 % more
to the target and 4.9 to 6.5 % of Rx more to the core. TG-119's core goal is met on
screen and missed by 3 Gy delivered. In the 1-10 % band it delivers 2.6 to 3.9 times
what it shows. The size of the error depends on the histories chosen. Two candidates
cost about the same memory, 9 to 10 times hard 1e-3 at 4e5 (6 to 7 GB for nine fields,
24 to 27 GB for the 36-beam arc):

1. **Stochastic at 3e-4 (recommended).** Unbiased at every count in every region. The
   plan optimized on it delivers the untruncated plan within the replica spread (core
   +0.14 % of Rx at 4e5). Its roulette sigma stays below the Monte Carlo sigma in every
   region up to about 8e5 (half of it in the 1-10 % band at 4e5). It stores 0.86 to 0.96
   times the entries of hard 1e-4. Its costs: it changes the default *mode* for photons;
   its noise does not fall with the histories, so it exceeds the Monte Carlo sigma in
   the low-dose bands above about 1e6; and host and device give the same Dij only
   statistically (section 8). The VHEE record found stochastic 3e-4 below the Monte
   Carlo sigma in the 1-10 % band too (1.2 to 1.5 % against 3 %), so one stochastic 3e-4
   default could serve both modalities. That is a design decision of its own:
   `resolve_truncation` resolves only the threshold today.
2. **Hard 1e-4, as for charged beamlets.** Deterministic, no added noise, and one
   threshold for every modality. Target and core stay within 0.10 to 0.24 % of Rx
   (plateau about 0.5 %) and the body within 0.4 to 2 %. But the low-dose bands still
   read low, and more so with more histories: in the optimized plan, planned against
   delivered, the 1-10 % band is −2.6 / −6.6 / −15 % and the 0.1-1 % band −4 / −12 / −31
   % at 2e5 / 4e5 / 8e5. That is the same statistics-dependent bias, moved into the
   region where NTCP and integral-dose objectives operate (AGENTS.md 2.8). It is also
   why the VHEE answer (hard 1e-4: target under 0.1 %, body 0.4 %) does not carry over
   unchanged.

Stochastic 1e-3 is the low-memory unbiased option: 2.9 GB at 4e5, 2.1 to 2.4 times less
than either candidate. Its price is roulette noise above the Monte Carlo sigma in the
1-10 % band from 2e5 to 3e5, and a noise-driven shift of the optimized plan (core +0.64
% of Rx and body +1.0 % at 4e5; +1.6 % and +2.5 % at 1.6M). Keeping hard 1e-3 as the
default is defensible only as a memory floor that a user chooses knowingly, at a bias of
3 to 8 % of the target dose that moves with the histories. Any change of the default
needs, per AGENTS.md 2.8 and section 8, a DVH-endpoint test and a repeat on
heterogeneous geometry (below).

**Not measured, open.**

- A heterogeneous photon plan (lung). TG-119 is water with HU noise, and section 8 warns
  that a homogeneous phantom has been measured about twice as forgiving. Measured on
  2026-12-10, below.
- MLC-collimated beamlets (leaf penumbra and transmission), other bixel sizes on TG-119
  (1 cm only in water), and 10 to 18 MV.
- Stochastic 3e-4 was optimized at 4e5 only; at the other counts its entries and noise
  are from the uniform plan, analytically. Stochastic 1e-4 is analytic only.
- The arc was not optimized: two dense restricted matrices of 165k x 11358 did not fit
  beside the rest. The arc's Monte Carlo sigma (one replica) was not measured.
- A forward run of the optimized plans. The plan sigma here is from replicas of the Dij,
  which is what the planner's dose carries.
- The optimizer's body term ran on the voxels above 20 % of Rx in the uniform plan. At
  most 3 of about 300k voxels outside them reached 30 to 33 Gy in some plans; this
  shapes the plan, not the truncated-against-untruncated comparison of the same weights.
- Why the 2026-11-25 arc's target bias is about 0.77 times this rebuild's (its body
  matches): its setup is not recorded.

**Lung repeat, 2026-12-10.** The precondition the maintainer set for the decision: hard
1e-4 within about 0.5 % of Rx in target and OAR on a heterogeneous plan. matRad's
phantoms in pyRadPlan have no lung case (BOXPHANTOM, HEAD_AND_NECK, LIVER, PROSTATE,
TG119), so the phantom is the perf tier's synthetic thorax
(`tests/perf/test_ct_throughput.py::thorax_hu`; 128 x 64 x 80 voxels of 3 mm: adipose
shell, water interior, two lungs at -750 HU, which the default calibration makes lung
of density 0.25, spine and sternum at 700 HU). Added for the plan: a water-density
spherical tumour of 2 cm radius in the right lung (the target, 1208 voxels), the
ipsilateral lung minus the target as the OAR, and a spinal canal of 0.75 cm radius at
the spine's centre, made water ("cord"). Seven coplanar fields at 0, 51, ..., 306
degrees about the cranio-caudal axis, 6 MV, 5 mm open bixels (808 beamlets), two seed
replicas at 2e5 and 4e5, otherwise as above. The optimized objective: target squared
deviation from 50 Gy (1000), ipsilateral lung overdose above 20 Gy (300), cord above
30 Gy (300), body above 30 Gy (100). Its untruncated optimum: target D98 47.7 Gy,
ipsilateral lung mean 4.2 Gy, cord D2 about 1 Gy. Column sigma 3.1 / 2.2 %, the
optimized plan's target sigma 1.3 / 0.9 % at 2e5 / 4e5. Mean of the two replicas;
their half difference is at most 0.03 % of Rx for target and OARs:

| histories | rule | uniform: target mean / D98 / lung mean / lung D10 / cord D2 / body / NT 1-10 % | optimized, planned − delivered: same columns |
|---|---|---|---|
| 2e5 | hard 1e-3 | −1.95 / −1.73 / −0.55 / −1.00 / −0.69 / −6.2 / −16.3 | −1.16 / −1.04 / −0.34 / −0.62 / −0.47 / −6.5 / −21.3 |
| 2e5 | hard 3e-4 | −0.25 / −0.22 / −0.06 / −0.09 / −0.15 / −1.2 / −3.6 | −0.14 / −0.11 / −0.04 / −0.06 / −0.10 / −1.2 / −4.7 |
| 2e5 | hard 1e-4 | −0.03 / −0.03 / −0.01 / −0.01 / −0.02 / −0.2 / −0.6 | −0.02 / −0.01 / −0.00 / −0.01 / −0.02 / −0.2 / −0.7 |
| 4e5 | hard 1e-3 | −2.57 / −2.39 / −0.98 / −1.59 / −0.86 / −8.5 / −19.6 | −1.56 / −1.41 / −0.62 / −0.98 / −0.52 / −8.9 / −26.3 |
| 4e5 | hard 3e-4 | −0.43 / −0.38 / −0.15 / −0.19 / −0.32 / −2.6 / −7.6 | −0.21 / −0.21 / −0.09 / −0.12 / −0.20 / −2.8 / −10.2 |
| 4e5 | hard 1e-4 | −0.05 / −0.04 / −0.02 / −0.02 / −0.06 / −0.5 / −1.3 | −0.02 / −0.02 / −0.01 / −0.02 / −0.03 / −0.5 / −1.8 |

The stochastic rule at 1e-3 was unbiased throughout (every mean within 0.01). The
0.1-1 % band reads −3.6 / −9.7 % at 1e-4 and −83 / −94 % at 1e-3. Entries at 4e5:
untruncated 88M, hard 1e-3 15M, hard 1e-4 69M (4.6 times), stochastic 1e-3 36M.

**The precondition holds: hard 1e-4 moves target, ipsilateral lung and cord by at most
0.06 % of Rx, uniform and optimized.** This lung plan is *more* forgiving than TG-119
at the same counts (1e-3: −2.6 % against −7.6 % in the target at 4e5, uniform). The
case differs in more than the density: its target is a 4 cm sphere, so few distant
beamlets add scatter to it, and the beams cross 0.25 g/cm³ lung, where the scatter
tail is longer but thinner per voxel. So it does not show that heterogeneity is
harmless in general. It shows that this lung geometry does not break the 1e-4 bound
TG-119 set. In relative terms the planner's ipsilateral-lung mean at 1e-3 was 7 to 8 %
low (4.0 Gy shown, 4.3 Gy delivered at 4e5); at 1e-4, 0.2 %.

**Decided 2026-12-10:** the maintainer made the hard rule at 1e-4 the photon default,
the same rule and threshold as for charged primaries (`DIJ_TRUNCATION_RELATIVE` = 1e-4;
`DIJ_TRUNCATION_RELATIVE_CHARGED` stays, also 1e-4, and `resolve_truncation` keeps
resolving per call, so the modalities can differ again). Stochastic 3e-4, recommended
above, was not chosen; the deterministic rule keeps the target and OARs within 0.24 %
of Rx at realistic statistics and adds no noise. Its cost, recorded with the decision:
about 9 times the entries of 1e-3 at 4e5 histories per beamlet, and low-dose bands
that still read low and more so with more histories (1-10 % of Rx: 2.6 / 6.6 / 15 % at
2e5 / 4e5 / 8e5 on TG-119). The effect on DVH endpoints is pinned in
`tests/dij/test_dij_truncation_dvh.py`. On a 10 x 10 cm field of 1 cm beamlets in 1 cm
voxels at 16000 histories (KERMA, the tail converged), 1e-3 removes 1.7 % of the
target mean and 1.9 % of its D98 and 44 % of an out-of-field OAR's mean; 1e-4 removes
0.08 %, 0.06 % and 2.8 %. Over 20 seeds the ranges were 1.65 to 2.09 % / 1.26 to 2.29 % /
42 to 52 % against 0.06 to 0.10 % / 0.04 to 0.12 % / 2.2 to 3.8 %, so the bounds hold with
margin. Tests that pinned 1e-3 for their own design (tail counts sized for it, the
nine-beamlet DVH gate, the assembler's rule) now pass 1e-3 explicitly. In
`examples/dij_truncation_demo.py` the 400-beamlet field keeps 0.9909 of its plan dose
at 80k under the new default, against 0.937 at 1e-3.

## Correlated sampling and region aggregates, 2026-12-10

The question: the photon TG-119 study above found the uniform plan's target mean ten
times noisier, seed to seed, from a correlated Dij than from `correlated=False` at the
same histories, while the per-voxel sigma agreed. The documented quadrature shortfall
(1.02 / 1.07 / 1.4 at 2 / 1 / 0.5 cm) is a per-voxel number:
`examples/dij_plan_sigma_demo.py` sums per-voxel variances over the field core. How far
off is a reported plan uncertainty for a region aggregate, and what does the correlation
buy?

**Findings**

- **The per-voxel factor holds, but it does not carry over to aggregates.** The empirical
  over quadrature variance, summed over voxels, is 1.02 / 1.09 / 1.60 in the target
  (1.00 / 1.04 / 1.46 above half the maximum) at 2 / 1 / 0.5 cm. That reproduces the
  record. A region aggregate of the same plans is off by far more. The target mean's
  spread is 0.48 / 0.95 / 2.10 % correlated against 0.19 / 0.19 / 0.21 % independent:
  6 / 24 / 102 times the variance. The body integral's is 13 / 48 / 227 times.
- **A correlated aggregate carries the noise of one beamlet's histories.** Corresponding
  histories of every beamlet replay one random sequence, so the columns' contributions
  to a region fluctuate together. The independent noise of each voxel cancels in a sum
  over voxels, but this shared part does not. At equal total histories the independent
  spread does not depend on the pitch. The correlated spread scales as
  `1/sqrt(n_per)` (2.0 and 2.2 from one pitch to the next, at four times `n_per`)
  and with the histories (0.5 cm: 2.10 % at 8e6, 0.96 % at 3.2e7). The cross-column
  factor `A = Var(sum_j r_j) / sum_j Var(r_j)` of the columns' target means `r_j` is
  4.5 / 18 / 75 for 16 / 64 / 256 beamlets correlated, and 1.0 to 1.1 independent.
- **What a user would report.** The library returns only per-voxel variances.
  Propagated to an aggregate with independent voxels, they under-report a correlated
  plan's target mean 5 / 10 / 22 times in sigma, its body integral 9 / 16 / 35 times,
  and its D98 1.8 / 3.5 / 7.6 times. For an independent Dij the same propagation is
  off about 2 times for means (histories span voxels; this is not correlated sampling)
  and right within 20 % for D98 and D2. The bound with all voxels moving together still
  covers a correlated plan's means (0.04 to 0.73 of it). It barely covers or misses
  D98 at 5 mm: 0.95 for one field, 1.09 ± 0.12 for four.
- **Fields computed with one seed are coupled too.** Separate `run_dij` calls with
  one seed share their streams (the `DIJ_ROULETTE_SALT` note). Four fields with one
  seed, 5 mm bixels: target mean 2.80 % correlated, 1.71 % correlated with a seed per
  field, and 0.19 % independent with a seed per field. `correlated=False` with one
  seed for every field is not independent either: 0.35 %, `A` = 4.1 for four fields.
  Its columns of one index share a key in every field. The TG-119 "independent" 0.09 %
  above used one seed for nine fields, so it overstates an independent Dij's spread.
- **Normalizing does not remove it.** The noise is not a common scale. A replayed
  history that interacts deep moves every column's depth dose the same way. At 5 mm
  the spread of D98 / target mean is 1.48 % correlated against 0.35 %, and of the
  downstream OAR mean over the target mean 2.32 % against 0.27 %.
- **The benefit is in comparisons between beamlets, not in plan differences.** A
  beamlet's target dose relative to the field's mean scatters 0.12 / 0.27 / 0.33 %
  correlated against 0.36 / 0.92 / 1.77 % independent. Its OAR-to-target ratio,
  relative to the field's, scatters 0.15 / 0.38 / 0.52 % against 0.51 / 1.35 / 2.74 %.
  The difference of two beamlets' target doses has 0.05 to 0.10 of the independent
  variance. This is what an optimizer trades, and why the noise/bias study's
  renormalized error is lower. Rerun on today's code (`--full`, 32 realizations, six
  levels), correlated over independent RMS error was 0.54 to 0.85 for the renormalized
  OAR D2 and 0.70 to 0.97 for D98. A plan difference after a weight change is *not*
  quieter. For a zero-sum wedge across the field, the target-mean change scatters
  0.090 % correlated against 0.031 % at 5 mm. For a zero-sum random 10 % change it
  is 0.034 % against 0.018 %. Four fields with one seed: wedge 0.171 % against 0.037 %,
  random 0.007 % against 0.019 %. In the study, the predicted change of OAR D2 between
  two optimized plans was 1.02 to 1.52 times worse correlated.

**Setup.** 20 cm water cube, 0.4 cm voxels (the demo's), Warp on CUDA, analytic
cross-sections, `truncation=0` (no truncation bias mixed in), 8 batches, 40 seeds per
mode. Single field: parallel 6 MeV photons, 8 x 8 cm, `BeamletGridSource` at 2 / 1 / 0.5
cm (16 / 64 / 256 beamlets), 8e6 histories per Dij at every pitch. The target is a
4 cm cube at 6-10 cm depth on the axis, and the OAR is a 4 x 4 x 4 cm box at 12-16 cm,
in field. Four fields: 6 MV (Ali-Rogers Varian), SAD 100 cm, gantry 0 / 90 / 180 / 270,
with 5 mm and 1 cm bixels covering the 4 cm central target grown by 5 mm (576 / 144
bixels). Each field is one `run_dij` call, 8e6 histories per plan. The OAR is a
2 x 2 x 4 cm box out of field. Plans have uniform weights. Spreads are the SD over
seeds in % of the metric's mean (± 11 % relative for 40 seeds). "Reported" is the
`variance_csc() @ w**2` quadrature propagated to the metric: with independent voxels
(`sqrt(sum q)/n` for a mean, Gaussian resampling for a DVH point), or with all voxels
moving together (`sum sqrt(q)/n`, one common draw). A direct run of the open field at
the same histories (40 seeds) behaves as the independent Dij: target mean 0.20 %,
per-voxel ratio 1.01.

Single field, 8e6 histories. Spread correlated / independent (% of the metric), then
true over reported for the correlated Dij (independent voxels; all voxels together):

| metric | 2 cm | 1 cm | 0.5 cm | corr. true / reported, 0.5 cm |
|---|---|---|---|---|
| voxel, target (variance ratio to quadrature) | 1.02 / 0.99 | 1.09 / 0.99 | 1.60 / 1.00 | — |
| target mean | 0.48 / 0.19 | 0.95 / 0.19 | 2.10 / 0.21 | 21.8 ; 0.69 |
| D98 (target) | 0.75 / 0.39 | 1.39 / 0.36 | 2.98 / 0.40 | 7.6 ; 0.95 |
| D2 (target) | 0.94 / 0.36 | 1.34 / 0.32 | 2.02 / 0.38 | 5.6 ; 0.70 |
| OAR mean | 0.45 / 0.23 | 0.83 / 0.26 | 1.37 / 0.19 | 13.2 ; 0.42 |
| body integral | 0.19 / 0.052 | 0.36 / 0.052 | 0.78 / 0.052 | 35.3 ; 0.18 |

Four fields, 6 MV: target mean / D98 / D2 / OAR mean / body integral, spread in %:

| bixels | correlated, one seed | correlated, seed per field | independent, seed per field | per-voxel variance ratio, the same three |
|---|---|---|---|---|
| 5 mm | 2.80 / 4.23 / 2.86 / 3.66 / 1.04 | 1.71 / 2.11 / 2.28 / 2.87 / 0.57 | 0.19 / 0.45 / 0.33 / 0.97 / 0.057 | 1.47 / 1.30 / 1.00 |
| 1 cm | 1.64 / 2.12 / 1.78 / 1.59 / 0.64 | 0.86 / 0.98 / 1.02 / 2.09 / 0.33 | 0.19 / 0.40 / 0.28 / 0.76 / 0.057 | 1.21 / 1.02 / 0.99 |

**Pinned** on the reference engine (`tests/dij/test_dij_correlated.py`,
`TestRegionAggregateVariance`), on a 4 x 4 lattice of 0.5 cm beamlets, 12 seeds. `A` is
8.6 to 15.5 correlated (of 16), 0.17 to 3.0 independent. It is 5.9 to 17 times the
per-voxel ratio on the same plans, over 1000 disjoint seed sets. Warp on CUDA gives the
same medians over 200 sets.

**Not measured.** TG-119 itself with 20 or more seeds per mode, and with a seed per
field. Heterogeneous geometry. Electron and VHEE beamlets. Interaction with hard or
stochastic truncation (both off here). Whether a seed per field should be the
adapter's default (it removes the cross-field coupling and the cross-field share of
the optimizer's benefit together).

## Region tallies: an exact plan sigma for a region, 2026-12-10

Maintainer decision (2026-12-10), following the record above: the engines tally, on
request, every column's per-batch dose summed over named regions, and the result turns
that into a plan's region mean or sum with a sigma from the batches. API:
`run_dij(..., region_masks={name: boolean mask on the scoring grid})` on the reference
engine and on Warp (`run_dij` and `run_dij_device`); `DijResult.region_tallies` holds a
`RegionTally` per region, `batch_sums` of shape `(n_beamlets, n_batches)` in the Dij's
units (MeV/g per history of the batch, summed over the region's voxels);
`DijResult.region_dose(region, weights, statistic="mean" | "sum", unit=...)` returns
`(estimate, sigma)`. The other proposals of that record (a seed per call, a forward-run
plan sigma, a change of default) were not approved.

**Why it is exact.** Batch `b` of every column draws the stream keys `r` in `[b *
per_batch, (b + 1) * per_batch)` (correlated) or `j * n_per + r` (independent), so no key
is in two batches (pinned on the reference engine, both modes). The batches are
therefore independent realizations of the whole matrix, and the spread of `sum_j w_j
batch_sums[j, b]` over `b` carries the cross-column and the voxel covariance. The sigma
has `n_batches - 1` degrees of freedom. It is for linear aggregates only (a mean, a sum,
an integral over voxels); a DVH point is not linear in the columns.

**Semantics: untruncated, by choice.** Truncation is decided on the finished column (its
maximum, its mean), so a per-batch truncated tally is not defined. The tally is taken
from the batch dose before it: on the reference engine from the scorer's batch dose, on
Warp from each batch's quanta map before the fold consumes it, with the fold's own
arithmetic. Its batch mean is the region sum of the untruncated matrix (pinned at
rel 1e-12 against a `truncation=0` run of the same seed, hard and stochastic). The
stored matrix's region sum differs from it by the truncation: -0.009 % for the target
mean in `examples/dij_region_sigma_demo.py` at the shipped hard 1e-4. The sigma does not
contain that bias, nor the stochastic mode's roulette noise.

**Measured.**

- *The sigma is honest.* Over 1000 disjoint 12-seed sets on the reference engine (4 x 4
  beamlets of 0.5 cm, a weighted plan's target mean, 4 batches): seed variance over the
  mean helper variance 1.02 (correlated) and 1.03 (independent) on average; 200 sets on
  CUDA, 1.06 and 1.07. The helper's variance is 11 to 15 times a sigma that drops the
  cross-column covariance for correlated columns, 0.4 to 1.8 times for independent ones.
- *Plan scale* (the demo: 256 beamlets of 5 mm, 8e6 histories per Dij, 16 seeds), sigma
  of the target mean in % of it, truth / `region_dose` / quadrature with independent
  voxels: independent Dij 0.17 / 0.20 / 0.10, correlated 1.50 / 1.64 / 0.10.
- *Ref against Warp*: per-batch plan means over three depth slabs, Hotelling with
  unequal covariances, false alarms 4 of 300 seeds on CUDA and 2 of 150 on the cpu at
  alpha 0.01.
- *Cost, default path (no masks).* Nothing is allocated or launched; the region kernels
  are a module of their own (`pyradmc/backends/warp/region_tally.py`), `kernels` and
  `Tables` are unchanged. On the perf-tier workload (64^3 water, 100 beamlets of 2 cm,
  4e5 histories each, 8 batches, groups of 50; RTX A6000, no other compute process),
  four interleaved rounds of one process per version, three runs each: base (bb2b99f)
  0.648 / 0.694 / 0.685 / 0.681 s, this branch 0.633 / 0.679 / 0.717 / 0.675 s; paired
  ratios 0.98 / 0.98 / 1.05 / 0.99, median 0.985. No slowdown is resolved; the round to
  round drift is 5 %. The Dij perf tier, base saved then the branch compared: CUDA mean
  650 ms against 690 ms, cpu 1712 ms against 1677 ms (one process each).
- *Cost with masks*, same workload, median of the four process medians over the base's
  0.683 s: one region (the whole grid, 262k voxels) 0.691 s, +1.2 %; two (plus a
  6 cm target) 0.697 s, +2.0 %; three (plus a 4 cm OAR) 0.697 s, +2.1 %; five (plus
  two slabs, 349k voxels in all) 0.705 s, +3.2 %. Per batch and region the tally is one
  indexed pass over `group * region voxels` quanta and two launches, so its share falls
  with the histories per batch. A first version with fixed 1024-voxel chunks ran small
  regions latency-bound (three regions +9 %); the chunk is now about a 256th of the
  region, 32 to 1024 voxels.
- *Memory.* Host: `n_regions * n_beamlets * n_batches` float64. TG-119 with nine fields
  of 5 mm bixels (2865 beamlets), five regions, 8 batches: 0.92 MB. Device, per shard:
  the voxel lists (int32, 1.9 MB for TG-119's 468613-voxel body), a tally of
  `n_regions * group * n_batches` float64 (0.33 MB at a group of 1024) and a partial-sum
  scratch of `group * max chunks` float64 (3.8 MB). That is under 0.1 % of the group's
  dense maps (24 bytes a voxel and column, 12.6 GB at 1024 columns of 512616 voxels).
  The device-resident Dij's memory plan does not book these few MB.

**Open.** DVH points have no exact route: a jackknife over per-batch plan doses would
need batch-resolved columns (proposal 2 of the record above, not approved). Mass-weighted
integrals (energy) would need a mass-weighted tally. The cpu cost was not measured under
controlled conditions (AGENTS.md section 8).

## Analytic data for the low-Z media, 2026-12-03

Maintainer decision: the analytic source covers air and the ICRP tissues as well as
water, from 25 keV to 1 GeV, so the air gap and the fast-tier tests no longer need a
library or a stand-in. The electron side was already material-general. The photon side
needed a per-material photoelectric anchor and a pair channel that extends past 20 MeV.

**Pair: the complete-screening limit times an interpolated ratio, not a wider
polynomial.** Each candidate was tested against every XCOM grid point from 1.03 MeV to
1 GeV for all five media. A polynomial in `ln E` cannot follow both the threshold rise
and the approach to the limit. The ratio to `(7/9)/X0` (Tsai's `X0` from the
composition; water's 36.08 g/cm² is the PDG value), with the threshold shape
`(1 - 2m/E)^3` factored out, varies slowly. Linear interpolation of that ratio leaves up
to 0.9 % of the total with 11 anchors and 0.4 % with 20. PCHIP through 12 anchors leaves
0.15 % on the pair channel and 0.12 % on the total, so that is what ships. It runs only
on the host, since kernels see flattened tables, so scipy's interpolator is fine.

**Photoelectric: a two-anchor power law per material** (50 and 150 keV, exponent 3.15 to
3.30). A three-anchor log-quadratic did no better above 150 keV. Below 150 keV the error
is the Klein-Nishina neglect of binding, 9 to 13 % on the incoherent channel at 30 keV,
not the photoelectric form.

**Water recalibrated (option a).** The water pair fit used to absorb coherent scattering
because it was fitted to totals that included it, while the other media's pair is
XCOM's own column. Keeping water bit-identical would have left one backend with two
decompositions, which AGENTS.md section 8 forbids. The cost, measured in water on the
GPU: 18 MeV photons move by up to −0.66 % of the maximum dose (4.1 σ); 2 and 6 MeV
photons and 12 MeV electrons stay within their noise (0.2 %, 0.36 %, 0.15 %). Tungsten
stays tabulated only: its K edge at 69.5 keV is above PCUT, where no smooth law follows.

**A Fano gate failed after the change, and it was not the change (2026-12-04).** With
the low-Z media in place, `test_fano_magnetic[0.5-2cm-air]` failed at the fixed seed:
the field moved the ratio by -1.53 % against the 1 % gate, where it had been -0.75 %.
Loading only the water row reproduced the old number to the digit, which first pointed
at Warp's shared inverse-range grid (sized to the largest range among the materials). A
seed study then ruled out a bias. Five seeds each: baseline -0.88 % (sd 0.36 %), branch
-0.94 % (sd 0.50 %), difference 0.06 ± 0.27 %. Any change to the tables perturbs every
trajectory, so the earlier pair of numbers were two realizations of the same physics.
The gate is marginal on develop already (2 of 5 seeds cross it), and the test's per-run
sigma is two to three times smaller than the seed-to-seed scatter. Neither a per-material
range grid nor a precision change to the substep loss was made, because nothing showed
a bias they would remove. The open items are in AGENTS.md section 8.

## Air outside the grid, 2026-12-02

Maintainer decision: the air between a VHEE nozzle and the patient is world data, an
`AirGap` box, not voxels, and is crossed by one of two models selected per process
(AGENTS.md 2.10). Option A transports through the air with the full physics. Option B
crosses in one analytic step. The intended defaults are B for a Dij and A for a forward
run. B landed first: Fermi-Eyges per plane (the Eyges moments of a homogeneous slab),
the CSDA inverse for the energy, sampled at the grid surface. It lives where both
engines used to fly vacuum, so an engine without an air gap, or one pinned to
`"vacuum"`, is bit-identical to before. The other two options were rejected. A
source-side correction cannot see where the grid is, nor the scattering power of the
source's air. A two-stage phase space breaks per-beamlet tagging and correlated sampling.

The `air_gap` row is the first process whose `"auto"` does not key on energy. It keys on
the world (`world_absent="vacuum"`) and the entry point (`auto_dij`). Both rules live in
`PHYSICS_MODELS` with the others.

**The default path, as AGENTS.md section 8 asks (2026-12-02).** The analytic arm is
compiled into its own electron kernel through `wp.static`, and its data rides on
`ElectronModelTables`. The default kernel's generated CUDA is identical to the
baseline's (e0dd2f4) once variables are renumbered, apart from one compile-time `false`
constant that guards nothing. The photon kernel is identical. The only other change is
one `int32` field on `Tables` (`air_gap_model`): the same kind of field as the three
model codes there, which were measured as costing nothing. The interleaved CUDA timing
on the development laptop could not resolve anything. Over 8 rounds of best-of-5, the
median branch/baseline ratios were 1.021, 1.014 and 1.013 (12 MeV electrons, 6 and
18 MeV photons), with per-round standard deviations of 0.31, 0.05 and 0.20 from the
machine's power-state drift (section 8). Timed on stable hardware on 2026-12-04: the
`Tables` field cost 1.5 to 2 % and was moved to the host ("Performance at VHEE
energies, and the default path on CUDA", above).

**Option A, the transported air, 2026-12-04.** `air_gap="transport"` makes the box
minus the grid one more region of both step loops, with the voxels' physics in a
homogeneous medium and no voxels. `"auto"` now resolves to it for `run`, and stays
`"analytic"` for `run_dij`. Navigation is two boxes: from a point in the air the
region ends where a straight path enters the grid or leaves the box
(`air_region_distance`), and that surface takes the voxel face's place in the
electron substep cap, the second-chord rule and the crossing nudge along the face
normal, so the boundary handling is the voxels' own. Photons are tracked analogically
in the air (its own total cross-section against the region's surface), by Woodcock in
the grid; a Woodcock flight leaving the grid restarts from its surface, which the
memoryless free path makes exact. Energy left in the air goes to the escaped ledger,
so the books close as before. The exterior-air long steps were not reused: they exist
to lift the gyration cap inside voxels under a field, and the air outside the grid is
field-free, as the vacuum there always was. One parameter is new,
`AIR_SUBSTEP_MAX_CM` (5 cm; the maintainer confirmed the value on 2026-12-04 and asked
for it to be configurable, so it is the default of `AirGap.max_substep`): without it a 15 MeV electron crossed 100 cm of air in one
hinge, whose lateral second moment is right but whose shape is not (interquartile
variance 0.47 of Fermi-Eyges); with it the spread is Gaussian to the measurement's
resolution (table in its docstring). Measured checks: the per-plane lateral variance
of a 15 MeV pencil after 50 cm of air is the Fermi-Eyges value at the unrestricted
scattering power, the mean energy the CSDA one; a water "air" box around a small
water grid returns what water voxels return, reference against Warp agrees on CPU and
CUDA, and the default kernels' generated CUDA is unchanged apart from dead
compile-time constants. At 2 million histories the water box resolves a step-size
effect: at the shipped substep fraction a 10 MeV electron field gets +0.4 to +0.7 % in
the deeper layers of the small grid against water voxels (chi-squared 155 on 64
voxels), because substeps in the box are not cut at the 1 cm faces. That is the size
of the voxels' own dependence on voxel size (0.5 cm voxels move the last layer by
-0.7 %), and at substep fraction 0.05 the layers agree within 0.13 % (chi-squared 76
on 64), which the validation tier gates. A 100 MeV spot after 50 cm of air
(`examples/air_gap_demo.py`) shows what the forward run and the Dij differ by: 2 %
more skin dose on the axis and 5 to 10 % less 0.5 cm off it under transport (the
Goudsmit-Saunderson core and tail against the analytic Gaussian, and air-made delta
rays), depth doses within 1 %. Comparing A with B exposed an error in B: the analytic
crossing sampled each projected plane with the whole polar mean square `T L`, a spot
√2 too wide; it now takes half, as the Fermi-Eyges projected moments say
(`fix(physics)` before the model). With that, A and B agree at the grid face within
the hard-collision share of the scattering power B leaves out (4 % of the variance in
air at 15 MeV).

## Energy domain and append-only grids, 2026-11-12

Groundwork for energies above 20 MeV, without a scope change: AGENTS.md sections 1 and 6
still describe a 1 to 20 MeV photon engine.

**A source declares its energy domain and the engine refuses to go past it.** Above the
data's top, three places used to answer anyway. The restricted-range lookup clamped to
64 MeV, a tabulated source clamped to its compiled grid top, and the analytic fits
extrapolated. Each is a silent transport bias of the kind section 2.6 rules out.
`energy_max` follows the `n_materials` pattern: unbounded by default for test
instruments, overridden by every calibrated source, and checked at the table build and
at each engine run entry. The only slack is `DOMAIN_EDGE_RTOL = 1e-5`, which covers the
Warp table margin (`1 + 1e-6`). It is a rounding allowance, not an extrapolation licence.

**The grid layout is fixed by a reference span, not by its top.** `geomspace(lo, e_max,
n)` moves every node when `e_max` changes, so a table widened for one high-energy source
would perturb every lower-energy result. The compiled, restricted-range and CSDA grids
take their spacing from a fixed reference span (30, 64 and 30 MeV) and append nodes
above it. The historical grids are reproduced exactly, and a wider grid only adds nodes.
The per-run kernel tables (`build_cross_section_tables`) still span `[cut/2, run
e_max]` with 2048 nodes. They have always varied with the beam energy, and their
interpolation error stays a few 1e-5 at 250 MeV, so they were left alone.

There is **no automatically cached compiled table** to content-address. `--output` names
the file. The two automatic caches already key on what they hold: the EPICS libraries by
SHA-256, and the GS grid by a construction-identity digest.

**Radiative stopping above 20 MeV: interpolated ESTAR ratio, not a wider fit.** Tested
against every ESTAR point from 20 MeV to 1 GeV for all seven registry media. Linear
interpolation of `g = S_rad / (E + m c^2)` in `ln E` between anchors at 30, 50, 100, 200,
500 and 1000 MeV is within 0.25 %. Monotone cubic (PCHIP) interpolation reaches 0.06 % but
was not adopted: it is smoother than the data needs and adds a scipy call to an
oracle-side formula. Anchors at 50, 100, 200, 500 and 1000 MeV alone give 0.57 %. The
existing log-quadratic, extrapolated, is 26 % to 110 % off over the same range. `g` is
the right variable because it tends to the constant `1/X_0` under complete screening,
which is also what justifies holding it constant above 1 GeV.

**The water 20 MeV radiative anchor was a transcription error, now corrected.** The
registry had 0.4008 MeV cm^2/g, and ESTAR (retrieved 2026-11-12) gives 0.4086. Every other
anchor in the registry matches ESTAR to the printed digit, apart from water at 10 MeV
(0.1813 against 0.1814), which was left as it is. The error survived because the test
tables that "pinned it to ESTAR" had been copied from the registry. The check now uses
an independent retrieval (`test_registry_low_anchors_are_the_estar_values`).

The fix was a maintainer decision. It moves water's radiative stopping by about −1 % at
2–6 MeV and +1.95 % at 20 MeV, closer to ESTAR at every energy. That is at most +0.32 % of
the total stopping power at 20 MeV and under 0.05 % below 8 MeV, and under 0.05 % in the
CSDA range from 6 to 20 MeV. That is too small to resolve in a transport-level dose
comparison, so none was run.

## Compiled tables widened at launch, 2026-12-04

Maintainer decision: no 300 MeV default table. A run above a compiled table's top runs
on **the same table, compiled wider**, which the engine obtains at launch. This
supersedes "no automatically cached compiled table" in the 2026-11-12 record above.

- **The file says how it was built.** The manifest carries a recipe: strategy, PCUT,
  ECUT, `delta_cut`, the reference node count and grid rule, `e_max`, the materials, the
  SHA-256 of the two EPICS files, the dtype, the format version and the compiling
  build. It is an optional key, so the format stays version 2: old files load, and
  older builds read new ones. A table without a recipe is not widened; its domain error
  names the `--e-max` to recompile with.
- **The ladder is 100, 300 and 1000 MeV.** The run's ceiling is rounded up to the next
  rung, so nearby energies share one cache entry (every ceiling from 100 to 300 MeV,
  so the upper VHEE range with its positron margin, shares one table). The ladder stops at 1 GeV because the radiative stopping
  of the default strategy is anchored on ESTAR, which ends there; EPDL and EEDL would
  reach 100 GeV. A wider table costs compile time and a few MB, nothing per run: the
  kernel tables span the run's own energies. A single 1 GeV rung was the alternative.
  It is simpler, but every first VHEE run would then compile 1013 photon and 1259
  electron nodes above the 2048-node reference span, against 348 and 433 at 100 MeV and
  665 and 827 at 300 MeV.
- **The cache is content-addressed and write-once.** The key is the digest of the full
  widened recipe; the compiling build is part of it, so a release never reuses another
  release's entry. Entries are written to a temporary file and hard-linked into place,
  so an existing entry is never rewritten. `PYRADMC_TABLE_CACHE_DIR` relocates the
  cache, which defaults to `~/.cache/pyradmc/tables`.
- **The widened table must be the user's table, checked.** It must repeat every node
  and value of the original, bit for bit; otherwise the compiler has changed since the
  original was built and the run is refused. Only libraries matching this release's
  pinned digests are compiled from, and a run never downloads.
- **Lookups below the original top are bit-identical.** The lookup's inverse spacing is
  now taken over the 30 MeV reference span when a recipe is present. Before, the spacing
  over the full span differed in the last bits between a 30 MeV and a wider table, and
  moved the reference transport by up to 2e-13 relative (measured on a 6 MeV electron
  pencil in the fast tier). A 30 MeV table's spacing is unchanged, and so is that of a
  file without a recipe. One edge remains: the restricted-range and bremsstrahlung-step
  grids (64 MeV reference) each have an interval straddling 30 MeV, which reads the
  narrow table's clamped value above its top. Queries above 29.96 MeV (range) or 29.8
  MeV (bremsstrahlung step, used only under an explicit `"bethe-heitler"` at or below
  the threshold) differ by about 1e-9 relative between the two tables. Matching them
  would move the 30 MeV table's own numbers, so that was not done.
- **The engine hands the run to a sibling.** The sibling is the same engine built over
  the widened source, so every table, grid and majorant is derived from the widened
  table by the ordinary construction path. The engine keeps it per rung, records the
  widening in `RunProvenance.cross_section_extension`, and logs it at INFO.

## Stochastic Dij truncation, 2026-11-25

**The hard truncation's bias depends on the statistics, so a second mode was added
rather than a new threshold.** Measured on a TG-119 arc, the default 1e-3 cut kept
0.992 / 0.979 / 0.947 / 0.894 of the body dose and 0.997 / 0.992 / 0.980 / 0.962 of the
target dose at 20k / 40k / 80k / 160k histories per beamlet, while the untruncated matrix
moved by under 0.03 %. A lone hit in a tail voxel clears the threshold at low statistics
and survives; a converged tail sits below it and is dropped whole. Lowering the
threshold would only move the onset. The maintainer approved an opt-in mode that
removes the bias; the default stays `"hard"`.

**The rule is Russian roulette on each sub-threshold entry** (Thieke, Nill, Oelfke,
Bortfeld, Med. Phys. 29 (2002) 676, doi:10.1118/1.1469633): kept with probability
`m / t`, stored as `t`, sigma `sqrt(s^2 t / m + t (t - m))`. Storing exactly `t` makes
every stored tail value the same and keeps the expectation exact; the sigma makes the
expected stored variance the entry's total variance, so a quadrature plan sigma from an
independent Dij stays unbiased in expectation (pinned with exact oracles over 400
roulette seeds on host and device: z = -1.19 / 0.63 and -0.18 / 0.54).

**What the measurements say, both sides** (`examples/dij_truncation_demo.py`, 400
beamlets of 0.5 cm, 10 x 10 cm field, 6 MeV, water, independent columns, CUDA):

| histories / beamlet | hard: plan dose kept | hard: kept above 50 % max | stochastic: kept | entries hard / stochastic |
|---|---|---|---|---|
| 5k | 0.981 | 0.995 | 1.0000 | 0.64M / 0.94M |
| 20k | 0.953 | 0.988 | 1.0000 | 0.62M / 1.40M |
| 80k | 0.937 | 0.983 | 0.9999 | 0.52M / 1.58M |

Per-voxel sigma relative to the local dose, median per dose bin (unit weights):

| dose / max | 20k: MC | 20k: roulette | 80k: MC | 80k: roulette |
|---|---|---|---|---|
| 3e-4 to 1e-3 | 22 % | 37 % | 11 % | 42 % |
| 1e-3 to 3e-3 | 16 % | 22 % | 8 % | 26 % |
| 3e-3 to 1e-2 | 12 % | 11 % | 6 % | 15 % |
| 1e-2 to 3e-2 | 8 % | 4.6 % | 4 % | 6 % |
| 3e-2 to 0.1 | 6 % | 2.0 % | 3 % | 2.7 % |
| 0.1 to 0.3 | 3.6 % | 0.6 % | 1.8 % | 0.7 % |
| 0.3 to 1 | 1.6 % | 0.1 % | 0.8 % | 0.13 % |

The roulette's sigma does not fall with the histories, the Monte Carlo sigma does, so
the stochastic mode trades a bias that grows with the statistics for a noise that
dominates the low-dose region once the statistics are good. The analytic roulette
sigma was checked against the realized difference of stochastic and untruncated
matrices in every bin (|z| <= 1.5). No default was proposed on this evidence.

**Implementation choices.** The draw is keyed, not streamed, so that it is a pure
function of `(seed, global column, voxel)`: the host takes the `v`-th uniform of the
NumPy stream `(seed ^ DIJ_ROULETTE_SALT, j)`, the device a two-level counter hash
(`keyed_uniform`), both off the transport streams by the salt. A device decision has to
come out the same in the count pass and in the compaction pass; recomputing it from the
key costs one hash per tail entry per pass and no dense mask. The sparsify kernels
compile without fast-math for the same reason. The rule compiles in float64 through a
scalar handles alias (`Float64`), because the dose maps are float64 and a float32
instantiation would round the stored threshold; Warp types bare literals as float32, so
the rule writes them as `Float64(...)`. Porting the device hash to the host to make the
two bit-identical was considered and not done: it would create a cross-target stream
contract that AGENTS.md section 2.3 rules out.

## Device-resident Dij memory, 2026-12-04

**The defect.** `run_dij_device` keeps every beamlet group's compacted block on the
device and concatenates them there; the automatic group size budgets the dense group
maps and the queues, not that output. Reproduced on the RTX A6000 with the 200 MeV
water plan of the Dij-size record above (400 spots, 2.07e6 voxels, 1e5 histories per
spot, `truncation=0`, a 6.02 GB matrix), Warp mempool high-water marks:

| run | group | after the group loop | whole call |
|---|---|---|---|
| before, explicit group | 50 | 12.38 GB | 15.91 GB |
| before, 16 GB free (emulated) | auto: 120 | 16.04 GB | 16.09 GB |
| after, explicit group | 50 | 12.38 GB | 12.38 GB |
| after, auto | auto: 400 | 31.24 GB | 31.24 GB |
| after, 16 GB free (emulated) | auto: 120, then 107, 106 | 15.35 GB | 15.35 GB |
| after, 10 GB free (emulated) | auto: 75 | raised after 75 of 400 beamlets | 7.40 GB |

The concatenation was the peak: after the loop 9.89 GB stayed resident (3.87 GB of
tables, queues and geometry and the 6.02 GB of blocks), and the old code allocated all
three output arrays before releasing any block, a second full copy. On a card with 16 GB
free (emulated by capping the reported free memory; the GPU was shared, so no real
out-of-memory was provoked) the auto group of 120 already exceeded it in the loop: dense
maps of 5.97 GB beside the growing blocks, failing at the last group's compaction after
the whole transport.

**The fix.** Two parts, both scheduling only. The concatenation now builds one array at a
time and releases each block's array once copied, so it needs the matrix plus a third
(32 bytes an entry) instead of twice it. And the device path books its output after every
group (`_DeviceOutputPlan`): against 90 % of the memory free once the transport state is
allocated, plus the dense maps (released before the concatenation), it needs
`dense + 24 * nnz` in the loop and `32 * nnz` to concatenate, with `nnz` projected from
the mean entries per column so far. If the dense maps no longer fit beside the projection
an auto-sized group shrinks for the groups still to come (a reallocation of the dense maps,
milliseconds); if the matrix cannot fit, or the group is explicit, a `MemoryError` is
raised before the next group's transport, naming the projected size, the memory and the
remedies (`run_dij`, a coarser `scoring_grid`, fewer beamlets per call, or an explicit
group that fits). A block is also checked exactly before it is allocated, so a run whose
later columns are fuller than the projection still raises clearly. The emulated 10 GB card
raised after 13.6 s instead of failing after the full transport (about 53 s):

> run_dij_device cannot keep this Dij on cuda:0: after 75 of 400 beamlets it is projected
> at 5.95 GB (247874342 entries of 24 bytes), and holding and concatenating it on the
> device needs 7.93 GB; it may use 7.08 GB (90% of the 3.72 GB free once the transport
> state was allocated, plus the 3.73 GB of dense group maps it can release). Stopped
> before transporting the remaining 325 beamlets. Use run_dij, which assembles the matrix
> in host memory, a coarser scoring_grid, or fewer beamlets per call (about 356 fit).

(Quoted with the final wording; the run itself printed the same numbers.) The largest
matrix the route now holds is about three quarters of that budget, roughly two thirds of
the memory free beside the transport state, against about half before: estimated, not
measured, about 31 GB instead of 19 GB on the A6000 at 200 MeV.

**Not done.** Reserving an output share in the auto group size: the output is unknown
before the transport, so any reserve would narrow every group, costing launch width on
the matrices that fit. It is not needed for the first group: with one lane a group's
block is at most its own dense maps (24 bytes per kept entry against 24 bytes per voxel),
and the auto size leaves about as much free as it gives the maps, so the projection is
there before the second group. A host round trip in the concatenation would bring the
peak to the matrix itself, but it is exactly the copy this route exists to avoid.

**Bit identity.** Every completed run above hashed (SHA-256 of `indptr`, `indices`,
`dose`, `sigma`) identically to the unfixed group-50 run. `tests/dij/test_dij_device_memory.py`
pins the shrunk run against other groupings and chunk sizes, hard and stochastic, on CPU
and CUDA (two batch lanes included), and the early raise; the plan's arithmetic is pinned
in `tests/unit/test_dij_device_output_plan.py`. `run_dij` is unchanged.

## Clinical-screening GS nodes, 2026-12-10 (awaiting the maintainer's decision)

**Follow-up:** the maintainer approved bounded A+B after reviewing this study.
The measurement below describes the pre-adoption state; the implementation
and validation outcome are recorded under "Clinical-screening GS integration,
2026-12-10" below.

**Measurement only. Shipped physics, defaults, tolerances and GS cache version 2
are unchanged.** This study starts at `c2d83d1` on `vhee-clinical-gs`.
Experimental constructors and raw results are in the ignored
`local_clinical_gs/` directory of its worktree. Every process pins `PYTHONPATH`
to that worktree; each arm has its own GS cache. The reference transport loop,
production sampler and Warp kernels are untouched.

**Variants.** S is shipped. A uses the existing planar construction, including its
widest-bin law, for previously legacy composition nodes with `Lambda < 300`
and `theta2 <= 0.03` (the input strength `2 Lambda G1`). B keeps the legacy bin means exactly and fits the existing
truncated-Rutherford widest-bin law to that construction's own normalized bin
mean and lower edge, capped at 180 degrees. A+B applies A and then B to the
remaining legacy nodes. Already-planar VHEE nodes are unchanged in every arm.
A includes the tail law on the nodes it replaces: separating that law from the
planar construction would reproduce the previously measured defect.
A cache audit over 5184 shared nodes verifies B's body bins are bit-identical
to S and A's rows outside its criterion are unchanged.
Beyond A's angular boundary, composition remains the legacy Monte Carlo build
below Lambda 300 and the legacy Legendre series above it.

**Planar validity.** This is a conservative construction criterion, not an energy
switch. The leading raw first-moment curvature error is `theta2 / 4`, at most
0.75% at the chosen boundary. Against the converged spherical GS series with
60-digit closed-form Legendre moments, at theta2 0.03 the largest normalized
median / p90 / p99 errors are 0.377 / 0.119 / 0.474%; at 0.1 they are
0.999 / 0.191 / 1.628%. The comparison scans water and cortical bone at
0.2, 0.5, 1, 2, 6, 20 and 30 MeV and theta2 0.003, 0.01, 0.03, 0.1, 0.3 and 1.
These bounds describe the continuous construction, before 512-bin discretization.
The boundary was selected before the main dose measurements. All composition
strengths below 300 qualify above approximately 2.55 MeV in water, 2.55 in lung,
3.12 in cortical bone and 2.35 in adipose; at 1 MeV only Lambda below
75.9 / 76.1 / 55.2 / 86.2 qualifies, respectively. Actual interpolation keys
straddle these energy equivalents.

**Table accuracy.** The scan covers all 3248 keys with
`ix = -72..-44`, `iy = -111..0`, `eta = exp(ix/4)`,
`theta2 = exp(iy/4)`: the bracketing screening columns for 1–30 MeV in water,
lung, cortical bone and adipose, and strengths up to theta2 1. Of these, 1236 have
Lambda at least 1. Their percentile oracle is explicit spherical composition
below Lambda 300 (four fixed seeds, 12500 histories each), and a converged
closed-form spherical series above it. A separate 120-case material/energy
scan uses 1, 2, 6, 12, 20 and 30 MeV and Lambda 1, 10, 100, 299 and 520.
The raw legacy first moment on the actually shipped legacy nodes is
0.6733–1.1741 of exact. A's raw planar moment on selected nodes is
1.000008–1.004435 of exact; normalization removes that mean error.
Before normalization, the legacy P2/P10 deficit ratios span
0.7171-1.2029 / 0.8719-1.2169; on the nodes A replaces, planar ratios span
1.000007-1.003926 / 1.000007-1.001828. B inherits the legacy raw construction.
The normalized higher moments below include the sampled widest-bin law.
All four arms' numerically integrated sampler first moments on the Lambda-at-least-1 scan agree with
the exact anchor within 6.1e-8 relative (numerical tail quadrature).

Across each arm's entire Lambda-at-least-1 scan, the raw deficit-ratio ranges
(including the nodes deliberately left legacy) are:

| Arm | Raw P1 ratio | Raw P2 ratio | Raw P10 ratio |
|---|---|---|---|
| S / B | 0.67329-1.17405 | 0.71711-1.20294 | 0.87193-1.21687 |
| A / A+B | 0.94067-1.12963 | 0.96812-1.07357 | 0.98217-1.01504 |

S/B's low P1/P2/P10 key is (-69,-33); their high P1/P2 key is (-60,-27)
and high P10 key is (-70,-53). A/A+B's low P1/P2/P10 keys are
(-46,-9) / (-44,-7) / (-51,-13), and their high keys are
(-52,-14) / (-52,-14) / (-51,-14). These A/A+B extremes remain legacy.

Worst-node errors below are percentages; percentile errors carry the explicit
oracle's seed SEM where applicable. These are maxima selected from a scan,
not unbiased estimates of a typical error.

| Arm | Median error | p90 error | p99 error | Worst error in 1−P2 | Worst error in 1−P10 |
|---|---:|---:|---:|---:|---:|
| S | +47.48 ± 0.63 | +46.56 ± 1.18 | +45.62 ± 2.45 | +8.90 | +34.46 |
| A | −12.46 ± 0.40 | −12.51 ± 0.74 | −18.57 ± 3.71 | +5.60 | +8.72 |
| B | +47.48 ± 0.63 | +46.56 ± 1.18 | +45.62 ± 2.45 | +7.03 | +28.60 |
| A+B | −12.46 ± 0.40 | −12.51 ± 0.74 | −18.57 ± 3.71 | −4.81 | −8.59 |

The S/B percentile worst keys are (-69,-33), (-67,-45), (-68,-29):
eta 3.224e-8 / 5.316e-8 / 4.140e-8, Lambda 124.66 / 3.884 / 268.03.
A/A+B's median and p90 worst key is (-52,-14), eta 2.260e-6,
theta2 0.030197, Lambda 278.33, just beyond the conservative planar boundary;
their p99 worst key is (-46,-14), Lambda 70.97. These remain legacy composition
nodes. B cannot repair their normalized core: it preserves every body bin.
The higher-moment worst keys for S are (-46,-31) / (-58,-42); for A,
(-70,-30) for both; for B, (-56,-32) / (-67,-45); and for A+B,
(-49,-14) / (-52,-14). The first-moment anchor alone never certified the shape.

**Rare-scatter qualification.** In the remaining 2012 keys with Lambda below 1,
relative percentile errors are undefined at the ballistic atom. S and B have
472 zero-mean rows, whose largest omitted first moment is 4.87e-10 absolute.
A and A+B remove those zero rows, with first-moment error at most 2.16e-12
absolute, but do not make the fixed-bin representation exact: at key (-44,-111)
their relative error in 1−P10 is +62.6%, an absolute 9.40e-12.
When the widest bin's lower edge is zero, the existing fitted law returns
`t = 0`; A+B is therefore not a uniform-percent-accuracy angular sampler at
arbitrarily small Lambda. The node scan does not cover theta2 above 1; the dose
runs and validation gates use their complete reachable grids.

**Step-length invariance.** Constant energy, water and bone at 6 and 20 MeV,
total Lambda 1000, divided into 1, 4, 10 or 100 steps; actual four-node
bilinear rows and the production sampling formula, spherical rotations.
Eight independent samples of 12500 histories per arm; the truth independently
composes 1000 single scatters per history. For 100 steps the median / p90 / p99
relative errors are:

| Medium, energy | S | A | B | A+B |
|---|---|---|---|---|
| water, 6 MeV | +8.0 / +40.1 / −21.1% | −0.7 / +0.0 / −0.9% | −0.1 / +3.3 / +6.6% | same as A |
| water, 20 MeV | +8.9 / +76.6 / −4.3% | −0.7 / −0.0 / −1.1% | −1.3 / −0.3 / +0.6% | same as A |
| bone, 6 MeV | −1.3 / +41.5 / −19.8% | −0.7 / +0.1 / −0.9% | −8.4 / −2.9 / +8.9% | same as A |
| bone, 20 MeV | +13.3 / +66.9 / −8.2% | −0.7 / −0.0 / −1.1% | +3.1 / +4.5 / +5.0% | same as A |

Across the displayed step comparisons, one-standard-error uncertainties in
the median / p90 / p99 errors range over 0.69–0.86 / 0.72–1.72 /
2.25–4.56 percentage points, including both sampled arms.

For the single long step, a deterministic comparison with the converged spherical
CDF gives a p99 error of −5.21 to −5.51% in all four cases; adding a
widest-bin tail does not move this body-bin quantile. The empirical p99
averaged over the eight small batches instead read about +7%: an atom-boundary
effect, not the distribution's exact quantile. A separate 100-seed scan at
20 MeV water confirms that finite-batch quantile bias. The many-step
quantiles above have continuous distributions after azimuthal composition.
This test isolates angular composition, not the spatial hinge or interface
handling. Exact Legendre moment propagation separately checks the composed law.
Across all four cases and all 1/4/10/100-step choices, the largest absolute
P2/P10 deficit errors are S 7.10/27.29%, A 4.34/1.40%, B 6.13/18.21%,
and A+B 0.87/0.53%. For the single long step, B and A+B improve P2 to
0.052-0.348% and P10 to -0.018 to +0.056%; their unchanged body-bin p99
above shows why a few accurate moments are not a complete shape certificate.

**Dose setup and statistics.** EPICS tabulated data compiled through 30 MeV,
full auto physics, default ECUT/PCUT, no field or exterior air. Voxels are 2.5 mm
in a 12×12×20 cm phantom. Electron beams are parallel, uniform 4×4 cm fields,
at 6, 12 and 20 MeV. The slab replaces water by cortical bone at z=1–1.5 cm and
lung at z=2–4 cm (density 0.26); the remainder is water. The photon case is the
Ali–Rogers Varian 6 MV spectrum, 4×4 cm at the surface, point source 100 cm
upstream, in water. Electron output remains uncertified research output.

Each arm uses 16 fixed seeds `20261210 + 104729*k`, k=0..15, paired within a
backend and across variants/fractions. CUDA uses 2e6 electron or 1e7 photon
histories per seed; reference uses 1000 per seed. Every run scores ten batches.
Uncertainties here come from the independent seed replicates, preserving all
spatial and paired-arm covariance; voxel sigmas are never summed in quadrature.
Zero displayed uncertainty, particularly in the sparse reference photon arm,
can mean no changed history was observed; it is not evidence of exact agreement.
Nonlinear endpoint errors use 4000 paired seed-bootstrap replicates, fixed
bootstrap seed 20261211. There is no cross-target equality assertion, seed
selection, statistical retry or tolerance change in this study.

PDD averages the central 2×2 cm. R50 is a descending linear crossing; Rp is
the steepest-gradient tangent's intersection with the mean distal background
in the last 2 cm. The surface score is the first 2.5 mm layer, not a z=0 skin
dose. Penumbra is the mean left/right 80–20% width, averaged over 5 mm of
depth at 1.5 / 3 / 5 cm for 6 / 12 / 20 MeV electrons, and 5 cm for photons;
the lateral profile averages the central 2 cm in y. Sub-voxel changes are
changes of these interpolation estimators, not claims of sub-voxel spatial
accuracy. The 0.02 arm is a finer-step comparison; this study does not establish
that it is converged.

![Paired clinical GS dose changes](assets/clinical_gs_20261210.png)

**CUDA PDD changes.**
CUDA: largest absolute change above 10% of the shipped maximum, selected after measurement.
Reference: change at that CUDA-selected depth, avoiding a second noisy maximum.
Signed % of each backend's shipped D_max ± paired seed SEM.

| Geometry / beam | Fraction | A | B | A+B |
|---|---:|---:|---:|---:|
| water, 6 MeV e | 0.20 | -0.047 ± 0.011 | -0.098 ± 0.006 | -0.088 ± 0.006 |
| water, 6 MeV e | 0.02 | -0.112 ± 0.006 | -0.605 ± 0.009 | -0.641 ± 0.009 |
| water, 12 MeV e | 0.20 | +0.049 ± 0.025 | +0.245 ± 0.004 | +0.250 ± 0.004 |
| water, 12 MeV e | 0.02 | +0.127 ± 0.029 | +0.456 ± 0.011 | +0.556 ± 0.027 |
| water, 20 MeV e | 0.20 | -0.053 ± 0.022 | +0.398 ± 0.012 | +0.413 ± 0.017 |
| water, 20 MeV e | 0.02 | +0.113 ± 0.035 | +0.743 ± 0.014 | +0.796 ± 0.026 |
| slab, 6 MeV e | 0.20 | -0.038 ± 0.008 | -0.109 ± 0.005 | -0.099 ± 0.007 |
| slab, 6 MeV e | 0.02 | -0.112 ± 0.005 | -0.661 ± 0.008 | -0.705 ± 0.010 |
| slab, 12 MeV e | 0.20 | +0.059 ± 0.023 | -0.420 ± 0.008 | -0.407 ± 0.009 |
| slab, 12 MeV e | 0.02 | +0.093 ± 0.026 | -0.697 ± 0.011 | -0.734 ± 0.012 |
| slab, 20 MeV e | 0.20 | +0.075 ± 0.033 | +0.359 ± 0.005 | +0.383 ± 0.011 |
| slab, 20 MeV e | 0.02 | +0.103 ± 0.022 | +0.646 ± 0.009 | +0.681 ± 0.015 |
| water, 6 MV photons | 0.20 | -0.043 ± 0.011 | -0.017 ± 0.008 | +0.050 ± 0.008 |
| water, 6 MV photons | 0.02 | -0.050 ± 0.015 | -0.034 ± 0.013 | -0.076 ± 0.018 |

**REF PDD changes.**
CUDA: largest absolute change above 10% of the shipped maximum, selected after measurement.
Reference: change at that CUDA-selected depth, avoiding a second noisy maximum.
Signed % of each backend's shipped D_max ± paired seed SEM.

| Geometry / beam | Fraction | A | B | A+B |
|---|---:|---:|---:|---:|
| water, 6 MeV e | 0.20 | -0.160 ± 0.523 | -0.132 ± 0.185 | -0.202 ± 0.244 |
| water, 6 MeV e | 0.02 | +0.391 ± 0.458 | -0.725 ± 0.493 | -0.315 ± 0.599 |
| water, 12 MeV e | 0.20 | +1.424 ± 1.124 | +0.246 ± 0.226 | +0.520 ± 0.220 |
| water, 12 MeV e | 0.02 | -1.711 ± 2.027 | -0.612 ± 0.585 | -1.282 ± 1.989 |
| water, 20 MeV e | 0.20 | -1.036 ± 1.149 | +0.301 ± 0.494 | -1.353 ± 1.301 |
| water, 20 MeV e | 0.02 | -2.565 ± 1.330 | +0.775 ± 0.575 | +1.137 ± 1.206 |
| slab, 6 MeV e | 0.20 | +0.080 ± 0.360 | -0.331 ± 0.192 | -0.341 ± 0.216 |
| slab, 6 MeV e | 0.02 | +0.002 ± 0.545 | -0.768 ± 0.605 | -0.544 ± 0.825 |
| slab, 12 MeV e | 0.20 | -0.908 ± 1.029 | -0.189 ± 0.414 | +0.188 ± 0.541 |
| slab, 12 MeV e | 0.02 | +0.447 ± 1.215 | -0.576 ± 0.438 | -0.411 ± 0.517 |
| slab, 20 MeV e | 0.20 | -0.745 ± 1.006 | +0.538 ± 0.402 | +0.405 ± 0.537 |
| slab, 20 MeV e | 0.02 | +2.724 ± 1.893 | +0.124 ± 0.597 | +0.766 ± 0.880 |
| water, 6 MV photons | 0.20 | +0.002 ± 0.007 | +0.000 ± 0.000 | -1.093 ± 0.823 |
| water, 6 MV photons | 0.02 | -0.296 ± 0.928 | +2.745 ± 2.830 | +0.029 ± 1.382 |

**CUDA endpoint changes in water.** R50, Rp and 80–20% penumbra in mm;
surface-layer dose in % of shipped D_max. Errors are paired-bootstrap SEMs.

| Beam | Fraction | Variant | ΔR50 | ΔRp | Δsurface | Δpenumbra |
|---|---:|---|---:|---:|---:|---:|
| 6 MeV e | 0.20 | A | +0.004 ± 0.001 | -0.001 ± 0.003 | +0.012 ± 0.002 | -0.003 ± 0.004 |
| 6 MeV e | 0.20 | B | +0.002 ± 0.000 | +0.002 ± 0.000 | -0.098 ± 0.005 | -0.001 ± 0.002 |
| 6 MeV e | 0.20 | A+B | +0.005 ± 0.001 | -0.000 ± 0.003 | -0.088 ± 0.006 | -0.002 ± 0.005 |
| 6 MeV e | 0.02 | A | +0.008 ± 0.002 | -0.008 ± 0.003 | +0.034 ± 0.002 | -0.010 ± 0.007 |
| 6 MeV e | 0.02 | B | +0.034 ± 0.001 | +0.010 ± 0.001 | +0.068 ± 0.007 | -0.019 ± 0.004 |
| 6 MeV e | 0.02 | A+B | +0.038 ± 0.002 | -0.001 ± 0.003 | +0.093 ± 0.008 | -0.026 ± 0.005 |
| 12 MeV e | 0.20 | A | +0.012 ± 0.006 | +0.005 ± 0.015 | +0.003 ± 0.001 | -0.010 ± 0.007 |
| 12 MeV e | 0.20 | B | +0.022 ± 0.003 | -0.005 ± 0.004 | +0.245 ± 0.004 | -0.001 ± 0.003 |
| 12 MeV e | 0.20 | A+B | +0.029 ± 0.006 | +0.006 ± 0.015 | +0.250 ± 0.004 | -0.007 ± 0.006 |
| 12 MeV e | 0.02 | A | +0.026 ± 0.005 | +0.023 ± 0.014 | +0.018 ± 0.001 | -0.048 ± 0.007 |
| 12 MeV e | 0.02 | B | +0.104 ± 0.002 | +0.046 ± 0.003 | +0.286 ± 0.003 | -0.052 ± 0.004 |
| 12 MeV e | 0.02 | A+B | +0.130 ± 0.005 | +0.069 ± 0.013 | +0.308 ± 0.004 | -0.097 ± 0.008 |
| 20 MeV e | 0.20 | A | -0.002 ± 0.012 | -0.107 ± 0.039 | +0.002 ± 0.001 | -0.002 ± 0.008 |
| 20 MeV e | 0.20 | B | +0.115 ± 0.005 | +0.003 ± 0.013 | +0.111 ± 0.002 | -0.027 ± 0.002 |
| 20 MeV e | 0.20 | A+B | +0.109 ± 0.013 | -0.091 ± 0.040 | +0.112 ± 0.003 | -0.026 ± 0.010 |
| 20 MeV e | 0.02 | A | +0.054 ± 0.014 | +0.002 ± 0.053 | +0.002 ± 0.001 | +0.008 ± 0.010 |
| 20 MeV e | 0.02 | B | +0.313 ± 0.007 | +0.131 ± 0.014 | +0.115 ± 0.003 | -0.084 ± 0.006 |
| 20 MeV e | 0.02 | A+B | +0.356 ± 0.014 | +0.120 ± 0.057 | +0.119 ± 0.003 | -0.082 ± 0.011 |
| 6 MV photons | 0.20 | A | — | — | -0.001 ± 0.004 | -0.002 ± 0.002 |
| 6 MV photons | 0.20 | B | — | — | +0.012 ± 0.003 | +0.000 ± 0.001 |
| 6 MV photons | 0.20 | A+B | — | — | +0.011 ± 0.004 | -0.002 ± 0.002 |
| 6 MV photons | 0.02 | A | — | — | -0.016 ± 0.005 | +0.001 ± 0.002 |
| 6 MV photons | 0.02 | B | — | — | -0.007 ± 0.011 | -0.002 ± 0.001 |
| 6 MV photons | 0.02 | A+B | — | — | -0.016 ± 0.013 | +0.000 ± 0.002 |

**REF endpoint changes in water.** R50, Rp and 80–20% penumbra in mm;
surface-layer dose in % of shipped D_max. Errors are paired-bootstrap SEMs.

| Beam | Fraction | Variant | ΔR50 | ΔRp | Δsurface | Δpenumbra |
|---|---:|---|---:|---:|---:|---:|
| 6 MeV e | 0.20 | A | +0.003 ± 0.061 | +0.020 ± 0.144 | -0.173 ± 0.164 | +0.008 ± 0.276 |
| 6 MeV e | 0.20 | B | +0.058 ± 0.015 | -0.065 ± 0.038 | -0.132 ± 0.176 | +0.016 ± 0.136 |
| 6 MeV e | 0.20 | A+B | +0.039 ± 0.064 | +0.025 ± 0.140 | -0.202 ± 0.235 | -0.059 ± 0.302 |
| 6 MeV e | 0.02 | A | +0.083 ± 0.066 | -0.026 ± 0.133 | +0.007 ± 0.184 | -0.201 ± 0.539 |
| 6 MeV e | 0.02 | B | -0.015 ± 0.040 | -0.061 ± 0.035 | +0.062 ± 0.268 | +0.061 ± 0.410 |
| 6 MeV e | 0.02 | A+B | +0.103 ± 0.080 | -0.084 ± 0.133 | -0.083 ± 0.273 | -0.392 ± 0.545 |
| 12 MeV e | 0.20 | A | +0.282 ± 0.244 | -0.296 ± 0.484 | +0.201 ± 0.141 | +0.023 ± 0.357 |
| 12 MeV e | 0.20 | B | -0.011 ± 0.059 | -0.224 ± 0.188 | +0.246 ± 0.219 | +0.150 ± 0.226 |
| 12 MeV e | 0.20 | A+B | +0.316 ± 0.268 | -0.323 ± 0.490 | +0.520 ± 0.216 | +0.072 ± 0.368 |
| 12 MeV e | 0.02 | A | -0.064 ± 0.263 | -0.307 ± 0.682 | -0.019 ± 0.164 | +0.321 ± 0.514 |
| 12 MeV e | 0.02 | B | -0.117 ± 0.161 | -1.006 ± 0.764 | +0.390 ± 0.186 | +0.271 ± 0.244 |
| 12 MeV e | 0.02 | A+B | -0.094 ± 0.278 | -0.404 ± 0.636 | +0.326 ± 0.221 | +0.149 ± 0.521 |
| 20 MeV e | 0.20 | A | -0.860 ± 0.691 | -1.395 ± 2.065 | -0.036 ± 0.239 | -0.940 ± 0.664 |
| 20 MeV e | 0.20 | B | -0.031 ± 0.210 | -0.304 ± 0.981 | -0.100 ± 0.154 | +0.100 ± 0.400 |
| 20 MeV e | 0.20 | A+B | -0.995 ± 0.692 | -0.962 ± 2.209 | +0.028 ± 0.187 | -1.096 ± 0.748 |
| 20 MeV e | 0.02 | A | -0.700 ± 0.990 | +3.299 ± 3.106 | -0.030 ± 0.192 | +0.428 ± 0.645 |
| 20 MeV e | 0.02 | B | +0.021 ± 0.397 | +4.538 ± 2.634 | +0.313 ± 0.166 | -0.351 ± 0.533 |
| 20 MeV e | 0.02 | A+B | -0.756 ± 0.969 | +1.275 ± 3.593 | +0.333 ± 0.237 | +0.154 ± 0.794 |
| 6 MV photons | 0.20 | A | — | — | -0.000 ± 0.000 | -0.487 ± 0.767 |
| 6 MV photons | 0.20 | B | — | — | +0.000 ± 0.000 | +0.000 ± 0.000 |
| 6 MV photons | 0.20 | A+B | — | — | -0.000 ± 0.000 | -0.487 ± 0.767 |
| 6 MV photons | 0.02 | A | — | — | -0.033 ± 0.027 | -0.117 ± 1.611 |
| 6 MV photons | 0.02 | B | — | — | +0.000 ± 0.000 | -0.022 ± 0.677 |
| 6 MV photons | 0.02 | A+B | — | — | -0.033 ± 0.027 | -0.119 ± 1.608 |

**CUDA step-fraction dependence.** 0.20 minus 0.02, % of each variant's
0.02 D_max; maximum selected as above.

| Geometry / beam | Shipped | A | B | A+B |
|---|---:|---:|---:|---:|
| water, 6 MeV e | -1.201 ± 0.031 | -1.206 ± 0.027 | -1.418 ± 0.031 | -1.421 ± 0.027 |
| water, 12 MeV e | -0.481 ± 0.026 | -0.523 ± 0.021 | -0.757 ± 0.034 | -0.837 ± 0.036 |
| water, 20 MeV e | +0.392 ± 0.041 | +0.308 ± 0.046 | -0.359 ± 0.029 | -0.403 ± 0.030 |
| slab, 6 MeV e | -1.184 ± 0.042 | -1.227 ± 0.034 | -1.396 ± 0.044 | -1.444 ± 0.036 |
| slab, 12 MeV e | -0.561 ± 0.020 | -0.545 ± 0.017 | -0.619 ± 0.023 | -0.662 ± 0.032 |
| slab, 20 MeV e | +0.329 ± 0.040 | +0.310 ± 0.043 | -0.302 ± 0.025 | -0.395 ± 0.028 |
| water, 6 MV photons | +0.227 ± 0.087 | +0.234 ± 0.081 | +0.219 ± 0.084 | +0.221 ± 0.078 |

**Slab interface regions, CUDA.** Changes in % of shipped D_max ± paired seed SEM.
Water before bone is z=0.75–1 cm; bone 1–1.5 cm; lung entrance 2–2.25 cm;
lung exit 3.75–4 cm; water after lung 4–4.25 cm. All use the central 2×2 cm.

| Energy | Fraction | Variant | Water before bone | Bone | Lung entrance | Lung exit | Water after lung |
|---:|---:|---|---:|---:|---:|---:|---:|
| 6 | 0.20 | A | -0.038 ± 0.008 | -0.014 ± 0.005 | +0.025 ± 0.023 | -0.012 ± 0.013 | -0.007 ± 0.005 |
| 6 | 0.20 | B | +0.009 ± 0.007 | +0.025 ± 0.002 | +0.009 ± 0.003 | +0.006 ± 0.002 | +0.003 ± 0.001 |
| 6 | 0.20 | A+B | -0.021 ± 0.010 | +0.021 ± 0.006 | +0.033 ± 0.023 | -0.011 ± 0.013 | -0.006 ± 0.005 |
| 6 | 0.02 | A | -0.112 ± 0.005 | -0.025 ± 0.007 | +0.058 ± 0.023 | -0.003 ± 0.018 | -0.013 ± 0.005 |
| 6 | 0.02 | B | -0.565 ± 0.015 | +0.041 ± 0.006 | +0.182 ± 0.007 | +0.039 ± 0.004 | +0.013 ± 0.001 |
| 6 | 0.02 | A+B | -0.660 ± 0.017 | +0.030 ± 0.010 | +0.216 ± 0.019 | +0.032 ± 0.017 | -0.001 ± 0.005 |
| 12 | 0.20 | A | +0.012 ± 0.004 | +0.009 ± 0.003 | +0.016 ± 0.016 | +0.019 ± 0.015 | +0.020 ± 0.016 |
| 12 | 0.20 | B | -0.420 ± 0.008 | -0.183 ± 0.005 | +0.202 ± 0.007 | +0.039 ± 0.009 | -0.013 ± 0.008 |
| 12 | 0.20 | A+B | -0.407 ± 0.009 | -0.179 ± 0.006 | +0.226 ± 0.018 | +0.038 ± 0.018 | -0.014 ± 0.015 |
| 12 | 0.02 | A | +0.029 ± 0.005 | -0.002 ± 0.005 | -0.038 ± 0.023 | +0.067 ± 0.024 | +0.078 ± 0.026 |
| 12 | 0.02 | B | +0.034 ± 0.010 | -0.533 ± 0.007 | +0.015 ± 0.014 | +0.523 ± 0.013 | +0.406 ± 0.007 |
| 12 | 0.02 | A+B | +0.069 ± 0.010 | -0.553 ± 0.008 | -0.045 ± 0.021 | +0.585 ± 0.026 | +0.470 ± 0.028 |
| 20 | 0.20 | A | +0.006 ± 0.002 | +0.001 ± 0.003 | -0.002 ± 0.011 | +0.000 ± 0.013 | +0.026 ± 0.009 |
| 20 | 0.20 | B | +0.092 ± 0.004 | -0.164 ± 0.004 | -0.094 ± 0.008 | +0.346 ± 0.007 | +0.359 ± 0.005 |
| 20 | 0.20 | A+B | +0.097 ± 0.004 | -0.160 ± 0.005 | -0.093 ± 0.011 | +0.345 ± 0.015 | +0.383 ± 0.011 |
| 20 | 0.02 | A | +0.003 ± 0.003 | +0.002 ± 0.002 | +0.001 ± 0.013 | -0.009 ± 0.016 | +0.006 ± 0.011 |
| 20 | 0.02 | B | +0.129 ± 0.004 | -0.013 ± 0.004 | -0.372 ± 0.010 | +0.544 ± 0.008 | +0.630 ± 0.008 |
| 20 | 0.02 | A+B | +0.135 ± 0.005 | -0.010 ± 0.004 | -0.373 ± 0.016 | +0.549 ± 0.016 | +0.637 ± 0.011 |

**Validation gates.** A+B, the recommended candidate, ran the unchanged
modules below through the private constructor. All 46 tests passed, with no
skips, changed tolerances or statistical retries. These are the existing
gates, not an external certification of electron dose.

| Module under tests/validation | Result |
|---|---:|
| test_gs_eta_ladder.py | 3 passed |
| test_gs_thorax_cross_backend.py | 3 passed |
| test_fano_magnetic.py | 16 passed |
| test_fano_vhee.py | 14 passed |
| test_fano_exterior_air.py | 6 passed |
| test_air_gap_transport_converged.py | 4 passed |

The eta ladder is unchanged by construction: it tests the single-scattering
screening law, which none of these variants changes. The thorax module
compares reference and CUDA at zero field and 1.5 T, including exterior air.
The air-gap single-scattering gate passes; its pass does not establish that
the previously recorded approximately -1.2% core offset has disappeared.
The study did not repeat the full gate modules on A or B alone, since neither
is the recommendation.

**Fano seed diagnostic.** The known marginal magnetic case was measured
separately at ten predeclared seeds `20260711 + 104729*k`, k=0..9:
0.5 MeV electrons, 2 cm gap at density 0.001, zero field versus 1.5 T.
Each arm uses the existing 60-million-history, ten-batch setup, including
the existing 0.05 MeV ECUT test instrument. This is a fixed scan, not retries
of a failed test or a modification of the clinical cutoff.

| Tables | Mean field-induced gap/wall change, % +/- seed SEM | Runs crossing the unchanged 1% field gate |
|---|---:|---:|
| S | -0.813 +/- 0.079 | 3 / 10 |
| A+B | -0.826 +/- 0.048 | 1 / 10 |

The paired A+B-minus-S change is -0.013 +/- 0.075 percentage points:
no resolved change in this residual. At the prescribed test seed both pass;
the measured ranges over the scan are -1.210 to -0.511% for S and
-1.093 to -0.644% for A+B. In particular A+B crosses the gate at seed
20993814 (-1.093%); this observation is retained, not retried or discarded.

The empirical seed standard deviation divided by the RMS reported
single-run sigma is 1.57 / 1.21 for S (zero field / field), and
1.36 / 1.62 for A+B. This confirms why the voxel-quadrature sigma must not
be trusted for a regional z-score. The uncertainties in this paragraph use
the actual seed spread and pairing. Ten seeds do not calibrate a
false-alarm probability, establish an improvement from 3/10 to 1/10, or
authorize `calibrated_retry`. No test or tolerance was changed.

**Cost.** The cold-build window is the actual all-material window returned
by `gs_window_from_tables` for the EPICS tables compiled through 30 MeV
(ECUT 0.2 MeV, PCUT 0.05 MeV): log eta -17.85438 to -5.70432,
theta2 up to 25037.78. The bracketing grid is 51 x 153 x 513 entries.
Three fresh processes per arm, 16 workers, rotated order; the reference dose
jobs had finished, while the separate GPU Fano diagnostic was running.
These are observed wall times on this machine, not a universal build budget.

| Arm | Median build seconds | Median paired ratio to S [range of three rounds] | Cache file bytes |
|---|---:|---|---:|
| S | 62.12 | 1 | 32,024,908 |
| A | 49.67 | 0.798 [0.756, 0.968] | 32,024,908 |
| B | 64.97 | 1.010 [0.990, 1.133] | 32,024,908 |
| A+B | 54.67 | 0.833 [0.799, 0.915] | 32,024,908 |

The values occupy 32,023,512 bytes; each cache file is 32,024,908 bytes,
identical in size across arms. Each disposable cold-build cache was removed.
An earlier smaller diagnostic-window campaign is retained in the scratch
results but is not used for this full-window comparison.

CUDA timing uses the tabulated slab phantom above, 12 MeV electrons
(20 million histories) and the 6 MV spectrum (40 million), at the default
fraction. Eight rotated rounds, a fresh process for each variant in every
round, two warmups and nine timed runs per case. The shipped median times
were 0.992 s for 20 million electrons and 0.357 s for 40 million photons. GPU compute occupancy was
checked before starting: no other compute job found, 3% display utilization,
P8. Ratios compare process medians within each round; intervals are the
95% bootstrap intervals over the eight paired rounds.

| Arm | Electron time ratio [95% interval] | Photon time ratio [95% interval] |
|---|---|---|
| A | 0.998 [0.992, 1.012] | 1.007 [0.995, 1.019] |
| B | 1.001 [0.991, 1.016] | 1.004 [0.975, 1.016] |
| A+B | 1.004 [0.999, 1.013] | 1.009 [0.992, 1.014] |

No CUDA cost is resolved at this approximately 1–2% precision. This is not a
claim of identical time: table changes alter trajectories and activate the
existing tail branch. No kernel layout, field, branch or source was added.

**Interpretation and recommendation.** Recommend A+B with the measured
`theta2 <= 0.03`, `Lambda < 300` boundary for a subsequent maintainer-approved
change. A fixes the noisy normalization of the selected composition nodes;
B removes the fixed widest-bin value on the remaining nodes. B alone leaves
the defective core untouched. A alone leaves that tail defect on the legacy
series and the composition nodes beyond its boundary. A+B improves the
measured angular law without introducing a new runtime sampler.

The deterministic 20 MeV water, Lambda 100 check illustrates the distinction:
the sampled/exact `1-P10` ratio is 1.24614 shipped (fails the existing 2% bound),
1.00202 for A and A+B (passes), and 1.19457 for B (still fails).
This is an experimental red/green check, not a changed shipped test.

The trade-off is a real dose change, chiefly from B: at the default fraction,
A+B moves the selected electron PDD values by up to 0.413 +/- 0.017% of D_max
in water and -0.407 +/- 0.009% across the slab. At fraction 0.02 the largest
water change is +0.796 +/- 0.026%. The 6 MV changes are +0.050 +/- 0.008%
and -0.076 +/- 0.018%, respectively. These are resolved with the empirical
paired seed errors. The figure and tables retain the signs and depth dependence;
the change is not a single correction factor.

The exploratory centered, paired-bootstrap simultaneous PDD bands resolve
all B and A+B electron comparisons. For A they do not resolve the default
12/20 MeV water or slab maxima; A's other electron comparisons are resolved.
They resolve A and A+B in the photon case, but not B, at either fraction.
These bands preserve depth covariance but are based on only 16 seeds; they
are descriptive evidence, not a new calibrated acceptance test. The reference
measurements are too sparse to independently resolve most sub-percent changes;
the unchanged thorax cross-backend gates provide the stronger port check.

Do not reduce the step fraction on this evidence. A+B improves angular
composition but does not uniformly improve dose step dependence: the largest
0.20-minus-0.02 difference in 6 MeV water grows from -1.201 +/- 0.031%
to -1.421 +/- 0.027%, and in 12 MeV water from -0.481 +/- 0.026%
to -0.837 +/- 0.036%. In 20 MeV water its sign changes, with a similar
maximum magnitude. Spatial stepping, energy loss and interfaces remain in
that comparison. Fraction 0.02 was not independently demonstrated converged.

The construction boundary also leaves a visible residual: a legacy node just
outside it still has about a 12.5% core error. Moving the boundary merely to
remove that discontinuity is not justified by this study; a converged
large-angle construction remains unmeasured. The widest-bin fit does not
remove the other 511 atoms or fix every rare-scattering relative moment.
No external electron benchmark was run, so improved angular agreement does
not certify a clinical dose as closer to measurement. Electron beams remain
uncertified.

**Limits and reproduction.** The node comparison is restricted to the stated
1-30 MeV screening rectangle and theta2 at most 1; boundary comparisons
extend to 0.2 MeV. Dose runs and gates use the full reachable table windows.
No replacement for large-angle legacy construction was measured. No dose
comparison below fraction 0.02, voxel-size convergence, clinical plan/DVH,
broad-field or electron external benchmark was performed. The dose maxima
reported here exclude depths below 10% of D_max; they do not bound every
low-dose voxel or every field size.

The independent seed replicates measure uncertainty for these setups.
Sixteen dose seeds and ten Fano diagnostic seeds are not a calibration of
rare test failures, and are not grounds for adding retries. The reference
dose runs deliberately report their much larger errors rather than claiming
sub-percent cross-backend equivalence.

The ignored `local_clinical_gs/README.md` records commands and artifact names:
`variants.py`, boundary/grid/raw-moment/step studies, the 1792 dose files,
`dose_summary.json`, gate logs, the paired Fano scan and interleaved timing
records. The working base is `c2d83d1`; seeds, materials, geometry, histories,
cutoffs and construction formulas are given above. Disposable grids were
deleted; experimental scripts and compact numerical results remain local.
Only this record, its figure and the open AGENTS decision link are committed.
No shipped Python file, physics default, table, tolerance or cache version
changed. The full fast tier and full validation suite were not run; the
specified six validation modules were run for A+B.

## Clinical-screening GS integration, 2026-12-10

**Status at this measurement: integration blocked by two validation failures.**
The fixed-seed 1.5 T build-up gate passed on the unchanged integration base
but failed with A+B. The original results below are retained. The separately
authorized [2026-12-11 calibration](#magnetic-build-up-gate-calibration-2026-12-11)
resolves this blocker without changing its physical 2 mm limit.
No merge or push has been made.

The maintainer approved the measured bounded A+B variant after reviewing the
clinical-screening study above. It is now the shared table construction:
original VHEE planar nodes are retained, and clinical composition nodes qualify
when Lambda < 300 and theta2 <= 0.03. Remaining legacy nodes retain their
normalized body bins and fit the existing widest-bin law using their own
raw lower edge and mean. Their backscatter cap is expressed in the exact
transport anchor's units. A zero lower edge retains the atom; a single-bin
table has no positive lower edge and is handled explicitly.

The construction identity is version 3 and includes the clinical angular
boundary. Version-2 caches are never reused; old cache files are left in place.
No physics option, runtime branch, table field, row-format change, cutoff or
step-fraction change was introduced. The reference loop, Warp loops and sampler
arithmetic are unchanged. The sampler docstring now describes fitted tails on
legacy nodes as well as planar nodes.

**The implementation reproduces the experiment.** Independent fresh processes
built the actual 30 MeV all-material window using the study's private A+B
constructor and the production constructor. All 51 x 153 x 513 values were
bit-identical (7803 nodes; maximum absolute difference zero). The float64
value-array SHA-256 was
74f35631f22a87d84718773334ad5ad6a5f823c990b1dfd54499b28ffce5b6f3.
This is a same-target construction check, not a CPU/CUDA dose equality claim.

**Regression tests start red.** Nine new tests failed on the shipped construction
and passed after the change: the 20 MeV/Lambda-100 angular moment defect, both
construction boundaries, preservation of remaining legacy body bins with a
positive tail fit, step composition at 6/20 MeV in water/bone, and rejection of
version-2 cache files. The deterministic step test integrates the actual
bilinearly blended row and propagates its Legendre moments over 1/4/10/100
steps, against independent closed-form spherical moments. Its predeclared
P2/P10 deficit bound is 1%, based on the study's 0.87/0.53% maxima.
The continuous construction at theta2 0.03 is also checked against the
converged spherical CDF at 0.2/1/6/20 MeV in water and bone, with the study's
0.5% quantile bound. A separately failing single-bin test motivated its guard.

The previous blanket clinical bit-identity test is superseded by the explicitly
approved construction boundary; unchanged legacy body bins remain pinned.
The floor-row tests now require the planar construction's finite unit-mean row,
which carries its tiny mean in the widest bin. The old empty-Monte-Carlo-build
guard remains separately tested by injecting an empty legacy sample.

**A failed mean test exposed an invalid statistical approximation.** With the
continuous tail, a finite sample often misses the rare events that carry the
mean and also determine its estimated variance. A fixed scan of 100 seeds
(SEED + 104729*k, starting at 20260711) measured the existing four-SEM
first-moment check as follows:

| theta2 | Draws | Rejections / 100 |
|---|---:|---:|
| 1e-6 | 50000 | 23 |
| 1e-6 | 100000 | 24 |
| 1e-4 | 50000 | 6 |
| 1e-4 | 100000 | 4 |
| 0.01 | 50000 / 100000 | 0 / 0 |
| 0.1 | 50000 / 100000 | 0 / 0 |

The RMS reported sigma tracked the across-seed spread to roughly 5-15%, but
the self-normalized statistic was not normally distributed. Its failure at
the suite's fixed seed was therefore not evidence of a wrong first moment.
No retry, new seed, increased history count or loosened tolerance was used.

The repaired tests integrate the actual public GS sampler: each body atom and
128-point Gaussian quadrature in the widest bin's logarithmic coordinate.
The anchor test retains the existing 1e-3 deterministic allowance and removes
the unreliable four-SEM contribution. The GS/Gaussian comparison retains
50000 Gaussian draws, the original seed and four-SEM bound, now against the
Gaussian's analytic mean sqrt(theta2)*Dawson(sqrt(theta2)/2). Its difference
from the GS anchor is bounded separately by theta2**2/24; the two models agree
only to leading order, not exactly. The Gaussian sigma was checked over
100 fixed seeds at each of four step strengths: no four-SEM rejections,
empirical sigma/RMS reported sigma 0.923. This makes the first-moment check
stronger and faster while existing distribution and device/host tests still
test sampling.

The new validation test repeats the study's 12 MeV water/bone/lung geometry
with sixteen fixed paired seeds, 2e6 histories per seed and ten scored batches.
Its historical construction is a test instrument with separate disk and
in-memory caches, never a public option. It checks the observed pre-bone
dose change against a -0.55 to -0.25% D_max band, encompassing the measured
-0.407 +/- 0.009%; reverting to the old construction gives zero and fails.
Uncertainty is the paired seed SEM, preserving spatial covariance.

**Production replay and fast gates.** All 224 CUDA profiles from the study
(seven fields, both step fractions, sixteen seeds) were replayed with the
production constructor and matched the stored A+B PDD and lateral profiles
exactly on the same target. Six reference profiles also matched exactly:
the first fixed seed in 6 MeV water, 12 MeV slabs and 6 MV water, at both step
fractions. The reference replay used the study's 1000 histories per run;
it is an implementation-identity check, not new high-precision dosimetry.
Full three-dimensional dose arrays were not stored by the original study
and were not compared in this replay.

The full fast tier passed: 3832 passed, one expected thin-target
bremsstrahlung skip, 183 deselected, in 2460.75 s. The final analytic-Gaussian
mean test refinement was checked separately (22 passed, one validation test
deselected); it preserves the original seed, draw count and four-SEM bound.
Ruff and formatting passed; mypy checked all 93 source files.

**Full validation is not green.** The complete validation tier finished with
144 passed and two failed (3871 deselected), in 4275.81 s. All requested
clinical GS, Fano and air-gap modules passed, as did the VHEE step-invariance
and backend checks, the model matrix, range and penumbra checks, and all
analytic/tabulated EGSnrc PDD gates. The new clinical dose regression measured
-0.4066 +/- 0.0094% of D_max in the pre-bone layer.

Both failures are in
test_ere_field_strength::test_build_up_depth_shrinks_as_in_raaijmakers_2008,
for the current and default exterior-air paths. A+B places the smoothed
1.5 T build-up maximum at 14.25 mm, against 12 mm in the paper. Its 2.25 mm
difference exceeds the unchanged strict 2 mm limit. The exit ERE excess and
lateral-shift gates pass.

The two unchanged tests were then run against the clean study worktree at
4d8a541, whose executable source is identical to c2d83d1, with a separate
version-2 cache and the same seeds and counts: both passed in 63.28 s.
The diagnostic reproduces a 13.25 mm baseline peak at the prescribed seed.
Thus A+B introduces a fixed-seed gate failure; it is not a pre-existing
failing gate. The original failures are retained, not retried into passes.

**Predeclared diagnostic of the magnetic build-up gate.** After the failure,
100 paired seeds, 20260711 + 104729*k for k=0..99, were run at 1.5 T.
Each used the existing 4e7 histories, ten batches, geometry, spectrum, central
1 cm scoring region and five-bin smoothing. This scans the absolute-depth
criterion with exterior_air=None; it does not scan the zero-field ordering
criterion or the default exterior-air path. The source and cache version
were asserted in separate baseline and candidate processes.

| Quantity | Baseline | A+B |
|---|---:|---:|
| Prescribed-seed peak, mm | 13.25 | 14.25 |
| Single-run peak standard deviation, mm | 3.699 | 3.547 |
| Peak 5th / median / 95th percentiles, mm | 8.75 / 13.25 / 20.75 | 8.75 / 13.25 / 20.275 |
| Absolute 2 mm gate violations / 100 | 51 | 54 |
| Peak of the mean profile, mm | 12.25 | 12.25 |
| Bootstrap 95% interval for that mean-profile peak, mm | 11.25-13.25 | 10.75-13.25 |

The violation counts are measured crossings of the literature threshold,
not calibrated false-alarm probabilities under an independently known null.
The single-run peak is a noisy argmax of a flat, smoothed profile; its spread
exceeds the physical gate width. The paired mean change in that single-run
peak is -0.290 +/- 0.221 mm (SEM), with a whole-seed bootstrap interval
[-0.730, +0.140] mm. The prescribed-seed +1 mm jump therefore does not
establish a systematic shift toward a deeper maximum.

For the predeclared 1-2 cm depth region, the paired dose change is
+0.0015 +/- 0.0145% of the baseline D_max, unresolved; the bootstrap
95% interval is [-0.0265, +0.0297]%. Over all depths below 4 cm, the
largest observed mean difference is +0.2695% at 3.225 cm. A centered
whole-seed bootstrap gives an approximate simultaneous 95% radius of
0.2393% over that profile. This is evidence for a small depth-dose change,
not for a resolved deterioration of the build-up position. All bootstrap
summaries use 5000 resamples with fixed RNG seed 20261210, preserving the
paired spatial covariance. No test statistic or tolerance was changed,
and the diagnostic averages do not replace the original failing runs.

**Recommendation after integration testing.** Keep bounded A+B as the
implementation candidate, but hold the merge. Its angular improvements and
clinical dose measurements remain reproduced, and the specified GS/Fano/
air-gap gates pass. The newly exposed magnetic gate needs a separately
agreed, statistically calibrated peak-position measurement or a better
specified benchmark before this branch can be called green. Do not choose
a passing seed, add uncalibrated retries, increase the test's histories to
make it pass, or widen the 2 mm physical bound. The diagnostic scan is
evidence for investigating the oracle, not permission to waive it.

The candidate changes no transport loop, sampling arithmetic, cutoff, step
fraction or test tolerance. No external electron benchmark, nonuniform-field
dose study or clinical plan/DVH study was added. CUDA cost is still the
earlier interleaved study's measurement (unresolved at roughly 1-2%);
the diagnostic timings are not a new performance comparison. The same-target
constructor and profile replays establish reproduction of the measured
candidate. No push or merge has been made.

## Magnetic build-up gate calibration, 2026-12-11

The maintainer authorized calibration of the two build-up failures that held
the clinical GS candidate. The revised gate passes at the prescribed seed on
both exterior-air paths, for A+B and for unchanged baseline physics, without
using its retry. The physical bounds remain 12 +/- 2 mm. No transport,
scattering-table construction, cutoff, step fraction or production default
changed in this calibration.

The replacement measures the slope at the two depth bounds instead of using
a noisy absolute argmax. On the locally unimodal curve of this water
benchmark, rising dose at 10 mm and falling dose at 14 mm bracket the maximum.
The original five-bin smoothed-argmax ordering, field-on peak shallower than
field-free peak, is retained. The measurement uses the central 6 x 6 cm
region, with a 2 cm margin to the beam edge, and 40 million histories per
field and attempt, as before. Uncertainty is reported but is not added to
either physical bound.

**What was rejected.** The previous central-1-cm argmax had a 3.70/3.55 mm
single-run spread and crossed the absolute gate in 51/54 of 100 baseline/A+B
runs. A cubic peak fit on a fixed 5-20 mm window looked stable on development
data, but an independent 100-seed check exposed a serious power defect: it
accepted all 100 profiles with their known peak shifted to 16 mm. The fit
pulled the answer back toward its fixed window. That candidate was rejected,
not committed or retried. Translation-following fits were also examined;
the derivative bracket avoids relying on their noisy nonlinear root.

The local derivatives are Gaussian-weighted cubic regressions with bandwidth
2 mm. A larger 2.5 mm bandwidth was rejected by independently known
asymmetric rise/fall profiles: it could hide a peak just outside the bound.
Tests use D(z) = (1-exp(-z/a))*exp(-z/b), whose exact maximum is
a*log(1+b/a), with rise lengths 2-5 mm and peaks at 9.5, 12 and 14.5 mm.
Other unit oracles check exact cubic derivatives, perfectly correlated depth
noise, paired peak-bootstrap covariance and disjoint retry streams.
These are test statistics in tests/buildup.py, not a new physics model or a
general-purpose multi-peak detector.

**Setups and independent measurements.** The original phantom and source are
retained: 20 x 20 x 8 cm water over 6 cm of air, 2.5 mm lateral and 0.5 mm depth
voxels, a 10 x 10 cm Ali-Rogers Varian 6 MV field from the existing 1000 cm
focal distance, EPICS compiled to 8 MeV, at zero and 1.5 T.
Each 40-million-history field is split into ten independent 4-million-history
batches, without pooling it with the exit-dose/lateral-shift fixtures.

Ten development replicates used seeds
20260711 + 104729*(1000 + 10*k + j). The rejected fixed-window candidate had
a fresh 100-replicate cohort starting at 2000. The final wider-region check
used another 100 replicates starting at 3000, with 1, 4 and 6 cm profiles
scored from the same histories. Each cohort uses j=0..9; its k spans all
declared replicates. The default exterior-air path repeated the final
magnetic fields at the same seeds; its identical field-free control was
reused. Every declared replicate is included.

Derivatives are linear functions of each batch profile, so their sample
covariance divided by ten includes correlations between depths. Relative
peak ordering uses 2048 paired whole-batch bootstrap draws. The measured
uncertainty check, before any use of Student p-values, is:

| Current-path quantity | Across-seed SD | RMS reported sigma | Ratio |
|---|---:|---:|---:|
| Slope at 10 mm, % D_max/mm | 0.08474 | 0.08557 | 0.990 |
| Slope at 14 mm, % D_max/mm | 0.09168 | 0.08820 | 1.039 |
| Field-free minus field-on peak, mm | 1.609 | 1.585 | 1.015 |

The default path gives slope ratios 0.990/1.038. Student intervals about the
empirical slope means cover 98/95 of 100 runs; this is a diagnostic about
measured means, not exact coverage against independently known physics.
Three of the original 100 final groups fail the joint gate on each path;
none fails the ordering component alone.

**The wider region changes dose level slightly, without a resolved change
in the tested peak slopes.** A final audit compared the original central
1 cm with the chosen 6 cm, using the same paired 100 replicates. Over
1-2 cm depth, the raw mean-dose difference, on a common 6 cm D_max scale,
is -0.4519 +/- 0.0789% at zero field and -0.3707 +/- 0.0764% at 1.5 T.
Those dose-level differences are resolved; widening the region is not
dose-invariant. At 1.5 T the 6 cm minus 1 cm boundary slopes differ by
-0.0117 +/- 0.0476 and +0.0183 +/- 0.0498% D_max/mm (paired SEM);
neither slope difference is resolved. Their mean-profile smoothed peaks
are 11.75/12.25 mm for 1/6 cm.

The development 4 cm region is closer to 6 cm. Their raw mean-dose
difference is -0.1271 +/- 0.0146% at zero field and
-0.1105 +/- 0.0165% at 1.5 T. After normalizing each region by its own
ensemble maximum, the 1-2 cm shape difference is -0.0141 +/- 0.0265%
at zero field and +0.0038 +/- 0.0331% at 1.5 T, both unresolved.
These dose uncertainties use 5000 whole-seed bootstrap draws that
recompute the maxima; fixing the estimated normalizers would understate
the shape uncertainty. At 1.5 T the 4/6 cm mean-profile smoothed peaks
are both 12.25 mm; at zero field they are 14.75/15.25 mm.
This supports the wider peak measurement in this specific broad water
field, not interchangeable absolute doses or transfer to arbitrary fields,
interfaces or nonuniform magnets. The audit changed no gate or stream.

**Retry calibration and its cost in power.** The attempt seeds remain
SEED + 104729*k. Within an attempt the ten batch seeds are
attempt_seed + 100*104729*j, so two adjacent attempts share no batch stream.
The 1000 measured independent batches were regrouped in this layout before
assessing it; both paths then have 2/100 joint rejections. This uses all the
batches, not a selection of passing seeds.

Ten thousand whole-batch resamples preserve depth, field and path
correlations. They give a joint rejection rate of 2.35% for the measured
unchanged profile, and 7.33% for the fixed development waveform translated
to peak at 12 mm. The registered per-attempt rate is conservatively rounded
to 0.08. Two attempts were declared before the prescribed-seed gate was run,
using the existing calibrated_retry mechanism: only a failure triggers the
second attempt, and every retry is reported. The estimated effective rate
for that calibration is 0.08 squared, or 0.64%; it is not a confidence bound
on an unknown true rate.

Power was measured by translating the fixed development waveform to nominal
peak positions and adding measured whole-batch residuals. The target refers
to translating its original five-bin-smoothed maximum at 11.25 mm; after
interpolation onto the 0.5 mm grid, the sampled noiseless argmax is 0.25 mm
shallower than every listed target (for example 11.75 mm for target 12 mm,
12.75 mm for target 13 mm). Thus the injection labels specify translations,
not sub-voxel peak measurements. Current/default results are nearly identical;
representative current-path rates are:

| Nominal injected peak, mm | Offset from 12 mm | One-attempt rejection | Two-attempt rejection |
|---|---:|---:|---:|
| 7 | -5 | 99.65% | 99.30% |
| 8 | -4 | 97.52% | 95.10% |
| 9 | -3 | 80.74% | 65.19% |
| 9.5 | -2.5 | 59.04% | 34.86% |
| 12 | 0 | 7.29% | 0.53% |
| 13 | +1, still inside tolerance | 30.58% | 9.35% |
| 14.5 | +2.5 | 95.35% | 90.92% |
| 15 | +3 | 99.81% | 99.62% |
| 16 | +4 | 100% | 100% |
| 17 | +5 | 100% | 100% |

These numbers are conditional on the specified waveforms and geometry.
They do not give a uniform false-alarm guarantee throughout the allowed
interval: the 13 mm row makes that limitation explicit. The test has high
power for nominal 4-5 mm shifts, but it does not demonstrate reliable 2 mm
resolution. Negative shifts just beyond the physical bound are particularly
hard to detect, and retries further reduce that power. A changed mean curve,
geometry, spectrum, scoring region or history count needs recalibration;
a reproducible bias must not be hidden with more retries.

![Measured region agreement and the calibrated rejection curve](assets/ere_buildup_calibration_20261211.png)

**Prescribed-seed results and gates.** The existing exit-excess and lateral
shift tests keep their original fixtures, seeds and thresholds. The new
build-up measurement uses separate independent batches, retaining the original
base seed and the same histories per field and attempt. Ten separately seeded
runs change the stream partition: this is a new prescribed realization,
not a reevaluation of the old failed dose array. The stream layout and retry
plan were frozen before these results were seen. All six tests in
test_ere_field_strength.py pass on A+B in 86.08 s, with no retry. Both
build-up tests also pass on baseline c2d83d1 executable source (the clean
study worktree at 4d8a541), with no retry, in 55.89 s.

Slopes below are normalized by the magnetic profile's own D_max; uncertainties
are one standard error from the independent batches.

| Construction / path | Slope at 10 mm, % D_max/mm | Slope at 14 mm, % D_max/mm |
|---|---:|---:|
| A+B / current | +0.3315 +/- 0.0868 | -0.3517 +/- 0.0577 |
| A+B / default | +0.3321 +/- 0.0868 | -0.3522 +/- 0.0578 |
| Baseline / current | +0.3064 +/- 0.0885 | -0.3359 +/- 0.0592 |
| Baseline / default | +0.3063 +/- 0.0885 | -0.3359 +/- 0.0593 |

The A+B ordering check is 14.25 -> 11.75 mm, with paired bootstrap SD of
the difference 0.647 mm; baseline gives 14.25 -> 12.75 mm, SD 0.685 mm.
These raw peaks are ordering diagnostics, not the absolute-bound statistic.
The old 14.25 mm prescribed-seed failures remain in the previous record;
they have not been erased or rerun into passes.

The complete fast tier passed: 3853 passed, 1 expected thin-target
bremsstrahlung skip, 184 deselected, in 2821.96 s. This includes the
21 new deterministic calibration-oracle tests. Ruff and formatting passed;
mypy checked all 93 source files, and the strict documentation build passed.

No production Python file changed in this calibration. The previous full
validation run's other 144 passes are retained; the entire validation tier
was not repeated after this test-only change. The affected six-test module
was rerun in full. An ordinary attempt now adds two separately measured
fields per path alongside the four exit-test fields; a retry adds two more.
Thus first-attempt module histories increase by 50%, while each build-up
measurement still uses the original 40 million per field. The extra histories
are not pooled to reduce that measurement's noise. The quoted wall times
are observations, not an interleaved timing study.

**Recommendation.** The calibrated gate resolves the specific blocker on
the bounded A+B implementation. Keep the 2 mm bounds and the recorded
power limitations together, and remeasure rather than assuming this
calibration transfers to a changed mean profile. The branch is ready for
the maintainer's integration review with its required checks passing; no
push or merge is made here. Electron beams remain externally uncertified, and no new
clinical-plan, nonuniform-field or external electron benchmark was run.

The ignored local_gs_calibration directory retains the development and
independent batch profiles, rejected-candidate results, frozen plans,
resampling summaries, gate logs and figure script. Transient GS caches are
removed after the checks; no calibration artifact is used by runtime code.

**Maintainer decision, 2026-12-12.** The maintainer accepted bounded A+B
and the calibrated magnetic build-up gate with the recorded dose changes,
conditional false-alarm rate and weaker detection near the depth bounds.
The existing validation evidence is accepted for integration review; this
does not claim that the full validation tier was rerun after calibration
or certify electron beams. The standing no-merge/no-push instruction remains
in effect; acceptance is recorded on the task branch.

## Series-node tail check, 2026-12-14

**Question.** The 2026-12-10 dose change comes mostly from the widest-bin
tail fit (B), not from the planar clinical nodes (A). At clinical energies a
millimetre substep keys a converged-series node (Lambda >= 300, reached at
theta2 of 8.6e-4 at 20 MeV and 7.3e-3 at 6 MeV in water), where only B
changed the rows. The earlier step-invariance check composed steps of
Lambda 10, which is A's domain. With B, the 0.20-minus-0.02 dose difference
also grew (6 MeV water -1.20 to -1.42%, 12 MeV -0.48 to -0.84%). Was B
angularly right where it acts?

**Method.** Deterministic, no transport. The actual bilinearly blended
production rows, integrated over every bin and over the fitted tail, were
compared with exact composition in Legendre space:
1 - <P_l> = 1 - exp(-Lambda_total G_l), with G_l the closed-form
screened-Rutherford moments. Water and cortical bone at 1-30 MeV; Lambda_total
3e3, 3e4 and 3e5 split into 1-100 equal steps of Lambda >= 300; l = 2, 3, 5,
10, 20, 50. "Atom" is the same rows with the tail parameter set to zero:
on legacy nodes the body bins are bit-identical, so this is the version-2
law. Single wide-angle steps (theta2 1-50) at 0.3, 1 and 6 MeV were checked
the same way.

**Result.** On series nodes the fitted tail composes correctly and the atom
does not. Relative error of the composed 1 - <P_l>:

| Case (water) | Atom, l = 2 / 3 / 5 | Fitted tail, l = 2 / 3 / 5 |
|---|---|---|
| 12 MeV, Lambda 3e4 in 30 steps | +2.73 / +2.35 / +0.10% | +0.17 / +0.03 / +0.02% |
| 20 MeV, Lambda 3e4 in 30 steps | +4.08 / +5.18 / +3.28% | +0.33 / +0.13 / +0.06% |
| 30 MeV, Lambda 3e4 in 30 steps | +4.78 / +7.00 / +7.11% | +0.47 / +0.26 / +0.15% |

Over every composition with all four bracketing nodes legacy and three or
more steps, the atom reaches +8.1% and the fitted tail about 2%. That 2%
occurs only where the blend includes Monte Carlo composition nodes just past
the theta2 0.03 boundary (2 MeV bone, Lambda 231-297); the atom shows the
same error there. It is the known remainder of the composition defect, not
the tail fit. At theta2 >= 1 the fitted t is 0.002-0.05 and the two laws agree
within 0.05%. Neither law has more than 0.17% error there.

**Interpretation.** The atom added wide-angle scattering that grew with the
number of steps, so it was larger at fraction 0.02 than at 0.20. This matches
A+B moving dose about twice as much at 0.02 as at 0.20. The widened
0.20-minus-0.02 difference is therefore not a scattering-table error. The
working hypothesis is a spatial substep error (hinge, energy loss or interface
handling) of the opposite sign, previously partly cancelled by the atom; this
check does not establish its cause. It belongs to the substep-fraction study.
Whether the dose moved toward measurement still needs an external electron
benchmark.

**Pinned.** tests/unit/test_gs_clinical_table.py::
test_series_node_steps_compose_to_the_spherical_law: 12 and 20 MeV, water and
bone, Lambda 3e4 in 3/10/30 steps, every bracketing node asserted to be a
series node, 1% bound (the existing composition test's bound). It fails in all
four cases with the atom and passes with the fitted tail.

## Forward elastic tail in the tabulated scattering power, 2026-12-15

**Finding.** A VHEE water benchmark against TOPAS (OpenTOPAS 4.3, Geant4
`g4em-standard_opt4`, 0.05 mm cuts) found pyradmc pencil beams too narrow:
the 50 % encircled-energy radius was 0.84-0.90 of TOPAS and the 90 % radius
0.89-0.94, at every depth from 5 to 70 cm and at 100, 150 and 200 MeV. The
integrated depth dose agreed within 1 % to 35 cm.

**Cause.** `eedl.element_scattering_power` built the nuclear scattering power
from EEDL's large-angle elastic reaction (MF=23/26, MT=525), which stops at
1 - mu = 1e-6. The forward part beyond the cutoff was dropped. Its docstring
named that approximation and bounded it at about 11 % at 20 MeV. Its share
grows as the screening angle narrows with energy: 24 % of the screened-
Rutherford transport moment of water at 100 MeV, 29 % at 200 MeV. The
compiled water table was 0.74 of the analytic Class-II value at 100 MeV and
0.70 at 200 MeV.

**Test.** Primary electrons only, zero-width pencil, water slabs of 1, 5, 10
and 20 cm, 100 and 200 MeV. TOPAS: phase space of primary e- on each exit
face, 1e5 histories. pyradmc: reference backend, 2e4 histories, secondaries
discarded. Median exit angle and median exit radius, ratio to TOPAS
(bootstrap SE about 0.006):

| | theta50 | r50 |
|---|---|---|
| version-2 table | 0.83-0.88 | 0.85-0.87 |
| with the forward tail | 0.97-0.99 | 0.97-1.00 |
| Moliere (Bethe), 1 cm | 0.97-0.98 | - |

The r50 at 200 MeV and 1 cm (about 50 um) is 1.21 with the tail; a
displacement detail at very short paths, without dose consequence.

**Fix.** The forward tail is EEDL's small-angle cross section
(sigma_526 - sigma_525, on the dense cross-section grid) times the <1-mu> of
the screened-Rutherford shape on [0, 1e-6] with the element's Moliere
screening parameter. The shape is screened Rutherford; the normalization is
EEDL's. Checked against EEDL itself: the screened-Rutherford integral
continuous with the tabulated P(mu) at the cutoff reproduces sigma_526 -
sigma_525 within 1-3 % for H and O at 10-44 MeV, and the screening parameter
that would make it exact is Moliere's within 1-4 %. Table format version 3.

**Effect on the table (water, tabulated / analytic Class-II).** Unchanged
below 2 MeV (tail < 0.3 %); 1.14 at 6 MeV (was 1.12), 0.94 at 10 (0.91), 0.96
at 20 (0.87), 0.96 at 100 (0.74), 0.97 at 200 MeV (0.70). The flat 0.95-0.97
above 15 MeV is the Mott factor the analytic anchor omits.

**Effect on dose (Warp CUDA, 2e5 histories, 0.5 x 0.5 x 0.1 cm voxels).**
r50 / TOPAS at 5-70 cm: 0.95-1.00 (mostly 0.98-0.99); r90: 0.97-1.01. The
deep depth-dose excess shrank: 100 MeV at 40 cm +1.9 % -> -0.1 %, 200 MeV at
70 cm +2.3 % -> +1.6 %. Clinical electron beams scatter more by the table
change: +4 % at 10 MeV, +10 % at 20 MeV.

**Not changed, open.** EEDL tabulates angular distributions at 0.256 MeV and
then 10 MeV; <1-mu> between is log-log interpolated. The table is 1.26 of the
analytic value at 3 MeV and 1.14 at 6 MeV. Whether that excess is the
interpolation or physics is not established. (Resolved 2026-12-17: the
interpolation; see "EEDL's angular gap in the tabulated scattering power".)

**Pinned.** tests/unit/test_eedl.py: the tail against a quadrature of the
screened-Rutherford shape at 1-1000 MeV, and a missing MT=526 raises.
tests/validation/test_eedl_water_scattering.py::
test_eedl_water_scattering_power_keeps_the_forward_tail_at_vhee: water at
20-250 MeV within [0.90, 1.02] of the analytic value (band predeclared; 0.70-
0.87 without the tail).

## Voxel-lattice artefacts under coarse transport voxels, 2026-12-15

**Question.** A VHEE water benchmark against TOPAS (zero-width electron pencil
at 100, 150 and 200 MeV, Warp CUDA, EPICS tables, dose in 1 mm depth bins of a
cylinder about the axis, `deposit_resolution_cm=0.05`) agreed within 1 % to
35 cm on 0.5 x 0.5 x 0.1 cm transport voxels with the axis on a voxel centre.
On 1 cm cubic voxels with the axis on a voxel *edge* it showed a sawtooth at the
voxel period and a first centimetre about 4 % low. Two independent mechanisms
were found; both are in the reference loop and the Warp kernel alike.

**1. The sawtooth: equal deposit pieces anchored at both ends (fixed).** The
primary's continuous deposit alone (100 MeV, 1 cm voxels, axis on a centre,
analytic data, 20k primaries) read 1.635 MeV/cm in the 1 mm bins touching each
face and 1.73 mid-voxel, against a flat 1.699 on 1 mm voxels. It fell about in
proportion to the resolution (face bins -3.8 % at 0.05 cm, -0.8 % at 0.01 cm)
and stayed when the bins were offset 0.5 mm from the faces. Cause: a half-step was cut into
`ceil(length / resolution)` equal pieces, slightly shorter than the resolution
and anchored at both ends, and half-steps start and end on faces; the midpoint
rule's error then has a fixed phase at every face instead of averaging out. The
documentation (CHANGELOG, `common_bin_divisor`, getting-started) already
described the intended layout, a fixed spacing from the step start, which the
code did not implement. With pieces of exactly the resolution from the start and
the remainder last (`substep_piece_bounds`), the same deposit is 1.700 +- 0.003
in every bin, aligned or offset. Paired against a finer filing of the same
histories (peak-to-trough of the profile folded on the voxel period):

| Case | Resolution | Equal pieces | Fixed spacing |
|---|---|---|---|
| 200 MeV, 1 cm voxels, 1 mm bins, EPICS | 0.05 (vs 0.01) | 4.6 % (face bins 0.968) | 0.11 % |
| 15 MeV, same | 0.05 (vs 0.01) | 3.3 % | 1.6 % (bin after a face 0.987) |
| 6 / 15 MeV, 0.25 cm voxels, 0.025 cm bins | 0.025 (vs 0.0025) | 6.3 / 8.3 % | 3.8 / 2.3 % |
| same | 0.0125 (suggested) | 2.4 / 3.9 % | 1.6 / 1.4 % |
| same | 0.005 | 0.8 / 1.4 % | 0.6 / 0.5 % |

What remains at clinical energies is the inclined step: a piece from a face
crosses `resolution * cos(theta)` of depth and is again not commensurate with
the bins. It falls with the resolution. The voxel totals, the books, the random
stream and the default path (`None`, one midpoint deposit) are unchanged.
Pinned in tests/physics/test_substep_deposit_spread.py (spacing of the first
half-step's deposits; the layout tiles a half-step without straddling a
commensurate bin edge).

**2. The entrance deficit: a pending discrete event is dropped when the
hinge's second chord meets a face (fixed by option (a), maintainer decision
2026-12-15; see "Discrete events across a cut substep").** The measurements
below are of the resampled flight. In an
interaction-limited substep the flight `s_int` sets the substep length `s`, the
hinge sits at `u s`, and the event fires at the end of the second chord. If that
chord meets a face it is cut there, `event_pending` is cleared, and the next
substep samples a fresh flight. The cut position depends on the sampled flight
through the hinge position, so the walked path is not a stopping time of the
event process, and the number of events per walked length falls below the cross
section. Oracle (Wald's identity): over a particle's substeps, the expected
number of Moller events is the sum of `rho sigma_i L_i`, with `sigma_i` the
cross-section the flight was sampled from and `L_i` the walked length. Measured
on the reference loop (analytic data, primaries' Moller events over the first
3 cm, 12k primaries per row, 1 sigma 0.8 %):

| Start | 15 MeV, 1 cm | 15 MeV, 2.5 mm | 20 MeV, 3 mm | 100 MeV, 1 cm | 100 MeV, 2.5 mm | 200 MeV, 1 cm |
|---|---|---|---|---|---|---|
| random lateral position | 1.004 | 0.988 | 1.004 | 0.993 | 0.994 | 1.001 |
| on a voxel edge | 0.892 | 0.972 | | 0.894 | | 0.903 |

On 0.5 x 0.1 cm voxels the ratio was 0.991 (100 MeV, axis on a centre), on
1 mm voxels 1.003 (15 MeV, random start). So for a particle that starts anywhere the scheme is unbiased within
the 1 % this resolves. It is biased for a particle moving along a face, whose
hinge turns it back across that face on most substeps. A zero-width pencil on a
voxel edge is that case at the entrance: at 100 MeV its Moller events in the
first millimetre ran at 0.14 /cm against 0.43, recovering to 0.42 by 9 mm as the
primary drifts off the face. Above 50 MeV the Bethe-Heitler photons are a
discrete channel of the same flight and were short by the same 29 % in the
first centimetre. The continuous loss is unaffected. The energy the missing
secondaries would have carried stays with the primary and is deposited deeper.
Energy deposited per 1 cm slab (reference loop, EPICS, 40k primaries per arm,
1 sigma about 0.2 to 0.3 %), axis on an edge over axis on a centre:

| Case | cm 1 | cm 2 | cm 3 to 6 |
|---|---|---|---|
| 200 MeV, 1 cm voxels | 0.961 | 0.986 | 0.991 to 0.994 |
| 200 MeV, 1 cm voxels, fraction 0.05 | 0.961 | 0.986 | 0.991 to 0.994 |
| 200 MeV, 1 cm voxels, fraction 0.02 | 0.961 | 0.988 | 0.988 to 0.993 |
| 200 MeV, 2.5 mm voxels | 0.989 | 0.999 | within 0.5 % |
| 200 MeV, 0.5 x 0.5 x 0.1 cm voxels | 0.996 | 0.999 | within 0.6 % |
| 15 MeV, 1 cm voxels | 0.961 | 0.991 | |
| 15 MeV, 1 cm voxels, fraction 0.05 | 0.985 | 1.001 | |
| 15 MeV, 2.5 mm voxels | 0.991 | 1.001 | within 1.1 % to 8 cm |

With the axis on a centre, 1 cm voxels agree with 0.5 x 0.1 cm voxels within
0.6 % per centimetre over 10 cm at 200 MeV. The bias scales with the substep: at 200 MeV
the substep stays face-limited at fractions 0.05 and 0.02, so nothing changes; at 15 MeV
fraction 0.05 shortens it below the voxel and the deficit falls to 1.5 %. Warp
CUDA shows the same (100 MeV, analytic data, 1 cm voxels, 100k histories per
arm): edge over centre 0.959, 0.986, 0.994, 0.994, 0.997 per centimetre. The
benchmark's coarse run read 0.961 to 0.963 of TOPAS in the first centimetre at
all three energies and 0.989 to 0.995 beyond.

**Options.**

- (a) Carry the unspent number of mean free paths across substeps: sample it
  once per event, decrement it by `rho sigma_i L_i` with the walked length of
  every substep, cut or not, and fire when it is used up. Wald's identity then
  holds by construction, whatever cuts the path. Cost: the random stream changes
  (one uniform per event instead of per substep), so every electron result on
  both backends moves by a realization; the change touches the boundary
  handling of AGENTS.md section 8 ("A hinge chord stops at a voxel face") and
  needs its Fano and VHEE gates and the air-gap checks on both loops, plus the
  CUDA default-path timing check. Whether it moves any of those gates' known
  residuals was not examined.
- (b) Keep the scheme and name it: unbiased within 1 % (measured above) unless a
  particle travels along a face. A zero-width pencil (a kernel) should then not
  be placed on a voxel face; on a centre it is unaffected. A spot with a
  physical width puts no particle exactly on a face.

The maintainer chose (a).

**3. The "+3 % at 3 to 5 mm" in the fine-voxel comparison** was the comparison
plot dividing 1 mm bins by a 5 mm block mean of TOPAS in the build-up gradient.
Bin by bin, the fine-voxel run agrees with TOPAS within 0.9 % (mostly 0.3 %)
over the first 12 mm at 100, 150 and 200 MeV, and within 0.6 % per centimetre
to 10 cm.

## Discrete events across a cut substep, 2026-12-15

**Decision (maintainer, 2026-12-15): option (a) of the section above.** The
flight to the next discrete event is carried across substeps as a number of mean
free paths. This is the same scheme in the reference loop and the Warp kernel.

- The number `n` is drawn once per event (`sample_mean_free_paths`, `-ln(1 - u)`),
  when the first substep with a discrete channel needs it. A particle that never has
  one (thin-target electron below `2 ECUT`) draws nothing, as before.
- Each substep's flight is `n / (rho sigma)` with that substep's `sigma`: Moller or
  Bhabha, plus Bethe-Heitler where it is a discrete channel, plus annihilation in
  flight. These are the substep-start values the event's channel is then chosen
  from.
- After the substep `n` is reduced by `rho sigma` times the path walked. That path is
  both chords as walked, cut at a face or not: on the field chord-1 cut, on a cut
  second chord, on exterior-air and air-gap steps alike. The nudge across a face is
  not counted; the next substep charges it as `carry`. `n` is clamped at zero.
- A fired event resets `n`, and the next event draws afresh.

Over a stretch of walked path the expected number of events is then
`sum rho sigma_i L_i` whatever ends the substeps, which is Wald's identity with
the walked path as the clock. Resampling per substep is exact only when the end
of each stretch does not depend on the flight. The face cut does depend on it,
through the hinge position.

The stream changes: one uniform per event instead of one per substep. Every
electron and positron result on both backends therefore moves by a realization.
The CUDA default path's cost is unchanged.

**Tests (red, then green).** `tests/integration/test_discrete_event_flight.py`
checks a 200 MeV pencil in 1 cm water voxels. A start on a voxel edge is the case
the bias lives in; a start on a voxel centre is the control. Over the first
centimetre it compares events per primary with `rho sigma(E0) * 1 cm`, at
`|z| < 3.5`. On the reference loop, 3000 primaries: Moller (Bethe-Heitler photons
by roulette weight) for an electron, Bhabha for a positron. On Warp CPU,
50k histories per arm: the edge/centre ratio of the energy deposited in the
first centimetre, for an electron and a positron. Against the old code:

| Check | Old scheme | New scheme |
|---|---|---|
| ref, edge, Moller per primary (expected 0.4259) | 0.2970 (z = -12.6) | passes |
| ref, edge, Bhabha per primary (expected 0.4208) | 0.2937 (z = -12.5) | passes |
| ref, centre, each channel | passes | passes |
| Warp CPU, electron, first-cm edge/centre | 0.9615 (z = -23.2) | passes |
| Warp CPU, positron, same | 0.9630 (z = -33.8) | passes |

`tests/physics/test_path_sampling.py` pins `sample_mean_free_paths` as the unit
free path. It draws the same uniform as `sample_path_length`, scaled by `mu`.

**Wald's identity after the change.** Same setup as the table above: reference
loop, analytic data, primaries' Moller events over 3 cm, 12k primaries,
1 sigma 0.8 %. Expected over observed:

| Start | 15 MeV, 1 cm | 15 MeV, 2.5 mm | 100 MeV, 1 cm | 200 MeV, 1 cm |
|---|---|---|---|---|
| on a voxel edge, before | 0.892 | 0.972 | 0.894 | 0.903 |
| on a voxel edge, after | 0.996 | 0.993 | 0.993 | 1.009 |
| random lateral position, after | 0.992 | 1.006 | 0.999 | 1.003 |

**Energy deposited per 1 cm slab, axis on an edge over axis on a centre** (EPICS,
1 cm voxels):

| Case | cm 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| 200 MeV, ref, before | 0.961 | 0.986 | 0.994 | 0.992 | 0.993 | 0.991 | 0.992 | 0.996 | 0.994 | 0.994 |
| 200 MeV, ref, after | 1.000 | 0.999 | 1.002 | 1.000 | 1.005 | 0.999 | 1.001 | 0.998 | 1.000 | 1.003 |
| 200 MeV, Warp CUDA, before | 0.960 | 0.988 | 0.991 | 0.993 | 0.994 | 0.994 | 0.996 | 0.995 | 0.995 | 0.996 |
| 200 MeV, Warp CUDA, after | 1.001 | 1.001 | 1.002 | 1.001 | 1.002 | 1.000 | 1.000 | 1.002 | 1.002 | 1.000 |
| 15 MeV, ref, before | 0.961 | 0.991 | 1.008 | 1.005 | 0.994 | 0.988 | 0.979 | 0.992 | 1.087 | |
| 15 MeV, ref, after | 1.008 | 1.011 | 1.015 | 1.003 | 0.987 | 0.971 | 0.929 | 0.906 | 1.080 | |
| 15 MeV, Warp CUDA, before | 0.962 | 1.003 | 1.007 | 1.004 | 0.997 | 0.982 | 0.974 | 0.994 | 1.072 | |
| 15 MeV, Warp CUDA, after | 1.008 | 1.013 | 1.014 | 1.005 | 0.986 | 0.965 | 0.932 | 0.922 | 1.091 | |

The reference rows use 40k primaries per arm, 1 sigma about 0.2 % (more in the
15 MeV falloff). The Warp rows use 200k histories per arm, 1 sigma about 0.05 %.
At 200 MeV the lattice dependence is gone within the 0.2 % the reference resolves,
and within about 0.2 % on Warp.

**Open: the cut chord at clinical energies.** At 15 MeV the first centimetre is
fixed, but the edge pencil now reads 0.93 / 0.92 of the centre in the falloff at
7 / 8 cm. Before the change that loss was masked by the dropped events' extra
energy. It is not the flight: with the change the edge pencil's primary has 0.431
Moller deltas in the first centimetre against 0.428 on a centre. What still
differs is set for the planned substep while a face cuts the walked chord. The
primary emits 37 % more thin-target photons per centimetre in the first
centimetre on the edge (0.120 against 0.088; 0.094 against 0.088 in the
second). It also deposits 0.8 to 1.4 % more continuous energy per centimetre
over the first 3 cm. Both point at the hinge deflection and the thin-target
emission probability: each is set for the full substep and applied however short
the walked chord is. That is consistent with what is measured; it is not
established. Forcing Bethe-Heitler at 15 MeV (reference, 20k primaries) leaves the
falloff at 0.945 +- 0.014 and 0.907 +- 0.035 at 7 and 8 cm, so the emission
alone does not explain it. Only a particle travelling along a face is affected,
which is the case a zero-width pencil on a voxel edge creates. Not fixed here: it
is a change to the hinge, not to the flight.

**Timing (CUDA default path, RTX A6000).** Four interleaved processes per
version, five warm repeats each, 64^3 grid at 0.25 cm, analytic data. Median of
the per-process medians, new over old:

| Workload | New / old |
|---|---|
| 12 MeV electrons, thin target, 8M histories | 1.001 |
| 6 MeV photons, 40M histories | 1.003 |
| 200 MeV electrons, Bethe-Heitler, 1M histories | 0.996 |

**Gates.** The validation tier passed whole on the EPICS tables: 147 tests,
1 h 08 min, no retries. That covers the three Fano gates in a field and without
one, the VHEE Fano gates and the electron-transport validation. The fast tier
gave 3868 passed, 1 skipped and 6 failed. The air-gap and exterior-air checks on
both loops passed except the two Warp-against-reference cases below. None of the
six failures is a bias of the change:

- `test_gs_disk_cache` was an instrument defect that the new stream exposed. Its
  uncached arm built rows without the widest-bin tail, and the sampler reads that
  tail when it draws the first bin. Fixed in the test by building with
  `gs_node_row`; it passes.
- `test_gs_step_schedule::test_schedules_agree_at_the_shipped_default_fraction`
  read 0.964 against its band of 0.97 to 1.03. The band is statistical, not the
  physics statement its docstring claims. The 150-history GS/Gaussian
  substep-count ratio over 12 seeds `SEED + 104729 k` fell outside it at 3 of 12
  seeds with the old code (0.953 to 1.000; 0.9998 at the shipped seed) and at 5 of
  12 with the new (0.943 to 1.015). At 1500 histories it is 0.982 (old) and 0.978
  (new). Re-powered since; see "Fast-tier statistics after the carried flight".
- `test_air_gap_transport::TestWarp::test_matches_the_reference[bath-photons]`
  (CPU and CUDA, one realization: chi2 128.9 on 63 voxels, p = 5.2e-3). Its
  per-voxel batched chi-squared fails far above alpha at seeds `SEED + 104729 k`:
  6 of 16 with the old code and 4 of 16 with the new. Pooled over 16 further
  seeds, with the seed spread as sigma, Warp and the reference agree (sum of z^2 =
  60.2 on 64 voxels, total 1.018 +- 0.019). Per seed the reference's grid total
  swings by 7 % (1 sigma) as a whole. The voxels are strongly correlated, and that breaks the
  statistic's null, as the bath-electrons case already showed. Left failing: the
  fix is a block comparison with a measured rate (AGENTS.md section 2.4: such a
  statistic is fixed, not retried). Since redesigned; see "Fast-tier statistics
  after the carried flight".
- `test_exterior_air_transport::test_warp_matches_the_reference_through_the_path[1.5T]`
  (CPU and CUDA, p = 3.8e-3 and 1.5e-3). The other 11 of 12 scanned seeds pass on
  the new code (lowest p 0.041; old code 12 of 12). That is consistent with the
  documented 3 % null rate at 1.5 T. It has no recorded power, so a calibrated
  retry cannot be added as section 2.4 requires. Left failing for a decision;
  the 120-seed scan since is in "Fast-tier statistics after the carried flight".

## Fast-tier statistics after the carried flight, 2026-12-15

The maintainer approved three designs (2026-12-15) for the tests the carried
flight's new stream failed. Seeds are `SEED + 104729 k`. Only the bath photons'
history count changed (below).

- **`test_gs_step_schedule`, shipped fraction** (commit `591a7c4`). The 3 % band
  stays the hypothesis. The GS/Gaussian substep-count ratio now carries a sigma
  from 30 paired batches of the same 150 histories (delta method). The test fails
  only if the ratio lies outside the band by more than `t(0.99, 29) = 2.46` sigma.
  - Over 120 seeds the ratio is 0.983, with spread 0.021 against a median sigma
    of 0.022.
  - False alarms: 0 of 120; the bare band failed 34 of 120.
  - With the ratio rescaled onto either band edge, 1 of 120 fail, the nominal
    rate.
  - Power: 31 % against a GS schedule 5 % short (ratio 0.934), 78 % at 0.90.
    That is poor, and it is reported, not bought with histories.
- **Bath photons, Warp against the reference** (commit `6268ae8`). The per-voxel
  chi-squared becomes the bath-electrons design: eight blocks, the
  unequal-covariance Hotelling T^2 and 64 batches per side. That is 12 800
  reference and 128 000 Warp histories, against the per-voxel case's 1 600 and
  16 000; the maintainer accepted the increase (2026-12-15). The reference arm
  takes about 6 s and each Warp device under 1 s.
  - 200 seeds: 1 false alarm (0.5 %, KS p 0.62), so there is no retry.
  - Power, as a bias injected into the Warp blocks: 64 % at +10 % everywhere,
    98 % at +15 %. One block needs +30 % to reach 69 %.
  - A reference block has 6 % sigma at these histories, which limits the power.
- **Exterior air, 1.5 T: stopped, then option 2 adopted** (maintainer decision
  2026-12-15; the six x-layer Hotelling T^2, recalibrated on the committed test:
  0 of 120 false alarms at 1.5 T, 2 of 120 at 0.35 T, power 120 of 120 against
  the four-fold map at each field).
  The scan that stopped it: The block chi-squared was scanned
  over 120 joint seeds on CUDA at the current code.
  - 1.5 T fails 7 of 120: 5.8 %, 95 % interval 2.4 to 11.6 %, binomial p 2e-4
    against 1 %. Pooled with the 3 of 100 recorded before, 4.5 %.
  - 0.35 T fails 0 of 120.
  - Power against a Warp exterior map with its safety inflated four times is
    120 of 120 at both fields. At 1.5 times it is 2 to 3 %, which is no power.
  - That is a null failing about five times nominal, which section 2.4 says is
    fixed, not retried. The test stays as it is and fails at the shipped seed
    (p = 1.5e-3); the maintainer decides.
  - The options, measured on the same 120 seeds:
    1. A calibrated retry at the measured rate. Five attempts reach 1e-6, at
       a power of 1.0 per attempt against the four-fold map.
    2. A Hotelling T^2 on region sums of the 24 replicates, which is a
       redesign. Six x-layers give 0 of 120 (1.5 T) and 2 of 120 (0.35 T),
       with power 1.0 against the four-fold map at both fields. Octants or
       z-layers keep the null but lose that power at 1.5 T (2 to 6 %).

## Cut-chord residual at clinical energies, 2026-12-15

**Question.** With the flight carried, a pencil along a voxel face still differs
from one on a voxel centre in the falloff (section above). The task was to
measure its scope and mechanism; nothing is fixed here.

**Setup.**
- Physics and data: default physics, water, EPICS tables, cubic transport voxels.
- Positions: the beam on the corner of four voxel columns ("edge"), or on a voxel
  centre.
- Scoring: energy per 5 mm depth bin in one cylinder about the beam axis,
  `deposit_resolution_cm=0.05`.
- Warp CUDA, 10M histories per arm, independent seeds per arm. Ratios are edge
  over centre, with 1 sigma in units of the last digit.

| 15 MeV | 1 to 3 cm | 5.0 to 5.5 | 6.0 to 6.5 | 7.0 to 7.5 cm |
|---|---|---|---|---|
| 1 cm, pencil | 1.011 to 1.014 | 0.970(4) | 0.941(6) | 0.911(11) |
| 1 cm, spot sigma 1 mm | 1.003 to 1.005 | 0.990(4) | 0.978(4) | 0.967(14) |
| 1 cm, spot 2 mm | 1.002 to 1.003 | 0.995(4) | 0.988(5) | 0.982(11) |
| 1 cm, spot 3 mm | 1.000 to 1.001 | 0.998(4) | 0.996(7) | 0.991(13) |
| 1 cm, pencil on a face only | up to 1.009 | | | 0.946(10) |
| 5 mm, pencil | 1.007 | 0.983(5) | 0.967(5) | 0.950(13) |
| 5 mm, spot 1 / 2 / 3 mm | within 0.001 | | | 0.990 / 0.998 / 0.999 |
| 2.5 mm, pencil | 1.003 to 1.004 | 0.991(5) | 0.982(7) | 0.972(14) |
| 2.5 mm, spot 1 / 2 / 3 mm | within 0.001 | | | 0.999 / 0.997 / 0.999 |
| 2 mm, pencil | 1.003 | 0.993(3) | 0.987(6) | 0.978(14) |
| 2 mm, spot 1 / 2 / 3 mm | within 0.001 | | | 0.997 / 0.998 / 0.999 |

Beyond the practical range the pencil's bremsstrahlung tail reads high on the
edge: 1.05 to 1.09 (1 cm), 1.03 to 1.05 (5 mm), 1.01 to 1.03 (2 to 2.5 mm).

| Pencil, other energies | Before the peak (max) | Falloff (min) |
|---|---|---|
| 6 MeV, 1 cm | 1.063(2) at 0.5 to 1 cm | 0.853(11) at 2.5 to 3 cm |
| 6 MeV, 2.5 mm | 1.026(2) | 0.930(8) |
| 6 MeV, 2 mm | 1.022(2) | 0.942(14) |
| 6 MeV, 2.5 / 2 mm, spot 1 or 2 mm | within 0.001 | 0.997 to 0.999 |
| 20 MeV, 1 cm | 1.007 | 0.933(16) at 9.5 to 10 cm |
| 20 MeV, 2.5 / 2 mm | 1.002 | 0.980(8) / 0.983(16) |
| 50 MeV, 1 cm / 2.5 mm | 1.002 / 1.001 | 0.992 / 0.996 |

**Reference spot check.** The reference loop (scratch copy, base behaviour) was
run with 40k histories per arm. At 15 MeV and 1 cm it gives 0.923(9), 0.922(14)
and 0.912(21) at 6.0 to 7.5 cm, against Warp's 0.941, 0.925 and 0.911. At 6 MeV
and 2.5 mm it gives 0.960(7) and 0.921(15), against 0.956 and 0.930. Both loops
show it.

**Mechanism.** Counters on the reference loop record the primary's substeps whose
second chord a face cuts:

| | 15 MeV, 1 cm, edge | centre | 6 MeV, 2.5 mm, edge | centre |
|---|---|---|---|---|
| substeps with a cut second chord | 16.0 % | 12.4 % | 23.6 % | 20.8 % |
| planned path not walked, per cut | 17.5 % | 9.0 % | 15.3 % | 10.7 % |
| thin-target photons per primary | 0.496 | 0.463 | 0.134 | 0.133 |

A cut substep keeps the full substep's hinge deflection and emission probability
on a shorter walked path, and an edge pencil cuts more often and loses more path
per cut. Three scratch variants of the reference loop (never committed) separate
the parts, each with 40k histories per arm:

- `nocut2`: the second chord is not cut at a face. This is exact in homogeneous
  water only.
- `deflwalk`: on a cut, the hinge angle is scaled by
  `sqrt(walked / planned path)`, keeping the azimuth, and the second chord is
  recomputed and recut once. This is a diagnostic approximation, a Gaussian
  scaling applied to the GS angle.
- `emitwalk`: the thin-target photon is kept with probability
  `walked / planned path`, thinning the emission to the walked path.

The table gives edge/centre energy over the region:

| Variant | 15 MeV, 1 cm: 1 to 3 cm | 15 MeV, 1 cm: falloff 5.5 to 7.5 cm | 6 MeV, 2.5 mm: 0 to 1.5 cm | 6 MeV, 2.5 mm: falloff 2 to 3.5 cm |
|---|---|---|---|---|
| base | 1.017(3) | 0.935(7) | 1.015(3) | 0.952(8) |
| nocut2 | 1.003(2) | 1.000(7) | 0.995(2) | 1.007(7) |
| deflwalk | 1.000(2) | 0.983(7) | 0.998(2) | 1.002(8) |
| emitwalk | 1.016(2) | 0.956(7) | 1.017(2) | 0.955(8) |

The cut chord is the whole effect: `nocut2` removes it. The deflection set for
the planned path is most of it. At 15 MeV and 1 cm it is about 75 % of the
falloff deficit and all of the build-up excess; at 6 MeV and 2.5 mm it is all of
both. The emission is about a third of the 15 MeV, 1 cm falloff deficit (0.021 of
0.065; the two shares add to 1.07 of it, within their sigma) and nothing at 6 MeV. It is also the high
bremsstrahlung tail; forcing Bethe-Heitler on Warp removes the tail (0.99 to
1.00) and leaves the falloff at 0.933(12) (1 cm) and 0.980(15) (2.5 mm).

**Scope for a Dij.** Take a pyRadPlan-style electron Dij: bixel grid aligned with
the dose grid, 2 to 3 mm voxels, zero-width beamlets. A beamlet on a voxel corner
reads 2 to 3 % low in the distal falloff at 15 to 20 MeV and 6 to 7 % low at
6 MeV, with up to +2.6 % before the peak at 6 MeV. On a voxel centre it is
unaffected, and on a face only it is about half. Every beamlet on the lattice has
the same sign, so a plan made of them carries the falloff deficit; it does not
average out. Whether pyRadPlan's beamlet axes fall on voxel faces depends on the
isocentre, which was not examined. A beamlet with a lateral sigma of 1 mm is
within 0.3 % at 2 to 2.5 mm voxels at 6 and 15 MeV. At 50 MeV and above it is
under 1 % even for a pencil on 1 cm voxels.

**Fix options (none implemented; each needs the Fano gates of section 8, the
VHEE gates and the air-gap checks on both loops, plus the CUDA timing).**

1. Deflect for the walked path on a cut second chord, as `deflwalk` does,
   but done properly. Under GS that means a second angle draw at the walked path's
   `<theta^2>`, then recomputing and recutting the chord. A second cut needs a
   rule (the PENELOPE-style iteration converges in practice). Cost: one more
   distance-to-face and one more angle sample on the 12 to 24 % of substeps that
   are cut. Expected effect: the deflection share, about 75 % at 15 MeV and
   1 cm, and all of it at 6 MeV and 2.5 mm.
2. Thin the thin-target emission to the walked path, as `emitwalk` does. Cost:
   one uniform per emitting cut substep; it moves the emission from the hinge to
   the chord end only when kept. Expected effect: the emission share, about a
   third of the deficit at 15 MeV and 1 cm, plus the bremsstrahlung tail.
3. Limit the substep near a face (a skin or safety rule as in
   PRESTA-II/EGSnrc), so that the hinge cannot reach the face. This is the
   standard cure, and it would also make options 1 and 2 moot. Cost: more
   substeps for every particle near a face; it changes the step schedule, so it
   needs the substep-fraction measurements of section 8 again.
4. Do not cut at a face between voxels of equal material and density
   (`nocut2`'s premise). It is exact there and removes the whole effect in
   water. It does nothing in a CT-derived grid, where neighbours differ, so it is
   not a general fix.

A no-code mitigation for users: give electron beamlets a physical spot width
(sigma of 1 mm or more), or keep beamlet axes off voxel faces.

## Thin-target emission over the walked path, 2026-12-16

**Decision (maintainer, 2026-12-16): option 2 of the section above.** The
thin-target photon is emitted with a probability linear in the path the substep
walks, not the one it planned. Option 1 is not taken. Option 3 and any change to
the default step fraction wait on the maintainer's own TOPAS check and absolute
runtimes; the deflection share of the cut-chord residual stays open.

**Scheme.** Both loops, statement for statement.

- The emission uniform `u` is drawn where it always was, after the continuous loss,
  so the random stream does not move. Only the comparison moves: emit if
  `u < walked_emission_probability(p, W, P)`, which is `p W / P` with `p` the
  probability for the planned path `P = s_in + carry` and `W` the path walked
  (`pyradmc.physics.brems`, compiled for Warp). A substep that walked its plan
  passes `W = P` and gets `p` itself, so every uncut substep makes the same decision
  to the bit as before.
- Hinge, second chord cut or not. A substep walks at most its plan plus a nudge (a
  face-limited second chord stretched onto its face), so a uniform with
  `u >= p (P + nudge) / P` cannot emit and costs nothing more. For the few that can,
  the second chord is probed as it will be walked without a photon: its direction
  (under a field, bent at the energy it has without one), its face, and the cut rule,
  computed exactly as the chord itself computes them. Then `W = s1 + carry + s2` if
  the face cuts it, else `P`. An emitted photon is sampled (1/k on [PCUT, E]), born
  at the hinge along the post-hinge direction, and capped at `E - d2` with `d2` the
  planned second-chord loss, as before; the walked loss is never larger, so the
  energy stays exact. No photon is sampled unless it is emitted, so there is no
  held-out energy to return: a substep that does not emit keeps its kinetic energy
  and deposits nothing for the photon.
- The second chord itself is then laid out once, after the emission, at the energy
  left, exactly as before. Non-emitting and emitting substeps are therefore walked as
  before; only the decision differs. (A first version laid the chord out before the
  decision and again after an emission under a field, in a loop; it gave the same
  histories and cost 6.2 to 6.8 % on the CUDA default path.)
- First chord cut under a field (`exterior <= 0`): the branch used to end the substep
  with no decision, so these substeps never emitted. It now decides on
  `W = s1 + carry` with the same uniform. The photon is born where the walk ended, on
  the face, along the direction there (there is no hinge to put it at), capped only at
  the energy left, since no loss is owed.
- Range-out: `P` is already the shortened path. Air gap and exterior air take the same
  rule; a long exterior-air step is never cut, so it has `W = P`.
- Positrons take the same path. Bethe-Heitler is untouched: its photon is a discrete
  event and already rides on the carried flight.

**Exactness.** Without a field `W` depends on the hinge position, angle and azimuth
and on the geometry, all independent of `u`, so the probability of an emission given
the walked path is `p W / P` = rate times walked path, term by term: Wald's identity
with the walked path as the clock. Under a field the electron that emits walks
`W(k)`, while the decision used `W(0)`, the path walked up to the emission. The
expected count then differs from rate times walked path by `rate * q * E[W(k) - W(0)]`,
which is second order in the per-substep emission probability `q`: the order of the
"at most one photon per substep" Bernoulli approximation already named in
`pyradmc.physics.brems`. It was not measured apart; the field case below is within
its sigma.

**Test.** `tests/integration/test_thin_target_emission.py`; the reference cases run
in the fast tier, the Warp check below in the validation tier. The oracle is
Wald's identity: thin-target photons born in the first centimetre per 200 MeV
primary, against the rate at 200 MeV times 1 cm. The path equals the depth to 1e-4,
and the rate falls by about 0.35 % over the centimetre (0.13 sigma). 6000 primaries,
fixed seed, |z| < 3.5.

| Case | Before (ratio, z) | After (z) |
|---|---|---|
| electron, voxel edge | 1.351, +11.6 | passes |
| positron, voxel edge | 1.350, +11.6 | passes |
| electron, edge, 1.5 T across the beam | 1.210, +7.3 | passes |
| electron and positron, voxel centre | passes | passes |

At 30 000 primaries the fixed loop gives 0.986 to 1.001, all within 1.2 sigma. The
field case cuts the first chord about once per primary, but those chords are microns
long there and carry 0.2 % of the emission. It runs the branch without resolving it.
In realistic field cases (15 and 6 MeV, 2.5 mm voxels, 1.5 T, scratch counters) the
first-chord cuts carry 0.8 to 1.1 % of the emission probability, all of which the old
branch dropped.

The kernel cannot show its photons, so its check is the energy that leaves a water
box under 1 cm voxels in which a 20 MeV pencil on a voxel edge stops. What escapes is
mostly thin-target photons. Welch's z on independent runs, |z| < 3.5:

| | Escaped, MeV per primary |
|---|---|
| Warp CPU, old kernel (1M histories) | 1.9605(46) |
| Warp CPU, fixed kernel (1M) | 1.8365(45) |
| Reference, fixed (200k) | 1.8371(47) |

At the test's history count the old kernel against the fixed reference gives
z = +6.5, and the fixed kernel z = +1.4. The check takes about 50 s of Warp CPU, so
the maintainer moved it to the validation tier (2026-12-16).

**Before and after.** Reference loop, default physics (thin-target), EPICS tables, a
zero-width pencil, energy per 5 mm depth bin over the whole lateral extent, 40k
histories per arm, the same seeds before and after. The truth is a run with one
6.67 cm voxel, so that no face is met (Warp, f = 0.02).

| 15 MeV, 1 cm | 1 to 3 cm | Falloff 5.5 to 7.5 | 7.0 to 7.5 | Tail 8.5 to 10 |
|---|---|---|---|---|
| centre, before | 1.001(2) | 0.986(5) | 0.970(16) | 1.033(39) |
| centre, after | 1.001(2) | 0.989(5) | 0.972(16) | 1.022(39) |
| edge, before | 1.018(2) | 0.922(4) | 0.885(14) | 1.143(43) |
| edge, after | 1.018(2) | 0.944(4) | 0.911(14) | 1.006(38) |

| 6 MeV, 2.5 mm | 0 to 1.5 cm | Falloff 2 to 3.5 | 2.5 to 3.0 | Tail 3.5 to 5 |
|---|---|---|---|---|
| centre, before | 1.010(2) | 0.968(5) | 0.960(11) | 1.047(71) |
| centre, after | 1.010(2) | 0.970(5) | 0.964(11) | 1.001(68) |
| edge, before | 1.026(2) | 0.922(5) | 0.884(11) | 1.188(77) |
| edge, after | 1.026(2) | 0.928(6) | 0.892(11) | 1.084(71) |

Bremsstrahlung photons per primary, all generations, as weight sums (Poisson sigma
about 1 % at 15 MeV and 2 % at 6 MeV per entry):

| | Centre, before / after | Edge, before / after | Edge over centre, before / after |
|---|---|---|---|
| 15 MeV, 1 cm | 0.641 / 0.632 | 0.681 / 0.626 | 1.061 / 0.991 |
| 6 MeV, 2.5 mm | 0.190 / 0.185 | 0.193 / 0.178 | 1.015 / 0.961 |

The 6 MeV edge-over-centre ratio after the fix is 2 sigma low. A separate run of
24 000 primaries per arm (analytic data, primary photons only, no roulette) gives
1.010(21). Same-seed differences are precise because uncut substeps do not move. The
edge pencil lost 8 % of its photons at both energies, and the centre 1.5 % (15 MeV)
and 3 % (6 MeV). The high bremsstrahlung tail of the edge pencil is gone at 15 MeV
(1.143 to 1.006). At 6 MeV it falls from 1.188 to 1.084, within the tail's 7 %
sigma. The falloff gains 2.2 points at 15 MeV on the edge (0.922 to 0.944), which
is the emission share measured before, and under 1 point at 6 MeV. What is left is
the deflection share.

**Correction to "Cut-chord residual at clinical energies".** Its spot results are
edge over centre. Against the lattice-free run both arms are low, and so is a pencil
on a voxel centre. On Warp at the default f = 0.2, on 2 to 2.5 mm voxels, a centre
pencil and spots with sigma 1 to 2 mm (edge or centre alike) read:

- 6 MeV: about 0.97 to 0.98 at 2.0 to 2.5 cm, and 0.92 to 0.93 at 2.5 to 3.0 cm.
- 15 MeV: about 0.955 and 0.93 at 7 to 8 cm.

At 6 MeV on 2.5 mm, against the one-voxel run at f = 0.02 (last two falloff bins):

| f | Centre pencil | Edge pencil |
|---|---|---|
| 0.2 | 0.976 / 0.954 | 0.934 / 0.887 |
| 0.05 | 0.995 / 0.988 | 0.966 / 0.941 |
| 0.02 | 0.998 / 0.997 | 0.985 / 0.974 |

"A beamlet with a lateral sigma of 1 mm is within 0.3 %" therefore holds for the
edge/centre ratio only, not for the dose. That is the deflection share, and it is
open.

**Gates** (at the committed code):
- Validation tier with the EPICS libraries: 147 passed. That includes the Fano gates
  (16 magnetic: field, field-free and converged; 14 VHEE; 6 exterior air), 10
  realistic exterior-air checks and the 4 converged air-gap checks, on both loops.
- Fast tier: 3879 passed, 1 skipped, 1 failed. The failure is
  `tests/dij/test_dij_warp.py::TestTruncationAgainstDVH`, on CUDA only: D98 moves by
  5.14e-3 under truncation at 1e-3, against a 5e-3 bound. Its secondary electrons
  take the new decision, so the realization changed. The shift is not deterministic
  across seeds, although the docstring says it is. Over 32 seeds (`SEED + 104729 k`,
  CUDA) the code before the fix gives at most 3.9e-3, at the shipped seed, and none
  over the bound. The fixed code gives 5.14e-3 at the shipped seed, the rest at most
  2.9e-3, so 1 of 32 over. The maintainer chose the next seed by the declared rule
  (`k = 1`, 2026-12-16); the bound is unchanged, the docstring now states the
  measured spread, and the test passes on CPU and CUDA.
- CUDA default path, the fixed code over the code before it (interleaved, 3 rounds of
  3, no other process on the GPU):
  - 12 MeV electrons: 1.015 to 1.048;
  - 6 MeV photons: 1.015 to 1.034;
  - 200 MeV electrons (Bethe-Heitler): 0.988 to 1.000.

## EEDL's angular gap in the tabulated scattering power, 2026-12-17

**Finding.** A clinical electron check against TOPAS (OpenTOPAS 4.3, Geant4
`g4em-standard_opt4`, 0.05 mm cuts; zero-width pencil in a 40 x 40 cm water box,
energy within r < 19.5 cm per 1 mm of depth, which is the central-axis depth dose
of an infinitely broad field) found the 6 MeV R50 1.2 mm short and the first
centimetre's dose 5 % high, on a single 13.3 cm voxel where no voxel face is met.
With the tabulated scattering power swapped for the analytic one, the same reference
run read R50 0.2 mm short and the first centimetre 1 % high. At 15 MeV the tables
agreed within 0.2 mm. The R50 gate against EGS4 ran only on the analytic set.

**Cause.** EEDL tabulates the elastic angular distribution (MF=26/MT=525) at sparse
energies, with nothing between 0.256 and 10 MeV; the cross sections are dense.
`element_scattering_power` interpolated <1-mu> log-log across the gap. Over it the
screening parameter falls by three orders of magnitude and the large-angle part's
mean changes regime (the screening angle passes the 1 - mu = 1e-6 cutoff), so <1-mu>
is no power law of the energy. Water read 1.10 at 1 MeV, 1.27 at 2, 1.26 at 3, 1.14
at 6 and 1.04 at 8 MeV of the analytic Class-II value. EEDL's own nuclear transport
moment at the nodes, against `nuclear_scattering_power` for the element alone:

| | 0.064 MeV | 0.128 | 0.256 | 10 | 21.25 | 66.25 |
|---|---|---|---|---|---|---|
| O | 0.967 | 0.951 | 0.951 | 0.939 | 0.946 | 0.955 |
| H | 0.990 | 1.060 | 1.133 | 0.935 | 0.942 | 0.950 |

Oxygen carries 97 % of water's nuclear moment. The 1-6 MeV excess was the
interpolation, not EEDL. The same rule also made a smaller bump between the 10 and
21.25 MeV nodes: 0.969 at 15 MeV against 0.943 and 0.946 at the nodes.

**Fix.** At each angular node, the ratio of EEDL's moment (large angle plus forward
tail) to the screened-Rutherford nuclear moment with the element's Moliere screening
(`goudsmit_saunderson.nuclear_scattering_power`, factored out of
`transport_moment_scattering_power`); between the nodes the ratio is interpolated
log-log and multiplied by the analytic value on the dense grid. At a node the result
is EEDL's moment. Stated approximation: between the nodes the energy dependence is
screened Rutherford's; across the gap the oxygen ratio changes by 1.3 %. Table format
version 4.

**Effect on the table (water, tabulated / analytic Class-II).** 0.96 at 0.1-0.5 MeV,
0.95 at 1-3, 0.94-0.95 at 4-15, 0.95-0.96 at 20-200 MeV. VHEE values moved by -0.4
to -0.7 % (20-200 MeV), 15 MeV by -2.4 %, 0.2-0.3 MeV by under 0.6 %.

**Effect on dose.** R50 of a broad beam against EGS4 (Rogers & Bielajew 1986, Table
III; reference loop, 16 000 histories, the R50 gate's estimator):

| MeV | 3 | 5 | 8 | 10 |
|---|---|---|---|---|
| EPICS, before | 0.947 | 0.955 | passes | passes |
| EPICS, after | 1.020(7) | 1.013(7) | 1.018(4) | 1.022(5) |
| analytic (recorded, Warp 4e5) | 1.024 | 1.009 | - | 1.005 |

Pencil against TOPAS, Warp CUDA, 3e7 histories, R50 shift in mm (big voxel at
f = 0.2 / 0.02; 2.5 mm voxels, beam averaged over one cell, f = 0.2 / 0.02):

| | 6 MeV big | 6 MeV 2.5 mm | 15 MeV big | 15 MeV 2.5 mm |
|---|---|---|---|---|
| before | -1.20 / -1.23 | -1.50 / -1.25 | -0.22 / -0.14 | -0.50 / -0.22 |
| after | +0.17 / +0.17 | -0.08 / +0.15 | +0.76 / +0.85 | +0.39 / +0.75 |
| analytic power, big voxel | -0.11 | - | +0.24 | - |

The first centimetre at 6 MeV went from 1.050 to 1.003 of TOPAS. At 15 MeV the old
agreement was partly the gap excess, which 15 MeV tracks reach in their last
centimetres; the tables now read 0.8 mm (1.3 %) long against TOPAS, and the
analytic power, about 5 % stronger, 0.24 mm. TOPAS sits between the two. Whether
EEDL's 0.94-0.95 of screened Rutherford (its Mott and screening corrections) or a
value nearer 1 is right is not established here; the R50 gate against EGS4 passes
either way.

**Pinned.** `tests/unit/test_eedl.py::
test_element_scattering_power_follows_screened_rutherford_between_angular_nodes`
(the rule, on synthetic text). `tests/validation/test_eedl_water_scattering.py::
test_eedl_water_scattering_power_tracks_screened_rutherford_across_the_angular_gap`:
water at 0.5-8 MeV within [0.90, 1.02] of the analytic value (band predeclared before
the fix ran; 1.10 at 1 MeV failed it). `tests/validation/test_ranges_and_pdd.py::
test_epics_electron_r50_matches_egs4_broad_beam`: the R50 gate through the compiled
tables at 3, 5, 8 and 10 MeV, same 4 % tolerance as the analytic gate; before the fix
3 and 5 MeV failed (-5.3 %, -4.5 %).

## Spin factor in the tabulated GS shape, 2026-12-18

**Finding.** EEDL's elastic angular distribution (MF=26/MT=525) is screened
Rutherford with Moliere's eta times the McKinley-Feshbach spin factor
`R = 1 - beta^2 s^2 + pi alpha Z beta s (1 - s)`, `s = sin(theta/2)`. At its 10 and
21.25 MeV nodes, normalized at 0.5 degrees, EEDL over screened Rutherford against `R`:

| O, 10 MeV | 2 deg | 10 | 20 | 45 | 90 | 150 |
|---|---|---|---|---|---|---|
| EEDL / SR | 1.002 | 1.014 | 0.997 | 0.900 | 0.543 | 0.073 |
| `R` | 1.002 | 1.006 | 0.995 | 0.896 | 0.538 | 0.072 |

For H, C and O the factor holds within 0.8 % to 90 degrees and 3.8 % at 150, and the
moment on the tabulated range within 0.16 %. It does not hold at Ca (EEDL 3-5 % above
at 45-90 degrees) nor at W. Spin removes large angles only, and lowers the nuclear
transport moment to 0.93-0.95 of screened Rutherford's, which is what the compiled
scattering power carries.

The GS tables kept the spin-free screened-Rutherford shape and were scaled to that
lower moment. That shrinks the whole distribution, core included. Thin foils show it
(Ross et al. 2008, Med. Phys. 35, 4121; foil-only theta_1/e, reference loop, against
the measurement): the tabulated arm was 2.6 to 3.0 % narrower than the analytic arm,
whose screened-Rutherford shape goes with its own moment.

**Change.** On the tabulated source the single-scattering law behind the GS tables is
screened Rutherford times the spin factor, and the moment stays the compiled
scattering power: `Lambda = <theta^2> / (2 G_1(law))`, so the first moment is exact as
before and the law sets only the shape. `CrossSectionSource.elastic_spin_factor`
returns the law (`None` on the interface, so the analytic set is untouched).

- *Compound law.* Nuclei scatter with `R` at strength `n Z^2`; atomic electrons stay
  spin-free at `n Z`, as the soft electron moment in the compiled power is. The
  mixture is exactly one factor with `a = f beta^2`, `b = pi alpha f Zbar beta`,
  `f = sum n Z^2 / sum n Z (Z + 1)`, `Zbar = sum n Z^3 / sum n Z^2`. `beta` at a grid
  node is the material's energy at that node's eta (Moliere's map, inverted).
- *Moments.* `G_1` and the normalization in closed form, `G_l` to order 1024 by
  quadrature in `ln(1 - mu + 2 eta)`; both pinned against independent quadrature
  (`tests/unit/test_gs_spin_factor.py`).
- *Nodes.* The three existing constructions take the law. The Legendre series uses its
  moments; legacy composition draws single scatters by thinning with `R / R_max`;
  the planar (Hankel) construction adds the transform of `R - 1` on the disk in closed
  form (Bessel integrals, relative error below eta) and, past 180 degrees, `R` held at
  `1 - a`. Without that continuation the jump of the density at the disk's edge rang
  through the transform and the planar first moment was 1.5e-4 off at Lambda 5000;
  with it, the spin-law planar nodes are as accurate as the spin-free ones (planar
  boundary quantiles within the existing 0.5 %, bin means within 1e-3 of the converged
  series).
- *Per-material grids.* `beta` and `Zbar` make the shape depend on the material, not
  on eta alone. One canonical (water) law for every material was measured: theta_1/e
  of a single step off by 0.40 % for cortical bone and 0.58 % for Be, above the 0.3 %
  allowed for an unnamed approximation, so each composition gets its own grid.
  `beta = 1` was also measured: the moment 3.6 % off at 0.3 MeV. The reference sampler
  keys rows by material; Warp stacks one block of eta columns per law into the one
  uploaded grid, with one node of margin on either side of each block, and uploads
  `log_eta` with each material's row shifted by whole nodes into its block
  (`build_gs_material_grid`). The kernel and the `Tables` field list are unchanged.
- *Cache.* A law grid is keyed on the screened-Rutherford identity plus a spin
  construction version (1) and the law's composition, one file per law. The
  screened-Rutherford key is unchanged and its file is reused. The compiled table
  format (version 4) does not change: nothing compiled moved.

**Cost.** Cold builds, 20 MeV window, 16 workers: water 82 s (the spin-free grid
37 s), water with cortical bone and lung 254 s (spin-free, one shared window, 36 s);
22 MB of float64 rows per law on disk, the device copy half that. A planar spin node
costs about three times a spin-free one (the closed-form correction, with ``q - P_1``
summed as a series, in Bessel and Struve functions or asymptotically, and by
quadrature only for 8 < q < 40). Warm runs load each law's file as before. The fast
tier on a cold cache pays one build per composition it transports. Warm CUDA wall
time (RTX A6000, 3.2e7 histories, new and old interleaved over three rounds, ratio of
the medians): 12 MeV electron field on 2.5 mm water 0.996; 6 MV photons on the perf
tier's CT thorax 0.995; the same field on the analytic set, whose code did not change,
1.006 (noise; one round of each of these two was disturbed by another GPU user and is
discarded by the median); water, cortical-bone and lung slabs 1.027 (three GS blocks
read in place of one).

**Effect, foils** (theta_1/e foil only, against Ross's measurement; reference loop,
1e6 histories at the default fraction, 2e5 at 0.02; "before" is the EEDL moment on
the spin-free shape, the shipped tabulated arm until now):

| | Be 13 MeV | Be 20 | C 13 | C 20 |
|---|---|---|---|---|
| tabulated, before | -6.1 % | -4.2 % | -10.0 % | -8.4 % |
| tabulated, after | -3.5 % | -1.9 % | -7.5 % | -6.2 % |
| analytic | -3.1 % | -1.6 % | -7.2 % | -6.0 % |
| tabulated before / after / analytic, f = 0.02 | -5.1 / -2.9 / -2.5 | -3.9 / -1.6 / -1.4 | -9.2 / -6.9 / -6.7 | -8.2 / -5.6 / -5.4 |
| EGSnrc (Ross) | -0.3 % | +0.7 % | -4.3 % | -3.1 % |

The tabulated core now sits 0.2 to 0.4 % inside the analytic one (statistical sigma
about 0.2 %), the residual being EEDL's moment against the spin factor's own. Both
arms remain about 3 % narrower than EGSnrc on these foils; that is not the shape and
is not addressed here.

**Effect, clinical pencil against TOPAS** (Warp CUDA, 3e7 histories, default
fraction; R50 shift in mm, then the ratio to TOPAS in four depth windows: first cm,
before R80, R80 to R50, R50 to R50 + 5 mm):

| | 6 MeV big voxel | 6 MeV 2.5 mm cell | 15 MeV big voxel | 15 MeV 2.5 mm cell |
|---|---|---|---|---|
| before | +0.17; 1.004 / 0.987 / 1.007 / 1.025 | -0.08; 1.009 / 0.992 / 0.989 / 0.981 | +0.76; 1.002 / 0.985 / 1.015 / 1.054 | +0.39; 1.004 / 0.986 / 1.010 / 1.042 |
| after | +0.04; 1.003 / 0.996 / 1.000 / 1.000 | -0.17; 1.009 / 1.003 / 0.984 / 0.956 | +0.53; 1.001 / 0.990 / 1.012 / 1.038 | +0.37; 1.001 / 0.994 / 1.011 / 1.029 |
| analytic power, big voxel (2026-12-17) | -0.11 | - | +0.24 | - |

On the big voxel every window moved toward TOPAS. The 6 MeV 2.5 mm cell's falloff tail
moved away (0.981 to 0.956): that configuration carries the open voxel-lattice
residual of the default fraction ("Voxel-lattice artefacts under coarse transport
voxels"), which the wider core now exposes rather than offsets.

**Pinned.** `tests/unit/test_gs_spin_factor.py` (moments, compound law, planar
correction, every node construction against the spin law's own oracle);
`tests/unit/test_gs_material_grid.py` (law grids, cache identity, the stacked grid's
shifted lookup, float32 edges); `tests/integration/test_gs_material_grid_warp.py` (the
engine's wiring); `tests/unit/test_gs_tabulated_core.py` (tabulated against analytic
median deflection, band 0.6 % declared before the fix, which read 0.970; and the ratio
against the exact GS series within 0.25 %); `tests/validation/test_gs_spin_eedl.py`
(EEDL against the factor); `tests/validation/test_gs_tabulated_core_eedl.py` (compiled
EEDL water, 10 and 20 MeV, within 1 % of the analytic core; before the change 0.968 to
0.972, after 0.993 to 0.997).

**Band widened for wide cores (maintainer decision 2026-12-18).** The declared 0.6 %
band of `test_tabulated_core_matches_the_analytic_core` failed at 6 MeV over 1.5 cm
(0.9922). That core is 24 degrees wide (median deflection) and the spin factor acts on
it directly: the exact GS series at equal collision count gives 0.9933, so the band's
premise (spin acts on large angles only) does not hold there. The band is 1 % for
cores whose median deflection exceeds 20 degrees and stays 0.6 % below; set after the
reading, not before it.

Also open, not addressed: both arms remain about 3 % narrower than EGSnrc on the
Ross foils. One candidate, not quantified: the soft electron-electron part of the
scattering power is the Moller moment below the cut, but its shape in the GS law is
the full screened-Rutherford one at strength `n Z`, which may undercount collisions.
A cold GS cache (a fresh CI runner) now builds one grid per transported composition
on the tabulated set.

## Chords across matching voxels, 2026-12-18

**Decision (maintainer, 2026-12-18): option 4 of "Cut-chord residual at clinical
energies", generalised.** A hinge chord is not cut at a voxel face when the voxel on
the other side matches the substep's medium: the same material index, and a density
within a relative tolerance `matching_voxel_tolerance` (default 0, exact identity).
Beamlets and sources are untouched, the step fraction stays 0.2, and where the
neighbour does not match the second-leg rule stands as it was (it closed the Fano
test at air contrast and the interface spike). The default tolerance above 0 is the
maintainer's to choose; the scan below is what to choose it from.

**Decision (maintainer, 2026-12-19): an option, off by default.** Against the
kernel with the field code compiled out ("The field code in a kernel of its own"),
the rule costs about twice the CUDA run time, so it is not on the default path.
`matching_voxel_tolerance: float | None = None` on `run`, `run_dij` and
`run_dij_device`, both engines, recorded in the provenance: `None` is the rule off,
every chord cut at the first face it reaches, exactly the code before the rule; a
tolerance `>= 0` is the rule on with that tolerance (0: identical voxels). Negative
is refused (it was the "rule off" test instrument; `None` is now). On Warp the rule
is a compile-time key, `make_electron_kernel(..., matching=True)`, like the field:
the kernel without it holds none of the rule's code (no chord walk, no deposit
split, no stall guard) and is the vhee-integration kernel statement for statement,
each site of the rule a `wp.static` branch whose other arm is the code before; a
matching kernel lives in a module of its own. The reference loop takes a run-time
branch in its chord-cut helper, the calls of the code before when off. Which
tolerance, and whether the rule should be switched on by default for some runs
(electron beams, say), are left to the maintainer, from the scans below.

**Scheme.** Both loops, statement for statement.

- `pyradmc.geometry.grid` (compiled for Warp): `voxels_match` compares a voxel's
  material and density against `(rho, mat)` with the relative tolerance;
  `chord_voxel_step` steps a voxel index across the face a chord leaves by and
  returns the distance to the next face along the chord, from the chord's start (so
  no error accumulates along it); `chord_face_cut` returns where a chord is cut,
  with the face's axis, and the distance to the first face. A chord that reaches
  its first face walks on into every voxel that matches, and is cut at the first
  face whose next voxel does not match, or that leaves the grid. Edges and corners
  are crossed only through matching voxels: every voxel entered is checked.
- What stays as before: a face-limited chord ending within a nudge short of its face
  is stretched onto it and cut, matching or not (the substep was capped there). A
  chord walked on that ends within a nudge past the last face it crossed is cut on
  that face instead, so a float32 end point cannot round back onto the face and stall
  the particle; the path given up is below the nudge and the next substep charges
  it in the matching voxel. The air region of an air gap keeps its surface as the
  face, and exterior long steps have no face; the rule is between grid voxels only.
- Matching is against the substep's medium, not the previous voxel's: a chord never
  drifts across a gradient of small steps.
- The substep cap at the next face along the start direction is unchanged, as is the
  nudge. Under a field the same rule replaces the first chord's field cut: a bent
  first chord continues into a matching voxel, and the hinge may then sit there. It
  is clean: the chord's turn, path and loss are the chord's own, and nothing in the
  first chord's handling depended on the hinge being in the start voxel.
- Deposit: a chord that crossed faces is filed piece by piece
  (`transport.electron.deposit_chord`, kernel `_deposit_chord`). Each piece between
  two faces takes the chord's loss in proportion to its length, the last piece the
  remainder, and each piece goes through the usual `deposit_spread` (its midpoint, or
  its `deposit_resolution_cm` pieces). No energy moves across a face whatever the
  resolution. A chord that crossed no face is one `deposit_spread`, as before.
- The carried flight and the walked emission: an uncut chord is walked in full and
  spends its flight and its emission on its full length; the emission probe computes
  the cut with the same `chord_face_cut`. A pending event that fires lands where the
  chord ended, in a matching voxel.
- Where no neighbour matches the rule is the rule before, bit for bit (checked on
  2000 random chords, and on whole runs on a checkerboard of densities against the
  option off, both loops). The option is plumbed like the other transport options
  (`run`, `run_dij`, `run_dij_device`, provenance `matching_voxel_tolerance`); the
  geometry helpers read a negative tolerance as "matches nothing", which the Warp
  engine passes to the kernels when the option is off (the kernel without the rule
  does not read it).

**Named approximations.** A chord walked into a matching voxel is charged at the
substep's start medium; at tolerance 0 that is the voxel's own, so there is no
approximation in a homogeneous region. At a tolerance above 0 the loss and
deflection in the neighbour are off by up to the tolerance. Under a non-uniform
(nearest-cell) field map a continued chord keeps the field sampled at the substep's
start; that extends the existing "field sampled once per substep" approximation by at
most one chord.

**Lattice residual at tolerance 0** (Warp CUDA, EPICS tables, 3e7 histories per arm,
water 40 x 40 cm lateral, energy within r < 19.5 cm per 1 mm,
`deposit_resolution_cm=0.05`; truth: one 13.3 cm voxel around the axis, same code).
Before is 860d650, after the change; the same seeds per configuration. Windows on the
truth's R80 and R50; ratios to the truth, R shifts in mm, statistical sigma about
0.001 in the ratios and 0.002 to 0.013 mm in the shifts.

| | 0 to 1 cm | pre-R80 | R80 to R50 | R50 + 5 mm | dR80 | dR50 |
|---|---|---|---|---|---|---|
| 6 MeV, 2.5 mm, corner, before | 1.021 | 1.004 | 0.959 | 0.918 | -0.53 | -0.39 |
| after | 1.000 | 1.002 | 1.002 | 0.997 | -0.04 | -0.01 |
| 6 MeV, 2.5 mm, centre, before | 1.003 | 1.007 | 0.990 | 0.965 | -0.21 | -0.17 |
| after | 1.000 | 1.002 | 1.002 | 0.996 | -0.03 | -0.02 |
| 6 MeV, 2.5 mm, cell, before | 1.006 | 1.006 | 0.985 | 0.958 | -0.26 | -0.21 |
| after | 1.000 | 1.002 | 1.002 | 0.997 | -0.03 | -0.02 |
| 6 MeV, 5 mm, corner, before | 1.033 | 1.001 | 0.939 | 0.896 | -0.72 | -0.52 |
| after | 1.000 | 1.001 | 1.002 | 0.999 | -0.00 | +0.00 |
| 6 MeV, 5 mm, centre, before | 1.003 | 1.003 | 0.994 | 0.981 | -0.12 | -0.09 |
| after | 1.000 | 1.001 | 1.002 | 0.998 | -0.01 | -0.00 |
| 6 MeV, 5 mm, cell, before | 1.007 | 1.004 | 0.984 | 0.967 | -0.22 | -0.16 |
| after | 1.000 | 1.001 | 1.002 | 0.999 | -0.00 | +0.00 |
| 15 MeV, 2.5 mm, corner, before | 1.004 | 1.001 | 0.992 | 0.978 | -0.52 | -0.28 |
| after | 1.001 | 1.002 | 1.006 | 1.007 | +0.00 | +0.03 |
| 15 MeV, 2.5 mm, centre, before | 1.001 | 1.004 | 1.001 | 0.991 | -0.24 | -0.14 |
| after | 1.001 | 1.002 | 1.006 | 1.007 | -0.01 | +0.03 |
| 15 MeV, 2.5 mm, cell, before | 1.001 | 1.004 | 0.999 | 0.989 | -0.30 | -0.16 |
| after | 1.001 | 1.002 | 1.005 | 1.007 | -0.01 | +0.03 |
| 15 MeV, 5 mm, corner, before | 1.005 | 0.999 | 0.983 | 0.963 | -0.90 | -0.50 |
| after | 1.000 | 1.002 | 1.004 | 1.005 | +0.03 | +0.01 |
| 15 MeV, 5 mm, centre, before | 1.001 | 1.004 | 0.998 | 0.988 | -0.32 | -0.22 |
| after | 1.000 | 1.002 | 1.004 | 1.005 | +0.03 | +0.01 |
| 15 MeV, 5 mm, cell, before | 1.001 | 1.003 | 0.996 | 0.985 | -0.43 | -0.26 |
| after | 1.000 | 1.002 | 1.004 | 1.005 | +0.03 | +0.01 |

The beam position no longer matters: corner, centre and cell agree to 0.001 after.
What is left is common to all three and is step-size convergence, not the lattice:
the face still caps the substep, so a lattice run takes shorter substeps than the big
voxel. The big voxel at step fraction 0.02 against 0.2 reads 0.999 / 1.002 / 1.003 /
0.997 in the four windows at 6 MeV and 1.002 / 1.003 / 1.006 / 1.009 at 15 MeV, the
lattice's residual in sign and size.

**Noisy-density water, tolerance scan.** Water, 2.5 mm voxels, 10 x 10 cm lateral,
per-voxel density `1 + s N(0, 1)` (fixed seed, clipped at 4 sigma), s = 1 % and 3 %.
Two beams: a 2 x 2 cm parallel field with its edges on faces, and a zero-width pencil
on a voxel corner; dose on the transport grid; Warp CUDA, EPICS tables, 3e7 histories
per arm (truths 6e7). The truth asked for is the same density field at step fraction
0.02 and tolerance 0. At tolerance 0 almost no face of a noisy field matches, so that
truth still carries the old rule's lattice bias at the short step: against the same
field at 0.02 with every voxel matching (tolerance 1), it reads 0.982 / 0.990 in the
corner pencil's R50 + 5 mm and -0.06 / -0.10 mm in its R50 (6 / 15 MeV), 0.999 in the
field's falloff. Both truths are given; the second is the better reference for the
lattice question, the first is the one asked for.

Against the truth asked for (f = 0.02, tolerance 0):

| E, spread | quantity | old rule | 0 | 0.005 | 0.01 | 0.02 | 0.05 |
|---|---|---|---|---|---|---|---|
| 6 MeV, 1 % | field R80-R50 | 0.983 | 0.983 | 0.988 | 0.992 | 0.997 | 1.000 |
| | field dR50 mm | -0.16 | -0.16 | -0.11 | -0.07 | -0.02 | +0.01 |
| | pencil R50+5mm | 0.931 | 0.931 | 0.944 | 0.994 | 1.013 | 1.021 |
| | pencil dR50 mm | -0.31 | -0.31 | -0.25 | -0.04 | +0.03 | +0.05 |
| 6 MeV, 3 % | field R80-R50 | 0.983 | 0.983 | 0.985 | 0.987 | 0.989 | 0.997 |
| | field dR50 mm | -0.16 | -0.15 | -0.14 | -0.12 | -0.10 | -0.03 |
| | pencil R50+5mm | 0.934 | 0.934 | 0.939 | 0.944 | 0.985 | 1.007 |
| | pencil dR50 mm | -0.26 | -0.26 | -0.24 | -0.22 | -0.07 | +0.01 |
| 15 MeV, 1 % | field R80-R50 | 0.993 | 0.993 | 0.995 | 0.997 | 0.999 | 1.001 |
| | field dR50 mm | -0.17 | -0.17 | -0.11 | -0.07 | -0.00 | +0.02 |
| | pencil R50+5mm | 0.976 | 0.976 | 0.983 | 0.992 | 0.999 | 1.007 |
| | pencil dR50 mm | -0.22 | -0.22 | -0.17 | -0.07 | +0.00 | +0.08 |
| 15 MeV, 3 % | field R80-R50 | 0.992 | 0.992 | 0.993 | 0.994 | 0.995 | 0.998 |
| | field dR50 mm | -0.17 | -0.18 | -0.15 | -0.13 | -0.10 | -0.03 |
| | pencil R50+5mm | 0.975 | 0.975 | 0.977 | 0.979 | 0.987 | 0.996 |
| | pencil dR50 mm | -0.24 | -0.23 | -0.22 | -0.19 | -0.11 | -0.03 |

Against the all-matching truth (f = 0.02, tolerance 1):

| E, spread | quantity | old rule | 0 | 0.005 | 0.01 | 0.02 | 0.05 |
|---|---|---|---|---|---|---|---|
| 6 MeV, 1 % | field R80-R50 | 0.982 | 0.982 | 0.986 | 0.991 | 0.996 | 0.999 |
| | field dR50 mm | -0.17 | -0.17 | -0.12 | -0.08 | -0.03 | -0.00 |
| | pencil R50+5mm | 0.914 | 0.914 | 0.927 | 0.976 | 0.994 | 1.002 |
| | pencil dR50 mm | -0.37 | -0.36 | -0.31 | -0.10 | -0.03 | -0.01 |
| 6 MeV, 3 % | field R80-R50 | 0.982 | 0.982 | 0.983 | 0.985 | 0.988 | 0.995 |
| | field dR50 mm | -0.17 | -0.16 | -0.15 | -0.13 | -0.11 | -0.04 |
| | pencil R50+5mm | 0.918 | 0.918 | 0.923 | 0.927 | 0.967 | 0.989 |
| | pencil dR50 mm | -0.32 | -0.32 | -0.30 | -0.28 | -0.13 | -0.05 |
| 15 MeV, 1 % | field R80-R50 | 0.991 | 0.991 | 0.993 | 0.995 | 0.997 | 0.999 |
| | field dR50 mm | -0.20 | -0.21 | -0.15 | -0.11 | -0.04 | -0.02 |
| | pencil R50+5mm | 0.966 | 0.966 | 0.972 | 0.982 | 0.989 | 0.996 |
| | pencil dR50 mm | -0.33 | -0.33 | -0.27 | -0.18 | -0.11 | -0.03 |
| 15 MeV, 3 % | field R80-R50 | 0.991 | 0.991 | 0.992 | 0.992 | 0.994 | 0.997 |
| | field dR50 mm | -0.21 | -0.21 | -0.19 | -0.17 | -0.14 | -0.06 |
| | pencil R50+5mm | 0.966 | 0.967 | 0.968 | 0.971 | 0.978 | 0.987 |
| | pencil dR50 mm | -0.33 | -0.33 | -0.31 | -0.29 | -0.21 | -0.13 |

Statistical sigma: 0.001 to 0.002 in the ratios, 0.001 to 0.004 mm in the shifts.
Voxel dose in the field (voxels above half the truth's maximum, against the
all-matching truth): the mean moves from +0.21 % (old rule and tolerance 0) to
+0.08 / +0.10 % at 0.05 (6 MeV, 1 / 3 %), and stays within 0.04 % at 15 MeV; the rms
difference beyond the statistics falls from 0.55 % to 0.13 % (6 MeV, 1 %) and from
0.18 % to 0.01 to 0.03 % (15 MeV); the statistical rms is 0.18 %. At 100 MeV (20 cm
depth, windows 0 to 2, 2 to 10, 10 to 20 cm) every tolerance, the old rule included,
is within 0.05 % of either truth in every window and in the voxel mean, and 0.1 % in
the central falloff region: the lattice does not show there.

Reading. With tolerance 0 a noisy density field gets the old rule back, as it must:
no face matches. The residual follows the share of faces that match, roughly
`P(|d rho| <= delta rho)` with `d rho` the difference of two voxels: at 1 % spread a
tolerance of 0.02 matches about 84 % of faces and leaves 0.4 % (field) and 0.6 %
(corner pencil) in the falloff at 6 MeV against the all-matching truth; 0.05 matches
nearly all and leaves 0.1 to 0.2 %. At 3 % spread 0.05 matches about 76 % and leaves 0.5 % (field) and 1 % (pencil)
at 6 MeV. What a positive tolerance costs is bounded by the Fano case below: a chord
charged at a density 4 % off for the path it walks past the face moved the cavity dose
by under 0.1 %.

**Interfaces.**
- Fano at the edge of a nonzero tolerance (new,
  `tests/validation/test_fano_magnetic.py::test_a_density_step_near_the_matching_tolerance_keeps_fano`):
  tolerance 0.05, a 0.2 cm cavity at 0.96 (matching) and 0.94 (not), 1 MeV, 4e7
  histories, predeclared gate 1 %. Gap over wall 1.0006 / 1.0002 (0.96; 0 / 1.5 T) and
  1.0011 / 1.0006 (0.94), sigma 0.0009.
- Interface spike (the measurement of `tests/integration/test_boundary_truncation.py`,
  reference loop, 3e4 electrons, a five-fold density step): interface voxel over its
  neighbours 0.985 before, 0.980 after; with a tolerance of 4, which makes the step a
  matching face, 1.015, still far below the 1.95 the uncapped substep gave: the cap
  at the face stays.
- Air gap: `tests/integration/test_air_gap_transport.py::TestWarp::test_matches_the_reference[spot-through-air]`
  fails at the shipped seed on CPU and CUDA, p = 0.004 against alpha 0.01. It is a
  flake, not a bias: over 32 seeds `SEED + 104729 k` at the test's statistics the
  code before fails 1 (k = 19, p = 6e-4) and the code after 2 (k = 0 and 19), median
  p 0.63 and 0.75; at 8 times the reference histories the shipped seed gives
  p = 0.04 and the next 0.61; the energy deposited per history agrees, 12.071(31)
  reference against 12.072(3) Warp (16 runs each), and the depth profiles agree
  (chi-squared 6.7 on 10). The seed is the maintainer's call (as on 2026-12-16); it
  is not moved here.

**Tests and gates with the option on.** Before the option (the rule always on) the
fast tier failed four tests and the validation tier one, none of them a bias of the
rule; with the option off by default they run the code before and pass unchanged (see
below). With the rule on they move as follows, for the maintainer to weigh when the
rule is switched on anywhere:
- `tests/physics/test_exterior_helix.py::test_pitch_is_preserved_over_long_steps`:
  the last three substep starts sit 0.209 % off the gyration radius against an
  `rtol` of 0.2 % (off: at most 0.160 %). They are ordinary substeps near the
  grid's z face, where the safety is 0, on an orbit whose axis is a voxel edge.
  Off, the first chord's field cut at those faces shortens the chords and the
  normal nudge resets the drift; on, the chords run their gyration-capped length and
  the radius drifts by the documented chord error (end point within `s theta^2/24`
  of the arc, about 1e-4 of the radius per substep here). Long steps are untouched.
- `tests/integration/test_split_transport.py::TestVarianceReduction`: the
  high-dose region holds 199 voxels against the precondition `> 200`; the variance
  ratio the test exists for is 0.679 against its bound 0.85 (0.681 / 0.685 with the
  threshold at 0.29 / 0.31 of the peak). The region size flaps with the stream, as
  the test's own comment records.
- The air-gap reference comparison above.
- `tests/validation/test_ranges_and_pdd.py::test_epics_electron_r50_matches_egs4_broad_beam[3.0]`:
  R50 1.142 +- 0.011 cm against EGS4's 1.097, ratio 1.041 against the 4 % gate (it read
  1.020(7) after the angular-gap fix of 2026-12-17; it passed 4 of 4 on a rerun). The
  fixture is the extreme lattice: 2 cm lateral voxels and z slabs of 1.5 CSDA ranges
  over 60, 0.04 cm at 3 MeV, every one a face the old rule cut each crossing chord
  at. The 2 points it gained are the lattice residual the rule removes.
- `tests/validation/test_fano_vhee.py::test_photon_free_gap_converges_with_the_substep[50.0-air]`:
  0.99678 +- 0.00106, inside the 0.75 % gate, but the seed standard error is over the
  `SEM_LIMIT` of 0.001 the gate requires before it gates (seeds 0.99812, 0.99466,
  0.99427, 0.99993, 0.99693; 0.9975 +- 0.0006 off).

The tests of the rule itself (`tests/unit/test_matching_voxels.py`,
`tests/integration/test_matching_voxel_lattice.py`, the fourth check of
`tests/validation/test_fano_magnetic.py`) pass the option explicitly.

**Performance.** CUDA, interleaved processes (base, off, on per round, three rounds),
a warm-up and the minimum of two timed runs per process, nothing else on the GPU,
RTX A6000, 2026-12-19. Base is vhee-integration 3ce5afe (field code in its own kernel).
10 x 10 cm fields on 2.5 mm water (6 and 15 MeV electrons, 6 MeV photons, 3e7
histories), a 3 x 3 cm 200 MeV electron field (3e6), and the two electron fields in a
uniform 1.5 T field. Seconds, rounds 1 / 2 / 3:

| | base | option off | option on, tolerance 0 | off / base | on / base |
|---|---|---|---|---|---|
| 6 MeV e- | 0.347 / 0.344 / 0.342 | 0.346 / 0.343 / 0.343 | 0.755 / 0.749 / 0.746 | 1.00 / 1.00 / 1.00 | 2.18 / 2.18 / 2.18 |
| 15 MeV e- | 0.828 / 0.775 / 0.771 | 0.778 / 0.777 / 0.777 | 1.824 / 1.776 / 1.772 | 0.94 / 1.00 / 1.01 | 2.20 / 2.29 / 2.30 |
| 6 MeV photons | 0.215 / 0.214 / 0.212 | 0.213 / 0.212 / 0.214 | 0.543 / 0.428 / 0.426 | 0.99 / 0.99 / 1.01 | 2.52 / 2.00 / 2.01 |
| 200 MeV e- | 0.791 / 0.799 / 0.783 | 0.782 / 0.784 / 0.786 | 1.165 / 1.161 / 1.162 | 0.99 / 0.98 / 1.00 | 1.47 / 1.45 / 1.48 |
| 6 MeV e-, 1.5 T | 0.738 / 0.738 / 0.735 | 0.760 / 0.741 / 0.744 | 1.672 / 1.661 / 1.674 | 1.03 / 1.01 / 1.01 | 2.27 / 2.25 / 2.28 |
| 15 MeV e-, 1.5 T | 1.637 / 1.636 / 1.638 | 1.650 / 1.648 / 1.649 | 3.999 / 3.999 / 4.033 | 1.01 / 1.01 / 1.01 | 2.44 / 2.44 / 2.46 |

The first round's 0.94 (15 MeV, base slow) and 2.52 (photons, on slow) are single
slow processes; the other rounds agree to 1 %. Option off is the base kernel: the
same registers, and dose, sigma and energy totals bit-identical to 3ce5afe on CUDA,
on Warp's CPU device and on the reference backend (6 MeV electrons, 6 MeV photons,
200 MeV electrons on 2.5 mm EPICS water, hashed). Registers per thread and local
(spilled) bytes of the electron kernel, thin-target / screened Bethe-Heitler, read
with `cuFuncGetAttribute` from the loaded CUDA functions:

| kernel | field-free | in a field |
|---|---|---|
| base 3ce5afe | 150, 0 / 128, 0 | 233, 0 / 231, 0 |
| option off | 150, 0 / 128, 0 | 233, 0 / 231, 0 |
| option on | 226, 0 / 210, 0 | 255, 264 / 255, 344 |

Where the cost of the rule goes (6 MeV electrons, field-free, measured on the
rule's kernel on 2026-12-18, run times over vhee-integration 0628491, whose kernel
still held the field code; scratch variants, not physical except the last): filing a
walked chord whole instead of split, with its walk still done, 1.11; the split's
deposit executed once per chord but still inside the loop, 1.26; the split as it is,
1.31. Without the split the walks of the
cut alone cost nothing measurable. So the cost is the dose split at every face a
chord crosses into a matching voxel, about a third the second walk of the chord's
faces and two thirds the deposit sitting inside a loop whose trip count differs
between the threads of a warp (a walked chord is about 30 % of second chords at
6 MeV on 2.5 mm), and, against the base kernel's 128 to 150 registers, the 210 to
226 the rule's loops take. Tried and not taken, each slower: a kernel without the
deposit resolution's piece loop; the first piece filed outside the loop and the rest
in it; the cut's walk handing its second face to the deposit; a register cap by
``__launch_bounds__`` (128 registers, 376 bytes spilled). In a field the rule's
kernel spills; no work was done on it (as asked).

The rule's kernel computes the second chord's cut once, before the emission, and the
emission's probe takes it when there is no field (same start, direction, length and
face limit; the cut is a pure function); the field kernel keeps the reference loop's
order, which computes both. The chord's deposit split is one call of the deposit in
one loop. Neither is in the kernel without the rule.

Open, for the maintainer: which tolerance (the scans above), and whether the rule is
switched on by default for some runs (electron beams on coarse voxels, where the
lattice bias is largest), at about 2.2 times the run time field-free (1.5 at 200
MeV) and 2.3 to 2.5 in a field.

Decided 2026-12-21: 0.05, on by default for clinical electron runs without a field
("The matching-voxel rule on by default for clinical electrons").

## The matching-voxel rule on by default for clinical electrons, 2026-12-21

**Decision (maintainer, 2026-12-21).** `matching_voxel_tolerance` defaults to `"auto"`
on every engine entry point (`run`, `run_dij` and `run_dij_device`, reference and Warp,
one device or several). `"auto"` switches the rule of "Chords across matching voxels"
on at a tolerance of 0.05 (`AUTO_MATCHING_VOXEL_TOLERANCE`) when **every** primary kind
of the run is an electron or a positron, the source's maximum energy is at or below
`HIGH_ENERGY_PHYSICS_THRESHOLD_MEV` (30 MeV), and the engine has no magnetic field that
is nonzero anywhere. Every other run keeps the rule off: photons, a mixture of photons
and electrons, VHEE above 30 MeV, and electrons in a field. Explicit `None` (off) and
explicit tolerances work exactly as before. The field case is off because the rule's
field kernel spills registers; bringing it back is a separate task.

**Measurements** (the maintainer's study, measured 2026-12-21, RTX A6000, at
vhee-integration f9ddfac; water 6 to 200 MeV, three matRad CTs, five patient beams):

- Water: with the rule off R50 reads 0.13 to 0.20 mm short for a broad field and 0.21
  to 0.45 mm for a pencil on a voxel corner; with it on, within 0.043 mm.
- Head-and-neck CT, 6 MeV: the high-dose rms dose error is 0.81 % with the rule off,
  0.38 % at 0.05 (0.52 % at 0.02, 0.38 % at 0.1); the share of voxels more than 2 %
  off falls from 2.75 % to 0.32 %.
- At 0.05, 66 to 79 % of the in-body CT faces let a chord continue (84 to 88 % in
  soft tissue).
- Photon and VHEE depth doses with the rule on: unchanged within 0.16 %.
- Cost with the rule on, CUDA: 2.18 to 2.29 times the field-free electron run time,
  2.01 for photons, 1.47 at 200 MeV, 2.27 to 2.44 in 1.5 T.
- Interfaces: only 0.05 has been tested, by the Fano case with a density step just
  inside and just outside it (within 0.1 %, "Chords across matching voxels").

**Not measured.** Dose with the rule on in a magnetic field (the case is off). A
tolerance other than 0.05 at an interface. Real scanner CTs: the three CTs were matRad
samples converted with pyRadMC's illustrative HU calibration, so the share of matching
faces, and with it the residual the rule leaves, may differ on clinical data.

**Rejected.**
- *0.02*: 0.52 % against 0.38 % rms on the head-and-neck CT; fewer faces match on a
  noisy CT, and the residual follows the share that do.
- *0.1*: no gain over 0.05 on that CT (0.38 % both), twice the density error a
  continued chord may be charged at, and not tested at an interface.
- *On for every electron run*: VHEE depth doses do not move within 0.16 % for 1.47
  times the run time, and in a field the rule's kernel spills (2.27 to 2.44 times) with
  its dose unmeasured.
- *Always opt-in* (the default of 2026-12-19): leaves the 0.1 to 0.45 mm range error
  in every default clinical electron run on a voxel grid.

**Implementation.** One pure function,
`pyradmc.transport.electron.resolve_matching_voxel_tolerance(requested, *,
max_energy_mev, primary_kinds, field)`, returns `(tolerance or None, reason)`. An
explicit value passes through unchanged; `"auto"` reads the configuration
`resolve_physics` reads (the source's maximum energy and the kinds the run starts,
`run_primary_kinds`) through the same energy test (`above_high_energy_threshold`:
30 MeV exactly is clinical), and the field test that picks the Warp field kernel
(`field_is_nonzero`: no field and an all-zero field are field-free). Both engines call
it once per run, after resolving the physics and before the kernel is chosen, so the
reference resolves exactly as Warp does: a shared default, not the oracle moved toward a
backend. The resolved tolerance picks the Warp kernel as an explicit one did, so a
default run is bit for bit the run with the resolved value given explicitly. The
provenance keeps the resolved tolerance in `matching_voxel_tolerance` (never `"auto"`)
and the reason in `matching_voxel_reason` (commentary, outside equality, like
`ResolvedPhysics.reason`); both are logged once at INFO and appear in
`RunProvenance.summary()`. `"auto"` is a string like `physics="auto"`; any other
string is refused. The transport loops take the resolved value and still default to
`None` for callers that drive them directly.

**Tests.** `tests/unit/test_matching_voxel_default.py` (the resolver: 6 and 30 MeV
electrons and positrons on, 30.0001 MeV off, photons and mixtures off, a field off,
explicit values unchanged in every case, the energy split shared with
`resolve_physics`) and `tests/integration/test_matching_voxel_auto.py` (both engines on
the reference, Warp CPU and CUDA: a default 6 MeV electron run, and Dij, bit-identical
to an explicit 0.05 one with the rule shown to move that dose; a default photon run
bit-identical to `None`; the same resolution on both engines, the reason in the
provenance). Tests that exercise the cut-chord rule on clinical electron beams pin
`matching_voxel_tolerance=None` so they keep testing it:
`tests/integration/test_matching_voxel_lattice.py` (the power arm, every face cut),
`tests/validation/test_fano_magnetic.py` (gates 1 to 3, calibrated on the cut chords;
gate 1 also needs field and field-free arms on the same side of the rule),
`tests/integration/test_hinge_interface.py` (the face cut at air contrast) and
`tests/integration/test_magnetic_field_transport.py::test_field_kernel_in_a_zero_field_runs_what_the_default_kernel_runs`
(the kernel pair without the rule; checked once by hand, not pinned: with the rule on
that pair is bit-identical too, CPU and CUDA). The Fano source leaves its kinds
undeclared, so `"auto"` reads it as photons and is off there anyway; the pins keep the
gates' meaning if it declares them. The tests that drive the transport loops directly
(the interface spike, the discrete-event flight, the thin-target emission) take the
loops' default, `None`, and are unchanged.

**Effect on the suites** (branch `vhee-matching-auto`, RTX A6000). Fast tier: one
statistical case moved,
`tests/integration/test_air_gap_transport.py::TestWarp::test_matches_the_reference[spot-through-air]`,
the case "Chords across matching voxels" recorded failing with the rule on. At `SEED` it
failed on CPU and CUDA (p = 0.005 / 0.004, one shared reference arm). Scan on CUDA,
`SEED + 104729 k`, k = 0 to 207: 5 of 208 below alpha 0.01 with the rule on (k = 0, 19,
55, 79, 109) and 5 of 208 with it off (k = 19, 79, 96, 109, 146), median p 0.69 and
0.61. The rule leaves the rate unchanged; the rate itself, 2.4 % against the nominal
1 %, is the per-voxel statistic's (correlated voxels, AGENTS.md section 4) and is a
defect to resolve, not to retry. Moved to k = 1 by the declared rule (p 0.82 on, 0.74
off). No tolerance or history count changed. Validation tier: 165 of 165 pass,
including the EGS4 R50 gates on the analytic and EPICS sets (rerun with the gate's own estimator, rule on: R50 over EGS4 1.020 / 1.019 at 3 MeV, analytic / EPICS, sigma 0.009 / 0.005, and 1.015 / 1.019 at 5 MeV, against the 4 % gate; the 1.041 of 2026-12-19 at 3 MeV did not recur), the
Fano, VHEE and air-gap convergence gates. Perf tier: not run; no benchmark runs
field-free electrons at or below 30 MeV (the electron benchmarks are 50 and 200 MeV
spots or photon beams in a field), so none moves.

## The field code in a kernel of its own, 2026-12-18

**Finding.** The magnetic-field code in the electron kernel set its register count for
every run, field or not. Measured with `cuFuncGetAttribute` on the CUDA thin-target and
Bethe-Heitler electron kernels (RTX A6000, sm_86): 231 and 233 registers per thread
with the field code, 128 and 150 with it compiled out, nothing spilled in either. The
field-free path does not read the field, but the compiler allocates for the kernel as
written, and fewer registers let more threads run at once. Found while costing the
matching-voxel rule (`vhee-matching-voxels`), where it was the largest single term.

**Change.** `make_electron_kernel` takes a fourth key, `field`. The field sampling,
the only site that can set `has_field`, sits under `wp.static(with_field)`; with
`field=False` every substep is field-free, as the field kernel runs where `|B| = 0`.
The default models without a field keep the shared module's `electron_kernel`; a field
kernel is compiled in a module of its own (`module="unique"`), with the `int`
placeholder for `model` under the default models. `WarpEngine._field_kernel` selects
the field kernel only for a field that is nonzero somewhere, so no field and an
all-zero field run the same kernel. The reference loop is unchanged.

**No dose moves.** On this branch against `vhee-integration` 0628491, dose and sigma
hashes and the deposited and escaped energies are identical, bit for bit, on CUDA (1e6
histories; 1e5 at 200 MeV) and CPU (2e4; 2e3) for 6 MeV electrons, 6 MeV photons and
200 MeV electrons (Bethe-Heitler bremsstrahlung and pair, Bhabha in flight) on 2.5 mm
EPICS water. Pinned per target by
`test_field_kernel_in_a_zero_field_runs_what_the_default_kernel_runs` (the field
kernel forced onto a zero field reproduces the default kernel bit for bit, photon and
electron primaries) and `test_only_a_nonzero_field_selects_the_field_kernel`.

**Timing.** CUDA, RTX A6000, 2.5 mm water, EPICS tables, default physics, three
interleaved processes per version, each a warm-up and the best of two runs; ratio of
process medians, new over 0628491 (per-process ratios in brackets):

| Case | 0628491 (s) | field kernel split (s) | ratio |
|---|---|---|---|
| 6 MeV electrons, 10 x 10 cm, 3e7 | 0.576 | 0.345 | 0.600 (0.594, 0.603, 0.605) |
| 15 MeV electrons, 10 x 10 cm, 3e7 | 1.295 | 0.784 | 0.605 (0.609, 0.601, 0.605) |
| 6 MeV photons, 10 x 10 cm, 3e7 | 0.337 | 0.232 | 0.688 (0.693, 0.698, 0.678) |
| 200 MeV electrons, 3 x 3 cm, 3e6 | 0.857 | 0.782 | 0.913 (0.909, 0.914, 0.914) |
| 6 MeV electrons in 1.5 T | 0.748 | 0.742 | 0.992 |
| 15 MeV electrons in 1.5 T | 1.645 | 1.644 | 0.999 |

The CPU was not timed: the change is a code-generation effect, and AGENTS.md section 8
notes that the CPU does not resolve such effects.

**Standing consequence.** Field-free code paths are now cheap in registers, and the
field kernel is where any future register pressure lands first: a feature that is not
field-specific should be costed on both kernels.

## Density effect at reference density: slab check against TOPAS, 2026-12-22

**Question.** The water comparisons with TOPAS say nothing about interfaces. Do bone
and lung slabs agree too, for clinical and very high energy electrons?

**Setup.** Zero-width electron pencil on a 40 x 40 cm water box with a full-width slab:
at 15 MeV 1 cm of cortical bone (1.85 g/cm^3) or 3 cm of lung (0.26 g/cm^3) from 2 cm
depth, at 150 MeV 3 cm of bone or 10 cm of lung from 3 cm. Energy deposit within
19.5 cm of the axis, 1 mm depth bins. TOPAS: OpenTOPAS 4.3, Geant4 11.4.2,
electromagnetic option 4, 0.05 mm cuts, 1e6 (15 MeV) and 2e5 (150 MeV) histories; bone
and lung are user-defined materials with the registry's compositions and I-values, water
is `G4_WATER`. pyradmc: `vhee-integration` 6e7b5cd, Warp CUDA, EPICS tables, default
physics, 2.5 mm voxels, 1e7 and 2e6 histories. Statistical uncertainty of every ratio
below is about 0.1 % or less.

**Finding.** Nothing appears at the faces, but pyradmc deposited 6 % less than TOPAS
inside lung at both energies and 3 % less inside bone at 15 MeV. The cause is the
density-effect correction in the collision stopping power, which the two codes evaluate
differently:

- pyradmc evaluates the registry's tabulated Sternheimer parameters, fitted at the
  tissue's reference density (lung 1.05 g/cm^3), and scales the mass stopping power by
  the voxel density (`MaterialData.density`). NIST ESTAR, the gate for these materials,
  uses the same parameters.
- Geant4 evaluates the effect at the material's bulk density. It has tabulated
  parameters only for materials it knows by name; any other compound gets a generic
  Sternheimer fit from its composition, I-value and density
  (`G4IonisParamMat::ComputeDensityEffectParameters`). That covers user-defined
  materials and, from the TOPAS source, each material its Schneider conversion creates
  per HU. The per-HU density and its correction factor set the electron density; they do
  not change this. No CT was run through the Schneider conversion here.

A known name does not avoid it for lung: a material derived from `G4_LUNG_ICRP`
(1.04 g/cm^3) keeps corrected tabulated parameters only within a density ratio of e, and
0.26 is a factor of 4 away.

Geant4's unrestricted collision stopping power (`G4EmCalculator`, same materials)
relative to pyradmc's, at 10 MeV, split by a second lung material at 1.05 g/cm^3:

| Material | generic fit, not tabulated | bulk, not reference density | total |
|---|---|---|---|
| Lung, 0.26 g/cm^3 | +0.9 % | +5.5 % | +6.4 % |
| Cortical bone, 1.85 g/cm^3 | +1.5 % | none (same density) | +1.5 % |

The bone term peaks at 1.9 % near 3 MeV and is 0.2 % or less from 100 MeV, which is why
only the 15 MeV slab showed it. In water the codes agree within 0.1 % from 1 to
150 MeV although their I-values differ (75 and 78 eV).

**Check.** Geant4's parameters put into pyradmc's own formula reproduce Geant4's
stopping powers within 0.12 % (lung: Cbar 4.8667, x0 0.5707, x1 2.0316, a 0.71793, m 3;
bone: 3.6488, 0.2361, 2.0361, 0.43920, 3). Transport with them, in a scratch run only,
as pyradmc / TOPAS deposit in the slab and R50 difference:

| Case | deposit, shipped | deposit, swapped | R50, shipped | R50, swapped |
|---|---|---|---|---|
| 15 MeV water | | | +0.57 mm | +0.57 mm |
| 15 MeV bone | 0.970 | 0.984 | +1.37 mm | +0.66 mm |
| 15 MeV lung | 0.934 | 0.993 | +0.96 mm | +0.52 mm |
| 150 MeV bone | 0.995 | 0.998 | | |
| 150 MeV lung | 0.943 | 0.999 | | |

What is left is about the offset plain water already has (its 15 MeV deposit reads 0.985
to 0.992 of TOPAS between 2 and 6 cm). That offset is open; the stopping powers above do
not explain it.

**Decision.** The reference-density convention stays, and no code changes. Lung is tissue
near 1.05 g/cm^3 with air spaces, not a uniform medium at 0.26. The polarisation that
causes the effect reaches roughly beta gamma hbar c / (hbar omega_p), an estimated
0.3 um at 15 MeV and 3 um at 150 MeV, against alveolar walls of several um, so the
electron mostly sees tissue density, less clearly at 150 MeV. The convention's limit is
the opposite case: a medium that really is uniform far from its reference density, where
Geant4's treatment is the right one.

**Standing consequence.** A comparison with TOPAS or Geant4 in lung, or in any material
Geant4 does not know by name, carries this difference. Swap the parameters in one of the
codes before reading a residual as a transport error, and do not tune stopping powers to
remove it.

## An unset primary kind on Warp, 2026-12-22

**Decision (maintainer, 2026-12-22).** In the pre-sampled upload columns a primary
whose `Primary.kind` is `None` carries its own `particle_type` code, 0 ("the engine
decides"), instead of the photon's IAEA code 1. Explicit kinds keep 1/2/3. Every reader
resolves 0 before it reads the codes (`resolve_unset_kinds`): a forward run to its
`primary_kind`, a Dij and the head pre-solves, which have no `primary_kind`, to a
photon. Warp resolves a run's kinds from `primary_kind` on every route, validates it on
every route, and takes its photon-only generators (the exact spectral type, alone or
behind a transmission mask, and the exact segmented plan) in photon runs only. A user
source's `warp_sampler` returns its own kind and cannot see `primary_kind`, so an
electron run uses it only if the source declares its `particle_kinds`; otherwise the
run is host-sampled through `emit`.

**Why.** The contract (`Source.particle_kinds`) is that an unset kind is the engine's
`primary_kind`, and the reference engine, the oracle, honours it per primary. Warp
honoured it only for the exact in-kernel mono beams; writing `None` as 1 made an unset
kind indistinguishable from an explicit photon on the host route, so every
host-sampled source with an unset kind became a photon beam under
`primary_kind="electron"`, with photon physics, energy ceiling and matching-voxel
resolution. A 6 MeV electron pencil through a do-nothing `PencilBeamSource` subclass,
Warp CPU, 4000 histories: mean dose depth 3.479 cm and dose sum 133.1, against 1.317 cm
and 1461 on the reference and 1.311 cm and 1463 for the exact `PencilBeamSource` on
Warp; with the fix 1.311 cm and 1463.

**Rejected alternative.** Refusing `primary_kind="electron"` on Warp for sources that
leave the kind unset off the in-kernel route. It would keep the two engines from
disagreeing only by making Warp refuse runs the reference performs and the contract
defines; the reference is the oracle, so the backend follows it, not the other way
round.

**No other result moves.** The reference engine is unchanged. Against 6e7b5cd, Warp
photon runs (a pencil subclass, a user source, a mixture of parallel beams, an exact
and a subclassed spectral beam, a Gaussian-spot and a primary-fluence source, a mask
around a parallel and around a spectral beam) and Dijs (lattice, user beamlets,
mixture, Gaussian spot, spectral) give identical dose and sigma hashes and energy books
on CPU and CUDA. Pinned per target by `tests/integration/test_unset_kind_warp.py`
(an unset kind is bitwise the explicit kind it resolves to, forward and Dij; the
electron comparison against the reference; the routing of the photon-only generators)
and `tests/unit/test_unset_kind_upload_code.py` (each built-in sampler writes what its
`emit` implies).

**Standing consequence.** A sampler, built-in or user, writes 0 where its `emit` leaves
the kind unset and the IAEA code where it sets one, or the two backends transport
different particles. A new in-kernel generator that emits a fixed kind may serve only
runs whose `primary_kind` is that kind.

## Bethe-Heitler bremsstrahlung at every energy, 2026-12-22

**Decision (maintainer, 2026-12-22).** `"auto"` takes `bethe-heitler` bremsstrahlung at
every energy; until now it took `thin-target` (the 1/k spectrum) at or below 30 MeV.
`thin-target` stays registered and runs when named. Pair sharing and the positron model
still switch at 30 MeV. This settles what "Screened Bethe-Heitler bremsstrahlung is the
second model" above left open for want of an external benchmark.

**How it was found.** A 15 MeV electron pencil in water read R50 0.57 mm deeper than
TOPAS (OpenTOPAS 4.3, Geant4 11.4.2, option 4). Behind water slabs in vacuum the primaries'
mean energy agreed, but 1.3 to 2.3 times too many had lost most of their energy (exit energy
below 5 MeV after 1 cm) and about 15 % too few had lost a moderate amount. That is a photon
spectrum that is too hard at the right radiated energy: fewer, harder photons leave the
typical electron with more energy. Ruled out on the way, each by a run or an exact
calculation: the angular shape given to soft electron-electron scattering (core widths move
by less than 1 % for steps of 0.5 to 1 g/cm^2), the 200 keV cut and with it missing
straggling (R50 +0.51 to +0.60 mm for cuts from 200 to 20 keV) and the step fraction.

**Electrons against TOPAS**, energy within 19.5 cm of the axis, Warp CUDA. Bone and lung
use Geant4's density-effect parameters (see the density-effect entry above):

| Case | Window | 1/k | Bethe-Heitler | R50, 1/k | R50, Bethe-Heitler |
|---|---|---|---|---|---|
| 6 MeV water | 1-2 cm | 0.997 | 1.003 | +0.03 mm | -0.08 mm |
| 15 MeV water | 3-4 cm | 0.984 | 1.000 | +0.57 mm | -0.08 mm |
| 15 MeV, behind 1 cm bone | 3-4 cm | 0.984 | 1.002 | +0.66 mm | -0.16 mm |
| 15 MeV, behind 3 cm lung | 5-6 cm | 0.986 | 1.001 | +0.52 mm | -0.11 mm |
| 150 MeV water | 8-16 cm | 0.969 | 0.997 | | |

The 150 MeV row is the first external check of the choice already made above 30 MeV.
What gets worse: 6 MeV R50 by 0.05 mm in size and its first centimetre from +0.3 to
+0.5 %. At 15 MeV in water the end of the falloff is 2 % low where the dose is 20 % of
its maximum and 12 % low at 5 %; not explained.

**Photons against TOPAS**, monoenergetic pencils on 40 x 40 x 30 cm of water (10M
histories in TOPAS, 200M here), pyradmc / TOPAS per depth window:

| Beam, models | 0-0.5 cm | 0.5-1 | 1-2 | 2-5 (18 MeV: 3-5) | 5-10 | 10-20 |
|---|---|---|---|---|---|---|
| 6 MeV, 1/k | 0.976 | 0.987 | 0.999 | 0.998 | 0.998 | 0.998 |
| 6 MeV, Bethe-Heitler | 0.978 | 0.989 | 1.002 | 0.999 | 0.999 | 0.999 |
| 18 MeV, 1/k | 0.974 | 0.980 | 0.980 | 0.986 | 1.001 | 1.002 |
| 18 MeV, Bethe-Heitler | 0.979 | 0.983 | 0.983 | 0.993 | 1.005 | 1.005 |
| 18 MeV, all three detailed models | 0.999 | 0.998 | 0.997 | 0.995 | 0.997 | 0.997 |

The largest difference (1 cm mean, percent of the maximum) goes from 0.60 to 0.51 at
6 MeV and from 1.13 to 0.83 at 18 MeV. The photon case for this change alone is weaker than the
electron one: the build-up improves and 5 to 20 cm at 18 MeV gets 0.3 to 0.4 % worse.
The last row adds `bethe-heitler` pair sharing and the `bhabha-in-flight` positron, which
removes most of the rest. Either alone does not. **Open:** whether those two become the
clinical choice as well is a separate maintainer decision.

**Cost** (CUDA, RTX A6000, 2.5 mm water, medians in three processes, new over old):
electrons 0.96 to 0.97, photons 1.02, 1.5 T runs 1.00 to 1.03, a 6 MV Dij 0.99.
On the perf tier's thorax CT (3 mm, tabulated media, same protocol): 6 and 15 MeV electrons
0.99 and 0.97, a 6 MV open field 0.99, a 100-beamlet 6 MV Dij 0.99.
The model has its own kernel module, compiled once per installation.

**Setup cost.** The model's tables are integrated numerically for every registry material:
4 to 5 s on the host, against about 0.5 s of setup for a 1/k run. Every engine used to
repeat it. The integrals are now cached per process (`shape_integrals`, bit-identical
tables), so a new engine or plan at a beam energy already used costs about 0.8 s; the first
run at each new maximum energy in a process still pays the 4 to 5 s. A batched build
measured 1.4 times faster and was not kept. The perf tier found this, not the timings
above, which start after a warm-up run. Its millisecond benchmarks also read slower after
such a pause because the idle GPU lowers its clock: a 10 ms `thin-target` run takes 45 to
90 ms after 10 s of idling.

**Tests.** `tests/validation/test_electron_depth_dose_topas.py` holds the default to the
15 MeV water profile within 0.5 % per window and 0.2 mm in R50, and shows that `thin-target`
fails both. Tests that used the clinical default to mean the 1/k model now name it.

Three validation gates failed at their seed under the new default. Each was run over the
declared seed rule with both spectra (2026-12-22), and none is a bias:

| Gate | Seeds outside, 1/k | Seeds outside, Bethe-Heitler | Means |
|---|---|---|---|
| Water bath against voxels, 10 MeV electrons | 6 of 200 | 8 of 200 | total dose +0.003 and +0.001 %, +- 0.002 |
| 80-20 penumbra of the 6 MV field | 3 of 12 | 3 of 12 | 22 % sigma per central voxel |
| Fano, 2 cm air gap, 1 MeV, movement by 1.5 T | 0 of 12 | 1 of 12 | -0.69 +- 0.06 and -0.67 +- 0.08 % |

Those cases moved to the next seed; no gate or history count changed. The penumbra gate
fails one seed in four whatever the spectrum, so it only catches gross errors.

**Standing consequence.** `CLINICAL_PHYSICS` no longer means "the simple models". A test or
tool that needs the 1/k spectrum names `thin-target`.

## Positrons in a kernel of their own, 2026-12-23

**Finding.** The `bhabha-in-flight` code slowed every electron, not only positrons. With
1 MeV photons, which cannot create a positron, the electron kernel took 141 ms with the
model and 83 ms without it. The likely cause is the one found for the field code, register
allocation for the kernel as written; the register counts were not read here.

**Change.** `make_electron_kernel` takes a sixth key, `leptons`: both charges, electrons only
or positrons only. Where `kernels.splits_positrons` says so (`bhabha-in-flight`), a drain
round runs three launches over the same electron queue: `list_positrons` packs the slots
that hold positrons, the positron kernel runs over that list, and the electron kernel skips
them. The list uses the queue's `primary` column, which no electron kernel reads, so the
queues need no more memory. `moller-at-rest` keeps one kernel: splitting it gained nothing
(last column below). The reference loop is unchanged.

**The two launches must overlap.** Launched one after the other, the split was worth much
less: 1.10 to 1.17 at 15 MV, and in 1.5 T it was slower than the one kernel (1.17 against
1.04). A chunk holds few positrons, so their launch cannot fill the device and lasts as long
as its longest history: 1.1 ms after 4.2 ms for the electrons (15 MeV photons). On CUDA the
positron launch therefore has its own high-priority stream, and the electrons fill the
device around it. Both launches only read the shared queue, use disjoint RNG slots (a
particle's stream lives at its queue slot) and add to the tallies and output queues by
atomics.

**Timing.** CUDA, RTX A6000, 3 mm thorax CT, tabulated media, three interleaved processes;
median ratio to the current default models:

| Workload | detailed pair and positron, one kernel | the same, split | default models, split |
|---|---|---|---|
| 6 MV field | 1.36 | 1.04 | 1.04 |
| 15 MV field | 1.52 | 1.06 | 1.06 |
| 15 MV field, 1.5 T | 1.04 | 0.98 | 0.99 |
| 15 MeV electrons | 1.13 | 1.00 | 1.00 |
| Dij, 6 MV, 100 beamlets | 1.27 | 1.03 | 1.03 |
| Dij, 15 MV, 100 beamlets | 1.38 | 1.05 | 1.05 |

Against `vhee-integration` 8a5f4d4 (three interleaved processes per version), 150 MeV
electrons, which use the model by default, take 0.66 of the time (0.659, 0.656, 0.659). The
default models stand at 1.00 to 1.01 in every workload above. The CPU was not timed. Cold
compilation takes 2.3 s for the two kernels, 1.4 s for the one.

**Doses.** The histories are the same. On the CPU the results were bit-identical to
8a5f4d4 in all eight cases hashed, and on CUDA in seven of eight. The eighth, 15 MeV photons
in 1.5 T, moved by 2 parts in 10^6 in deposited energy. The compiler fuses multiply-adds
differently in each kernel it builds. With `fast_math` and `fuse_fp` both off the split and
the one kernel agree in every bit, and
`tests/integration/test_positron_kernel_warp.py` compares them that way: photon and positron
beams, a field, the matching-voxel rule, dose to water, two lanes, all detailed models and
a Dij.

**Standing consequence.** The run time argument against the detailed positron model below
30 MeV is gone. Whether it becomes the clinical default is a separate maintainer decision.

## The detailed pair and positron models at every energy, 2026-12-23

**Decision (maintainer).** `"auto"` resolves `pair` to `"bethe-heitler"` and `positron` to
`"bhabha-in-flight"` at every energy. Until now it took `"uniform-split"` and
`"moller-at-rest"` at or below 30 MeV. This closes the point left open in "Bethe-Heitler
bremsstrahlung at every energy". The simple models stay registered, and the user
documentation names them as a reasonable explicit choice for photon beams below about
10 MV.

**Evidence.** Photon pencils on a 40 x 40 x 30 cm water box, energy within 19.5 cm of the
axis, 2 x 10^8 pyRadMC histories against 10^7 TOPAS histories (Geant4 11.4.2, option 4).
Difference in the energy of a depth window, %:

| 18 MeV | 0-1 cm | 1-3 cm | 3-5 cm | 5-10 cm | 10-20 cm | 20-30 cm |
|---|---|---|---|---|---|---|
| both simple | -1.84 | -1.62 | -0.75 | +0.47 | +0.46 | +0.39 |
| detailed pair only | +0.76 | +0.81 | +0.87 | +0.72 | +0.45 | +0.35 |
| detailed positron only | -2.72 | -2.86 | -2.09 | -0.61 | -0.36 | -0.21 |
| both detailed | -0.17 | -0.50 | -0.50 | -0.34 | -0.35 | -0.24 |

| 6 MeV | 0-1 cm | 1-3 cm | 3-5 cm | 5-10 cm | 10-20 cm | 20-30 cm |
|---|---|---|---|---|---|---|
| both simple | -1.41 | +0.19 | -0.23 | -0.07 | -0.11 | -0.11 |
| both detailed | +0.22 | +0.16 | -0.43 | -0.24 | -0.24 | -0.21 |

At 6 MeV the first centimetre improves and the depth beyond 3 cm is 0.1 to 0.2 % further
off. The maintainer decided without a comparison at 10 and 15 MeV.

**Dose moved** (10 x 10 cm field in water, clinical spectra): at most +0.14, +0.31, +0.34
and +0.39 % of the maximum at 6, 10, 15 and 18 MV, in the first centimetre.

**Cost** (CUDA, thorax CT): 1.04 at 6 MV, 1.06 at 15 MV, 1.03 and 1.05 for the Dij, 1.00 for
15 MeV electrons, 0.98 in 1.5 T. It was 1.36 and 1.52 before positrons had a kernel of their
own (the entry above), which is why this was not proposed earlier.

**Consequences.**

- `HIGH_ENERGY_PHYSICS_THRESHOLD_MEV` selects no physics model any more. The matching-voxel
  rule still reads it.
- A source that emits positrons needs cross-section data 0.77 MeV above its maximum energy
  by default (`run_energy_ceiling`).
- `tests/validation/test_photon_depth_dose_topas.py` gates the 18 MeV depth dose at 1 % per
  window and shows that the simple models fail it. Tests that used the default to mean the
  simple models now name them (`tests/conftest.py`, `SIMPLE_PHYSICS`).
- Two tests moved to the next declared seed after a scan with both model sets: the DVH
  truncation gate (1 of 42 runs outside against 0 of 42) and the photon-splitting variance
  test (its region-size guard, 4 of 8 against 2 of 8). No gate or history count changed.

## Host hand-over of a VHEE Dij, 2026-12-23

**Question.** Where does the time of a VHEE spot Dij go at clinical resolution, now that
the kernels are split, and what can be saved without touching a dose bit?

**Setup.** RTX A6000, EPICS data, 30 x 30 x 36 cm in 2.5 mm voxels with a bone and a lung
slab, 3 mm spots at 5 mm pitch, ten batches, shipped defaults (hard truncation at 1e-4).

**Where it goes.** 100 spots of 1e5 histories at 200 MeV take 3.1 s with `run_dij_device`:
the electron kernel 2.1 s, positrons 0.3, photons 0.2, the per-batch fold 0.15, the final
reduction 0.1. The device is active for 2.95 of the 3.1 s. At 50 MeV it is active for 2.0 of
2.5 s. A forward run of the same histories takes 2.6 s at 200 MeV.

`run_dij` added a third to that at 400 spots, all of it the hand-over: each block was read
back, copied once more, and copied again when the blocks were joined, with every version
alive at once.

**Change.** The block that is read back is the block that is kept. One block is returned as
the matrix; several are joined one field at a time, each released as it is copied. The
matrix is bit-identical (cpu and cuda, one and several groups, correlated and not, both
truncation modes).

Medians of three alternating processes per version, 400 spots, 4.5e4 histories per spot at
200 MeV and 1.4e5 at 50 MeV:

| | Matrix | Before | After | Host peak before | after |
|---|---|---|---|---|---|
| 200 MeV | 3.3 GB | 8.40 s | 7.05 s | 7.8 GB | 4.4 GB |
| 200 MeV, groups of 50 | 3.3 GB | 8.28 s | 7.49 s | 7.8 GB | 4.6 GB |
| 50 MeV | 5.5 GB | 16.43 s | 13.51 s | 12.4 GB | 6.8 GB |

`run_dij_device` is unchanged: 6.6 and 12.1 s. The peak includes 1.3 GB of process and
tables, so `run_dij` now holds the matrix once.

**Tried and dropped.** A correlated Dij asks every spot for the same histories, so the spot
source can draw them once. It is bit-inert, but `run_dij_device` took 12.05 s without and
12.10 s with it at 50 MeV: the sampling already runs while the device transports. Not kept.

## Smaller Dij matrices: voxel mask and compact storage, 2026-12-24

**Question.** Dij matrices are large at the 1e-4 threshold. What fills them, and can the
sampling, the cutoffs or the storage make them smaller?

**Setup.** The synthetic thorax CT of the perf tier (128 x 64 x 80 voxels of 3 mm, 27 % in the
body), 49 beamlets at 5 mm pitch, EPICS data, RTX A6000. Histories per beamlet for about 2 %
column sigma: 4.5e4 at 200 MeV, 6.3e4 at 100 MeV, 8e5 at 6 MV. Untruncated columns, rules
applied afterwards. Dose changes are region sums relative to the untruncated matrix.

**What fills a column** at 1e-4:

| | Entries | Outside the body | Below 1e-3 of the maximum |
|---|---|---|---|
| 200 MeV | 76k | 51 % | 58k, median sigma/dose 0.5 to 1.0 |
| 100 MeV | 99k | 53 % | 71k, 0.4 to 0.8 |
| 6 MV | 108k | 40 % | 97k, 0.7 to 1.0 |

**A higher hard threshold is not the way.** At 3e-4 the entries halve, and the region at 1 to
10 % of the maximum loses 2.4 / 1.9 / 9.5 % of its dose (200 MeV / 100 MeV / 6 MV). At 1e-3 it
loses 11 / 11 / 45 %. The default stays 1e-4.

**Neither are the transport cutoffs.** ECUT at 0.5 and 1.0 MeV and PCUT at 0.1 and 0.2 MeV,
100 spots at 200 and 50 MeV, three interleaved runs in one process: times scattered between
0.83 and 1.14 of the default's with no consistent gain, and region doses in lung, soft tissue
and bone moved by up to 0.4 %. They do not shrink the matrix by design. The defaults stay.

**Decision (maintainer, 2026-12-24).** Two options, both off by default:

- `voxel_mask`: store only the voxels asked for. The threshold stays relative to the whole
  column's maximum and the stochastic draw is keyed on the voxel, so a masked matrix is the
  unmasked one with rows removed, bit for bit. The energy books and region tallies still
  cover the whole grid.
- `storage="compact"`: int32 index, float32 dose and sigma. `variance_csc` squares in
  float64, because a variance in Gy^2 can underflow float32.

| MB per beamlet | default | mask | compact | both | both, stochastic 1e-3 |
|---|---|---|---|---|---|
| 200 MeV | 1.83 | 0.88 | 0.92 | 0.44 | 0.25 |
| 6 MV | 2.60 | 1.55 | 1.30 | 0.78 | 0.33 |

Run times agree within 5 % for all of them on both routes. The stochastic column is unbiased,
but its roulette adds a median 3 % noise per voxel in the 1 to 10 % region at 200 MeV and 12 %
at 6 MV, so it stays a separate choice. On the device a compact block is converted after
compaction, one field at a time, and peaks at 28 bytes an entry; `run_dij_device` books that.

## VHEE pencil widths against TOPAS, repeated, 2026-12-24

**Why.** The comparison of 2026-12-15 ("Forward elastic tail in the tabulated scattering
power") predates the angular-gap fix, the spin factor in the GS shape and the
Bethe-Heitler, pair and positron defaults. It was repeated the same day twice: against the
2026-12-14 TOPAS data (1e5 histories), then against a new run with 1e6. This entry gives the
second and replaces the numbers first recorded here.

**Setup.** Zero-width pencil in water at 100, 150 and 200 MeV. TOPAS: OpenTOPAS 4.3, option 4,
0.05 mm cuts, five independent runs of 2e5 histories, 1 mm rings to 19.5 cm and 1 mm depth
bins. pyradmc 401aeda: Warp CUDA, defaults, 0.5 x 0.5 x 0.1 cm voxels, deposit resolution
0.05 cm, ten seeds of 4e5 histories, scored on the same rings. All errors are one standard
error from the spread of the runs of both codes.

| | 100 MeV | 150 MeV | 200 MeV |
|---|---|---|---|
| r50 / TOPAS, 4 cm to the end | 0.985-1.000 | 0.995-1.011 | 0.999-1.009 |
| r90 / TOPAS, 4 cm to the end | 0.985-1.000 | 0.994-1.007 | 0.990-1.008 |
| largest depth-dose difference in 1 cm steps, % of local dose | 0.8 | 0.8 | 0.6 |
| the same, % of the maximum | 0.3 | 0.4 | 0.5 |
| energy within 19.5 cm of the axis | -0.09 +- 0.02 % | -0.20 +- 0.03 % | -0.14 +- 0.03 % |

The standard error of a radius ratio is at most 0.004, mostly below 0.002.

**The quoted TOPAS error is not enough.** Adding the per-bin standard deviations in
quadrature takes bins as independent, but one electron crosses many. For a 1 cm slab the
spread between runs is 1.8 / 2.5 / 2.9 times that sum at 100 / 150 / 200 MeV. The first
comparison used it and called a -0.9 % / +1 % pattern in the 200 MeV depth dose significant.
It was mostly noise: the difference is -0.4 % from 10 to 30 cm and +0.2 to +0.4 % beyond 50 cm.

**Near the axis.** Within 5 mm pyradmc is high at the end of the depth range: +4.3 +- 0.8 %
at 40-50 cm for 100 MeV, +3.9 +- 0.8 % at 50-60 cm for 150 MeV, +2.3 +- 0.8 % at 60-70 cm for
200 MeV. The dose there is 0.4 to 0.9 % of its maximum on the axis, much of it from
bremsstrahlung photons.

Most of it is the photon emission angle. The `bethe-heitler` model draws it from the
Lorentz-boosted isotropic law, which is the proposal distribution of the 2BS sampler
(Bielajew, Mohan and Chui, PIRS-0203) without its rejection step. TOPAS runs 2BS. The median
angle of 2BS is 1.1 to 1.25 times wider at 100 to 200 MeV. With 2BS in a scratch copy (oxygen
screening, ten seeds, not merged) the three numbers become +1.5 +- 0.9, +1.5 +- 0.8 and
-0.1 +- 0.8 %.

**Open.**

- 2BS was implemented the same day; see the next entry.
- At 150 and 200 MeV the axis is 1.0 % low from 10 to 20 cm, and at 200 MeV also from 20 to
  30 cm. 2BS does not cure it and makes 20 to 40 cm at 200 MeV 0.5 to 1 % lower still. The
  r50 there is 0.5 % wide.
- In the first 10 cm, more than 5 cm from the axis, pyradmc is 7 to 10 % low at all three
  energies. That region holds 0.4 % of the energy of those 10 cm. 2BS does not change it.

**Binning at shallow depth.** With the geometric rings of 2026-12-15, r50 at 150 MeV and 5 cm
reads 0.06 lower than on 1 mm rings: the radius there is 1.3 mm, about one TOPAS ring. Low
values at 5 cm in that entry's range may be partly this.

## The 2BS photon angle, 2026-12-24

`bremsstrahlung="bethe-heitler"` now draws the photon's angle from Koch and Motz formula 2BS,
which depends on the photon energy and on Z. It replaces the leading-order law on both
engines; there is no switch, because the old law is the same model with a step left out.

**The sampler.** The old law, `(1 + y)^-2` in `y = beta (1 + beta) gamma^2 (1 - cos theta)`, is
exactly the proposal distribution of the published 2BS sampler (Bielajew, Mohan and Chui,
PIRS-0203). It is drawn as before and accepted with probability `R(y) / R_max`: 1.2 rounds on
average at 0.2 MeV, 2.0 at 15 MeV, 3.1 at 200 MeV. Checked against the formula transcribed
independently in total energies, 0.2 to 300 MeV, soft photons to the tip, oxygen and tungsten.

**Three choices.**

- *The bound uses y = 0, 1 and y_max.* The recoil term `(k m / 2 E E')^2` moves the maximum
  near `y = 1` for photons close to the tip; the two end values alone are too low by up to
  1.86 (2 MeV). Three points miss the maximum by at most 0.17 %, covered by a 0.5 % margin.
- *The recoil term is kept.* Geant4 11.4.2 declares it but leaves it at zero
  (`G4Generator2BS`); EGSnrc has it.
- *One screening constant per material*, the `Z^2`-weighted geometric mean of
  `[Z (Z + 1)]^(1/3)`, from parameters the shape already carries. The angular CDF is within
  0.002 of the sum over elements in every registry material. EGSnrc averages `Z (Z + 1)` by
  atom number instead, which gives hydrogen in water more say than its share of the photons.

EGSnrc's faster envelope, `(1 + y)^(-3/2)`, was not taken: its bound is exceeded by up to 1.5
near the tip at 2 MeV.

**Cost: none measurable.** Four interleaved processes per version, thorax CT, CUDA, time
relative to before: 6 MV field 0.99, 15 MV field 0.99, 15 MeV electrons 1.00, 200 MeV electrons
1.01, 6 MV Dij 1.00.

**Clinical doses: only the bremsstrahlung tail moves.** 10 x 10 cm fields in water:

- 6 and 15 MV photons: no change resolved. In the field at most 0.05 % of the local dose per
  depth window, outside it at most 0.05 %, all within the noise.
- 6 and 15 MeV electrons: unchanged to the practical range within 0.02 %. Beyond it, inside the
  field, the tail falls by 0.3 to 2 % of itself; outside the field it mostly rises, by up to 2 %. All
  of this is below 0.1 % of the maximum dose.

**VHEE pencils against TOPAS** (2BS as well), same data and method as the entry above, ten
seeds of 4e5 electrons. Dose within 5 mm of the axis, percent from TOPAS, per 10 cm:

| depth, cm | 0-10 | 10-20 | 20-30 | 30-40 | 40-50 | 50-60 | 60-70 | standard error |
|---|---|---|---|---|---|---|---|---|
| 100 MeV, before | +0.1 | +0.0 | +1.3 | +2.5 | +4.3 | | | 0.0 to 0.8 |
| 100 MeV, 2BS | +0.1 | -0.2 | +0.1 | +2.0 | +1.6 | | | 0.0 to 0.7 |
| 150 MeV, before | -0.2 | -1.0 | -0.4 | +0.2 | +2.3 | +3.9 | | 0.0 to 0.8 |
| 150 MeV, 2BS | -0.2 | -1.2 | -1.2 | -0.7 | +0.3 | +1.3 | | 0.0 to 0.8 |
| 200 MeV, before | -0.1 | -1.0 | -1.0 | -0.4 | +0.5 | +1.8 | +2.3 | 0.0 to 0.8 |
| 200 MeV, 2BS | -0.1 | -1.0 | -1.5 | -1.3 | -0.5 | +0.2 | +0.5 | 0.0 to 0.9 |

The excess at the end of the range is gone at 200 MeV and reduced to 1.6 and 1.3 % at
100 and 150 MeV. From 20 to 40 cm at 150 and 200 MeV the axis is now further off, 0.7 to 1.5 % low:
the old angle was hiding part of a deficit that has another cause.

| | 100 MeV | 150 MeV | 200 MeV |
|---|---|---|---|
| r50 / TOPAS, 4 cm to the end | 0.990-1.000 | 1.001-1.011 | 1.001-1.009 |
| r90 / TOPAS, 4 cm to the end | 0.988-1.001 | 0.995-1.009 | 0.992-1.009 |
| largest depth-dose difference in 1 cm steps, % of local dose | 1.0 | 0.5 | 0.5 |
| the same, % of the maximum | 0.2 | 0.4 | 0.5 |

**Open.** The axis deficit from 10 to 40 cm at 150 and 200 MeV, with an r50 up to 1 % wide; and
the 6 to 10 % deficit more than 5 cm from the axis in the first 10 cm.

*Amended the same day:* from 10 to 20 cm the axis deficit is the reference's choice of
scattering model; see the next entry.

## VHEE axis dose and TOPAS's scattering model, 2026-12-24

pyRadMC's dose within 5 mm of a 150 or 200 MeV pencil's axis was about 1 % below TOPAS from
10 to 20 cm. It is not a pyRadMC error that can be shown: TOPAS moves by the same 1 % when its
own multiple-scattering model is exchanged. **No physics changed.**

**Cause.** Geant4 option 4 scatters electrons with Goudsmit-Saunderson up to 100 MeV and with
WentzelVI plus single Coulomb scattering above (`G4EmParameters::MscEnergyLimit`). The deficit
appeared at 150 and 200 MeV and not at 100. TOPAS has no parameter for the limit, so it was
raised to 1 GeV by a preloaded library that overrides that one function. Dose within 5 mm of
the axis, 10 to 20 cm, 1e6 histories (default) and 1.5e5 (Goudsmit-Saunderson):

| | 150 MeV | 200 MeV |
|---|---|---|
| TOPAS, Goudsmit-Saunderson / default | -1.19 +- 0.35 % | -0.96 +- 0.13 % |
| pyRadMC / TOPAS default | -1.20 +- 0.13 % | -0.99 +- 0.06 % |
| pyRadMC / TOPAS, Goudsmit-Saunderson | -0.01 +- 0.33 % | -0.03 +- 0.12 % |

pyRadMC also samples Goudsmit-Saunderson, so the agreement says that the two implementations
match, not which model is nearer to nature. That needs a measurement.

**Which model to compare with: Goudsmit-Saunderson, also above 100 MeV.** The Geant4 manual gives
no reason for the switch at 100 MeV and cites no validation above it. What speaks for each:

- *Goudsmit-Saunderson* is exact for the single-collision cross section it is given. Geant4's is
  screened Rutherford with spin and partial-wave corrections, tabulated to about 50 MeV and held
  constant above, without a nuclear form factor.
- *WentzelVI* samples large-angle collisions one by one, with a nuclear form factor, and the
  small-angle ones together from an approximate distribution. It depends on the step length (below).

Nuclear size does not explain the 1 %. A small-angle estimate for beam electrons in water, screened
Rutherford with spin, with and without Geant4's exponential form factor, at 10 to 20 cm:

| Effect of the form factor | 150 MeV | 200 MeV |
|---|---|---|
| scattering power | -3.3 to -3.7 % | -5.0 to -5.3 % |
| median angle | -0.07 to -0.12 % | -0.07 to -0.13 % |
| 90 % angle | -0.2 to -0.3 % | -0.2 to -0.3 % |
| beam electrons within 5 mm of the axis | +0.07 to +0.15 % | +0.07 to +0.15 % |

It removes rare large-angle collisions and leaves the core. The rest of the 1 % is probably
WentzelVI's small-angle distribution; that was not shown.

**Stated omission:** pyRadMC's elastic angular shape (screened Rutherford times the spin factor)
has no nuclear form factor either. By the estimate above that is worth about 0.1 % near the axis
of a VHEE beam up to 200 MeV. It grows with energy and angle, and the effect on the dose far from
the axis was not estimated.

**Beam electrons behind 1 to 20 cm of water.** Only the primaries, recorded at each plane; 1e5
pyRadMC and 3e5 TOPAS histories, TOPAS steps limited to 1 mm. pyRadMC relative to TOPAS, range
over the planes at 1, 2, 5, 10 and 20 cm, standard error 0.2 to 0.6 %:

| | 150 MeV | 200 MeV |
|---|---|---|
| median angle, default model | -0.5 to +0.7 % | -0.9 to +0.3 % |
| median radius, default model | -1.1 to +0.4 % | -1.2 to +0.2 % |
| median angle, Goudsmit-Saunderson | -0.6 to +0.1 % | -0.7 to -0.2 % |
| median radius, Goudsmit-Saunderson | -0.5 to -0.0 % | -0.8 to -0.4 % |
| 90 % angle, Goudsmit-Saunderson | -0.9 to -0.2 % | -1.9 to -0.8 % |

**Two step artifacts of the default model above 100 MeV**, to avoid in a reference run:

- *Long steps.* With option 4's own steps the median radius behind 1 cm is about 20 % too small:
  r50 / (theta50 t) is 0.44, against 0.56 in pyRadMC and with 1 mm steps (thin-layer limit
  0.577).
- *Steps that end on a boundary.* Geant4 then drops the lateral displacement, so a 1 mm scoring
  grid narrows the median radius by 6.5 % at 1 cm, 1.5 % at 5 cm and 0.8 % at 10 cm, as
  `3/(4 N)` for `N` layers predicts. A 0.2 mm step limit removes it, but gives angles about
  0.5 % smaller. The axis dose does not change measurably: -0.0 +- 0.2 % from 10 to 20 cm at
  200 MeV, +0.3 +- 0.6 % at 150 MeV.

**Open.** The deficit from 20 to 40 cm, where Goudsmit-Saunderson was not run; the 90 % angle
at 200 MeV; and the deficit more than 5 cm from the axis in the first 10 cm.

*Amended 2026-12-25:* the first point is closed and the third is not a matter of the scattering
model; see the next entry.

## VHEE pencils against TOPAS with Goudsmit-Saunderson at full depth, 2026-12-25

The full-depth runs at 150 and 200 MeV were repeated with Goudsmit-Saunderson at all energies in
TOPAS (previous entry): 1e6 histories per energy, own seeds, otherwise the same input as the
default run. pyRadMC: ten seeds of 4e5 electrons, 2BS. **No physics changed.**

**The axis deficit from 10 to 40 cm is the reference's scattering model.** Dose within 5 mm of
the axis, percent, standard error in brackets:

| depth, cm | 0-10 | 10-20 | 20-30 | 30-40 | 40-50 | 50-60 | 60-70 |
|---|---|---|---|---|---|---|---|
| 150 MeV, pyRadMC / default | -0.2 (0.0) | -1.2 (0.1) | -1.3 (0.3) | -0.7 (0.3) | +0.3 (0.7) | +1.3 (0.8) | |
| 150 MeV, pyRadMC / GS | +0.1 (0.0) | +0.1 (0.1) | +0.1 (0.3) | -0.2 (0.4) | +1.6 (0.4) | +0.6 (0.6) | |
| 200 MeV, pyRadMC / default | -0.1 (0.0) | -1.0 (0.1) | -1.5 (0.2) | -1.3 (0.3) | -0.5 (0.6) | +0.2 (0.8) | +0.5 (0.9) |
| 200 MeV, pyRadMC / GS | +0.0 (0.0) | +0.2 (0.1) | +0.0 (0.3) | +0.2 (0.4) | -0.2 (0.6) | +1.5 (0.6) | +1.5 (0.9) |

Beyond 40 cm pyRadMC is up to 1.6 % above TOPAS with Goudsmit-Saunderson, at up to five standard
errors, and 2.4 +- 1.2 % in the last 2 cm at 200 MeV. The default model is no worse there.

**The beam core agrees better with Goudsmit-Saunderson, the wide part does not.** Relative to TOPAS:

| | 150 MeV | 200 MeV |
|---|---|---|
| r50, 5 to 60 cm, default | +0.3 to +1.7 % | +0.6 to +0.9 % |
| r50, 5 to 60 cm, Goudsmit-Saunderson | -0.8 to -0.0 % | -0.6 to +0.1 % |
| r90, 5 to 20 cm, default | -0.4 to +0.4 % | -0.4 to +0.4 % |
| r90, 5 to 20 cm, Goudsmit-Saunderson | -1.8 to -0.5 % | -2.7 to -0.8 % |
| r90, 30 to 60 cm, Goudsmit-Saunderson | -0.4 to -0.2 % | -0.6 to -0.1 % |
| largest depth-dose difference in 1 cm steps, % of the maximum, default | 0.4 | 0.5 |
| the same, Goudsmit-Saunderson | 0.6 | 0.5 |

The smaller r90 is the 90 % angle of the previous entry seen in the dose. Its cause is not known.

**The deficit far from the axis in the first 10 cm is not multiple scattering.** More than 5 cm
from the axis pyRadMC is low against both models, -8.3 +- 0.7 and -8.7 +- 0.7 % at 150 MeV, -8.8
+- 0.4 and -9.5 +- 0.4 % at 200 MeV (default, Goudsmit-Saunderson), while the two differ by less than
1 % (standard error 0.4 to 0.9 %). It is the same within 2 to 3 % in every 2.5 cm ring out to 19.5 cm, and
falls to 1 to 4 % from 10 to 20 cm. That region gets 0.38 % of the energy deposited in those
10 cm and 0.06 to 0.07 % of all of it, so about 0.03 % of the energy in the first 10 cm is missing.

**Open.** Where that dose comes from in TOPAS: photons emitted or scattered at large angles are
the candidate, untested; and the r90 (90 % angle) against Goudsmit-Saunderson.

## SciPy's `itj0y0` in the planar spin correction, 2026-12-25

**What failed.** 34 fast tests on GitHub's Python 3.10 job, the only one with SciPy below 1.17
(1.15.3): `scipy.special.itj0y0` returns -6.5e9 at 30 for `int_0^30 J_0 = 0.884`. Checked: wrong
above 20 in SciPy 1.13.1, 1.14.0, 1.14.1, 1.15.0, 1.15.3, 1.16.0 and 1.16.3; right in 1.11.4,
1.12.0, 1.17.0 and 1.18.1. `pyproject.toml` allows all of them. The planar spin correction uses
it, so scattering tables on the EPICS set were wrong there at clinical and VHEE energies (the
failures include 6 MeV), and stayed in the cache.

**Decision.** `_integral_j0` in `pyradmc.data.goudsmit_saunderson` replaces it: the Struve form
to 40 and the asymptotic series above, within 3e-14 of 40-digit arithmetic up to 1000. Raising
the SciPy minimum to 1.17 instead would have ended Python 3.10 support. The other SciPy functions
in that module agree between 1.15.3 and 1.18.1. Nodes move by at most 2e-13 in the cumulative
with SciPy 1.18.1. `_GS_SPIN_CONSTRUCTION_VERSION` is 2, so grids built before are not read.

**Not covered.** The CI has no job with SciPy 1.10, the declared minimum.

## Air's scattering table in a transported air gap, 2026-12-26

**What was wrong.** Warp builds the Goudsmit-Saunderson grid before a run, one block of eta
columns per law, for the materials in the voxel map. Under `air_gap="transport"` electrons also
step in the gap's air, which is no voxel, and read the grid through air's unshifted `log_eta` row:
the first block's law, or the grid's edge. Found by the automated review of pull request 21. The
bath tests could not see it, because their gap is water around water. The reference builds its
rows on demand and was right.

**Size.** Each row is scaled to the caller's first moment, so only the shape was wrong. Quantiles
(25 to 99.9 %) of the deflection over 5 cm of air, used over correct, EPICS set, 15 MeV tables:

| voxel materials | 3 to 15 MeV | 2 MeV | 1 MeV and below, to the 90 % quantile |
|---|---|---|---|
| water, or water and bone | 0.999 | 0.999 | 0.993 to 1.003 |
| lung | 0.999 | 0.999 | 0.998 to 1.006 |
| adipose, or adipose and bone | 0.999 to 1.000 | 0.999 | 0.992 to 1.001 |
| cortical bone | 0.996 to 0.997 | 0.997 to 0.998 | 0.993 to 1.005 |

At 1 MeV and below the tables' own sampling noise is part of the difference. Next to water with 200
MeV tables: 0.999 to 1.000 from 3 MeV up, about 1.01 at 1 MeV. No dose was compared.

**Decision.** The grid's materials are the voxel map's plus the gap's, the latter only when its air
is transported; the analytic crossing samples a Gaussian and pays for no block. The set is part of
the grid's cache keys, since one engine can run both models.

## Warning for electron scattering in tungsten, 2026-12-26

**Question.** The review of pull request 21 asked to refuse tungsten on the EPICS set, because the
McKinley-Feshbach shape does not describe it (AGENTS.md section 8) and nothing said so at run time.

**Measured.** EEDL (MT=525, 10 MeV) over the shape used, normalized at 0.5 degrees, and the ratio of
the transport moments:

| Z | 20 deg | 45 | 90 | 150 | moment |
|---|---|---|---|---|---|
| 8 | 1.00 | 1.00 | 1.01 | 1.01 | 1.002 |
| 20 | 1.01 | 1.03 | 1.05 | 1.07 | 1.006 |
| 26 | 1.01 | 1.04 | 1.09 | 1.12 | 1.010 |
| 28 | 1.02 | 1.05 | 1.11 | 1.14 | 1.012 |
| 47 | 1.03 | 1.13 | 1.32 | 1.47 | 1.032 |
| 74 | 0.99 | 1.26 | 1.95 | 2.60 | 1.079 |

**Decision (maintainer).** Warn, do not refuse: once per source and material, when a law with a
strength-weighted mean charge above iron's is requested. The first moment is EEDL's whatever the
shape, and a refusal would also stop photon runs with tungsten voxels, whose secondary electrons
use the same tables. The CT import assigns no material above cortical bone (mean charge 13.5), and
jaws and MLC leaves are not voxels. The analytic set raises for tungsten as before.

**Open.** The shape itself, and its effect on dose, which was not measured.
