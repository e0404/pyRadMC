# Validation status

Read this before trusting a number. It states what has been gated and against what, and
names the places where the engine is *not* yet validated — those are more useful to you
than the passes.

## Status by arm

An arm is certified when it has been validated against at least one general-purpose Monte
Carlo code *and* against measurements (AGENTS.md section 7). "Compared" below means the
evidence is described on this page or on the one named; it does not mean certified.

| Arm | General-purpose code | Measurements | Certified |
|---|---|---|---|
| Photon | EGSnrc: depth dose in water; TOPAS: depth doses in water at 6 and 18 MeV | none compared directly; in a magnetic field, a published Geant4 setup that was itself checked with film | not declared under this rule |
| Electron, VHEE included | TOPAS: depth doses at 6, 15 and 150 MeV, widths at 100 to 200 MeV | none | no |
| Proton (prototype) | TOPAS: five pencil beams, 100 to 200 MeV, water, bone and lung slabs ([write-up](proton-prototype.md)); not in the validation tier | none | no |
| Heavier ions | none | none | no; no nuclear reactions yet |

The table and sections below are about photons and electrons.

## What is gated

| Quantity | Reference | Criterion | Measured |
|---|---|---|---|
| Photon mass attenuation, water | NIST XCOM | 1 % | ~0.3 % |
| Electron collision stopping power | ICRU-37 / NIST ESTAR | ESTAR-exact by construction | — |
| CSDA ranges | NIST ESTAR | gated | — |
| Central-axis depth dose, water | EGSnrc (maintainer-supplied) | **5 %/3 mm gamma** | passes |
| Backend vs backend, device vs device | reference oracle | chi-squared detection oracle | passes |
| Dij column truncation, hard at the 1e-4 default, 100-beamlet 10 x 10 cm field at 16000 histories per beamlet (1 cm voxels, tail converged) | DVH endpoints: target mean and D98, out-of-field OAR mean | target < 0.25 %, OAR < 6 %; 1e-3 must remove > 1 % / > 30 % | passes (1e-4: -0.08 / -0.06 / -2.8 %; 1e-3: -1.7 / -1.9 / -44 %) |
| Dij column truncation, hard at 1e-3 (the photon default until 2026-12-10), 9-beamlet plan at 24000 histories per beamlet | DVH endpoints D2/D50/D98 above 10 % of the maximum | < 0.5 % | passes; does not generalize to more histories or beamlets, see below |
| Dij column truncation, stochastic (opt-in), reference and Warp | untruncated matrix, same seed: exact roulette variance | column sums and ROI mean doses within 4 sigma; D2/D50/D98 above 10 % of the maximum within the roulette's deterministic reach | passes |
| Charged-particle gyration in a magnetic field | analytic helix (Bielajew 1988) | radius within 1.5 %, handedness, straight along B | 0.1 % |
| Backend vs backend, field on (water slabs, electron beam, tabulated spectral thorax at 1.5 T) | reference oracle | chi-squared detection oracle | passes |
| Fano test in a field, density ratios 0.1 / 0.01 / 0.001 (0.2 and 2 cm gaps), 0.5 and 1 MeV, 0.35 and 1.5 T | Fano theorem (Bouchard et al. 2015) | the field moves the gap-to-wall dose per mass by < 1 % | 2026-10-20, GS fraction 0.20: moved by <= 0.25 % at a tenth and a hundredth, <= 0.7 % in a 2 cm air gap; in a 0.2 cm air gap the field shrinks the field-free residual (0.971 / 0.979 -> 0.995), held to that residual's 3 % gate |
| Fano test without a field, same phantoms, shipped GS substep fraction 0.20 | Fano theorem | gap-to-wall within 1 % at a tenth of the wall density, within 3 % down to air density | 2026-10-20, chunk-invariant source: 2 cm gaps 0.997-1.000 at every contrast; 0.2 cm air gap 0.9706 / 0.9785 (0.5 / 1 MeV) |
| Exit-side ERE vs field strength, 10 x 10 cm2 6 MV on 20 x 20 x 8 cm3 water (Raaijmakers et al. 2008, Geant4 + film-verified setup) | literature: excess 40 / 52 / 42 / 25 % of dmax at 0.2 / 0.75 / 1.5 / 3 T, 20 % shift 17.5 / 9.5 / 4 mm, build-up 15 / 12 / 7 mm | excess within 30 % at 0.75-3 T with the 0.75 > 1.5 > 3 T ordering; shift within 4 mm; 1.5 T build-up within 2 mm | excess 0.42 / 0.63 / 0.50 / 0.29 (ratios 0.79 and 0.58 vs 0.81 and 0.60); shift 15 / 7.5 / 2.5 mm; historical build-up 14.8 / 12.2 / 12.2 mm; calibrated 1.5 T depth bracket passes on A+B and baseline, both exterior-air paths, without retries (2026-12-11; limitations below) |
| Fano test, 0.2 cm air gap, substep fraction 0.02, 0 and 1.5 T | Fano theorem | gap-to-wall within 1.5 %, field moves it < 1.5 % | 0.998 / 0.994 at 0 T, 0.992 / 0.996 at 1.5 T (0.5 / 1 MeV, +- 0.3 %) |
| Fano test at VHEE, field-free: 50 and 200 MeV electrons, 2 cm gap at a tenth / a thousandth of the wall density, `"auto"` physics, shipped ECUT | Fano theorem | photon-free (PCUT at the source energy, test instrument): gap-to-wall within 1.5 / 2 % at the shipped GS fraction 0.20 and within 0.75 % at 0.02; photons transported: gap over a full-density control within 1.5 / 2 %; mean of five seeds, seed-spread sigma | 2026-12-04: photon-free 0.992 / 0.988 (50 MeV) and 0.990 / 0.985 (200 MeV) at 0.20, 0.999 / 0.998 and 0.997 / 0.995 at 0.02; with photons 0.995 / 0.988 at both energies; +- 0.1 % or better |
| Backend vs backend under `bethe-heitler` bremsstrahlung (15 MeV electron pencil, water/lung column; 40 MeV on water compiled to 250 MeV) | reference oracle | chi-squared detection oracle, null measured from 1000 same-backend pairs | 1.28 times the null mean (empirical p = 0.20); wiring mutants at 8.5 and 79; 40 MeV: 40 replicates a side, p = 0.085 |
| Backend vs backend under `bhabha-in-flight` positrons, alone and with `bethe-heitler` bremsstrahlung and pair (12 MeV positron pencil, water/lung column) | reference oracle | chi-squared detection oracle, null measured from 1000 same-backend pairs | 0.67 and 1.07 times the null mean (empirical p = 0.72, 0.35); mutants: no annihilation 7.9 / 8.6, clinical positron 20 / 18, no positron bremsstrahlung 7.0 |
| All eight combinations of the three physics options (mixed photon/electron/positron pencil) | reference oracle | energy books on reference, Warp CPU, Warp CUDA; chi-squared, null from 100 to 500 same-backend pairs per combination | books close; 0.47 to 0.76 times the null mean (empirical p 0.48 to 0.78) |
| Electron return effect, water / light gap / water | qualitative sign (Raaijmakers 2005) | gain before the gap, loss behind it, lateral push toward the Lorentz force | passes |

Variance reduction is unbiased **by construction** and test-pinned as such against a
roulette-free run; the validation gates pass with it active.

## What is not gated, and why

### The depth-dose criterion is 5 %/3 mm, not 2 %/2 mm

This is the single most important limitation on this page.

2 %/2 mm was measured against the available EGSnrc benchmark and is **not reachable** —
and the limiter is the benchmark, not the cross-section data. The reference file lacks
its EGSnrc transport parameters (ECUT/PCUT, Rayleigh on/off, brems model), its exact
cylinder geometry, and its source normalization.

The evidence that this is a benchmark problem rather than a data problem: the tabulated
backend barely differs from the analytic one on this gate — the analytic photon *total*
was already NIST-calibrated, so a more accurate channel split moves the depth-dose shape
very little — and *widening* the lateral phantom toward the infinite-field limit makes
the deep-tail residual **worse**, which shows the lateral-integrated pencil beam
overestimating the benchmark's finite-field, 6 mm-tube scoring at depth.

A genuine 2 %/2 mm gate needs a fully specified benchmark. Do not loosen the 5 %/3 mm
gate, and do not expect a different data layer to close the gap.

### Correlated columns are statistically dependent

Under the shipped default, per-column Dij sigmas combined in quadrature
(`variance @ weights**2`) give a **lower bound** on a plan's noise, not an estimate of
it. Shared streams make corresponding histories of neighbouring beamlets translates of
each other, so their deposits in one voxel are positively correlated; that covariance
inflates the variance of a sum exactly as it deflates the variance of a difference, and
the quadrature cannot see it. Measured against the seed-to-seed spread of the plan dose
(`examples/dij_plan_sigma_demo.py`, 6 MeV, water, uniform weights), the true plan variance
exceeds the quadrature by a factor of 1.02 at 2 cm beamlets, 1.07 at 1 cm and 1.4 at
0.5 cm. The same quadrature from an *independent* Dij (`correlated=False`) is exact at
every pitch and matches the batch sigma of a direct forward run. `variance_csc()` exports
per-column variance and warns on a correlated Dij; the reference engine pins both
statements in `tests/dij/test_dij_correlated.py`.

Those factors are **per voxel**. Do not apply them to a region aggregate (a mean dose,
an integral dose, a DVH point). Summing over voxels cancels each voxel's independent
noise but not the noise every correlated column shares, so the aggregate keeps roughly
the noise of one beamlet's histories. At equal total histories, a target mean's
variance was 6 / 24 / 100 times that from an independent Dij at 2 / 1 / 0.5 cm, and the
body integral's 13 / 48 / 230 times. The photon TG-119 plan showed the same tenfold
spread in the target mean. Fields computed in separate `run_dij` calls with one seed
are coupled the same way (docs/decisions.md, "Correlated sampling and region
aggregates"; pinned in `TestRegionAggregateVariance`).

This is a correctness trap rather than an inaccuracy: the individual numbers are right,
and the numerically identical quadrature means something different in each mode. For a
region mean or integral the exact route is the region tallies: `run_dij(...,
region_masks={...})` and `DijResult.region_dose(region, weights)`, a sigma from the
batch spread with every covariance in it, in either mode (pinned against the
seed-to-seed spread on both engines in `tests/dij/test_dij_region_tally.py` and
`test_dij_region_tally_warp.py`). DVH points are not linear in the columns and are not
covered.

### The truncation gates hold for one plan at one history count

The default's gate is `tests/dij/test_dij_truncation_dvh.py`: a plan whose tail has
converged, where 1e-3 removes 1.7 % of the target mean and 44 % of an out-of-field
OAR's mean and the 1e-4 default 0.08 % and 2.8 %. The hard rule at 1e-3 is also
gated on the nine-beamlet plan of `tests/dij/test_dij_warp.py` at 24000 histories per
beamlet, in the region above 10 % of the maximum. Neither generalizes: the dose the hard
rule removes **grows with the histories per beamlet**. At 1e-3, on a TG-119 arc the
body keeps 0.992 / 0.979 / 0.947 / 0.894 of its untruncated dose and the target 0.997 /
0.992 / 0.980 / 0.962 at 20k / 40k / 80k / 160k histories per beamlet; a 400-beamlet
10 x 10 cm field in water keeps 0.937 of its plan dose at 80k, and 0.983 above half the
maximum (`examples/dij_truncation_demo.py`; at the 1e-4 default 0.991 and 0.9994). A
many-beamlet plan at planning statistics is therefore biased at 1e-3 in the high-dose
region too, by more than the 0.5 % the gate allows. Measured on a TG-119 plan at realistic
statistics (1e5 to 5e5 histories per 5 mm beamlet), 1e-3 removes 3 to 8 % of the
target dose and the 1e-4 default at most 0.24 %, rising to about 0.5 % above 1e6; the
1e-4 default still removes a few percent in the 1-10 % band, growing with the
histories (docs/decisions.md, "Photon Dij truncation on a clinical plan").

The opt-in `truncation_mode="stochastic"` is unbiased by construction for non-negative
scores (both modes drop negative entries) and gated as such
(column sums and ROI mean doses against the untruncated matrix with the exact roulette
variance, on both engines; DVH percentiles within the roulette's deterministic reach in
the high-dose region). It carries a per-voxel noise that does not fall with the
histories and exceeds the Monte Carlo sigma below a few percent of the maximum at
planning statistics, so its low-dose DVH percentiles are not gated. The default mode
remains the hard rule; AGENTS.md section 8 records both sides.

### Soft-spectrum columns are not gated against the analytic backend

Below ~1 MeV the analytic cross-section layer is an explicitly few-percent
parameterization (Klein-Nishina without binding, a crude photoelectric power law, no
Rayleigh). Use the tabulated backend where the soft spectrum matters.

### Magnetic-field dose is gated against one published benchmark

The physical gates below use **uniform fields**. Nearest and trilinear map lookups
are tested on host and device, but nonuniform-field dose is not independently
validated. The field is sampled once per electron substep, with no limiter at a
field-map cell boundary or on its gradient. A covering map can therefore still be
under-resolved: a coarse transport voxel can skip a localized nonzero field region
when the substep starts in a zero-field region. Refine the transport grid and check
step-size convergence before using nonuniform maps for dose calculations.

The Lorentz step is pinned against the analytic helix, against the reference engine
with the field on (including the tabulated spectral thorax at 1.5 T) and by the Fano
test in a field down to air density, and since 2026-10-18 against one published
benchmark: the exit-side electron return effect of Raaijmakers et al. (2008, PMB 53,
909) as a function of field strength (`tests/validation/test_ere_field_strength.py`).
In the 2026-10-18 measurement on their phantom and field the central-axis dose excess in the last 0.5 mm of water is
0.42 / 0.63 / 0.50 / 0.29 of the field-free dmax at 0.2 / 0.75 / 1.5 / 3 T against
their 40 / 52 / 42 / 25 %, with their field-strength ratios reproduced to a few per
cent, the lateral 20 % shift 15 / 7.5 / 2.5 mm against 17.5 / 9.5 / 4 mm, and the
build-up depth 14.8 / 12.2 mm at 0.75 / 1.5 T against 15 / 12 mm. Two things in that
comparison deserve a note. The effect is as large at low field as at 1.5 T for a broad
beam, with the maximum at 0.75 T, exactly as they report: everything below a few MeV
turns round whatever the radius, and what a weaker field changes is *where* it lands —
one gyration diameter to the Lorentz side, centimetres at 0.2-0.35 T, millimetres at
1.5 T — so the lateral skew of an exit profile is wider at the weaker field, not
narrower. In that historical measurement, the 3 T build-up depth (12 mm here,
7 mm in the paper) was the only quantity outside the stated tolerance;
3 T is outside the MR-linac range and it is not gated.

**Calibration, 2026-12-11:** both exterior-air paths pass the revised
build-up gate on A+B and unchanged baseline physics, without using a retry.
The gate checks a rising curve at 10 mm and a falling curve at 14 mm,
preserving the paper's 12 +/- 2 mm bounds. It uses Gaussian-weighted local
cubic derivatives with 2 mm bandwidth in the central 6 cm of this broad
water field. Forty million histories per field and attempt are split into
ten independent batches, retaining depth covariance. The five-bin smoothed
raw peaks still check that the magnetic field makes build-up shallower.
No uncertainty allowance widens the physical bounds. The wider region
has a slightly lower absolute dose level (0.37 +/- 0.08% of D_max in the
1.5 T peak region); it does not replace the exit-dose or lateral-shift
scoring regions.

The registered two-attempt calibration estimates a 0.64% effective
false-alarm rate for its specified waveforms; this is not uniform throughout
the allowed depth interval. An injected 13 mm peak rejects 9.35% after
both attempts. Detection exceeds 95% for the measured nominal 4-5 mm shifts, but
is weaker near the bounds, especially on the shallower side. A changed
mean curve, geometry or scoring setup needs recalibration.
The [calibration record](decisions.md#magnetic-build-up-gate-calibration-2026-12-11)
gives the complete power curve, covariance checks and prescribed-seed results.

The original 2026-12-10 failures remain in the
[integration record](decisions.md#clinical-screening-gs-integration-2026-12-10):
A+B's central-1-cm argmax was 14.25 mm, outside the strict 2 mm limit;
baseline gave 13.25 mm and passed. A 100-seed diagnostic measured
3.70/3.55 mm spread and 51/54 absolute-depth violations on baseline/A+B.
Both mean profiles peak at 12.25 mm; the peak-region dose change is
unresolved (+0.0015 +/- 0.0145% of D_max). Those observations motivated
the separate calibration; they did not waive or erase the failed runs.

Still missing: Raaijmakers' film phantoms (PMMA-air-PMMA, 0.6 and 1.3 T), the
water-lung-water interface excursions of Ahmad et al. and Li et al. at 1.5 T, and
EGSnrc's EEMF slab example; TOPAS/EGSnrc runs of the example geometry would still be
welcome as an independent-code check.

Two standing caveats. Outside the transport grid there is no field, so an MR-linac
setup must extend the grid with air voxels to the phase-space plane. And at a
**thousandfold** density contrast (water / air) the field-free engine satisfies Fano
only to about 2-3 % at the shipped GS fraction 0.20, and only for a *thin* gap: measured
2026-10-20 with the chunk-invariant source, gap-to-wall dose per mass 0.9706 +- 0.0031
at 0.5 MeV and 0.9785 +- 0.0019 at 1 MeV for a 0.2 cm gap (ECUT 0.05 as the test
instrument), while a 2 cm gap is within 0.4 % at every contrast (the 2026-10-18
numbers quoted in docs/decisions.md, 0.978-0.983, were taken at the same shipped
fraction; an earlier draft labelled it 0.05, which is the *Gaussian* hinge's default).
Shortening the substep removes it: 0.987 at 0.10, within 1 % at 0.03 and 0.02. That
residual is step-size convergence of the
random hinge at an interface (docs/decisions.md records the boundary handling it replaced,
which read 2.9x at air contrast and +8 % at a hundredfold, and the Warp energy-loss round
trip that read 0.855 in air under a field at a tight gyration cap); it sits
in the last millimetre before an air face, where the electron return effect peaks, so
the ERE *magnitude* there carries a few per cent while the sign, the lateral push and the
downstream re-build-up do not. The validation tier gates the field's own contribution at
1 % separately from this field-free residual, and pins the convergence at 0.03.

### At VHEE the Fano gates test the stepping, and they find the hinge's thin-gap residual

`tests/validation/test_fano_vhee.py` gates 50 and 200 MeV electrons in a water phantom with
a 2 cm gap at a tenth and a thousandth of the density, field-free, on the `"auto"` path.
What that establishes: the condensed-history stepping at VHEE energies (substep length,
hinge, chord split, face crossing, the high-energy restricted radiative loss) conserves
dose per unit mass across a density interface to about 1 % at a tenth of the density and
1.5 % at air density with the shipped substep fraction. The residual shrinks toward zero
with the substep fraction, so it is convergence, not a bias. It does mean that at VHEE
energies a light cavity of *any* clinical thickness (sinus, airway, lung) is in the
thin-gap regime that at 1 MeV only a 0.2 cm gap reaches. Expect about -1 % (a tenth of
water's density) to -1.5 % (air) dose per mass in the light medium at 50 to 200 MeV,
growing with energy (-0.4 / -0.7 % at 10 MeV). The numbers and the scans are in
`docs/decisions.md`.

What it does not establish:

- **Exactness with photons transported.** Bremsstrahlung photons never reach equilibrium
  in a finite phantom. The tight gates therefore raise PCUT to the source energy, which
  creates no photon. The full-physics gate carries a geometric residual of about 0.3 %
  that a control run cannot remove, so its gate is looser. The photon side of the
  high-energy models (Bethe-Heitler emission and pair sharing, Bhabha, annihilation in
  flight) is covered only by that looser gate.
- **A magnetic field.** VHEE in an MR-linac is not a use case; no field case is run.
- **Other materials.** Fano needs one atomic composition, so bone, lung tissue and air as
  materials (rather than as water at low density) are not covered.
- **Anything a benchmark measures.** Depth dose, lateral spread, absolute dose per
  monitor unit and the air gap outside the grid are untested here. Electron-beam results
  stay uncertified (AGENTS.md section 8); what has been compared is in the next section.

### Electron pencil beams against TOPAS

Depth doses of electron pencil beams were compared with TOPAS (OpenTOPAS 4.3, Geant4 11.4.2,
option 4) at 6, 15 and 150 MeV in water, and at 15 and 150 MeV with a cortical bone or a lung
slab. Energy deposited within 19.5 cm of the axis, in 2.5 mm voxels, summed over depth
windows of 0.5 to 10 cm:

- **With the same density-effect parameters in both codes**, every window of all seven cases
  agrees within 0.5 %, and R50 within 0.2 mm at 6 and 15 MeV.
- **With each code's own parameters**, pyRadMC deposits 5.8 % less in a lung slab at
  0.26 g/cm³ and up to 1.5 % less in bone. The codes apply the density effect differently:
  pyRadMC at the tissue's reference density, Geant4 at the bulk density
  ([decision record](decisions.md#density-effect-at-reference-density-slab-check-against-topas-2026-12-22)).

A second comparison covers the width of VHEE pencil beams in water at 100, 150 and 200 MeV,
from 4 to 70 cm depth, with a million TOPAS histories per energy. The radii holding 50 % and
90 % of the energy are 0.988 to 1.011 of TOPAS's. In 1 cm steps the depth dose agrees within
1.0 % of the local dose and 0.5 % of the maximum. Within 5 mm of the axis the dose, in 10 cm
steps, is within 2 %: up to 1.5 % low from 10 to 40 cm at 150 and 200 MeV, up to 2 % high at
the end of the range at 100 and 150 MeV. In the first 10 cm, more than 5 cm from the axis,
where 0.4 % of the energy goes, it is 6 to 10 % low
([decision record](decisions.md#the-2bs-photon-angle-2026-12-24)).

The low dose near the axis comes from the choice of scattering model in TOPAS, which changes
at 100 MeV. With the model it uses below 100 MeV, TOPAS agrees with pyRadMC within 0.3 % from
10 to 40 cm, with a standard error of 0.1 to 0.4 %. pyRadMC uses the same kind of model, so
this does not show which one is right. Against that model the radius holding 90 % of the
energy is up to 2.7 % small in the first 20 cm. The low dose far from the axis is there with
either model and is not explained
([decision record](decisions.md#vhee-pencils-against-topas-with-goudsmit-saunderson-at-full-depth-2026-12-25)).

Only the 15 MeV water depth dose is a test in the validation tier
(`tests/validation/test_electron_depth_dose_topas.py`). Not compared: beam widths behind bone
or lung, broad or clinical fields, plans, and any measurement.

### The `bethe-heitler` bremsstrahlung model is benchmarked against one code

`"auto"` selects this model at every energy. Its internal checks cover its sampling
against its own cross-section, its radiated energy against the radiative stopping power
(the same as `thin-target`), reference against Warp, energy books, and the Fano gates.
The external one is TOPAS (Geant4 option 4), for electron pencils in water:

- At 15 MeV the depth dose agrees within 0.2 % per depth window and 0.1 mm in R50
  (`tests/validation/test_electron_depth_dose_topas.py`). `thin-target` misses by up to
  1.6 % and 0.6 mm.
- At 6 MeV R50 reads 0.07 mm short with it and 0.03 mm long with `thin-target`.
- At the end of the falloff at 15 MeV it is 2 % low where the dose is 20 % of its
  maximum and 12 % low at 5 %.

It has not been compared with measured depth doses.

### The pair and positron models are benchmarked against one code

`"auto"` selects `pair="bethe-heitler"` and `positron="bhabha-in-flight"` at every energy.
Against TOPAS (Geant4 option 4), for photon pencils in water:

- At 18 MeV every depth window from 0 to 30 cm agrees within 0.6 %. The simple pair and
  positron leave the build-up 1.6 to 1.8 % low
  (`tests/validation/test_photon_depth_dose_topas.py`).
- At 6 MeV every window agrees within 0.5 %. The simple ones agree within 0.3 % beyond
  1 cm and are 1.4 % low in the first centimetre.
- Each model alone is further off at 18 MeV than the two together.

10 and 15 MeV were not compared. The comparison tests the two together; it does not say
which part of either model matters. Established internally: each sampler against its differential cross-section on the host and, compiled,
in float32 on both devices; in the reference loop the pair rate against the cross-section
ratio, the sharing and angles against the model, the delta-ray rate and spectrum against
Bhabha, the fraction annihilating in flight against the path integral of its
cross-section, and the positron's rest mass booked once however it ends; reference
against Warp for the positron model with a measured null and energy-conserving mutants;
energy books for all eight model combinations on every target. Not established:
agreement with measurement or with EGSnrc at any energy.

Two limits of the internal evidence, stated plainly. The cross-backend dose comparison
has no power against an error in the pair *sharing* (its dosimetric signature is 1.4 %
of the maximum dose in the build-up of an 18 MeV beam), and does not resolve the
electron's collision data in place of the positron's on the device; both are covered
below the dose level, by the compiled-sampler and table tests. And the Fano gates start
0.5 and 1 MeV electrons, which make no pairs and no positrons, so they say nothing about
either model; a positron Fano cavity was run instead (`docs/decisions.md`).

### Photonuclear and electronuclear interactions are not modelled

A photon interacts only with an atom's electrons and its Coulomb field, and an electron
only electromagnetically. For clinical photon beams this is the convention of
condensed-history codes. For VHEE beams it is an estimate, not a measurement: the dose
these reactions carry is below about 0.1 % of the total in tissue. Oxygen's
photonuclear cross-section is at most about 0.5 b MeV integrated up to the pion
threshold, against about 0.5 b of atomic cross-section per water molecule, so 0.5 to
1 % of the interacting photon energy over a 100 to 200 MeV bremsstrahlung spectrum.
About half of each event's energy leaves as binding energy and neutrons, and photons
carry on the order of a tenth of the dose. Electronuclear reactions are about 4 % of
that again. Neutron dose outside the field is not computed. See AGENTS.md section 8.

### Absolute CPU variance-reduction cost is unmeasured

The development machine's power state drifts by several times, so only interleaved-median
*ratios* are trustworthy on it. GPU cost is neutral — a warp retires with its longest
thread. Absolute CPU efficiency figures await stable-power hardware.

## Reproducibility

- Results are bit-reproducible **per device**, for a given seed. RNG streams are pure
  functions of `(seed, history)`, so batching and scheduling cannot change a result.
- Results are **never** bit-identical across CPU and GPU. Atomic float accumulation is
  non-associative. Compare statistically or not at all.
- Dij scheduling — beamlet grouping, chunking, batch merging, multi-device sharding — is
  bit-inert. Over a *mixed* device set (e.g. CUDA plus CPU), which device computes which
  column is timing-dependent, so pass a single device where strict run-to-run
  reproducibility matters.
- Every result carries a `RunProvenance` record naming the version, backend, device,
  seed, cutoffs, scattering model and cross-section source.

## Running the tiers yourself

```bash
pytest                 # fast tiers: unit, physics, integration, dij
pytest -m ""           # every tier, adding validation and perf
pytest -m validation   # the validation tier alone
```

The validation tier needs the EPICS libraries; see [cross-section data](data.md). It also
runs weekly in CI, which is what keeps the pinned library digests honest.
