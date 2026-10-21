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
across its 0.256-10 MeV shape gap and sits 1.1-1.3x the closed form at 1-6 MeV).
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
both land together as the new default, with a test showing the dosimetric effect.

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

## Aperture gradients (prototype), 2026-10-21

Branch `aperture-gradient-prototype`; `pyradmc/geometry/aperture_gradient.py`,
`examples/aperture_gradient_demo.py`. The question: can a Monte Carlo gradient of the dose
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
