# Changelog

All notable changes to pyRadMC are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

Because this is a dose engine, one extra rule applies: **any change that can move a
computed dose is listed under `Changed` or `Fixed` even when it is an improvement**, with
the measured size of the effect where one was taken. A user re-running last month's plan
must be able to find out from this file whether the numbers should have moved.

## [Unreleased]

No cutoff or tolerance changes. The photon Dij truncation default changes from 1e-3 to
1e-4 (`Changed`), which moves every photon Dij computed with the default. An explicit
zero field remains byte-identical to no field on each target. The hinge boundary and
Warp loss fixes below also affect runs without a field, so results are not
byte-identical to the previous release; the Warp RNG fix below changes every Warp
result bit-wise, statistically unchanged. The clinical GS construction change below also
moves dose on both backends. The carried discrete-event flight (`Fixed`) changes the
random stream of every electron and positron on both backends. The thin-target emission
over the walked path (`Fixed`) moves every thin-target electron dose; it leaves the
stream of every substep that walks its plan untouched. The spin factor in the
tabulated GS shape (`Fixed`) moves every electron dose on the tabulated (EPICS) set;
the analytic set is bit-identical. Hinge chords across matching voxels (`Added`) are
on by default for electron and positron runs at or below 30 MeV without a magnetic
field (`Changed`): those default doses move; photon, VHEE and field runs do not.
The Bethe-Heitler bremsstrahlung default (`Changed`) moves every electron and photon dose
at or below 30 MeV on both backends. The detailed pair and positron models as the default
(`Changed`) move every photon dose at or below 30 MeV whose beam makes pairs, and every
dose with positrons, on both backends. Warp's handling of an unset primary kind (`Fixed`)
moves Warp electron runs of host-sampled sources that leave the kind unset (they were
photon beams); Warp photon runs, Warp Dijs and the reference are bit-identical.

### Added

- **A warning when electrons scatter in a material heavier than iron on the EPICS set
  (maintainer decision, 2026-12-26).** In practice the registry's `TUNGSTEN` and
  `TUNGSTEN_ALLOY` as voxels or air-gap material; collimator parts are not voxels. The
  angular shape used does not hold there: against EEDL at 10 MeV it is within 9 % to 90
  degrees up to iron, but about 20 % too low at 45 degrees and half at 90 degrees for
  tungsten. The mean scattering strength is right. Doses are unchanged, and photon runs warn
  too, because their electrons use the same tables. `SPIN_FACTOR_MAX_Z` holds the limit.

- **`examples/vhee_dij_demo.py`**: a four-beam VHEE spot plan, from compact, masked influence
  matrices to optimized weights and dose-volume histograms. The user guide's VHEE section
  gives matrix sizes at the current truncation default, and the validation page states what
  has been compared with TOPAS for electron beams.

- **`run_dij(voxel_mask=..., storage="compact")` on both engines, and on
  `run_dij_device`, for a smaller matrix.** `voxel_mask` stores only the voxels inside a
  boolean mask, bit-identical to those rows of the full matrix; `storage="compact"` stores
  12 bytes an entry instead of 24 (int32 index, float32 dose and sigma). Together they
  shrink the matrix 3.3 to 4 times on a thorax CT at no cost in run time. Both are recorded
  on the result. Off by default; default output is bit-identical.

- **A rule to keep a hinge chord uncut at a voxel face into a matching voxel
  (maintainer decisions 2026-12-18 and 2026-12-19; on by default for clinical
  electron runs since 2026-12-21, see `Changed`).** The random
  hinge sets its deflection for the planned substep, and a chord cut at a face walks
  less than that plan. On a regular lattice the cut is systematic: in water at the
  default step fraction a zero-width pencil on a voxel corner reads 0.918 / 0.896 of a
  run with no faces just past R50 at 6 MeV on 2.5 / 5 mm voxels (R50 -0.39 /
  -0.52 mm), 0.978 / 0.963 at 15 MeV (-0.28 / -0.50 mm); a pencil on a centre and a
  beam uniform over a cell 0.958 to 0.991 (R50 -0.09 to -0.26 mm). With the new
  `matching_voxel_tolerance` a float `>= 0` (`run`, `run_dij`, `run_dij_device`, both
  engines, in the provenance), a chord walks on into every voxel of the substep's
  material whose density is within that relative tolerance and is cut at the first
  face whose next voxel does not match or that leaves the grid; its loss is split at
  each face crossed. At tolerance 0 (exact identity, no approximation) the same runs
  read 0.996 to 0.999 (6 MeV) and 1.005 to 1.007 (15 MeV), R50 within 0.03 mm, the same
  for every beam position; the remainder is the step-size convergence of the face
  cap. The rest stands: the substep cap at the face, a non-matching face cuts as
  before, the air region and exterior air are unchanged, and under a field the same
  rule takes the first chord's cut. On a CT-like grid of noisy densities no face
  matches at tolerance 0 and the old residual remains; a tolerance above 0 removes it
  at the cost of charging a continued chord at a density up to that fraction off
  (scan in docs/decisions.md, "Chords across matching voxels"). Fano at a density step
  just inside and outside a tolerance of 0.05: gap over wall within 0.0011. `None` is
  the rule off and bit-identical to the code before (dose, sigma and energy totals;
  CUDA, CPU, reference backend); a negative tolerance is refused. On Warp the rule is
  a kernel of its own, so a run with the rule off runs at 0.98 to 1.01 of the code
  before. With the rule on, CUDA, against that code (interleaved, three
  rounds): 2.18 (6 MeV electrons, 2.5 mm), 2.2 to 2.3 (15 MeV), 2.0 (6 MeV photons)
  and 1.45 to 1.48 (200 MeV electrons) times the run time without a field, 2.25 to
  2.46 in a 1.5 T field. On by default since 2026-12-21 for clinical electron runs
  (`Changed`). Pinned in
  `tests/unit/test_matching_voxels.py`, `tests/integration/test_matching_voxel_lattice.py`
  (the lattice residual on both loops, Warp against the reference, and the rule's
  identity without a matching neighbour) and
  `tests/validation/test_fano_magnetic.py`.
- **Region tallies: an exact sigma for a plan's region mean or integral, in either
  sampling mode.** `run_dij(..., region_masks={name: mask})` (reference engine, Warp
  `run_dij` and `run_dij_device`) keeps every column's per-batch dose summed over each
  boolean region on the scoring grid (`DijResult.region_tallies`, a `RegionTally` of
  `(n_beamlets, n_batches)` per region, in the Dij's units), and
  `DijResult.region_dose(region, weights)` returns the plan's region mean (or sum) and
  its sigma from the batch spread, the cross-column covariance of a correlated Dij
  included. Batches draw disjoint streams, so they are independent realizations (pinned).
  The tally is the untruncated dose; the stored matrix differs from it by the
  truncation. Linear aggregates only, not DVH points. Without masks nothing extra runs
  and no dose moves (CUDA default path 0.99 of before, interleaved); with one to five
  regions a run costs 1 to 3 % more. Pinned in `tests/dij/test_dij_region_tally.py` and
  `test_dij_region_tally_warp.py` (the sigma against the seed spread in both modes,
  ref against Warp); demonstrated in `examples/dij_region_sigma_demo.py`; recorded in
  docs/decisions.md ("Region tallies").
- **The plan-uncertainty caveat of a correlated Dij now covers region aggregates
  (documentation and a test; no dose moves).** The documented shortfall of the
  `variance_csc() @ w**2` quadrature (1.02 / 1.07 / 1.4 in variance at 2 / 1 / 0.5 cm
  beamlets) is per voxel. A mean dose, an integral dose or a DVH point from a correlated
  Dij is far noisier, because every column replays the same histories and the shared
  noise does not average out over voxels. 6 MeV in water, at equal total histories:
  the target mean's variance was 6 / 24 / 100 times that from an independent Dij, the
  body integral's 13 / 48 / 230 times. Propagated with independent voxels, the
  quadrature under-reports the target mean's sigma 5 / 10 / 22 times. Four 6 MV fields
  computed with one seed are coupled the same way. The correlation's benefit is in
  comparisons between beamlets, whose variance falls to 0.05 to 0.1 of independent; a
  plan difference after a weight change is not quieter. Recorded in docs/decisions.md
  ("Correlated sampling and region aggregates") and AGENTS.md section 8, stated in the
  `DijResult` and `variance_csc` docstrings and in `examples/dij_plan_sigma_demo.py`.
  Pinned in `tests/dij/test_dij_correlated.py::TestRegionAggregateVariance`.
- **Pre-declared retries for calibrated statistical tests, and a block Hotelling
  oracle (tests only; no dose moves).** `tests/conftest.py` gains `calibrated_retry`,
  `run_calibrated` and `RetryPlan`: a test whose per-run false-alarm rate was measured
  gets a fixed number of attempts at seeds `SEED + 104729 k` declared in advance, fails
  only if all fail, and reports every retry as a `StatisticalRetryWarning` (maintainer
  decision 2026-12-09; rules in AGENTS.md 2.4, which sanctions it as the one way to buy
  a lower false-alarm rate). And `hotelling_unequal_covariance` /
  `assert_hotelling_consistent_batched`, a two-sample Hotelling T^2 on batch samples
  with the Krishnamoorthy-Yu F law, for quantities that share histories. The Warp
  against reference comparison of the bath's electron field now compares eight voxel
  blocks with it over 64 independent batches a side and is no longer an xfail:
  measured per-run false-alarm rate 1.13 % (420-seed scan and resampling), four
  attempts (1.6e-8), per-run power 96 % for +2 % on the upstream layer, 71 % for +1 %
  everywhere; +24 s in the fast tier (docs/decisions.md, "Calibrated retries, and the
  bath compared by blocks").
- **The air gap transported with full physics: `air_gap="transport"`.** With an
  `AirGap`, photons, electrons and positrons are transported through the air box with
  the voxels' physics, in a homogeneous medium that is never voxelized: a particle
  leaving the grid is followed until it comes back or leaves the box, secondaries made
  in the air are transported, and energy left in the air is booked as escaped. Both
  engines; on Warp the model is compiled into photon and electron kernels of its own
  (`wp.static`), and the default kernels' generated CUDA is unchanged apart from dead
  compile-time constants. Named approximations (`pyradmc.transport.electron`): the air
  is field-free, and a substep there is capped by `AirGap.max_substep` (default
  `AIR_SUBSTEP_MAX_CM`, 5 cm) and the
  region's surface instead of voxel faces. Pinned: a box on the grid equals no air gap
  (bit for bit on the reference; to float32 rounding between the two Warp kernels);
  books close; a water box around a small water grid gives the dose of water voxels
  (batched chi-squared; at substep fraction 0.05 in the validation tier, where the
  step-size effect between the two drops below 0.15 %); the lateral variance and mean
  energy of a 15 MeV pencil after 50 cm of air are the Fermi-Eyges and CSDA values;
  reference against Warp agrees on CPU and CUDA. New pure geometry in
  `pyradmc.geometry.air_gap`: `air_region_distance`, `air_region_face_axis`,
  `box_exit_distance`, `box_exit_axis`, `slab_entry_axis`, `AirGap.contains`.

- **The air between nozzle and patient, without voxels: `AirGap` and
  `PhysicsOptions(air_gap=...)`.** An `AirGap` (a box of air containing the grid, given to
  either engine at construction) makes the space outside the grid air instead of vacuum.
  The new `air_gap` process says how it is crossed. `"analytic"` moves a charged particle
  that starts in the air to the grid surface in one sampled step: Fermi-Eyges offsets and
  slopes per plane at the scattering power of the path's mid energy, and the CSDA energy
  loss, with the loss booked as escaped. Its approximations are named in
  `pyradmc.physics.air`: Gaussian scattering at one energy, no straggling, no secondaries
  made in the air, photons crossing as vacuum, and one-way crossing. `"vacuum"` ignores the
  air. `"auto"` resolves to `"vacuum"` without an air gap, and to `"analytic"` with one
  for both `run` and `run_dij`; a transported crossing (option A) will take `run`'s `"auto"`.
  Pinned: the crossing's Fermi-Eyges moments and CSDA energy against the source; an air
  gap pinned to `"vacuum"` is bit-identical to none on the reference engine, Warp CPU and
  CUDA; books close; a one-spot Dij equals the run with the crossing; reference against
  Warp agrees by the batched chi-squared. **No result without an `AirGap` moves.** The
  physics summary of every run now names `air_gap=vacuum`.

- **Electron beams in the influence matrix, and electron spot sources.** Both engines'
  `run_dij` used to start every beamlet primary as a photon. They now transport the
  kind each primary carries. `BeamletSource.particle_kinds` declares the kinds (`None`,
  the default, means photons), and `"auto"` physics and the energy ceiling are resolved
  from it as in `run`. On Warp, pre-sampled electrons and positrons seed the electron
  queue, a source positron's rest mass is booked, and a `warp_beamlet_sampler` (whose
  signature has no kind) is refused for a source that declares anything but photons.
  New sources in `pyradmc.geometry.electron_spot`: `GaussianElectronSpotBeamletSource`
  (Gaussian position, parallel) and `EmittanceElectronSpotBeamletSource` (BiGaussian
  width, divergence and correlation per axis), each with an open-field single-spot
  sibling. Pinned: a one-spot electron Dij column equals the open-field run bit for bit
  on the reference engine, Warp CPU and Warp CUDA, and reference against Warp agrees
  per column by the batched chi-squared. **Photon Dij results are unchanged**: an
  undeclared source makes exactly the photon-queue call it always made. Electron beams
  are not certified yet (AGENTS.md section 8).

- **Stochastic Dij truncation: `run_dij(..., truncation_mode="stochastic")`.** An opt-in
  second treatment of the entries below `truncation * column_max`, on the reference
  engine and on both Warp paths (`run_dij`, `run_dij_device`). The default hard cut
  removes a dose that grows with the histories per beamlet (TG-119 arc, body kept 0.992
  / 0.979 / 0.947 / 0.894 and target 0.997 / 0.992 / 0.980 / 0.962 at 20k / 40k / 80k /
  160k; a 400-beamlet water field keeps 0.937 of its plan dose at 80k). The stochastic
  mode plays Russian roulette on the tail instead (Thieke et al., Med. Phys. 29 (2002)
  676, doi:10.1118/1.1469633): an entry of mean `m` below the threshold `t` is kept with
  probability `m / t` and stored as `t`, with sigma `sqrt(s^2 t / m + t (t - m))`, so
  every column sum and plan dose of non-negative scores is unbiased at every history
  count (both modes drop negative entries, as before); a survivor's sigma is its
  variance in expectation over the draw, not a per-entry standard error. Its cost is a
  per-voxel noise that does not fall with the histories: on that field at 80k it
  exceeds the Monte Carlo sigma below about 3 % of the plan maximum, and the matrix
  keeps 1.5 to 3.1 times the entries of the hard cut (5k to 80k histories). The draw is keyed on
  `(seed ^ DIJ_ROULETTE_SALT, global beamlet, voxel)`, so the result is bit-reproducible
  for a seed and inert to grouping, chunking, batch lanes and sharding on one device;
  two calls with the same seed share their draws column by column, as they share their
  transport streams; reference and Warp draw independently and agree statistically.
  `DijResult.truncation_mode` and `DeviceDijResult.truncation_mode` record the mode.
  **The default is unchanged (`"hard"` at 1e-3) and byte-identical to before** on the
  reference engine, Warp CPU and Warp CUDA; `examples/dij_truncation_demo.py` shows
  both sides, and AGENTS.md section 8 records them.

- **Bethe-Heitler pair sharing and a Bhabha / in-flight-annihilation positron:
  `PhysicsOptions(pair="bethe-heitler", positron="bhabha-in-flight")`.** A second model
  for each of the two remaining processes, on both engines. `pair="bethe-heitler"`
  samples the electron/positron energy sharing from the screened Bethe-Heitler
  cross-section (uniform below 2 MeV) and each lepton's direction from the leading-order
  angular law, on the unchanged pair cross-section. `positron="bhabha-in-flight"` gives
  positrons their own restricted collision stopping power and range, Bhabha delta rays,
  and two-photon annihilation in flight. Both are optional: `"auto"` selects them for
  sources above `HIGH_ENERGY_PHYSICS_THRESHOLD_MEV` (30 MeV, still provisional) and
  keeps `uniform-split` and `moller-at-rest` at or below it, so **no result of a run up
  to 30 MeV moves**: fixed-seed dose, sigma, energy books and Dij are byte-identical to
  before on the reference backend, Warp CPU and Warp CUDA, including a source that
  starts positrons, dose to water, a uniform magnetic field and exterior-air stepping.
  **A run above 30 MeV on `"auto"` does change** (it now runs all three detailed
  models). Chosen explicitly below the threshold the models move a dose: for 18 MeV
  photons in water the pair model raises the build-up by up to 1.4 % of the maximum
  dose, and the positron model lowers the dose at every depth by 0.8 to 1.1 % of the
  maximum (0.8 % and 0.16 % at 6 MeV); see `examples/pair_positron_model_demo.py` and
  `docs/decisions.md`, which lists what each model still approximates.

  A source that itself emits positrons needs, under `bhabha-in-flight`, cross-section
  data up to 0.77 MeV above its maximum energy (an annihilation photon can be that much
  harder than the positron); the engines build their tables to that ceiling and refuse
  the run if the data ends below it (`pyradmc.physics_options.run_energy_ceiling`). A
  `CompositeSource` that mixes such a source with a beam counts as one: the kinds a run
  starts come from `Source.primary_kinds`, which resolves the engine's `primary_kind`
  per component.

  **Performance: none lost on the default path.** The Warp photon kernel is now
  compiled per pair model and the electron kernel per (bremsstrahlung, positron) pair;
  default wall time against the previous kernels on CUDA is 0.99 for 12 MeV electrons
  and for 6 and 18 MeV photons (interleaved, sd 0.002 to 0.005), where it stood
  before these models. The first run that selects a model compiles its kernel, once per
  device.

- **Screened Bethe-Heitler bremsstrahlung: `PhysicsOptions(bremsstrahlung="bethe-heitler")`.**
  A second bremsstrahlung model on both engines: photon energies from the screened
  Bethe-Heitler cross-section, emission at an angle of order 1/γ, photons above PCUT
  sampled as a discrete channel alongside Møller; normalized to the same radiative
  stopping power as `thin-target`. `"auto"` selects it for sources above
  `HIGH_ENERGY_PHYSICS_THRESHOLD_MEV` (30 MeV, still provisional) and keeps `thin-target`
  at or below it, so **no result of a run up to 30 MeV moves**: fixed-seed dose, sigma,
  energy books and Dij are byte-identical to before on the reference backend, Warp CPU
  and Warp CUDA, field-free, in a uniform magnetic field and with exterior-air stepping.
  **A run above 30 MeV on `"auto"` does change**, and needs cross-section data that
  reaches there: a tabulated compile with a higher `--e-max` (the analytic source ends
  at 20 MeV and refuses). On water compiled to 250 MeV the depth of half-maximum dose of
  a 40 MeV electron beam moves 2.83 ± 0.07 mm shallower. The models also differ below
  the threshold when chosen explicitly (R50 −0.10 mm at 6 MeV, −1.03 mm at 20 MeV;
  18 MeV photon depth dose +0.6 % of maximum); see
  `examples/bremsstrahlung_model_demo.py` and `docs/decisions.md`, which also lists the
  model's approximations.

  **Performance: none lost on the default path.** The Warp electron kernel is compiled
  once per bremsstrahlung model instead of branching at run time; thin-target wall time
  against the previous kernel on CUDA is 0.99 (interleaved, sd 0.001 to 0.004), where a
  run-time branch measured 1.07 to 1.08. The first run that selects `bethe-heitler`
  compiles its kernel, once per device.

- **Selectable physics models, per process: `physics="auto"` or `PhysicsOptions`.** Both
  engines' `run` and `run_dij`, and the Warp engine's `run_dij_device`, take a
  `physics` argument naming a model for
  bremsstrahlung, pair production and positron handling. `"auto"`, the default and the
  certified path, is resolved once per run from the source's maximum energy and primary
  kinds (`pyradmc.physics_options.resolve_physics`); the resolved models are logged at
  INFO with the reason and recorded in `RunProvenance.physics`, and the provenance
  summary string gains a `physics=[...]` token. The selector itself was introduced with
  one model per process (`thin-target`, `uniform-split`, `moller-at-rest`), so on its own:
  **no physics, numerics or dose moves** — fixed-seed dose, sigma, energy books and Dij are
  byte-identical before and after on the reference backend, Warp CPU and Warp CUDA,
  field-free, in a uniform magnetic field and with exterior-air stepping.
  `HIGH_ENERGY_PHYSICS_THRESHOLD_MEV` (30 MeV, provisional) is where `"auto"` switches
  to high-energy models (see the two entries above). Sources gain an optional
  `particle_kinds` declaration, which the phase-space sources fill in. This replaces the
  rule that physics is never a per-run option (AGENTS.md 2.10).

- **Cross-section sources declare an energy domain, enforced fail-closed.**
  `CrossSectionSource.energy_max` is the analytic source's 20 MeV calibration top or the
  tabulated source's compiled grid top. Both engines' `run` and `run_dij` refuse a
  source whose `max_energy` exceeds it, before any transport. `build_tables` refuses an
  `e_max` above it. The restricted-range lookup raises above it instead of clamping to
  64 MeV. Previously such a run silently used clamped or extrapolated data. Does not move
  any dose inside the domain.

- **Tabulated tables can be compiled above 30 MeV without moving a node below it.**
  `compile_materials`/`--e-max` grids take their spacing from the 30 MeV reference span
  and append nodes above it (`pyradmc.data.grids.extendable_log_grid`). A 60 MeV water
  compile holds every node and value of the 30 MeV compile bit for bit (validation tier).
  The default 30 MeV grids are unchanged. An `e_max` below 30 MeV now still compiles to
  30 MeV instead of shrinking the grid. The restricted-range and CSDA-range grids
  extend the same way.

- **A device-resident Dij on the Warp engine.** `WarpEngine.run_dij_device` takes
  `run_dij`'s arguments and returns a `DeviceDijResult` (`pyradmc.backends.warp.dij`) whose
  CSC arrays stay on the computing device as Warp arrays: no readback of the compacted
  blocks and no host assembly, for a consumer that keeps the matrix on the GPU. Its
  `to_host()` is bit-identical to `run_dij` on the same device (test-pinned: lattice and
  segmented fan, with and without truncation, correlated and independent, cpu and cuda).
  One device only; Warp-only, since the reference engine has no device.
  `examples/device_dij_demo.py`. Does not move any dose.

- **Exterior-air stepping under a uniform field, on by default, with a warning.** Under a
  uniform non-zero field the engines replace the gyration cap with exact helix chords and a
  safety distance in air connected to the grid boundary and at least 0.25 cm from anything
  else, deriving `ExteriorAirMap.from_grid(grid)` themselves. **This moves dose** in any such
  run compared with the previous behaviour, which `exterior_air=None` keeps: on a tabulated
  6 MV body in 3 cm of air, shell within 0.06 +- 0.05 % and body within 0.003 +- 0.018 %, for
  wall x0.64 at 0.35 T, x0.48 at 1.5 T along the body, x0.30 at 1.5 T across it, x0.38 to
  x0.45 at 6 cm. On air-density Fano cavities the ratio shifts by up to +0.75 % in the worst
  case tested, cause not established; default-on with that open is a maintainer decision
  (docs/decisions.md). Dose in exterior air voxels is not comparable voxel by voxel, because a
  long step's deposit is not spatially resolved. Each engine that uses the path warns once, at
  construction. Field-free, zero-field and non-uniform-field runs build no map and are byte
  identical to `exterior_air=None`. See AGENTS.md section 8.

- **Cheaper head pre-solve setup.** The attenuation curves the collimator pre-solve
  and `CollimatedSource` read through `CrossSectionSource` are memoised per source object
  (`pyradmc.geometry.mucache`; `mucache.clear()` drops them), and `presolve_head_device`
  keeps the device uploads of its tables and stack. A setup-dominated pre-solve drops from
  5.1 to 1.05 ms; the exit phase space is bit-identical on cpu and cuda. A
  `CrossSectionSource` must now not change its answers after construction. `MLC` leaf
  fields are stored as tuples of floats, and a numpy-scalar device density is coerced to
  a Python float (a numpy `float32` density used to build float32 tables).

- **All segments of one collimated fan in one engine launch.**
  `pyradmc.geometry.segments.SegmentedFanSource` makes each collimator setting of a
  `SpectralBeamSource` fan a beamlet: `run_dij` returns one dose column per segment
  (the Dij of a segmented plan), and its `plan(weights)` view (`SegmentedPlanSource`)
  returns the MU-mixed plan dose from one `run` — `sum_s (w_s / W) column_s` per
  history, to be scaled by `total_weight` `W`. Physics is the head pre-solve's
  `mode="attenuation"` without an air column (narrow-beam transmission; no head
  scatter, contaminant electrons or air attenuation). Settings are per-segment jaw-edge
  and leaf-tip arrays over one template stack (`with_settings` for an optimizer's
  per-iteration update, no `MLC` objects built). The Warp engine generates the exact
  types in-kernel; subclasses keep host pre-sampling. Measured on a laptop RTX 4070,
  10 segments x 400k histories: 6.0x (Dij) and 7.0x (plan) faster than ten
  attenuation pre-solves plus runs. Demonstrated by `examples/segmented_fan_demo.py`.
  New Warp module `pyradmc.backends.warp.segments`.

- **Every control point of an arc in one engine launch.** `SegmentedFanSource` also
  takes one `SpectralBeamSource` fan and one `BeamFrame` per segment
  (`SegmentedFanSource(fans, template, xs, frames=..., tips_neg=..., ...)`, or
  `from_stacks(fans, stacks, xs)` with each stack's own frame), so the control points of
  a VMAT arc — each at its own gantry angle — are the columns of one `run_dij` and the
  MU-mixed arc dose is one `run` of `plan(weights)`. Per segment the frame must sit on its
  fan's focal point with the field downstream and the fan's aperture axes equal to the
  frame's `u`/`v`; all fans must share one spectrum; violations are refused naming the
  segment. `with_settings` keeps the fans and frames. New accessors `fans`, `frames`,
  `spectrum`; `fan` raises for distinct fans. Correlated columns replay the same
  uniforms through each segment's own fan. Generated in-kernel for the exact types (a
  subclassed source or any subclassed fan keeps the host route). The single-fan path is
  bit-identical on cpu and cuda (345 saved seeded outputs). Measured on a laptop RTX
  4070, 36 control points x 100k histories: one plan run 3.8-4.0x and one `run_dij`
  1.8-1.9x faster than one plan run per angle (180 points: 3.8-4.4x, 2.2-2.3x).
  Demonstrated by `examples/segmented_arc_demo.py`. Internal: the segment generator
  kernels take the fan from `SegmentArrays` (new `origin`, `rotation`, `fan` fields)
  instead of scalar arguments.

- **Aperture importance sampling of segments (opt-in).**
  `SegmentedFanSource(..., aperture_sampling=delta, aperture_margin=m)` (also
  `from_stacks`, kept by `with_settings`) draws each segment's in-aperture point from
  the defensive mixture `delta * uniform(field) + (1 - delta) * uniform(opening)` and
  multiplies the weight by the likelihood ratio, so every Dij column and the plan view
  are unchanged in expectation while their noise drops (untruncated: a truncated Dij's
  low-dose tail moves with the noise, about 1 % below 2 % of the maximum at the default
  threshold). The opening is each leaf row's
  tips widened by `m` (default: the rounded tip's partial-chord band
  `R - sqrt(R^2 - (H/2)^2)`; closed pairs included), cut by the jaws. One scalar
  sampler, `pyradmc.geometry.fan.fan_primary_aperture` (five uniforms), serves `emit`,
  the plan view and both Warp generators; the host batch is its pinned NumPy twin. The default (`None`) is
  bit-identical to before on host, reference, Warp cpu and cuda (164 saved seeded
  outputs). Measured on 6 MV through tungsten, equal histories, laptop RTX 4070:
  efficiency gain 27 / 12 / 3.6 for 1 x 1 / 2 x 2 / 5 x 5 cm segments of a 10 x 10 cm
  fan with tracking jaws, 5.1 / 4.2 / 2.5 without jaws; wall time per history
  unchanged. New accessors `aperture_sampling`, `aperture_margins`, `aperture_table`,
  `aperture_bands`, `aperture_fraction`, `aperture_region()`, `proposal_density()`.
  Requires exact `SpectralBeamSource` fans aligned with their frames, and `delta` in
  `[2**-10, 1)`: a smaller share raises `ValueError`, since the Warp generators draw
  the component with a 24-bit uniform and would realize it only to within `2**-24`,
  biasing the blocked region's dose (weighted `1 / delta`). Demonstrated by
  `examples/aperture_sampling_demo.py`; record in docs/decisions.md.

- **Monte Carlo dose gradients with respect to leaf tips and jaw edges.**
  `pyradmc.geometry.aperture_gradient`. Under attenuation-only collimation an edge
  coordinate enters a history only through its primary's weight, so
  `dD/dx = E[dT/dx K]` and every estimator is an ordinary `Source`: no transport change.
  `FanEdgeDerivativeSource` is the one an optimizer uses: a divergent
  `SpectralBeamSource` fan through focused leaf sides and straight or focused jaws, rays
  importance-sampled along the edge and weighted by their exact per-ray `dT/dx`. Against
  the common-random-number finite difference of the segmented-fan forward model (6 MV,
  tungsten, electrons on, 13 edges of both signs, the demo objective's adjoint) chi2
  10.4/13 (p = 0.66). The parallel-beam `EdgeDerivativeSource` (monoenergetic,
  unfocused devices only) samples rays from `|dT/dx|` itself: against the oracle at
  2 MeV through tungsten, chi2/ndf 1.20 (tip) and 1.02 (jaw), at 76x and 130x the
  oracle's efficiency. Shipped beside it as
  measurement instruments: the oracle (`RayFiniteDifferenceSource`), the Warp-taped
  pathwise derivative (`PathwiseDerivativeSource`, `pyradmc.backends.warp.aperture_ad`),
  which returns exactly zero at a straight jaw face (chi2/ndf 658), and the bixel and
  profile-aware chain rules (`BixelChainRuleSource`, `ProfileChainRuleSource`): a
  Dij-based aperture optimization gets leaf gradients right in the penumbra only with
  about 1 mm bixels *and* profile-derived bixel weights. Chord edge derivatives
  `jaw_edge_derivative` and `mlc_tip_edge_derivative`, and `mlc_leaf_path_length`, are
  new in `pyradmc.geometry.collimation`. Not covered: leaf scatter (the first-Compton
  pre-solve). Demonstrated by `examples/aperture_gradient_demo.py` and
  `examples/aperture_gradient_consistency.py`; docs/decisions.md, "Aperture gradients"
  and "DAO gradient consistency". Does not move any dose.

- **Beamlet contraction without a Dij.** `run_beamlet_contraction(source, voxel_weights,
  ...)` on both engines returns `g_j = sum_v a_v D_vj` per beamlet with a batch sigma
  (`ContractionResult`, `pyradmc.scoring.contraction`): an optimizer's `D^T a` with
  `a = dL/dD`, from exactly `run_dij`'s histories and mapping but with no dense dose
  map, truncation or compaction, so signed columns (a closing edge) are summed as they
  are. Warp reduces in a fixed float64 order, bit-reproducible on a device, and also
  takes `voxel_weights` as a `wp.float64` array already on a device
  (`pyradmc.backends.warp.dij.device_voxel_weights`), validated there and bit-identical
  to passing the same values from NumPy (test-pinned). It takes every option of `run_dij`
  that changes a history (`physics` and `matching_voxel_tolerance` among them, test-pinned).
  Does not move any dose.

- **Every leaf and jaw edge of a segmented fan or arc as one gradient source.**
  `pyradmc.geometry.segment_edges.SegmentedEdgeSource` lists every edge of a
  `SegmentedFanSource` — one fan, or the control points of an arc with a fan and frame
  each — as beamlets, segment-major, and builds their device columns with array
  arithmetic instead of one object per edge. The columns are equal in float64 to the
  per-edge `FanEdgeDerivativeSource` records, and the contraction is bit-identical
  either way on cpu and cuda (test-pinned). The Warp engine generates the exact types
  in-kernel (`pyradmc.backends.warp.aperture`); a subclass keeps the host route.
  Measured on a laptop RTX 4070, 400 edges at 2 000 histories each: building the edges
  82-102 ms -> 0.37-0.44 ms, one gradient step 126-151 ms -> 23.4-24.6 ms; 15 000 edges
  build and upload in about 6 ms of host time. `SegmentedFanSource` gains a `cross_sections`
  accessor. Edges ignore `aperture_sampling`. docs/decisions.md, "Vectorized edge
  sets" and "Arc edge sets". Does not move any dose.

- **First-order dose steps of a segmented fan.**
  `pyradmc.geometry.segment_edge_steps.SegmentedEdgeStepSource` estimates
  `D_s(x + d) - D_s(x)` for a small move `d` of the edges from their edge estimators,
  so an optimizer can carry its segment doses instead of re-simulating the plan each
  iteration; its histories follow the area the edges swept. Two non-negative columns
  per segment (opening and closing edges), so the Dij's compaction loses nothing.
  Generated in-kernel on Warp. Jaw moves are not in the step, and there is no refresh
  policy. On a TG-119 direct-aperture study, carried steps at 300k / 100k / 30k
  histories per column scored 5200 / 5222 / 5250 at 1.55 / 0.75 / 0.40 s per forward,
  against 5320 re-simulating at 2.9 s; docs/decisions.md, "First-order dose steps of a
  segmented fan". Does not move any dose.

- **Monte Carlo direct aperture optimization examples.**
  `examples/aperture_gradient_fan_dao.py`: projected Adam on the 400 leaf tips and 10 MU
  weights of a 6 MV fan, forward and gradient both on the GPU, 68 ms per iteration on a
  laptop RTX 4070 (forward 43 ms, edge contraction 20 ms). `examples/vmat_arc_dao.py`: a
  36-angle arc, one aperture per angle, two engine launches per iteration, a leaf-speed
  projection and a growing history schedule (47 % lower true loss at equal wall time
  than a 1/sqrt(k) step at a fixed 100k histories per angle).
  `examples/aperture_gradient_feasibility.py`: how many histories per edge a gradient
  needs on the parallel-beam estimator (300 per edge already give a cosine of 0.998 to a
  high-statistics reference). docs/decisions.md, "DAO iteration at 0.1 s", "VMAT arc
  demonstrator" and "Stochastic optimization of the arc". These three need a CUDA
  device and the EPICS libraries.

- Charged-particle transport in a **static magnetic field** (MR-linac dose).
  `pyradmc.MagneticField` — uniform, one vector per transport voxel, or a trilinear
  vector map on its own rectilinear grid, in tesla and the engine frame — is handed to
  `ReferenceEngine` and `WarpEngine` at construction as world data (never a run option);
  a gridded map must cover the transport grid. Both engines bend every electron and
  positron by the Lorentz force: each hinge chord is taken along its midpoint direction
  (half rotation about B, drift, half rotation) with the gyroradius at the chord's
  mid-energy, and a gyration-angle cap of 0.2 rad per substep
  (`LORENTZ_STEP_ANGLE_MAX`, accuracy-defining) keeps the chords on the arc. Photons are
  unaffected; `RunProvenance.magnetic_field` records the field. New physics primitives
  in `pyradmc.physics.lorentz` and the constant `pyradmc.MEV_C_PER_TESLA_CM`. Pinned by
  the gyroradius and handedness of a single electron, cross-backend chi-squared with the
  field on, Dij scheduling invariance with the field on, the electron return effect in a
  water / low-density / water slab, and the Fano test in a field (validation tier).
  Demonstrated by `examples/magnetic_field_demo.py`. Outside the transport grid there is
  no field (AGENTS.md section 8).
- **First literature gate for magnetic-field dose**
  (`tests/validation/test_ere_field_strength.py`): the exit-side electron return effect
  of Raaijmakers et al. 2008 (PMB 53, 909) at 0.75, 1.5 and 3 T — dose excess within
  30 %, field-strength ordering, lateral shift within 4 mm, build-up depth at 1.5 T
  within 2 mm. Measured: excess 0.42 / 0.63 / 0.50 / 0.29 of dmax at 0.2 / 0.75 / 1.5 /
  3 T against the paper's 0.40 / 0.52 / 0.42 / 0.25.
- `examples/dij_plan_sigma_demo.py`: plan-dose uncertainty from the Dij, three ways —
  quadrature of the column variances from an independent Dij, the same from a correlated
  Dij, and a direct forward simulation — against the seed-to-seed spread of the plan
  dose, at 2, 1 and 0.5 cm beamlet pitch. The quadrature is exact for independent columns
  and equals the direct run's batch sigma; for correlated columns (the shipped default)
  it under-reports the plan variance by a measured 1.02 / 1.07 / 1.4 at those pitches,
  because the positive cross-column covariance is not carried. Pinned on the reference
  engine in `tests/dij/test_dij_correlated.py`.
- `WarpEngine.release_device_memory()`: drops every device array the engine keeps
  between calls (see Changed), on every device; host-side table caches are kept.
  Results are unaffected.

- **A compiled table that does not reach a run is widened at launch.** When a run's
  energy ceiling lies above a tabulated source's top, `run`, `run_dij` and
  `run_dij_device` on both engines run on the same table compiled wider instead of
  refusing. So a 30 MeV table serves a 50 or 250 MeV electron beam. Compiled files now
  carry their build recipe: strategy, cuts, node rule, `e_max`, materials, the EPICS
  files' SHA-256, dtype, format version and compiling build. The optional manifest key
  leaves the format at version 2. The new top is the ceiling rounded up to 100, 300 or
  1000 MeV, and nothing is widened above 1 GeV. The widened table is compiled once into
  `~/.cache/pyradmc/tables` (`PYRADMC_TABLE_CACHE_DIR`), keyed by the digest of its
  full recipe, written atomically and never rewritten. Before it is used, it is checked
  to repeat the original's nodes and values bit for bit. A run never downloads. Missing
  or corrupt libraries raise `TableExtensionError` with the fetch command, and a cache
  hit needs no library. The user's source is not modified, and the widening is recorded
  in the new `RunProvenance.cross_section_extension` and logged at INFO. A table
  without a recipe (compiled before this release) is not widened: its energy-domain
  error now names the `--e-max` to recompile with. **No result the table covers moves.**
- **`python -m pyradmc.data.tabulated.build --fetch-only`** downloads and verifies the
  EPICS libraries without compiling; it is the command a launch names when it must widen
  a table and the libraries are absent. `PYRADMC_EPDL_PATH` and `PYRADMC_EEDL_PATH`,
  which the validation tier already read, now also tell the build tool and a launch
  where the library files are.
- **Fano cavity gates at VHEE energies** (`tests/validation/test_fano_vhee.py`, CUDA).
  50 and 200 MeV electrons, 2 cm gaps at a tenth of water density and at air density,
  phantoms one CSDA range thick, field-free, `"auto"` physics, gated on the mean of
  five seeds. Photon-free gates (PCUT at the source energy: radiative loss deposited
  along the track, a per-mass process, so Fano holds exactly) at the shipped substep
  fraction and at 0.02, and a full-physics gate against a full-density control. They
  measure the hinge's step-size residual at an interface at -0.8 to -1.5 %, converging
  toward zero with the fraction; no engine change. A 4 s smoke in the fast tier.

### Fixed

- A CUDA run on more than one worker thread (`concurrent_batches` above 1, or several
  `devices`) could hang for ever, without an error, at its first launches. Warp's first
  lookup of a kernel writes to a table it does not lock (seen in Warp 1.16.0), and two
  threads could collide there. The Warp engine now looks up every kernel on the calling
  thread before the workers start; this also covers the kernels of custom samplers and
  of the Dij air-gap models, which a worker used to build or load itself, and those of
  the in-kernel aperture edges. No dose changes.

- **Warp scatters electrons in a transported air gap with air's own table (Warp only,
  2026-12-26).** With `air_gap="transport"` the Goudsmit-Saunderson grid held the voxel
  materials alone, so air outside a phantom without air read another material's table. The
  first moment was right, the shape was not: with the EPICS set, the angles over 5 cm of air
  were at most 0.1 % too small above 3 MeV next to water, lung or adipose tissue, 0.4 % next
  to cortical bone, and off by about 1 % at 1 MeV and below. Runs whose voxels include air,
  the analytic crossing (the Dij default), vacuum and the reference are unchanged. A run
  with transported air builds one more table block, once per energy window.
- **The spin factor's scattering tables no longer depend on the SciPy version (2026-12-25).**
  They used `scipy.special.itj0y0`, which returns values of order 1e10 in SciPy 1.13 to 1.16
  above an argument of 20. That is every installation on Python 3.10, and newer ones with an
  older SciPy: electron scattering tables on the EPICS set came out wrong, at clinical and VHEE
  energies, announced only by an overflow warning. The integral is now computed in pyRadMC, within 3e-14. With SciPy 1.17 or
  later the tables change by less than 1e-12. Cached spin grids are rebuilt once (82 s for
  water), so that none built with an affected SciPy is reused.
- **Warp transported a host-sampled primary with an unset kind as a photon whatever
  `primary_kind` said (Warp only; moves Warp electron runs of the affected sources;
  photon runs, Dijs and the reference unchanged).** A primary whose `Primary.kind` is
  `None` takes the engine's `primary_kind` in a forward run (`Source.particle_kinds`),
  and the reference does so per primary. Warp did only for the exact in-kernel
  `PencilBeamSource` and `ParallelBeamSource`: every host-sampled source wrote an
  unset kind into the upload column as IAEA code 1, so under `primary_kind="electron"`
  it was transported as a photon, and its physics, energy ceiling and matching-voxel
  `"auto"` were resolved from photons. Affected: subclasses of the two mono beams,
  user `Source`s on the default `sample_batch`, a `CompositeSource` with such a
  component, the collimation and transmission-mask wrappers around them, and the
  spectral, Gaussian-spot, primary-fluence and segmented-plan sources (whose `emit`
  leaves the kind unset, so the reference makes them electrons in an electron run;
  the exact spectral, masked-spectral and segmented-plan types were generated
  in-kernel as photons). A 6 MeV electron pencil through a do-nothing
  `PencilBeamSource` subclass (Warp CPU, 4000 histories) read mean dose depth 3.48 cm
  and dose sum 133 against the reference's 1.32 cm and 1461; it now reads 1.31 cm and
  1463, as the exact `PencilBeamSource` does. The upload column now carries **code 0
  for an unset kind** ("the engine decides"): a forward run turns it into its
  `primary_kind`, a Dij and the head pre-solves, which have no `primary_kind`, into a
  photon (`pyradmc.geometry.source.resolve_unset_kinds`). Explicit kinds keep 1/2/3,
  so a user sampler that writes 1 still gets a photon; every built-in sampler writes
  0 where its `emit` leaves the kind unset. `primary_kind` is validated on every Warp
  route, and the photon-only spectral and segmented generators serve photon runs
  only (an electron run of those exact types is host-sampled, and so is one of a user
  source with a `warp_sampler` that does not declare its `particle_kinds`). Phase spaces, the
  electron spot sources and other sources that set the kind are unchanged. Photon
  runs on the host route and Dijs are bit-identical on Warp CPU and CUDA, dose,
  sigma and energy books (docs/decisions.md, "An unset primary kind on Warp").

- **The tabulated set's multiple-scattering shape carries EEDL's spin factor (moves
  every electron dose on the tabulated set; both backends; analytic set
  bit-identical).** EEDL's elastic distribution is screened Rutherford times the
  McKinley-Feshbach factor, which removes large angles only; the Goudsmit-Saunderson
  tables kept the spin-free shape and were scaled to EEDL's lower moment, which
  narrowed the core too. The tables are now built with the factor
  (`CrossSectionSource.elastic_spin_factor`, one law per material composition), the
  scattering power unchanged. Thin-foil theta_1/e (Ross et al. 2008) widened by 2.4
  to 2.8 % and now sits within 0.4 % of the analytic set's (Be 13 MeV -6.1 to -3.5 %
  of the measurement, C 20 MeV -8.4 to -6.2 %). Pencil beams against TOPAS (R50
  shift): 6 MeV +0.17 to +0.04 mm and 15 MeV +0.76 to +0.53 mm on a big voxel, 6 MeV
  -0.08 to -0.17 mm and 15 MeV +0.39 to +0.37 mm on 2.5 mm voxels; the last 5 mm
  beyond R50 at 6 MeV went from 1.025 to 1.000 of TOPAS on the big voxel and from
  0.981 to 0.956 on 2.5 mm voxels (the open voxel-lattice residual). A first
  tabulated run builds and caches one GS grid per distinct material present
  (20 MeV window, 16 workers: 82 s for water against 37 s spin-free; 22 MB per
  law). Warm CUDA wall time is unchanged on one material and 2.7 % longer on
  water/bone/lung slabs. Recorded in docs/decisions.md ("Spin factor in the
  tabulated GS shape"); stated approximation in AGENTS.md section 8.

- **A thin-target photon is emitted in proportion to the path its substep walks
  (moves every thin-target electron dose; both backends).** The emission probability
  is linear in the path, but it was decided for the planned substep. When a voxel face
  cut the hinge's second chord, the substep emitted for path it never walked. When a
  field cut the first chord, the substep emitted nothing. A zero-width 200 MeV pencil
  on a voxel edge emitted 1.35 times the photons of its walked path in the first
  centimetre. Whole tracks under default physics: an edge pencil emitted 8 % too many
  photons at 15 MeV on 1 cm voxels and at 6 MeV on 2.5 mm, and a centre pencil 1.5 and
  3 %. Its bremsstrahlung tail read 1.14 (15 MeV) and 1.19 (6 MeV) of a lattice-free
  run. Both loops now compare the substep's one emission uniform against the
  probability times walked over planned path (`walked_emission_probability`). The
  second chord's face is probed before the decision, and the field's cut first chord
  decides on its own path. Uncut substeps decide exactly as before. After the fix the 15 MeV tail on the
  edge reads 1.006(38). The edge falloff at 5.5 to 7.5 cm moves from 0.922 to 0.944
  of the lattice-free run; on a centre pencil it moves under 0.5 %. Under a field the
  scheme is exact to second order in the per-substep emission probability, the order
  of the existing one-photon-per-substep approximation. CUDA default path: 1.5 to
  5 % slower for thin-target electrons and photon beams, unchanged under
  Bethe-Heitler. Not fixed: the hinge
  deflection is still set for the planned substep, and the falloff on mm voxels at the
  default step fraction still reads low, on a voxel centre too (0.92 to 0.93 at 6 MeV
  and 2.5 mm; AGENTS.md section 8). Pinned in
  `tests/integration/test_thin_target_emission.py` (Wald's identity on the reference
  loop; Warp against the reference on escaped energy). Recorded in docs/decisions.md
  ("Thin-target emission over the walked path").
- **A discrete electron or positron event is no longer lost when the hinge's
  second chord meets a voxel face (moves every electron dose; changes the random
  stream on both backends).** An interaction-limited substep is cut at a face when its
  second chord meets one, and the pending event was then dropped and a fresh flight
  drawn. The cut depends on the flight through the hinge position, so the events per
  walked length fell below the cross-section for a particle moving along a face.
  A zero-width pencil on a voxel edge under 1 cm voxels had 0.89 to 0.90 of the
  expected Moller events over its first 3 cm at 15 to 200 MeV. Above 50 MeV the
  Bethe-Heitler photons were short by the same amount. The energy deposited in the
  first centimetre was 0.961 of the same pencil on a voxel centre at both 15 and
  200 MeV. The number of mean free paths left is now carried across substeps
  (`sample_mean_free_paths`): drawn once per event and spent by the cross-section
  times the walked length on every substep, cut or not, field, air gap and exterior air
  included. This is the same scheme in the reference loop and the Warp kernel, and it
  covers Moller, Bhabha, Bethe-Heitler and in-flight annihilation. Expected over
  observed events are now 0.993 to 1.009 on the edge (Wald's identity, 1 sigma 0.8 %).
  At 200 MeV the edge/centre ratio per centimetre is within 0.2 % over 10 cm
  (Warp CUDA, 200k histories). For a particle that does not travel along a face the
  scheme was already unbiased within 1 %, so dose there moves by a realization. The
  CUDA default path costs the same, 0.996 to 1.003 of before. Not fixed: at 15 MeV the
  edge pencil now reads 0.93 / 0.92 of the centre in the falloff at 7 / 8 cm. The hinge
  deflection and the thin-target emission are both set for a chord that a face then
  cuts. Recorded in docs/decisions.md ("Discrete events across a cut substep").
- **Sub-voxel deposit pieces are laid at the requested spacing from the step start,
  as documented (moves dose within a voxel when `deposit_resolution_cm` is set).**
  A half-step was split into `ceil(length / resolution)` *equal* pieces, shorter
  than the resolution and anchored at both ends. Half-steps start and end on voxel
  faces, so against bins aligned with the faces the pieces sat at a fixed phase and
  the midpoint rule left a standing ripple at the voxel period: the bins touching a
  face low, mid-voxel bins high. On a 200 MeV pencil under 1 cm voxels, scored in
  1 mm bins at the suggested 0.05 cm, the face bins read 0.968 and the profile
  4.6 % peak-to-trough against a 0.01 cm filing of the same histories. Pieces now run at
  exactly the resolution from the start and the last takes the remainder
  (`substep_piece_bounds`, shared by the reference loop and the Warp kernel), so a
  piece from a face never straddles a bin the resolution divides: 0.11 % at 200 MeV.
  What stays is the part an inclined step adds, which falls with the resolution:
  over 0.025 cm bins under 0.25 cm voxels, at the suggested 0.0125 cm, 6 / 15 MeV
  go from 2.4 / 3.9 % to 1.6 / 1.4 %, and at 0.005 cm to 0.6 / 0.5 % (paired against
  0.0025 cm). Energy is still only moved within a voxel (voxel totals, the books
  and the random stream are unchanged), and the default `None` path, one midpoint
  deposit, is byte-identical. Recorded in docs/decisions.md ("Voxel-lattice
  artefacts under coarse transport voxels").
- **Clinical electron ranges on the EPICS tables: the scattering power between EEDL's
  angular nodes.** EEDL tabulates the elastic angular shape at 0.256 MeV and next at
  10 MeV. Interpolating <1-mu> log-log across that gap made the tabulated water
  scattering power 1.10-1.27x the analytic value at 1-6 MeV, while EEDL itself is
  0.94-0.95x at both nodes. Between nodes the moment now follows screened Rutherford
  scaled to EEDL at the nodes (stated approximation). Water now reads 0.94-0.96 of the
  analytic value from 0.1 to 200 MeV; VHEE values move by -0.4 to -0.7 %, 15 MeV by
  -2.4 %. Broad-beam R50 against EGS4 went from 0.947 / 0.955 to 1.020 / 1.013 at
  3 / 5 MeV (1.018 / 1.022 at 8 / 10 MeV). A 6 MeV pencil's R50 against TOPAS went from
  -1.2 to +0.2 mm, and its first-centimetre dose from 1.050 to 1.003; at 15 MeV from
  -0.2 to +0.8 mm. **Every electron dose on the EPICS tables moves**, photon-beam
  dose through its secondary electrons by less. Table format version 4: compiled
  version-3 files are rejected; recompile. The R50 gate against EGS4 now also runs
  on the compiled tables (`test_epics_electron_r50_matches_egs4_broad_beam`).
  Recorded in docs/decisions.md ("EEDL's angular gap in the tabulated scattering
  power").
- **VHEE beam width on the EPICS tables: EEDL's forward elastic tail (2026-12-15).**
  EEDL's large-angle elastic data stop at 1 - mu = 1e-6, and the forward part beyond
  was dropped: 24 % of water's transport moment at 100 MeV and 29 % at 200 MeV. VHEE
  pencil beams were about 13-15 % too narrow against TOPAS (r50 0.84-0.90). The tail is
  now added from EEDL's small-angle cross section with a screened-Rutherford shape.
  Water's tabulated scattering power went from 0.87 / 0.74 / 0.70 to 0.96 of the
  analytic value at 20 / 100 / 200 MeV, which moves every electron dose above about
  10 MeV on the EPICS tables. Table format version 3. Recorded in docs/decisions.md
  ("Forward elastic tail in the tabulated scattering power").

- **Magnetic build-up validation uses a calibrated depth bracket.** The old
  central-1-cm peak estimator's spread exceeded its physical 2 mm limit.
  Local derivatives at the unchanged 10/14 mm bounds, measured in the central
  6 cm of the broad water field, retain 40 million histories per field and
  attempt with independent batch covariance. Two predeclared attempts use
  the existing calibrated-retry mechanism. The estimated effective false-alarm
  rate is 0.64% for the calibration waveforms, not uniformly throughout the
  allowed interval; power is high for nominal 4-5 mm shifts and weaker near the bounds.
  Both A+B and baseline pass both exterior-air paths without retries.
  No production physics or tolerance changes. Separate build-up fields add
  validation work; see docs/decisions.md, "Magnetic build-up gate calibration,
  2026-12-11".

- **Clinical GS composition and widest-bin tails.** The default construction
  adopts the measured A+B variant: planar construction for composition nodes
  with Lambda < 300 and theta2 <= 0.03, plus a mean-preserving truncated-Rutherford
  widest-bin law for remaining legacy nodes with a positive tail edge. Original
  VHEE planar nodes and remaining legacy body-bin means are unchanged. At the
  default step fraction, measured electron PDD changes reach 0.413% of D_max
  in water and -0.407% in the bone/lung slab; the 6 MV photon change reaches
  0.050%. At fraction 0.02 the water electron change reaches 0.796%.
  Angular step invariance improves, but dose step dependence does not improve
  uniformly: the step fraction stays 0.20. No cutoff or tolerance changes.
  The row format, sampling arithmetic and Warp Tables layout are unchanged.
  GS cache version 3 rebuilds tables instead of reusing version 2. Electron
  beams remain uncertified; see docs/decisions.md, "Clinical-screening GS
  integration, 2026-12-10".

- **A Warp run can no longer hang on a periodic random stream; every Warp result moves
  by a realization.** The Warp RNG shim drew with `wp.randf`, which stores its permuted
  output as the next state: a stream was the orbit of its seed under a fixed
  permutation of the 2^32 states, and some orbits are short (cycles of 4, 8, 10, 13, 19,
  21, 32, 73, 148 and 206 states up to length 256). A particle seeded on one drew the
  same few uniforms for ever. The 200 MeV full-physics Fano control at seed 1000003
  seeded history 15951234's primary onto the 8-cycle, and its Moller rejection loop
  never accepted: the "VHEE GS hang" (7.5 h at 99 % GPU), on Warp CPU too, and unrelated
  to GS. The shim now draws PCG32: the slot keeps the LCG state (one cycle through all
  2^32 states) and each draw is the top 24 bits of its output permutation, the same
  arithmetic as before. The first draw from a seed is unchanged; every later one
  differs, so **all Warp CPU and CUDA doses change bit-wise** while staying
  statistically the same: deposited energy after minus before, sixteen seeds per
  version on CUDA, -0.0001 +- 0.0167 % (6 MV, water), +0.0034 +- 0.0156 % (6 MV,
  water / bone / lung), -0.0012 +- 0.0015 % (12 MeV electrons, water), -0.0015 +-
  0.0014 % (12 MeV, slab), +0.0015 +- 0.0203 % (200 MeV, water); voxel chi-squared
  consistent. The reference backend is unchanged. The reproducer finishes in 30 s with
  a gap-over-walls ratio of 0.99911. Pinned in `tests/unit/test_warp_rng.py`
  (docs/decisions.md, "A Warp stream of period eight").

- **Warp deposits the entrance of an electron beam, and its path through air, in full.**
  The flattened inverse-range tables (electron and positron) share one range grid, and
  above each material's own top range their nodes held `e_max`; a primary at the table
  top, where every primary of a monoenergetic beam starts, then lost only a fraction of
  its restricted collision loss until its range left that 0.67 % bin. Warp's entrance
  dose read 0.44 and 0.73 of the reference in the first two 2.5 mm water layers at
  200 MeV (a primary-only lower bound it fell to 0.47 of), 0.85 of the first 0.5 mm at
  15 MeV, and a 15 MeV beam lost 0.56 of its restricted loss over its first 45 cm of air.
  Those nodes now continue the row's last chord (`pyradmc.data.tables`), so the lookup
  in that bin is the chord between two exact host values. The reference engine never
  read these tables and is unchanged. **What moves (Warp only; measured on CPU, and the
  host-built tables are what CUDA uploads too):** electron beams, in the first mass path
  of each primary: 2.1 % more of the primary's loss in the first 2.5 mm of water at
  6 MeV, +0.09 to +0.18 % in the first 1 cm voxel layer at 12 MeV, the 200 MeV entrance
  up by a factor 2.3; electron
  Dij columns by up to 0.3 % of their maximum; with an `AirGap` under
  `air_gap="transport"` (15 MeV, 100 cm of air) 0.32 % less energy reaches the water
  and the distal fall-off moves upstream by up to 0.7 % of the maximum; air voxels in
  a grid likewise. **What does not:** photon runs (6 MV, `run` and `run_dij`), the
  analytic air gap after 100 cm of air, 12 MeV positrons under `"bhabha-in-flight"`,
  and every lookup outside a material's top range bin are bit-identical. No `Tables`
  field or kernel changed. docs/decisions.md, "Entrance layers of an electron beam on
  Warp, 2026-12-07"; the strict xfail `test_entrance_layers_agree_at_200_mev` is now a
  passing test.

- **Goudsmit-Saunderson multiple scattering is step-consistent at VHEE energies.** Both
  table builds were wrong below a screening parameter of 2.46e-8 (above about 27 MeV in
  water): the Legendre series cut at 1024 orders was still significant, and its spurious
  tail, normalized to the exact first moment, collapsed the core (200 MeV, `Lambda` 520:
  median scaled deflection 0.0005 against 0.275); below `Lambda` 300 the
  self-convolution lost the single-scattering tail and widened the core (0.340 against
  0.210). Composed over 3 cm of water at 200 MeV, 0.125 cm steps gave 9 % of the
  single-scattering lateral variance. Those nodes are now built in the planar
  (small-angle) form of the exact screened-Rutherford Goudsmit-Saunderson law, and their
  widest bin is sampled from a truncated Rutherford law instead of one atom (grid rows
  carry its parameter; named approximations in `pyradmc.data.goudsmit_saunderson`).
  Steps from 3 cm down to 0.01 cm now give the single-scattering windowed variance
  within about 1 %. **What moves:** every electron dose with electrons above about 25 to
  33 MeV in tissue, i.e. VHEE beams; at the shipped substep fraction, with 2.5 mm voxels
  and 3 x 3 cm spot fields at 100 and 200 MeV (seed-paired, 8 x 1e7 histories), the beam
  core gains dose that the old spurious tail carried away laterally: +0.55 to +0.9 % of
  the maximum in lung, bone and at their interfaces in the slab and the mid-thorax
  field, up to +1.1 to +3.0 % of the maximum on the central axis at depth, and +0.3 to
  +0.7 % at 100 MeV, under 0.1 % at 200 MeV, in the thorax lung field; total deposited
  energy is unchanged within 0.1 %. **In the initial VHEE-only change**, clinical
  nodes and 12 MeV electron / 6 MV photon doses remained byte-identical on each
  target. The later clinical construction change above supersedes that guarantee.
  The VHEE-only change introduced cache version 2; adoption of the clinical fix
  now uses version 3. Superseded
  files are left on disk unread. The validation check of a 100 MeV pencil through 100 cm
  of air no longer holds GS to Fermi-Eyges, which an exact angular law does not follow
  (single scattering itself gives 0.78 to 0.83 of it there): under GS it compares the
  lateral second moment inside two Fermi-Eyges sigmas with explicit single scattering
  run in the test, and the Gaussian hinge keeps the Fermi-Eyges check. docs/decisions.md,
  "Goudsmit-Saunderson tables at VHEE screening, 2026-12-07".

- **`run_dij_device` no longer runs out of device memory part-way through a large
  matrix.** The automatic beamlet group size budgets the dense group maps and the
  queues, not the output, and the device route keeps every group's compacted block on
  the device and then concatenated all three arrays at once: twice the matrix beside the
  resident state. A 400-spot 200 MeV untruncated matrix of 6.0 GB peaked at 15.9 GB with
  group 50 (RTX A6000), and past roughly 19 / 8 / 2 GB of matrix on a 48 / 24 / 8 GB
  card the call failed with an opaque out-of-memory error after spending the transport.
  Now the concatenation builds one array at a time and frees each block's array once
  copied (the matrix plus a third), so that case peaks at 12.4 GB, the transport loop's
  own peak. And the device route books its output after every group against the memory
  free once the transport state is allocated, projecting the matrix from the entries per
  column so far. An auto-sized group shrinks for the groups still to come when the dense
  maps no longer fit beside the projection; a matrix that cannot fit raises a
  `MemoryError` before the next group's transport, naming the projected size and the
  memory and pointing to `run_dij`, a coarser `scoring_grid` or fewer beamlets per call
  (an explicit `beamlet_group_size` is kept, and the message names one that fits).
  `run_dij` is unchanged. **No dose moves**: grouping is bit-inert, and the shrunk run
  is pinned bit-identical to other groupings and chunkings, hard and stochastic, on CPU
  and CUDA; the 6.0 GB matrix hashes identically before and after.

- **A Warp Dij group's dense maps can no longer outgrow their int32 index.** Every
  kernel that touches a beamlet group's dense maps (the deposit offset, the fold, the
  finalize, the column maximum, the truncation sweeps and the compaction cursors)
  indexes `group * n_voxels` entries in int32, and nothing capped that product: past
  2^31 - 1 the index wraps. A VHEE planning grid reaches it (a 2 mm grid of 30 x 30 x
  40 cm has 4.5e6 voxels, so 478 columns pass it; about 51 GB of dense maps, which the
  auto group size takes on a card with more than about 105 GB free, and an explicit
  `beamlet_group_size` on any device with the memory). `run_dij` and `run_dij_device`
  now cap the group so `group * n_voxels` fits, and refuse a scoring grid of more than
  2^31 - 1 voxels. **No dose moves**: grouping is bit-inert (test-pinned, hard and
  stochastic, host and device result), and no group under the limit changes.

- **The Warp default path no longer runs 1.5 to 2 % slower on CUDA than before the air
  gap.** The air-gap model's code had been added to the `Tables` struct every transport
  kernel takes by value; unread, it still cost the electron kernel 1.5 to 2 % (three
  processes per version, interleaved, identical tables; RTX A6000). It now travels
  beside the struct on the host, and the struct's layout is pinned. **No dose moves**:
  outputs are byte-identical on CPU and CUDA.

- **VHEE runs no longer overflow the Warp engine's particle queues on default
  settings.** The queues held a fixed `queue_factor=16` particles per chunk history; a
  200 MeV electron beam queues about 31 at its peak (every primary's delta rays plus
  the electrons of its bremsstrahlung photons, at once), so a default run raised
  `particle queue overflow`. `WarpEngine(queue_factor=None)`, the new default, sizes
  them per run from the energy ceiling and ECUT: 25 % over the peak measured on
  contained showers, never below 16, and never for fewer than 256 histories (16 up to
  about 60 MeV, 25 at 100, 39 at 200, 44 at 250 MeV; ECUT below the default scales it
  up). The auto chunk size is computed with that factor, so a VHEE run may get a
  smaller chunk within the same memory budget; on a 48 GB card it stays at the SM-bound
  size and the queues grow from 2.2 to 5.3 GB at 200 MeV. An explicit integer is used as
  given. **No dose moves**: the capacity is bit-inert (pinned at 6 and 200 MeV against
  explicit factors), and photon beams and clinical electron beams keep the factor and
  chunk size they had. Measurements in `docs/decisions.md`.

- **The analytic air crossing's spot was sqrt(2) too wide.** `sample_fermi_eyges_plane`
  gave each projected plane the whole polar mean square `T L` of the scattering power;
  each plane takes half, `<theta_x^2> = T L / 2`, `<x^2> = T L^3 / 6` (the Fermi-Eyges
  projected moments). A 15 MeV pencil after 100 cm of air: 3.92 cm rms per plane
  before, 2.87 cm now. Only runs with an `AirGap` under `air_gap="analytic"` move; that
  model is unreleased.

- **Water's 20 MeV radiative stopping anchor is ESTAR's 0.4086 MeV cm²/g, not 0.4008.**
  A transcription error, made in the registry and copied into three test reference tables,
  so those tests confirmed the typo instead of catching it. A new test checks every
  registry anchor against an independent ESTAR retrieval
  (`test_registry_low_anchors_are_the_estar_values`). **This moves water doses at all
  energies above 1 MeV.** Through the three-anchor fit, water's radiative stopping changes
  by about −1 % at 2–6 MeV, 0 at 10 MeV, +1.0 % at 15 MeV and +1.95 % at 20 MeV, and moves
  closer to ESTAR everywhere: at 20 MeV from −1.9 % to 0.0 %, at 2 MeV from +6.4 % to
  +5.3 %. That is under 0.05 % of the total stopping power below 8 MeV and +0.32 % at
  20 MeV. The CSDA range moves by under 0.05 % from 6 to 20 MeV. No transport-level dose
  comparison was run: these changes are below what a run of practical length can
  resolve. The other media were already correct to ESTAR's printed digits. Water's
  10 MeV anchor (0.1813 against ESTAR's 0.1814) is unchanged.

- **Radiative stopping power above 20 MeV now follows ESTAR to 1 GeV.** The registry's
  three-anchor log-quadratic (1, 10 and 20 MeV) was extrapolated above 20 MeV. Against
  ESTAR it was +8 % (water) to +32 % (tungsten) high at 200 MeV and up to +110 % at
  1 GeV. Above the fit, `berger_seltzer.radiative_stopping_power` now interpolates
  `S_rad / (E + m c^2)` linearly in `ln E` between per-material ESTAR anchors at 30, 50,
  100, 200, 500 and 1000 MeV (`MaterialData.radiative_high_anchors`), and holds it
  constant above 1 GeV (the complete-screening limit). It is within 0.25 % of ESTAR from
  25 MeV to 1 GeV for every registry medium. Used by the analytic source, the default
  `berger-seltzer` compile and the CSDA range. **This change on its own leaves doses at or
  below 20 MeV bit-identical** (the water anchor fix above does not). Tabulated runs above
  20 MeV move: in the default 30 MeV table's 20–30 MeV band the radiative stopping changes
  by at most 2 % (old fit −2.0 % to +1.6 % against ESTAR, now −0.1 % to 0.0 %).

- **Negative-weight histories keep their electron dose.** Both engines skipped a
  continuous-loss deposit when the *weighted* energy was not positive, and spawned
  bremsstrahlung only for a positive photon weight, so a primary of weight -w
  deposited 0.22 of what +w does at 2 MeV with electrons on (KERMA was exact). The
  guards now decide on the unweighted energy and on a nonzero photon weight, and the
  photon roulette cap compares `abs(w)`. Every positive-weight result is bit-identical
  (147 seeded arrays on ref, Warp cpu and Warp cuda); only runs with negative weights,
  such as derivative estimators, move.
- **Warp Dij batches past 2^31 histories no longer misattribute dose.** One batch's
  block of a beamlet group, `group * n_histories_per_beamlet / n_batches`, indexed its
  histories with an int32 and wrapped silently past 2^31 - 1, scoring late histories
  into other beamlets: total dose conserved, distribution wrong (the high-dose region
  1-3 % high on a 143-segment plan at 32M histories per segment). `run_dij` now caps
  the group so one block fits, which changes no result below the limit (grouping is
  bit-inert), and refuses a beamlet whose own histories exceed it.
- Magnetic field samples are copied into read-only storage, preventing caller-array
  mutations from changing validated fields or invalidating device-map provenance.
  Infinite sample spacing is rejected, and uniform-field provenance retains the full
  precision of its components.
- The Fano test source now assigns six fixed RNG draws to each history, independently
  of chunk size, so changing the device's auto-selected chunk cannot change the gate's
  sampled primaries.
- Reference magnetic-field integration tests run even when the optional Warp backend
  is not installed; only device-dependent cases are skipped.
- **The random hinge no longer carries one voxel's energy loss into a lighter
  neighbour.** A hinge chord that reaches a voxel face now stops on it (its loss scaled
  to the shortened length, a Møller event beyond the face not reached), the chords split
  only the path inside the voxel, and the micron a crossing particle is nudged by is a
  free move along the face normal, charged by the next substep at the *new* voxel's
  density; under a field a chord cut at a face turns by the cut chord's gyration angle.
  Before, the second
  chord could cross a face after the deflection and file a wall substep's loss — and
  range-out terminations — into the neighbour, and the nudge was charged at the old
  density. Reference loop and Warp twin alike. Measured dose effect (Fano cavity, water
  walls, light gap of the same material, isotropic per-mass source, ECUT 0.05 as the test
  instrument, 0.5 MeV, 0.2 cm gap): gap-to-wall dose per mass **2.9 -> 0.98 +- 0.003 at
  air density**, **+7.9 % -> -0.9 % at a hundredth**, -0.6 % -> +0.9 % at a tenth of the
  wall density; a 2 cm gap is within 0.4 % at every contrast, and the thin gap's residual
  halves at a substep fraction of 0.03 and is within 1 % at 0.02 (its remaining 2 % at the
  shipped GS fraction of 0.20 is step-size convergence of the hinge at an interface, gated
  in the validation tier).
  In the electron return effect slab
  (6 MeV, 1.5 T) the air voxels adjacent to water drop about threefold and the water
  side moves under 2 %; homogeneous water moves at the 1e-4 level (deposited energy
  1.7348e6 -> 1.7342e6 MeV, 64^3 open field). Throughput cost on an RTX 4070 (interleaved
  A/B, three rounds, after / before): 0.76 on a 6 MeV open field in 64^3 water, 0.83 on a
  1 mm water grid, 0.90 on a water / air / water slab at 0 T and 0.89 at 1.5 T, 0.85 on the
  tabulated spectral thorax — the face tests and the extra substeps at every crossing.
  Found by the Fano-in-field gate; the hazard
  was recorded in docs/decisions.md as the residual of the interface-spike fix.
- **Warp backend: a substep's continuous energy loss is now exact to the inverse-range
  table at both ends.** The kernel computed ``e - E(R(e) - rho s)`` with range-of-energy
  and energy-of-range tabulated on different grids; their round trip is a fixed ~1e-6 MeV
  error per substep, and with the clamp ``e_end <= e`` a substep whose loss fell below it
  lost nothing. Harmless at 5 % steps, dominant for gyration-capped substeps in air under
  a magnetic field. Measured on the Fano cavity at air density (1 MeV, 1.5 T, 2 cm gap):
  gap-to-wall dose per mass **0.984 -> 1.004 at the shipped 0.2 rad cap, 0.855 -> 1.000
  at a 0.05 rad cap**; field-free 0.9947 -> 0.9995. Every Warp electron step moves at the
  1e-5 relative level, so Warp results are not byte-identical to the previous release;
  the reference engine, which inverts one grid exactly, is unchanged by this item.

### Changed

- **Bremsstrahlung photons leave at the angle of Koch-Motz formula 2BS (2026-12-24); every
  default electron dose moves slightly in its bremsstrahlung tail, on both backends.**
  `bremsstrahlung="bethe-heitler"` used a simpler law that did not depend on the photon
  energy and was too narrow. In 10 x 10 cm fields in water, 6 and 15 MV photon doses do not
  change within 0.05 %, and 6 and 15 MeV electron doses not up to the practical range; the
  tail beyond it moves by up to 2 % of itself, below 0.1 % of the maximum. At 100 to
  200 MeV the dose within 5 mm of a pencil's axis falls by 2 to 3 % at the end of the range,
  where it had been 2 to 4 % above TOPAS. No measurable run time. The random stream of
  every run that radiates changes (docs/decisions.md, "The 2BS photon angle").

- **`run_dij` on Warp holds its matrix once in host memory and hands it over faster.** The
  finished matrix was copied three times on its way out. A 400-spot VHEE field takes 16 to
  18 % less time and peaks at the matrix plus about 1.3 GB instead of at more than twice the
  matrix. Bit-identical output; `run_dij_device` is unchanged.

- **Pairs and positrons use the detailed models at every energy (maintainer decision
  2026-12-23); photon doses at or below 30 MeV move, on both backends.** `physics="auto"`
  took `uniform-split` and `moller-at-rest` there and now takes `pair="bethe-heitler"` and
  `positron="bhabha-in-flight"`, as it already did above. For a 10 x 10 cm field in water
  the largest change is +0.14 % of the maximum dose at 6 MV, +0.31 % at 10 MV and +0.39 %
  at 18 MV, in the first centimetre; at 10 cm depth the dose falls by 0.01 to 0.21 %.
  Against TOPAS the 18 MeV build-up goes from 1.6 % low to 0.5 % low. On CUDA photon runs
  take 4 % (6 MV) to 6 % (15 MV) longer, electron runs and runs in a field no longer. A
  source that emits positrons itself now needs cross-section data 0.77 MeV above its
  maximum energy by default. `PhysicsOptions(pair="uniform-split",
  positron="moller-at-rest")` restores the previous result, a reasonable choice for photon
  beams below about 10 MV (docs/getting-started.md; docs/decisions.md, "The detailed pair
  and positron models at every energy").

- **Bremsstrahlung photons follow the screened Bethe-Heitler spectrum at every energy
  (maintainer decision 2026-12-22); every default electron and photon dose at or below
  30 MeV moves, on both backends.** `physics="auto"` took the 1/k `thin-target` spectrum
  there and now takes `bethe-heitler`, as it already did above. The radiated energy is the
  same. In water, R50 of an electron beam moves shallower by about 0.1 mm at 6 MeV, 0.65 mm
  at 15 MeV and 1.0 mm at 20 MeV; an 18 MeV photon depth dose changes by up to 0.6 % of its
  maximum. Against TOPAS the 15 MeV R50 difference falls from +0.57 to -0.08 mm. GPU run
  time changes by -4 to +3 %; the first run at each beam energy in a process adds 4 to 5 s
  of table setup. `PhysicsOptions(bremsstrahlung="thin-target")` restores the
  previous result (docs/decisions.md, "Bethe-Heitler bremsstrahlung at every energy").

- **The matching-voxel rule is on by default for clinical electron runs (maintainer
  decision 2026-12-21); their default doses move.** `matching_voxel_tolerance` now
  defaults to `"auto"` on `run`, `run_dij` and `run_dij_device` of both engines. It
  resolves to 0.05 (`AUTO_MATCHING_VOXEL_TOLERANCE`) when every primary is an electron
  or a positron, the source's maximum energy is at or below 30 MeV
  (`HIGH_ENERGY_PHYSICS_THRESHOLD_MEV`) and there is no nonzero magnetic field, and to
  `None` (off) otherwise: photon runs, photon-and-electron mixtures, VHEE and runs in a
  field are bit-identical to before. For the clinical electron runs the range moves
  longer by about 0.1 to 0.45 mm on coarse voxel grids (water, measured: R50 0.13 to
  0.20 mm short for a broad field and 0.21 to 0.45 mm for a pencil on a voxel corner
  with the rule off, within 0.043 mm with it on), and on a head-and-neck CT at 6 MeV
  the high-dose rms dose error falls from 0.81 % to 0.38 %. Those runs take about 2.2
  times as long on CUDA (2.18 to 2.29 measured, RTX A6000). The provenance records the
  resolved tolerance, never `"auto"`, and the reason
  (`RunProvenance.matching_voxel_reason`, also in `summary()`). For the previous
  behaviour pass `matching_voxel_tolerance=None`; an explicit tolerance works as
  before; any string but `"auto"` is refused. The resolution is
  `pyradmc.transport.electron.resolve_matching_voxel_tolerance`, called the same way
  by both engines (docs/decisions.md, "The matching-voxel rule on by default for
  clinical electrons").

- **Warp field-free runs are faster on CUDA; no dose moves.** The magnetic-field code
  is compiled only into the kernel for a field that is nonzero somewhere. Without a
  field (or with an all-zero one) runs take 0.60 of the time for 6 and 15 MeV electrons,
  0.69 for 6 MeV photons and 0.91 for 200 MeV electrons (RTX A6000, 2.5 mm water);
  runs in a field are unchanged (0.99 to 1.00). Dose is bit-identical on CUDA and CPU.

- **Warp runs with `positron="bhabha-in-flight"` are faster on CUDA; no dose moves beyond
  rounding.** Positrons now run in a kernel of their own, at the same time as the
  electrons, which no longer carry the positron code. The model is the default above
  30 MeV: 150 MeV electrons take 0.66 of the time (RTX A6000, 3 mm thorax CT). Chosen
  below 30 MeV together with `pair="bethe-heitler"`, it costs 4 % at 6 MV and 6 % at
  15 MV over the default models, instead of 36 and 52 %. Runs without the model are
  unchanged (1.00 to 1.01). The histories are the same; on CUDA the last bits of a
  deposit can differ, because the compiler fuses operations differently in each kernel
  (2 parts in 10^6 of the deposited energy in the one case of eight that moved).

- **Warp keeps its device tables bounded per kind.** The small tables of the physics models
  counted against the same bound as the 12 MB scattering grid and could push it out, so a
  new cutoff uploaded it again. No dose changes.

- **The correlated-Dij warning of `variance_csc` names region aggregates.** It now says
  the quadrature under-reports by up to about 1.5x in variance per voxel and by one to
  two orders of magnitude for a mean dose, an integral or a DVH point, and points to
  `region_masks` / `DijResult.region_dose`. Still a `UserWarning` containing
  "statistically dependent".

- **Photon beamlets are truncated at 1e-4 by default, as charged ones are (maintainer
  decision 2026-12-10).** `DIJ_TRUNCATION_RELATIVE` goes from 1e-3 to 1e-4; every photon
  Dij computed with `truncation=None` on either engine, `run_dij` and `run_dij_device`,
  keeps more of its tail and moves. Measured on a TG-119 plan (6 MV, nine fields, 5 mm
  bixels, 3 mm voxels) at 1e5 to 5e5 histories per beamlet: at 1e-3 the hard cut removed
  3 to 8 % of the target dose (a plateau near 9 % above 1e6), and a plan optimized on it
  delivered 5 to 6 % more to the target and 5 to 6.5 % of the prescription more to the
  core than it showed. At 1e-4 the target and core move by at most 0.24 % (0.5 % at the
  plateau), and by at most 0.05 % in a 7-field lung plan; the 1-10 % dose band still
  reads 0.6 to 7 % low. **Cost: about 9 times the entries** of the 1e-3 matrix at 4e5
  histories per beamlet (6.8 GB against 0.7 GB for the nine fields, 27 GB for a 36-beam
  arc), 2.6 times at 1e5; plan memory for `run_dij` (about twice the matrix on the host)
  and for `run_dij_device` accordingly. `DIJ_TRUNCATION_RELATIVE_CHARGED` stays, also
  1e-4, and `resolve_truncation` is unchanged; pass `truncation=1e-3` to reproduce an
  earlier photon Dij. The DVH effect is pinned in `tests/dij/test_dij_truncation_dvh.py`
  (docs/decisions.md, "Photon Dij truncation on a clinical plan").
- **Electron and positron beamlets are truncated at 1e-4 by default.** `run_dij` and
  `run_dij_device` (both engines) take `truncation=None`, resolved from the source's
  primary kinds: `DIJ_TRUNCATION_RELATIVE` (1e-3, unchanged) for photon beamlets,
  the new `DIJ_TRUNCATION_RELATIVE_CHARGED` (1e-4) as soon as a primary is an electron
  or a positron. Measured on 400-spot VHEE plans, the hard cut at 1e-3 under-dosed the
  target by a fixed 1.1 to 2.1 % of the prescription at 100 to 250 MeV; at 1e-4 by
  under 0.1 %, for 2.1 to 3.3 times the entries. An explicit `truncation` is used as
  given, and the result records the value used. Photon Dij results do not change.
- **Host-sampled sources run 1.3 to 2.9 times faster on the Warp engine at VHEE
  energies.** A source without an in-kernel generator (the electron spot sources, a
  phase space, a user `Source`) used to leave the device idle while the host sampled
  the next chunk. The engine now samples the next chunk while the current one drains,
  across batches; a `run_dij` packs a group's beamlet batches into chunks that span
  beamlets instead of draining each one alone; and both routes cut a batch into even
  chunks. The electron spot sources sample about 3 times faster (per-component
  arithmetic, and blocks on up to eight threads for a large batch). Measured on an RTX
  A6000: a 50 MeV spot run 2.3 to 2.6x, 200 MeV 1.4x, a nine-spot Dij 1.9 to 2.9x
  (docs/decisions.md). **No dose moves**: every scored value is byte-identical on CPU
  and CUDA, and a source sees the same `sample_batch` calls in the same order.

- **With an `AirGap`, `"auto"` transports the air in a forward run.** `air_gap="auto"`
  resolves to `"transport"` for `run` and stays `"analytic"` for `run_dij`, the
  maintainer's split. A plan optimized on a Dij and recalculated with `run` is
  therefore computed with two air models; the difference (air-made delta rays and
  bremsstrahlung, scatter back from the air, straggling, the hard-collision share of
  the scattering) is not measured on a clinical plan yet. Runs without an `AirGap` do
  not move.

- **The analytic source covers the low-Z media to 1 GeV, and water is recalibrated.**
  `AnalyticCrossSections` answers for water, air, lung, adipose tissue and cortical bone
  (tungsten stays tabulated only) from 25 keV to 1 GeV. Before, it was water only and
  ended at 20 MeV. Every photon channel is calibrated against NIST XCOM's coherent-free
  decomposition: a photoelectric power law per material through 50 and 150 keV, and pair
  production as Tsai's complete-screening limit times a ratio interpolated (PCHIP)
  through XCOM anchors from 1.25 MeV to 1 GeV. The total attenuation is within 1 % of
  XCOM above 150 keV and within 7 % below (binding neglected); pair is within 0.5 %.
  Electron data is per material, with a CSDA table built to 1 GeV. `energy_max` is now
  1000 MeV. **Analytic-water doses move** (maintainer decision, so that all materials
  share one decomposition, AGENTS.md section 8): the water pair fit no longer absorbs
  coherent scattering, and the photoelectric anchor is XCOM's 0.02725 cm²/g at 50 keV
  instead of 0.030. Total attenuation changes by −0.75 % to +0.14 % from 50 keV to
  20 MeV (+2.3 % at 30 keV). Measured on depth doses in water on the GPU (40 million
  photons or 8 million electrons per run): 18 MeV photons up to −0.66 % of the maximum
  (4.1 σ; integral to 20 cm −0.46 %); 2 and 6 MeV photons and 12 MeV electrons
  unresolved at 0.2 %, 0.36 % and 0.15 % of the maximum. Tabulated results do not move.
- **Warp beamlet contraction folds each deposit straight into its beamlet**
  (`WarpEngine.run_beamlet_contraction(fold="deposit")`, the new default). Each deposit's
  tally quanta are weighted at the deposit by `K_b a_v / m_v` and added, rounded to an
  integer, to an int64 accumulator of the beamlet, so cost and memory follow the
  histories instead of `beamlets x scoring voxels`. A call runs one group per device, and
  more only once a group would hold more than `WarpEngine(fold_group_histories=...)`
  histories (default 1e7, measured on two machines); a group also stays within the int32
  history index, the device memory and the energy books. Deterministic on a device (integer
  atomics) and bitwise inert to group size, sub-accumulator count and batch lanes
  (test-pinned). Same histories, estimator and energy books as before; **values move** by
  the rounding of each weighted deposit. Voxels fall into up to six octave bands of `a/m`,
  each with its own power-of-two scale `K_b`, so that in every scoring voxel with mass and a
  nonzero weight a deposit's rounding is at most `|a/m| x 0.51 eV`; per deposit that is at
  most `2**-56` of `max|a/m| * E_max` at the a-priori scale. Measured after the review
  fixes on the TG-119 study's leaf edge gradients: 1.1e-10 to 1.1e-9 of the largest value,
  below 1e-4 of the edge's own sigma on 99 % of the edges with a nonzero sigma, and at most
  0.54 of it on a few edges whose value is below 1e-10 of the largest (6e-11 to 5e-10 of the
  largest value at the first PR head, on other plan states); ~1e-13 relative on the test
  phantoms. An int64 guard checks every pass and reruns a call at a smaller scale (at most
  three passes); the
  engine starts the next call of the same kind where the last one settled, which changes the
  number of transports and never the result. A weight range needing more than six bands or
  leaving the normal float range, or passes that never satisfy the guard, run the dense fold
  for that call, logged at WARNING. `fold="dense"` is the verification instrument and that
  fallback, not a second supported configuration. `RunProvenance` records `fold` (the fold
  that ran), `fold_requested`, `fold_scale_exponent`, `fold_bands` and `fold_band_width`.
  Timings after the review fixes (RTX 4070 Laptop, 2520 MHz under load, 1000 histories per
  edge, alternating processes, ranges of per-process bests; docs/decisions.md): 1THA232
  1.2613-1.2628 s -> 0.1552-0.1566 s (4 deg, 7020 edges) and 0.5942-0.5962 s ->
  0.0796-0.0803 s (8 deg); 1THA210 0.1651-0.1657 s -> 0.0647-0.0659 s and 0.0848-0.0862 s
  -> 0.0344-0.0348 s, i.e. 2.4-8.1x faster than the former contraction (2.8-8.3x at the
  first PR head, on other plan states). The review fixes made the fold 1.2-5.7 % slower
  than at the first head, measured in the same session. The uncropped scoring grid costs
  about the same as the gradient box (0.1589-0.1600 s and 0.0813-0.0821 s on 1THA232).
  Every measured call, in the study's optimizer loop and in `examples/vmat_arc_dao.py`,
  took one transport. The fold's index choice in the shared deposit path cost plain
  `run`/`run_dij` about 0.5 % / 0.3 % wall time at the first head; with the band array
  added since, no measurable difference in two sessions of three, and up to 2.5 % for `run`
  in the third; their results are byte-identical.

- Warp queue drain: rounds are launched blind at queue capacity and the counts read back
  once per block instead of before every launch (`WarpEngine(drain_rounds=...)`; default
  adaptive on CUDA, host-sized on cpu, `0` restores the old schedule). Results are
  byte-identical on each target; measured 0.93x wall on a loop of small collimated runs
  and 0.97x on a 1e6-history open field (RTX 4070, contended).

- The in-kernel spectral generators (open field, transmission-masked, beamlet fan)
  now draw through one single-source sampler, `pyradmc.geometry.fan.fan_primary`
  (with `cdf_lower_bound` and the discrete selector `select_by_cdf`), instead of a
  copy each. No dose moves: their queue output was verified bit-identical before and
  after on cpu and cuda.

- `examples/magnetic_field_demo.py` docstring: the electron return effect is *not*
  "much weaker" at 0.35 T for a broad beam over a thick gap — it is as large as at
  1.5 T (Raaijmakers et al. 2008), and the lateral skew of the exit profile is wider at
  the weaker field because the returning electrons land one gyration diameter to the
  side. The figure now sweeps 0, 0.2, 0.7, 1.5 and 3 T (the field strengths of that
  paper) and is re-rendered with the hinge-face fix (air voxels adjacent to water drop
  about threefold; the water side moves under 2 %).
- The correlated-columns constraint (AGENTS.md section 8, validation page) is now
  quantified as above rather than stated as a blanket prohibition; the
  `DijResult.variance_csc` caveat says what the quadrature omits and points at the
  measurement. The export itself is unchanged.
- **`WarpEngine` keeps its device state resident between calls**, so a loop of small
  calls (a plan optimization) no longer pays the uploads and allocations each time:
  ten collimated 400k-history runs 111-120 -> 20-22 ms, a 64-history run 7.4-8.7 ->
  0.88-0.92 ms on a laptop RTX 4070 (details in `docs/decisions.md`). Kept per device:
  the tables (four most recent `(ecut, pcut, e_max, with_gs)` keys), voxel maps and
  field, the last scoring geometry, recent spectra, and the transport queues refitted
  exactly to each call. **Device memory therefore stays held between calls** while the
  engine lives — the tables and maps plus the last call's queues, about 0.9 GB per
  batch lane after a full-width `run` at the auto chunk size; call
  `release_device_memory()` to free it. Peak memory per call is unchanged. Results are
  byte-identical to a fresh engine on each target (test-pinned). The energy books are
  read in one transfer per batch or group, which also carries the majorant-violation
  check.
- `ScoringGrid.voxel_mass` and `CylindricalScoringGrid.voxel_mass` are now private
  read-only copies, like `Spectrum`'s arrays: mutating the mass map after
  construction raises, and mutating the array passed in no longer affects the grid.
  The Warp engine matches a scoring grid by identity, so an in-place edit would
  otherwise have scored against the stale upload.

- **A tabulated lookup takes its spacing from the 30 MeV reference span.** For a table
  with a recipe, the inverse log spacing of the lookup is computed over the reference
  span, not over the whole grid. A wider table therefore answers every query below the
  narrower table's top bit for bit. Before, the two differed by up to 2e-13 relative
  in a reference-engine dose. A table compiled to 30 MeV, or to less, gives the same
  numbers as before, because its reference span is its whole grid. A table compiled
  wider than 30 MeV *with* this release moves in the last bits (about 1e-13) against
  the same table compiled with an earlier release. A file without a recipe keeps the
  full-span spacing.

## [0.2.1] — 2026-09-06

Startup and caching only. No dose value, cutoff or tolerance changes; a plan re-run
under 0.2.1 reproduces its 0.2.0 numbers exactly on the same backend and seed.

### Changed

- Reference electron transport now reuses and incrementally extends the persisted
  Goudsmit-Saunderson grid shared with Warp. Fresh processes no longer rebuild
  covered nodes. Table construction and dose values are unchanged.
  Brackets extend in one save, and both builders share column parallelism and
  recover from cache write failures. Cache identity includes inverse-CDF resolution;
  compatible existing 4096-bin grids remain readable.
- Because that identity changed, the first extension after upgrading writes a new
  `~/.cache/pyradmc/gs-grid/gs-grid-*.npz` and leaves the file written by 0.2.0 in
  place. Nothing has ever evicted a superseded identity, so the directory accumulates
  one grid per identity a machine has used — about 20 MB in the measured workload,
  potentially larger as coverage grows. Any of them can be deleted at any time; the
  only cost is rebuilding nodes a later run asks for.
- CI caches physics data by construction identity, source hash, OS and Python version.

## [0.2.0] — 2026-09-05

First public release: the first version published to PyPI and tagged on GitHub.

### Changed

- **Electron multiple-scattering strength is now the Class-II transport moment of
  the Moliere-screened Rutherford law** (`AnalyticCrossSections.scattering_power`,
  via `goudsmit_saunderson.transport_moment_scattering_power`), replacing the
  Rossi-Greisen/Highland core width `(14.1/pv)^2 / X_0`. The strength is
  `2(N_A/A)[Z^2 sigma_tr + Z(sigma_tr - sigma_tr,M^hard(E, ECUT))]`: nuclear elastic
  scattering plus the atomic-electron moment below ECUT, with the moment of explicit
  hard Moller events removed. Highland lacks the energy-growing logarithm of the true
  moment; the restricted result is 1.25x Highland at 1 MeV, 1.68x at 10 MeV and 1.77x
  at 15 MeV in water; the hard-event correction is 0.4-4.2 % of the unrestricted
  `Z(Z+1)` strength over 0.5-15 MeV. **Dose moves in the build-up and laterally.**
  Measured on monoenergetic pencil kernels in water against EGSnrc/TOPAS (1 mm
  voxels, 1 mm axial shell, 1e6 histories): the laterally integrated build-up at
  half dmax goes from 0.95-0.97 to 0.99-1.01 of EGSnrc (1 / 6 / 15 MeV), the
  central-ray excess from +4 / +14 / +19 % to +3 / +2 / +7 % (TOPAS and EGSnrc
  themselves differ by 3-4 % there), and dmax moves shallower (6 MeV: 2.95 -> 2.75 cm,
  onto EGSnrc). Beyond dmax on the central axis nothing moves (CPE). Electron-beam
  R50 falls onto EGS4 (Rogers & Bielajew 1986, Table III): 1.969 / 4.157 / 8.50 cm at
  5 / 10 / 20 MeV vs 1.952 / 4.138 / 8.451, where Highland read 8-9 % long; the R50
  validation gate is re-derived against that table (3 / 5 / 10 MeV, lateral-equilibrium
  geometry, +-4 %) in place of the old R50/R_CSDA detour window. **The tabulated
  source moves too**: it now adds the same restricted soft-electron term to EEDL's
  nuclear-only elastic moment (build-up +1-1.5 % at half dmax, central ray -0.5 / -2 /
  -3 % at 1 / 6 / 15 MeV; 15 MeV axial excess +11 % -> +8 %), and compiled table
  format version 2 prevents older nuclear-only tables from loading silently.
  The moment is evaluated per substep and costs runtime: electron transport on the
  reference backend measured **~12 % slower** than the previous Highland width
  (interleaved A/B on `tests/integration/test_boundary_truncation.py`, 149-155 s
  before against 169.9 s after).
- **The import name is now lowercase: `import pyradmc`**, following PEP 8 package
  naming. Every module path changes with it (`pyradmc.data`, `pyradmc.geometry`, ...),
  as do the default EPICS cache directory (`~/.cache/pyradmc/epics`) and the leading
  token of the provenance summary string. The distribution keeps its display name, so
  `pip install pyRadMC` and `pip install pyradmc` are the same package (PyPI normalizes
  case), and the repository stays `e0404/pyRadMC`. Made before the first PyPI release,
  while no released import site exists to break. The `PYRADMC_*` environment variables
  are unchanged. No physics, numerics or dose moves.

### Added

- **Tungsten heavy-alloy material** (`TUNGSTEN_ALLOY`: W 0.95 / Ni 0.035 / Cu 0.015 by
  mass at 18.0 g/cm^3), the published composition surrogate for Halcyon-class dual-layer
  MLC leaves. This is the alloy entry the `TUNGSTEN` docstring anticipated, retiring the
  pure-W-at-caller-density approximation (~1-2 % in mu/rho at MV energies, and about a
  factor two in single-bank transmission, which is exponential in rho t) for callers that
  use it. Provenance: I = 692.5 eV and the radiative anchors are NIST ESTAR's
  user-defined-material output for exactly this composition and density; the Sternheimer
  density-effect row is not in SBS-1984, so cbar comes from the exact plasma-energy
  relation (which reproduces the published tungsten row) and a/m/x0/x1 are fitted to
  ESTAR's exact delta column over its full grid (max |delta error| 0.028). Gated against
  ESTAR like the ICRP media in `tests/unit/test_tungsten_alloy.py`, with an extra
  absolute pin on the fitted density-effect parameterization. No engine behaviour changes
  and no shipped dose moves; nothing used the entry before it existed.

- **Measured-primary-fluence virtual source model** (`PrimaryFluenceBeamSource`,
  `PrimaryFluenceBeamletSource`, and the `RadialFluence` table they read), after Tacke et
  al., *Med. Phys.* **33** (2006) 1125-1132, doi:10.1118/1.2181298. Photons are sampled on a
  plane in the treatment head, given a direction from a finite Gaussian focal spot and an
  energy from a `Spectrum`, and weighted by the machine's measured radial primary fluence at
  that point — so a commissioning curve's horn and the primary collimator's field edge enter
  the transport directly. `RadialFluence.from_file` reads the two-column PPBKC `primflu.dat`
  layout. Both sources run on the reference and Warp backends through the vectorized
  pre-sampling route, and the beamlet variant is `run_dij`-ready.

  The geometry is exactly `GaussianSpotBeamSource`'s and the fluence enters **as the
  per-history statistical weight, not as importance sampling**, so the draw count stays at
  six uniforms and correlated Dij sampling, chunk-invariance and the vectorized batch route
  are unchanged; a table flat over the emission rectangle reproduces the Gaussian-spot source
  bit for bit. Stated approximations: one spectrum at every off-axis radius (no off-axis
  softening), and zero fluence beyond the last tabulated radius. No existing engine behaviour
  changes and no shipped dose moves.

- **Virtual-source example** (`examples/virtual_source_demo.py`). Runs the model on a
  synthetic Artiste-like commissioning curve (or a real `primflu.dat` via `--fluence-file`)
  and shows the input fluence, the horn transferring into a 30 x 30 cm profile against a
  flat-fluence control on the same seed, and a field-edge penumbra with a point-spot control
  run. That last panel records a measurement worth knowing: the usual quadrature
  back-calculation of focal-spot size from a penumbra (`P_total^2 = P_geom^2 +
  P_transport^2`) **over-estimates the spot**, because the 80-20 widths of a Gaussian spot
  and of the electron-transport kernel do not add in quadrature. On this geometry a spot
  derived for a 5 mm penumbra measured 6.2 mm, with the transport-only control at 3.6 mm
  against the 3.5 mm the derivation assumed.

- **Jawless dual-layer head fed from a fitted virtual-source phase space**
  (now the phase-space route of `examples/commissioning_vsm_example.py`). The commissioning example's collimator with its own source model removed: photons
  and contaminant electrons come from an uncollimated IAEA phase space sampled from a virtual
  source model fitted elsewhere against the same vendor beam data, scored 2 mm above the
  proximal bank, so spectrum, focal spot, off-axis fluence and softening, head scatter and
  contamination are all in the particles and nothing about the beam is fitted here. The file
  is memory-mapped and scanned once (78 M records in ~6 s); each field samples only the
  records aimed into its fan (0.98 M for a 2 x 2, 67 M for a 28 x 28), photons through the
  head pre-solve and electrons through the attenuation route, combined by the file's own
  counts. Same summary/curve tables as the commissioning example; the output-factor matrix is
  deferred (the source model's monitor-backscatter term is a per-field MU factor no phase
  space carries). No engine behaviour changes and no shipped dose moves.

  Measured against the vendor workbook at the shipped statistics (40 replicates x 50 M
  histories per field at the reference size, 3.4 h on an RTX 4070 laptop; the phase space
  does not ship): **PDD gamma 2 %/2 mm 100 % on all seven fields**, mean |residual| over
  3-30 cm depth 0.12 points and PDD10 within 0.35 points; crossline in-field RMS
  0.3-1.1 % for fields >= 4 cm (1.8-2.8 % at 2 x 2, where the vendor scan is point dose);
  widths within 1.3 mm at every field and depth with no fitted leaf offset; diagonals
  in-field RMS 0.6-1.4 %, gamma 84-100 %. Achieved on-axis error 0.29-0.53 % per field.
  The phase space's own contaminant electrons carry 0.06 % (2 x 2) to 4.64 % (28 x 28) of
  the dose at 0.5 cm depth. Those figures and the tables beside them were produced at
  `ELECTRON_HISTORY_FRACTION = 0.02`, since lowered to 0.005: the electron component's
  own error doubles, which is under 0.1 % of the total dose and moves nothing reported
  here, while the sweep gets most of its wall clock back (electrons take the host-side
  attenuation route, and it was making the run CPU-bound with the GPU idle).

  The statistics were raised fourfold (`REPLICATES` 10 -> 40 with `HISTORIES` scaled in
  step) and the error fell as 1/sqrt(N) on every channel -- median improvement 2.34x on the
  on-axis sigma, 2.16x on depth-dose noise, 2.14x on profile-core noise, against the ideal
  2.0x. **The run is therefore transport-limited, not limited by re-use of the stored phase
  space**, which was the open question: at 8-40x re-use of the pre-solved head, more
  histories still buy accuracy at the full rate.

  Two residuals survive that increase and are therefore the source model's, not noise.
  The **build-up deficit is systematic**: mean |residual| over 0.4-1.0 cm is 1.09 points at
  4x statistics against 1.11 at 1x, i.e. unmoved. And **`dmax` does not shift with field
  size**: the simulated peak sits within 0.04 cm of one depth for every field from 2 to
  28 cm, while the measured one shallows steadily as the aperture opens, so the model is
  exact at 6 x 6 and 1.1 mm too deep at the largest field. Both point the same way -- shallow dose
  that should grow with aperture and does not -- and both corroborate the source model's own
  stated health warning, that its contamination component sits pinned at its upper bound and
  "always wants more surface dose than it is allowed". Everything from the peak downward is
  unaffected: the deep residual of 0.12 points is the best channel in the comparison.

  Two data-handling notes recorded in the notebook, neither fixed in the library. The pyvsm
  export writes the IAEA ``W`` flag as 0 with a ``RECORD_CONSTANT``, which
  :func:`read_iaea_header` rejects (correctly -- ``w``'s sign rides on the particle type,
  which is a stored-flag convention), so the notebook builds the header itself. And the
  notebook now **refuses to transport a phase space that disagrees with its own stated
  spectrum** by more than 50 keV in on-axis mean energy: the v46 export was 0.17 MeV from
  its readme and truncated 0.9 MeV below its own endpoint, and that guard is what would
  have caught it before a two-hour run rather than after.

- **Jawless dual-layer MLC commissioning example** (`examples/commissioning_vsm_example.py`,
  a jupytext percent notebook that also runs as a plain script). The same beam-data session as
  `commissioning_demo.py` against a Halcyon-like head: no jaws, two stacked MLC layers of 29
  and 28 leaf pairs at 1 cm projected pitch — the leaf counts *are* the half-pitch stagger, and
  the aperture is their intersection — and an unflattened 6 MV FFF beam. Produces depth doses
  and both principal profiles at five depths for a sweep of square fields, diagonals of the
  largest, and a rectangular x-by-y output-factor matrix. No engine behaviour changes and no
  shipped dose moves; this exercises existing collimation, pre-solve, source and scoring code.

  Three things it establishes that the flattened notebook does not. **Field widths need no
  fitted offset**: every edge in the swept set, square and rectangular alike, is realized to
  within 0.1 mm at the isocentre with nothing tuned to a measurement, from the rounded-end
  tangent construction evaluated at each bank's own mid-plane (the two differ by 0.16 mm at a
  10 x 10) plus a solved radiation-edge correction. That correction was missing at first, and
  the way it surfaced is the useful part: the tangent construction places the ray that
  *grazes* the tip arc, which passes through zero tungsten and so marks full transmission
  rather than the 50 % radiation edge. The two coincide while the ray is near-normal to the
  arc and separate as it turns oblique — under 0.02 mm out to a 10 x 10 field, 0.16 mm per
  side at 20 x 20, 0.47 mm at 28 x 28 — so the largest field came out **0.84 mm narrow** while
  every smaller one was exact, which is why it went unnoticed. Three independent runs measured
  it to within 0.14 mm of each other and a transport-free ray trace reproduced it to 0.05 mm,
  making it the one discrepancy in this example whose noise floor is far below its size.
  Correcting it needs the attenuation and so has no closed form, but nothing in it is fitted. **The field edge on an
  unflattened beam is the profile's inflection point, not 50 % of the axis** (Fogliata et al.,
  *Med. Phys.* **39** (2012) 6455): the classical construction reports a 40 mm penumbra and a
  4 mm-narrow field at 28 x 28, describing the cone rather than the collimator; both
  conventions are computed and the classical ones kept in the CSV. And **a jawless head leaks
  where a jawed one cannot** — leaf banks were built only over the strips the source fan
  reaches, leaving no material outside them, and the wide extra-focal source floods through
  that hole. Caught by the extra-focal component being non-monotone in field size (a 2 x 2
  field read 3.3x the extra-focal of a 2 x 10); closed by fixed shielding at the fan boundary,
  after which it falls 6.7x and the matrix's Scp(x,y)/Scp(y,x) reciprocity residual goes from
  7 % to under 1 %.

  That shielding closed the flood but not the hole. A 5.25 cm slab is what the space between
  the source plane and the leaves allows, and it transmits 0.9 % of this spectrum where the
  leaf stack it stands in for transmits nothing — so a narrow field was still shielded past
  the fan by a twentieth of the tungsten the machine has there. Because leaf bodies are
  unbounded along travel and strips are not, the residue existed on one axis only: a traced
  28 x 1 came out **5.5 % hotter than a 1 x 28** over ±5 cm, entirely from leakage, and the
  giveaway was that the excess grew with the integration window instead of sitting in the
  aperture. **Each bank is now built over its full nominal width always**, which is what the
  machine has — all 29 and 28 pairs present whatever the field, parked closed. The two
  apertures then sit 0.40 % apart at every window rather than drifting to 5.55 %, and the
  0.9 % plateau at 2 to 4 cm off axis goes to zero. It is free: interleaved A/B at full
  output-factor settings puts 3 strips against 28 at 0.99x, with a null control that builds
  34 either way reading 1.01x.

  Two things worth recording about how it was measured, since both cut against the result.
  The cost was first taken as a cross-run comparison — the same eighteen fields timed 1630 s
  and 5720 s — which looked like a 3.5x regression and was this card's clocks; only the
  interleaved A/B, alternating geometries inside one process against a null control, is
  trustworthy on this hardware. And the fix **does not** explain the effect it was reached
  for: the machine gives Scp(1 x Y) / Scp(Y x 1) = 1.032 where this model gives 1.000, and
  removing the leakage moved that by +0.25 ± 1.00 points, because the leakage sat off axis
  and reached the measuring point only through phantom scatter. Leaf-bank leakage is
  therefore ruled out as the cause of that asymmetry, which remains open.

  That asymmetry is now reproduced, and identifying its mechanism took two eliminations.
  The measured signal is oddly specific: +3.14 %, flat to 0.08 % across every wide side
  from 2 to 28 cm, and zero on every pair with both sides at 2 cm or more. A fixed
  tongue-and-groove loss on the leaf sides is **excluded by shape** — a fixed aperture
  loss must imply the same offset on every row of the matrix, and finite differences on
  the vendor's own grid give 3.06 mm from the 10 mm row against 0.11 mm from the 20 mm
  row, a factor of 28 apart. Source occlusion **saturates** exactly right: calibrated on
  the 10 mm row it has nothing left free and predicts 0.00 % at 20 and 40 mm, where the
  sheet reads 0.03 and −0.06. So the leaf-side focal-spot sigma is now its own parameter
  (`SPOT_SIGMA_V`), fitted in transport over all nine transposed pairs — three
  calibration points bracket the target and the shipped 0.09 cm is their interpolation, a
  **declared one-number fit** that every regenerated matrix re-verifies for free (latest:
  1.0284 ± 0.0068 against the machine's 1.0319). Two cautions are recorded with it: the
  response is steep and convex, so calibrating on a single field pair mis-reads it by 2x,
  and no inplane profile exists in this data set to check the implied 1.8:1 spot, so the
  parameter is honest but unfalsifiable here.

  **Off-axis spectral softening is now modelled, and it was the largest systematic left.**
  The evidence was the in-field residual's *trend across depth* — axis-normalization
  cancels everything depth-independent, and what remained ran −1 to −4 % across 5–30 cm,
  growing with radius, too hard a beam everywhere off axis. The primary now passes through
  radial spectral shells (`SOFTENING_SHELLS`, a `ShellSpectrumSource` wrapper that
  re-draws only the energy of each history by its fan radius — no engine change, no
  statistics waste, and the reference shell is sized so the on-axis PDD column never sees
  a softened spectrum). The dc2 values are **fitted, not derived**: a one-scale quadratic
  in radius — the clean small-angle bremsstrahlung shape — is rejected by the data, so
  this ships as a stepwise table with the same standing as the fluence table. Two fit
  passes were enough, and the second measured its own floor: a control shell whose value
  did not change drifted by +0.11 in dc2 between passes, so iteration stopped there
  rather than chase one realization of noise. The fluence table was then refit jointly
  (+0.8 % at 2 cm to +15 % at the corner — the photon fluence the first fit had bent to
  absorb the missing softening, given back). Net, against the vendor data — both runs
  with the locally fitted fluence table in place, which is the configuration these
  numbers require: diagonal gamma 2 %/2 mm rose from 76–88 % to 88–93 % at every depth,
  the depth trend collapsed to the ±0.7 % measurement floor, and PDDs, output factors and
  field widths stayed put. The honest cost: the ~1-sigma-of-floor overcorrection at mid
  radii redistributed which 30 cm-depth crossline cells fail gamma (five before, five
  after).

  A finding about the vendor data itself, needed to interpret any of the above: **the
  sheet's small-field scans are already detector-corrected, whatever its header says.**
  Against the vendor's own penumbrae, simulated profiles match best convolved with the
  CC13's chord kernel at 6 cm and up but as raw point dose at 4 cm and below — the mean
  penumbra error swaps from 1.2/0.3 mm (convolved/point) at 2 cm to 0.5/1.9 mm at 6 cm,
  and convolving the 2 cm field costs its in-field RMS a factor three. The comparison
  applies the kernel by field size accordingly. The same undocumented processing is the
  best available reading of the 1 cm output-factor row and column, which sit +2 % above
  the model on *both* axes (after `SPOT_SIGMA_V` closes the between-axis asymmetry) and
  are reported apart from the headline block for that reason.

  History allocation is *derived* rather than fitted, since no measured per-field sigma table
  exists for this geometry. One quantity drives it: how dilute a field's measurement is — the
  fan spreads a fixed history count over an area that grows with the field, and the measuring
  volume collapses eighteenfold once the field is too small to hold a chamber. Histories scale
  with it and the phase-space reuse cap inversely to it. Measured against a flat allocation,
  the on-axis error over a 2 to 28 cm range went from **21x spread (0.45 % to 9.5 %) to 2.3x**;
  adding the measuring-volume term then took the fields with a 1 cm side from 5-15 % to a
  comparable band. Most of the machine's geometry is unpublished; the opening cell is an
  explicit inventory of what is stated, what is inferred, and what is a placeholder to be
  refitted against measured data.

  **The off-axis cone can be fitted rather than invented**, through the example's existing
  `PRIMARY_FLUENCE_FILE` hook. The fitted table itself **does not ship** — it is derived
  from the vendor's measured profiles, so it stays local with the workbook and the shipped
  default remains the analytic Gaussian; what ships is the hook, the method (below), and
  the fitted-configuration results quoted in this entry, all reproducible against any
  machine's own beam data. The fit is a first-order correction of `exp(-(r/19.5 cm)^2)`
  against the vendor's
  open-field crosslines and diagonals, and the reason it is a separate table rather than a
  retuned sigma is that no Gaussian fits: the residual peaks at r = 8 cm and returns through
  zero by r = 12, so narrowing sigma to correct the peak over-corrects r = 12 by 11 %. Two
  method notes that cost a first attempt. The correction must be fitted against the **fan**
  radius r * SAD / (SSD + depth), not the physical off-axis distance — in the latter the field
  edge sits at a different radius at every depth, and the fit reads the penumbra as a fluence
  error (the residual at r = 12 cm swings from -4.0 % at 1.3 cm depth to +2.5 % at 30 cm from
  that alone). And a **diagonal must be renormalized against the crossline**, not against its
  own axis sample, which is one voxel and carries a whole-curve offset of a few per cent; in
  fan coordinates all twelve curves then collapse onto one band, with rescale factors of
  0.991 to 1.018. Fitted at 5, 10, 20 and 30 cm depth; 1.3 cm is excluded because it sits in
  the build-up region, where the model has a known deficit that would be pushed into the
  fluence. (A first version of this fit also had to absorb off-axis spectral softening into
  its depth-independent shape, at ~1.5 percentage points of depth residual; since
  `SOFTENING_SHELLS` the softening lives in the spectrum where it belongs, and the table is
  refit jointly on top — when the simulated curves were produced with a fitted table
  already in place, the correction must multiply *that* table, not the analytic cone,
  which is what the fit script's `--base` argument is for.)

  **What the shipped default gives, so nobody is surprised** (numbers from the shipped
  artifacts' own regeneration, contaminant electrons, alloy leaves and surrogate bank
  geometry included): on the analytic cone — everything else identical, shells and
  elliptical spot included — the depth doses pass gamma 2 %/2 mm at 100 % on all seven
  fields, the trusted output-factor block reads mean +0.06 %, RMS 1.40 %, median 0.7
  simulated sigma (on-axis ratios barely see the radial shape; the boosted reference
  keeps the block mean's common-mode term near 0.3 %), and the transposed-pair asymmetry
  holds at 1.035 ± 0.006 against the machine's 1.032. What the invented cone costs is
  the large-field *shapes*: the 28 x 28 crossline runs −1 to −1.7 % in-field (gamma
  60–71 %) and the diagonals −3.0 to −4.5 % (gamma 28–45 %), against
  88–93 % on the diagonals with a fitted table. That gap **is** the fluence commissioning,
  and reproducing the fitted numbers on another machine's data is a one-script step.
- **Commissioning example** (`examples/commissioning_demo.py`, a jupytext percent notebook
  that also runs as a plain script). Drives the existing
  collimation, head pre-solve, spectral-source and scoring pieces through a beam-data
  measurement session: a water phantom at a stated SSD, a sweep of square fields set on
  jaws and/or a rounded-tip MLC, and the resulting depth doses, tissue-phantom ratios both
  from real SAD-setup runs and as full curves converted from the depth doses (inverse-square
  plus a phantom-scatter correction; each route checks the other), total scatter factors,
  field widths and penumbrae, plus a
  deterministic ray-traced primary fluence in the measurement plane along both axes and
  both diagonals. Uncertainties come from independent replicates, so nonlinear quantities
  (dmax, field width, penumbra) carry error bars too. No engine behaviour changes.

  It is driven by a **two-component virtual source model** against one machine's measured
  data (a Siemens Artiste): a `PrimaryFluenceBeamSource` carrying the measured radial
  primary fluence, plus a wide Gaussian **extra-focal source** at the flattening-filter
  plane for head scatter, transported separately and combined linearly. The extra-focal
  geometry is taken from the machine files (plane from `params.dat`; width from the
  primary-collimator opening the fluence curve implies) and only its weight is fitted.
  Together they take the total-scatter-factor residual against measured output factors
  from **3.4 % to 0.58 % RMS over 20 to 400 mm**, and the depth-dose-to-TPR consistency
  check from +1.6 % to +0.32 %. Two findings recorded in the notebook: the focal spot and
  the extra-focal weight must be fitted **jointly**, because the spot governs source
  occlusion and therefore moves output factors as well as penumbra; and the notebook's
  penumbra column is **not grid-converged** — at 2.5 mm voxels it reads up to 0.9 mm wider
  than the same physics at 1.25 mm, so it is comparative only.

- **Sub-voxel deposit resolution**, `deposit_resolution_cm` on `ReferenceEngine.run`,
  `WarpEngine.run` and both `run_dij`. A condensed-history substep is capped at the
  transport voxel face and its collision loss is filed at the half-step midpoint, so
  once a step is longer than a voxel every deposit lands near the voxel centre and
  the *sub-voxel* dose profile becomes a tent — peaked at the centre, starved at the
  faces. Measured on a 6 MeV pencil beam scored at a tenth of the voxel: 76 % peak-to-
  trough at the voxel period, rising with energy as the substep outgrows the voxel
  (1 % at 1 MeV, 21 % at 2, 78 % at 6, 104 % at 15). Setting this splits each
  half-step into pieces no longer than it, which removes the modulation.

  **The value must divide the scoring bin width.** Deposits sit at a fixed spacing
  from the step start and step starts are pinned to voxel faces, so the point set is
  locked to the lattice; a spacing that does not divide the bin width beats against
  it, and the fixed phase makes that beat a standing ripple rather than noise.
  Measured at 6 / 15 MeV over 0.025 cm bins: 0.010 cm (ratio 2.5) leaves 5.7 / 12.7 %,
  0.005 cm (ratio 5) leaves 1.3 / 1.7 %, 0.0025 cm leaves 0.7 / 0.8 %. The scoring
  geometries therefore suggest **half the largest common divisor of their bin
  widths** as `deposit_resolution_cm`, not simply their finest bin.

  **The default is unchanged and this fixes nothing on its own.** `None` is the
  single midpoint deposit, byte-identical to every result produced before it
  existed, and the artifact remains the default behaviour. The option is opt-in
  because it costs roughly 1.4x (broad field) to 2x (pencil beam) at four pieces per
  half-step, and buys nothing when dose is scored at voxel resolution — which is
  every result the engine has produced so far. Energy is only ever moved *within* a
  voxel: the books, and dose coarse-grained back to the voxel pitch, are unchanged
  (test-pinned). `RunProvenance` records it, since it is not recoverable from the
  dose array.

- **Mono-energetic pencil-beam kernels.** A new cylindrical scoring geometry,
  `CylindricalScoringGrid`, bins dose by depth and by radial shell about a beam axis —
  the geometry a pencil-beam kernel is defined on. It is accepted by the `scoring_grid`
  argument of `ReferenceEngine.run` and `WarpEngine.run`, so it works on the reference,
  Warp CPU and Warp CUDA backends through one code path, with per-shell sigma from the
  usual batch statistics. Shell edges are the caller's (`uniform_edges`,
  `geometric_edges`, or any increasing array); per-shell mass is the analytic annulus
  volume, and `for_grid` refuses a binned region the phantom does not cover or does not
  fill uniformly rather than approximating it. Electron primaries work through the
  existing `primary_kind="electron"` range instrument; electron beams as a clinical
  modality remain out of scope. Demonstrated by `examples/pencil_kernel_demo.py`.

  Both axes take arbitrary bin edges: `geometric_edges` for equal-ratio radial
  shells, `graded_edges` for a depth schedule that is fine through the build-up
  region and coarse in the tail (0.010/0.025/0.25/1.00 cm over 0-32 cm is 152 bins
  where a uniform fine grid would need 3200). One `edge_bin_index` primitive serves
  both, on host and device.
- **Pencil-beam kernel database script**, `examples/pencil_kernel_database.py`:
  sweeps a photon energy series and writes the kernels to a single `.npz` with bin
  edges, per-bin sigma and run provenance. Reports achieved uncertainty per dose
  band rather than as one global number, because the outermost shells are many
  orders below the peak and no history count fixes that.

  **This moves no dose.** Transport still runs on the rectilinear `VoxelGrid` and never
  sees the scoring geometry: for a run scored on a grid, emitted and escaped energy are
  bit-identical to before, and the Warp rectilinear deposit path is byte-identical
  (both test-pinned).
- **Concurrent forward batches on CUDA.** `WarpEngine.run(...,
  concurrent_batches=N)` can overlap independent statistical batches on private CUDA
  streams while preserving the same-device result bit for bit by folding batch dose maps
  in order. The reference backend and Warp CPU accept the same interface and remain
  sequential. Each CUDA lane owns another queue set and dose map, so memory grows roughly
  linearly with `N`.
- **Device-native spectral transmission masks.** An exact
  `TransmissionMaskSource(SpectralBeamSource(...))` composition now uploads its spectrum
  and mask once and performs source sampling, bilinear mask evaluation and zero-weight
  compaction on the device. `TransmissionMaskSource` exposes its inner source and mask
  plane geometry through accessor properties for backend generators and user inspection.

- Aluminium (Z = 13) in `STANDARD_ATOMIC_WEIGHT`, so the EPDL/EEDL parsers can build it.
  It is not a registered transport material; the entry exists because aluminium is half of
  the Ali–Rogers flattening-filter attenuation and the validation tier now checks those
  parameterizations against EPICS 2023.

### Changed

- **The commissioning examples are one example.** `examples/commissioning_demo.py` (a
  flattened head with jaws) and `examples/halcyon_vsm_phasespace_demo.py` (a phase-space
  variant of the jawless head) are removed, and
  `examples/commissioning_vsm_example.py` becomes
  **`examples/commissioning_vsm_example.py`**, which now carries both source routes: the
  analytic model it always had, and — through `PHASESPACE`, or the
  `HALCYON_VSM_PHASESPACE` environment variable — an IAEA phase space that replaces the
  whole source model with already-sampled particles.

  The phase-space route is the one the deleted variant contributed, and it arrives intact
  rather than as the crude hook that stood there before: the file is memory-mapped and
  scanned once for every record's isocentre aim point, each field draws only the records
  aimed into its own fan, photons and electrons are separated by kind, and the stated
  spectrum is checked against the records before anything is transported. Because the
  photons are now kind-pure they go through the head pre-solve like the analytic ones,
  where the old hook had to fall back to deterministic attenuation.

  Nothing is lost from the surviving example and no shipped dose moves: the default route
  is byte-for-byte the configuration that produced the previous figures. What goes is the
  flattened-head session — jaws, TPRs and the `Sc`/`Sp` conversion — which was a second
  worked example of the same exercise on a machine whose geometry the collimation tests
  already cover.

- **The Halcyon example carries a contaminant-electron source** (`CONTAMINANT_ENERGY`,
  `CONTAMINANT_WEIGHTS`; the example's shallow doses move, the engine does not change —
  the component re-badges an existing photon source's emissions as electrons and rides
  the attenuation route). Derived from the vendor's own 1 mm build-up columns by
  inverting the depth-dose normalization per field: the implied component is
  electron-like on range (spent by ~1.2 cm), magnitude (1-4 % of peak at 0.5 cm) and
  field-size scaling. Mono-energetic 2.2 MeV (fitted on a 1.5/2.2/3.0 grid), emitted
  from the extra-focal source's plane with weight 4.3e-4 per unit on-axis photon
  fluence. **The companion beam-fan term was built, fitted, and came out zero** — its
  basis is 4.3x steeper in field size than the two-population argument assumed, and the
  residual it was invented for *decreases* with field size, which no contamination
  mechanism does; that small-field shallow deficit (+1.5 % of peak at 2 x 2, gone by
  8 x 8) stays an open item rather than being absorbed into a fitted source. Validated
  against pre-committed targets on the fitted-fluence configuration: the large-field
  dmax trend turns over and moves toward the measured curve (28 x 28 error 2.6 mm ->
  0.9 mm), the 0.4-2.5 cm build-up residual at 20/28 cm collapses (4.2/4.4 % -> 0.2/
  0.9 % of peak), and the 1.3 cm-depth profiles and diagonal — which no part of the fit
  ever saw — improved or held (diagonal gamma 88.2 -> 93.2 %). Output factors are
  immune by construction (electrons are spent centimetres above the 5 cm scoring
  depth). Stated approximations recorded at the definition, including that the fitted
  head term is an *effective* source absorbing the unmodelled carbon-fibre bore cover's
  electrons.

- **The Halcyon example's leaves are now `tungsten_alloy`, on the literature-surrogate
  bank positions** (`examples/commissioning_vsm_example.py`; the example's numbers move,
  the engine's do not). Three coupled updates from checking the model against a
  literature-informed geometry specification: the leaf material changes from pure W at
  19.30 to the alloy at 18.0 (single-bank narrow-beam transmission roughly doubles to
  0.19 % by energy fluence; in-field dose is unaffected), the bank positions move to the
  surrogate 68.8-61.1 / 60.8-53.1 cm SID with a 3 mm interlayer gap (was 69.0/60.0 with
  ~1.3 cm; traced radiation edges move by at most 0.011 mm at the isocentre, so widths
  and penumbrae are preserved by construction), and a new transmission check cell prints
  the narrow-beam single- and dual-layer transmission against the published ~0.4-0.5 % /
  ~0.01 % dose figures, with the unmodelled contributions (interleaf leakage, in-leaf
  build-up, phantom scatter) stated. The dependency-free `DEVICES = "water"` stand-in
  follows the leaves to 18.0, so it keeps reproducing the shipped geometry's areal
  density rather than pure tungsten's. A stale tip-retraction comment (0.67/0.70 mm) was
  corrected to the measured 0.76/0.62 mm — the values this file's own 0.16 mm
  differential always implied.

- **The Halcyon example's reference field gets twelve times the histories, not three**
  (`REFERENCE_HISTORY_BOOST`; the example's quoted output-factor errors move, the engine
  does not). Every output factor is a ratio against the one reference field, so that
  field's own draw lands on all hundred entries at once and cancels nowhere. Two full
  regenerations whose raw doses agreed to 0.04 ± 0.2 per cent still differed by 1.3 per
  cent in *every* output factor simultaneously, because the block mean inherits the
  reference draw (~0.6-0.9 per cent at boost 3) and the per-entry sigmas share the shift
  rather than flagging it. At 12 the common mode falls to ~0.3 per cent, for about an
  hour more on a ten-hour matrix.

- **The Halcyon example's figures and tables are regenerated** from the shipped
  configuration with the alloy leaves, the surrogate bank geometry, the contaminant
  electrons and the boosted reference in place, and the "what the shipped default gives"
  baseline above quotes that run rather than the previous one. The run also re-verified
  the nine-pair transposed-field asymmetry on the new geometry: 1.035 ± 0.006 simulated
  against the machine's 1.032, the third consistent read of the fitted
  `SPOT_SIGMA_V = 0.09`.

- Warp's general host-pre-sampled source route no longer seeds exactly-zero-weight
  primaries into transport queues. The attempted-history denominator and global history
  keys are unchanged; reference-vs-Warp agreement remains statistical, and repeated runs
  on one target remain bit-reproducible.

### Fixed

- **The Ali–Rogers 511 keV annihilation line is now filtered with the continuum.** The
  `C4` delta term belongs inside the same tungsten/aluminium envelope as `psi_thin` in
  the paper's function 13; it was previously added after the envelope, leaving the line
  unattenuated. Transmission at 511 keV spans 0.115 (`siemens-6mv`, an 8.7x reduction of
  the line) to 0.0087 (`elekta-25mv`, 115x), so **all nine presets move and the
  high-energy beams move most**. The line's share of emitted photons falls from 36.1% to
  0.71% (`varian-18mv`) and from 48.8% to 0.82% (`elekta-25mv`), raising their mean
  photon energies from 3.05 to 4.51 MeV and from 2.95 to 5.30 MeV — the previous values
  were unphysically soft for those nominal energies. No released version is affected, so
  no published result needs re-running; any dose computed from a preset on `main` before
  this commit is wrong by the amounts above.

## 0.1.0 — never released

Prepared as the first release and never tagged, so no `v0.1.0` exists to install or
compare against. Everything below ships in 0.2.0; it is kept as its own section because
it is the record of what the engine could already do before that release's changes.

### Added

- **Beamlet-resolved dose influence matrix (Dij)** in sparse CSC layout with per-entry
  statistical uncertainty, on CPU and CUDA. Scheduling — beamlet grouping, chunking, batch
  merging, multi-device sharding — is bit-inert; a 1x1-beamlet column reproduces the
  open-field run bit for bit on a given device.
- **Two backends from one physics source.** A pure-NumPy reference engine (the correctness
  oracle) and a Warp backend compiling the identical scalar physics to CPU and CUDA.
- **Condensed-history electron transport** with a random hinge and a Goudsmit-Saunderson
  multiple-scattering model as the shipped default; a Gaussian small-angle model is
  retained as a test instrument. Woodcock delta tracking for photons.
- **Cross-sections behind an interface.** An analytic closed-form parameterization, and a
  tabulated backend compiled from IAEA EPICS 2023 (EPDL photons with coherent form
  factors, EEDL scattering, ICRU-37 stopping).
- **Materials.** ICRP/ICRU reference media (water, air, lung, adipose, cortical bone) plus
  tungsten, each carrying elemental composition, I-value and Sternheimer coefficients.
- **Sources.** Pencil, parallel and beamlet-lattice beams; polyenergetic spectra including
  the Ali & Rogers MV parameterization; divergent spectral beams and beamlets; Gaussian
  focal spots; IAEA phase-space files (streaming, mmap-backed) and in-memory phase spaces;
  composite/mixture sources; and public `Source`/`BeamletSource` base classes so user
  sources are first-class on both backends.
- **Beam-limiting devices.** Jaw pairs (straight or focused edges) and a rounded-tip MLC as
  parametric ray-attenuation geometry, usable three ways: a treatment-head pre-solve
  scoring an exit-plane phase space, deterministic transmission wrappers that consume no
  random numbers (so correlated Dij sampling survives), or bare divergent fans.
- **Decoupled dose grid.** Scoring on any origin/spacing/shape, including subregions, with
  exact separable voxel-overlap mass rebinning and an unscored energy ledger bucket, so
  `emitted == deposited + unscored + escaped` stays exact. Optional `dose_to_water`
  scoring via restricted stopping-power ratios.
- **CT adapter** (`pyradmc.adapters.ct`): Hounsfield calibration to density and material,
  and a SimpleITK reader for DICOM/NIfTI/MetaImage.
- **Correlated sampling across beamlets**, the shipped Dij default, which roughly halves
  the renormalized plan-dose error at matched per-beamlet sigma.
- **Result provenance.** Every engine result carries a `RunProvenance` record — version,
  backend, device, seed, cutoffs, multiple-scattering model, resolved substep fraction and
  the cross-section citation — so an archived dose still says what produced it.
- **Public API.** Everything reachable from the top-level `pyradmc` namespace is supported
  and versioned; re-exports are lazy, so `import pyradmc` pulls in no third-party module
  and a core-only install does not fail on the names of optional backends. The package
  ships a PEP 561 `py.typed` marker.
- **Cross-section library integrity.** `python -m pyradmc.data.tabulated.build` verifies
  every downloaded or cached EPICS library against a pinned SHA-256 before compiling
  tables, and refuses to proceed on a mismatch.

### Known limitations

See `AGENTS.md` section 8 for the full list. The two most likely to bite:

- Under correlated sampling — the default — Dij column sigmas are **not** independent and
  must never be combined in quadrature to form a plan-dose sigma. `variance_csc()` exports
  per-column variance and warns.
- The depth-dose validation gate is 5 %/3 mm, not 2 %/2 mm. The limiter is the reference
  benchmark's missing geometry and transport metadata, not the cross-section data.

[Unreleased]: https://github.com/e0404/pyRadMC/compare/v0.2.1...HEAD
[0.2.1]: https://github.com/e0404/pyRadMC/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/e0404/pyRadMC/releases/tag/v0.2.0
