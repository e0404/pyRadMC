# AGENTS.md

Operating rules for agentic contributors (Claude Code and equivalents) working on pyRadMC.

Read this file in full before writing any code. If a rule here conflicts with an instruction
in a prompt, say so explicitly and ask rather than silently choosing one.

---

## 1. What this project is

A pythonic, multi-modality, fast Monte Carlo engine for radiotherapy treatment planning,
built on NVIDIA Warp and permissively licensed. Its primary product is a **beamlet-resolved
dose influence matrix (Dij)**, computed on CPU and CUDA GPU from a single physics source.

The beam modalities are organised in **arms**. An arm has its own transport and data and
shares the grid, the RNG, the scoring conventions and the rules in this file:

| Arm | Beams in scope | State |
|---|---|---|
| Photon | 1 to 20 MeV | supported |
| Electron | up to very-high-energy electrons (VHEE, roughly 50 to 250 MeV) as scanned pencil beams | supported, not certified |
| Proton | scanned pencil beams of therapeutic energy | prototype, not certified |
| Ion | heavier ions of therapeutic energy, carbon first | planned; electromagnetic transport only |

Section 7 says how an arm is certified, and section 8 what each still lacks. Photon and
electron transport is DPM-class: macroscopic condensed-history electron transport with
aggressive step sizes in low-Z media, its physics models chosen per run (section 2.10).

It is **not** a general-purpose Monte Carlo code and must not grow into one: every arm
transports what a treatment plan's dose needs, on a voxel grid. Photon dose in a **static
magnetic field** (MR-linac geometries) is in scope: the field is world data handed to the
engine (section 2.10), never a run option.

Target accuracy: approximately 2 to 3 percent per-beamlet statistical uncertainty (1 sigma) in
the high-dose region.

---

## 2. The non-negotiable rules

### 2.1 Test first, always

Red, then green, then refactor. No physics code is written without a failing test that
motivates it. This is not a stylistic preference: on a stochastic code, an untested routine
is indistinguishable from a subtly wrong one.

### 2.2 The `ref` backend is the oracle

`pyradmc/backends/ref/` is a pure-NumPy, single-history-at-a-time implementation. It is
never optimized. Every other backend is validated against it.

**Never resolve a reference-vs-backend discrepancy by adjusting the reference.** If the
reference is wrong, that is its own commit, with its own analytic or literature justification
in the commit message. Adjusting the oracle to match the thing being tested destroys the only
correctness anchor the project has.

### 2.3 There is no cross-target bit-reproducibility

Atomic float accumulation is non-associative and CPU/GPU transcendental intrinsics differ.
CPU and GPU results **will never be bit-identical**, and no amount of care will make them so.

- *Within* one target, one seed, one thread count: bit-reproducible. Enforce this.
- *Across* targets: statistical equivalence only.

Never write `assert_allclose` between a CPU and a GPU dose distribution with a tight tolerance.
Never write an exact-equality assertion across targets. If you find yourself wanting to, the
test is asking the wrong question.

### 2.4 Statistical tests require a statistical mindset

A test that fails once in twenty runs at k = 2 sigma **is working correctly**. That is what
k = 2 means.

Seeds and thread counts are fixed in the fast test tiers precisely so that this does not become
a source of noise. Therefore:

- If a fast-tier statistical test flakes, the seed is not actually fixed. Find out why.
- **Never loosen a tolerance to make a flake go away** without first establishing that the seed
  is fixed and the failure is reproducible.
- Never increase history counts to make a test pass. That hides a bias behind reduced variance.

**Pre-declared retries are the one sanctioned way to buy a lower false-alarm rate
(maintainer decision 2026-12-09).** A test may be given a fixed number of attempts at
seeds `SEED + 104729 k` (`calibrated_retry` and `run_calibrated` in `tests/conftest.py`);
it fails only if every attempt fails, and every retry is reported as a
`StatisticalRetryWarning` naming the test, the seed and the p-value. This is not seed
shopping, and it holds only under all of these:

- the seeds and the number of attempts are fixed in the code before any result is seen;
  a retry runs only after a failure, so a first-attempt pass is one run;
- the per-run false-alarm rate is *measured* (a joint seed scan of at least 100 seeds, or
  a resampling of measured batches), recorded in the test's docstring, and is what the
  attempts are computed from, never the nominal alpha;
- the attempts are independent runs of a calibrated statistic: the effective rate
  `rate ** attempts` means nothing for a statistic whose null is wrong (one that fails
  "too often" because it ignores correlations or skew is fixed, not retried);
- it pays in power: a detection probability `P` per run becomes about `P ** attempts`, so
  a retried test needs a per-run power near 1 for the bias it exists to catch, measured
  and recorded with the rate.

Never retry a test that fails reproducibly, or one whose failures were not shown to match
its measured null rate: that hides a bias exactly as more histories would. A suite whose
log shows retries often is a signal to investigate, not to raise the count.

Every Monte Carlo test needs an uncertainty estimate. Dose **and** dose-squared are scored per
batch so that sigma is always available. This is required infrastructure, not an optimization.

### 2.5 Physics functions are pure, scalar, and allocation-free

Everything in `pyradmc/physics/` is a pure function of scalars and passed-in array handles.
No allocation. No Python objects. No branching on types. No global state. No RNG construction
inside the function; the RNG state is passed in.

This is what allows the same source to compile under `@wp.func` for both CPU and CUDA, and to
run under NumPy in the reference backend.

Violating example, do not do this:

```python
def sample_compton(energy, rng):
    directions = np.zeros(3)          # allocation
    if isinstance(energy, np.ndarray): # branching on type
        ...
    u = np.random.uniform()            # global RNG state
    return directions
```

Correct shape:

```python
def sample_compton_energy_ratio(energy: float, rng_state) -> float:
    """Sample the scattered/incident photon energy ratio via Kahn rejection.

    Kahn (1956); see also Salvat et al., PENELOPE-2018, sec. 2.3.
    Valid for E below approximately 3 MeV; above that, Koblinger is preferred.
    """
    ...
```

If a routine cannot be written this way, it does not belong in `physics/`.

### 2.6 Cross-sections and RNG are always accessed through interfaces

`data/interface.py` and `rng/interface.py` define the only permitted access paths.

No physics routine ever hardcodes a cross-section formula. The analytic backend is one
implementation of `CrossSectionSource`; the tabulated backend is another. This is what makes
the analytic-now, tabulated-later plan work without a rewrite. For protons and ions the same
role is `IonDataSource`'s (`data/ions/source.py`), with `InelasticModel` for the products of
nuclear reactions.

**Evaluated data libraries are not shipped, nuclear data included (maintainer decision
2026-12-29).** A library that can be downloaded is fetched on the user's machine, checked
against a pinned SHA-256, compiled and cached there, as the EPICS set is. One that is already
installed, such as a Geant4 data directory, is found through an argument or an environment
variable. Every arm must run without either, on its analytic source. For protons and ions that
source holds formulas and fitted constants, each with its provenance and the script that fits
it. A table goes in only where a formula cannot do the job, its licence is permissive, and
the values are regenerated or rebinned rather than copied.

No physics routine ever sees the difference between the Warp stream and a host generator.
It calls `uniform(state)` and nothing else.

### 2.7 Tabulated data: integrate products, not bin means

When integrating stopping-power-weighted quantities over energy spectra, evaluating separately
averaged bin quantities at bin centers discards the within-bin covariance between the stopping
power and the looked-up quantity. Sub-grid integration of the **product** is required.

This is test-pinned in `tests/unit/test_interface_contracts.py::test_product_integration_beats_bin_center_evaluation`. That test may not be weakened.

### 2.8 Cutoffs and thresholds are accuracy-defining

`ECUT` (electron production/transport cutoff, default 200 keV kinetic), `PCUT` (photon cutoff,
default 50 keV), and the **Dij truncation threshold** (default 1e-4 relative to the beamlet
column maximum, since 2026-12-10; it was 1e-3 for photons) are not tuning knobs.

Never change a default silently. A change requires a test demonstrating its dosimetric effect.

The Dij truncation threshold in particular is a physics decision disguised as a memory
optimization: it biases the low-dose tail, which is exactly where NTCP and LET-guided
objectives operate. It is tested against **DVH endpoints**, never against a matrix norm.

What happens below the threshold is the second half of that decision,
`truncation_mode`: `"hard"` (the default) drops the entries, `"stochastic"` plays
Russian roulette on them (section 8 states both rules and what each costs). Summed over
many overlapping beamlets, the hard rule's bias reaches the high-dose region too, and
it grows with the histories per beamlet. The default mode is as accuracy-defining as
the threshold, and changing either is a maintainer decision under the same rule.

### 2.9 Every approximation is documented where it is implemented

Docstrings carry the governing equation and a DOI-cited reference. Stated approximations
(no fluorescence; no Rayleigh by default; positron annihilation at rest) are named explicitly
at the point of implementation, not buried in a design document.

### 2.10 Physics models are selected per process; `"auto"` is the certified path

A process may have more than one model. Which one runs is chosen per process through
``PhysicsOptions`` (``pyradmc/physics_options.py``), the engines' ``physics`` argument:
each field is ``"auto"`` or the name of a registered model. Selectable physics multiplies
the configurations a backend-equivalence test must cover and invites silent
misconfiguration downstream, so it is held to these rules:

- **``"auto"`` is the default and the certified path.** It is resolved once per run from
  the run configuration — the source's maximum energy and primary kinds — by one pure
  function reading one table (``resolve_physics``, ``PHYSICS_MODELS``). The validation
  tier certifies what ``"auto"`` resolves to. The resolved models and the reason are
  logged once and recorded in the result's provenance.
- **An explicit model is the user's responsibility.** Any user may pin a process to a
  registered model. Nothing certifies that choice for their problem.
- **Every registered model is validated on its own**, reference against backend, with the
  oracles of section 4. A name enters ``PHYSICS_MODELS`` only with both backends
  implementing it; a backend refuses a model it lacks and never runs another in its place.
  What belongs to one piece of physics is one option: Bhabha scattering and annihilation
  in flight are a single positron model.
- **What ``"auto"`` resolves to is accuracy-defining** (section 2.8). Changing a row's
  choice, or ``HIGH_ENERGY_PHYSICS_THRESHOLD_MEV``, needs a test showing the dosimetric
  effect. An approximation is still retired by replacing it as what ``"auto"`` selects,
  not by leaving users to find the option.
- The transport loop is **channel-complete**: it samples every interaction channel the
  ``CrossSectionSource`` reports as nonzero. Enabling a channel (e.g. Rayleigh)
  is a data change in the backend, not a physics option.
- **The world is engine data, not a physics option.** The grid, the cross-section
  source, a static magnetic field and the exterior-air map are handed to the engine
  when it is built; none of them is a run argument and none is a `PhysicsOptions`
  field.
- Nothing else is a per-run physics choice. Cutoffs and variance-reduction parameters are
  project-wide values, and any other option that changes what is transported is a **test
  instrument** — it exists so a test can isolate one piece of physics or sampling, like the
  engine's KERMA mode (``transport_electrons``) or ``run_dij``'s ``correlated=False``
  independent-sampling mode (the shipped Dij is correlated; the independent mapping survives
  only to isolate column independence for the fluence-sum test) — and each must say so in
  its docstring.

---

## 3. Architecture

```
pyradmc/
  physics/     pure scalar functions: sampling, kinematics, energy loss
  data/        CrossSectionSource interface; analytic and tabulated backends; materials
    ions/      IonDataSource interface; species, stopping, nuclear models, ion tables
  geometry/    rectilinear voxel grid, Woodcock majorant, Source/BeamletSource interface,
               static magnetic field (MagneticField + the pure scalar lookup)
  transport/   photon, electron and ion step loops, particle queues
  scoring/     dose scoring, batched Dij assembly
  rng/         RNG interface and per-target shims
  adapters/    optional, out-of-core bridges (CT image; the pyRadPlan adapter, later)
  backends/
    ref/       pure NumPy oracle; never optimized
    warp/      production; targets cpu and cuda from one source
```

Backend code contains **launch and memory management only**. Physics lives in `physics/`.
If you are writing a sampling routine inside `backends/`, stop.

**Sources are user-extensible** (`geometry/source.py`): the sanctioned extension point is
subclassing `Source` (open field) or `BeamletSource` (Dij) and implementing `emit` +
`max_energy`. The reference backend runs it directly; a device backend gets it for free
via the default `sample_batch` host **pre-sampling** route, or in-kernel via an optional
`warp_sampler`/`warp_beamlet_sampler` `@wp.func`. Do **not** re-add closed
`isinstance` dispatch that rejects unknown sources.

---

## 4. Test tiers

Keep the loop fast or TDD dies.

| Tier | Runtime | When | Content |
|---|---|---|---|
| `tests/unit` | ms | every save | sampling distributions, cross-section values, table integration |
| `tests/physics` | ms | every save | single-interaction kinematics, conservation laws, property-based |
| `tests/integration` | s | every commit | tiny phantoms (16^3), low statistics, loose tolerances |
| `tests/dij` | s | every commit | Dij consistency, truncation, fluence-sum |
| `tests/validation` | min | nightly / tag | PDD and profiles vs. published data; heterogeneous slabs |
| `tests/perf` | min | nightly | benchmarks with recorded baselines; alerts, not pass/fail |

Default `pytest` run executes `unit`, `physics`, `integration`, `dij`. The slow tiers are
opt-in via markers.

### Preferred statistical oracles, in order

1. **Chi-squared over a region of interest**, reported with a p-value. This is the *detection*
   oracle. It aggregates evidence across voxels and is therefore far more powerful than
   tail-counting against small systematic bias, which is the failure mode that matters here.
2. **Voxelwise z-score outlier count**, binomially tested. This is the *diagnostic* oracle: it
   tells you *where* a discrepancy lives, which chi-squared does not. Use it after chi-squared
   fails, not instead of it.
3. **Gamma index** only in `tests/validation`, against published data, where it is the field
   convention. It is a poor unit-test oracle: expensive, and its failure mode is uninformative.

**Measured power** on 20000 voxels at 2 percent per-voxel sigma, alpha = 0.01 (reproduce with
`tests/unit/test_oracle_power.py`):

| Uniform bias | in units of sigma_voxel | chi-squared | z-score count |
|---|---|---|---|
| 1.0 % | 0.50 | caught | caught |
| 0.5 % | 0.25 | caught | **missed** |
| 0.2 % | 0.10 | missed | missed |

Both oracles catch localized bias (a few percent of voxels shifted by >3 sigma) reliably.
Neither sees a uniform bias below roughly 0.1 sigma_voxel at this voxel count; **increase the
voxel count or the region of interest, never the tolerance,** if you need to resolve smaller
systematic effects. The detection floor scales as 1/sqrt(n_voxels).

This ordering was established empirically, not assumed. Do not reorder it without rerunning
`test_oracle_power.py`.

**The voxel oracles assume independent voxels.** Neighbouring voxels share histories; on
a small grid with few voxels that correlation alone takes the batched chi-squared from
1 % to 2.5 % false alarms, and sparse, zero-inflated voxels make it worse
(docs/decisions.md, "The bath's grid faces, Warp against the reference"). There, compare
blocks of voxels with their batch covariance (`assert_hotelling_consistent_batched`,
one independent run per batch, more batches than blocks), and measure the test's
false-alarm rate before trusting it. Pre-declared retries (section 2.4) come after that
measurement, never instead of it.

---

## 5. Working style

- Small commits. One conceptual change each. Commit message states the physics, not the
  diff, in the convention of section 9.
- Type annotations everywhere outside kernels. `mypy --strict` gates non-kernel code.
  Warp kernels are exempt; mark them. Coverage exempts them too (`exclude_also` on
  `@wp.kernel` / `@wp.func` in pyproject.toml): Warp compiles those bodies from the
  AST and they never run as Python, so a "missing" kernel line is not a missing test.
  A kernel a factory compiles by calling `wp.kernel(...)` on a nested `def` has no
  decorator to match; its `def` line carries the marker comment
  `# Warp kernel body: compiled from its AST, never run as Python` instead.
- `ruff` for lint and format. No manual formatting debates.
- Library output goes through `logging.getLogger(__name__)`; `warnings.warn` is reserved for
  result caveats and API misuse. No `print` in `pyradmc/` (ruff `T20` enforces this), and no
  handlers/`basicConfig` outside a `__main__` CLI entry — verbosity belongs to the consumer.
- Do not add a dependency without asking. The permissive-licensing constraint is the reason this
  project exists; **check the license of anything you propose to add**, and say what it is.
- Do not add features that are not on the phase plan. If something seems necessary, say so and
  wait.

## 6. Things that are explicitly out of scope

- **Denoising the Dij.** Statistical noise in Dij is not benign for optimization: the optimizer
  exploits it. Denoising suppresses variance but introduces spatially correlated bias, which the
  optimizer then exploits instead. Do not add it.
- General-purpose geometry (CSG, meshes). Rectilinear voxel grids only.
- Neutron primary beams. Neutrons are transported only as secondaries of a proton or ion
  beam, for the dose they carry.
- Any dependency on pyRadPlan inside the core. The adapter is a separate, later, optional module.

---


## 7. Scope, releases, and how work is accepted

Development is no longer organised into numbered phases. What existed as a phase gate is
now two ordinary questions, asked per change:

1. **Is it in scope?** Section 6 says what never is. Beyond that: this is a dose engine for
   treatment planning with the arms of section 1. A change that makes it a general-purpose
   Monte Carlo code, or that adds an arm, needs the maintainer's agreement before it is
   written, not after.
2. **Is it demonstrated?** A change that adds a capability a user would reach for ships
   with a runnable script under `examples/` that exercises it on a small but physically
   meaningful problem and saves an intuitive figure beside itself — a depth-dose curve
   reads; a printed array does not. Examples run manually, not in CI; keep each under a
   minute on a laptop. A change that alters an accuracy-defining default (section 2.8)
   additionally ships with the measurement that justifies it.

**Arms are certified one by one (maintainer decision 2026-12-29).** An arm is certified when
it has been validated against at least one general-purpose Monte Carlo code (EGSnrc, Geant4
or TOPAS, FLUKA, PENELOPE, MCNP) *and* against measurements. Agreement with another code comes
first and is always required; measurements are added as they become available, and until they
are, the documentation names the code an arm was compared with and does not call it certified.
A certificate covers the energies, media and quantities that were compared and nothing else:
LET and RBE are certified separately from dose. Agreement of the backends with each other is
not evidence for either. What each arm has passed is listed in `docs/validation.md`;
declaring one certified is the maintainer's decision.

Documentation is part of the change, not a follow-up: the README status and capability
list, the docs under `docs/`, and any docstring, comment or test skip-reason the change
has made stale.

Where the gates run: the pre-commit hook (`pre-commit install`, then
`pre-commit run --all-files`) carries the
fast, file-scoped checks — ruff, formatting, `mypy --strict`, file hygiene. It runs **no
tests**, on purpose: a gate slow enough to be resented is a gate that gets bypassed. CI
runs the fast tiers on every push to `main` and `develop` (GitHub Actions and GitLab CI),
and the validation tier on a schedule. Run `pytest` yourself before pushing; do not
rely on the hook to catch a broken test.

Releases are semantic-versioned from `pyradmc.__version__` and cut by the release-candidate
flow of section 9.4; the release workflow refuses a tag that disagrees with `__version__`
or with `CITATION.cff`. Before a release, `pytest -m ""` passes (including the validation
tier), `CHANGELOG.md` records what changed, and anything in section 8 that the release
resolves is struck from it. Publication happens only from GitHub — the GitLab mirror's CI
validates and never deploys, so two pipelines can never race to upload the same version.

Historical decision records — including the measured negative results behind several
current defaults — are in `docs/decisions.md`.

## 8. Known limitations and standing constraints

These outlive the work that produced them. Each is a live constraint, not history.

- **A quadrature plan-dose sigma from a correlated Dij is a lower bound, not an
  estimate, and for a region aggregate it is far too low.** Under correlated sampling,
  the shipped default, columns are statistically *dependent*: corresponding histories
  of every beamlet replay one random sequence. Per-column sigmas stay valid (per-beamlet
  QA is unaffected) and `variance_csc()` exports them with a warning. But `variance @
  w**2` for a plan omits the covariance and under-reports its noise.
  - *Per voxel* the shortfall is modest and grows with beamlet resolution: 1.02 (2 cm
    beamlets), 1.07 (1 cm) and 1.4 to 1.6 (0.5 cm) in variance, 6 MeV in water
    (`examples/dij_plan_sigma_demo.py`).
  - *For a region aggregate*, such as a mean dose, an integral dose or a DVH point, the
    covariance is shared by every column and does not average out. The aggregate keeps
    roughly the noise of one beamlet's histories instead of all of them. At equal
    total histories, a target mean's variance is 6 / 24 / 100 times an independent
    Dij's at 2 / 1 / 0.5 cm, the body integral's 13 / 48 / 230 times. Separate
    `run_dij` calls with one seed couple their fields the same way (docs/decisions.md,
    "Correlated sampling and region aggregates", 2026-12-10; TG-119 showed the same
    tenfold spread).
  - Never apply the per-voxel factor to an aggregate. Propagated with independent
    voxels, the per-voxel variances under-report a correlated plan's target mean 5 to
    22 times in sigma. Only the bound with every voxel moving together stays above
    the means. At 5 mm it no longer reliably covers D98: the true spread was 0.95 and
    1.09 times that bound.

  The same quadrature from an *independent* Dij (`correlated=False`, a different seed
  per call) is exact per voxel, and equals the batch sigma of a direct forward run. The
  correlation is what makes comparisons *between beamlets* precise, which the optimizer
  trades on: their variance falls to 0.05 to 0.1 of independent. A plan difference
  after a weight change is not quieter (measured, not pinned). The beamlet comparison,
  the per-voxel shortfall and the aggregate effect are pinned on the reference engine in
  `tests/dij/test_dij_correlated.py`. The library does not combine columns or voxels
  itself. **The exact route for a linear aggregate is the region tallies**
  (maintainer decision 2026-12-10): `run_dij(..., region_masks={name: mask})` keeps
  every column's per-batch dose summed over each region, and `DijResult.region_dose`
  returns a plan's region mean or sum with a sigma from the batches, every
  covariance included, in either mode. Batches draw disjoint streams (pinned), so
  they are independent realizations of the whole matrix. The tally is scored from
  the untruncated batch dose, so it estimates the physics; the stored matrix differs
  from it by the truncation. It does not cover DVH points, which are not linear in
  the columns. With masks the run costs 1 to 3 % on CUDA (one to five regions,
  docs/decisions.md, "Region tallies"); without masks nothing extra runs, and the
  default path must stay that way (the region kernels live in `pyradmc/backends/warp/region_tally.py`,
  outside `kernels` and `Tables`).
- **The 2 %/2 mm PDD gate is blocked on the benchmark, not on the data layer.** The
  validation tier gates at 5 %/3 mm against the EGSnrc curves. 2 %/2 mm was measured and is
  not reachable against this file: the limiter is the benchmark's missing geometry and
  transport metadata (see `tests/validation/data/README.md`), demonstrated by the fact that
  widening the phantom toward the infinite-field limit makes the deep-tail residual worse.
  Do not loosen the 5 %/3 mm gate, and do not "fix" this with a different data layer; a
  genuine 2 %/2 mm gate awaits a fully specified benchmark.
- **Compton splitting stays off.** `PHOTON_SPLIT_N` ships at 1 (analog). The `N > 1` path is
  test-pinned via the `N = 2` instrument but dormant. Its efficiency figure of merit was
  measured below 1 on both the analytic-water Dij and a phase-space source (0.75, 0.48,
  0.28 at `N = 2, 4, 8`), and it cannot reach the low-dose tail. Turning it on requires a
  new measurement, not an argument. The soft-photon roulette stays always-on regardless.
- **Enabling a coherent channel requires a coherent-free decomposition.** The analytic
  source is now calibrated channel by channel against XCOM's coherent-free values, for
  every material, so a coherent channel would add to its totals, not double-count. (Until
  2026-12-03 its water pair channel was fitted to totals that *included* coherent
  scattering, which is what this constraint guarded.) Adding a
  real coherent channel without recalibrating pair against coherent-free totals
  double-counts attenuation. A backend must take its channels from one consistent
  decomposition of the same library.
- **Electron beams, VHEE included, are in scope but not certified.** The high-energy
  models are validated reference against backend (section 2.10), and the energy domain
  refuses data that does not reach a source. The external evidence is pencil beams
  against TOPAS: depth doses at 6, 15 and 150 MeV and widths in water at 100 to 200 MeV
  (docs/validation.md, "Electron pencil beams against TOPAS"). Only the 15 MeV depth dose
  in water is in the validation tier. No clinical
  field, plan or measurement has been compared. Certifying electron beams is the
  maintainer's decision; until then an electron-beam dose is research output, and the
  documentation says so wherever it describes one.
- **Proton and ion beams are in scope but not certified; protons are a prototype.** The only
  external evidence is five pencil beams of 100 to 200 MeV in water, bone and lung slabs
  against TOPAS (docs/proton-prototype.md). Much of the proton nuclear data is fitted to
  Geant4, which TOPAS runs, so that comparison tests the transport more than the data, and
  a second code or a measurement counts for more than another TOPAS case. No measurement and
  no patient CT has been compared, and the prototype is not part of the public API. Heavier
  ions lose energy and scatter but have no nuclear reactions, hence no fragments: a
  carbon dose is a demonstration, not an estimate.
- **Outside the grid is vacuum unless an `AirGap` says otherwise; a forward run
  transports the air and a Dij crosses it analytically.** With an `AirGap` (world data,
  section 2.10) the `air_gap` process decides how the air is crossed, and `"auto"`
  takes the maintainer's split: `"transport"` for `run`, `"analytic"` for `run_dij`.
  `"transport"` steps photons, electrons and positrons through the air box with the
  voxels' physics, in and out of the grid, and books what is left in the air as
  escaped. Its approximations are named in `pyradmc/transport/electron.py`: the air is
  field-free, and a substep there is limited by the energy fraction, the region's
  surface and the AirGap's `max_substep` (default `AIR_SUBSTEP_MAX_CM`, 5 cm,
  accuracy-defining; its docstring in `pyradmc/geometry/air_gap.py` has the measured
  convergence of the lateral spread) instead of voxel faces. Against water
  voxels, a water box gives +0.4 to +0.7 % in the deeper layers of a 10 MeV electron
  field at the shipped substep fraction, the size of the voxels' own dependence on
  voxel size, and agrees within 0.15 % at fraction 0.05
  (`tests/validation/test_air_gap_transport_converged.py`). `"analytic"` is one sampled
  Fermi-Eyges step per charged particle with the CSDA loss; its approximations are
  named in `pyradmc/physics/air.py`: Gaussian scattering at one energy and the
  ECUT-restricted scattering power (a few percent less variance than transported air),
  no straggling, no secondaries made in the air (so no air-generated delta rays reach
  the skin), photons crossing as vacuum, and no return of a particle that leaves the
  grid. A plan optimized on the Dij and recalculated forward therefore differs by what
  the analytic model leaves out; measure that difference on a clinical plan before
  calling either certified. The 5 cm default was confirmed by the maintainer
  (2026-12-04) and made configurable per air gap (`AirGap.max_substep`); a different
  value needs the docstring's measurement repeated.
- **Photonuclear and electronuclear interactions are not modelled** (maintainer decision,
  2026-12-02). An order-of-magnitude estimate, not a measurement, puts the dose they
  carry below 0.1 % of the total in a VHEE beam in tissue. Oxygen's photonuclear
  cross-section integrates to about 0.24 b MeV over the giant dipole resonance (the
  Thomas-Reiche-Kuhn sum rule) and at most about 0.5 b MeV up to the pion threshold,
  against about 0.5 b per water molecule of atomic cross-section from 20 to 200 MeV.
  Over a bremsstrahlung spectrum up to 100 to 200 MeV, that is 0.5 to 1 % of the
  interacting photon energy. About half of each such event's energy leaves as binding
  energy and neutrons. Photons carry on the order of a tenth of the dose. Electronuclear
  reactions, through the electron's virtual-photon flux, are about 4 % of the
  photonuclear rate over 20 cm of water. Modelling them would need nuclear data, a
  neutron transport and evaporation products: a general-purpose code (section 1).
  Neutron dose outside the field is a radiation-protection question this engine does not
  answer. A measured bound (pyRadMC's photon spectrum folded with evaluated photonuclear
  data) belongs with the external benchmark. In beam-line components of high Z, such as
  tungsten, the photonuclear share is larger; they are outside the transport grid.
- **Bremsstrahlung is `"bethe-heitler"` at every energy (maintainer decision 2026-12-22).**
  The 1/k spectrum (`"thin-target"`) radiates the right energy in too few, too hard photons:
  a 15 MeV electron beam in water runs 0.57 mm too deep in R50 against TOPAS, 0.08 mm short
  with the screened spectrum. `tests/validation/test_electron_depth_dose_topas.py` gates it.
  A depth dose that is too deep at the right mean energy loss is a straggling question:
  compare exit-energy spectra behind a slab before touching scattering or stopping powers.
- **Pair sharing is `"bethe-heitler"` and the positron `"bhabha-in-flight"` at every energy
  (maintainer decision 2026-12-23).** The simple ones, `"uniform-split"` (kinetic energy
  shared uniformly, both leptons forward) and `"moller-at-rest"` (a positron transported as
  an electron, annihilating only at rest), leave the build-up of 18 MeV photons in water
  1.6 % low against TOPAS; the detailed pair is within 0.6 % in every depth window
  (`tests/validation/test_photon_depth_dose_topas.py`). They act in opposite directions, so
  one alone is worse than both: change them together. The simple ones stay registered, and
  are documented as a reasonable explicit choice for photon beams below about 10 MV
  (at most 0.14 % of the maximum dose at 6 MV, for 4 % of the run time). A test that needs
  them names them; `CLINICAL_PHYSICS` no longer means them. What stays approximate under
  each is named
  where it is implemented and listed in `docs/decisions.md`: under `"bhabha-in-flight"`
  the substep length, multiple scattering, radiative stopping and the dose-to-water
  stopping ratio are still the electron's, and one- and three-photon annihilation are
  neglected; under `"bethe-heitler"` pair sharing is uniform below 2 MeV, triplet
  production is not distinguished, the mixture rule is EGS4's effective Z, the two
  lepton angles are independent, and the Coulomb correction switches on at 50 MeV.
- **A run that starts positrons under `"bhabha-in-flight"` needs data 0.77 MeV above its
  source.** Annihilation in flight is the one process whose secondary can be harder than
  anything the source emits; `run_energy_ceiling` is what both engines size tables to and
  check the energy domain against. Any future process that can do the same (it would have
  to add rest mass) belongs in that function, not in a table margin.
- **The Dij has two truncation modes; neither is free, and the default stays `"hard"`,
  at 1e-4 for photon, electron and positron beamlets alike.** With
  `t = truncation * column_max` (default resolved per call from the source's primary
  kinds by `pyradmc.scoring.dij.resolve_truncation`: `DIJ_TRUNCATION_RELATIVE` = 1e-4,
  or `DIJ_TRUNCATION_RELATIVE_CHARGED` = 1e-4 as soon as a primary is charged; two
  constants so the modalities can differ again by a measured decision),
  an entry with `m >= t` is kept unchanged in both modes; the modes differ below `t`.
  Changing the default mode or threshold is a maintainer decision (section 2.8). Both
  sides, measured:
  - **`"hard"` drops every entry below `t`, and the dose it removes grows with the
    histories per beamlet.** At low statistics a lone hit in a tail voxel clears `t`
    and survives; at high statistics the tail converges below `t` and is dropped
    whole. At 1e-3, on a TG-119 arc, truncated over untruncated at 20k / 40k / 80k / 160k
    histories per beamlet: body 0.992 / 0.979 / 0.947 / 0.894, target 0.997 / 0.992 /
    0.980 / 0.962, while the untruncated matrix is independent of the histories within
    0.03 %. A 400-beamlet 10 x 10 cm field in water keeps 0.953 of the plan dose at 20k
    and 0.937 at 80k, and 0.988 / 0.983 even above 50 % of the maximum
    (`examples/dij_truncation_demo.py`). A result computed at one history count does
    not carry the truncation bias of another.
  - **`"stochastic"` keeps a tail entry with probability `m / t` and stores it as
    exactly `t`,** otherwise drops it, with stored sigma `sqrt(s^2 t / m + t (t - m))`.
    The stored value has expectation `m`, so every column sum and plan dose of
    non-negative scores is unbiased at every history count, and the expected stored
    variance is the entry's total variance `s^2 + m (t - m)`: a survivor's sigma is
    right for quadrature and linear uses, not a per-entry standard error. This is the
    importance sampling of the dose calculation
    matrix of Thieke, Nill, Oelfke, Bortfeld, Med. Phys. 29 (2002) 676,
    doi:10.1118/1.1469633, with one definition,
    `pyradmc.physics.roulette.roulette_dij_entry`, applied by the host assembler and the
    Warp kernels. The uniform for voxel `v` of column `j` is keyed on
    `(seed ^ DIJ_ROULETTE_SALT, global column j, v)`: invariant to grouping, chunking,
    batch lanes and sharding, independent between columns (also for a correlated Dij),
    and off every transport stream of the seed. The column index is the one within a
    call, so separate `run_dij` calls with the same seed share their roulette draws
    column by column, as they share their transport streams. **Its cost is per-voxel
    noise that does not fall with the histories**: the roulette adds
    `sum_j w_j^2 m (t - m)` to a plan's variance (pinned exactly,
    `TestPlanQuadrature`). On the 400-beamlet field at 80k histories per beamlet it
    exceeds the Monte Carlo sigma below about 3 % of the plan maximum (42 % against
    11 % of the local dose at 0.03-0.1 %, 6 % against 4 % at 1-3 %) and is a sixth of
    it above 30 % (0.13 % against 0.81 %); at 20k the crossover lies between 0.3 and
    1 % of the maximum. Where a plan's dose is of the order of `t`, DVH percentiles
    are dominated by that noise (a four-beamlet reference plan moved its low-dose D50
    by its own size); linear endpoints such as a mean dose stay unbiased.
    The matrix keeps 1.5 to 3 times the entries of the hard rule on that field.
  - **Both modes drop negative entries**, at every threshold including 0, and take
    `column_max` from the positive part: a signed column (negative-weight sources)
    loses its negative part whatever the statistics. Every unbiasedness statement here
    is for non-negative scores.
  - **At VHEE energies the hard bias saturates instead of growing, and is why charged
    beamlets default to 1e-4** (maintainer decision 2026-12-04, docs/decisions.md "Dij
    size and truncation at VHEE energies"). A VHEE column puts about 96 % of itself
    above 1e-3; above about 3e4 histories the cut is a fixed offset: a 400-spot plan
    loses 1.1 to 2.1 % of the prescription in the target at 100 to 250 MeV and 3 to 5 %
    of the integral dose at 1e-3, and under 0.1 % / about 0.4 % at 1e-4, for 2.1 to 3.3
    times the entries.
  - **Photon beamlets default to 1e-4 too** (maintainer decision 2026-12-10,
    docs/decisions.md "Photon Dij truncation on a clinical plan"). A 5 mm 6 MV column
    carries a broad scatter tail, so at 1e-3 the hard bias saturates late and high: on
    TG-119 (nine fields, 3 mm voxels) it removed 3 to 8 % of the target dose at
    realistic statistics, 1e5 to 5e5 histories per beamlet (1 % plan sigma in the target
    at 4e5), rising to a plateau near 9.4 % above 1e6, and a plan optimized on it
    delivered 5 to 6 % more to the target than it showed. The VHEE study's 8 to 12 % at
    1e6 is the same curve read at more histories and a deeper target. At 1e-4 the
    target and core move by at most 0.24 % of the prescription (about 0.5 % at the
    plateau). The lung repeat (a 7-field plan in the perf tier's thorax, lung density
    0.25) moved them by at most 0.05 %, so the heterogeneous plan was not less forgiving
    there. The low-dose bands still read low and grow with the histories (1-10 % of Rx:
    2.6 / 6.6 / 15 % at 2e5 / 4e5 / 8e5 on TG-119), and the matrix holds about 9 times
    the 1e-3 entries at 4e5 (6.8 GB for nine fields, 27 GB for a 36-beam arc).
    Stochastic 3e-4 was measured as the unbiased alternative at about the same size
    (noise below the Monte Carlo sigma up to 8e5) and not chosen. The DVH effect is
    pinned in `tests/dij/test_dij_truncation_dvh.py`.

  Neither mode is recommended here: the choice trades a measured bias against a
  measured noise, and is the planner's and the maintainer's. These details bind the
  implementation:
  - Host and device draw independently: the host assembler from the NumPy stream
    `(seed ^ DIJ_ROULETTE_SALT, j)`, the device from `keyed_uniform`, a 24-bit counter
    hash: the keep probability is rounded up to the 2^-24 grid, so a tail entry is
    biased upward by at most `t * 2^-24` and one with `m < t * 2^-24` is kept with
    probability 2^-24. The host/device
    byte-identity of the Dij (`test_device_dij_equals_host_dij`, the device-reduction
    tests) holds in the hard mode only; in the stochastic mode the two agree
    statistically, never bitwise, and no test may assert otherwise.
  - `pyradmc/backends/warp/sparsify.py` compiles **without** `fast_math`. Its count and
    compaction passes must reach the same decision for every entry, or the compaction
    writes outside the extents the count sized; IEEE semantics guarantee that, while
    fast-math lets each kernel's compilation rewrite `u < m / t` on its own.
  - Only the chunked truncation kernels have stochastic variants; the serial hard
    kernels are retained as the hard mode's oracle.
  - Float64 in single-source physics: `roulette_dij_entry` works on float64 dose maps,
    so it is annotated with `pyradmc.data.handles.Float64` and writes every literal as
    `Float64(...)` — `float` on the host, `wp.float64` in kernels through the loader's
    handles shim. Warp types a bare literal as float32 and refuses to mix it with
    float64. Everything else in `physics/` stays plain `float` (float32 in kernels);
    use the alias only for a function whose data is float64.
  - Seeds: the device passes `seed ^ DIJ_ROULETTE_SALT` as a Warp int32 seed, so seeds
    of 2^31 and above wrap there exactly as they already do for transport.
- **A physics model must not slow the default path.** A run-time branch on the model,
  never taken, cost 7 to 8 % on CUDA in the electron kernel, and unread table fields on
  `Tables` 1 to 2 % (interleaved ratios, 2026-11-14; cause not established); one more
  unread `int` there, the air-gap code, cost 1.5 to 2 % (2026-12-04). So each model is
  compiled into a kernel of its own, and its tables and codes stay off `Tables`, whose
  field list is pinned. Before a model merges, re-measure the default path's timing
  ratio on CUDA; the CPU does not resolve these effects. Two processes of the same code
  differed by up to 3 % on runs under 0.2 s, so interleave at least three processes per
  version and compare process medians, and compare on identical data (a compiled
  table), since a data change changes the work (docs/decisions.md, 2026-12-04).
- **The field code is compiled only into the field kernel.** It alone held the electron
  kernel at about 230 registers per thread against about 130 without it; compiled out
  (`make_electron_kernel(..., field=False)`, chosen by `WarpEngine._field_kernel` for no
  field or an all-zero one), field-free runs take 0.60 (6 and 15 MeV electrons), 0.69
  (6 MeV photons) and 0.91 (200 MeV electrons) of the time on CUDA, dose bit-identical
  (docs/decisions.md, "The field code in a kernel of its own", 2026-12-18). Keep field
  code under `wp.static(with_field)`, and cost a new feature on both kernels: register
  count, not the work done, set the field-free path's speed here.
- **Under `"bhabha-in-flight"`, positrons run in a launch of their own.** Their code in the
  shared kernel cost every electron up to 1.5 times the run time. `kernels.splits_positrons`
  selects an electron-only and a positron-only kernel, launched at the same time on two CUDA
  streams: one after the other, the few positrons keep the device waiting for their longest
  history (docs/decisions.md, "Positrons in a kernel of their own", 2026-12-23). Keep
  positron-only code under `is_positron`, which the electron-only kernel compiles out, and
  keep both launches read-only on the queue they share.
- **Variance-reduction CPU cost is unmeasured under controlled conditions.** The development
  laptop's power state drifts by several times, so only interleaved-median *ratios* are
  trustworthy on it. GPU cost is neutral (a warp retires with its longest thread). Absolute
  CPU efficiency needs stable-power hardware. More generally: verify clock state before
  believing any timing measured on that machine.
- **A no-op cutoff or step-fraction change is not a no-op.** `ECUT`, `PCUT`, the Dij
  truncation threshold and the substep fraction are accuracy-defining (section 2.8).
  Changing one needs a test demonstrating the dosimetric effect, on realistic spectral and
  heterogeneous geometry — never on an analytic monoenergetic homogeneous phantom, which
  has been measured to be roughly twice as forgiving.
- **The gyration-angle cap is accuracy-defining too.** `LORENTZ_STEP_ANGLE_MAX` (0.2 rad
  per substep) is what keeps each straight chord on the gyration arc under a magnetic
  field; it is the value Malkov & Rogers validated for EGSnrc and it is gated here by the
  Fano test in a field (`tests/validation/test_fano_magnetic.py`). It binds below about
  1.5 MeV in tissue at 1.5 T and on every substep in air, where it replaces the voxel
  face as the limiter and multiplies the substep count. Changing it, or adding a
  low-density fast path, needs that gate and a measurement on realistic geometry.
- **A hinge chord stops at a voxel face; the nudge across it is charged in the new
  voxel.** The random hinge's second chord (and, under a field, the first) is truncated
  where it meets a face along its actual direction, the chords split only the path inside
  the voxel, and the micron a crossing particle is nudged by is a free move *along the
  face normal* (a direction-aligned micron is below a float32 ulp at grazing incidence and
  stalled GPU lanes 7.6x) that the next substep charges at the new voxel's density
  (`carry`); a chord cut at a face turns by the cut chord's gyration angle. Before this
  the engine gave an
  air-density gap 2.9 times the Fano dose per mass; after it the field-free residual at
  air contrast is a step-size effect of about -2 % at the shipped substep fraction for a
  thin gap, halving at 0.03 and within 1 % at 0.02. At VHEE energies every gap is thin
  where the substep is long: in the VHEE Fano fixture (lateral voxels 4 to 12 cm) the
  water-side substep reaches 4 to 10 g/cm², and a 2 or 5 cm gap reads -0.55 to -0.80 % at
  lung density (0.26), -0.8 to -1.1 % at a tenth and -1.2 to -1.5 % at air density at 50
  to 200 MeV. It shrinks toward zero with the fraction (-0.2 / -0.3 % at 0.01, 200 MeV),
  so it is convergence, not a bias (`tests/validation/test_fano_vhee.py`). In cubic
  voxels the face caps the substep instead and the residual follows the voxel: -0.2 to
  -0.3 % at 2.5 mm and lung density (50 to 100 MeV), barely moved by the fraction. On a
  realistic geometry (slab and thorax phantoms, 3 x 3 cm spot fields, 100 and 200 MeV,
  2.5 mm) fractions 0.20 to 0.02 agree within 0.03 % of the maximum in lung, at its
  interfaces and in bone, at 1.7 to 2.3 times the run time. Below 0.02 the dose moved by
  0.5 to 2.5 % of the maximum through a GS-table defect (next item); with that fixed it
  moves by 0.05 to 0.25 % in the regions and up to 0.7 % at single axis voxels, still
  without converging, once the fraction shortens a primary's substep below the face near
  an interface (docs/decisions.md, "Substep fraction at VHEE energies", repeat of
  2026-12-07; at 200 MeV the rest goes away when the clinical composition nodes are
  built in the planar form too). The fraction therefore stays 0.20; the maintainer's
  decision on a VHEE step limit now waits on the boundary handling, not on the GS
  tables. Any change to the
  boundary handling, the nudge or the chord split needs
  the three Fano gates in `tests/validation/test_fano_magnetic.py` (field, field-free,
  converged), the VHEE gates in `test_fano_vhee.py` and the fast-tier air-gap checks, on
  both loops.
- **The discrete-event flight is carried across substeps, in mean free paths
  (maintainer decision 2026-12-15).** Both loops draw the number of mean free paths
  to the next event once (`sample_mean_free_paths`). Each substep then spends it by the
  flight's cross-section times the path walked, both chords, cut or not. A fired event
  draws afresh. Never resample the flight per substep. A face cuts the chord at a point
  that depends on the flight through the hinge, so resampling drops events. A pencil
  along a voxel face then lost 10 % of its Moller and Bethe-Heitler events, and 4 % of
  the first centimetre's energy. Whatever new limit ends a substep must spend the
  flight the same way. The oracle is Wald's identity, expected events
  `sum rho sigma_i L_i`, on a particle along a face
  (`tests/integration/test_discrete_event_flight.py`, both loops).
- **Thin-target emission is charged over the walked path (maintainer decision
  2026-12-16).** The substep's emission uniform is compared against
  `walked_emission_probability`, which is the planned probability times walked over
  planned path. A cut second chord, the field's cut first chord, range-out, the air
  gap and exterior air all take that rule, in both loops. Never decide the emission
  on the planned path again: a pencil along a face then emitted 1.35 times the
  photons of its walked path. Whatever new limit ends a substep must charge the
  emission the same way. The oracle is Wald's identity on photons per walked path
  (`tests/integration/test_thin_target_emission.py`, which also checks the Warp
  kernel against the reference on escaped energy). docs/decisions.md, "Thin-target
  emission over the walked path".
- **A hinge chord is kept uncut at a face into a matching voxel, by default only for
  clinical electron runs (maintainer decisions 2026-12-18, 2026-12-19 and
  2026-12-21).** The deflection is
  set for the planned substep, so a chord cut short at a face on a regular lattice
  deflects too much per path walked: a pencil on a voxel corner reads 8 to 10 % low
  just past R50 on 2.5 to 5 mm voxels at 6 MeV, 2 to 4 % at 15 MeV, and a pencil on a
  centre or a broad field 1 to 4 %. With `matching_voxel_tolerance` a float `>= 0`
  (`run`, `run_dij`, `run_dij_device`, both engines, in the provenance), a chord walks
  on into every voxel of the substep's material whose density is within that relative
  tolerance of the substep's, and is cut at the first face whose next voxel does not
  match or that leaves the grid (`geometry.grid.chord_face_cut`); its loss is split
  at each face it crossed (`transport.electron.deposit_chord`). The same rule takes
  the field's first-chord cut. The substep cap, the nudge, the near-face stretch and
  the air region's surface are unchanged, and a non-matching face cuts exactly as
  before (the rule that closed the Fano test at air contrast). In homogeneous water at
  tolerance 0 the position dependence is gone (corner, centre and cell within 0.001),
  and what remains, -0.4 to +0.7 % in the falloff, is the step-size convergence the
  face cap gives (docs/decisions.md, "Chords across matching voxels").
  - **The default is `"auto"`** (2026-12-21, docs/decisions.md "The matching-voxel
    rule on by default for clinical electrons"): the rule on at
    `AUTO_MATCHING_VOXEL_TOLERANCE` = 0.05 when every primary kind of the run is an
    electron or a positron, the source's maximum energy is at or below
    `HIGH_ENERGY_PHYSICS_THRESHOLD_MEV` and there is no nonzero magnetic field; off
    (`None`) for every other run. One pure function decides it
    (`transport.electron.resolve_matching_voxel_tolerance`), called once per run by
    both engines with the energy test of `resolve_physics` and the field test of the
    Warp field kernel; the provenance records the resolved tolerance and the reason.
    Why: in water the cut chords put R50 0.13 to 0.20 mm short for a broad field and
    0.21 to 0.45 mm for a pencil on a voxel corner, the rule within 0.043 mm; on a
    head-and-neck CT at 6 MeV the high-dose rms error fell from 0.81 % to 0.38 %
    (0.52 % at 0.02, 0.38 % at 0.1), at 2.2 to 2.3 times the CUDA run time. Photon
    and VHEE depth doses did not move (within 0.16 %) for 2.0 and 1.5 times; in a
    field the rule's kernel spills (2.3 to 2.4 times) and its dose was not measured.
    Moving the default is a maintainer decision, and each direction needs its own
    measurement: another tolerance, the Fano gate at a density step just inside and
    outside it and the CT scan repeated (0.05 is the only value tested at an
    interface; the CTs were matRad samples with the illustrative HU calibration, not
    scanner data); the rule on in a field, the field kernel without spills and the
    Fano field gates with the rule on; on for photons or VHEE, a dose change that
    pays for the run time. Do not read "auto" anywhere but through that function.
  - `None` is the rule off: every chord cut at the first face, the code before the
    rule. It must stay bit-identical to that code (dose, sigma, energy totals; CUDA,
    CPU and the reference backend), and a default run that resolves to it (photons,
    VHEE, a field) is that run. On Warp the rule is a compile-time key
    (`make_electron_kernel(..., matching=True)`, a module of its own); the kernel
    without it holds none of the rule's code. Never put rule code on the kernel
    without it: the rule costs about 2.2 times the CUDA run time field-free (1.5 at
    200 MeV, 2.0 for 6 MeV photons) and 2.3 to 2.5 in a 1.5 T field, where its kernel
    spills; the cost is the deposit split inside a divergent loop and the registers
    it takes, and several restructurings were slower.
  - Negative tolerances and any string but `"auto"` are refused (`ValueError`). Any
    value above 0 charges a continued chord at a density up to that fraction off; at
    0 a CT-like noisy grid gets the old residual back, since no face matches.
  - Tests written for the cut-chord rule on clinical electron beams (the lattice
    test's power arm, the Fano gates 1 to 3, the hinge-interface check, and the others
    named in the decision record) pin `matching_voxel_tolerance=None`; a new test of
    the face cut must too, or it tests the rule instead.
  - Any change to the rule needs the Fano gates (`test_fano_magnetic.py`, including
    the case at the edge of a nonzero tolerance), `test_fano_vhee.py`, the
    interface-spike and air-gap checks, and the lattice test
    (`tests/integration/test_matching_voxel_lattice.py`), on both loops, with the
    option on; and the bit-identity of the option off.
- **Goudsmit-Saunderson uses bounded planar clinical composition and a fitted
  widest-bin law (maintainer decision, 2026-12-10).** A node uses the existing
  planar construction if its 1024-order series is unconverged at
  max(Lambda, 300), or if Lambda < 300 and theta2 <= 0.03. The original VHEE
  planar nodes are unchanged. Other nodes retain legacy Monte Carlo composition
  below Lambda 300 or the converged Legendre series above it, including their
  original normalized bin means. Every node fits the widest bin to the existing
  truncated-Rutherford law when its lower edge is positive; a zero edge leaves
  an atom. The fit preserves the bin's probability and mean, consumes no extra
  uniform, and occupies the existing final entry of the 513-entry row.
  - The clinical boundary is accuracy-defining. The planar approximation's
    leading raw first-moment curvature error is theta2/4, bounded by 0.75%;
    measured normalized median/p90/p99 errors at the boundary are below 0.5%
    against the converged spherical series. It is a node criterion, never an
    energy or run option. Outside it, legacy errors remain: a node just beyond
    theta2 0.03 still has a 12.5% core error. The remaining body-bin atoms and
    rare-scattering relative moment errors are not repaired by the tail fit.
  - Adoption moves dose. In the 2026-12-10 paired study, at the shipped 0.20
    step fraction, electron PDD changes reached 0.413% of D_max in water and
    -0.407% in the bone/lung slab, and the 6 MV photon change reached 0.050%.
    At fraction 0.02 the water electron change reached 0.796%. The tail fit
    carries most of that change, on the converged-series nodes (Lambda >= 300)
    that most clinical substeps key. There it is angularly verified: Lambda 3e4
    in 3 to 30 steps composes within 0.5% of exact in 1-P_2 to 1-P_10, against
    up to +7% for the former atom (2026-12-14). Open, for the substep-fraction
    study: the 0.20-minus-0.02 dose difference grew with adoption (6 MeV water
    -1.20 to -1.42%, 12 MeV -0.48 to -0.84%). The atom's extra wide-angle
    scattering grew with the step count. This is most likely a spatial substep
    error that the atom partly cancelled, not a table error. The fraction stays
    0.20 and electron output remains uncertified until an external benchmark
    shows whether the dose moved toward measurement.
  - Construction identity is version 3: version-2 files must never be reused.
    Any further construction, boundary or row-format change bumps the identity
    and needs the clinical spherical-oracle and dose-effect tests, the existing
    VHEE step-invariance tests and the device/host tail-sampling test. The former
    clinical byte-identity contract was explicitly superseded by this decision;
    the remaining legacy body bins and original planar nodes stay pinned.
    See [the measurement and integration record](docs/decisions.md#clinical-screening-gs-integration-2026-12-10),
    [the series-node tail check](docs/decisions.md#series-node-tail-check-2026-12-14)
    and tests/unit/test_gs_clinical_table.py. The measured CUDA cost remains
    unresolved at approximately 1-2% precision; no sampler branch or Tables
    field was added.
  - **The magnetic build-up gate is calibrated for its specific water field.**
    Accepted with the limits below by the maintainer on 2026-12-12.
    The original central-1-cm argmax had a 3.70/3.55 mm baseline/A+B spread
    and crossed the strict 2 mm gate in 51/54 of 100 runs. The replacement
    checks positive/negative local slopes at the unchanged 10/14 mm bounds,
    using a central 6 cm region and Gaussian-weighted cubic derivatives
    with 2 mm bandwidth. Forty million histories per field and attempt are
    split into ten independent batches; raw peak ordering is retained.
    The wider region lowers peak-region dose by 0.37 +/- 0.08% of D_max
    at 1.5 T, so it is only the peak gate's scoring region, not a replacement
    for the unchanged exit-dose or lateral-shift measurements.
    Two predeclared attempts use disjoint batch streams. The registered
    per-attempt rate is 0.08 (measured 0.0235/0.0733 for the actual/centered
    profiles), giving an estimated 0.0064 effective rate for that calibration.
    This is not a uniform false-alarm guarantee over the allowed interval:
    an injected 13 mm peak rejects 9.35% after both attempts. Power exceeds
    95% for the measured nominal 4-5 mm shifts but is weaker near the bounds.
    A+B and baseline pass both paths at the prescribed seed without retries.
    A changed mean curve, geometry, spectrum, region or history count needs
    recalibration; do not extend retries to hide a reproducible bias.
    See [the calibration and power measurements](docs/decisions.md#magnetic-build-up-gate-calibration-2026-12-11);
    the original failures remain in the integration record.

- **A Warp stream steps a full-period generator; nothing iterates `wp.randf`.**
  `wp.randf` stores its permuted output as its next state, so a stream drawn with it is
  the orbit of its seed under one fixed permutation of the 2^32 states, and orbits can
  be short: up to length 256 there are cycles of 4, 8, 10, 13, 19, 21, 32, 73, 148 and
  206 states (534 states, enumerated over all 2^32). A particle seeded on one draws the
  same few uniforms for ever. That was the "VHEE GS hang" (2026-12-07): the 200 MeV
  full-physics Fano control at seed 1000003 seeded the primary of history 15951234 onto
  the 8-cycle, and its first Moller rejection loop (`pyradmc/physics/moller.py`) drew
  the same rejected pair for 7.5 h, on CUDA and on Warp CPU alike; GS, VHEE and the
  Gaussian hinge had nothing to do with it beyond which histories a run reached. The
  shim (`pyradmc/rng/warp_shim.py`) steps the 32-bit LCG and permutes its output
  (PCG32): every seed has the period 2^32. Any code drawing more than once from one
  state goes through the shim's `uniform`; a bare `wp.randf` is acceptable only as the
  single draw from a fresh `wp.rand_init` (`keyed_uniform`). The change moved every
  Warp result by a realization and nothing on the reference (docs/decisions.md, "A
  Warp stream of period eight"); pinned in `tests/unit/test_warp_rng.py`.
- **The tabulated scattering power includes EEDL's forward elastic tail.** EEDL's
  large-angle elastic data (MT=525) stop at 1 - mu = 1e-6; the part beyond carries
  24 % of water's transport moment at 100 MeV and 29 % at 200 MeV. Until 2026-12-15 it
  was dropped and VHEE pencil beams were ~13 % too narrow against TOPAS (docs/decisions.md,
  "Forward elastic tail in the tabulated scattering power"). It is added from EEDL's
  small-angle cross section (MT 526 - 525) with a screened-Rutherford shape;
  `element_scattering_power` refuses EEDL text without MT=526. Any new elastic source
  must account for the forward tail, and is checked at VHEE energies against the analytic
  Class-II value (`tests/validation/test_eedl_water_scattering.py`).
- **Between EEDL's angular nodes the tabulated nuclear scattering power follows screened
  Rutherford, scaled to EEDL at the nodes.** EEDL tabulates the elastic angular shape at
  sparse energies, with a gap from 0.256 to 10 MeV in which every clinical electron track
  ends. Interpolating <1-mu> log-log across it (until 2026-12-17) read water 1.1-1.27x
  the analytic value at 1-6 MeV, while EEDL is 0.94-0.95x at both nodes; a 6 MeV R50 came
  out 1.3 mm short of TOPAS (docs/decisions.md, "EEDL's angular gap in the tabulated
  scattering power"). The ratio of EEDL's moment to `nuclear_scattering_power` is
  interpolated instead (stated approximation, `element_scattering_power`). Do not
  interpolate a tabulated angular moment across a node gap directly. The R50 gate
  against EGS4 covers the EPICS tables as well as the analytic set
  (`tests/validation/test_ranges_and_pdd.py`); a table change that moves electron
  ranges must pass both.
- **A source's GS shape and its scattering power come from the same elastic data; the
  tabulated shape carries the McKinley-Feshbach spin factor (maintainer decision,
  2026-12-18).** EEDL's elastic angular distribution is screened Rutherford (Moliere
  eta) times `R = 1 - beta^2 s^2 + pi alpha Z beta s (1 - s)`, `s = sin(theta/2)`, and
  its transport moment is 0.93-0.95 of screened Rutherford's for H, C and O. Until
  2026-12-18 the GS tables kept the spin-free shape and were scaled to that lower
  moment, which shrank the core as well as the tail: the tabulated set's foil
  theta_1/e read about 2.8 % narrower than the analytic set's (docs/decisions.md,
  "Spin factor in the tabulated GS shape"). The rule: the moment is the compiled
  `scattering_power`, unchanged; the shape is the source's own law
  (`CrossSectionSource.elastic_spin_factor`, `None` for screened Rutherford), and the
  GS identity `Lambda = <theta^2>/(2 G_1(law))` keeps the first moment exact. Never
  scale one law's shape to another law's moment. The analytic set stays screened
  Rutherford with its own moment.
  - **Named approximation: the McKinley-Feshbach factor itself** (first Born order in
    `alpha Z`). Against EEDL at its 10 and 21.25 MeV nodes, for H, C and O, it holds
    within 0.8 % to 90 degrees and 3.8 % at 150, and the moment within 0.16 %
    (`tests/validation/test_gs_spin_eedl.py`). It does not hold at Ca (EEDL 3-5 % above
    at 45-90 degrees) and not at all at W (EEDL's moment 1.11-1.26 of screened
    Rutherford's, the factor 1.04-1.05): a high-Z material needs a different shape
    before it is used for electron dose on the tabulated set; until then the source
    warns when electrons scatter in a material whose `Zbar` is above iron's
    (`SPIN_FACTOR_MAX_Z`; maintainer decision, 2026-12-26). Between EEDL's angular
    nodes (0.256 to 10 MeV) the factor is what carries the shape.
  - A compound's law is exact for the factor: nuclei with `R` at strength `n Z^2`,
    atomic electrons spin-free at `n Z` (as their moment is computed), which is one
    factor with `a = f beta^2`, `b = pi alpha f Zbar beta`, `f = sum n Z^2 / sum
    n Z (Z + 1)`, `Zbar = sum n Z^3 / sum n Z^2` (`McKinleyFeshbachLaw`). `beta` is
    the material's energy at each node's eta (Moliere's map inverted). Two shortcuts
    were measured and rejected: `beta = 1` (moment 3.6 % off at 0.3 MeV, 0.9 % at 1
    MeV), and one canonical (water) law for every material (theta_1/e 0.40 % off for
    cortical bone, 0.58 % for Be). So each material with a distinct composition has
    its own GS grid: one persistent file per law, and on Warp one block of eta
    columns per law in the uploaded grid, reached through a `log_eta` row shifted by
    whole nodes (`build_gs_material_grid`; no `Tables` field, no kernel change).
  - Cost: a cold build per distinct present composition (82 s with 16 workers for a
    20 MeV water window, against 37 s spin-free), and device memory for one block per
    law (about 11 MB float32 each at 20 MeV). CUDA wall time: 1.00 on one material,
    1.03 on water/bone/lung slabs (three blocks). The screened-
    Rutherford grid, its cache file and the analytic set are bit-identical to before.
- **The flattened inverse-range tables continue each material's row above its own top
  range; they never clamp there.** The tables share one log-range grid whose top node
  is the longest material's range at `e_max`, so every other material's top range lies
  inside a bin, exactly where a primary at the table top starts. Until 2026-12-07 the
  nodes above it held `e_max`, the interpolation across that bin ran at a fraction of
  the true slope, and on Warp a primary lost that fraction of its restricted collision
  loss until its range left the bin: 0.44 and 0.73 of the reference in the first two
  2.5 mm water layers at 200 MeV, 0.85 of the first 0.5 mm at 15 MeV, 0.56 over the first
  45 cm of air at 15 MeV (found as an "entrance deficit"; docs/decisions.md, "Entrance
  layers of an electron beam on Warp, 2026-12-07"). The reference never reads these
  tables. `pyradmc.data.tables._continue_above_own_top` (electron and positron rows)
  continues the row's last chord, so inside the reachable part of the bin the lookup is
  the chord between two exact host values. A new shared-grid table, or a change to the
  range grid, keeps that property: `tests/unit/test_range_tables.py` and
  `test_positron_tables.py` check a substep from the table top against the host loss in
  every material, and `tests/integration/test_entrance_dose_warp.py` checks the
  entrance layers against the restricted collision loss and the reference.
- **The Warp kernel's substep loss is `E(R(e)) - E(R(e) - rho s)`, both ends through the
  inverse-range table.** Its two range tables sit on different grids; `e - E(R(e) - rho s)`
  carried their round-trip error (~1e-6 MeV) into every substep and, with the clamp
  `e_end <= e`, zeroed the loss of any substep shorter than that — a 15 % Fano violation
  in air under a field at a 0.05 rad gyration cap, measured 2026-10-18. Any per-substep
  quantity with a fixed absolute error is a bias in the substep *count*; test a change to
  the loss bookkeeping by varying `LORENTZ_STEP_ANGLE_MAX` on the air-density Fano cavity.
- **An unset primary kind is upload code 0, and only the engine resolves it
  (maintainer decision 2026-12-22).** A primary whose `Primary.kind` is `None` takes
  the engine's `primary_kind` in a forward run and is a photon in a Dij, on both
  engines. In the pre-sampled columns it is `particle_type` 0, never 1 (1 is an
  explicit photon, which no `primary_kind` changes); every reader resolves 0 first
  (`resolve_unset_kinds`). Written as 1 until then, it made every host-sampled
  source a photon beam on Warp under `primary_kind="electron"` (docs/decisions.md,
  "An unset primary kind on Warp"). A sampler writes 0 where its `emit` leaves the
  kind unset; an in-kernel generator of a fixed kind serves only runs of that kind, and
  a user `warp_sampler` serves an electron run only if its source declares its kinds.
- **Outside the transport grid there is no magnetic field.** The world beyond the grid
  is vacuum and field-free: a charged particle born outside flies straight to the entry
  face, and one that leaves does not come back. An `AirGap` transported as air
  (`air_gap="transport"`) is field-free too: a particle there scatters and slows but is
  not bent, and may come back into the grid. An MR-linac setup therefore extends the
  transport grid with real air voxels to the phase-space or head exit plane; the head
  pre-solve's straight slide of contaminant electrons and the fringe field in the head
  are not modelled. On each target, `None` is pinned byte-identical to an explicit
  zero field within the current implementation. The field plumbing alone also
  passed a one-off before/after byte comparison on ref, Warp CPU and CUDA; the
  separate hinge-boundary and Warp loss fixes above change historical field-free
  results, so that comparison is not a byte-identity guarantee across releases.
- **Exterior-air stepping is a named approximation, and it is the default under a uniform
  field, by maintainer decision with a Fano shift unexplained (2026-10-31).** Under a uniform
  non-zero field an engine derives an `ExteriorAirMap` (`geometry/exterior.py`) from its grid
  unless told otherwise, warns once at construction (`EXTERIOR_AIR_CAVEAT`), and replaces the
  gyration cap and the voxel face, in air voxels connected to the grid boundary and at least
  `EXTERIOR_MIN_SAFETY_CM` (0.25 cm) from anything else, with exact helix chords limited by a
  safety distance and the energy fraction. `exterior_air=None` is the explicit way to current
  stepping. Everything else in the substep (loss, hinge, Moller, brems, ledger) is the
  ordinary loop's; field-free, in a zero or non-uniform field, or with no usable exterior air
  no map is built, nothing warns and the engines are byte-identical to `exterior_air=None`.
  The maintainer's reasoning: no relevant dose change in the relevant regions of the body, and
  performance here is critical; the 0.25 cm minimum was lowered from 0.5 cm for the same
  reason. Sealed cavities, which includes the base Fano and hinge phantoms, are not exterior,
  so those gates run current stepping by default and must force the new path by declaring a
  region. Approximate, and only inside such a step: the deposit is not spatially
  resolved (two chord midpoints, inside exterior voxels and never in the body; dose *in
  air voxels* is therefore not comparable voxel by voxel), the whole step is charged at
  its start voxel's density and material, and the radius of each chord is held at its
  mid-energy value. `EXTERIOR_AIR_DENSITY_MAX`, `EXTERIOR_MIN_SAFETY_CM`, the safety bound
  and the chord are accuracy-defining (section 2.8). A change to any of them needs: `tests/validation/test_fano_exterior_air.py`, the three gates of
  `test_fano_magnetic.py` and the fast-tier air-gap check, on both loops;
  `tests/validation/test_exterior_air_realistic.py`, including its power check; and
  `tests/physics/test_exterior_helix.py`, which with Fano is what guards the chord (the
  realistic comparison measurably cannot see a wrong one). Measured at 0.25 cm: body-shell
  agreement within 0.06 +- 0.05 %, wall x0.30 to x0.64 at 3 cm of margin (docs/decisions.md).
  Open: against current stepping the 1 MeV / 0.35 T Fano cavity moves by a reproducible +0.23 %
  (cavity) and +0.39 % (long-step voxels), and up to +0.57 / +0.75 % at 0.5 MeV with a 2 cm
  wall, toward unity, for a cause not established. The caveat states this; if the cause is
  found or the numbers change, change the caveat too.
- **On a large air cavity the current stepping itself misses the field-movement gate.**
  `test_fano_magnetic.py` gates a 2 cm gap at 1 %. On an 8 x 8 x 6 cm air-density cavity
  the gap-to-wall ratio moves by -0.8 % at 1 MeV and -1.3 to -1.4 % at 0.5 MeV with the
  field on, at 0.35 and 1.5 T, without any exterior map. A 2 cm lateral wall or 0.25 cm
  lateral voxels leave it at -1.1 to -1.3 %, so it is neither wall leakage nor that voxel
  size. Cause not established; do not gate new work on field against field-free on a cavity
  this size without resolving it, and do not loosen the base gate because of it.
  The base gate is itself marginal for one case. For `[0.5-2cm-air]` (0.5 MeV, 2 cm air gap,
  1.5 T), five seeds on develop's physics gave a field movement of -0.88 % on average,
  with seeds ranging from -0.51 to -1.39 % (standard error 0.16 %), and 2 of 5 seeds cross
  the 1 % gate. The seed-to-seed scatter of the ratios (0.23 to 0.45 %) is two to three
  times the per-run sigma the test computes (0.13 to 0.14 %), so the gate's own
  uncertainty is underestimated; cause not established (measured 2026-12-04). Any change
  that perturbs trajectories can therefore flip this case. Compare the mean over seeds
  against the baseline's, never one realization; do not loosen the gate or add
  histories to pass it, and treat the underestimated sigma as a defect to resolve.

## 9. Git workflow and commit convention

GitHub (`github.com/e0404/pyRadMC`) is the primary remote: pull requests, reviews and
releases happen there. The DKFZ GitLab is a mirror whose CI validates and never deploys.

### 9.1 Branches

| Branch | Role |
|---|---|
| `main` | Releases only, and the repository's **default branch**. Receives merge commits from `rc/*` branches, each then tagged. |
| `develop` | Integration, and the base of nearly every pull request. Every change lands as a squash merge from a task branch. |
| task branches | One per task, cut from `develop`, short-lived, deleted after merging. Descriptive names (`gs-msc-step-rework`, not `fix2`). |
| `rc/X.Y.Z` | Release candidate, cut from `develop` (section 9.4). |

Nothing is committed directly to `main` or `develop`.

**`main` is the default branch and stays that way**, even though `develop` is where the
work lands: the default is what a visitor lands on, what `git clone` checks out and what
tooling reads when nothing tells it otherwise, so it has to be release-grade. Anything
that defaults to the default branch and should instead follow the work — Dependabot's
`target-branch`, a PR base, a docs build — names `develop` explicitly.

### 9.2 Commit convention

Conventional-Commits-style subjects with the classic 50/72 shape:

```
type(scope): imperative description of the change

Body wrapped at 72 columns, separated from the subject by a blank
line. States the physics and the why, not the diff (section 5);
measurements that justify the change belong here.

Co-Authored-By: Someone Else <someone@example.org>
Refs: #123
```

- **Types**: `feat`, `fix`, `perf`, `refactor`, `docs`, `test`, `build`, `ci`, `chore`,
  `revert`.
- **Scope** is optional; when present it is usually the module: `physics`, `transport`,
  `data`, `geometry`, `scoring`, `rng`, `ref`, `warp`, `dij`, `sources`, `adapters`,
  `examples`, `study`, `api`, `agents`.
- Subject: imperative, no trailing period. The description (the part after
  `type(scope): `) is at most 50 characters; the whole line never exceeds 72.
- Footers — co-authors, PR/issue references — come last, after a blank line, in
  `Key: value` trailer form; they are exempt from the 72-column wrap.
- One conceptual change per commit, as always.

### 9.3 Where the rules bind

On task branches the convention is *encouraged, not enforced* — those commits are
squashed away. It matters where history is permanent:

- **PR titles** — the squash-merge subject on `develop` — are held to it in review.
- So are the version-bump and merge commits that reach `main` and `rc/*`.
- `develop` accepts **squash merges only**; `main` accepts **merge commits from `rc/*`
  only**. Both are protected: PR + green CI required, no force pushes.

There is deliberately no automated message check; if drift ever makes one necessary,
a `commit-msg` hook is the place for it.

### 9.4 Releases

1. Cut `rc/X.Y.Z` from `develop`; open a PR onto `main`.
2. Iterate review and CI on the rc branch. `pytest -m ""` (validation tier included)
   must pass — trigger the validation workflow manually if the schedule has not run.
3. On the rc branch, bump `pyradmc/__init__.py::__version__`, `CITATION.cff` and
   `CHANGELOG.md` (`chore(release): vX.Y.Z`).
4. Merge the PR with a **merge commit** (never squash — `main` keeps the release shape).
5. Tag the merge commit `vX.Y.Z` and push the tag. The release workflow publishes to
   PyPI and GitHub Releases, refusing any tag/version/citation mismatch.
6. Merge `main` back into `develop` and push, so `develop` carries the release commit.
