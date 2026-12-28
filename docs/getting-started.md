# Getting started

## Install

```bash
pip install pyRadMC              # reference backend; NumPy and SciPy only
pip install "pyRadMC[warp]"      # production backend, CPU and CUDA
pip install "pyRadMC[ct]"        # CT image reading (SimpleITK)
```

Warp is CUDA-only for GPU. The core install has no GPU dependency at all: `import
pyradmc` pulls in no third-party module, so a machine with neither warp nor a GPU can
still use the reference engine.

## A first dose calculation

```python
from pyradmc import AnalyticCrossSections, HostRNG, PencilBeamSource, ReferenceEngine, VoxelGrid

grid = VoxelGrid.uniform_water(shape=(16, 16, 16), spacing=(1.0, 1.0, 1.0))
xs = AnalyticCrossSections(geometry_densities=grid.max_density_by_material())
source = PencilBeamSource(energy=6.0, position=(8.0, 8.0, -1.0), direction=(0.0, 0.0, 1.0))

result = ReferenceEngine(grid=grid, cross_sections=xs, rng=HostRNG()).run(
    source, n_histories=80_000, n_batches=10, seed=20260726
)
```

`result.dose` is per-voxel dose in MeV/g **per emitted history**; multiply by
`pyradmc.GY_PER_MEV_PER_G` and your own particles-per-MU scaling for Gy.
`result.dose_sigma` is the batched 1-sigma standard error — batches exist so that
uncertainty is *measured*, not modelled.

### Check the energy books

Every run closes an exact ledger:

```python
assert abs(
    result.energy_emitted
    - (result.energy_deposited + result.energy_unscored + result.energy_escaped)
) < 1e-9 * result.energy_emitted
```

This is bookkeeping, not an estimate. If it does not close, the engine is broken — it is
the cheapest sanity check available, and worth keeping in your own scripts.

### Know what produced your numbers

```python
print(result.provenance.summary())
# pyradmc 0.2.1 ref/cpu seed=20260726 pcut=0.05 ecut=0.2 msc=gs step=0.2 deposit_res=None
#   physics=[bremsstrahlung=bethe-heitler pair=bethe-heitler positron=bhabha-in-flight] xs=[analytic ...]
```

A dose array outlives the process that made it. `result.provenance` records the version,
backend, device, seed, cutoffs, multiple-scattering model, resolved substep fraction, the
physics models and the cross-section citation, so an archived result still says how it
was produced.

### Physics models

Three processes have a selectable model: bremsstrahlung, pair production and positron
handling. Leave them alone and the engine chooses:

```python
result = engine.run(source, n_histories=100_000, n_batches=10, seed=20260726)  # physics="auto"
print(result.provenance.physics.summary())
# bremsstrahlung=bethe-heitler pair=bethe-heitler positron=bhabha-in-flight
```

`"auto"` is the certified path. It is resolved once per run from the source's maximum
energy and the kinds of particle the run starts, and the choice is logged at INFO with
its reason (`logging.getLogger("pyradmc")`). To pin a process, name its model. This run
uses the simple pair and positron models, a reasonable choice for photon beams
[below about 10 MV](#turning-the-pair-and-positron-models-off):

```python
from pyradmc import PhysicsOptions

result = engine.run(
    source,
    n_histories=100_000,
    n_batches=10,
    seed=20260726,
    # bremsstrahlung stays on "auto"
    physics=PhysicsOptions(pair="uniform-split", positron="moller-at-rest"),
)
```

| Process | Registered models | What it does |
|---|---|---|
| `bremsstrahlung` | `thin-target` | 1/k photon spectrum, emitted along the electron's direction |
| | `bethe-heitler` | screened Bethe-Heitler spectrum, emitted at an angle of order 1/γ that depends on the photon energy (Koch-Motz 2BS); same radiative stopping power |
| `pair` | `uniform-split` | kinetic energy shared uniformly, both leptons emitted forward |
| | `bethe-heitler` | screened Bethe-Heitler sharing (uniform below 2 MeV), each lepton at its own angle of order 1/γ; same pair cross-section |
| `positron` | `moller-at-rest` | transported as an electron (no Bhabha), annihilation at rest |
| | `bhabha-in-flight` | the positron's own collision stopping power, Bhabha delta rays, two-photon annihilation in flight |

`"auto"` takes the second, more detailed model of each row at every energy.
A source above 30 MeV also needs cross-section data whose declared energy domain reaches it
(`CrossSectionSource.energy_max`: 1 GeV for the analytic source, the compiled grid top
for a tabulated one, which the engines widen at launch, see
[Cross-section data](data.md)); the engines refuse the run otherwise, whatever `physics`
says. An unknown name raises a `ValueError`
listing the valid ones. An explicit model is your responsibility: only what `"auto"`
resolves to is what the validation tier certifies.

The two bremsstrahlung models radiate the same energy and share it differently among
photons: the screened spectrum emits about 1.5 times as many, softer. That is visible in
a dose. Measured in water (`examples/bremsstrahlung_model_demo.py`), `bethe-heitler`
against `thin-target` moves the depth of half-maximum dose of an electron beam shallower
by 0.10 mm at 6 MeV and 1.0 mm at 20 MeV (2.8 mm at 40 MeV, on a tabulated compile),
raises the bremsstrahlung tail at 20 MeV by about 6 percent of itself, and changes an
18 MeV photon depth dose by 0.6 percent of its maximum. Against TOPAS, `bethe-heitler`
reproduces a 15 MeV electron depth dose in water within 0.2 percent per depth window and
0.1 mm in R50, where `thin-target` runs 0.6 mm too deep; that is why it is the default
(until 2026-12-22 clinical runs used `thin-target`). On the GPU the two cost the same
within 4 percent. Each model has its own compiled kernel, so the first run after an
installation or update compiles it once.

The pair and positron models are visible in a photon dose too
(`examples/pair_positron_model_demo.py`). Against the simple pair, `bethe-heitler`
pair sharing raises the build-up of an 18 MeV beam in water by up to 1.4 percent of the
maximum dose and leaves the dose behind the maximum alone; `bhabha-in-flight` lowers it
at every depth by about 0.8 percent of the maximum, because a positron that annihilates
in flight hands its remaining kinetic energy to photons. At 6 MeV the two are 0.8 and
0.16 percent. Against TOPAS, the two together keep an 18 MeV photon depth dose in water
within 0.6 percent in every depth window, where the simple ones leave the build-up
1.6 percent low; that is why they are the default (until 2026-12-23 runs up to 30 MeV
used the simple ones). What each model still approximates is listed in
[Design decisions](decisions.md). One thing to know when a *source* emits positrons
under `bhabha-in-flight`: an annihilation photon can be up to 0.77 MeV harder than the
positron, so the cross-section data must reach that far above the source's maximum
energy, and the engines refuse the run if it does not.

#### Turning the pair and positron models off

Below about 10 MV, few photons have the energy to make pairs, so the two detailed models
change little and still cost some time. If speed matters more, turn them off:

```python
physics=PhysicsOptions(pair="uniform-split", positron="moller-at-rest")
```

What that changes, for a 10 x 10 cm² field in water, and what it saves (CUDA, thorax CT):

| Beam | Largest dose change, % of maximum | Dose at 10 cm, % of maximum | Run time saved |
|---|---|---|---|
| 6 MV | -0.14 | +0.01 | 4 % |
| 10 MV | -0.31 | +0.09 | not measured |
| 15 MV | -0.34 | +0.14 | 6 % |
| 18 MV | -0.39 | +0.21 | not measured |

The largest change is in the first centimetre. Turn both off or neither: they act in
opposite directions, and one alone agrees less well with TOPAS at 18 MeV than both. For
electron beams and in a magnetic field there is no time to save. As with every explicit
model, the validation tier does not certify the choice; `result.provenance.physics`
records it.

## Running on the GPU

```python
from pyradmc import WarpEngine

engine = WarpEngine(grid=grid, cross_sections=xs, device="cuda:0")
result = engine.run(
    source,
    n_histories=8_000_000,
    n_batches=10,
    seed=20260726,
    concurrent_batches=2,
)
```

On CUDA, `concurrent_batches` can overlap independent statistical batches when one
transport stream does not fill the card. Try 1, 2, and 4 on the actual workload;
each lane owns another queue set and dose map, so memory grows approximately linearly.
The batch fold remains ordered, making the lane count bitwise inert on one device.
CPU and the reference engine accept the option but run sequentially. An exact
`TransmissionMaskSource(SpectralBeamSource(...))` composition is generated and
masked on-device, including compaction of exactly-zero mask weights.

The `run` signatures are identical between backends, so swapping the backend is a
one-line change. Results agree statistically across targets, never bit-for-bit: compare
with a chi-squared test, not `assert_allclose`.

## The influence matrix

This is what the engine is for.

```python
from pyradmc import BeamletGridSource

source = BeamletGridSource(
    energy=6.0, z=-1.0, x_range=(0.0, 10.0), y_range=(0.0, 10.0), n_x=10, n_y=10
)
dij = engine.run_dij(source, n_histories_per_beamlet=200_000, n_batches=10, seed=20260726)

matrix = dij.dose_csc()      # scipy CSC, (n_voxels, n_beamlets)
plan_dose = matrix @ weights # the loop an optimizer runs thousands of times
```

!!! danger "Do not combine column sigmas in quadrature"

    Correlated sampling is the shipped default: beamlet columns share random streams and
    are therefore statistically **dependent**. Per-column sigmas remain valid on their
    own — per-beamlet QA is unaffected — but summing across columns to get a plan-dose
    sigma is invalid. `dij.variance_csc()` exports per-column variance and warns about
    exactly this. Per voxel the quadrature is low by a factor of up to about 1.5 in
    variance. For a mean dose, an integral dose or a DVH point it is low by one to two
    orders of magnitude, because the noise the columns share does not average out over
    voxels.

    For a region's mean or integral dose, ask the engine for **region tallies**: it
    keeps each column's per-batch dose summed over the region, and the batches give
    an exact sigma in either sampling mode.

    ```python
    dij = engine.run_dij(source, n_histories_per_beamlet=200_000, n_batches=10,
                         seed=20260726, region_masks={"target": target_mask})
    mean, sigma = dij.region_dose("target", weights)  # mean dose and its 1-sigma
    ```

    The masks are boolean arrays on the scoring grid. The tally is taken before
    truncation, so it is the untruncated dose. DVH points (D98, D2) are not linear
    in the columns and have no exact route yet. `examples/dij_region_sigma_demo.py`
    shows the three sigmas side by side.

### Truncation: hard or stochastic

Each column keeps the entries at or above `truncation * column_max`. `truncation`
defaults to `DIJ_TRUNCATION_RELATIVE` = 1e-4 for photon beamlets and to
`DIJ_TRUNCATION_RELATIVE_CHARGED`, also 1e-4, when the beamlets start electrons or
positrons; the result's `truncation` records the value used. The photon default was
1e-3 until 2026-12-10. On a TG-119 plan (6 MV, 5 mm bixels, 3 mm voxels) at realistic
statistics, 1e5 to 5e5 histories per beamlet, 1e-3 removed 3 to 8 % of the target
dose, and a plan optimized on it delivered 5 to 6 % more than it showed. At 1e-4 the
target and the core move by at most 0.24 % of the prescription; the low-dose bands
still read a few percent low. The matrix holds about 9 times the entries of 1e-3 at 4e5
histories: 6.8 GB for nine fields, 27 GB for a 36-beam arc
([decision record](decisions.md#photon-dij-truncation-on-a-clinical-plan-2026-12-09)).
What happens to the rest is `truncation_mode`, the same argument on both engines and
on `run_dij_device`:

```python
dij = engine.run_dij(source, n_histories_per_beamlet=80_000, n_batches=10,
                     seed=20260726, truncation_mode="stochastic")
dij.truncation_mode          # recorded on the result: "hard" or "stochastic"
```

- `"hard"` (the default) drops them. The dose this removes **grows with the histories
  per beamlet**: at low statistics a lone hit in a tail voxel clears the threshold, at
  high statistics the converged tail sits below it and is dropped whole. At 1e-3 a
  400-beamlet field keeps 0.981 of its dose at 5k histories per beamlet and 0.937 at 80k
  (0.995 and 0.983 above half the maximum); at the 1e-4 default it keeps 0.9996 and
  0.991 (0.9999 and 0.9994 above half the maximum).
- `"stochastic"` plays Russian roulette on them (Thieke et al., Med. Phys. 29 (2002)
  676): an entry of mean `m` below the threshold `t` is kept with probability `m / t` and
  stored as `t`, with sigma `sqrt(s^2 t / m + t (t - m))`. Every column sum and plan dose
  is unbiased at every history count (for non-negative scores: both modes drop negative
  entries, so a signed column from negative-weight sources loses its negative part).
  A survivor's sigma is the entry's variance in expectation over the draw, right for
  quadrature, not a per-entry error bar. The price is per-voxel noise, variance
  `m (t - m)` per tail entry, that **does not fall with the histories**: at 80k it
  exceeds the Monte Carlo sigma below about 3 % of the plan maximum, and DVH percentiles
  in a region whose dose is of the order of `t` are dominated by it. Mean doses stay
  unbiased. The matrix keeps more entries than the hard rule (1.5 to 3 times on that
  field).

Neither is free; the default mode is `"hard"`, and AGENTS.md section 8 records both
sides.
The stochastic draw is a pure function of `(seed, beamlet, voxel)`, so the result is
bit-reproducible for a seed and inert to grouping, chunking, batch lanes and device
sharding, like the hard mode. The beamlet index is the one within the call: two
`run_dij` calls with the same seed share their roulette draws, as they share their
transport streams. The reference and Warp engines draw independently and
agree statistically, never bitwise.

![Kept plan dose against histories per beamlet, and per-voxel noise against dose level](assets/dij_truncation_demo.png)

`examples/dij_truncation_demo.py`: left, the plan dose kept by each mode at 1e-3 and by
the hard default at 1e-4 against the histories per beamlet (same seed, so only the
truncation shows); right, at 80k histories
per beamlet, the median per-voxel sigma relative to the local dose, Monte Carlo against
the roulette's, by dose level.

### Keeping the matrix on the GPU

An optimizer that recomputes the Dij every iteration and keeps its own dose matrix on
the device does not need the engine to copy every column to the host and assemble a
SciPy matrix there. `WarpEngine.run_dij_device` takes `run_dij`'s arguments, runs the
same computation, and returns a `DeviceDijResult` whose `indptr`, `indices` (`wp.int64`),
`dose` and `sigma` (`wp.float64`) are Warp arrays on the computing device:

```python
ddij = engine.run_dij_device(source, n_histories_per_beamlet=200_000, n_batches=10,
                             seed=20260726)
ddij.indptr, ddij.indices, ddij.dose   # CSC on ddij.device, no host copy
dij = ddij.to_host()                   # == engine.run_dij(...) with the same arguments
```

`to_host()` is bit-identical to `run_dij` on the same device (test-pinned). The method
is Warp-only and computes on one device (`devices=None` or a single device): the
reference engine computes on the host and has no device to leave a result on.
`examples/device_dij_demo.py` forms a plan dose `D w` from the device arrays with a
ten-line Warp kernel and shows the host time the route saves.

### A smaller matrix

Two options shrink what is stored without moving the dose where it matters. Both engines
take them, `run_dij_device` too, and neither costs run time:

```python
dij = engine.run_dij(source, n_histories_per_beamlet=50_000, n_batches=10,
                     seed=20260726, voxel_mask=body_mask, storage="compact")
```

- **`voxel_mask`** is a boolean array on the scoring grid, such as the body contour. Only
  voxels inside it are stored. Those entries are the ones the unmasked matrix has, bit for
  bit; voxels outside have empty rows, whatever dose they received. On a CT a large part of
  the entries lies in the air around the patient.
- **`storage="compact"`** stores an entry in 12 bytes instead of 24: int32 voxel index,
  float32 dose and sigma. That rounds each value by at most 6e-8 of itself.

Megabytes per beamlet on a synthetic thorax CT in 3 mm voxels, 27 % of them in the body:

| | 200 MeV electron spot | 5 mm 6 MV beamlet |
|---|---|---|
| default | 1.83 | 2.60 |
| `voxel_mask` | 0.88 | 1.55 |
| `storage="compact"` | 0.92 | 1.30 |
| both | 0.44 | 0.78 |

The saving from the mask depends on how much air the CT contains. Include in the mask every
voxel an objective or a DVH reads.

### Gradients without the matrix

An optimizer's gradient needs the Dij only through `D^T a`, with `a = dL/dD` the
objective's derivative per voxel. `run_beamlet_contraction` scores that product per
beamlet directly, from the same histories `run_dij` would transport, with a batch sigma
per component and no dense map, truncation or compaction:

```python
g = engine.run_beamlet_contraction(source, a, n_histories_per_beamlet=200_000,
                                   n_batches=10, seed=20260726)
g.values, g.sigma    # one number per beamlet
```

Both engines have it; on Warp, `a` may also be a `wp.float64` array already on the
device. With leaf-edge beamlets — a `SegmentedEdgeSource` lists every leaf tip and jaw
edge of a segmented fan or arc (`pyradmc.geometry.segment_edges`) — the components are
the objective's derivatives with respect to the edge positions, which is what a Monte
Carlo direct aperture optimization steps on. The estimators, their oracle and their
stated limits are in `pyradmc.geometry.aperture_gradient`; leaf scatter is not covered.

## Pencil-beam kernels

A mono-energetic pencil-beam kernel is the dose an infinitely narrow beam deposits in a
homogeneous medium, binned by depth and by radius about the beam axis. Bin dose in
cylindrical shells instead of voxels by handing `run` a `CylindricalScoringGrid`:

```python
from pyradmc import (
    CylindricalScoringGrid, PencilBeamSource, geometric_edges, graded_edges,
)

grid = VoxelGrid.uniform_water(shape=(64, 64, 50), spacing=(0.25, 0.25, 0.2))
cylinder = CylindricalScoringGrid.for_grid(
    grid,
    # Equal-ratio shells resolve the near-axis gradient; graded depth bins spend
    # resolution on the build-up and coarsen through the flat tail.
    radial_edges=geometric_edges(r_max=6.0, n_shells=28, r_min=0.05),
    depth_edges=graded_edges([(0.0, 2.0, 0.05), (2.0, 10.0, 0.25)]),
)
source = PencilBeamSource(energy=6.0, position=(8.0, 8.0, -0.1), direction=(0.0, 0.0, 1.0))

result = engine.run(source, n_histories=200_000, n_batches=10, seed=20260726,
                    scoring_grid=cylinder)

result.dose          # (n_depth, n_shells), MeV/g per history
result.dose_sigma    # per-shell 1 sigma, from the same batch statistics as always
cylinder.depth_centers, cylinder.radial_centers   # the abscissae to plot against
```

The same call runs on the reference, Warp CPU and Warp CUDA backends. Shells are cheap
statistically: each averages over the whole azimuth, so a kernel resolves at history
counts a Cartesian grid would need orders more for.

!!! warning "Scoring below the transport voxel needs `deposit_resolution_cm`"

    A condensed-history substep is capped at the transport voxel face, and its
    collision loss is filed at the half-step midpoint. Once steps are longer than a
    voxel — above roughly 2 MeV at 0.25 cm voxels — every deposit lands near the
    voxel centre, and a dose profile binned *below* the voxel picks up a large
    modulation at the voxel pitch (78 % peak-to-trough at 6 MeV).

    Pass `deposit_resolution_cm=cylinder.deposit_resolution_cm` to file each
    half-step in pieces that fine instead. It moves energy only *within* a voxel, so
    nothing scored at voxel resolution changes; it costs roughly 1.4x to 2x. Leave
    it off when your dose grid is the transport grid.

    Take the value from the scoring geometry rather than picking one. It must
    **divide** the bin widths: deposits sit at a fixed spacing from the step start
    and step starts are pinned to voxel faces, so a spacing that does not divide the
    bin aliases against it at a fixed phase, leaving a standing ripple. Over 0.025 cm
    bins at 15 MeV, a 0.010 cm spacing leaves 12.7 % peak-to-trough. A divisor
    leaves only the part an inclined step adds, which falls with the spacing: the
    suggested half bin leaves 1.4 % there and 0.005 cm 0.5 %; at 200 MeV under 1 cm
    voxels and 1 mm bins, the suggested 0.05 cm leaves 0.1 %. At clinical energies,
    where steps are steeply inclined, a fifth of the bin brings it to about 0.5 %.

!!! note "The cylinder is scoring, not geometry"

    Transport still runs on the rectilinear `VoxelGrid` — the phantom is a water **box**
    that surrounds the binned cylinder, which is also what keeps the outermost shell under
    full lateral scatter conditions. Nothing about the physics changes when you choose
    this binning; deposits landing in the box but outside the shells are booked to
    `result.energy_unscored`, so the energy ledger stays exact.

    Per-shell mass is the analytic annulus volume, which is exact only in a uniform
    medium. `for_grid` refuses a region the phantom does not cover or does not fill
    uniformly — use `ScoringGrid` for a heterogeneous phantom.

Electron primaries work through `primary_kind="electron"`. Electron beams, VHEE included,
are not yet certified: see [Electron beams](#electron-beams).

`examples/pencil_kernel_demo.py` runs both and saves a figure.
`examples/pencil_kernel_database.py` sweeps an energy series into a single `.npz`
kernel table, and reports the achieved statistics per dose band.

## Electron beams

Electron beams, up to very-high-energy electrons (VHEE), are in scope but **not yet
certified**. Depth doses of pencil beams agree with TOPAS at 6, 15 and 150 MeV
([what was compared](validation.md#electron-pencil-beams-against-topas)); clinical fields
and measurements have not been compared. Treat their doses as research output.

![One VHEE spot, an optimized four-beam plan and its dose-volume histograms](assets/vhee_dij_demo.png)

`examples/vhee_dij_demo.py` goes through a whole small VHEE plan: four crossing 200 MeV spot
fields on a thorax-like phantom, one compact influence matrix per beam stored only inside
the body, and spot weights from a small optimizer. The 324 spots of 50,000 electrons take
about 3 s on a workstation GPU (RTX A6000). The rest of this section explains its parts.

A scanned electron beam is a set of spots, and each spot is one beamlet of the
influence matrix. Two spot sources describe the beam at an emission plane, such as the
nozzle exit:

- `GaussianElectronSpotBeamletSource`: Gaussian position per transverse axis, with every
  electron travelling along the beam axis.
- `EmittanceElectronSpotBeamletSource`: a BiGaussian phase space per transverse axis,
  given by the width, the divergence (rms slope) and their correlation.

Each has a single-spot open-field sibling for `run`: `GaussianElectronSpotSource` and
`EmittanceElectronSpotSource`.

```python
from pyradmc import EmittanceElectronSpotBeamletSource

spots = EmittanceElectronSpotBeamletSource(
    energies=12.0,                                # MeV: one value, or one per spot
    centers=[(4.0, 4.0, -1.0), (8.0, 4.0, -1.0)], # cm, on the emission plane
    sigma_u=0.4, sigma_v=0.4,                     # rms width, cm
    divergence_u=0.01, divergence_v=0.01,         # rms slope, rad
    correlation_u=0.3,                            # width-slope correlation
)
dij = engine.run_dij(spots, n_histories_per_beamlet=2_000, n_batches=4, seed=1)
```

Beamlet sources declare the particles they emit (`particle_kinds`). The engines resolve
`"auto"` physics from that and transport each primary as what it is. A beamlet source
that declares nothing emits photons, as before.

Without anything else, electrons fly straight through vacuum from the emission plane to
the grid, which is exactly the drift of the beam's phase space. To account for the air
between the nozzle and the patient without voxelizing it, build the engine with an
`AirGap`: a box of air that contains the grid and the emission plane.

```python
from pyradmc import AirGap

gap = AirGap(lower=(-20.0, -20.0, -101.0), upper=(30.0, 30.0, 11.0))  # dry air by default
engine = WarpEngine(grid=grid, cross_sections=xs, air_gap=gap)
```

How the air is crossed is the `air_gap` process of `PhysicsOptions`:

- `"transport"` transports photons, electrons and positrons through the air with the
  same physics as in the voxels, in a homogeneous medium that is never voxelized. A
  particle that leaves the grid into the box is followed until it comes back into the
  grid or leaves the box, and the delta rays, bremsstrahlung and scatter it makes in
  the air are transported too. The air is field-free, and a substep in it is at most
  `AirGap(..., max_substep=5.0)` cm long; the 5 cm default is the measured one, and a
  shorter cap costs more substeps for no gain in the lateral spread. This is what
  `"auto"` resolves to for a forward `run`.
- `"analytic"` moves each charged particle across the air in one sampled step, with
  Fermi-Eyges position and angle spread and the mean (CSDA) energy loss. No secondaries
  are made in the air, photons cross it as vacuum, and a particle leaving the grid
  escapes. This is what `"auto"` resolves to for `run_dij`, where one step per primary
  keeps a beamlet's cost in the patient.
- `"vacuum"` ignores the air.

A plan optimized on a Dij and recalculated with `run` is therefore computed with two
air models, and the forward dose differs from the Dij's by what the analytic crossing
leaves out: delta rays and bremsstrahlung made in the air that reach the skin, scatter
and backscatter from the air back into the grid, energy-loss straggling, the
single-scattering tail of the angular spread (the analytic spread is Gaussian), and
the hard-collision share of the scattering in the air (a few percent of its
variance). For a 100 MeV spot after 50 cm of air, `examples/air_gap_demo.py`
measures 2 % more skin dose on the axis and 5 to 10 % less half a centimetre off it
under transport, and depth doses within 1 %; it has not been measured on a clinical
plan yet. To
compare like with like, pin both entry points to one model, with
`PhysicsOptions(air_gap="analytic")` in `run` or `"transport"` in `run_dij`.

The air's cross-sections are the source's own for the air material; both the analytic
and the tabulated source answer for air. Energy left in the air is
booked as escaped. The box's medium need not be air: any material the cross-section
source answers for, at any density, is transported the same way.

Photonuclear and electronuclear interactions are not modelled. The estimate in
[Validation](validation.md) puts their share below 0.1 % of the dose, and neutron dose
outside the field is not computed.

The analytic data reaches 1 GeV for the low-Z media. Tabulated data needs nothing
special at VHEE energies. A table compiled to the default 30 MeV is widened at launch
to cover the beam. The widened table is the same table, compiled once more from the
cached EPICS libraries into `~/.cache/pyradmc/tables` and reused afterwards. Fetch the
libraries first, because a run never downloads; see
[Widening a table at launch](data.md#widening-a-table-at-launch). The physics models are
the same as at clinical energies.

### How big a VHEE influence matrix gets

A VHEE spot's column runs through the whole patient and is several centimetres wide, so a
VHEE matrix is large. At the default truncation of 1e-4 and 24 bytes an entry, with 3 mm
spots:

| | Per spot | 400 spots (10 x 10 cm at 5 mm) |
|---|---|---|
| 200 MeV, water with bone and lung slabs, 2.5 mm voxels | 8.3 MB | 3.3 GB |
| 50 MeV, the same phantom | 13.8 MB | 5.5 GB |
| 200 MeV, thorax CT, 3 mm voxels | 1.8 MB | |

Those two fields take 7 and 14 s with `run_dij` on an RTX A6000. A spot needs only 4.5e4
(200 to 250 MeV) to 1.4e5 (50 MeV) histories for a 2 % column sigma, against about 8e5 for a
5 mm 6 MV beamlet.

Two options make the matrix smaller at no cost in run time or accuracy:
`voxel_mask` leaves out the air around the patient, and `storage="compact"` halves the
bytes. Together they take the thorax spot from 1.8 to 0.44 MB; see
[a smaller matrix](#a-smaller-matrix).

`run_dij` needs the matrix plus 1 to 1.5 GB in host memory and fits any GPU, because it
shrinks the beamlet group to fit. `run_dij_device` keeps the whole matrix on the GPU:
24 bytes an entry beside the dense group maps while the groups accumulate, and 32
bytes an entry (the matrix and a third) while they are concatenated; 12 and 16 with
`storage="compact"`. After each group
it projects the matrix from the columns so far; the automatic group shrinks when its
dense maps no longer fit beside that, and a matrix that cannot fit raises a
`MemoryError` before the next group's transport, naming its projected size, instead of
running out of memory part-way. Plan on at most about two thirds of the memory
that is free beside the transport state (at 200 MeV 4 to 5 GB of tables and queues).
Multi-beam VHEE plans can exceed an 8 GB card on that route.

Electron and positron beamlets are truncated at 1e-4 by default, as photon beamlets
are. At 1e-3 the hard cut removes a fixed share of a VHEE plan's dose once a spot has
more than about 3e4 histories: 1 to 2 % of the target dose at 100 to 250 MeV, 3 to 5 %
of the integral dose, and a quarter to a third of the dose in regions at 1 to 10 % of
the prescription, so a forward recalculation of the optimized plan would come out
higher than the matrix predicts. At 1e-4 the target moves by under 0.1 %. If the matrix is
still too large with both options above, `truncation_mode="stochastic"` at 1e-3 is
unbiased at about half the default's entries, but adds noise at low dose. The trade-offs are measured in
[the decision record](decisions.md#dij-size-and-truncation-at-vhee-energies-2026-12-04).

## Dose in a magnetic field

An MR-linac's static field is a property of the room, not of a run, so it is handed to
the engine at construction next to the grid and the cross-sections:

```python
from pyradmc import MagneticField, WarpEngine

engine = WarpEngine(
    grid=grid,
    cross_sections=xs,
    device="cuda:0",
    magnetic_field=MagneticField.uniform((0.0, 0.0, 1.5)),  # tesla, engine frame
)
```

Components are in the engine frame: on an axial CT read through the CT adapter, the
bore (superior-inferior) axis is `z`, so a Unity-like 1.5 T field is `(0, 0, ±1.5)`
with the sign a vendor datum. A measured or simulated bore field goes in as a vector
map — `MagneticField(values, spacing, origin)` with `values[i, j, k]` the three
components at cell centres on its own rectilinear grid, interpolated trilinearly — or as
one vector per transport voxel with `MagneticField.on_grid(grid, values)`. A gridded map
must cover the transport grid; the engine refuses one that does not.

Every charged particle is then bent by the Lorentz force in both backends: each
substep's two chords follow the gyration arc to second order, and a gyration-angle cap
of 0.2 rad per substep keeps them there (the value validated by Malkov and Rogers for
EGSnrc). Photons are unaffected, and the result's provenance records the field.

Two things to know. **Outside the transport grid there is no field**: the world beyond
the grid is vacuum and a charged particle born there flies straight to the entry face,
so for an MR-linac setup extend the grid with real air voxels up to the phase-space or
head exit plane — the electrons returning from air to tissue (the electron return
effect) exist only where there is air to transport. And **air costs more under a field**:
there the gyration cap, not the voxel face, bounds the substep, so expect several
substeps per air voxel.

## Better cross-sections

The analytic parameterization is correct to a few percent and needs no data files. For
accuracy work, compile the tabulated backend from the IAEA EPICS evaluations — see
[cross-section data](data.md).

## The examples

Each script under `examples/` runs a small but physically meaningful problem and saves a
figure beside itself that a physicist can sanity-check at a glance. They need the
`examples` extra (matplotlib) and each runs in well under a minute:
`reference_engine_demo.py` (scatter buildup against the primary-only exponential),
`electron_transport_demo.py` (buildup vs the KERMA approximation, R50 tracking the CSDA
range), `bremsstrahlung_model_demo.py` (what the bremsstrahlung model changes in a depth
dose), `warp_backend_demo.py` (one physics source compiled three ways),
`dij_demo.py` (a beamlet column, the fluence-sum identity, a wedge plan as
`Dij @ weights`), `vhee_dij_demo.py` (a four-beam VHEE spot plan from compact, masked
matrices), `device_dij_demo.py` (the Dij kept on the GPU and a plan dose formed
there, against the host route), `dij_region_sigma_demo.py` (a region's mean dose and its sigma from the region tallies,
against the seed-to-seed spread and the column quadrature, in both sampling modes),
`dij_plan_sigma_demo.py` (plan-dose sigma from the column variances:
exact for independent columns, a lower bound for correlated ones, against a direct
forward run), `dij_truncation_demo.py` (hard against stochastic truncation: the hard
rule's bias growing with the histories, the roulette's noise by dose level),
`tabulated_demo.py` (EPDL/EEDL cross-sections), `materials_demo.py`
(bone/lung heterogeneity), `ct_demo.py` (dose on a CT), `dose_grid_demo.py` (decoupled
scoring grid and dose-to-water), `spectral_source_demo.py` (6 MV polyenergetic fan),
`collimation_demo.py` (staircase MLC field), `segmented_fan_demo.py` (four MLC segments of
one fan in a single launch: a dose column per segment, and the MU-weighted plan from one
run), `segmented_arc_demo.py` (a 36-point arc, each control point its own fan and beam
frame, in one launch), `aperture_sampling_demo.py` (a 2 x 2 cm segment of a 10 x 10 cm
fan, uniform against aperture importance sampling at equal histories: the same dose,
less noise), `magnetic_field_demo.py` (the electron
return effect in a water / air / water slab at 0, 0.2, 0.7, 1.5 and 3 T),
`exterior_air_demo.py` (long exact-helix steps through the air around a body: same dose,
measured wall), `virtual_source_demo.py`
(measured-primary-fluence source model), `phasespace_demo.py` (IAEA phase-space source),
`custom_source_demo.py`, `pencil_kernel_demo.py` and `pencil_kernel_database.py`
(see [pencil-beam kernels](#pencil-beam-kernels)), and `noise_bias_study.py`
(the correlated-sampling decision study).

The aperture-gradient scripts are heavier: they want a CUDA device, take about a minute
or more, and all but the first need the EPICS libraries. `aperture_gradient_demo.py`
(leaf-tip and jaw-edge dose gradients of a parallel beam: four estimators against a
finite-difference oracle), `aperture_gradient_consistency.py` (the fan leaf gradient
against the forward model's finite difference, edge by edge), `aperture_gradient_fan_dao.py`
(a Monte Carlo direct aperture optimization of a 6 MV fan, forward and gradient on the
GPU), `vmat_arc_dao.py` (the same for a 36-angle arc under a leaf-speed limit) and the
study `aperture_gradient_feasibility.py` (gradient precision against histories per
edge, about four minutes).

### The commissioning example

![Central-axis depth doses for a sweep of square fields, and the rectangular output-factor matrix](assets/commissioning_vsm_example.png)

`commissioning_vsm_example.py` runs a full beam-data commissioning session: a water phantom
at a stated SSD, square fields, and the outputs a commissioning report carries — depth doses
with dmax and PDD(10), lateral profiles in both principal directions at five depths, diagonals
of the largest field, field widths and penumbrae, and a rectangular x-by-y output-factor
matrix. Every error bar is the spread of independent replicates, so the nonlinear quantities
carry one too. It is a [jupytext](https://jupytext.readthedocs.io/) percent notebook — open it
as a notebook or run it as a script; the whole configuration is the parameters cell at the top.

The head is **jawless with two stacked, staggered MLC layers** (29 and 28 leaf pairs of 1 cm
projected pitch, offset by half of it), built from published data about the Varian Halcyon and
driven by an unflattened beam. Leaf ends make the inplane edge and leaf *sides* make the
crossplane one, so a symmetric field steps in 1 cm even though each edge lands on a 0.5 cm
lattice. That machine was chosen because it leaves the collimator doing everything, with no
jaw to hide behind. Two results it establishes: field widths reproduce to within 0.1 mm at the
isocentre with **no fitted leaf-position offset**, from the rounded-end tangent geometry plus a
solved radiation-edge correction (the tangent ray grazes the tip, so it marks full transmission
rather than the 50 % edge — worth under 0.02 mm below a 10 x 10 field and 0.84 mm at 28 x 28);
and on an unflattened beam the field edge must be taken at the profile's **inflection point**
rather than at 50 % of the axis, because the classical construction reports a 40 mm penumbra
that describes the cone rather than the collimator.

**The source comes one of two ways.** By default it is the analytic model built in the notebook
— a spectrum, a focal spot, a radial fluence, an extra-focal term and a contaminant-electron
term — and needs no external data; most of that machine's geometry is unpublished, so the
opening cell is an explicit inventory of what is stated, fitted, bounded or invented, and the
fitted off-axis fluence table does *not* ship because it is derived from vendor measurements
(`PRIMARY_FLUENCE_FILE` is the hook for one you fit against your own). Point `PHASESPACE` at an
IAEA pair instead — or set `HALCYON_VSM_PHASESPACE` in the environment and run it unedited —
and the whole source model arrives already sampled in the particles, leaving the notebook to
supply only the collimator. That is the interesting comparison: a virtual source model fitted
through some other code's simplified collimator, pushed through an explicit one. Before
transporting anything that route rebuilds the model's *stated* spectrum and refuses the file if
the records disagree by more than 50 keV in on-axis mean energy, because a phase space that
contradicts its own documentation is a wasted run at best — a check that has already earned its
place. No phase space ships with the repository.

## Where to go next

- [Validation status](validation.md) — what has actually been gated, and against what.
- [API reference](api.md) — the supported surface.
