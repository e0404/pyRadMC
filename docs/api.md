# API reference

Everything on this page is importable directly from the top-level `pyradmc` namespace and
is **supported and versioned**. Anything not documented here is an implementation detail
that may move between releases, even if it is importable.

```python
from pyradmc import VoxelGrid, ReferenceEngine, WarpEngine  # etc.
```

Re-exports are lazy, so importing `pyradmc` costs nothing and does not pull in NumPy,
SciPy, Warp or SimpleITK. A core-only install can name `WarpEngine` without having warp
installed; touching it then raises an error naming the extra to install.

## Engines

::: pyradmc.backends.ref.engine.ReferenceEngine

::: pyradmc.backends.warp.engine.WarpEngine

## Physics models

::: pyradmc.physics_options.PhysicsOptions

::: pyradmc.physics_options.ResolvedPhysics

::: pyradmc.physics_options.resolve_physics

::: pyradmc.physics_options.PHYSICS_MODELS

::: pyradmc.physics_options.run_energy_ceiling

## Results

::: pyradmc.backends.results.TransportResult

::: pyradmc.backends.results.RunProvenance

::: pyradmc.scoring.dij.DijResult

::: pyradmc.scoring.dij.RegionTally

::: pyradmc.backends.warp.dij.DeviceDijResult

::: pyradmc.scoring.contraction.ContractionResult

## Geometry and scoring

::: pyradmc.geometry.grid.VoxelGrid

::: pyradmc.geometry.field.MagneticField

::: pyradmc.geometry.air_gap.AirGap

::: pyradmc.geometry.exterior.ExteriorAirMap

::: pyradmc.scoring.grid.ScoringGrid

::: pyradmc.scoring.cylinder.CylindricalScoringGrid

::: pyradmc.scoring.cylinder.uniform_edges

::: pyradmc.scoring.cylinder.geometric_edges

::: pyradmc.scoring.cylinder.graded_edges

::: pyradmc.scoring.cylinder.common_bin_divisor

## Cross-sections and materials

::: pyradmc.data.interface.CrossSectionSource

::: pyradmc.data.interface.PhotonProcess

::: pyradmc.data.analytic.AnalyticCrossSections

::: pyradmc.data.tabulated.source.TabulatedCrossSections

::: pyradmc.data.tabulated.recipe.TableRecipe

::: pyradmc.data.tabulated.extension.TableExtensionError

::: pyradmc.data.materials.MaterialData

## Sources

::: pyradmc.geometry.source.Source

::: pyradmc.geometry.source.BeamletSource

::: pyradmc.geometry.source.Primary

::: pyradmc.geometry.source.PencilBeamSource

::: pyradmc.geometry.source.ParallelBeamSource

::: pyradmc.geometry.source.BeamletGridSource

::: pyradmc.geometry.source.GaussianSpotBeamSource

::: pyradmc.geometry.source.GaussianSpotBeamletSource

::: pyradmc.geometry.electron_spot.EmittanceElectronSpotBeamletSource

::: pyradmc.geometry.electron_spot.EmittanceElectronSpotSource

::: pyradmc.geometry.electron_spot.GaussianElectronSpotBeamletSource

::: pyradmc.geometry.electron_spot.GaussianElectronSpotSource

::: pyradmc.geometry.source.PrimaryFluenceBeamSource

::: pyradmc.geometry.source.PrimaryFluenceBeamletSource

::: pyradmc.geometry.source.SpectralBeamSource

::: pyradmc.geometry.source.SpectralBeamletSource

::: pyradmc.geometry.source.CompositeSource

::: pyradmc.geometry.source.CompositeBeamletSource

::: pyradmc.geometry.phasespace.PhaseSpaceSource

::: pyradmc.geometry.phasespace.InMemoryPhaseSpaceSource

## Spectra

::: pyradmc.geometry.spectrum.Spectrum

::: pyradmc.geometry.spectrum.ali_rogers_mv

## Primary fluence

::: pyradmc.geometry.fluence.RadialFluence

## Random numbers

::: pyradmc.rng.host.HostRNG

## Accuracy-defining constants

These live in one place so that a change to any of them is visible in a diff. They are
not tuning knobs: changing one requires a test demonstrating the dosimetric effect.

::: pyradmc
    options:
      members:
        - ECUT_MEV
        - PCUT_MEV
        - DIJ_TRUNCATION_RELATIVE
        - DIJ_TRUNCATION_RELATIVE_CHARGED
        - HIGH_ENERGY_PHYSICS_THRESHOLD_MEV
        - PHOTON_ROULETTE_MEV
        - PHOTON_ROULETTE_SURVIVAL
        - PHOTON_ROULETTE_WEIGHT_CAP
        - PHOTON_SPLIT_N
        - ELECTRON_MASS_MEV
        - MEV_C_PER_TESLA_CM
        - GY_PER_MEV_PER_G
        - RAYLEIGH_MOMENTUM_TRANSFER_PER_MEV
      show_root_heading: false

## Subsystems documented at module level

These are coherent subsystems with their own vocabulary rather than names a first script
reaches for. They are supported, but imported from their modules:

| Module | What it provides |
|---|---|
| `pyradmc.geometry.collimation` | Jaw pairs, rounded-tip MLC, collimated and transmission-mask source wrappers |
| `pyradmc.geometry.head` | Treatment-head pre-solve producing an exit-plane phase space |
| `pyradmc.geometry.fan` | Single-source scalar samplers of the divergent spectral fan (uniform, and aperture importance-sampled) and of a discrete CDF draw, shared by the in-kernel generators |
| `pyradmc.geometry.segments` | The segments of one collimated fan — or the control points of an arc, one fan and beam frame each — as Dij beamlets, and their MU-weighted plan view; opt-in aperture importance sampling (`aperture_sampling=delta`) concentrates each segment's histories on its opening, unbiased |
| `pyradmc.geometry.aperture_gradient` | Monte Carlo dose derivatives with respect to leaf tips and jaw edges: the divergent-fan edge estimator an optimizer uses, and for monoenergetic parallel beams the exact estimator, its finite-difference oracle, the pathwise (Warp-taped) derivative and the bixel and profile-aware chain rules |
| `pyradmc.geometry.segment_edges` | Every leaf and jaw edge of a segmented fan or arc as the beamlets of one gradient source, generated in-kernel on Warp |
| `pyradmc.geometry.segment_edge_steps` | The first-order dose change of a segmented fan under a small move of its edges, two non-negative columns per segment |
| `pyradmc.scoring.contraction` | The beamlet contraction `g = D^T a` scored per batch without a Dij, behind both engines' `run_beamlet_contraction` |
| `pyradmc.adapters.ct` | Hounsfield calibration and CT image reading |
| `pyradmc.data.tabulated` | Table precompiler and the EPICS build tool |
| `pyradmc.study` | Toy fluence optimizer and DVH endpoints, used by the noise/bias study |
