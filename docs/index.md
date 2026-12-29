# pyRadMC

Pythonic, multi-modality, fast Monte Carlo dose engine for radiotherapy treatment planning,
built on [NVIDIA Warp](https://github.com/NVIDIA/warp): photon and electron beams, up to
very-high-energy electrons (VHEE), with [proton beams as a prototype](proton-prototype.md)
and heavier ions planned.

!!! warning "Pre-1.0 research software"

    The physics, both backends and the influence-matrix pipeline are complete and
    test-pinned, and the API is stable enough to build on. But this is young software,
    and the validation it has passed is stated precisely on the
    [validation status](validation.md) page rather than claimed broadly.

    **Do not use it for anything clinical, now or later, without independent validation.**

## What it is

The primary product is a **beamlet-resolved dose influence matrix (Dij)** for photon
IMRT/VMAT planning: sparse CSC columns with a per-entry statistical uncertainty, computed
on CPU and CUDA from a single physics source by tagging every history's whole secondary
family with its beamlet of origin.

Because RNG streams are pure functions of `(seed, history)` and scoring is associative
fixed-point, *how* beamlets are scheduled — grouping, chunking, batch merging, which GPU
gets which column — cannot change the matrix by one bit. That is test-pinned, along with
per-column statistical equivalence to the reference oracle and DVH-endpoint tests of
the column truncation. The default, hard truncation (at 1e-4 of the column maximum)
removes a dose that grows with the histories per beamlet, small at that threshold in
the target and larger in the low-dose region; an opt-in stochastic mode removes that
bias at the price of per-voxel noise ([validation status](validation.md) states both).

Measured end to end on a laptop RTX 4070 at planning statistics: **~1.1e7 histories/s**,
i.e. a 100-beamlet 6 MeV field at 2–3 % per-beamlet sigma in single-digit seconds.

## Why it exists

Existing photon Monte Carlo engines are, broadly, one of three things: licensed
incompatibly with open-source projects, too slow for treatment-plan optimization, or
closed-source. pyRadMC is an attempt at the fourth thing: permissively licensed, fast
enough for beamlet-resolved planning, and readable.

## Design commitments

- **DPM-class physics.** Macroscopic condensed-history electron transport with a random
  hinge and a Goudsmit-Saunderson multiple-scattering model (the shipped default);
  Woodcock delta tracking for photons. Tuned for photon beams of 1 to 20 MeV and electron
  beams up to VHEE energies in low-Z media. It is not a general-purpose Monte Carlo code.
- **Single-source, dual-target.** Physics routines are pure, scalar, allocation-free
  functions compiled to CPU and CUDA through [Warp](https://github.com/NVIDIA/warp). A
  pure-NumPy reference backend is the correctness oracle and is never optimized.
- **Planning-grade statistics** through variance reduction rather than brute force.
- **Cross-sections behind an interface**, so analytic and tabulated data are the same
  engine and the same API.
- **One arm per modality, certified one by one.** Photons, electrons and protons share the
  grid, the random streams and the scoring conventions, not the transport.
  [Validation status](validation.md) says what each arm has been compared with.
- **A static magnetic field is world data.** For MR-linac dose, a
  `MagneticField` (uniform, per voxel, or a trilinear map on its own grid) is handed to
  the engine next to the grid; charged particles are bent by the Lorentz force in both
  backends, photons are unaffected, and without a field the engines are byte-identical
  to before the field existed. There is no switch. Under a uniform field the engines by
  default replace the gyration-capped stepping in air away from the body with exact-helix
  steps, a named approximation they warn about once; `exterior_air=None` turns it off.

## What it deliberately does not do

- No denoising of the Dij. The optimizer exploits statistical noise; it exploits
  denoising bias too, and the latter is spatially correlated and therefore worse.
- No general geometry. Rectilinear voxel grids only.
- No neutron beams. Neutrons are followed only as secondaries of a proton beam.
- No treatment-planning system in the core.

## Two things to know before you trust a number

1. **Under correlated sampling — the default — Dij column sigmas must never be combined
   in quadrature** to form a plan-dose sigma. The columns are statistically dependent.
   See [validation status](validation.md).
2. **CPU and GPU results are never bit-identical.** Atomic float accumulation is
   non-associative. Bit-reproducibility holds *per device*, for a given seed.

Start with [getting started](getting-started.md).
