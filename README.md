# pyRadMC

[![PyPI version](https://img.shields.io/pypi/v/pyRadMC.svg)](https://pypi.org/project/pyRadMC/)
[![CI](https://github.com/e0404/pyRadMC/actions/workflows/ci.yml/badge.svg)](https://github.com/e0404/pyRadMC/actions/workflows/ci.yml)
[![codecov](https://codecov.io/gh/e0404/pyRadMC/graph/badge.svg)](https://codecov.io/gh/e0404/pyRadMC)
[![Documentation](https://readthedocs.org/projects/pyradmc/badge/?version=latest)](https://pyradmc.readthedocs.io/en/latest/)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![Checked with mypy](https://www.mypy-lang.org/static/mypy_badge.svg)](https://mypy-lang.org/)

Fast photon and electron Monte Carlo dose engine for radiotherapy treatment planning, up to
very-high-energy electron (VHEE) beams.

> **Status: pre-1.0 research software.** The physics, both backends and the influence-matrix
> pipeline are complete and test-pinned, but the software is young, and the validation it has
> passed is stated precisely on the
> [validation status](https://pyradmc.readthedocs.io/en/latest/validation/) page rather than
> claimed broadly. **Do not use it for anything clinical, now or later, without independent
> validation.**

The primary product is a **beamlet-resolved dose influence matrix (Dij)** for photon IMRT/VMAT
planning: sparse CSC columns with a per-entry statistical uncertainty, computed on CPU and CUDA
from a single physics source by tagging every history's whole secondary family with its beamlet
of origin. Scheduling — grouping, chunking, batch merging, which GPU gets which column — cannot
change the matrix by one bit (test-pinned). The Warp engine can also hand the matrix over as
device arrays (`run_dij_device`), for an optimizer that keeps it on the GPU. With
`region_masks` it also keeps each column's per-batch dose over named regions, from which
`DijResult.region_dose` gives a plan's region mean with an exact sigma; under the default
correlated sampling the per-entry sigmas cannot give that (`examples/dij_region_sigma_demo.py`).
Scanned electron spots, VHEE included, are beamlets of the same matrix
(`examples/vhee_dij_demo.py`); electron doses are not certified yet.
Measured end to
end on a laptop RTX 4070 at
planning statistics: **~1.1e7 histories/s**, i.e. a 100-beamlet 6 MeV field at 2–3 %
per-beamlet sigma in single-digit seconds.

For direct aperture optimization, both engines also score an objective's gradient `D^T a`
without assembling the matrix (`run_beamlet_contraction`), and a leaf tip or jaw edge can
itself be the column: Monte Carlo derivatives of the dose with respect to the aperture, for
every edge of a segmented fan or arc in one run (`pyradmc.geometry.aperture_gradient`,
`pyradmc.geometry.segment_edges`; `examples/aperture_gradient_fan_dao.py`,
`examples/vmat_arc_dao.py`).

![One physics source compiled three ways, and the throughput gap](https://raw.githubusercontent.com/e0404/pyRadMC/main/docs/assets/warp_backend_demo.png)

The same 6 MeV beam computed with the reference interpreter and with the Warp compilation of
the *identical* physics source on CPU and CUDA (`examples/warp_backend_demo.py`). The
depth-dose curves agree within their error bands; the bars show why the backend exists.

![One Dij column, the fluence-sum identity, and a wedge plan recombined from the matrix](https://raw.githubusercontent.com/e0404/pyRadMC/main/docs/assets/dij_demo.png)

The point of the whole exercise (`examples/dij_demo.py`): one beamlet's dose column with the
truncated tail visible (left); the open field recombined from the columns at unit weights
against an independently simulated open field (middle — columns partition the field exactly);
and a wedge plan as `Dij @ weights`, no re-simulation (right), which is the loop a
treatment-plan optimizer runs thousands of times.

![Hard and stochastic Dij truncation: kept plan dose against histories, and per-voxel noise](https://raw.githubusercontent.com/e0404/pyRadMC/main/docs/assets/dij_truncation_demo.png)

Truncating each column below a fraction of its maximum keeps the matrix sparse, and the
fraction and how the tail is dropped matter (`examples/dij_truncation_demo.py`). A hard
cut removes a dose that grows with the histories per beamlet (left: at 1e-3, 1.9 % of a
400-beamlet plan at 5k and 6.3 % at 80k). The default is the hard cut at 1e-4, for
photon and electron beamlets alike: on a TG-119 plan at realistic statistics it moves
the target and the core by at most 0.24 % of the prescription, where 1e-3 removed 3 to
8 % of the target dose, at about 9 times the entries
([decision record](docs/decisions.md)). The opt-in `truncation_mode="stochastic"` plays
Russian roulette on the tail instead, so every plan dose of non-negative scores is
unbiased, at the price of a per-voxel noise that does not fall with the histories and
dominates the low-dose region (right, at 1e-3).

## Install

```bash
pip install pyRadMC              # reference backend; NumPy and SciPy only
pip install "pyRadMC[warp]"      # production backend, CPU and CUDA
pip install "pyRadMC[ct]"        # CT image reading (SimpleITK)
```

Until the first tagged release reaches PyPI, install from a clone instead:
`pip install -e ".[warp]"`.

| Backend | Role | Devices |
|---|---|---|
| `ref` | correctness oracle; never optimized | CPU (NumPy) |
| `warp` | production | CPU, CUDA |

Warp needs no CUDA toolkit to install and runs on the CPU without a GPU; CUDA is used when a
device is present. The two backends are validated against each other statistically — CPU and
GPU results are never bit-identical, but each is bit-reproducible on its own device for a
given seed.

Both backends reuse deterministic Goudsmit-Saunderson tables from
`~/.cache/pyradmc/gs-grid`. The reference sampler loads existing nodes and grows
the stored window on demand, so fresh processes reuse previous table builds.

The default GS tables use bounded planar construction for clinical small-angle
composition and a continuous widest-bin tail. This accuracy change moves the
measured default-step electron PDD by up to about 0.4% of its maximum and a
6 MV photon PDD by about 0.05%; it does not certify electron beams or justify
reducing the step fraction. Cache version 3 triggers a fresh table build.
The magnetic build-up gate was calibrated after its noisy peak estimator
blocked integration; the candidate and unchanged base now pass both paths
without retries, with the physical 2 mm limit unchanged.
See the [measurement and integration record](docs/decisions.md#clinical-screening-gs-integration-2026-12-10)
and [gate calibration and its limits](docs/decisions.md#magnetic-build-up-gate-calibration-2026-12-11).

## Quick start

```python
from pyradmc import AnalyticCrossSections, HostRNG, PencilBeamSource, ReferenceEngine, VoxelGrid

grid = VoxelGrid.uniform_water(shape=(16, 16, 16), spacing=(1.0, 1.0, 1.0))
xs = AnalyticCrossSections(geometry_densities=grid.max_density_by_material())
source = PencilBeamSource(energy=6.0, position=(8.0, 8.0, -1.0), direction=(0.0, 0.0, 1.0))

result = ReferenceEngine(grid=grid, cross_sections=xs, rng=HostRNG()).run(
    source, n_histories=80_000, n_batches=10, seed=20260726
)
result.dose          # MeV/g per emitted history, on the scoring grid
result.dose_sigma    # batched 1-sigma
result.provenance    # version, seed, cutoffs, backend, device, cross-sections
```

Swap in `WarpEngine(grid=..., cross_sections=..., device="cuda:0")` for the production backend —
the `run` signatures are identical. Everything importable from the top-level `pyradmc`
namespace is public API.

For MR-linac geometries, a static magnetic field is world data handed to either engine at
construction — `magnetic_field=MagneticField.uniform((0.0, 0.0, 1.5))`, or a per-voxel or
trilinear vector map on its own grid — and every charged particle is bent by the Lorentz force
(photons are unaffected). Without a field the engines are byte-identical to before the field
existed. Air is where a field costs most, so under a uniform field the engines by default take
exact-helix steps through the air away from the body and warn once that they do
(`examples/exterior_air_demo.py`; a named approximation, see AGENTS.md section 8). Pass
`exterior_air=None` for the gyration-capped stepping everywhere.

![6 MV photons in a transverse field: the electron return effect](https://raw.githubusercontent.com/e0404/pyRadMC/main/docs/assets/magnetic_field_demo.png)

`examples/magnetic_field_demo.py`: a water / air / water slab at 0, 0.35 and 1.5 T. Electrons
leaving the upstream water into the air gyrate back and redeposit — the electron return
effect — while the downstream slab, no longer fed across the gap, rebuilds from its own
surface; the lateral profile before the gap skews in the direction of the Lorentz force.

From here, the [documentation](https://pyradmc.readthedocs.io/) carries the rest:
[getting started](https://pyradmc.readthedocs.io/en/latest/getting-started/) (GPU runs, the
influence matrix, pencil-beam kernels, a tour of the `examples/`),
[validation status](https://pyradmc.readthedocs.io/en/latest/validation/) — read it before
trusting a number — and
[cross-section data](https://pyradmc.readthedocs.io/en/latest/data/) (the engine ships no
libraries; the tabulated backend compiles from the IAEA EPICS evaluations, digest-verified).

## Contributing

Read [`AGENTS.md`](AGENTS.md) before contributing — it is the governing document, written for
human and agentic contributors alike; [`CONTRIBUTING.md`](CONTRIBUTING.md) is the short version
of the mechanics. Work lands on `develop` through squash-merged pull requests; `main` carries
releases only.

## License

Apache-2.0. See [`LICENSE`](LICENSE).
