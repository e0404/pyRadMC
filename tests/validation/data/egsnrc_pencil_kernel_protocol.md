# Pencil-beam kernel benchmark: simulation protocol

Protocol for computing the EGSnrc (and optional TOPAS/Geant4) reference for
mono-energetic photon pencil-beam kernels in water, against which the kernel database
of `examples/pencil_kernel_database.py` is validated.

This is a *fully specified* benchmark, unlike
`center_ray_dose_EGSNrc_intRadius6.0mm.txt`: the geometry is a half-space (no free
parameters), per-bin uncertainties are stored, and dose is absolute. Those three
omissions are what limits the existing depth-dose gate to 5 %/3 mm
(`AGENTS.md` section 8); this benchmark exists to remove them.

The gate tolerance is not set here. It is the maintainer's decision once the
reference and its uncertainties exist.

---

## Common setup (all runs)

- **Geometry**: water half-space, front face at `z = 0`, vacuum upstream.
  Cylinder radius = depth = **100 cm**.
- **Material**: ICRU water, rho = 1.000 g/cm^3, I = 75 eV (matches the engine's
  Berger-Seltzer ICRU-37 stopping).
- **Source**: mono-energetic photon pencil, on-axis, normal incidence
  (DOSRZnrc `ISOURC=0`, `RBEAM=0`, `IQIN=0`).
- **Binning**: a 2:1 coarsening of the database grid — **49 shells** (the 0.1 mm
  central disc plus every 2nd geometric edge out to 30 cm) by **76 depth bins**
  (25/30/8/13 per graded segment, out to 32 cm). Two reasons: it stays inside
  DOSRZnrc's default region limits, and its edges are a strict subset of the
  database edges, so rebinning pyRadMC onto it is an exact mass-weighted sum with
  no interpolation.
- **Output**: absolute dose per incident photon **and** per-bin sigma. Target
  sigma <= 0.5 % (1 sigma) in the gated ROI.
- **Record**: EGSnrc version, the full transport parameter block, RNG seeds,
  histories per job, and the job recombination if split.

---

## Config A — truth reference

The reference the gate runs against.

```
AE=0.521  AP=0.001  ECUT=0.521  PCUT=0.001  SMAX=1e10  ESTEPE=0.25  XIMAX=0.5
Electron-step=PRESTA-II   BCA=EXACT (skin depth 3)   Spin effects=On
Brems xsec=NRC   Brems angular=KM   Pair xsec=NRC   Pair angular=KM   Triplet=On
Bound Compton=Norej   Radiative Compton corr=Off   Photoelectron angular=On
Atomic relaxations=On   Rayleigh=On   EII=ik   Photonuclear=Off
```

- [ ] **Gated band (21 energies)** — the database grid, so nothing is interpolated:
      0.3, 0.4, 0.5, 0.6, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 4, 5, 6, 7,
      8, 9, 10, 12, 15 MeV.
- [ ] **Diagnostic band (3 energies), ungated** — measures the cost of no Rayleigh;
      below 0.3 MeV a gate would test the approximation, not the code:
      0.1, 0.15, 0.2 MeV.
- [ ] **Grid-adequacy midpoints (5 energies)** — against the database's *energy
      interpolation*; the only thing that justifies the 22-point grid:
      0.45, 0.875, 2.25, 4.5, 13.5 MeV.

**Why 15 MeV is the ceiling**: the O-16 (gamma, n) threshold is 15.66 MeV, so
photonuclear off is exact below it rather than an approximation to be stated.

**Why 0.3 MeV is the gated floor**: coherent scattering, photoelectric and
bound-versus-free incoherent together fall below ~1 % of the total attenuation
coefficient in water there. (At 0.1 MeV coherent alone is ~3 %.) Separately, with
`ECUT_MEV = 0.200` the maximum Compton electron equals ECUT at 0.347 MeV, so
0.3 MeV isolates the photon channels with no electron transport at all, and
0.4 MeV is the first point that exercises coupled transport.

## Config B — cut-matched

Config A with `AE = ECUT = 0.711` and `AP = PCUT = 0.050` (EGSnrc electron
energies are total, so 0.711 = 200 keV kinetic).

- [ ] 0.3, 1.25, 3, 6, 10, 15 MeV

**A - B is the dosimetric cost of the shipped DPM cutoffs** — the measurement
`AGENTS.md` section 2.8 requires before anyone proposes moving `ECUT_MEV` or
`PCUT_MEV`.

## Config C — approximation-matched

Config B plus `Rayleigh=Off`, `Bound Compton=Off`, `Atomic relaxations=Off`,
`Photoelectron angular=Off`, `Pair angular=Off`, `Triplet=Off`, `EII=Off`.

- [ ] 0.3, 1.25, 3, 6, 10, 15 MeV

**C - B is the cost of the stated data approximations.** With A - B, the residual
decomposes as:

| Difference | What it measures |
|---|---|
| pyRadMC - C | transport and sampling error |
| C - B | stated data approximations |
| B - A | the cutoffs |

Two differences EGSnrc cannot be made to match, and which therefore stay inside
the first term: the engine's thin-target 1/k bremsstrahlung with forward emission,
and its Goudsmit-Saunderson table versus EGSnrc's multiple scattering.

---

## Sensitivity checks

Each turns metadata that would otherwise go unrecorded into a measured number.

- [ ] **Boundary-crossing algorithm**: PRESTA-I versus EXACT at 6 MeV. EXACT fires
      at every region boundary and the inner shells are 0.1 mm; if the difference
      is under the statistical noise, run the sweep with PRESTA-I and record that
      the check was made.
- [ ] **Phantom size**: radius = depth of 60 cm versus 100 cm, at 0.3 and 15 MeV.
      Bounds the convergence to the half-space limit (the photon mean free path is
      ~55 cm at 15 MeV).
- [ ] **Pilot**: 10^7 histories at 15 MeV, project the sweep cost before
      committing. The 0.1 mm axis disc at shallow depth dominates; if it cannot
      reach 0.5 % affordably, exclude that shell from the gate rather than
      inflating the history budget.

---

## TOPAS/Geant4 — independent second reference

Run as a config-A analogue only. Do not attempt to match B or C: Geant4
production thresholds are ranges rather than energies, and Geant4 has no photon
*transport* cutoff, so a cut-matched run would be an approximate mapping
presented as an exact one. EGSnrc already performs that decomposition. The value
here is code independence, which is highest when the run is unconstrained.

- [ ] Same 21 gated energies. `g4em-standard_opt4`, EM only, photonuclear off.
- [ ] Cuts 0.05 mm for e-, e+ and gamma in the phantom; verify the *printed*
      converted thresholds rather than trusting the range values. Fluorescence and
      Auger on.
- [ ] Score **`EnergyDeposit`** on a fine uniform mesh (~3000 radial bins), then
      rebin to the reference edges by summing energy and dividing by the rebinned
      mass. Do not score dose and average it — rebinning a dose *density* without
      mass weighting is wrong and quiet enough to survive review.
- [ ] Report `Sum` and `Standard_Deviation`.

If TOPAS and EGSnrc agree inside their combined sigma, the gate can be set against
either. If they do not, that is more informative than the gate.

---

## pyRadMC side

- [ ] **Box-size convergence** at 15 MeV (the 64 x 64 x 34 cm database box versus a
      larger one). The benchmark is a half-space; this defines the gated ROI.
- [ ] **Both data sources**: gate the tabulated (EPICS) source, and run the
      analytic source at the same energies as a data-layer diagnostic. Same
      harness, so it is nearly free, and it re-measures the claim in
      `docs/decisions.md` that the tabulated backend barely differs, on a benchmark
      that can resolve it.
- [ ] **Oracles**, in the order `AGENTS.md` section 4 fixes: chi-squared over the
      ROI with combined per-bin sigma as the gate, the voxelwise z-score map as the
      diagnostic when it fails, gamma reported as a figure only. Plus four
      low-noise integral checks that catch systematic bias chi-squared spreads
      thin: radially integrated depth dose (directly comparable to the existing
      benchmark), depth-integrated radial profile, absorbed fraction versus energy,
      and r50/r90 containment radii versus depth.
- [ ] **Deliverable**: the new benchmark file, a README recording every parameter
      above, and its own test. The existing 5 %/3 mm depth-dose gate is untouched.
