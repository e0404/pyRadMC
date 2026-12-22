"""A 15 MeV electron depth dose in water against TOPAS: what fixes the photon spectrum.

This is the external benchmark behind ``"auto"`` choosing ``"bethe-heitler"``
bremsstrahlung at clinical energies (AGENTS.md 2.8 and 2.10). Both spectra carry the
same radiative stopping power and differ only in how the radiated energy is shared
among photons. The ``1/k`` one gives too many electrons one very large loss and too few
a moderate one, so the typical electron runs too far.

Reference: OpenTOPAS 4.3 with Geant4 11.4.2, ``g4em-standard_opt4``, production cuts of
0.05 mm, a zero-width pencil on a 40 x 40 x 10 cm box of ``G4_WATER``, one million
histories, energy deposited within 19.5 cm of the axis in 1 mm depth bins. Collision
stopping agrees between the codes within 0.1 % from 1 to 150 MeV.

The gates, 0.5 % on the energy in a depth window and 0.2 mm on R50, sit between the two
models, measured on Warp CUDA before this test was written (4M histories): ``1/k`` misses
by -0.9, -1.6 and -0.8 % and +0.5 to +0.6 mm, screened Bethe-Heitler by at most 0.2 % and
0.1 mm. The reference's own statistical uncertainty is 0.03 % per window.

Needs ``PYRADMC_EPDL_PATH`` and ``PYRADMC_EEDL_PATH``; otherwise it skips.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from pyradmc import PhysicsOptions
from pyradmc.data.tabulated.precompile import compile_water
from pyradmc.data.tabulated.source import TabulatedCrossSections
from pyradmc.geometry.grid import VoxelGrid
from pyradmc.geometry.source import PencilBeamSource
from pyradmc.scoring.cylinder import CylindricalScoringGrid
from tests.conftest import SEED

wp = pytest.importorskip("warp", reason="warp-lang optional dependency not installed")

pytestmark = [pytest.mark.validation, pytest.mark.warp]

ENERGY_MEV = 15.0
N_HISTORIES = 2_000_000
BIN_CM = 0.1

TOPAS_WINDOWS_MEV = {(2, 3): 2.22695, (3, 4): 2.35675, (4, 6): 4.30718}
"""Energy per primary (MeV) in each depth window (cm)."""

TOPAS_R50_CM = 6.345

WINDOW_GATE = 0.005
R50_GATE_CM = 0.02


def _depth_deposit(physics: PhysicsOptions | str) -> np.ndarray:
    """Energy per primary in each 1 mm depth bin within 19.5 cm of the axis."""
    from pyradmc.backends.warp.engine import WarpEngine

    paths = [os.environ.get(k) for k in ("PYRADMC_EPDL_PATH", "PYRADMC_EEDL_PATH")]
    if not all(p and Path(p).is_file() for p in paths):
        pytest.skip("set PYRADMC_EPDL_PATH and PYRADMC_EEDL_PATH to run this validation")
    epdl, eedl = (Path(str(p)).read_text(encoding="latin-1") for p in paths)
    side = 40.0 / 3.0  # one voxel around the axis: no face near the beam
    grid = VoxelGrid.uniform_water(shape=(3, 3, 1), spacing=(side, side, side))
    cylinder = CylindricalScoringGrid.for_grid(
        grid,
        radial_edges=np.array([0.0, 19.5]),
        axis=(20.0, 20.0),
        depth_edges=np.round(np.arange(0.0, 10.0 + 1e-9, BIN_CM), 6),
    )
    engine = WarpEngine(
        grid=grid,
        cross_sections=TabulatedCrossSections(compile_water(epdl, eedl)),
        device="cuda:0" if wp.is_cuda_available() else "cpu",
    )
    result = engine.run(
        PencilBeamSource(
            energy=ENERGY_MEV, position=(20.0, 20.0, -1e-4), direction=(0.0, 0.0, 1.0)
        ),
        n_histories=N_HISTORIES,
        n_batches=10,
        seed=SEED,
        scoring_grid=cylinder,
        primary_kind="electron",
        deposit_resolution_cm=0.05,
        physics=physics,
    )
    return np.asarray(result.dose * cylinder.voxel_mass)[:, 0]


def _r50(energy: np.ndarray) -> float:
    """Depth in cm beyond the maximum where the deposit falls to half of it."""
    peak = int(np.argmax(energy))
    half = 0.5 * energy[peak]
    i = peak + int(np.argmax(energy[peak:] < half)) - 1
    return float(BIN_CM * (i + 0.5 + (energy[i] - half) / (energy[i] - energy[i + 1])))


def _window(energy: np.ndarray, lo: int, hi: int) -> float:
    return float(energy[round(lo / BIN_CM) : round(hi / BIN_CM)].sum())


def test_the_default_physics_reproduces_the_topas_depth_dose() -> None:
    energy = _depth_deposit("auto")
    for (lo, hi), reference in TOPAS_WINDOWS_MEV.items():
        ratio = _window(energy, lo, hi) / reference
        assert ratio == pytest.approx(1.0, abs=WINDOW_GATE), f"{lo}-{hi} cm: {ratio:.4f}"
    r50 = _r50(energy)
    assert r50 == pytest.approx(TOPAS_R50_CM, abs=R50_GATE_CM), f"R50 {r50:.3f} cm"


def test_the_one_over_k_spectrum_does_not() -> None:
    """The gates have the power to tell the two spectra apart."""
    energy = _depth_deposit(PhysicsOptions(bremsstrahlung="thin-target"))
    for (lo, hi), reference in TOPAS_WINDOWS_MEV.items():
        assert _window(energy, lo, hi) / reference < 1.0 - WINDOW_GATE
    assert _r50(energy) > TOPAS_R50_CM + R50_GATE_CM
