"""An 18 MeV photon depth dose in water against TOPAS: the pair and positron models.

This is the external benchmark behind ``"auto"`` choosing ``"bethe-heitler"`` pair
sharing and the ``"bhabha-in-flight"`` positron at clinical energies (AGENTS.md 2.8 and
2.10). At 18 MeV two in five interactions in water are pair production, so the build-up
is made by its leptons. The two models act in opposite directions there, and only
together do they come close: the pair model raises the build-up, the positron model
lowers the dose at every depth.

Reference: OpenTOPAS 4.3 with Geant4 11.4.2, ``g4em-standard_opt4``, production cuts of
0.05 mm, a zero-width pencil on a 40 x 40 x 30 cm box of ``G4_WATER``, ten million
histories, energy deposited within 19.5 cm of the axis in 1 mm depth bins.

The gate, 1 % on the energy in a depth window, sits between the model sets, measured on
Warp CUDA before this test was written (200M histories): the simple pair and positron
miss by -1.6 % at 1 to 3 cm, the detailed ones by at most 0.5 % in any window. The
reference's own statistical uncertainty is below 0.1 % per window.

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

ENERGY_MEV = 18.0
N_HISTORIES = 20_000_000

TOPAS_WINDOWS_MEV = {(1, 3): 0.204179, (3, 5): 0.361337, (5, 10): 1.175257, (10, 20): 2.217342}
"""Energy per primary (MeV) in each depth window (cm)."""

WINDOW_GATE = 0.01


def _window_ratios(physics: PhysicsOptions | str) -> dict[tuple[int, int], float]:
    """Energy in each depth window within 19.5 cm of the axis, over the TOPAS value."""
    from pyradmc.backends.warp.engine import WarpEngine

    paths = [os.environ.get(k) for k in ("PYRADMC_EPDL_PATH", "PYRADMC_EEDL_PATH")]
    if not all(p and Path(p).is_file() for p in paths):
        pytest.skip("set PYRADMC_EPDL_PATH and PYRADMC_EEDL_PATH to run this validation")
    epdl, eedl = (Path(str(p)).read_text(encoding="latin-1") for p in paths)
    side = 40.0 / 3.0  # one voxel around the axis: no face near the beam
    grid = VoxelGrid.uniform_water(shape=(3, 3, 2), spacing=(side, side, 15.0))
    edges = sorted({float(edge) for window in TOPAS_WINDOWS_MEV for edge in window})
    cylinder = CylindricalScoringGrid.for_grid(
        grid,
        radial_edges=np.array([0.0, 19.5]),
        axis=(20.0, 20.0),
        depth_edges=np.array(edges),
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
        deposit_resolution_cm=0.05,
        physics=physics,
    )
    energy = np.asarray(result.dose * cylinder.voxel_mass)[:, 0]
    return {
        window: float(value / reference)
        for (window, reference), value in zip(TOPAS_WINDOWS_MEV.items(), energy, strict=True)
    }


def test_the_default_physics_reproduces_the_topas_depth_dose() -> None:
    for (lo, hi), ratio in _window_ratios("auto").items():
        assert ratio == pytest.approx(1.0, abs=WINDOW_GATE), f"{lo}-{hi} cm: {ratio:.4f}"


def test_the_simple_pair_and_positron_do_not() -> None:
    """The gate has the power to tell the model sets apart, in the build-up."""
    simple = PhysicsOptions(pair="uniform-split", positron="moller-at-rest")
    assert _window_ratios(simple)[1, 3] < 1.0 - WINDOW_GATE
