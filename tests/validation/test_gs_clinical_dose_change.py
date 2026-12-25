"""Dosimetric effect of adopting bounded clinical GS construction and tails.

The approved 2026-12-10 measurement found -0.407 +/- 0.009% of D_max in the
water layer just before bone, for 12 MeV electrons at fraction 0.20. This
pins that change against the historical construction, isolated as test data.
Sixteen predeclared seeds and 2e6 histories per seed are the study's counts.
The broad measured-effect band catches reverting the construction (zero
change); uncertainty is the paired seed SEM, not quadrature over voxels.
Electron output remains research output, without external certification.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

import pyradmc.data.goudsmit_saunderson as gs
from pyradmc.data.materials import CORTICAL_BONE, LUNG, MATERIALS, WATER
from pyradmc.data.tabulated import build
from pyradmc.data.tabulated.precompile import compile_materials
from pyradmc.data.tabulated.source import TabulatedCrossSections
from pyradmc.geometry.grid import VoxelGrid
from pyradmc.geometry.source import ParallelBeamSource

wp = pytest.importorskip("warp", reason="warp-lang optional dependency not installed")

pytestmark = [pytest.mark.validation, pytest.mark.warp, pytest.mark.gpu]

SEEDS = tuple(20261210 + 104729 * k for k in range(16))
HISTORIES = 2_000_000


def _version_two_planar(eta: float, theta2: float, spin: object = None) -> bool:
    """Historical construction switch, a test instrument only (spin-free law only)."""
    assert spin is None
    lam = max(0.5 * theta2 / gs.first_transport_moment(eta), gs._SERIES_MIN_LAMBDA)
    return math.exp(-lam * float(gs.cached_moments(eta)[-1])) - math.exp(-lam) > gs._SERIES_CUTOFF


def _version_two_tail(eta: float, theta2: float, n_u: int = 512, spin: object = None) -> float:
    """Historical atom on legacy nodes, preserving the original VHEE tail."""
    assert spin is None
    if not _version_two_planar(eta, theta2):
        return 0.0
    return gs._planar_table_and_tail(eta, 0.5 * theta2 / gs.first_transport_moment(eta), n_u)[1]


class _SpinFreeTabulated(TabulatedCrossSections):
    """The tabulated source on the screened-Rutherford shape it had on 2026-12-10.

    The measured change is the construction's (version 2 to 3) on that law; the
    spin-factor shape (2026-12-18) is a separate change, measured in
    docs/decisions.md ("Spin factor in the tabulated GS shape"). Both arms here
    therefore keep the spin-free law, as when the amount was recorded.
    """

    def elastic_spin_factor(self, material: int) -> None:  # type: ignore[override]
        del material
        return None


def test_clinical_tables_move_the_prebone_dose_by_the_measured_amount(tmp_path: Path) -> None:
    if not wp.is_cuda_available():
        pytest.skip("CUDA required for the fixed clinical dose measurement")
    from pyradmc.backends.warp.engine import WarpEngine

    epdl, eedl = build.library_path("epdl", None), build.library_path("eedl", None)
    if not (epdl.is_file() and eedl.is_file()):
        pytest.skip("EPICS libraries not cached")
    data = compile_materials(
        epdl.read_text(encoding="latin-1"), eedl.read_text(encoding="latin-1"), e_max=30.0
    )
    material = np.full((48, 48, 80), WATER, dtype=np.int32)
    density = np.ones(material.shape)
    material[:, :, 4:6] = CORTICAL_BONE
    density[:, :, 4:6] = MATERIALS[CORTICAL_BONE].density
    material[:, :, 8:16] = LUNG
    density[:, :, 8:16] = 0.26
    grid = VoxelGrid(shape=material.shape, spacing=(0.25,) * 3, density=density, material=material)
    source = ParallelBeamSource(12.0, -0.01, (4.0, 8.0), (4.0, 8.0))
    profiles: dict[str, np.ndarray] = {}
    for mode in ("version_two", "current"):
        with pytest.MonkeyPatch.context() as patch:
            # Experimental identities must never read or write a production file
            # or leave a stale in-process rectangle for another test.
            patch.setattr(gs, "_GS_GRID_CACHE_DIR", tmp_path / mode)
            for name in (
                "_grid_cache",
                "_lazy_grid_cache",
                "_row_cache",
                "_node_cache",
                "_legacy_tail_cache",
                "_planar_cache",
            ):
                patch.setattr(gs, name, {})
            if mode == "version_two":
                patch.setattr(gs, "uses_planar_construction", _version_two_planar)
                patch.setattr(gs, "gs_widest_bin_tail", _version_two_tail)
            xs = _SpinFreeTabulated(data, geometry_densities=grid.max_density_by_material())
            engine = WarpEngine(grid=grid, cross_sections=xs, device="cuda:0")
            samples = []
            for seed in SEEDS:
                result = engine.run(
                    source,
                    n_histories=HISTORIES,
                    n_batches=10,
                    seed=seed,
                    primary_kind="electron",
                )
                samples.append(result.dose[20:28, 20:28, :].mean(axis=(0, 1)))
            profiles[mode] = np.asarray(samples)
    before, after = profiles["version_two"], profiles["current"]
    dmax = float(before.mean(axis=0).max())
    delta = (after[:, 3] - before[:, 3]) * 100.0 / dmax  # z=0.75-1 cm
    change = float(delta.mean())
    sem = float(delta.std(ddof=1) / math.sqrt(len(SEEDS)))
    where = f"pre-bone dose change {change:+.4f} +/- {sem:.4f}% of D_max"
    assert sem < 0.05, where
    assert -0.55 < change < -0.25, where
    print(where)
