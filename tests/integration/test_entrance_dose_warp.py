"""Warp deposits a clinical electron beam's first centimetres as the reference does.

A monoenergetic beam's primaries start at the top of the flattened tables, where
each material's own top restricted range lies inside a bin of the inverse table's
shared range grid. Until 2026-12-07 the nodes above it were clamped to ``e_max``,
so a primary's first substeps lost a fraction of their restricted collision loss
on Warp (``tests/unit/test_range_tables.py`` pins the tables themselves), over the
mass path left in that bin: at 15 MeV the first 85 um of water and the first 45 cm
of air (air is a voxel here; the transported ``AirGap`` reads the same table row).
On these grids Warp's first water layer held 0.85 of the reference's energy
(z = -11.7) and its first four air layers 0.56 to 0.59 (z below -20). Deeper, the
two agreed.

Two oracles, for a 15 MeV pencil beam from vacuum into one column of voxels, wide
enough that lateral escape near the entrance is negligible:

- **independent of both loops:** each entrance layer holds at least the primary's
  restricted collision loss across it, ``S_res(E0) * rho * dz``. Everything else
  it receives (delta rays deposited locally, sub-PCUT bremsstrahlung, backscatter,
  the path's obliquity) adds to that; the only way below it is a primary whose
  restricted stopping power fell on the way, which over these layers at 15 MeV
  moves the bound by far less than the 2 % margin. Checked on the mean over the
  entrance layers. The reference sits at 1.04 (water) and 1.02 (air) of the bound;
  the clamped tables gave 0.88 and 0.58;
- **reference against Warp:** the calibrated batched chi-squared over every layer
  (AGENTS.md section 4).

Seeds fixed, CPU only: the GPU arm of the same comparison is
``tests/validation/test_gs_vhee_cross_backend.py`` at 200 MeV.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest

from pyradmc import ECUT_MEV
from pyradmc.backends.ref.engine import ReferenceEngine
from pyradmc.backends.results import TransportResult
from pyradmc.data.analytic import AnalyticCrossSections
from pyradmc.data.materials import AIR, MATERIALS, WATER
from pyradmc.geometry.grid import VoxelGrid
from pyradmc.geometry.source import PencilBeamSource
from pyradmc.rng.host import HostRNG
from tests.conftest import SEED, assert_chi2_consistent_batched

wp = pytest.importorskip("warp", reason="warp-lang optional dependency not installed")

pytestmark = pytest.mark.warp

ENERGY = 15.0
N_HISTORIES = 1_000
N_BATCHES = 10
BOUND_MARGIN = 0.98
"""The entrance layers must hold this fraction of ``S_res(E0) rho dz`` at least; see
the module docstring for why the true value cannot fall below the bound by 2 %."""


@dataclass(frozen=True)
class Column:
    """One column of voxels of one material along the beam."""

    material: int
    lateral: float
    dz: float
    nz: int
    entrance: int
    """Layers the bound is checked over: those the clamp reached, at 15 MeV."""

    def grid(self) -> VoxelGrid:
        shape = (1, 1, self.nz)
        return VoxelGrid(
            shape=shape,
            spacing=(self.lateral, self.lateral, self.dz),
            density=np.full(shape, MATERIALS[self.material].density),
            material=np.full(shape, self.material, dtype=np.int32),
        )

    def layer_energy(self, result: TransportResult) -> np.ndarray:
        """MeV per primary in each layer (dose times the layer's mass)."""
        mass = self.lateral * self.lateral * self.dz * MATERIALS[self.material].density
        return np.asarray(result.dose[0, 0] * mass)


COLUMNS = {
    "water": Column(WATER, lateral=6.0, dz=0.05, nz=10, entrance=1),
    "air": Column(AIR, lateral=20.0, dz=10.0, nz=8, entrance=4),
}


@pytest.fixture(scope="module", params=sorted(COLUMNS))
def arms(request: pytest.FixtureRequest) -> tuple[Column, TransportResult, TransportResult, float]:
    from pyradmc.backends.warp.engine import WarpEngine

    column = COLUMNS[request.param]
    grid = column.grid()
    xs = AnalyticCrossSections(geometry_densities=grid.max_density_by_material())
    beam = PencilBeamSource(
        ENERGY, (0.5 * column.lateral, 0.5 * column.lateral, -0.1), (0.0, 0.0, 1.0)
    )
    common = dict(n_histories=N_HISTORIES, n_batches=N_BATCHES, primary_kind="electron")
    ref = ReferenceEngine(grid=grid, cross_sections=xs, rng=HostRNG()).run(
        beam, seed=SEED, **common
    )
    warp = WarpEngine(grid=grid, cross_sections=xs, device="cpu").run(beam, seed=SEED + 1, **common)
    bound = (
        xs.restricted_stopping_power(ENERGY, column.material, ECUT_MEV)
        * MATERIALS[column.material].density
        * column.dz
    )
    return column, ref, warp, bound


def _entrance_mean(column: Column, result: TransportResult) -> float:
    return float(column.layer_energy(result)[: column.entrance].mean())


def test_reference_entrance_holds_the_restricted_collision_loss(arms) -> None:  # type: ignore[no-untyped-def]
    """The oracle's own check: the reference meets the independent bound."""
    column, ref, _, bound = arms
    assert _entrance_mean(column, ref) >= BOUND_MARGIN * bound


def test_warp_entrance_holds_the_restricted_collision_loss(arms) -> None:  # type: ignore[no-untyped-def]
    column, _, warp, bound = arms
    held = _entrance_mean(column, warp)
    assert held >= BOUND_MARGIN * bound, (
        f"Warp entrance layers hold {held / bound:.3f} of the restricted collision loss across them"
    )


def test_warp_entrance_layers_agree_with_the_reference(arms) -> None:  # type: ignore[no-untyped-def]
    _, ref, warp, _ = arms
    assert_chi2_consistent_batched(
        ref.dose,
        ref.dose_sigma,
        ref.n_batches,
        warp.dose,
        warp.dose_sigma,
        warp.n_batches,
    )
