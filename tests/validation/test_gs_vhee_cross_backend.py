"""Reference and Warp agree at 200 MeV under Goudsmit-Saunderson.

Both loops sample the same host-built tables, the reference lazily from the
persistent grid and Warp from the eagerly uploaded window
(:func:`pyradmc.data.goudsmit_saunderson.build_gs_grid`). At 200 MeV every node
a primary keys below ``Lambda`` of about 7500 is a planar node with the
widest-bin law (2026-12-07). The geometry makes the angular law visible:
2.5 mm voxels, so substeps are face-limited inside the band the legacy tables
got wrong, and a lung-density slab between water. Compared voxel by voxel with
the calibrated batched chi-squared over every voxel above a tenth of the maximum,
equal history counts per side (the arrangement of
``tests/validation/test_bethe_heitler_high_energy.py``). Before this test the
reference loop was impractical at VHEE under GS: a legacy node took about 0.1 s
to build lazily, where a planar node takes 7 ms.

**The first centimetre is compared separately, and fails.** Writing this test found
that Warp deposits less than the reference in the entrance layers of an electron
pencil beam entering from vacuum, independently of the angular law: on this grid at
200 MeV the first two 2.5 mm layers hold 13.5 and 22.8 against 29.7 and 30.9 MeV/g
per primary (0.45 and 0.74), with the Gaussian hinge as with GS, under every physics
model, and at 8ee365e before the GS change; at 40 MeV the first layer reads 0.87,
at 15 MeV 0.95. From the third layer on the two agree. The energy is booked as
escaped. Not a GS-table effect and not fixed here (docs/decisions.md, 2026-12-07):
:func:`test_entrance_layers_agree_at_200_mev` pins it as a strict xfail, and the GS
comparison starts below 1 cm.

Needs both ``PYRADMC_EPDL_PATH`` and ``PYRADMC_EEDL_PATH``; otherwise it skips.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from pyradmc.backends.ref.engine import ReferenceEngine
from pyradmc.data.materials import LUNG, MATERIALS, WATER
from pyradmc.data.tabulated.model import TabulatedData
from pyradmc.data.tabulated.precompile import compile_materials
from pyradmc.data.tabulated.source import TabulatedCrossSections
from pyradmc.geometry.grid import VoxelGrid
from pyradmc.geometry.source import PencilBeamSource
from pyradmc.rng.host import HostRNG
from tests.conftest import SEED, assert_chi2_consistent_batched

wp = pytest.importorskip("warp", reason="warp-lang optional dependency not installed")

pytestmark = [pytest.mark.validation, pytest.mark.warp]

ENERGY = 200.0
SHAPE = (13, 13, 40)
SPACING = 0.25


@pytest.fixture(scope="module")
def data() -> TabulatedData:
    epdl = os.environ.get("PYRADMC_EPDL_PATH")
    eedl = os.environ.get("PYRADMC_EEDL_PATH")
    if not (epdl and Path(epdl).is_file() and eedl and Path(eedl).is_file()):
        pytest.skip("set PYRADMC_EPDL_PATH and PYRADMC_EEDL_PATH to run this validation")
    return compile_materials(
        Path(epdl).read_text(encoding="latin-1"),
        Path(eedl).read_text(encoding="latin-1"),
        n_materials=LUNG + 1,
        e_max=210.0,
    )


def _grid() -> VoxelGrid:
    z = (np.arange(SHAPE[2]) + 0.5) * SPACING
    material = np.full(SHAPE, WATER, dtype=np.int32)
    density = np.full(SHAPE, MATERIALS[WATER].density)
    lung = (z > 3.0) & (z < 8.0)
    material[:, :, lung] = LUNG
    density[:, :, lung] = 0.26
    return VoxelGrid(shape=SHAPE, spacing=(SPACING,) * 3, density=density, material=material)


ENTRANCE_LAYERS = 4  # the first centimetre


@pytest.fixture(scope="module")
def arms(data: TabulatedData):  # type: ignore[no-untyped-def]
    from pyradmc.backends.warp.engine import WarpEngine

    if not wp.is_cuda_available():
        pytest.skip("no CUDA device")
    grid = _grid()
    xs = TabulatedCrossSections(data, geometry_densities=grid.max_density_by_material())
    centre = 0.5 * SHAPE[0] * SPACING
    beam = PencilBeamSource(ENERGY, (centre, centre, -0.1), (0.0, 0.0, 1.0))
    common = dict(n_histories=3_000, n_batches=10, primary_kind="electron")

    ref = ReferenceEngine(grid=grid, cross_sections=xs, rng=HostRNG()).run(
        beam, seed=SEED, **common
    )
    other = WarpEngine(grid=grid, cross_sections=xs, device="cuda:0").run(
        beam, seed=SEED + 1, **common
    )
    return ref, other


@pytest.mark.gpu
def test_reference_and_warp_agree_at_200_mev(arms) -> None:  # type: ignore[no-untyped-def]
    ref, other = arms
    mask = ref.dose > 0.1 * ref.dose.max()
    mask[:, :, :ENTRANCE_LAYERS] = False
    mask &= (ref.dose_sigma > 0.0) & (other.dose_sigma > 0.0)
    assert np.count_nonzero(mask) >= 40
    assert_chi2_consistent_batched(
        ref.dose,
        ref.dose_sigma,
        ref.n_batches,
        other.dose,
        other.dose_sigma,
        other.n_batches,
        mask=mask,
    )


@pytest.mark.gpu
@pytest.mark.xfail(
    strict=True,
    reason="Warp under-deposits the entrance layers of a pencil beam from vacuum "
    "(independent of GS; docs/decisions.md, 2026-12-07)",
)
def test_entrance_layers_agree_at_200_mev(arms) -> None:  # type: ignore[no-untyped-def]
    ref, other = arms
    mask = np.zeros(ref.dose.shape, dtype=bool)
    mask[:, :, :2] = ref.dose[:, :, :2] > 0.1 * ref.dose.max()
    mask &= (ref.dose_sigma > 0.0) & (other.dose_sigma > 0.0)
    assert_chi2_consistent_batched(
        ref.dose,
        ref.dose_sigma,
        ref.n_batches,
        other.dose,
        other.dose_sigma,
        other.n_batches,
        mask=mask,
    )
