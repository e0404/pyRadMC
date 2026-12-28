"""``run_dij(voxel_mask=..., storage="compact")``: a smaller matrix, the same dose.

Both are opt-in and change only what is stored. A masked Dij is the unmasked one with
the rows outside the mask removed: the truncation threshold stays relative to the
whole column's maximum, and the stochastic mode's draw is keyed on the voxel, so every
entry that stays is bit-identical. A compact Dij is the full one with its indices in
int32 and its dose and sigma rounded to float32. Neither touches the energy books or
the region tallies.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from pyradmc.backends.ref.engine import ReferenceEngine
from pyradmc.data.analytic import AnalyticCrossSections
from pyradmc.geometry.grid import VoxelGrid
from pyradmc.geometry.source import BeamletGridSource
from pyradmc.rng.host import HostRNG
from tests.conftest import SEED

SHAPE = (8, 8, 12)
ENGINES = [
    "ref",
    pytest.param("cpu", marks=pytest.mark.warp),
    pytest.param("cuda:0", marks=[pytest.mark.warp, pytest.mark.gpu]),
]


def _mask() -> np.ndarray:
    m = np.zeros(SHAPE, dtype=bool)
    m[2:6, 1:7, 3:] = True
    return m


@pytest.fixture(params=ENGINES)
def run(request):
    """Return ``run(route="run_dij", **kwargs)`` on one engine."""
    name = request.param
    grid = VoxelGrid.uniform_water(shape=SHAPE, spacing=(1.0, 1.0, 1.0))
    xs = AnalyticCrossSections(geometry_densities=grid.max_density_by_material())
    source = BeamletGridSource(
        energy=6.0, z=-1.0, x_range=(2.0, 6.0), y_range=(2.0, 6.0), n_x=3, n_y=2
    )
    if name == "ref":
        engine, per = ReferenceEngine(grid=grid, cross_sections=xs, rng=HostRNG()), 24
    else:
        wp = pytest.importorskip("warp", reason="warp-lang optional dependency not installed")
        if name.startswith("cuda") and not wp.is_cuda_available():
            pytest.skip("no CUDA device")
        from pyradmc.backends.warp.engine import WarpEngine

        engine, per = WarpEngine(grid=grid, cross_sections=xs, device=name), 2400

    def _run(route: str = "run_dij", **kwargs):
        kwargs = {"truncation": 1e-2, **kwargs}
        result = getattr(engine, route)(
            source, n_histories_per_beamlet=per, n_batches=2, seed=SEED, **kwargs
        )
        return result if route == "run_dij" else result.to_host()

    _run.warp = name != "ref"
    return _run


def _books(d) -> tuple[float, ...]:
    return (d.energy_emitted, d.energy_deposited, d.energy_escaped, d.energy_unscored)


@pytest.mark.parametrize("mode", ["hard", "stochastic"])
def test_a_mask_removes_rows_and_nothing_else(run, mode: str) -> None:
    mask = _mask()
    full = run(truncation_mode=mode)
    masked = run(truncation_mode=mode, voxel_mask=mask)
    stays = mask.ravel()[full.indices]
    assert 0 < stays.sum() < stays.size
    np.testing.assert_array_equal(masked.indices, full.indices[stays])
    np.testing.assert_array_equal(masked.dose, full.dose[stays])
    np.testing.assert_array_equal(masked.sigma, full.sigma[stays])
    column = np.repeat(np.arange(full.n_beamlets), np.diff(full.indptr))[stays]
    np.testing.assert_array_equal(
        np.diff(masked.indptr), np.bincount(column, minlength=full.n_beamlets)
    )
    assert _books(masked) == _books(full)
    assert full.voxel_mask is None
    np.testing.assert_array_equal(masked.voxel_mask, mask)


def test_compact_storage_rounds_and_nothing_else(run) -> None:
    full, compact = run(), run(storage="compact")
    assert (full.storage, compact.storage) == ("full", "compact")
    assert (full.indices.dtype, full.dose.dtype, full.sigma.dtype) == (
        np.int64, np.float64, np.float64,
    )  # fmt: skip
    assert (compact.indices.dtype, compact.dose.dtype, compact.sigma.dtype) == (
        np.int32, np.float32, np.float32,
    )  # fmt: skip
    np.testing.assert_array_equal(compact.indptr, full.indptr)
    np.testing.assert_array_equal(compact.indices, full.indices)
    np.testing.assert_array_equal(compact.dose, full.dose.astype(np.float32))
    np.testing.assert_array_equal(compact.sigma, full.sigma.astype(np.float32))
    assert _books(compact) == _books(full)


def test_region_tallies_ignore_both(run) -> None:
    """Tallies are scored before anything is dropped, so a region may lie outside the mask."""
    regions = {"outside": ~_mask()}
    plain = run(region_masks=regions)
    small = run(region_masks=regions, voxel_mask=_mask(), storage="compact")
    np.testing.assert_array_equal(
        small.region_tallies["outside"].batch_sums, plain.region_tallies["outside"].batch_sums
    )


def test_exports_of_a_compact_matrix_agree(run) -> None:
    """In Gy per history a variance is near float32's smallest number: it stays float64."""
    full, compact = run(), run(storage="compact")
    weights = np.linspace(0.5, 1.5, full.n_beamlets)
    np.testing.assert_allclose(
        compact.dose_for_weights(weights), full.dose_for_weights(weights), rtol=1e-6
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        for export in ("dose_csc", "sigma_csc", "variance_csc"):
            a, b = getattr(compact, export)("gy"), getattr(full, export)("gy")
            np.testing.assert_array_equal(a.indices, b.indices)
            np.testing.assert_allclose(a.data, b.data, rtol=1e-6)


def test_device_route_and_grouping_are_bit_inert(run) -> None:
    if not run.warp:
        pytest.skip("the reference engine has neither")
    options = {"voxel_mask": _mask(), "storage": "compact"}
    whole = run(**options)
    others = [
        run(beamlet_group_size=2, **options),
        run("run_dij_device", **options),
        run("run_dij_device", beamlet_group_size=2, **options),
    ]
    for other in others:
        for name in ("indptr", "indices", "dose", "sigma"):
            a, b = getattr(other, name), getattr(whole, name)
            assert a.dtype == b.dtype
            np.testing.assert_array_equal(a, b)
        assert other.storage == "compact"
        np.testing.assert_array_equal(other.voxel_mask, whole.voxel_mask)


@pytest.mark.parametrize(
    ("bad", "error"),
    [
        ({"voxel_mask": np.ones((2, 2, 2), dtype=bool)}, ValueError),
        ({"voxel_mask": np.ones(SHAPE)}, TypeError),
        ({"voxel_mask": np.zeros(SHAPE, dtype=bool)}, ValueError),
        ({"storage": "tiny"}, ValueError),
    ],
)
def test_bad_arguments_fail_before_transport(run, bad: dict, error: type[Exception]) -> None:
    ticks: list[object] = []
    with pytest.raises(error, match=r"voxel_mask|storage"):
        run(progress=ticks.append, **bad)
    assert not ticks
