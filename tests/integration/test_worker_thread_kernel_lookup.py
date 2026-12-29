"""No Warp kernel is looked up for the first time on a worker thread.

The first lookup of a CUDA kernel inserts its name into a process-wide table that Warp
does not lock (``wp_cuda_get_kernel``, an unguarded ``std::unordered_map``; seen in Warp
1.16.0), and every launch reads that table. Two batch lanes that looked up a kernel at
the same moment corrupted it and the run never returned: no error, one core busy.

The collision itself is too rare to test for. What these tests pin is the condition that
excludes it: every kernel a run launches from its worker threads (batch lanes, device
workers) has been looked up on the calling thread before they start. That covers module
loading too, since a module (re)loaded on a worker has no looked-up kernels.
"""

from __future__ import annotations

import threading
from collections.abc import Iterator

import numpy as np
import pytest

wp = pytest.importorskip("warp", reason="warp-lang optional dependency not installed")

pytestmark = [pytest.mark.warp, pytest.mark.gpu]

from pyradmc.backends.warp.engine import WarpEngine  # noqa: E402
from pyradmc.data.analytic import AnalyticCrossSections  # noqa: E402
from pyradmc.geometry.air_gap import AirGap  # noqa: E402
from pyradmc.geometry.grid import VoxelGrid  # noqa: E402
from pyradmc.geometry.source import (  # noqa: E402
    BeamletGridSource,
    ParallelBeamSource,
    SpectralBeamletSource,
)
from pyradmc.geometry.spectrum import Spectrum  # noqa: E402
from pyradmc.physics_options import PhysicsOptions  # noqa: E402
from pyradmc.rng.warp_shim import WarpRNGState  # noqa: E402
from pyradmc.rng.warp_shim import uniform as wp_uniform  # noqa: E402
from pyradmc.transport.particles import PHOTON  # noqa: E402
from tests.conftest import SEED  # noqa: E402
from tests.dij import test_segmented_edge_source_warp as edges  # noqa: E402
from tests.dij import test_segmented_edge_steps_warp as steps  # noqa: E402
from tests.dij.test_custom_beamlet_source_warp import StripBeamletSource  # noqa: E402
from tests.dij.test_custom_beamlet_source_warp_kernel import (  # noqa: E402
    StripWarpBeamletSource,
)
from tests.integration import test_run_concurrent_batches as forward  # noqa: E402
from tests.integration import test_segmented_plan_transport as segmented  # noqa: E402
from tests.integration.test_custom_source_warp_kernel import WobbleWarpSource  # noqa: E402

SHAPE = (16, 16, 16)
THREADS = pytest.mark.parametrize(
    "threads",
    [
        pytest.param({"concurrent_batches": 2}, id="lanes"),
        pytest.param({"devices": ["cuda:0", "cpu"]}, id="devices"),
    ],
)
GAP = AirGap(lower=(-20.0, -20.0, -101.0), upper=(36.0, 36.0, 17.0))


@pytest.fixture
def worker_lookups(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[str]]:
    """Kernels whose first lookup since the test began was on a worker thread.

    Counted from the start of the test, not of the process: a kernel an earlier test
    already looked up must still be looked up on the calling thread here.
    """
    if not wp.is_cuda_available():
        pytest.skip("no CUDA device")
    from warp._src.context import ModuleExec

    caller = threading.get_ident()
    seen: set[tuple[int, str]] = set()
    alive = []  # keeps the ids in ``seen`` from being reused
    late: list[str] = []
    original = ModuleExec.get_kernel_hooks

    def spy(self, kernel):
        key = (id(self), kernel.get_mangled_name())
        if key not in seen:
            seen.add(key)
            alive.append(self)
            if threading.get_ident() != caller:
                late.append(kernel.key)
        return original(self, kernel)

    monkeypatch.setattr(ModuleExec, "get_kernel_hooks", spy)
    yield late
    assert seen, "the spy saw no launch: Warp's lookup has moved, adapt this fixture"


def _engine(**kw) -> WarpEngine:
    grid = VoxelGrid.uniform_water(shape=SHAPE, spacing=(1.0, 1.0, 1.0))
    xs = AnalyticCrossSections(geometry_densities=grid.max_density_by_material())
    return WarpEngine(grid=grid, cross_sections=xs, device="cuda:0", chunk_size=2048, **kw)


def _lattice() -> BeamletGridSource:
    return BeamletGridSource(
        energy=6.0, z=-1.0, x_range=(2.0, 6.0), y_range=(2.0, 6.0), n_x=3, n_y=1
    )


def _spectral() -> SpectralBeamletSource:
    return SpectralBeamletSource(
        spectrum=Spectrum((0.5, 2.0, 6.0), (1.0, 2.0)),
        focal_point=(8.0, 8.0, -100.0),
        centers=((6.0, 8.0, 0.0), (10.0, 8.0, 0.0)),
        width_u=2.0,
        width_v=2.0,
    )


def _fresh_sampler():
    """Return a sampler no earlier test has wrapped, so its kernel must be made here."""

    @wp.func
    def sampler(history_index: int, state: WarpRNGState):
        x = 3.0 + 10.0 * wp_uniform(state)
        return int(PHOTON), 6.0, x, 8.0, -1.0, 0.0, 0.0, 1.0, 1.0

    return sampler


def _fresh_beamlet_sampler():
    @wp.func
    def sampler(beamlet: int, within_index: int, state: WarpRNGState):
        x = 2.0 + 4.0 * (float(beamlet) + wp_uniform(state))
        return 6.0, x, 8.0, -1.0, 0.0, 0.0, 1.0, 1.0

    return sampler


def _custom_source() -> WobbleWarpSource:
    source = WobbleWarpSource()
    source.warp_sampler = _fresh_sampler()
    return source


def _custom_beamlets() -> StripWarpBeamletSource:
    source = StripWarpBeamletSource()
    source.warp_beamlet_sampler = _fresh_beamlet_sampler()
    return source


@pytest.mark.parametrize(
    ("make_source", "engine", "options"),
    [
        pytest.param(
            lambda: ParallelBeamSource(3.0, -1.0, (3.0, 9.0), (3.0, 9.0)), {}, {}, id="parallel"
        ),
        pytest.param(forward.HostSampledSource, {}, {}, id="host-presampled"),
        pytest.param(forward._source, {}, {}, id="masked-spectral"),
        pytest.param(_custom_source, {}, {}, id="custom-sampler"),
        pytest.param(
            lambda: segmented._source().plan(segmented.WEIGHTS), {}, {}, id="segmented-plan"
        ),
        pytest.param(forward.HostSampledSource, {"air_gap": GAP}, {}, id="air-gap"),
    ],
)
def test_forward_lanes_find_every_kernel_ready(
    worker_lookups: list[str], make_source, engine: dict, options: dict
) -> None:
    _engine(**engine).run(
        make_source(), n_histories=600, n_batches=3, seed=SEED, concurrent_batches=2, **options
    )
    assert worker_lookups == []


@THREADS
@pytest.mark.parametrize(
    ("make_source", "engine", "options"),
    [
        pytest.param(_lattice, {}, {}, id="lattice"),
        pytest.param(_spectral, {}, {}, id="spectral"),
        pytest.param(lambda: StripBeamletSource(3), {}, {}, id="host-presampled"),
        pytest.param(_custom_beamlets, {}, {}, id="custom-sampler"),
        pytest.param(segmented._source, {}, {}, id="segmented-fan"),
        pytest.param(
            _lattice, {}, {"truncation_mode": "stochastic", "truncation": 0.01}, id="stochastic"
        ),
        pytest.param(
            _lattice,
            {},
            {"region_masks": {"half": np.arange(4096).reshape(SHAPE) < 2048}},
            id="regions",
        ),
        pytest.param(
            _lattice,
            {},
            {"voxel_mask": np.arange(4096).reshape(SHAPE) < 2048, "storage": "compact"},
            id="mask-compact",
        ),
        pytest.param(
            _lattice,
            {"air_gap": GAP},
            {"physics": PhysicsOptions(air_gap="transport")},
            id="air-gap",
        ),
    ],
)
def test_dij_workers_find_every_kernel_ready(
    worker_lookups: list[str], make_source, engine: dict, options: dict, threads: dict
) -> None:
    _engine(**engine).run_dij(
        make_source(),
        n_histories_per_beamlet=300,
        n_batches=3,
        seed=SEED,
        beamlet_group_size=1,
        **threads,
        **options,
    )
    assert worker_lookups == []


def _lattice_weights() -> np.ndarray:
    return np.linspace(-1.0, 1.0, 4096).reshape(SHAPE)


@THREADS
@pytest.mark.parametrize("fold", ["deposit", "dense"])
@pytest.mark.parametrize(
    ("make_engine", "make_source", "make_weights"),
    [
        pytest.param(_engine, _lattice, _lattice_weights, id="lattice"),
        pytest.param(
            lambda: edges._engine("cuda:0"),
            lambda: edges._pair()[1],
            edges._weights,
            id="fan-edges",
        ),
        pytest.param(
            lambda: edges._engine("cuda:0"),
            lambda: edges._pair()[0],
            edges._weights,
            id="segmented-edges",
        ),
        pytest.param(
            lambda: steps._engine("cuda:0"),
            lambda: steps._source()[2],
            steps._demo_weights,
            id="edge-steps",
        ),
    ],
)
def test_contraction_workers_find_every_kernel_ready(
    worker_lookups: list[str], make_engine, make_source, make_weights, fold: str, threads: dict
) -> None:
    source = make_source()
    make_engine().run_beamlet_contraction(
        source,
        make_weights(),
        n_histories_per_beamlet=300,
        n_batches=3,
        seed=SEED,
        beamlet_group_size=-(-source.n_beamlets // 3),
        fold=fold,
        **threads,
    )
    assert worker_lookups == []
