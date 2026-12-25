"""Auto-sizing policy for the Warp backend's launch and memory knobs.

Every knob these helpers decide is **bit-inert** — chunk size, beamlet group size
and the truncation layout change only how work is cut up, never a scored value
(pinned in the Dij and device-reduction suites). So these tests are about the
*policy* holding together: that the footprint arithmetic matches what the engine
actually allocates, that the budget cannot be over-committed, and that the
degenerate ends of each range stay sane.
"""

from __future__ import annotations

import pytest

wp = pytest.importorskip("warp", reason="warp-lang optional dependency not installed")

pytestmark = pytest.mark.warp

from warp.types import type_size_in_bytes  # noqa: E402

from pyradmc.backends.warp import kernels  # noqa: E402
from pyradmc.backends.warp.engine import (  # noqa: E402
    _CHUNK_SIZE_CAP,
    _CHUNK_SIZE_FALLBACK,
    _GROUP_SIZE_CAP,
    _QUEUE_BYTES_PER_SLOT,
    _QUEUE_FACTOR_BASELINE,
    _QUEUE_FACTOR_MARGIN,
    _QUEUE_MIN_HISTORIES,
    _QUEUE_PEAK_PER_HISTORY,
    _auto_chunk_size,
    _auto_group_size,
    _auto_queue_factor,
    _queue_bytes,
    _queue_peak_per_history,
    _QueueSizing,
    _upload_queue,
)


class TestQueueFootprint:
    def test_slot_size_matches_an_actual_allocation(self) -> None:
        """The sizing constant must track ``Queue``; adding a column must trip this.

        Four queues per lane plus the lane's uint32 RNG-slot array, which is what
        ``_run_dij_shard`` and ``_transport_run`` allocate per chunk history.
        """
        n = 1024
        q = _upload_queue(n, "cpu")
        per_queue = sum(
            v.size * type_size_in_bytes(v.dtype)
            for name in dir(q)
            if not name.startswith("_")
            and isinstance(v := getattr(q, name, None), wp.array)
            and v.size == n  # the scalar ``count`` is not per-slot
        )
        assert per_queue % n == 0
        expected = 4 * (per_queue // n) + type_size_in_bytes(wp.uint32)
        assert expected == _QUEUE_BYTES_PER_SLOT

    def test_queue_bytes_scales_with_chunk_factor_and_lanes(self) -> None:
        base = _queue_bytes(1000, 16, 1)
        assert base == 1000 * 16 * _QUEUE_BYTES_PER_SLOT
        assert _queue_bytes(2000, 16, 1) == 2 * base
        assert _queue_bytes(1000, 32, 1) == 2 * base
        assert _queue_bytes(1000, 16, 3) == 3 * base


class TestAutoGroupSize:
    """The dense maps are budgeted *after* the queues are charged."""

    def test_charging_the_queues_never_grows_the_group(self) -> None:
        free, n_voxels, n_beamlets = 8 * 2**30, 1_000_000, 500
        unaware = _auto_group_size(free, n_voxels, n_beamlets, 1, 0)
        aware = _auto_group_size(free, n_voxels, n_beamlets, 1, _queue_bytes(262_144, 16, 1))
        assert aware <= unaware
        assert aware >= 1

    def test_the_dense_maps_fit_what_is_left_after_the_queues(self) -> None:
        """The point of the change: dense + queues must fit reported-free memory."""
        free, n_voxels, n_beamlets, lanes = 6 * 2**30, 1_000_000, 500, 1
        queue = _queue_bytes(262_144, 16, lanes)
        group = _auto_group_size(free, n_voxels, n_beamlets, lanes, queue)
        dense = group * (8 * lanes + 16) * n_voxels
        assert dense + queue <= free

    def test_a_queue_footprint_larger_than_memory_still_yields_a_usable_group(self) -> None:
        group = _auto_group_size(2**30, 1_000_000, 500, 1, 8 * 2**30)
        assert group == 1  # clamped, not zero or negative

    def test_unknown_free_memory_falls_back(self) -> None:
        assert _auto_group_size(0, 1_000_000, 500, 1, 0) == min(128, 500)
        assert _auto_group_size(0, 1_000_000, 7, 1, 0) == 7

    def test_result_is_capped(self) -> None:
        huge = _auto_group_size(1 << 50, 1, 10_000, 1, 0)
        assert huge == _GROUP_SIZE_CAP


class TestAutoChunkSize:
    def test_cpu_keeps_the_historic_default(self) -> None:
        assert _auto_chunk_size("cpu", 16) == _CHUNK_SIZE_FALLBACK

    @pytest.mark.gpu
    def test_cuda_sizes_within_the_cap_and_affords_its_queues(self) -> None:
        if not wp.is_cuda_available():
            pytest.skip("no CUDA device")
        chunk = _auto_chunk_size("cuda:0", 16)
        assert 1 <= chunk <= _CHUNK_SIZE_CAP
        free = int(wp.get_device("cuda:0").free_memory)
        assert _queue_bytes(chunk, 16, 1) <= free, "auto chunk must fit reported-free memory"

    @pytest.mark.gpu
    def test_a_larger_queue_factor_never_enlarges_the_chunk(self) -> None:
        if not wp.is_cuda_available():
            pytest.skip("no CUDA device")
        assert _auto_chunk_size("cuda:0", 64) <= _auto_chunk_size("cuda:0", 16)


class TestAutoQueueFactor:
    """The default capacity is derived from what the run's showers queue.

    The table under it is a measurement (docs/decisions.md, 2026-12-04): the peak
    occupancy of the fullest queue per chunk history, for showers fully contained
    in water. These tests pin the policy's shape, not the numbers.
    """

    def test_photon_and_clinical_runs_keep_the_historic_factor(self) -> None:
        """6 MV / 18 MV peak at about one queued particle per history: 16 is ample."""
        for energy in (1.0, 6.0, 18.0, 20.0, 25.0):
            assert _auto_queue_factor(energy) == _QUEUE_FACTOR_BASELINE

    def test_monotone_in_energy(self) -> None:
        energies = [1.0, 6.0, 20.0, 50.0, 80.0, 100.0, 150.0, 200.0, 250.0, 400.0, 1000.0]
        factors = [_auto_queue_factor(e) for e in energies]
        assert factors == sorted(factors)

    def test_vhee_exceeds_the_measured_peak_by_the_margin(self) -> None:
        for energy, peak in _QUEUE_PEAK_PER_HISTORY:
            assert _auto_queue_factor(energy) >= _QUEUE_FACTOR_MARGIN * peak
        assert _auto_queue_factor(200.0) > _QUEUE_FACTOR_BASELINE  # the bug: 16 overflowed

    def test_beyond_the_table_it_grows_proportionally(self) -> None:
        """The measured peak grows slower than the energy; extrapolating it
        proportionally over-, never under-states it."""
        top, peak = _QUEUE_PEAK_PER_HISTORY[-1]
        assert _queue_peak_per_history(2 * top) == pytest.approx(2 * peak)

    def test_a_lower_electron_cutoff_raises_the_factor(self) -> None:
        """Delta rays are made above ECUT, about 1/ECUT of them; a raised cutoff
        never lowers the factor below the default cutoff's."""
        assert _auto_queue_factor(200.0, ecut_mev=0.05) > _auto_queue_factor(200.0)
        assert _auto_queue_factor(200.0, ecut_mev=1.0) == _auto_queue_factor(200.0)


class TestQueueSizing:
    def test_an_explicit_factor_is_used_as_given(self) -> None:
        sizing = _QueueSizing.resolve(7, energy_mev=200.0, ecut_mev=0.2)
        assert sizing.factor == 7
        assert sizing.capacity(100) == 700  # no floor: exactly chunk * factor, as before

    def test_auto_takes_the_energy_rule_and_floors_small_chunks(self) -> None:
        """A small chunk averages few showers; its peak per history scatters
        widely (one 200 MeV history queued up to 62 measured), so the capacity is
        never sized for fewer than ``_QUEUE_MIN_HISTORIES`` histories."""
        sizing = _QueueSizing.resolve(None, energy_mev=200.0, ecut_mev=0.2)
        assert sizing.factor == _auto_queue_factor(200.0)
        assert sizing.capacity(1) == sizing.factor * _QUEUE_MIN_HISTORIES
        big = 10 * _QUEUE_MIN_HISTORIES
        assert sizing.capacity(big) == sizing.factor * big


class TestAutoChunkCache:
    def test_the_cache_is_keyed_on_the_factor(self, monkeypatch) -> None:
        """A larger factor must re-size the chunk, not reuse the one sized for 16."""
        import pyradmc.backends.warp.engine as engine_module
        from pyradmc.data.analytic import AnalyticCrossSections
        from pyradmc.geometry.grid import VoxelGrid

        seen = []

        def fake(device: str, queue_factor: int) -> int:
            seen.append(queue_factor)
            return 1_000_000 // queue_factor

        monkeypatch.setattr(engine_module, "_auto_chunk_size", fake)
        grid = VoxelGrid.uniform_water(shape=(2, 2, 2), spacing=(1.0, 1.0, 1.0))
        engine = engine_module.WarpEngine(
            grid=grid,
            cross_sections=AnalyticCrossSections(geometry_densities=((0, 1.0),)),
        )
        assert engine._chunk_histories("cpu", 16) == 62_500
        assert engine._chunk_histories("cpu", 40) == 25_000
        assert engine._chunk_histories("cpu", 16) == 62_500
        assert seen == [16, 40]


class TestTruncationLayout:
    """The launch width adapts to the group and the device; the tiling never changes."""

    @pytest.mark.parametrize("n_voxels", [1, 2, 7, 63, 64, 255, 1001, 4096, 1_000_000])
    @pytest.mark.parametrize("n_columns", [1, 22, 154, 1024])
    def test_tiling_covers_every_voxel_exactly_once(self, n_voxels: int, n_columns: int) -> None:
        n_chunks, chunk = kernels.truncation_chunk_layout(n_voxels, n_columns, 36)
        assert n_chunks >= 1 and chunk >= 1
        assert n_chunks * chunk >= n_voxels, "tail uncovered"
        assert (n_chunks - 1) * chunk < n_voxels, "wholly empty trailing chunk"

    def test_a_wider_group_needs_fewer_chunks_per_column(self) -> None:
        """The launch is n_columns * n_chunks, so the two trade off."""
        narrow, _ = kernels.truncation_chunk_layout(1_000_000, 32, 36)
        wide, _ = kernels.truncation_chunk_layout(1_000_000, 1024, 36)
        assert wide < narrow

    def test_a_wider_device_asks_for_more_threads(self) -> None:
        small, _ = kernels.truncation_chunk_layout(1_000_000, 154, 36)
        big, _ = kernels.truncation_chunk_layout(1_000_000, 154, 144)
        assert big > small

    def test_per_thread_work_has_a_floor(self) -> None:
        """A small grid must not degenerate into near-empty threads."""
        _, chunk = kernels.truncation_chunk_layout(256, 1024, 144)
        assert chunk >= 64

    def test_defaults_reproduce_the_single_column_reference(self) -> None:
        assert kernels.truncation_chunk_layout(1_000_000) == kernels.truncation_chunk_layout(
            1_000_000, 1, 0
        )
