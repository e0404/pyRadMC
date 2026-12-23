"""The output plan of a device-resident Dij (``WarpEngine.run_dij_device``).

``run_dij_device`` keeps every beamlet group's compacted block on the device and
concatenates them there at the end. The auto group size budgets only the dense group
maps and the queues, so before this plan the accumulating output was unbudgeted: a
matrix past about 19 / 8 / 2 GB on a 48 / 24 / 8 GB card failed out of memory
part-way, after the transport. The plan is pure arithmetic on what the device path
knows after each group — the entries kept so far, the columns done, the dense maps'
size — and these tests pin it without a device.

Its budget, ``room``, is a fraction of the memory free once the dense maps are
allocated, plus the dense maps themselves (they are released before the
concatenation, and a smaller group gives some of them back). It needs
``dense + 24 * nnz`` while the blocks accumulate and ``32 * nnz`` for the staged
concatenation (the matrix plus one 8-byte field), projects ``nnz`` from the mean
entries per column so far, and shrinks a later auto-sized group (bit-inert) or
raises a ``MemoryError`` before the next group's transport.
"""

from __future__ import annotations

import pytest

pytest.importorskip("warp", reason="warp-lang optional dependency not installed")

from pyradmc.backends.warp.engine import (
    _DEVICE_OUTPUT_FRACTION,
    _DeviceOutputPlan,
)

pytestmark = pytest.mark.warp

GB = 10**9
DENSE = 20_000  # bytes per beamlet of dense maps (small numbers keep the arithmetic exact)


def _plan(free: int, group: int, n_beamlets: int = 100, shrinkable: bool = True):
    return _DeviceOutputPlan(
        device="cuda:0",
        free=free,
        dense_per_beamlet=DENSE,
        group=group,
        n_beamlets=n_beamlets,
        shrinkable=shrinkable,
    )


def _free_for_room(room: int, group: int) -> int:
    """Reported free memory that gives ``room`` (to within a byte or two)."""
    return int((room - group * DENSE) / _DEVICE_OUTPUT_FRACTION) + 2


def test_room_is_a_fraction_of_free_plus_the_dense_maps() -> None:
    plan = _plan(free=1_000_000, group=10)
    assert plan.room == int(1_000_000 * _DEVICE_OUTPUT_FRACTION) + 10 * DENSE


def test_a_matrix_that_fits_keeps_the_group() -> None:
    plan = _plan(free=10**7, group=10)
    plan.admit(10, nnz=100)  # 100 entries over 10 columns -> 1000 projected, 32 kB at most
    assert plan.next_group() == 10


# 10 of 100 columns with 1000 entries project to 10_000 entries: 240 kB while the
# blocks accumulate, 320 kB to concatenate. Beside them the 10-beamlet dense maps
# (200 kB) do not fit in 322 kB of room; 4 beamlets (80 kB) do.
SHRINK_ROOM = 32 * 10_000 + 2_000
SHRINK_FIT = (SHRINK_ROOM - 24 * 10_000) // DENSE


def test_a_matrix_too_large_beside_the_dense_maps_shrinks_the_group() -> None:
    plan = _plan(free=_free_for_room(SHRINK_ROOM, 10), group=10)
    assert SHRINK_ROOM <= plan.room < SHRINK_ROOM + 3
    plan.admit(10, nnz=1_000)
    assert SHRINK_FIT == 4
    assert plan.next_group() == SHRINK_FIT
    assert plan.group == SHRINK_FIT
    plan.admit(4, nnz=400)  # the same density: the shrunk group holds
    assert plan.next_group() == SHRINK_FIT


def test_an_explicit_group_is_not_shrunk_and_the_error_names_a_size_that_fits() -> None:
    plan = _plan(free=_free_for_room(SHRINK_ROOM, 10), group=10, shrinkable=False)
    plan.admit(10, nnz=1_000)
    with pytest.raises(MemoryError, match=f"beamlet_group_size={SHRINK_FIT} or less"):
        plan.next_group()


def test_a_matrix_whose_concatenation_cannot_fit_raises_early() -> None:
    plan = _plan(free=100_000, group=10)  # 290 kB of room
    plan.admit(10, nnz=1_000)  # 10_000 projected: 320 kB to concatenate
    with pytest.raises(MemoryError) as info:
        plan.next_group()
    message = str(info.value)
    assert "after 10 of 100 beamlets" in message
    assert "projected at 0.00024 GB (10000 entries of 24 bytes)" in message
    assert "remaining 90 beamlets" in message
    assert "run_dij" in message and "scoring_grid" in message and "per call" in message
    assert "beamlet_group_size" not in message  # no group size helps


def test_the_message_names_sizes_in_gigabytes() -> None:
    plan = _plan(free=8 * GB, group=1, n_beamlets=400)
    plan.admit(1, nnz=100_000_000)  # one column of 2.4 GB fits; 400 of them do not
    with pytest.raises(MemoryError) as info:
        plan.next_group()
    message = str(info.value)
    assert "projected at 960.00 GB" in message
    assert "8.00 GB free" in message
    assert "remaining 399 beamlets" in message
    assert "about 2 fit" in message  # 7.2 GB at 32 bytes per entry, 1e8 entries a column


def test_a_block_that_does_not_fit_raises_before_it_is_allocated() -> None:
    plan = _plan(free=100_000, group=10)  # 290 kB of room, 200 kB of it dense maps
    with pytest.raises(MemoryError, match="after 10 of 100 beamlets"):
        plan.admit(10, nnz=10_000)  # a 240 kB block
    assert plan.nnz == 0 and plan.columns == 0  # nothing booked for a refused block


def test_a_single_block_needs_no_concatenation() -> None:
    # One group holding every column is handed over without a copy: 24 B an entry
    # beside the dense maps (1.16 MB) fit in 1.2 MB, 32 B an entry (1.28 MB) would not.
    plan = _plan(free=_free_for_room(1_200_000, 10), group=10, n_beamlets=10)
    plan.admit(10, nnz=40_000)
    assert plan.next_group() == 10


def test_the_last_of_several_blocks_checks_the_concatenation_exactly() -> None:
    plan = _plan(free=_free_for_room(300_000, 2), group=2, n_beamlets=4)
    plan.admit(2, nnz=2_000)
    assert plan.next_group() == 2  # 4000 projected: fits
    plan.admit(2, nnz=8_000)  # 280 kB held beside the dense maps: fits
    with pytest.raises(MemoryError) as info:  # 320 kB to concatenate: does not
        plan.next_group()
    assert "after 4 of 4 beamlets" in str(info.value)
    assert "Stopped" not in str(info.value)


def test_empty_columns_project_nothing() -> None:
    plan = _plan(free=1_000, group=1)
    plan.admit(1, nnz=0)
    assert plan.next_group() == 1


def test_compact_entries_are_booked_at_their_own_size() -> None:
    """12 bytes kept, 16 more while a group's block is converted, 16 to concatenate."""
    room = 10 * DENSE + 28 * 1000
    for short, fits in ((0, True), (200, False)):
        plan = _DeviceOutputPlan(
            device="cuda:0",
            free=_free_for_room(room - short, 10),
            dense_per_beamlet=DENSE,
            group=10,
            n_beamlets=20,
            shrinkable=False,
            storage="compact",
        )
        if fits:
            plan.admit(10, nnz=1000)
        else:
            with pytest.raises(MemoryError, match="12 bytes"):
                plan.admit(10, nnz=1000)
