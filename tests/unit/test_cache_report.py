"""The shared vocabulary the two on-disk caches report themselves in."""

from __future__ import annotations

from pathlib import Path

import pytest

from pyradmc.data.cache_report import format_size, path_size


@pytest.mark.parametrize(
    ("n_bytes", "expected"),
    [
        (0, "0 B"),
        (512, "512 B"),
        (1000, "1.0 kB"),
        (91_508_720, "91.5 MB"),
        (20_971_520, "21.0 MB"),
        (3_500_000_000, "3.5 GB"),
    ],
)
def test_format_size_reads_at_a_glance(n_bytes: int, expected: str) -> None:
    """Decimal prefixes, one decimal place: the log line is read, not parsed."""
    assert format_size(n_bytes) == expected


def test_path_size_reports_zero_for_a_file_that_was_never_written(tmp_path: Path) -> None:
    """A cache that failed to persist must log as absent, never crash the run."""
    assert path_size(tmp_path / "nothing.npz") == 0


def test_path_size_reports_the_bytes_on_disk(tmp_path: Path) -> None:
    written = tmp_path / "grid.npz"
    written.write_bytes(b"x" * 1234)
    assert path_size(written) == 1234
