"""Shared vocabulary for what the on-disk caches report about themselves.

Two caches persist under ``~/.cache/pyradmc``: the EPICS libraries
(:mod:`pyradmc.data.tabulated.build`) and the Goudsmit-Saunderson grid
(:mod:`pyradmc.data.goudsmit_saunderson`). Both are slow to produce and cheap to
reuse, so a reader of the log needs the same two facts from each: what the check
of the existing cache found — present, complete, and therefore whether the work
that follows is skipped or executed — and what the event finally cost in wall
time and left behind in bytes. Sharing the formatting keeps those two lines
recognizable as the same report whichever cache emitted them.

Formatting only; nothing here decides anything or touches a cache.
"""

from __future__ import annotations

from pathlib import Path

__all__ = ["format_size", "path_size"]


def format_size(n_bytes: int) -> str:
    """Return ``n_bytes`` with a decimal prefix, e.g. ``'91.5 MB'``.

    Decimal rather than binary prefixes because the sizes being reported are
    compared against download sizes and disk quotas, which are quoted that way.
    """
    size = float(n_bytes)
    for unit in ("B", "kB", "MB"):
        if size < 1000.0:
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1000.0
    return f"{size:.1f} GB"


def path_size(path: Path) -> int:
    """Return the size of ``path`` in bytes, or 0 if it is not there.

    Absence is a normal outcome, not an error: a cache write can legitimately
    fail (a read-only directory), and reporting that as ``0`` lets the caller say
    "held in memory" instead of taking a run down over a log line.
    """
    try:
        return path.stat().st_size
    except OSError:
        return 0
