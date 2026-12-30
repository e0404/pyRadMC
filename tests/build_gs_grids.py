"""Build the Goudsmit-Saunderson grids the fast tiers need, before the tests start.

CI runs the tests in parallel worker processes. On a cold cache every worker would build
the same grids for itself, each with a thread per core, so CI builds them once with this
script and caches the result (.github/workflows/ci.yml). Nothing here is needed for a
correct run: a node's values do not depend on who builds it (beyond rounding, which
follows the BLAS thread count), and a test that needs a node outside these windows extends
the grid as it always did.

    python -m tests.build_gs_grids              # build whatever is missing
    python -m tests.build_gs_grids --identity   # print the cache identity
"""

from __future__ import annotations

import hashlib
import math
import sys
import time
from pathlib import Path
from typing import NamedTuple

from pyradmc.data import goudsmit_saunderson as gs
from pyradmc.data.interface import _GS_BINS_PER_LOG
from pyradmc.data.materials import AIR, MATERIALS, WATER


class Window(NamedTuple):
    """First and last ``log_eta`` node, and last ``log <theta^2>`` node, of a grid."""

    ix0: int
    ix_top: int
    iy_top: int


# The nodes the fast tiers left in an initially empty cache without a CUDA device,
# 2026-12-30. The <theta^2> axis always starts at the grid's floor. If the build step hits
# the cache and tests still spend time building grids, repeat that measurement.
WINDOWS: dict[gs.McKinleyFeshbachLaw | None, Window] = {
    None: Window(-86, -34, 40),
    gs.McKinleyFeshbachLaw(MATERIALS[WATER].composition): Window(-79, -33, 34),
    gs.McKinleyFeshbachLaw(MATERIALS[AIR].composition): Window(-60, -33, 19),
}


def identity() -> str:
    """Digest of every grid's construction identity and window."""
    parts = [(gs._grid_cache_file(Path(), law).name, tuple(w)) for law, w in WINDOWS.items()]
    return hashlib.sha256(repr(parts).encode()).hexdigest()[:16]


def build() -> None:
    """Build or extend each law's persistent grid to its window."""
    for law, window in WINDOWS.items():
        started = time.perf_counter()
        # Mid-node bounds: build_gs_grid floors them and adds one node at the top.
        gs.build_gs_grid(
            (window.ix0 + 0.5) / _GS_BINS_PER_LOG,
            (window.ix_top - 0.5) / _GS_BINS_PER_LOG,
            math.exp((window.iy_top - 0.5) / _GS_BINS_PER_LOG),
            law=law,
        )
        name = "screened Rutherford" if law is None else law.identity
        print(f"{name}: {time.perf_counter() - started:.1f} s", flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["--identity"]:
        print(identity())
    elif sys.argv[1:]:
        sys.exit(__doc__)
    else:
        build()
