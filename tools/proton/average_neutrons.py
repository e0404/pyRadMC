"""Average ENDF/B-VIII.0 neutron cross-sections onto the grid of ``pyradmc/data/ions/nuclear.py``.

Below 20 MeV resonances rule out a formula. For C, N, O, P and Ca this prints elastic and
reaction cross-sections averaged over ``ln T`` between the midpoints of a 12-point grid, rounded
to three digits. "Reaction" is everything but elastic scattering and radiative capture. Where
the window reaches into resonances that the file gives as parameters only (Ca below 1.5 MeV),
elastic scattering takes the value of the lowest point outside them.

Usage: ``python average_neutrons.py CACHE_DIR``. Fetches the five evaluations (about 60 MB
unpacked) from NNDC's archive (https://www.nndc.bnl.gov/endf-b8.0/) if the folder lacks them.
"""

from __future__ import annotations

import io
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

from pyradmc.data.tabulated.endf import parse_endf_float

URL = "https://www.nndc.bnl.gov/endf-b8.0/zips/ENDF-B-VIII.0_neutrons.zip"
FILES = {6: "n-006_C_012", 7: "n-007_N_014", 8: "n-008_O_016", 15: "n-015_P_031",
         20: "n-020_Ca_040"}  # fmt: skip
GRID = np.array([0.5, 0.7, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 7.0, 10.0, 14.0, 20.0])
Curve = tuple[np.ndarray, np.ndarray]


class RemoteFile(io.RawIOBase):
    """A file on a server that answers range requests: five members of a 310 MB archive."""

    def __init__(self, url: str) -> None:
        self.url, self.at = url, 0
        with self._open({}, "HEAD") as reply:
            self.size = int(reply.headers["Content-Length"])

    def _open(self, headers: dict[str, str], method: str = "GET"):
        headers = {"User-Agent": "Mozilla/5.0", **headers}
        request = urllib.request.Request(self.url, headers=headers, method=method)
        return urllib.request.urlopen(request, timeout=60)

    def seekable(self) -> bool:
        """Seeking costs nothing: it sets where the next request starts."""
        return True

    def readable(self) -> bool:
        """Answer yes: it is opened for reading only."""
        return True

    def tell(self) -> int:
        """Position in bytes."""
        return self.at

    def seek(self, offset: int, whence: int = 0) -> int:
        """Move, as for any file."""
        self.at = offset + (0, self.at, self.size)[whence]
        return self.at

    def readinto(self, buffer) -> int:
        """Request the bytes that fill the buffer."""
        last = min(self.at + len(buffer), self.size) - 1
        if last < self.at:
            return 0
        with self._open({"Range": f"bytes={self.at}-{last}"}) as reply:
            if reply.status != 206:
                raise OSError("the server ignores range requests")
            data = reply.read()
        buffer[: len(data)] = data
        self.at += len(data)
        return len(data)


def fetch(folder: Path) -> None:
    """Download the evaluations that are missing."""
    missing = [name for name in FILES.values() if not (folder / f"{name}.endf").exists()]
    if missing:
        folder.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(io.BufferedReader(RemoteFile(URL), 1 << 20)) as archive:
            for name in missing:
                data = archive.read(f"ENDF-B-VIII.0_neutrons/{name}.endf")
                (folder / f"{name}.endf").write_bytes(data)


def section(lines: list[str], mf: int, mt: int) -> list[str]:
    """Lines of one section."""
    tag = f"{mf:2d}{mt:3d}"
    return [line for line in lines if line[70:75] == tag]


def curve(lines: list[str], mt: int) -> Curve:
    """Cross-section of one reaction: MeV, mb."""
    rows = section(lines, 3, mt)
    ranges, points = int(rows[1][44:55]), int(rows[1][55:66])
    fields = [row[k : k + 11] for row in rows[2 + (ranges + 2) // 3 :] for k in range(0, 66, 11)]
    values = np.array([parse_endf_float(f) if f.strip() else 0.0 for f in fields[: 2 * points]])
    return 1.0e-6 * values[::2], 1.0e3 * values[1::2]


def main() -> None:
    """Print the table as Python source."""
    folder = Path(sys.argv[1])
    fetch(folder)
    middle = np.sqrt(GRID[1:] * GRID[:-1])
    lower = np.concatenate(([GRID[0] ** 2 / middle[0]], middle))
    upper = np.concatenate((middle, [GRID[-1] ** 2 / middle[-1]]))
    for z, name in FILES.items():
        lines = (folder / f"{name}.endf").read_text(errors="replace").splitlines()
        # Third record of MF2/MT151: the resolved resonance range, eV.
        resonances = 1.0e-6 * parse_endf_float(section(lines, 2, 151)[2][11:22])
        total, elastic, capture = (curve(lines, mt) for mt in (1, 2, 102))
        columns: list[list[float]] = [[], []]
        for lo, hi in zip(lower, upper, strict=True):
            t = np.geomspace(lo, hi, 4001)
            scattered, everything, captured = (
                np.interp(t, *c, right=0.0) for c in (elastic, total, capture)
            )
            inside = lo < resonances and scattered.min() <= 0.0
            means = scattered.mean(), max((everything - scattered - captured).mean(), 0.0)
            for column, value in zip(columns, means, strict=True):
                column.append(float(f"{value:.3g}") if value >= 0.5 else 0.0)
            if inside:
                columns[0][-1] = np.nan
        first = next(v for v in columns[0] if not np.isnan(v))
        columns[0] = [first if np.isnan(v) else v for v in columns[0]]
        print(f"    {z}: ({', '.join(str([round(v) for v in c]) for c in columns)}),"
              f"  # resonances to {resonances:.2f} MeV")  # fmt: skip


if __name__ == "__main__":
    main()
