"""Fit the nucleon cross-sections of ``pyradmc/data/ions/nuclear.py`` to a Geant4 dump.

Least squares on relative differences, for C, N, O, P and Ca together: reaction and elastic
cross-sections of protons (10 to 250 MeV) and neutrons (20 to 250 MeV), and proton-proton
scattering: the ``XS`` lines of ``emission_*.txt``. Slower neutrons are averaged from ENDF by
``average_neutrons.py``. The formulas are the package's own, called with trial constants.
Oxygen and carbon weigh most, and protons above 60 MeV, where most of their path lies; protons
below 20 MeV, with millimetres left to travel, weigh little.

Usage: ``python fit_cross_sections.py GEANT4_OUTPUT_DIR``.
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np
from emission_tables import ELEMENTS
from scipy.optimize import least_squares

from pyradmc.data.ions.nuclear import (
    nucleon_elastic_mb,
    nucleon_reaction_mb,
    pp_elastic_cross_section_mb,
)

WEIGHT = {6: 2.0, 7: 1.0, 8: 3.0, 15: 1.0, 20: 1.5}
REACTION_START = (45.0, 0.13, 2.7, 72.0, -0.1, 34.0, 2.5, 12.5, 4.6)
ELASTIC_START = (14, 0.3, 165, -0.3, 80, 0.2, 1.5, 0, 0.3, 12, 0.3, 0.6)
ELASTIC_BOUNDS = (
    [0, -2, 10, -2, 10, -1, 0.5, -1, 0, 3, -2, 0.15],
    [40, 2, 400, 2, 150, 1, 8, 1, 0.95, 40, 2, 1.5],
)


def read(path: Path, tag: str) -> np.ndarray:
    """Columns ``(T, reaction, elastic)`` in MeV and mb."""
    lines = (line.split() for line in path.read_text().splitlines())
    return np.array([[float(v) for v in w[3:6]] for w in lines if w and w[0] == tag])


def weight_of(t: np.ndarray, neutron: bool, slow: float) -> np.ndarray:
    """Weight by energy: see the module docstring."""
    return np.where(t < 20, slow, np.where((t >= 60) & (not neutron), 2.0, 1.0))


def solve(name: str, residuals: Callable[[np.ndarray], np.ndarray], starts: list[tuple[float, ...]],
          bounds: tuple[list[float], list[float]] | None = None) -> np.ndarray:  # fmt: skip
    """Best of the starts, rounded to three digits as in the package."""
    runs = [
        least_squares(residuals, start, x_scale=np.maximum(np.abs(start), 0.2), max_nfev=2000,
                      bounds=bounds or (-np.inf, np.inf))
        for start in starts
    ]  # fmt: skip
    constants = np.array([float(f"{v:.3g}") for v in min(runs, key=lambda r: r.cost).x])
    print(f"{name}: ({', '.join(f'{v:g}' for v in constants)})")
    return constants


def main() -> None:
    """Fit, then print the differences element by element."""
    folder = Path(sys.argv[1])
    protons, neutrons = {}, {}
    for z in ELEMENTS:
        protons[z] = read(folder / f"emission_proton_{z}.txt", "XS")
        table = read(folder / f"emission_neutron_{z}.txt", "XS")
        neutrons[z] = table[table[:, 0] >= 20.0]

    def reaction(z: int, neutron: bool, c: np.ndarray) -> np.ndarray:
        t = (neutrons if neutron else protons)[z][:, 0]
        a = ELEMENTS[z][0]
        return np.array([nucleon_reaction_mb(e, a, neutron=neutron, constants=c) for e in t])

    def elastic(z: int, neutron: bool, c: np.ndarray) -> np.ndarray:
        t = (neutrons if neutron else protons)[z][:, 0]
        return np.array([nucleon_elastic_mb(e, ELEMENTS[z][0], c) for e in t])

    def reaction_residuals(c: np.ndarray) -> np.ndarray:
        out = []
        for z in ELEMENTS:
            for neutron, table in ((False, protons), (True, neutrons)):
                t, sigma, _ = table[z].T
                off = reaction(z, neutron, c) / sigma - 1
                out.append(WEIGHT[z] * off * weight_of(t, neutron, 0.4))
        return np.concatenate(out)

    def elastic_residuals(c: np.ndarray) -> np.ndarray:
        out = []
        for z in ELEMENTS:
            for neutron, table in ((False, protons), (True, neutrons)):
                t, _, sigma = table[z].T
                off = elastic(z, neutron, c) / sigma - 1
                out.append(WEIGHT[z] * off * weight_of(t, neutron, 0.1))
        return np.concatenate(out)

    t, _, sigma = read(folder / "emission_proton_1.txt", "XS").T
    weight = np.where(t < 40, 0.5, 1.0)

    def pp(c: np.ndarray) -> np.ndarray:
        return np.array([pp_elastic_cross_section_mb(e, c) for e in t]) / sigma - 1

    fits = solve("_REACTION", reaction_residuals, [REACTION_START])
    starts = [
        (*ELASTIC_START[:8], dip, at, *ELASTIC_START[10:])
        for dip, at in ((0.3, 12), (0.5, 8), (0.3, 20))
    ]
    fite = solve("_ELASTIC", elastic_residuals, starts, ELASTIC_BOUNDS)
    fitp = solve("_PP_ELASTIC", lambda c: weight * pp(c), [(23.0, 2900.0, 60.0, 1.4)])
    print("pp, difference in %:", (100 * pp(fitp)).round(1))
    print("rms / largest difference in % from 30 to 250 MeV:")
    for z in ELEMENTS:
        words = []
        for neutron, data in ((False, protons[z]), (True, neutrons[z])):
            for name, fit, column in (("reaction", reaction(z, neutron, fits), 1),
                                      ("elastic", elastic(z, neutron, fite), 2)):  # fmt: skip
                off = 100 * (fit / np.maximum(data[:, column], 1.0e-9) - 1)[data[:, 0] >= 30]
                who = "neutron" if neutron else "proton"
                rms = np.sqrt((off**2).mean())
                words.append(f"{who} {name} {rms:.1f}/{abs(off).max():.1f}")
        print(f"  Z={z}: " + ", ".join(words))


if __name__ == "__main__":
    main()
