"""Fit ``elastic_shape`` to momentum transfers sampled from Geant4's CHIPS elastic model.

One maximum-likelihood fit for C, N, O, P and Ca between 70 and 250 MeV:
``p(|t|) = (1 - w) b exp(-b |t|) + w c exp(-c |t|)`` with ``b = b0 A^p``.
Usage: ``python fit_elastic.py GEANT4_OUTPUT_DIR``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from emission_tables import ELEMENTS
from scipy.optimize import minimize

T_EDGES = (np.arange(61) * 10.0) ** 2 * 1.0e-6  # GeV^2, from 10 MeV/c bins of |q|


def main() -> None:
    """Fit, then compare the mean momentum transfer element by element."""
    data = []
    for z, (a, _, _) in ELEMENTS.items():
        for line in (Path(sys.argv[1]) / f"elastic_{z}.txt").read_text().splitlines():
            words = line.split()
            if words and words[0] == "EL" and 70.0 <= float(words[3]) <= 250.0:
                share = np.array(words[6:], dtype=float)
                data.append((a, float(words[3]), float(words[4]), share))

    def unpack(p: np.ndarray) -> tuple[float, float, float, float]:
        return 1.0 / (1.0 + np.exp(-p[0])), np.exp(p[1]), p[2], np.exp(p[3])

    def cost(p: np.ndarray) -> float:
        wide, b0, power, c = unpack(p)
        total = 0.0
        for a, _, _, share in data:
            t_max = T_EDGES[np.flatnonzero(share).max() + 1]
            t = np.minimum(T_EDGES, t_max)
            b = b0 * a**power
            cdf = (1.0 - wide) * (1.0 - np.exp(-b * t)) / (1.0 - np.exp(-b * t_max))
            cdf = cdf + wide * (1.0 - np.exp(-c * t)) / (1.0 - np.exp(-c * t_max))
            total -= float((share * np.log(np.maximum(np.diff(cdf), 1.0e-12))).sum())
        return total

    options = {"maxiter": 8000, "xatol": 1.0e-5, "fatol": 1.0e-9}
    wide, b0, power, c = unpack(
        minimize(cost, [-3.0, 3.6, 0.35, 2.8], method="Nelder-Mead", options=options).x
    )
    print(f"b = {b0:.2f} A^{power:.4f} GeV^-2, wide share w = {wide:.4f}, c = {c:.2f} GeV^-2")
    print(" A   T (MeV)   mean |t| in Geant4 / fit (MeV^2)")
    for a, energy, mean, _ in data:
        fit = 1.0e6 * ((1.0 - wide) / (b0 * a**power) + wide / c)
        print(f"{a:3d} {energy:7.0f} {mean:10.0f} / {fit:.0f}")


if __name__ == "__main__":
    main()
