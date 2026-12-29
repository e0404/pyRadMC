"""Fit the nucleon constants of ``ExponentialCascade`` to Geant4's binary cascade.

Least squares on the proton spectra and mean cosines of C, N, O, P and Ca from 30 to
250 MeV; no dose enters. Prints the constants, unrounded, in the order of the class
docstring. The channels with a neutron come second: emission of the like nucleon keeps
the proton constants and gets its own evaporation; p -> n and n -> p share one new
cascade and a shift of the proton angles.
Usage: ``python fit_emission.py GEANT4_OUTPUT_DIR``.
"""

from __future__ import annotations

import math
import sys

import numpy as np
from emission_tables import ELEMENTS, geant4
from scipy.optimize import least_squares

from pyradmc.data.ions import NEUTRON, PROTON, HistogramModel

FIT_ENERGIES = (30.0, 40.0, 50.0, 70.0, 100.0, 125.0, 150.0, 175.0, 200.0, 225.0, 250.0)
FINE = 4  # points per histogram bin

# name: (start, lower bound, upper bound, scale)
SPECTRUM = {
    "cascade yield": (1.57, 0.5, 4.0, 1.0),
    "yield energy, MeV": (34.0, 5.0, 150.0, 40.0),
    "slope k": (6.8, 0.0, 20.0, 5.0),
    "slope k, per ln E": (-2.7, -9.0, 5.0, 2.0),
    "shelf share": (0.5, 0.0, 0.9, 0.3),
    "threshold, MeV": (8.5, 1.0, 20.0, 5.0),
    "evaporation yield": (0.3, 0.0, 3.0, 0.3),
    "evaporation mean, MeV": (5.2, 1.0, 12.0, 3.0),
    "evaporation mass power": (2.0, 0.0, 3.0, 1.0),
    "cascade mass power": (-0.1, -1.0, 1.0, 0.2),
}
LIKE = (1.575, 33.0, 7.05, -2.3, 0.5, 8.4)  # the proton cascade as shipped
LIKE_POWER = -0.12
LIKE_ANGLE = (-0.179, 0.433, 1.94, 0.487, 0.752, -0.534)
EXCHANGE_OPENS = 28.0  # MeV
EXCHANGE = {
    "cascade yield, n -> p": (0.9, 0.1, 3.0, 0.5),
    "yield energy, MeV": (50.0, 5.0, 200.0, 40.0),
    "slope k": (4.7, 0.0, 20.0, 5.0),
    "slope k, per ln E": (2.2, -9.0, 9.0, 2.0),
    "shelf share": (0.4, 0.0, 0.9, 0.3),
    "threshold, MeV": (15.0, 1.0, 40.0, 10.0),
    "neutron evaporation mean, MeV": (3.0, 1.0, 8.0, 3.0),
    "p -> n evaporation yield": (0.1, 0.0, 2.0, 0.1),
    "p -> n evaporation power": (2.0, 0.0, 3.0, 1.0),
    "n -> p evaporation yield": (0.1, 0.0, 2.0, 0.1),
    "n -> p evaporation power": (2.0, 0.0, 3.0, 1.0),
    "n -> n evaporation yield": (0.1, 0.0, 2.0, 0.1),
    "n -> n evaporation power": (2.0, 0.0, 3.0, 1.0),
    "cascade yield, p -> n": (0.9, 0.1, 3.0, 0.5),
}
ANGLE = {"1": -0.25, "L": 0.22, "x": 1.3, "L x": 1.0, "x^2": 1.4, "L^2": 0.0}


def spectrum(p: np.ndarray, x: np.ndarray, energy: float, a: int) -> tuple[np.ndarray, np.ndarray]:
    """``dn/dx`` of the cascade with its shelf, and of evaporation."""
    amount, scale, k0, k1, shelf, threshold, boil, mean, boil_power, power = p
    dx = x[1] - x[0]
    # A smoothed edge, so that the threshold has a gradient.
    edge = np.clip((1.0 - threshold / energy - x) * energy / 6.0 + 0.5, 0.0, 1.0)
    steep = np.exp(-max(k0 + k1 * math.log(energy / 100.0), 0.5) * x) * edge
    shape = (1.0 - shelf) * steep / (steep.sum() * dx) + shelf * edge / (edge.sum() * dx)
    t = 2.0 * x * energy / mean
    maxwell = t * np.exp(-t)
    size = a / 16.0
    return (
        amount * size**power * (1.0 - math.exp(-energy / scale)) * shape,
        boil * size**boil_power * energy / (energy + 60.0) * maxwell / (maxwell.sum() * dx),
    )


def cascade_cosine(p: np.ndarray, x: np.ndarray, energy: float) -> np.ndarray:
    """Mean cosine of the cascade part, ``coth s - 1/s``."""
    log_e = math.log(energy / 100.0)
    s = np.exp(p[0] + p[1] * log_e + (p[2] + p[3] * log_e) * x + p[4] * x * x + p[5] * log_e**2)
    return 1.0 / np.tanh(s) - 1.0 / s


def fit_neutrons(model: HistogramModel) -> None:
    """Fit the channels with a neutron on either side."""
    channels = ((PROTON, NEUTRON, 7), (NEUTRON, PROTON, 9), (NEUTRON, NEUTRON, 11))
    n = model.x_edges.size - 1
    x = (np.arange(n * FINE) + 0.5) / (n * FINE)
    mid = (np.arange(n) + 0.5) / n
    data = [
        (beam, product, at, energy, a, model.emission(product, energy, z, a, beam)[0] * n)
        for beam, product, at in channels
        for z, (a, _, _) in ELEMENTS.items()
        for energy in FIT_ENERGIES
    ]

    def residuals(p: np.ndarray) -> np.ndarray:
        out = []
        for beam, product, at, energy, a, density in data:
            mean = p[6] if product == NEUTRON else 5.3
            if beam == product:
                q = (*LIKE, p[at], mean, p[at + 1], LIKE_POWER)
                fit = sum(spectrum(np.array(q), x, energy, a))
            else:
                fit = sum(exchange(p, at, mean, x, energy, a))
            fit = fit.reshape(-1, FINE).mean(1)
            weight = 0.4 if a > 16 else 1.0
            out.append(weight * np.sqrt(mid) * (fit - density))
            number, share = (fit - density).mean(), ((fit - density) * mid).mean()
            out.append(weight * np.array([2.0 * number, 6.0 * share]))
        return np.concatenate(out)

    def exchange(p: np.ndarray, at: int, mean: float, x: np.ndarray, energy: float,
                 a: int) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
        """Cascade that opens at ``EXCHANGE_OPENS``, and evaporation."""
        amount = p[13] if at == 7 else p[0]
        q = (amount, *p[1:6], p[at], mean, p[at + 1], 0.0)
        cascade, boil = spectrum(np.array(q), x, energy, a)
        opened = -math.expm1(-max(energy - EXCHANGE_OPENS, 0.0) / p[1])
        return cascade * opened / -math.expm1(-energy / p[1]), boil

    start, low, high, scale = np.array(list(EXCHANGE.values())).T
    found = least_squares(residuals, start, bounds=(low, high), x_scale=scale)
    print("channels with a neutron")
    for name, value, at_bound in zip(EXCHANGE, found.x, found.active_mask, strict=True):
        print(f"  {name:30s} {value:9.4f}{'   AT ITS BOUND' if at_bound else ''}")

    def angle_residuals(shift: np.ndarray) -> np.ndarray:
        out = []
        for beam, product, at, energy, a, density in data:
            if beam == product:
                continue
            z = next(z for z, (mass, _, _) in ELEMENTS.items() if mass == a)
            cosine = model.emission(product, energy, z, a, beam)[1]
            mean = found.x[6] if product == NEUTRON else 5.3
            cascade, boil = exchange(found.x, at, mean, mid, energy, a)
            angles = np.array(LIKE_ANGLE)
            angles[:2] += shift
            fit = cascade * cascade_cosine(angles, mid, energy) + 0.05 * boil
            fit = fit / (cascade + boil + 1.0e-9)
            seen = (density > 0.02) & (mid > 0.04)
            weight = (0.4 if a > 16 else 1.0) * np.sqrt(density * mid)
            out.append((weight * (fit - cosine))[seen])
        return np.concatenate(out)

    shift = least_squares(angle_residuals, [0.0, 0.0]).x
    print(f"  shift of ln s, exchange        {shift[0]:9.4f} {shift[1]:+9.4f} L")


def main() -> None:
    """Fit the spectrum, then the angles on top of it, then the neutron channels."""
    model = geant4(sys.argv[1])
    data = []
    for z, (a, _, _) in ELEMENTS.items():
        for energy in FIT_ENERGIES:
            count, cosine = model.emission(PROTON, energy, z, a)
            n = count.size
            x = (np.arange(n * FINE) + 0.5) / (n * FINE)
            # P and Ca are the lighter half of bone: they weigh less than C, N and O.
            data.append((energy, a, x, (np.arange(n) + 0.5) / n, count * n, cosine,
                         0.4 if a > 16 else 1.0))  # fmt: skip

    def spectrum_residuals(p: np.ndarray) -> np.ndarray:
        out = []
        for energy, a, x, mid, density, _, weight in data:
            fit = sum(spectrum(p, x, energy, a)).reshape(-1, FINE).mean(1)
            out.append(weight * np.sqrt(mid) * (fit - density))
            number = fit.mean() - density.mean()
            share = (fit * mid).mean() - (density * mid).mean()
            out.append(weight * np.array([2.0 * number, 6.0 * share]))
        return np.concatenate(out)

    start, low, high, scale = np.array(list(SPECTRUM.values())).T
    found = least_squares(spectrum_residuals, start, bounds=(low, high), x_scale=scale)

    def angle_residuals(p: np.ndarray) -> np.ndarray:
        out = []
        for energy, a, _, mid, density, cosine, weight in data:
            cascade, boil = spectrum(found.x, mid, energy, a)
            fit = cascade * cascade_cosine(p, mid, energy) + 0.05 * boil
            fit = fit / (cascade + boil + 1.0e-9)
            seen = (density > 0.02) & (mid > 0.04)
            out.append((weight * np.sqrt(density * mid) * (fit - cosine))[seen])
        return np.concatenate(out)

    angles = least_squares(angle_residuals, list(ANGLE.values())).x
    print("spectrum, L = ln(E / 100 MeV)")
    for name, value, at_bound in zip(SPECTRUM, found.x, found.active_mask, strict=True):
        print(f"  {name:24s} {value:9.4f}{'   AT ITS BOUND' if at_bound else ''}")
    print("ln s of the cascade cosine coth s - 1/s")
    for name, value in zip(ANGLE, angles, strict=True):
        print(f"  {name:24s} {value:9.4f}")
    fit_neutrons(model)


if __name__ == "__main__":
    main()
