"""Emission tables for the proton prototype, read from outside the package.

Each reader returns a :class:`pyradmc.data.ions.HistogramModel`:

- :func:`geant4`: output of ``geant4/run.sh``.
- :func:`icru63`: the ICRU 63 tables in MCsquare's ``Materials/<element>/
  ICRU_Nuclear_inelastic.dat`` (https://gitlab.com/openmcsquare/MCsquare), kept under their
  element's folder.
- :func:`endf`: the ENDF/B-VIII.0 proton sublibrary (https://www.nndc.bnl.gov/endf-b8.0/),
  up to 150 MeV. Its angles are Kalbach systematics in the centre of mass.

Reactions of neutrons are Geant4's in the first and the package's closed form in the other
two; ICRU 63 as MCsquare keeps it has no emitted neutrons. None of these data are in the
repository; see the README.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from pyradmc.data.ions import HistogramModel
from pyradmc.data.tabulated.endf import parse_endf_float

ELEMENTS = {
    # charge: (mass number, MCsquare folder, ENDF file)
    6: (12, "carbon", "p-006_C_012.endf"),
    7: (14, "nitrogen", "p-007_N_014.endf"),
    8: (16, "oxygen", "p-008_O_016.endf"),
    15: (31, "phosphorus", "p-015_P_031.endf"),
    20: (40, "calcium", "p-020_Ca_040.endf"),
}
PRODUCTS = ("proton", "deuteron", "alpha")
PROJECTILES = ("proton", "neutron")
ENERGIES = (10.0, 15.0, 20.0, 30.0, 40.0, 50.0, 70.0, 100.0, 120.0, 150.0, 200.0, 250.0)
N_BINS = 200

# An evaluation at one incident energy: outgoing energy (MeV), dn/dE, mean cosine.
Spectrum = tuple[np.ndarray, np.ndarray, np.ndarray]


def _safe_ratio(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.divide(a, b, out=np.zeros_like(a), where=b > 0.0)


# --- Geant4 ----------------------------------------------------------------------------


def geant4(folder: str | Path) -> HistogramModel:
    """Read the binary cascade's emission by protons and neutrons, ``emission_*.txt``."""
    counts, cosines, local = {}, {}, {}
    files = [(p, f) for p in PROJECTILES for f in Path(folder).glob(f"emission_{p}_*.txt")]
    for beam, path in files:
        for line in path.read_text().splitlines():
            words = line.split()
            if not words or words[0] not in ("Y", "H", "C"):
                continue
            z, energy, name = int(words[1]), float(words[3]), words[4]
            if words[0] == "H":
                counts[beam, z, energy, name] = np.array(words[5:], dtype=float)
            elif words[0] == "C":
                cosines[beam, z, energy, name] = np.clip(
                    np.array(words[5:], dtype=float), -0.95, 0.995
                )
            else:
                local.setdefault((beam, z, energy), 0.0)
                if name not in (*PRODUCTS, "neutron", "gamma"):
                    local[beam, z, energy] += float(words[6]) / energy
    if not counts:
        raise FileNotFoundError(f"no emission_*.txt with data in {folder}")
    records = [(*key, counts[key], cosines[key]) for key in counts]
    return HistogramModel(records, local, "Geant4 binary cascade")


# --- ICRU 63 ---------------------------------------------------------------------------


def _to_bins(spectrum: Spectrum, energy: float) -> tuple[np.ndarray, np.ndarray]:
    """Integrate a piecewise linear spectrum into equal bins of ``x = T_out / T``."""
    fine = 20
    edges = np.linspace(0.0, energy, N_BINS * fine + 1)
    mid = 0.5 * (edges[1:] + edges[:-1])
    out, density, cosine = spectrum
    n = (np.interp(mid, out, density, right=0.0) * (edges[1] - edges[0])).reshape(N_BINS, fine)
    c = np.interp(mid, out, cosine).reshape(N_BINS, fine)
    return n.sum(1), _safe_ratio((n * c).sum(1), n.sum(1))


def _read_icru(path: Path) -> tuple[dict[tuple[float, str], Spectrum], dict[float, float]]:
    """Spectra per ``(energy, product)`` and the recoils' energy fraction per energy."""
    angles = np.radians([0, 10, 20, 30, 40, 50, 60, 70, 90, 110, 130, 150, 180])
    fine = np.radians(np.arange(0.5, 180.0))
    spectra: dict[tuple[float, str], Spectrum] = {}
    recoils: dict[float, float] = {}
    energy = multiplicity = 0.0
    product = ""
    rows: list[list[float]] = []

    def flush() -> None:
        if not (product and rows):
            return
        table = np.array(rows)
        by_angle = np.array([np.interp(fine, angles, row) for row in table[:, 2:]]) * np.sin(fine)
        cosine = _safe_ratio((by_angle * np.cos(fine)).sum(1), by_angle.sum(1))
        out, density = table[:, 0], table[:, 1]
        integral = float(np.sum(0.5 * (density[1:] + density[:-1]) * np.diff(out)))
        scale = multiplicity / integral if integral > 0.0 else 0.0
        spectra[energy, product] = (out, density * scale, cosine)

    for line in path.read_text(encoding="utf-8").splitlines():
        words = line.split("#")[0].split()
        if not words:
            continue
        if not words[0][0].isalpha():
            if product:
                rows.append([float(w) for w in words[:15]])
            continue
        flush()
        product, rows = "", []
        if words[0] == "Energy":
            energy = float(words[1])
        elif words[0] == "Energy_fraction_recoils":
            recoils[energy] = float(words[1])
        elif words[0] == "Multiplicity":
            multiplicity = float(words[2])
        elif words[0] == "Differential_cross_section":
            product = words[1]
    flush()
    return spectra, recoils


def icru63(folder: str | Path) -> HistogramModel:
    """Read ICRU 63 as MCsquare tabulates it; ``folder`` is MCsquare's ``Materials``."""
    records, local = [], {}
    for z, (_, element, _) in ELEMENTS.items():
        spectra, recoils = _read_icru(Path(folder) / element / "ICRU_Nuclear_inelastic.dat")
        known = sorted(recoils)
        for energy in ENERGIES:
            local["proton", z, energy] = float(
                np.interp(energy, known, [recoils[e] for e in known])
            )
            for product in PRODUCTS:
                if (energy, product) in spectra:
                    records.append(
                        ("proton", z, energy, product, *_to_bins(spectra[energy, product], energy))
                    )
    return HistogramModel(records, local, "ICRU 63, as tabulated by MCsquare")


# --- ENDF/B-VIII.0 ---------------------------------------------------------------------


class _Section:
    """Sequential reader of the numbers of one ENDF section."""

    def __init__(self, path: Path, control: str) -> None:
        lines = path.read_text(encoding="ascii", errors="replace").splitlines()
        self._lines = iter([line for line in lines if line[70:75] == control])

    def record(self) -> list[float]:
        line = next(self._lines)
        return [parse_endf_float(line[11 * k : 11 * k + 11]) for k in range(6)]

    def values(self, n: int) -> np.ndarray:
        out: list[float] = []
        while len(out) < n:
            out += self.record()
        return np.array(out[:n])


def _separation(z: int, a: int, target_z: int, target_a: int, binding: float) -> float:
    """Separation energy in Kalbach's liquid drop, MeV: ``(z, a)`` from target + particle."""

    def drop(charge: int, mass: int) -> float:
        excess = (mass - 2 * charge) ** 2
        return float(
            15.68 * mass
            - 28.07 * excess / mass
            - 18.56 * mass ** (2 / 3)
            + 33.22 * excess / mass ** (4 / 3)
            - 0.717 * charge**2 / mass ** (1 / 3)
            + 1.211 * charge**2 / mass
        )

    return drop(target_z + z, target_a + a) - drop(target_z, target_a) - binding


def _kalbach_slope(
    energy: float, out: np.ndarray, z: int, a: int, target_z: int, target_a: int
) -> np.ndarray:
    """Slope of the forward peak for a proton in and ``(z, a)`` out, in the centre of mass.

    C. Kalbach, Phys. Rev. C 37 (1988) 2350, doi:10.1103/PhysRevC.37.2350, eq. 10.
    """
    binding = {1: 0.0, 2: 2.225, 4: 28.3}[a]
    residual_z, residual_a = target_z + 1 - z, target_a + 1 - a
    e_in = energy * target_a / (target_a + 1) + _separation(1, 1, target_z, target_a, 0.0)
    e_out = out * (residual_a + a) / residual_a
    e_out = e_out + _separation(z, a, residual_z, residual_a, binding)
    x1, x3 = min(e_in, 130.0) * e_out / e_in, min(e_in, 41.0) * e_out / e_in
    incident = 0.0 if a == 4 else 1.0
    emitted = 2.0 if a == 4 else (0.5 if z == 0 else 1.0)
    slope = 0.04 * x1 + 1.8e-6 * x1**3 + 6.7e-7 * incident * emitted * x3**4
    return np.clip(slope, 1.0e-3, 300.0)


def _to_lab(
    energy: float, target_a: int, z: int, a: int, target_z: int,
    out: np.ndarray, weight: np.ndarray, preequilibrium: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """Bin centre-of-mass Kalbach-Mann emission in the laboratory, non-relativistic boost."""
    n_mu = 400
    mu = -1.0 + (np.arange(n_mu) + 0.5) * 2.0 / n_mu
    slope = _kalbach_slope(energy, out, z, a, target_z, target_a)[:, None]
    forward, backward = np.exp(slope * (mu - 1.0)), np.exp(slope * (-mu - 1.0))
    r = preequilibrium[:, None]
    p = (1.0 + r) * forward + (1.0 - r) * backward
    p *= weight[:, None] / p.sum(1, keepdims=True)
    boost, speed = math.sqrt(energy * a) / (target_a + 1), np.sqrt(out)[:, None]
    lab = speed**2 + boost**2 + 2.0 * mu * speed * boost
    cosine = (speed * mu + boost) / np.sqrt(np.maximum(lab, 1.0e-12))
    index = np.minimum((lab.ravel() / energy * N_BINS).astype(int), N_BINS - 1)
    n = np.bincount(index, p.ravel(), N_BINS)
    return n, _safe_ratio(np.bincount(index, (p * cosine).ravel(), N_BINS), n)


def _read_endf(
    path: Path, target_z: int, target_a: int
) -> tuple[dict[tuple[str, float], tuple[np.ndarray, np.ndarray]], dict[float, float]]:
    """Lab histograms per ``(product, energy)``, and the recoils' energy fraction."""
    names = {1: "neutron", 1001: "proton", 1002: "deuteron", 2004: "alpha"}
    section = _Section(path, " 6  5")
    histograms, recoils = {}, {}
    for _ in range(int(section.record()[4])):
        head = section.record()
        section.values(2 * int(head[4]))
        yields = section.values(2 * int(head[5])).reshape(-1, 2)
        product, law = round(head[0]), int(head[3])
        if law != 1:
            raise ValueError(f"{path.name}: product {product} has LAW={law}, expected 1")
        z, a = divmod(product, 1000)
        table = section.record()
        section.values(2 * int(table[4]))
        language, histogram = int(table[2]), int(table[3]) == 1
        for _ in range(int(table[5])):
            row = section.record()
            energy = row[1] * 1.0e-6
            lines, extra, words, points = (int(v) for v in row[2:])
            data = section.values(words).reshape(points, extra + 2)[lines:]
            if product == 0 or len(data) < 2:  # photons leave
                continue
            count = np.interp(energy, yields[:, 0] * 1.0e-6, yields[:, 1])
            out, density = data[:, 0] * 1.0e-6, data[:, 1] * 1.0e6
            step = np.diff(out)
            weight = step * (density[:-1] if histogram else 0.5 * (density[1:] + density[:-1]))
            fine = 20
            mid = (out[:-1, None] + step[:, None] * (np.arange(fine) + 0.5) / fine).ravel()
            weight = np.repeat(weight * count / fine, fine)
            if product not in names:  # residual nuclei: already in the laboratory
                recoils[energy] = recoils.get(energy, 0.0) + float((mid * weight).sum()) / energy
                continue
            if language != 2 or extra != 1:
                raise ValueError(f"{path.name}: product {product} is not Kalbach-Mann")
            histograms[names[product], energy] = _to_lab(
                energy, target_a, z, a, target_z, mid, weight, np.repeat(data[:-1, 2], fine)
            )
    return histograms, recoils


def endf(folder: str | Path) -> HistogramModel:
    """Read the ENDF/B-VIII.0 proton files, MF=6 MT=5; held above their 150 MeV limit."""
    records, local = [], {}
    for z, (a, _, name) in ELEMENTS.items():
        histograms, recoils = _read_endf(Path(folder) / name, z, a)
        known = sorted(recoils)
        for energy in (e for e in ENERGIES if e <= 150.0):
            local["proton", z, energy] = float(
                np.interp(energy, known, [recoils[e] for e in known])
            )
            for product in (*PRODUCTS, "neutron"):
                nodes = np.array(sorted(e for p, e in histograms if p == product))
                if energy < nodes[0]:
                    continue
                k = int(np.clip(np.searchsorted(nodes, energy), 1, nodes.size - 1))
                lo, hi = nodes[k - 1], nodes[k]
                w = float(np.clip((energy - lo) / (hi - lo), 0.0, 1.0))
                (n0, c0), (n1, c1) = histograms[product, lo], histograms[product, hi]
                n = (1.0 - w) * n0 + w * n1
                c = _safe_ratio((1.0 - w) * n0 * c0 + w * n1 * c1, n)
                records.append(("proton", z, energy, product, n, c))
    return HistogramModel(records, local, "ENDF/B-VIII.0 proton sublibrary")
