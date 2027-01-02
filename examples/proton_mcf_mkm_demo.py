"""A microdosimetric model on a proton matrix, its parameters changed after the run (prototype).

Computes the influence matrix of a small proton field once, with the energy spectrum of every
entry, and lets the MCF MKM (Parisi, Beltran & Furutani, Int. J. Mol. Sci. 23 (2022) 12491,
doi:10.3390/ijms232012491) work on it. The model and the lineal-energy spectra of single ions come
from pyRadBio (MIT license, ``pip install pyradbio``), which pyRadMC does not depend on. Renders one
figure (``proton_mcf_mkm_demo.png``, saved beside this script), all over the central axis:

- **Left**: depth dose of a spread-out Bragg peak, weights fitted to the matrix.
- **Middle**: lineal-energy spectra ``y d(y)`` in three voxels.
- **Right**: alpha for two sizes of the subcellular domain, from the one matrix.

The spectra are an approximation: an analytic function fitted to published curves at 1, 10 and
100 MeV per nucleon, extrapolated below. They are made here for one site size and used for
both domains, which the model's authors would not do. Neither they nor proton transport
(``docs/proton-prototype.md``) are validated; the numbers are a demonstration, not a result.

Run it from the repository root (requires the ``examples`` and ``warp`` extras, a CUDA GPU and
pyRadBio)::

    python examples/proton_mcf_mkm_demo.py
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import nnls

from pyradmc.backends.ion_results import IonDijResult
from pyradmc.backends.warp.ion_engine import IonWarpEngine
from pyradmc.data.ions import AnalyticIonData, IonSpecies, LinealEnergyTable, build_ion_tables
from pyradmc.data.materials import WATER
from pyradmc.geometry.grid import VoxelGrid
from pyradmc.geometry.ion_spot import IonSpotBeamletSource
from pyradmc.scoring.ion_spectrum import EnergySpectrum
from pyradmc.scoring.ions import LinealEnergySpectrum, LinearQuadratic

try:
    from pyradbio import Ion
    from pyradbio.micro import SatoLinealEnergyEngine, SphericalSite
    from pyradbio.models.mkm.spectrum_models import MCFMKMModel, specific_energy_Gy
    from pyradbio.track.stopping_power import default_stopping_power
except ImportError as missing:
    raise SystemExit("this example needs pyRadBio: pip install pyradbio") from missing

SEED = 20270102
SHAPE, SPACING_CM = (25, 25, 80), (0.3, 0.3, 0.2)
ENERGIES_MEV = np.linspace(108.0, 127.0, 10)  # all stop in the target
PITCH_CM = 0.6
SITE_RADIUS_UM = 0.28

# Reference dataviz palette (validated): categorical slots 1-3, neutral ink.
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
GRID_LINE = "#e5e4e0"
SERIES = ["#2a78d6", "#1baf7a", "#eda100"]  # blue, aqua, yellow


def library(bins: int = 80, energies: int = 70) -> LinealEnergyTable:
    """Dose spectra d(y) of hydrogen and helium in a sphere, from pyRadBio's Sato engine."""
    engine = SatoLinealEnergyEngine(
        site=SphericalSite(diameter_um=2.0 * SITE_RADIUS_UM),
        stopping_power=default_stopping_power(),
    )
    per_nucleon = np.geomspace(0.02, 200.0, energies)
    rows = {}
    for z, a in ((1, 1), (2, 4)):
        spectra = [engine.single_event_spectrum(Ion(z, a, float(e))) for e in per_nucleon]
        rows[z] = (per_nucleon, [(s.y_keV_um, s.d) for s in spectra])
    return LinealEnergyTable.from_densities(
        np.geomspace(0.02, 1000.0, bins + 1), rows,
        site=f"sphere in water, r = {SITE_RADIUS_UM} um", source="pyRadBio, SatoLinealEnergyEngine",
    )  # fmt: skip


class McfMkm:
    """The MCF MKM as a :class:`~pyradmc.data.ions.BiologicalModel`.

    Alpha is the dose mean of ``(alpha0 + beta0 z_d) c`` over a lineal-energy spectrum, sqrt(beta)
    that of ``sqrt(beta0) c``, so both are averaged over each ion's spectrum beforehand.
    """

    def __init__(self, model: MCFMKMModel, table: LinealEnergyTable) -> None:
        self._name = f"MCF MKM(r_d={model.domain_radius_um} um, {table!r})"
        self._root = math.sqrt(model.beta0)
        self._correction = table.mean(model.saturation_correction)
        self._alpha = table.mean(
            lambda y: (
                (model.alpha0 + model.beta0 * specific_energy_Gy(y, model.domain_radius_um))
                * model.saturation_correction(y)
            )
        )

    def alpha(self, let: float, eps: float, ion: IonSpecies) -> float:
        """Mean over the ion's spectrum, 1/Gy."""
        return self._alpha(ion, eps)

    def sqrt_beta(self, let: float, eps: float, ion: IonSpecies) -> float:
        """Mean over the ion's spectrum, 1/Gy."""
        return self._root * self._correction(ion, eps)

    def __repr__(self) -> str:
        """Name it for the result's provenance."""
        return self._name


def influence() -> IonDijResult:
    """Dose matrix of the field, with a spectrum per entry and nothing else scored."""
    grid = VoxelGrid.uniform_water(SHAPE, SPACING_CM, (-3.75, -3.75, 0.0))
    tables = build_ion_tables(AnalyticIonData(), 160.0, materials=[WATER])
    offsets = PITCH_CM * np.arange(-3, 4)
    energy, x, y = (a.ravel() for a in np.meshgrid(ENERGIES_MEV, offsets, offsets, indexing="ij"))
    spots = IonSpotBeamletSource(
        energy, np.stack([x, y, np.full(x.size, -1.0)], axis=1), 0.35, 0.35, energy_spread=0.8
    )
    engine = IonWarpEngine(grid, tables, scorers=(), spectrum=EnergySpectrum())
    return engine.run_dij(spots, 50_000, 10, SEED)


def main() -> None:
    """Run and save the figure beside this script."""
    table = library()
    dij = influence()
    nodes, entries = dij.spectrum.energy.size, dij.dose.indices.size
    print(f"  {dij.dose.n_beamlets} spots, {entries:.3g} entries, {nodes / entries:.1f} nodes each")

    depth = SPACING_CM[2] * (np.arange(SHAPE[2]) + 0.5)
    layers = np.repeat(np.eye(ENERGIES_MEV.size), dij.dose.n_beamlets // ENERGIES_MEV.size, axis=0)
    axis = np.ravel_multi_index((12, 12, np.arange(SHAPE[2])), SHAPE)
    curves = (dij.matrix("dose").tocsr()[axis] @ layers).astype(float)
    flat = (depth > 8.7) & (depth < 11.7)
    weights = layers @ nnls(curves[flat], np.ones(int(flat.sum())))[0]
    dose = (dij.matrix("dose") @ weights)[axis]

    # Two models from the one matrix; nothing is transported again.
    alphas = {}
    for radius in (0.28, 0.35):
        model = MCFMKMModel(domain_radius_um=radius)
        plan = dij.apply(LinearQuadratic(McfMkm(model, table))).plan(weights)
        alphas[radius] = plan["alpha"].ravel()[axis]
    bins = LinealEnergySpectrum(table)
    spectra = dij.plan_spectrum(weights).apply(bins)
    local = np.array([spectra[name].ravel()[axis] for name in bins.names])
    per_log = local / np.diff(np.log(table.edges))[:, None]

    fig, (left, middle, right) = plt.subplots(1, 3, figsize=(13.0, 4.0), facecolor=SURFACE)
    for ax in (left, middle, right):
        ax.set_facecolor(SURFACE)
        ax.grid(color=GRID_LINE, lw=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(colors=INK_SECONDARY, labelsize=8)
        for spine in ax.spines.values():
            spine.set_color(GRID_LINE)
    shown = dose > 0.02 * dose.max()
    left.plot(depth[shown], 100.0 * dose[shown], color=SERIES[0], lw=2.0)
    left.set(
        xlabel="depth (cm)", ylabel="dose (% of prescription)", title="depth dose", ylim=(0, None)
    )
    for color, at in zip(SERIES, (2.1, 10.1, 11.9), strict=True):
        k = int(np.abs(depth - at).argmin())
        middle.plot(table.y, per_log[:, k], color=color, lw=2.0, label=f"{depth[k]:.1f} cm")
        left.axvline(depth[k], color=color, lw=1.0, ls=":")
    middle.set(xscale="log", xlim=(0.05, 400), ylim=(0, None), xlabel="lineal energy y (keV/um)",
               ylabel="y d(y)", title="dose spectrum of the lineal energy")  # fmt: skip
    for color, (radius, alpha) in zip(SERIES, alphas.items(), strict=False):
        right.plot(depth[shown], alpha[shown], color=color, lw=2.0, label=f"domain {radius} um")
    right.set(
        xlabel="depth (cm)", ylabel="alpha (1/Gy)", title="MCF MKM, one matrix", ylim=(0, None)
    )
    for ax in (middle, right):
        ax.legend(frameon=False, fontsize=8, labelcolor=INK, loc="upper left")
    fig.tight_layout()
    out = Path(__file__).with_suffix(".png")
    fig.savefig(out, dpi=140, facecolor=SURFACE)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
