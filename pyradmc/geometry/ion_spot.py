r"""Scanned ion spots with a bi-Gaussian emittance and an energy spectrum.

The transverse phase space is that of the electron spots
(:mod:`pyradmc.geometry.electron_spot`): per axis ``a`` in ``(u, v)``, offset and slope
:math:`a' = da/dw` are bivariate normal with widths :math:`\sigma_a`,
:math:`\sigma_{a'}` and correlation :math:`\rho_a`. An ion spot differs in what a
scanned ion beam needs: every parameter may vary per spot (an energy layer has its own
spot size, and a magnetically scanned spot its own axis), and the energy is
monoenergetic, Gaussian (cut at five sigma), or a histogram
:class:`~pyradmc.geometry.spectrum.Spectrum`.

Energies are total kinetic energies in MeV, also for ions heavier than the proton.

One function samples a spot on every target,
:func:`pyradmc.physics.ion.sample_ion_spot`; it reads the rows this module lays out:
``0`` energy, ``1`` energy sigma, ``2-4`` centre, ``5-7`` beam axis, ``8-10`` and
``11-13`` the axes ``u`` and ``v``, ``14-15`` spot sigmas, ``16-17`` divergences,
``18-19`` correlations, ``20`` spectrum row or -1.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from pyradmc.data.ions.species import PROTON, IonSpecies
from pyradmc.geometry.source import BeamletSource, Primary, Source
from pyradmc.geometry.spectrum import Spectrum
from pyradmc.physics.ion import sample_ion_spot
from pyradmc.rng import RNGState, uniform

__all__ = ["IonFieldSource", "IonSpotBeamletSource", "IonSpotData"]

_ENERGY_CUT_SIGMAS = 5.0

ArrayLike = float | Sequence[Any] | npt.NDArray[Any]


@dataclass(frozen=True, eq=False)
class IonSpotData:
    """The arrays the shared sampler reads; a device engine uploads them as they are."""

    spots: npt.NDArray[np.float64]
    edges: npt.NDArray[np.float64]
    cdf: npt.NDArray[np.float64]

    @property
    def n_bins(self) -> int:
        """Bins of the widest spectrum (narrower ones are padded)."""
        return int(self.cdf.shape[1])


def _unit_rows(vectors: ArrayLike, n: int, name: str) -> npt.NDArray[np.float64]:
    rows = np.array(np.broadcast_to(np.asarray(vectors, dtype=np.float64), (n, 3)))
    norm = np.linalg.norm(rows, axis=1, keepdims=True)
    if np.any(norm == 0.0):
        raise ValueError(f"{name} must be non-zero")
    return np.asarray(rows / norm)


class IonSpotBeamletSource(BeamletSource):
    """One beamlet per spot. Every parameter is one value for all spots or one per spot.

    Parameters
    ----------
    energies
        Mean kinetic energy, MeV. Ignored for the sampling where ``spectra`` is given.
    centers
        Spot centres on the emission plane, cm; ``(n, 3)``.
    sigma_u, sigma_v
        Rms spot widths at the emission plane, cm.
    divergence_u, divergence_v, correlation_u, correlation_v
        Rms slopes (rad) and width-slope correlations; negative converges to a waist.
    energy_spread
        Rms energy spread, MeV.
    spectra
        A :class:`Spectrum`, or one per spot, in place of energy and spread.
    direction, u_axis, v_axis
        Orthonormal beam frame, one for all spots or one per spot.
    species
        The ion; protons by default.
    """

    def __init__(
        self,
        energies: ArrayLike,
        centers: ArrayLike,
        sigma_u: ArrayLike,
        sigma_v: ArrayLike,
        divergence_u: ArrayLike = 0.0,
        divergence_v: ArrayLike = 0.0,
        correlation_u: ArrayLike = 0.0,
        correlation_v: ArrayLike = 0.0,
        energy_spread: ArrayLike = 0.0,
        spectra: Spectrum | Sequence[Spectrum] | None = None,
        direction: ArrayLike = (0.0, 0.0, 1.0),
        u_axis: ArrayLike = (1.0, 0.0, 0.0),
        v_axis: ArrayLike = (0.0, 1.0, 0.0),
        species: IonSpecies = PROTON,
    ) -> None:
        origin = np.asarray(centers, dtype=np.float64)
        if origin.ndim != 2 or origin.shape[1] != 3 or origin.shape[0] == 0:
            raise ValueError(f"centers must be a non-empty (n, 3) array, got {origin.shape}")
        n = origin.shape[0]
        spots = np.zeros((n, 21))
        spots[:, 2:5] = origin
        w, u, v = (
            _unit_rows(a, n, name)
            for a, name in ((direction, "direction"), (u_axis, "u_axis"), (v_axis, "v_axis"))
        )
        if max(abs(np.einsum("ij,ij->i", a, b)).max() for a, b in ((w, u), (w, v), (u, v))) > 1e-9:
            raise ValueError("direction, u_axis and v_axis must be orthonormal")
        spots[:, 5:8], spots[:, 8:11], spots[:, 11:14] = w, u, v
        scalars = {
            "energies": (0, energies),
            "energy_spread": (1, energy_spread),
            "sigma_u": (14, sigma_u),
            "sigma_v": (15, sigma_v),
            "divergence_u": (16, divergence_u),
            "divergence_v": (17, divergence_v),
            "correlation_u": (18, correlation_u),
            "correlation_v": (19, correlation_v),
        }
        for name, (column, value) in scalars.items():
            spots[:, column] = np.broadcast_to(np.asarray(value, dtype=np.float64), (n,))
            low = -1.0 if name.startswith("correlation") else 0.0
            high = 1.0 if name.startswith("correlation") else np.inf
            if not np.all((spots[:, column] >= low) & (spots[:, column] <= high)):
                raise ValueError(f"{name} must lie in [{low:g}, {high:g}]")
        spots[:, 20] = -1.0
        tables = [] if spectra is None else [spectra] if isinstance(spectra, Spectrum) else [
            *spectra
        ]  # fmt: skip
        if tables:
            if len(tables) not in (1, n):
                raise ValueError(f"got {len(tables)} spectra for {n} spots: give one, or one each")
            spots[:, 20] = 0.0 if len(tables) == 1 else np.arange(n)
            self._max_energy = max(t.max_energy for t in tables)
        else:
            cut = _ENERGY_CUT_SIGMAS * spots[:, 1]
            if np.any(spots[:, 0] - cut <= 0.0):
                raise ValueError("energies must be positive down to five sigma of their spread")
            self._max_energy = float((spots[:, 0] + cut).max())
        n_bins = max([t.cdf.size for t in tables], default=1)
        n_rows = max(1, len(tables))
        edges, cdf = np.ones((n_rows, n_bins + 1)), np.ones((n_rows, n_bins))
        for k, t in enumerate(tables):
            edges[k, :], cdf[k, : t.cdf.size] = t.max_energy, t.cdf
            edges[k, : t.edges.size] = t.edges
            cdf[k, t.cdf.size - 1 :] = 1.0
        self.data = IonSpotData(spots, edges, cdf)
        self.species = species

    @property
    def max_energy(self) -> float:
        """Highest kinetic energy a spot can emit, MeV."""
        return self._max_energy

    @property
    def n_beamlets(self) -> int:
        """One beamlet per spot."""
        return int(self.data.spots.shape[0])

    @property
    def particle_kinds(self) -> frozenset[str]:
        """The species' name; the photon-electron engines refuse it."""
        return frozenset({self.species.name})

    def emit(self, beamlet: int, rng_state: RNGState) -> Primary:
        """Emit one ion of spot ``beamlet``; consumes exactly six uniforms."""
        if not 0 <= beamlet < self.n_beamlets:
            raise IndexError(f"spot {beamlet} outside the {self.n_beamlets} spots")
        d = self.data
        sample = sample_ion_spot(d.spots, d.edges, d.cdf, d.n_bins, beamlet, rng_state)
        return Primary(*sample, kind=self.species.name)

    def field(self, weights: npt.ArrayLike | None = None) -> IonFieldSource:
        """Return the spots as one field, each drawn in proportion to its weight."""
        return IonFieldSource(self, weights)


class IonFieldSource(Source):
    """A weighted set of spots as one open field, for ``run``.

    A history first draws its spot from the weights (default: equal), so a plan's
    forward dose per emitted ion is ``sum_j w_j D_j / sum_j w_j``.
    """

    def __init__(self, beamlets: IonSpotBeamletSource, weights: npt.ArrayLike | None) -> None:
        w = np.ones(beamlets.n_beamlets) if weights is None else np.asarray(weights, dtype=float)
        if w.shape != (beamlets.n_beamlets,) or np.any(w < 0.0) or not w.sum() > 0.0:
            raise ValueError("weights must be one non-negative value per spot, not all zero")
        self.beamlets = beamlets
        self.species = beamlets.species
        self.cdf = np.cumsum(w) / w.sum()

    @property
    def max_energy(self) -> float:
        """Highest kinetic energy a spot can emit, MeV."""
        return self.beamlets.max_energy

    @property
    def particle_kinds(self) -> frozenset[str]:
        """The species' name."""
        return self.beamlets.particle_kinds

    def emit(self, rng_state: RNGState) -> Primary:
        """Draw a spot, then an ion of it; seven uniforms."""
        spot = min(int(np.searchsorted(self.cdf, uniform(rng_state))), self.cdf.size - 1)
        return self.beamlets.emit(spot, rng_state)
