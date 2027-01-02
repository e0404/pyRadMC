"""Radiobiological input of the ion scorers: models of alpha and beta, and tables by ion.

A model answers for a **monoenergetic track segment** of one ion. The dose averages over the
mixed field are the scorers' part (:mod:`pyradmc.scoring.ions`).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol

import numpy as np
import numpy.typing as npt

from pyradmc.data.ions.species import IonSpecies

__all__ = ["BiologicalModel", "ElementTable", "TabulatedModel", "WedenbergModel"]

_OVERSHOOT = 1.03
"""Tables of track data end up to two nodes, 2 %, above their nominal energy."""


class BiologicalModel(Protocol):
    """Linear-quadratic parameters of a monoenergetic ion track segment."""

    def alpha(self, let: float, eps: float, ion: IonSpecies) -> float:
        """Return ``alpha`` in 1/Gy at LET ``let`` (keV/um in water)."""

    def sqrt_beta(self, let: float, eps: float, ion: IonSpecies) -> float:
        """Return ``sqrt(beta)`` in 1/Gy."""


@dataclass(frozen=True)
class WedenbergModel:
    r"""Wedenberg's LET parameterization for protons.

    :math:`\alpha = \alpha_x (1 + 0.434\,L / (\alpha/\beta)_x)`, :math:`\beta = \beta_x`;
    Wedenberg, Lind & Hardemark, Acta Oncol. 52 (2013) 580,
    doi:10.3109/0284186X.2012.705892. Being linear in LET it gives the same dose average
    whether applied per track segment or to LETd. Stated approximation: it was fitted to
    protons, and is applied to every ion here.
    """

    alpha_x: float
    beta_x: float

    def alpha(self, let: float, eps: float, ion: IonSpecies) -> float:
        """See the class docstring."""
        return self.alpha_x + 0.434 * self.beta_x * let

    def sqrt_beta(self, let: float, eps: float, ion: IonSpecies) -> float:
        """See the class docstring."""
        return math.sqrt(self.beta_x)


def log_energy_per_nucleon(ion: IonSpecies, eps: float, log_e: npt.NDArray[np.float64]) -> float:
    """Logarithm of an ion's MeV per nucleon; raises above the end of a table's ``log_e``."""
    x = math.log(eps * ion.mass_ratio / ion.a)
    if x > log_e[-1] + math.log(_OVERSHOOT):
        raise ValueError(
            f"the table for Z={ion.z} ends at {math.exp(log_e[-1]):.4g} MeV per nucleon, "
            f"below the {math.exp(x):.4g} the ion tables reach"
        )
    return x


class ElementTable:
    """A quantity tabulated by charge number and kinetic energy per nucleon.

    The usual form of LEM, MKM and nanodosimetric tables. Isotopes share their element's
    row: at one velocity they have the same stopping power and track structure.
    Interpolation is linear in the logarithm of the energy.

    Parameters
    ----------
    rows
        ``{z: (energies, values)}`` with energies in MeV per nucleon, increasing.

    Notes
    -----
    Below its first energy a row is held at its first value, a stated approximation. An
    energy above its last, or an element without a row, raises.
    """

    def __init__(self, rows: Mapping[int, tuple[npt.ArrayLike, npt.ArrayLike]]) -> None:
        self._rows: dict[int, tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]] = {}
        for z, (energies, values) in rows.items():
            e, q = np.asarray(energies, dtype=np.float64), np.asarray(values, dtype=np.float64)
            if e.ndim != 1 or e.shape != q.shape or e.size < 2:
                raise ValueError(f"Z={z}: energies and values must be two equally long lists")
            if not (e[0] > 0.0 and np.all(np.diff(e) > 0.0) and np.all(np.isfinite(q))):
                raise ValueError(f"Z={z}: energies must increase from above 0, values be finite")
            self._rows[int(z)] = (np.log(e), q)

    def __call__(self, ion: IonSpecies, eps: float) -> float:
        """Interpolate for an ion at equivalent proton energy ``eps``, MeV."""
        if ion.z not in self._rows:
            raise ValueError(f"the table has no row for Z={ion.z} ({ion.name})")
        log_e, values = self._rows[ion.z]
        return float(np.interp(log_energy_per_nucleon(ion, eps, log_e), log_e, values))

    def __repr__(self) -> str:
        """Name the elements; the numbers are identified by the provenance's digest."""
        return f"ElementTable(Z={sorted(self._rows)})"


@dataclass(frozen=True)
class TabulatedModel:
    """Alpha (1/Gy) and beta (1/Gy^2) from tables, as LEM and MKM codes write them."""

    alpha_table: ElementTable
    beta_table: ElementTable

    def alpha(self, let: float, eps: float, ion: IonSpecies) -> float:
        """Look up alpha."""
        return self.alpha_table(ion, eps)

    def sqrt_beta(self, let: float, eps: float, ion: IonSpecies) -> float:
        """Look up beta and return its root."""
        return math.sqrt(self.beta_table(ion, eps))
