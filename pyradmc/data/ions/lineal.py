r"""Lineal-energy spectra of single ions: what turns a voxel's energy spectrum into its d(y).

A table holds the dose spectrum :math:`d(y)` of one ion at one energy, in a site of one shape and
size, as shares of the dose per bin of y. The spectrum of a mixed field is the mean of these over
the deposits, and so is the mean of any function of y. Microdosimetric models take one of two
routes, which give the same numbers:

- a function of y, averaged beforehand: :meth:`LinealEnergyTable.mean` gives an
  :class:`~pyradmc.data.ions.biology.ElementTable` for the scorers that take one;
- the voxel's own spectrum: :class:`pyradmc.scoring.ions.LinealEnergySpectrum`.

**File.** Text, one line per element and energy::

    # pyradmc-spectra: {"quantity": "y", "unit": "keV/um", "edges": [...], "site": "...", "source": "..."}
    Z,energy_MeV_u,d1,d2,...
    1,0.1,0.0,0.0123,...

The first line is JSON; ``edges`` has one value more than there are bins, and ``site`` and
``source`` are free text. Energies are per nucleon. ``d1, d2, ...`` are the shares of the dose,
not densities, and sum to one on every line, so that a wrong column or a cut file shows.
"""  # noqa: E501 - the file's first line is shown as it is

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import numpy as np
import numpy.typing as npt

from pyradmc.data.ions.biology import ElementTable, log_energy_per_nucleon
from pyradmc.data.ions.species import IonSpecies

__all__ = ["LinealEnergyTable", "read_lineal_energy", "write_lineal_energy"]

FloatArray = npt.NDArray[np.float64]

_HEAD = "# pyradmc-spectra:"

_NORM_TOLERANCE = 1.0e-2
"""How far the shares of a line may be from one before the table is refused; for rounded files."""


class LinealEnergyTable:
    """Dose spectra d(y) by element and energy per nucleon.

    Called with an ion and its equivalent proton energy it returns the shares of the dose per
    bin. Between energies they are interpolated linearly in the logarithm of the energy, which
    means that every mean over y is, too: give energies densely enough for that. Below the
    first energy a row is held, a stated approximation; above the last it raises. Isotopes
    share their element's row (:class:`~pyradmc.data.ions.biology.ElementTable`).

    Parameters
    ----------
    edges
        Edges of the bins in y, keV/um, increasing from above 0.
    rows
        ``{z: (energies, shares)}``: energies in MeV per nucleon, increasing, and
        ``(energy, bin)`` shares of the dose, which are normalized if they are off by rounding.
    site, source
        What the spectra are for and where they come from; for the provenance.
    """

    def __init__(
        self,
        edges: npt.ArrayLike,
        rows: Mapping[int, tuple[npt.ArrayLike, npt.ArrayLike]],
        site: str = "",
        source: str = "",
    ) -> None:
        self.edges: FloatArray = np.asarray(edges, dtype=np.float64)
        """Edges of the bins, keV/um."""
        if (
            self.edges.ndim != 1
            or self.edges.size < 2
            or not (self.edges[0] > 0.0 and np.all(np.diff(self.edges) > 0.0))
        ):
            raise ValueError("the edges of the bins must increase from above 0")
        self.y: FloatArray = np.sqrt(self.edges[1:] * self.edges[:-1])
        """The value of y that stands for each bin: its geometric centre, keV/um."""
        self.site, self.source = site, source
        self._rows: dict[int, tuple[FloatArray, FloatArray, FloatArray]] = {}
        for z, (energies, shares) in rows.items():
            e, d = np.asarray(energies, dtype=np.float64), np.asarray(shares, dtype=np.float64)
            if e.ndim != 1 or e.size < 2 or d.shape != (e.size, self.y.size):
                raise ValueError(
                    f"Z={z}: needs at least two energies and {self.y.size} bins for each, got "
                    f"{e.shape} energies and {d.shape} shares"
                )
            if not (e[0] > 0.0 and np.all(np.diff(e) > 0.0)):
                raise ValueError(f"Z={z}: energies must increase from above 0")
            if not np.all(d >= 0.0) or not np.all(np.isfinite(d)):
                raise ValueError(f"Z={z}: shares of the dose cannot be negative or not finite")
            total = d.sum(axis=1)
            if np.any(np.abs(total - 1.0) > _NORM_TOLERANCE):
                worst = int(np.abs(total - 1.0).argmax())
                raise ValueError(
                    f"Z={z}: the shares at {e[worst]:g} MeV per nucleon sum to {total[worst]:.4g}"
                )
            off = np.abs(total - 1.0) > 1.0e-12  # leaves a table alone that was written exactly
            d = np.where(off[:, None], d / total[:, None], d)
            self._rows[int(z)] = (e, np.log(e), d)

    @classmethod
    def from_densities(
        cls,
        edges: npt.ArrayLike,
        rows: Mapping[int, tuple[npt.ArrayLike, Sequence[tuple[npt.ArrayLike, npt.ArrayLike]]]],
        site: str = "",
        source: str = "",
    ) -> LinealEnergyTable:
        """Bin spectra given at points: ``{z: (energies, [(y, d(y)), ...])}``, y increasing.

        Each has a grid of its own and any norm. A spectrum with more than 0.1 % of its dose
        outside the bins is refused.
        """
        cuts = np.asarray(edges, dtype=np.float64)
        binned = {}
        for z, (energies, spectra) in rows.items():
            shares = np.empty((len(spectra), cuts.size - 1))
            for k, (y, density) in enumerate(spectra):
                at, d = np.asarray(y, dtype=np.float64), np.asarray(density, dtype=np.float64)
                steps = 0.5 * (d[1:] + d[:-1]) * np.diff(at)
                below = np.concatenate(([0.0], np.cumsum(steps)))
                inside = np.diff(np.interp(cuts, at, below))
                if not inside.sum() > 0.999 * below[-1]:
                    raise ValueError(
                        f"Z={z}, spectrum {k}: {1.0 - inside.sum() / below[-1]:.2%} of the dose "
                        "is outside the bins"
                    )
                shares[k] = inside / inside.sum()
            binned[z] = (energies, shares)
        return cls(cuts, binned, site, source)

    @property
    def elements(self) -> tuple[int, ...]:
        """Charge numbers that have a row."""
        return tuple(sorted(self._rows))

    def row(self, z: int) -> tuple[FloatArray, FloatArray]:
        """Energies per nucleon and ``(energy, bin)`` shares of an element."""
        energies, _, shares = self._rows[z]
        return energies, shares

    def __call__(self, ion: IonSpecies, eps: float) -> FloatArray:
        """Shares of the dose per bin for an ion at equivalent proton energy ``eps``, MeV."""
        if ion.z not in self._rows:
            raise ValueError(f"the table has no row for Z={ion.z} ({ion.name})")
        _, log_e, shares = self._rows[ion.z]
        x = max(log_energy_per_nucleon(ion, eps, log_e), float(log_e[0]))
        i = min(int(np.searchsorted(log_e, x, side="right")) - 1, log_e.size - 2)
        w = min((x - log_e[i]) / (log_e[i + 1] - log_e[i]), 1.0)
        return np.asarray(shares[i] * (1.0 - w) + shares[i + 1] * w)

    def mean(self, function: Callable[[FloatArray], npt.ArrayLike]) -> ElementTable:
        """Dose mean of a function of y, per element and energy.

        ``function`` gets :attr:`y` and returns a value per bin. For a dose-mean specific
        energy, a saturation-corrected one, or the alpha and the saturation of a
        microdosimetric-kinetic model.
        """
        values = np.asarray(function(self.y), dtype=np.float64)
        if values.shape != self.y.shape:
            raise ValueError("the function must return one value per bin")
        return ElementTable({z: (e, d @ values) for z, (e, _, d) in self._rows.items()})

    def __repr__(self) -> str:
        """Name site, source and extent; the numbers are identified by the provenance's digest."""
        return (
            f"LinealEnergyTable(Z={list(self.elements)}, {self.y.size} bins, site={self.site!r}, "
            f"source={self.source!r})"
        )


def write_lineal_energy(path: str | Path, table: LinealEnergyTable) -> None:
    """Write a table to a file; numbers are written in full."""
    meta = {
        "quantity": "y",
        "unit": "keV/um",
        "edges": table.edges.tolist(),
        "site": table.site,
        "source": table.source,
    }
    names = ",".join(f"d{b + 1}" for b in range(table.y.size))
    lines = [f"{_HEAD} {json.dumps(meta)}", f"Z,energy_MeV_u,{names}"]
    for z in table.elements:
        for energy, shares in zip(*table.row(z), strict=True):
            lines.append(",".join([str(z), *(repr(float(v)) for v in (energy, *shares))]))
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def read_lineal_energy(path: str | Path) -> LinealEnergyTable:
    """Read a file of :func:`write_lineal_energy`'s form; lines may come in any order."""
    path = Path(path)
    lines = path.read_text(encoding="utf-8").splitlines()
    if not lines or not lines[0].startswith(_HEAD):
        raise ValueError(f"{path.name} does not start with '{_HEAD} {{...}}'")
    meta = json.loads(lines[0][len(_HEAD) :])
    if (meta.get("quantity"), meta.get("unit")) != ("y", "keV/um"):
        raise ValueError(f"{path.name}: only lineal energy y in keV/um is read")
    edges = meta["edges"]
    found: dict[int, list[list[float]]] = {}
    for number, line in enumerate(lines[2:], start=3):
        if not line.strip():
            continue
        fields = line.split(",")
        try:
            z, values = int(fields[0]), [float(v) for v in fields[1:]]
        except ValueError:
            raise ValueError(f"{path.name}, line {number}: not a row of numbers") from None
        names = lines[1].split(",")
        if len(fields) != len(names):
            raise ValueError(
                f"{path.name}, line {number}: {len(fields)} columns, the header has {len(names)}"
            )
        found.setdefault(z, []).append(values)
    rows = {}
    for z, entries in found.items():
        block = np.array(sorted(entries, key=lambda v: v[0]))
        rows[z] = (block[:, 0], block[:, 1:])
    return LinealEnergyTable(edges, rows, str(meta.get("site", "")), str(meta.get("source", "")))
