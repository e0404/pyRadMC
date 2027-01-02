r"""What an ion run scores beside dose: a public, extensible list of scorers.

**A scorer is tables, not code in the kernel.** Every quantity here comes from sums over track
segments,

.. math::  C = \sum_i w_i\, q(\mathrm{ion}_i, E_i, \mathrm{tissue}_i),

with the segment's deposited energy or its path length as the weight :math:`w_i`. Such a sum is a
:class:`Channel`. A :class:`Quantity` is a channel per gram, or the ratio of a channel to the dose
or to another channel. The engines tabulate :math:`q` once per ion, energy and tissue; the
transport kernel adds up numbered columns and does not know what they mean.

Channels are linear in the beam weights, so an influence matrix stores them, and a plan's
quantities are ratios of the weighted sums. Whatever is not linear (an RBE-weighted dose, a
survival) is computed from the finished maps.

**To add a quantity,** use :class:`TabulatedScorer`, or write a class with the two methods of
:class:`IonScorer`. Dose and its error are always scored, and no scorer changes them.

**Path weighting is done in the table.** A segment's mean loss is stopping power times path, so
:math:`q/S` weighted with the energy has the same expectation as :math:`q` weighted with the path,
and a track that stops in place gets the integral over its rest. The price is the
straggling of the single loss, which adds a little noise and no bias.

**Stated approximations.** Recoils and fragments that are not transported are scored
as stopping ions of one kind, :attr:`~pyradmc.data.ions.tables.IonTables.recoil` (alphas by
default). LET of protons does not see them; a quantity over all particles does. A segment
has one energy, that of its middle. Knock-on electrons belong to the ion's segment.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Literal, NamedTuple, Protocol

import numpy as np
import numpy.typing as npt

from pyradmc.data.ions.biology import BiologicalModel, ElementTable
from pyradmc.data.ions.lineal import LinealEnergyTable
from pyradmc.data.ions.species import NEUTRON, PROTON, IonSpecies
from pyradmc.data.ions.tables import IonTables, running_mean
from pyradmc.physics.ion import ion_grid_node

__all__ = [
    "RECOIL",
    "Channel",
    "IonScorer",
    "LETd",
    "LETt",
    "LinealEnergySpectrum",
    "LinearQuadratic",
    "Quantity",
    "ScoreTable",
    "TabulatedScorer",
    "TrackPoint",
    "build_score_table",
    "describe",
    "tissue_rows",
]

FloatArray = npt.NDArray[np.float64]

Weight = Literal["energy", "path"]
"""A segment's weight: its deposited energy (MeV) or its path length (g/cm^2)."""

Particles = Literal["all", "source"] | tuple[str, ...]
"""Which particles count: all; the source's species in every generation (protons, for a neutron
source); or species by name, where :data:`RECOIL` stands for what is not transported."""

RECOIL = "recoil"

_LARGEST = 16.0
"""Bound of a scaled channel value. With it the engine's limit on the energy per beamlet keeps
the int64 sums from overflowing, whatever the units of a channel."""


class TrackPoint(NamedTuple):
    """Where on a track a channel's value is asked for."""

    ion: IonSpecies
    eps: float
    """Equivalent proton energy, MeV (:class:`~pyradmc.data.ions.species.IonSpecies`)."""
    let: float
    """Unrestricted LET in unit-density water, keV/um."""
    tissue: int
    """Index from the engine's ``tissue`` map; 0 without one."""


@dataclass(frozen=True)
class Channel:
    """One sum over track segments; see the module docstring."""

    name: str
    value: Callable[[TrackPoint], float]
    weight: Weight = "energy"
    particles: Particles = "all"


@dataclass(frozen=True)
class Quantity:
    """A reported map: ``numerator`` over ``denominator``.

    ``denominator`` is the name of a channel, ``"dose"``, or ``None`` for the numerator per gram
    and source ion. A path-weighted channel per gram is a fluence, in 1/cm^2.
    """

    name: str
    numerator: str
    denominator: str | None = "dose"


class IonScorer(Protocol):
    """What the engines ask of a scorer. Give it a ``repr``: it goes into the provenance."""

    def channels(self) -> Sequence[Channel]:
        """Return the sums to accumulate. Names are unique within an engine."""

    def quantities(self) -> Sequence[Quantity]:
        """Return the maps to report from them."""


@dataclass(frozen=True)
class LETd:
    """Dose-averaged LET, keV/um in unit-density water, from the stopping power.

    Over protons of every generation by default for a proton beam, the package's definition
    (docs/proton-prototype.md, "Decisions").
    """

    particles: Particles = "source"
    name: str = "let_d"

    def channels(self) -> Sequence[Channel]:
        """LET times energy, and the energy of the particles that count."""
        return (
            Channel(f"{self.name}_sum", _let, "energy", self.particles),
            Channel(f"{self.name}_norm", _one, "energy", self.particles),
        )

    def quantities(self) -> Sequence[Quantity]:
        """Their ratio."""
        return (Quantity(self.name, f"{self.name}_sum", f"{self.name}_norm"),)


@dataclass(frozen=True)
class LETt:
    """Track-averaged LET, keV/um in unit-density water: the mean over path length."""

    particles: Particles = "source"
    name: str = "let_t"

    def channels(self) -> Sequence[Channel]:
        """LET times path, and the path of the particles that count."""
        return (
            Channel(f"{self.name}_sum", _let, "path", self.particles),
            Channel(f"{self.name}_norm", _one, "path", self.particles),
        )

    def quantities(self) -> Sequence[Quantity]:
        """Their ratio."""
        return (Quantity(self.name, f"{self.name}_sum", f"{self.name}_norm"),)


@dataclass(frozen=True)
class LinearQuadratic:
    r"""Dose-averaged alpha and sqrt(beta) over all particles, both in 1/Gy.

    The mixing rule of Zaider and Rossi, Radiat. Res. 83 (1980) 732, doi:10.2307/3575352.

    Parameters
    ----------
    models
        A model, or one per tissue index of the engine's ``tissue`` map.
    prefix
        Put before ``alpha`` and ``sqrt_beta``, to score several models in one run.
    """

    models: BiologicalModel | Sequence[BiologicalModel]
    prefix: str = ""

    def _model(self, tissue: int) -> BiologicalModel:
        if not isinstance(self.models, Sequence):
            return self.models
        if tissue >= len(self.models):
            raise ValueError(f"no biological model for tissue {tissue}: got {len(self.models)}")
        return self.models[tissue]

    def channels(self) -> Sequence[Channel]:
        """Alpha and sqrt(beta), weighted with the energy."""
        return (
            Channel(f"{self.prefix}alpha_sum",
                    lambda p: self._model(p.tissue).alpha(p.let, p.eps, p.ion)),
            Channel(f"{self.prefix}sqrt_beta_sum",
                    lambda p: self._model(p.tissue).sqrt_beta(p.let, p.eps, p.ion)),
        )  # fmt: skip

    def quantities(self) -> Sequence[Quantity]:
        """Return both over the dose."""
        names = (f"{self.prefix}alpha", f"{self.prefix}sqrt_beta")
        return tuple(Quantity(name, f"{name}_sum") for name in names)


@dataclass(frozen=True)
class TabulatedScorer:
    """Any quantity tabulated by element and energy: z*, cluster dose, a quality factor.

    Parameters
    ----------
    name
        Name of the map.
    table
        Values by charge number and energy per nucleon.
    weight
        ``"energy"`` for what is defined per dose (a dose-mean specific energy), ``"path"``
        for what is defined per track length (ionization clusters per g/cm^2).
    particles
        Which particles count.
    average
        ``True`` for the mean over the weight of the particles that count, ``False`` for the sum
        per gram and source ion.
    """

    name: str
    table: ElementTable
    weight: Weight = "energy"
    particles: Particles = "all"
    average: bool = True

    def channels(self) -> Sequence[Channel]:
        """Return the weighted value, and for an average its weight."""
        total = Channel(
            f"{self.name}_sum", lambda p: self.table(p.ion, p.eps), self.weight, self.particles
        )
        if self._norm() in (None, "dose"):
            return (total,)
        return total, Channel(f"{self.name}_norm", _one, self.weight, self.particles)

    def quantities(self) -> Sequence[Quantity]:
        """Return the mean or the sum."""
        return (Quantity(self.name, f"{self.name}_sum", self._norm()),)

    def _norm(self) -> str | None:
        if not self.average:
            return None
        whole = self.weight == "energy" and self.particles == "all"
        return "dose" if whole else f"{self.name}_norm"


@dataclass(frozen=True)
class LinealEnergySpectrum:
    """The dose spectrum d(y) of the mixed field: a map per bin, the share of the dose in it.

    One channel per bin. In a run each costs as much as any other, so apply it to a spectrum
    that was kept (:mod:`pyradmc.scoring.ion_spectrum`) or use few bins. A model that needs only
    means over y is cheaper with :meth:`~pyradmc.data.ions.lineal.LinealEnergyTable.mean`.
    """

    table: LinealEnergyTable
    prefix: str = "y"

    @property
    def names(self) -> tuple[str, ...]:
        """Names of the maps, in the order of the table's bins."""
        return tuple(f"{self.prefix}_{b}" for b in range(self.table.y.size))

    def channels(self) -> Sequence[Channel]:
        """Return the share of each bin, weighted with the energy."""
        shares = lru_cache(maxsize=None)(lambda p: self.table(p.ion, p.eps))

        def share(b: int) -> Callable[[TrackPoint], float]:
            return lambda p: float(shares(p)[b])

        return tuple(Channel(f"{name}_sum", share(b)) for b, name in enumerate(self.names))

    def quantities(self) -> Sequence[Quantity]:
        """Return them over the dose."""
        return tuple(Quantity(name, f"{name}_sum") for name in self.names)


def describe(scorer: IonScorer) -> str:
    """Return a scorer's ``repr`` for the provenance, or its type's name if it has none."""
    plain = type(scorer).__repr__ is object.__repr__
    return type(scorer).__qualname__ if plain else repr(scorer)


def _let(point: TrackPoint) -> float:
    return point.let


def _one(point: TrackPoint) -> float:
    return 1.0


@dataclass(frozen=True, eq=False)
class ScoreTable:
    """Scorers tabulated for one source species: what the engines read.

    ``values`` holds ``(row, node, 2 * channel + end)`` on the node grid of the ion tables, with
    ``end`` 1 for a track that stops in place and 0 for a step. Row ``(tissue *
    n_materials + material) * (n_species + 1) + species``; the last species is the recoil.
    """

    channels: tuple[Channel, ...]
    quantities: tuple[Quantity, ...]
    values: FloatArray
    numerator: tuple[int, ...]
    """Channel of each quantity's numerator."""
    denominator: tuple[int, ...]
    """Channel of each quantity's denominator, :attr:`DOSE` or :attr:`NOTHING`."""
    log_eps_min: float
    inv_dlog: float
    digest: str
    """Hash of channels, quantities and values: two runs with the same one scored the same."""
    constant: FloatArray = field(init=False)
    """Value of a channel wherever the source's ion has only one, else 0. The kernel files
    the difference to it, which is zero for most deposits and then costs nothing."""
    scale: FloatArray = field(init=False)
    """Power of two that brings a channel's differences within +-16."""

    DOSE = -1
    NOTHING = -2

    own_rows: npt.NDArray[np.int64] = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    """Rows of the source's species, for :attr:`constant`."""

    def __post_init__(self) -> None:
        """Find the constants and scales."""
        n = len(self.channels)
        constant, scale = np.zeros(n), np.ones(n)
        for c in range(n):
            own = self.values[self.own_rows][:, :, 2 * c : 2 * c + 2]
            if own.size and np.ptp(own) <= 1.0e-12 * np.abs(own).max():
                constant[c] = own.flat[0]
            top = float(np.abs(self._difference(c, constant[c])).max(initial=0.0))
            if top > 0.0:
                scale[c] = 2.0 ** math.ceil(math.log2(top / _LARGEST))
        object.__setattr__(self, "constant", constant)
        object.__setattr__(self, "scale", scale)

    def _difference(self, channel: int, constant: float) -> FloatArray:
        off = self.values[:, :, 2 * channel : 2 * channel + 2] - constant
        off[np.abs(off) <= 1.0e-12 * abs(constant)] = 0.0  # rounding of the running mean
        return np.asarray(off)

    def scaled(self) -> npt.NDArray[np.float32]:
        """Return ``(values - constant) / scale``, the kernel's copy."""
        out = np.zeros(self.values.shape, dtype=np.float32)
        for c in range(len(self.channels)):
            out[:, :, 2 * c : 2 * c + 2] = self._difference(c, self.constant[c]) / self.scale[c]
        return out

    def at(self, row: int, eps: float, end: bool) -> FloatArray:
        """All channels at one point, interpolated as the kernel does: linear in ``ln eps``."""
        i, w = ion_grid_node(
            max(eps, 1.0e-6), self.log_eps_min, self.inv_dlog, self.values.shape[1]
        )
        a, b = self.values[row, i, int(end) :: 2], self.values[row, i + 1, int(end) :: 2]
        return np.asarray(a + (b - a) * w)


def _counts(particles: Particles, name: str, own: str, known: set[str]) -> bool:
    if particles == "all":
        return True
    if particles == "source":
        return name == own
    unknown = set(particles) - known
    if unknown:
        raise ValueError(f"unknown particles {sorted(unknown)}: the tables have {sorted(known)}")
    return name in particles


def _collect(
    scorers: Sequence[IonScorer],
) -> tuple[tuple[Channel, ...], tuple[Quantity, ...]]:
    """Gather the scorers' channels and quantities, and check that they fit together."""
    channels = tuple(c for s in scorers for c in s.channels())
    quantities = tuple(q for s in scorers for q in s.quantities())
    for kind, names in (
        ("channel", ["dose", *(c.name for c in channels)]),
        ("quantity", ["dose", *(q.name for q in quantities)]),
    ):
        twice = sorted({n for n in names if names.count(n) > 1})
        if twice:
            raise ValueError(f"two scorers use the {kind} name {', '.join(twice)}")
    known = {c.name for c in channels}
    for q in quantities:
        for name in (q.numerator, q.denominator):
            if name not in known and (name is q.numerator or name not in (None, "dose")):
                raise ValueError(f"{q.name} refers to an unknown channel {name}")
    for c in channels:
        if c.weight not in ("energy", "path"):
            raise ValueError(f"{c.name}: weight must be 'energy' or 'path', got {c.weight!r}")
    return channels, quantities


def build_score_table(
    scorers: Sequence[IonScorer], tables: IonTables, source: IonSpecies, n_tissues: int = 1
) -> ScoreTable:
    """Tabulate ``scorers`` on the grid of ``tables`` for a source of species ``source``."""
    channels, quantities = _collect(scorers)
    own = PROTON.name if source == NEUTRON else source.name
    # The recoil may be of a transported kind; it is still not one of the source's ions.
    ions = [(ion.name, ion) for ion in tables.species] + [(RECOIL, tables.recoil)]
    known = {name for name, _ in ions}
    eps, skip = tables.track_eps, tables.track_eps.size - tables.n_nodes
    n_kinds, n_mat = len(ions), tables.n_materials
    values = np.zeros((n_tissues * n_mat * n_kinds, tables.n_nodes, 2 * len(channels)))
    for c, channel in enumerate(channels):
        for s, (name, ion) in enumerate(ions):
            if not _counts(channel.particles, name, own, known):
                continue
            for tissue in range(n_tissues):
                let = tables.track_let[s]
                points = (
                    TrackPoint(ion, float(e), float(v), tissue)
                    for e, v in zip(eps, let, strict=True)
                )
                q = np.array([channel.value(p) for p in points], dtype=np.float64)
                if not np.all(np.isfinite(q)):
                    raise ValueError(f"{channel.name} is not finite for {name}")
                for m in tables.materials:
                    row = (tissue * n_mat + m) * n_kinds + s
                    here = q if channel.weight == "energy" else q / tables.track_stop[s, m]
                    values[row, :, 2 * c] = here[skip:]
                    values[row, :, 2 * c + 1] = running_mean(eps, here)[skip:]
    index = {channel.name: c for c, channel in enumerate(channels)}
    special = {"dose": ScoreTable.DOSE, None: ScoreTable.NOTHING}
    names = [name for name, _ in ions]
    own_rows = [
        (t * n_mat + m) * n_kinds + names.index(own)
        for t in range(n_tissues) for m in tables.materials if own in names
    ]  # fmt: skip
    digest = hashlib.sha256(repr(([(c.name, c.weight) for c in channels], quantities)).encode())
    digest.update(np.ascontiguousarray(values).tobytes())
    return ScoreTable(
        channels=channels,
        quantities=quantities,
        values=values,
        numerator=tuple(index[q.numerator] for q in quantities),
        denominator=tuple(
            special[q.denominator] if q.denominator in special else index[str(q.denominator)]
            for q in quantities
        ),
        log_eps_min=tables.log_eps_min,
        inv_dlog=tables.inv_dlog,
        digest=digest.hexdigest()[:16],
        own_rows=np.array(own_rows, dtype=np.int64),
    )


def tissue_rows(
    tissue: npt.ArrayLike | None, shape: tuple[int, ...]
) -> tuple[npt.NDArray[np.int32] | None, int]:
    """Check an engine's ``tissue`` map; return it and the number of tissues."""
    if tissue is None:
        return None, 1
    t = np.asarray(tissue)
    if t.shape != tuple(shape) or not np.issubdtype(t.dtype, np.integer):
        raise ValueError(f"tissue must be an integer map of the grid's shape {shape}")
    if t.min() < 0 or t.max() > 255:
        raise ValueError("tissue indices must lie in 0..255")
    return t.astype(np.int32), int(t.max()) + 1
