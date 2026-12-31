r"""Flattened ion tables: everything a transport step looks up, in one array.

One row per ``(species, material)``, nodes on a logarithmic grid of the equivalent proton
energy, and the quantities of :data:`COLUMNS` contiguous at each node, so that a step's
dozen lookups share one grid search and one stretch of memory.

The ``*_end`` columns are averages over the rest of a stopping track,
:math:`\bar q(\epsilon) = \epsilon^{-1} \int_0^\epsilon q\,d\epsilon'`: the energy-weighted
mean of a quantity for a particle deposited where it stands. A track end or a short-range
fragment then carries its right LET without being stepped.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
import numpy.typing as npt

from pyradmc.data.ions.nuclear import elastic_shape, nuclear_mass_mev
from pyradmc.data.ions.source import IonDataSource
from pyradmc.data.ions.species import ALPHA, DEUTERON, NEUTRON, PROTON, IonSpecies
from pyradmc.data.materials import MATERIALS, STANDARD_ATOMIC_WEIGHT, WATER

__all__ = [
    "COLUMNS",
    "DEFAULT_SPECIES",
    "NEUTRON_CUT_MEV",
    "BiologicalModel",
    "IonTables",
    "WedenbergModel",
    "build_ion_tables",
]

COLUMNS: tuple[str, ...] = (
    "stop",  # electronic stopping power, MeV cm^2/g
    "range",  # CSDA range, g/cm^2
    "strag2",  # energy-loss variance, MeV^2 cm^2/g
    "strag3",  # third cumulant, MeV^3 cm^2/g
    "soft",  # condensed scattering power, rad^2 cm^2/g
    "sig_hard",  # discrete Coulomb events, cm^2/g
    "sig_h",  # elastic on hydrogen, cm^2/g
    "sig_el",  # elastic on nuclei, cm^2/g
    "sig_in",  # inelastic, cm^2/g
    "hard_lo",  # theta_c^2 + chi_a^2
    "hard_hi",  # theta_m^2 + chi_a^2
    "chi_a2",  # screening angle squared
    "let",  # stopping power of unit-density water, keV/um
    "alpha",  # 1/Gy
    "sqrt_beta",  # 1/Gy
    "let_end",
    "alpha_end",
    "sqrt_beta_end",
)
"""Quantity stored at each index of the last axis of :attr:`IonTables.values`."""

DEFAULT_SPECIES: tuple[IonSpecies, ...] = (PROTON, DEUTERON, ALPHA)
"""Transported species of a proton run."""

_EPS_MIN = 0.05
_NODES_PER_LOG = 100
_NUCLEAR_NODES = 24
_NUCLEAR_EPS_MIN = 5.0
_QUANTILES = 128
_NEUTRON_NODES = 64

NEUTRON_CUT_MEV: float = 0.5
"""Lower end of the neutron tables, where a neutron stops: its energy is deposited there."""

_PROJECTILES = (PROTON, NEUTRON)
"""Whose reactions the emission tables hold, in the order of their row blocks."""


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


@dataclass(frozen=True, eq=False)
class IonTables:
    """Host copy of the flattened ion data (float64); the Warp engine uploads float32.

    ``emit_*`` hold the inelastic products. Row ``(projectile * n_materials + material) *
    n_channels + channel``, projectile 0 a proton and 1 a neutron, of ``emit_x`` is the
    inverse CDF of ``x = T_out / T_in`` on equal probability steps, and ``emit_slope`` the
    slope ``a`` of ``exp(a cos theta)`` at the same quantile. ``emit_species`` indexes
    ``species``; one past its end is a neutron, always the last channel.

    ``neutron_sigma[material, node]`` holds a neutron's cross-sections on hydrogen, elastic on
    nuclei and inelastic, cm^2/g, on a logarithmic grid of its energy. Row ``material`` of
    ``elastic_shape`` is :func:`~pyradmc.data.ions.nuclear.elastic_shape`.
    """

    species: tuple[IonSpecies, ...]
    n_materials: int
    e_max: float
    log_eps_min: float
    inv_dlog: float
    values: npt.NDArray[np.float64]
    mass_ratio: npt.NDArray[np.float64]
    emit_species: npt.NDArray[np.int32]
    emit_log_min: float
    emit_inv_dlog: float
    emit_yield: npt.NDArray[np.float64]
    emit_x: npt.NDArray[np.float64]
    emit_slope: npt.NDArray[np.float64]
    emit_local: npt.NDArray[np.float64]
    elastic_shape: npt.NDArray[np.float64]
    recoil_mass: npt.NDArray[np.float64]
    neutron_log_min: float
    neutron_inv_dlog: float
    neutron_sigma: npt.NDArray[np.float64]
    materials: tuple[int, ...]
    """Material indices whose rows are filled; the other rows are zero."""
    provenance: str
    biology: str | None
    """The biological model behind alpha and sqrt(beta); ``None`` without one."""

    @property
    def n_nodes(self) -> int:
        """Energy nodes of :attr:`values`."""
        return int(self.values.shape[1])

    @property
    def n_channels(self) -> int:
        """Products of an inelastic event that are followed."""
        return int(self.emit_species.size)

    @property
    def proton(self) -> int:
        """Row block of the proton; 0 without one, when nothing makes neutrons either."""
        return self.species.index(PROTON) if PROTON in self.species else 0

    def index(self, ion: IonSpecies) -> int:
        """Row block of a species; a neutron, which has none, is one past the last."""
        if ion == NEUTRON and PROTON in self.species:
            return len(self.species)
        if ion not in self.species:
            raise ValueError(f"{ion.name} is not among the tables' species")
        return self.species.index(ion)

    def require_materials(self, material: npt.NDArray[np.integer[Any]]) -> None:
        """Raise unless every material index of a grid has rows here.

        An ion in a material without them has zero range, so it would stop at once.
        """
        missing = sorted({int(m) for m in np.unique(material)} - set(self.materials))
        if missing:
            names = [MATERIALS[m].name if 0 <= m < len(MATERIALS) else str(m) for m in missing]
            raise ValueError(
                f"the ion tables have no rows for {', '.join(names)}, which the grid contains: "
                "add them to build_ion_tables(materials=...)"
            )

    def column(self, ion: IonSpecies, material: int, eps: float, name: str) -> float:
        """Interpolate one quantity, as the kernels do: linear in ``ln eps``."""
        if eps > self.e_max * (1.0 + 1.0e-5):
            raise ValueError(f"{eps} MeV is above the tables' {self.e_max} MeV")
        if ion == NEUTRON:
            raise ValueError("a neutron has no row in the ion tables; see neutron_sigma")
        row = self.index(ion) * self.n_materials + material
        nodes = self.log_eps_min + np.arange(self.n_nodes) / self.inv_dlog
        return float(np.interp(math.log(eps), nodes, self.values[row, :, COLUMNS.index(name)]))


def describe(model: object) -> str:
    """Return a model's ``repr`` for the provenance, or its type's name if it has none."""
    plain = type(model).__repr__ is object.__repr__
    return type(model).__qualname__ if plain else repr(model)


def _running_mean(eps: npt.NDArray[np.float64], q: npt.NDArray[np.float64]) -> npt.NDArray:  # type: ignore[type-arg]
    """``(1/eps) int_0^eps q``, holding ``q`` below the first node."""
    steps = 0.5 * (q[1:] + q[:-1]) * np.diff(eps)
    return np.asarray(np.concatenate(([q[0] * eps[0]], q[0] * eps[0] + np.cumsum(steps))) / eps)


def _invert_langevin(cosine: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Slope ``a`` with ``coth a - 1/a = cosine``; isotropic for backward means."""
    a = np.geomspace(1.0e-3, 200.0, 4000)
    return np.asarray(np.interp(np.clip(cosine, 0.0, 0.995), 1.0 / np.tanh(a) - 1.0 / a, a))


def build_ion_tables(
    source: IonDataSource,
    e_max: float,
    species: Sequence[IonSpecies] = DEFAULT_SPECIES,
    materials: Sequence[int] | None = None,
    biology: BiologicalModel | None = None,
) -> IonTables:
    """Flatten ``source`` for ``species``, up to ``e_max`` MeV equivalent proton energy.

    ``materials`` limits the rows that are filled (a run's present media); the others
    stay zero, and the engines refuse a grid that contains them. Without a ``biology``
    alpha and sqrt(beta) are not scored.
    """
    if e_max > source.energy_max:
        raise ValueError(f"{e_max} MeV is above the source's {source.energy_max} MeV")
    ions = tuple(species)
    if NEUTRON in ions:
        raise ValueError("a neutron is not an ion of the tables; it is followed with protons")
    n_mat = source.n_materials
    present = range(n_mat) if materials is None else sorted(set(materials))
    # The integration grid reaches 1 keV; the tables keep its nodes from _EPS_MIN up.
    skip = math.ceil(math.log(_EPS_MIN / 1.0e-3) * _NODES_PER_LOG)
    n_all = skip + math.ceil(math.log(e_max / _EPS_MIN) * _NODES_PER_LOG) + 2
    eps = _EPS_MIN * np.exp((np.arange(n_all) - skip) / _NODES_PER_LOG)
    values = np.zeros((len(ions) * n_mat, n_all - skip, len(COLUMNS)))
    c = {name: k for k, name in enumerate(COLUMNS)}

    for s, ion in enumerate(ions):
        let = np.array([0.1 * source.stopping_power(float(e), WATER, ion) for e in eps])
        tracks = {"let": let, "alpha": np.zeros(n_all), "sqrt_beta": np.zeros(n_all)}
        if biology is not None:
            for name, f in (("alpha", biology.alpha), ("sqrt_beta", biology.sqrt_beta)):
                tracks[name] = np.array(
                    [f(float(q), float(e), ion) for q, e in zip(let, eps, strict=True)]
                )
        for m in present:
            block = values[s * n_mat + m]
            stop = np.array([source.stopping_power(float(e), m, ion) for e in eps])
            inverse = ion.mass_ratio / stop
            csda = np.concatenate(([0.0], np.cumsum(0.5 * (inverse[1:] + inverse[:-1])
                                                    * np.diff(eps))))  # fmt: skip
            csda += 2.0 * eps[0] * inverse[0]  # S ~ sqrt(eps) below the grid
            block[:, c["stop"]], block[:, c["range"]] = stop[skip:], csda[skip:]
            for name, q in tracks.items():
                block[:, c[name]] = q[skip:]
                block[:, c[name + "_end"]] = _running_mean(eps, q)[skip:]
            for k, e in enumerate(eps[skip:]):
                e = float(e)
                split = source.coulomb_scattering(e, m, ion, float(csda[skip + k]))
                sigma = source.nuclear_cross_sections(e, m, ion)
                block[k, c["strag2"]], block[k, c["strag3"]] = source.straggling_moments(e, m, ion)
                block[k, c["soft"]] = split.soft_power
                block[k, c["sig_hard"]] = split.hard_cross_section
                block[k, c["hard_lo"]], block[k, c["hard_hi"]] = split.lower, split.upper
                block[k, c["chi_a2"]] = split.chi_a2
                block[k, c["sig_h"]] = sigma.hydrogen_elastic
                block[k, c["sig_el"]] = sigma.nucleus_elastic
                block[k, c["sig_in"]] = sigma.inelastic

    emit = _emission_tables(source, ions, present, n_mat, e_max)
    shape, mass = _elastic_targets(n_mat)
    return IonTables(
        species=ions,
        n_materials=n_mat,
        e_max=e_max,
        log_eps_min=math.log(_EPS_MIN),
        inv_dlog=float(_NODES_PER_LOG),
        values=values,
        mass_ratio=np.array([ion.mass_ratio for ion in ions]),
        elastic_shape=shape,
        recoil_mass=mass,
        **_neutron_tables(source, present, n_mat, e_max),
        materials=tuple(present),
        provenance=source.provenance,
        biology=None if biology is None else describe(biology),
        **emit,
    )


def _elastic_targets(n_mat: int) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Momentum-transfer shape and recoil mass per material, weighted by nuclei.

    Stated approximation: a mixture's elastic target is its mean nucleus (hydrogen
    apart), not a drawn one.
    """
    shape, mass = np.zeros((n_mat, 3)), np.zeros(n_mat)
    for m in range(n_mat):
        heavy = [(w, STANDARD_ATOMIC_WEIGHT[z]) for z, w in MATERIALS[m].composition if z > 1]
        a = sum(w for w, _ in heavy) / sum(w / a_i for w, a_i in heavy)
        shape[m], mass[m] = elastic_shape(a), nuclear_mass_mev(a)
    return shape, mass


def _neutron_tables(
    source: IonDataSource, present: Sequence[int], n_mat: int, e_max: float
) -> dict[str, Any]:
    """Neutron cross-sections per material from the cut up to ``e_max``."""
    energies = np.geomspace(NEUTRON_CUT_MEV, max(e_max, 2.0 * NEUTRON_CUT_MEV), _NEUTRON_NODES)
    sigma = np.zeros((n_mat, _NEUTRON_NODES, 3))
    for m in present:
        for k, energy in enumerate(energies):
            eps = float(energy) / NEUTRON.mass_ratio
            sigma[m, k] = source.nuclear_cross_sections(eps, m, NEUTRON)
    return {
        "neutron_log_min": math.log(NEUTRON_CUT_MEV),
        "neutron_inv_dlog": (_NEUTRON_NODES - 1) / math.log(float(energies[-1] / energies[0])),
        "neutron_sigma": sigma,
    }


def _emission_tables(
    source: IonDataSource, ions: tuple[IonSpecies, ...], present: Sequence[int],
    n_mat: int, e_max: float,
) -> dict[str, Any]:  # fmt: skip
    """Mix the elements' emission histograms by reaction rate and invert them.

    A charged product that is not among the transported ``ions`` stays at the event: its
    energy joins the local fraction. The neutron channel comes last, so that switching it off
    leaves the random numbers of the charged products alone.
    """
    model = source.inelastic_model
    channels = [p for p in model.products if p in ions]
    channels += [p for p in model.products if p == NEUTRON]
    n_ch = max(1, len(channels))
    energies = np.geomspace(_NUCLEAR_EPS_MIN, max(e_max, 2.0 * _NUCLEAR_EPS_MIN), _NUCLEAR_NODES)
    x_mid = 0.5 * (model.x_edges[1:] + model.x_edges[:-1])
    u = np.linspace(0.0, 1.0, _QUANTILES + 1)
    n_rows = len(_PROJECTILES) * n_mat
    yields = np.zeros((n_rows * n_ch, _NUCLEAR_NODES))
    quantile = np.zeros((n_rows * n_ch, _NUCLEAR_NODES, _QUANTILES + 1))
    slopes = np.zeros_like(quantile)
    local = np.zeros((n_rows, _NUCLEAR_NODES))
    blocks = [(p * n_mat, m, beam) for p, beam in enumerate(_PROJECTILES) for m in present]
    for block, m, beam in blocks if PROTON in ions else ():
        targets = [
            (z, round(STANDARD_ATOMIC_WEIGHT[z]), w / STANDARD_ATOMIC_WEIGHT[z])
            for z, w in MATERIALS[m].composition
            if z > 1 and w > 1.0e-3
        ]
        for k, energy in enumerate(energies):
            e = float(energy)
            rate = np.array([n * _reaction_weight(z, a, e) for z, a, n in targets])
            rate /= rate.sum()
            for product in model.products:
                parts = [model.emission(product, e, z, a, beam) for z, a, _ in targets]
                total = sum(r * h for r, (h, _) in zip(rate, parts, strict=True))
                turned = sum(r * h * c for r, (h, c) in zip(rate, parts, strict=True))
                count = float(np.sum(total))
                if product not in channels:
                    local[block + m, k] += float(np.sum(total * x_mid))
                    continue
                row = (block + m) * n_ch + channels.index(product)
                yields[row, k] = count
                if count <= 0.0:
                    continue
                # A vanishing slope keeps the CDF strictly increasing for the inversion.
                cdf = np.concatenate(([0.0], np.cumsum(total + 1.0e-12 * count)))
                quantile[row, k] = np.interp(u, cdf / cdf[-1], model.x_edges)
                cosine = np.divide(turned, total, out=np.zeros_like(x_mid), where=total > 0.0)
                slopes[row, k] = np.interp(quantile[row, k], x_mid, _invert_langevin(cosine))
            local[block + m, k] += sum(
                float(r) * model.local_fraction(e, z, a, beam)
                for r, (z, a, _) in zip(rate, targets, strict=True)
            )
    return {
        "emit_species": np.array(
            [len(ions) if p == NEUTRON else ions.index(p) for p in channels] or [0], dtype=np.int32
        ),
        "emit_log_min": math.log(float(energies[0])),
        "emit_inv_dlog": (_NUCLEAR_NODES - 1) / math.log(float(energies[-1] / energies[0])),
        "emit_yield": yields,
        "emit_x": quantile,
        "emit_slope": slopes,
        "emit_local": local,
    }


def _reaction_weight(z: int, a: int, energy: float) -> float:
    """Relative reaction rate of an element, geometric (``A^{2/3}``)."""
    return float(a ** (2.0 / 3.0))
