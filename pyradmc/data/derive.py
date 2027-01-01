r"""Derive a material from its composition, and keep a changed one consistent.

A named material carries published values. For a composition without them, the quantities
the electron transport needs follow from the elements (:mod:`pyradmc.data.elements`) by the
rules NIST ESTAR applies to a "unique material" (Berger, Coursey, Zucker & Chang,
doi:10.18434/T4NC7P). **Stated approximations**, each named again where it is implemented:

- **Mean excitation energy: additivity** (:func:`additive_mean_excitation_ev`). Reproduces
  ESTAR's own derivation to its printed digit. Against *measured* values it is within 0.5 %
  for the ICRP tissues, and 4 to 5 % off for PMMA, PTFE and calcium fluoride, which is
  about 0.5 % in the collision stopping power at 1 MeV and less above. Give a published
  value where there is one.
- **Density effect: Sternheimer's oscillator model**, fitted to the usual coefficients
  (:func:`fitted_density_effect`). Collision stopping powers from 0.1 to 250 MeV are within
  0.3 % of ESTAR's for compounds and metals; the published coefficients of the registry's
  media reach 0.5 %.
- **Radiative stopping: additive by mass** (:func:`additive_radiative_anchors`), within the
  rounding of ESTAR's tables (0.07 %).

A *named* material with another density or mean excitation energy keeps its published
coefficients, shifted (:func:`shifted_density_effect`).

Photon data are not derived here. They come from the EPICS libraries, by element, when a
table is compiled, so a derived material has no photoelectric or pair anchors and the
analytic source does not answer for it.
"""

from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path

import numpy as np
import numpy.typing as npt

from pyradmc.data.elements import ELEMENTS, NON_METALS, RADIATIVE_ENERGIES_MEV
from pyradmc.data.materials import (
    STANDARD_ATOMIC_WEIGHT,
    MaterialData,
    SternheimerParameters,
    electrons_per_gram_from_composition,
)

__all__ = [
    "GAS_DENSITY_MAX",
    "METAL_FRACTION_MIN",
    "OscillatorDensityEffect",
    "additive_mean_excitation_ev",
    "additive_radiative_anchors",
    "derive_material",
    "fitted_density_effect",
    "mev_from_ev",
    "read_estar_radiative",
    "shifted_density_effect",
]

Composition = tuple[tuple[int, float], ...]
Anchors = tuple[tuple[float, float], ...]

GAS_DENSITY_MAX: float = 0.01
"""Density in g/cm^3 below which a mixture is taken for a gas."""

METAL_FRACTION_MIN: float = 0.95
"""Mass fraction of metallic elements from which a mixture is taken for a metal.

Oxides and salts stay below it (tungsten trioxide 0.79), alloys with a trace of carbon
above."""

_GAS_CONSTITUENT_EV = {1: 19.2, 6: 70.0, 7: 82.0, 8: 97.0, 9: 115.0, 17: 180.0}
_CONDENSED_CONSTITUENT_EV = {1: 19.2, 6: 81.0, 7: 82.0, 8: 106.0, 9: 112.0, 17: 180.0}
_BOUND_FACTOR = 1.13
"""ICRU 37's factor for every other element bound in a compound."""

_PLASMA_ENERGY_EV = 28.816
"""``hbar omega_p`` in eV at one mole of electrons per cm^3."""

_N_LOW_ANCHORS = 3


def _is_gas(density: float) -> bool:
    return density < GAS_DENSITY_MAX


def _is_metal(composition: Composition) -> bool:
    metallic = sum(w for z, w in composition if z not in NON_METALS)
    return metallic >= METAL_FRACTION_MIN * sum(w for _, w in composition)


def _is_conductor(composition: Composition, density: float) -> bool:
    """Whether the density effect has free electrons: in metals and pure solid elements.

    That ESTAR counts solid carbon, phosphorus and sulfur among them follows from its tables.
    """
    return not _is_gas(density) and (len(composition) == 1 or _is_metal(composition))


def _moles_of_electrons(composition: Composition) -> float:
    return sum(w * z / STANDARD_ATOMIC_WEIGHT[z] for z, w in composition)


def additive_mean_excitation_ev(composition: Composition, density: float) -> float:
    r"""Mean excitation energy of a mixture or compound in eV, to 0.1 eV.

    .. math:: \ln I = \frac{\sum_i w_i (Z_i/A_i) \ln I_i}{\sum_i w_i (Z_i/A_i)}

    (Bragg additivity; ICRU Report 37 (1984); Seltzer & Berger, Int. J. Appl. Radiat.
    Isot. 33, 1189 (1982), doi:10.1016/0020-708X(82)90244-7). The constituent values
    ``I_i`` depend on how the element is bound. They are ICRU 37's, chosen as follows:

    - a single element, or a metal (:data:`METAL_FRACTION_MIN`): the elemental values;
    - a gas (:data:`GAS_DENSITY_MAX`): H 19.2, C 70, N 82, O 97, F 115, Cl 180;
    - any other mixture: H 19.2, C 81, N 82, O 106, F 112, Cl 180;
    - every other element in a gas or mixture: 1.13 times the elemental value.

    ESTAR gives the same value for 21 compounds and gases that cover every constituent
    (``tests/unit/test_derived_materials.py``).

    **Stated approximation:** chemical binding enters only through these classes.
    """

    def constituent(z: int) -> float:
        elemental = ELEMENTS[z].mean_excitation_ev
        if len(composition) == 1 or _is_metal(composition):
            return elemental
        if _is_gas(density):
            return _GAS_CONSTITUENT_EV.get(z, _BOUND_FACTOR * elemental)
        return _CONDENSED_CONSTITUENT_EV.get(z, _BOUND_FACTOR * elemental)

    weights = [(w * z / STANDARD_ATOMIC_WEIGHT[z], constituent(z)) for z, w in composition]
    mean_log = sum(n * math.log(i) for n, i in weights) / sum(n for n, _ in weights)
    return round(math.exp(mean_log), 1)


class OscillatorDensityEffect:
    r"""Sternheimer's oscillator model of the density-effect correction.

    Each subshell ``i`` with oscillator strength ``f_i`` (its share of the electrons) is an
    oscillator at ``nu_i = rho_St E_i / hbar omega_p``, with ``E_i`` its binding energy:

    .. math::

        \delta(\beta) &= \sum_i f_i \ln\frac{l_i^2 + L^2}{l_i^2} - L^2 (1 - \beta^2),
        \qquad l_i^2 = \nu_i^2 + \tfrac{2}{3} f_i, \\
        \frac{1}{\beta^2} - 1 &= \sum_i \frac{f_i}{\nu_i^2 + L^2},

    with the adjustment factor ``rho_St`` fixed by the mean excitation energy,
    ``ln I = sum_i f_i ln(hbar omega_p l_i)``. The conduction electrons of a metal, or of a
    pure solid element, have ``nu = 0`` and ``l^2 = f``. Without them ``delta`` is zero up
    to the velocity at which the second equation first has a root. Sternheimer, Seltzer &
    Berger, Phys. Rev. B 26, 6067 (1982), doi:10.1103/PhysRevB.26.6067.

    Call it with ``x = log10(p / m c)`` to get ``delta``.
    """

    def __init__(self, composition: Composition, density: float, mean_excitation_ev: float) -> None:
        conductor = _is_conductor(composition, density)
        strengths: list[float] = []
        bindings: list[float] = []
        free = 0.0
        for z, fraction in composition:
            per_atom = fraction / STANDARD_ATOMIC_WEIGHT[z]
            conduction = ELEMENTS[z].conduction_electrons if conductor else 0
            free += conduction * per_atom
            for count, binding in reversed(ELEMENTS[z].shells):  # loosest first
                taken = min(conduction, count)
                conduction -= taken
                if count > taken:
                    strengths.append((count - taken) * per_atom)
                    bindings.append(binding)
        total = sum(strengths) + free
        f = np.array(strengths) / total
        plasma = _PLASMA_ENERGY_EV * math.sqrt(density * total)
        self._conducting = free > 0.0
        f_free = free / total
        target = math.log(mean_excitation_ev / plasma)
        if self._conducting:
            target -= 0.5 * f_free * math.log(f_free)

        # ln I rises with the adjustment factor, from sum f ln(2f/3)/2 at zero.
        low, high = 1.0e-6, 1.0e3
        for _ in range(200):
            factor = math.sqrt(low * high)
            nu_sq = (factor * np.array(bindings) / plasma) ** 2
            if 0.5 * float(f @ np.log(nu_sq + 2.0 / 3.0 * f)) < target:
                low = factor
            else:
                high = factor
        l_sq = nu_sq + 2.0 / 3.0 * f
        if self._conducting:
            f = np.append(f, f_free)
            nu_sq = np.append(nu_sq, 0.0)
            l_sq = np.append(l_sq, f_free)
        self._f, self._nu_sq, self._l_sq = f, nu_sq, l_sq

    def __call__(self, x: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Return ``delta`` at each ``x = log10(p / m c)``."""
        momentum_sq = 10.0 ** (2.0 * np.asarray(x, dtype=np.float64))
        target = 1.0 / momentum_sq  # 1 / beta^2 - 1
        low, high = np.full_like(target, -60.0), np.full_like(target, 60.0)  # ln L^2
        for _ in range(100):
            middle = 0.5 * (low + high)
            above = (self._f / (self._nu_sq + np.exp(middle)[:, None])).sum(axis=1) > target
            low, high = np.where(above, middle, low), np.where(above, high, middle)
        big_l = np.exp(0.5 * (low + high))
        delta = (self._f * np.log1p(big_l[:, None] / self._l_sq)).sum(axis=1)
        delta -= big_l / (1.0 + momentum_sq)
        if not self._conducting:
            delta[target >= (self._f / self._nu_sq).sum()] = 0.0
        return np.asarray(delta, dtype=np.float64)


@lru_cache(maxsize=256)
def fitted_density_effect(
    composition: Composition, density: float, mean_excitation_ev: float
) -> SternheimerParameters:
    r"""Density-effect coefficients of a composition, fitted to the oscillator model.

    The form is the one every material carries
    (:func:`pyradmc.data.berger_seltzer.density_effect`), fitted as Sternheimer, Berger &
    Seltzer (1984) did: ``Cbar = 2 ln(I / hbar omega_p) + 1`` is exact, ``a`` makes the
    curve continuous at ``x0``, and ``x0``, ``x1`` and ``m`` minimize the largest error for
    ``x`` from -0.7 (0.02 MeV) to 5. ``delta0`` is the model's value at ``x0`` for a conductor and 0
    otherwise. The largest error is 0.01 to 0.06. A grid search rather than an optimizer,
    with the result rounded, so that every platform finds the same coefficients: they enter
    the identity of a material table.
    """
    model = OscillatorDensityEffect(composition, density, mean_excitation_ev)
    plasma = _PLASMA_ENERGY_EV * math.sqrt(density * _moles_of_electrons(composition))
    cbar = 2.0 * math.log(mean_excitation_ev / plasma) + 1.0
    conducting = _is_conductor(composition, density)
    x = np.linspace(-0.7, 5.0, 229)
    delta = model(x)
    gap = delta - (4.6052 * x - cbar)  # above the high-energy line
    best: tuple[float, SternheimerParameters] | None = None

    def search(starts: npt.NDArray[np.float64], ends: npt.NDArray[np.float64]) -> None:
        nonlocal best
        for x0, delta0 in zip(starts, model(starts) if conducting else 0.0 * starts, strict=True):
            top = cbar - 4.6052 * x0 + delta0
            if top <= 0.0:
                continue
            for x1 in ends[ends > x0 + 0.5]:
                inside = (x > x0) & (x < x1) & (gap > 1.0e-3)
                if int(inside.sum()) < 5:
                    continue
                # Least squares for m in ln(gap / top) = m ln((x1 - x) / (x1 - x0)).
                u = np.log((x1 - x[inside]) / (x1 - x0))
                weight = gap[inside] ** 2
                slope = float(
                    (weight * u * np.log(gap[inside] / top)).sum() / (weight * u * u).sum()
                )
                reach = np.clip((x1 - x) / (x1 - x0), 0.0, None)
                for m in slope * np.array([0.97, 0.985, 1.0, 1.015, 1.03]):
                    if not 2.0 <= m <= 5.0:
                        continue
                    line = 4.6052 * x - cbar
                    fit = np.where(
                        x >= x0, line + top * reach**m, delta0 * 10.0 ** (2.0 * (x - x0))
                    )
                    error = float(np.abs(fit - delta).max())
                    if best is None or error < best[0]:
                        best = (
                            error,
                            SternheimerParameters(
                                top / (x1 - x0) ** m, float(m), x0, x1, cbar, delta0
                            ),
                        )

    onset = cbar / 4.6052  # where the high-energy line crosses zero: x0 lies below it
    search(np.linspace(-0.3, min(onset, 3.0), 25), np.linspace(1.8, min(6.0, onset + 5.0), 25))
    if best is None:
        raise ValueError(
            f"no density-effect fit for density {density:g} g/cm^3 and a mean excitation "
            f"energy of {mean_excitation_ev:g} eV: check both values"
        )
    x0, x1 = best[1].x0, best[1].x1
    search(np.linspace(x0 - 0.1, x0 + 0.1, 11), np.linspace(x1 - 0.15, x1 + 0.15, 11))
    found = best[1]
    return SternheimerParameters(
        a=float(f"{found.a:.5g}"),
        m=round(found.m, 4),
        x0=round(float(found.x0), 4),
        x1=round(float(found.x1), 4),
        cbar=round(cbar, 4),
        delta0=round(float(found.delta0), 3),
    )


def shifted_density_effect(
    params: SternheimerParameters, density_ratio: float, excitation_ratio: float
) -> SternheimerParameters:
    r"""Return published coefficients for another density or mean excitation energy.

    The curve moves along ``x`` as a whole:

    .. math::

        \delta'(x) = \delta(x + s), \qquad
        s = \tfrac12 \log_{10}\frac{\rho'}{\rho} - \log_{10}\frac{I'}{I}.

    For the density this is the published relation ``Cbar' = Cbar - ln(rho'/rho)``, ``x0' =
    x0 - log10(rho'/rho) / 2``, ``x1'`` likewise (Groom, Mokhov & Striganov, At. Data Nucl.
    Data Tables 78, 183 (2001), eq. A.8, doi:10.1006/adnd.2001.0861). The model depends on
    ``I`` and the density through ``hbar omega_p / I`` only, if all oscillator energies scale
    with ``I``, so a changed ``I`` shifts it the same way, and ``Cbar`` stays
    ``2 ln(I / hbar omega_p) + 1``.

    **Stated approximation:** the shape of the curve does not change. Against the full
    oscillator model, the *change* of the collision stopping power from 0.1 to 250 MeV is
    within 0.1 % for I-values up to 5 % and densities up to 25 % away. Water at 67 eV gives
    0.4 %, lung at 0.26 instead of 1.05 g/cm^3 0.6 % of a change of 5.3 %. Refitting the
    model instead would add its difference from the published coefficients, up to 0.6 %, to
    the smallest change.
    """
    shift = 0.5 * math.log10(density_ratio) - math.log10(excitation_ratio)
    return params._replace(
        x0=round(params.x0 - shift, 6),
        x1=round(params.x1 - shift, 6),
        cbar=round(params.cbar - 4.6052 * shift, 6),
    )


def additive_radiative_anchors(composition: Composition) -> tuple[Anchors, Anchors]:
    """Radiative stopping power of a mixture, as its low and high anchors.

    The mass-weighted sum of ESTAR's element values to four digits: ``(radiative_anchors,
    radiative_high_anchors)`` of :class:`~pyradmc.data.materials.MaterialData`.

    **Stated approximation:** additivity, which neglects binding. ESTAR applies it to its
    own compounds.
    """
    total = sum(w for _, w in composition)
    anchors = tuple(
        (energy, float(f"{sum(w * ELEMENTS[z].radiative[i] for z, w in composition) / total:.4g}"))
        for i, energy in enumerate(RADIATIVE_ENERGIES_MEV)
    )
    return anchors[:_N_LOW_ANCHORS], anchors[_N_LOW_ANCHORS:]


def read_estar_radiative(path: Path | str) -> tuple[Anchors, Anchors]:
    """Read the radiative stopping power of a table downloaded from NIST ESTAR.

    Takes the text the site's *Download data* button gives, with the delimiter space, tab
    or vertical bar, and any selection of columns that includes *Radiative*. Returns the
    low and high anchors, so the default energies must be in the file.
    """
    path = Path(path)
    column: int | None = None
    values: dict[float, float] = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        fields = line.replace("D. Effect", "D.Effect").replace("|", " ").split()
        if fields and fields[0] == "Kinetic":
            column = fields.index("Radiative") if "Radiative" in fields else None
        elif column is not None and len(fields) > column:
            try:
                values[float(fields[0])] = float(fields[column])
            except ValueError:
                continue  # the units below the header
    if not values:
        raise ValueError(f"{path}: no ESTAR table with a 'Radiative' column")
    missing = [energy for energy in RADIATIVE_ENERGIES_MEV if energy not in values]
    if missing:
        raise ValueError(
            f"{path}: no radiative stopping power at {missing[0]:g} MeV; download the table "
            "with ESTAR's default energies"
        )
    anchors = tuple((energy, values[energy]) for energy in RADIATIVE_ENERGIES_MEV)
    return anchors[:_N_LOW_ANCHORS], anchors[_N_LOW_ANCHORS:]


def mev_from_ev(energy_ev: float) -> float:
    """Return eV as MeV, equal to the literal ``<energy>e-6`` (a product can miss a bit)."""
    return float(f"{float(energy_ev)!r}e-6") if energy_ev >= 1.0e-3 else energy_ev * 1.0e-6


def derive_material(
    name: str,
    density: float,
    composition: Composition,
    *,
    mean_excitation_ev: float | None = None,
    sternheimer: SternheimerParameters | None = None,
    radiative: tuple[Anchors, Anchors] | None = None,
    source: str = "",
) -> MaterialData:
    """Build a material from its density and elemental mass fractions.

    Parameters
    ----------
    name
        Its name in a table.
    density
        Mass density in g/cm^3: the one the density effect is evaluated at, whatever the
        density of the voxels.
    composition
        ``((Z, mass fraction), ...)``.
    mean_excitation_ev
        A published mean excitation energy in eV, if there is one; else additivity.
    sternheimer
        Published density-effect coefficients; else the fitted oscillator model. They
        belong to one mean excitation energy, which must then be given.
    radiative
        ``(radiative_anchors, radiative_high_anchors)``; else additivity.
    source
        Free text, put before the note on what was derived.
    """
    composition = tuple(sorted(composition))
    unknown = [z for z, _ in composition if z not in ELEMENTS]
    if unknown:
        raise ValueError(f"no element data for Z={unknown[0]}; see pyradmc.data.elements")
    if sternheimer is not None and mean_excitation_ev is None:
        raise ValueError("sternheimer needs the mean_excitation_mev it belongs to")
    derived = []
    if mean_excitation_ev is None:
        mean_excitation_ev = additive_mean_excitation_ev(composition, density)
        derived.append(f"I {mean_excitation_ev:g} eV (ICRU 37 additivity)")
    if sternheimer is None:
        sternheimer = fitted_density_effect(composition, density, mean_excitation_ev)
        derived.append("density effect (oscillator model)")
    if radiative is None:
        radiative = additive_radiative_anchors(composition)
        derived.append("radiative stopping (ESTAR elements)")
    note = "derived: " + ", ".join(derived) if derived else ""
    return MaterialData(
        name=name,
        density=density,
        electrons_per_gram=electrons_per_gram_from_composition(composition),
        composition=composition,
        mean_excitation_mev=mev_from_ev(mean_excitation_ev),
        sternheimer=sternheimer,
        radiative_anchors=radiative[0],
        radiative_high_anchors=radiative[1],
        source="; ".join(filter(None, (source, note))),
    )
