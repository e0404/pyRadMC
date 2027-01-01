"""Per-element data a material is derived from when only its composition is known.

One entry per element of :data:`~pyradmc.data.materials.STANDARD_ATOMIC_WEIGHT`. The rules
that turn these into a material are in :mod:`pyradmc.data.derive`.

Data provenance:

- Mean excitation energies and radiative stopping powers: NIST ESTAR (Berger, Coursey,
  Zucker & Chang, doi:10.18434/T4NC7P), retrieved 2027-01-01 for materials 001 to 074
  (carbon: 006, amorphous). The mean excitation energies are those of ICRU Report 37 (1984).
- Subshell binding energies: EEDL 2023 (IAEA EPICS), the ionization thresholds of
  MF=23/MT=534-572. ``tests/validation/test_derived_materials_compile.py`` compares them with the
  library file. Occupancies are the ground states of the free atoms; subshells with one
  binding energy are one entry.
- Conduction electrons: outermost electrons, in the number with which the oscillator model
  (:class:`~pyradmc.data.derive.OscillatorDensityEffect`) gives ESTAR's density effect for
  the solid element, within 0.02 for all of them.
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import NamedTuple

__all__ = ["ELEMENTS", "NON_METALS", "RADIATIVE_ENERGIES_MEV", "ElementData"]

RADIATIVE_ENERGIES_MEV: tuple[float, ...] = (
    1.0,
    10.0,
    20.0,
    30.0,
    50.0,
    100.0,
    200.0,
    500.0,
    1000.0,
)
"""Energies of :attr:`ElementData.radiative`: the anchors a registry material carries."""


class ElementData(NamedTuple):
    """What a compound or mixture needs to know of one element.

    Attributes
    ----------
    symbol
        Chemical symbol, as material files write it.
    mean_excitation_ev
        Mean excitation energy of the elemental substance in eV.
    conduction_electrons
        Electrons per atom that are free in the solid element; 0 for the gases.
    shells
        ``((electrons, binding energy in eV), ...)``, tightest first, summing to Z.
    radiative
        Radiative mass stopping power in MeV cm^2/g at :data:`RADIATIVE_ENERGIES_MEV`.
    """

    symbol: str
    mean_excitation_ev: float
    conduction_electrons: int
    shells: tuple[tuple[int, float], ...]
    radiative: tuple[float, ...]


_ELEMENTS: dict[int, ElementData] = {
    1: ElementData(
        symbol="H",
        mean_excitation_ev=19.2,
        conduction_electrons=0,
        shells=((1, 13.6),),
        radiative=(0.005152, 0.08809, 0.2046, 0.3305, 0.5959, 1.295, 2.752, 7.286, 15.02),
    ),
    6: ElementData(
        symbol="C",
        mean_excitation_ev=81.0,
        conduction_electrons=2,
        shells=(
            (2, 288),
            (2, 16.59),
            (2, 11.26),
        ),
        radiative=(0.01053, 0.1513, 0.3417, 0.5435, 0.9617, 2.046, 4.276, 11.11, 22.62),
    ),
    7: ElementData(
        symbol="N",
        mean_excitation_ev=82.0,
        conduction_electrons=0,
        shells=(
            (2, 403),
            (2, 20.33),
            (3, 12.38),
        ),
        radiative=(0.01214, 0.1723, 0.3884, 0.6169, 1.09, 2.315, 4.832, 12.53, 25.5),
    ),
    8: ElementData(
        symbol="O",
        mean_excitation_ev=95.0,
        conduction_electrons=0,
        shells=(
            (2, 538),
            (2, 28.48),
            (4, 13.62),
        ),
        radiative=(0.01376, 0.1932, 0.4343, 0.689, 1.216, 2.577, 5.371, 13.91, 28.27),
    ),
    9: ElementData(
        symbol="F",
        mean_excitation_ev=115.0,
        conduction_electrons=0,
        shells=(
            (2, 694),
            (2, 37.85),
            (5, 17.42),
        ),
        radiative=(0.01457, 0.2035, 0.4554, 0.7206, 1.269, 2.683, 5.583, 14.44, 29.33),
    ),
    11: ElementData(
        symbol="Na",
        mean_excitation_ev=149.0,
        conduction_electrons=1,
        shells=(
            (2, 1075),
            (2, 66),
            (6, 34),
            (1, 5.14),
        ),
        radiative=(0.01786, 0.2446, 0.5454, 0.8615, 1.514, 3.195, 6.637, 17.14, 34.79),
    ),
    12: ElementData(
        symbol="Mg",
        mean_excitation_ev=156.0,
        conduction_electrons=2,
        shells=(
            (2, 1308),
            (2, 92),
            (6, 54),
            (2, 7.65),
        ),
        radiative=(0.02006, 0.2726, 0.6071, 0.9584, 1.683, 3.551, 7.376, 19.05, 38.66),
    ),
    13: ElementData(
        symbol="Al",
        mean_excitation_ev=166.0,
        conduction_electrons=3,
        shells=(
            (2, 1564),
            (2, 121),
            (6, 77),
            (2, 9.07),
            (1, 5.99),
        ),
        radiative=(0.02119, 0.2858, 0.6357, 1.003, 1.761, 3.714, 7.714, 19.92, 40.42),
    ),
    15: ElementData(
        symbol="P",
        mean_excitation_ev=173.0,
        conduction_electrons=3,
        shells=(
            (2, 2148),
            (2, 191),
            (2, 135),
            (4, 134),
            (2, 16.15),
            (3, 10.49),
        ),
        radiative=(0.02456, 0.3269, 0.7255, 1.144, 2.006, 4.229, 8.779, 22.66, 45.98),
    ),
    16: ElementData(
        symbol="S",
        mean_excitation_ev=180.0,
        conduction_electrons=4,
        shells=(
            (2, 2476),
            (2, 232),
            (2, 170),
            (4, 168),
            (2, 20.2),
            (4, 10.36),
        ),
        radiative=(0.02701, 0.3574, 0.7922, 1.248, 2.188, 4.611, 9.571, 24.7, 50.11),
    ),
    17: ElementData(
        symbol="Cl",
        mean_excitation_ev=174.0,
        conduction_electrons=0,
        shells=(
            (2, 2829),
            (2, 277),
            (2, 208),
            (4, 206),
            (2, 24.54),
            (5, 12.97),
        ),
        radiative=(0.02759, 0.3629, 0.8036, 1.266, 2.218, 4.672, 9.694, 25.01, 50.73),
    ),
    18: ElementData(
        symbol="Ar",
        mean_excitation_ev=188.0,
        conduction_electrons=0,
        shells=(
            (2, 3206.3),
            (2, 326.5),
            (2, 250.6),
            (4, 248.5),
            (2, 29.24),
            (2, 15.94),
            (4, 15.76),
        ),
        radiative=(0.02748, 0.3595, 0.7949, 1.251, 2.192, 4.614, 9.573, 24.69, 50.07),
    ),
    19: ElementData(
        symbol="K",
        mean_excitation_ev=190.0,
        conduction_electrons=1,
        shells=(
            (2, 3610),
            (2, 381),
            (2, 299),
            (4, 296),
            (2, 37),
            (2, 19),
            (4, 18.7),
            (1, 4.34),
        ),
        radiative=(0.03133, 0.4074, 0.9002, 1.417, 2.481, 5.223, 10.84, 27.94, 56.69),
    ),
    20: ElementData(
        symbol="Ca",
        mean_excitation_ev=191.0,
        conduction_electrons=2,
        shells=(
            (2, 4041),
            (2, 441),
            (2, 353),
            (4, 349),
            (2, 46),
            (6, 28),
            (2, 6.11),
        ),
        radiative=(0.03391, 0.4388, 0.9686, 1.524, 2.668, 5.616, 11.65, 30.05, 60.97),
    ),
    22: ElementData(
        symbol="Ti",
        mean_excitation_ev=233.0,
        conduction_electrons=2,
        shells=(
            (2, 4970),
            (2, 567),
            (2, 465),
            (4, 459),
            (2, 64),
            (2, 39),
            (4, 38),
            (2, 8),
            (2, 6.82),
        ),
        radiative=(0.03446, 0.4411, 0.9721, 1.528, 2.673, 5.623, 11.66, 30.06, 60.97),
    ),
    26: ElementData(
        symbol="Fe",
        mean_excitation_ev=286.0,
        conduction_electrons=2,
        shells=(
            (2, 7117),
            (2, 851),
            (2, 726),
            (4, 713),
            (2, 98),
            (2, 61),
            (4, 59),
            (6, 9),
            (2, 7.87),
        ),
        radiative=(0.0416, 0.5216, 1.145, 1.795, 3.135, 6.584, 13.64, 35.12, 71.16),
    ),
    28: ElementData(
        symbol="Ni",
        mean_excitation_ev=311.0,
        conduction_electrons=2,
        shells=(
            (2, 8338),
            (2, 1015),
            (2, 877),
            (4, 860),
            (2, 117),
            (2, 75),
            (4, 73),
            (4, 10.6155),
            (4, 10.4815),
            (2, 7.63),
        ),
        radiative=(0.04612, 0.572, 1.252, 1.963, 3.425, 7.187, 14.88, 38.28, 77.55),
    ),
    29: ElementData(
        symbol="Cu",
        mean_excitation_ev=322.0,
        conduction_electrons=1,
        shells=(
            (2, 8986),
            (2, 1103),
            (2, 958),
            (4, 938),
            (2, 127),
            (2, 82),
            (4, 80),
            (4, 11),
            (6, 10.4),
            (1, 7.73),
        ),
        radiative=(0.0458, 0.565, 1.236, 1.936, 3.375, 7.079, 14.65, 37.67, 76.3),
    ),
    30: ElementData(
        symbol="Zn",
        mean_excitation_ev=330.0,
        conduction_electrons=2,
        shells=(
            (2, 9663),
            (2, 1198),
            (2, 1047),
            (4, 1024),
            (2, 141),
            (2, 94),
            (4, 91),
            (4, 12),
            (6, 11.2),
            (2, 9.39),
        ),
        radiative=(0.04775, 0.586, 1.28, 2.005, 3.494, 7.326, 15.16, 38.98, 78.93),
    ),
    74: ElementData(
        symbol="W",
        mean_excitation_ev=727.0,
        conduction_electrons=6,
        shells=(
            (2, 69529),
            (2, 12103),
            (2, 11546),
            (4, 10209),
            (2, 2823),
            (2, 2577),
            (4, 2283),
            (4, 1874),
            (6, 1811),
            (2, 599),
            (2, 495),
            (4, 428),
            (4, 261),
            (6, 248),
            (2, 80),
            (2, 51),
            (4, 41),
            (6, 38),
            (8, 36),
            (6, 8.67),
        ),
        radiative=(0.1159, 1.132, 2.406, 3.735, 6.477, 13.55, 27.98, 71.78, 145.2),
    ),
}

ELEMENTS: Mapping[int, ElementData] = MappingProxyType(_ELEMENTS)
"""The element data by atomic number."""

NON_METALS: frozenset[int] = frozenset({1, 6, 7, 8, 9, 15, 16, 17, 18})
"""Atomic numbers of :data:`ELEMENTS` that do not make an alloy."""
