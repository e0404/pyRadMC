"""The material table: which material each index names, and the files it is read from.

Voxels, collimator parts and kernels name a material by an integer. That integer means
something only together with the ordered table it points into, so the table travels with
whatever holds an index: :class:`~pyradmc.geometry.grid.VoxelGrid`,
:class:`~pyradmc.geometry.air_gap.AirGap`, a CT calibration, and every
:class:`~pyradmc.data.interface.CrossSectionSource`. The engines refuse a grid and a
source whose tables disagree. Everywhere the default is :data:`DEFAULT_MATERIAL_TABLE`,
the registry (:data:`~pyradmc.data.materials.MATERIALS`) at its usual indices.

**Named materials.** :data:`NAMED_MATERIALS` holds the materials with published values, by
name. A table row refers to one and takes all its values. :func:`read_named_materials`
adds a user's own from a JSON file.

**Files.** :func:`read_material_table` reads a table whose rows refer to named materials,
as ASCII (columns separated by blanks or commas, ``#`` starts a comment, ``-`` is an empty
field)::

    name      material
    air       -          # empty: the material of the row's own name
    soft      water
    lung      -

or as JSON, ``{"materials": [{"name": "air"}, {"name": "soft", "material": "water"}]}``. A
JSON row may instead give a material in full, with the fields of
:class:`~pyradmc.data.materials.MaterialData` and the composition by element symbol.
That is the form of a named-material file, and what :func:`write_material_table` writes: a
resolved table that no later change of the database can alter.

A row cannot yet change a single value of a named material or give only a composition:
the values that would then be missing have to be derived, and nothing here derives one. A
file that asks for it is refused.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, replace
from itertools import pairwise
from pathlib import Path
from types import MappingProxyType
from typing import Any

from pyradmc import ELECTRON_MASS_MEV
from pyradmc.data.materials import (
    MATERIALS,
    MaterialData,
    SternheimerParameters,
    electrons_per_gram_from_composition,
)

__all__ = [
    "DEFAULT_MATERIAL_TABLE",
    "NAMED_MATERIALS",
    "MaterialTable",
    "read_material_table",
    "read_named_materials",
    "write_material_table",
]

NAMED_MATERIALS: Mapping[str, MaterialData] = MappingProxyType({m.name: m for m in MATERIALS})
"""The materials shipped with published values, by name: the registry's entries."""

_SYMBOLS: dict[int, str] = {
    1: "H",
    6: "C",
    7: "N",
    8: "O",
    11: "Na",
    12: "Mg",
    13: "Al",
    15: "P",
    16: "S",
    17: "Cl",
    18: "Ar",
    19: "K",
    20: "Ca",
    26: "Fe",
    28: "Ni",
    29: "Cu",
    30: "Zn",
    74: "W",
}
"""Symbol of every element :data:`~pyradmc.data.materials.STANDARD_ATOMIC_WEIGHT` has."""

_ATOMIC_NUMBER = {symbol: z for z, symbol in _SYMBOLS.items()}

_COMPOSITION_SUM_TOLERANCE = 1.0e-3
"""Rounding allowed in published mass fractions; beyond it an element is missing."""

_DATA_TOP_MEV = 1000.0
"""Energy a material's own data must reach: the top of the analytic source's domain and
of the range tables, and the last energy a compiled table is widened to. The models hold
the last value (radiative) or have none (pair) above their data."""

_PAIR_THRESHOLD_MEV = 2.0 * ELECTRON_MASS_MEV

_ANCHOR_FIELDS = (
    "radiative_anchors",
    "radiative_high_anchors",
    "photoelectric_anchors",
    "pair_anchors",
)
_REQUIRED = ("density", "composition", "mean_excitation_mev", "sternheimer", "radiative_anchors")
_OPTIONAL = ("electrons_per_gram", "source", *_ANCHOR_FIELDS[1:])


def _check_coverage(material: MaterialData) -> None:
    """Refuse radiative or pair data that do not span the energies they are used at.

    The CSDA range tables integrate the radiative stopping power to 30 MeV or more even
    for a 6 MeV run, and above its last anchor it is extrapolated without a word. Pair
    data may be absent: the analytic source then does not answer for the material.
    """
    low, high = material.radiative_anchors, material.radiative_high_anchors
    if len(low) != 3:
        raise ValueError("radiative_anchors needs exactly three energies")
    if not high or high[-1][0] < _DATA_TOP_MEV:
        raise ValueError(
            f"radiative_high_anchors must continue radiative_anchors to {_DATA_TOP_MEV:g} MeV"
        )
    if high[0][0] <= low[-1][0]:
        raise ValueError(
            f"radiative_high_anchors must start above {low[-1][0]:g} MeV, where "
            "radiative_anchors end"
        )
    pair = material.pair_anchors
    if pair and pair[-1][0] < _DATA_TOP_MEV:
        raise ValueError(
            f"pair_anchors must reach {_DATA_TOP_MEV:g} MeV, or be left out for a material "
            "used with the tabulated source only"
        )
    if pair and pair[0][0] <= _PAIR_THRESHOLD_MEV:
        raise ValueError(f"pair_anchors must lie above the threshold, {_PAIR_THRESHOLD_MEV:g} MeV")


@dataclass(frozen=True)
class MaterialTable:
    """Materials in index order; see the module docstring.

    Two tables are equal when every row holds the same values, whatever file they came
    from.

    Attributes
    ----------
    rows
        The materials; a voxel's material index is a position in this tuple.
    """

    rows: tuple[MaterialData, ...]

    def __post_init__(self) -> None:
        """Refuse an empty table, a repeated name and data that stop too early."""
        object.__setattr__(self, "rows", tuple(self.rows))
        if not self.rows:
            raise ValueError("a material table has no rows")
        seen: set[str] = set()
        for row in self.rows:
            if row.name in seen:
                raise ValueError(f"the material table names {row.name!r} twice")
            seen.add(row.name)
            try:
                _check_coverage(row)
            except ValueError as exc:
                raise ValueError(f"material {row.name!r}: {exc}") from exc

    @classmethod
    def from_names(
        cls, names: Iterable[str], named: Mapping[str, MaterialData] = NAMED_MATERIALS
    ) -> MaterialTable:
        """Build a table of named materials, in the given order."""
        return cls(tuple(_named(name, named) for name in names))

    def __len__(self) -> int:
        """Return the number of rows."""
        return len(self.rows)

    def __getitem__(self, index: int) -> MaterialData:
        """Return the material an index names."""
        return self.rows[index]

    def __iter__(self) -> Iterator[MaterialData]:
        """Iterate over the rows in index order."""
        return iter(self.rows)

    @property
    def names(self) -> tuple[str, ...]:
        """The row names in index order."""
        return tuple(row.name for row in self.rows)

    def index(self, name: str) -> int:
        """Return the index of the row called ``name``; ``ValueError`` if there is none."""
        try:
            return self.names.index(name)
        except ValueError:
            raise ValueError(
                f"no material {name!r} in the table ({', '.join(self.names)})"
            ) from None

    def to_dict(self) -> dict[str, Any]:
        """Return every row in full as plain JSON values, the form of a JSON table file."""
        return {"materials": [_to_entry(row) for row in self.rows]}

    @classmethod
    def from_dict(
        cls, raw: object, named: Mapping[str, MaterialData] = NAMED_MATERIALS
    ) -> MaterialTable:
        """Rebuild a table from :meth:`to_dict` output or the contents of a JSON table file."""
        return cls(tuple(_from_entry(entry, named) for entry in _entries(raw)))

    def digest(self) -> str:
        """SHA-256 over every row's values in order: the identity of the table.

        Floats enter through ``repr``, so one changed bit changes it. The free-text
        ``source`` of a row does not enter: it changes no dose.
        """
        rows = [{k: v for k, v in _to_entry(row).items() if k != "source"} for row in self.rows]
        canonical = json.dumps(rows, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


DEFAULT_MATERIAL_TABLE = MaterialTable(MATERIALS)
"""The registry as a table, at the indices ``WATER``, ``AIR``, ... name."""


def read_material_table(
    path: Path | str, named: Mapping[str, MaterialData] = NAMED_MATERIALS
) -> MaterialTable:
    """Read a material table: JSON when the file ends in ``.json``, else ASCII.

    ``named`` is the database rows refer to, by default the shipped one; give the result
    of :func:`read_named_materials` to use your own materials too.
    """
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    try:
        if path.suffix.lower() == ".json":
            return MaterialTable.from_dict(json.loads(text), named)
        return _parse_ascii(text, named)
    except ValueError as exc:
        raise ValueError(f"{path}: {exc}") from exc


def read_named_materials(
    path: Path | str, base: Mapping[str, MaterialData] = NAMED_MATERIALS
) -> dict[str, MaterialData]:
    """Read a JSON file of named materials and return them together with ``base``.

    Every entry is a material in full (module docstring). A name ``base`` already has is
    refused: a file must not change what ``"water"`` means.
    """
    path = Path(path)
    named = dict(base)
    try:
        for entry in _entries(json.loads(path.read_text(encoding="utf-8"))):
            material = _complete(entry)
            if material.name in named:
                raise ValueError(f"the named material {material.name!r} exists already")
            named[material.name] = material
    except ValueError as exc:
        raise ValueError(f"{path}: {exc}") from exc
    return named


def write_material_table(table: MaterialTable, path: Path | str) -> Path:
    """Write ``table`` with every value in full as JSON; return the path written."""
    path = Path(path)
    if path.suffix.lower() != ".json":
        raise ValueError(f"a resolved material table is written as .json, not {path.name!r}")
    path.write_text(json.dumps(table.to_dict(), indent=2) + "\n", encoding="utf-8")
    return path


# -- rows ------------------------------------------------------------------------


def _named(name: str, named: Mapping[str, MaterialData]) -> MaterialData:
    try:
        return named[name]
    except KeyError:
        raise ValueError(f"no named material {name!r}; there are {', '.join(named)}") from None


def _reference(name: str, material: str, named: Mapping[str, MaterialData]) -> MaterialData:
    """Return the row ``name`` holding the named ``material`` (its own name if empty)."""
    if name in named and material and material != name:
        raise ValueError(
            f"row {name!r} holds {material!r}, but {name!r} is a named material itself; "
            "call the row something else"
        )
    found = _named(material or name, named)
    return found if found.name == name else replace(found, name=name)


def _parse_ascii(text: str, named: Mapping[str, MaterialData]) -> MaterialTable:
    header: list[str] | None = None
    rows: list[MaterialData] = []
    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw.partition("#")[0].strip()
        if not line:
            continue
        fields = [f.strip() for f in line.split(",")] if "," in line else line.split()
        if header is None:
            header = fields
            _check_header(header)
            continue
        if len(fields) != len(header):
            raise ValueError(
                f"line {number}: {len(fields)} fields under {len(header)} columns "
                "(write '-' for an empty one)"
            )
        row = {
            key: "" if value == "-" else value for key, value in zip(header, fields, strict=True)
        }
        if not row["name"]:
            raise ValueError(f"line {number}: a row needs a name")
        try:
            rows.append(_reference(row["name"], row.get("material", ""), named))
        except ValueError as exc:
            raise ValueError(f"line {number}: {exc}") from exc
    if header is None:
        raise ValueError("no header line (columns 'name' and 'material')")
    return MaterialTable(tuple(rows))


def _check_header(header: list[str]) -> None:
    for column in header:
        if header.count(column) > 1:
            raise ValueError(f"the header has the column {column!r} twice")
        if column not in ("name", "material"):
            raise ValueError(
                f"unsupported column {column!r}: a row can name a material, not change or "
                "define one. Give other materials in full in a JSON file "
                "(read_named_materials)"
            )
    if "name" not in header:
        raise ValueError("no 'name' column")


# -- JSON entries ----------------------------------------------------------------


def _entries(raw: object) -> list[dict[str, Any]]:
    entries = raw.get("materials") if isinstance(raw, dict) else None
    if not isinstance(entries, list) or not all(isinstance(e, dict) for e in entries):
        raise ValueError('expected {"materials": [{...}, ...]}')
    for entry in entries:
        if not isinstance(entry.get("name"), str) or not entry["name"]:
            raise ValueError(f"a material needs a name, got {entry.get('name')!r}")
    return entries


def _from_entry(entry: dict[str, Any], named: Mapping[str, MaterialData]) -> MaterialData:
    """Resolve one JSON row: a reference if it holds nothing but names, else in full."""
    if set(entry) <= {"name", "material"}:
        material = entry.get("material", "")
        if not isinstance(material, str):
            raise ValueError(f"material {entry['name']!r}: 'material' must be a name")
        return _reference(entry["name"], material, named)
    return _complete(entry)


def _to_entry(material: MaterialData) -> dict[str, Any]:
    """Return the material as JSON values; every number a float, so 2 and 2.0 are one."""
    entry: dict[str, Any] = {
        "name": material.name,
        "density": float(material.density),
        "electrons_per_gram": float(material.electrons_per_gram),
        "composition": {_SYMBOLS[z]: float(fraction) for z, fraction in material.composition},
        "mean_excitation_mev": float(material.mean_excitation_mev),
        "sternheimer": {k: float(v) for k, v in material.sternheimer._asdict().items()},
    }
    for field in _ANCHOR_FIELDS:
        entry[field] = [[float(e), float(v)] for e, v in getattr(material, field)]
    if material.source:
        entry["source"] = material.source
    return entry


def _complete(entry: dict[str, Any]) -> MaterialData:
    """Build a material from an entry that gives it in full, checking every value."""
    name = entry["name"]
    try:
        for key in entry:
            if key not in ("name", *_REQUIRED, *_OPTIONAL):
                raise ValueError(
                    f"unsupported field {key!r}: a row either refers to a named material or "
                    "gives every value of its own"
                )
        missing = [key for key in _REQUIRED if key not in entry]
        if missing:
            raise ValueError(f"missing {', '.join(missing)}")
        composition = _composition(entry["composition"])
        electrons = entry.get("electrons_per_gram")
        source = entry.get("source", "")
        if not isinstance(source, str):
            raise ValueError("source must be text")
        anchors = {field: _anchors(field, entry.get(field, [])) for field in _ANCHOR_FIELDS}
        if len(anchors["photoelectric_anchors"]) not in (0, 2):
            raise ValueError("photoelectric_anchors needs two energies, or none")
        material = MaterialData(
            name=name,
            density=_positive("density", entry["density"]),
            electrons_per_gram=(
                electrons_per_gram_from_composition(composition)
                if electrons is None
                else _positive("electrons_per_gram", electrons)
            ),
            composition=composition,
            mean_excitation_mev=_positive("mean_excitation_mev", entry["mean_excitation_mev"]),
            sternheimer=_sternheimer(entry["sternheimer"]),
            source=source,
            **anchors,
        )
        _check_coverage(material)
        return material
    except ValueError as exc:
        raise ValueError(f"material {name!r}: {exc}") from exc


def _number(label: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{label} must be a finite number, got {value!r}")
    return float(value)


def _positive(label: str, value: object) -> float:
    number = _number(label, value)
    if number <= 0.0:
        raise ValueError(f"{label} must be positive, got {number}")
    return number


def _composition(raw: object) -> tuple[tuple[int, float], ...]:
    if not isinstance(raw, dict) or not raw:
        raise ValueError('composition must map element symbols to mass fractions, {"H": 0.11, ...}')
    unknown = [symbol for symbol in raw if symbol not in _ATOMIC_NUMBER]
    if unknown:
        raise ValueError(
            f"no atomic weight for {', '.join(map(repr, unknown))}; known elements are "
            f"{', '.join(_ATOMIC_NUMBER)}"
        )
    composition = tuple(
        sorted((_ATOMIC_NUMBER[s], _positive(f"the fraction of {s}", w)) for s, w in raw.items())
    )
    total = sum(fraction for _, fraction in composition)
    if abs(total - 1.0) > _COMPOSITION_SUM_TOLERANCE:
        raise ValueError(f"the mass fractions sum to {total:.6g}, not 1")
    return composition


def _sternheimer(raw: object) -> SternheimerParameters:
    fields = SternheimerParameters._fields
    if not isinstance(raw, dict) or set(raw) != set(fields):
        raise ValueError(f"sternheimer needs exactly {', '.join(fields)}")
    return SternheimerParameters(**{f: _number(f"sternheimer {f}", raw[f]) for f in fields})


def _anchors(label: str, raw: object) -> tuple[tuple[float, float], ...]:
    if not isinstance(raw, list) or not all(isinstance(p, list) and len(p) == 2 for p in raw):
        raise ValueError(f"{label} must be a list of [energy in MeV, value] pairs")
    pairs = tuple((_positive(label, energy), _positive(label, value)) for energy, value in raw)
    if any(not low[0] < high[0] for low, high in pairwise(pairs)):
        raise ValueError(f"{label} must be ascending in energy")
    return pairs
