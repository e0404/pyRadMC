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

**Files.** :func:`read_material_table` reads a table as ASCII (columns separated by
blanks or commas, ``#`` starts a comment, ``-`` is an empty field)::

    name      material  density  I_eV   H      C      O      F
    air       -         -        -      -      -      -      -      # named, by its own name
    soft      water     -        -      -      -      -      -      # named
    water     -         -        78     -      -      -      -      # one value changed
    lung_26   lung      0.26     -      -      -      -      -
    ptfe      -         2.2      99.1   -      24.02  -      75.98  # a composition

Only ``name`` is required. A row is one of two things:

- **A named material.** ``material``, or the row's own name if that is empty. Each other
  filled field replaces the published value. If the density or the mean excitation energy
  changes, the density-effect coefficients follow
  (:func:`~pyradmc.data.derive.shifted_density_effect`). ``density`` is the density that
  effect is evaluated at; the voxels' densities are the grid's.
- **A composition.** Mass fractions, or per cent, under element symbols, and a ``density``.
  What is left empty is derived (:mod:`pyradmc.data.derive`).

``estar`` names a file downloaded from NIST ESTAR, relative to the table's folder, whose
radiative stopping power replaces the row's.

The JSON form is ``{"materials": [{"name": "air"}, {"name": "ptfe", "density": 2.2,
"composition": {"C": 0.24, "F": 0.76}}]}``, with the fields of
:class:`~pyradmc.data.materials.MaterialData` (``mean_excitation_mev`` in MeV), ``material``
and ``estar``. :func:`read_named_materials` reads the same entries.
:func:`write_material_table` writes every value: a resolved table that no later change of
the database or of a derivation can alter.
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
from pyradmc.data.derive import (
    derive_material,
    mev_from_ev,
    read_estar_radiative,
    shifted_density_effect,
)
from pyradmc.data.elements import ELEMENTS
from pyradmc.data.materials import MATERIALS, MaterialData, SternheimerParameters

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

_ATOMIC_NUMBER = {data.symbol: z for z, data in ELEMENTS.items()}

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
_CHANGEABLE = (
    "density",
    "mean_excitation_mev",
    "sternheimer",
    *_ANCHOR_FIELDS,
    "estar",
    "source",
)
"""Fields a row may fill beside a named material; its composition is the material."""

_COLUMNS = ("name", "material", "density", "I_eV", "estar")
"""ASCII columns beside the element symbols."""

_EXCITATION_RANGE_EV = (10.0, 1000.0)
"""Hydrogen has 19.2 eV and uranium 890; outside this, the unit is wrong."""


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
        cls,
        raw: object,
        named: Mapping[str, MaterialData] = NAMED_MATERIALS,
        folder: Path | str = ".",
    ) -> MaterialTable:
        """Rebuild a table from :meth:`to_dict` output or the contents of a JSON table file.

        ``folder`` is where relative ``estar`` file names start.
        """
        return cls(tuple(_from_entry(entry, named, Path(folder)) for entry in _entries(raw)))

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
            return MaterialTable.from_dict(json.loads(text), named, path.parent)
        return _parse_ascii(text, named, path.parent)
    except ValueError as exc:
        raise ValueError(f"{path}: {exc}") from exc


def read_named_materials(
    path: Path | str, base: Mapping[str, MaterialData] = NAMED_MATERIALS
) -> dict[str, MaterialData]:
    """Read a JSON file of named materials and return them together with ``base``.

    An entry is what a JSON table row is (module docstring), and may refer to entries
    before it. A name ``base`` already has is refused: a file must not change what
    ``"water"`` means.
    """
    path = Path(path)
    named = dict(base)
    try:
        for entry in _entries(json.loads(path.read_text(encoding="utf-8"))):
            if entry["name"] in named:
                raise ValueError(f"the named material {entry['name']!r} exists already")
            named[entry["name"]] = _from_entry(entry, named, path.parent)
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


def ascii_rows(text: str) -> Iterator[tuple[int, list[str]]]:
    """Yield ``(line number, fields)`` of an ASCII file, the header first.

    Columns are separated by blanks or commas and ``#`` starts a comment. A row that does
    not have a field under every column of the header is refused.
    """
    columns = 0
    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw.partition("#")[0].strip()
        if not line:
            continue
        fields = [f.strip() for f in line.split(",")] if "," in line else line.split()
        columns = columns or len(fields)
        if len(fields) != columns:
            raise ValueError(
                f"line {number}: {len(fields)} fields under {columns} columns "
                "(write '-' for an empty one)"
            )
        yield number, fields


def _parse_ascii(text: str, named: Mapping[str, MaterialData], folder: Path) -> MaterialTable:
    header: list[str] | None = None
    rows: list[MaterialData] = []
    for number, fields in ascii_rows(text):
        if header is None:
            header = fields
            _check_header(header)
            continue
        row = {k: v for k, v in zip(header, fields, strict=True) if v not in ("", "-")}
        if "name" not in row:
            raise ValueError(f"line {number}: a row needs a name")
        try:
            rows.append(_resolve(_ascii_entry(row), named, folder))
        except ValueError as exc:
            raise ValueError(f"line {number}: {exc}") from exc
    if header is None:
        raise ValueError("no header line (at least the column 'name')")
    return MaterialTable(tuple(rows))


def _check_header(header: list[str]) -> None:
    for column in header:
        if header.count(column) > 1:
            raise ValueError(f"the header has the column {column!r} twice")
        if column not in _COLUMNS and column not in _ATOMIC_NUMBER:
            raise ValueError(
                f"unknown column {column!r}: there are {', '.join(_COLUMNS)} and the elements "
                f"{', '.join(_ATOMIC_NUMBER)}"
            )
    if "name" not in header:
        raise ValueError("no 'name' column")


def _ascii_entry(row: dict[str, str]) -> dict[str, Any]:
    """Return the filled fields of an ASCII row as a JSON entry."""
    entry: dict[str, Any] = {k: row[k] for k in ("name", "material", "estar") if k in row}
    if "density" in row:
        entry["density"] = _parse_number("density", row["density"])
    if "I_eV" in row:
        excitation = _parse_number("I_eV", row["I_eV"])
        _check_excitation("I_eV", excitation)
        entry["mean_excitation_mev"] = mev_from_ev(excitation)
    fractions = {k: _parse_number(k, v) for k, v in row.items() if k in _ATOMIC_NUMBER}
    composition = {symbol: value for symbol, value in fractions.items() if value != 0.0}
    if composition:
        entry["composition"] = composition
    return entry


def _parse_number(label: str, text: str) -> float:
    try:
        return float(text)
    except ValueError:
        raise ValueError(f"{label} must be a number, got {text!r}") from None


# -- JSON entries ----------------------------------------------------------------


def _entries(raw: object) -> list[dict[str, Any]]:
    entries = raw.get("materials") if isinstance(raw, dict) else None
    if not isinstance(entries, list) or not all(isinstance(e, dict) for e in entries):
        raise ValueError('expected {"materials": [{...}, ...]}')
    for entry in entries:
        if not isinstance(entry.get("name"), str) or not entry["name"]:
            raise ValueError(f"a material needs a name, got {entry.get('name')!r}")
    return entries


def _from_entry(
    entry: dict[str, Any], named: Mapping[str, MaterialData], folder: Path
) -> MaterialData:
    try:
        return _resolve(entry, named, folder)
    except ValueError as exc:
        raise ValueError(f"material {entry['name']!r}: {exc}") from exc


def _resolve(
    entry: dict[str, Any], named: Mapping[str, MaterialData], folder: Path
) -> MaterialData:
    """Return the material of one row, in either of its forms (module docstring)."""
    material = entry.get("material", "")
    if not isinstance(material, str):
        raise ValueError("'material' must be a name")
    if "composition" not in entry:
        return _changed(_reference(entry["name"], material, named), entry, folder)
    if material:
        raise ValueError("a row names a material or gives a composition, not both")
    return _composed(entry, folder)


def _to_entry(material: MaterialData) -> dict[str, Any]:
    """Return the material as JSON values; every number a float, so 2 and 2.0 are one."""
    entry: dict[str, Any] = {
        "name": material.name,
        "density": float(material.density),
        "electrons_per_gram": float(material.electrons_per_gram),
        "composition": {
            ELEMENTS[z].symbol: float(fraction) for z, fraction in material.composition
        },
        "mean_excitation_mev": float(material.mean_excitation_mev),
        "sternheimer": {k: float(v) for k, v in material.sternheimer._asdict().items()},
    }
    for field in _ANCHOR_FIELDS:
        entry[field] = [[float(e), float(v)] for e, v in getattr(material, field)]
    if material.source:
        entry["source"] = material.source
    return entry


def _changed(base: MaterialData, entry: dict[str, Any], folder: Path) -> MaterialData:
    """Return the named material ``base`` with the values ``entry`` fills."""
    for key in entry:
        if key not in ("name", "material", *_CHANGEABLE):
            raise ValueError(
                f"unsupported field {key!r}: beside a named material a row can hold "
                f"{', '.join(_CHANGEABLE)}"
            )
    changes = _given(entry, folder)
    changes = {key: value for key, value in changes.items() if value != getattr(base, key)}
    notes = []
    density = changes.get("density", base.density)
    excitation = changes.get("mean_excitation_mev", base.mean_excitation_mev)
    if "density" in changes:
        notes.append(f"density {density:g} g/cm^3")
    if "mean_excitation_mev" in changes:
        notes.append(f"I {excitation * 1.0e6:g} eV")
    if "sternheimer" not in entry and notes:
        changes["sternheimer"] = shifted_density_effect(
            base.sternheimer, density / base.density, excitation / base.mean_excitation_mev
        )
        notes.append("density effect shifted")
    notes += [key for key in changes if key in ("sternheimer", *_ANCHOR_FIELDS) and key in entry]
    if "estar" in entry:
        notes.append(f"radiative stopping from {entry['estar']}")
    if "source" not in entry and notes:
        changes["source"] = "; ".join(
            filter(None, (base.source, f"changed from the named material: {', '.join(notes)}"))
        )
    if not changes:
        return base
    material = replace(base, **changes)
    _check_coverage(material)
    return material


def _composed(entry: dict[str, Any], folder: Path) -> MaterialData:
    """Return the material of an entry with a composition, deriving what it leaves out."""
    for key in entry:
        if key not in ("name", "material", "composition", "electrons_per_gram", *_CHANGEABLE):
            raise ValueError(f"unsupported field {key!r}")
    if "density" not in entry:
        raise ValueError("a composition needs a density")
    given = _given(entry, folder)
    composition = _composition(entry["composition"])
    excitation = given.get("mean_excitation_mev")
    radiative = None
    if "radiative_anchors" in given or "radiative_high_anchors" in given:
        radiative = given.get("radiative_anchors", ()), given.get("radiative_high_anchors", ())
    material = derive_material(
        entry["name"],
        given["density"],
        composition,
        mean_excitation_ev=None if excitation is None else round(excitation * 1.0e6, 9),
        sternheimer=given.get("sternheimer"),
        radiative=radiative,
        source=given.get("source", ""),
    )
    exact = ("mean_excitation_mev", "photoelectric_anchors", "pair_anchors")
    kept = {key: given[key] for key in exact if key in given}
    if "electrons_per_gram" in entry:
        kept["electrons_per_gram"] = _positive("electrons_per_gram", entry["electrons_per_gram"])
    material = replace(material, **kept)
    _check_coverage(material)
    return material


def _given(entry: dict[str, Any], folder: Path) -> dict[str, Any]:
    """Check the :data:`_CHANGEABLE` fields an entry fills; return them as material fields."""
    values: dict[str, Any] = {}
    if "density" in entry:
        values["density"] = _positive("density", entry["density"])
    if "mean_excitation_mev" in entry:
        excitation = _positive("mean_excitation_mev", entry["mean_excitation_mev"])
        _check_excitation("mean_excitation_mev (in MeV)", excitation * 1.0e6)
        values["mean_excitation_mev"] = excitation
    if "sternheimer" in entry:
        values["sternheimer"] = _sternheimer(entry["sternheimer"])
    for field in _ANCHOR_FIELDS:
        if field in entry:
            values[field] = _anchors(field, entry[field])
    if len(values.get("photoelectric_anchors", ())) not in (0, 2):
        raise ValueError("photoelectric_anchors needs two energies, or none")
    if "estar" in entry:
        if "radiative_anchors" in entry or "radiative_high_anchors" in entry:
            raise ValueError("a row gives radiative anchors or an estar file, not both")
        if not isinstance(entry["estar"], str):
            raise ValueError("estar must be a file name")
        path = folder / entry["estar"]
        if not path.is_file():
            raise ValueError(f"no ESTAR file {path}")
        values["radiative_anchors"], values["radiative_high_anchors"] = read_estar_radiative(path)
    if "source" in entry:
        if not isinstance(entry["source"], str):
            raise ValueError("source must be text")
        values["source"] = entry["source"]
    return values


def _check_excitation(label: str, energy_ev: float) -> None:
    low, high = _EXCITATION_RANGE_EV
    if not low <= energy_ev <= high:
        raise ValueError(
            f"{label} is {energy_ev:g} eV; mean excitation energies lie between {low:g} and "
            f"{high:g} eV"
        )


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
    if abs(total / 100.0 - 1.0) <= _COMPOSITION_SUM_TOLERANCE:  # per cent
        return tuple((z, fraction / 100.0) for z, fraction in composition)
    if abs(total - 1.0) > _COMPOSITION_SUM_TOLERANCE:
        raise ValueError(f"the mass fractions sum to {total:.6g}, not 1 (or 100 per cent)")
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
