"""The build recipe a compiled table carries: everything needed to build it again, wider.

A compiled table is fixed at its ``e_max``. A run that needs more must not get a
*different* table — one compiled with another stopping strategy, other cuts, other
nodes or another library — only the same table reaching further. The recipe is the
machine-readable statement of "the same table": every input of
:func:`~pyradmc.data.tabulated.precompile.compile_materials` plus what the saved file
adds (the value dtype and the format version), and the identity of the libraries it
was compiled from. It travels in the file's manifest
(:mod:`~pyradmc.data.tabulated.format`), and its :meth:`TableRecipe.digest` is the
content address of a widened table in the extension cache
(:mod:`~pyradmc.data.tabulated.extension`).

The grid rule ``"extendable-log"`` is the one of
:func:`~pyradmc.data.tabulated.precompile.compiled_grids`: photon nodes from
``pcut / 2`` and electron nodes from ``ecut / 2``, ``n_points`` of them over the
reference span up to ``grid_e_ref``, appended above it at the same log spacing up to
``e_max``; the coherent momentum-transfer grid has ``coherent_points`` nodes over
``1e-7`` to ``1`` of the backscatter transfer at ``grid_e_ref``, appended likewise.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass

__all__ = ["GRID_RULE", "RECIPE_VERSION", "TableRecipe"]

RECIPE_VERSION: int = 1
"""Schema version of the serialized recipe; a reader refuses one it does not know."""

GRID_RULE: str = "extendable-log"
"""The only grid rule a compile uses; see the module docstring."""


@dataclass(frozen=True)
class TableRecipe:
    """How a compiled table was built; see the module docstring.

    Attributes
    ----------
    strategy
        The electron stopping strategy
        (:class:`~pyradmc.data.tabulated.precompile.ElectronStoppingStrategy` value).
    pcut, ecut, delta_cut
        Photon and electron cutoffs the grids are anchored at, and the delta-ray
        cut the restricted quantities were integrated at, in MeV.
    n_points
        Nodes of each energy grid's reference span.
    grid_e_ref
        Top of the reference span (MeV); with ``n_points`` it fixes the spacing.
    coherent_points
        Nodes of the coherent momentum-transfer grid's reference span.
    e_max
        The energy the compile was asked to reach (MeV); the grids end at the
        first node at or above it.
    materials
        Names of the compiled rows.
    materials_digest
        :meth:`~pyradmc.data.material_table.MaterialTable.digest` of the rows, or empty
        for a registry prefix. An empty one is left out of :meth:`to_dict`, so recipes
        of registry tables read and digest as they did before tables existed.
    libraries
        ``(library, SHA-256 of its file)`` pairs, sorted (``"eedl"``, ``"epdl"``):
        the bytes the table was compiled from. Empty when the compile was not told
        (a table compiled from text in memory); such a table cannot be rebuilt.
    dtype
        Float dtype of the value tables: ``"float64"`` in memory, the save dtype in
        a file.
    format_version
        :data:`~pyradmc.data.tabulated.format.FORMAT_VERSION` of the file the table
        was written as (0 before it was written).
    compiler
        The build that compiled it (``"pyradmc <version>"``).
    grid_rule
        :data:`GRID_RULE`.
    recipe_version
        :data:`RECIPE_VERSION`.
    """

    strategy: str
    pcut: float
    ecut: float
    delta_cut: float
    n_points: int
    grid_e_ref: float
    coherent_points: int
    e_max: float
    materials: tuple[str, ...]
    libraries: tuple[tuple[str, str], ...] = ()
    dtype: str = "float64"
    format_version: int = 0
    compiler: str = ""
    grid_rule: str = GRID_RULE
    recipe_version: int = RECIPE_VERSION
    materials_digest: str = ""

    def to_dict(self) -> dict[str, object]:
        """Return the recipe as plain JSON-serializable values.

        Floats serialize through ``repr``, which round-trips them exactly, so a
        recipe read back compares equal and digests identically.
        """
        raw = asdict(self)
        raw["materials"] = list(self.materials)
        raw["libraries"] = dict(self.libraries)
        if not self.materials_digest:
            del raw["materials_digest"]
        return raw

    @classmethod
    def from_dict(cls, raw: dict[str, object]) -> TableRecipe:
        """Rebuild a recipe from :meth:`to_dict` output, refusing an unknown schema."""
        version = raw.get("recipe_version")
        if version != RECIPE_VERSION:
            raise ValueError(
                f"unsupported table recipe version {version!r}; this build reads "
                f"version {RECIPE_VERSION}"
            )
        fields = dict(raw)
        materials = fields.pop("materials")
        libraries = fields.pop("libraries")
        if not isinstance(materials, list) or not isinstance(libraries, dict):
            raise ValueError("malformed table recipe: materials or libraries")
        return cls(
            materials=tuple(str(name) for name in materials),
            libraries=tuple(sorted((str(k), str(v)) for k, v in libraries.items())),
            **fields,  # type: ignore[arg-type]
        )

    def digest(self) -> str:
        """SHA-256 of the canonical JSON of the whole recipe: the table's content address.

        Canonical means sorted keys and no insignificant whitespace, so the digest
        is the same in every process and on every platform for equal recipes. Every
        field enters it, ``e_max``, ``dtype`` and ``compiler`` included: two tables
        that could differ in a single value never share a key.
        """
        canonical = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
