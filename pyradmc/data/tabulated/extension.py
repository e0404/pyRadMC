"""Widen a compiled table at launch: the same table, compiled once more, reaching further.

A compiled table ends at its ``e_max`` (30 MeV by default) and the engines refuse a
run whose energy ceiling lies above a source's
:attr:`~pyradmc.data.interface.CrossSectionSource.energy_max`. For a
:class:`~pyradmc.data.tabulated.source.TabulatedCrossSections` whose table carries a
build recipe (:class:`~pyradmc.data.tabulated.recipe.TableRecipe`), the engines ask
this module instead (:func:`covering_source`) and run on **the same table, compiled
wider**: identical stopping strategy, cuts, node rule, materials and libraries, with
only ``e_max`` raised. The user's source object is never touched; the engine runs on
a new source over the wider table.

Same table, just wider
    The compile grids are append-only (:func:`~pyradmc.data.tabulated.precompile.compiled_grids`),
    so the wider table repeats every node of the narrower one, and every value on
    them. That is checked, not assumed: a widened table that does not reproduce the
    user's table bit for bit on its nodes is refused (:class:`TableExtensionError`),
    which catches a compiler that has changed since the user's table was built.
    The lookup spacing comes from the 30 MeV reference span
    (:class:`~pyradmc.data.tabulated.source.TabulatedCrossSections`), so a query
    below the narrower table's top answers bit for bit as the narrower table does.

The e_max ladder
    The widened top is the run's energy ceiling rounded up to the next rung of
    :data:`EXTENSION_LADDER_MEV` — 100, 300 and 1000 MeV — so that runs of nearby
    energies share one cache entry instead of compiling one table each. The ladder
    ends at 1 GeV, where the libraries' coverage is not the limit (EPDL and EEDL
    reach 100 GeV) but the radiative stopping is: the Berger-Seltzer radiative
    interpolation behind the default strategy is anchored on ESTAR, which ends at
    1 GeV. Above it nothing is compiled and the domain error stands.

The cache
    A widened table is compiled once, into ``~/.cache/pyradmc/tables`` (or
    :data:`TABLE_CACHE_ENV`), under the digest of its full recipe — ``e_max``,
    library digests, dtype and compiler included — so two recipes that could
    differ in one value never share a file. An entry is written to a temporary
    file and linked into place, never rewritten: a second process that compiled the
    same entry concurrently keeps the first one's file (the compile is
    deterministic, so they are the same bytes).

No network inside a run
    A launch never downloads. A cache miss needs the EPICS libraries already in the
    build tool's cache (:mod:`~pyradmc.data.tabulated.build`) with their pinned
    SHA-256; otherwise :class:`TableExtensionError` names the command that fetches
    them. A cache hit needs no library at all.
"""

from __future__ import annotations

import dataclasses
import logging
import os
import tempfile
import threading
from collections.abc import Mapping
from pathlib import Path

import numpy as np

from pyradmc.data.interface import DOMAIN_EDGE_RTOL, CrossSectionSource, require_energy_domain
from pyradmc.data.material_table import DEFAULT_MATERIAL_TABLE, MaterialTable
from pyradmc.data.tabulated import build
from pyradmc.data.tabulated.format import FORMAT_VERSION, load_tables, save_tables
from pyradmc.data.tabulated.model import TabulatedData
from pyradmc.data.tabulated.precompile import (
    _COHERENT_GRID_POINTS,
    COMPILED_GRID_E_REF,
    ElectronStoppingStrategy,
    compile_materials,
    compiler_identity,
)
from pyradmc.data.tabulated.recipe import GRID_RULE, TableRecipe
from pyradmc.data.tabulated.source import TabulatedCrossSections

__all__ = [
    "DEFAULT_TABLE_CACHE_DIR",
    "EXTENSION_LADDER_MEV",
    "TABLE_CACHE_ENV",
    "TableExtensionError",
    "cache_entry",
    "check_launch_domain",
    "compile_from_recipe",
    "compiler_identity",
    "covering_source",
    "extended_source",
    "extension_e_max",
    "table_cache_dir",
    "widened_recipe",
]

logger = logging.getLogger(__name__)

EXTENSION_LADDER_MEV: tuple[float, ...] = (100.0, 300.0, 1000.0)
"""Tops (MeV) a table is widened to: the run's ceiling rounded up to the next rung.

Coarse so that cache entries are reused (a 50 and an 80 MeV run share the 100 MeV
table; the VHEE range up to 250 MeV, positron margin included, shares 300 MeV), and
bounded by 1 GeV, where the ESTAR-anchored radiative stopping ends (module
docstring). A wider table costs only compile time and a few MB: the per-run kernel
tables are laid on the run's own energy grid, not on the source's."""

TABLE_CACHE_ENV: str = "PYRADMC_TABLE_CACHE_DIR"
"""Environment variable that relocates the widened-table cache."""

DEFAULT_TABLE_CACHE_DIR: Path = Path.home() / ".cache" / "pyradmc" / "tables"
"""Home of the widened tables, beside the EPICS library and Goudsmit-Saunderson caches."""

_LIBRARIES = ("epdl", "eedl")

_FETCH_COMMAND = "python -m pyradmc.data.tabulated.build --fetch-only"
_REFETCH_COMMAND = "python -m pyradmc.data.tabulated.build --fetch-only --force-download"

_compile_lock = threading.Lock()
"""Serializes cache misses in one process: two threads never compile one entry twice."""


class TableExtensionError(RuntimeError):
    """A table that can be widened could not be: libraries absent, or a mismatch.

    Distinct from the domain ``ValueError``, which says the table *cannot* be
    widened (no recipe, or the run is above :data:`EXTENSION_LADDER_MEV`): this one
    says what to do so that it can.
    """


def table_cache_dir() -> Path:
    """Return the widened-table cache directory: :data:`TABLE_CACHE_ENV`, else the default."""
    override = os.environ.get(TABLE_CACHE_ENV)
    return Path(override) if override else DEFAULT_TABLE_CACHE_DIR


def cache_entry(recipe: TableRecipe) -> Path:
    """Return the cache file a table built to ``recipe`` lives in (whether or not it exists)."""
    return table_cache_dir() / f"table-{recipe.digest()[:16]}.npz"


def extension_e_max(energy: float) -> float:
    """Return the rung of :data:`EXTENSION_LADDER_MEV` a run ceiling of ``energy`` MeV needs.

    Raises the domain ``ValueError`` above the last rung (with the same rounding
    allowance as :func:`~pyradmc.data.interface.require_energy_domain`).
    """
    for rung in EXTENSION_LADDER_MEV:
        if energy <= rung * (1.0 + DOMAIN_EDGE_RTOL):
            return rung
    raise ValueError(
        f"{energy} MeV lies outside the energy domain any compiled table can be widened "
        f"to: the ESTAR-anchored radiative stopping ends at {EXTENSION_LADDER_MEV[-1]:g} MeV."
    )


def widened_recipe(recipe: TableRecipe, e_max: float) -> TableRecipe:
    """Return the recipe of ``recipe``'s table compiled to ``e_max`` by this build, as a file."""
    return dataclasses.replace(
        recipe, e_max=e_max, format_version=FORMAT_VERSION, compiler=compiler_identity()
    )


def compile_from_recipe(
    recipe: TableRecipe,
    libraries: Mapping[str, Path],
    material_table: MaterialTable | None = None,
) -> TabulatedData:
    """Compile the table ``recipe`` describes from the library files ``libraries``.

    ``libraries`` maps ``"epdl"`` and ``"eedl"`` to files already verified against
    the recipe's digests. ``material_table`` holds the materials of a table compiled for
    others than the registry's; the recipe has only their digest. The result is in memory
    (float64); the caller writes it at the recipe's dtype.
    """
    data = compile_materials(
        libraries["epdl"].read_text(encoding="latin-1"),
        libraries["eedl"].read_text(encoding="latin-1"),
        n_materials=len(recipe.materials),
        strategy=ElectronStoppingStrategy(recipe.strategy),
        pcut=recipe.pcut,
        ecut=recipe.ecut,
        e_max=recipe.e_max,
        n_points=recipe.n_points,
        delta_cut=recipe.delta_cut,
        libraries=dict(recipe.libraries),
        material_table=material_table or DEFAULT_MATERIAL_TABLE,
    )
    assert data.recipe is not None
    if (data.materials, data.recipe.materials_digest) != (
        recipe.materials,
        recipe.materials_digest,
    ):
        raise TableExtensionError(
            f"the materials now compile as {data.materials}, but the table was compiled for "
            f"{recipe.materials} or for other values of them; recompile it with this pyradmc"
        )
    return data


def check_launch_domain(source: CrossSectionSource, energy: float) -> None:
    """Raise unless ``source`` covers ``energy`` or can be widened to cover it.

    The engines' first check, made before anything else about a run is validated:
    it refuses exactly what :func:`covering_source` would refuse, with the same
    message, and compiles nothing.
    """
    if _covers(source, energy):
        return
    if not isinstance(source, TabulatedCrossSections):
        require_energy_domain(source, energy)
        return
    _rebuildable_recipe(source, energy)


def covering_source(source: CrossSectionSource, energy: float) -> CrossSectionSource:
    """Return a source over ``source``'s data that covers ``energy`` MeV.

    ``source`` itself when its domain reaches ``energy``; the widened table
    (:func:`extended_source`) when it is a tabulated source carrying a recipe; and
    otherwise the domain ``ValueError`` of
    :func:`~pyradmc.data.interface.require_energy_domain`, which for a tabulated
    table says how to recompile it.
    """
    if _covers(source, energy):
        return source
    if not isinstance(source, TabulatedCrossSections):
        require_energy_domain(source, energy)
        return source  # pragma: no cover - require_energy_domain raised
    return extended_source(source, energy)


def extended_source(source: TabulatedCrossSections, energy: float) -> TabulatedCrossSections:
    """Return ``source``'s table widened to the ladder rung above ``energy`` MeV.

    Loads the widened table from the cache, or compiles it there once from the
    cached libraries; checks that it reproduces ``source``'s table on every node;
    and wraps it in a new source with ``source``'s geometry declaration.
    ``source`` is not modified.

    Raises
    ------
    ValueError
        The domain error: ``source``'s table carries no usable recipe, or
        ``energy`` lies above :data:`EXTENSION_LADDER_MEV`.
    TableExtensionError
        The libraries a compile needs are not cached or fail their checksum, or the
        widened table does not reproduce ``source``'s.
    """
    recipe = _rebuildable_recipe(source, energy)
    target = widened_recipe(recipe, extension_e_max(energy))
    path = cache_entry(target)
    with _compile_lock:
        if not path.is_file():
            libraries = _cached_libraries(target)
            logger.info(
                "compiling the cross-section table wider, to e_max=%g MeV, for a %g MeV "
                "run (once; cached as %s)",
                target.e_max,
                energy,
                path,
            )
            compiled = compile_from_recipe(target, libraries, source.data.material_table)
            _write_entry(compiled, path, target.dtype)
        else:
            logger.info(
                "using the cross-section table widened to %g MeV from %s", target.e_max, path
            )
        data = _load_entry(path, target)
    _require_same_table(source.data, data, path)
    return TabulatedCrossSections(data, geometry_densities=source.geometry_densities)


# -- internals -------------------------------------------------------------------


def _covers(source: CrossSectionSource, energy: float) -> bool:
    return energy <= source.energy_max * (1.0 + DOMAIN_EDGE_RTOL)


def _domain_error(source: CrossSectionSource, energy: float, advice: str) -> ValueError:
    """Return the domain error of :func:`require_energy_domain` with ``advice`` appended."""
    try:
        require_energy_domain(source, energy)
    except ValueError as exc:
        return ValueError(f"{exc} {advice}")
    return ValueError(advice)  # pragma: no cover - only called above the domain


def _recompile_advice(energy: float) -> str:
    target = f"{extension_e_max(energy):g}" if energy <= EXTENSION_LADDER_MEV[-1] else "<MeV>"
    return (
        "Recompile the table to cover it: python -m pyradmc.data.tabulated.build "
        f"--output <table>.npz --e-max {target}"
    )


def _rebuildable_recipe(source: TabulatedCrossSections, energy: float) -> TableRecipe:
    """Return ``source``'s recipe if this build can compile it wider; raise the domain error."""
    if energy > EXTENSION_LADDER_MEV[-1] * (1.0 + DOMAIN_EDGE_RTOL):
        raise _domain_error(
            source,
            energy,
            f"No compiled table is widened above {EXTENSION_LADDER_MEV[-1]:g} MeV, where "
            "the ESTAR-anchored radiative stopping ends.",
        )
    recipe = source.data.recipe
    reason = None
    pinned = tuple(sorted((which, build.LIBRARY_SHA256[which]) for which in _LIBRARIES))
    if recipe is None:
        reason = "it carries no build recipe (it was compiled before pyradmc recorded one)"
    elif not recipe.libraries:
        reason = "its recipe does not name the library files it was compiled from"
    elif recipe.libraries != pinned:
        reason = "it was compiled from EPICS libraries this release does not pin"
    elif (
        recipe.grid_rule != GRID_RULE
        or recipe.grid_e_ref != COMPILED_GRID_E_REF
        or recipe.coherent_points != _COHERENT_GRID_POINTS
        or recipe.strategy not in {s.value for s in ElectronStoppingStrategy}
    ):
        reason = "its recipe names a grid or strategy this release does not compile"
    if reason is not None or recipe is None:
        raise _domain_error(
            source, energy, f"It cannot be widened at launch: {reason}. {_recompile_advice(energy)}"
        )
    return recipe


def _cached_libraries(recipe: TableRecipe) -> dict[str, Path]:
    """Return the verified cached library files ``recipe`` names; never downloads."""
    paths = {which: build.library_path(which) for which in _LIBRARIES}
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise TableExtensionError(
            "compiling the cross-section table wider needs the EPICS libraries, which are "
            f"not cached ({', '.join(missing)}). A run never downloads; fetch them once "
            f"with:\n  {_FETCH_COMMAND}"
        )
    # The recipe's digests are the pinned ones (_rebuildable_recipe), so checking each
    # file against its pin is checking it against the recipe.
    for which, path in paths.items():
        try:
            build._require_digest(which, build._file_digest(path), source="cached")
        except build.LibraryChecksumError as exc:
            raise TableExtensionError(
                f"{exc}\nThe cached library fails its pinned SHA-256, so the table is not "
                f"widened from it. Fetch it again with:\n  {_REFETCH_COMMAND}"
            ) from exc
    return paths


def _write_entry(data: TabulatedData, path: Path, dtype: str) -> None:
    """Write ``data`` to ``path`` atomically, never over an existing entry."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary_name = tempfile.mkstemp(
        prefix=f"{path.stem}.", suffix=".partial", dir=path.parent
    )
    os.close(handle)
    temporary = Path(temporary_name)
    try:
        save_tables(data, temporary, dtype=np.dtype(dtype).type)
        try:
            os.link(temporary, path)  # fails if the entry exists: it is never rewritten
        except FileExistsError:
            pass  # another process compiled the same (deterministic) entry first
        except OSError:  # a filesystem without hard links
            if not path.exists():
                temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _load_entry(path: Path, recipe: TableRecipe) -> TabulatedData:
    """Load a cache entry and check that it holds the table its name promises."""
    try:
        data = load_tables(path)
    except Exception as exc:  # an unreadable entry is reported, never overwritten
        raise TableExtensionError(
            f"the cached widened table {path} cannot be read ({exc}); delete it and run again"
        ) from exc
    if data.recipe != recipe:
        raise TableExtensionError(
            f"the cached widened table {path} does not hold the recipe its name promises; "
            "delete it and run again"
        )
    return data


def _require_same_table(original: TabulatedData, wide: TabulatedData, path: Path) -> None:
    """Raise unless ``wide`` repeats every node and value of ``original``, bit for bit."""
    n_p = original.photon_energies.size
    n_e = original.electron_energies.size
    pairs: list[tuple[str, np.ndarray, np.ndarray | None]] = [
        ("photon_energies", original.photon_energies, wide.photon_energies[:n_p]),
        ("electron_energies", original.electron_energies, wide.electron_energies[:n_e]),
    ]
    for process, values in original.mu_over_rho.items():
        widened = wide.mu_over_rho.get(process)
        prefix = None if widened is None else widened[:, :n_p]
        pairs.append((f"mu_over_rho[{process}]", values, prefix))
    for name in (
        "restricted_stopping",
        "radiative_stopping",
        "moller",
        "csda_range",
        "scattering_power",
    ):
        pairs.append((name, getattr(original, name), getattr(wide, name)[:, :n_e]))
    if original.coherent_x is not None and original.coherent_cumulative is not None:
        n_x = original.coherent_x.size
        has = wide.coherent_x is not None and wide.coherent_cumulative is not None
        pairs.append(("coherent_x", original.coherent_x, wide.coherent_x[:n_x] if has else None))  # type: ignore[index]
        pairs.append(
            (
                "coherent_cumulative",
                original.coherent_cumulative,
                wide.coherent_cumulative[:, :n_x] if has else None,  # type: ignore[index]
            )
        )
    differs = [
        name
        for name, left, right in pairs
        if right is None
        or left.shape != right.shape
        or left.dtype != right.dtype
        or not np.array_equal(left, right)
    ]
    if set(wide.mu_over_rho) != set(original.mu_over_rho):
        differs.append("photon channels")
    if original.delta_cut != wide.delta_cut or (
        original.materials,
        original.material_table,
    ) != (wide.materials, wide.material_table):
        differs.append("delta_cut or materials")
    if differs:
        top = "<MeV>" if wide.recipe is None else f"{wide.recipe.e_max:g}"
        raise TableExtensionError(
            f"the widened table {path} does not reproduce the compiled table below its "
            f"top ({', '.join(differs)} differ): this pyradmc compiles it differently from "
            "the build that made it. Recompile the table with this pyradmc: "
            f"python -m pyradmc.data.tabulated.build --output <table>.npz --e-max {top}"
        )
