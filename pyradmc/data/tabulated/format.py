"""The internal compiled-table format: a versioned NumPy ``.npz`` container.

Small by nature (a material is tens of kilobytes), so the goal is not compactness
but a fast, dependency-light load that leaves the runtime with ready arrays and no
physics to assemble. The float dtype of the *value* tables is chosen at *compile* time
— recompiling the same source at reduced precision is one argument — while the loader is
agnostic to which dtype it finds. The energy grids are always stored at float64: they
are interpolation abscissae, not bulk data. A JSON manifest carries the format version,
provenance, ``delta_cut`` and the material/process lists needed to rebuild the model.

The manifest also carries the table's build recipe
(:class:`~pyradmc.data.tabulated.recipe.TableRecipe`) under the optional key
``"recipe"``, stamped with the dtype and format version it was written at. The key is
optional rather than a new format version: a file without it (compiled before
recipes existed) loads exactly as before and simply cannot be widened at launch, and a
build that predates recipes still reads a file that has one.

A table compiled for other materials than the registry's carries them in full under the
optional key ``"material_table"``, so the file says what its rows are without a database.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np

from pyradmc.data.material_table import MaterialTable
from pyradmc.data.tabulated.model import TabulatedData
from pyradmc.data.tabulated.recipe import TableRecipe

__all__ = ["FORMAT_VERSION", "load_tables", "save_tables"]

# Version 2 changes ``scattering_power`` from an unrestricted EEDL elastic
# moment to the Class-II total at ``delta_cut``. Reject version-1 files rather
# than silently omitting the condensed soft-electron contribution.
# Version 3 adds EEDL's forward elastic tail beyond 1 - mu = 1e-6 to the nuclear
# scattering power (up to ~40 % more at 200 MeV); version-2 files lack it.
# Version 4 carries the nuclear scattering power between EEDL's angular nodes by
# the screened-Rutherford energy dependence; version-3 files read water 1.1-1.27x
# too high at 1-6 MeV (EEDL's 0.256 -> 10 MeV angular gap).
# Version 5 drops a conduction term water does not have from its collision stopping
# power; version-4 files read it up to 0.5 % too low below 0.5 MeV.
FORMAT_VERSION = 5

_ELECTRON_FIELDS = (
    "restricted_stopping",
    "radiative_stopping",
    "moller",
    "csda_range",
    "scattering_power",
)


def save_tables(data: TabulatedData, path: Path | str, *, dtype: type = np.float32) -> Path:
    """Write ``data`` to ``path`` as a versioned ``.npz``; return the path written.

    Every float array is stored at ``dtype``; the manifest records everything
    needed to reconstruct the :class:`TabulatedData` without pickling.
    """
    path = Path(path)
    processes = sorted(data.mu_over_rho)
    # Energy grids stay float64: they are the interpolation abscissae, and the loader's
    # O(1) lookup assumes a perfectly uniform log spacing that a reduced dtype would
    # perturb (breaking the geometric-grid check and drifting lookup indices). The dtype
    # knob compresses the bulk value tables only.
    arrays: dict[str, np.ndarray] = {
        "photon_energies": data.photon_energies.astype(np.float64),
        "electron_energies": data.electron_energies.astype(np.float64),
    }
    for proc in processes:
        arrays[f"mu_{proc}"] = data.mu_over_rho[proc].astype(dtype)
    for field in _ELECTRON_FIELDS:
        arrays[field] = getattr(data, field).astype(dtype)
    has_coherent = data.coherent_x is not None and data.coherent_cumulative is not None
    if data.coherent_x is not None and data.coherent_cumulative is not None:
        arrays["coherent_x"] = data.coherent_x.astype(np.float64)  # abscissa: full precision
        arrays["coherent_cumulative"] = data.coherent_cumulative.astype(dtype)
    manifest = {
        "version": FORMAT_VERSION,
        "provenance": data.provenance,
        "delta_cut": data.delta_cut,
        "materials": list(data.materials),
        "processes": processes,
        "has_coherent": has_coherent,
    }
    if data.recipe is not None:
        stamped = dataclasses.replace(
            data.recipe, dtype=np.dtype(dtype).name, format_version=FORMAT_VERSION
        )
        manifest["recipe"] = stamped.to_dict()
    if data.material_table is not None:
        manifest["material_table"] = data.material_table.to_dict()
    arrays["_manifest"] = np.array(json.dumps(manifest))
    with path.open("wb") as handle:
        # numpy's savez stub mistypes the **kwargs of named arrays; the call is valid.
        np.savez(handle, **arrays)  # type: ignore[arg-type]
    return path


def load_tables(path: Path | str) -> TabulatedData:
    """Read a compiled-table file back into :class:`TabulatedData`."""
    path = Path(path)
    with np.load(path, allow_pickle=False) as npz:
        manifest = json.loads(str(npz["_manifest"].item()))
        if manifest["version"] != FORMAT_VERSION:
            raise ValueError(
                f"unsupported compiled-table format version {manifest['version']}; "
                f"this build reads version {FORMAT_VERSION}. Recompile from source."
            )
        recipe = manifest.get("recipe")
        rows = manifest.get("material_table")
        return TabulatedData(
            photon_energies=npz["photon_energies"],
            mu_over_rho={proc: npz[f"mu_{proc}"] for proc in manifest["processes"]},
            electron_energies=npz["electron_energies"],
            restricted_stopping=npz["restricted_stopping"],
            radiative_stopping=npz["radiative_stopping"],
            moller=npz["moller"],
            csda_range=npz["csda_range"],
            scattering_power=npz["scattering_power"],
            delta_cut=float(manifest["delta_cut"]),
            materials=tuple(manifest["materials"]),
            provenance=str(manifest["provenance"]),
            coherent_x=npz["coherent_x"] if manifest.get("has_coherent") else None,
            coherent_cumulative=(
                npz["coherent_cumulative"] if manifest.get("has_coherent") else None
            ),
            recipe=None if recipe is None else TableRecipe.from_dict(recipe),
            material_table=None if rows is None else MaterialTable.from_dict(rows),
        )
