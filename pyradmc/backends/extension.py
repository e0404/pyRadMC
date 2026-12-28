"""Run on a widened cross-section table when the engine's own does not reach the run.

Both engines call :func:`covering_engine` with a run's energy ceiling before they
build anything for the run. When the engine's ``cross_sections`` covers it, the
answer is ``None`` and the run proceeds unchanged. When it is a compiled table that
can be widened (:mod:`pyradmc.data.tabulated.extension`), the answer is a *sibling
engine*: the same engine (grid, field, air, device and scheduling settings) built
over the widened source, to which the run is handed whole. Everything an engine
derives from its source — the flattened tables, the range and Goudsmit-Saunderson
grids, the majorants, the model tables, the air-gap check — is then derived from the
widened table by the ordinary construction path, so nothing can be left over from
the narrow one. The user's source and engine are not modified; the engine only
keeps the sibling, one per widened top, so a loop of runs widens once.

Launch and memory management only (AGENTS.md section 3): which table, and how it is
compiled, is the data layer's business.
"""

from __future__ import annotations

import dataclasses
import logging
import threading
import warnings
from typing import Any, Protocol, TypeVar

from pyradmc.data.interface import DOMAIN_EDGE_RTOL, CrossSectionSource
from pyradmc.data.tabulated.extension import (
    check_launch_domain,
    covering_source,
    extension_e_max,
)

__all__ = ["covering_engine"]

logger = logging.getLogger(__name__)


class _Engine(Protocol):
    """What :func:`covering_engine` reads of an engine (frozen dataclass fields)."""

    @property
    def cross_sections(self) -> CrossSectionSource: ...

    @property
    def _extensions(self) -> dict[float, Any]: ...

    @property
    def _extension_lock(self) -> threading.Lock: ...


EngineT = TypeVar("EngineT", bound=_Engine)


def covering_engine(engine: EngineT, energy: float) -> EngineT | None:
    """Return ``None`` if ``engine``'s source covers ``energy`` MeV, else its widened sibling.

    Raises the domain ``ValueError`` when the source can be neither used nor widened
    (with the recompile advice for a compiled table), and
    :class:`~pyradmc.data.tabulated.extension.TableExtensionError` when a widening
    is possible but its libraries are not cached. The sibling records the widening
    in every result's provenance (``RunProvenance.cross_section_extension``); its
    creation is logged once at INFO.
    """
    source = engine.cross_sections
    if energy <= source.energy_max * (1.0 + DOMAIN_EDGE_RTOL):
        return None
    check_launch_domain(source, energy)  # raises unless the source can be widened
    top = extension_e_max(energy)
    with engine._extension_lock:
        sibling: EngineT | None = engine._extensions.get(top)
        if sibling is None:
            widened = covering_source(source, energy)
            # Shared by every later run on the sibling, so it names the tables, not
            # the run that first needed them.
            note = (
                f"compiled table ending at {source.energy_max:.6g} MeV widened at launch "
                f"to e_max={top:g} MeV (top node {widened.energy_max:.6g} MeV, "
                f"{_entry_name(widened)})"
            )
            # The sibling re-runs the engine's construction checks on the widened
            # source; the exterior-air caveat it would repeat was issued already.
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                sibling = dataclasses.replace(engine, cross_sections=widened)  # type: ignore[type-var]
            object.__setattr__(sibling, "_extension_note", note)
            engine._extensions[top] = sibling
            logger.info("cross sections: a %.6g MeV run ceiling; %s", energy, note)
    return sibling


def _entry_name(source: CrossSectionSource) -> str:
    """Name the widened table by its recipe digest, as the cache does."""
    recipe = getattr(getattr(source, "data", None), "recipe", None)
    return "unrecorded recipe" if recipe is None else f"recipe {recipe.digest()[:16]}"
