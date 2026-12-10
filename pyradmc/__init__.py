"""pyradmc: fast photon and electron Monte Carlo for beamlet-resolved treatment planning.

See AGENTS.md for the development contract.

This module is the public API: everything named in ``__all__`` is supported and
versioned, and everything else is an implementation detail that may move between
releases. Physical constants and defaults that are accuracy-defining live here too,
so that there is exactly one place to change them and so that a change is visible in
a diff. They are not tuning knobs; see AGENTS.md section 2.8.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

__version__ = "0.2.1"

# --- accuracy-defining defaults ------------------------------------------------
# Changing any of these requires a test demonstrating the dosimetric effect.

ECUT_MEV: float = 0.200
"""Electron transport and production cutoff, kinetic energy in MeV (DPM default)."""

PCUT_MEV: float = 0.050
"""Photon transport cutoff in MeV. Below this, energy is deposited locally."""

DIJ_TRUNCATION_RELATIVE: float = 1.0e-4
"""Dij column truncation for photon beamlets, relative to the column's maximum.

This biases the low-dose tail, which is where NTCP and LET-guided objectives operate.
It is tested against DVH endpoints, never against a matrix norm. A source that starts
electrons or positrons gets :data:`DIJ_TRUNCATION_RELATIVE_CHARGED`, currently the
same value.

Measured on TG-119 (6 MV, 5 mm bixels, 3 mm voxels, nine fields) at realistic
statistics, 1e5 to 5e5 histories per beamlet: the hard cut at the former 1e-3 removed
3 to 8 % of the target dose (plateau near 9 % above 1e6), and a plan optimized on it
delivered 5 to 6 % more to the target than it showed. At 1e-4 the target and core
move by at most 0.24 % of the prescription (0.5 % at the plateau), and by at most
0.05 % in a lung plan. The low-dose bands still read low (1-10 % of Rx: 2 to 7 % at
2e5 to 4e5), and the matrix holds about 9 times the entries of 1e-3 at 4e5
(docs/decisions.md, "Photon Dij truncation on a clinical plan"; maintainer decision
2026-12-10).
"""

DIJ_TRUNCATION_RELATIVE_CHARGED: float = 1.0e-4
"""Dij column truncation for beamlets that start electrons or positrons.

Measured on VHEE spots (50-250 MeV, 2.5 mm voxels, 400-spot plans): the hard cut at
1e-3 under-doses the target by a fixed 1.1-2.1 % of the prescription at 100-250 MeV
and drops 3-5 % of the integral dose; at 1e-4 the target moves by under 0.1 % and the
integral by about 0.4 %, at 2.1-3.3 times the entries (docs/decisions.md, "Dij size
and truncation at VHEE energies"; maintainer decision 2026-12-04). Equal to
:data:`DIJ_TRUNCATION_RELATIVE` since 2026-12-10; kept separate so that the two
modalities can again differ by a measured decision. Resolved per call by
:func:`pyradmc.scoring.dij.resolve_truncation`.
"""

HIGH_ENERGY_PHYSICS_THRESHOLD_MEV: float = 30.0
"""Maximum source energy above which ``"auto"`` physics selects the high-energy models.

Read by :func:`pyradmc.physics_options.resolve_physics`: a run whose source can emit
above this resolves each ``"auto"`` process to its high-energy model, a run at or
below it to its clinical model. Accuracy-defining in the sense of AGENTS.md 2.8: it
decides which physics a run near it computes.

**Provisional.** 30 MeV is the ceiling the default tabulated data is compiled to,
i.e. the edge of what the clinical models are validated over; it has not been
derived from a dosimetric comparison of the two model sets. It takes effect for all
three processes: above it ``"auto"`` selects ``"bethe-heitler"`` bremsstrahlung,
``"bethe-heitler"`` pair sharing and the ``"bhabha-in-flight"`` positron, at or below
it ``"thin-target"``, ``"uniform-split"`` and ``"moller-at-rest"``. The models of each
process differ measurably on *both* sides of it (bremsstrahlung: the depth of
half-maximum dose of an electron beam in water moves shallower by 1.0 mm at 20 MeV,
``examples/bremsstrahlung_model_demo.py``, and by 2.8 mm at 40 MeV,
``tests/validation/test_bethe_heitler_high_energy.py``; pair and positron: percent-level
changes of an 18 MeV photon depth dose, ``examples/pair_positron_model_demo.py``), so
where the switch sits — and whether the clinical side should switch too — is a decision
the maintainer has still to take with a benchmark, not a property of 30 MeV. No
shipped analytic run reaches it: that source's energy domain ends at 20 MeV.
"""

# --- variance-reduction parameters -------------------------------------
# Russian roulette on low-energy photons (see pyradmc.physics.roulette and the
# transport loops). Unbiased by construction — these change realizations and
# efficiency, never expectations; unbiasedness is test-pinned against a
# roulette-free run. They are still fixed project-wide values, not per-run options
# (AGENTS.md 2.10: the per-run physics choice is PhysicsOptions and nothing else).

PHOTON_ROULETTE_MEV: float = 0.5
"""Photons below this energy play Russian roulette at their creation or scatter.

Chosen just below the 511 keV annihilation line so the photons of an annihilation
at rest are exempt. Under the ``"bhabha-in-flight"`` positron model the softer
photon of an annihilation *in flight* can be as low as 256 keV; it plays the game
like any other photon born below the threshold, with the same signed ledger entry,
so the energy books stay exact.
"""

PHOTON_ROULETTE_SURVIVAL: float = 0.5
"""Survival probability per game; a survivor's weight is boosted by its inverse."""

PHOTON_ROULETTE_WEIGHT_CAP: float = 4.0
"""No roulette at or above this weight *magnitude* (the weight-window ceiling).

Caps the boost cascade at two consecutive survivals (1 -> 2 -> 4), bounding the
graininess a single high-weight deposit can leave in the low-dose tail. Compared
with ``abs(w)``, so a negative-weight history (a derivative estimator's signed
weight) stops at -4 exactly as a positive one stops at 4.
"""

PHOTON_SPLIT_N: int = 1
"""Compton splitting multiplicity at a *primary* photon's first Compton scatter.

``N = 1`` is **splitting off — the shipped configuration.** At N == 1 the
primary Comptons into a single full-weight copy, i.e. exactly analog transport.
For ``N > 1`` the primary's Compton final state is sampled N times, each copy
(scattered photon + recoil electron) carrying weight ``1 / N``: N independent
samples of the dominant scatter source, exactly unbiased and energy-conserving
per realization, with cost growing about linearly in N. Only the primary
splits, so the population is bounded and the soft-photon roulette culls the
degraded copies.

This is a variance-reduction efficiency knob, not accuracy-defining: it changes
realizations and cost, never expectations. Correctness of the ``N > 1`` path
(unbiasedness, energy books, N-fold fair copies, variance reduction) is
test-pinned with N = 2 as the instrument, so the mechanism stays validated
though it is dormant.

**Why it ships off (measured).** For the analytic-water
Dij, splitting does not earn its keep: the figure of merit ``1/(sigma^2*time)``
is < 1 on the reference CPU (variance falls to ~0.67 in the high/mid-dose
region but cost rises ~1.7x) and roughly neutral on the GPU (a warp retires
with its longest thread). Worse, it does **not** help the low-dose tail — the
Dij's NTCP/LET region — because that tail is fed by rare wide-angle multiple
scatters that uniform primary splitting cannot target; splitting deeper only
degrades the FOM further (measured).

**Re-measured on a phase-space source, it still ships off.** On
now-stable-power hardware the FOM ratio split/no-split was 0.75, 0.48, 0.28 at
N = 2, 4, 8 — worse, monotonically. First-Compton splitting decorrelates copies
only after that scatter (variance saturates far below 1/N) while cost grows
~linearly, and emitting a phase-space primary is as cheap as an analytic beam,
so the cost structure matches. The N > 1 path stays retained and N=2-pinned. See
docs/decisions.md for the full record and the emission-time-splitting alternative.
"""

# --- physical constants --------------------------------------------------------

ELECTRON_MASS_MEV: float = 0.510_998_950_69
"""Electron rest mass energy in MeV (CODATA 2022)."""

MEV_C_PER_TESLA_CM: float = 2.997_924_58
"""Magnetic rigidity unit: ``p[MeV/c] = this * B[T] * r[cm]`` for unit charge.

Exact by SI definition: ``p = e B r`` with ``p`` in MeV/c is ``p[MeV/c] = c B r / 1e6``
with ``c = 299 792 458 m/s`` and ``r`` in metres, i.e. ``2.99792458 B[T] r[cm]``. Used
by :mod:`pyradmc.physics.lorentz` for the gyroradius of electrons and positrons in a
static field; it lives here, next to the electron mass, so the two constants that fix
the curvature scale are in one place."""

GY_PER_MEV_PER_G: float = 1.602_176_634e-10
"""Absolute-dose calibration: 1 MeV/g = this many gray.

Exact by SI definition: 1 MeV = e x 1e6 J with the elementary charge fixed at
1.602176634e-19 C (SI 2019), and per gram -> per kilogram is 1e3. The engines
score dose in MeV/g per emitted history; a planning consumer multiplies by this
constant for Gy per history and applies its own particles-per-MU scaling on top
(see :meth:`pyradmc.scoring.dij.DijResult.dose_csc`)."""

RAYLEIGH_MOMENTUM_TRANSFER_PER_MEV: float = 80.65543
"""Coherent-scattering momentum-transfer coefficient: the tabulated form-factor abscissa
is ``x [1/angstrom] = this * E[MeV] * sin(theta/2)``, i.e. ``1/hc`` with
``hc = 0.012_398_42 MeV*angstrom`` (CODATA 2022). EPDL MF=27 tabulates ``F`` against ``x``."""

# --- public API ----------------------------------------------------------------
# Re-exported lazily (PEP 562). ``import pyradmc`` must stay cheap and dependency-free:
# a consumer that wants only the constants must not pay for NumPy, and a core-only
# install (no ``warp`` extra) must not fail at import merely because ``WarpEngine`` is
# a public name. The ``TYPE_CHECKING`` block below is what mypy and IDEs resolve
# against; ``_LAZY_EXPORTS`` is what actually runs.
#
# Names NOT promoted here are still importable from their modules, but they are not
# the public API: beam-limiting devices (``pyradmc.geometry.collimation``), the
# treatment-head pre-solve (``pyradmc.geometry.head``), the CT adapter
# (``pyradmc.adapters.ct``), the tabulated-table precompiler
# (``pyradmc.data.tabulated``) and the toy optimizer (``pyradmc.study``) are
# documented at subpackage level because each is a coherent subsystem with its own
# vocabulary, not a name a first script reaches for.

if TYPE_CHECKING:
    from pyradmc.backends.ref.engine import ReferenceEngine
    from pyradmc.backends.results import TransportResult
    from pyradmc.backends.warp.engine import WarpEngine
    from pyradmc.data.analytic import AnalyticCrossSections
    from pyradmc.data.interface import CrossSectionSource, PhotonProcess
    from pyradmc.data.materials import (
        ADIPOSE,
        AIR,
        CORTICAL_BONE,
        LUNG,
        MATERIALS,
        TUNGSTEN,
        WATER,
        MaterialData,
    )
    from pyradmc.data.tabulated.source import TabulatedCrossSections
    from pyradmc.geometry.air_gap import AirGap
    from pyradmc.geometry.electron_spot import (
        EmittanceElectronSpotBeamletSource,
        EmittanceElectronSpotSource,
        GaussianElectronSpotBeamletSource,
        GaussianElectronSpotSource,
    )
    from pyradmc.geometry.exterior import ExteriorAirMap
    from pyradmc.geometry.field import MagneticField
    from pyradmc.geometry.fluence import RadialFluence
    from pyradmc.geometry.grid import VoxelGrid
    from pyradmc.geometry.phasespace import InMemoryPhaseSpaceSource, PhaseSpaceSource
    from pyradmc.geometry.source import (
        BeamletGridSource,
        BeamletSource,
        CompositeBeamletSource,
        CompositeSource,
        GaussianSpotBeamletSource,
        GaussianSpotBeamSource,
        ParallelBeamSource,
        PencilBeamSource,
        Primary,
        PrimaryFluenceBeamletSource,
        PrimaryFluenceBeamSource,
        Source,
        SpectralBeamletSource,
        SpectralBeamSource,
    )
    from pyradmc.geometry.spectrum import ALI_ROGERS_BEAMS, Spectrum, ali_rogers_mv
    from pyradmc.physics_options import PhysicsOptions
    from pyradmc.rng.host import HostRNG
    from pyradmc.scoring.cylinder import (
        CylindricalScoringGrid,
        geometric_edges,
        graded_edges,
        uniform_edges,
    )
    from pyradmc.scoring.dij import DijResult
    from pyradmc.scoring.grid import ScoringGrid

_LAZY_EXPORTS: dict[str, str] = {
    "AirGap": "pyradmc.geometry.air_gap",
    "EmittanceElectronSpotBeamletSource": "pyradmc.geometry.electron_spot",
    "EmittanceElectronSpotSource": "pyradmc.geometry.electron_spot",
    "GaussianElectronSpotBeamletSource": "pyradmc.geometry.electron_spot",
    "GaussianElectronSpotSource": "pyradmc.geometry.electron_spot",
    "ADIPOSE": "pyradmc.data.materials",
    "AIR": "pyradmc.data.materials",
    "ALI_ROGERS_BEAMS": "pyradmc.geometry.spectrum",
    "AnalyticCrossSections": "pyradmc.data.analytic",
    "BeamletGridSource": "pyradmc.geometry.source",
    "BeamletSource": "pyradmc.geometry.source",
    "CORTICAL_BONE": "pyradmc.data.materials",
    "CompositeBeamletSource": "pyradmc.geometry.source",
    "CompositeSource": "pyradmc.geometry.source",
    "CrossSectionSource": "pyradmc.data.interface",
    "CylindricalScoringGrid": "pyradmc.scoring.cylinder",
    "DijResult": "pyradmc.scoring.dij",
    "GaussianSpotBeamSource": "pyradmc.geometry.source",
    "ExteriorAirMap": "pyradmc.geometry.exterior",
    "GaussianSpotBeamletSource": "pyradmc.geometry.source",
    "HostRNG": "pyradmc.rng.host",
    "InMemoryPhaseSpaceSource": "pyradmc.geometry.phasespace",
    "LUNG": "pyradmc.data.materials",
    "MATERIALS": "pyradmc.data.materials",
    "MagneticField": "pyradmc.geometry.field",
    "MaterialData": "pyradmc.data.materials",
    "ParallelBeamSource": "pyradmc.geometry.source",
    "PencilBeamSource": "pyradmc.geometry.source",
    "PhaseSpaceSource": "pyradmc.geometry.phasespace",
    "PhotonProcess": "pyradmc.data.interface",
    "PhysicsOptions": "pyradmc.physics_options",
    "Primary": "pyradmc.geometry.source",
    "PrimaryFluenceBeamSource": "pyradmc.geometry.source",
    "PrimaryFluenceBeamletSource": "pyradmc.geometry.source",
    "RadialFluence": "pyradmc.geometry.fluence",
    "ReferenceEngine": "pyradmc.backends.ref.engine",
    "ScoringGrid": "pyradmc.scoring.grid",
    "Source": "pyradmc.geometry.source",
    "Spectrum": "pyradmc.geometry.spectrum",
    "SpectralBeamSource": "pyradmc.geometry.source",
    "SpectralBeamletSource": "pyradmc.geometry.source",
    "TUNGSTEN": "pyradmc.data.materials",
    "TabulatedCrossSections": "pyradmc.data.tabulated.source",
    "TransportResult": "pyradmc.backends.results",
    "VoxelGrid": "pyradmc.geometry.grid",
    "WATER": "pyradmc.data.materials",
    "WarpEngine": "pyradmc.backends.warp.engine",
    "ali_rogers_mv": "pyradmc.geometry.spectrum",
    "geometric_edges": "pyradmc.scoring.cylinder",
    "graded_edges": "pyradmc.scoring.cylinder",
    "uniform_edges": "pyradmc.scoring.cylinder",
}

# Third-party module whose absence means an optional extra is not installed -> the
# extra that provides it. Only consulted when the import actually failed on that
# module, so a genuine ImportError from inside our own code still propagates as-is.
_EXTRA_FOR_MISSING_MODULE: dict[str, str] = {"warp": "warp", "SimpleITK": "ct"}


def __getattr__(name: str) -> Any:
    """Resolve a public name on first access, then cache it in the module globals."""
    module_name = _LAZY_EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    try:
        module = importlib.import_module(module_name)
    except ImportError as exc:
        missing = (getattr(exc, "name", "") or "").split(".")[0]
        extra = _EXTRA_FOR_MISSING_MODULE.get(missing)
        if extra is None:
            raise
        raise ImportError(
            f"pyradmc.{name} needs the optional {extra!r} extra: pip install 'pyradmc[{extra}]'"
        ) from exc
    value = getattr(module, name)
    globals()[name] = value  # later lookups find it directly and skip __getattr__
    return value


def __dir__() -> list[str]:
    """List the public API, so tab-completion sees names not yet imported."""
    return sorted(__all__)


__all__ = [
    "ADIPOSE",
    "AIR",
    "ALI_ROGERS_BEAMS",
    "CORTICAL_BONE",
    "DIJ_TRUNCATION_RELATIVE",
    "DIJ_TRUNCATION_RELATIVE_CHARGED",
    "ECUT_MEV",
    "ELECTRON_MASS_MEV",
    "GY_PER_MEV_PER_G",
    "HIGH_ENERGY_PHYSICS_THRESHOLD_MEV",
    "LUNG",
    "MATERIALS",
    "MEV_C_PER_TESLA_CM",
    "PCUT_MEV",
    "PHOTON_ROULETTE_MEV",
    "PHOTON_ROULETTE_SURVIVAL",
    "PHOTON_ROULETTE_WEIGHT_CAP",
    "PHOTON_SPLIT_N",
    "RAYLEIGH_MOMENTUM_TRANSFER_PER_MEV",
    "TUNGSTEN",
    "WATER",
    "AirGap",
    "AnalyticCrossSections",
    "BeamletGridSource",
    "BeamletSource",
    "CompositeBeamletSource",
    "CompositeSource",
    "CrossSectionSource",
    "CylindricalScoringGrid",
    "DijResult",
    "EmittanceElectronSpotBeamletSource",
    "EmittanceElectronSpotSource",
    "ExteriorAirMap",
    "GaussianElectronSpotBeamletSource",
    "GaussianElectronSpotSource",
    "GaussianSpotBeamSource",
    "GaussianSpotBeamletSource",
    "HostRNG",
    "InMemoryPhaseSpaceSource",
    "MagneticField",
    "MaterialData",
    "ParallelBeamSource",
    "PencilBeamSource",
    "PhaseSpaceSource",
    "PhotonProcess",
    "PhysicsOptions",
    "Primary",
    "PrimaryFluenceBeamSource",
    "PrimaryFluenceBeamletSource",
    "RadialFluence",
    "ReferenceEngine",
    "ScoringGrid",
    "Source",
    "SpectralBeamSource",
    "SpectralBeamletSource",
    "Spectrum",
    "TabulatedCrossSections",
    "TransportResult",
    "VoxelGrid",
    "WarpEngine",
    "__version__",
    "ali_rogers_mv",
    "geometric_edges",
    "graded_edges",
    "uniform_edges",
]
