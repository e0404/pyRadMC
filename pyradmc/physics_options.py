"""Selectable physics models, one choice per process (AGENTS.md section 2.10).

Three processes have a model that a run may choose:

``bremsstrahlung``
    How an electron's radiative loss becomes photons.
``pair``
    How a pair-producing photon's kinetic energy and direction are shared between
    the electron and the positron.
``positron``
    How a positron differs from an electron in flight, and where it annihilates.
    One option, because the discrete cross-section and the annihilation channel
    are only consistent together.
``air_gap``
    How a particle crosses the air outside the transport grid. Meaningful only for
    an engine built with an :class:`~pyradmc.geometry.air_gap.AirGap`; without
    one the space outside the grid is vacuum and that is the only model.

A run names its choice with :class:`PhysicsOptions`. Every field defaults to
``"auto"``, which :func:`resolve_physics` turns into a concrete model from the run
configuration — the source's maximum energy and primary kinds — by reading
:data:`PHYSICS_MODELS`. ``"auto"`` is the certified path: it is what the validation
tier runs. An explicit model name overrides it for that one process and is the
caller's responsibility.

**This module is the registration point.** :data:`PHYSICS_MODELS` is the only place
a model is named, and the only place ``"auto"`` is decided. Registering a model is
one edit to its process row; the same change must then implement it where the
process is sampled, on both backends — the reference loops raise on a registered
model they do not implement, and the Warp engine refuses one its kernels have no
code for (``KERNEL_PHYSICS_CODES`` in :mod:`pyradmc.backends.warp.kernels`), so a
half-registered model cannot run silently as another.

Nothing here samples anything: this is configuration, resolved once per run on the
host before any history starts. The engines log the resolved choice once at INFO.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

from pyradmc import ELECTRON_MASS_MEV, HIGH_ENERGY_PHYSICS_THRESHOLD_MEV

__all__ = [
    "AUTO",
    "CLINICAL_PHYSICS",
    "ENTRY_POINTS",
    "PHYSICS_MODELS",
    "PRIMARY_KINDS",
    "PhysicsOptions",
    "ProcessModels",
    "ResolvedPhysics",
    "above_high_energy_threshold",
    "require_implemented",
    "resolve_physics",
    "run_energy_ceiling",
    "run_primary_kinds",
]

AUTO = "auto"
"""The field value that leaves a process to :func:`resolve_physics`."""

PRIMARY_KINDS: tuple[str, ...] = ("photon", "electron", "positron")
"""The particle kinds a run may start; the names ``Primary.kind`` uses."""


@dataclass(frozen=True)
class ProcessModels:
    """One process's row in :data:`PHYSICS_MODELS`.

    ``models`` are the registered names, in registration order. ``auto_clinical``
    is what ``"auto"`` resolves to when the run's maximum energy is at or below
    :data:`pyradmc.HIGH_ENERGY_PHYSICS_THRESHOLD_MEV`, ``auto_high_energy`` what it
    resolves to above it. Both must be registered names.

    Two optional rules, for a process that depends on more than the energy:
    ``auto_dij``, when set, is what ``"auto"`` resolves to in a ``run_dij``
    whatever the energy; ``world_absent``, when set, is the only model available
    when the engine lacks the process's world data (the process name is then
    absent from ``resolve_physics``'s ``world``), and what ``"auto"`` resolves to
    there.
    """

    models: tuple[str, ...]
    auto_clinical: str
    auto_high_energy: str
    auto_dij: str | None = None
    world_absent: str | None = None

    def __post_init__(self) -> None:
        """Refuse a row whose ``"auto"`` choices could not be selected by name."""
        if AUTO in self.models:
            raise ValueError(f"{AUTO!r} is reserved and cannot be a model name")
        choices = [self.auto_clinical, self.auto_high_energy]
        choices += [c for c in (self.auto_dij, self.world_absent) if c is not None]
        for choice in choices:
            if choice not in self.models:
                raise ValueError(
                    f"auto choice {choice!r} is not a registered model; "
                    f"registered: {_quoted(self.models)}"
                )


PHYSICS_MODELS: Mapping[str, ProcessModels] = MappingProxyType(
    {
        # "thin-target": 1/k spectrum, collinear emission (pyradmc.physics.brems).
        # "bethe-heitler": screened Bethe-Heitler spectrum, 1/gamma emission angle
        # (pyradmc.physics.brems_bh). Both carry the same radiative stopping power.
        "bremsstrahlung": ProcessModels(
            models=("thin-target", "bethe-heitler"),
            auto_clinical="bethe-heitler",
            auto_high_energy="bethe-heitler",
        ),
        # "uniform-split": kinetic energy shared uniformly, both leptons forward
        # (pyradmc.transport.photon). "bethe-heitler": screened Bethe-Heitler
        # sharing, each lepton at its own leading-order angle
        # (pyradmc.physics.pair). The pair cross-section is the same for both.
        "pair": ProcessModels(
            models=("uniform-split", "bethe-heitler"),
            auto_clinical="bethe-heitler",
            auto_high_energy="bethe-heitler",
        ),
        # "moller-at-rest": transported as an electron (Moller, no Bhabha),
        # annihilating at rest. "bhabha-in-flight": the positron's own collision
        # stopping power and range, Bhabha delta rays, and two-photon annihilation
        # in flight as a competing channel (pyradmc.physics.bhabha,
        # pyradmc.physics.annihilation); one option, because the discrete
        # cross-sections are only consistent together (AGENTS.md 2.10).
        "positron": ProcessModels(
            models=("moller-at-rest", "bhabha-in-flight"),
            auto_clinical="bhabha-in-flight",
            auto_high_energy="bhabha-in-flight",
        ),
        # "vacuum": outside the grid is vacuum (no AirGap, or the air ignored).
        # "analytic": a charged particle starting in the air crosses it in one
        # sampled Fermi-Eyges step to the grid (pyradmc.physics.air).
        # "transport": every particle is transported through the air with the
        # voxels' physics until it enters the grid or leaves the box, and may come
        # back (pyradmc.transport.electron, pyradmc.transport.photon). The choice
        # keys on the world (an AirGap) and the entry point, not on energy: the
        # maintainer's split is the transported air for a forward run and the
        # analytic crossing for a Dij.
        "air_gap": ProcessModels(
            models=("vacuum", "analytic", "transport"),
            auto_clinical="transport",
            auto_high_energy="transport",
            auto_dij="analytic",
            world_absent="vacuum",
        ),
    }
)
"""The registration table: process name -> its models and its ``"auto"`` rule.

The keys are the field names of :class:`PhysicsOptions` and
:class:`ResolvedPhysics`, in the same order.

Every energy-keyed process has two models, a simple one and a more detailed one, and
``"auto"`` takes the detailed one on both sides of the threshold (external benchmarks
decided it, docs/decisions.md). The simple ones remain as explicit choices; for photon
beams below about 10 MV the simple pair and positron change little and run a few per
cent faster (:class:`PhysicsOptions`). ``air_gap`` keys on
the world and the entry point instead (see :class:`ProcessModels`). Adding a model
appends its name to ``models``; making it the above-threshold default changes
``auto_high_energy``. Changing ``auto_clinical`` changes what every clinical run
computes: that is replacing a default, and needs
the dosimetric evidence AGENTS.md 2.8 asks for.
"""


def _quoted(names: Collection[str]) -> str:
    return ", ".join(repr(name) for name in names)


def _check_model(process: str, model: str, *, allow_auto: bool) -> None:
    registered = PHYSICS_MODELS[process].models
    if model in registered or (allow_auto and model == AUTO):
        return
    expected = f"{AUTO!r} or one of {_quoted(registered)}" if allow_auto else _quoted(registered)
    raise ValueError(f"unknown {process} model {model!r}; expected {expected}")


@dataclass(frozen=True)
class PhysicsOptions:
    """A run's requested physics models: ``"auto"`` or a model name per process.

    Pass it as an engine's ``physics`` argument. The default — every field
    ``"auto"`` — is the certified configuration; :func:`resolve_physics` picks each
    model from the run. Naming a model pins that process whatever the run looks
    like, and leaves the others on ``"auto"``.

    **Turning the detailed pair and positron models off.** For photon beams below about
    10 MV, ``PhysicsOptions(pair="uniform-split", positron="moller-at-rest")`` is a
    reasonable choice where speed matters: at 6 MV it lowers the dose by at most 0.14 %
    of the maximum, in the first centimetre, and runs about 4 % faster on CUDA. The
    difference grows with energy (0.31 % at 10 MV, 0.39 % at 18 MV), and it is an
    explicit choice like any other: the validation tier certifies ``"auto"``. Turn both
    off or neither: they act in opposite directions, and one alone is further from
    TOPAS than both.

    Registered models (:data:`PHYSICS_MODELS`):

    ``bremsstrahlung``
        ``"thin-target"`` — a ``1/k`` photon spectrum, emitted along the electron's
        direction (:mod:`pyradmc.physics.brems`). What ``"auto"`` selected at or
        below the high-energy threshold until 2026-12-22; only an explicit choice
        now.

        ``"bethe-heitler"`` — the screened Bethe-Heitler photon spectrum with the
        Coulomb correction, emitted at an angle of order ``1/gamma`` to the
        electron (:mod:`pyradmc.physics.brems_bh`, which lists its
        approximations). Normalized to the same radiative stopping power as
        ``"thin-target"``: the two differ in how the radiated energy is shared
        among photons, not in how much is radiated. What ``"auto"`` selects at
        every energy: it reproduces the TOPAS depth dose of 15 MeV electrons,
        which the ``1/k`` spectrum misses by 0.6 mm in R50.
    ``pair``
        ``"uniform-split"`` — the kinetic energy is shared uniformly between the
        electron and the positron, both emitted forward
        (:mod:`pyradmc.transport.photon`). What ``"auto"`` selected at or below
        the high-energy threshold until 2026-12-23; only an explicit choice now.

        ``"bethe-heitler"`` — the sharing follows the screened Bethe-Heitler
        differential cross-section (uniform below 2 MeV, where that expression
        fails), and each lepton leaves at its own angle of order ``1/gamma`` to
        the photon, with independent azimuths (:mod:`pyradmc.physics.pair`;
        approximations in :mod:`pyradmc.data.pair`). The pair cross-section is
        the source's either way: the two differ in how a pair's energy and
        direction are distributed, not in how often a pair is made. What
        ``"auto"`` selects at every energy: with the ``"bhabha-in-flight"``
        positron it reproduces the TOPAS depth dose of 18 MeV photons, whose
        build-up the simple pair and positron miss by 1.6 %.
    ``positron``
        ``"moller-at-rest"`` — a positron is transported as an electron (Moller
        scattering, no Bhabha distinction) and annihilates at rest
        (:mod:`pyradmc.transport.electron`). What ``"auto"`` selected at or below
        the high-energy threshold until 2026-12-23; only an explicit choice now.

        ``"bhabha-in-flight"`` — a positron loses energy by its own restricted
        collision stopping power, throws Bhabha delta rays (up to its whole
        kinetic energy) and may annihilate in flight into two photons that share
        its kinetic energy and both rest masses; one that reaches the cutoff
        still annihilates at rest (:mod:`pyradmc.physics.bhabha`,
        :mod:`pyradmc.physics.annihilation`; what remains the electron's is
        listed in :mod:`pyradmc.transport.electron`). What ``"auto"`` selects
        at every energy.

    ``air_gap``
        ``"vacuum"`` — the space outside the transport grid is vacuum: a particle
        born there flies straight to the grid, one that leaves escapes. The only
        model, and what ``"auto"`` resolves to, for an engine without an
        :class:`~pyradmc.geometry.air_gap.AirGap`; naming it on an engine with
        one ignores the air.

        ``"analytic"`` — a charged particle that starts in the air crosses it to
        the grid in one sampled step: Fermi-Eyges position and angle offsets and
        the mean CSDA energy loss (:mod:`pyradmc.physics.air`, which names the
        approximations). Photons fly the air as vacuum, and a particle leaving the
        grid escapes. What ``"auto"`` resolves to with an air gap in ``run_dij``.

        ``"transport"`` — photons, electrons and positrons are transported through
        the air with the physics of the voxels, in a homogeneous medium of the air
        gap's material and density that is never voxelized. A particle leaving the
        grid into the air box is followed until it comes back into the grid or
        leaves the box, and the secondaries it makes there are transported too.
        Energy left in the air is booked as escaped. Its approximations (the air
        is field-free, and a substep there ends only on the grid or box surface)
        are named in :mod:`pyradmc.transport.electron`. What ``"auto"`` resolves
        to with an air gap in a forward ``run``: a plan optimized on a Dij and
        recalculated forward therefore differs by what the analytic crossing
        leaves out.

    An unknown name raises ``ValueError`` listing the valid ones.
    """

    bremsstrahlung: str = AUTO
    pair: str = AUTO
    positron: str = AUTO
    air_gap: str = AUTO

    def __post_init__(self) -> None:
        """Refuse a name that is not ``"auto"`` or registered for its process."""
        for process in PHYSICS_MODELS:
            _check_model(process, getattr(self, process), allow_auto=True)


@dataclass(frozen=True)
class ResolvedPhysics:
    """The physics models a run actually uses: one registered name per process.

    What :func:`resolve_physics` returns, what the transport loops and kernels are
    handed, and what a result's provenance records. Never ``"auto"``.

    ``reason`` says why these models were chosen, for the log. It is commentary:
    two resolutions that name the same models are equal and hash alike.
    """

    bremsstrahlung: str
    pair: str
    positron: str
    air_gap: str = "vacuum"
    reason: str = field(default="", compare=False)

    def __post_init__(self) -> None:
        """Refuse anything but a registered model name in every field."""
        for process in PHYSICS_MODELS:
            _check_model(process, getattr(self, process), allow_auto=False)

    def summary(self) -> str:
        """One-line digest of the models, for logs and provenance."""
        return " ".join(f"{process}={getattr(self, process)}" for process in PHYSICS_MODELS)


CLINICAL_PHYSICS = ResolvedPhysics(
    **{
        process: row.world_absent if row.world_absent is not None else row.auto_clinical
        for process, row in PHYSICS_MODELS.items()
    },
    reason="the at-or-below-threshold models of a world without optional data, taken "
    "without a run configuration",
)
"""What ``"auto"`` resolves to at or below the high-energy threshold.

The default of the transport loops in :mod:`pyradmc.transport`, for callers that
drive a loop directly rather than through an engine (single-interaction tests).
Engines never use it: they resolve from the run.
"""

_PRESETS: Mapping[str, PhysicsOptions] = MappingProxyType({AUTO: PhysicsOptions()})
# The bare strings an engine's ``physics`` argument accepts. Only ``"auto"``: it is
# the spelling of the default. A model name is not a preset — it belongs to one
# process, and PhysicsOptions is where a process is named.


def _coerce(physics: PhysicsOptions | str) -> PhysicsOptions:
    if isinstance(physics, PhysicsOptions):
        return physics
    if isinstance(physics, str):
        preset = _PRESETS.get(physics)
        if preset is None:
            raise ValueError(
                f"unknown physics preset {physics!r}; expected {_quoted(_PRESETS)} or a "
                "PhysicsOptions naming a model per process"
            )
        return preset
    raise TypeError(
        f"physics must be a PhysicsOptions or a preset string, got {type(physics).__name__}"
    )


ENTRY_POINTS: tuple[str, ...] = ("run", "dij")
"""The engine entry points ``resolve_physics`` distinguishes: a forward ``run`` and a
``run_dij``."""


def above_high_energy_threshold(max_energy_mev: float) -> bool:
    """Whether a run with this maximum source energy is above the high-energy threshold.

    The one energy test every ``"auto"`` rule takes: strictly above
    :data:`pyradmc.HIGH_ENERGY_PHYSICS_THRESHOLD_MEV`, so a source that reaches the
    threshold exactly is still clinical. :func:`resolve_physics` reads it, and so does
    :func:`~pyradmc.transport.electron.resolve_matching_voxel_tolerance`, so the two
    cannot place one run on different sides.
    """
    return max_energy_mev > HIGH_ENERGY_PHYSICS_THRESHOLD_MEV


def resolve_physics(
    physics: PhysicsOptions | str = AUTO,
    *,
    max_energy_mev: float,
    primary_kinds: Collection[str],
    world: Collection[str] = (),
    entry: str = "run",
) -> ResolvedPhysics:
    """Resolve every ``"auto"`` field from the run configuration.

    Pure: the same arguments give the same result, nothing is logged and no state
    is read beyond :data:`PHYSICS_MODELS` and the threshold constant. An engine
    calls it once per run, before any history starts.

    The rule, per process:

    - A field naming a model resolves to that model.
    - An ``"auto"`` field resolves to the row's ``auto_high_energy`` when
      ``max_energy_mev`` exceeds
      :data:`pyradmc.HIGH_ENERGY_PHYSICS_THRESHOLD_MEV`, and to its
      ``auto_clinical`` otherwise.

    The threshold is on the *maximum* energy the source can emit, not a mean: it
    is the same bound the cross-section tables are sized to, and a model is
    needed wherever its regime is reached at all. It is provisional (see the
    constant) and accuracy-defining — moving it moves which physics a run near it
    computes.

    ``primary_kinds`` is part of the configuration and is named in the reason, but
    today's rule keys on energy alone: a secondary of any kind can reach an energy
    near the primary's, so the kind a history starts as does not bound the regime
    its family explores. A model rule that reads it belongs here, next to the
    energy test, and nowhere else. The one run default that does read it is not a
    model: the matching-voxel rule's ``"auto"``
    (:func:`~pyradmc.transport.electron.resolve_matching_voxel_tolerance`, beside
    its constants), which takes the same energy test,
    :func:`above_high_energy_threshold`.

    Parameters
    ----------
    physics
        A :class:`PhysicsOptions`, or the preset string ``"auto"`` (all fields
        ``"auto"``).
    max_energy_mev
        Highest primary energy the source can emit, in MeV
        (``Source.max_energy``).
    primary_kinds
        The kinds of particle the run starts: any of ``"photon"``,
        ``"electron"``, ``"positron"``; see :func:`run_primary_kinds`.
    world
        The processes whose world data the engine holds: ``"air_gap"`` for an
        engine built with an :class:`~pyradmc.geometry.air_gap.AirGap`. A process
        with a ``world_absent`` model that is not listed resolves to that model,
        and naming another model for it raises.
    entry
        ``"run"`` or ``"dij"``: which entry point is resolving. A process with an
        ``auto_dij`` choice takes it in a Dij.

    Raises
    ------
    ValueError
        For an unknown preset, a non-positive or non-finite energy, or an empty or
        unknown set of kinds.
    TypeError
        If ``physics`` is neither a :class:`PhysicsOptions` nor a string.
    """
    options = _coerce(physics)
    if not (math.isfinite(max_energy_mev) and max_energy_mev > 0.0):
        raise ValueError(f"max_energy_mev must be positive and finite, got {max_energy_mev}")
    kinds = frozenset(primary_kinds)
    if not kinds:
        raise ValueError("need at least one primary kind")
    unknown = sorted(kinds.difference(PRIMARY_KINDS))
    if unknown:
        raise ValueError(
            f"unknown primary kind(s) {_quoted(unknown)}; expected any of {_quoted(PRIMARY_KINDS)}"
        )
    if entry not in ENTRY_POINTS:
        raise ValueError(f"unknown entry {entry!r}; expected one of {_quoted(ENTRY_POINTS)}")
    held = frozenset(world)
    worldly = {p for p, row in PHYSICS_MODELS.items() if row.world_absent is not None}
    stray = sorted(held - worldly)
    if stray:
        raise ValueError(
            f"unknown world data {_quoted(stray)}; expected any of {_quoted(sorted(worldly))}"
        )

    high_energy = above_high_energy_threshold(max_energy_mev)
    models: dict[str, str] = {}
    explicit: list[str] = []
    for process, row in PHYSICS_MODELS.items():
        requested = getattr(options, process)
        absent = row.world_absent is not None and process not in held
        if absent and requested not in (AUTO, row.world_absent):
            raise ValueError(
                f"{process}={requested!r} needs world data the engine does not have; "
                f"build the engine with an AirGap, or leave {process} on {AUTO!r}"
            )
        if requested == AUTO:
            if absent:
                models[process] = str(row.world_absent)
            elif entry == "dij" and row.auto_dij is not None:
                models[process] = row.auto_dij
            else:
                models[process] = row.auto_high_energy if high_energy else row.auto_clinical
        else:
            models[process] = requested
            explicit.append(f"{process}={requested}")

    started = "/".join(kind for kind in PRIMARY_KINDS if kind in kinds)
    side = "above" if high_energy else "at or below"
    reason = (
        f"{started} primaries up to {max_energy_mev:g} MeV, {side} the "
        f"{HIGH_ENERGY_PHYSICS_THRESHOLD_MEV:g} MeV high-energy threshold"
    )
    if held:
        kind_of_run = "a Dij" if entry == "dij" else "a forward run"
        reason += f"; {kind_of_run} with {', '.join(sorted(held))}"
    if explicit:
        reason += "; " + ", ".join(explicit) + " set explicitly"
    return ResolvedPhysics(**models, reason=reason)


def require_implemented(process: str, model: str, implemented: Collection[str], where: str) -> None:
    """Raise unless ``where`` implements ``model`` for ``process``.

    The guard every implementation site runs on the model it is handed. A name in
    :data:`PHYSICS_MODELS` is a promise that both backends implement it; this is
    what turns a broken promise into an error instead of a run that silently
    used a different model.
    """
    if model not in implemented:
        raise NotImplementedError(
            f"{process} model {model!r} is registered but not implemented in {where}; "
            f"implemented there: {_quoted(implemented)}"
        )


def run_primary_kinds(source: object, fallback: str) -> frozenset[str]:
    """Return the primary kinds a run starts, as far as its configuration declares them.

    A source that sets ``Primary.kind`` per record declares the kinds it holds
    through ``particle_kinds`` (:attr:`pyradmc.geometry.source.Source.particle_kinds`).
    One that leaves the kind to the engine declares ``None``, and the run starts
    ``fallback`` — the engine's ``primary_kind``.

    A :class:`~pyradmc.geometry.source.Source` is asked through
    :meth:`~pyradmc.geometry.source.Source.primary_kinds`, which applies
    ``fallback`` per component: a mixture of a declaring and an undeclared source
    starts the declared kinds *and* ``fallback``, although its own
    ``particle_kinds`` is ``None``. Any other object (the Warp pre-solve's device
    handle) is read through ``particle_kinds`` alone.
    """
    resolve: Callable[[str], Collection[str]] | None = getattr(source, "primary_kinds", None)
    if resolve is not None:
        return frozenset(resolve(fallback))
    declared: Collection[str] | None = getattr(source, "particle_kinds", None)
    return frozenset({fallback}) if declared is None else frozenset(declared)


def run_energy_ceiling(
    max_energy_mev: float, primary_kinds: Collection[str], physics: ResolvedPhysics
) -> float:
    r"""Return the highest energy any particle of a run can have, in MeV.

    What the engines size their tables to and check the cross-section source's
    energy domain against. It is the source's maximum energy, because a secondary
    never has more energy than its parent — with one exception. A positron
    annihilating **in flight** (``positron="bhabha-in-flight"``) hands its
    kinetic energy :math:`T` *and* both rest masses to two photons, and the
    harder one can carry up to

    .. math::

        k_{max}(T) = \tfrac12 (T + 2 m_e c^2) + \tfrac12 \sqrt{T (T + 2 m_e c^2)},

    which lies between :math:`T + m_e c^2` and :math:`T + \tfrac32 m_e c^2`. A
    positron made by a photon has at least :math:`2 m_e c^2` less kinetic energy
    than that photon, so its annihilation photons stay below the photon's energy;
    only a positron *the source starts* can exceed the source's maximum. So the
    ceiling is :math:`k_{max}` of the source's maximum energy when the run starts
    positrons under that model, and exactly ``max_energy_mev`` otherwise (the same
    float).

    Annihilation *at rest* emits 511 keV photons whatever the model, which a
    positron source softer than that also exceeds; that is the behaviour of the
    engines before this function and is left as it is.
    """
    if physics.positron == "bhabha-in-flight" and "positron" in primary_kinds:
        total = max_energy_mev + 2.0 * ELECTRON_MASS_MEV
        return 0.5 * total + 0.5 * math.sqrt(max_energy_mev * total)
    return max_energy_mev
