"""The reference engine: pure NumPy, one history at a time, never optimized.

This is the oracle every other backend is validated against (AGENTS.md section 2.2).
Clarity beats speed here, always: no vectorization over histories, no caching beyond
what correctness requires, asserts left on. If this file is ever the bottleneck, the
answer is a faster *backend*, not a faster oracle.

The engine composes the pieces — source, per-history RNG, the transport loop of
:mod:`pyradmc.transport.photon`, the batched scorer — and owns nothing physical
itself (launch and memory management only, AGENTS.md section 3).
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import partial
from typing import Protocol

import numpy as np
import numpy.typing as npt

from pyradmc import (
    ECUT_MEV,
    ELECTRON_MASS_MEV,
    PCUT_MEV,
    __version__,
)
from pyradmc.backends.extension import covering_engine
from pyradmc.backends.results import RunProvenance, TransportResult
from pyradmc.data.interface import CrossSectionSource
from pyradmc.data.tabulated.extension import check_launch_domain
from pyradmc.geometry.air_gap import AirGap, check_air_gap
from pyradmc.geometry.exterior import (
    EXTERIOR_AUTO,
    ExteriorAirChoice,
    ExteriorAirMap,
    resolve_exterior_air,
    warn_exterior_air,
)
from pyradmc.geometry.field import MagneticField, field_is_nonzero
from pyradmc.geometry.grid import VoxelGrid
from pyradmc.geometry.source import BeamletSource, Source
from pyradmc.physics_options import (
    PhysicsOptions,
    ResolvedPhysics,
    resolve_physics,
    run_energy_ceiling,
    run_primary_kinds,
)
from pyradmc.progress import ProgressCallback, ProgressEmitter
from pyradmc.rng.interface import RNG
from pyradmc.scoring.contraction import ContractionResult, ContractionScorer
from pyradmc.scoring.dij import (
    BatchedBeamletScorer,
    DijAssembler,
    DijResult,
    DijStorage,
    TruncationMode,
    check_storage,
    dij_voxel_mask,
    region_voxel_indices,
    resolve_truncation,
)
from pyradmc.scoring.dose import BatchedDoseScorer, ScoringGeometry
from pyradmc.scoring.dose_to_water import validate_scoring_mode, water_spr
from pyradmc.scoring.grid import ScoringGrid
from pyradmc.transport.electron import (
    MATCHING_VOXEL_TOLERANCE,
    MatchingVoxelTolerance,
    check_matching_voxel_tolerance,
    default_step_energy_fraction,
    resolve_matching_voxel_tolerance,
)
from pyradmc.transport.history import transport_history
from pyradmc.transport.particles import (
    ELECTRON,
    PHOTON,
    POSITRON,
    DepositWeightFn,
    unit_weight,
)

__all__ = ["ReferenceEngine", "TransportResult"]

logger = logging.getLogger(__name__)


class _BeamletScorer(Protocol):
    """What the shared beamlet loop needs of a scorer (Dij columns or a contraction)."""

    def deposit_at(
        self,
        beamlet: int,
        x: float,
        y: float,
        z: float,
        energy: float,
        scored: float | None = None,
    ) -> None:
        """Book one deposit of ``beamlet``'s current batch."""

    def end_batch(self, n_histories: int) -> None:
        """Close a batch of ``n_histories`` histories per beamlet."""


# Maps a Primary's per-particle kind name to a transport particle constant. A
# phase-space source sets ``kind`` per record; beam sources leave it None and the
# run's ``primary_kind`` argument decides.
_KIND_TO_PARTICLE = {"photon": PHOTON, "electron": ELECTRON, "positron": POSITRON}


def _deposit_weight_for(
    scoring_mode: str, cross_sections: CrossSectionSource, ecut: float, transport_electrons: bool
) -> DepositWeightFn:
    """Validate the scoring mode and build the per-deposit weight it selects.

    ``scoring_mode`` is a scoring-OUTPUT selection, not a physics toggle
    (AGENTS.md 2.10): transport is identical in both modes — the RNG streams,
    interaction sampling and stepping never see it — only the tally weighting of
    each deposit differs, exactly like the choice of scoring grid. Dose-to-water
    is refused in KERMA mode: with no tracked electron the stopping-power ratio
    has nothing to be evaluated on (see :mod:`pyradmc.scoring.dose_to_water`).
    """
    if not validate_scoring_mode(scoring_mode, transport_electrons):
        return unit_weight
    return partial(water_spr, cross_sections=cross_sections, ecut=ecut)


@dataclass(frozen=True)
class ReferenceEngine:
    """Single-threaded reference photon and electron engine over a voxel grid."""

    grid: VoxelGrid
    cross_sections: CrossSectionSource
    rng: RNG
    magnetic_field: MagneticField | None = None
    """Static magnetic field the charged particles are bent by; ``None`` is the
    field-free world; an explicit zero field reproduces it byte for byte. World
    data, like ``grid``: a gridded map must cover the transport grid
    (:meth:`~pyradmc.geometry.field.MagneticField.covers`), checked here once."""
    exterior_air: ExteriorAirChoice = EXTERIOR_AUTO
    """Where charged particles may take long exact-helix steps under a uniform field
    (:mod:`pyradmc.geometry.exterior`). The default derives the map from ``grid`` when a
    run can use it; ``None`` is the explicit way to the current stepping; a map is used
    as given, and refused if derived from another grid. Inert without a uniform non-zero
    field or without usable exterior air. An engine that uses it warns once, at
    construction: a named approximation (AGENTS.md section 8)."""
    air_gap: AirGap | None = None
    """The air outside the transport grid, or ``None`` for vacuum there. World data:
    the box must contain the grid and the cross-section source must answer for its
    material, both checked here once. How the air is crossed is the run's
    ``physics.air_gap`` (:mod:`pyradmc.physics_options`)."""
    _exterior: ExteriorAirMap | None = field(default=None, init=False, repr=False, compare=False)
    # Widened compiled tables (pyradmc.backends.extension): one sibling engine per
    # widened top, and, on a sibling, the note its results record.
    _extensions: dict[float, ReferenceEngine] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )
    _extension_lock: threading.Lock = field(
        default_factory=threading.Lock, init=False, repr=False, compare=False
    )
    _extension_note: str | None = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        """Refuse a field map missing the grid or a foreign map; resolve the exterior air."""
        if self.air_gap is not None:
            check_air_gap(self.air_gap, self.grid, self.cross_sections)
        if isinstance(self.exterior_air, ExteriorAirMap) and not self.exterior_air.matches(
            self.grid
        ):
            raise ValueError("the exterior-air map was derived from another grid")
        if self.magnetic_field is not None and not self.magnetic_field.covers(self.grid):
            raise ValueError(
                "the magnetic field map does not cover the transport grid: "
                f"field extent {self.magnetic_field.origin} to "
                f"{self.magnetic_field.upper_corner} cm, grid {self.grid.origin} to "
                f"{self.grid.upper_corner} cm"
            )
        resolved = resolve_exterior_air(self.exterior_air, self.grid, self.magnetic_field)
        object.__setattr__(self, "_exterior", resolved)
        if resolved is not None:
            # __post_init__ <- generated __init__ <- the caller who built this engine.
            warn_exterior_air(stacklevel=3)

    def _provenance(
        self,
        seed: int,
        pcut: float,
        ecut: float,
        msc_model: str,
        step_energy_fraction: float | None,
        deposit_resolution_cm: float | None,
        physics: ResolvedPhysics,
        matching: tuple[float | None, str],
    ) -> RunProvenance:
        """Record the configuration this run actually used.

        ``step_energy_fraction`` is resolved here rather than stored as the caller's
        ``None``: the whole point of the record is to say what ran, and the default
        follows ``msc_model``. ``matching`` is the resolved matching-voxel tolerance
        and its reason (:meth:`_matching`).
        """
        return RunProvenance(
            version=__version__,
            backend="ref",
            device="cpu",
            seed=seed,
            pcut_mev=pcut,
            ecut_mev=ecut,
            msc_model=msc_model,
            step_energy_fraction=(
                default_step_energy_fraction(msc_model)
                if step_energy_fraction is None
                else step_energy_fraction
            ),
            cross_sections=self.cross_sections.provenance,
            deposit_resolution_cm=deposit_resolution_cm,
            matching_voxel_tolerance=matching[0],
            matching_voxel_reason=matching[1],
            magnetic_field=(
                None if self.magnetic_field is None else self.magnetic_field.provenance
            ),
            exterior_air=None if self._exterior is None else self._exterior.provenance,
            air_gap=None if self.air_gap is None else self.air_gap.provenance,
            physics=physics,
            cross_section_extension=self._extension_note,
        )

    def _world(self) -> tuple[str, ...]:
        """Return the world data this engine holds, for :func:`resolve_physics`."""
        return ("air_gap",) if self.air_gap is not None else ()

    def _matching(
        self, requested: MatchingVoxelTolerance, max_energy_mev: float, kinds: frozenset[str]
    ) -> tuple[float | None, str]:
        """Resolve a run's ``matching_voxel_tolerance``, as the Warp engine does.

        :func:`~pyradmc.transport.electron.resolve_matching_voxel_tolerance` with the
        run's configuration and this engine's field; logged once at INFO.
        """
        matching = resolve_matching_voxel_tolerance(
            requested,
            max_energy_mev=max_energy_mev,
            primary_kinds=kinds,
            field=field_is_nonzero(self.magnetic_field),
        )
        logger.info("matching-voxel tolerance: %s (%s)", matching[0], matching[1])
        return matching

    def _exterior_safety(self) -> npt.NDArray[np.float64] | None:
        """Return the safety array this engine's runs step by, or ``None``."""
        return None if self._exterior is None else self._exterior.safety

    def run(
        self,
        source: Source,
        n_histories: int,
        n_batches: int,
        seed: int,
        pcut: float = PCUT_MEV,
        ecut: float = ECUT_MEV,
        transport_electrons: bool = True,
        primary_kind: str = "photon",
        scoring_grid: ScoringGeometry | None = None,
        scoring_mode: str = "dose_to_medium",
        step_energy_fraction: float | None = None,
        deposit_resolution_cm: float | None = None,
        matching_voxel_tolerance: MatchingVoxelTolerance = MATCHING_VOXEL_TOLERANCE,
        msc_model: str = "gs",
        progress: ProgressCallback | None = None,
        concurrent_batches: int = 1,
        physics: PhysicsOptions | str = "auto",
    ) -> TransportResult:
        """Transport ``n_histories`` primaries in ``n_batches`` equal batches.

        Parameters
        ----------
        source
            Primary source; its geometry is particle-agnostic (see ``primary_kind``).
        n_histories
            Total primaries; must be divisible by ``n_batches`` so every batch mean
            carries equal statistical weight.
        n_batches
            Batches for the sigma estimate (AGENTS.md section 2.4).
        seed
            Global seed; history ``i`` uses the stream ``(seed, i)``, so the result
            is bit-reproducible for a given target and seed regardless of batching.
        pcut, ecut
            Photon and electron cutoffs in MeV. Accuracy-defining (AGENTS.md
            section 2.8); the defaults are the project-wide values and changing one
            in a call is a visible, greppable decision.
        transport_electrons
            False selects the KERMA approximation (charged secondaries
            deposit at their creation voxel) — the explicit option docs/decisions.md
            keeps for photon-only physics tests.
        primary_kind
            ``"photon"`` (default) or ``"electron"``: the fallback kind for sources
            whose emitted :class:`~pyradmc.geometry.source.Primary` leaves ``kind``
            unset (the monoenergetic beam sources). A phase-space source overrides
            it per record, so this argument is ignored for that source. Electron
            beams are in scope but not yet certified (AGENTS.md sections 1 and 8).
        scoring_grid
            Scoring geometry to accumulate dose on (decoupled scoring). ``None``
            (default) scores on the transport grid — byte-identical to the
            engine before scoring grids existed. Build a coarser, offset or
            subregion grid with :meth:`pyradmc.scoring.grid.ScoringGrid.rebin`, or
            a depth-by-radial-shell pencil-beam kernel binning with
            :meth:`pyradmc.scoring.cylinder.CylindricalScoringGrid.for_grid`,
            **from the same transport grid handed to this engine**; deposits it
            does not cover are booked to ``TransportResult.energy_unscored``, so
            ``emitted == deposited + unscored + escaped`` stays exact. Transport
            never sees this geometry: the streams, and hence the physics, are
            invariant to it — which is why a cylindrical binning is a readout
            choice and not a physics flag (AGENTS.md 2.10).
        scoring_mode
            ``"dose_to_medium"`` (default) or ``"dose_to_water"`` — a
            scoring-OUTPUT selection (see :func:`_deposit_weight_for` and
            :mod:`pyradmc.scoring.dose_to_water`): transport is identical, only
            the per-deposit tally weighting differs, and the energy books stay
            physical in both modes. Requires ``transport_electrons=True``.
        deposit_resolution_cm
            Longest piece a half-substep's continuous energy loss is filed as, in
            cm. ``None`` (default) files it as one point deposit at the half-step
            midpoint — byte-identical to every result produced before this
            existed. A value splits the half-step into equal pieces no longer than
            it, depositing an equal share at each piece's midpoint.

            Set it when scoring **below the transport voxel scale**. There, the
            midpoint deposit prints the voxel lattice onto the dose: substeps are
            capped at voxel faces, so their midpoints pile at voxel centres and
            the sub-voxel profile becomes a tent. A natural value is the finest
            bin the scorer resolves — see
            :attr:`pyradmc.scoring.cylinder.CylindricalScoringGrid.finest_resolution_cm`
            and :attr:`pyradmc.scoring.grid.ScoringGrid.finest_resolution_cm`.
            Leave it ``None`` when scoring at voxel resolution, where it buys
            nothing and costs time.

            It moves no energy and changes no trajectory or random stream — only
            where a deposit is filed — so the energy books and the transported
            histories are identical either way.
        matching_voxel_tolerance
            The matching-voxel rule
            (:data:`~pyradmc.transport.electron.MATCHING_VOXEL_TOLERANCE`).
            ``"auto"``, the default, is resolved once per run, before the first
            history, by
            :func:`~pyradmc.transport.electron.resolve_matching_voxel_tolerance`:
            0.05 when every primary kind is an electron or a positron, the
            source's maximum energy is at or below
            :data:`pyradmc.HIGH_ENERGY_PHYSICS_THRESHOLD_MEV` and the engine's
            field is zero or absent; ``None`` otherwise (maintainer decision
            2026-12-21). ``None`` is the rule off: every electron hinge chord is
            cut at the first voxel face it reaches, the code before the rule. A
            tolerance ``>= 0`` switches it on: a chord is not cut at a face into
            a voxel of the same material whose density is within that fraction of
            the substep's (0: identical voxels only, which removes the
            voxel-lattice bias in homogeneous regions exactly), and its deposit is
            split at that face. Negative values and any other string are refused.
            The resolved tolerance and the reason are logged once at INFO and
            recorded in the provenance. Accuracy-defining (AGENTS.md 2.8); on
            CUDA the rule costs about twice the run time.
        step_energy_fraction
            Maximum fraction of CSDA range per electron substep; ``None``
            (default) resolves to the selected ``msc_model``'s validated
            fraction (:func:`~pyradmc.transport.electron.default_step_energy_fraction`
            — 0.20 for the shipped ``"gs"`` configuration, 0.05 for the
            ``"gaussian"`` instrument). A measurement instrument for substep
            resolution studies; changing a *default* is a maintainer decision
            gated on the validation tier. ``msc_model`` semantics live on
            :func:`~pyradmc.transport.electron.electron_steps`.
        progress
            Optional callback invoked with a :class:`~pyradmc.progress.ProgressEvent`
            once per completed batch (``n_batches`` ticks total, each covering
            ``n_histories / n_batches`` histories). See
            :mod:`pyradmc.progress` — the same tick cadence as
            :meth:`~pyradmc.backends.warp.engine.WarpEngine.run`, so a callback
            written against one backend behaves identically against the other.
        concurrent_batches
            Scheduling hint shared with the Warp API. The single-history reference
            oracle is deliberately sequential, so any positive value is accepted
            and has no effect.
        physics
            The physics model per process (AGENTS.md 2.10): ``"auto"`` (default)
            or a :class:`~pyradmc.physics_options.PhysicsOptions` naming a model
            for bremsstrahlung, pair production or positrons. ``"auto"`` is the
            certified path; it is resolved once, before the first history, from
            ``source.max_energy`` and the kinds the run starts
            (:func:`~pyradmc.physics_options.resolve_physics`). An explicit model
            is the caller's responsibility. The resolved choice and its reason
            are logged once at INFO and recorded in the result's provenance.
        """
        check_launch_domain(self.cross_sections, source.max_energy)
        check_matching_voxel_tolerance(matching_voxel_tolerance)
        if n_histories < 1:
            raise ValueError(f"need at least one history, got {n_histories}")
        if concurrent_batches < 1:
            raise ValueError(f"need at least one lane, got concurrent_batches={concurrent_batches}")
        if n_histories % n_batches != 0:
            raise ValueError(
                f"n_histories={n_histories} not divisible by n_batches={n_batches}; "
                "unequal batches would weight batch means inconsistently"
            )
        if primary_kind not in ("photon", "electron"):
            raise ValueError(f"unknown primary_kind {primary_kind!r}")
        deposit_weight = _deposit_weight_for(
            scoring_mode, self.cross_sections, ecut, transport_electrons
        )
        kinds = run_primary_kinds(source, primary_kind)
        resolved = resolve_physics(
            physics,
            max_energy_mev=source.max_energy,
            primary_kinds=kinds,
            world=self._world(),
            entry="run",
        )
        # A source positron annihilating in flight can make a photon harder than
        # the source's maximum energy; the data must reach that too. A compiled
        # table that does not is run widened, by a sibling engine over it.
        widened = covering_engine(self, run_energy_ceiling(source.max_energy, kinds, resolved))
        if widened is not None:
            return widened.run(
                source,
                n_histories,
                n_batches,
                seed,
                pcut=pcut,
                ecut=ecut,
                transport_electrons=transport_electrons,
                primary_kind=primary_kind,
                scoring_grid=scoring_grid,
                scoring_mode=scoring_mode,
                step_energy_fraction=step_energy_fraction,
                deposit_resolution_cm=deposit_resolution_cm,
                matching_voxel_tolerance=matching_voxel_tolerance,
                msc_model=msc_model,
                progress=progress,
                concurrent_batches=concurrent_batches,
                physics=physics,
            )
        logger.info("physics models: %s (%s)", resolved.summary(), resolved.reason)
        matching = self._matching(matching_voxel_tolerance, source.max_energy, kinds)

        scorer = BatchedDoseScorer(
            scoring_grid if scoring_grid is not None else self.grid, n_batches
        )
        per_batch = n_histories // n_batches
        energy_emitted = 0.0
        energy_escaped = 0.0
        emitter = ProgressEmitter(progress, n_histories)

        history = 0
        for _ in range(n_batches):
            for _ in range(per_batch):
                state = self.rng.init_state(seed, history)
                history += 1
                primary = source.emit(state)
                kind_name = primary.kind if primary.kind is not None else primary_kind
                kind = _KIND_TO_PARTICLE[kind_name]
                # A positron primary will annihilate (at rest, or in flight under the
                # "bhabha-in-flight" model) or leave the grid, injecting 2*m_e c^2 of
                # photons from rest mass that its kinetic energy does not account for.
                # (For a photon that pair-produces, that 1.022 MeV is already inside
                # the photon's energy; a positron primary brings it as rest mass.)
                # Count it so the emitted = deposited + escaped ledger stays exact.
                rest_mass = 2.0 * ELECTRON_MASS_MEV if kind == POSITRON else 0.0
                energy_emitted += primary.weight * (primary.energy + rest_mass)
                energy_escaped += transport_history(
                    kind,
                    primary.energy,
                    primary.x,
                    primary.y,
                    primary.z,
                    primary.ux,
                    primary.uy,
                    primary.uz,
                    self.grid,
                    self.cross_sections,
                    state,
                    scorer.deposit_at,
                    pcut,
                    ecut,
                    transport_electrons,
                    weight=primary.weight,
                    deposit_weight=deposit_weight,
                    step_energy_fraction=step_energy_fraction,
                    deposit_resolution_cm=deposit_resolution_cm,
                    matching_voxel_tolerance=matching[0],
                    msc_model=msc_model,
                    field=self.magnetic_field,
                    exterior_safety=self._exterior_safety(),
                    air_gap=self.air_gap,
                    physics=resolved,
                )
            scorer.end_batch(per_batch)
            emitter.tick(per_batch)

        dose = scorer.finalize()
        return TransportResult(
            dose=dose.dose,
            dose_sigma=dose.dose_sigma,
            energy_emitted=energy_emitted,
            energy_deposited=dose.energy_deposited,
            energy_escaped=energy_escaped,
            energy_unscored=dose.energy_unscored,
            n_histories=n_histories,
            n_batches=n_batches,
            scoring_mode=scoring_mode,
            provenance=self._provenance(
                seed,
                pcut,
                ecut,
                msc_model,
                step_energy_fraction,
                deposit_resolution_cm,
                resolved,
                matching,
            ),
        )

    def run_dij(
        self,
        source: BeamletSource,
        n_histories_per_beamlet: int,
        n_batches: int,
        seed: int,
        pcut: float = PCUT_MEV,
        ecut: float = ECUT_MEV,
        transport_electrons: bool = True,
        truncation: float | None = None,
        correlated: bool = True,
        scoring_grid: ScoringGrid | None = None,
        scoring_mode: str = "dose_to_medium",
        step_energy_fraction: float | None = None,
        deposit_resolution_cm: float | None = None,
        matching_voxel_tolerance: MatchingVoxelTolerance = MATCHING_VOXEL_TOLERANCE,
        msc_model: str = "gs",
        progress: ProgressCallback | None = None,
        physics: PhysicsOptions | str = "auto",
        truncation_mode: TruncationMode = "hard",
        region_masks: Mapping[str, npt.ArrayLike] | None = None,
        voxel_mask: npt.ArrayLike | None = None,
        storage: DijStorage = "full",
    ) -> DijResult:
        """Compute the beamlet-resolved dose influence matrix over the lattice.

        History-to-beamlet mapping — the project-wide convention every backend
        follows: history ``h`` feeds beamlet ``j = h // n_histories_per_beamlet``,
        and within a beamlet, batch ``b`` owns the contiguous slice of
        ``n_histories_per_beamlet / n_batches`` histories starting at
        ``j * n_histories_per_beamlet + b * (that slice length)``. Streams are pure
        functions of ``(seed, h)``, so the Dij is bit-reproducible on one target
        regardless of how a backend schedules the transport, and a 1x1 lattice
        reproduces the open-field :meth:`run` bit for bit (test-pinned).

        Correlated sampling changes the *stream key* only: with
        ``correlated=True``, the history at within-beamlet index
        ``rw = h - j * n_histories_per_beamlet`` draws the stream ``(seed, rw)``
        instead of ``(seed, h)``, so corresponding histories of every beamlet
        replay the same random sequence — same within-bixel entry offset, same
        interaction sequence — and only the beamlet's position differs. Beamlet
        assignment, batching, scoring and the energy books are untouched, and on
        a 1x1 lattice ``rw == h``, so the open-field anchor above holds in both
        modes (test-pinned).

        Every deposit of a history's whole secondary family scores into its
        beamlet's column: the columns partition the open-field dose exactly.
        Column doses are per emitted history *of that beamlet*, MeV/g.

        Parameters mirror :meth:`run`; the two Dij-specific ones:

        Parameters
        ----------
        n_histories_per_beamlet
            Histories per beamlet (equal by design — stratified, not sampled);
            must be divisible by ``n_batches``.
        truncation
            Per-column relative truncation threshold. Accuracy-defining
            (AGENTS.md 2.8): the default ``None`` resolves from the source's
            primary kinds (:func:`~pyradmc.scoring.dij.resolve_truncation`):
            :data:`pyradmc.DIJ_TRUNCATION_RELATIVE` (1e-4) for photon beamlets,
            :data:`pyradmc.DIJ_TRUNCATION_RELATIVE_CHARGED` (also 1e-4) when they
            start electrons or positrons. A value in a call is a visible, greppable
            decision; the result records the one used.
        truncation_mode
            What happens to the entries below the threshold (see
            :class:`~pyradmc.scoring.dij.DijAssembler`): ``"hard"`` (default, the
            shipped behaviour) drops them, which biases the low-dose tail by an
            amount that grows with ``n_histories_per_beamlet``; ``"stochastic"``
            (opt-in) plays Russian roulette on them, keeping each with probability
            ``dose / threshold`` at the threshold value, so the matrix is unbiased
            for every history count (for non-negative scores: negative entries are
            dropped in both modes) at the price of the roulette's variance,
            carried in the stored sigma in expectation. The roulette draws from its
            own salted stream of ``seed``, keyed on the column within this call, so
            the result stays bit-reproducible for a seed, and two calls with the
            same seed share their roulette draws as they share their transport
            streams. Recorded in ``DijResult.truncation_mode``.
        correlated
            Key streams on the within-beamlet index so columns share random
            sequences (correlated sampling). **This is the shipped
            configuration** (default True): the noise/bias study
            (``examples/noise_bias_study.py``) found it halves the
            renormalized plan-dose error at matched per-beamlet sigma, in water
            and through a heterogeneity, and never worse on raw plan quality.
            ``correlated=False`` selects the independent mapping and exists
            only as a **test instrument** (AGENTS.md 2.10): it isolates the
            column independence the fluence-sum identity's quadrature sigma
            needs. A correlated Dij's columns are statistically dependent —
            per-column sigmas stay valid, but never combine sigmas across
            columns in quadrature. The result records the mode in
            ``DijResult.correlated``.
        scoring_grid
            Dose grid the Dij columns live on; semantics as in :meth:`run`. The
            memory lever for plan-scale problems: the dense per-group buffers and
            the sparse Dij all scale with the *scoring* voxel count, so a coarser
            dose grid shrinks them cubically while transport keeps the full CT
            resolution.
        scoring_mode
            Tally weighting of the columns, as in :meth:`run`; recorded in
            ``DijResult.scoring_mode``.
        deposit_resolution_cm
            Sub-substep deposit resolution, as in :meth:`run`. Relevant only when
            ``scoring_grid`` is finer than the transport grid, which for a Dij is
            unusual — the dose grid is normally the memory lever and therefore
            coarser, where the default ``None`` is both correct and cheaper.
        matching_voxel_tolerance
            When a chord crosses a face uncut, as in :meth:`run`.
        progress
            Optional callback, as in :meth:`run`. Ticks once per completed batch
            (``n_batches`` ticks total), each covering
            ``n_beamlets * n_histories_per_beamlet / n_batches`` histories — this
            engine iterates batch-outer, beamlet-inner, so a batch spans every
            beamlet. :meth:`~pyradmc.backends.warp.engine.WarpEngine.run_dij`
            ticks on a different axis (per beamlet group, not per batch): both
            reach the same total, but tick count and spacing differ between
            backends. Treat ``histories_done / histories_total`` as the portable
            signal (see :mod:`pyradmc.progress`).
        physics
            The physics model per process, as in :meth:`run`, resolved from
            ``source.max_energy`` and the kinds the source declares
            (:attr:`~pyradmc.geometry.source.BeamletSource.particle_kinds`; an
            undeclared source starts photons). Each primary is transported as
            the kind it carries.
        region_masks
            Optional ``{name: boolean mask}`` on the scoring grid. For each region the
            result's ``region_tallies`` keeps every column's per-batch dose summed
            over the region (:class:`~pyradmc.scoring.dij.RegionTally`), scored
            from the untruncated batch doses, from which
            :meth:`~pyradmc.scoring.dij.DijResult.region_dose` gives a plan's region
            mean or sum with its exact batch sigma in either sampling mode. ``None``
            (default) tallies nothing and costs nothing.
        voxel_mask
            Optional boolean mask on the scoring grid (a body contour, say): only voxels
            inside it are stored. The result is the unmasked matrix with the other rows
            removed, bit for bit, because the truncation threshold stays relative to the
            whole column's maximum. It saves memory, not transport time. The energy books
            and ``region_masks`` still cover the whole grid. Recorded in
            ``DijResult.voxel_mask``.
        storage
            ``"full"`` (default) stores an entry in 24 bytes: int64 voxel index, float64
            dose and sigma. ``"compact"`` takes 12: int32, float32 and float32, which
            rounds each dose and sigma by at most 6e-8 of itself. Recorded in
            ``DijResult.storage``.
        """
        check_launch_domain(self.cross_sections, source.max_energy)
        check_matching_voxel_tolerance(matching_voxel_tolerance)
        truncation = resolve_truncation(truncation, run_primary_kinds(source, "photon"))
        if n_histories_per_beamlet < 1:
            raise ValueError(
                f"need at least one history per beamlet, got {n_histories_per_beamlet}"
            )
        if n_histories_per_beamlet % n_batches != 0:
            raise ValueError(
                f"n_histories_per_beamlet={n_histories_per_beamlet} not divisible by "
                f"n_batches={n_batches}; unequal batches would weight batch means inconsistently"
            )

        deposit_weight = _deposit_weight_for(
            scoring_mode, self.cross_sections, ecut, transport_electrons
        )
        kinds = run_primary_kinds(source, "photon")
        resolved = resolve_physics(
            physics,
            max_energy_mev=source.max_energy,
            primary_kinds=kinds,
            world=self._world(),
            entry="dij",
        )
        widened = covering_engine(self, run_energy_ceiling(source.max_energy, kinds, resolved))
        if widened is not None:
            return widened.run_dij(
                source,
                n_histories_per_beamlet,
                n_batches,
                seed,
                pcut=pcut,
                ecut=ecut,
                transport_electrons=transport_electrons,
                truncation=truncation,
                correlated=correlated,
                scoring_grid=scoring_grid,
                scoring_mode=scoring_mode,
                step_energy_fraction=step_energy_fraction,
                deposit_resolution_cm=deposit_resolution_cm,
                matching_voxel_tolerance=matching_voxel_tolerance,
                msc_model=msc_model,
                progress=progress,
                physics=physics,
                truncation_mode=truncation_mode,
                region_masks=region_masks,
                voxel_mask=voxel_mask,
                storage=storage,
            )
        logger.info("physics models: %s (%s)", resolved.summary(), resolved.reason)
        matching = self._matching(matching_voxel_tolerance, source.max_energy, kinds)
        n_beamlets = source.n_beamlets
        scoring = scoring_grid if scoring_grid is not None else ScoringGrid.for_grid(self.grid)
        regions = region_voxel_indices(region_masks, scoring.shape)
        check_storage(storage)
        scorer = BatchedBeamletScorer(scoring, n_batches, n_beamlets, regions)
        # Built before transport so a bad truncation argument fails before the run.
        assembler = DijAssembler(
            grid_shape=scoring.shape,
            n_beamlets=n_beamlets,
            n_histories_per_beamlet=n_histories_per_beamlet,
            n_batches=n_batches,
            truncation=truncation,
            correlated=correlated,
            scoring_mode=scoring_mode,
            truncation_mode=truncation_mode,
            voxel_mask=dij_voxel_mask(voxel_mask, scoring.shape),
            storage=storage,
            seed=seed,
            provenance=self._provenance(
                seed,
                pcut,
                ecut,
                msc_model,
                step_energy_fraction,
                deposit_resolution_cm,
                resolved,
                matching,
            ),
        )
        energy_emitted, energy_escaped = self._transport_beamlets(
            source,
            scorer,
            n_histories_per_beamlet,
            n_batches,
            seed,
            correlated,
            pcut,
            ecut,
            transport_electrons,
            deposit_weight,
            step_energy_fraction,
            deposit_resolution_cm,
            matching[0],
            msc_model,
            resolved,
            ProgressEmitter(progress, n_beamlets * n_histories_per_beamlet),
        )

        block = scorer.finalize()
        assembler.region_tallies = block.region_tallies
        assembler.add_block(0, block.dose, block.sigma)
        return assembler.finalize(
            energy_emitted=energy_emitted,
            energy_deposited=block.energy_deposited,
            energy_escaped=energy_escaped,
            energy_unscored=block.energy_unscored,
        )

    def run_beamlet_contraction(
        self,
        source: BeamletSource,
        voxel_weights: np.ndarray,
        n_histories_per_beamlet: int,
        n_batches: int,
        seed: int,
        pcut: float = PCUT_MEV,
        ecut: float = ECUT_MEV,
        transport_electrons: bool = True,
        correlated: bool = True,
        scoring_grid: ScoringGrid | None = None,
        scoring_mode: str = "dose_to_medium",
        step_energy_fraction: float | None = None,
        deposit_resolution_cm: float | None = None,
        matching_voxel_tolerance: MatchingVoxelTolerance = MATCHING_VOXEL_TOLERANCE,
        msc_model: str = "gs",
        progress: ProgressCallback | None = None,
        physics: PhysicsOptions | str = "auto",
    ) -> ContractionResult:
        """Score ``g_j = sum_v a_v D_vj`` per beamlet without assembling the Dij.

        ``voxel_weights`` (``a``) has the scoring grid's shape — typically ``dL/dD``
        of a plan objective, so ``g`` is the objective's gradient with respect to
        the column weights or, with aperture-edge columns, the leaf positions. The
        histories, their mapping and every other parameter are those of
        :meth:`run_dij`, so ``values`` equals the untruncated Dij columns contracted
        with ``a``; the per-batch contraction carries its own sigma. See
        :mod:`pyradmc.scoring.contraction`.
        """
        check_launch_domain(self.cross_sections, source.max_energy)
        check_matching_voxel_tolerance(matching_voxel_tolerance)
        if n_histories_per_beamlet < 1:
            raise ValueError(
                f"need at least one history per beamlet, got {n_histories_per_beamlet}"
            )
        if n_histories_per_beamlet % n_batches != 0:
            raise ValueError(
                f"n_histories_per_beamlet={n_histories_per_beamlet} not divisible by "
                f"n_batches={n_batches}; unequal batches would weight batch means inconsistently"
            )
        deposit_weight = _deposit_weight_for(
            scoring_mode, self.cross_sections, ecut, transport_electrons
        )
        kinds = run_primary_kinds(source, "photon")
        resolved = resolve_physics(
            physics,
            max_energy_mev=source.max_energy,
            primary_kinds=kinds,
            world=self._world(),
            entry="dij",
        )
        widened = covering_engine(self, run_energy_ceiling(source.max_energy, kinds, resolved))
        if widened is not None:
            return widened.run_beamlet_contraction(
                source,
                voxel_weights,
                n_histories_per_beamlet,
                n_batches,
                seed,
                pcut=pcut,
                ecut=ecut,
                transport_electrons=transport_electrons,
                correlated=correlated,
                scoring_grid=scoring_grid,
                scoring_mode=scoring_mode,
                step_energy_fraction=step_energy_fraction,
                deposit_resolution_cm=deposit_resolution_cm,
                matching_voxel_tolerance=matching_voxel_tolerance,
                msc_model=msc_model,
                progress=progress,
                physics=physics,
            )
        logger.info("physics models: %s (%s)", resolved.summary(), resolved.reason)
        matching = self._matching(matching_voxel_tolerance, source.max_energy, kinds)
        n_beamlets = source.n_beamlets
        scoring = scoring_grid if scoring_grid is not None else ScoringGrid.for_grid(self.grid)
        scorer = ContractionScorer(scoring, n_batches, n_beamlets, voxel_weights)
        energy_emitted, energy_escaped = self._transport_beamlets(
            source,
            scorer,
            n_histories_per_beamlet,
            n_batches,
            seed,
            correlated,
            pcut,
            ecut,
            transport_electrons,
            deposit_weight,
            step_energy_fraction,
            deposit_resolution_cm,
            matching[0],
            msc_model,
            resolved,
            ProgressEmitter(progress, n_beamlets * n_histories_per_beamlet),
        )
        values, sigma, deposited, unscored = scorer.finalize()
        return ContractionResult(
            values=values,
            sigma=sigma,
            n_histories_per_beamlet=n_histories_per_beamlet,
            n_batches=n_batches,
            correlated=correlated,
            energy_emitted=energy_emitted,
            energy_deposited=deposited,
            energy_escaped=energy_escaped,
            energy_unscored=unscored,
            provenance=self._provenance(
                seed,
                pcut,
                ecut,
                msc_model,
                step_energy_fraction,
                deposit_resolution_cm,
                resolved,
                matching,
            ),
        )

    def _transport_beamlets(
        self,
        source: BeamletSource,
        scorer: _BeamletScorer,
        n_histories_per_beamlet: int,
        n_batches: int,
        seed: int,
        correlated: bool,
        pcut: float,
        ecut: float,
        transport_electrons: bool,
        deposit_weight: DepositWeightFn,
        step_energy_fraction: float | None,
        deposit_resolution_cm: float | None,
        matching_voxel_tolerance: float | None,
        msc_model: str,
        physics: ResolvedPhysics,
        emitter: ProgressEmitter,
    ) -> tuple[float, float]:
        """Transport every beamlet's histories into ``scorer``; return the energy books.

        The one batch-outer, beamlet-inner loop and history mapping shared by
        :meth:`run_dij` and :meth:`run_beamlet_contraction` (the convention is
        documented on :meth:`run_dij`), so the two transport the same histories.
        ``matching_voxel_tolerance`` and ``physics`` arrive resolved.
        """
        n_beamlets = source.n_beamlets
        per_batch = n_histories_per_beamlet // n_batches
        energy_emitted = 0.0
        energy_escaped = 0.0
        for batch in range(n_batches):
            for beamlet in range(n_beamlets):
                deposit = partial(scorer.deposit_at, beamlet)
                for r in range(per_batch):
                    rw = batch * per_batch + r
                    h = beamlet * n_histories_per_beamlet + rw
                    state = self.rng.init_state(seed, rw if correlated else h)
                    primary = source.emit(beamlet, state)
                    kind = _KIND_TO_PARTICLE[primary.kind if primary.kind is not None else "photon"]
                    # A source positron brings 2 m_e c^2 of rest mass; see run().
                    rest_mass = 2.0 * ELECTRON_MASS_MEV if kind == POSITRON else 0.0
                    energy_emitted += primary.weight * (primary.energy + rest_mass)
                    energy_escaped += transport_history(
                        kind,
                        primary.energy,
                        primary.x,
                        primary.y,
                        primary.z,
                        primary.ux,
                        primary.uy,
                        primary.uz,
                        self.grid,
                        self.cross_sections,
                        state,
                        deposit,
                        pcut,
                        ecut,
                        transport_electrons,
                        weight=primary.weight,
                        deposit_weight=deposit_weight,
                        step_energy_fraction=step_energy_fraction,
                        deposit_resolution_cm=deposit_resolution_cm,
                        matching_voxel_tolerance=matching_voxel_tolerance,
                        msc_model=msc_model,
                        field=self.magnetic_field,
                        exterior_safety=self._exterior_safety(),
                        air_gap=self.air_gap,
                        physics=physics,
                    )
            scorer.end_batch(per_batch)
            emitter.tick(n_beamlets * per_batch)
        return energy_emitted, energy_escaped
