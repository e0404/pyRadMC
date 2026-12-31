"""Backend-agnostic transport results.

Every backend returns the same result type from ``run``, so tests and callers compare
backends without caring which engine produced what. Defined here, above the backend
subpackages, because a result is not backend code (AGENTS.md section 3: backends hold
launch and memory management only).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from pyradmc.physics_options import ResolvedPhysics

__all__ = ["RunProvenance", "TransportResult"]


@dataclass(frozen=True)
class RunProvenance:
    """The configuration a result was produced under, carried with the result.

    A dose array outlives the process that made it: it is archived, handed to an
    optimizer, attached to a plan, compared against a run from six months ago. Every
    field here changes the numbers, and none of them is recoverable from the array
    afterwards — so a result that does not carry them is not reproducible, however
    carefully the run was scripted.

    This is a record, not a control surface: constructing one does not configure
    anything, and the engines fill it in from the arguments they were actually
    called with (a resolved ``step_energy_fraction``, not the ``None`` the caller
    may have passed).

    A beamlet contraction adds the fold that produced it (:attr:`fold`, and for the
    deposit fold its scale and bands): the deposit and dense folds, and the deposit
    fold at two scales, agree only to rounding (~1e-10 relative) and not bit for bit,
    so two contractions with otherwise equal records are not interchangeable without
    them. They are ``None`` where they do not apply.
    """

    version: str
    """``pyradmc.__version__`` of the engine that produced the result."""
    backend: str
    """``"ref"`` or ``"warp"``."""
    device: str
    """``"cpu"`` or a CUDA device such as ``"cuda:0"``. Results are bit-reproducible
    for a given seed *on one device*, never across devices (AGENTS.md section 2.3)."""
    seed: int
    """Global seed; history ``i`` used the stream ``(seed, i)``."""
    pcut_mev: float
    """Photon transport cutoff in MeV."""
    ecut_mev: float
    """Electron transport and production cutoff, kinetic energy in MeV."""
    msc_model: str
    """Multiple-scattering model: ``"gs"`` (shipped) or ``"gaussian"``."""
    step_energy_fraction: float
    """Resolved electron substep energy-loss fraction, never ``None``."""
    cross_sections: str
    """Cross-section provenance, from
    :attr:`~pyradmc.data.interface.CrossSectionSource.provenance` — the compiled
    library citation for a tabulated source, the parameterization for the analytic
    one. This is the field that distinguishes two otherwise identical runs."""
    deposit_resolution_cm: float | None = None
    """Longest piece a half-substep's continuous energy loss was filed as, in cm.

    ``None`` is the single midpoint deposit — the default, and what every result
    produced before this option existed used. A value moves dose *within* a
    transport voxel (never between voxels, and never any total), so two runs that
    differ only here agree on the energy books and on any dose scored at voxel
    resolution, and can differ below it. That is exactly why it is recorded: it is
    not recoverable from the dose array."""
    matching_voxel_tolerance: float | None = None
    """The matching-voxel tolerance the run used, resolved — never ``"auto"``
    (:func:`~pyradmc.transport.electron.resolve_matching_voxel_tolerance`). ``None``
    is the rule off: every electron hinge chord was cut at the first face it reached,
    as in every result before the option existed. A tolerance is the rule on: a chord
    was not cut at a face into a voxel of the same material whose density was within
    that fraction (``0.0``: identical voxels only). It moves electron dose wherever a
    chord crosses a face, so it is recorded. ``None`` on a hand-built record too."""
    matching_voxel_reason: str | None = field(default=None, compare=False)
    """Why the run used that tolerance: what ``"auto"`` read (the primary kinds, the
    maximum energy against the high-energy threshold, the field), or that it was set
    explicitly. Commentary, like :attr:`ResolvedPhysics.reason
    <pyradmc.physics_options.ResolvedPhysics.reason>`: two records that differ only
    here compare equal. ``None`` only on a hand-built record."""
    magnetic_field: str | None = None
    """Provenance of the static magnetic field the charged particles were bent by,
    from :attr:`~pyradmc.geometry.field.MagneticField.provenance`; ``None`` when the
    engine was built without one. An explicit zero field reproduces that path
    byte for byte on each target. The field is engine data, not a run
    option, so it is recorded here rather than inferred from the engine later."""
    exterior_air: str | None = None
    """Provenance of the exterior-air map the run actually stepped by, from
    :attr:`~pyradmc.geometry.exterior.ExteriorAirMap.provenance`; ``None`` for the
    current stepping, including when a map was given but is inert (no field, a zero
    field, a non-uniform field). It distinguishes two otherwise identical field runs."""
    air_gap: str | None = None
    """Provenance of the air outside the grid, from
    :attr:`~pyradmc.geometry.air_gap.AirGap.provenance`; ``None`` when the engine was
    built without one (the world outside the grid is then vacuum). How the air was
    crossed is ``physics.air_gap``."""
    physics: ResolvedPhysics | None = None
    """The physics models the run used, resolved — never ``"auto"``.

    What :func:`pyradmc.physics_options.resolve_physics` made of the call's
    ``physics`` argument: one registered model per process. Every engine run fills
    it; ``None`` only on a hand-built record."""
    cross_section_extension: str | None = None
    """How the engine widened its compiled cross-section table for this run, or ``None``.

    Set when the run's energy ceiling lay above the table's top and the engine ran on
    the same table compiled wider (:mod:`pyradmc.data.tabulated.extension`): the
    original and widened tops, the run ceiling, and the widened table's recipe
    digest (its cache key). ``cross_sections`` is then the widened table's citation,
    which is the original's."""
    fold: str | None = None
    """How a beamlet contraction's deposits became per-beamlet values, as the fold
    that *produced the result*: ``"deposit"`` or ``"dense"``. ``None`` for everything
    that is not a contraction (a forward run, a Dij). A deposit fold that fell back to
    the dense fold at run time (a weight range beyond the octave bands, or an overflow
    guard no rescale satisfied) is ``"dense"`` here: the two folds round differently
    (about 1e-10 relative), so the result carries the fold that ran, not the one asked
    for."""
    fold_requested: str | None = None
    """The ``fold`` the caller asked a contraction for; ``None`` outside a contraction.
    It differs from :attr:`fold` exactly when the deposit fold fell back to the dense
    one, which is worth seeing in a record even though the numbers are the dense
    fold's either way."""
    fold_scale_exponent: int | None = None
    """``log2 K_0``, the power-of-two scale the deposit fold's integer accumulation ran
    at, as of the pass the result came from: after an overflow-guard rescale it is the
    rescaled exponent, not the a-priori one. A different ``K_0`` rounds every deposit
    differently, so it is not recoverable from the values. ``None`` unless
    :attr:`fold` is ``"deposit"``."""
    fold_bands: int | None = None
    """Number of octave bands of the deposit fold's accumulators (each with its own
    scale ``K_0 2**(b W)``); with :attr:`fold_scale_exponent` and
    :attr:`fold_band_width` it fixes the rounding. ``None`` unless :attr:`fold` is
    ``"deposit"``."""
    fold_band_width: int | None = None
    """Octaves per band, ``W``; ``None`` unless :attr:`fold` is ``"deposit"``."""

    def summary(self) -> str:
        """One-line human-readable digest, for logs and file headers."""
        physics = "unrecorded" if self.physics is None else self.physics.summary()
        match_reason = (
            "" if self.matching_voxel_reason is None else f" [{self.matching_voxel_reason}]"
        )
        widened = (
            ""
            if self.cross_section_extension is None
            else f" xs_widened=[{self.cross_section_extension}]"
        )
        line = (
            f"pyradmc {self.version} {self.backend}/{self.device} seed={self.seed} "
            f"pcut={self.pcut_mev} ecut={self.ecut_mev} msc={self.msc_model} "
            f"step={self.step_energy_fraction} deposit_res={self.deposit_resolution_cm} "
            f"match_tol={self.matching_voxel_tolerance}{match_reason} "
            f"physics=[{physics}] xs=[{self.cross_sections}]{widened} "
            f"B=[{self.magnetic_field}] air=[{self.exterior_air}] gap=[{self.air_gap}]"
        )
        if self.fold is None:
            return line
        if self.fold == "deposit":
            fold = (
                f"deposit K=2**{self.fold_scale_exponent} "
                f"bands={self.fold_bands}x{self.fold_band_width}"
            )
        elif self.fold_requested != self.fold:
            fold = f"{self.fold} (fell back from {self.fold_requested})"
        else:
            fold = self.fold
        return f"{line} fold=[{fold}]"


@dataclass(frozen=True)
class TransportResult:
    """One engine run: batched dose estimate plus exact energy bookkeeping.

    ``energy_emitted == energy_deposited + energy_unscored + energy_escaped`` holds
    to accumulation precision of the producing backend — float64 exact for ``ref``,
    float32 transport arithmetic plus scoring quantization for ``warp`` — and is
    asserted in the integration tier at each backend's documented tolerance.

    ``energy_escaped`` is a *ledger*, not purely physical escape: it
    also carries the net weight-energy Russian roulette removes from the transported
    population (kills positive, survivor boosts negative), which is exactly what
    keeps the identity above exact per run under variance reduction.

    ``energy_unscored`` is deposit energy that landed inside the transport grid but
    outside the scoring grid (decoupled dose grid). It is exactly zero when
    the scoring grid covers the transport grid — in particular for the default
    score-on-the-transport-grid configuration.
    """

    dose: np.ndarray
    """Per-voxel dose on the scoring grid, MeV/g per emitted history."""
    dose_sigma: np.ndarray
    """Per-voxel 1-sigma standard error from batch statistics."""
    energy_emitted: float
    energy_deposited: float
    energy_escaped: float
    n_histories: int
    n_batches: int
    energy_unscored: float = 0.0
    scoring_mode: str = "dose_to_medium"
    """Tally weighting the dose was produced under: ``"dose_to_medium"``
    or ``"dose_to_water"``. The energy books are physical in both modes."""
    provenance: RunProvenance | None = None
    """How this result was produced; see :class:`RunProvenance`.

    Optional on the dataclass so that a hand-assembled result (a test instrument, a
    reload from disk) need not fabricate one, but **every engine run populates it** —
    that contract is test-pinned rather than expressed in the type, because it is a
    property of the engines, not of the container."""
