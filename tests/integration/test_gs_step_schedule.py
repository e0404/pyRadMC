"""The angular substep cap is a Gaussian-validity limit, not applied under GS.

``STEP_HINGE_THETA2_MAX`` exists because the small-angle Gaussian hinge is
invalid at large per-step angles. The Goudsmit-Saunderson sampler is exact at
arbitrary angle — that validity is the reason it was built — so under
``msc_model="gs"`` the substep takes the full energy-limited length and the cap
is not applied (maintainer decision 2026-07-21; validated with the cap lifted on
the R50/detour and PDD-gamma gates and the realistic tabulated spectral thorax).

Both tests count substeps by spying the one sampler call each model makes per
substep; counts are deterministic at a fixed seed, so the bands are physics
statements, not statistical tolerances.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

import pyradmc.transport.electron as electron_module
from pyradmc.backends.ref.engine import ReferenceEngine
from pyradmc.data.analytic import AnalyticCrossSections
from pyradmc.geometry.grid import VoxelGrid
from pyradmc.geometry.source import ParallelBeamSource
from pyradmc.rng.host import HostRNG
from tests.conftest import SEED

N_HISTORIES = 150
ENERGY_MEV = 6.0


@pytest.fixture(scope="module")
def shared_engine() -> tuple[ReferenceEngine, ParallelBeamSource]:
    """One engine (and so one GS table cache) for the whole module.

    The GS tables are memoized per source instance; a fresh source per test
    rebuilds them from scratch, which is the dominant cost of these tests by
    far. Sharing is safe: the engine holds no per-run state, and the substep
    counts are deterministic at the fixed seed.
    """
    grid = VoxelGrid.uniform_water(shape=(16, 16, 24), spacing=(1.0, 1.0, 1.0))
    xs = AnalyticCrossSections(geometry_densities=grid.max_density_by_material())
    source = ParallelBeamSource(energy=ENERGY_MEV, z=-0.5, x_range=(0.0, 16.0), y_range=(0.0, 16.0))
    return ReferenceEngine(grid=grid, cross_sections=xs, rng=HostRNG()), source


def _substep_count(
    monkeypatch: pytest.MonkeyPatch,
    shared: tuple[ReferenceEngine, ParallelBeamSource],
    msc_model: str,
    fraction: float,
) -> int:
    """Substeps taken transporting ``N_HISTORIES`` electrons on a coarse grid.

    Coarse 1 cm voxels so the voxel-face cap rarely binds and the energy/angular
    interplay is what the count measures.
    """
    engine, source = shared
    xs = engine.cross_sections

    calls = {"n": 0}
    if msc_model == "gs":
        original = type(xs).sample_gs_cos_theta

        def spy_gs(self: AnalyticCrossSections, *args: object, **kwargs: object) -> float:
            calls["n"] += 1
            return original(self, *args, **kwargs)  # type: ignore[arg-type]

        monkeypatch.setattr(type(xs), "sample_gs_cos_theta", spy_gs)
    else:
        original_hinge = electron_module.sample_hinge_cos_theta

        def spy_hinge(mean_square_angle: float, rng_state: object) -> float:
            calls["n"] += 1
            return original_hinge(mean_square_angle, rng_state)

        monkeypatch.setattr(electron_module, "sample_hinge_cos_theta", spy_hinge)

    engine.run(
        source,
        n_histories=N_HISTORIES,
        n_batches=2,
        seed=SEED,
        primary_kind="electron",
        msc_model=msc_model,
        step_energy_fraction=fraction,
    )
    return calls["n"]


def test_gs_takes_the_energy_limited_step_at_large_fraction(
    monkeypatch: pytest.MonkeyPatch, shared_engine: tuple[ReferenceEngine, ParallelBeamSource]
) -> None:
    """At ``f = 0.20`` GS takes far fewer substeps: the angular cap is not applied.

    Under the Gaussian model the cap re-binds at ``f`` beyond ~0.057 in water,
    clamping the effective step regardless of the requested fraction — measured
    in the f-sweep as the reason raising ``f`` alone bought only ~5 percent.
    Under GS the full energy-limited step stands. The measured schedule ratio is
    ~3.5x; the band asserts half of it so grid detail cannot flake the test.
    """
    gaussian = _substep_count(monkeypatch, shared_engine, "gaussian", 0.20)
    gs = _substep_count(monkeypatch, shared_engine, "gs", 0.20)
    assert gs < 0.55 * gaussian, (
        f"GS took {gs} substeps vs Gaussian {gaussian} at f=0.20 — the angular cap "
        "appears to still bind under GS"
    )


SCHEDULE_BAND = (0.97, 1.03)
"""The physics bound: GS and Gaussian substep counts agree within 3 % at ``f = 0.05``."""
SCHEDULE_BATCHES = 30
"""Batches of the shipped-fraction comparison: 5 histories each, the same 150 histories
(a history's stream depends only on the seed and its index, not on the batching)."""
SCHEDULE_ALPHA = 0.01
"""One-sided level at each end of the band: the test fails only if the ratio lies
outside it by more than ``t(1 - alpha, batches - 1)`` of its own sigma."""


def _batch_counts(
    monkeypatch: pytest.MonkeyPatch,
    shared: tuple[ReferenceEngine, ParallelBeamSource],
    msc_model: str,
    fraction: float,
    seed: int = SEED,
) -> np.ndarray:
    """Substeps per batch over ``SCHEDULE_BATCHES`` batches of the ``N_HISTORIES``.

    The same spy as :func:`_substep_count`; the per-batch counts are read at each
    batch's progress tick.
    """
    engine, source = shared
    xs = engine.cross_sections
    calls = {"n": 0}
    if msc_model == "gs":
        original = type(xs).sample_gs_cos_theta

        def spy_gs(self: AnalyticCrossSections, *args: object, **kwargs: object) -> float:
            calls["n"] += 1
            return original(self, *args, **kwargs)  # type: ignore[arg-type]

        monkeypatch.setattr(type(xs), "sample_gs_cos_theta", spy_gs)
    else:
        original_hinge = electron_module.sample_hinge_cos_theta

        def spy_hinge(mean_square_angle: float, rng_state: object) -> float:
            calls["n"] += 1
            return original_hinge(mean_square_angle, rng_state)

        monkeypatch.setattr(electron_module, "sample_hinge_cos_theta", spy_hinge)

    cumulative: list[int] = []
    engine.run(
        source,
        n_histories=N_HISTORIES,
        n_batches=SCHEDULE_BATCHES,
        seed=seed,
        primary_kind="electron",
        msc_model=msc_model,
        step_energy_fraction=fraction,
        progress=lambda event: cumulative.append(calls["n"]),
    )
    monkeypatch.undo()
    assert len(cumulative) == SCHEDULE_BATCHES
    return np.diff(np.asarray(cumulative, dtype=float), prepend=0.0)


def schedule_ratio(gaussian: np.ndarray, gs: np.ndarray) -> tuple[float, float]:
    """The GS/Gaussian substep-count ratio and its sigma from paired batches.

    Delta method on the ratio of sums: with ``d_b = gs_b - R gaussian_b`` the
    variance of ``R`` is ``var(mean d) / mean(gaussian)^2``. The two arms share
    the batches' streams, so the pairing is kept.
    """
    ratio = float(gs.sum() / gaussian.sum())
    residual = gs - ratio * gaussian
    n = len(gaussian)
    sigma = float(np.sqrt(residual.var(ddof=1) / n) / gaussian.mean())
    return ratio, sigma


def assert_schedule_within_band(ratio: float, sigma: float, batches: int) -> None:
    """Fail only if the ratio is outside the band by more than ``k`` sigma."""
    k = float(stats.t.ppf(1.0 - SCHEDULE_ALPHA, batches - 1))
    low, high = SCHEDULE_BAND
    assert low - k * sigma <= ratio <= high + k * sigma, (
        f"substep counts diverge at the shipped default: GS/Gaussian {ratio:.4f} "
        f"+- {sigma:.4f} lies outside [{low}, {high}] by more than {k:.2f} sigma "
        "- the angular cap should be inert here"
    )


def test_schedules_agree_at_the_shipped_default_fraction(
    monkeypatch: pytest.MonkeyPatch, shared_engine: tuple[ReferenceEngine, ParallelBeamSource]
) -> None:
    """At ``f = 0.05`` in water the cap is inert, so the schedules coincide.

    Measured (2026-07-20, the falsified-premise result): ``s_theta / s_E >= 1.14``
    pointwise across the transported range in water, so removing the cap under GS
    changes nothing at the shipped default - GS alone is NOT a speed lever. If the
    ratio leaves the band, either the cap has started binding at the default
    (scattering-power data changed) or the conditional was wired wrong. The
    residual difference is path-length feedback from the differing deflections,
    not schedule.

    The band is the hypothesis; the count ratio at 150 histories is a statistic,
    sigma about 0.02, so it is tested against its own uncertainty
    (``schedule_ratio``: 30 paired batches of 5 histories, delta method) and fails
    only outside the band by more than ``t(0.99, 29) = 2.46`` sigma. The bare band
    it replaces failed 3 of 12 seeds on the code it was written for and 5 of 12
    after the carried flight (docs/decisions.md, "Discrete events across a cut
    substep"); the ratio itself is 0.978 at 1500 histories.

    Calibration (2026-12-15, 120 seeds ``SEED + 104729 k``, k = 0 to 119, this code):
    the ratio is 0.983 pooled, seed spread 0.021 against a median sigma of 0.022
    (z spread 1.03, so the sigma is right). False alarms: 0 of 120 (the bare band:
    34 of 120). With the GS arm's per-batch counts rescaled to put the ratio on an
    edge of the band, 1 of 120 at 0.97 and 1 of 120 at 1.03, the nominal 1 %.
    Power, injected the same way (GS counts scaled): a GS schedule 5 % shorter
    (ratio 0.934) 31 %; ratio 0.92 44 %, 0.90 78 %. The power against a 5 % bias is
    poor at 150 histories; it was not bought with more histories (AGENTS.md 2.4).
    """
    gaussian = _batch_counts(monkeypatch, shared_engine, "gaussian", 0.05)
    gs = _batch_counts(monkeypatch, shared_engine, "gs", 0.05)
    ratio, sigma = schedule_ratio(gaussian, gs)
    assert_schedule_within_band(ratio, sigma, SCHEDULE_BATCHES)


def test_gaussian_schedule_is_untouched_by_the_conditional(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The Gaussian instrument path must stay bit-stable under the conditional.

    Cheap proxy at transport level: dose from a Gaussian-instrument run is
    exactly reproducible against itself with the conditional in place (same
    seed, same stream). Guards against an accidental reorder of the min() that
    would change float evaluation on the instrument path every paired
    comparison replays. Explicit ``msc_model`` since the shipped default is GS.
    """
    grid = VoxelGrid.uniform_water(shape=(12, 12, 16), spacing=(1.0, 1.0, 1.0))
    xs = AnalyticCrossSections(geometry_densities=grid.max_density_by_material())
    source = ParallelBeamSource(energy=ENERGY_MEV, z=-0.5, x_range=(0.0, 12.0), y_range=(0.0, 12.0))
    engine = ReferenceEngine(grid=grid, cross_sections=xs, rng=HostRNG())
    kwargs = dict(n_histories=200, n_batches=2, seed=SEED, primary_kind="electron")
    a = engine.run(source, msc_model="gaussian", **kwargs)
    b = engine.run(source, msc_model="gaussian", **kwargs)
    np.testing.assert_array_equal(a.dose, b.dose)
