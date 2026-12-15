"""The ``"transport"`` air gap: the air outside the grid stepped like a voxel.

With an :class:`~pyradmc.geometry.air_gap.AirGap` and ``air_gap="transport"`` (what
``"auto"`` resolves to for a forward run), photons, electrons and positrons are
transported through the air box with the voxels' physics, in a homogeneous medium
that is never voxelized; a particle that leaves the grid may come back, and the
energy left in the air is escaped. Oracles:

- an air box that *is* the grid holds no air: the run equals one without an air
  gap bit for bit, on each target;
- the books close, and the provenance says ``"transport"`` for a run and
  ``"analytic"`` for a Dij;
- **the bath is the voxels**: the AirGap's medium need not be air. A small water
  grid inside a box of water at unit density must get the dose the same region of
  a voxelized water grid of the box's size gets, by the batched chi-squared,
  including the scatter and backscatter that come back from the medium around the
  grid, which the analytic crossing cannot return;
- a photon beam that misses the grid deposits nothing in it under the analytic
  crossing, and the scatter of the medium around it under transport;
- reference against Warp, CPU and CUDA, by the batched chi-squared; the bath's
  electron field by blocks of voxels and the unequal-covariance Hotelling T^2, a
  calibrated test with pre-declared retries (AGENTS.md section 2.4).

The comparison against Fermi-Eyges, where the analytic crossing is valid, is in
``tests/integration/test_air_gap_fermi_eyges.py``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest

from pyradmc.backends.ref.engine import ReferenceEngine
from pyradmc.data.analytic import AnalyticCrossSections
from pyradmc.data.materials import WATER
from pyradmc.geometry.air_gap import AirGap
from pyradmc.geometry.electron_spot import (
    GaussianElectronSpotBeamletSource,
    GaussianElectronSpotSource,
)
from pyradmc.geometry.grid import VoxelGrid
from pyradmc.geometry.source import ParallelBeamSource, PencilBeamSource, Primary, Source
from pyradmc.physics_options import PhysicsOptions
from pyradmc.rng import RNGState
from pyradmc.rng.host import HostRNG
from tests.conftest import (
    SEED,
    assert_chi2_consistent_batched,
    assert_hotelling_consistent_batched,
    calibrated_retry,
)

ANALYTIC = PhysicsOptions(air_gap="analytic")
TRANSPORT = PhysicsOptions(air_gap="transport")

# A 15 MeV electron spot 100 cm upstream of a 10 cm water cube, in dry air.
ENERGY = 15.0
CENTER = (5.0, 5.0, -100.0)
GAP = AirGap(lower=(-20.0, -20.0, -101.0), upper=(30.0, 30.0, 11.0))

# The bath: a 4 cm water cube inside a 10 cm box of water at unit density, against a
# 10 cm voxelized water cube whose central 4 cm are the small grid's voxels.
BATH = AirGap(lower=(-3.0, -3.0, -3.0), upper=(7.0, 7.0, 7.0), density=1.0, material=WATER)
INNER = (slice(3, 7), slice(3, 7), slice(3, 7))
# The voxelized bath runs on its own seed: its histories must be independent of the
# bath's for the chi-squared, and with one seed both would start on one stream.
VOXEL_SEED = SEED + 1


@dataclass(frozen=True)
class PositronPencil(Source):
    """A positron pencil: the run starts positrons, whose rest mass is in the books."""

    energy: float
    position: tuple[float, float, float]

    @property
    def max_energy(self) -> float:
        return self.energy

    @property
    def particle_kinds(self) -> frozenset[str]:
        return frozenset({"positron"})

    def emit(self, rng_state: RNGState) -> Primary:
        return Primary(self.energy, *self.position, 0.0, 0.0, 1.0, kind="positron")


# The bath's sources, broad beams over the small grid's face: 10 MeV electrons from
# 1 cm upstream in the bath (they cross the bath, the grid, and range out in the bath
# behind it), 2 MeV photons from the box's upstream face. And pencils that pass
# beside the small grid, parallel to its side face.
BATH_SOURCES = {
    "electrons": (ParallelBeamSource(10.0, -1.0, (0.5, 3.5), (0.5, 3.5)), "electron"),
    "photons": (ParallelBeamSource(2.0, -3.0, (0.5, 3.5), (0.5, 3.5)), "photon"),
}
BESIDE = {
    "electron": PencilBeamSource(6.0, (4.5, 2.0, -0.5), (0.0, 0.0, 1.0)),
    "photon": ParallelBeamSource(2.0, -3.0, (4.05, 4.55), (0.0, 4.0)),
}


def _xs() -> AnalyticCrossSections:
    return AnalyticCrossSections(geometry_densities=((WATER, 1.0),))


def _cube() -> VoxelGrid:
    return VoxelGrid.uniform_water(shape=(10, 10, 10), spacing=(1.0, 1.0, 1.0))


def _small() -> VoxelGrid:
    return VoxelGrid.uniform_water(shape=(4, 4, 4), spacing=(1.0, 1.0, 1.0))


def _voxelized_bath() -> VoxelGrid:
    return VoxelGrid.uniform_water(
        shape=(10, 10, 10), spacing=(1.0, 1.0, 1.0), origin=(-3.0, -3.0, -3.0)
    )


def _spot(energy: float = ENERGY, sigma: float = 0.2) -> GaussianElectronSpotSource:
    return GaussianElectronSpotSource(energy=energy, center=CENTER, sigma_u=sigma, sigma_v=sigma)


def _ref(grid: VoxelGrid, air_gap: AirGap | None) -> ReferenceEngine:
    return ReferenceEngine(grid=grid, cross_sections=_xs(), rng=HostRNG(), air_gap=air_gap)


def _balance(result) -> float:
    return result.energy_deposited + result.energy_escaped + result.energy_unscored


def _assert_bath_is_voxels(bath, voxels) -> None:
    inner, inner_sigma = voxels.dose[INNER], voxels.dose_sigma[INNER]
    mask = (bath.dose_sigma > 0) & (inner_sigma > 0) & (bath.dose > 0.05 * bath.dose.max())
    assert np.count_nonzero(mask) > 40
    assert_chi2_consistent_batched(
        bath.dose, bath.dose_sigma, bath.n_batches, inner, inner_sigma, voxels.n_batches, mask=mask
    )


class TestReference:
    def test_auto_transports_a_run_and_crosses_analytically_in_a_dij(self) -> None:
        engine = _ref(_cube(), GAP)
        run = engine.run(_spot(), n_histories=20, n_batches=2, seed=SEED)
        spots = GaussianElectronSpotBeamletSource(
            energies=ENERGY, centers=(CENTER,), sigma_u=0.2, sigma_v=0.2
        )
        dij = engine.run_dij(spots, n_histories_per_beamlet=20, n_batches=2, seed=SEED)
        assert run.provenance.physics.air_gap == "transport"
        assert dij.provenance.physics.air_gap == "analytic"

    @pytest.mark.parametrize("loop", ["photon", "electron"])
    def test_a_loop_refuses_transport_without_an_air_gap(self, loop: str) -> None:
        """A direct caller naming the model must hand the air over too."""
        from pyradmc import ECUT_MEV, PCUT_MEV
        from pyradmc.physics_options import ResolvedPhysics
        from pyradmc.transport.electron import electron_steps
        from pyradmc.transport.photon import photon_steps

        physics = ResolvedPhysics("thin-target", "uniform-split", "moller-at-rest", "transport")
        state = HostRNG().init_state(SEED, 0)
        common = (_cube(), _xs(), state, lambda *a: None, lambda p: None, PCUT_MEV, ECUT_MEV)
        with pytest.raises(ValueError, match="AirGap"):
            if loop == "photon":
                photon_steps(2.0, 1.0, *CENTER, 0.0, 0.0, 1.0, *common, True, True, physics=physics)
            else:
                electron_steps(False, 2.0, 1.0, *CENTER, 0.0, 0.0, 1.0, *common, physics=physics)

    @pytest.mark.parametrize("kind", ["electron", "photon"])
    def test_an_air_box_on_the_grid_is_vacuum_bitwise(self, kind: str) -> None:
        grid = _cube()
        on_grid = AirGap(lower=grid.origin, upper=grid.upper_corner)
        source = _spot(6.0, 1.0) if kind == "electron" else PencilBeamSource(6.0, CENTER, (0, 0, 1))
        kwargs = dict(n_histories=300, n_batches=2, seed=SEED, primary_kind=kind)
        plain = _ref(grid, None).run(source, **kwargs)
        boxed = _ref(grid, on_grid).run(source, physics=TRANSPORT, **kwargs)
        np.testing.assert_array_equal(plain.dose, boxed.dose)
        assert plain.energy_escaped == boxed.energy_escaped

    @pytest.mark.parametrize("kind", ["electron", "photon", "positron"])
    def test_books_close(self, kind: str) -> None:
        engine = _ref(_cube(), GAP) if kind != "positron" else _ref(_small(), BATH)
        source = {
            "electron": _spot(),
            "photon": PencilBeamSource(15.0, CENTER, (0.0, 0.0, 1.0)),
            "positron": PositronPencil(6.0, (2.0, 2.0, -3.0)),
        }[kind]
        result = engine.run(
            source,
            n_histories=200,
            n_batches=2,
            seed=SEED,
            primary_kind="photon" if kind == "photon" else "electron",
        )
        assert result.provenance.physics.air_gap == "transport"
        assert _balance(result) == pytest.approx(result.energy_emitted, rel=1e-12)

    @pytest.mark.parametrize("kind", ["electron", "photon"])
    def test_the_medium_beside_the_grid_scatters_into_it(self, kind: str) -> None:
        """A beam that misses the grid: nothing under the analytic crossing, scatter here."""
        engine = _ref(_small(), BATH)
        kwargs = dict(n_histories=1_600, n_batches=8, seed=SEED, primary_kind=kind)
        crossed = engine.run(BESIDE[kind], physics=ANALYTIC, **kwargs)
        transported = engine.run(BESIDE[kind], physics=TRANSPORT, **kwargs)
        assert crossed.energy_deposited == 0.0
        dose, sigma = transported.dose.sum(), np.sqrt((transported.dose_sigma**2).sum())
        assert dose > 5.0 * sigma
        assert _balance(transported) == pytest.approx(transported.energy_emitted, rel=1e-12)

    def test_bath_photons_match_the_reference_by_blocks(self, device: str) -> None:
        """The bath's photon field, by the same eight blocks and T^2 as the electrons.

        2 MeV photons enter the bath 3 cm upstream of the 4 cm grid. The per-voxel
        batched chi-squared this replaces (1 600 reference and 16 000 Warp
        histories in 8 batches) failed 6 of 16 seeds ``SEED + 104729 k`` before the
        carried flight and 4 of 16 after it, at alpha 0.01: a photon's electrons
        share many voxels, and the reference's grid total swings by 7 % per seed as
        a whole, so the voxels are not independent. Pooled over 16 more seeds the
        arms agreed (docs/decisions.md, "Discrete events across a cut substep").
        Same histories as before: 64 independent batches per side, reference 200
        each, Warp 2000.

        Calibration (2026-12-15, 200 seeds ``SEED + 104729 k``, k = 0 to 199, Warp
        CUDA, alpha 0.01): 1 false alarm in 200 (0.5 %, 95 % interval 0.01 to
        2.8 %; KS p 0.62 for uniform p-values), the nominal rate, so no retry. At
        the shipped seed p = 0.20. Power, a bias put into the Warp arm's block rows
        of the same 200 realizations: everywhere +5 % 10 %, +10 % 64 %, +15 % 98 %;
        upstream layer +10 % 13 %, +20 % 69 %, +30 % 98 %; one block (z0 inner)
        +20 % 24 %, +30 % 69 %. The photon field is the weak comparison of this
        file: a reference block mean carries 5.5 to 6.6 % relative sigma at
        12 800 histories (Warp 1.8 to 2.1 %), so a bias below about 10 % of the
        field is not resolved. The per-voxel statistic it replaces had no
        calibrated power at all; no histories were added (AGENTS.md 2.4).
        """
        reference = reference_blocks(SEED, "photons")
        warp = batch_blocks(_warp(device, _small(), BATH), SEED, BLOCK_WARP_HISTORIES, "photons")
        assert_hotelling_consistent_batched(reference, warp)

    @pytest.mark.parametrize("beam", sorted(BATH_SOURCES))
    def test_the_bath_is_the_voxels(self, beam: str) -> None:
        """The water around the small grid returns what water voxels would."""
        source, kind = BATH_SOURCES[beam]
        kwargs = dict(n_histories=1_600, n_batches=8, primary_kind=kind)
        bath = _ref(_small(), BATH).run(source, physics=TRANSPORT, seed=SEED, **kwargs)
        voxels = _ref(_voxelized_bath(), None).run(source, seed=VOXEL_SEED, **kwargs)
        _assert_bath_is_voxels(bath, voxels)

    def test_backscatter_from_the_bath_comes_back(self) -> None:
        """A beam leaving the grid at once: only the transported medium sends it back.

        The pencil starts on the grid's upstream face heading out of it, into the
        water of the box. The analytic crossing (like vacuum) lets it go and the
        grid gets nothing; the transported medium backscatters electrons and
        photons into it.
        """
        source = PencilBeamSource(1.0, (2.0, 2.0, 0.0), (0.0, 0.0, -1.0))
        engine = _ref(_small(), BATH)
        kwargs = dict(n_histories=1_600, n_batches=8, seed=SEED, primary_kind="electron")
        crossed = engine.run(source, physics=ANALYTIC, **kwargs)
        transported = engine.run(source, physics=TRANSPORT, **kwargs)
        assert crossed.energy_deposited == 0.0
        dose, sigma = transported.dose.sum(), np.sqrt((transported.dose_sigma**2).sum())
        assert dose > 5.0 * sigma


wp = pytest.importorskip("warp", reason="warp-lang optional dependency not installed")

DEVICES = ["cpu", pytest.param("cuda:0", marks=pytest.mark.gpu)]


@pytest.fixture(scope="module", params=DEVICES)
def device(request) -> str:
    if request.param.startswith("cuda") and not wp.is_cuda_available():
        pytest.skip("no CUDA device")
    return request.param


def _warp(device: str, grid: VoxelGrid, air_gap: AirGap | None):
    from pyradmc.backends.warp.engine import WarpEngine

    return WarpEngine(grid=grid, cross_sections=_xs(), device=device, air_gap=air_gap)


# Reference-against-Warp cases: (grid, air gap, source, primary kind).
CASES = {
    "spot-through-air": (_cube, GAP, _spot(), "electron"),
    "bath-electrons": (_small, BATH, *BATH_SOURCES["electrons"]),
    "bath-photons": (_small, BATH, *BATH_SOURCES["photons"]),
    "bath-beside": (_small, BATH, BESIDE["electron"], "electron"),
}

# The bath's fields are compared by blocks, not voxels (maintainer decisions
# 2026-12-09 for the electrons, 2026-12-15 for the photons; docs/decisions.md, "The
# bath's grid faces, Warp against the reference" and "Discrete events across a cut
# substep"): the per-voxel chi-squared counts correlated voxels as independent and
# fails 3.6 % of null realizations for the electrons, 10 of 32 for the photons.
REFERENCE_CASES = sorted(set(CASES) - {"bath-electrons", "bath-photons"})

# Each side of the block comparison: BLOCK_BATCHES independent runs (one batch
# each), batch b of an attempt at seed s run at seed s + BATCH_SEED_STRIDE * b (a
# prime, coprime to the attempts' stride, so no two batches of any attempt share a
# seed).
BLOCK_BATCHES = 64
BLOCK_REF_HISTORIES = 200
BLOCK_WARP_HISTORIES = 2_000
BATCH_SEED_STRIDE = 7_919
# The reference arm does not depend on the Warp target: one per attempt seed serves
# the CPU and the CUDA parameter alike.
_REFERENCE_BLOCKS: dict[tuple[str, int], np.ndarray] = {}


def bath_blocks(dose: np.ndarray) -> np.ndarray:
    """The eight blocks of the 4 cm grid: per layer, the inner 2 x 2 and the outer ring."""
    ring = np.ones((4, 4), dtype=bool)
    ring[1:3, 1:3] = False
    return np.array([[dose[:, :, z][~ring].sum(), dose[:, :, z][ring].sum()] for z in range(4)])


def batch_blocks(engine, seed: int, n_histories: int, beam: str = "electrons") -> np.ndarray:
    """``(BLOCK_BATCHES, 8)`` block sums of one of the bath's fields, one row per batch."""
    source, kind = BATH_SOURCES[beam]
    rows = []
    for b in range(BLOCK_BATCHES):
        run = engine.run(
            source,
            n_histories=n_histories,
            n_batches=1,
            seed=seed + BATCH_SEED_STRIDE * b,
            primary_kind=kind,
            physics=TRANSPORT,
        )
        rows.append(bath_blocks(run.dose).ravel())
    return np.array(rows)


def reference_blocks(seed: int, beam: str = "electrons") -> np.ndarray:
    """The reference arm of the block comparison at one attempt seed, computed once."""
    if (beam, seed) not in _REFERENCE_BLOCKS:
        _REFERENCE_BLOCKS[beam, seed] = batch_blocks(
            _ref(_small(), BATH), seed, BLOCK_REF_HISTORIES, beam
        )
    return _REFERENCE_BLOCKS[beam, seed]


@pytest.mark.warp
class TestWarp:
    @pytest.mark.parametrize("kind", ["electron", "photon"])
    def test_an_air_box_on_the_grid_is_vacuum_to_rounding(self, device: str, kind: str) -> None:
        """The same histories, through two kernels: equal to float32 rounding.

        Unlike the reference, the Warp comparison is between two binaries, the
        default kernel and the one compiled for the transported air; under
        ``fast_math`` the compiler contracts their shared arithmetic differently,
        so a deposit may differ in its last bits (2e-6 relative measured). One
        target and one seed: the histories are the same, so nothing larger may
        differ.
        """
        grid = _cube()
        on_grid = AirGap(lower=grid.origin, upper=grid.upper_corner)
        source = _spot(6.0, 1.0) if kind == "electron" else PencilBeamSource(6.0, CENTER, (0, 0, 1))
        kwargs = dict(n_histories=4_000, n_batches=2, seed=SEED, primary_kind=kind)
        plain = _warp(device, grid, None).run(source, **kwargs)
        boxed = _warp(device, grid, on_grid).run(source, physics=TRANSPORT, **kwargs)
        np.testing.assert_allclose(boxed.dose, plain.dose, rtol=1e-4, atol=1e-6 * plain.dose.max())
        assert boxed.energy_escaped == pytest.approx(plain.energy_escaped, rel=1e-6)

    @pytest.mark.parametrize("kind", ["electron", "photon", "positron"])
    def test_books_close(self, device: str, kind: str) -> None:
        engine = (
            _warp(device, _cube(), GAP) if kind != "positron" else _warp(device, _small(), BATH)
        )
        source = {
            "electron": _spot(),
            "photon": PencilBeamSource(15.0, CENTER, (0.0, 0.0, 1.0)),
            "positron": PositronPencil(6.0, (2.0, 2.0, -3.0)),
        }[kind]
        result = engine.run(
            source,
            n_histories=8_000,
            n_batches=2,
            seed=SEED,
            primary_kind="photon" if kind == "photon" else "electron",
        )
        assert result.provenance.physics.air_gap == "transport"
        assert _balance(result) == pytest.approx(result.energy_emitted, rel=1e-4)

    @pytest.mark.parametrize("case", REFERENCE_CASES)
    def test_matches_the_reference(self, device: str, case: str) -> None:
        make_grid, gap, source, kind = CASES[case]
        kwargs = dict(n_batches=8, seed=SEED, primary_kind=kind, physics=TRANSPORT)
        ref = _ref(make_grid(), gap).run(source, n_histories=1_600, **kwargs)
        warp = _warp(device, make_grid(), gap).run(source, n_histories=16_000, **kwargs)
        mask = (ref.dose > 0.02 * ref.dose.max()) & (ref.dose_sigma > 0) & (warp.dose_sigma > 0)
        assert np.count_nonzero(mask) > 10
        assert_chi2_consistent_batched(
            ref.dose,
            ref.dose_sigma,
            ref.n_batches,
            warp.dose,
            warp.dose_sigma,
            warp.n_batches,
            mask=mask,
        )

    @calibrated_retry(per_run_rate=0.0113, target_rate=1e-6)
    def test_bath_electrons_match_the_reference_by_blocks(
        self, device: str, attempt_seed: int
    ) -> None:
        """The bath's electron field, by eight blocks and the unequal-covariance T^2.

        Broad 10 MeV electrons cross the bath, the 4 cm grid and range out in the
        bath behind it, so every block of the grid borders the transported bath. Each
        side is 64 independent batches (reference 200 histories each, Warp 2000);
        each batch gives the sums over the eight blocks (per layer, the inner 2 x 2
        and the outer ring), and the two samples are compared by the Hotelling T^2
        with the Krishnamoorthy-Yu F law (``hotelling_unequal_covariance``).

        Calibration, measured 2026-12-09 at alpha 0.01: a joint seed scan of this
        test at seeds ``SEED + 104729 k``, k = 0 to 419, failed 4 of 420 (0.95 %,
        95 % interval 0.26 to 2.4 %; KS p 0.55); 375 resampled trials of measured
        batches failed 1.33 %; pooled, 9 of 795 = 1.13 %, the ``per_run_rate``.
        Power per attempt on the scan's realizations, the bias put into the Warp
        arm: +2 % on the upstream layer 96 %, +1 % everywhere 71 %, +4.5 % on one
        block 99 % (z1 ring, z0 inner), 15 % on the noisy downstream ring.

        Retries (AGENTS.md section 2.4): 1.13 % and a target of 1e-6 give four
        attempts (1.6e-8; 1e-6 is still met at a per-run rate of 3.2 %), at seeds
        ``SEED + 104729 k``, k = 0 to 3, fixed in advance; each retry is reported as
        a ``StatisticalRetryWarning``. With them the power is 87 %, 26 % and 94 to
        95 % for the biases above. The reference arm (12 800 histories) is computed
        once per attempt seed and shared by the two Warp targets.
        """
        reference = reference_blocks(attempt_seed)
        warp = batch_blocks(_warp(device, _small(), BATH), attempt_seed, BLOCK_WARP_HISTORIES)
        assert_hotelling_consistent_batched(reference, warp)

    def test_bath_photons_match_the_reference_by_blocks(self, device: str) -> None:
        """The bath's photon field, by the same eight blocks and T^2 as the electrons.

        2 MeV photons enter the bath 3 cm upstream of the 4 cm grid. The per-voxel
        batched chi-squared this replaces (1 600 reference and 16 000 Warp
        histories in 8 batches) failed 6 of 16 seeds ``SEED + 104729 k`` before the
        carried flight and 4 of 16 after it, at alpha 0.01: a photon's electrons
        share many voxels, and the reference's grid total swings by 7 % per seed as
        a whole, so the voxels are not independent. Pooled over 16 more seeds the
        arms agreed (docs/decisions.md, "Discrete events across a cut substep").
        Same histories as before: 64 independent batches per side, reference 200
        each, Warp 2000.

        Calibration (2026-12-15, 200 seeds ``SEED + 104729 k``, k = 0 to 199, Warp
        CUDA, alpha 0.01): 1 false alarm in 200 (0.5 %, 95 % interval 0.01 to
        2.8 %; KS p 0.62 for uniform p-values), the nominal rate, so no retry. At
        the shipped seed p = 0.20. Power, a bias put into the Warp arm's block rows
        of the same 200 realizations: everywhere +5 % 10 %, +10 % 64 %, +15 % 98 %;
        upstream layer +10 % 13 %, +20 % 69 %, +30 % 98 %; one block (z0 inner)
        +20 % 24 %, +30 % 69 %. The photon field is the weak comparison of this
        file: a reference block mean carries 5.5 to 6.6 % relative sigma at
        12 800 histories (Warp 1.8 to 2.1 %), so a bias below about 10 % of the
        field is not resolved. The per-voxel statistic it replaces had no
        calibrated power at all; no histories were added (AGENTS.md 2.4).
        """
        reference = reference_blocks(SEED, "photons")
        warp = batch_blocks(_warp(device, _small(), BATH), SEED, BLOCK_WARP_HISTORIES, "photons")
        assert_hotelling_consistent_batched(reference, warp)

    @pytest.mark.parametrize("beam", sorted(BATH_SOURCES))
    def test_the_bath_is_the_voxels(self, device: str, beam: str) -> None:
        source, kind = BATH_SOURCES[beam]
        kwargs = dict(n_histories=40_000, n_batches=8, primary_kind=kind)
        bath = _warp(device, _small(), BATH).run(source, physics=TRANSPORT, seed=SEED, **kwargs)
        voxels = _warp(device, _voxelized_bath(), None).run(source, seed=VOXEL_SEED, **kwargs)
        _assert_bath_is_voxels(bath, voxels)

    def test_kernel_codes_cover_the_registered_models(self) -> None:
        from pyradmc.backends.warp import kernels

        assert kernels.KERNEL_PHYSICS_CODES["air_gap"]["transport"] == kernels.AIR_GAP_TRANSPORT
        # "vacuum" and "analytic" share the photon kernel; "transport" has its own.
        vacuum = kernels.make_photon_kernel(kernels.PAIR_UNIFORM_SPLIT, kernels.AIR_GAP_VACUUM)
        analytic = kernels.make_photon_kernel(kernels.PAIR_UNIFORM_SPLIT, kernels.AIR_GAP_ANALYTIC)
        transport = kernels.make_photon_kernel(
            kernels.PAIR_UNIFORM_SPLIT, kernels.AIR_GAP_TRANSPORT
        )
        assert vacuum is analytic is kernels.photon_kernel
        assert transport is not vacuum
