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
- reference against Warp, CPU and CUDA, by the batched chi-squared.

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
from tests.conftest import SEED, assert_chi2_consistent_batched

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

# The bath-electrons comparison is pinned as a strict xfail (maintainer decision
# 2026-12-08); the physics agrees and the test statistic is what fails, pending the
# maintainer's choice of a design (AGENTS.md section 8; docs/decisions.md, "The
# bath's grid faces, Warp against the reference").
BATH_ELECTRONS_XFAIL = pytest.mark.xfail(
    strict=True,
    reason=(
        "the test statistic, not the physics: at 2.4e7 reference and 8e8 Warp "
        "histories every grid-face group agrees within 0.1 % and single voxels within "
        "0.4 %, with or without the bath; resampled from measured batches, this design "
        "fails 3.6 % of null realizations at alpha 0.01 (correlated neighbouring "
        "voxels counted as independent, zero-inflated sparse reference voxels whose "
        "batch sigma falls with their mean) and cannot see a 1 to 4.5 % face bias; "
        "its fixed seed is one of those realizations (p 7.5e-4). A block design "
        "awaits the maintainer."
    ),
)
REFERENCE_CASES = [
    pytest.param(case, marks=BATH_ELECTRONS_XFAIL) if case == "bath-electrons" else case
    for case in sorted(CASES)
]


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
