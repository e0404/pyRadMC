"""Warp gives a primary with an unset kind the run's ``primary_kind``, as the reference does.

The contract (``Source.particle_kinds``): a primary whose ``Primary.kind`` is
``None`` takes the engine's ``primary_kind`` in a forward run. The reference engine
honours it per primary. Warp honoured it only for the exact in-kernel mono beams;
every host-sampled source (a beam subclass, a user ``Source``, a mixture, a
collimation or mask wrapper) uploaded an unset kind as a photon, and its physics,
energy ceiling and matching-voxel ``"auto"`` resolved from photons too. A 6 MeV
electron pencil through a do-nothing ``PencilBeamSource`` subclass came out of Warp
as a photon beam (mean dose depth 3.48 cm against 1.32 cm, a tenth of the dose).

Pinned here, on Warp CPU and CUDA:

- the dose agrees with the reference statistically (batched chi-squared over the
  region above 2 % of the reference maximum, the cross-backend convention of
  ``test_air_gap_transport.py``) under ``primary_kind="electron"``;
- the run resolves the same physics, the same kinds for the energy ceiling and the
  same matching-voxel tolerance as the reference, with the same reasons;
- on one device and seed, an unset kind is bit for bit the explicit kind it
  resolves to: the run's ``primary_kind`` forward, a photon in a Dij;
- ``primary_kind`` is validated on every route, not only the in-kernel one.
"""

from __future__ import annotations

import functools

import numpy as np
import pytest

from pyradmc.backends.ref.engine import ReferenceEngine
from pyradmc.data.analytic import AnalyticCrossSections
from pyradmc.geometry.collimation import TransmissionMaskSource
from pyradmc.geometry.grid import VoxelGrid
from pyradmc.geometry.source import (
    BeamletSource,
    CompositeSource,
    ParallelBeamSource,
    PencilBeamSource,
    Primary,
    Source,
    SpectralBeamSource,
)
from pyradmc.geometry.spectrum import Spectrum
from pyradmc.rng import uniform
from pyradmc.rng.host import HostRNG
from tests.conftest import SEED, assert_chi2_consistent_batched

wp = pytest.importorskip("warp", reason="warp-lang optional dependency not installed")

from pyradmc.backends.warp.kernels import PHOTON  # noqa: E402
from pyradmc.rng.warp_shim import WarpRNGState  # noqa: E402
from pyradmc.rng.warp_shim import uniform as warp_uniform  # noqa: E402

pytestmark = pytest.mark.warp

DEVICES = ["cpu", pytest.param("cuda:0", marks=pytest.mark.gpu)]

SPACING = 0.25
SHAPE = (12, 12, 16)  # 3 x 3 x 4 cm of water: a 6 MeV electron's range fits
CENTRE_X, CENTRE_Y = CENTRE = (1.5, 1.5)


def _grid() -> VoxelGrid:
    return VoxelGrid.uniform_water(shape=SHAPE, spacing=(SPACING, SPACING, SPACING))


def _xs(grid: VoxelGrid) -> AnalyticCrossSections:
    return AnalyticCrossSections(geometry_densities=grid.max_density_by_material())


class SubPencil(PencilBeamSource):
    """A do-nothing subclass: same ``emit``, but off Warp's in-kernel route."""


class JitterSource(Source):
    """A minimal user source: 6 MeV along +z, one draw of lateral jitter, kind unset."""

    @property
    def max_energy(self) -> float:
        return 6.0

    def emit(self, rng_state: object) -> Primary:
        x = CENTRE[0] - 0.25 + 0.5 * uniform(rng_state)
        return Primary(6.0, x, CENTRE[1], -0.1, 0.0, 0.0, 1.0)


def _pencil_kwargs() -> dict:
    return dict(energy=6.0, position=(*CENTRE, -0.1), direction=(0.0, 0.0, 1.0))


def _mask() -> TransmissionMaskSource:
    mask = np.ones((4, 4))
    mask[:2, :] = 0.0
    return TransmissionMaskSource(
        ParallelBeamSource(6.0, -0.1, (0.5, 2.5), (0.5, 2.5)),
        mask=mask,
        plane_center=(*CENTRE, 0.0),
        width_u=2.0,
        width_v=2.0,
    )


def _spectral() -> SpectralBeamSource:
    return SpectralBeamSource(
        Spectrum((4.0, 5.0, 6.0), (1.0, 1.0)),
        focal_point=(*CENTRE, -100.0),
        center=(*CENTRE, 0.0),
        width_u=1.0,
        width_v=1.0,
    )


def _mask_around_spectral() -> TransmissionMaskSource:
    mask = np.ones((4, 4))
    mask[:2, :] = 0.0
    return TransmissionMaskSource(
        _spectral(), mask=mask, plane_center=(*CENTRE, 0.0), width_u=2.0, width_v=2.0
    )


SOURCES = {
    "pencil-subclass": lambda: SubPencil(**_pencil_kwargs()),
    "user-source": JitterSource,
    "composite": lambda: CompositeSource(
        [(PencilBeamSource(**_pencil_kwargs()), 0.6), (JitterSource(), 0.4)]
    ),
    "mask-around-parallel": _mask,
    # The exact spectral type is generated in-kernel for photons; its emit leaves
    # the kind unset, so an electron run must not take the photon-only generator.
    "spectral-exact": _spectral,
    "mask-around-spectral": _mask_around_spectral,
}


@functools.cache
def _reference(case: str):
    grid = _grid()
    engine = ReferenceEngine(grid=grid, cross_sections=_xs(grid), rng=HostRNG())
    return engine.run(
        SOURCES[case](), n_histories=1_600, n_batches=8, seed=SEED, primary_kind="electron"
    )


def _warp(device: str):
    if device.startswith("cuda") and not wp.is_cuda_available():
        pytest.skip("no CUDA device")
    from pyradmc.backends.warp.engine import WarpEngine

    grid = _grid()
    return WarpEngine(grid=grid, cross_sections=_xs(grid), device=device)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("case", list(SOURCES))
def test_an_unset_kind_is_the_primary_kind_on_warp(device: str, case: str) -> None:
    ref = _reference(case)
    warp = _warp(device).run(
        SOURCES[case](), n_histories=16_000, n_batches=8, seed=SEED, primary_kind="electron"
    )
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


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("case", list(SOURCES))
def test_warp_resolves_the_run_as_the_reference_does(
    device: str, case: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Same physics, same kinds for the energy ceiling, same matching-voxel tolerance."""
    import pyradmc.backends.ref.engine as ref_module
    import pyradmc.backends.warp.engine as warp_module

    seen: dict[str, list] = {"ref": [], "warp": []}
    for name, module in (("ref", ref_module), ("warp", warp_module)):
        original = module.run_energy_ceiling

        def spy(max_energy, kinds, resolved, _name=name, _original=original):
            seen[_name].append((max_energy, frozenset(kinds)))
            return _original(max_energy, kinds, resolved)

        monkeypatch.setattr(module, "run_energy_ceiling", spy)

    grid = _grid()
    ref = ReferenceEngine(grid=grid, cross_sections=_xs(grid), rng=HostRNG()).run(
        SOURCES[case](), n_histories=8, n_batches=2, seed=SEED, primary_kind="electron"
    )
    warp = _warp(device).run(
        SOURCES[case](), n_histories=64, n_batches=2, seed=SEED, primary_kind="electron"
    )
    assert seen["warp"] == seen["ref"]
    assert seen["ref"][0][1] == frozenset({"electron"})
    a, b = ref.provenance, warp.provenance
    assert b.physics == a.physics
    assert b.physics is not None and a.physics is not None
    assert b.physics.reason == a.physics.reason
    assert b.matching_voxel_tolerance == a.matching_voxel_tolerance == 0.05
    assert b.matching_voxel_reason == a.matching_voxel_reason


def _assert_bit_identical(a, b) -> None:
    np.testing.assert_array_equal(a.dose, b.dose)
    np.testing.assert_array_equal(a.dose_sigma, b.dose_sigma)
    assert a.energy_emitted == b.energy_emitted
    assert a.energy_deposited == b.energy_deposited
    assert a.energy_escaped == b.energy_escaped


class _Explicit(Source):
    """``inner``'s host batch with every unset code rewritten to one explicit kind."""

    def __init__(self, inner: Source, code: int) -> None:
        self.inner = inner
        self.code = code

    @property
    def max_energy(self) -> float:
        return self.inner.max_energy

    @property
    def particle_kinds(self) -> frozenset[str]:
        return frozenset({"photon" if self.code == 1 else "electron"})

    def emit(self, rng_state: object) -> Primary:
        raise NotImplementedError

    def sample_batch(self, seed: int, history_offset: int, n: int):
        columns = self.inner.sample_batch(seed, history_offset, n)
        columns["particle_type"] = np.where(
            columns["particle_type"] == 0, self.code, columns["particle_type"]
        ).astype(np.int32)
        return columns


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(("primary_kind", "code"), [("photon", 1), ("electron", 2)])
def test_an_unset_kind_is_bitwise_the_explicit_kind(
    device: str, primary_kind: str, code: int
) -> None:
    engine = _warp(device)
    kwargs = dict(n_histories=2_000, n_batches=2, seed=SEED)
    unset = engine.run(SubPencil(**_pencil_kwargs()), primary_kind=primary_kind, **kwargs)
    explicit = engine.run(_Explicit(SubPencil(**_pencil_kwargs()), code), **kwargs)
    _assert_bit_identical(unset, explicit)


class _UnsetBeamlets(BeamletSource):
    """Two pencil beamlets leaving the kind unset: photons in a Dij."""

    explicit = False

    @property
    def max_energy(self) -> float:
        return 6.0

    @property
    def n_beamlets(self) -> int:
        return 2

    def emit(self, beamlet: int, rng_state: object) -> Primary:
        x = 1.0 + beamlet + 0.5 * uniform(rng_state)
        return Primary(6.0, x, CENTRE[1], -0.1, 0.0, 0.0, 1.0)

    def sample_beamlet_batch(self, seed: int, history_offset: int, n: int, beamlet: int):
        columns = super().sample_beamlet_batch(seed, history_offset, n, beamlet)
        if self.explicit:
            columns["particle_type"] = np.ones(n, dtype=np.int32)
        return columns


@pytest.mark.parametrize("device", DEVICES)
def test_an_unset_kind_is_bitwise_a_photon_in_a_dij(device: str) -> None:
    engine = _warp(device)
    unset, explicit = _UnsetBeamlets(), _UnsetBeamlets()
    explicit.explicit = True
    kwargs = dict(n_histories_per_beamlet=1_000, n_batches=2, seed=SEED)
    a = engine.run_dij(unset, **kwargs)
    b = engine.run_dij(explicit, **kwargs)
    np.testing.assert_array_equal(a.dose_csc().toarray(), b.dose_csc().toarray())
    np.testing.assert_array_equal(a.sigma_csc().toarray(), b.sigma_csc().toarray())
    assert a.energy_emitted == b.energy_emitted


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("case", ["pencil-subclass", "composite", "spectral-exact"])
def test_primary_kind_is_validated_on_every_route(device: str, case: str) -> None:
    with pytest.raises(ValueError, match="primary_kind"):
        _warp(device).run(
            SOURCES[case](), n_histories=8, n_batches=2, seed=SEED, primary_kind="proton"
        )


def _segment_plan():
    from tests.dij.test_segmented_fan_dij import _source

    return _source().plan([2.0, 1.0, 3.0])


ROUTED = {
    "spectral-exact": _spectral,
    "mask-around-spectral": _mask_around_spectral,
    "segmented-plan": _segment_plan,
}


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("case", list(ROUTED))
@pytest.mark.parametrize("primary_kind", ["photon", "electron"])
def test_the_photon_only_generators_serve_photon_runs_only(
    device: str, case: str, primary_kind: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An exact spectral or segmented source is generated in-kernel as photons.

    Its ``emit`` leaves the kind unset, so in an electron run the reference makes
    electrons, which those generators cannot: the run is host-sampled instead,
    where the unset kind becomes ``primary_kind``. A photon run keeps the generator.
    """
    source = ROUTED[case]()
    calls = []
    original = type(source).sample_batch

    def spy(self, seed: int, history_offset: int, n: int):
        calls.append(n)
        return original(self, seed, history_offset, n)

    monkeypatch.setattr(type(source), "sample_batch", spy)
    _warp(device).run(source, n_histories=64, n_batches=2, seed=SEED, primary_kind=primary_kind)
    assert bool(calls) == (primary_kind == "electron")


@wp.func
def _photon_sampler(history_index: int, state: WarpRNGState):
    """``JitterSource.emit`` in-kernel. The kind is the sampler's own: a photon."""
    x = CENTRE_X - 0.25 + 0.5 * warp_uniform(state)
    return PHOTON, 6.0, x, CENTRE_Y, -0.1, 0.0, 0.0, 1.0, 1.0


class InKernelJitter(JitterSource):
    """``JitterSource`` with an in-kernel sampler that cannot see ``primary_kind``."""

    warp_sampler = _photon_sampler


class DeclaredInKernelJitter(InKernelJitter):
    """The same source declaring its kind: ``primary_kind`` has no say."""

    @property
    def particle_kinds(self) -> frozenset[str]:
        return frozenset({"photon"})


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    ("source_type", "primary_kind", "host_sampled"),
    [
        (InKernelJitter, "photon", False),
        (InKernelJitter, "electron", True),
        (DeclaredInKernelJitter, "electron", False),
    ],
)
def test_a_user_sampler_serves_an_electron_run_only_if_the_source_declares_its_kinds(
    device: str,
    source_type: type[JitterSource],
    primary_kind: str,
    host_sampled: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A ``warp_sampler`` returns its own kind, so an undeclared source is host-sampled.

    ``emit`` leaves the kind unset and the reference makes electrons of it. The sampler
    would transport photons under physics resolved for electrons.
    """
    calls = []
    original = source_type.sample_batch

    def spy(self, seed: int, history_offset: int, n: int):
        calls.append(n)
        return original(self, seed, history_offset, n)

    monkeypatch.setattr(source_type, "sample_batch", spy)
    kwargs = dict(n_histories=2_000, n_batches=2, seed=SEED, primary_kind=primary_kind)
    result = _warp(device).run(source_type(), **kwargs)
    assert bool(calls) == host_sampled
    if host_sampled:
        _assert_bit_identical(result, _warp(device).run(JitterSource(), **kwargs))
