"""An unset ``Primary.kind`` has its own upload code, 0: "the engine decides".

The documented contract (``Source.particle_kinds``) is that a primary whose kind is
``None`` takes the engine's ``primary_kind`` in a forward run, and is a photon in a
Dij. The pre-sampled upload columns used to write such a primary as IAEA code 1, so
a device backend could not tell it from an explicit photon and transported it as
one whatever ``primary_kind`` said. Code 0 keeps the two apart; explicit kinds keep
their IAEA codes 1/2/3. Every built-in sampler writes what its ``emit`` implies:
0 where ``emit`` leaves the kind unset, the IAEA code where it sets one.
"""

from __future__ import annotations

import numpy as np
import pytest

from pyradmc.data.analytic import AnalyticCrossSections
from pyradmc.geometry.collimation import TransmissionMaskSource
from pyradmc.geometry.electron_spot import GaussianElectronSpotSource
from pyradmc.geometry.fluence import RadialFluence
from pyradmc.geometry.phasespace import InMemoryPhaseSpaceSource
from pyradmc.geometry.segments import SegmentedFanSource
from pyradmc.geometry.source import (
    UNSET_KIND_CODE,
    BeamletGridSource,
    BeamletSource,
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
    _presample,
    resolve_unset_kinds,
)
from pyradmc.geometry.spectrum import Spectrum
from pyradmc.rng.host import HostRNG
from tests.conftest import SEED
from tests.dij.test_segmented_fan_dij import _fan, _stacks

SPECTRUM = Spectrum((0.5, 1.0, 2.0, 4.0, 6.0), (1.0, 3.0, 4.0, 2.0))
FAN = dict(focal_point=(8.0, 8.0, -50.0), center=(8.0, 8.0, 0.0), width_u=6.0, width_v=6.0)
CENTERS = [(6.0, 8.0, 0.0), (10.0, 8.0, 0.0)]
FLUENCE = RadialFluence((0.0, 5.0, 10.0), (1.0, 0.9, 0.5))
_CODE = {None: 0, "photon": 1, "electron": 2, "positron": 3}


class _KindSource(Source):
    """A user source emitting one fixed ``kind`` through the default ``sample_batch``."""

    def __init__(self, kind: str | None) -> None:
        self.kind = kind

    @property
    def max_energy(self) -> float:
        return 6.0

    def emit(self, rng_state: object) -> Primary:
        return Primary(6.0, 4.0, 4.0, -1.0, 0.0, 0.0, 1.0, kind=self.kind)


class _UnsetBeamlets(BeamletSource):
    """A user beamlet source leaving the kind unset (a photon in a Dij)."""

    @property
    def max_energy(self) -> float:
        return 6.0

    @property
    def n_beamlets(self) -> int:
        return 2

    def emit(self, beamlet: int, rng_state: object) -> Primary:
        return Primary(6.0, 4.0 + beamlet, 4.0, -1.0, 0.0, 0.0, 1.0)


class TestPresample:
    def test_unset_kind_is_code_zero(self) -> None:
        assert UNSET_KIND_CODE == 0
        source = _KindSource(None)
        columns = _presample(source.emit, SEED, 0, 16)
        np.testing.assert_array_equal(columns["particle_type"], 0)

    @pytest.mark.parametrize(("kind", "code"), [("photon", 1), ("electron", 2), ("positron", 3)])
    def test_explicit_kinds_keep_their_iaea_codes(self, kind: str, code: int) -> None:
        columns = _KindSource(kind).sample_batch(SEED, 0, 16)
        np.testing.assert_array_equal(columns["particle_type"], code)

    def test_the_default_beamlet_batch_writes_code_zero(self) -> None:
        columns = _UnsetBeamlets().sample_beamlet_batch(SEED, 0, 8, 1)
        np.testing.assert_array_equal(columns["particle_type"], 0)


def _open_field_sources() -> dict[str, Source]:
    spectral = SpectralBeamSource(SPECTRUM, **FAN)
    segments = SegmentedFanSource.from_stacks(_fan(), _stacks(), AnalyticCrossSections())
    aperture = SegmentedFanSource.from_stacks(
        _fan(), _stacks(), AnalyticCrossSections(), aperture_sampling=0.2
    )
    return {
        "pencil": PencilBeamSource(6.0, (4.0, 4.0, -1.0), (0.0, 0.0, 1.0)),
        "parallel": ParallelBeamSource(6.0, -1.0, (2.0, 6.0), (2.0, 6.0)),
        "spectral": spectral,
        "gaussian-spot": GaussianSpotBeamSource(SPECTRUM, **FAN, sigma_u=0.2, sigma_v=0.2),
        "primary-fluence": PrimaryFluenceBeamSource(
            SPECTRUM, FLUENCE, FAN["focal_point"], FAN["center"], 6.0, 6.0, 0.2, 0.2
        ),
        "segmented-plan": segments.plan([2.0, 1.0, 3.0]),
        "segmented-plan-aperture": aperture.plan([2.0, 1.0, 3.0]),
        "mask-around-spectral": TransmissionMaskSource(
            spectral, mask=np.ones((4, 4)), plane_center=(8.0, 8.0, 0.0), width_u=6.0, width_v=6.0
        ),
        "composite": CompositeSource([(spectral, 0.5), (_KindSource(None), 0.5)]),
        "electron-spot": GaussianElectronSpotSource(10.0, (4.0, 4.0, -1.0), 0.3, 0.3),
        "electron-user": _KindSource("electron"),
    }


def _beamlet_sources() -> dict[str, BeamletSource]:
    return {
        "lattice": BeamletGridSource(6.0, -1.0, (2.0, 6.0), (2.0, 6.0), 2, 1),
        "spectral": SpectralBeamletSource(SPECTRUM, FAN["focal_point"], CENTERS, 3.0, 3.0),
        "gaussian-spot": GaussianSpotBeamletSource(
            SPECTRUM, FAN["focal_point"], CENTERS, 3.0, 3.0, 0.2, 0.2
        ),
        "primary-fluence": PrimaryFluenceBeamletSource(
            SPECTRUM, FLUENCE, FAN["focal_point"], CENTERS, 3.0, 3.0, 0.2, 0.2
        ),
        "segmented-fan": SegmentedFanSource.from_stacks(_fan(), _stacks(), AnalyticCrossSections()),
        "segmented-fan-aperture": SegmentedFanSource.from_stacks(
            _fan(), _stacks(), AnalyticCrossSections(), aperture_sampling=0.2
        ),
        "user": _UnsetBeamlets(),
    }


@pytest.mark.parametrize("name", list(_open_field_sources()))
def test_every_open_field_sampler_writes_what_emit_implies(name: str) -> None:
    """The batch's codes are the codes of the kinds ``emit`` gives on the same seed."""
    source = _open_field_sources()[name]
    n = 64
    rng = HostRNG()
    expected = {_CODE[source.emit(rng.init_state(SEED, i)).kind] for i in range(n)}
    got = set(np.unique(source.sample_batch(SEED, 0, n)["particle_type"]).tolist())
    assert got == expected


@pytest.mark.parametrize("name", list(_beamlet_sources()))
def test_every_beamlet_sampler_writes_what_emit_implies(name: str) -> None:
    source = _beamlet_sources()[name]
    n = 32
    rng = HostRNG()
    for beamlet in range(source.n_beamlets):
        expected = {_CODE[source.emit(beamlet, rng.init_state(SEED, i)).kind] for i in range(n)}
        got = source.sample_beamlet_batch(SEED, 0, n, beamlet)["particle_type"]
        assert set(np.unique(got).tolist()) == expected


def test_a_phase_space_keeps_its_explicit_codes() -> None:
    codes = np.array([1, 2, 3, 1], dtype=np.int32)
    source = InMemoryPhaseSpaceSource(
        particle_type=codes,
        energy=np.full(4, 2.0),
        x=np.zeros(4),
        y=np.zeros(4),
        z=np.zeros(4),
        ux=np.zeros(4),
        uy=np.zeros(4),
        uz=np.ones(4),
        weight=np.ones(4),
    )
    assert set(np.unique(source.sample_batch(SEED, 0, 64)["particle_type"]).tolist()) <= {1, 2, 3}


class TestResolveUnsetKinds:
    """What an engine makes of code 0: its ``primary_kind``'s code; others untouched."""

    @pytest.mark.parametrize(("fallback", "code"), [("photon", 1), ("electron", 2)])
    def test_zero_becomes_the_fallback(self, fallback: str, code: int) -> None:
        pt = np.array([0, 1, 2, 3, 0], dtype=np.int32)
        out = resolve_unset_kinds(pt, fallback)
        np.testing.assert_array_equal(out, [code, 1, 2, 3, code])
        assert out.dtype == np.int32
        np.testing.assert_array_equal(pt, [0, 1, 2, 3, 0])  # the input is not modified

    def test_explicit_codes_pass_through_unchanged(self) -> None:
        pt = np.array([1, 2, 3], dtype=np.int32)
        np.testing.assert_array_equal(resolve_unset_kinds(pt, "electron"), pt)

    def test_an_unknown_fallback_is_refused(self) -> None:
        with pytest.raises(ValueError, match="primary_kind"):
            resolve_unset_kinds(np.zeros(2, dtype=np.int32), "proton")

    def test_an_unknown_code_is_refused(self) -> None:
        with pytest.raises(ValueError, match="particle_type"):
            resolve_unset_kinds(np.array([0, 4], dtype=np.int32), "photon")
