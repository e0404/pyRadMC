"""The ion spot source: emittance moments, spectra, per-spot parameters."""

from __future__ import annotations

import numpy as np
import pytest

from pyradmc.data.ions import CARBON12
from pyradmc.geometry.ion_spot import IonSpotBeamletSource
from pyradmc.geometry.source import Primary
from pyradmc.geometry.spectrum import Spectrum
from pyradmc.rng.host import HostRNG
from tests.conftest import SEED

N = 20_000


def draw(source: IonSpotBeamletSource, spot: int, n: int = N) -> np.ndarray:
    rng = HostRNG().init_state(SEED, spot)
    return np.array([source.emit(spot, rng)[:7] for _ in range(n)])


def test_emittance_moments_per_spot() -> None:
    source = IonSpotBeamletSource(
        [120.0, 150.0], [[0, 0, -10], [1, 2, -10]], [0.3, 0.5], 0.4,
        divergence_u=[0.004, 0.002], divergence_v=0.003, correlation_u=[-0.6, 0.5],
        energy_spread=[0.0, 1.2],
    )  # fmt: skip
    for spot, (energy, su, du, rho) in enumerate([(120, 0.3, 0.004, -0.6), (150, 0.5, 0.002, 0.5)]):
        p = draw(source, spot)
        x, slope = p[:, 1], p[:, 4] / p[:, 6]
        tol = 5.0 / np.sqrt(N)
        assert p[:, 0].mean() == pytest.approx(energy, abs=1e-9 + 1.2 * tol)
        assert p[:, 0].std() == pytest.approx([0.0, 1.2][spot], rel=tol, abs=1e-9)
        assert x.mean() == pytest.approx([0.0, 1.0][spot], abs=su * tol)
        assert x.std() == pytest.approx(su, rel=tol)
        assert slope.std() == pytest.approx(du, rel=tol)
        assert np.corrcoef(x, slope)[0, 1] == pytest.approx(rho, abs=tol)
        assert p[:, 2].std() == pytest.approx(0.4, rel=tol)
        assert np.all(p[:, 3] == -10.0)
        np.testing.assert_allclose(np.linalg.norm(p[:, 4:7], axis=1), 1.0, atol=1e-12)


def test_oblique_spot_axes() -> None:
    """A gantry at 90 degrees: the beam runs along +x."""
    source = IonSpotBeamletSource(
        100.0, [[-20, 0, 5]], 0.2, 0.3, direction=(1, 0, 0), u_axis=(0, 1, 0), v_axis=(0, 0, 1)
    )
    p = draw(source, 0, 4000)
    assert np.all(p[:, 1] == -20.0)
    assert np.all(p[:, 4] == 1.0)
    assert p[:, 2].std() == pytest.approx(0.2, rel=0.08)
    assert p[:, 3].std() == pytest.approx(0.3, rel=0.08)


def test_spectra_of_different_length() -> None:
    narrow = Spectrum(np.array([99.0, 101.0]), np.array([1.0]))
    wide = Spectrum(np.array([100.0, 110.0, 120.0, 130.0]), np.array([1.0, 0.0, 3.0]))
    source = IonSpotBeamletSource(0.0, np.zeros((2, 3)), 0.1, 0.1, spectra=[narrow, wide])
    assert source.max_energy == 130.0
    a, b = draw(source, 0, 8000)[:, 0], draw(source, 1, 8000)[:, 0]
    assert 99.0 <= a.min() < a.max() <= 101.0
    assert (b < 110.0).mean() == pytest.approx(0.25, abs=0.02)
    assert not np.any((b > 110.0) & (b < 120.0))
    assert b.mean() == pytest.approx(wide.mean_energy, abs=0.5)


def test_field_draws_spots_by_weight_and_names_its_species() -> None:
    source = IonSpotBeamletSource([1200.0, 2400.0], np.zeros((2, 3)), 0.1, 0.1, species=CARBON12)
    field = source.field([1.0, 3.0])
    rng = HostRNG().init_state(SEED, 0)
    primaries = [field.emit(rng) for _ in range(4000)]
    assert isinstance(primaries[0], Primary)
    assert {p.kind for p in primaries} == field.particle_kinds == {CARBON12.name}
    assert np.mean([p.energy == 2400.0 for p in primaries]) == pytest.approx(0.75, abs=0.03)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"correlation_u": 1.5},
        {"sigma_u": -0.1},
        {"energy_spread": 30.0},
        {"direction": (0.0, 1.0, 1.0)},
        {"spectra": [Spectrum(np.array([1.0, 2.0]), np.array([1.0]))] * 3},
    ],
)
def test_invalid_spots_are_refused(kwargs: dict) -> None:
    args = {"energies": 100.0, "centers": np.zeros((2, 3)), "sigma_u": 0.1, "sigma_v": 0.1}
    with pytest.raises(ValueError):
        IonSpotBeamletSource(**{**args, **kwargs})
