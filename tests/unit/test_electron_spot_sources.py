"""Electron pencil-beam spot sources: Gaussian-position and BiGaussian-emittance.

The beam side of the electron modality (AGENTS.md section 1): a scanned electron
beam is a set of spots on an emission plane (a nozzle exit), each one beamlet of
the Dij. Two phase-space models, per transverse axis ``a`` in ``(u, v)``:

- **Gaussian position, parallel**: offset ``a ~ N(0, sigma_a)``, every electron
  travelling along the beam axis.
- **BiGaussian emittance**: ``(a, a')`` bivariate normal with width ``sigma_a``,
  divergence ``sigma_a'`` (rms of the slope ``da/dw``) and correlation ``rho_a``,
  the standard Gaussian beam of accelerator optics (rms emittance
  ``sigma_a sigma_a' sqrt(1 - rho_a^2)``).

Contract under test, the spot-source precedent of the photon sources: ``emit``
consumes **exactly four uniforms** (two Box-Muller pairs, drawn whatever the
parameters), so the vectorized ``PCG64.advance(4 * offset)`` batch is
chunk-invariant and beamlet-blind; the parallel source is the emittance source at
zero divergence, bit for bit. Statistics are checked at the fixed seed against
the moments they were built from, with z-scores bounded at 4 (AGENTS.md 2.4).
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from pyradmc.geometry.electron_spot import (
    EmittanceElectronSpotBeamletSource,
    EmittanceElectronSpotSource,
    GaussianElectronSpotBeamletSource,
    GaussianElectronSpotSource,
)
from pyradmc.rng.host import HostRNG, uniform
from tests.conftest import SEED

CENTERS = ((0.0, 0.0, -50.0), (1.5, -0.5, -50.0), (-2.0, 3.0, -50.0))
ENERGIES = (150.0, 150.0, 200.0)
SIGMA_U, SIGMA_V = 0.30, 0.20  # cm
DIV_U, DIV_V = 3.0e-3, 2.0e-3  # rad
RHO_U, RHO_V = 0.6, -0.4
N = 200_000
Z_BOUND = 4.0


def _emittance(**overrides: object) -> EmittanceElectronSpotBeamletSource:
    kwargs: dict[str, object] = dict(
        energies=ENERGIES,
        centers=CENTERS,
        sigma_u=SIGMA_U,
        sigma_v=SIGMA_V,
        divergence_u=DIV_U,
        divergence_v=DIV_V,
        correlation_u=RHO_U,
        correlation_v=RHO_V,
    )
    kwargs.update(overrides)
    return EmittanceElectronSpotBeamletSource(**kwargs)  # type: ignore[arg-type]


def _gaussian(**overrides: object) -> GaussianElectronSpotBeamletSource:
    kwargs: dict[str, object] = dict(
        energies=ENERGIES, centers=CENTERS, sigma_u=SIGMA_U, sigma_v=SIGMA_V
    )
    kwargs.update(overrides)
    return GaussianElectronSpotBeamletSource(**kwargs)  # type: ignore[arg-type]


def _phase_space(cols: dict[str, np.ndarray], center: tuple[float, float, float]) -> tuple:
    """Offsets and slopes in the default frame (u = x, v = y, beam along +z)."""
    x = cols["x"].astype(np.float64) - center[0]
    y = cols["y"].astype(np.float64) - center[1]
    uz = cols["uz"].astype(np.float64)
    return x, cols["ux"] / uz, y, cols["uy"] / uz


def _z_std(sample: np.ndarray, sigma: float) -> float:
    """z-score of the sample standard deviation (normal theory: se = sigma / sqrt(2n))."""
    return (float(np.std(sample)) - sigma) / (sigma / math.sqrt(2.0 * sample.size))


def _z_corr(a: np.ndarray, b: np.ndarray, rho: float) -> float:
    """z-score of the sample correlation via the Fisher transform."""
    r = float(np.corrcoef(a, b)[0, 1])
    return (math.atanh(r) - math.atanh(rho)) * math.sqrt(a.size - 3)


class TestContract:
    def test_declares_electrons(self) -> None:
        assert _emittance().particle_kinds == frozenset({"electron"})
        assert _gaussian().particle_kinds == frozenset({"electron"})
        assert _emittance().primary_kinds("photon") == frozenset({"electron"})

    def test_max_energy_and_beamlets(self) -> None:
        source = _emittance()
        assert source.max_energy == 200.0
        assert source.n_beamlets == 3

    def test_one_energy_serves_every_spot(self) -> None:
        source = _emittance(energies=120.0)
        assert source.max_energy == 120.0
        assert source.emit(2, HostRNG().init_state(SEED, 0)).energy == 120.0

    def test_emit_tags_electrons_at_the_spot_energy(self) -> None:
        primary = _emittance().emit(2, HostRNG().init_state(SEED, 4))
        assert primary.kind == "electron"
        assert primary.energy == 200.0
        assert primary.weight == 1.0

    @pytest.mark.parametrize("make", [_emittance, _gaussian], ids=["emittance", "gaussian"])
    def test_emit_consumes_exactly_four_uniforms(self, make) -> None:
        rng = HostRNG()
        for spot in range(3):
            state = rng.init_state(SEED, 17)
            make().emit(spot, state)
            after_emit = uniform(state)
            reference = rng.init_state(SEED, 17)
            for _ in range(4):
                uniform(reference)
            assert after_emit == uniform(reference)

    def test_parallel_source_is_zero_divergence_emittance(self) -> None:
        """Same positions, and the axis as direction, on the same stream."""
        rng = HostRNG()
        zero = _emittance(divergence_u=0.0, divergence_v=0.0)
        for h in range(20):
            a = _gaussian().emit(1, rng.init_state(SEED, h))
            b = zero.emit(1, rng.init_state(SEED, h))
            assert a == b
            assert (a.ux, a.uy, a.uz) == (0.0, 0.0, 1.0)

    def test_starts_on_the_emission_plane(self) -> None:
        cols = _emittance().sample_beamlet_batch(SEED, 0, 1000, 1)
        np.testing.assert_array_equal(cols["z"], np.float32(-50.0))
        np.testing.assert_array_equal(cols["particle_type"], 2)
        np.testing.assert_array_equal(cols["weight"], np.float32(1.0))
        np.testing.assert_array_equal(cols["energy"], np.float32(150.0))

    def test_directions_are_unit(self) -> None:
        cols = _emittance(divergence_u=0.05, divergence_v=0.05).sample_beamlet_batch(
            SEED, 0, 1000, 0
        )
        norm = np.sqrt(cols["ux"] ** 2 + cols["uy"] ** 2 + cols["uz"] ** 2)
        np.testing.assert_allclose(norm, 1.0, rtol=1e-6)

    def test_batch_is_chunk_invariant_and_beamlet_blind(self) -> None:
        source = _emittance()
        whole = source.sample_beamlet_batch(SEED, 0, 64, 0)
        tail = source.sample_beamlet_batch(SEED, 40, 24, 0)
        other = source.sample_beamlet_batch(SEED, 0, 64, 2)
        for name in ("ux", "uy", "uz"):
            np.testing.assert_array_equal(whole[name][40:], tail[name])
            np.testing.assert_array_equal(whole[name], other[name])  # same draws, other spot
        np.testing.assert_allclose(  # same offsets about another centre (float32 storage)
            whole["x"].astype(np.float64) - CENTERS[0][0],
            other["x"].astype(np.float64) - CENTERS[2][0],
            atol=1e-5,
        )

    def test_open_field_source_matches_its_spot(self) -> None:
        """The single-spot Source emits what spot 0 of a one-spot beamlet source does."""
        single = EmittanceElectronSpotSource(
            energy=150.0,
            center=CENTERS[0],
            sigma_u=SIGMA_U,
            sigma_v=SIGMA_V,
            divergence_u=DIV_U,
            divergence_v=DIV_V,
            correlation_u=RHO_U,
            correlation_v=RHO_V,
        )
        rng = HostRNG()
        assert single.max_energy == 150.0
        assert single.particle_kinds == frozenset({"electron"})
        for h in range(10):
            assert single.emit(rng.init_state(SEED, h)) == _emittance().emit(
                0, rng.init_state(SEED, h)
            )
        a = single.sample_batch(SEED, 3, 50)
        b = _emittance().sample_beamlet_batch(SEED, 3, 50, 0)
        for name, column in a.items():
            np.testing.assert_array_equal(column, b[name])

    def test_gaussian_open_field_source(self) -> None:
        single = GaussianElectronSpotSource(
            energy=80.0, center=(1.0, 2.0, -10.0), sigma_u=0.1, sigma_v=0.2
        )
        primary = single.emit(HostRNG().init_state(SEED, 0))
        assert primary.kind == "electron" and primary.energy == 80.0
        assert (primary.ux, primary.uy, primary.uz) == (0.0, 0.0, 1.0)


class TestValidation:
    @pytest.mark.parametrize(
        "overrides",
        [
            {"sigma_u": -0.1},
            {"divergence_v": -1e-3},
            {"correlation_u": 1.5},
            {"correlation_v": -1.01},
            {"energies": (150.0, -1.0, 200.0)},
            {"energies": (150.0, 200.0)},  # one per spot, or a single value
            {"centers": ()},
        ],
    )
    def test_bad_parameters_raise(self, overrides: dict[str, object]) -> None:
        with pytest.raises(ValueError):
            _emittance(**overrides)

    def test_axes_must_be_orthonormal(self) -> None:
        with pytest.raises(ValueError, match="orthonormal"):
            _emittance(u_axis=(1.0, 0.0, 0.0), v_axis=(1.0, 0.0, 0.0))

    def test_beamlet_index_is_checked(self) -> None:
        with pytest.raises(IndexError):
            _emittance().emit(3, HostRNG().init_state(SEED, 0))
        with pytest.raises(IndexError):
            _emittance().sample_beamlet_batch(SEED, 0, 4, -1)


@pytest.fixture(scope="module")
def batch() -> tuple:
    return _phase_space(_emittance().sample_beamlet_batch(SEED, 0, N, 1), CENTERS[1])


class TestPhaseSpaceStatistics:
    """Moments of the sampled phase space against the parameters, per axis."""

    def test_widths(self, batch: tuple) -> None:
        x, _, y, _ = batch
        assert abs(_z_std(x, SIGMA_U)) < Z_BOUND
        assert abs(_z_std(y, SIGMA_V)) < Z_BOUND
        assert abs(float(np.mean(x))) < Z_BOUND * SIGMA_U / math.sqrt(N)

    def test_divergences(self, batch: tuple) -> None:
        _, xp, _, yp = batch
        assert abs(_z_std(xp, DIV_U)) < Z_BOUND
        assert abs(_z_std(yp, DIV_V)) < Z_BOUND

    def test_correlations(self, batch: tuple) -> None:
        x, xp, y, yp = batch
        assert abs(_z_corr(x, xp, RHO_U)) < Z_BOUND
        assert abs(_z_corr(y, yp, RHO_V)) < Z_BOUND
        assert abs(_z_corr(x, y, 0.0)) < Z_BOUND  # the two planes are independent

    def test_emit_route_has_the_same_moments(self) -> None:
        """The per-history stream and the vectorized stream sample one distribution."""
        rng = HostRNG()
        n = 20_000
        source = _emittance()
        prims = [source.emit(1, rng.init_state(SEED, h)) for h in range(n)]
        x = np.array([p.x for p in prims]) - CENTERS[1][0]
        xp = np.array([p.ux / p.uz for p in prims])
        assert abs(_z_std(x, SIGMA_U)) < Z_BOUND
        assert abs(_z_std(xp, DIV_U)) < Z_BOUND
        assert abs(_z_corr(x, xp, RHO_U)) < Z_BOUND

    def test_drift_widens_as_beam_optics_says(self, batch: tuple) -> None:
        """sigma(d)^2 = sigma^2 + 2 rho sigma sigma' d + sigma'^2 d^2 over a vacuum drift."""
        x, xp, _, _ = batch
        d = 100.0  # cm
        expected = math.sqrt(SIGMA_U**2 + 2 * RHO_U * SIGMA_U * DIV_U * d + (DIV_U * d) ** 2)
        assert abs(_z_std(x + d * xp, expected)) < Z_BOUND

    def test_rotated_frame(self) -> None:
        """A beam along -x with u = y, v = z: offsets and slopes follow the frame."""
        source = _emittance(
            direction=(-1.0, 0.0, 0.0), u_axis=(0.0, 1.0, 0.0), v_axis=(0.0, 0.0, 1.0)
        )
        cols = source.sample_beamlet_batch(SEED, 0, N, 0)
        np.testing.assert_array_equal(cols["x"], np.float32(CENTERS[0][0]))
        assert abs(_z_std(cols["y"].astype(np.float64) - CENTERS[0][1], SIGMA_U)) < Z_BOUND
        slope_v = cols["uz"].astype(np.float64) / -cols["ux"].astype(np.float64)
        assert abs(_z_std(slope_v, DIV_V)) < Z_BOUND
        assert np.all(cols["ux"] < 0.0)


def _array_formula(source, spot: int, seed: int, offset: int, n: int) -> dict[str, np.ndarray]:
    """The batch as first written, on ``(n, 3)`` arrays: the bits the engine was pinned on.

    Kept here verbatim so that a faster rewrite of ``sample_batch`` is held to the
    same IEEE operations in the same order, not to the same statistics.
    """
    m = source._model
    bitgen = np.random.PCG64(seed)
    bitgen.advance(4 * offset)
    draws = np.random.Generator(bitgen).random((n, 4))
    r1 = np.sqrt(-2.0 * np.log(np.maximum(draws[:, 0], 1.0e-300)))
    a1 = 2.0 * np.pi * draws[:, 1]
    r2 = np.sqrt(-2.0 * np.log(np.maximum(draws[:, 2], 1.0e-300)))
    a2 = 2.0 * np.pi * draws[:, 3]
    z1u, z1v = r1 * np.cos(a1), r1 * np.sin(a1)
    z2u, z2v = r2 * np.cos(a2), r2 * np.sin(a2)
    off_u = m.sigma_u * z1u
    off_v = m.sigma_v * z1v
    slope_u = m.divergence_u * (m.correlation_u * z1u + math.sqrt(1.0 - m.correlation_u**2) * z2u)
    slope_v = m.divergence_v * (m.correlation_v * z1v + math.sqrt(1.0 - m.correlation_v**2) * z2v)
    u = np.asarray(m.u_axis)
    v = np.asarray(m.v_axis)
    position = np.asarray(m.centers[spot]) + off_u[:, None] * u + off_v[:, None] * v
    direction = np.asarray(m.direction) + slope_u[:, None] * u + slope_v[:, None] * v
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    return {
        "x": position[:, 0].astype(np.float32),
        "y": position[:, 1].astype(np.float32),
        "z": position[:, 2].astype(np.float32),
        "ux": direction[:, 0].astype(np.float32),
        "uy": direction[:, 1].astype(np.float32),
        "uz": direction[:, 2].astype(np.float32),
    }


_ROOT_HALF = math.sqrt(0.5)


@pytest.mark.parametrize(
    "overrides",
    [
        {},
        {"divergence_u": 0.0, "divergence_v": 0.0, "correlation_u": 0.0, "correlation_v": 0.0},
        {"direction": (-1.0, 0.0, 0.0), "u_axis": (0.0, 1.0, 0.0), "v_axis": (0.0, 0.0, 1.0)},
        {
            "direction": (_ROOT_HALF, 0.0, _ROOT_HALF),
            "u_axis": (_ROOT_HALF, 0.0, -_ROOT_HALF),
            "v_axis": (0.0, -1.0, 0.0),
        },
        {"direction": (0.0, -0.0, 1.0), "u_axis": (-0.0, 1.0, 0.0), "v_axis": (-1.0, 0.0, -0.0)},
        {"divergence_u": 0.05, "divergence_v": 0.08, "correlation_u": -1.0, "correlation_v": 1.0},
    ],
    ids=["emittance", "parallel", "rotated", "oblique", "signed-zeros", "wide"],
)
def test_batch_is_bit_identical_to_the_array_formula(overrides: dict[str, object]) -> None:
    """``sample_batch`` reproduces the original ``(n, 3)`` formula bit for bit.

    Its per-component, block-threaded form is a performance rewrite
    (docs/decisions.md, 2026-12-04): the same float64 operations in the same order,
    each block drawing its slice of the one stream, so every engine result keyed on
    these columns is unchanged. Compared as bit patterns, so a signed zero counts.
    """
    source = _emittance(**overrides)
    # 300 000 histories run threaded, in blocks (electron_spot._PARALLEL_BLOCK).
    for spot, offset, n in ((0, 0, 300_000), (1, 123_457, 20_000), (2, 10**9, 1_000)):
        got = source.sample_beamlet_batch(SEED, offset, n, spot)
        want = _array_formula(source, spot, SEED, offset, n)
        for name, column in want.items():
            np.testing.assert_array_equal(got[name].view(np.uint32), column.view(np.uint32))
