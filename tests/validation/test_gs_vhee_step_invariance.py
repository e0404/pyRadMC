r"""Step-length invariance at VHEE against single-scattering composition.

The validation counterpart of ``tests/unit/test_gs_step_invariance.py``. A
200 MeV electron crosses 3 cm of water at constant energy and drifts 30 cm to a
scoring plane. The truth is explicit composition of screened-Rutherford single
scatters with exponential free paths, which assumes nothing about any table: the
mean free path is ``2 G_1 / T`` (about 1.2 micrometres, 25 000 scatters per
history). Against it, the reference sampler the transport loop calls composes
steps of 3, 0.5, 0.25, 0.125 and 0.03 cm with the random hinge.

Before the 2026-12-07 fix, in the same geometry: windowed variance (|x| < 2 cm)
0.309 / 0.306 / 0.204 / 0.031 cm^2 at 3 / 0.5 / 0.25 / 0.125 cm against a truth
of 0.312 (4 x 1e5 histories); exact nodes with a single atom for the widest bin
gave 0.309 / 0.306 / 0.301 / 0.309 / 0.404 at 3 / 0.5 / 0.25 / 0.125 / 0.03 cm,
and 0.434 at 0.01 cm. The windows bracket the core (sigma about 0.55 cm) from
2.7 to 5.5 standard deviations, where the tail representation shows first.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from pyradmc import ECUT_MEV
from pyradmc.data.goudsmit_saunderson import (
    first_transport_moment,
    moliere_screening,
    screened_rutherford_cos_theta,
    transport_moment_scattering_power,
)
from pyradmc.data.materials import MATERIALS, WATER
from tests.conftest import SEED
from tests.unit.test_gs_step_invariance import DRIFT, ENERGY, SLAB, compose

pytestmark = pytest.mark.validation

N = 20_000
WINDOWS = (1.5, 2.0, 3.0)
STEPS = (3.0, 0.5, 0.25, 0.125, 0.03)


def _rotate(ux, uy, uz, cos_t, phi):  # type: ignore[no-untyped-def]
    sin_t = np.sqrt(np.maximum(0.0, 1.0 - cos_t * cos_t))
    sz = np.sqrt(np.maximum(0.0, 1.0 - uz * uz))
    safe = sz > 1e-10
    szs = np.where(safe, sz, 1.0)
    cp, sp = np.cos(phi), np.sin(phi)
    nx = np.where(safe, ux * cos_t + sin_t * (ux * uz * cp - uy * sp) / szs, sin_t * cp)
    ny = np.where(safe, uy * cos_t + sin_t * (uy * uz * cp + ux * sp) / szs, sin_t * sp)
    nz = np.where(safe, uz * cos_t - sin_t * sz * cp, np.sign(uz) * cos_t)
    norm = np.sqrt(nx * nx + ny * ny + nz * nz)
    return nx / norm, ny / norm, nz / norm


def single_scattering(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Lateral position at the scoring plane and ``1 - cos``, scatter by scatter."""
    composition = MATERIALS[WATER].composition
    eta = moliere_screening(composition, ENERGY)
    power = transport_moment_scattering_power(composition, ENERGY, ECUT_MEV)
    mfp = 2.0 * first_transport_moment(eta) / power
    rng = np.random.default_rng(seed)
    x, y, z = np.zeros(n), np.zeros(n), np.zeros(n)
    ux, uy, uz = np.zeros(n), np.zeros(n), np.ones(n)
    alive = np.ones(n, dtype=bool)
    while alive.any():
        idx = np.flatnonzero(alive)
        free = rng.exponential(mfp, idx.size)
        cz = uz[idx]
        to_exit = np.where(cz > 0.0, (SLAB - z[idx]) / np.maximum(cz, 1e-30), np.inf)
        to_exit = np.where(cz < 0.0, -z[idx] / np.minimum(cz, -1e-30), to_exit)
        leaves = free >= to_exit
        travel = np.where(leaves, to_exit, free)
        x[idx] += ux[idx] * travel
        y[idx] += uy[idx] * travel
        z[idx] += cz * travel
        alive[idx[leaves]] = False
        hit = idx[~leaves]
        if hit.size:
            cos_t = screened_rutherford_cos_theta(rng.random(hit.size), eta)
            phi = rng.uniform(0.0, 2.0 * math.pi, hit.size)
            ux[hit], uy[hit], uz[hit] = _rotate(ux[hit], uy[hit], uz[hit], cos_t, phi)
    forward = uz > 0.0
    plane = np.where(forward, x + ux / np.where(forward, uz, 1.0) * (SLAB + DRIFT - z), np.inf)
    return plane, 1.0 - uz


def windowed_variance(x: np.ndarray, window: float) -> tuple[float, float]:
    inside = x[np.abs(x) < window] ** 2
    return float(inside.mean()), float(inside.std() / math.sqrt(inside.size))


@pytest.fixture(scope="module")
def truth() -> tuple[np.ndarray, np.ndarray]:
    return single_scattering(N, SEED)


@pytest.mark.parametrize("step", STEPS)
def test_composed_steps_match_single_scattering(
    truth: tuple[np.ndarray, np.ndarray], step: float
) -> None:
    x_true, defl_true = truth
    x, defl = compose(step, N, SEED + 7)
    for window in WINDOWS:
        v_true, s_true = windowed_variance(x_true, window)
        v, s = windowed_variance(x, window)
        z = (v - v_true) / math.hypot(s, s_true)
        assert abs(z) < 4.0, (
            f"step {step} cm, |x| < {window} cm: {v:.4f} vs single scattering "
            f"{v_true:.4f} cm^2 (z = {z:.1f})"
        )
    below = float(np.mean(defl < np.median(defl_true)))
    z_med = (below - 0.5) / math.sqrt(0.5 / N)
    assert abs(z_med) < 4.0, f"step {step} cm: fraction below the true median {below:.3f}"
