r"""Step-length invariance of the Goudsmit-Saunderson sampler at VHEE energies.

Elastic scattering is a Poisson process along the path, so the GS law of a step
``N s`` *is* the ``N``-fold composition of the law of ``s``. A table that is right
node by node passes this whatever the step; one that is not makes the transport's
angular spread depend on how the path was cut into substeps, which is how the
defect fixed on 2026-12-07 reached the dose (docs/decisions.md, "Substep fraction
at VHEE energies" and "Goudsmit-Saunderson tables at VHEE screening").

Fast version, on the reference sampler the transport loop calls
(:meth:`~pyradmc.data.interface.CrossSectionSource.sample_gs_cos_theta`): a 200 MeV
electron crosses 3 cm of water at constant energy in steps of 3, 0.125 and 0.03 cm
with a random hinge, and drifts 30 cm to a scoring plane. The single 3 cm step
(``Lambda`` of 25 000) is a node the 1024-order series resolves, so it is the
reference here; ``tests/validation/test_gs_vhee_step_invariance.py`` adds the
single-scattering composition as an independent truth and more steps. Before the
fix the 0.125 cm steps gave 9 % of the reference's windowed variance; with exact
nodes but a single atom for the widest bin, 0.03 cm steps gave 130 %.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from pyradmc import ECUT_MEV
from pyradmc.data.analytic import AnalyticCrossSections
from pyradmc.data.goudsmit_saunderson import transport_moment_scattering_power
from pyradmc.data.materials import MATERIALS, WATER
from tests.conftest import SEED

ENERGY = 200.0
SLAB = 3.0
DRIFT = 30.0
WINDOW = 2.0  # cm at the scoring plane, about 3.6 standard deviations of the core
N = 3000


def rotate(u: np.ndarray, cos_t: float, phi: float) -> np.ndarray:
    """Turn the unit vector ``u`` by polar ``cos_t`` and azimuth ``phi``."""
    sin_t = math.sqrt(max(0.0, 1.0 - cos_t * cos_t))
    ux, uy, uz = u
    sz = math.sqrt(max(0.0, 1.0 - uz * uz))
    if sz < 1e-10:
        return np.array([sin_t * math.cos(phi), sin_t * math.sin(phi), math.copysign(cos_t, uz)])
    cp, sp = math.cos(phi), math.sin(phi)
    v = np.array(
        [
            ux * cos_t + sin_t * (ux * uz * cp - uy * sp) / sz,
            uy * cos_t + sin_t * (uy * uz * cp + ux * sp) / sz,
            uz * cos_t - sin_t * sz * cp,
        ]
    )
    return v / np.linalg.norm(v)


def compose(step: float, n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Lateral position at the scoring plane and final ``1 - cos``, per history."""
    source = AnalyticCrossSections()
    theta2 = (
        transport_moment_scattering_power(MATERIALS[WATER].composition, ENERGY, ECUT_MEV) * step
    )
    rng = np.random.default_rng(seed)
    x_plane = np.empty(n)
    one_minus = np.empty(n)
    for k in range(n):
        r = np.zeros(3)
        u = np.array([0.0, 0.0, 1.0])
        for _ in range(round(SLAB / step)):
            hinge = rng.random() * step
            r = r + u * hinge
            cos_t = source.sample_gs_cos_theta(theta2, ENERGY, WATER, rng)
            u = rotate(u, cos_t, 2.0 * math.pi * rng.random())
            r = r + u * (step - hinge)
        x_plane[k] = r[0] + u[0] / u[2] * (SLAB + DRIFT - r[2]) if u[2] > 0 else math.inf
        one_minus[k] = 1.0 - u[2]
    return x_plane, one_minus


def windowed_variance(x: np.ndarray) -> tuple[float, float]:
    inside = x[np.abs(x) < WINDOW] ** 2
    return float(inside.mean()), float(inside.std() / math.sqrt(inside.size))


@pytest.fixture(scope="module")
def reference() -> tuple[np.ndarray, np.ndarray]:
    return compose(SLAB, N, SEED)


@pytest.mark.parametrize("step", [0.125, 0.03])
def test_composed_short_steps_equal_one_long_step(
    reference: tuple[np.ndarray, np.ndarray], step: float
) -> None:
    """Windowed lateral variance and the median deflection, at ``k = 4``."""
    x_ref, defl_ref = reference
    x, defl = compose(step, N, SEED + 1)

    v_ref, s_ref = windowed_variance(x_ref)
    v, s = windowed_variance(x)
    z_var = (v - v_ref) / math.hypot(s, s_ref)
    assert abs(z_var) < 4.0, f"windowed variance {v:.4f} vs one step {v_ref:.4f} (z = {z_var:.1f})"

    # Median: the fraction of composed deflections below the reference median is
    # 1/2 under the null, with binomial errors on both samples.
    below = float(np.mean(defl < np.median(defl_ref)))
    z_med = (below - 0.5) / math.sqrt(0.25 / N + 0.25 / N)
    assert abs(z_med) < 4.0, f"fraction below the one-step median {below:.3f} (z = {z_med:.1f})"
