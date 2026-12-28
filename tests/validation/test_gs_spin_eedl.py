r"""EEDL's elastic angular shape is screened Rutherford times the McKinley-Feshbach factor.

The tabulated source shapes its Goudsmit-Saunderson tables with the factor
(:meth:`~pyradmc.data.tabulated.source.TabulatedCrossSections.elastic_spin_factor`),
because EEDL's large-angle elastic distribution (MF=26/MT=525) is

.. math:: P(\mu) \propto \frac{R(\theta)}{(1 - \mu + 2\eta)^2}, \qquad
    R = 1 - \beta^2 s^2 + \pi \alpha Z \beta\, s (1 - s), \quad s = \sin(\theta/2),

with Moliere's ``eta`` (McKinley & Feshbach, Phys. Rev. 74, 1759 (1948)). Checked
here on EEDL itself, for the elements of tissue at its angular nodes above the gap
(10 and 21.25 MeV): the ratio to screened Rutherford, normalized at 0.5 degrees,
against ``R`` per angle, and the transport moment on the tabulated range.

Bands, declared from the reading that motivated the change (docs/decisions.md,
"Spin factor in the tabulated GS shape"): 1 % per angle to 90 degrees, 4 % at 150,
0.3 % on the moment. Not claimed: Ca and heavier (EEDL is 3-5 % above the formula
at 45-90 degrees for Ca, and the formula does not hold for W at all; the source warns
above iron, and the last test here pins that limit), and EEDL's
0.256 MeV node, whose screening is not Moliere's.
"""

from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np
import pytest

from pyradmc.data.goudsmit_saunderson import moliere_screening
from pyradmc.data.tabulated.endf import read_mf26_angular_distributions

pytestmark = pytest.mark.validation

_ALPHA = 7.2973525693e-3
_ELECTRON_MASS_MEV = 0.51099895
_MT_ELASTIC_LARGE_ANGLE = 525
_ANGLES_DEG = np.array([0.5, 2.0, 5.0, 10.0, 20.0, 45.0, 90.0, 150.0])


@pytest.fixture(scope="module")
def distributions():  # type: ignore[no-untyped-def]
    path = os.environ.get("PYRADMC_EEDL_PATH")
    if not (path and Path(path).is_file()):
        pytest.skip("PYRADMC_EEDL_PATH not set to an EEDL library")
    text = Path(path).read_text(encoding="latin-1")
    return read_mf26_angular_distributions(text, _MT_ELASTIC_LARGE_ANGLE)


def _nodes_above_the_gap(distributions, z: int):  # type: ignore[no-untyped-def]
    nodes = [(e * 1.0e-6, mu, p) for e, mu, p in distributions[100 * z] if 9.0 < e * 1.0e-6 < 25.0]
    assert len(nodes) >= 2, f"Z={z}: expected EEDL angular nodes at 10 and 21.25 MeV"
    return nodes


def _spin_factor(z: int, energy: float, mu: np.ndarray) -> np.ndarray:
    beta = math.sqrt(energy * (energy + 2.0 * _ELECTRON_MASS_MEV)) / (energy + _ELECTRON_MASS_MEV)
    s = np.sqrt(0.5 * (1.0 - mu))
    out: np.ndarray = 1.0 - beta**2 * s**2 + math.pi * _ALPHA * z * beta * s * (1.0 - s)
    return out


@pytest.mark.parametrize("z", [1, 6, 8])
def test_eedl_over_screened_rutherford_is_the_spin_factor(distributions, z: int) -> None:  # type: ignore[no-untyped-def]
    for energy, mu, p in _nodes_above_the_gap(distributions, z):
        eta = moliere_screening(((z, 1.0),), energy)
        rutherford = 1.0 / (1.0 - mu + 2.0 * eta) ** 2
        probe = np.cos(np.radians(_ANGLES_DEG))[::-1]

        def at(f: np.ndarray, probe: np.ndarray = probe, mu: np.ndarray = mu) -> np.ndarray:
            return np.exp(np.interp(probe, mu, np.log(f)))[::-1]

        eedl = at(p) / at(rutherford)
        eedl /= eedl[0]
        formula = _spin_factor(z, energy, np.cos(np.radians(_ANGLES_DEG)))
        formula /= formula[0]
        deviation = eedl / formula - 1.0
        wide = _ANGLES_DEG > 90.0
        assert np.all(np.abs(deviation[~wide]) <= 0.01), (z, energy, deviation)
        assert np.all(np.abs(deviation[wide]) <= 0.04), (z, energy, deviation)


@pytest.mark.parametrize("z", [1, 6, 8])
def test_the_transport_moment_is_the_spin_factors(distributions, z: int) -> None:  # type: ignore[no-untyped-def]
    """``<1 - mu>`` over EEDL's tabulated range against screened Rutherford times ``R``."""
    for energy, mu, p in _nodes_above_the_gap(distributions, z):
        eta = moliere_screening(((z, 1.0),), energy)
        law = _spin_factor(z, energy, mu) / (1.0 - mu + 2.0 * eta) ** 2

        def moment(f: np.ndarray, mu: np.ndarray = mu) -> float:
            return float(np.trapezoid((1.0 - mu) * f, mu) / np.trapezoid(f, mu))

        assert moment(p) == pytest.approx(moment(law), rel=3.0e-3), (z, energy)


@pytest.mark.parametrize(("z", "described"), [(20, True), (26, True), (74, False)])
def test_the_shape_holds_to_ten_percent_up_to_the_warning_limit(
    distributions,  # type: ignore[no-untyped-def]
    z: int,
    described: bool,
) -> None:
    """The source warns above iron: there the factor leaves EEDL by over 10 % by 90 degrees.

    Largest deviation to 90 degrees at 10 MeV: Ca 5 %, Fe 9 %, W 95 %.
    """
    from pyradmc.data.tabulated.source import SPIN_FACTOR_MAX_Z

    assert (z <= SPIN_FACTOR_MAX_Z) is described
    energy, mu, p = next(
        (e * 1.0e-6, mu, p) for e, mu, p in distributions[100 * z] if 9.0 < e * 1.0e-6 < 11.0
    )
    eta = moliere_screening(((z, 1.0),), energy)
    law = _spin_factor(z, energy, mu) / (1.0 - mu + 2.0 * eta) ** 2
    angles = _ANGLES_DEG[_ANGLES_DEG <= 90.0]
    probe = np.cos(np.radians(angles))[::-1]
    ratio = np.exp(np.interp(probe, mu, np.log(p / law)))[::-1]
    deviation = float(np.max(np.abs(ratio / ratio[0] - 1.0)))
    assert (deviation <= 0.10) is described, (z, deviation)
