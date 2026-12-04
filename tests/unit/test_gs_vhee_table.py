r"""A known defect, pinned: the series-built GS node at VHEE screening (strict xfail).

A Goudsmit-Saunderson node with ``Lambda`` above ``_SERIES_MIN_LAMBDA`` (300) is
reconstructed from the Legendre series, truncated at ``_MOMENT_L_MAX`` (1024)
orders. That suffices at clinical screening. At VHEE energies the screening
parameter is a thousand times smaller (water: 4.5e-7 at 6 MeV, 4.7e-10 at 200 MeV),
so the same ``Lambda`` means a far narrower deflection (``<theta^2>`` of 2e-5
against 2e-2), and 1024 orders do not resolve it: the damping ``exp(-Lambda G_l)``
at ``l = 1024`` is still about 0.2 for ``Lambda`` of a few hundred at 200 MeV.
The truncated series carries a spurious wide tail; normalizing the table to the
exact first moment then collapses its core. Measured 2026-12-04 (docs/decisions.md,
"Substep fraction at VHEE energies"): at 200 MeV the reconstructed ``<1 - cos>`` is
2000, 570 and 43 times the exact value at ``Lambda`` = 310, 520 and 1040, and a
sampled deflection's median ``theta^2`` falls from about 0.3 of the requested
``<theta^2>`` to 0.0006. Composing GS deflections over 3 cm of water at 200 MeV
then gives a lateral spread 20 to 37 % low in variance at 0.25 and 0.125 cm steps,
against single-scattering composition, while 3.0 and 0.5 cm steps agree with it.
Both backends share these tables. Raising the order to 8192 removes the collapse
but not the error (the same spread comes out 23 to 28 % high), so the fix is a
construction change, not a constant; it is the maintainer's.

The control is the same ``Lambda`` at clinical screening, which passes.
"""

from __future__ import annotations

import numpy as np
import pytest

from pyradmc.data.analytic import AnalyticCrossSections
from pyradmc.data.goudsmit_saunderson import first_transport_moment, gs_scaled_deflection_table
from pyradmc.data.materials import WATER

LAMBDA = 520.0  # elastic path count: above the series threshold of 300
CORE_FLOOR = 0.1  # median scaled deflection; about 0.3 where the node is resolved


def _median_scaled_deflection(energy: float) -> float:
    eta = AnalyticCrossSections().elastic_screening(energy, WATER)
    theta2 = 2.0 * LAMBDA * first_transport_moment(eta)
    return float(np.median(gs_scaled_deflection_table(eta, theta2)))


def test_series_node_at_clinical_screening_has_a_core() -> None:
    """6 MeV: the series at this ``Lambda`` resolves the distribution."""
    assert _median_scaled_deflection(6.0) > CORE_FLOOR


@pytest.mark.xfail(
    strict=True,
    reason="GS series truncated at 1024 orders at VHEE screening (docs/decisions.md, 2026-12-04)",
)
def test_series_node_at_vhee_screening_has_a_core() -> None:
    """200 MeV: the same ``Lambda`` collapses to a near-forward spike plus a tail."""
    assert _median_scaled_deflection(200.0) > CORE_FLOOR
