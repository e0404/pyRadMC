"""Fast-tier smoke of the VHEE Fano gate: a 50 MeV air-density gap on the high-energy kernel.

The validation tier (``tests/validation/test_fano_vhee.py``) carries the design, the
measurements and the tight gates. This is one of its cases in a single run of a fifth of
one seed's histories: 50 MeV electrons, uniform per unit mass and isotropic, ``"auto"``
physics (which above 30 MeV selects the high-energy models, compiled into an electron
kernel of their own), a 2 cm air-density gap
between water walls and margins a CSDA range thick, PCUT at the source energy as the test
instrument (no photon is created, so the phantom is in full equilibrium and Fano is exact).
Measured in its design study: 0.9879 +- 0.0001 over five seeds of 4e7 histories. The 3 %
gate is for gross failures of the boundary handling at VHEE, like the 2.9x of the old hinge
at 0.5 MeV (``test_hinge_interface``); a single run here scatters by 0.2 % (five seeds:
0.9851 to 0.9902).
"""

from __future__ import annotations

import pytest

from pyradmc.data.analytic import AnalyticCrossSections
from tests.conftest import SEED
from tests.fano_fixtures import FanoElectronSource, fano_phantom

wp = pytest.importorskip("warp", reason="warp-lang optional dependency not installed")

pytestmark = [pytest.mark.warp, pytest.mark.gpu]

ENERGY = 50.0
WALL_CM = 20.0  # = lateral margin; the CSDA range is 19.8 cm
GATE = 0.03
N_HISTORIES = 4_000_000


def test_vhee_air_gap_receives_the_fano_dose_per_mass() -> None:
    if not wp.is_cuda_available():
        pytest.skip("no CUDA device")
    from pyradmc.backends.warp.engine import WarpEngine

    grid, _, upstream, gap, downstream = fano_phantom(
        2.0,
        1.0e-3,
        wall_cm=WALL_CM,
        buffer_cm=WALL_CM - 2.0,
        margin_cm=WALL_CM,
        nxy=20,
        dxy=4.0,
        dz=0.5,
    )
    xs = AnalyticCrossSections(geometry_densities=grid.max_density_by_material())
    engine = WarpEngine(grid=grid, cross_sections=xs, device="cuda:0")
    result = engine.run(
        FanoElectronSource(grid, ENERGY),
        n_histories=N_HISTORIES,
        n_batches=10,
        seed=SEED,
        pcut=ENERGY,
    )
    lateral = slice(5, 15)  # the gap's lateral extent, and the walls above and below it
    up = result.dose[lateral, lateral, upstream].mean()
    down = result.dose[lateral, lateral, downstream].mean()
    ratio = float(result.dose[lateral, lateral, gap].mean() / (0.5 * (up + down)))
    assert abs(ratio - 1.0) < GATE, f"VHEE air-gap dose per mass is {ratio:.4f} of the walls'"
