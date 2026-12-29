"""Fit the constants of ``pyradmc/data/ions/stopping.py`` to NIST PSTAR.

Downloads PSTAR's electronic stopping powers (doi:10.18434/T4NC7P) for water, air, adipose
tissue and cortical bone, and fits the shell correction of each from 1 to 250 MeV and the
water curve below 1 MeV. Nothing is stored: the tables are NIST's.

Usage: ``python fit_stopping.py``. Needs a network connection.
"""

from __future__ import annotations

import re
import urllib.parse
import urllib.request

import numpy as np
from scipy.optimize import least_squares

from pyradmc.data.ions import PROTON
from pyradmc.data.ions.stopping import low_energy_shape, stopping_power
from pyradmc.data.materials import ADIPOSE, AIR, CORTICAL_BONE, MATERIALS, WATER

URL = "https://physics.nist.gov/cgi-bin/Star/ap_table-t.pl"
MATERIAL_NUMBER = {WATER: 276, AIR: 104, ADIPOSE: 103, CORTICAL_BONE: 120}
ROW = re.compile(r"(\d\.\d{3}E[+-]\d\d)\s+(\d\.\d{3}E[+-]\d\d)(?:\s+\S+){5}")


def pstar(number: int) -> np.ndarray:
    """Columns ``(T, electronic stopping power)`` in MeV and MeV cm^2/g."""
    form = {"matno": number, "ShowDefault": "on", "prog": "PSTAR"}
    request = urllib.request.Request(
        URL, urllib.parse.urlencode(form).encode(), {"User-Agent": "Mozilla/5.0"}
    )
    with urllib.request.urlopen(request, timeout=60) as reply:
        text = re.sub(r"<[^>]*>", " ", reply.read().decode("latin-1"))
    return np.array([[float(v) for v in row] for row in ROW.findall(text)])


def main() -> None:
    """Fit and print."""
    for material, number in MATERIAL_NUMBER.items():
        energy, reference = pstar(number).T
        keep = (energy >= 1.0) & (energy <= 250.0)
        energy, reference = energy[keep], reference[keep]
        i_mev = MATERIALS[material].mean_excitation_mev

        def off(c, e=energy, ref=reference, m=material, i=i_mev):
            fit = [stopping_power(t, m, i, PROTON, shell=(c[0], c[1])) for t in e]
            return np.array(fit) / ref - 1

        c = least_squares(off, (0.4, 3.0)).x.round(2)
        worst = 100 * abs(off(c))
        print(f"material {material}: ({c[0]:g}, {c[1]:g}), {energy.size} energies, at most "
              f"{worst.max():.2f} %, above 3 MeV {worst[energy > 3].max():.2f} %")  # fmt: skip
        if material == WATER:
            table = pstar(number)
            low, ref = table[table[:, 0] <= 1.0].T

            def off_low(c, e=low, r=ref):
                return np.array([low_energy_shape(t, c) for t in e]) / r - 1

            start = (4000.0, 0.5, 60.0, 2.0, 90.0)
            fit = least_squares(off_low, start, x_scale=start, bounds=(0.0, np.inf), max_nfev=5000)
            c = [float(f"{v:.4g}") for v in fit.x]
            print(f"_LOW_ENERGY: {tuple(c)}, at most {100 * abs(off_low(c)).max():.1f} %")


if __name__ == "__main__":
    main()
