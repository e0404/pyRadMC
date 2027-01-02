"""Tables of lineal-energy spectra: bins, means over them, and their file."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from pyradmc.data.ions import ALPHA, CARBON12, DEUTERON, PROTON
from pyradmc.data.ions.lineal import (
    LinealEnergyTable,
    read_lineal_energy,
    write_lineal_energy,
)
from pyradmc.scoring.ions import LinealEnergySpectrum, TrackPoint

EDGES = np.geomspace(0.01, 1000.0, 61)
ENERGIES = np.geomspace(0.1, 200.0, 12)


def lognormal(y: np.ndarray, centre: float, width: float = 0.5) -> np.ndarray:
    """Density in ``y`` of unit area."""
    return np.exp(-0.5 * (np.log(y / centre) / width) ** 2) / (y * width * np.sqrt(2.0 * np.pi))


@pytest.fixture(scope="module")
def table() -> LinealEnergyTable:
    y = np.geomspace(1e-3, 5e3, 3000)
    rows = {
        z: (ENERGIES, [(y, 7.0 * lognormal(y, z * z * 10.0 / e**0.7)) for e in ENERGIES])
        for z in (1, 2)
    }
    return LinealEnergyTable.from_densities(EDGES, rows, site="sphere, r = 0.3 um", source="test")


def test_a_density_becomes_shares_of_the_dose(table: LinealEnergyTable) -> None:
    """Shares sum to one whatever the norm of the density, and keep its mean."""
    share = table(PROTON, 10.0)
    assert share.shape == table.y.shape == (60,)
    assert share.sum() == pytest.approx(1.0, abs=1e-12)
    between = np.interp(np.log(10.0), np.log(ENERGIES), 10.0 / ENERGIES**0.7)
    assert share @ table.y == pytest.approx(between * np.exp(0.5**2 / 2), rel=0.01)


def test_isotopes_share_a_row_per_nucleon(table: LinealEnergyTable) -> None:
    np.testing.assert_allclose(table(DEUTERON, 10.0), table(PROTON, 10.0), atol=2e-3)
    with pytest.raises(ValueError, match="Z=6"):
        table(CARBON12, 10.0)
    with pytest.raises(ValueError, match="ends at"):
        table(PROTON, 300.0)


def test_means_over_the_spectrum_are_a_table_of_their_own(table: LinealEnergyTable) -> None:
    def saturated(y: np.ndarray) -> np.ndarray:
        return (1.0 - np.exp(-((y / 150.0) ** 2))) * 150.0**2 / y

    star = table.mean(saturated)
    for ion, eps in ((PROTON, 3.0), (ALPHA, 1.3)):
        assert star(ion, eps) == pytest.approx(table(ion, eps) @ saturated(table.y), rel=1e-12)


def test_the_scorer_has_a_channel_per_bin(table: LinealEnergyTable) -> None:
    scorer = LinealEnergySpectrum(table)
    channels, quantities = scorer.channels(), scorer.quantities()
    assert len(channels) == len(quantities) == 60
    point = TrackPoint(ALPHA, 2.0, 50.0, 0)
    np.testing.assert_array_equal([c.value(point) for c in channels], table(ALPHA, 2.0))
    assert [q.name for q in quantities] == list(scorer.names)
    assert "sphere, r = 0.3 um" in repr(scorer)


def test_the_file_returns_the_table(table: LinealEnergyTable, tmp_path: Path) -> None:
    path = tmp_path / "spectra.csv"
    write_lineal_energy(path, table)
    again = read_lineal_energy(path)
    np.testing.assert_array_equal(again.edges, table.edges)
    assert (again.site, again.source) == (table.site, table.source)
    for ion in (PROTON, ALPHA):
        for eps in (0.1, 7.7, 150.0):
            np.testing.assert_array_equal(again(ion, eps), table(ion, eps))


def _file(path: Path, rows: list[str], **head) -> Path:
    meta = {"quantity": "y", "unit": "keV/um", "edges": [1.0, 10.0, 100.0], **head}
    lines = [f"# pyradmc-spectra: {json.dumps(meta)}", "Z,energy_MeV_u,d1,d2", *rows]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_a_file_written_by_hand(tmp_path: Path) -> None:
    """Rows in any order, blank lines, and shares that sum to one within rounding."""
    path = _file(tmp_path / "a.csv", ["1,10,0.25,0.7501", "", "2,1,0,1", "1,1,0.5,0.5", "2,9,1,0"])
    got = read_lineal_energy(path)
    np.testing.assert_allclose(got(PROTON, 1.0), [0.5, 0.5], atol=1e-3)
    assert got(PROTON, 9.99).sum() == pytest.approx(1.0, abs=1e-12)


@pytest.mark.parametrize(
    "rows,head,message",
    [
        (["1,1,0.5,0.4", "1,2,0.5,0.5"], {}, "sum to"),
        (["1,1,0.5", "1,2,0.5,0.5"], {}, "line 3"),
        (["1,1,0.5,x", "1,2,0.5,0.5"], {}, "line 3"),
        (["1,1,-0.5,1.5", "1,2,0.5,0.5"], {}, "negative"),
        (["1,1,0.5,0.5", "1,1,0.5,0.5"], {}, "increase"),
        (["1,1,0.5,0.5", "1,2,0.5,0.5"], {"unit": "MeV/cm"}, "keV/um"),
        (["1,1,0.5,0.5", "1,2,0.5,0.5"], {"edges": [1.0, 5.0]}, "bins"),
        (["1,1,0.5,0.5", "1,2,0.5,0.5"], {"edges": [1.0, 5.0, 4.0]}, "edges"),
    ],
)
def test_damaged_files_are_refused(rows, head, message: str, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=message):
        read_lineal_energy(_file(tmp_path / "a.csv", rows, **head))


def test_a_file_of_another_kind_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "a.csv"
    path.write_text("Z,A,energy_MeV_u,alpha,beta\n1,1,10,0.1,0.05\n", encoding="utf-8")
    with pytest.raises(ValueError, match="pyradmc-spectra"):
        read_lineal_energy(path)


def test_a_density_that_leaves_the_bins_is_refused() -> None:
    """Dose outside the bins would be lost without a word."""
    y = np.geomspace(0.1, 1e4, 500)
    with pytest.raises(ValueError, match="outside the bins"):
        LinealEnergyTable.from_densities(EDGES, {1: ([1.0, 2.0], [(y, lognormal(y, 900.0))] * 2)})
