"""The opt-in source on a local Geant4 data folder (G4PARTICLEXS)."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from pyradmc.data.ions import DEUTERON, NEUTRON, PROTON, AnalyticIonData, Geant4IonData
from pyradmc.data.ions.geant4 import G4PARTICLEXS_ENV, read_particle_xs
from pyradmc.data.materials import MATERIALS, WATER

MB_IN_MM2 = 1.0e-25
AVOGADRO = 6.02214076e23


def write(folder: Path, name: str, energies: list[float], mb: list[float]) -> None:
    rows = [f"{e}  {s * MB_IN_MM2}" for e, s in zip(energies, mb, strict=True)]
    path = folder / name
    path.parent.mkdir(exist_ok=True)
    path.write_text("\n".join([f"{energies[0]} {energies[-1]} {len(rows)}", str(len(rows)), *rows]))


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    """A made-up data set for water, in the format of the real one."""
    grid = [1.0, 100.0, 300.0]
    write(tmp_path, "proton/inel8", grid, [0.0, 300.0, 200.0])
    write(tmp_path, "neutron/inel8", grid, [0.0, 310.0, 210.0])
    write(tmp_path, "neutron/el8", grid, [2000.0, 200.0, 100.0])
    write(tmp_path, "neutron/el1", grid, [4000.0, 70.0, 35.0])
    return tmp_path


def test_reads_the_format(folder: Path) -> None:
    energy, sigma = read_particle_xs(folder / "proton/inel8")
    np.testing.assert_array_equal(energy, [1.0, 100.0, 300.0])
    np.testing.assert_allclose(sigma, [0.0, 300.0e-27, 200.0e-27])


@pytest.mark.parametrize("text", ["", "1 2 3", "1 2 2\n2\n1 5", "1 2 2\n2\n2 5\n1 5"])
def test_refuses_a_damaged_file(tmp_path: Path, text: str) -> None:
    (tmp_path / "inel8").write_text(text)
    with pytest.raises(ValueError, match="inel8"):
        read_particle_xs(tmp_path / "inel8")


def test_replaces_the_channels_the_set_has_and_no_other(folder: Path) -> None:
    data, plain = Geant4IonData(folder), AnalyticIonData()
    oxygen = dict(MATERIALS[WATER].composition)[8] / 15.999 * AVOGADRO * 1.0e-27
    got, was = (d.nuclear_cross_sections(200.0, WATER, PROTON) for d in (data, plain))
    assert got.inelastic == pytest.approx(250.0 * oxygen, rel=1e-3)
    assert got[:2] == was[:2]
    neutron = data.nuclear_cross_sections(100.0 / NEUTRON.mass_ratio, WATER, NEUTRON)
    assert neutron.nucleus_elastic == pytest.approx(200.0 * oxygen, rel=1e-3)
    assert neutron.inelastic == pytest.approx(310.0 * oxygen, rel=1e-3)
    assert neutron.hydrogen_elastic > 0.0
    assert data.nuclear_cross_sections(100.0, WATER, DEUTERON) == (0.0, 0.0, 0.0)
    assert data.stopping_power(100.0, WATER, PROTON) == plain.stopping_power(100.0, WATER, PROTON)
    assert folder.name in data.provenance


def test_the_folder_is_found_or_asked_for(folder: Path, monkeypatch) -> None:
    monkeypatch.setenv(G4PARTICLEXS_ENV, str(folder))
    assert folder.name in Geant4IonData().provenance
    monkeypatch.delenv(G4PARTICLEXS_ENV)
    with pytest.raises(ValueError, match=G4PARTICLEXS_ENV):
        Geant4IonData()
    with pytest.raises(FileNotFoundError):
        Geant4IonData(folder / "nowhere")


@pytest.mark.skipif(G4PARTICLEXS_ENV not in os.environ, reason="needs an installed Geant4's data")
def test_the_real_set_is_near_the_fits() -> None:
    """The fits were made to another evaluation: a check of units, not of either."""
    data, plain = Geant4IonData(), AnalyticIonData()
    for ion in (PROTON, NEUTRON):
        for energy in (50.0, 100.0, 200.0):
            a, b = (d.nuclear_cross_sections(energy, WATER, ion) for d in (data, plain))
            np.testing.assert_allclose(a, b, rtol=0.15)
