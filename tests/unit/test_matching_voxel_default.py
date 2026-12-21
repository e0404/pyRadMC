"""The matching-voxel rule's ``"auto"`` default, resolved once per run.

Maintainer decision 2026-12-21 (docs/decisions.md, "The matching-voxel rule on by
default for clinical electrons"): an engine's ``matching_voxel_tolerance`` defaults
to ``"auto"``, which switches the rule on at
:data:`~pyradmc.transport.electron.AUTO_MATCHING_VOXEL_TOLERANCE` (0.05) when every
primary kind of the run is an electron or a positron, the source's maximum energy is
at or below :data:`pyradmc.HIGH_ENERGY_PHYSICS_THRESHOLD_MEV`, and there is no
nonzero magnetic field; otherwise it leaves the rule off (``None``). An explicit
``None`` or tolerance passes through unchanged. One pure function decides it
(:func:`~pyradmc.transport.electron.resolve_matching_voxel_tolerance`) and both
engines call it, so the reference resolves exactly as Warp does.
"""

from __future__ import annotations

import math

import pytest

from pyradmc import HIGH_ENERGY_PHYSICS_THRESHOLD_MEV
from pyradmc.physics_options import resolve_physics
from pyradmc.transport.electron import (
    AUTO_MATCHING_VOXEL_TOLERANCE,
    MATCHING_VOXEL_TOLERANCE,
    check_matching_voxel_tolerance,
    resolve_matching_voxel_tolerance,
)


def _resolve(requested, energy, kinds, field=False):
    return resolve_matching_voxel_tolerance(
        requested, max_energy_mev=energy, primary_kinds=kinds, field=field
    )


def test_the_default_is_auto_and_auto_uses_five_percent() -> None:
    assert MATCHING_VOXEL_TOLERANCE == "auto"
    assert AUTO_MATCHING_VOXEL_TOLERANCE == 0.05


def test_the_threshold_is_the_physics_threshold() -> None:
    """The decision names the 30 MeV threshold; the test pins that it is that constant."""
    assert HIGH_ENERGY_PHYSICS_THRESHOLD_MEV == 30.0


@pytest.mark.parametrize("energy", [0.5, 6.0, 20.0, HIGH_ENERGY_PHYSICS_THRESHOLD_MEV])
@pytest.mark.parametrize("kinds", [{"electron"}, {"positron"}, {"electron", "positron"}])
def test_auto_is_on_for_clinical_electrons_and_positrons_without_a_field(energy, kinds) -> None:
    tolerance, reason = _resolve("auto", energy, kinds)
    assert tolerance == AUTO_MATCHING_VOXEL_TOLERANCE
    assert "auto" in reason and "on" in reason


def test_auto_is_off_just_above_the_threshold() -> None:
    tolerance, reason = _resolve("auto", HIGH_ENERGY_PHYSICS_THRESHOLD_MEV + 1e-4, {"electron"})
    assert tolerance is None
    assert "above" in reason


@pytest.mark.parametrize("energy", [100.0, 200.0])
def test_auto_is_off_for_vhee(energy: float) -> None:
    assert _resolve("auto", energy, {"electron"})[0] is None


@pytest.mark.parametrize("energy", [1.25, 6.0, 18.0])
def test_auto_is_off_for_photons(energy: float) -> None:
    tolerance, reason = _resolve("auto", energy, {"photon"})
    assert tolerance is None
    assert "photon" in reason


@pytest.mark.parametrize("kinds", [{"photon", "electron"}, {"photon", "positron"}])
def test_auto_is_off_when_any_primary_is_a_photon(kinds) -> None:
    assert _resolve("auto", 6.0, kinds)[0] is None


def test_auto_is_off_in_a_nonzero_field() -> None:
    tolerance, reason = _resolve("auto", 6.0, {"electron"}, field=True)
    assert tolerance is None
    assert "field" in reason


def test_every_reason_for_off_is_named() -> None:
    _, reason = _resolve("auto", 200.0, {"photon", "electron"}, field=True)
    assert "photon" in reason and "above" in reason and "field" in reason


@pytest.mark.parametrize("requested", [None, 0.0, 0.02, 0.05, 0.1, 1.0])
@pytest.mark.parametrize(
    ("energy", "kinds", "field"),
    [
        (6.0, {"electron"}, False),
        (30.0, {"positron"}, False),
        (30.0001, {"electron"}, False),
        (200.0, {"electron"}, False),
        (6.0, {"photon"}, False),
        (6.0, {"photon", "electron"}, False),
        (6.0, {"electron"}, True),
    ],
)
def test_an_explicit_value_passes_through_unchanged(requested, energy, kinds, field) -> None:
    tolerance, reason = _resolve(requested, energy, kinds, field)
    assert tolerance is requested
    assert "explicit" in reason


def test_the_resolver_and_resolve_physics_split_runs_at_the_same_energy() -> None:
    """One energy test for every ``"auto"``: a run is clinical for both or for neither."""
    for energy in (29.9999, 30.0, 30.0001):
        high = resolve_physics(max_energy_mev=energy, primary_kinds={"electron"})
        clinical = high.bremsstrahlung == "thin-target"
        assert (_resolve("auto", energy, {"electron"})[0] is not None) == clinical


@pytest.mark.parametrize(
    ("energy", "kinds"),
    [(6.0, set()), (6.0, {"neutron"}), (0.0, {"electron"}), (math.nan, {"electron"})],
)
def test_auto_refuses_a_configuration_it_cannot_read(energy, kinds) -> None:
    with pytest.raises(ValueError):
        _resolve("auto", energy, kinds)


def test_auto_is_a_valid_request_and_no_other_string_is() -> None:
    check_matching_voxel_tolerance("auto")
    for bad in ("Auto", "on", "off", "none", "0.05", ""):
        with pytest.raises(ValueError, match="matching_voxel_tolerance"):
            check_matching_voxel_tolerance(bad)  # type: ignore[arg-type]


def test_the_resolver_refuses_an_invalid_request() -> None:
    with pytest.raises(ValueError, match="matching_voxel_tolerance"):
        _resolve(-0.1, 6.0, {"electron"})
    with pytest.raises(ValueError, match="matching_voxel_tolerance"):
        _resolve("on", 6.0, {"electron"})
