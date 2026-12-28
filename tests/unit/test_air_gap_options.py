"""The ``air_gap`` process: how a particle crosses the air outside the grid.

Its model depends on two things the energy rule of the other processes does not
see: whether the engine has an :class:`~pyradmc.geometry.air_gap.AirGap` at all
(world data, AGENTS.md 2.10), and whether the run is a forward ``run`` or a
``run_dij``. Without an air gap the only model is ``"vacuum"``, today's
behaviour; ``"auto"`` resolves to it and naming another model is an error. With
one, ``"auto"`` takes the row's per-entry choice: the transported crossing for a
forward ``run`` and the analytic one for a ``run_dij`` (the maintainer's split).
"""

from __future__ import annotations

import pytest

from pyradmc.physics_options import (
    CLINICAL_PHYSICS,
    PHYSICS_MODELS,
    PhysicsOptions,
    ResolvedPhysics,
    resolve_physics,
)


def _resolve(physics="auto", *, world=(), entry="run", energy=150.0):
    return resolve_physics(
        physics, max_energy_mev=energy, primary_kinds=("electron",), world=world, entry=entry
    )


class TestRegistration:
    def test_models(self) -> None:
        row = PHYSICS_MODELS["air_gap"]
        assert row.models[0] == "vacuum"
        assert row.models == ("vacuum", "analytic", "transport")
        assert row.world_absent == "vacuum"

    def test_auto_rule(self) -> None:
        """Transported for a forward run at any energy, analytic for a Dij."""
        row = PHYSICS_MODELS["air_gap"]
        assert row.auto_clinical == "transport"
        assert row.auto_high_energy == "transport"
        assert row.auto_dij == "analytic"

    def test_default_resolution_is_vacuum(self) -> None:
        assert CLINICAL_PHYSICS.air_gap == "vacuum"
        assert ResolvedPhysics("thin-target", "uniform-split", "moller-at-rest").air_gap == "vacuum"

    def test_summary_names_the_air_gap(self) -> None:
        assert "air_gap=vacuum" in CLINICAL_PHYSICS.summary()

    def test_unknown_model_raises(self) -> None:
        with pytest.raises(ValueError, match="air_gap"):
            PhysicsOptions(air_gap="ballistic")


class TestWithoutAnAirGap:
    @pytest.mark.parametrize("entry", ["run", "dij"])
    def test_auto_is_vacuum(self, entry: str) -> None:
        assert _resolve(entry=entry).air_gap == "vacuum"

    @pytest.mark.parametrize("model", ["analytic", "transport"])
    def test_naming_a_model_that_needs_air_raises(self, model: str) -> None:
        with pytest.raises(ValueError, match="AirGap"):
            _resolve(PhysicsOptions(air_gap=model))

    def test_other_processes_are_unaffected(self) -> None:
        plain = resolve_physics("auto", max_energy_mev=150.0, primary_kinds=("electron",))
        assert plain == _resolve()


class TestWithAnAirGap:
    @pytest.mark.parametrize("entry", ["run", "dij"])
    def test_auto_takes_the_row(self, entry: str) -> None:
        row = PHYSICS_MODELS["air_gap"]
        expected = row.auto_dij if entry == "dij" else row.auto_clinical
        assert _resolve(world=("air_gap",), entry=entry).air_gap == expected

    @pytest.mark.parametrize("energy", [6.0, 150.0])
    def test_auto_does_not_depend_on_energy(self, energy: float) -> None:
        assert _resolve(world=("air_gap",), energy=energy).air_gap == "transport"
        assert _resolve(world=("air_gap",), energy=energy, entry="dij").air_gap == "analytic"

    @pytest.mark.parametrize("model", ["analytic", "transport"])
    @pytest.mark.parametrize("entry", ["run", "dij"])
    def test_explicit_model_wins_at_either_entry(self, model: str, entry: str) -> None:
        resolved = _resolve(PhysicsOptions(air_gap=model), world=("air_gap",), entry=entry)
        assert resolved.air_gap == model

    def test_explicit_vacuum_is_allowed(self) -> None:
        """Ignoring the air is an explicit, user-owned choice."""
        resolved = _resolve(PhysicsOptions(air_gap="vacuum"), world=("air_gap",))
        assert resolved.air_gap == "vacuum"
        assert "air_gap=vacuum set explicitly" in resolved.reason

    def test_the_reason_names_the_entry_point(self) -> None:
        assert "Dij" in _resolve(world=("air_gap",), entry="dij").reason


class TestArguments:
    def test_unknown_entry_raises(self) -> None:
        with pytest.raises(ValueError, match="entry"):
            _resolve(entry="plan")

    def test_unknown_world_raises(self) -> None:
        with pytest.raises(ValueError, match="world"):
            _resolve(world=("magnetic_field",))
