"""The engines resolve ``matching_voxel_tolerance="auto"`` once per run, alike.

Maintainer decision 2026-12-21 (docs/decisions.md, "The matching-voxel rule on by
default for clinical electrons"): the engines' default is ``"auto"``, which
:func:`~pyradmc.transport.electron.resolve_matching_voxel_tolerance` turns into 0.05
for a run of electron or positron primaries at or below 30 MeV without a nonzero
field, and into ``None`` for every other run. These tests pin the engines' side:

- the default run *is* the run with the resolved value: bit-identical dose, sigma and
  energy books to the explicit value on one target and seed (the reference, Warp CPU
  and, where present, CUDA; never across targets, AGENTS.md 2.3);
- the provenance records the resolved value, never ``"auto"``, and why;
- the reference and Warp resolve every configuration the same way, ``run`` and
  ``run_dij`` (and ``run_dij_device``) alike;
- ``"auto"`` is accepted and any other string refused, before transport.
"""

from __future__ import annotations

import numpy as np
import pytest

from pyradmc.backends.ref.engine import ReferenceEngine
from pyradmc.data.analytic import AnalyticCrossSections
from pyradmc.geometry.electron_spot import EmittanceElectronSpotBeamletSource
from pyradmc.geometry.field import MagneticField
from pyradmc.geometry.grid import VoxelGrid
from pyradmc.geometry.source import PencilBeamSource
from pyradmc.rng.host import HostRNG
from tests.conftest import SEED

# A 2.5 mm water lattice with the pencil on a voxel corner: the configuration where
# the rule moves the dose most (docs/decisions.md, "Cut-chord residual at clinical
# energies"), so the bit-identity below could not hold by accident of the geometry.
SPACING = 0.25
SHAPE = (12, 12, 16)
CORNER = (0.5 * SHAPE[0] * SPACING, 0.5 * SHAPE[1] * SPACING, -1.0e-4)


def _grid() -> VoxelGrid:
    return VoxelGrid.uniform_water(shape=SHAPE, spacing=(SPACING, SPACING, SPACING))


def _xs(grid: VoxelGrid) -> AnalyticCrossSections:
    return AnalyticCrossSections(geometry_densities=grid.max_density_by_material())


def _pencil(energy: float) -> PencilBeamSource:
    return PencilBeamSource(energy=energy, position=CORNER, direction=(0.0, 0.0, 1.0))


def _reference(field: MagneticField | None = None) -> ReferenceEngine:
    grid = _grid()
    return ReferenceEngine(grid=grid, cross_sections=_xs(grid), rng=HostRNG(), magnetic_field=field)


def _warp(device: str, field: MagneticField | None = None):
    wp = pytest.importorskip("warp", reason="warp-lang optional dependency not installed")
    if device.startswith("cuda") and not wp.is_cuda_available():
        pytest.skip("no CUDA device")
    from pyradmc.backends.warp.engine import WarpEngine

    grid = _grid()
    return WarpEngine(grid=grid, cross_sections=_xs(grid), device=device, magnetic_field=field)


ENGINES = [
    pytest.param("reference", id="reference"),
    pytest.param("cpu", marks=pytest.mark.warp, id="warp-cpu"),
    pytest.param("cuda:0", marks=[pytest.mark.warp, pytest.mark.gpu], id="warp-cuda"),
]
HISTORIES = {"reference": 60}  # Warp: the default below


def _engine(which: str, field: MagneticField | None = None):
    return _reference(field) if which == "reference" else _warp(which, field)


def _run(engine, which: str, source, primary_kind: str, **kw):
    n = HISTORIES.get(which, 4_000)
    return engine.run(
        source, n_histories=n, n_batches=4, seed=SEED, primary_kind=primary_kind, **kw
    )


def _assert_bit_identical(a, b) -> None:
    np.testing.assert_array_equal(a.dose, b.dose)
    np.testing.assert_array_equal(a.dose_sigma, b.dose_sigma)
    assert a.energy_emitted == b.energy_emitted
    assert a.energy_deposited == b.energy_deposited
    assert a.energy_escaped == b.energy_escaped


@pytest.mark.parametrize("which", ENGINES)
def test_a_default_clinical_electron_run_is_the_run_at_five_percent(which: str) -> None:
    engine = _engine(which)
    default = _run(engine, which, _pencil(6.0), "electron")
    explicit = _run(engine, which, _pencil(6.0), "electron", matching_voxel_tolerance=0.05)
    assert default.provenance.matching_voxel_tolerance == 0.05
    assert default.provenance.matching_voxel_reason.startswith("auto: rule on")
    assert explicit.provenance.matching_voxel_reason == "set explicitly"
    _assert_bit_identical(default, explicit)
    # Power: the rule moves this dose, so the identity above is not vacuous.
    off = _run(engine, which, _pencil(6.0), "electron", matching_voxel_tolerance=None)
    assert not np.array_equal(default.dose, off.dose)


@pytest.mark.parametrize("which", ENGINES)
def test_a_default_photon_run_is_the_run_with_the_rule_off(which: str) -> None:
    engine = _engine(which)
    default = _run(engine, which, _pencil(6.0), "photon")
    explicit = _run(engine, which, _pencil(6.0), "photon", matching_voxel_tolerance=None)
    assert default.provenance.matching_voxel_tolerance is None
    assert "photon" in default.provenance.matching_voxel_reason
    _assert_bit_identical(default, explicit)


@pytest.mark.parametrize("which", ENGINES)
@pytest.mark.parametrize(
    ("energy", "kind", "field", "expected", "word"),
    [
        (6.0, "electron", None, 0.05, "on"),
        (30.0, "electron", None, 0.05, "on"),
        (30.0001, "electron", None, None, "above"),
        (6.0, "photon", None, None, "photon"),
        (6.0, "electron", (0.0, 1.5, 0.0), None, "field"),
        (6.0, "electron", (0.0, 0.0, 0.0), 0.05, "on"),
    ],
)
def test_both_engines_resolve_auto_alike(which, energy, kind, field, expected, word) -> None:
    """A zero field is the field-free world here as everywhere (no field kernel)."""
    b = None if field is None else MagneticField.uniform(field)
    engine = _engine(which, b)
    result = engine.run(_pencil(energy), n_histories=4, n_batches=2, seed=SEED, primary_kind=kind)
    assert result.provenance.matching_voxel_tolerance == expected
    assert word in result.provenance.matching_voxel_reason
    assert f"match_tol={expected}" in result.provenance.summary()


def _spots(energy: float) -> EmittanceElectronSpotBeamletSource:
    centers = ((1.25, 1.5, -1.0e-4), (1.75, 1.5, -1.0e-4))
    return EmittanceElectronSpotBeamletSource(
        energies=energy,
        centers=centers,
        sigma_u=0.1,
        sigma_v=0.1,
        divergence_u=0.01,
        divergence_v=0.01,
    )


@pytest.mark.parametrize("which", ENGINES)
def test_a_default_clinical_electron_dij_is_the_dij_at_five_percent(which: str) -> None:
    engine = _engine(which)
    n = 40 if which == "reference" else 2_000

    def dij(**kw):
        return engine.run_dij(_spots(6.0), n_histories_per_beamlet=n, n_batches=4, seed=SEED, **kw)

    default, explicit = dij(), dij(matching_voxel_tolerance=0.05)
    assert default.provenance.matching_voxel_tolerance == 0.05
    assert default.provenance.matching_voxel_reason.startswith("auto: rule on")
    np.testing.assert_array_equal(default.dose_csc().toarray(), explicit.dose_csc().toarray())
    np.testing.assert_array_equal(default.sigma_csc().toarray(), explicit.sigma_csc().toarray())
    if which != "reference":
        device = engine.run_dij_device(
            _spots(6.0), n_histories_per_beamlet=n, n_batches=4, seed=SEED
        )
        assert device.provenance.matching_voxel_tolerance == 0.05
        np.testing.assert_array_equal(
            device.to_host().dose_csc().toarray(), explicit.dose_csc().toarray()
        )


@pytest.mark.parametrize("which", ENGINES)
def test_a_default_vhee_dij_leaves_the_rule_off(which: str) -> None:
    engine = _engine(which)
    result = engine.run_dij(_spots(100.0), n_histories_per_beamlet=4, n_batches=2, seed=SEED)
    assert result.provenance.matching_voxel_tolerance is None
    assert "above" in result.provenance.matching_voxel_reason


@pytest.mark.parametrize("which", ENGINES)
@pytest.mark.parametrize("bad", ["on", "Auto", "0.05"])
def test_any_other_string_is_refused(which: str, bad: str) -> None:
    engine = _engine(which)
    with pytest.raises(ValueError, match="matching_voxel_tolerance"):
        engine.run(
            _pencil(6.0),
            n_histories=4,
            n_batches=2,
            seed=SEED,
            primary_kind="electron",
            matching_voxel_tolerance=bad,
        )
    with pytest.raises(ValueError, match="matching_voxel_tolerance"):
        engine.run_dij(
            _spots(6.0),
            n_histories_per_beamlet=4,
            n_batches=2,
            seed=SEED,
            matching_voxel_tolerance=bad,
        )
