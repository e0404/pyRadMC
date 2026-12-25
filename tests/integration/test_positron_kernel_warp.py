"""Positrons in an electron-kernel launch of their own, under ``"bhabha-in-flight"``.

The model's positron code cost every electron run time while both sat in one kernel
(``docs/decisions.md``, "Positrons in a kernel of their own"). The split is
scheduling only: a history is a function of its particle and its random stream, and
the tallies are integer sums, so the two launches must give the bits of the one
kernel that carries both, on the same target (AGENTS.md 2.3 forbids asserting that
*across* targets, which nothing here does).

That holds for the arithmetic as written. The compiler is free to contract it
differently in every kernel it builds (``fast_math``, fused multiply-adds), which on
CUDA moves the last bits of a few deposits, so the comparisons of *different* kernels
build theirs without either (``exact``) and may then demand every bit.
"""

from __future__ import annotations

import numpy as np
import pytest

from pyradmc import PhysicsOptions
from pyradmc.data.analytic import AnalyticCrossSections
from pyradmc.geometry.field import MagneticField
from pyradmc.geometry.grid import VoxelGrid
from pyradmc.geometry.source import PencilBeamSource
from tests.conftest import SEED
from tests.integration.test_positron_in_flight_warp import (
    AT_REST,
    DEVICES,
    IN_FLIGHT,
    MODEL_ALONE,
    SIMPLE,
    _beam,
    _beamlets,
    _closes,
    _phantom,
    _PositronPencil,
)

wp = pytest.importorskip("warp", reason="warp-lang optional dependency not installed")

pytestmark = pytest.mark.warp


@pytest.fixture(params=DEVICES)
def device(request: pytest.FixtureRequest) -> str:
    if request.param.startswith("cuda") and not wp.is_cuda_available():
        pytest.skip("no CUDA device")
    return str(request.param)


def _engine(device: str, grid: VoxelGrid | None = None, **kwargs):  # type: ignore[no-untyped-def]
    from pyradmc.backends.warp.engine import WarpEngine

    grid = _phantom() if grid is None else grid
    return WarpEngine(
        grid=grid,
        cross_sections=AnalyticCrossSections(geometry_densities=grid.max_density_by_material()),
        device=device,
        **kwargs,
    )


@pytest.fixture
def exact(monkeypatch: pytest.MonkeyPatch) -> None:
    """Build this test's electron kernels without fast math and without fused operations."""
    from pyradmc.backends.warp import kernels

    monkeypatch.setattr(kernels, "_ELECTRON_KERNELS", {})
    monkeypatch.setattr(
        kernels, "_MODULE_OPTIONS", kernels._MODULE_OPTIONS | {"fast_math": False, "fuse_fp": False}
    )
    built = kernels.make_electron_kernel(
        kernels.BREMS_THIN_TARGET, kernels.POSITRON_BHABHA_IN_FLIGHT
    )
    assert built.module.options["fuse_fp"] is False
    assert built.module.options["fast_math"] is False


@pytest.fixture
def one_kernel(monkeypatch: pytest.MonkeyPatch):  # type: ignore[no-untyped-def]
    """Return a context in which both charges run in the one kernel, as before."""
    from pyradmc.backends.warp import kernels

    def merged(run):  # type: ignore[no-untyped-def]
        with monkeypatch.context() as patch:
            patch.setattr(kernels, "splits_positrons", lambda positron_model: False)
            return run()

    return merged


def _same_bits(split, merged) -> None:  # type: ignore[no-untyped-def]
    assert split.dose.max() > 0.0
    np.testing.assert_array_equal(split.dose, merged.dose)
    np.testing.assert_array_equal(split.dose_sigma, merged.dose_sigma)
    assert split.energy_deposited == merged.energy_deposited
    assert split.energy_escaped == merged.energy_escaped
    _closes(split)


CASES = {
    "plain": ({}, {}),
    "field": ({"magnetic_field": MagneticField.uniform((1.5, 0.0, 0.0))}, {}),
    "matching voxels": ({}, {"matching_voxel_tolerance": 0.05}),
    "dose to water": ({}, {"scoring_mode": "dose_to_water"}),
    "lanes": ({}, {"concurrent_batches": 2}),
    "every detailed model": (
        {},
        {"physics": PhysicsOptions("bethe-heitler", "bethe-heitler", "bhabha-in-flight")},
    ),
}


@pytest.mark.usefixtures("exact")
@pytest.mark.parametrize(
    ("primaries", "case"),
    [*(("photon", case) for case in CASES), ("positron", "plain"), ("positron", "field")],
)
def test_two_launches_give_the_one_kernels_bits(
    device: str,
    primaries: str,
    case: str,
    one_kernel,  # type: ignore[no-untyped-def]
) -> None:
    engine_options, run_options = CASES[case]
    source = _beam() if primaries == "photon" else _PositronPencil()
    kwargs = {"n_histories": 8_000, "n_batches": 4, "seed": SEED, "physics": IN_FLIGHT}
    kwargs |= run_options

    def run():  # type: ignore[no-untyped-def]
        return _engine(device, **engine_options).run(source, **kwargs)

    _same_bits(run(), one_kernel(run))


@pytest.mark.parametrize("drain_rounds", [0, 1, 3])
def test_every_drain_schedule_gives_the_same_bits(device: str, drain_rounds: int) -> None:
    """Host-sized and blind launches size the positron launch differently."""
    kwargs = dict(n_histories=8_000, n_batches=4, seed=SEED, physics=IN_FLIGHT)
    default = _engine(device).run(_PositronPencil(), **kwargs)
    scheduled = _engine(device, drain_rounds=drain_rounds).run(_PositronPencil(), **kwargs)
    _same_bits(scheduled, default)


@pytest.mark.usefixtures("exact")
def test_a_dij_keeps_its_bits(device: str, one_kernel) -> None:  # type: ignore[no-untyped-def]
    def run():  # type: ignore[no-untyped-def]
        return _engine(device).run_dij(
            _beamlets(), n_histories_per_beamlet=4_000, n_batches=4, seed=SEED, physics=IN_FLIGHT
        )

    split, merged = run(), one_kernel(run)
    assert split.dose_csc().nnz > 0
    assert (split.dose_csc() != merged.dose_csc()).nnz == 0
    assert (split.sigma_csc() != merged.sigma_csc()).nnz == 0
    _closes(split)


@pytest.mark.usefixtures("exact")
def test_a_run_without_positrons_is_the_electron_kernels(device: str) -> None:
    """Every positron launch is empty here: 1 MeV photons are below the pair threshold."""
    beam = PencilBeamSource(energy=1.0, position=(4.0, 4.0, -1.0), direction=(0, 0, 1.0))
    kwargs = dict(n_histories=8_000, n_batches=4, seed=SEED)
    own = _engine(device).run(beam, **kwargs, physics=IN_FLIGHT)
    simple = _engine(device).run(beam, **kwargs, physics=AT_REST)
    assert own.dose.max() > 0.0
    np.testing.assert_array_equal(own.dose, simple.dose)


class TestSelection:
    def test_only_the_in_flight_model_splits(self) -> None:
        from pyradmc.backends.warp import kernels

        assert kernels.splits_positrons(kernels.POSITRON_BHABHA_IN_FLIGHT)
        assert not kernels.splits_positrons(kernels.POSITRON_MOLLER_AT_REST)

        engine = _engine("cpu")
        for physics, split in ((SIMPLE, False), (MODEL_ALONE, True)):
            tab = engine._upload_tables(18.0, 0.05, 0.2, "cpu", physics=physics)
            _, electron, positron = engine._kernels_for(tab, "cpu", -1.0)
            codes = (int(tab.brems_model), int(tab.positron_model))
            if split:
                assert electron is kernels.make_electron_kernel(
                    *codes, leptons=kernels.LEPTONS_ELECTRONS
                )
                assert positron is kernels.make_electron_kernel(
                    *codes, leptons=kernels.LEPTONS_POSITRONS
                )
                assert electron.module is not positron.module
            else:
                assert electron is kernels.electron_kernel
                assert positron is None

    def test_an_unknown_selection_has_no_kernel(self) -> None:
        from pyradmc.backends.warp import kernels

        with pytest.raises(ValueError, match="no electron kernel for lepton selection"):
            kernels.make_electron_kernel(kernels.BREMS_THIN_TARGET, leptons=99)
