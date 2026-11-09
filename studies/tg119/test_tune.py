"""The objective-tuning loop's helpers (``python -m pytest studies/tg119``)."""

import numpy as np
import pytest
import scipy.sparse as sp


def test_the_dij_is_built_once_per_setting(tmp_path):
    """Same settings: the cached Dij comes back; changed settings: it is rebuilt."""
    from tune import cached_dij

    built = []

    def build():
        built.append(1)
        return sp.csc_matrix(np.arange(6.0, dtype=np.float32).reshape(3, 2))

    path = tmp_path / "tune_dij.npz"
    key = {"angles": [4.0, 12.0], "histories": 20000, "field": [10.0, 8.5]}
    first = cached_dij(path, key, build)
    again = cached_dij(path, dict(key), build)
    assert len(built) == 1
    np.testing.assert_array_equal(first.toarray(), again.toarray())
    assert again.dtype == np.float32
    cached_dij(path, {**key, "histories": 40000}, build)
    assert len(built) == 2


def test_term_losses_add_up_to_the_objective():
    """Each row's priority-weighted share, in the case's own order, sums to its loss."""
    from case import Case, objective_terms
    from tune import term_losses

    from pyradmc.geometry.grid import VoxelGrid

    grid = VoxelGrid.uniform_water(shape=(4, 1, 1), spacing=(1.0, 1.0, 1.0))
    target = np.array([True, True, False, False]).reshape(4, 1, 1)
    spec = (("Target", "SquaredUnderdosing", 60.0, 100.0), ("Lungs", "SquaredOverdosing", 5.0, 3.0))
    structures = {"Target": target, "Lungs": ~target}
    case = Case(grid=grid, hu=np.zeros(grid.shape), structures=structures, iso=np.zeros(3),
                objectives=objective_terms(spec, structures))  # fmt: skip
    dose = np.array([55.0, 61.0, 7.0, 2.0]).reshape(4, 1, 1)
    terms = term_losses(case, dose)
    assert [(s, kind) for s, kind, _ in terms] == [(r[0], r[1]) for r in spec]
    assert sum(v for _, _, v in terms) == pytest.approx(case.objective(dose)[0])
    assert all(v > 0.0 for _, _, v in terms)


def test_a_candidate_file_reads_as_objective_rows(tmp_path):
    """The candidate has the objective files' format; a malformed row is refused."""
    import json

    from tune import read_candidate

    path = tmp_path / "candidate.json"
    path.write_text(json.dumps({"objectives": [["Target", "SquaredUnderdosing", 60, 5000]]}))
    assert read_candidate(path) == (("Target", "SquaredUnderdosing", 60.0, 5000.0),)
    path.write_text(json.dumps({"objectives": [["Target", "Mean", 60, 5000]]}))
    with pytest.raises(ValueError, match="kind"):
        read_candidate(path)


def test_a_candidate_file_takes_dvh_rows(tmp_path):
    """A DVH row has five fields, the volume (%) before the priority; its kind decides."""
    import json

    from tune import read_candidate

    path = tmp_path / "candidate.json"
    rows = [["Target", "MinDVH", 60, 95, 5000], ["Target", "SquaredOverdosing", 63, 2000],
            ["Lungs", "MaxDVH", 20, 30.5, 300]]  # fmt: skip
    path.write_text(json.dumps({"objectives": rows}))
    assert read_candidate(path) == (("Target", "MinDVH", 60.0, 95.0, 5000.0),
                                    ("Target", "SquaredOverdosing", 63.0, 2000.0),
                                    ("Lungs", "MaxDVH", 20.0, 30.5, 300.0))  # fmt: skip
    for bad in (["Lungs", "MaxDVH", 20, 300], ["Target", "SquaredOverdosing", 63, 5, 2000],
                ["Lungs", "MaxDVH", 20, 130, 300], ["Lungs", "MinDVH", 20, -1, 300]):  # fmt: skip
        path.write_text(json.dumps({"objectives": [bad]}))
        with pytest.raises(ValueError, match="objective row"):
            read_candidate(path)


def test_term_lines_name_each_rows_parameters():
    """The share table prints a DVH row's volume next to its dose."""
    from tune import row_label

    assert row_label(("Target", "SquaredOverdosing", 63.0, 2000.0)) == " 63.0 Gy         x    2000"
    assert row_label(("Lungs", "MaxDVH", 20.0, 30.0, 300.0)) == " 20.0 Gy  30.0 % x     300"


def test_dvh_curves_fall_from_the_whole_organ_to_none():
    """Cumulative: 100 % at 0 Gy, the hottest voxel's share just below its dose, 0 % above."""
    from tune import dvh

    doses, volume = dvh(np.array([10.0, 20.0, 30.0, 40.0]), np.linspace(0.0, 50.0, 6))
    np.testing.assert_allclose(volume, [100.0, 100.0, 75.0, 50.0, 25.0, 0.0])
    assert doses[0] == 0.0


def test_the_beamlet_dij_is_scaled_without_a_second_copy():
    """The engine's nonzeros become the matrix's, scaled in place: one array, not two.

    A second float64 copy of every nonzero (2.4 GiB on 1THA232's tuning Dij) failed to
    allocate once on a 64 GB host.
    """
    from types import SimpleNamespace

    import fmo

    dose = np.array([1.0, 2.0, 3.0])
    run = SimpleNamespace(dose=dose, indices=np.array([0, 1, 1]), indptr=np.array([0, 1, 3]),
                          n_voxels=2, n_beamlets=2)  # fmt: skip
    engine = SimpleNamespace(run_dij=lambda *a, **k: run)
    unit = fmo.BIXEL * (fmo.LEAF_EDGES[1] - fmo.LEAF_EDGES[0]) / fmo.TO_MID * fmo.DOSE_UNIT
    dij, _ = fmo.beamlet_dij(engine, None, 10, seed=1)
    assert np.shares_memory(dij.data, dose)
    np.testing.assert_array_equal(dij.toarray(), [[unit, 0.0], [0.0, 5.0 * unit]])
