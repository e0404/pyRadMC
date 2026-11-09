"""DVH objective rows (pyRadPlan's MaxDVH / MinDVH): parsing, terms, host loss and gradient.

``python -m pytest test_dvh_objectives.py`` from ``studies/tg119``. A DVH row carries the
volume (percent) between the dose and the priority, in the order of pyRadPlan's
constructor (``MaxDVH(d, v_max, priority)``); the squared kinds keep their four fields.
"""

import json

import numpy as np
import pytest
from case import Case

from pyradmc.geometry.grid import VoxelGrid

EPS = 2.0**-53  # float64 unit roundoff

ROWS = (
    ("Target", "MinDVH", 60.0, 95.0, 5000.0),
    ("Target", "SquaredOverdosing", 63.0, 2000.0),
    ("Lungs", "MaxDVH", 20.0, 30.0, 300.0),
)


def _line_case(dose_count: int, spec) -> Case:
    """``dose_count`` voxels in a row, all of them in "Target" and in "Lungs"."""
    from case import objective_terms

    grid = VoxelGrid.uniform_water(shape=(dose_count, 1, 1), spacing=(1.0, 1.0, 1.0))
    mask = np.ones(grid.shape, dtype=bool)
    structures = {"Target": mask, "Lungs": mask.copy()}
    return Case(grid=grid, hu=np.zeros(grid.shape), structures=structures, iso=np.zeros(3),
                objectives=objective_terms(spec, structures))  # fmt: skip


def test_objective_terms_build_pyradplans_dvh_objects():
    """A five-field row is ``(structure, kind, dose, volume, priority)``: d, v_max / v_min."""
    from case import objective_terms
    from pyRadPlan.optimization.objectives import MaxDVH, MinDVH, SquaredOverdosing

    mask = np.array([True, False])
    terms = objective_terms(ROWS, {"Target": mask, "Lungs": ~mask})
    assert [name for name, _ in terms] == ["Target", "Target", "Lungs"]
    (_, low), (_, over), (_, high) = terms
    assert isinstance(low, MinDVH) and (low.d, low.v_min, low.priority) == (60.0, 95.0, 5000.0)
    assert isinstance(over, SquaredOverdosing) and (over.d_max, over.priority) == (63.0, 2000.0)
    assert isinstance(high, MaxDVH) and (high.d, high.v_max, high.priority) == (20.0, 30.0, 300.0)


@pytest.mark.parametrize(
    "row",
    [
        ("Target", "MaxDVH", 20.0, 300.0),  # no volume
        ("Target", "SquaredOverdosing", 63.0, 50.0, 2000.0),  # a volume it has no use for
        ("Target", "MeanDose", 20.0, 300.0),  # not a kind of the study
        ("Target", ["MaxDVH"], 20.0, 30.0, 300.0),  # a kind that is no name (a JSON list)
    ],
)
def test_objective_terms_refuse_malformed_rows(row):
    """A row with the wrong number of fields for its kind is an error, not a guess."""
    from case import objective_terms

    with pytest.raises(ValueError, match="objective row"):
        objective_terms((row,), {"Target": np.array([True])})


def test_a_tuned_file_with_dvh_rows_loads_and_compares_equal(tmp_path, monkeypatch):
    """A file mixing four- and five-field rows is the patient's set; a plan records it."""
    import case

    monkeypatch.setattr(case, "OBJECTIVE_DIR", tmp_path)
    (tmp_path / "1THA210.json").write_text(json.dumps({"objectives": [list(r) for r in ROWS]}))
    assert case.objective_spec("1THA210") == ROWS
    record = case.objective_record("1THA210")
    assert record == {"objective_spec": [list(r) for r in ROWS]}
    case.check_objective_spec(json.loads(json.dumps(record)), "1THA210")  # through JSON
    with pytest.raises(ValueError, match="objectives"):
        case.check_objective_spec({}, "1THA210")  # the class set is another


def test_target_overdose_priority_leaves_dvh_rows_alone():
    """``TG119_TARGET_OVERDOSE_PRIORITY`` changes the target overdose's priority only."""
    from case import synthrad_objectives

    changed = synthrad_objectives(9000.0, ROWS)
    assert changed[0] == ROWS[0] and changed[2] == ROWS[2]
    assert changed[1] == ("Target", "SquaredOverdosing", 63.0, 9000.0)
    assert synthrad_objectives(None, ROWS) == ROWS


def test_host_loss_and_gradient_by_hand():
    """The DVH objectives (matRad's) on five doses, against the hand computation.

    Doses 10..50 Gy. MaxDVH(25 Gy, 40 %): the 60 % quantile interpolates between 30 and
    40 at index 2.4, q = 34 Gy; only 30 Gy lies in [25, 34]: (30 - 25)^2 / 5 = 5, slope
    2 * 5 / 5 = 2. MinDVH(35 Gy, 60 %): the 40 % quantile at index 1.6, q = 26 Gy; only
    30 Gy lies in [26, 35]: 5 again, slope -2. Times the priorities 3 and 7.
    """
    spec = (("Lungs", "MaxDVH", 25.0, 40.0, 3.0), ("Target", "MinDVH", 35.0, 60.0, 7.0))
    case = _line_case(5, spec)
    dose = np.array([10.0, 20.0, 30.0, 40.0, 50.0]).reshape(5, 1, 1)
    loss, grad = case.objective(dose)
    assert loss == pytest.approx(3.0 * 5.0 + 7.0 * 5.0, rel=1e-14)
    np.testing.assert_allclose(grad.ravel(), [0.0, 0.0, 3.0 * 2.0 - 7.0 * 2.0, 0.0, 0.0],
                               rtol=1e-14, atol=0.0)  # fmt: skip


def test_host_gradient_is_the_objectives_derivative():
    """Central differences of ``Case.objective`` at a generic point reproduce its gradient.

    At distinct doses none of which sits on a reference or a neighbour's rank, the penalized
    set is fixed by the ranks within the step, so each term is a quadratic in each dose and
    the central difference is exact up to rounding (``~ eps |f| / h``).
    """
    spec = (("Lungs", "MaxDVH", 25.0, 40.0, 3.0), ("Target", "MinDVH", 35.0, 60.0, 7.0),
            ("Target", "SquaredOverdosing", 45.0, 2.0))  # fmt: skip
    n = 200
    case = _line_case(n, spec)
    dose = np.random.default_rng(3).uniform(0.0, 60.0, (n, 1, 1))
    loss, grad = case.objective(dose)
    assert np.count_nonzero(grad) > 20
    h = 1e-4
    numeric = np.empty(n)
    for i in range(n):
        up, down = dose.copy(), dose.copy()
        up.flat[i] += h
        down.flat[i] -= h
        numeric[i] = (case.objective(up)[0] - case.objective(down)[0]) / (2.0 * h)
    np.testing.assert_allclose(numeric, grad.ravel(), rtol=0.0, atol=1e3 * EPS * loss / h)
