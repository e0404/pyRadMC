"""The abstract's per-patient figure (``python -m pytest studies/tg119``)."""

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")  # no display: Tk fails on machines without a usable Tcl


def _case():
    """Return a 12 x 10 x 6 water box: a target, lungs on both sides, cord and heart behind."""
    from case import Case

    from pyradmc.geometry.grid import VoxelGrid

    grid = VoxelGrid.uniform_water(shape=(12, 10, 6), spacing=(1.0, 1.0, 1.0))
    blank = np.zeros(grid.shape, dtype=bool)
    target, lungs, cord, heart = blank.copy(), blank.copy(), blank.copy(), blank.copy()
    target[5:8, 4:7, 2:5] = True
    lungs[1:5, 2:8, :], lungs[8:11, 2:8, :] = True, True
    cord[6, 8, :] = True
    heart[5:8, 1:3, 1:5] = True
    body = np.ones(grid.shape, dtype=bool)
    structures = {"Target": target, "Lungs": lungs, "SpinalCord": cord, "Heart": heart,
                  "BODY": body & ~(target | lungs | cord | heart)}  # fmt: skip
    whole = {"Lungs": lungs, "SpinalCord": cord, "Heart": heart}
    return Case(grid=grid, hu=np.zeros(grid.shape), structures=structures, objectives=[],
                iso=np.array([6.5, 5.5, 3.5]), target="Target", core="Lungs",
                prescription=60.0, whole=whole)  # fmt: skip


def test_the_figure_draws_every_plan_and_skips_missing_organs(tmp_path):
    """Five plans, the oesophagus absent: slices and DVHs render to the named file."""
    from abstract_figures import draw

    case = _case()
    rng = np.random.default_rng(3)
    base = np.where(case.structures["Target"], 60.0, 10.0)
    doses = {key: base * rng.uniform(0.95, 1.1, base.shape)
             for key in ("matrad", "mc0", "b0", "mc15", "b15")}  # fmt: skip
    out = tmp_path / "abstract_figure.png"
    organs = draw(case, doses, "test patient", out)
    assert out.stat().st_size > 10_000
    assert organs == ["Target", "Lungs", "Heart", "SpinalCord"]


def test_isodoses_hold_50_80_100_and_the_targets_hot_limit():
    """Percent of the prescription, ascending: the target's 66 Gy limit is 110 % of 60 Gy."""
    from abstract_figures import isodose_levels

    assert isodose_levels(60.0) == pytest.approx([50.0, 80.0, 100.0, 110.0])


def test_the_prescription_sits_at_ninety_percent_of_the_colour_scale():
    """The same window for every plan: 60 Gy at 90 % of the map, so hot spots read alike."""
    from abstract_figures import colour_window

    low, top = colour_window(60.0)
    assert low == pytest.approx(0.0)
    assert 60.0 / top == pytest.approx(0.9)


def test_missing_plans_are_left_out(tmp_path):
    """Only the plans given are drawn; the stored plan alone still makes a figure."""
    from abstract_figures import draw

    case = _case()
    dose = np.where(case.structures["Target"], 60.0, 10.0)
    out = tmp_path / "only_matrad.png"
    draw(case, {"matrad": dose}, "test patient", out)
    assert out.exists()
