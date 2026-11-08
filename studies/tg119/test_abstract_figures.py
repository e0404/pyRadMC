"""The abstract's per-patient figures (``python -m pytest studies/tg119``)."""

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


def _plans(case, keys):
    """Return noisy doses and a full arc of 5-row openings (isocentre cm) for ``keys``.

    The 1.5 T plans have the turned head's 0.72 cm rows, as option C's do.
    """
    rng = np.random.default_rng(3)
    base = np.where(case.structures["Target"], 60.0, 10.0)
    angles = np.arange(2.0, 360.0, 4.0)
    rows = np.stack([np.full((len(angles), 5), -1.0), np.full((len(angles), 5), 1.5)], axis=-1)
    doses = {key: base * rng.uniform(0.95, 1.1, base.shape) for key in keys}
    return doses, {key: (angles, rows * rng.uniform(0.5, 1.0, rows.shape),
                         0.72 if key.endswith("15") else 0.5) for key in keys}  # fmt: skip


def test_every_panel_is_written_and_the_line_plots_are_vector(tmp_path):
    """Four plans: an overview, a slice per plan, and per field a DVH and two aperture plots."""
    from abstract_figures import draw

    case = _case()
    doses, apertures = _plans(case, ("mc0", "b0", "mc15", "b15"))
    files = draw(case, doses, apertures, "test patient", tmp_path / "abstract_figure.png")
    names = {path.name for path in files}
    slices = {f"slice_{key}.{form}" for key in doses for form in ("pdf", "png")}
    lines = {f"{kind}_{field}.{form}" for kind in ("dvh", "area", "leaf")
             for field in ("0T", "1.5T") for form in ("pdf", "svg")}  # fmt: skip
    assert names == {"abstract_figure.png", "abstract_figure.pdf"} | slices | lines
    assert all(path.stat().st_size > 5_000 for path in files)
    for path in files:
        if path.suffix == ".svg":
            text = path.read_text(encoding="utf-8")
            assert "<path" in text and "<image" not in text, path.name  # vector, no bitmap


def test_missing_plans_are_left_out(tmp_path):
    """Only the plans given are drawn: no 1.5 T plan, no 1.5 T panels."""
    from abstract_figures import draw

    case = _case()
    doses, apertures = _plans(case, ("mc0",))
    names = {path.name for path in draw(case, doses, apertures, "test", tmp_path / "a.png")}
    assert "slice_mc0.pdf" in names and "dvh_0T.svg" in names and "leaf_0T.svg" in names
    assert not any("1.5T" in name or "b0" in name for name in names)


def test_each_plan_set_has_its_own_overview_and_panel_folder(tmp_path):
    """Option C's overview and panels sit beside option A's, not over them."""
    from abstract_figures import SETS, draw

    assert SETS["a"][0] == "abstract_figure" and SETS["c"][0] == "abstract_figure_c"
    case = _case()
    doses, apertures = _plans(case, ("mc0",))
    folders = {path.parent.name for path in draw(case, doses, apertures, "test",
                                                 tmp_path / "abstract_figure_c.png")}  # fmt: skip
    assert folders == {tmp_path.name, "abstract_figures_c"}


def test_the_open_area_takes_the_heads_row_width():
    """The same 2 cm opening is 1.44 cm^2 on a 0.72 cm row."""
    from abstract_figures import open_area

    assert open_area(np.array([[[-1.0, 1.0]]]), width=0.72) == pytest.approx([1.44])


def test_the_open_area_counts_the_open_rows_at_the_isocentre():
    """A 2 cm gap at the isocentre on a 0.5 cm row is 1 cm^2; a row below OPEN_GAP is shut."""
    from abstract_figures import open_area
    from case import LEAF_WIDTH, OPEN_GAP, TO_MID

    openings = np.array([[[-1.0, 1.0], [0.0, 0.5 * OPEN_GAP / TO_MID]]])
    assert open_area(openings) == pytest.approx([2.0 * LEAF_WIDTH])


def test_the_stacked_layers_open_area_is_their_overlap():
    """Through the dual machine a row opens only where both its leaves are open."""
    from abstract_figures import open_area
    from case import LEAF_WIDTH, MACHINES, N_PAIRS

    dual = MACHINES["dual"]
    tips = np.zeros((1, dual.n_pairs, 2))
    n0 = dual.layers[0].n_pairs
    tips[0, :n0] = np.array([-2.0, 2.0]) * dual.to_mid[:n0, None]
    tips[0, n0:] = np.array([1.0, 4.0]) * dual.to_mid[n0:, None]
    area = open_area(dual.row_openings(tips))
    assert area == pytest.approx([N_PAIRS * 1.0 * LEAF_WIDTH])  # 1 cm of every row


def test_the_wash_leaves_out_doses_below_ten_percent_and_outside_the_patient():
    """At 60 Gy, 5 Gy is not washed, 6 Gy is; air never is."""
    from abstract_figures import wash

    dose = np.array([5.0, 6.0, 60.0, 60.0])
    shown = wash(dose, 60.0, np.array([True, True, True, False]))
    assert np.isnan(shown[[0, 3]]).all()
    assert shown[[1, 2]] == pytest.approx([6.0, 60.0])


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
