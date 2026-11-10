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
    """Return noisy doses and full-arc apertures for ``keys``, as option C has them.

    0 T on the stacked MLC, 1.5 T on the turned head: five 0.72 cm rows, tracking jaws.
    """
    from apertures import aperture
    from case import MACHINES

    rng = np.random.default_rng(3)
    base = np.where(case.structures["Target"], 60.0, 10.0)
    angles = np.arange(2.0, 360.0, 4.0)
    doses = {key: base * rng.uniform(0.95, 1.1, base.shape) for key in keys}
    apertures = {}
    for key in keys:
        machine = MACHINES["y" if key.endswith("15") else "dual"]
        n = 5 if key.endswith("15") else machine.n_pairs
        scale = machine.to_mid[:1] if key.endswith("15") else machine.to_mid
        tips = np.stack([np.full((len(angles), n), -1.0), np.full((len(angles), n), 1.5)], -1)
        tips = tips * rng.uniform(0.5, 1.0, tips.shape) * scale[None, :, None]
        turned = key.endswith("15")
        apertures[key] = aperture(machine, angles, tips, 0.72 if turned else 0.5,
                                  90.0 if turned else 0.0)  # fmt: skip
    return doses, apertures


def test_every_panel_is_written_and_the_line_plots_are_vector(tmp_path):
    """Four plans: every panel written, line plots vector, the stacked layers coloured.

    An overview, a slice and beam's-eye views per plan, per field a DVH and two polar
    aperture plots.
    """
    from abstract_figures import draw
    from apertures import LAYER_COLOURS

    case = _case()
    doses, apertures = _plans(case, ("mc0", "b0", "mc15", "b15"))
    files = draw(case, doses, apertures, "test patient", tmp_path / "abstract_figure.png")
    names = {path.name for path in files}
    slices = {f"slice_{key}.{form}" for key in doses for form in ("pdf", "png")}
    views = {f"bev_{key}.{form}" for key in doses for form in ("pdf", "svg")}
    lines = {f"{kind}_{field}.{form}" for kind in ("dvh", "area", "leaf")
             for field in ("0T", "1.5T") for form in ("pdf", "svg")}  # fmt: skip
    assert names == {"abstract_figure.png", "abstract_figure.pdf"} | slices | views | lines
    assert all(path.stat().st_size > 5_000 for path in files)
    for path in files:
        if path.suffix == ".svg":
            text = path.read_text(encoding="utf-8")
            assert "<path" in text and "<image" not in text, path.name  # vector, no bitmap
    stacked = (tmp_path / "abstract_figures" / "leaf_0T.svg").read_text(encoding="utf-8")
    single = (tmp_path / "abstract_figures" / "leaf_1.5T.svg").read_text(encoding="utf-8")
    assert all(colour in stacked for colour in LAYER_COLOURS)
    assert not any(colour in single for colour in LAYER_COLOURS)


def test_missing_plans_are_left_out(tmp_path):
    """Only the plans given are drawn: no 1.5 T plan, no 1.5 T panels."""
    from abstract_figures import draw

    case = _case()
    doses, apertures = _plans(case, ("mc0",))
    names = {path.name for path in draw(case, doses, apertures, "test", tmp_path / "a.png")}
    assert "slice_mc0.pdf" in names and "dvh_0T.svg" in names and "leaf_0T.svg" in names
    assert "bev_mc0.svg" in names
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
    from apertures import open_area

    assert open_area(np.array([[[-1.0, 1.0]]]), width=0.72) == pytest.approx([1.44])


def test_the_open_area_counts_the_open_rows_at_the_isocentre():
    """A 2 cm gap at the isocentre on a 0.5 cm row is 1 cm^2; a row below OPEN_GAP is shut."""
    from apertures import open_area
    from case import OPEN_GAP, TO_MID

    openings = np.array([[[-1.0, 1.0], [0.0, 0.5 * OPEN_GAP / TO_MID]]])
    assert open_area(openings, 0.5) == pytest.approx([1.0])


def test_the_stacked_layers_rows_are_their_overlap():
    """An aperture's rows through the dual machine are ``Machine.row_openings``'s."""
    from apertures import aperture, open_area
    from case import MACHINES, N_PAIRS

    dual = MACHINES["dual"]
    rng = np.random.default_rng(8)
    tips = np.sort(rng.uniform(-3.0, 3.0, (4, dual.n_pairs, 2)), axis=-1) * dual.to_mid[:, None]
    ap = aperture(dual, np.arange(4.0), tips, 0.5)
    assert [len(s) for s in ap.strips] == [layer.n_pairs for layer in dual.layers]
    np.testing.assert_allclose(ap.rows, dual.row_openings(tips), atol=1e-12)
    tips[0, : dual.layers[0].n_pairs] = np.array([-2.0, 2.0]) * dual.to_mid[0]
    tips[0, dual.layers[0].n_pairs :] = np.array([1.0, 4.0]) * dual.to_mid[-1]
    area = open_area(aperture(dual, np.arange(4.0), tips, 0.5).rows, 0.5)[0]
    assert area == pytest.approx(N_PAIRS * 1.0 * 0.5)  # 1 cm of every row


def test_the_apertures_jaws_are_the_machines():
    """Machine y's tracking jaws in the beam's-eye view sit where the MC arm puts them."""
    from apertures import aperture
    from case import LEAF_WIDTH, MACHINES, N_PAIRS, TO_MID

    y = MACHINES["y"]
    tips = np.zeros((2, N_PAIRS, 2))
    tips[0, 6:9] = np.array([-1.0, 2.0]) * TO_MID  # one segment open on rows 6-8, one shut
    ap = aperture(y, np.array([0.0, 4.0]), tips, LEAF_WIDTH)
    neg, pos = y.jaw_settings(tips)
    to_mid = y.jaws[0].to_mid
    np.testing.assert_allclose(ap.jaws, np.stack([neg[:, 0], pos[:, 0]], 1) / to_mid, atol=1e-12)


def test_the_wash_leaves_out_doses_below_fifteen_percent_and_outside_the_patient():
    """At 60 Gy, 8.9 Gy is not washed, 9 Gy is; air never is."""
    from abstract_figures import wash

    dose = np.array([8.9, 9.0, 60.0, 60.0])
    shown = wash(dose, 60.0, np.array([True, True, True, False]))
    assert np.isnan(shown[[0, 3]]).all()
    assert shown[[1, 2]] == pytest.approx([9.0, 60.0])


def test_isodoses_hold_30_50_80_100_and_the_targets_hot_limit():
    """Percent of the prescription, ascending: the target's 66 Gy limit is 110 % of 60 Gy."""
    from abstract_figures import isodose_levels

    assert isodose_levels(60.0) == pytest.approx([30.0, 50.0, 80.0, 100.0, 110.0])


def test_each_isodose_line_takes_its_levels_colour_on_the_wash():
    """The 100 % line is jet at 90 % of the window, the 30 % line jet at 27 %."""
    from abstract_figures import isodose_colours
    from matplotlib import colormaps

    jet = colormaps["jet"]
    colours = isodose_colours(60.0)
    assert len(colours) == 5
    np.testing.assert_allclose(colours[3], jet(0.9))
    np.testing.assert_allclose(colours[0], jet(0.27))


def test_the_prescription_sits_at_ninety_percent_of_the_colour_scale():
    """The same window for every plan: 60 Gy at 90 % of the map, so hot spots read alike."""
    from abstract_figures import colour_window

    low, top = colour_window(60.0)
    assert low == pytest.approx(0.0)
    assert 60.0 / top == pytest.approx(0.9)


def test_deliveries_add_delivery_sinogram_and_metrics_files(tmp_path):
    """With a delivery estimate: one per field (vector), a sinogram per plan, metrics.csv."""
    from abstract_figures import draw
    from delivery import DELIVERIES, schedule

    case = _case()
    doses, apertures = _plans(case, ("mc0", "b0", "mc15", "b15"))
    machines = {"mc0": "ethos", "b0": "ethos", "mc15": "unity", "b15": "unity"}
    deliveries = {}
    for key, ap in apertures.items():
        limits = DELIVERIES[machines[key]]
        deliveries[key] = (schedule(ap, np.full(len(ap.angles), 2.0), limits), limits)
    files = draw(case, doses, apertures, "test", tmp_path / "abstract_figure.png", deliveries)
    names = {path.name for path in files}
    assert {"delivery_0T.svg", "delivery_1.5T.pdf", "sinogram_mc0.png", "sinogram_b15.pdf",
            "metrics.csv"} <= names  # fmt: skip
    rows = (tmp_path / "abstract_figures" / "metrics.csv").read_text().splitlines()
    assert len(rows) == 5 and rows[0].startswith("plan,machine,MU per fraction")
    assert rows[0].endswith(",MCS,leaf reversals,arc roughness (cm)")
    width = len(rows[0].split(",")) + 1  # the plan label holds a comma: "MC DAO, 0 T"
    assert all(len(row.split(",")) == width for row in rows[1:])
    assert "<image" not in (tmp_path / "abstract_figures" / "delivery_0T.svg").read_text()
