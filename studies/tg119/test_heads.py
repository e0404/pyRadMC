"""The collimator heads: the Unity-like rotated head and the stacked layers' rows.

``python -m pytest studies/tg119``; the process runs on the standard head, so the
Unity-like one is checked through the functions' head arguments.
"""

import numpy as np
import pytest


def test_the_unity_head_turns_the_leaves_onto_the_gantry_axis():
    """Collimator 90: the leaves travel along +z (the gantry axis), the frame stays right-handed."""
    from case import beam_axes

    for angle in (0.0, 37.0, 270.0):
        u0, _, w0 = beam_axes(angle, collimator=0.0)
        u, v, w = beam_axes(angle, collimator=90.0)
        np.testing.assert_allclose(u, [0.0, 0.0, 1.0], atol=1e-15)
        np.testing.assert_allclose(v, -u0, atol=1e-15)
        np.testing.assert_array_equal(w, w0)
        np.testing.assert_allclose(np.cross(u, v), w, atol=1e-15)


def test_the_standard_head_keeps_its_axes_exactly():
    """No collimator turn: the axes are the gantry-only ones, bit for bit."""
    from case import COLLIMATOR, beam_axes

    assert COLLIMATOR == 0.0
    a = np.radians(37.0)
    u, v, w = beam_axes(37.0)
    np.testing.assert_array_equal(u, [-np.cos(a), -np.sin(a), 0.0])
    np.testing.assert_array_equal(v, [0.0, 0.0, 1.0])
    np.testing.assert_array_equal(w, [-np.sin(a), np.cos(a), 0.0])


def test_the_unity_field_turns_with_the_head_onto_whole_leaves():
    """Leaf travel takes the patient's gantry-axis extent; across, whole 0.72 cm leaves."""
    from case import DEFAULT_FIELD, SYNTHRAD_FIELDS, collimator_field

    assert collimator_field("1THA210", head="standard") == SYNTHRAD_FIELDS["1THA210"]
    u, v = collimator_field("1THA210", head="unity")  # (10.0, 8.5) standard
    assert u == pytest.approx(8.5)
    assert v == pytest.approx(14 * 0.72)  # 10 cm -> 14 leaves
    assert collimator_field("tg119", head="unity") == pytest.approx((11.0, 17 * 0.72))
    assert collimator_field("tg119") == DEFAULT_FIELD


def test_a_plan_from_another_head_is_refused():
    """The head is recorded with the field; a plan of the Unity-like head does not rescore here."""
    from case import check_collimator_field, collimator_record

    record = collimator_record()
    assert record["head"] == "standard"
    check_collimator_field(record)
    check_collimator_field({"collimator_field": record["collimator_field"]})  # older plans
    with pytest.raises(ValueError, match="head"):
        check_collimator_field({**record, "head": "unity"})


@pytest.mark.parametrize("field_v", [8.5, 9.0, 10.5, 11.0, 17.5])
def test_the_stacked_layers_edges_fall_on_the_rows(field_v):
    """Every 0.5 cm row lies under one leaf of each layer, odd row counts too."""
    from case import dual_layer_edges

    rows = np.linspace(-0.5, 0.5, round(2 * field_v) + 1) * field_v
    proximal, distal = dual_layer_edges(field_v)
    inside = lambda edges: edges[(edges > rows[0] + 1e-9) & (edges < rows[-1] - 1e-9)]  # noqa: E731
    union = np.union1d(inside(proximal), inside(distal))
    np.testing.assert_allclose(union, rows[1:-1], atol=1e-12)


def test_a_rows_opening_through_stacked_layers_is_the_overlap():
    """Each row opens where its proximal and its distal leaf both are open (isocentre cm)."""
    from case import MACHINES, N_PAIRS, TO_MID

    dual = MACHINES["dual"]
    leaves = dual.row_leaves()
    assert leaves.shape == (2, N_PAIRS)
    tips = np.zeros((dual.n_pairs, 2))
    scale = dual.to_mid
    proximal, distal = leaves[0, 7], leaves[1, 7]
    tips[proximal] = np.array([-2.0, 1.0]) * scale[proximal]
    tips[distal] = np.array([-1.0, 3.0]) * scale[distal]
    np.testing.assert_allclose(dual.row_openings(tips)[7], [-1.0, 1.0])
    tips[distal] = np.array([1.5, 3.0]) * scale[distal]  # no overlap: shut, at no width
    neg, pos = dual.row_openings(tips)[7]
    assert pos == neg
    single = np.array([[-1.0, 2.0], [0.5, 0.5]]) * TO_MID
    np.testing.assert_allclose(MACHINES["mlc"].row_openings(single), single / TO_MID)


def test_each_collimator_has_its_own_calibration():
    """The single MLC shares one, with or without jaws; stacked layers and the turned head not."""
    from case import CALIBRATION, calibration_path

    assert calibration_path("mlc") == calibration_path("y") == CALIBRATION
    assert calibration_path("dual").name == "mlc_calibration_dual.json"
    assert calibration_path("y", head="unity").name == "mlc_calibration_unity.json"
    assert calibration_path("dual").parent == CALIBRATION.parent


def test_the_stacked_calibration_moves_one_layer_with_the_other_open():
    """A layer's slits through the stacked machine: the other layer's leaves at the field's ends."""
    from calibrate_mlc import layer_segments
    from case import MACHINES, TIP_LIMIT, TO_MID

    dual = MACHINES["dual"]
    n0 = dual.layers[0].n_pairs
    slit = layer_segments(dual, 1)["slit 1.0"]
    distal = slit[n0:] / dual.to_mid[n0:, None]
    np.testing.assert_allclose(distal, [[-0.5, 0.5]] * (dual.n_pairs - n0))
    np.testing.assert_allclose(slit[:n0, 1], dual.limit[:n0])
    np.testing.assert_allclose(slit[:n0, 0], -dual.limit[:n0])
    single = layer_segments(MACHINES["mlc"], None)
    np.testing.assert_allclose(single["covered"], TIP_LIMIT)  # both tips at the far side
    slits = single["slit 0.4"]
    np.testing.assert_allclose(slits, [[-0.2 * TO_MID, 0.2 * TO_MID]] * len(slits))


def test_the_refinement_projects_on_the_runs_own_machine(tmp_path, monkeypatch):
    """The fine stage's leaf-speed limits have one entry per leaf of the machine run."""
    import json

    import run
    from case import MACHINES, collimator_record, objective_record

    dual = MACHINES["dual"]
    angles = np.arange(2.0, 360.0, 4.0)
    tips = np.zeros((len(angles), dual.n_pairs, 2))
    np.savez(tmp_path / "arc_x_i.npz", angles=angles, final_tips=tips,
             final_weights=np.ones(len(angles)))  # fmt: skip
    (tmp_path / "arc_x_i.json").write_text(
        json.dumps({**collimator_record(), **objective_record("matrad")})
    )
    monkeypatch.setattr(run, "RESULTS", tmp_path)
    seen = {}

    class StopError(Exception):
        pass

    def projection(n, delta, limit=None):
        seen["delta"], seen["limit"] = np.asarray(delta), np.asarray(limit)
        raise StopError

    monkeypatch.setattr(run, "LeafProjection", projection)
    args = run.make_parser().parse_args(["arc", "--refine-from", "arc_x_i", "--machine", "dual"])
    with pytest.raises(StopError):
        run.run_hybrid({"machine": dual}, args, "arc")
    assert seen["delta"].shape == seen["limit"].shape == (dual.n_pairs,)


def test_the_default_beam_is_option_as_flattened_6_mv():
    """6x is the Varian 6 MV fit, on the 7 MeV tables every earlier plan used."""
    from case import BEAM, beam_parameters, xs_energy_limit

    from pyradmc.geometry.spectrum import ALI_ROGERS_BEAMS

    assert BEAM == "6x"
    assert beam_parameters("6x") == ALI_ROGERS_BEAMS["varian-6mv"]
    assert xs_energy_limit("6x") == 7.0


def test_the_fff_beams_are_their_flattened_parents_refiltered():
    """6x-fff drops the filter from Varian 6 MV; 7x-fff is Elekta 6 MV at Unity's endpoint.

    Both keep their parent's target terms. 6x-fff is softer than 6x; 7x-fff's tables reach
    above its endpoint.
    """
    from case import UNITY_BEAM, beam_parameters, beam_spectrum, xs_energy_limit

    from pyradmc.geometry.spectrum import ALI_ROGERS_BEAMS

    for name, parent in (("6x-fff", "varian-6mv"), ("7x-fff", "elekta-6mv")):
        beam, flat = beam_parameters(name), ALI_ROGERS_BEAMS[parent]
        assert (beam.c1, beam.c3, beam.c4) == (flat.c1, flat.c3, flat.c4)
    six, flat = beam_parameters("6x-fff"), ALI_ROGERS_BEAMS["varian-6mv"]
    assert six.e_e == flat.e_e and six.c2 < flat.c2
    assert (beam_parameters("7x-fff").e_e, beam_parameters("7x-fff").c2) == UNITY_BEAM
    assert xs_energy_limit("7x-fff") >= beam_spectrum("7x-fff").max_energy
    assert beam_spectrum("6x-fff").mean_energy < beam_spectrum("6x").mean_energy


def test_a_plan_of_another_beam_is_refused():
    """The beam is recorded with the head and field; another beam's plan does not rescore."""
    from case import check_collimator_field, collimator_record

    record = collimator_record()
    assert record["beam"] == "6x"
    with pytest.raises(ValueError, match="beam"):
        check_collimator_field({**record, "beam": "7x-fff"})


def test_each_beam_has_its_own_calibration():
    """A non-default beam's calibration sits beside the 6 MV one of the same collimator."""
    from case import calibration_path

    assert calibration_path("dual", beam="6x-fff").name == "mlc_calibration_dual_6x-fff.json"
    assert calibration_path("y", head="unity", beam="7x-fff").name == (
        "mlc_calibration_unity_7x-fff.json"
    )
    assert calibration_path("y", beam="6x").name == "mlc_calibration.json"
