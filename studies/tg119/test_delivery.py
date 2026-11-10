"""The arcs' delivery estimate and aperture metrics (``python -m pytest studies/tg119``)."""

import json

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")  # no display: Tk fails on machines without a usable Tcl


def _arc(edges, spacing=4.0, width=0.5):
    """Return an ``Aperture`` of one single-MLC layer: ``edges`` (segments, rows, 2) cm."""
    from apertures import Aperture, centred_strips

    edges = np.asarray(edges, dtype=float)
    angles = 2.0 + spacing * np.arange(len(edges))
    return Aperture(angles, [centred_strips(edges.shape[1], width)], [edges], width)


def test_a_variable_rate_sector_takes_its_slowest_limit():
    """MU, gantry or leaves, whichever is slowest, sets each 4 degree sector's time."""
    from delivery import DELIVERIES, schedule

    c_arm = DELIVERIES["c-arm"]  # 600 MU/min, 6 deg/s, 2.5 cm/s
    ap = _arc([[[-1.0, 1.0]], [[-1.0, 1.0]], [[-4.0, 1.0]], [[-4.0, 1.0]]])
    plan = schedule(ap, np.array([10.0, 1.0, 1.0, 1.0]), c_arm)
    # 10 MU at 10 MU/s; the 3 cm move to the next segment at 2.5 cm/s; then 4 deg at 6 deg/s
    np.testing.assert_allclose(plan["time"], [1.0, 1.2, 4.0 / 6.0, 4.0 / 6.0])
    np.testing.assert_allclose(plan["dose_rate"], [600.0, 50.0, 90.0, 90.0])
    assert plan["feasible"].all()
    assert plan["total"] == pytest.approx(1.0 + 1.2 + 8.0 / 6.0)


def test_a_fixed_rate_sector_its_leaves_cannot_follow_is_flagged():
    """At Unity's fixed 425 MU/min, too few MU for a 3 cm leaf move cannot be delivered."""
    from delivery import DELIVERIES, schedule

    unity = DELIVERIES["unity"]
    ap = _arc([[[-1.0, 1.0]], [[-4.0, 1.0]], [[-4.0, 1.0]]])
    plan = schedule(ap, np.array([1.0, 10.0, 10.0]), unity)
    np.testing.assert_allclose(plan["time"], np.array([1.0, 10.0, 10.0]) * 60.0 / 425.0)
    np.testing.assert_allclose(plan["dose_rate"], 425.0)
    # sector 0: 3 cm in 0.141 s is 21 cm/s, over the 6 cm/s leaves
    assert plan["feasible"].tolist() == [False, True, True]


def test_mu_are_the_weights_reference_dose_per_cgy_per_fraction(tmp_path, monkeypatch):
    """0.5 Gy per unit weight at the reference point: weight 2, normalized x 1.5, 30 fx."""
    import delivery

    path = tmp_path / "beam_6x.json"
    path.write_text(json.dumps({"gy_per_weight": 0.5}))
    monkeypatch.setattr(delivery, "beam_reference_path", lambda beam: path)
    mu = delivery.segment_mu(np.array([2.0]), 1.5, "6x", fractions=30)
    assert mu == pytest.approx([2.0 * 1.5 * 50.0 / 30.0])


def test_a_static_rectangle_is_unmodulated():
    """The same open rectangle at every angle: MCS 1, no leaf travel, no small openings."""
    from delivery import modulation

    ap = _arc([[[-2.0, 2.0]] * 6] * 5)
    m = modulation(ap, np.ones(5))
    assert m["mcs"] == pytest.approx(1.0)
    assert m["leaf_travel"] == 0.0 and m["small_openings"] == 0.0
    assert m["mean_area"] == pytest.approx(6 * 4.0 * 0.5)
    assert m["reversals"] == 0.0 and m["arc_roughness"] == 0.0


def _row_trajectory(steps, shut_row=None):
    """Two rows over the arc, the first's edges moved by ``steps`` (cm) per control point.

    The second row stays open at a fixed opening unless ``shut_row`` gives its edges, shut.
    """
    centre = np.concatenate([[0.0], np.cumsum(steps)])
    first = np.stack([centre - 1.0, centre + 1.0], -1)
    second = np.tile([-2.0, 2.0], (len(centre), 1)) if shut_row is None else shut_row
    return _arc(np.stack([first, second], axis=1))


def test_a_ramp_is_smooth_and_a_zigzag_reverses_at_every_control_point():
    """A steady leaf sweep neither turns nor bends; a 0.5 cm zigzag turns at every point."""
    from delivery import modulation

    ramp = modulation(_row_trajectory([0.5] * 6), np.ones(7))
    assert ramp["reversals"] == 0.0 and ramp["arc_roughness"] == pytest.approx(0.0)
    zigzag = modulation(_row_trajectory([0.5, -0.5] * 3), np.ones(7))
    # first row: both edges turn at all 5 interior points, bending by 1 cm; second row: still
    assert zigzag["reversals"] == pytest.approx(0.5)
    assert zigzag["arc_roughness"] == pytest.approx(0.5)


def test_a_jitter_below_the_reversal_move_bends_but_does_not_turn():
    """0.02 cm back and forth: no reversal counted (below REVERSAL_MOVE), its bend still is."""
    from delivery import REVERSAL_MOVE, modulation

    assert REVERSAL_MOVE > 0.02
    m = modulation(_row_trajectory([0.02, -0.02] * 3), np.ones(7))
    assert m["reversals"] == 0.0
    assert m["arc_roughness"] == pytest.approx(0.5 * 0.04)


def test_a_shut_row_does_not_count_for_the_arcs_smoothness():
    """A shut pair wandering along the arc delivers nothing: only open rows are measured."""
    from delivery import modulation

    shut = np.stack([np.tile([1.0, -1.0], 4)] * 2, -1)[:7]  # zero opening, jumping 2 cm
    m = modulation(_row_trajectory([0.5] * 6, shut_row=shut), np.ones(7))
    assert m["reversals"] == 0.0 and m["arc_roughness"] == pytest.approx(0.0)


def test_modulation_lowers_the_complexity_score():
    """Ragged, changing openings score below 1, with leaf travel and small openings."""
    from delivery import modulation

    rng = np.random.default_rng(9)
    lo = rng.uniform(-3.0, -0.1, (5, 6))
    hi = lo + rng.uniform(0.2, 3.0, (5, 6))
    m = modulation(_arc(np.stack([lo, hi], -1)), rng.uniform(0.5, 2.0, 5))
    assert 0.0 < m["mcs"] < 1.0
    assert m["leaf_travel"] > 0.0 and m["small_openings"] > 0.0


def test_a_fixed_dose_rate_bounds_leaf_travel_by_weight_and_weights_below(monkeypatch):
    """Unity-like: travel <= v x MU / rate, and MU >= rate x angle / gantry speed, with margin."""
    import delivery
    from case import MACHINES

    monkeypatch.setattr(delivery, "mu_per_weight", lambda beam: 60.0)  # 2 MU per weight per fx
    rate = delivery.rate_limit(MACHINES["y"], "unity", "7x-fff", spacing=4.0, margin=0.9)
    # 425 MU/min is 7.083 MU/s: a weight of 1 lasts 2 / 7.083 s
    seconds = 2.0 / (425.0 / 60.0)
    assert rate.travel_per_weight == pytest.approx(0.9 * 6.0 * seconds)
    assert rate.min_weight == pytest.approx(4.0 / (0.9 * 36.0) / seconds)
    caps = rate.caps(np.array([1.0, 2.0, 3.0]))
    assert caps.shape == (MACHINES["y"].n_pairs, 2)
    np.testing.assert_allclose(caps[0], rate.travel_per_weight * np.array([1.0, 2.0])
                               * MACHINES["y"].to_mid[0])  # fmt: skip
    assert delivery.rate_limit(MACHINES["y"], "standard", "6x", spacing=4.0) is None
    assert delivery.rate_limit(MACHINES["dual"], "standard", "6x-fff", spacing=4.0) is None


def test_optimize_keeps_a_fixed_rate_arc_deliverable():
    """Every iterate's weights reach the minimum and its travel stays under the weight caps."""
    from delivery import RateLimit
    from plan import LeafProjection, optimize
    from test_plan import NoisyQuadratic

    rate = RateLimit(travel_per_weight=0.1, min_weight=0.3, to_mid=np.ones(2))
    projection = LeafProjection(6, 1.0, limit=5.0)
    tips, weights, _ = optimize(
        NoisyQuadratic(1), np.zeros((6, 2, 2)), np.full(6, 0.1), np.inf, lambda k: (100, 10),
        0.05, projection, log_every=10**9, max_iterations=200, rate=rate,
    )  # fmt: skip
    assert np.all(weights >= 0.3 - 1e-12)
    travel = np.abs(np.diff(tips, axis=0)).max(axis=(1, 2))
    assert np.all(travel <= 0.1 * weights[:-1] + 1e-4)
    assert travel.max() > 0.01  # the caps bind on a quadratic that wants the tips spread
