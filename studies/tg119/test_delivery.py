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


def test_modulation_lowers_the_complexity_score():
    """Ragged, changing openings score below 1, with leaf travel and small openings."""
    from delivery import modulation

    rng = np.random.default_rng(9)
    lo = rng.uniform(-3.0, -0.1, (5, 6))
    hi = lo + rng.uniform(0.2, 3.0, (5, 6))
    m = modulation(_arc(np.stack([lo, hi], -1)), rng.uniform(0.5, 2.0, 5))
    assert 0.0 < m["mcs"] < 1.0
    assert m["leaf_travel"] > 0.0 and m["small_openings"] > 0.0
