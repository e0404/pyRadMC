"""The DAO's movement log, snapshots and weight schedule (``python -m pytest studies/tg119``).

The log (``plan.MovementLog``) and the snapshots only read the iterates: with them on, the
loop's iterates, weights and losses are bit-identical to a run without them. The weight
schedule follows ``lr(k) / lr(1)``; with a flat schedule it is the constant weight step.
"""

from __future__ import annotations

import numpy as np
import pytest
from case import TIP_LIMIT
from plan import LeafProjection, MovementLog, optimize, warm_lr

pytest.importorskip("warp")
from test_device_loop import N_PAIRS, N_SEG, FakePlan, _case


def _run(lr=0.03, **kwargs):
    """Run test_device_loop's host carried loop for eight iterations, keywords passed on."""
    tips = np.zeros((N_SEG, N_PAIRS, 2))
    tips[..., 0], tips[..., 1] = -1.0, 1.0
    projection = LeafProjection(N_SEG, 0.5, tol=1e-9, limit=TIP_LIMIT)
    return optimize(FakePlan(_case()), tips, np.full(N_SEG, 1.0), 1e9, lambda k: (1000, 100), lr,
                    projection, max_iterations=8, log_every=1000,
                    dose_steps={"histories": 10, "refresh": 0}, **kwargs)  # fmt: skip


def test_the_log_follows_its_definition():
    """EMA recurrence, window differences (NaN before the window fills) and the raw step."""
    tips0, w0 = np.zeros((2, 3, 2)), np.ones(2)
    log = MovementLog(tips0, w0, alpha=0.5, window=2)
    ema_t, ema_w, history = tips0.copy(), w0.copy(), [(tips0.copy(), w0.copy())]
    previous = tips0
    for k in range(1, 6):
        tips, weights = np.full((2, 3, 2), float(k)), np.array([1.0 + k, 1.0 - 0.1 * k])
        row = log.update(k, tips, weights)
        ema_t, ema_w = 0.5 * ema_t + 0.5 * tips, 0.5 * ema_w + 0.5 * weights
        history.append((ema_t.copy(), ema_w.copy()))
        assert row[0] == k
        assert row[4] == pytest.approx(np.sqrt(np.mean((tips - previous) ** 2)))
        previous = tips
        if k < 2:
            assert np.isnan(row[1]) and np.isnan(row[2]) and np.isnan(row[3])
        else:
            d_t = ema_t - history[k - 2][0]
            assert row[1] == pytest.approx(np.sqrt(np.mean(d_t**2)))
            assert row[2] == pytest.approx(np.max(np.abs(d_t)))
            w_rel = np.linalg.norm(ema_w - history[k - 2][1]) / np.linalg.norm(ema_w)
            assert row[3] == pytest.approx(w_rel)
    np.testing.assert_allclose(log.ema_tips, ema_t)
    assert len(log.rows) == 5


def test_logging_and_snapshots_leave_the_iterates_unchanged():
    """Movement log and snapshots on: tips, weights and losses bit-identical, snapshots taken."""
    tips, weights, log = _run()
    seen = []
    movement = MovementLog(np.zeros((N_SEG, N_PAIRS, 2)), np.full(N_SEG, 1.0))
    t2, w2, log2 = _run(movement=movement, snapshot=lambda k, t, w, m: seen.append((k, t, w)),
                        snapshot_every=3)  # fmt: skip
    assert np.array_equal(tips, t2) and np.array_equal(weights, w2)
    assert np.array_equal(log[:, :3], log2[:, :3])
    assert [k for k, _, _ in seen] == [3, 6] and len(movement.rows) == 8
    assert np.all(np.isfinite([row[4] for row in movement.rows]))


@pytest.mark.parametrize("lr", [0.03, warm_lr(0.03, 0.03, 100.0)])
def test_a_flat_schedule_keeps_the_weight_step(lr):
    """weight_follows_lr with a constant or flat lr: the weight step is unchanged, bit for bit."""
    tips, weights, log = _run(lr=lr)
    t2, w2, log2 = _run(lr=lr, weight_follows_lr=True)
    assert np.array_equal(tips, t2) and np.array_equal(weights, w2)
    assert np.array_equal(log[:, 0], log2[:, 0])


def test_a_decaying_schedule_shrinks_the_weight_steps():
    """With lr relaxing to a tenth, the following weights move less than the constant ones."""
    lr = warm_lr(0.03, 0.003, 2.0)
    start = np.full(N_SEG, 1.0)
    _, w_const, _ = _run(lr=lr)
    _, w_follow, _ = _run(lr=lr, weight_follows_lr=True)
    assert np.abs(w_follow - start).sum() < np.abs(w_const - start).sum()
