"""Fitts'-law measures used by the pointing test (evaluation/fitts.py)."""
import math

import pytest

from handsfree.evaluation.fitts import (Trial, block_result, hold_still, nominal_id,
                                        ring_targets, selection_order, session_throughput)


def test_ring_targets_on_circle_first_at_top():
    pts = ring_targets(13, 400, 960, 540)
    assert pts[0] == pytest.approx((960, 340))
    assert all(math.dist(p, (960, 540)) == pytest.approx(200) for p in pts)


def test_selection_order_crosses_the_ring_and_uses_every_target():
    order = selection_order(13)
    assert order[:4] == [0, 7, 1, 8] and len(order) == 14
    assert sorted(set(order)) == list(range(13))
    pts = ring_targets(13, 400, 0, 0)
    # every movement is nearly a full diameter
    assert all(math.dist(pts[a], pts[b]) > 390 for a, b in zip(order, order[1:]))
    with pytest.raises(ValueError):
        selection_order(12)


def test_nominal_id():
    assert nominal_id(700, 100) == pytest.approx(3.0)


def test_endpoint_error_sign_and_hit():
    # moving right from (0,0) to (400,0)
    over = Trial((0, 0), (400, 0), 60, (0, 0), (420, 5), 1.0)
    under = Trial((0, 0), (400, 0), 60, (0, 0), (390, 0), 1.0)
    assert over.endpoint_error() == pytest.approx(20) and over.hit
    assert under.endpoint_error() == pytest.approx(-10) and under.hit
    assert not Trial((0, 0), (400, 0), 60, (0, 0), (440, 0), 1.0).hit
    timed_out = Trial((0, 0), (400, 0), 60, (0, 0), None, 20.0)
    assert timed_out.timed_out and not timed_out.hit


def test_block_result_matches_hand_calculation():
    # end points at +10, -10, +10, -10 px along the axis; 1.0 s each
    trials = [Trial((0, 0), (400, 0), 60, (0, 0), (400 + e, 0), 1.0)
              for e in (10, -10, 10, -10)]
    b = block_result(400, 60, trials)
    sd = math.sqrt((4 * 10 ** 2) / 3)                 # sample SD of [10,-10,10,-10]
    we = 4.133 * sd
    assert b.effective_width == pytest.approx(we)
    assert b.effective_id == pytest.approx(math.log2(400 / we + 1))
    assert b.throughput == pytest.approx(b.effective_id / 1.0)
    assert b.errors == 0 and b.error_rate == 0


def test_timeouts_count_as_errors_but_not_in_time():
    ok = [Trial((0, 0), (400, 0), 60, (0, 0), (400 + e, 0), 2.0) for e in (5, -5)]
    late = Trial((0, 0), (400, 0), 60, (0, 0), None, 20.0)
    b = block_result(400, 60, ok + [late])
    assert b.trials == 3 and b.errors == 1 and b.timeouts == 1
    assert b.movement_s == pytest.approx(2.0)


def test_session_throughput_skips_empty_blocks():
    good = block_result(400, 60, [Trial((0, 0), (400, 0), 60, (0, 0), (400 + e, 0), 1.0)
                                  for e in (10, -10)])
    empty = block_result(400, 60, [Trial((0, 0), (400, 0), 60, (0, 0), None, 20.0)])
    assert session_throughput([good, empty]) == pytest.approx(good.throughput)


def test_hold_still_separates_jitter_from_drift():
    still = [(i / 60, 500.0, 500.0) for i in range(300)]
    assert hold_still(still) == pytest.approx((0.0, 0.0))
    # +/-2 px shake every frame: jitter about 2 px, almost no drift
    shake = [(i / 60, 500.0 + (2 if i % 2 else -2), 500.0) for i in range(300)]
    j, d = hold_still(shake)
    assert j == pytest.approx(2, abs=0.2) and d < 1
    # slow 30 px slide: little jitter, ~30 px drift
    slide = [(i / 60, 500.0 + 30 * i / 299, 500.0) for i in range(300)]
    j, d = hold_still(slide)
    assert j < 0.5 and d == pytest.approx(30, abs=5)
