"""Tests for the head-shake detector and the Jarvis stop logic.

Head motion is synthetic (yaw traces sampled at 30 FPS), not recorded from users.
"""
import math
import threading

from handsfree.gestures import HeadShakeDetector
from handsfree.jarvis.safety import StopMonitor, StopSignal, Supervision, is_turned_away

FPS = 30


def feed(det, trace, t0=0.0):
    return [t0 + i / FPS for i, y in enumerate(trace) if det.update(y, t0 + i / FPS)]


def still(deg, seconds):
    return [deg] * int(seconds * FPS)


def shake(cycles=1.5, amp=15.0, hz=2.0):
    """Sinusoidal left-right shake: 1.5 cycles = left-right-left."""
    n = int(cycles / hz * FPS)
    return [amp * math.sin(2 * math.pi * hz * i / FPS) for i in range(n + 1)]


def test_shake_fires_once():
    fired = feed(HeadShakeDetector(), still(0, 1) + shake() + still(0, 2))
    assert len(fired) == 1


def test_longer_shake_still_fires_once_per_gesture():
    # 2.5 cycles = 5 swings; must not toggle twice (pause then immediately resume)
    fired = feed(HeadShakeDetector(), still(0, 1) + shake(cycles=2.5) + still(0, 2))
    assert len(fired) == 1


def test_small_shake_does_not_fire():
    assert feed(HeadShakeDetector(), still(0, 1) + shake(amp=5) + still(0, 2)) == []


def test_slow_side_to_side_reading_does_not_fire():
    # looking from the left edge to the right edge and back, 1.5 s per sweep
    slow = [20 * math.sin(2 * math.pi * 0.33 * i / FPS) for i in range(int(4.5 * FPS))]
    assert feed(HeadShakeDetector(), still(0, 1) + slow + still(0, 1)) == []


def test_glance_away_and_back_does_not_fire():
    # one quick glance left and back (e.g. at a person): a single swing
    glance = [-15 * math.sin(math.pi * i / 12) for i in range(13)]
    assert feed(HeadShakeDetector(), still(0, 1) + glance + still(0, 2)) == []


def test_double_nod_shape_in_yaw_does_not_fire():
    # two swings in the SAME direction are not a shake
    one = [12 * math.sin(math.pi * i / 12) for i in range(13)]
    assert feed(HeadShakeDetector(), still(0, 1) + one + still(0, 0.2) + one + still(0, 2)) == []


def test_shake_from_turned_resting_position_fires():
    trace = still(0, 1) + still(20, 3) + [y + 20 for y in shake()] + still(20, 1)
    assert len(feed(HeadShakeDetector(), trace)) == 1


def monitor():
    return StopMonitor(away_hold_s=0.5, no_face_hold_s=0.3, timeout_s=60)


def test_looking_away_makes_jarvis_wait_not_stop():
    m = monitor()
    assert m.update(True, False, False, 0.0) is None and m.waiting is None
    assert m.update(True, True, False, 0.1) is None and m.waiting is None   # a glance
    assert m.update(True, False, False, 0.4) is None and m.waiting is None  # back: reset
    assert m.update(True, True, False, 1.0) is None
    assert m.update(True, True, False, 1.6) is None and m.waiting == "looked away"
    assert m.update(True, True, False, 30.0) is None          # still only waiting
    assert m.update(True, False, False, 30.1) is None and m.waiting is None


def test_face_lost_waits_and_timer_survives_switching():
    m = monitor()
    assert m.update(False, False, False, 0.0) is None and m.waiting is None
    assert m.update(False, False, False, 0.31) is None and m.waiting == "no face"
    m.update(True, True, False, 0.5)                          # face back but turned away
    assert m.waiting == "looked away"
    assert m.update(True, True, False, 60.0) == "away for 60 s"   # one timer for both


def test_face_glitch_does_not_wait():
    m = monitor()
    assert m.update(False, False, False, 0.0) is None
    assert m.update(True, False, False, 0.2) is None     # one-frame tracking glitch
    assert m.update(False, False, False, 0.3) is None
    assert m.update(False, False, False, 0.5) is None and m.waiting is None


def test_shake_stops_immediately():
    assert monitor().update(True, False, True, 0.0) == "head shake"
    m = monitor()
    m.update(True, True, False, 0.0)
    m.update(True, True, False, 1.0)
    assert m.update(True, True, True, 1.1) == "head shake"   # also while waiting


def test_supervision_flag_across_threads():
    sup = Supervision()
    assert sup.is_watching()
    sup.update("looked away")
    assert not sup.is_watching() and not sup.wait(0.01) and sup.reason == "looked away"
    threading.Timer(0.05, sup.update, args=(None,)).start()
    assert sup.wait(2) and sup.reason is None


def test_turned_away_uses_jarvis_limits_not_pointer_range():
    neutral = (2.0, -3.0)
    assert not is_turned_away(2 + 30, -3, neutral, yaw_deg=40, pitch_deg=30)   # screen edge
    assert not is_turned_away(2, -3 - 25, neutral, yaw_deg=40, pitch_deg=30)   # taskbar
    assert is_turned_away(2 - 45, -3, neutral, yaw_deg=40, pitch_deg=30)
    assert is_turned_away(2, -3 + 31, neutral, yaw_deg=40, pitch_deg=30)


def test_stop_signal_keeps_first_reason_across_threads():
    sig = StopSignal()
    worker = threading.Thread(target=sig.set, args=("head shake",))
    worker.start()
    worker.join()
    sig.set("step limit")
    assert sig.is_set() and sig.reason == "head shake"
    sig.clear()
    assert not sig.is_set() and sig.reason is None
