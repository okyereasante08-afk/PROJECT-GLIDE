"""Axis check: a nod must be mostly pitch, a shake mostly yaw (synthetic traces, 30 FPS)."""
import math

from handsfree.gestures import HeadShakeDetector, NodDetector

FPS = 30


def trace(seconds, pitch_fn, yaw_fn):
    n = int(seconds * FPS)
    return [(i / FPS, pitch_fn(i / FPS), yaw_fn(i / FPS)) for i in range(n)]


def strong_double_nod(t):          # two 20 deg nods, 0.5 s each, starting at 0.5 s
    return 20 * max(0.0, math.sin(2 * math.pi * (t - 0.5))) if 0.5 <= t <= 2.5 else 0.0


def crosstalk_yaw(t):              # yaw wobbles +/-9 deg while nodding (pose crosstalk)
    return 9 * math.sin(4 * math.pi * (t - 0.5)) if 0.5 <= t <= 2.5 else 0.0


def shake_yaw(t):                  # left-right-left, 12 deg, ~1 s
    return 12 * math.sin(3 * math.pi * (t - 0.5)) if 0.5 <= t <= 1.5 else 0.0


def run(det, samples, use_other=True, own="pitch"):
    fired = 0
    for t, pitch, yaw in samples:
        a, o = (pitch, yaw) if own == "pitch" else (yaw, pitch)
        fired += det.update(a, t, o if use_other else None)
    return fired


def test_nod_with_yaw_wobble_is_not_a_shake():
    samples = trace(4, strong_double_nod, crosstalk_yaw)
    assert run(HeadShakeDetector(), samples, use_other=False, own="yaw") >= 1   # old: fooled
    shake = HeadShakeDetector()
    assert run(shake, samples, own="yaw") == 0
    assert shake.rejected >= 1


def test_nod_with_yaw_wobble_is_still_a_nod():
    assert run(NodDetector(), trace(4, strong_double_nod, crosstalk_yaw)) == 1


def test_real_shake_still_counts():
    samples = trace(3, lambda t: 1.5 * math.sin(7 * t), shake_yaw)   # small pitch drift
    assert run(HeadShakeDetector(), samples, own="yaw") == 1


def test_shake_is_not_a_nod():
    samples = trace(3, lambda t: 1.5 * math.sin(7 * t), shake_yaw)
    assert run(NodDetector(), samples) == 0


def test_ambiguous_movement_is_neither():
    """More side-to-side wobble than nod depth: refused as a shake (strict) and as a nod."""
    samples = trace(4, lambda t: 0.7 * strong_double_nod(t), crosstalk_yaw)   # 14 deg nods
    assert run(HeadShakeDetector(), samples, own="yaw") == 0
    assert run(NodDetector(), samples) == 0
