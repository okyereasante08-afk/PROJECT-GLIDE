"""Head gestures (developed for this project, not a pretrained model).

NodDetector: a deliberate "double nod" (two quick up-down nods, head pitch). Toggles
head-scroll mode.
HeadShakeDetector: a quick "no" head shake (left-right-left, head yaw). Pauses/resumes
head control, and stops Jarvis while it is running.

Both are built on the same idea (_Swings):
  - A slowly-moving baseline follows the head angle, so ordinary looking around the
    screen does not count: only QUICK movements away from the baseline do.
  - A "swing" starts when the angle moves more than `amplitude` degrees from the
    baseline, and counts only if the head comes back within `max_duration` s.
    Holding the head turned (e.g. looking at the edge of the screen) is not a swing.
  - Double nod = two swings in the SAME direction within `window` s. A single nod that
    overshoots (down, then briefly up past neutral) gives one down and one up swing,
    so it does not trigger by itself.
  - Shake = `count` swings in ALTERNATING directions within `window` s.
  - Axis check: head-pose angles are not perfectly separate (a strong nod also makes the
    measured yaw wobble), so a gesture only counts if its own axis moved at least
    `dominance` times as much as the other axis while it was made (shake: 1.5x, strict;
    nod: 1.0x). Only applied when the other angle is passed in.
"""
import math
from collections import deque

from . import config


class _Swings:
    """Tracks quick swings of one head angle away from its slow baseline."""
    RETURN_FRACTION = 0.4  # swing ends when the angle is back within 40 % of the amplitude

    def __init__(self, amplitude, max_duration, window, baseline_tau, count, dominance):
        self.amplitude, self.max_duration = amplitude, max_duration
        self.window, self.baseline_tau, self.count = window, baseline_tau, count
        self.dominance = dominance
        self.gesture_start = None  # start time of the last detected gesture
        self.rejected = 0          # gestures refused by the axis check (for tuning)
        self.reset()

    def reset(self):
        self.baseline = None
        self.excursion = None   # (sign, start time) while the head is away from baseline
        self.swings = deque()   # (start time, end time, sign) of completed swings
        self.samples = deque()  # (time, own angle, other angle) for the axis check
        self._last_t = None
        self._rejected_start = None

    def _track(self, angle, t, other=None):
        """Update the baseline and the list of completed swings."""
        if other is not None:
            self.samples.append((t, angle, other))
            while self.samples and t - self.samples[0][0] > self.window + self.max_duration:
                self.samples.popleft()
        if self.baseline is None:
            self.baseline, self._last_t = angle, t
            return
        dt, self._last_t = max(t - self._last_t, 0.0), t
        dev = angle - self.baseline

        if self.excursion is None:
            if abs(dev) > self.amplitude:
                self.excursion = (math.copysign(1, dev), t)
            else:  # follow slow changes only while the head is near the baseline
                self.baseline += (1 - math.exp(-dt / self.baseline_tau)) * dev
        else:
            sign, start = self.excursion
            if sign * dev < self.RETURN_FRACTION * self.amplitude:  # came back
                self.excursion = None
                if t - start <= self.max_duration:
                    self.swings.append((start, t, sign))
                if sign * dev < -self.amplitude:  # overshot straight into the other side
                    self.excursion = (-sign, t)
            elif t - start > self.max_duration:  # held turned: not a swing, new baseline
                self.excursion = None
                self.baseline = angle

        while self.swings and t - self.swings[0][0] > self.window:
            self.swings.popleft()

    def axis_ratio(self, since):
        """How much this axis moved compared with the other one since `since`
        (range / range). None if the other angle was not supplied."""
        span = [(a, o) for t, a, o in self.samples if t >= since - 0.1]
        if len(span) < 2:
            return None
        own = max(a for a, _ in span) - min(a for a, _ in span)
        other = max(o for _, o in span) - min(o for _, o in span)
        return own / max(other, 1e-6)

    def _fire(self, swings):
        start = min(s[0] for s in swings)
        ratio = self.axis_ratio(start)
        if ratio is not None and ratio < self.dominance:
            if self._rejected_start != start:      # count each refused gesture once
                self._rejected_start = start
                self.rejected += 1
            return False
        self.gesture_start = start
        self.swings.clear()
        return True


class NodDetector(_Swings):
    def __init__(self, amplitude=config.NOD_AMPLITUDE_DEG,
                 max_duration=config.NOD_MAX_DURATION_S, window=config.NOD_WINDOW_S,
                 baseline_tau=config.NOD_BASELINE_TAU_S, count=2,
                 dominance=config.NOD_AXIS_DOMINANCE):
        super().__init__(amplitude, max_duration, window, baseline_tau, count, dominance)

    def update(self, pitch, t, yaw=None):
        """Feed one pitch sample (degrees) at time t (s); pass yaw too for the axis check.
        Returns True on a double nod."""
        self._track(pitch, t, yaw)
        for sign in (1, -1):
            if sum(1 for s in self.swings if s[2] == sign) >= self.count:
                return self._fire(self.swings)
        return False


class HeadShakeDetector(_Swings):
    def __init__(self, amplitude=config.SHAKE_AMPLITUDE_DEG,
                 max_duration=config.SHAKE_MAX_DURATION_S, window=config.SHAKE_WINDOW_S,
                 baseline_tau=config.SHAKE_BASELINE_TAU_S, count=config.SHAKE_COUNT,
                 dominance=config.SHAKE_AXIS_DOMINANCE):
        super().__init__(amplitude, max_duration, window, baseline_tau, count, dominance)

    def update(self, yaw, t, pitch=None):
        """Feed one yaw sample (degrees) at time t (s); pass pitch too for the axis check.
        Returns True on a head shake."""
        self._track(yaw, t, pitch)
        last = list(self.swings)[-self.count:]
        if len(last) == self.count and all(a[2] != b[2] for a, b in zip(last, last[1:])):
            return self._fire(last)
        return False


class HeadScroll:
    """Head-scroll mode: head tilted up/down from where it was when the mode started
    scrolls up/down; the further the tilt, the faster. Small tilts (dead zone) do nothing.
    Returns whole wheel notches to send each frame."""

    def __init__(self, deadzone=config.HEAD_SCROLL_DEADZONE_DEG,
                 full_deg=config.HEAD_SCROLL_RANGE_DEG,
                 max_rate=config.HEAD_SCROLL_MAX_NOTCHES_S,
                 exponent=config.HEAD_SCROLL_EXPONENT):
        self.deadzone, self.full_deg = deadzone, full_deg
        self.max_rate, self.exponent = max_rate, exponent
        self.active = False
        self.anchor = None      # screen point being scrolled (cursor is frozen there)
        self.ref_pitch = 0.0
        self._accum = 0.0

    def start(self, anchor, ref_pitch):
        self.active, self.anchor, self.ref_pitch, self._accum = True, anchor, ref_pitch, 0.0

    def stop(self):
        self.active, self.anchor, self._accum = False, None, 0.0

    def rate(self, pitch):
        """Signed notches per second (+ = scroll up, head tilted up)."""
        mag = abs(pitch - self.ref_pitch) - self.deadzone
        if mag <= 0:
            return 0.0
        u = min(mag / max(self.full_deg - self.deadzone, 1e-6), 1.0)
        return math.copysign(self.max_rate * u ** self.exponent, pitch - self.ref_pitch)

    def notches(self, pitch, dt):
        if not self.active:
            return 0
        self._accum += self.rate(pitch) * dt
        n = int(self._accum)  # truncates toward zero for both directions
        self._accum -= n
        return n
