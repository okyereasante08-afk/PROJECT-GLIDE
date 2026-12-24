"""Stop signals for Jarvis (developed for this project).

The camera loop runs on the main thread; Jarvis will run its model calls and actions on a
background thread. The main thread feeds StopMonitor every frame and, when it returns a
reason, sets a StopSignal. Jarvis checks that signal before every single action, so a stop
never waits for a slow model reply.

Stop reasons:
  - "head shake"   quick left-right-left shake (detected by gestures.HeadShakeDetector)
  - "looked away"  head beyond JARVIS_AWAY_YAW/PITCH_DEG for JARVIS_AWAY_HOLD_S
  - "no face"      face not visible for JARVIS_NO_FACE_HOLD_S (e.g. user turned right away)
Hotkey, toolbar STOP button and the step limit call StopSignal.set() directly.
"""
import threading

from .. import config


def is_turned_away(yaw, pitch, neutral, yaw_deg=None, pitch_deg=None):
    """Head turned beyond Jarvis's own look-away limits (degrees from neutral)."""
    yaw_deg = config.JARVIS_AWAY_YAW_DEG if yaw_deg is None else yaw_deg
    pitch_deg = config.JARVIS_AWAY_PITCH_DEG if pitch_deg is None else pitch_deg
    return abs(yaw - neutral[0]) > yaw_deg or abs(pitch - neutral[1]) > pitch_deg


class StopMonitor:
    def __init__(self, away_hold_s=None, no_face_hold_s=None):
        self.away_hold_s = (config.JARVIS_AWAY_HOLD_S if away_hold_s is None
                            else away_hold_s)
        self.no_face_hold_s = (config.JARVIS_NO_FACE_HOLD_S if no_face_hold_s is None
                               else no_face_hold_s)
        self.reset()

    def reset(self):
        self.away_since = None
        self.lost_since = None

    def update(self, face_seen, looking_away, shook, t):
        """One camera frame. Returns a stop reason (str) or None.
        Hold times ignore glances and one-frame tracking glitches."""
        if shook:
            return "head shake"
        if not face_seen:
            self.away_since = None
            if self.lost_since is None:
                self.lost_since = t
            return "no face" if t - self.lost_since >= self.no_face_hold_s else None
        self.lost_since = None
        if not looking_away:
            self.away_since = None
            return None
        if self.away_since is None:
            self.away_since = t
        return "looked away" if t - self.away_since >= self.away_hold_s else None


class StopSignal:
    """Thread-safe stop flag that remembers the first reason given."""

    def __init__(self):
        self._event = threading.Event()
        self._lock = threading.Lock()
        self.reason = None

    def set(self, reason):
        with self._lock:
            if not self._event.is_set():
                self.reason = reason
                self._event.set()

    def is_set(self):
        return self._event.is_set()

    def clear(self):
        with self._lock:
            self.reason = None
            self._event.clear()
