"""Stop and wait signals for Jarvis (developed for this project).

The camera loop runs on the main thread; Jarvis runs its model calls and actions on a
background thread. Every frame the main thread feeds StopMonitor, then:
  - sets a StopSignal when StopMonitor returns a stop reason, and
  - updates a Supervision flag ("is the user watching?").
Jarvis checks the stop signal before every action and waits on the supervision flag
before every screenshot and action, so it never acts while the user is not watching.

Stop (the run ends):
  - "head shake"        quick left-right-left shake (gestures.HeadShakeDetector)
  - "away for N s"      not watching for JARVIS_AWAY_TIMEOUT_S
Wait (the run pauses until the user looks back):
  - "looked away"       head beyond JARVIS_AWAY_YAW/PITCH_DEG for JARVIS_AWAY_HOLD_S
  - "no face"           face not visible for JARVIS_NO_FACE_HOLD_S
Hotkeys, the physical mouse and the step limit call StopSignal.set() directly.
"""
import threading

from .. import config


def is_turned_away(yaw, pitch, neutral, yaw_deg=None, pitch_deg=None):
    """Head turned beyond Jarvis's own look-away limits (degrees from neutral)."""
    yaw_deg = config.JARVIS_AWAY_YAW_DEG if yaw_deg is None else yaw_deg
    pitch_deg = config.JARVIS_AWAY_PITCH_DEG if pitch_deg is None else pitch_deg
    return abs(yaw - neutral[0]) > yaw_deg or abs(pitch - neutral[1]) > pitch_deg


class StopMonitor:
    """One update per camera frame. update() returns a stop reason or None;
    .waiting is None while the user is watching, else why Jarvis should wait."""

    def __init__(self, away_hold_s=None, no_face_hold_s=None, timeout_s=None):
        pick = lambda v, default: default if v is None else v
        self.away_hold_s = pick(away_hold_s, config.JARVIS_AWAY_HOLD_S)
        self.no_face_hold_s = pick(no_face_hold_s, config.JARVIS_NO_FACE_HOLD_S)
        self.timeout_s = pick(timeout_s, config.JARVIS_AWAY_TIMEOUT_S)
        self.reset()

    def reset(self):
        self.away_since = None   # when the user stopped watching (looked away or face lost)
        self.waiting = None

    def update(self, face_seen, looking_away, shook, t):
        if shook:
            return "head shake"
        if face_seen and not looking_away:
            self.reset()
            return None
        if self.away_since is None:
            self.away_since = t
        gone = t - self.away_since
        # Hold times ignore glances and one-frame tracking glitches.
        hold = self.away_hold_s if face_seen else self.no_face_hold_s
        if gone >= hold:
            self.waiting = "looked away" if face_seen else "no face"
        if gone >= self.timeout_s:
            return f"away for {self.timeout_s:.0f} s"
        return None


class Supervision:
    """Thread-safe "is the user watching?" flag. Set by the main thread every frame,
    waited on by the Jarvis thread."""

    def __init__(self):
        self._watching = threading.Event()
        self._watching.set()
        self.reason = None

    def update(self, waiting_reason):
        """waiting_reason: None = watching, else why not (shown in the status)."""
        if waiting_reason:
            self.reason = waiting_reason
            self._watching.clear()
        else:
            self._watching.set()
            self.reason = None

    def is_watching(self):
        return self._watching.is_set()

    def wait(self, timeout):
        """Block until the user watches again or timeout (s) passes. True if watching."""
        return self._watching.wait(timeout)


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
