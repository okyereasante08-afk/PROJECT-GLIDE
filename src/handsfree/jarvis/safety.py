"""Stop signals for Jarvis (developed for this project).

The camera loop runs on the main thread; Jarvis will run its model calls and actions on a
background thread. The main thread feeds StopMonitor every frame and, when it returns a
reason, sets a StopSignal. Jarvis checks that signal before every single action, so a stop
never waits for a slow model reply.

Stop reasons:
  - "head shake"   quick left-right-left shake (detected by gestures.HeadShakeDetector)
  - "looked away"  head turned well away from the screen for JARVIS_STOP_HOLD_S
  - "no face"      face not visible for JARVIS_STOP_HOLD_S (e.g. user turned right away)
Hotkey, toolbar STOP button and the step limit call StopSignal.set() directly.
"""
import threading

from .. import config


class StopMonitor:
    def __init__(self, hold_s=config.JARVIS_STOP_HOLD_S):
        self.hold_s = hold_s
        self.reset()

    def reset(self):
        self.away_since = None

    def update(self, face_seen, looking_away, shook, t):
        """One camera frame. Returns a stop reason (str) or None.
        A short hold time ignores one-frame tracking glitches."""
        if shook:
            return "head shake"
        if face_seen and not looking_away:
            self.away_since = None
            return None
        if self.away_since is None:
            self.away_since = t
        if t - self.away_since >= self.hold_s:
            return "no face" if not face_seen else "looked away"
        return None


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
