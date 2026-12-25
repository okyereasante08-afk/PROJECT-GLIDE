"""Stop signal for Jarvis (developed for this project).

The camera loop runs on the main thread; Jarvis runs its model calls and actions on a
background thread. The main thread sets the StopSignal when the user shakes their head
(gestures.HeadShakeDetector) or presses a stop hotkey; the executor sets it when the
physical mouse moves. Jarvis checks it before every single action, so a stop never waits
for a slow model reply.
"""
import threading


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
