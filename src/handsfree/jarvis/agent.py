"""Jarvis agent loop (developed for this project).

    for each step (at most max_steps):
        stop?  -> user watching? (else wait) -> screenshot (overlays hidden, downscaled)
        stop?  -> ask the model for ONE next action          (slow: seconds)
        stop?  -> validate it (actions.parse_action)
               -> user watching? (else wait; after a long wait drop the action and
                  start the step again with a fresh screenshot)
               -> show the marker, then do it (or only show it, in dry run)
               -> wait a moment for the screen to react
    until the model says "done", the user stops it, or the step limit is reached.
    A dropped action still uses up a step, so the step limit also caps model calls.

Runs on a background thread so the camera loop (and with it the stop gestures) keeps
running while the model thinks. The thread never touches the Tk windows: it puts events
on a queue, and the main loop calls poll() each frame to show them.
"""
import queue
import threading
import time

import pyautogui

from .. import config
from .actions import ActionError, ActionExecutor, Stopped, parse_action
from .safety import StopSignal, Supervision
from .usage_log import UsageLog

MAX_INVALID_IN_A_ROW = 3


class JarvisAgent:
    def __init__(self, backend, capture, screen_size, dry_run=config.JARVIS_DRY_RUN,
                 max_steps=config.JARVIS_MAX_STEPS, settle_s=config.JARVIS_SETTLE_S,
                 log=None, io=None):
        self.backend, self.capture = backend, capture
        self.max_steps, self.settle_s = max_steps, settle_s
        self.stop = StopSignal()
        self.supervision = Supervision()   # main thread: is the user watching?
        self.events = queue.Queue()
        self.executor = ActionExecutor(screen_size, self.stop, dry_run=dry_run, io=io,
                                       on_preview=self._preview,
                                       supervision=self.supervision,
                                       on_wait=self._on_wait)
        self.log = log or UsageLog()
        self.step_no = 0
        self.outcome = None
        self._thread = None

    @property
    def running(self):
        return self._thread is not None and self._thread.is_alive()

    def start(self, task):
        if self.running:
            return False
        self.stop.clear()
        self.step_no, self.outcome = 0, None
        self._thread = threading.Thread(target=self._run, args=(task,), daemon=True,
                                        name="jarvis")
        self._thread.start()
        return True

    def request_stop(self, reason):
        if self.running:
            self.stop.set(reason)

    def join(self, timeout=None):
        if self._thread:
            self._thread.join(timeout)

    def poll(self):
        """Main thread: all events since the last call, as (kind, data) tuples.
        kinds: 'status' (text), 'preview' (action, screen point), 'finished' (outcome)."""
        out = []
        while True:
            try:
                out.append(self.events.get_nowait())
            except queue.Empty:
                return out

    # ----- background thread -----
    def _emit(self, kind, data):
        self.events.put((kind, data))

    def _preview(self, action, point):
        self._emit("preview", (action, point))

    def _on_wait(self, reason):
        if reason:
            self._emit("status", f"Jarvis waiting ({reason}): look back at the screen")
        else:
            self._emit("status", "Jarvis: you are back, continuing")

    def _check(self):
        if self.stop.is_set():
            raise Stopped(self.stop.reason)

    def _settle(self):
        end = time.monotonic() + self.settle_s
        while time.monotonic() < end:
            self._check()
            time.sleep(0.05)

    def _run(self, task):
        b = self.backend
        self.log.start_run(b.name, b.model, task)
        history, invalid, outcome = [], 0, "step limit reached"
        try:
            self.executor.begin()
            while self.step_no < self.max_steps:
                self.step_no += 1
                n = f"{self.step_no}/{self.max_steps}"
                self._check()
                self.executor.await_watching()   # screenshots only while watched
                shot = self.capture.capture()
                self._check()
                self._emit("status", f"Jarvis {n}: thinking...")
                t0 = time.perf_counter()
                decision = b.next_action(task, shot, list(history))
                model_s = time.perf_counter() - t0
                self._check()
                try:
                    if decision.error:
                        raise ActionError(decision.error)
                    action = parse_action(decision.action, shot.size)
                except ActionError as e:
                    invalid += 1
                    history.append(f"step {self.step_no}: INVALID reply ({e})")
                    self.log.step(decision.input_tokens, decision.output_tokens, model_s,
                                  f"invalid: {e}", decision.model)
                    if invalid >= MAX_INVALID_IN_A_ROW:
                        outcome = f"error: {invalid} invalid replies in a row"
                        break
                    continue
                invalid = 0
                waited = self.executor.await_watching()
                if waited > config.JARVIS_RESHOOT_AFTER_S:
                    # The screen may have changed while the user looked away.
                    self.log.step(decision.input_tokens, decision.output_tokens, model_s,
                                  f"dropped after {waited:.1f} s wait: {action.describe()}",
                                  decision.model)
                    history.append(f"step {self.step_no}: (not done: user looked away;"
                                   " new screenshot)")
                    continue
                self.log.step(decision.input_tokens, decision.output_tokens, model_s,
                              action.describe(), decision.model)
                history.append(f"step {self.step_no}: {action.describe()}")
                self._emit("status", f"Jarvis {n}: {action.describe()}")
                if self.executor.execute(action, shot.size):
                    outcome = f"done: {action.text}"
                    break
                self._settle()
        except Stopped as e:
            outcome = f"stopped: {e}"
        except pyautogui.FailSafeException:
            outcome = "stopped: mouse moved to a screen corner (failsafe)"
        except Exception as e:  # a backend/network error must not kill the app
            outcome = f"error: {type(e).__name__}: {e}"
        finally:
            self.outcome = outcome
            self.log.end_run(outcome)
            self._emit("finished", outcome)
