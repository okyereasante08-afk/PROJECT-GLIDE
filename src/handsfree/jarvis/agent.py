"""Jarvis agent loop (developed for this project).

    for each step (at most max_steps):
        stop?  -> screenshot (overlays hidden, downscaled)
        stop?  -> ask the model for ONE next action          (slow: seconds)
        stop?  -> validate it (actions.parse_action)
               -> same action as the last (max_repeats - 1) steps? -> stop ("stuck")
               -> the same click as the step before? -> skip it once and tell the model
                  (a click with no visible effect has usually worked, e.g. focused a box)
               -> show the marker; risk check (risk.py): risky -> wait for a double nod,
                  password field -> stop; in confirm mode every step waits for the nod;
                  then do it (or only show it, in dry run)
               -> wait a moment for the screen to react (longer after clicks and Enter)
    until the model says "done", the user stops it, or the step limit is reached.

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
from .risk import UiaInspector, assess
from .safety import StopSignal
from .usage_log import UsageLog

MAX_INVALID_IN_A_ROW = 3
CLICK_KINDS = {"click", "double_click", "right_click"}
SKIPPED_REPEAT = ("NOT done: same click as the step before. A click with no visible "
                  "change has usually worked (e.g. the box is now focused): do the next "
                  "step instead (e.g. type). If it was an item in a list (a song, a "
                  "file), one click only selected it: double_click it or press Enter "
                  "to play or open it.")
NO_INTERNET = "No internet \u2014 check Wi-Fi"
SLOW_INTERNET = "The model took too long to answer (slow internet?)"
# Connection-failure exception names across the SDKs we use (anthropic, google-genai via
# httpx, requests). Matched by name so this module needs none of those packages.
_TIMEOUT_NAMES = {"APITimeoutError", "ReadTimeout", "ConnectTimeout", "TimeoutException",
                  "Timeout", "TimeoutError"}
_CONNECTION_NAMES = {"APIConnectionError", "ConnectError", "ConnectionError", "gaierror",
                     "NetworkError", "ConnectionResetError", "ConnectionRefusedError"}


def describe_error(exc):
    """Short, plain message for a failed model call. Network failures (the laptop is
    offline, or DNS fails: "getaddrinfo failed") become NO_INTERNET; anything else keeps
    its type and text so the developer can debug it. Looks through chained causes."""
    seen, e = [], exc
    while e is not None and len(seen) < 10:
        seen.append(type(e).__name__)
        e = e.__cause__ or e.__context__
    if any(n in _TIMEOUT_NAMES for n in seen):
        return SLOW_INTERNET
    if any(n in _CONNECTION_NAMES for n in seen):
        return NO_INTERNET
    return f"{type(exc).__name__}: {exc}"


class JarvisAgent:
    def __init__(self, backend, capture, screen_size, dry_run=config.JARVIS_DRY_RUN,
                 max_steps=config.JARVIS_MAX_STEPS, settle_s=config.JARVIS_SETTLE_S,
                 log=None, io=None, confirm=config.JARVIS_CONFIRM_STEPS,
                 confirm_timeout_s=config.JARVIS_CONFIRM_TIMEOUT_S,
                 max_repeats=config.JARVIS_MAX_REPEATS,
                 settle_long_s=config.JARVIS_SETTLE_LONG_S,
                 preview_s=config.JARVIS_PREVIEW_S, inspector="uia",
                 risk_confirm_s=config.JARVIS_RISK_CONFIRM_S,
                 risk_nods=config.JARVIS_RISK_NODS,
                 risk_nod_gap_s=config.JARVIS_RISK_NOD_GAP_S):
        """inspector: risk.UiaInspector-like object with context(action, point) for the
        stage-9 risk check; "uia" = the real one (if JARVIS_RISK_CHECK), None = no check."""
        self.backend, self.capture = backend, capture
        self.max_steps, self.settle_s, self.settle_long_s = max_steps, settle_s, settle_long_s
        self.max_repeats, self.confirm_timeout_s = max_repeats, confirm_timeout_s
        self.stop = StopSignal()
        self.events = queue.Queue()
        self._confirmed = threading.Event()
        self._awaiting = False
        if inspector == "uia":
            inspector = UiaInspector() if config.JARVIS_RISK_CHECK else None
        self.inspector, self.risk_confirm_s = inspector, risk_confirm_s
        self.risk_nods, self.risk_nod_gap_s = max(1, risk_nods), risk_nod_gap_s
        self.executor = ActionExecutor(
            screen_size, self.stop, dry_run=dry_run, io=io, on_preview=self._preview,
            confirm=self._confirm if confirm else None,
            preview_s=0.0 if confirm else preview_s,
            risk_check=self._risk_check if inspector is not None else None,
            ask_risky=self._ask_risky)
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

    @property
    def awaiting_confirm(self):
        """True while an action is shown and waits for the user's OK."""
        return self._awaiting

    def confirm(self):
        """Main thread: the user confirmed the shown action (double nod).
        Returns True if an action was waiting for it."""
        if not self._awaiting:
            return False
        self._awaiting = False          # one nod answers one ask, never two
        self._confirmed.set()
        return True

    def join(self, timeout=None):
        if self._thread:
            self._thread.join(timeout)

    def poll(self):
        """Main thread: all events since the last call, as (kind, data) tuples.
        kinds: 'status' (text), 'preview' (action, screen point), 'confirm' (action,
        screen point: waiting for the user's OK), 'finished' (outcome)."""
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

    def _risk_check(self, action, point):
        """Executor hook (Jarvis thread): stage-9 risk of this action, or None."""
        return assess(action, self.inspector.context(action, point))

    def _ask_risky(self, action, point, why):
        """Executor hook: a risky action waits for risk_nods separate double nods. Nods
        in the gap between them are ignored, so one long run of nodding counts once."""
        for i in range(1, self.risk_nods + 1):
            if i > 1:
                end = time.monotonic() + self.risk_nod_gap_s
                while time.monotonic() < end:
                    self.executor._check_stop()
                    time.sleep(0.05)
            self._confirm(action, point, why, timeout_s=self.risk_confirm_s,
                          nod=(i, self.risk_nods) if self.risk_nods > 1 else None)

    def _confirm(self, action, point, why=None, timeout_s=None, nod=None):
        """Executor hook (Jarvis thread): block until confirm(), a stop, or timeout.
        why: set when the action was flagged as risky (shown to the user).
        nod: (this nod, nods needed) for a risky action that needs more than one."""
        timeout_s = timeout_s or self.confirm_timeout_s
        self._confirmed.clear()
        self._awaiting = True
        self._emit("confirm", (action, point, why, nod))
        deadline = time.monotonic() + timeout_s
        try:
            while not self._confirmed.wait(0.05):
                self.executor._check_stop()
                if time.monotonic() > deadline:
                    self.stop.set(f"not confirmed within {timeout_s:g} s")
                    raise Stopped(self.stop.reason)
        finally:
            self._awaiting = False
        if nod and nod[0] < nod[1]:
            self._emit("status", f"Jarvis: nod {nod[0]} of {nod[1]} for "
                                 f"{action.describe()} - pause, then double nod again")
        else:
            self._emit("status", f"Jarvis: confirmed, doing {action.describe()}")

    def _check(self):
        if self.stop.is_set():
            raise Stopped(self.stop.reason)

    def _settle(self, action=None):
        slow = action is not None and (action.kind in CLICK_KINDS or (
            action.kind == "key" and "enter" in [k.lower() for k in action.keys]))
        end = time.monotonic() + max(self.settle_s, self.settle_long_s if slow else 0.0)
        while time.monotonic() < end:
            self._check()
            time.sleep(0.05)

    def _run(self, task):
        b = self.backend
        self.log.start_run(b.name, b.model, task)
        history, invalid, outcome = [], 0, "step limit reached"
        last, repeats = None, 0
        try:
            self.executor.begin()
            while self.step_no < self.max_steps:
                self.step_no += 1
                n = f"{self.step_no}/{self.max_steps}"
                self._check()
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
                repeats = repeats + 1 if action.describe() == last else 1
                last = action.describe()
                if self.max_repeats and repeats >= self.max_repeats:
                    self.log.step(decision.input_tokens, decision.output_tokens, model_s,
                                  f"stuck: {last}", decision.model)
                    outcome = f"stuck: '{last}' {repeats} times in a row"
                    break
                if repeats == 2 and action.kind in CLICK_KINDS:
                    self.log.step(decision.input_tokens, decision.output_tokens, model_s,
                                  f"skipped repeat: {last}", decision.model)
                    history.append(f"step {self.step_no}: {last} {SKIPPED_REPEAT}")
                    self._emit("status", f"Jarvis {n}: skipped repeated {last}"
                               + (f"\n    why: {action.reason}" if action.reason else ""))
                    continue
                self.log.step(decision.input_tokens, decision.output_tokens, model_s,
                              action.describe(), decision.model)
                history.append(f"step {self.step_no}: {action.describe()}")
                self._emit("status", f"Jarvis {n}: {action.describe()}"
                           + (f"\n    why: {action.reason}" if action.reason else ""))
                if self.executor.execute(action, shot.size):
                    outcome = f"done: {action.text}"
                    break
                self._settle(action)
        except Stopped as e:
            outcome = f"stopped: {e}"
        except pyautogui.FailSafeException:
            outcome = "stopped: mouse moved to a screen corner (failsafe)"
        except Exception as e:  # a backend/network error must not kill the app
            outcome = f"error: {describe_error(e)}"
            if not outcome.endswith(f"{type(e).__name__}: {e}"):
                print(f"  (details: {type(e).__name__}: {e})")
        finally:
            self.outcome = outcome
            self.log.end_run(outcome)
            self._emit("finished", outcome)
