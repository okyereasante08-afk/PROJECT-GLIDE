"""Jarvis actions: check what the model asked for, then do it (or only show it).

Every model backend turns its reply into a plain dict, e.g.
    {"action": "click", "x": 640, "y": 360, "reason": "Chrome icon on the taskbar"}
with x, y in SCREENSHOT pixels (the screenshot sent to the model is downscaled).
parse_action() rejects anything malformed or out of range, so a confused or manipulated
model reply can never reach PyAutoGUI unchecked. ActionExecutor then scales the point to
real screen pixels and performs it, checking the stop signal before every action and
between typed chunks.

Action kinds:
    click / double_click / right_click / move   x, y
    type      text           (typed into whatever has keyboard focus)
    key       keys           e.g. "enter" or "ctrl+l" (all keys pressed together)
    scroll    x, y, amount   wheel notches, + = up
    wait      seconds        let a page or app load
    done      text           task finished (or impossible); text = message to the user
"""
import math
import time
from dataclasses import dataclass

import pyautogui

from .. import config
from ..mouse_control import _wheel, clamp_off_corners

POINT_KINDS = {"click", "double_click", "right_click", "move", "scroll"}
KINDS = POINT_KINDS | {"type", "key", "wait", "done"}
KEY_ALIASES = {"control": "ctrl", "return": "enter", "escape": "esc", "windows": "win",
               "super": "win", "cmd": "win", "meta": "win", "page_down": "pagedown",
               "page_up": "pageup", "arrowup": "up", "arrowdown": "down",
               "arrowleft": "left", "arrowright": "right",
               # X11/xdotool names, as used by Claude's computer-use tool
               "super_l": "win", "super_r": "win", "control_l": "ctrl", "control_r": "ctrl",
               "alt_l": "alt", "alt_r": "alt", "shift_l": "shift", "shift_r": "shift",
               "prior": "pageup", "next": "pagedown", "kp_enter": "enter"}
MAX_KEYS = 4


class ActionError(ValueError):
    """The model's reply is not a valid, safe action."""


class Stopped(Exception):
    """The user (or a limit) stopped Jarvis."""


@dataclass(frozen=True)
class Action:
    kind: str
    x: int | None = None       # screenshot pixels
    y: int | None = None
    text: str = ""
    keys: tuple = ()
    amount: int = 0
    seconds: float = 0.0
    reason: str = ""

    def describe(self):
        if self.kind in POINT_KINDS:
            extra = f" {self.amount:+d}" if self.kind == "scroll" else ""
            return f"{self.kind}{extra} at ({self.x}, {self.y})"
        if self.kind == "type":
            return f"type {self.text!r}"
        if self.kind == "key":
            return "key " + "+".join(self.keys)
        if self.kind == "wait":
            return f"wait {self.seconds:.1f} s"
        return f"done: {self.text}"


def _int(data, name):
    value = data.get(name)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ActionError(f"'{name}' must be a number, got {value!r}")
    return int(round(value))


def parse_keys(value):
    """'ctrl+L' or ['ctrl', 'l'] -> ('ctrl', 'l'), only keys PyAutoGUI knows."""
    parts = value.split("+") if isinstance(value, str) else value
    if not isinstance(parts, (list, tuple)) or not parts:
        raise ActionError(f"bad keys {value!r}")
    keys = []
    for p in parts:
        if not isinstance(p, str) or not p.strip():
            raise ActionError(f"bad key {p!r}")
        k = p.strip().lower().replace(" ", "")
        k = KEY_ALIASES.get(k, k)
        if k not in pyautogui.KEYBOARD_KEYS:
            raise ActionError(f"unknown key {p!r}")
        keys.append(k)
    if len(keys) > MAX_KEYS:
        raise ActionError(f"too many keys at once: {keys}")
    return tuple(keys)


def parse_action(data, shot_size):
    """Validate a backend's dict. shot_size = (width, height) of the screenshot sent."""
    if not isinstance(data, dict):
        raise ActionError(f"expected a dict, got {type(data).__name__}")
    kind = str(data.get("action", "")).strip().lower()
    if kind not in KINDS:
        raise ActionError(f"unknown action {kind!r}")
    reason = str(data.get("reason", ""))[:200]
    fields = {"kind": kind, "reason": reason}

    if kind in POINT_KINDS:
        x, y = _int(data, "x"), _int(data, "y")
        w, h = shot_size
        if not (0 <= x < w and 0 <= y < h):
            raise ActionError(f"point ({x}, {y}) is outside the {w}x{h} screenshot")
        fields.update(x=x, y=y)
    if kind == "scroll":
        amount = _int(data, "amount")
        if amount == 0 or abs(amount) > config.JARVIS_MAX_SCROLL:
            raise ActionError(f"scroll amount must be 1..{config.JARVIS_MAX_SCROLL} notches")
        fields["amount"] = amount
    elif kind == "type":
        text = data.get("text")
        if not isinstance(text, str) or not text:
            raise ActionError("'type' needs non-empty text")
        if len(text) > config.JARVIS_MAX_TYPE_CHARS:
            raise ActionError(f"text longer than {config.JARVIS_MAX_TYPE_CHARS} characters")
        fields["text"] = text
    elif kind == "key":
        fields["keys"] = parse_keys(data.get("keys"))
    elif kind == "wait":
        s = data.get("seconds", 1.0)
        if isinstance(s, bool) or not isinstance(s, (int, float)) or s < 0:
            raise ActionError(f"bad wait time {s!r}")
        fields["seconds"] = float(min(s, config.JARVIS_MAX_WAIT_S))
    elif kind == "done":
        fields["text"] = str(data.get("text", ""))[:500]
    return Action(**fields)


def to_screen(x, y, shot_size, screen_size):
    """Screenshot pixel -> real screen pixel (centre of the matching area), kept off the
    PyAutoGUI failsafe corners."""
    (w, h), (sw, sh) = shot_size, screen_size
    sx = int(round((x + 0.5) * sw / w - 0.5))
    sy = int(round((y + 0.5) * sh / h - 0.5))
    return clamp_off_corners(sx, sy, sw, sh)


class PyAutoGuiIO:
    """The real mouse and keyboard. Tests replace this with a recorder."""

    def position(self):
        return tuple(pyautogui.position())

    def move(self, x, y):
        pyautogui.moveTo(x, y)

    def click(self, x, y, button="left", clicks=1):
        pyautogui.click(x, y, clicks=clicks, interval=0.1, button=button)

    def write(self, text):
        pyautogui.write(text, interval=0.02)

    def hotkey(self, keys):
        pyautogui.hotkey(*keys)

    def scroll(self, notches, x, y):
        pyautogui.moveTo(x, y)  # Windows scrolls whatever is under the cursor
        _wheel(notches * config.SCROLL_DELTA)

    def sleep(self, seconds):
        time.sleep(seconds)


class ActionExecutor:
    """Performs validated actions. In dry-run mode nothing is clicked or typed: each
    action is only logged and passed to on_preview(action, screen_point) so the app can
    draw a marker where Jarvis would have acted.

    Physical-mouse takeover: if the real cursor is found more than takeover_px away from
    where Jarvis last left it, the user has grabbed the mouse, and Jarvis stops.

    confirm: optional confirm(action, screen_point), called after the preview and before
    any real action (not in dry run). It blocks until the user confirms, or raises
    Stopped.

    preview_s: without confirm, pointing actions wait this long after the preview (the
    marker is on screen) before acting, so the user sees where Jarvis will act and can
    stop it.

    risk_check: optional risk_check(action, screen_point) -> risk.Risk or None (stage 9).
    "block" stops the task before the action; "ask" calls ask_risky(action, point, why),
    which blocks until the user has nodded (twice by default), or confirm(...) if there is
    no ask_risky."""

    def __init__(self, screen_size, stop, dry_run=config.JARVIS_DRY_RUN, io=None,
                 on_preview=None, takeover_px=config.TAKEOVER_PX, confirm=None,
                 preview_s=0.0, risk_check=None, ask_risky=None):
        self.screen_size, self.stop, self.dry_run = screen_size, stop, dry_run
        self.io = io or PyAutoGuiIO()
        self.on_preview = on_preview
        self.takeover_px = takeover_px
        self.confirm = confirm
        self.preview_s = preview_s
        self.risk_check, self.ask_risky = risk_check, ask_risky
        self.log = []   # (description, screen point or None, dry_run)
        self._expected = None   # where the cursor should be

    def begin(self):
        """Call at the start of a task: remember where the cursor is now."""
        self._expected = self.io.position()

    def _check_stop(self):
        if self.stop.is_set():
            raise Stopped(self.stop.reason)
        if self._expected is not None:
            x, y = self.io.position()
            if math.hypot(x - self._expected[0], y - self._expected[1]) > self.takeover_px:
                self.stop.set("physical mouse moved")
                raise Stopped(self.stop.reason)

    def _wait(self, seconds):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            self._check_stop()
            self.io.sleep(min(0.05, max(end - time.monotonic(), 0)))

    def execute(self, action, shot_size):
        """Do one action. Returns True if the task is finished ('done').
        Raises Stopped if the stop signal is set (before or during the action)."""
        self._check_stop()
        point = (to_screen(action.x, action.y, shot_size, self.screen_size)
                 if action.kind in POINT_KINDS else None)
        self.log.append((action.describe(), point, self.dry_run))
        if self.on_preview:
            self.on_preview(action, point)
        if action.kind == "done":
            return True
        if self.dry_run:
            return False
        risk = (self.risk_check(action, point)
                if self.risk_check and action.kind != "wait" else None)
        if risk is not None:
            self.log.append((f"risk {risk.level}: {risk.why}", point, False))
            if risk.level == "block":
                self.stop.set(f"not done ({action.describe()}): {risk.why}")
                raise Stopped(self.stop.reason)
        if risk is not None and self.ask_risky:   # risky: its own (stricter) approval
            self.ask_risky(action, point, risk.why)
            self._check_stop()
        elif self.confirm and action.kind != "wait":   # nothing to approve in a wait
            self.confirm(action, point, risk.why if risk else None)
            self._check_stop()
        elif risk is not None:          # nobody to ask: do not do it
            self.stop.set(f"not done ({action.describe()}): {risk.why}")
            raise Stopped(self.stop.reason)
        elif self.preview_s > 0 and point is not None:
            self._wait(self.preview_s)

        k = action.kind
        if point is not None:
            self._expected = point   # every pointing action leaves the cursor there
        if k == "move":
            self.io.move(*point)
        elif k == "click":
            self.io.click(*point)
        elif k == "double_click":
            self.io.click(*point, clicks=2)
        elif k == "right_click":
            self.io.click(*point, button="right")
        elif k == "scroll":
            self.io.scroll(action.amount, *point)
        elif k == "key":
            self.io.hotkey(action.keys)
        elif k == "type":
            n = config.JARVIS_TYPE_CHUNK
            for i in range(0, len(action.text), n):
                self._check_stop()
                self.io.write(action.text[i:i + n])
        elif k == "wait":
            self._wait(action.seconds)
        return False
