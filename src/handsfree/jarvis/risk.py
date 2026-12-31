"""Risky-action check for Jarvis (stage 9; rule-based, developed for this project).

Before each action, the code (not the model) looks at what the action would touch and
decides:
    None     ordinary action: go ahead
    "ask"    pause and show it; the user must double nod to allow it, shake = stop
    "block"  never done by Jarvis (typing into a password field): the task stops

What it looks at (Windows UI Automation, the accessibility interface screen readers use):
    click   name of the element under the click point ("Send", "Delete", "Pay" ...)
    type    whether the focused box is a password field; card-like numbers (Luhn check)
    key     Delete / Shift+Delete / Alt+F4 / Ctrl+Enter; Enter in a chat or mail app
            (in WhatsApp, Enter sends the message)
plus the model's own reason for clicks and keys ("I'll click Send").

This is a word list, not a trained model: it will miss risky actions whose buttons have
other names (or none), and flag some harmless ones. The model rule to stop before risky
actions stays as a second layer; the stop gestures are the last one.
"""
import re
import threading
from dataclasses import dataclass

# Element names (whole words, case-insensitive) that make a click risky.
RISKY_NAME_WORDS = (
    "send", "delete", "remove", "discard", "erase", "pay", "payment", "buy",
    "purchase", "checkout", "check out", "place order", "order now", "post", "publish",
    "submit", "install", "uninstall", "sign in", "log in", "login", "transfer", "withdraw",
    "share", "reply all", "empty recycle bin", "reset", "factory reset")
# (Not "forward" or "format": Chrome's Forward button and Word's Format Painter.)
PASSWORD_NAME_WORDS = ("password", "passcode", "pin")
MAX_LABEL_CHARS = 60   # longer element "names" are text-box contents, not button labels
# Narrower list for the model's free-text reason (it also says "submit the search").
RISKY_REASON_WORDS = (
    "send", "delete", "remove", "pay", "payment", "buy", "purchase", "checkout", "post",
    "publish", "install", "uninstall", "transfer", "withdraw", "empty recycle bin")
RISKY_KEYS = {"delete", "del", "shift+delete", "shift+del", "alt+f4", "ctrl+enter",
              "ctrl+shift+delete", "ctrl+shift+del"}
# Window-title words of apps where Enter sends a message or email.
SEND_APP_WORDS = ("whatsapp", "outlook", "gmail", "mail", "telegram", "messenger", "teams",
                  "discord", "slack", "signal", "instagram", "facebook", "linkedin")


@dataclass
class Context:
    """What UI Automation reported (empty strings / None when it could not tell)."""
    element_name: str = ""          # element under the click point
    focus_name: str = ""            # focused element (where typing goes)
    focus_is_password: bool = None
    window_title: str = ""          # foreground window


@dataclass(frozen=True)
class Risk:
    level: str    # "ask" or "block"
    why: str      # shown to the user


def _has_word(text, words):
    text = (text or "").lower()
    for w in words:
        if re.search(r"(?<![a-z])" + re.escape(w) + r"(?![a-z])", text):
            return w
    return None


def luhn_ok(digits):
    total, odd = 0, False
    for ch in reversed(digits):
        d = int(ch)
        if odd:
            d = d * 2 - 9 if d > 4 else d * 2
        total, odd = total + d, not odd
    return total % 10 == 0


def looks_like_card(text):
    """13-19 digits (spaces/dashes allowed) that pass the Luhn checksum."""
    for m in re.finditer(r"(?:\d[ -]?){13,19}", text or ""):
        digits = re.sub(r"\D", "", m.group(0))
        if 13 <= len(digits) <= 19 and luhn_ok(digits):
            return True
    return False


def _norm_keys(keys):
    """parse_action gives a tuple like ('shift', 'delete'); also accept 'shift+delete'."""
    if isinstance(keys, (tuple, list)):
        keys = "+".join(keys)
    return "+".join(k.strip() for k in str(keys or "").lower().split("+"))


def assess(action, ctx):
    """Return a Risk for this action, or None if it is ordinary."""
    k = action.kind
    reason = action.reason or ""
    in_send_app = _has_word(ctx.window_title, SEND_APP_WORDS)
    if k == "type":
        if ctx.focus_is_password or _has_word(ctx.focus_name, PASSWORD_NAME_WORDS):
            return Risk("block", "the box is a password field; type passwords yourself")
        if looks_like_card(action.text):
            return Risk("ask", "the text looks like a card number")
        if in_send_app and "\n" in (action.text or ""):
            return Risk("ask", f"pressing Enter in {ctx.window_title[:40]!r} may send it")
        return None
    if k in ("click", "double_click", "right_click"):
        # Text boxes report their whole text as the name: only short names are labels.
        name = ctx.element_name if len(ctx.element_name) <= MAX_LABEL_CHARS else ""
        w = _has_word(name, RISKY_NAME_WORDS)
        if w:
            return Risk("ask", f"the button is named {ctx.element_name[:40]!r}")
        w = _has_word(reason, RISKY_REASON_WORDS)
        if w:
            return Risk("ask", f"Jarvis says it will {w}")
        return None
    if k == "key":
        keys = _norm_keys(action.keys)
        if keys in RISKY_KEYS:
            return Risk("ask", f"{keys} can delete or close things")
        if keys == "enter" and in_send_app:
            return Risk("ask", f"Enter in {ctx.window_title[:40]!r} may send a message")
        w = _has_word(reason, RISKY_REASON_WORDS)
        if w:
            return Risk("ask", f"Jarvis says it will {w}")
    return None


class UiaInspector:
    """Looks up the Context for an action. COM objects belong to the thread that made
    them, and each Jarvis task runs on a new thread, so the UI Automation object is
    (re)created on the calling thread (first lookup ~1 s, later ones ~10-20 ms, measured
    2026-12-31). Any failure gives an empty Context: the check then relies on the model's
    reason and the key rules only."""

    def __init__(self):
        self._uia = self._mod = self._thread = None
        self.error = None

    def _ensure(self):
        me = threading.get_ident()
        if self._thread != me and self.error is None:
            try:
                import comtypes
                import comtypes.client
                from ..targets import _load_uia
                comtypes.CoInitialize()
                self._mod = _load_uia()
                self._uia = comtypes.client.CreateObject(
                    self._mod.CUIAutomation, interface=self._mod.IUIAutomation)
                self._thread = me
            except Exception as e:   # no UI Automation: check runs on reasons/keys only
                self.error, self._uia = e, None
        return self._uia is not None and self._thread == me

    def context(self, action, point):
        ctx = Context(window_title=foreground_title())
        if not self._ensure():
            return ctx
        try:
            if point is not None and action.kind in ("click", "double_click", "right_click"):
                el = self._uia.ElementFromPoint(self._mod.tagPOINT(int(point[0]), int(point[1])))
                ctx.element_name = el.CurrentName or ""
            if action.kind in ("type", "key"):
                f = self._uia.GetFocusedElement()
                ctx.focus_name = f.CurrentName or ""
                ctx.focus_is_password = bool(f.CurrentIsPassword)
        except Exception:
            pass   # element vanished mid-query etc.
        return ctx


def foreground_title():
    try:
        import ctypes
        user32 = ctypes.windll.user32
        hwnd = user32.GetForegroundWindow()
        buf = ctypes.create_unicode_buffer(256)
        user32.GetWindowTextW(hwnd, buf, 256)
        return buf.value
    except Exception:
        return ""
