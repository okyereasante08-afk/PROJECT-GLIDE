"""Scripted stand-in for a model: replays fixed actions and ignores the screenshot.

Used to test the whole Jarvis loop (stop controls, step limit, logging, markers) without
any model, internet or cost. Coordinates are in screenshot pixels (default 1280x720).
"""
import time

from .base import Decision

DEMO_SCRIPT = [
    {"action": "click", "x": 640, "y": 706, "reason": "taskbar: open the browser"},
    {"action": "wait", "seconds": 1, "reason": "let it open"},
    {"action": "key", "keys": "ctrl+l", "reason": "focus the address bar"},
    {"action": "type", "text": "KNUST", "reason": "search text"},
    {"action": "key", "keys": "enter", "reason": "search"},
    {"action": "scroll", "x": 640, "y": 400, "amount": -3, "reason": "look at the results"},
    {"action": "done", "text": "Demo script finished (nothing was really clicked in dry run)."},
]


class ScriptedBackend:
    name, model = "fake", "scripted"

    def __init__(self, script=None, think_s=1.5, sleep=time.sleep):
        """think_s: pretend model time per step, so stop gestures can be tried mid-task."""
        self.script = list(DEMO_SCRIPT if script is None else script)
        self.think_s, self._sleep = think_s, sleep
        self.calls = 0

    def next_action(self, task, shot, history):
        if self.think_s:
            self._sleep(self.think_s)
        i, self.calls = self.calls, self.calls + 1
        action = self.script[i] if i < len(self.script) else {
            "action": "done", "text": "Script ended."}
        return Decision(action=dict(action), input_tokens=0, output_tokens=0)
