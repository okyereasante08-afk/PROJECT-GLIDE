"""Tests for Jarvis action validation, coordinate scaling and execution.
A recording fake replaces the real mouse/keyboard, so nothing on screen moves."""
import pytest

from handsfree.jarvis.actions import (ActionError, ActionExecutor, Stopped, parse_action,
                                      parse_keys, to_screen)
from handsfree.jarvis.safety import StopSignal

SHOT = (1280, 720)
SCREEN = (1920, 1080)


class FakeIO:
    def __init__(self, stop_after_writes=None, stop=None):
        self.calls = []
        self.stop_after_writes, self.stop = stop_after_writes, stop

    pos = (0, 0)

    def position(self):
        return self.pos

    def move(self, x, y):
        self.calls.append(("move", x, y))

    def click(self, x, y, button="left", clicks=1):
        self.calls.append(("click", x, y, button, clicks))

    def write(self, text):
        self.calls.append(("write", text))
        if self.stop_after_writes and sum(c[0] == "write" for c in self.calls) >= \
                self.stop_after_writes:
            self.stop.set("head shake")   # user shakes head mid-typing

    def hotkey(self, keys):
        self.calls.append(("hotkey", keys))

    def scroll(self, notches, x, y):
        self.calls.append(("scroll", notches, x, y))

    def sleep(self, seconds):
        self.calls.append(("sleep",))


def run(data, dry_run=False, io=None, stop=None):
    stop = stop or StopSignal()
    io = io or FakeIO()
    ex = ActionExecutor(SCREEN, stop, dry_run=dry_run, io=io)
    finished = ex.execute(parse_action(data, SHOT), SHOT)
    return finished, io.calls, ex


# ----- validation -----
@pytest.mark.parametrize("bad", [
    "click 10 10",                                          # not a dict
    {"action": "format_disk"},                              # unknown kind
    {"action": "click", "x": 10},                           # missing y
    {"action": "click", "x": "10", "y": 5},                 # string number
    {"action": "click", "x": True, "y": 5},                 # bool is not a number
    {"action": "click", "x": 1280, "y": 5},                 # just outside the screenshot
    {"action": "click", "x": -1, "y": 5},
    {"action": "type", "text": ""},
    {"action": "type", "text": "a" * 301},
    {"action": "key", "keys": "ctrl+notakey"},
    {"action": "key", "keys": "ctrl+alt+shift+win+a"},      # too many at once
    {"action": "scroll", "x": 5, "y": 5, "amount": 0},
    {"action": "scroll", "x": 5, "y": 5, "amount": 100},
    {"action": "wait", "seconds": -1},
])
def test_rejects_bad_actions(bad):
    with pytest.raises(ActionError):
        parse_action(bad, SHOT)


def test_parse_keys_normalises_names():
    assert parse_keys("Control+L") == ("ctrl", "l")
    assert parse_keys(["Return"]) == ("enter",)
    assert parse_keys("Windows") == ("win",)


def test_wait_is_capped():
    assert parse_action({"action": "wait", "seconds": 60}, SHOT).seconds == 5.0


# ----- coordinate scaling -----
def test_to_screen_scales_and_avoids_failsafe_corners():
    assert to_screen(640, 360, SHOT, SCREEN) == (960, 540)          # centre -> centre
    assert to_screen(0, 0, SHOT, SCREEN) == (1, 1)                  # never (0, 0)
    assert to_screen(1279, 719, SHOT, SCREEN) == (1918, 1078)


# ----- execution -----
def test_click_goes_to_scaled_point():
    finished, calls, _ = run({"action": "click", "x": 640, "y": 360})
    assert not finished and calls == [("click", 960, 540, "left", 1)]


def test_other_actions():
    assert run({"action": "double_click", "x": 10, "y": 10})[1][0][4] == 2
    assert run({"action": "right_click", "x": 10, "y": 10})[1][0][3] == "right"
    assert run({"action": "key", "keys": "ctrl+l"})[1] == [("hotkey", ("ctrl", "l"))]
    assert run({"action": "scroll", "x": 640, "y": 360, "amount": -3})[1] == [
        ("scroll", -3, 960, 540)]


def test_typing_is_chunked():
    _, calls, _ = run({"action": "type", "text": "KNUST admissions 2026"})  # 21 chars
    assert [c[1] for c in calls] == ["KNUST admi", "ssions 202", "6"]


def test_done_finishes_without_touching_anything():
    finished, calls, _ = run({"action": "done", "text": "Search results are open."})
    assert finished and calls == []


def test_dry_run_never_touches_mouse_or_keyboard():
    seen = []
    io, stop = FakeIO(), StopSignal()
    ex = ActionExecutor(SCREEN, stop, dry_run=True, io=io,
                        on_preview=lambda a, p: seen.append((a.kind, p)))
    for d in [{"action": "click", "x": 640, "y": 360}, {"action": "type", "text": "hi"},
              {"action": "key", "keys": "enter"}, {"action": "wait", "seconds": 2}]:
        ex.execute(parse_action(d, SHOT), SHOT)
    assert io.calls == []
    assert seen[0] == ("click", (960, 540)) and len(ex.log) == 4


def test_stop_before_action():
    stop = StopSignal()
    stop.set("looked away")
    with pytest.raises(Stopped, match="looked away"):
        run({"action": "click", "x": 5, "y": 5}, stop=stop)


def test_stop_during_typing_halts_after_current_chunk():
    stop = StopSignal()
    io = FakeIO(stop_after_writes=1, stop=stop)
    with pytest.raises(Stopped):
        run({"action": "type", "text": "a" * 50}, io=io, stop=stop)
    assert sum(c[0] == "write" for c in io.calls) == 1   # 10 chars typed, not 50


def test_physical_mouse_takeover_stops_jarvis():
    io, stop = FakeIO(), StopSignal()
    ex = ActionExecutor(SCREEN, stop, dry_run=False, io=io)
    ex.begin()
    ex.execute(parse_action({"action": "key", "keys": "enter"}, SHOT), SHOT)
    io.pos = (500, 500)               # user grabs the mouse
    with pytest.raises(Stopped, match="physical mouse"):
        ex.execute(parse_action({"action": "key", "keys": "enter"}, SHOT), SHOT)
    assert stop.is_set()


def test_own_cursor_moves_are_not_a_takeover():
    io, stop = FakeIO(), StopSignal()
    ex = ActionExecutor(SCREEN, stop, dry_run=False, io=io)
    ex.begin()
    ex.execute(parse_action({"action": "click", "x": 640, "y": 360}, SHOT), SHOT)
    io.pos = (960, 540)               # the click left the real cursor there
    ex.execute(parse_action({"action": "key", "keys": "enter"}, SHOT), SHOT)
    assert not stop.is_set()


def test_typing_pauses_while_user_looks_away():
    from handsfree.jarvis.safety import Supervision
    sup, waits = Supervision(), []

    class LookAwayAfterFirstChunk(FakeIO):
        def write(self, text):
            super().write(text)
            if len(self.calls) == 1:
                sup.update("looked away")
                import threading
                threading.Timer(0.1, sup.update, args=(None,)).start()

    io = LookAwayAfterFirstChunk()
    ex = ActionExecutor(SCREEN, StopSignal(), dry_run=False, io=io, supervision=sup,
                        on_wait=waits.append)
    ex.execute(parse_action({"action": "type", "text": "a" * 25}, SHOT), SHOT)
    assert [c[1] for c in io.calls] == ["a" * 10, "a" * 10, "a" * 5]   # all typed
    assert waits == ["looked away", None]                              # after a pause
