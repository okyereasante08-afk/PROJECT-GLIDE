"""Hands-free start: shake = head control on, first double nod = dwell on, later double
nods = head scroll; every pause turns dwell off. Uses stand-ins for the mouse, camera
and UI (HandsFreeApp.__new__ skips the real constructor)."""
from collections import deque
from types import SimpleNamespace

from handsfree import app as app_mod
from handsfree.app import HandsFreeApp


class FakeDwell:
    def __init__(self):
        self.resets = 0

    def reset(self):
        self.resets += 1


class FakeHeadScroll:
    def __init__(self):
        self.active = False


def make_app(monkeypatch):
    monkeypatch.setattr(app_mod, "beep", lambda: None)
    a = HandsFreeApp.__new__(HandsFreeApp)
    a.dwell_on = False
    a.dwell = FakeDwell()
    a.mouse = SimpleNamespace(enabled=False)
    a.calibrator = SimpleNamespace(done=True)
    a.head_scroll = FakeHeadScroll()
    a.nod = SimpleNamespace(gesture_start=10.0)
    a.pointer_hist = deque([(9.0, (100.0, 200.0)), (10.5, (100.0, 400.0))])
    a.pointer = (100.0, 400.0)
    a.scroller = SimpleNamespace(stop=lambda: None)
    a.calls = []

    def start():
        a.head_scroll.active = True
        a.calls.append("scroll on")

    def stop(reason):
        if a.head_scroll.active:
            a.head_scroll.active = False
            a.calls.append("scroll off")
    a.start_head_scroll = start
    a.stop_head_scroll = stop
    return a


def test_shake_then_nods_sequence(monkeypatch):
    a = make_app(monkeypatch)
    a.toggle_pause()                      # shake: head control on, dwell still off
    assert a.mouse.enabled and not a.dwell_on
    a.on_double_nod()                     # first double nod: dwell on, no scrolling
    assert a.dwell_on and a.calls == []
    assert a.pointer == (100.0, 200.0)    # cursor put back where it was before the nod
    a.on_double_nod()                     # next nods: head scroll on / off
    a.on_double_nod()
    assert a.calls == ["scroll on", "scroll off"] and a.dwell_on


def test_pause_turns_dwell_off_and_resume_keeps_it_off(monkeypatch):
    a = make_app(monkeypatch)
    a.toggle_pause()
    a.on_double_nod()
    assert a.dwell_on
    a.toggle_pause()                      # shake: pause -> dwell off
    assert not a.mouse.enabled and not a.dwell_on
    a.toggle_pause()                      # shake again: resume, still no clicking
    assert a.mouse.enabled and not a.dwell_on


def test_f7_still_toggles_dwell(monkeypatch):
    a = make_app(monkeypatch)
    a.toggle_dwell()
    assert a.dwell_on
    a.toggle_dwell()
    assert not a.dwell_on
