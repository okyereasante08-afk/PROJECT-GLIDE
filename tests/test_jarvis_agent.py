"""Tests for the Jarvis loop with a scripted backend, fake screen and fake mouse.
Runs real threads; no model, screen capture or real input is used."""
import csv
import time

from PIL import Image

from handsfree.jarvis.agent import JarvisAgent
from handsfree.jarvis.backends.base import Decision
from handsfree.jarvis.backends.fake import ScriptedBackend
from handsfree.jarvis.screen import Screenshot
from handsfree.jarvis.usage_log import UsageLog

SCREEN = (1920, 1080)


class FakeCapture:
    def __init__(self):
        self.count = 0

    def capture(self):
        self.count += 1
        return Screenshot(Image.new("RGB", (1280, 720)), SCREEN, time.time(), 0.0)


class FakeIO:
    def __init__(self):
        self.calls, self.pos = [], (0, 0)

    def position(self):
        return self.pos

    def move(self, x, y):
        self.calls.append(("move", x, y))
        self.pos = (x, y)

    def click(self, x, y, button="left", clicks=1):
        self.calls.append(("click", x, y))
        self.pos = (x, y)

    def write(self, text):
        self.calls.append(("write", text))

    def hotkey(self, keys):
        self.calls.append(("hotkey", keys))

    def scroll(self, notches, x, y):
        self.calls.append(("scroll", notches))
        self.pos = (x, y)

    def sleep(self, s):
        pass


def make(script, tmp_path, dry_run=False, max_steps=15, think_s=0.0, backend=None,
         confirm=False, max_repeats=0, confirm_timeout_s=60.0):
    io = FakeIO()
    agent = JarvisAgent(backend or ScriptedBackend(script, think_s=think_s), FakeCapture(),
                        SCREEN, dry_run=dry_run, max_steps=max_steps, settle_s=0.0,
                        log=UsageLog(tmp_path), io=io, confirm=confirm,
                        confirm_timeout_s=confirm_timeout_s, max_repeats=max_repeats)
    return agent, io


def finish(agent, task="test"):
    assert agent.start(task)
    agent.join(5)
    assert not agent.running
    return agent.poll()


CLICK = {"action": "click", "x": 640, "y": 360}


def test_runs_script_until_done(tmp_path):
    agent, io = make([CLICK, {"action": "type", "text": "KNUST"},
                      {"action": "done", "text": "ok"}], tmp_path)
    events = finish(agent)
    assert agent.outcome == "done: ok"
    assert io.calls == [("click", 960, 540), ("write", "KNUST")]
    assert events[-1] == ("finished", "done: ok")
    assert [k for k, _ in events].count("preview") == 3
    rows = list(csv.DictReader((tmp_path / "usage.csv").open(encoding="utf-8")))
    assert len(rows) == 3 and rows[0]["backend"] == "fake" and rows[0]["cost_usd"] == "0.000000"


def test_step_limit(tmp_path):
    agent, io = make([{"action": "key", "keys": "down"}] * 50, tmp_path, max_steps=4)
    finish(agent)
    assert agent.outcome == "step limit reached" and len(io.calls) == 4


def test_dry_run_does_nothing_real(tmp_path):
    agent, io = make([CLICK, {"action": "type", "text": "x"}, {"action": "done"}], tmp_path,
                     dry_run=True)
    finish(agent)
    assert agent.outcome.startswith("done") and io.calls == []


def test_three_invalid_replies_end_the_run(tmp_path):
    bad = {"action": "click", "x": 99999, "y": 0}
    agent, io = make([bad, bad, CLICK, bad, bad, bad], tmp_path)
    finish(agent)
    assert agent.outcome.startswith("error: 3 invalid") and io.calls == [("click", 960, 540)]


def test_stop_while_model_is_thinking_blocks_the_action(tmp_path):
    """The user shakes their head while the model is still working on its reply."""
    agent, io = make([CLICK] * 5, tmp_path, think_s=0.3)
    agent.start("t")
    time.sleep(0.1)
    agent.request_stop("head shake")
    agent.join(5)
    assert agent.outcome == "stopped: head shake" and io.calls == []


def test_backend_error_is_reported_not_raised(tmp_path):
    class Broken:
        name, model = "fake", "broken"

        def next_action(self, task, shot, history):
            raise ConnectionError("no internet")

    agent, _ = make(None, tmp_path, backend=Broken())
    finish(agent)
    assert agent.outcome == "error: No internet \u2014 check Wi-Fi"   # plain message
    runs = list(csv.DictReader((tmp_path / "runs.csv").open(encoding="utf-8")))
    assert runs[0]["outcome"].startswith("error")


def test_history_reaches_the_backend(tmp_path):
    seen = []

    class Recorder(ScriptedBackend):
        def next_action(self, task, shot, history):
            seen.append(list(history))
            return super().next_action(task, shot, history)

    agent, _ = make(None, tmp_path, backend=Recorder([CLICK, {"action": "done"}], think_s=0))
    finish(agent)
    assert seen[0] == [] and seen[1] == ["step 1: click at (640, 360)"]


def test_cannot_start_twice(tmp_path):
    agent, _ = make([CLICK] * 3, tmp_path, think_s=0.2)
    assert agent.start("a") and not agent.start("b")
    agent.request_stop("test")
    agent.join(5)


def wait_until(cond, timeout=3.0):
    end = time.monotonic() + timeout
    while not cond():
        assert time.monotonic() < end, "timed out"
        time.sleep(0.01)


def test_confirm_mode_acts_only_after_the_users_ok(tmp_path):
    agent, io = make([CLICK, {"action": "type", "text": "hi"}, {"action": "done"}],
                     tmp_path, confirm=True)
    agent.start("t")
    wait_until(lambda: agent.awaiting_confirm)
    time.sleep(0.1)
    assert io.calls == []                      # shown, but not done yet
    assert agent.confirm()
    wait_until(lambda: len(io.calls) == 1 and agent.awaiting_confirm)
    assert io.calls == [("click", 960, 540)]
    agent.confirm()
    agent.join(5)
    assert agent.outcome.startswith("done") and io.calls[-1] == ("write", "hi")
    kinds = [k for k, _ in agent.poll()]
    assert kinds.count("confirm") == 2         # 'done' needs no confirmation


def test_confirm_without_a_waiting_action_does_nothing(tmp_path):
    agent, _ = make([CLICK], tmp_path, confirm=True)
    assert agent.confirm() is False


def test_shake_while_waiting_for_confirmation_stops(tmp_path):
    agent, io = make([CLICK], tmp_path, confirm=True)
    agent.start("t")
    wait_until(lambda: agent.awaiting_confirm)
    agent.request_stop("head shake")
    agent.join(5)
    assert agent.outcome == "stopped: head shake" and io.calls == []


def test_no_confirmation_times_out(tmp_path):
    agent, io = make([CLICK], tmp_path, confirm=True, confirm_timeout_s=0.2)
    finish(agent)
    assert agent.outcome == "stopped: not confirmed within 0.2 s" and io.calls == []


def test_wait_needs_no_confirmation(tmp_path):
    agent, io = make([{"action": "wait", "seconds": 0.01}, {"action": "done"}], tmp_path,
                     confirm=True)
    finish(agent)
    assert agent.outcome.startswith("done")


def test_same_action_three_times_is_stuck(tmp_path):
    typing = {"action": "type", "text": "KNUST"}
    agent, io = make([CLICK, typing, typing, typing, typing], tmp_path, max_repeats=3)
    finish(agent)
    assert agent.outcome == "stuck: 'type 'KNUST'' 3 times in a row"
    assert io.calls == [("click", 960, 540), ("write", "KNUST"), ("write", "KNUST")]


def test_repeats_must_be_in_a_row(tmp_path):
    a, b = {"action": "key", "keys": "down"}, {"action": "key", "keys": "up"}
    agent, io = make([a, a, b, a, a, {"action": "done"}], tmp_path, max_repeats=3)
    finish(agent)
    assert agent.outcome.startswith("done") and len(io.calls) == 5
