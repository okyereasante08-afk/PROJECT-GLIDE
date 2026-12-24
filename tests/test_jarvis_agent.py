"""Tests for the Jarvis loop with a scripted backend, fake screen and fake mouse.
Runs real threads; no model, screen capture or real input is used."""
import csv
import threading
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


def make(script, tmp_path, dry_run=False, max_steps=15, think_s=0.0, backend=None):
    io = FakeIO()
    agent = JarvisAgent(backend or ScriptedBackend(script, think_s=think_s), FakeCapture(),
                        SCREEN, dry_run=dry_run, max_steps=max_steps, settle_s=0.0,
                        log=UsageLog(tmp_path), io=io)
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
    assert agent.outcome == "error: ConnectionError: no internet"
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


def test_waits_while_user_not_watching_then_continues(tmp_path):
    agent, io = make([CLICK, {"action": "done"}], tmp_path)
    agent.supervision.update("looked away")        # user looked away before the start
    agent.start("t")
    time.sleep(0.2)
    assert agent.running and agent.capture.count == 0 and io.calls == []
    agent.supervision.update(None)                 # looked back
    agent.join(5)
    assert agent.outcome.startswith("done") and io.calls == [("click", 960, 540)]
    texts = [d for k, d in agent.poll() if k == "status"]
    assert any("waiting (looked away)" in t for t in texts)


def test_long_wait_drops_the_action_and_takes_a_new_screenshot(tmp_path, monkeypatch):
    from handsfree import config
    monkeypatch.setattr(config, "JARVIS_RESHOOT_AFTER_S", 0.1)

    class LookAwayWhileThinking(ScriptedBackend):
        def next_action(self, task, shot, history):
            if not history:
                agent.supervision.update("no face")   # user turns away mid-thinking
                threading.Timer(0.3, agent.supervision.update, args=(None,)).start()
            return super().next_action(task, shot, history)

    backend = LookAwayWhileThinking([CLICK, CLICK, {"action": "done"}], think_s=0)
    agent, io = make(None, tmp_path, backend=backend)
    finish(agent)
    assert agent.outcome.startswith("done")
    assert io.calls == [("click", 960, 540)]          # first click dropped, second done
    assert agent.capture.count == 3
    rows = list(csv.DictReader((tmp_path / "usage.csv").open(encoding="utf-8")))
    assert rows[0]["action"].startswith("dropped after")


def test_shake_while_waiting_stops(tmp_path):
    agent, io = make([CLICK], tmp_path)
    agent.supervision.update("looked away")
    agent.start("t")
    time.sleep(0.1)
    agent.request_stop("head shake")
    agent.join(5)
    assert agent.outcome == "stopped: head shake" and io.calls == []
