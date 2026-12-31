"""Stage 9: risky-action check (jarvis/risk.py) and how the agent acts on it."""
import threading
import time

from handsfree.jarvis.actions import parse_action
from handsfree.jarvis.risk import Context, assess, looks_like_card

from test_jarvis_agent import CLICK, finish, make

SHOT = (1280, 720)


def act(d):
    return parse_action(d, SHOT)


def risk_of(d, **ctx):
    r = assess(act(d), Context(**ctx))
    return (r.level, r.why) if r else None


# ----- assess(): pure rules -----

def test_ordinary_actions_pass():
    assert risk_of(CLICK, element_name="Google Search") is None
    assert risk_of({"action": "type", "text": "Ghana music\n"}, window_title="Google - Chrome") is None
    assert risk_of({"action": "key", "keys": "enter"}, window_title="Google - Chrome") is None
    assert risk_of({"action": "key", "keys": "win"}) is None
    assert risk_of(CLICK, element_name="Forward") is None          # browser button
    assert risk_of(CLICK, element_name="Format Painter") is None   # Word ribbon


def test_risky_button_names_ask():
    for name in ("Send", "Delete", "Pay now", "Place order", "Sign in", "Uninstall",
                 "Empty Recycle Bin"):
        level, why = risk_of(CLICK, element_name=name)
        assert level == "ask" and name in why


def test_long_names_are_text_not_labels():
    # Live 2026-12-31: a chat box reported its whole text (a pasted log) as its name.
    text = "Jarvis log ... please delete this line later " * 3
    assert risk_of(CLICK, element_name=text) is None


def test_word_must_be_whole():
    assert risk_of(CLICK, element_name="Sender list") is None      # not "send"
    assert risk_of(CLICK, element_name="Postcode") is None         # not "post"


def test_model_reason_counts_for_clicks():
    d = dict(CLICK, reason="I'll click the arrow to send the message")
    assert risk_of(d)[0] == "ask"
    d = dict(CLICK, reason="click the search box to submit the query")
    assert risk_of(d) is None          # "submit" only counts as a button name


def test_password_field_blocks_typing():
    assert risk_of({"action": "type", "text": "x"}, focus_is_password=True)[0] == "block"
    assert risk_of({"action": "type", "text": "x"}, focus_name="Enter your PIN")[0] == "block"


def test_card_numbers_ask():
    assert looks_like_card("4111 1111 1111 1111")          # standard test number
    assert not looks_like_card("4111 1111 1111 1112")      # fails the Luhn check
    assert not looks_like_card("call 0244123456")          # phone number, too short
    assert risk_of({"action": "type", "text": "4111-1111-1111-1111"})[0] == "ask"


def test_keys():
    for k in ("delete", "shift+delete", "alt+f4", "ctrl+enter", "Alt+F4"):
        assert risk_of({"action": "key", "keys": k})[0] == "ask", k
    # Enter (or a typed newline) in a chat app sends the message
    assert risk_of({"action": "key", "keys": "enter"}, window_title="WhatsApp")[0] == "ask"
    assert risk_of({"action": "type", "text": "hi\n"}, window_title="WhatsApp")[0] == "ask"
    assert risk_of({"action": "type", "text": "hi"}, window_title="WhatsApp") is None


# ----- agent: what happens on a risky step -----

class FakeInspector:
    def __init__(self, **ctx):
        self.ctx = ctx

    def context(self, action, point):
        return Context(**self.ctx)


def nod_when_asked(agent, times):
    """Stand-in user: double nods each time the agent asks, `times` times in all."""
    def run():
        done = 0
        for _ in range(500):
            if done == times:
                return
            if agent.awaiting_confirm and agent.confirm():
                done += 1
                while agent.awaiting_confirm:   # wait until this ask is over
                    time.sleep(0.005)
            time.sleep(0.01)
    threading.Thread(target=run, daemon=True).start()


def test_risky_click_needs_two_nods_then_runs(tmp_path):
    agent, io = make([CLICK, {"action": "done", "text": "ok"}], tmp_path,
                     inspector=FakeInspector(element_name="Send"))
    nod_when_asked(agent, 2)
    events = finish(agent)
    confirms = [d for k, d in events if k == "confirm"]
    assert len(confirms) == 2 and all("Send" in c[2] for c in confirms)
    assert [c[3] for c in confirms] == [(1, 2), (2, 2)]
    assert io.calls == [("click", 960, 540)] and agent.outcome == "done: ok"


def test_risky_click_one_nod_is_not_enough(tmp_path):
    agent, io = make([CLICK], tmp_path, inspector=FakeInspector(element_name="Send"),
                     risk_confirm_s=0.3)
    nod_when_asked(agent, 1)
    finish(agent)
    assert agent.outcome == "stopped: not confirmed within 0.3 s" and io.calls == []


def test_nods_during_the_gap_are_ignored(tmp_path):
    agent, io = make([CLICK], tmp_path, inspector=FakeInspector(element_name="Send"),
                     risk_confirm_s=0.3, risk_nod_gap_s=0.5)
    seen = []

    def nod_fast():   # a stand-in user who keeps nodding right after the first OK
        while not agent.awaiting_confirm:
            time.sleep(0.005)
        agent.confirm()
        end = time.monotonic() + 0.4      # inside the gap
        while time.monotonic() < end:
            seen.append(agent.confirm())
            time.sleep(0.01)
    threading.Thread(target=nod_fast, daemon=True).start()
    finish(agent)
    assert seen and not any(seen) and io.calls == []


def test_risky_step_in_confirm_every_step_mode_also_needs_two_nods(tmp_path):
    agent, io = make([CLICK, {"action": "done"}], tmp_path, confirm=True,
                     inspector=FakeInspector(element_name="Delete"))
    nod_when_asked(agent, 2)
    events = finish(agent)
    assert [d[3] for k, d in events if k == "confirm"] == [(1, 2), (2, 2)]
    assert len(io.calls) == 1


def test_risky_click_without_nod_stops_and_does_nothing(tmp_path):
    agent, io = make([CLICK], tmp_path, inspector=FakeInspector(element_name="Delete"),
                     risk_confirm_s=0.2)
    finish(agent)
    assert agent.outcome == "stopped: not confirmed within 0.2 s" and io.calls == []


def test_password_field_stops_task(tmp_path):
    agent, io = make([{"action": "type", "text": "secret"}], tmp_path,
                     inspector=FakeInspector(focus_is_password=True))
    finish(agent)
    assert agent.outcome.startswith("stopped: not done") and "password" in agent.outcome
    assert io.calls == []


def test_ordinary_steps_do_not_ask(tmp_path):
    agent, io = make([CLICK, {"action": "type", "text": "hi"}, {"action": "done"}], tmp_path,
                     inspector=FakeInspector(element_name="Search"))
    events = finish(agent)
    assert not [k for k, _ in events if k == "confirm"] and len(io.calls) == 2
