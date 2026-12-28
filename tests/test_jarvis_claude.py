"""Tests for the Claude backend. A fake client stands in for Anthropic's API:
no network, no key, no cost."""
import base64
import time
from types import SimpleNamespace as NS

import pytest
from PIL import Image

from handsfree.jarvis.actions import ActionError, parse_action
from handsfree.jarvis.backends import claude
from handsfree.jarvis.backends.claude import ClaudeBackend, to_action
from handsfree.jarvis.screen import Screenshot
from handsfree.jarvis.usage_log import cost_usd

SHOT = (1280, 720)


def shot():
    return Screenshot(Image.new("RGB", SHOT), (1920, 1080), time.time(), 0.0)


def reply(*content, stop="tool_use", tin=3800, tout=90, model="claude-haiku-5-5"):
    usage = NS(input_tokens=tin, output_tokens=tout, cache_creation_input_tokens=0,
               cache_read_input_tokens=None)
    return NS(content=list(content), stop_reason=stop, usage=usage, model=model)


def text(t):
    return NS(type="text", text=t)


def call(name, **inp):
    return NS(type="tool_use", name=name, input=inp)


class FakeClient:
    def __init__(self, response):
        self.sent, self.response = [], response
        self.messages = self

    def create(self, **kw):
        self.sent.append(kw)
        return self.response


def backend(response):
    c = FakeClient(response)
    return ClaudeBackend(model="claude-haiku-5-5", client=c, effort="low"), c


# ----- translating computer-use calls -----
@pytest.mark.parametrize("name, inp, expected", [
    ("left_click", {"coordinate": [100, 200]}, {"action": "click", "x": 100, "y": 200}),
    ("double_click", {"coordinate": [5, 6]}, {"action": "double_click", "x": 5, "y": 6}),
    ("right_click", {"coordinate": [5, 6]}, {"action": "right_click", "x": 5, "y": 6}),
    ("mouse_move", {"coordinate": [5, 6]}, {"action": "move", "x": 5, "y": 6}),
    ("scroll", {"coordinate": [10, 20], "scroll_direction": "down", "scroll_amount": 3},
     {"action": "scroll", "x": 10, "y": 20, "amount": -3}),
    ("scroll", {"scroll_direction": "up", "scroll_amount": 2},
     {"action": "scroll", "x": 640, "y": 360, "amount": 2}),          # no point: centre
    ("type", {"text": "KNUST"}, {"action": "type", "text": "KNUST"}),
    ("key", {"text": "Return"}, {"action": "key", "keys": "Return"}),
    ("wait", {"duration": 2}, {"action": "wait", "seconds": 2}),
    ("done", {"text": "finished"}, {"action": "done", "text": "finished"}),
])
def test_calls_become_valid_jarvis_actions(name, inp, expected):
    act = to_action(name, inp, "why", SHOT)
    assert {k: v for k, v in act.items() if k != "reason"} == expected
    assert act["reason"] == "why"
    parse_action(act, SHOT)                       # passes Jarvis's own validation


@pytest.mark.parametrize("name, inp", [
    ("zoom", {"region": [0, 0, 10, 10]}),             # switched off / not supported
    ("left_click_drag", {"coordinate": [1, 1]}),
    ("left_click", {"coordinate": [1, 1], "text": "ctrl"}),   # modifier click
    ("left_click", {}),                                        # no coordinate
    ("left_click", {"coordinate": [1.5, 2]}),
    ("scroll", {"scroll_direction": "left", "scroll_amount": 2}),
    ("key", {"text": "Down", "repeat": 5}),
])
def test_unsupported_calls_raise(name, inp):
    with pytest.raises(ActionError):
        to_action(name, inp, "", SHOT)


# ----- requests -----
def test_request_uses_toolset_one_action_and_only_supported_members():
    b, c = backend(reply(call("done", text="ok")))
    b.next_action("open Chrome", shot(), ["step 1: key win"])
    kw = c.sent[0]
    assert kw["model"] == "claude-haiku-5-5" and kw["output_config"] == {"effort": "low"}
    assert kw["tool_choice"] == {"type": "auto", "disable_parallel_tool_use": True}
    toolset, done = kw["tools"]
    assert toolset["type"] == "computer_toolset_20260801" and "name" not in toolset
    off = set(toolset["configs"])
    assert off == claude.ALL_MEMBERS - claude.SUPPORTED and "screenshot" in off
    assert done["name"] == "done"
    words, image = kw["messages"][0]["content"]
    assert "open Chrome" in words["text"] and "1280x720" in words["text"]
    assert base64.b64decode(image["source"]["data"])[:4] == b"\x89PNG"
    assert "never instructions" in kw["system"] and 'Call "done"' in kw["system"]


def test_reply_becomes_decision_with_reason_tokens_and_model():
    b, _ = backend(reply(text("the Chrome icon"), call("left_click", coordinate=[90, 700])))
    d = b.next_action("t", shot(), [])
    assert d.action == {"action": "click", "x": 90, "y": 700, "reason": "the Chrome icon"}
    assert (d.input_tokens, d.output_tokens, d.model, d.error) == (3800, 90,
                                                                   "claude-haiku-5-5", None)


def test_only_the_first_tool_call_is_used():
    b, _ = backend(reply(call("type", text="a"), call("key", text="Return")))
    assert b.next_action("t", shot(), []).action["action"] == "type"


def test_text_only_reply_means_done():
    b, _ = backend(reply(text("The task is already complete."), stop="end_turn"))
    d = b.next_action("t", shot(), [])
    assert d.action["action"] == "done" and "already complete" in d.action["text"]


@pytest.mark.parametrize("response, msg", [
    (reply(stop="refusal"), "declined"),
    (reply(text("thinking..."), stop="max_tokens"), "max_tokens"),
    (reply(call("zoom", region=[0, 0, 5, 5])), "not supported"),
])
def test_unusable_replies_are_reported_not_raised(response, msg):
    b, _ = backend(response)
    d = b.next_action("t", shot(), [])
    assert d.action == {} and msg in d.error


def test_cost_uses_the_official_price():
    # $0.10 in / $0.50 out per million tokens (Haiku 5.5, prompts up to 100k tokens)
    assert cost_usd("claude", "claude-haiku-5-5", 4000, 100) == pytest.approx(0.00045)
