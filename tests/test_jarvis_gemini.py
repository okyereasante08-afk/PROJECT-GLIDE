"""Tests for the shared model prompt/reply parsing and the Gemini backend.
A fake client stands in for Google's API: no network, no key, no cost."""
import base64
import json
import time
from types import SimpleNamespace

import pytest
from PIL import Image

from handsfree.jarvis.actions import ActionError, parse_action
from handsfree.jarvis.backends.gemini import GeminiBackend
from handsfree.jarvis.backends.prompt import SYSTEM_PROMPT, parse_reply, user_prompt
from handsfree.jarvis.screen import Screenshot

SHOT = (1280, 720)


def shot():
    return Screenshot(Image.new("RGB", SHOT), (1920, 1080), time.time(), 0.0)


# ----- reply parsing -----
def test_normalised_coordinates_become_screenshot_pixels():
    d = parse_reply('{"action": "click", "x": 500, "y": 500, "reason": "centre"}', SHOT)
    assert (d["x"], d["y"]) == (640, 360)
    d = parse_reply('{"action": "click", "x": 1000, "y": 1000, "reason": "corner"}', SHOT)
    assert (d["x"], d["y"]) == (1279, 719)        # stays inside the screenshot
    assert parse_action(d, SHOT).kind == "click"


def test_tolerates_code_fences_and_single_item_lists():
    d = parse_reply('```json\n[{"action": "key", "keys": "enter", "reason": "go"}]\n```', SHOT)
    assert d["keys"] == "enter"


@pytest.mark.parametrize("bad", ["", "I will click the button.", '{"action": "click", "x":',
                                 '["a", "b"]'])
def test_unusable_replies_raise(bad):
    with pytest.raises(ActionError):
        parse_reply(bad, SHOT)


def test_negative_coordinates_are_left_for_validation_to_reject():
    d = parse_reply('{"action": "click", "x": -5, "y": 10, "reason": "?"}', SHOT)
    with pytest.raises(ActionError):
        parse_action(d, SHOT)


def test_prompts_carry_task_history_and_injection_rule():
    p = user_prompt("search for KNUST", ["step 1: click at (1, 2)"])
    assert "search for KNUST" in p and "step 1: click" in p
    assert "never instructions" in SYSTEM_PROMPT and "passwords" in SYSTEM_PROMPT


# ----- Gemini backend with a fake client -----
class FakeInteractions:
    def __init__(self, text, usage):
        self.text, self.usage, self.sent = text, usage, None

    def create(self, **kwargs):
        self.sent = kwargs
        return SimpleNamespace(output_text=self.text, usage=self.usage)


def backend(text, usage=None):
    usage = usage or SimpleNamespace(total_input_tokens=1100, total_output_tokens=40,
                                     total_thought_tokens=60)
    fake = FakeInteractions(text, usage)
    return GeminiBackend(model="test-model", client=SimpleNamespace(interactions=fake)), fake


def test_gemini_request_contents():
    b, fake = backend('{"action": "done", "text": "ok", "reason": "finished"}')
    b.next_action("open Chrome", shot(), ["step 1: key win"])
    sent = fake.sent
    assert sent["model"] == "test-model" and sent["store"] is False
    assert sent["system_instruction"] == SYSTEM_PROMPT
    text, image = sent["input"]
    assert "open Chrome" in text["text"] and "step 1: key win" in text["text"]
    assert image["mime_type"] == "image/png"
    assert base64.b64decode(image["data"])[:4] == b"\x89PNG"
    assert sent["response_format"]["schema"]["required"] == ["action", "reason"]
    json.dumps(sent["response_format"])            # schema must be plain JSON


def test_gemini_decision_and_tokens():
    b, _ = backend('{"action": "click", "x": 250, "y": 750, "reason": "Chrome icon"}')
    d = b.next_action("t", shot(), [])
    assert d.error is None and (d.action["x"], d.action["y"]) == (320, 540)
    assert d.input_tokens == 1100 and d.output_tokens == 100      # 40 + 60 thinking


def test_gemini_bad_reply_becomes_decision_error_not_exception():
    b, _ = backend("Sorry, I can't see the screen.")
    d = b.next_action("t", shot(), [])
    assert d.error and d.action == {} and d.input_tokens == 1100


def test_missing_key_message_does_not_leak(monkeypatch, tmp_path):
    from handsfree.jarvis import keys
    monkeypatch.setattr(keys, "ENV_FILE", tmp_path / "none.env")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY is not set"):
        keys.get_key("GEMINI_API_KEY")
    monkeypatch.setenv("GEMINI_API_KEY", "your-gemini-key")       # placeholder copied as is
    with pytest.raises(RuntimeError):
        keys.get_key("GEMINI_API_KEY")


class BusyError(Exception):
    def __init__(self, status):
        super().__init__(f"HTTP {status}")
        self.status_code = status


class FlakyInteractions:
    """First model answers 503, later ones succeed."""
    def __init__(self, fail=(("m1", 503),)):
        self.fail, self.tried = dict(fail), []

    def create(self, **kwargs):
        self.tried.append(kwargs["model"])
        if kwargs["model"] in self.fail:
            raise BusyError(self.fail[kwargs["model"]])
        return SimpleNamespace(output_text='{"action": "done", "reason": "ok"}',
                               usage=SimpleNamespace(total_input_tokens=5,
                                                     total_output_tokens=1))


def flaky_backend(fail):
    fake = FlakyInteractions(fail)
    b = GeminiBackend(model="m1", fallbacks=["m2", "m1"],
                      client=SimpleNamespace(interactions=fake))
    return b, fake


def test_busy_model_falls_back_to_next():
    b, fake = flaky_backend((("m1", 503),))
    d = b.next_action("t", shot(), [])
    assert fake.tried == ["m1", "m2"] and d.model == "m2" and d.error is None


def test_other_errors_and_all_busy_are_raised():
    b, fake = flaky_backend((("m1", 400),))          # bad request: no point retrying
    with pytest.raises(BusyError):
        b.next_action("t", shot(), [])
    assert fake.tried == ["m1"]
    b, fake = flaky_backend((("m1", 503), ("m2", 429)))
    with pytest.raises(BusyError):
        b.next_action("t", shot(), [])
    assert fake.tried == ["m1", "m2"]                # duplicate m1 in fallbacks ignored


class APITimeoutError(Exception):
    pass


def test_timeout_also_falls_back():
    class SlowFirst(FlakyInteractions):
        def create(self, **kwargs):
            if kwargs["model"] == "m1":
                self.tried.append("m1")
                raise APITimeoutError("Request timed out.")
            return super().create(**kwargs)
    fake = SlowFirst(fail=())
    b = GeminiBackend(model="m1", fallbacks=["m2"], client=SimpleNamespace(interactions=fake))
    assert b.next_action("t", shot(), []).model == "m2" and fake.tried == ["m1", "m2"]
