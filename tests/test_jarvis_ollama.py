"""Tests for the Ollama backend. A fake HTTP post stands in for the local Ollama server:
no Ollama install, no model, no network."""
import base64
import time

import pytest
import requests
from PIL import Image

from handsfree.jarvis.backends import make_backend
from handsfree.jarvis.backends.ollama import OllamaBackend
from handsfree.jarvis.backends.prompt import STRICT_REPLY_SCHEMA, SYSTEM_PROMPT
from handsfree.jarvis.screen import Screenshot

SHOT = (1280, 720)


def shot():
    return Screenshot(Image.new("RGB", SHOT), (1920, 1080), time.time(), 0.0)


class FakeResponse:
    def __init__(self, data, status=200):
        self.data, self.status_code, self.text = data, status, str(data)

    def json(self):
        return self.data


def backend(reply=None, status=200, error=None):
    sent = []

    def post(url, json, timeout):
        sent.append((url, json, timeout))
        if error:
            raise error
        return FakeResponse(reply, status)

    return OllamaBackend(model="test-vl", url="http://localhost:11434/", timeout_s=5,
                         post=post), sent


def test_request_has_prompt_image_schema_and_stays_local():
    b, sent = backend({"message": {"content": '{"action": "done", "reason": "ok"}'}})
    b.next_action("open Chrome", shot(), ["step 1: key win"])
    url, body, timeout = sent[0]
    assert url == "http://localhost:11434/api/chat" and timeout == 5
    assert body["model"] == "test-vl" and body["stream"] is False
    assert body["format"] == STRICT_REPLY_SCHEMA
    system, user = body["messages"]
    assert system == {"role": "system", "content": SYSTEM_PROMPT}
    assert "open Chrome" in user["content"] and "step 1: key win" in user["content"]
    assert base64.b64decode(user["images"][0])[:4] == b"\x89PNG"


def test_reply_becomes_pixel_action_with_token_counts():
    b, _ = backend({"message": {"content":
                                '{"action": "click", "x": 500, "y": 500, "reason": "c"}'},
                    "prompt_eval_count": 1200, "eval_count": 30})
    d = b.next_action("t", shot(), [])
    assert (d.action["x"], d.action["y"]) == (640, 360)
    assert (d.input_tokens, d.output_tokens, d.model, d.error) == (1200, 30, "test-vl", None)


def test_unreadable_reply_is_reported_not_raised():
    b, _ = backend({"message": {"content": "I would click the button"}})
    d = b.next_action("t", shot(), [])
    assert d.error and d.action == {}


def test_ollama_not_running_gives_a_clear_message():
    b, _ = backend(error=requests.ConnectionError("refused"))
    with pytest.raises(RuntimeError, match="Ollama is not running"):
        b.next_action("t", shot(), [])


def test_http_error_is_raised_with_its_text():
    b, _ = backend({"error": "model 'test-vl' not found"}, status=404)
    with pytest.raises(RuntimeError, match="HTTP 404"):
        b.next_action("t", shot(), [])


def test_factory_knows_ollama():
    assert make_backend("ollama").name == "ollama"


def test_strict_schema_covers_every_action_and_requires_coordinates():
    from handsfree.jarvis.actions import KINDS, POINT_KINDS
    variants = STRICT_REPLY_SCHEMA["anyOf"]
    covered = [k for v in variants for k in v["properties"]["action"]["enum"]]
    assert sorted(covered) == sorted(KINDS)                 # each action exactly once
    for v in variants:
        kinds = set(v["properties"]["action"]["enum"])
        assert v["required"][:2] == ["action", "reason"]    # names the target first
        if kinds & POINT_KINDS:
            assert {"x", "y"} <= set(v["required"])


def test_ollama_gets_smaller_screenshots():
    from handsfree import config
    assert OllamaBackend.shot_max == config.JARVIS_OLLAMA_SHOT_MAX
