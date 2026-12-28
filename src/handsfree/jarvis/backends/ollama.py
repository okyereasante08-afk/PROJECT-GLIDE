"""Ollama backend: a vision-language model running locally (CPU) through Ollama.

Nothing leaves the laptop: the screenshot goes to Ollama's local server
(http://localhost:11434). One request per step, same prompt and JSON reply schema as the
Gemini backend (prompt.py); Ollama's "format" option forces the reply to match the schema.
Coordinates on the 0-1000 scale (what Qwen-VL models use for grounding), converted to
screenshot pixels by prompt.parse_reply.

Ollama itself is installed separately (D:\\Ollama, models in OLLAMA_MODELS on D:).
"""
import base64

import requests

from ... import config
from ..actions import ActionError
from .base import Decision
from .prompt import STRICT_REPLY_SCHEMA, SYSTEM_PROMPT, parse_reply, user_prompt


class OllamaBackend:
    name = "ollama"
    shot_max = config.JARVIS_OLLAMA_SHOT_MAX   # smaller screenshots: faster on a CPU

    def __init__(self, model=config.JARVIS_OLLAMA_MODEL, url=config.JARVIS_OLLAMA_URL,
                 timeout_s=config.JARVIS_OLLAMA_TIMEOUT_S, post=None):
        self.model, self.url, self.timeout_s = model, url.rstrip("/"), timeout_s
        self._post = post or requests.post

    def request(self, task, shot, history):
        """The JSON body sent to /api/chat (testable)."""
        image = base64.b64encode(shot.png()).decode("ascii")
        return {
            "model": self.model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt(task, history), "images": [image]},
            ],
            "format": STRICT_REPLY_SCHEMA,
            "stream": False,
            "keep_alive": config.JARVIS_OLLAMA_KEEP_ALIVE,   # stay loaded between steps
            "options": {"temperature": 0, "num_ctx": config.JARVIS_OLLAMA_NUM_CTX},
        }

    def next_action(self, task, shot, history):
        try:
            r = self._post(f"{self.url}/api/chat", json=self.request(task, shot, history),
                           timeout=self.timeout_s)
        except requests.ConnectionError as e:
            raise RuntimeError("Ollama is not running (start the Ollama app, or run "
                               "'ollama serve')") from e
        if r.status_code != 200:
            raise RuntimeError(f"Ollama HTTP {r.status_code}: {r.text[:200]}")
        data = r.json()
        text = (data.get("message") or {}).get("content", "")
        try:
            action, error = parse_reply(text, shot.size), None
        except ActionError as e:
            action, error = {}, str(e)
        return Decision(action=action, input_tokens=data.get("prompt_eval_count"),
                        output_tokens=data.get("eval_count"), raw=text, error=error,
                        model=self.model)
