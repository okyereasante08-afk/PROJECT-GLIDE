"""Gemini backend (Google Gemini API, google-genai SDK, Interactions API).

One request per step: system prompt + task/history text + the PNG screenshot; the reply
must match prompt.REPLY_SCHEMA (structured JSON output). Coordinates come back on a
0-1000 scale and are converted to screenshot pixels by prompt.parse_reply.

Free tier: Google's pricing page lists free-tier input/output as "Used to improve our
products", and its terms say human reviewers may read unpaid-service data. Screenshots
can contain private information, so only run Jarvis on screens you are happy to share.
store=False asks the API not to keep the interaction for later retrieval; it does not
change the free-tier data-use terms.
"""
import base64

from ... import config
from ..actions import ActionError
from ..keys import get_key
from .base import Decision
from .prompt import REPLY_SCHEMA, SYSTEM_PROMPT, parse_reply, user_prompt


class GeminiBackend:
    name = "gemini"

    def __init__(self, model=config.JARVIS_GEMINI_MODEL, client=None,
                 thinking_level=config.JARVIS_GEMINI_THINKING,
                 timeout_s=config.JARVIS_MODEL_TIMEOUT_S):
        self.model, self.thinking_level, self.timeout_s = model, thinking_level, timeout_s
        if client is None:
            from google import genai
            client = genai.Client(api_key=get_key("GEMINI_API_KEY"))
        self.client = client

    def request(self, task, shot, history):
        """The keyword arguments sent to client.interactions.create (testable)."""
        image = base64.b64encode(shot.png()).decode("ascii")
        return dict(
            model=self.model,
            system_instruction=SYSTEM_PROMPT,
            input=[{"type": "text", "text": user_prompt(task, history)},
                   {"type": "image", "data": image, "mime_type": "image/png"}],
            response_format={"type": "text", "mime_type": "application/json",
                             "schema": REPLY_SCHEMA},
            generation_config={"thinking_level": self.thinking_level,
                               "max_output_tokens": 2048},
            store=False,
            timeout=self.timeout_s,
        )

    def next_action(self, task, shot, history):
        reply = self.client.interactions.create(**self.request(task, shot, history))
        text = reply.output_text or ""
        usage = reply.usage
        tin = getattr(usage, "total_input_tokens", None)
        tout = getattr(usage, "total_output_tokens", None)
        thought = getattr(usage, "total_thought_tokens", None)
        if tout is not None and thought:
            tout += thought          # thinking tokens are billed as output
        try:
            action, error = parse_reply(text, shot.size), None
        except ActionError as e:
            action, error = {}, str(e)
        return Decision(action=action, input_tokens=tin, output_tokens=tout, raw=text,
                        error=error)
