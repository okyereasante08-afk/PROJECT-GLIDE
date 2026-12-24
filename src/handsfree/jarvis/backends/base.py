"""The interface every Jarvis model backend implements.

A backend gets the task, the current (downscaled) screenshot and a short text history
of what Jarvis has done so far, and returns ONE next action as a plain dict (checked
later by actions.parse_action), plus the token counts the provider reported.
"""
from dataclasses import dataclass
from typing import Protocol


@dataclass
class Decision:
    action: dict                    # e.g. {"action": "click", "x": 10, "y": 20, "reason": ...}
    input_tokens: int | None = None
    output_tokens: int | None = None
    raw: str = ""                   # the model's raw reply, for debugging
    error: str | None = None        # set when the reply could not be read as an action
    model: str | None = None        # model that actually answered (if a fallback was used)


class Backend(Protocol):
    name: str    # "ollama", "gemini", "claude", "fake"
    model: str   # provider's model id

    def next_action(self, task: str, shot, history: list[str]) -> Decision:
        ...
