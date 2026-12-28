"""Claude backend: Claude Haiku 5.5 with Anthropic's computer-use toolset (paid API).

One request per step, like the other backends: system prompt (shared safety rules) +
task/history text + the current screenshot. Claude answers with ONE tool call from the
computer toolset (left_click, type, key, scroll, ...) in screenshot pixels, or calls our
own "done" tool. That call is translated into the same action dict the other backends
produce, so actions.parse_action, the confirmation step and all limits still apply.

Why stateless (no growing conversation): every step costs about the same, there are no
old screenshots to pay for again, and nothing depends on replaying thinking blocks.

Toolset members we cannot (or do not want to) run are switched off in "configs", so
Claude cannot choose them and they cost no prompt tokens. Coordinates come back in pixels
of the screenshot we sent (Anthropic advises against 0-1000 scales for Claude).

Data: screenshots go to Anthropic's API (processed in real time; retention per
Anthropic's API data-retention terms). Run only on screens you are happy to share.
Key: ANTHROPIC_API_KEY in .env (git-ignored), never in code.
"""
import base64

from ... import config
from ..actions import ActionError
from ..keys import get_key
from .base import Decision
from .prompt import RULES, user_prompt

TOOLSET = "computer_toolset_20260801"   # GA for Claude Haiku 5.5, no beta header
SUPPORTED = {"left_click", "right_click", "double_click", "mouse_move", "scroll", "type",
             "key", "wait"}
ALL_MEMBERS = {"screenshot", "zoom", "left_click", "right_click", "middle_click",
               "double_click", "triple_click", "left_click_drag", "mouse_move",
               "left_mouse_down", "left_mouse_up", "cursor_position", "scroll", "type",
               "key", "hold_key", "wait"}
DONE_TOOL = {
    "name": "done",
    "description": "Finish: the task is complete, impossible, needs the user (passwords, "
                   "payments, sending, deleting, settings), or you are stuck. Explain why.",
    "input_schema": {"type": "object",
                     "properties": {"text": {"type": "string",
                                             "description": "short message to the user"}},
                     "required": ["text"], "additionalProperties": False},
}
SYSTEM_PROMPT = """You operate a Windows 11 computer for a person with limited hand movement.
Each request shows the current screenshot (already attached: do not ask for another) and
what you have done so far. Choose exactly ONE next action: one computer tool call, or the
"done" tool. Coordinates are pixels in the attached screenshot.
Before each action, say in a few words what you are acting on (shown to the user).

""" + RULES.format(done='Call "done"')
MEMBER_TO_KIND = {"left_click": "click", "right_click": "right_click",
                  "double_click": "double_click", "mouse_move": "move"}


def to_action(name, data, reason, shot_size):
    """One Claude tool call -> Jarvis action dict (checked later by parse_action).
    Raises ActionError for calls Jarvis does not support."""
    data = data or {}
    if name == "done":
        return {"action": "done", "text": str(data.get("text", "")), "reason": reason}
    if name not in SUPPORTED:
        raise ActionError(f"computer action {name!r} is not supported")
    act = {"reason": reason}
    if name in MEMBER_TO_KIND:
        if data.get("text"):
            raise ActionError("clicks with held modifier keys are not supported")
        act["action"] = MEMBER_TO_KIND[name]
        act["x"], act["y"] = _xy(data.get("coordinate"))
    elif name == "scroll":
        direction = data.get("scroll_direction")
        if direction not in ("up", "down"):
            raise ActionError(f"scroll direction {direction!r} is not supported")
        if data.get("text"):
            raise ActionError("scrolling with held modifier keys is not supported")
        amount = data.get("scroll_amount", 3)
        if not isinstance(amount, int) or isinstance(amount, bool):
            raise ActionError(f"bad scroll amount {amount!r}")
        coord = data.get("coordinate") or (shot_size[0] // 2, shot_size[1] // 2)
        act.update(action="scroll", amount=amount if direction == "up" else -amount)
        act["x"], act["y"] = _xy(coord)
    elif name == "type":
        act.update(action="type", text=data.get("text"))
    elif name == "key":
        if data.get("repeat", 1) != 1:
            raise ActionError("key 'repeat' is not supported; press it once per step")
        act.update(action="key", keys=data.get("text"))
    elif name == "wait":
        act.update(action="wait", seconds=data.get("duration", 1))
    return act


def _xy(coord):
    if (not isinstance(coord, (list, tuple)) or len(coord) != 2
            or not all(isinstance(v, int) and not isinstance(v, bool) for v in coord)):
        raise ActionError(f"bad coordinate {coord!r}")
    return coord[0], coord[1]


class ClaudeBackend:
    name = "claude"

    def __init__(self, model=config.JARVIS_CLAUDE_MODEL, client=None,
                 effort=config.JARVIS_CLAUDE_EFFORT,
                 max_tokens=config.JARVIS_CLAUDE_MAX_TOKENS,
                 timeout_s=config.JARVIS_CLAUDE_TIMEOUT_S):
        self.model, self.effort, self.max_tokens = model, effort, max_tokens
        if client is None:
            import anthropic
            client = anthropic.Anthropic(api_key=get_key("ANTHROPIC_API_KEY"),
                                         timeout=timeout_s)
        self.client = client

    def request(self, task, shot, history):
        """Keyword arguments for client.messages.create (testable)."""
        image = base64.standard_b64encode(shot.png()).decode("ascii")
        off = {m: {"enabled": False} for m in sorted(ALL_MEMBERS - SUPPORTED)}
        hint = (f"The screenshot is {shot.size[0]}x{shot.size[1]} pixels. "
                "Choose the next action.")
        return dict(
            model=self.model,
            max_tokens=self.max_tokens,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": [
                {"type": "text", "text": user_prompt(task, history, reply_hint=hint)},
                {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                             "data": image}},
            ]}],
            tools=[{"type": TOOLSET, "configs": off}, DONE_TOOL],
            tool_choice={"type": "auto", "disable_parallel_tool_use": True},
            output_config={"effort": self.effort},
        )

    def next_action(self, task, shot, history):
        r = self.client.messages.create(**self.request(task, shot, history))
        u = r.usage
        tin = sum(getattr(u, f, None) or 0 for f in
                  ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"))
        tout = u.output_tokens   # includes thinking tokens (billed as output)
        text = " ".join(b.text for b in r.content if b.type == "text").strip()
        calls = [b for b in r.content if b.type == "tool_use"]
        raw = text + (f" | {calls[0].name} {calls[0].input}" if calls else "")
        action, error = {}, None
        try:
            if r.stop_reason == "refusal":
                raise ActionError("Claude declined this request")
            if not calls:
                if r.stop_reason == "max_tokens":
                    raise ActionError("reply cut off (max_tokens)")
                # Plain text and no tool: treat as finished, with its text as the message.
                action = {"action": "done", "text": text[:500], "reason": "no action chosen"}
            else:
                action = to_action(calls[0].name, calls[0].input, text[:200], shot.size)
        except ActionError as e:
            action, error = {}, str(e)
        return Decision(action=action, input_tokens=tin, output_tokens=tout, raw=raw,
                        error=error, model=r.model or self.model)
