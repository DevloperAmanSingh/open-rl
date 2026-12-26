"""Stand-ins for the model and the sandbox, so the agent loop can be tested without either."""

import json

from open_rl.sandbox.base import ExecResult
from open_rl.trainer.base import ContextLengthError, Sample
from open_rl.types import Message, Turn


def bash(command: str, call_id: str = "call_1") -> Message:
    """An assistant message that calls the bash tool."""
    function = {"name": "bash", "arguments": json.dumps({"command": command})}
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [{"id": call_id, "type": "function", "function": function}],
    }


def say(text: str) -> Message:
    return {"role": "assistant", "content": text}


class ScriptedPolicy:
    """Replies with the given messages in order, then raises ContextLengthError."""

    def __init__(
        self, replies: list[Message], finish_reason: str = "stop", parse_error: str | None = None
    ) -> None:
        self.replies = list(replies)
        self.finish_reason = finish_reason
        self.parse_error = parse_error
        self.seen: list[list[Message]] = []  # the conversation at each call

    async def sample(self, messages, tools, *, max_tokens, temperature) -> Sample:
        self.seen.append(list(messages))
        if not self.replies:
            raise ContextLengthError
        n = len(self.seen)
        turn = Turn((1,) * n, (2,), (-0.5,), self.finish_reason, policy_version=0)
        return Sample(turn, self.replies.pop(0), self.parse_error)


class FakeSandbox:
    """Records commands and answers each with the same result."""

    def __init__(self, result: ExecResult | None = None) -> None:
        self.result = result or ExecResult("out\n", "", 0)
        self.commands: list[str] = []

    async def exec(self, command, *, cwd=None, env=None, timeout_sec=None, user=None):
        self.commands.append(command)
        return self.result
