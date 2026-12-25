"""The agent loop: the model works on a task by running shell commands in the sandbox."""

import json
from dataclasses import dataclass, field

from open_rl.env.harbor import HarborTask
from open_rl.sandbox.base import Sandbox
from open_rl.trainer.base import ContextLengthError, Policy
from open_rl.types import Message, StopReason, Tool, Turn

SYSTEM_PROMPT = (
    "You are working in a Linux sandbox. Use the bash tool to run commands. "
    "When the task is finished, reply without calling a tool."
)
BASH_TOOL: Tool = {
    "type": "function",
    "function": {
        "name": "bash",
        "description": "Run a bash command in the sandbox and return its output.",
        "parameters": {
            "type": "object",
            "properties": {"command": {"type": "string", "description": "The command to run."}},
            "required": ["command"],
        },
    },
}


@dataclass(frozen=True)
class AgentConfig:
    max_turns: int = 30
    max_tokens: int = 2048  # per model reply
    temperature: float = 1.0
    command_timeout_sec: float = 120.0
    max_output_chars: int = 16_000  # of one command's output shown to the model


@dataclass
class Episode:
    """Filled in while the agent runs, so the turns survive if the agent is cut off."""

    turns: list[Turn] = field(default_factory=list)
    stop_reason: StopReason | None = None


async def run_agent(
    task: HarborTask, sandbox: Sandbox, policy: Policy, config: AgentConfig, episode: Episode
) -> None:
    messages: list[Message] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": task.instruction},
    ]
    for _ in range(config.max_turns):
        try:
            sample = await policy.sample(
                messages, [BASH_TOOL], max_tokens=config.max_tokens, temperature=config.temperature
            )
        except ContextLengthError:
            episode.stop_reason = "context"
            return
        episode.turns.append(sample.turn)
        messages.append(sample.message)
        if sample.turn.finish_reason == "length":
            episode.stop_reason = "length"  # the reply was cut off, so it can't be acted on
            return
        if sample.parse_error:
            episode.stop_reason = "parse_error"
            return
        tool_calls = sample.message.get("tool_calls") or []
        if not tool_calls:
            episode.stop_reason = "done"
            return
        for call in tool_calls:
            output = await _run_tool(call, task, sandbox, config)
            messages.append({"role": "tool", "tool_call_id": call.get("id"), "content": output})
    episode.stop_reason = "max_turns"


async def _run_tool(call: Message, task: HarborTask, sandbox: Sandbox, config: AgentConfig) -> str:
    """Run one tool call. A bad call returns an error for the model to read."""
    function = call.get("function", {})
    if function.get("name") != "bash":
        return f"Error: unknown tool {function.get('name')!r}. The only tool is bash."
    try:
        command = json.loads(function.get("arguments", ""))["command"]
    except (ValueError, KeyError, TypeError):
        return 'Error: bash needs JSON arguments like {"command": "ls"}.'
    if not isinstance(command, str):
        return "Error: command must be a string."

    result = await sandbox.exec(
        command, timeout_sec=config.command_timeout_sec, user=task.agent_user
    )
    half = config.max_output_chars // 2
    parts = [f"exit code: {result.return_code}"]
    if result.timed_out:
        parts = [f"The command was stopped after {config.command_timeout_sec:g} seconds."]
    for name, text in (("stdout", result.stdout), ("stderr", result.stderr)):
        if text:
            parts.append(f"{name}:\n{clip(text, half)}")
    return "\n".join(parts)


def clip(text: str, limit: int) -> str:
    """Keep the start and end of text when it is longer than limit characters."""
    if len(text) <= limit:
        return text
    head, tail = limit - limit // 2, limit // 2
    return f"{text[:head]}\n[... {len(text) - limit} characters cut ...]\n{text[-tail:]}"
