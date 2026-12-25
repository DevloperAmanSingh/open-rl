"""The records every component shares. Nothing here belongs to one trainer or sandbox."""

from dataclasses import dataclass
from typing import Any, Literal

# A chat message or a tool definition, in the OpenAI chat format.
Message = dict[str, Any]
Tool = dict[str, Any]

# Why the agent stopped: it answered without a tool call, ran out of turns, hit the
# per-turn token limit, wrote a reply that could not be parsed, filled the model's
# context, or ran out of task time.
StopReason = Literal["done", "max_turns", "length", "parse_error", "context", "timeout"]


@dataclass(frozen=True)
class Turn:
    """One model reply, as the exact tokens the trainer needs to learn from it."""

    prompt_ids: tuple[int, ...]  # everything the model saw
    action_ids: tuple[int, ...]  # what it wrote
    action_logprobs: tuple[float, ...]  # log-probability of each written token when sampled
    finish_reason: Literal["stop", "length"]
    policy_version: int  # which weights wrote it


@dataclass(frozen=True)
class Rollout:
    """One attempt at one task."""

    task_name: str
    turns: tuple[Turn, ...]
    reward: float | None  # None when the attempt broke, which is not a wrong answer
    stop_reason: StopReason | None  # None when the agent never got to stop
    error: str | None = None


@dataclass(frozen=True)
class TrainSample:
    """A rollout and how much better or worse it did than the others on its task."""

    rollout: Rollout
    advantage: float
