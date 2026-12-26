"""The model interfaces: Policy to sample from, Trainer to also update the weights."""

from dataclasses import dataclass
from typing import Protocol

from open_rl.types import Message, Tool, TrainSample, Turn


class ContextLengthError(Exception):
    """The conversation no longer fits in the model's context."""


@dataclass(frozen=True)
class Sample:
    turn: Turn
    message: Message  # the reply parsed into an assistant message, with any tool calls
    parse_error: str | None = None  # set when the reply was not a valid message


class Policy(Protocol):
    async def sample(
        self, messages: list[Message], tools: list[Tool], *, max_tokens: int, temperature: float
    ) -> Sample:
        """Write the next assistant message. Raises ContextLengthError if messages don't fit.

        The backend turns messages into tokens and parses the reply, because both depend
        on the model's chat template.
        """
        ...


class Trainer(Policy, Protocol):
    async def train_step(self, samples: list[TrainSample]) -> dict[str, float]:
        """Update the weights once on samples and return metrics.

        Replies sampled after this returns come from the new weights and carry the next
        policy_version.
        """
        ...

    async def save(self, name: str) -> str:
        """Save a checkpoint and return a reference a policy can be loaded from."""
        ...
