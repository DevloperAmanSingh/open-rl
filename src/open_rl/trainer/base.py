"""The model interface the agent loop samples from."""

from dataclasses import dataclass
from typing import Protocol

from open_rl.types import Message, Tool, Turn


class ContextLengthError(Exception):
    """The conversation no longer fits in the model's context."""


@dataclass(frozen=True)
class Sample:
    turn: Turn
    message: Message  # the reply parsed into an assistant message, with any tool calls


class Policy(Protocol):
    async def sample(
        self, messages: list[Message], tools: list[Tool], *, max_tokens: int, temperature: float
    ) -> Sample:
        """Write the next assistant message. Raises ContextLengthError if messages don't fit.

        The backend turns messages into tokens and parses the reply, because both depend
        on the model's chat template.
        """
        ...
