"""Turn a rollout into the token sequences a trainer computes its loss on."""

from dataclasses import dataclass

from open_rl.types import Rollout


@dataclass
class TokenSequence:
    token_ids: list[int]
    logprobs: list[float]  # sampling log-probability of each token, 0 where the model didn't write
    mask: list[float]  # 1 on tokens the model wrote, which are the only ones that get loss


def rollout_sequences(rollout: Rollout) -> list[TokenSequence]:
    """One sequence per turn, joined where a turn's prompt continues the previous turn.

    Joining only saves the trainer from reading the same prompt again. Either way each
    written token is trained once, in the context the model saw when it wrote it.
    """
    sequences: list[TokenSequence] = []
    for turn in rollout.turns:
        prompt = list(turn.prompt_ids)
        last = sequences[-1] if sequences else None
        if last and prompt[: len(last.token_ids)] == last.token_ids:
            new_prompt = prompt[len(last.token_ids) :]
        else:
            last = TokenSequence([], [], [])
            sequences.append(last)
            new_prompt = prompt
        # A reply cut off at the token limit is not something to learn from.
        trains = 0.0 if turn.finish_reason == "length" else 1.0
        last.token_ids += new_prompt + list(turn.action_ids)
        last.logprobs += [0.0] * len(new_prompt) + list(turn.action_logprobs)
        last.mask += [0.0] * len(new_prompt) + [trains] * len(turn.action_ids)
    return [sequence for sequence in sequences if any(sequence.mask)]
