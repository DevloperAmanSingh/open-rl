from open_rl.trainer.sequences import rollout_sequences
from open_rl.types import Rollout, Turn


def rollout(*turns: Turn) -> Rollout:
    return Rollout("task", turns, reward=1.0, stop_reason="done")


def turn(prompt, action, finish_reason="stop") -> Turn:
    return Turn(tuple(prompt), tuple(action), (-0.5,) * len(action), finish_reason, 0)


def test_turns_that_continue_each_other_become_one_sequence():
    [sequence] = rollout_sequences(rollout(turn([1, 2], [3, 4]), turn([1, 2, 3, 4, 5], [6])))
    assert sequence.token_ids == [1, 2, 3, 4, 5, 6]
    assert sequence.mask == [0, 0, 1, 1, 0, 1]
    assert sequence.logprobs == [0, 0, -0.5, -0.5, 0, -0.5]


def test_a_turn_whose_prompt_was_rewritten_starts_a_new_sequence():
    first, second = rollout_sequences(rollout(turn([1, 2], [3]), turn([1, 2, 9, 5], [6])))
    assert (first.token_ids, first.mask) == ([1, 2, 3], [0, 0, 1])
    assert (second.token_ids, second.mask) == ([1, 2, 9, 5, 6], [0, 0, 0, 0, 1])


def test_a_cut_off_reply_gets_no_loss():
    assert rollout_sequences(rollout(turn([1], [2, 3], finish_reason="length"))) == []
    [sequence] = rollout_sequences(
        rollout(turn([1], [2]), turn([1, 2, 3], [4], finish_reason="length"))
    )
    assert sequence.mask == [0, 1, 0, 0]


def test_a_rollout_without_turns_gives_nothing():
    assert rollout_sequences(rollout()) == []
