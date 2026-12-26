"""Scoring: how much each rollout in a group should be reinforced."""

from open_rl.types import Rollout, TrainSample


def score_group(rollouts: list[Rollout]) -> list[TrainSample]:
    """Advantage = reward minus the group's mean reward. Returns [] if nothing can be learned.

    A group is several attempts at one task. Broken rollouts are left out, because their
    missing reward says nothing about the model. A group where every reward is equal has
    all-zero advantages, so it is dropped.
    """
    scored = [r for r in rollouts if r.reward is not None and r.turns]
    rewards = [r.reward for r in scored]
    if len(set(rewards)) < 2:
        return []
    mean = sum(rewards) / len(rewards)
    return [TrainSample(rollout, rollout.reward - mean) for rollout in scored]
