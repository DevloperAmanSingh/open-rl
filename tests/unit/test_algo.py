import pytest

from open_rl.orchestrator.algo import score_group
from open_rl.types import Rollout, Turn

TURN = Turn((1,), (2,), (-0.5,), "stop", 0)


def rollout(reward, turns=(TURN,)) -> Rollout:
    return Rollout("task", turns, reward, "done", error=None if reward is not None else "broke")


def test_advantage_is_reward_minus_the_group_mean():
    samples = score_group([rollout(1.0), rollout(0.0), rollout(0.0), rollout(0.5)])
    assert [s.advantage for s in samples] == pytest.approx([0.625, -0.375, -0.375, 0.125])


def test_broken_and_empty_rollouts_are_left_out_of_the_mean():
    samples = score_group([rollout(1.0), rollout(0.0), rollout(None), rollout(1.0, turns=())])
    assert [(s.rollout.reward, s.advantage) for s in samples] == [(1.0, 0.5), (0.0, -0.5)]


@pytest.mark.parametrize(
    "rewards", [[], [1.0], [0.0, 0.0, 0.0], [1.0, 1.0], [None, None], [1.0, None]]
)
def test_a_group_with_nothing_to_compare_is_dropped(rewards):
    assert score_group([rollout(r) for r in rewards]) == []
