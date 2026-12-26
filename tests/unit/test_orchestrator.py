import asyncio
import json
from pathlib import Path

from open_rl.env.harbor import load_task
from open_rl.orchestrator.orchestrator import OrchestratorConfig, train
from open_rl.types import Rollout, Turn

TASK = load_task(Path(__file__).parents[2] / "examples" / "sqli-login" / "tasks" / "sqli_login")
TURN = Turn((1,), (2,), (-0.5,), "stop", 0)


class FakeTrainer:
    def __init__(self) -> None:
        self.batches: list = []

    async def train_step(self, samples):
        self.batches.append(samples)
        return {"policy_version": float(len(self.batches))}


def run(rewards: list, tmp_path, **config):
    """Train with rollouts that return the given rewards in order."""
    remaining, running, most_running, trainer = list(rewards), 0, 0, FakeTrainer()

    async def rollout(task, logs_dir):
        nonlocal running, most_running
        reward = remaining.pop(0)
        running += 1
        most_running = max(most_running, running)
        await asyncio.sleep(0)
        running -= 1
        error = "broke" if reward is None else None
        return Rollout(task.name, (TURN,), reward, "done", error)

    history = asyncio.run(
        train([TASK], rollout, trainer, OrchestratorConfig(**config), tmp_path / "run")
    )
    return history, trainer, most_running


def test_each_step_collects_scores_and_trains_once(tmp_path):
    history, trainer, _ = run(
        [1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0],
        tmp_path,
        group_size=4,
        groups_per_batch=1,
        max_steps=2,
    )
    assert [[s.advantage for s in batch] for batch in trainer.batches] == [
        [0.75, -0.25, -0.25, -0.25],
        [0.25, 0.25, 0.25, -0.75],
    ]
    assert [(m["step"], m["reward_mean"], m["policy_version"]) for m in history] == [
        (0, 0.25, 1.0),
        (1, 0.75, 2.0),
    ]
    saved = (tmp_path / "run" / "metrics.jsonl").read_text().splitlines()
    assert [json.loads(line) for line in saved] == history
    rollouts = (tmp_path / "run" / "rollouts.jsonl").read_text().splitlines()
    assert len(rollouts) == 8 and json.loads(rollouts[0])["turns"][0]["action_ids"] == [2]


def test_a_step_with_nothing_to_learn_does_not_train(tmp_path):
    history, trainer, _ = run(
        [0.0, 0.0, None, None], tmp_path, group_size=2, groups_per_batch=2, max_steps=1
    )
    assert trainer.batches == []
    [metrics] = history
    assert (metrics["groups_trained"], metrics["broken_rollouts"], metrics["reward_mean"]) == (
        0,
        2,
        0.0,
    )
    assert "policy_version" not in metrics


def test_by_default_it_makes_one_pass_over_the_tasks(tmp_path):
    history, _, _ = run([1.0, 0.0], tmp_path, group_size=2, groups_per_batch=1)
    assert len(history) == 1


def test_rollouts_running_at_once_are_limited(tmp_path):
    _, _, most_running = run(
        [1.0, 0.0] * 4,
        tmp_path,
        group_size=8,
        groups_per_batch=1,
        max_steps=1,
        max_parallel_rollouts=3,
    )
    assert most_running == 3
