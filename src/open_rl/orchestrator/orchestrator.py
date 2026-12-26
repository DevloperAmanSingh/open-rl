"""The training loop: collect groups of rollouts, score them, update the weights, repeat."""

import asyncio
import json
from collections import Counter
from collections.abc import Awaitable, Callable
from dataclasses import asdict, dataclass
from pathlib import Path

from open_rl.env.harbor import HarborTask
from open_rl.orchestrator.algo import score_group
from open_rl.trainer.base import Trainer
from open_rl.types import Rollout

# Runs one attempt at a task and saves its logs under the given folder.
RolloutFn = Callable[[HarborTask, Path], Awaitable[Rollout]]


@dataclass(frozen=True)
class OrchestratorConfig:
    group_size: int = 8  # attempts per task, compared with each other
    groups_per_batch: int = 4  # tasks per weight update
    max_steps: int | None = None  # weight updates; by default one pass over the tasks
    max_parallel_rollouts: int = 8


async def train(
    tasks: list[HarborTask],
    rollout: RolloutFn,
    trainer: Trainer,
    config: OrchestratorConfig,
    run_dir: Path,
) -> list[dict]:
    """Run the loop and return one metrics dict per step. Everything is also saved in run_dir."""
    if not tasks:
        raise ValueError("No tasks to train on")
    steps = config.max_steps or -(-len(tasks) // config.groups_per_batch)
    limit = asyncio.Semaphore(config.max_parallel_rollouts)
    run_dir.mkdir(parents=True, exist_ok=True)

    async def attempt(task: HarborTask, logs_dir: Path) -> Rollout:
        async with limit:
            return await rollout(task, logs_dir)

    history = []
    for step in range(steps):
        # Tasks are taken in order and the list is reused once it runs out.
        first = step * config.groups_per_batch
        batch = [tasks[(first + i) % len(tasks)] for i in range(config.groups_per_batch)]
        groups = await asyncio.gather(
            *[
                asyncio.gather(
                    *[
                        attempt(task, run_dir / f"step-{step}" / task.path.name / str(n))
                        for n in range(config.group_size)
                    ]
                )
                for task in batch
            ]
        )
        rollouts = [r for group in groups for r in group]
        with (run_dir / "rollouts.jsonl").open("a") as file:
            for r in rollouts:
                file.write(json.dumps({"step": step, **asdict(r)}) + "\n")

        scored = [score_group(group) for group in groups]
        samples = [sample for group in scored for sample in group]
        rewards = [r.reward for r in rollouts if r.reward is not None]
        metrics: dict = {
            "step": step,
            "rollouts": len(rollouts),
            "broken_rollouts": len(rollouts) - len(rewards),
            "reward_mean": sum(rewards) / len(rewards) if rewards else None,
            "groups": len(groups),
            "groups_trained": sum(bool(group) for group in scored),
            "stop_reasons": dict(Counter(str(r.stop_reason) for r in rollouts)),
        }
        # With no group to learn from, the weights stay as they are for this step.
        if samples:
            metrics.update(await trainer.train_step(samples))
        history.append(metrics)
        with (run_dir / "metrics.jsonl").open("a") as file:
            file.write(json.dumps(metrics) + "\n")
        print(json.dumps(metrics))
    return history
