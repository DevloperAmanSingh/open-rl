"""Evaluation: run a model on every task several times and report how it scored.

No weights change, so two runs of this on the same tasks compare two models.
"""

import asyncio
import json
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

from open_rl.env.harbor import HarborTask
from open_rl.orchestrator.orchestrator import RolloutFn
from open_rl.types import Rollout


@dataclass(frozen=True)
class EvalConfig:
    attempts_per_task: int = 4
    max_parallel_rollouts: int = 8


def _scores(rollouts: list[Rollout]) -> dict:
    """Broken attempts have no reward, so they are counted apart and left out of the rates."""
    rewards = [r.reward for r in rollouts if r.reward is not None]
    solved = sum(reward == 1.0 for reward in rewards)  # partial credit is not a solve
    return {
        "attempts": len(rollouts),
        "broken": len(rollouts) - len(rewards),
        "reward_mean": sum(rewards) / len(rewards) if rewards else None,
        "solved": solved,
        "solve_rate": solved / len(rewards) if rewards else None,
    }


async def evaluate(
    tasks: list[HarborTask], rollout: RolloutFn, config: EvalConfig, run_dir: Path
) -> dict:
    """Return the scores overall and per task. Everything is also saved in run_dir."""
    if not tasks:
        raise ValueError("No tasks to evaluate on")
    limit = asyncio.Semaphore(config.max_parallel_rollouts)
    run_dir.mkdir(parents=True, exist_ok=True)

    async def attempt(task: HarborTask, logs_dir: Path) -> Rollout:
        async with limit:
            return await rollout(task, logs_dir)

    groups = await asyncio.gather(
        *[
            asyncio.gather(
                *[
                    attempt(task, run_dir / task.path.name / str(n))
                    for n in range(config.attempts_per_task)
                ]
            )
            for task in tasks
        ]
    )
    rollouts = [r for group in groups for r in group]
    with (run_dir / "rollouts.jsonl").open("w") as file:
        for r in rollouts:
            file.write(json.dumps(asdict(r)) + "\n")

    per_task = {task.name: _scores(list(group)) for task, group in zip(tasks, groups, strict=True)}
    results = {
        "tasks": len(tasks),
        "tasks_solved": sum(scores["solved"] > 0 for scores in per_task.values()),
        **_scores(rollouts),
        "stop_reasons": dict(Counter(str(r.stop_reason) for r in rollouts)),
        "per_task": per_task,
    }
    (run_dir / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    return results
