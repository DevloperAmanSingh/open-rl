import asyncio
import json
from dataclasses import replace
from pathlib import Path

import pytest

from open_rl.env.harbor import load_task
from open_rl.orchestrator.eval import EvalConfig, evaluate
from open_rl.types import Rollout, Turn

TASK = load_task(Path(__file__).parents[2] / "tasks" / "sqli_login")
OTHER = replace(TASK, name="open-rl/other", path=TASK.path.parent / "other")
TURN = Turn((1,), (2,), (-0.5,), "stop", 0)


def run(rewards: dict[str, list], tmp_path, **config) -> dict:
    """Evaluate with rollouts that return each task's rewards in order."""
    remaining = {name: list(values) for name, values in rewards.items()}
    seen = []

    async def rollout(task, logs_dir):
        seen.append(logs_dir)
        reward = remaining[task.name].pop(0)
        return Rollout(task.name, (TURN,), reward, "done", "broke" if reward is None else None)

    results = asyncio.run(evaluate([TASK, OTHER], rollout, EvalConfig(**config), tmp_path / "run"))
    assert len(set(seen)) == len(seen)  # every attempt has its own logs folder
    return results


def test_scores_overall_and_per_task(tmp_path):
    results = run(
        {TASK.name: [1.0, 0.5, 0.0, 1.0], OTHER.name: [0.0, 0.5, 0.0, 0.0]},
        tmp_path,
        attempts_per_task=4,
    )
    assert (results["tasks"], results["tasks_solved"], results["attempts"]) == (2, 1, 8)
    assert (results["reward_mean"], results["solved"], results["solve_rate"]) == (0.375, 2, 0.25)
    # Half marks raise the mean but are not a solve.
    assert results["per_task"][OTHER.name] == {
        "attempts": 4,
        "broken": 0,
        "reward_mean": 0.125,
        "solved": 0,
        "solve_rate": 0.0,
    }
    assert results["per_task"][TASK.name]["solve_rate"] == 0.5
    assert json.loads((tmp_path / "run" / "results.json").read_text()) == results
    saved = (tmp_path / "run" / "rollouts.jsonl").read_text().splitlines()
    assert [json.loads(line)["reward"] for line in saved] == [
        1.0,
        0.5,
        0.0,
        1.0,
        0.0,
        0.5,
        0.0,
        0.0,
    ]


def test_broken_attempts_are_counted_apart_and_not_scored_as_zero(tmp_path):
    results = run({TASK.name: [1.0, None], OTHER.name: [None, None]}, tmp_path, attempts_per_task=2)
    assert (results["broken"], results["reward_mean"], results["solve_rate"]) == (3, 1.0, 1.0)
    assert results["per_task"][OTHER.name] == {
        "attempts": 2,
        "broken": 2,
        "reward_mean": None,
        "solved": 0,
        "solve_rate": None,
    }


def test_no_tasks_is_an_error(tmp_path):
    with pytest.raises(ValueError):
        asyncio.run(evaluate([], None, EvalConfig(), tmp_path))
