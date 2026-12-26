"""Score a model on a folder of tasks without training it.

Usage: uv run eval <config.toml> [checkpoint]

With no checkpoint the base model in the config is scored. A checkpoint is the
reference that `rl` prints when a training run ends.
"""

import asyncio
import sys
from datetime import datetime
from pathlib import Path

from open_rl.configs.rl import ConfigError, RLConfig, load_config
from open_rl.entrypoints.rl import make_sandbox_backend
from open_rl.env.harbor import load_tasks
from open_rl.env.rollout import run_rollout
from open_rl.orchestrator.eval import evaluate
from open_rl.trainer.base import Policy


async def make_policy(config: RLConfig, checkpoint: str | None) -> Policy:
    if config.trainer.backend == "tinker":
        from open_rl.trainer.tinker import TinkerPolicy

        return await TinkerPolicy.create(
            config.trainer.model,
            checkpoint=checkpoint,
            context_window=config.trainer.context_window,
        )
    raise ConfigError(f"Unknown trainer backend {config.trainer.backend!r}. Available: tinker")


async def run(config: RLConfig, policy: Policy, run_dir: Path) -> dict:
    """Score policy on config.tasks and return the results."""
    tasks = load_tasks(config.tasks)
    backend = make_sandbox_backend(config)

    async def rollout(task, logs_dir):
        return await run_rollout(task, backend, policy, config.agent, logs_dir)

    return await evaluate(tasks, rollout, config.eval, run_dir)


def report(results: dict) -> str:
    def line(name: str, scores: dict) -> str:
        if scores["reward_mean"] is None:
            return f"{name}: no attempt was graded ({scores['broken']} broken)"
        graded = scores["attempts"] - scores["broken"]
        text = f"{name}: solved {scores['solved']}/{graded}, reward {scores['reward_mean']:.3f}"
        return text + (f", {scores['broken']} broken" if scores["broken"] else "")

    lines = [line(name, scores) for name, scores in results["per_task"].items()]
    lines.append(line(f"All {results['tasks']} tasks", results))
    return "\n".join(lines)


async def _main(config_path: Path, checkpoint: str | None) -> None:
    config = load_config(config_path)
    run_dir = Path("runs") / f"{config_path.stem}-eval-{datetime.now():%Y%m%d-%H%M%S}"
    results = await run(config, await make_policy(config, checkpoint), run_dir)
    print(report(results))
    print(f"Results and rollouts are in {run_dir}")


def main() -> None:
    args = [arg for arg in sys.argv[1:] if arg != "@"]
    if len(args) not in (1, 2):
        raise SystemExit(__doc__)
    try:
        asyncio.run(_main(Path(args[0]), args[1] if len(args) == 2 else None))
    except ConfigError as error:
        raise SystemExit(str(error)) from error


if __name__ == "__main__":
    main()
