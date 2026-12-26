"""Train a model with RL on a folder of tasks.

Usage: uv run rl <config.toml>
"""

import asyncio
import sys
from datetime import datetime
from pathlib import Path

from open_rl.configs.rl import ConfigError, RLConfig, load_config
from open_rl.env.harbor import load_tasks
from open_rl.env.rollout import run_rollout
from open_rl.orchestrator.orchestrator import train
from open_rl.sandbox.base import SandboxBackend
from open_rl.trainer.base import Trainer


def make_sandbox_backend(config: RLConfig) -> SandboxBackend:
    if config.sandbox.backend == "docker":
        from open_rl.sandbox.docker import DockerBackend

        return DockerBackend()
    raise ConfigError(f"Unknown sandbox backend {config.sandbox.backend!r}. Available: docker")


async def make_trainer(config: RLConfig) -> Trainer:
    if config.trainer.backend == "tinker":
        from open_rl.trainer.tinker import TinkerTrainer

        return await TinkerTrainer.create(
            config.trainer.model,
            lora_rank=config.trainer.lora_rank,
            learning_rate=config.trainer.learning_rate,
            context_window=config.trainer.context_window,
        )
    raise ConfigError(f"Unknown trainer backend {config.trainer.backend!r}. Available: tinker")


async def run(config: RLConfig, trainer: Trainer, run_dir: Path) -> list[dict]:
    """Train on config.tasks with trainer and return the metrics of each step."""
    tasks = load_tasks(config.tasks)
    backend = make_sandbox_backend(config)

    async def rollout(task, logs_dir):
        return await run_rollout(task, backend, trainer, config.agent, logs_dir)

    return await train(tasks, rollout, trainer, config.orchestrator, run_dir)


async def _main(config_path: Path) -> None:
    config = load_config(config_path)
    run_dir = Path("runs") / f"{config_path.stem}-{datetime.now():%Y%m%d-%H%M%S}"
    trainer = await make_trainer(config)
    await run(config, trainer, run_dir)
    print(f"Checkpoint: {await trainer.save('final')}")
    print(f"Metrics and rollouts are in {run_dir}")


def main() -> None:
    paths = [arg for arg in sys.argv[1:] if arg != "@"]
    if len(paths) != 1:
        raise SystemExit(__doc__)
    try:
        asyncio.run(_main(Path(paths[0])))
    except ConfigError as error:
        raise SystemExit(str(error)) from error


if __name__ == "__main__":
    main()
