"""Check task graders: the task's own solution must score 1 and doing nothing must score 0.

Usage: uv run check <task folder or folder of tasks>
"""

import asyncio
import sys
from datetime import datetime
from pathlib import Path

from open_rl.env.harbor import HarborTask, load_tasks
from open_rl.env.trial import Agent, TrialResult, nop_agent, oracle_agent, run_trial
from open_rl.sandbox.docker import DockerBackend

CHECKS: list[tuple[str, Agent, float]] = [("oracle", oracle_agent, 1.0), ("nop", nop_agent, 0.0)]
MAX_PARALLEL_TRIALS = 4


async def check(tasks: list[HarborTask], logs_dir: Path) -> int:
    """Print one line per check and return how many failed."""
    backend = DockerBackend()
    limit = asyncio.Semaphore(MAX_PARALLEL_TRIALS)

    async def one(task: HarborTask, name: str, agent: Agent) -> TrialResult:
        async with limit:
            return await run_trial(task, backend, agent, logs_dir / task.path.name / name)

    results = await asyncio.gather(
        *[one(task, name, agent) for task in tasks for name, agent, _ in CHECKS]
    )
    failed = 0
    expected = [(task, name, want) for task in tasks for name, _, want in CHECKS]
    for (task, name, want), result in zip(expected, results, strict=True):
        ok = result.reward == want
        failed += not ok
        got = result.error if result.reward is None else result.reward
        print(f"{'ok ' if ok else 'BAD'} {name:<6} expected {want} got {got}  {task.name}")
    return failed


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    tasks = load_tasks(Path(sys.argv[1]))
    if not tasks:
        raise SystemExit(f"No tasks found in {sys.argv[1]}")
    logs_dir = Path("runs") / "check" / datetime.now().strftime("%Y%m%d-%H%M%S")
    failed = asyncio.run(check(tasks, logs_dir))
    if failed:
        raise SystemExit(f"{failed} checks failed. Logs are in {logs_dir}")


if __name__ == "__main__":
    main()
