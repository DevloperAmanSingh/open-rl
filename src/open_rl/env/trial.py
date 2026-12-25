"""Run one attempt at a task: start a sandbox, let the agent work, grade the result."""

import asyncio
import shlex
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path

from open_rl.env.harbor import HarborTask
from open_rl.env.verifier import VerifierError, verify
from open_rl.sandbox.base import Sandbox, SandboxBackend, SandboxError

Agent = Callable[[HarborTask, Sandbox], Awaitable[None]]


@dataclass(frozen=True)
class TrialResult:
    task_name: str
    reward: float | None  # None when the trial broke, which is not a wrong answer
    error: str | None = None
    agent_timed_out: bool = False


async def run_trial(
    task: HarborTask, backend: SandboxBackend, agent: Agent, logs_dir: Path
) -> TrialResult:
    timed_out = False
    try:
        sandbox = await backend.start(task.agent_sandbox)
        try:
            try:
                async with asyncio.timeout(task.agent_timeout_sec):
                    await agent(task, sandbox)
            except TimeoutError:
                timed_out = True  # whatever the agent finished is still graded
            if not task.separate_verifier:
                reward = await verify(task, sandbox, logs_dir / "verifier")
                return TrialResult(task.name, reward, agent_timed_out=timed_out)
            artifacts = await _download_artifacts(task, sandbox, logs_dir / "artifacts")
        finally:
            await sandbox.stop()

        # A fresh sandbox that holds nothing from the agent except the artifacts.
        sandbox = await backend.start(task.verifier_sandbox)
        try:
            for source, copy in artifacts:
                if copy.is_dir():
                    await sandbox.upload_dir(copy, source)
                else:
                    await sandbox.upload_file(copy, source)
            reward = await verify(task, sandbox, logs_dir / "verifier")
        finally:
            await sandbox.stop()
    except (SandboxError, VerifierError) as error:
        return TrialResult(
            task.name, None, f"{type(error).__name__}: {error}", agent_timed_out=timed_out
        )
    return TrialResult(task.name, reward, agent_timed_out=timed_out)


async def _download_artifacts(
    task: HarborTask, sandbox: Sandbox, target: Path
) -> list[tuple[str, Path]]:
    """Copy each artifact that exists out of the sandbox. Returns (sandbox path, local copy)."""
    artifacts = []
    for index, source in enumerate(task.artifacts):
        path = shlex.quote(source)
        # A symlink is skipped: on this machine it could point at files outside the copy.
        kind = await sandbox.exec(
            f"if [ -L {path} ]; then echo skip; elif [ -d {path} ]; then echo dir; "
            f"elif [ -f {path} ]; then echo file; else echo skip; fi",
            user="root",
        )
        copy = target / str(index) / Path(source).name
        if kind.stdout.strip() == "dir":
            await sandbox.download_dir(source, copy)
        elif kind.stdout.strip() == "file":
            await sandbox.download_file(source, copy)
        else:
            continue
        artifacts.append((source, copy))
    return artifacts


async def nop_agent(task: HarborTask, sandbox: Sandbox) -> None:
    """Does nothing. A correct grader gives it 0."""


async def oracle_agent(task: HarborTask, sandbox: Sandbox) -> None:
    """Runs the task's own solution. A correct grader gives it 1."""
    await sandbox.upload_dir(task.solution_dir, "/solution")
    result = await sandbox.exec(
        "bash /solution/solve.sh", env=task.solution_env or None, user=task.agent_user
    )
    if result.return_code != 0:
        raise RuntimeError(f"{task.name}: solution/solve.sh failed:\n{result.stderr}")
