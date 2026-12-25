"""Run a task's tests in a sandbox and read the reward they write."""

import json
import math
from pathlib import Path

from open_rl.env.harbor import HarborTask
from open_rl.sandbox.base import Sandbox, SandboxError

TESTS_DIR = "/tests"
VERIFIER_DIR = "/logs/verifier"


class VerifierError(Exception):
    """Grading itself failed, which is not the same as a wrong answer."""


def parse_reward(verifier_dir: Path) -> float:
    """Read reward.json, or else reward.txt, as Harbor does."""
    json_path, text_path = verifier_dir / "reward.json", verifier_dir / "reward.txt"
    if json_path.exists():
        try:
            reward = json.loads(json_path.read_text())
        except ValueError as error:
            raise VerifierError(f"reward.json is not valid JSON: {error}") from error
        if isinstance(reward, dict):
            reward = reward.get("reward")
    elif text_path.exists():
        try:
            reward = float(text_path.read_text())
        except ValueError as error:
            raise VerifierError(f"reward.txt is not a number: {error}") from error
    else:
        raise VerifierError("The tests wrote no reward file")

    is_number = isinstance(reward, (int, float)) and not isinstance(reward, bool)
    if not is_number or not math.isfinite(reward):
        raise VerifierError(f"The reward is not a finite number: {reward!r}")
    return float(reward)


async def verify(task: HarborTask, sandbox: Sandbox, logs_dir: Path) -> float:
    """Run tests/test.sh in sandbox, save its logs to logs_dir and return the reward."""
    # A reward file left by the agent must never count.
    prepared = await sandbox.exec(
        f"mkdir -p {VERIFIER_DIR} && chmod 777 {VERIFIER_DIR} && "
        f"rm -f {VERIFIER_DIR}/reward.txt {VERIFIER_DIR}/reward.json",
        user="root",
    )
    if prepared.return_code != 0:
        raise SandboxError(f"Could not prepare {VERIFIER_DIR}: {prepared.stderr.strip()}")
    await sandbox.upload_dir(task.tests_dir, TESTS_DIR)
    await sandbox.exec(f"chmod +x {TESTS_DIR}/test.sh", user="root")

    # The exit code is ignored, as in Harbor: only the reward file counts.
    result = await sandbox.exec(
        f"{TESTS_DIR}/test.sh > {VERIFIER_DIR}/test-stdout.txt 2>&1",
        env=task.verifier_env or None,
        timeout_sec=task.verifier_timeout_sec,
        user=task.verifier_user,
    )
    await sandbox.download_dir(VERIFIER_DIR, logs_dir)
    if result.timed_out:
        raise VerifierError(f"The tests timed out after {task.verifier_timeout_sec}s")
    return parse_reward(logs_dir)
