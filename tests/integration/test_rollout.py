import asyncio
import shutil
import subprocess
from pathlib import Path

import pytest
from fakes import ScriptedPolicy, bash, say

from open_rl.env.agent import AgentConfig
from open_rl.env.harbor import load_task
from open_rl.env.rollout import run_rollout
from open_rl.sandbox.docker import DockerBackend

pytestmark = pytest.mark.skipif(
    shutil.which("docker") is None
    or subprocess.run(["docker", "info"], capture_output=True).returncode != 0,
    reason="Docker is not running",
)

EXAMPLE = Path(__file__).parents[2] / "examples" / "sqli-login" / "tasks" / "sqli_login"
FIX = (EXAMPLE / "solution" / "login.py").read_text()


def rollout(task_dir: Path, policy, tmp_path: Path, **config):
    return asyncio.run(
        run_rollout(
            load_task(task_dir), DockerBackend(), policy, AgentConfig(**config), tmp_path / "logs"
        )
    )


def test_a_model_that_fixes_the_bug_gets_reward_1(tmp_path):
    policy = ScriptedPolicy(
        [
            bash("cat /app/login.py"),
            bash(f"cat > /app/login.py <<'EOF'\n{FIX}EOF"),
            bash("python3 /app/test_login.py"),
            say("Fixed with a parameterised query."),
        ]
    )
    result = rollout(EXAMPLE, policy, tmp_path)
    assert (result.reward, result.stop_reason, result.error) == (1.0, "done", None)
    assert len(result.turns) == 4
    assert "f\"SELECT role" in policy.seen[1][-1]["content"]  # it read the vulnerable file
    assert policy.seen[3][-1]["content"].startswith("exit code: 0")  # the task's tests pass


def test_a_model_that_only_looks_gets_reward_0(tmp_path):
    result = rollout(EXAMPLE, ScriptedPolicy([bash("ls /app"), say("Looks fine.")]), tmp_path)
    assert (result.reward, result.stop_reason, len(result.turns)) == (0.0, "done", 2)


def test_turns_survive_a_task_timeout(tmp_path):
    task_dir = Path(shutil.copytree(EXAMPLE, tmp_path / "task"))
    toml = task_dir / "task.toml"
    toml.write_text(toml.read_text().replace("timeout_sec = 900.0", "timeout_sec = 3.0"))
    result = rollout(task_dir, ScriptedPolicy([bash("echo hi"), bash("sleep 60")]), tmp_path)
    assert (result.reward, result.stop_reason, len(result.turns)) == (0.0, "timeout", 2)
