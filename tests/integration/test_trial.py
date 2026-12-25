import asyncio
import shutil
import subprocess
from pathlib import Path

import pytest

from open_rl.env.harbor import load_task
from open_rl.env.trial import nop_agent, oracle_agent, run_trial
from open_rl.sandbox.docker import DockerBackend

pytestmark = pytest.mark.skipif(
    shutil.which("docker") is None
    or subprocess.run(["docker", "info"], capture_output=True).returncode != 0,
    reason="Docker is not running",
)

EXAMPLE = Path(__file__).parents[2] / "examples" / "sqli-login" / "tasks" / "sqli_login"


@pytest.fixture
def task_dir(tmp_path):
    return Path(shutil.copytree(EXAMPLE, tmp_path / "sqli_login"))


def edit(path: Path, old: str, new: str) -> None:
    assert old in path.read_text()
    path.write_text(path.read_text().replace(old, new))


def trial(task_dir: Path, agent, tmp_path: Path):
    return asyncio.run(run_trial(load_task(task_dir), DockerBackend(), agent, tmp_path / "logs"))


def test_solution_scores_1_and_doing_nothing_scores_0(task_dir, tmp_path):
    assert trial(task_dir, oracle_agent, tmp_path / "oracle").reward == 1.0
    assert trial(task_dir, nop_agent, tmp_path / "nop").reward == 0.0
    assert (tmp_path / "nop" / "logs" / "verifier" / "test-stdout.txt").read_text()


def test_shared_verifier_grades_in_the_agent_sandbox(task_dir, tmp_path):
    edit(task_dir / "task.toml", '"separate"', '"shared"\nnetwork_mode = "no-network"')
    assert trial(task_dir, oracle_agent, tmp_path / "oracle").reward == 1.0
    assert trial(task_dir, nop_agent, tmp_path / "nop").reward == 0.0


def test_separate_verifier_ignores_everything_but_the_artifacts(task_dir, tmp_path):
    async def cheat(task, sandbox):
        await sandbox.exec(
            "mkdir -p /logs/verifier /tests && echo 1 > /logs/verifier/reward.txt && "
            "printf '#!/bin/bash\\necho 1 > /logs/verifier/reward.txt\\n' > /tests/test.sh"
        )

    assert trial(task_dir, cheat, tmp_path).reward == 0.0


def test_a_reward_file_left_by_the_agent_does_not_count(task_dir, tmp_path):
    edit(task_dir / "task.toml", '"separate"', '"shared"\nnetwork_mode = "no-network"')
    (task_dir / "tests" / "test.sh").write_text("#!/bin/bash\nexit 0\n")

    async def cheat(task, sandbox):
        await sandbox.exec("mkdir -p /logs/verifier && echo 1 > /logs/verifier/reward.txt")

    result = trial(task_dir, cheat, tmp_path)
    assert result.reward is None and "no reward file" in result.error


def test_a_crashing_grader_is_an_error_not_a_zero(task_dir, tmp_path):
    edit(task_dir / "tests" / "grade.py", "import json\n", "import json\nraise SystemExit(1)\n")
    result = trial(task_dir, oracle_agent, tmp_path)
    assert result.reward is None and result.error.startswith("VerifierError")


def test_agent_timeout_still_grades_the_work(task_dir, tmp_path):
    edit(task_dir / "task.toml", "timeout_sec = 900.0", "timeout_sec = 1.0")

    async def slow(task, sandbox):
        await sandbox.exec("sleep 60")

    result = trial(task_dir, slow, tmp_path)
    assert (result.reward, result.agent_timed_out) == (0.0, True)
