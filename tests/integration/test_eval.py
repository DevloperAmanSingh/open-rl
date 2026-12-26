import asyncio
import shutil
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest
from fakes import bash, say

from open_rl.configs.rl import load_config
from open_rl.entrypoints.eval import report, run
from open_rl.orchestrator.eval import EvalConfig
from open_rl.trainer.base import Sample
from open_rl.types import Turn

pytestmark = pytest.mark.skipif(
    shutil.which("docker") is None
    or subprocess.run(["docker", "info"], capture_output=True).returncode != 0,
    reason="Docker is not running",
)

ROOT = Path(__file__).parents[2]
FIX = (ROOT / "tasks" / "sqli_login" / "solution" / "login.py").read_text()


class HalfSolvePolicy:
    """Every second attempt fixes the bug and the others give up."""

    def __init__(self) -> None:
        self.attempts = 0

    async def sample(self, messages, tools, *, max_tokens, temperature) -> Sample:
        turn = Turn((1, 2), (3,), (-0.5,), "stop", 0)
        if len(messages) > 2:  # the fix was written, so finish
            return Sample(turn, say("Fixed."))
        self.attempts += 1
        if self.attempts % 2:
            return Sample(turn, bash(f"cat > /app/login.py <<'EOF'\n{FIX}EOF"))
        return Sample(turn, say("I give up."))


def test_eval_scores_real_rollouts(tmp_path):
    config = replace(
        load_config(ROOT / "configs" / "sqli-login.toml"), eval=EvalConfig(attempts_per_task=4)
    )
    results = asyncio.run(run(config, HalfSolvePolicy(), tmp_path / "run"))

    assert (results["attempts"], results["broken"], results["solved"]) == (4, 0, 2)
    assert (results["reward_mean"], results["solve_rate"], results["tasks_solved"]) == (0.5, 0.5, 1)
    assert report(results).splitlines() == [
        "open-rl/sqli-login: solved 2/4, reward 0.500",
        "All 1 tasks: solved 2/4, reward 0.500",
    ]
    # Each attempt keeps the grader's own logs.
    assert len(list((tmp_path / "run").glob("sqli_login/*/verifier/reward.*"))) == 4
