import asyncio
import shutil
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest
from fakes import bash, say

from open_rl.configs.rl import load_config
from open_rl.entrypoints.rl import run
from open_rl.orchestrator.orchestrator import OrchestratorConfig
from open_rl.trainer.base import Sample
from open_rl.types import Turn

pytestmark = pytest.mark.skipif(
    shutil.which("docker") is None
    or subprocess.run(["docker", "info"], capture_output=True).returncode != 0,
    reason="Docker is not running",
)

EXAMPLE = Path(__file__).parents[2] / "examples" / "sqli-login"
FIX = (EXAMPLE / "tasks" / "sqli_login" / "solution" / "login.py").read_text()


class HalfSolveTrainer:
    """Every second attempt fixes the bug and the others give up. Records what it trains on."""

    def __init__(self) -> None:
        self.attempts = 0
        self.version = 0
        self.batches: list = []

    async def sample(self, messages, tools, *, max_tokens, temperature) -> Sample:
        turn = Turn((1, 2), (3,), (-0.5,), "stop", self.version)
        if len(messages) > 2:  # the fix was written, so finish
            return Sample(turn, say("Fixed."))
        self.attempts += 1
        if self.attempts % 2:
            return Sample(turn, bash(f"cat > /app/login.py <<'EOF'\n{FIX}EOF"))
        return Sample(turn, say("I give up."))

    async def train_step(self, samples):
        self.batches.append(samples)
        self.version += 1
        return {"policy_version": float(self.version)}


def test_the_loop_trains_on_real_rollouts(tmp_path):
    config = replace(
        load_config(EXAMPLE / "rl.toml"),
        orchestrator=OrchestratorConfig(group_size=4, groups_per_batch=1, max_steps=2),
    )
    trainer = HalfSolveTrainer()
    history = asyncio.run(run(config, trainer, tmp_path / "run"))

    assert [m["reward_mean"] for m in history] == [0.5, 0.5]
    assert [m["broken_rollouts"] for m in history] == [0, 0]
    assert len(trainer.batches) == 2
    for step, batch in enumerate(trainer.batches):
        assert sorted(s.advantage for s in batch) == [-0.5, -0.5, 0.5, 0.5]
        for sample in batch:
            # Solvers took two turns and were reinforced; the rest took one and were not.
            assert (len(sample.rollout.turns) == 2) == (sample.advantage > 0)
            # Rollouts of a step come from the weights the step before produced.
            assert {turn.policy_version for turn in sample.rollout.turns} == {step}
