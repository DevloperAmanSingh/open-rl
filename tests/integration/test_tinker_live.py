"""Talks to the real Tinker API, which can cost money, so it only runs when asked:

OPEN_RL_LIVE_TINKER=1 TINKER_API_KEY=... uv run pytest tests/integration/test_tinker_live.py
"""

import asyncio
import os

import pytest

pytest.importorskip("tinker")
pytestmark = pytest.mark.skipif(
    not (os.environ.get("OPEN_RL_LIVE_TINKER") and os.environ.get("TINKER_API_KEY")),
    reason="Set OPEN_RL_LIVE_TINKER=1 and TINKER_API_KEY to run against Tinker",
)

MODEL = os.environ.get("OPEN_RL_TINKER_MODEL", "Qwen/Qwen3.5-4B")
MESSAGES = [
    {"role": "system", "content": "Use the bash tool to run commands."},
    {"role": "user", "content": "List the files in /app."},
]


def test_sample_then_train_on_it():
    from open_rl.env.agent import BASH_TOOL
    from open_rl.trainer.tinker import TinkerTrainer
    from open_rl.types import Rollout, TrainSample

    async def run():
        trainer = await TinkerTrainer.create(MODEL)
        samples = await asyncio.gather(
            *[
                trainer.sample(MESSAGES, [BASH_TOOL], max_tokens=256, temperature=1.0)
                for _ in range(2)
            ]
        )
        rollouts = [Rollout("live", (s.turn,), reward=None, stop_reason="done") for s in samples]
        batch = [TrainSample(rollouts[0], 0.5), TrainSample(rollouts[1], -0.5)]
        metrics = await trainer.train_step(batch)
        after = await trainer.sample(MESSAGES, [BASH_TOOL], max_tokens=16, temperature=1.0)
        return samples, metrics, after

    samples, metrics, after = asyncio.run(run())
    for sample in samples:
        turn = sample.turn
        assert turn.action_ids and len(turn.action_logprobs) == len(turn.action_ids)
        assert turn.policy_version == 0
    # The trainer must see the same probabilities the sampler recorded.
    assert abs(metrics["kl_sample_train"]) < 0.05, metrics
    assert after.turn.policy_version == 1
