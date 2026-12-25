"""Run the model on one task and return the record the trainer learns from."""

from functools import partial
from pathlib import Path

from open_rl.env.agent import AgentConfig, Episode, run_agent
from open_rl.env.harbor import HarborTask
from open_rl.env.trial import run_trial
from open_rl.sandbox.base import SandboxBackend
from open_rl.trainer.base import Policy
from open_rl.types import Rollout


async def run_rollout(
    task: HarborTask,
    backend: SandboxBackend,
    policy: Policy,
    config: AgentConfig,
    logs_dir: Path,
) -> Rollout:
    episode = Episode()
    agent = partial(run_agent, policy=policy, config=config, episode=episode)
    result = await run_trial(task, backend, agent, logs_dir)
    return Rollout(
        task_name=task.name,
        turns=tuple(episode.turns),
        reward=result.reward,
        stop_reason="timeout" if result.agent_timed_out else episode.stop_reason,
        error=result.error,
    )
