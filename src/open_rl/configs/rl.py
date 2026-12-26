"""The config file for an RL run."""

import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from open_rl.env.agent import AgentConfig
from open_rl.orchestrator.eval import EvalConfig
from open_rl.orchestrator.orchestrator import OrchestratorConfig


class ConfigError(Exception):
    pass


@dataclass(frozen=True)
class TrainerConfig:
    model: str
    backend: str = "tinker"
    lora_rank: int = 32
    learning_rate: float = 1e-5
    context_window: int | None = None  # looked up from the backend when not set


@dataclass(frozen=True)
class SandboxConfig:
    backend: str = "docker"


@dataclass(frozen=True)
class RLConfig:
    tasks: Path  # a task folder or a folder of tasks
    trainer: TrainerConfig
    sandbox: SandboxConfig = field(default_factory=SandboxConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)
    orchestrator: OrchestratorConfig = field(default_factory=OrchestratorConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)


_SECTIONS = {
    "trainer": TrainerConfig,
    "sandbox": SandboxConfig,
    "agent": AgentConfig,
    "orchestrator": OrchestratorConfig,
    "eval": EvalConfig,
}


def load_config(path: Path) -> RLConfig:
    """Read a TOML config. A relative `tasks` path is relative to the config file."""
    data = tomllib.loads(path.read_text())
    if "tasks" not in data or "trainer" not in data:
        raise ConfigError(f"{path} needs `tasks` and a [trainer] section")
    unknown = set(data) - {"tasks", *_SECTIONS}
    if unknown:
        raise ConfigError(f"{path} has unknown settings: {sorted(unknown)}")
    sections = {}
    for name, section in _SECTIONS.items():
        if name in data:
            try:
                sections[name] = section(**data[name])
            except TypeError as error:
                raise ConfigError(f"{path} [{name}]: {error}") from error
    return RLConfig(tasks=(path.parent / data["tasks"]).resolve(), **sections)
