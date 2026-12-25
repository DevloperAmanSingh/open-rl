"""Load Harbor task folders. A feature open-rl can't run yet is refused, never ignored."""

import tomllib
from dataclasses import dataclass, replace
from pathlib import Path

from open_rl.sandbox.base import NetworkMode, SandboxSpec


class UnsupportedTaskError(Exception):
    """The task uses a Harbor feature that open-rl does not support yet."""


@dataclass(frozen=True)
class HarborTask:
    name: str
    path: Path
    instruction: str
    agent_sandbox: SandboxSpec
    agent_timeout_sec: float | None
    agent_user: str | int | None
    solution_env: dict[str, str]
    # The grader runs in agent_sandbox when shared, or in a fresh verifier_sandbox that
    # receives only the artifacts when separate.
    separate_verifier: bool
    verifier_sandbox: SandboxSpec
    verifier_timeout_sec: float
    verifier_user: str | int | None
    verifier_env: dict[str, str]
    artifacts: tuple[str, ...]

    @property
    def tests_dir(self) -> Path:
        return self.path / "tests"

    @property
    def solution_dir(self) -> Path:
        return self.path / "solution"


def load_task(path: Path) -> HarborTask:
    path = path.resolve()
    config = tomllib.loads((path / "task.toml").read_text())
    environment = config.get("environment", {})
    agent = config.get("agent", {})
    verifier = config.get("verifier", {})
    solution_env = config.get("solution", {}).get("env", {})
    artifacts = config.get("artifacts", [])
    environment_dir = path / "environment"
    separate = verifier.get("environment_mode", "shared") == "separate"

    unsupported = {
        "multi-step tasks ([[steps]])": "steps" in config,
        "docker-compose.yaml": (environment_dir / "docker-compose.yaml").exists(),
        "healthchecks": "healthcheck" in environment,
        "Windows tasks": str(environment.get("os", "linux")).lower() != "linux",
        "GPUs and TPUs": bool(environment.get("gpus") or environment.get("tpu")),
        "MCP servers": bool(environment.get("mcp_servers")),
        "skills_dir": bool(environment.get("skills_dir")),
        "a custom verifier environment": "environment" in verifier
        or (separate and (path / "tests" / "Dockerfile").exists()),
        "[[verifier.collect]]": bool(verifier.get("collect")),
        "artifact tables (only plain paths)": any(not isinstance(a, str) for a in artifacts),
        "${VAR} templates in env": any(
            "${" in str(value)
            for env in (environment.get("env", {}), verifier.get("env", {}), solution_env)
            for value in env.values()
        ),
    }
    used = [feature for feature, is_used in unsupported.items() if is_used]
    if used:
        raise UnsupportedTaskError(f"{path.name} uses {', '.join(used)}")

    docker_image = environment.get("docker_image")
    if not docker_image and not (environment_dir / "Dockerfile").exists():
        raise UnsupportedTaskError(f"{path.name} has no environment/Dockerfile or docker_image")

    baseline = _network_mode(environment, "public", path)
    if environment.get("allow_internet") is False:  # deprecated Harbor field
        baseline = "no-network"
    agent_network = _network_mode(agent, baseline, path)
    verifier_network = _network_mode(verifier, baseline, path)
    if not separate and verifier_network != agent_network:
        raise UnsupportedTaskError(
            f"{path.name} grades in the agent's sandbox with a different network mode"
        )

    agent_sandbox = SandboxSpec(
        environment_dir=None if docker_image else environment_dir,
        docker_image=docker_image,
        network_mode=agent_network,
        cpus=environment.get("cpus"),
        memory_mb=environment.get("memory_mb"),
        env=environment.get("env", {}),
        workdir=environment.get("workdir"),
        build_timeout_sec=environment.get("build_timeout_sec", 600.0),
    )
    return HarborTask(
        name=config.get("task", {}).get("name", path.name),
        path=path,
        instruction=(path / "instruction.md").read_text(),
        agent_sandbox=agent_sandbox,
        agent_timeout_sec=agent.get("timeout_sec"),
        agent_user=agent.get("user"),
        solution_env=solution_env,
        separate_verifier=separate,
        verifier_sandbox=replace(agent_sandbox, network_mode=verifier_network),
        verifier_timeout_sec=verifier.get("timeout_sec", 600.0),
        verifier_user=verifier.get("user"),
        verifier_env=verifier.get("env", {}),
        artifacts=tuple(artifacts),
    )


def load_tasks(folder: Path) -> list[HarborTask]:
    """Load every task in folder, or folder itself if it is one task."""
    if (folder / "task.toml").exists():
        return [load_task(folder)]
    return [load_task(p.parent) for p in sorted(folder.glob("*/task.toml"))]


def _network_mode(table: dict, default: NetworkMode, path: Path) -> NetworkMode:
    mode = table.get("network_mode", default)
    if mode == "allowlist":
        if table.get("allowed_hosts"):
            raise UnsupportedTaskError(f"{path.name} uses a host allowlist")
        return "no-network"  # an allowlist with no hosts allows nothing
    if mode not in ("public", "no-network"):
        raise UnsupportedTaskError(f"{path.name} has network_mode {mode!r}")
    return mode
