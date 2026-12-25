"""The sandbox interface. Method names follow Harbor's environment class."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Protocol

NetworkMode = Literal["public", "no-network"]


class SandboxError(Exception):
    """The sandbox itself failed: it could not start, copy a file or stop."""


@dataclass(frozen=True)
class ExecResult:
    stdout: str
    stderr: str
    return_code: int
    timed_out: bool = False


@dataclass(frozen=True)
class SandboxSpec:
    """What to start. Give environment_dir (a folder with a Dockerfile) or docker_image."""

    environment_dir: Path | None = None
    docker_image: str | None = None
    network_mode: NetworkMode = "public"
    cpus: float | None = None
    memory_mb: int | None = None
    env: dict[str, str] = field(default_factory=dict)
    workdir: str | None = None
    build_timeout_sec: float = 600.0


class Sandbox(Protocol):
    async def exec(
        self,
        command: str,
        *,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_sec: float | None = None,
        user: str | int | None = None,
    ) -> ExecResult:
        """Run a shell command. A non-zero exit is returned, not raised."""
        ...

    async def upload_file(self, source_path: Path, target_path: str) -> None: ...

    async def upload_dir(self, source_dir: Path, target_dir: str) -> None:
        """Copy the contents of source_dir into target_dir, creating it if needed."""
        ...

    async def download_file(self, source_path: str, target_path: Path) -> None: ...

    async def download_dir(self, source_dir: str, target_dir: Path) -> None:
        """Copy the contents of source_dir into target_dir, creating it if needed."""
        ...

    async def stop(self) -> None:
        """Stop and delete the sandbox."""
        ...


class SandboxBackend(Protocol):
    async def start(self, spec: SandboxSpec) -> Sandbox: ...
