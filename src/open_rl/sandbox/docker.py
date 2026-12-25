"""Sandboxes as local Docker containers, driven through the docker CLI."""

import asyncio
import hashlib
import math
import shlex
import time
from pathlib import Path

from open_rl.sandbox.base import ExecResult, SandboxError, SandboxSpec

# Exit codes of the `timeout` command: 124 when it stopped the command, 137 when it had to kill it.
_TIMEOUT_EXIT_CODES = (124, 137)
# Output kept per stream. The rest is read and dropped, so a noisy command can't fill memory.
MAX_OUTPUT_BYTES = 1_000_000


async def _read_capped(stream: asyncio.StreamReader) -> str:
    """Read stream to its end, keeping only the first MAX_OUTPUT_BYTES."""
    kept = bytearray()
    while chunk := await stream.read(65536):
        kept += chunk[: MAX_OUTPUT_BYTES - len(kept)]
    return kept.decode(errors="replace")


async def _docker(*args: str, timeout_sec: float | None = None) -> ExecResult:
    process = await asyncio.create_subprocess_exec(
        "docker", *args, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
    )
    assert process.stdout and process.stderr
    try:
        stdout, stderr, return_code = await asyncio.wait_for(
            asyncio.gather(
                _read_capped(process.stdout), _read_capped(process.stderr), process.wait()
            ),
            timeout_sec,
        )
    except TimeoutError:
        return ExecResult("", "", -1, timed_out=True)
    finally:
        if process.returncode is None:  # timed out, or the caller was cancelled
            process.kill()
            await process.wait()
    return ExecResult(stdout, stderr, return_code)


async def _docker_checked(*args: str, timeout_sec: float | None = None) -> str:
    result = await _docker(*args, timeout_sec=timeout_sec)
    if result.timed_out:
        raise SandboxError(f"docker {args[0]} timed out after {timeout_sec}s")
    if result.return_code != 0:
        raise SandboxError(f"docker {args[0]} failed: {result.stderr.strip()}")
    return result.stdout.strip()


class DockerSandbox:
    def __init__(self, container_id: str) -> None:
        self.container_id = container_id

    async def exec(
        self,
        command: str,
        *,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_sec: float | None = None,
        user: str | int | None = None,
    ) -> ExecResult:
        args = ["exec"]
        if cwd:
            args += ["-w", cwd]
        if user is not None:
            args += ["-u", str(user)]
        for key, value in (env or {}).items():
            args += ["-e", f"{key}={value}"]
        args.append(self.container_id)
        if timeout_sec is None:
            return await _docker(*args, "bash", "-c", command)

        # `timeout` runs inside the container, so the command and its children are stopped
        # there. Stopping only the docker client would leave them running.
        seconds = math.ceil(timeout_sec)
        args += ["timeout", "-k", "5", str(seconds), "bash", "-c", command]
        started = time.monotonic()
        result = await _docker(*args, timeout_sec=seconds + 15)
        if result.return_code in _TIMEOUT_EXIT_CODES and time.monotonic() - started >= seconds:
            return ExecResult(result.stdout, result.stderr, result.return_code, timed_out=True)
        return result

    async def upload_file(self, source_path: Path, target_path: str) -> None:
        await self._mkdir(str(Path(target_path).parent))
        await _docker_checked("cp", str(source_path), f"{self.container_id}:{target_path}")

    async def upload_dir(self, source_dir: Path, target_dir: str) -> None:
        await self._mkdir(target_dir)
        await _docker_checked("cp", f"{source_dir}/.", f"{self.container_id}:{target_dir}")

    async def download_file(self, source_path: str, target_path: Path) -> None:
        target_path.parent.mkdir(parents=True, exist_ok=True)
        await _docker_checked("cp", f"{self.container_id}:{source_path}", str(target_path))

    async def download_dir(self, source_dir: str, target_dir: Path) -> None:
        target_dir.mkdir(parents=True, exist_ok=True)
        await _docker_checked("cp", f"{self.container_id}:{source_dir}/.", str(target_dir))

    async def stop(self) -> None:
        await _docker_checked("rm", "-f", self.container_id)

    async def _mkdir(self, path: str) -> None:
        result = await self.exec(f"mkdir -p {shlex.quote(path)}", user="root")
        if result.return_code != 0:
            raise SandboxError(f"Could not create {path}: {result.stderr.strip()}")


class DockerBackend:
    def __init__(self) -> None:
        self._build_locks: dict[str, asyncio.Lock] = {}

    async def start(self, spec: SandboxSpec) -> DockerSandbox:
        image = spec.docker_image or await self._build(spec)
        args = ["run", "-d", "--init", "--label", "open-rl", "--entrypoint", "sleep"]
        if spec.network_mode == "no-network":
            args += ["--network", "none"]
        if spec.cpus:
            args += ["--cpus", str(spec.cpus)]
        if spec.memory_mb:
            args += ["--memory", f"{spec.memory_mb}m"]
        if spec.workdir:
            args += ["-w", spec.workdir]
        for key, value in spec.env.items():
            args += ["-e", f"{key}={value}"]
        container_id = await _docker_checked(
            *args, image, "infinity", timeout_sec=spec.build_timeout_sec
        )
        return DockerSandbox(container_id)

    async def _build(self, spec: SandboxSpec) -> str:
        """Build environment_dir once per content, however many sandboxes ask for it."""
        if spec.environment_dir is None:
            raise SandboxError("SandboxSpec needs environment_dir or docker_image")
        digest = hashlib.sha256()
        for path in sorted(p for p in spec.environment_dir.rglob("*") if p.is_file()):
            digest.update(str(path.relative_to(spec.environment_dir)).encode())
            digest.update(path.read_bytes())
        image = f"open-rl-env:{digest.hexdigest()[:16]}"
        async with self._build_locks.setdefault(image, asyncio.Lock()):
            if (await _docker("image", "inspect", image)).return_code != 0:
                await _docker_checked(
                    "build", "-t", image, str(spec.environment_dir),
                    timeout_sec=spec.build_timeout_sec,
                )  # fmt: skip
        return image
