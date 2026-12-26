import asyncio
import shutil
import subprocess
from pathlib import Path

import pytest

from open_rl.sandbox.base import SandboxSpec
from open_rl.sandbox.docker import MAX_OUTPUT_BYTES, DockerBackend

pytestmark = pytest.mark.skipif(
    shutil.which("docker") is None
    or subprocess.run(["docker", "info"], capture_output=True).returncode != 0,
    reason="Docker is not running",
)

IMAGE = "python:3.12-slim"
CONNECT = "python3 -c \"import socket; socket.create_connection(('1.1.1.1', 443), 5)\""


def in_sandbox(spec: SandboxSpec, check):
    """Start a sandbox, run the async check(sandbox) in it, and always stop it."""

    async def run():
        sandbox = await DockerBackend().start(spec)
        try:
            return await check(sandbox)
        finally:
            await sandbox.stop()

    return asyncio.run(run())


def test_exec_returns_output_exit_code_env_cwd_and_user():
    async def check(sandbox):
        result = await sandbox.exec(
            "echo $GREETING; pwd; whoami; echo oops >&2; exit 3",
            cwd="/tmp",
            env={"GREETING": "hi"},
            user="nobody",
        )
        assert result.stdout.split() == ["hi", "/tmp", "nobody"]
        assert (result.stderr.strip(), result.return_code, result.timed_out) == ("oops", 3, False)
        assert (await sandbox.exec("echo $FROM_SPEC; pwd")).stdout.split() == ["yes", "/srv"]

    in_sandbox(SandboxSpec(docker_image=IMAGE, env={"FROM_SPEC": "yes"}, workdir="/srv"), check)


def test_timeout_stops_the_command_inside_the_sandbox():
    async def check(sandbox):
        result = await sandbox.exec("sleep 300 & sleep 300", timeout_sec=1)
        assert result.timed_out
        # Only the sandbox's own `sleep infinity` is left.
        sleeping = await sandbox.exec("grep -lx sleep /proc/[0-9]*/comm | wc -l")
        assert sleeping.stdout.strip() == "1"
        # A command that exits 124 by itself is not a timeout.
        assert not (await sandbox.exec("exit 124", timeout_sec=30)).timed_out

    in_sandbox(SandboxSpec(docker_image=IMAGE), check)


def test_huge_output_is_capped():
    async def check(sandbox):
        result = await sandbox.exec("head -c 5000000 /dev/zero | tr '\\0' x; echo end >&2")
        assert len(result.stdout) == MAX_OUTPUT_BYTES
        assert (result.stderr.strip(), result.return_code) == ("end", 0)

    in_sandbox(SandboxSpec(docker_image=IMAGE), check)


def test_files_round_trip(tmp_path: Path):
    source = tmp_path / "source"
    (source / "nested").mkdir(parents=True)
    (source / "nested" / "data.bin").write_bytes(bytes(range(256)))
    (source / "note.txt").write_text("hello")

    async def check(sandbox):
        await sandbox.upload_dir(source, "/work/copy")
        await sandbox.upload_file(source / "note.txt", "/work/new/dir/note.txt")
        await sandbox.download_dir("/work/copy", tmp_path / "back")
        await sandbox.download_file("/work/new/dir/note.txt", tmp_path / "single" / "note.txt")

    in_sandbox(SandboxSpec(docker_image=IMAGE), check)
    assert (tmp_path / "back" / "nested" / "data.bin").read_bytes() == bytes(range(256))
    assert (tmp_path / "back" / "note.txt").read_text() == "hello"
    assert (tmp_path / "single" / "note.txt").read_text() == "hello"


def test_no_network_blocks_connections():
    async def check(sandbox):
        return (await sandbox.exec(CONNECT)).return_code

    assert in_sandbox(SandboxSpec(docker_image=IMAGE), check) == 0
    assert in_sandbox(SandboxSpec(docker_image=IMAGE, network_mode="no-network"), check) != 0


def test_builds_an_environment_dir(tmp_path: Path):
    (tmp_path / "Dockerfile").write_text(f"FROM {IMAGE}\nCOPY marker.txt /marker.txt\n")
    (tmp_path / "marker.txt").write_text("built")

    async def check(sandbox):
        return (await sandbox.exec("cat /marker.txt")).stdout

    assert in_sandbox(SandboxSpec(environment_dir=tmp_path), check) == "built"
