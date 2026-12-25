import shutil
from pathlib import Path

import pytest

from open_rl.env.harbor import UnsupportedTaskError, load_task, load_tasks

TASKS = Path(__file__).parents[2] / "examples" / "sqli-login" / "tasks"


def test_loads_the_example_task():
    task = load_task(TASKS / "sqli_login")
    assert task.name == "open-rl/sqli-login"
    assert task.separate_verifier
    assert task.artifacts == ("/app/login.py",)
    assert task.agent_sandbox.network_mode == "no-network"
    assert task.verifier_sandbox.network_mode == "public"
    assert (task.agent_timeout_sec, task.verifier_timeout_sec) == (900.0, 120.0)
    assert load_tasks(TASKS) == [task]


@pytest.fixture
def task_copy(tmp_path):
    return Path(shutil.copytree(TASKS / "sqli_login", tmp_path / "task"))


def edit(task: Path, old: str, new: str) -> None:
    toml = task / "task.toml"
    assert old in toml.read_text()
    toml.write_text(toml.read_text().replace(old, new))


def test_empty_allowlist_means_no_network(task_copy):
    edit(task_copy, '"no-network"', '"allowlist"\nallowed_hosts = []')
    assert load_task(task_copy).agent_sandbox.network_mode == "no-network"


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ('"no-network"', '"allowlist"\nallowed_hosts = ["pypi.org"]'),
        ("[metadata]", '[[steps]]\nname = "one"\n\n[metadata]'),
        ("[metadata]", '[environment.healthcheck]\ncommand = "true"\n\n[metadata]'),
        ("[metadata]", '[environment.env]\nKEY = "${HOST_KEY}"\n\n[metadata]'),
        ('environment_mode = "separate"', 'environment_mode = "shared"'),  # network differs
    ],
)
def test_refuses_features_it_cannot_run(task_copy, old, new):
    edit(task_copy, old, new)
    with pytest.raises(UnsupportedTaskError):
        load_task(task_copy)


def test_refuses_docker_compose(task_copy):
    (task_copy / "environment" / "docker-compose.yaml").write_text("services: {}\n")
    with pytest.raises(UnsupportedTaskError):
        load_task(task_copy)
