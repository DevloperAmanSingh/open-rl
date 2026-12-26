from pathlib import Path

import pytest

from open_rl.configs.rl import ConfigError, load_config

EXAMPLE = Path(__file__).parents[2] / "examples" / "sqli-login" / "rl.toml"


def test_loads_the_example_config():
    config = load_config(EXAMPLE)
    assert config.tasks == EXAMPLE.parent / "tasks"
    assert (config.trainer.backend, config.trainer.model) == ("tinker", "Qwen/Qwen3.5-4B")
    assert (config.orchestrator.group_size, config.orchestrator.max_steps) == (8, 3)
    assert (config.agent.max_turns, config.agent.command_timeout_sec) == (15, 120.0)


@pytest.mark.parametrize(
    "text",
    [
        'tasks = "t"',  # no trainer
        '[trainer]\nmodel = "m"',  # no tasks
        'tasks = "t"\nextra = 1\n[trainer]\nmodel = "m"',
        'tasks = "t"\n[trainer]\nmodel = "m"\n[agent]\nmax_turn = 3',  # typo
        'tasks = "t"\n[trainer]\nlora_rank = 8',  # no model
    ],
)
def test_bad_configs_are_refused(tmp_path, text):
    path = tmp_path / "rl.toml"
    path.write_text(text)
    with pytest.raises(ConfigError):
        load_config(path)
