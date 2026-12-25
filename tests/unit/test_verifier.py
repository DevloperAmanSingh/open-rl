import pytest

from open_rl.env.verifier import VerifierError, parse_reward


@pytest.mark.parametrize(
    ("name", "content", "reward"),
    [
        ("reward.txt", "1", 1.0),
        ("reward.txt", "0.25\n", 0.25),
        ("reward.json", '{"reward": 0.5, "other": 3}', 0.5),
        ("reward.json", "1", 1.0),
    ],
)
def test_reads_the_reward(tmp_path, name, content, reward):
    (tmp_path / name).write_text(content)
    assert parse_reward(tmp_path) == reward


def test_json_wins_over_text(tmp_path):
    (tmp_path / "reward.txt").write_text("0")
    (tmp_path / "reward.json").write_text('{"reward": 1}')
    assert parse_reward(tmp_path) == 1.0


@pytest.mark.parametrize(
    ("name", "content"),
    [
        ("reward.txt", ""),
        ("reward.txt", "pass"),
        ("reward.txt", "nan"),
        ("reward.json", "{broken"),
        ("reward.json", '{"score": 1}'),
        ("reward.json", '{"reward": true}'),
        ("reward.json", '{"reward": "1"}'),
        ("reward.json", "Infinity"),
    ],
)
def test_a_bad_reward_file_is_an_error_not_a_zero(tmp_path, name, content):
    (tmp_path / name).write_text(content)
    with pytest.raises(VerifierError):
        parse_reward(tmp_path)


def test_no_reward_file_is_an_error(tmp_path):
    with pytest.raises(VerifierError):
        parse_reward(tmp_path)
