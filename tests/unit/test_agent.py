import asyncio
from pathlib import Path

from fakes import FakeSandbox, ScriptedPolicy, bash, say

from open_rl.env.agent import AgentConfig, Episode, clip, run_agent
from open_rl.env.harbor import load_task
from open_rl.sandbox.base import ExecResult

TASK = load_task(Path(__file__).parents[2] / "examples" / "sqli-login" / "tasks" / "sqli_login")


def run(policy, sandbox=None, **config):
    episode, sandbox = Episode(), sandbox or FakeSandbox()
    asyncio.run(run_agent(TASK, sandbox, policy, AgentConfig(**config), episode))
    return episode, sandbox


def test_runs_commands_until_the_model_answers_without_a_tool():
    policy = ScriptedPolicy([bash("ls /app"), bash("cat /app/login.py"), say("Fixed.")])
    episode, sandbox = run(policy)
    assert sandbox.commands == ["ls /app", "cat /app/login.py"]
    assert (episode.stop_reason, len(episode.turns)) == ("done", 3)
    # The model first sees the system prompt and the task, then each command's output.
    assert [m["role"] for m in policy.seen[0]] == ["system", "user"]
    assert policy.seen[0][1]["content"] == TASK.instruction
    tool_message = policy.seen[1][-1]
    assert (tool_message["role"], tool_message["tool_call_id"]) == ("tool", "call_1")
    assert tool_message["content"] == "exit code: 0\nstdout:\nout\n"


def test_stops_at_max_turns():
    episode, sandbox = run(ScriptedPolicy([bash("ls")] * 5), max_turns=2)
    assert (episode.stop_reason, len(episode.turns), len(sandbox.commands)) == ("max_turns", 2, 2)


def test_a_cut_off_reply_ends_the_episode_without_running_it():
    episode, sandbox = run(ScriptedPolicy([bash("rm -rf /")], finish_reason="length"))
    assert (episode.stop_reason, len(episode.turns), sandbox.commands) == ("length", 1, [])


def test_an_unparseable_reply_ends_the_episode_without_running_it():
    episode, sandbox = run(ScriptedPolicy([bash("ls")], parse_error="bad tool call"))
    assert (episode.stop_reason, len(episode.turns), sandbox.commands) == ("parse_error", 1, [])


def test_a_full_context_ends_the_episode_and_keeps_the_turns():
    episode, _ = run(ScriptedPolicy([bash("ls")]))
    assert (episode.stop_reason, len(episode.turns)) == ("context", 1)


def test_a_bad_tool_call_is_explained_to_the_model():
    wrong_tool, bad_json, not_text = bash("ls"), bash("ls"), bash("ls")
    wrong_tool["tool_calls"][0]["function"]["name"] = "python"
    bad_json["tool_calls"][0]["function"]["arguments"] = "{command: ls"
    not_text["tool_calls"][0]["function"]["arguments"] = '{"command": 5}'
    policy = ScriptedPolicy([wrong_tool, bad_json, not_text, say("done")])
    episode, sandbox = run(policy)
    assert sandbox.commands == [] and episode.stop_reason == "done"
    assert all(seen[-1]["content"].startswith("Error:") for seen in policy.seen[1:])


def test_long_output_and_timeouts_are_reported():
    sandbox = FakeSandbox(ExecResult("a" * 500 + "z" * 500, "warn", 124, timed_out=True))
    policy = ScriptedPolicy([bash("yes"), say("done")])
    run(policy, sandbox, max_output_chars=200, command_timeout_sec=5)
    output = policy.seen[1][-1]["content"]
    assert output.startswith("The command was stopped after 5 seconds.\nstdout:\n" + "a" * 50)
    assert "[... 900 characters cut ...]" in output and output.endswith("stderr:\nwarn")


def test_clip_keeps_both_ends():
    assert clip("short", 10) == "short"
    assert clip("abcdefghij", 4) == "ab\n[... 6 characters cut ...]\nij"
