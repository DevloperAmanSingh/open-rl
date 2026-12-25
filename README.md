<h3 align="center">
open-rl: reinforcement learning infrastructure for LLM agents
</h3>

---

open-rl is a small framework for reinforcement learning on LLM agents. An agent works on a task inside a sandbox, the task's test script scores the result, and the attempt is saved as the exact tokens a trainer learns from.

With open-rl you can:

- Run any single-container task written in the [Harbor](https://github.com/harbor-framework/harbor) format.
- Check a task before you use it. Its own solution must score 1 and an agent that does nothing must score 0.
- Let a model work on a task with a bash tool and get back its token ids, log-probabilities and reward.
- Connect your own model by writing one method, or another sandbox provider by writing six.

The code is plain Python with no runtime dependencies, and it is short enough to read in one sitting.

## Install

open-rl needs Python 3.12 or newer, [uv](https://docs.astral.sh/uv/) and a running Docker daemon.

```bash
git clone https://github.com/DevloperAmanSingh/open-rl.git
cd open-rl
uv sync
```

## Check a task

The repository ships one example task, a login function with a SQL injection bug. `check` runs the task's own solution and a do-nothing agent, and grades both:

```bash
uv run check examples/sqli-login/tasks
```

```
ok  oracle expected 1.0 got 1.0  open-rl/sqli-login
ok  nop    expected 0.0 got 0.0  open-rl/sqli-login
```

Point it at a folder of tasks to check them all. Logs from each run are saved under `runs/check/`.

## Run a model on a task

A model plugs in through one method, `sample`. It receives the conversation and returns the next assistant message together with the tokens behind it. This example uses a stand-in model that gives up straight away, so it scores 0:

```python
import asyncio
from pathlib import Path

from open_rl.env.agent import AgentConfig
from open_rl.env.harbor import load_task
from open_rl.env.rollout import run_rollout
from open_rl.sandbox.docker import DockerBackend
from open_rl.trainer.base import Sample
from open_rl.types import Turn


class GivesUp:
    async def sample(self, messages, tools, *, max_tokens, temperature):
        turn = Turn(
            prompt_ids=(1, 2, 3),
            action_ids=(4,),
            action_logprobs=(-0.1,),
            finish_reason="stop",
            policy_version=0,
        )
        return Sample(turn, {"role": "assistant", "content": "I can't fix this."})


task = load_task(Path("examples/sqli-login/tasks/sqli_login"))
rollout = asyncio.run(
    run_rollout(task, DockerBackend(), GivesUp(), AgentConfig(), Path("runs/demo"))
)
print(rollout.reward, rollout.stop_reason, len(rollout.turns))  # 0.0 done 1
```

A real model returns a message with a `bash` tool call. open-rl runs the command in the sandbox, sends the output back, and repeats until the model answers without a tool call.

## What a rollout contains

`run_rollout` returns one `Rollout` per attempt:

| Field | Meaning |
|---|---|
| `turns` | One `Turn` per model reply: the tokens it saw, the tokens it wrote, the log-probability of each written token, and the version of the weights that wrote it |
| `reward` | The score from the task's tests, or `None` if the attempt broke |
| `stop_reason` | `done`, `max_turns`, `length`, `context` or `timeout` |
| `error` | What broke, when something did |

A sandbox failure or a crashing test script gives `reward = None` with an `error`. It is never recorded as a score of 0, so infrastructure problems can't be mistaken for wrong answers.

## Harbor support

open-rl reads the standard Harbor task folder:

```
my_task/
  task.toml               # time limits, network, grader settings
  instruction.md          # what the model reads
  environment/Dockerfile  # the sandbox image
  solution/solve.sh       # a correct solution
  tests/test.sh           # writes the score to /logs/verifier/reward.txt
```

From `task.toml` it applies agent and verifier time limits, environment variables, users, the working directory, CPU and memory limits, and `no-network` mode. With `environment_mode = "separate"`, the tests run in a fresh sandbox that receives only the files listed under `artifacts`, so nothing else the agent left behind can affect the score.

A task that uses docker-compose, multiple steps, healthchecks or a host allowlist is refused with an error that names the feature. open-rl does not run a task with part of its configuration ignored.

## Layout

```
src/open_rl/
  types.py          # Turn and Rollout, the records every component shares
  sandbox/
    base.py         # the sandbox interface
    docker.py       # local Docker containers
  env/
    harbor.py       # loads Harbor task folders
    agent.py        # the agent loop and the bash tool
    verifier.py     # runs the tests and reads the reward
    trial.py        # sandbox, agent and grading for one attempt
    rollout.py      # one attempt as a Rollout record
  trainer/
    base.py         # the Policy interface a model implements
  entrypoints/
    check.py        # the check command
examples/           # example tasks
tests/
```

## Add a backend

A sandbox provider implements `exec`, `upload_file`, `upload_dir`, `download_file`, `download_dir` and `stop`, plus a `start` method that creates the sandbox from a `SandboxSpec`. The method names follow Harbor's. See `src/open_rl/sandbox/docker.py` for a complete example.

A model implements `Policy.sample`, as shown above. It owns the chat template: it turns the messages into tokens and parses the reply into a message with tool calls.

## Tests

```bash
uv run pytest tests/unit         # no Docker needed
uv run pytest tests/integration  # starts Docker containers
```
