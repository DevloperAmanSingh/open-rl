<h3 align="center">
open-rl: reinforcement learning infrastructure for LLM agents
</h3>

<p align="center">
  <a href="https://github.com/DevloperAmanSingh/open-rl/actions/workflows/tests.yml"><img src="https://github.com/DevloperAmanSingh/open-rl/actions/workflows/tests.yml/badge.svg" alt="Tests"></a>
  <a href="https://github.com/DevloperAmanSingh/open-rl/actions/workflows/style.yml"><img src="https://github.com/DevloperAmanSingh/open-rl/actions/workflows/style.yml/badge.svg" alt="Style"></a>
  <img src="https://img.shields.io/badge/python-3.12%2B-blue" alt="Python 3.12+">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-blue" alt="License: Apache 2.0"></a>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/architecture-dark.svg">
    <img src="assets/architecture-light.svg" alt="Harbor tasks go to the orchestrator, which starts attempts in sandboxes. The agent loop samples replies from the trainer, the verifier scores each attempt, and the orchestrator sends the scored rollouts to the trainer." width="820">
  </picture>
</p>

open-rl is a small framework for reinforcement learning on LLM agents. An agent works on a task inside a sandbox, the task's test script scores the result, and the model is updated to make the attempts that scored well more likely.

With open-rl you can:

- Run any single-container task written in the [Harbor](https://github.com/harbor-framework/harbor) format.
- Check a task before you use it. Its own solution must score 1 and an agent that does nothing must score 0.
- Let a model work on a task with a bash tool and get back its token ids, log-probabilities and reward.
- Train a LoRA adapter on those attempts with one command and one config file.
- Swap the trainer or the sandbox provider. Each one sits behind a small interface.

The core is plain Python with no runtime dependencies. The Tinker trainer is an optional extra.

## Install

open-rl needs Python 3.12 or newer, [uv](https://docs.astral.sh/uv/) and a running Docker daemon.

```bash
git clone https://github.com/DevloperAmanSingh/open-rl.git
cd open-rl
uv sync                  # sandboxes, tasks and the agent loop
uv sync --extra tinker   # also the Tinker trainer
```

## Check a task

The repository ships one example task, a login function with a SQL injection bug. `check` runs the task's own solution and a do-nothing agent, and grades both:

```bash
uv run check tasks
```

```
ok  oracle expected 1.0 got 1.0  open-rl/sqli-login
ok  nop    expected 0.0 got 0.0  open-rl/sqli-login
```

Point it at a folder of tasks to check them all. Logs from each run are saved under `runs/check/`.

## Train

Training needs the `tinker` extra and a [Tinker](https://tinker-docs.thinkingmachines.ai) API key in `TINKER_API_KEY`. Tinker hosts the model and runs sampling and weight updates, so no local GPU is needed.

```bash
uv run rl configs/sqli-login.toml
```

A run is described by one TOML file:

```toml
tasks = "../tasks"       # a task folder or a folder of tasks, relative to this file

[trainer]
backend = "tinker"
model = "Qwen/Qwen3.5-4B"
lora_rank = 32
learning_rate = 1e-5

[sandbox]
backend = "docker"

[agent]
max_turns = 15
max_tokens = 2048        # per model reply
temperature = 1.0

[orchestrator]
group_size = 8           # attempts per task
groups_per_batch = 1     # tasks per weight update
max_steps = 3
max_parallel_rollouts = 8

[eval]
attempts_per_task = 8
max_parallel_rollouts = 8
```

Each step works like this:

1. The orchestrator takes the next `groups_per_batch` tasks and runs `group_size` attempts at each one in parallel sandboxes.
2. Every attempt is scored against the other attempts at the same task. Its advantage is its reward minus the group's mean reward.
3. The trainer makes one weight update that raises the probability of the tokens in attempts with a positive advantage and lowers it for the rest.
4. The next step samples from the updated weights.

A group where every attempt got the same reward teaches nothing, so it is dropped. Attempts that broke are left out of the mean. If nothing is left in a step, the weights are not updated.

Each run writes to `runs/<config>-<time>/`: `metrics.jsonl` has one line per step, `rollouts.jsonl` has every attempt with its tokens, and the test logs of each attempt sit in their own folders. A checkpoint is saved at the end and its path is printed.

### What to watch in the metrics

| Metric | Meaning |
|---|---|
| `reward_mean` | Mean reward of the step's attempts. This should rise as the model learns. |
| `groups_trained` | Groups that had mixed rewards. If it stays at 0, the tasks are too easy or too hard for the model. |
| `broken_rollouts` | Attempts that failed for infrastructure reasons. |
| `stop_reasons` | How attempts ended: `done`, `max_turns`, `length`, `parse_error`, `context` or `timeout`. |
| `kl_sample_train` | Gap between the probabilities recorded when sampling and the ones the trainer computes. It should be close to 0. A large value means the trainer is not seeing the tokens the model saw. |

## Evaluate

`eval` runs the model on every task several times and reports the scores. No weights change. It reads the same config file as training.

```bash
uv run eval configs/sqli-login.toml                 # the base model
uv run eval configs/sqli-login.toml <checkpoint>    # a trained model
```

The checkpoint is the path that `rl` prints at the end of a run. Score the base model before training and the checkpoint after it to see what the training changed.

```
open-rl/sqli-login: solved 3/8, reward 0.375
All 1 tasks: solved 3/8, reward 0.375
```

| Result | Meaning |
|---|---|
| `solved` | Attempts with a reward of exactly 1. Partial credit does not count. |
| `solve_rate` | `solved` divided by the attempts that were graded. |
| `reward_mean` | Mean reward of the graded attempts, partial credit included. |
| `broken` | Attempts that failed for infrastructure reasons. They are left out of both rates. |
| `tasks_solved` | Tasks with at least one solved attempt. |

Each run writes to `runs/<config>-eval-<time>/`: `results.json` has the scores overall and per task, and `rollouts.jsonl` has every attempt with its tokens.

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


task = load_task(Path("tasks/sqli_login"))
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
| `stop_reason` | `done`, `max_turns`, `length`, `parse_error`, `context` or `timeout` |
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

## Add a backend

A sandbox provider implements `exec`, `upload_file`, `upload_dir`, `download_file`, `download_dir` and `stop`, plus a `start` method that creates the sandbox from a `SandboxSpec`. The method names follow Harbor's. See `src/open_rl/sandbox/docker.py` for a complete example.

A model implements `Policy.sample`, as shown above. It owns the chat template: it turns the messages into tokens and parses the reply into a message with tool calls.

A trainer also implements `train_step` and `save`. `train_step` receives rollouts with their advantages already computed, so it only has to turn them into a loss. `trainer/sequences.py` gives the token sequences and the mask of tokens the model wrote. See `src/open_rl/trainer/tinker.py`.

## Tests

```bash
uv run pytest tests/unit         # no Docker needed
uv run pytest tests/integration  # starts Docker containers
uv run ruff check . && uv run ruff format .
```

One test calls the real Tinker API, which can cost money, so it only runs when asked:

```bash
OPEN_RL_LIVE_TINKER=1 TINKER_API_KEY=... uv run pytest tests/integration/test_tinker_live.py
```

`uv run pre-commit install` runs the ruff checks before each commit. [AGENTS.md](AGENTS.md) has the rules for coding agents working in this repository.

## License

open-rl is licensed under the [Apache 2.0 license](LICENSE).
