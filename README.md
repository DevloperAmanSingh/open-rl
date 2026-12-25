<h3 align="center">
open-rl: a small, hackable RL framework for LLM agents
</h3>

---

## Overview

open-rl trains LLM agents with reinforcement learning on tasks that run in sandboxes.
Version one runs on a single machine as one program.

Status: early. The sandbox and the agent loop work. The trainer and orchestrator are not built yet.

- **Harbor tasks.** Runs tasks in the Harbor format.
- **Swappable parts.** The trainer and the sandbox are interfaces, picked in the config file.
- **One config, one command.** A run is one TOML file.

## Backends

| Part | Works today | Planned |
|---|---|---|
| Sandbox | Docker | Modal |
| Task format | Harbor | |
| Trainer | | Tinker, then PyTorch on a rented GPU |

Harbor support covers single-container tasks: time limits, env vars, users, working folder,
CPU and memory, no-network mode, and grading in a fresh sandbox that receives only the
artifacts. Tasks that use docker-compose, multiple steps, healthchecks or host allowlists
are refused with an error.

## Layout

```
src/open_rl/
  entrypoints/    # the commands: rl, eval
  orchestrator/   # the loop: collect rollouts, score, batch, train
  trainer/        # trainer interface and backends
  sandbox/        # sandbox interface and backends
  env/            # Harbor task loader and the agent loop
  configs/        # config classes
  utils/
examples/         # ready-to-run configs
tests/
  unit/
  integration/
```

## Setup

```bash
uv sync
```

Check that a task's grader is sound (needs Docker running). The task's own solution must
score 1 and doing nothing must score 0:

```bash
uv run check examples/sqli-login/tasks
```

## Tests

```bash
uv run pytest tests/unit         # no Docker needed
uv run pytest tests/integration  # starts Docker containers
```
