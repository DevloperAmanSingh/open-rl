<h3 align="center">
open-rl: a small, hackable RL framework for LLM agents
</h3>

---

## Overview

open-rl trains LLM agents with reinforcement learning on tasks that run in sandboxes.
Version one runs on a single machine as one program.

Status: early. The folders exist, the components are being built one at a time.

- **Harbor tasks.** Runs tasks in the Harbor format.
- **Swappable parts.** The trainer and the sandbox are interfaces, picked in the config file.
- **One config, one command.** A run is one TOML file.

## Backends

| Part | Planned first | Later |
|---|---|---|
| Trainer | Tinker | PyTorch on a rented GPU |
| Sandbox | Docker | Modal |
| Task format | Harbor | |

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
