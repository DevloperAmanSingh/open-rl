# AGENTS.md

Instructions for coding agents working in this repository.

## Commands

```bash
uv sync --extra tinker           # install everything, including the Tinker trainer
uv run pytest tests/unit         # fast, no Docker
uv run pytest tests/integration  # starts Docker containers
uv run ruff check . && uv run ruff format .
uv run check tasks               # the example task's grader: solution scores 1, doing nothing scores 0
uv run rl configs/sqli-login.toml  # a training run, needs TINKER_API_KEY
```

Run the tests for the code you changed. The Tinker live test costs money and only runs with `OPEN_RL_LIVE_TINKER=1`; do not set it unless asked.

## Layout

- `src/open_rl/types.py`: `Turn`, `Rollout` and `TrainSample`. Every component exchanges these records, so a change here touches all of them.
- `src/open_rl/sandbox/`: the `Sandbox` interface and its backends.
- `src/open_rl/env/`: Harbor task loading, the agent loop, grading, and one attempt end to end.
- `src/open_rl/trainer/`: the `Policy` and `Trainer` interfaces and their backends.
- `src/open_rl/orchestrator/`: scoring and the training loop.
- `src/open_rl/entrypoints/`: the `rl` and `check` commands.
- `tests/fakes.py`: a scripted model and a fake sandbox for tests.

## Rules

- The core has no runtime dependencies. A backend that needs a library goes behind an optional extra, and is imported only where that backend is chosen.
- The orchestrator and the agent loop use the interfaces in `sandbox/base.py` and `trainer/base.py`. They never import a backend.
- A Harbor feature that is not supported is refused in `env/harbor.py` with an error that names it. Never run a task with part of its configuration ignored.
- A sandbox failure or a grader crash is an error with `reward = None`. It is never a reward of 0.
- Tokens are stored exactly as sampled. Nothing re-tokenizes a reply after the fact.
- Every reply carries the `policy_version` of the weights that wrote it.
- New behaviour comes with a test. Logic is tested with the fakes; anything that touches a real container gets an integration test.
- Comments say why, not what. Keep the code short enough to read in one sitting.
