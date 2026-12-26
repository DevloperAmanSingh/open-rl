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
uv run eval configs/sqli-login.toml  # score a model without training, needs TINKER_API_KEY
```

Run the tests for the code you changed. The Tinker live test costs money and only runs with `OPEN_RL_LIVE_TINKER=1`; do not set it unless asked.

## Layout

- `src/open_rl/types.py`: `Turn`, `Rollout` and `TrainSample`. Every component exchanges these records, so a change here touches all of them.
- `src/open_rl/sandbox/`: the `Sandbox` interface and its backends.
- `src/open_rl/env/`: Harbor task loading, the agent loop, grading, and one attempt end to end.
- `src/open_rl/trainer/`: the `Policy` and `Trainer` interfaces and their backends.
- `src/open_rl/orchestrator/`: scoring, the training loop and evaluation.
- `src/open_rl/entrypoints/`: the `rl`, `eval` and `check` commands.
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

## Commit messages

Every commit uses the Conventional Commits format:

```
<type>(<scope>): <summary>
```

- `type` is one of `feat`, `fix`, `docs`, `test`, `refactor`, `perf`, `style`, `build`, `ci` or `chore`.
- `scope` is the part of the project the commit touches: `sandbox`, `env`, `trainer`, `orchestrator`, `types`, `config`, `cli`, `tasks`, `readme`, `agents` or `deps`.
- `summary` is lower case, in the imperative ("add", not "added"), has no full stop, and keeps the whole first line under 72 characters.

Examples:

```
feat(sandbox): add modal backend
fix(trainer): mask replies cut off at the token limit
test(orchestrator): cover a step with no trainable group
docs(readme): document the eval command
ci(tests): run integration tests on python 3.13
build(deps): bump tinker to 0.44
```

Keep commits small: one logical change each, with its tests in the same commit or the one right after. Push straight to `main`; this repository does not use pull requests for routine work.
