# AGENTS.md — Developer & Agent Workflow Guide

Instructions for contributors and coding agents working in `topostream_stage0_specs`.

## Repository Rules

Read [`agents/00_repo_rules.md`](agents/00_repo_rules.md) first for mandatory physics, CPU, simulation, schema, reproducibility, and code quality rules.

## Setup

Install the package in editable mode with core and development dependencies (`pytest`, `pytest-cov`, `pyyaml`, `ruff`, `mypy`, `pre-commit`):

```bash
pip install -e ".[dev]"
```

Install the Git pre-commit hooks so Ruff lint, Ruff format, and mypy run automatically on commit:

```bash
pre-commit install
```

## Local Quality Checks & CI Parity

GitHub Actions (`.github/workflows/ci.yml`) runs the full test suite and frozen benchmark verification on every pull request and push to `main` using Python 3.12 (`requires-python = ">=3.10"`).

Run the full local verification suite before pushing or opening/updating a pull request. Each `Makefile` target matches the configured pre-commit hooks and `pyproject.toml` settings:

| Check | Make target | Equivalent command |
|---|---|---|
| Lint (including `T201` no-`print` in `src/`) | `make lint` | `ruff check src tests` |
| Formatting | `make format-check` | `ruff format --check src tests` |
| Static type checking (`src/`) | `make typecheck` | `mypy src` |
| Test suite | `make test` | `python -m pytest tests/ -v` |
| Frozen benchmark regression suite | — | `python -m pytest tests/test_benchmark_stage1.py -v` |
| Main branch ruleset parity | — | `./scripts/sync_main_ruleset.sh --check-local` |
| All pre-commit hooks | — | `pre-commit run --all-files` |

To auto-format files locally:

```bash
ruff format src tests
```

### What each test and benchmark command verifies

- `pip install -e ".[dev]"`: Installs `topostream` in editable mode along with core dependencies (`numpy`, `scipy`, `numba`, `jsonschema`, `pyyaml`) and development dependencies (`pytest`, `pytest-cov`, `pyyaml`, `ruff`, `mypy`, `pre-commit`) defined in `pyproject.toml`.
- `make test`: Runs `python -m pytest tests/ -v` across the full pytest suite.
- `python -m pytest tests/test_benchmark_stage1.py -v`: Runs the Stage 1 benchmark regression suite, verifying committed `frozen/` SHA-256 hashes against `manifest.json`, schema/structural invariants, and live rerun token counts and scalar observables (`helicity`, `helicity_err` within `1e-6`).
- `./scripts/sync_main_ruleset.sh --check-local`: Verifies that `.github/rulesets/main.json` stays aligned with the CI job name in `.github/workflows/ci.yml`.
- `make benchmark-check` (optional same-machine check): Runs `python benchmarks/stage1_xy_single_sweep/run_benchmark.py --check`, comparing live rerun SHA-256 hashes against `manifest.json`. Per `benchmarks/stage1_xy_single_sweep/README.md`, byte-identical float64 hashes are only claimed on the same machine and package versions and are not enforced cross-platform in CI.

## Merge gate and branch ruleset

- Merges to `main` are gated by the strict GitHub branch ruleset defined in `.github/rulesets/main.json`: pull requests are required, force pushes and branch deletion are blocked, and the required CI status check `Test and Benchmark Check` must report `success` before merging.
- Strict up-to-date branch enforcement (`strict_required_status_checks_policy: true`) is enabled: if `main` advances while a pull request is open, update the PR branch against `main` and wait for `Test and Benchmark Check` to pass on the updated head before merging (or enable GitHub auto-merge so GitHub lands the PR automatically once checks pass).
- Repository admins can apply the declarative ruleset, enable GitHub auto-merge, and audit live `rules/branches/main` drift (including `allow_auto_merge`) using an admin-scoped `gh` CLI session (bare `--check` requires an admin-scoped token because GitHub omits `allow_auto_merge` from `GET /repos/{owner}/{repo}` for read-only tokens):

```bash
./scripts/sync_main_ruleset.sh --apply
./scripts/sync_main_ruleset.sh --check
```

- Read-only tokens (such as `.github/workflows/ruleset-drift-audit.yml` with `permissions: contents: read`) can audit live `rules/branches/main` drift while warning when `allow_auto_merge` is omitted by passing `--allow-unverified-auto-merge` (an explicit `allow_auto_merge: false` still fails):

```bash
./scripts/sync_main_ruleset.sh --check --allow-unverified-auto-merge
```

- `Ruleset Drift Audit` (`.github/workflows/ruleset-drift-audit.yml`) runs automatically on `pull_request` targeting `main` (running `--check-local`) and on `push` to `main` (running `--check --allow-unverified-auto-merge`) when `.github/rulesets/main.json`, `.github/workflows/ci.yml`, `.github/workflows/ruleset-drift-audit.yml`, or `scripts/sync_main_ruleset.sh` changes, in addition to its daily `schedule` and manual `workflow_dispatch` triggers.

## Guardrails

- Do not use `print()` in library code under `src/` (enforced by Ruff `T201`); use Python's `logging` module.
- All functions under `src/` must have type annotations (enforced by `mypy` with `disallow_untyped_defs = true`).
- Do not disable lint rules globally, add broad `# noqa` suppressions, or skip pre-commit hooks (`--no-verify`).
- Keep `.github/rulesets/main.json` aligned with `.github/workflows/ci.yml` whenever CI job names change; a name mismatch blocks all merges to `main`.
- Run `make test` and `python -m pytest tests/test_benchmark_stage1.py -v` in strict mode; do not suppress non-zero exit codes or weaken test assertions to make checks pass.
- Do not modify frozen benchmark artifacts under `benchmarks/stage1_xy_single_sweep/frozen/` or `benchmarks/stage1_xy_single_sweep/manifest.json` unless you are making an intentional, reviewed physics or benchmark change.
- Never run `make benchmark-regenerate` in CI. Only run it locally when intentionally updating frozen benchmark references, and commit `frozen/` and `manifest.json` together.
