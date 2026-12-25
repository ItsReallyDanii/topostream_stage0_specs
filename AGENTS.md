# AGENTS.md — Developer & Agent Workflow Guide

Read [`agents/00_repo_rules.md`](agents/00_repo_rules.md) first for mandatory physics, CPU, schema, reproducibility, and code quality rules.

## Setup

Install the package with development dependencies (`pytest`, `ruff`, `mypy`, `pre-commit`):

```bash
pip install -e ".[dev]"
```

Install the Git pre-commit hooks so Ruff lint, Ruff format, and mypy run automatically on commit:

```bash
pre-commit install
```

## Local Quality Checks

Run the full local verification suite before pushing or opening a pull request. Each `Makefile` target matches the configured pre-commit hooks and `pyproject.toml` settings:

| Check | Make target | Equivalent command |
|---|---|---|
| Lint (including `T201` no-`print` in `src/`) | `make lint` | `ruff check src tests` |
| Formatting | `make format-check` | `ruff format --check src tests` |
| Static type checking (`src/`) | `make typecheck` | `mypy src` |
| Test suite | `make test` | `python -m pytest tests/ -v` |
| All pre-commit hooks | — | `pre-commit run --all-files` |

To auto-format files locally:

```bash
ruff format src tests
```

## Guardrails

- Do not use `print()` in library code under `src/` (enforced by Ruff `T201`); use Python's `logging` module.
- All functions under `src/` must have type annotations (enforced by `mypy` with `disallow_untyped_defs = true`).
- Do not disable lint rules globally, add broad `# noqa` suppressions, or skip pre-commit hooks (`--no-verify`).
