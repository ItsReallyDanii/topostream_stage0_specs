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

To build the wheel/sdist and verify the built wheel in a clean venv outside the repository:

```bash
python -m pip install build
rm -rf dist && python -m build
SMOKE_DIR="$(mktemp -d)"
python -m venv "${SMOKE_DIR}/venv"
"${SMOKE_DIR}/venv/bin/pip" install dist/topostream-*.whl
(cd "${SMOKE_DIR}" && "${SMOKE_DIR}/venv/bin/python" -c "from topostream.io.schema_validate import validate_token; validate_token({'schema_version':'1.1.0','token_type':'vortex','provenance':{'model':'XY','L':16,'T':0.5,'seed':42,'sweep_index':0,'schema_version':'1.1.0'},'vortex':{'id':'v_0','x':5.0,'y':5.0,'charge':1,'strength':1.0,'confidence':0.9}})")
rm -rf "${SMOKE_DIR}"
```

### What each test and benchmark command verifies

- `pip install -e ".[dev]"`: Installs `topostream` in editable mode along with core dependencies (`numpy`, `scipy`, `numba`, `jsonschema`, `pyyaml`) and development dependencies (`pytest`, `pytest-cov`, `pyyaml`, `ruff`, `mypy`, `pre-commit`) defined in `pyproject.toml`.
- `make test`: Runs `python -m pytest tests/ -v` across the full pytest suite.
- `python -m pytest tests/test_benchmark_stage1.py -v`: Runs the Stage 1 benchmark regression suite, verifying committed `frozen/` SHA-256 hashes against `manifest.json`, schema/structural invariants, and live rerun token counts and scalar observables (`helicity`, `helicity_err` within `1e-6`).
- `./scripts/sync_main_ruleset.sh --check-local`: Verifies that `.github/rulesets/main.json` stays aligned with the CI job name in `.github/workflows/ci.yml`.
- `python -m build` + clean-venv wheel smoke test: Builds the wheel and sdist and verifies that installing `dist/topostream-*.whl` outside the repository bundles `topology_event_stream.schema.json` and passes `validate_token` without `FileNotFoundError`.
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

- `Ruleset Drift Audit` (`.github/workflows/ruleset-drift-audit.yml`) runs the read-only `audit-main-ruleset` job (`permissions: contents: read`, `GH_TOKEN: ${{ github.token }}`) automatically on `pull_request` targeting `main` (`--check-local`) and on `push` to `main` (`--check --allow-unverified-auto-merge`) when `.github/rulesets/main.json`, `.github/workflows/ci.yml`, `.github/workflows/ruleset-drift-audit.yml`, or `scripts/sync_main_ruleset.sh` changes, as well as on its daily `schedule` and default manual `workflow_dispatch` (`apply_ruleset=false`) triggers. When live drift is detected, `audit-main-ruleset` also checks whether the `ruleset-admin` environment is configured or still requires one-time admin bootstrap and prints tailored remediation steps.
- Maintainers can also apply `.github/rulesets/main.json` and enable `allow_auto_merge=true` without local admin CLI setup via the gated `workflow_dispatch` apply path (`apply_ruleset=true`). One-time admin bootstrap requires creating the `ruleset-admin` GitHub environment with required reviewer approval and a `main`-only deployment branch policy, and storing `RULESET_ADMIN_TOKEN` (a least-privilege GitHub App installation token or fine-grained PAT scoped strictly to repository Administration read/write on this repository) as an environment secret. Before mutating live settings, the `apply-main-ruleset` job runs a preflight check that verifies `RULESET_ADMIN_TOKEN` presence and repository Administration access (`GET /repos/{owner}/{repo}` metadata and `GET /repos/{owner}/{repo}/rulesets`), failing fast with exact bootstrap steps if the environment, secret, or permission is missing, and then runs `./scripts/sync_main_ruleset.sh --apply --repo "${GITHUB_REPOSITORY}"` to apply `.github/rulesets/main.json` and verify `allow_auto_merge=true`:

```bash
gh workflow run ruleset-drift-audit.yml --ref main -f apply_ruleset=true
```

## Guardrails

- Do not use `print()` in library code under `src/` (enforced by Ruff `T201`); use Python's `logging` module.
- All functions under `src/` must have type annotations (enforced by `mypy` with `disallow_untyped_defs = true`).
- Do not disable lint rules globally, add broad `# noqa` suppressions, or skip pre-commit hooks (`--no-verify`).
- Keep `.github/rulesets/main.json` aligned with `.github/workflows/ci.yml` whenever CI job names change; a name mismatch blocks all merges to `main`.
- Run `make test` and `python -m pytest tests/test_benchmark_stage1.py -v` in strict mode; do not suppress non-zero exit codes or weaken test assertions to make checks pass.
- Do not modify frozen benchmark artifacts under `benchmarks/stage1_xy_single_sweep/frozen/` or `benchmarks/stage1_xy_single_sweep/manifest.json` unless you are making an intentional, reviewed physics or benchmark change.
- Never run `make benchmark-regenerate` in CI. Only run it locally when intentionally updating frozen benchmark references, and commit `frozen/` and `manifest.json` together.
