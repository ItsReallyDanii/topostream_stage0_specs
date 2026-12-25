# AGENTS.md

Instructions for contributors and coding agents working in `topostream_stage0_specs`.

## Repository rules

Read `agents/00_repo_rules.md` before making changes to physics, simulation, schema, or pipeline code.

## Local setup and CI parity

GitHub Actions (`.github/workflows/ci.yml`) runs the full test suite and frozen benchmark verification on every pull request and push to `main` using Python 3.12 (`requires-python = ">=3.10"`).

Run the exact same setup and verification commands locally before opening or updating a pull request:

```bash
pip install -e ".[dev]"
make test
python -m pytest tests/test_benchmark_stage1.py -v
```

### What each command verifies

- `pip install -e ".[dev]"`: Installs `topostream` in editable mode along with core dependencies (`numpy`, `scipy`, `numba`, `jsonschema`, `pyyaml`) and development/test dependencies (`pytest`, `pytest-cov`, `pyyaml`) defined in `pyproject.toml`.
- `make test`: Runs `python -m pytest tests/ -v` across the full pytest suite.
- `python -m pytest tests/test_benchmark_stage1.py -v`: Runs the Stage 1 benchmark regression suite, verifying committed `frozen/` SHA-256 hashes against `manifest.json`, schema/structural invariants, and live rerun token counts and scalar observables (`helicity`, `helicity_err` within `1e-6`).
- `make benchmark-check` (optional same-machine check): Runs `python benchmarks/stage1_xy_single_sweep/run_benchmark.py --check`, comparing live rerun SHA-256 hashes against `manifest.json`. Per `benchmarks/stage1_xy_single_sweep/README.md`, byte-identical float64 hashes are only claimed on the same machine and package versions and are not enforced cross-platform in CI.

## Guardrails

- Run `make test` and `python -m pytest tests/test_benchmark_stage1.py -v` in strict mode; do not suppress non-zero exit codes or weaken test assertions to make checks pass.
- Do not modify frozen benchmark artifacts under `benchmarks/stage1_xy_single_sweep/frozen/` or `benchmarks/stage1_xy_single_sweep/manifest.json` unless you are making an intentional, reviewed physics or benchmark change.
- Never run `make benchmark-regenerate` in CI. Only run it locally when intentionally updating frozen benchmark references, and commit `frozen/` and `manifest.json` together.
