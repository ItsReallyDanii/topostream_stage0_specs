"""Tests for the shared wheel smoke-test script and workflow integration."""

import os
import stat
import subprocess
from pathlib import Path

import yaml


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "smoke_test_wheel.sh"
CI_WORKFLOW = REPO_ROOT / ".github" / "workflows" / "ci.yml"
RELEASE_WORKFLOW = REPO_ROOT / ".github" / "workflows" / "release.yml"


def test_smoke_test_script_exists_is_executable_and_valid_bash():
    assert SCRIPT.is_file(), f"Missing {SCRIPT}"
    mode = SCRIPT.stat().st_mode
    assert mode & stat.S_IXUSR, f"{SCRIPT} must have user executable bit set"
    assert os.access(SCRIPT, os.X_OK), f"{SCRIPT} must be executable"

    result = subprocess.run(
        ["bash", "-n", str(SCRIPT)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_workflows_invoke_shared_smoke_test_script():
    ci_text = CI_WORKFLOW.read_text(encoding="utf-8")
    release_text = RELEASE_WORKFLOW.read_text(encoding="utf-8")

    ci_parsed = yaml.safe_load(ci_text)
    release_parsed = yaml.safe_load(release_text)

    ci_steps = ci_parsed["jobs"]["test-and-benchmark"]["steps"]
    ci_runs = "\n".join(step.get("run", "") for step in ci_steps)
    assert "./scripts/smoke_test_wheel.sh" in ci_runs
    assert "validate_token" not in ci_runs

    release_steps = release_parsed["jobs"]["build"]["steps"]
    release_runs = "\n".join(step.get("run", "") for step in release_steps)
    assert './scripts/smoke_test_wheel.sh "Release wheel"' in release_runs
    assert "validate_token" not in release_runs


def test_smoke_test_script_fails_when_zero_wheels_found(tmp_path):
    (tmp_path / "dist").mkdir()

    result = subprocess.run(
        [str(SCRIPT)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    assert "no wheel matching dist/topostream-*.whl" in result.stderr


def test_smoke_test_script_fails_when_multiple_wheels_found(tmp_path):
    dist_dir = tmp_path / "dist"
    dist_dir.mkdir()
    (dist_dir / "topostream-0.1.0-py3-none-any.whl").write_text("", encoding="utf-8")
    (dist_dir / "topostream-0.2.0-py3-none-any.whl").write_text("", encoding="utf-8")

    result = subprocess.run(
        [str(SCRIPT)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    assert "expected exactly one wheel" in result.stderr
