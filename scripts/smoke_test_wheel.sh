#!/usr/bin/env bash
set -euo pipefail

WHEEL_PATTERN="dist/topostream-*.whl"
SUCCESS_MESSAGE="Wheel smoke test passed."
POSITIONAL_COUNT=0

usage() {
  cat <<'EOF'
Usage: scripts/smoke_test_wheel.sh [OPTIONS] [WHEEL_PATH_OR_GLOB] [SUCCESS_MESSAGE]

Install a built topostream wheel into a clean temporary virtual environment and
verify the bundled schema validator from outside the repo.

Options:
  --wheel PATH_OR_GLOB   Wheel file path or glob pattern (default: dist/topostream-*.whl)
  --message MESSAGE      Success message to print on pass (default: "Wheel smoke test passed.")
  -h, --help             Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --wheel)
      WHEEL_PATTERN="${2:?--wheel requires a value}"
      shift 2
      ;;
    --message)
      SUCCESS_MESSAGE="${2:?--message requires a value}"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    --)
      shift
      while [[ $# -gt 0 ]]; do
        POSITIONAL_COUNT=$((POSITIONAL_COUNT + 1))
        if [[ "${POSITIONAL_COUNT}" -eq 1 ]]; then
          WHEEL_PATTERN="$1"
        elif [[ "${POSITIONAL_COUNT}" -eq 2 ]]; then
          SUCCESS_MESSAGE="$1"
        else
          echo "Error: unexpected positional argument: $1" >&2
          usage >&2
          exit 2
        fi
        shift
      done
      ;;
    -*)
      echo "Error: unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
    *)
      POSITIONAL_COUNT=$((POSITIONAL_COUNT + 1))
      if [[ "${POSITIONAL_COUNT}" -eq 1 ]]; then
        WHEEL_PATTERN="$1"
      elif [[ "${POSITIONAL_COUNT}" -eq 2 ]]; then
        SUCCESS_MESSAGE="$1"
      else
        echo "Error: unexpected positional argument: $1" >&2
        usage >&2
        exit 2
      fi
      shift
      ;;
  esac
done

PYTHON_BIN="${PYTHON:-}"
if [[ -z "${PYTHON_BIN}" ]]; then
  if command -v python >/dev/null 2>&1; then
    PYTHON_BIN="python"
  elif command -v python3 >/dev/null 2>&1; then
    PYTHON_BIN="python3"
  else
    echo "Error: python or python3 is required." >&2
    exit 1
  fi
fi

WHEEL_ABS_PATH="$("${PYTHON_BIN}" - "${WHEEL_PATTERN}" <<'PY'
import glob
import sys
from pathlib import Path

pattern = sys.argv[1]
candidate = Path(pattern)
if candidate.is_file():
    matches = [candidate.resolve()]
else:
    matches = sorted(
        Path(match).resolve() for match in glob.glob(pattern) if Path(match).is_file()
    )

if not matches:
    print(f"Error: no wheel matched '{pattern}'.", file=sys.stderr)
    sys.exit(1)
if len(matches) > 1:
    joined = ", ".join(str(m) for m in matches)
    print(
        f"Error: expected exactly one wheel matching '{pattern}', found {len(matches)}: {joined}",
        file=sys.stderr,
    )
    sys.exit(1)

print(matches[0])
PY
)"

SMOKE_DIR="$(mktemp -d)"
trap 'rm -rf "${SMOKE_DIR}"' EXIT

"${PYTHON_BIN}" -m venv "${SMOKE_DIR}/venv"
"${SMOKE_DIR}/venv/bin/pip" install --upgrade pip
"${SMOKE_DIR}/venv/bin/pip" install "${WHEEL_ABS_PATH}"

(
  cd "${SMOKE_DIR}"
  "${SMOKE_DIR}/venv/bin/python" - "${SUCCESS_MESSAGE}" <<'PY'
import sys
import jsonschema
from topostream.io.schema_validate import validate_token

validate_token(
    {
        "schema_version": "1.1.0",
        "token_type": "vortex",
        "provenance": {
            "model": "XY",
            "L": 16,
            "T": 0.5,
            "seed": 42,
            "sweep_index": 0,
            "schema_version": "1.1.0",
        },
        "vortex": {
            "id": "v_0",
            "x": 5.0,
            "y": 5.0,
            "charge": 1,
            "strength": 1.0,
            "confidence": 0.9,
        },
    }
)
try:
    validate_token({"invalid": True})
except jsonschema.ValidationError:
    pass
else:
    raise AssertionError("Expected ValidationError for invalid token")
print(sys.argv[1])
PY
)
