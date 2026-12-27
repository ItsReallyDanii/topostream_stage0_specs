#!/usr/bin/env bash
set -euo pipefail

if [[ $# -gt 1 ]]; then
  echo "Usage: $0 [LABEL]" >&2
  exit 2
fi

LABEL="${1:-Wheel}"

shopt -s nullglob
wheels=(dist/topostream-*.whl)
shopt -u nullglob

if [[ ${#wheels[@]} -eq 0 ]]; then
  echo "Error: no wheel matching dist/topostream-*.whl found." >&2
  exit 1
fi

if [[ ${#wheels[@]} -gt 1 ]]; then
  echo "Error: expected exactly one wheel matching dist/topostream-*.whl, found ${#wheels[@]}: ${wheels[*]}" >&2
  exit 1
fi

WHEEL_PATH="$(cd "$(dirname "${wheels[0]}")" && pwd)/$(basename "${wheels[0]}")"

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

SMOKE_DIR="$(mktemp -d)"
trap 'rm -rf "${SMOKE_DIR}"' EXIT

"${PYTHON_BIN}" -m venv "${SMOKE_DIR}/venv"
"${SMOKE_DIR}/venv/bin/pip" install --upgrade pip
"${SMOKE_DIR}/venv/bin/pip" install "${WHEEL_PATH}"

(
  cd "${SMOKE_DIR}"
  "${SMOKE_DIR}/venv/bin/python" - "${LABEL}" <<'PY'
import sys
import jsonschema
from topostream.io.schema_validate import validate_token

label = sys.argv[1]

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
print(f"{label} smoke test passed.")
PY
)
