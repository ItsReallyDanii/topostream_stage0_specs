"""
src/topostream/io/schema_validate.py
======================================
JSON schema validation helper for topology event stream tokens.

Loads and compiles the canonical schema validator once per resolved schema
path and exposes validate_token() and validate_tokens().  Raises
jsonschema.ValidationError on failure.
"""

from __future__ import annotations

import functools
from importlib import resources
import json
from pathlib import Path
from typing import Any

import jsonschema

_PACKAGED_SCHEMA = resources.files("topostream").joinpath(
    "schemas", "topology_event_stream.schema.json"
)
_DEFAULT_SCHEMA_PATH = Path(str(_PACKAGED_SCHEMA)).resolve()
_SCHEMA_PATH: Path = _DEFAULT_SCHEMA_PATH


def _load_schema(schema_path: Path) -> dict[str, Any]:
    if schema_path == _DEFAULT_SCHEMA_PATH:
        with _PACKAGED_SCHEMA.open("r", encoding="utf-8") as f:
            return json.load(f)
    with schema_path.open(encoding="utf-8") as f:
        return json.load(f)


@functools.lru_cache(maxsize=None)
def _get_validator(schema_path: Path) -> Any:
    schema = _load_schema(schema_path)
    validator_cls = jsonschema.validators.validator_for(schema)
    validator_cls.check_schema(schema)
    return validator_cls(schema)


def validate_token(token: dict) -> None:
    """Validate a single token against the topology event stream schema.

    Raises ``jsonschema.ValidationError`` if the token is invalid.
    """
    validator = _get_validator(Path(_SCHEMA_PATH).resolve())
    validator.validate(token)


def validate_tokens(tokens: list[dict]) -> list[str]:
    """Validate a list of tokens.  Returns list of error messages (empty = all valid)."""
    errors: list[str] = []
    validator = _get_validator(Path(_SCHEMA_PATH).resolve())
    for i, tok in enumerate(tokens):
        try:
            validator.validate(tok)
        except jsonschema.ValidationError as e:
            errors.append(f"Token {i}: {e.message}")
    return errors
