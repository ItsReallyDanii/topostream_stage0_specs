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
import json
import math
import re
from importlib import resources
from pathlib import Path
from typing import Any

import jsonschema

_PACKAGED_SCHEMA = (
    resources.files("topostream")
    .joinpath("schemas")
    .joinpath("topology_event_stream.schema.json")
)
_CANONICAL_SCHEMA_PATH = Path(str(_PACKAGED_SCHEMA)).resolve()
_SCHEMA_PATH: Path = _CANONICAL_SCHEMA_PATH

_SCHEMA_VERSION_RE = re.compile(r"\A[0-9]+\.[0-9]+\.[0-9]+\Z")
_TOKEN_TYPES = frozenset(("vortex", "pair", "sweep_delta"))
_MODELS = frozenset(("XY", "clock6", "map_mode"))
_DELTA_TYPES = frozenset(
    (
        "vortex_density_change",
        "pairing_fraction_change",
        "pair_count_change",
        "free_vortex_count_change",
        "psi6_change",
    )
)
_REGIME_LABELS = frozenset(("disordered", "QLRO", "clock_ordered", "unknown"))

_isfinite = math.isfinite


def _load_schema(schema_path: Path) -> dict[str, Any]:
    if schema_path == _CANONICAL_SCHEMA_PATH:
        with _PACKAGED_SCHEMA.open("r", encoding="utf-8") as f:
            return json.load(f)
    with schema_path.open(encoding="utf-8") as f:
        return json.load(f)


def _is_canonical_schema() -> bool:
    return (
        _SCHEMA_PATH is _CANONICAL_SCHEMA_PATH or _SCHEMA_PATH == _CANONICAL_SCHEMA_PATH
    )


def _is_finite_number(value: Any) -> bool:
    val_type = type(value)
    return val_type is int or (val_type is float and _isfinite(value))


def _validate_provenance(prov: Any) -> bool:
    if type(prov) is not dict:
        return False
    try:
        model = prov["model"]
        L = prov["L"]
        T = prov["T"]
        seed = prov["seed"]
        sweep_index = prov["sweep_index"]
        schema_version = prov["schema_version"]
    except KeyError:
        return False

    if type(model) is not str or model not in _MODELS:
        return False
    if type(L) is not int or L < 8:
        return False
    if not _is_finite_number(T) or T <= 0:
        return False
    if type(seed) is not int:
        return False
    if type(sweep_index) is not int or sweep_index < 0:
        return False
    if type(schema_version) is not str:
        return False

    if "N_equil" in prov and type(prov["N_equil"]) is not int:
        return False
    if "N_meas" in prov and type(prov["N_meas"]) is not int:
        return False
    if "N_thin" in prov and type(prov["N_thin"]) is not int:
        return False
    if "r_max_policy" in prov and type(prov["r_max_policy"]) is not str:
        return False
    if "preprocessing_params" in prov:
        pp = prov["preprocessing_params"]
        if pp is not None and type(pp) is not dict:
            return False

    return True


def _validate_vortex(vortex: Any) -> bool:
    if type(vortex) is not dict:
        return False
    try:
        vid = vortex["id"]
        x = vortex["x"]
        y = vortex["y"]
        charge = vortex["charge"]
        strength = vortex["strength"]
        confidence = vortex["confidence"]
    except KeyError:
        return False

    if type(vid) is not str:
        return False
    if not _is_finite_number(x) or not _is_finite_number(y):
        return False
    if type(charge) is not int or (charge != -1 and charge != 1):
        return False
    if not _is_finite_number(strength) or not (0.0 <= strength <= 1.5):
        return False
    if not _is_finite_number(confidence) or not (0.0 <= confidence <= 1.0):
        return False

    return True


def _validate_pair(pair: Any) -> bool:
    if type(pair) is not dict:
        return False
    try:
        pair_id = pair["pair_id"]
        vortex_id = pair["vortex_id"]
        antivortex_id = pair["antivortex_id"]
        separation_r = pair["separation_r"]
        r_max_used = pair["r_max_used"]
    except KeyError:
        return False

    if (
        type(pair_id) is not str
        or type(vortex_id) is not str
        or type(antivortex_id) is not str
    ):
        return False
    if not _is_finite_number(separation_r) or separation_r < 0.0:
        return False
    if not _is_finite_number(r_max_used) or r_max_used < 0.0:
        return False

    return True


def _validate_sweep_delta(sweep_delta: Any) -> bool:
    if type(sweep_delta) is not dict:
        return False
    try:
        delta_type = sweep_delta["delta_type"]
        T_from = sweep_delta["T_from"]
        T_to = sweep_delta["T_to"]
        delta_value = sweep_delta["delta_value"]
    except KeyError:
        return False

    if type(delta_type) is not str or delta_type not in _DELTA_TYPES:
        return False
    if (
        not _is_finite_number(T_from)
        or not _is_finite_number(T_to)
        or not _is_finite_number(delta_value)
    ):
        return False
    if "regime_label" in sweep_delta:
        regime_label = sweep_delta["regime_label"]
        if type(regime_label) is not str or regime_label not in _REGIME_LABELS:
            return False

    return True


def _fast_validate_canonical(token: Any) -> bool:
    """Fast-path validator for the canonical topology_event_stream schema.

    Returns ``True`` only when *token* is guaranteed valid against the
    canonical schema.  Returns ``False`` on any violation or ambiguous type
    so callers delegate to ``jsonschema`` for exact validation and error
    messages.
    """
    if type(token) is not dict:
        return False
    try:
        schema_version = token["schema_version"]
        token_type = token["token_type"]
        provenance = token["provenance"]
    except KeyError:
        return False

    if (
        type(schema_version) is not str
        or _SCHEMA_VERSION_RE.match(schema_version) is None
    ):
        return False
    if type(token_type) is not str or token_type not in _TOKEN_TYPES:
        return False
    if token_type not in token:
        return False
    if not _validate_provenance(provenance):
        return False

    if "vortex" in token and not _validate_vortex(token["vortex"]):
        return False
    if "pair" in token and not _validate_pair(token["pair"]):
        return False
    if "sweep_delta" in token and not _validate_sweep_delta(token["sweep_delta"]):
        return False

    return True


@functools.cache
def _get_validator(schema_path: Path) -> Any:
    schema = _load_schema(schema_path)
    validator_cls = jsonschema.validators.validator_for(schema)
    validator_cls.check_schema(schema)
    return validator_cls(schema)


def validate_token(token: dict) -> None:
    """Validate a single token against the topology event stream schema.

    Raises ``jsonschema.ValidationError`` if the token is invalid.
    """
    if _is_canonical_schema() and _fast_validate_canonical(token):
        return
    validator = _get_validator(Path(_SCHEMA_PATH).resolve())
    validator.validate(token)


def validate_tokens(tokens: list[dict]) -> list[str]:
    """Validate a list of tokens and return error messages (empty = all valid)."""
    errors: list[str] = []
    use_fast_path = _is_canonical_schema()
    validator: Any | None = None
    for i, tok in enumerate(tokens):
        if use_fast_path and _fast_validate_canonical(tok):
            continue
        if validator is None:
            validator = _get_validator(Path(_SCHEMA_PATH).resolve())
        err = next(validator.iter_errors(tok), None)
        if err is not None:
            errors.append(f"Token {i}: {err.message}")
    return errors
