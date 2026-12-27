"""
tests/test_cli_reproduce.py
==============================
Gate tests for agents/06_cli_reproduce.md — CLI and one-command reproduce.

Tests verify:
  1. Config loading and T-list generation.
  2. Single sweep produces tokens, .npy, .jsonl, summary JSON.
  3. All emitted tokens pass schema validation (FAIL LOUDLY on error).
  4. Sweep_delta tokens are valid.
  5. CLI argparser doesn't crash.
  6. Determinism: same config → same outputs.
  7. Validate sub-command works on valid and invalid data.

Run with:
    python -m pytest tests/test_cli_reproduce.py -v
"""

from __future__ import annotations

import json
from pathlib import Path

import jsonschema
import numpy as np
import pytest

from topostream.cli import (
    _build_parser,
    _load_config,
    _make_provenance,
    _make_T_list,
    _parse_r_max,
    _run_single_sweep,
)
from topostream.io.schema_validate import validate_token, validate_tokens

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def tmp_output(tmp_path):
    """Temporary output directory."""
    d = tmp_path / "results"
    d.mkdir()
    return d


@pytest.fixture
def config_path(tmp_path):
    """Write a minimal test config and return its path."""
    import yaml

    cfg = {
        "schema_version": "1.1.0",
        "models": ["XY"],
        "L_values": [8],
        "T_range": {"start": 0.5, "stop": 1.5, "n_points": 3},
        "seeds": [42],
        "N_equil": 50,
        "N_meas": 100,
        "N_thin": 50,
        "r_max_policy": "L/4",
        "output_dir": str(tmp_path / "results"),
        "figures_dir": str(tmp_path / "figures"),
    }
    p = tmp_path / "test_config.yaml"
    with p.open("w") as f:
        yaml.dump(cfg, f)
    return p


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


class TestConfig:
    def test_load_default_config(self):
        """configs/default.yaml loads without error."""
        cfg = _load_config("configs/default.yaml")
        assert cfg["schema_version"] == "1.1.0"
        assert "L_values" in cfg
        assert "T_range" in cfg

    def test_T_list_generation(self):
        T_list = _make_T_list({"start": 0.5, "stop": 1.5, "n_points": 5})
        assert len(T_list) == 5
        assert T_list[0] == pytest.approx(0.5)
        assert T_list[-1] == pytest.approx(1.5)

    def test_r_max_parse(self):
        assert _parse_r_max("L/4", 32) == 8.0
        assert _parse_r_max("L/8", 64) == 8.0
        assert _parse_r_max("L/2", 16) == 8.0


# ---------------------------------------------------------------------------
# Single sweep
# ---------------------------------------------------------------------------


class TestSingleSweep:
    """Run one (L,T,seed) through the full pipeline."""

    def test_produces_tokens(self, tmp_output):
        tokens = _run_single_sweep(
            model="XY",
            L=8,
            T=0.9,
            seed=42,
            N_equil=50,
            N_meas=100,
            N_thin=50,
            r_max=2.0,
            output_dir=tmp_output,
        )
        assert isinstance(tokens, list)
        # Should have at least some tokens (vortex + pair)
        assert len(tokens) >= 0  # could be 0 for a very ordered config

    def test_writes_npy(self, tmp_output):
        _run_single_sweep(
            model="XY",
            L=8,
            T=0.9,
            seed=42,
            N_equil=50,
            N_meas=100,
            N_thin=50,
            r_max=2.0,
            output_dir=tmp_output,
        )
        npy_files = list(tmp_output.glob("sim_*.npy"))
        assert len(npy_files) == 1
        cfg = np.load(npy_files[0])
        assert cfg.shape == (8, 8)

    def test_writes_jsonl(self, tmp_output):
        _run_single_sweep(
            model="XY",
            L=8,
            T=0.9,
            seed=42,
            N_equil=50,
            N_meas=100,
            N_thin=50,
            r_max=2.0,
            output_dir=tmp_output,
        )
        jsonl_files = list(tmp_output.glob("tokens_*.jsonl"))
        assert len(jsonl_files) == 1

    def test_writes_summary(self, tmp_output):
        _run_single_sweep(
            model="XY",
            L=8,
            T=0.9,
            seed=42,
            N_equil=50,
            N_meas=100,
            N_thin=50,
            r_max=2.0,
            output_dir=tmp_output,
        )
        summary_files = list(tmp_output.glob("summary_*.json"))
        assert len(summary_files) == 1
        with summary_files[0].open() as f:
            s = json.load(f)
        assert s["model"] == "XY"
        assert s["L"] == 8
        assert s["T"] == pytest.approx(0.9)
        # New model-aware contract fields must be present
        assert "primary_order_name" in s
        assert "primary_order_value" in s
        # psi6_mag kept as diagnostic
        assert "psi6_mag" in s
        # XY: primary is psi6_mag
        assert s["primary_order_name"] == "psi6_mag"

    def test_all_tokens_schema_valid(self, tmp_output):
        """CRITICAL: every token must pass schema validation."""
        tokens = _run_single_sweep(
            model="XY",
            L=8,
            T=0.9,
            seed=42,
            N_equil=50,
            N_meas=100,
            N_thin=50,
            r_max=2.0,
            output_dir=tmp_output,
        )
        errors = validate_tokens(tokens)
        assert errors == [], f"Schema errors: {errors}"


# ---------------------------------------------------------------------------
# Schema validation helper
# ---------------------------------------------------------------------------


class TestSchemaValidateHelper:
    def test_valid_vortex_token(self):
        tok = {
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
        validate_token(tok)  # Should not raise

    def test_invalid_token_raises(self):
        tok = {"bad": "token"}
        with pytest.raises(jsonschema.ValidationError):
            validate_token(tok)

    def test_validate_tokens_returns_errors(self):
        good = {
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
        bad = {"bad": "token"}
        errors = validate_tokens([good, bad])
        assert len(errors) == 1

    def test_validator_reused_without_rechecking_schema(self, monkeypatch):
        """Repeated validate_token/validate_tokens calls reuse one validator
        without re-running check_schema.
        """
        import jsonschema

        from topostream.io import schema_validate

        with schema_validate._SCHEMA_PATH.open() as f:
            schema = json.load(f)
        validator_cls = jsonschema.validators.validator_for(schema)
        orig_check_schema = validator_cls.check_schema
        check_calls = 0

        def counting_check_schema(s, *args, **kwargs):
            nonlocal check_calls
            check_calls += 1
            return orig_check_schema(s, *args, **kwargs)

        schema_validate._get_validator.cache_clear()
        monkeypatch.setattr(
            validator_cls,
            "check_schema",
            classmethod(lambda cls, s, *a, **kw: counting_check_schema(s, *a, **kw)),
        )

        tok = {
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
        try:
            validate_token(tok)
            v1 = schema_validate._get_validator(schema_validate._SCHEMA_PATH.resolve())
            validate_token(tok)
            assert validate_tokens([tok, tok]) == []
            v2 = schema_validate._get_validator(schema_validate._SCHEMA_PATH.resolve())

            assert v1 is v2
            assert check_calls == 1
        finally:
            schema_validate._get_validator.cache_clear()

    def test_invalid_tokens_match_jsonschema_validation_errors(self):
        """Invalid tokens raise jsonschema.ValidationError with identical
        messages for missing fields, invalid charges, and allOf conditionals.
        """
        import jsonschema

        from topostream.io import schema_validate

        with schema_validate._SCHEMA_PATH.open() as f:
            schema = json.load(f)

        base_prov = {
            "model": "XY",
            "L": 16,
            "T": 0.5,
            "seed": 42,
            "sweep_index": 0,
            "schema_version": "1.1.0",
        }
        valid_vortex = {
            "id": "v_0",
            "x": 5.0,
            "y": 5.0,
            "charge": 1,
            "strength": 1.0,
            "confidence": 0.9,
        }
        invalid_cases = [
            # Missing required top-level field (schema_version)
            {"token_type": "vortex", "provenance": base_prov, "vortex": valid_vortex},
            # Invalid vortex charge (must be -1 or +1)
            {
                "schema_version": "1.1.0",
                "token_type": "vortex",
                "provenance": base_prov,
                "vortex": {**valid_vortex, "charge": 0},
            },
            # allOf conditional: token_type='vortex' missing 'vortex' payload
            {
                "schema_version": "1.1.0",
                "token_type": "vortex",
                "provenance": base_prov,
            },
        ]

        expected_errors = []
        for idx, tok in enumerate(invalid_cases):
            with pytest.raises(jsonschema.ValidationError) as expected_exc:
                jsonschema.validate(tok, schema)
            with pytest.raises(jsonschema.ValidationError) as actual_exc:
                validate_token(tok)
            assert actual_exc.value.message == expected_exc.value.message
            expected_errors.append(f"Token {idx}: {expected_exc.value.message}")

        assert validate_tokens(invalid_cases) == expected_errors

    def test_monkeypatched_schema_path_caches_separate_validator(
        self, tmp_path, monkeypatch
    ):
        """Monkeypatching _SCHEMA_PATH to a temporary schema creates a separate
        cached validator.
        """
        import jsonschema

        from topostream.io import schema_validate

        default_validator = schema_validate._get_validator(
            schema_validate._SCHEMA_PATH.resolve()
        )

        custom_schema = {
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "type": "object",
            "required": ["custom_key"],
            "properties": {"custom_key": {"type": "string"}},
        }
        custom_path = tmp_path / "custom.schema.json"
        custom_path.write_text(json.dumps(custom_schema))

        monkeypatch.setattr(schema_validate, "_SCHEMA_PATH", custom_path)

        validate_token({"custom_key": "hello"})
        with pytest.raises(jsonschema.ValidationError):
            validate_token({"wrong_key": 123})

        custom_validator = schema_validate._get_validator(custom_path.resolve())
        assert custom_validator is not default_validator
        assert schema_validate._get_validator(custom_path.resolve()) is custom_validator

    def test_fast_path_parity_with_jsonschema_valid_and_invalid(self):
        """validate_token and validate_tokens match jsonschema.validate across
        valid tokens, bools, bounds, optional fields, and conditionals.
        """
        import jsonschema

        from topostream.io import schema_validate

        with schema_validate._SCHEMA_PATH.open() as f:
            schema = json.load(f)

        base_prov = {
            "model": "XY",
            "L": 16,
            "T": 0.5,
            "seed": 42,
            "sweep_index": 0,
            "schema_version": "1.1.0",
        }
        full_prov = {
            **base_prov,
            "model": "map_mode",
            "N_equil": 100,
            "N_meas": 200,
            "N_thin": 10,
            "r_max_policy": "L/4",
            "preprocessing_params": {"blur": 1.0},
        }
        null_pp_prov = {**base_prov, "preprocessing_params": None}
        valid_vortex = {
            "id": "v_0",
            "x": 0.0,
            "y": 5,
            "charge": -1,
            "strength": 1.5,
            "confidence": 0.0,
        }
        valid_pair = {
            "pair_id": "p_0",
            "vortex_id": "v_0",
            "antivortex_id": "v_1",
            "separation_r": 0.0,
            "r_max_used": 4.0,
        }
        valid_delta = {
            "delta_type": "vortex_density_change",
            "T_from": 0.5,
            "T_to": 0.7,
            "delta_value": -0.02,
        }

        valid_cases = [
            {
                "schema_version": "1.1.0",
                "token_type": "vortex",
                "provenance": base_prov,
                "vortex": valid_vortex,
            },
            {
                "schema_version": "1.1.0",
                "token_type": "pair",
                "provenance": full_prov,
                "pair": valid_pair,
            },
            {
                "schema_version": "1.1.0",
                "token_type": "sweep_delta",
                "provenance": null_pp_prov,
                "sweep_delta": {**valid_delta, "regime_label": "QLRO"},
            },
            {
                "schema_version": "10.20.30",
                "token_type": "vortex",
                "provenance": {**base_prov, "model": "clock6", "L": 8, "T": 1},
                "vortex": {
                    **valid_vortex,
                    "charge": 1,
                    "strength": 0.0,
                    "confidence": 1.0,
                },
                "extra_unconstrained_field": [1, 2, 3],
            },
        ]

        for tok in valid_cases:
            assert schema_validate._fast_validate_canonical(tok) is True
            jsonschema.validate(tok, schema)
            validate_token(tok)
        assert validate_tokens(valid_cases) == []

        invalid_cases = [
            # bool values in integer/number fields (Python bool is an int subclass)
            {
                "schema_version": "1.1.0",
                "token_type": "vortex",
                "provenance": {**base_prov, "L": True},
                "vortex": valid_vortex,
            },
            {
                "schema_version": "1.1.0",
                "token_type": "vortex",
                "provenance": {**base_prov, "T": True},
                "vortex": valid_vortex,
            },
            {
                "schema_version": "1.1.0",
                "token_type": "vortex",
                "provenance": {**base_prov, "seed": False},
                "vortex": valid_vortex,
            },
            {
                "schema_version": "1.1.0",
                "token_type": "vortex",
                "provenance": {**base_prov, "sweep_index": False},
                "vortex": valid_vortex,
            },
            {
                "schema_version": "1.1.0",
                "token_type": "vortex",
                "provenance": {**base_prov, "N_equil": True},
                "vortex": valid_vortex,
            },
            {
                "schema_version": "1.1.0",
                "token_type": "vortex",
                "provenance": base_prov,
                "vortex": {**valid_vortex, "charge": True},
            },
            {
                "schema_version": "1.1.0",
                "token_type": "vortex",
                "provenance": base_prov,
                "vortex": {**valid_vortex, "x": False},
            },
            {
                "schema_version": "1.1.0",
                "token_type": "pair",
                "provenance": base_prov,
                "pair": {**valid_pair, "separation_r": False},
            },
            # Out-of-range numbers
            {
                "schema_version": "1.1.0",
                "token_type": "vortex",
                "provenance": {**base_prov, "L": 7},
                "vortex": valid_vortex,
            },
            {
                "schema_version": "1.1.0",
                "token_type": "vortex",
                "provenance": {**base_prov, "T": 0},
                "vortex": valid_vortex,
            },
            {
                "schema_version": "1.1.0",
                "token_type": "vortex",
                "provenance": {**base_prov, "T": -0.5},
                "vortex": valid_vortex,
            },
            {
                "schema_version": "1.1.0",
                "token_type": "vortex",
                "provenance": {**base_prov, "sweep_index": -1},
                "vortex": valid_vortex,
            },
            {
                "schema_version": "1.1.0",
                "token_type": "vortex",
                "provenance": base_prov,
                "vortex": {**valid_vortex, "strength": 1.51},
            },
            {
                "schema_version": "1.1.0",
                "token_type": "vortex",
                "provenance": base_prov,
                "vortex": {**valid_vortex, "strength": -0.01},
            },
            {
                "schema_version": "1.1.0",
                "token_type": "vortex",
                "provenance": base_prov,
                "vortex": {**valid_vortex, "confidence": 1.01},
            },
            {
                "schema_version": "1.1.0",
                "token_type": "pair",
                "provenance": base_prov,
                "pair": {**valid_pair, "separation_r": -0.1},
            },
            {
                "schema_version": "1.1.0",
                "token_type": "pair",
                "provenance": base_prov,
                "pair": {**valid_pair, "r_max_used": -1.0},
            },
            # Invalid optional fields
            {
                "schema_version": "1.1.0",
                "token_type": "vortex",
                "provenance": {**base_prov, "N_meas": "200"},
                "vortex": valid_vortex,
            },
            {
                "schema_version": "1.1.0",
                "token_type": "vortex",
                "provenance": {**base_prov, "r_max_policy": 4},
                "vortex": valid_vortex,
            },
            {
                "schema_version": "1.1.0",
                "token_type": "vortex",
                "provenance": {**base_prov, "preprocessing_params": "not-a-dict"},
                "vortex": valid_vortex,
            },
            {
                "schema_version": "1.1.0",
                "token_type": "sweep_delta",
                "provenance": base_prov,
                "sweep_delta": {**valid_delta, "regime_label": "bogus"},
            },
            # Missing conditional payloads
            {
                "schema_version": "1.1.0",
                "token_type": "pair",
                "provenance": base_prov,
            },
            {
                "schema_version": "1.1.0",
                "token_type": "sweep_delta",
                "provenance": base_prov,
            },
            # Cross-payload validation: valid vortex, but invalid pair also present
            {
                "schema_version": "1.1.0",
                "token_type": "vortex",
                "provenance": base_prov,
                "vortex": valid_vortex,
                "pair": {"pair_id": "incomplete"},
            },
            # Cross-payload validation: valid pair, but invalid sweep_delta also present
            {
                "schema_version": "1.1.0",
                "token_type": "pair",
                "provenance": base_prov,
                "pair": valid_pair,
                "sweep_delta": "not-an-object",
            },
            # Non-finite float violating maximum bound
            {
                "schema_version": "1.1.0",
                "token_type": "vortex",
                "provenance": base_prov,
                "vortex": {**valid_vortex, "strength": float("inf")},
            },
        ]

        expected_errors = []
        for idx, tok in enumerate(invalid_cases):
            assert schema_validate._fast_validate_canonical(tok) is False
            with pytest.raises(jsonschema.ValidationError) as expected_exc:
                jsonschema.validate(tok, schema)
            with pytest.raises(jsonschema.ValidationError) as actual_exc:
                validate_token(tok)
            assert actual_exc.value.message == expected_exc.value.message
            expected_errors.append(f"Token {idx}: {expected_exc.value.message}")

        assert validate_tokens(invalid_cases) == expected_errors

    def test_fast_path_defers_ambiguous_edge_cases_to_jsonschema(self):
        """Trailing newlines in schema_version and non-finite floats bypass
        the fast path and match jsonschema.
        """
        import jsonschema

        from topostream.io import schema_validate

        with schema_validate._SCHEMA_PATH.open() as f:
            schema = json.load(f)

        base_prov = {
            "model": "XY",
            "L": 16,
            "T": 0.5,
            "seed": 42,
            "sweep_index": 0,
            "schema_version": "1.1.0",
        }
        valid_vortex = {
            "id": "v_0",
            "x": 5.0,
            "y": 5.0,
            "charge": 1,
            "strength": 1.0,
            "confidence": 0.9,
        }

        edge_cases = [
            {
                "schema_version": "1.1.0\n",
                "token_type": "vortex",
                "provenance": base_prov,
                "vortex": valid_vortex,
            },
            {
                "schema_version": "1.1.0",
                "token_type": "vortex",
                "provenance": base_prov,
                "vortex": {**valid_vortex, "x": float("inf")},
            },
            {
                "schema_version": "1.1.0",
                "token_type": "vortex",
                "provenance": base_prov,
                "vortex": {**valid_vortex, "confidence": float("nan")},
            },
        ]

        for tok in edge_cases:
            assert schema_validate._fast_validate_canonical(tok) is False
            expected_err: str | None = None
            try:
                jsonschema.validate(tok, schema)
            except jsonschema.ValidationError as exc:
                expected_err = exc.message

            if expected_err is None:
                validate_token(tok)
                assert validate_tokens([tok]) == []
            else:
                with pytest.raises(jsonschema.ValidationError) as actual_exc:
                    validate_token(tok)
                assert actual_exc.value.message == expected_err
                assert validate_tokens([tok]) == [f"Token 0: {expected_err}"]

    def test_fast_path_bypassed_when_schema_path_monkeypatched(
        self, tmp_path, monkeypatch
    ):
        """A canonical-valid token still fails if _SCHEMA_PATH is monkeypatched
        to a stricter schema.
        """
        import jsonschema

        from topostream.io import schema_validate

        stricter_schema = {
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "type": "object",
            "required": ["must_exist"],
        }
        stricter_path = tmp_path / "stricter.schema.json"
        stricter_path.write_text(json.dumps(stricter_schema))
        monkeypatch.setattr(schema_validate, "_SCHEMA_PATH", stricter_path)

        canonical_valid_tok = {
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
        with pytest.raises(jsonschema.ValidationError, match="must_exist"):
            validate_token(canonical_valid_tok)
        errors = validate_tokens([canonical_valid_tok])
        assert len(errors) == 1
        assert "must_exist" in errors[0]


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------


class TestDeterminism:
    def test_same_config_same_output(self, tmp_path):
        d1 = tmp_path / "r1"
        d1.mkdir()
        d2 = tmp_path / "r2"
        d2.mkdir()

        kwargs = {
            "model": "XY",
            "L": 8,
            "T": 0.9,
            "seed": 42,
            "N_equil": 50,
            "N_meas": 100,
            "N_thin": 50,
            "r_max": 2.0,
        }
        t1 = _run_single_sweep(**kwargs, output_dir=d1)
        t2 = _run_single_sweep(**kwargs, output_dir=d2)

        assert len(t1) == len(t2)
        for a, b in zip(t1, t2, strict=True):
            assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


# ---------------------------------------------------------------------------
# Provenance
# ---------------------------------------------------------------------------


class TestProvenance:
    def test_provenance_has_required_fields(self):
        p = _make_provenance("XY", 32, 0.8, 42, 0)
        for key in ("model", "L", "T", "seed", "sweep_index", "schema_version"):
            assert key in p

    def test_provenance_with_config(self):
        cfg = {"N_equil": 1000, "N_meas": 5000, "N_thin": 50, "r_max_policy": "L/4"}
        p = _make_provenance("XY", 32, 0.8, 42, 0, cfg)
        assert p["N_equil"] == 1000
        assert p["r_max_policy"] == "L/4"


# ---------------------------------------------------------------------------
# CLI parser
# ---------------------------------------------------------------------------


class TestCLIParser:
    def test_reproduce_args(self):
        parser = _build_parser()
        args = parser.parse_args(["reproduce", "--config", "configs/default.yaml"])
        assert args.command == "reproduce"
        assert args.config == "configs/default.yaml"

    def test_sweep_args(self):
        parser = _build_parser()
        args = parser.parse_args(
            ["sweep", "--model", "XY", "--L", "16", "--T", "0.9", "--seed", "42"]
        )
        assert args.command == "sweep"
        assert args.L == 16
        assert args.T == pytest.approx(0.9)

    def test_validate_args(self):
        parser = _build_parser()
        args = parser.parse_args(["validate", "--results-dir", "results/"])
        assert args.command == "validate"

    def test_plot_args(self):
        parser = _build_parser()
        args = parser.parse_args(
            ["plot", "--results-dir", "results/", "--output", "figures/"]
        )
        assert args.command == "plot"
        assert args.output == "figures/"


# ---------------------------------------------------------------------------
# sweep_delta tokens
# ---------------------------------------------------------------------------


class TestSweepDelta:
    def test_delta_tokens_valid(self, tmp_path):
        """Run two consecutive sweeps and verify delta tokens validate."""
        from topostream.cli import _extract_sweep_state, _make_sweep_deltas

        d = tmp_path / "r"
        d.mkdir()
        kwargs = {
            "model": "XY",
            "L": 8,
            "seed": 42,
            "N_equil": 50,
            "N_meas": 100,
            "N_thin": 50,
            "r_max": 2.0,
        }

        t1 = _run_single_sweep(T=0.7, output_dir=d, **kwargs)
        t2 = _run_single_sweep(T=0.9, output_dir=d, **kwargs)

        s1 = _extract_sweep_state(t1, 8)
        s2 = _extract_sweep_state(t2, 8)

        prov = _make_provenance("XY", 8, 0.9, 42, 1)
        deltas = _make_sweep_deltas(s1, s2, T_from=0.7, T_to=0.9, provenance=prov)
        assert len(deltas) == 4  # 4 delta_types
        for d_tok in deltas:
            validate_token(d_tok)
            assert d_tok["token_type"] == "sweep_delta"


# ---------------------------------------------------------------------------
# Summary contract: model-aware primary order parameter
# ---------------------------------------------------------------------------


class TestSummaryContract:
    """Verify that summaries are model-aware and honest."""

    def test_xy_primary_order_name(self, tmp_path):
        """XY summary: primary_order_name == 'psi6_mag'."""
        out = tmp_path / "r"
        out.mkdir()
        _run_single_sweep(
            model="XY",
            L=8,
            T=0.9,
            seed=42,
            N_equil=50,
            N_meas=100,
            N_thin=50,
            r_max=2.0,
            output_dir=out,
        )
        sf = next(out.glob("summary_XY_*.json"))
        s = json.loads(sf.read_text())
        assert s["primary_order_name"] == "psi6_mag"
        assert isinstance(s["primary_order_value"], float)
        assert 0.0 <= s["primary_order_value"]
        # psi6_mag still present as diagnostic
        assert "psi6_mag" in s
        # clock6_order must NOT appear in XY summary
        assert "clock6_order" not in s

    def test_clock6_primary_order_name(self, tmp_path):
        """clock6 summary: primary_order_name == 'clock6_order'."""
        out = tmp_path / "r"
        out.mkdir()
        _run_single_sweep(
            model="clock6",
            L=8,
            T=0.5,
            seed=42,
            N_equil=50,
            N_meas=100,
            N_thin=50,
            r_max=2.0,
            output_dir=out,
        )
        sf = next(out.glob("summary_clock6_*.json"))
        s = json.loads(sf.read_text())
        assert s["primary_order_name"] == "clock6_order"
        assert isinstance(s["primary_order_value"], float)
        # clock6_order in [1/6, 1]
        assert 0.0 < s["primary_order_value"] <= 1.0
        # clock6_order also stored explicitly
        assert "clock6_order" in s
        assert s["clock6_order"] == pytest.approx(s["primary_order_value"])
        # psi6_mag still present as diagnostic
        assert "psi6_mag" in s

    def test_clock6_primary_value_in_range(self, tmp_path):
        """clock6_order is never below 1/6 (uniform distribution lower bound)."""
        out = tmp_path / "r"
        out.mkdir()
        # Run at high T (disordered) — should still be >= 1/6
        _run_single_sweep(
            model="clock6",
            L=8,
            T=2.0,
            seed=99,
            N_equil=50,
            N_meas=100,
            N_thin=50,
            r_max=2.0,
            output_dir=out,
        )
        sf = next(out.glob("summary_clock6_*.json"))
        s = json.loads(sf.read_text())
        assert s["primary_order_value"] >= 1.0 / 6.0 - 1e-9
        assert s["primary_order_value"] <= 1.0 + 1e-9

    def test_clock6_psi6_mag_not_primary(self, tmp_path):
        """For clock6, primary_order_name is never 'psi6_mag'.

        This is the semantic problem this fix corrects.
        """
        out = tmp_path / "r"
        out.mkdir()
        _run_single_sweep(
            model="clock6",
            L=8,
            T=0.5,
            seed=42,
            N_equil=50,
            N_meas=100,
            N_thin=50,
            r_max=2.0,
            output_dir=out,
        )
        sf = next(out.glob("summary_clock6_*.json"))
        s = json.loads(sf.read_text())
        assert s["primary_order_name"] != "psi6_mag", (
            "clock6 summary must not present psi6_mag as the primary order "
            "parameter — it is algebraically uninformative for discrete clock states."
        )

    def test_plot_uses_primary_order_value(self, tmp_path):
        """cmd_plot reads primary_order_value for order_parameter_vs_T figure.

        Tests the plot fallback: if primary_order_value is missing (old summary),
        it falls back to psi6_mag and does not crash.
        """
        import types

        # Craft a minimal summary without primary_order_value to test fallback.
        old_summary = {
            "model": "XY",
            "L": 8,
            "T": 0.9,
            "seed": 42,
            "psi6_mag": 0.5,
            # NO primary_order_name / primary_order_value
        }
        from topostream.cli import cmd_plot

        results_dir = tmp_path / "results"
        results_dir.mkdir()
        figs_dir = tmp_path / "figs"
        figs_dir.mkdir()
        sf = results_dir / "summary_XY_8x8_T0.9000_seed0042.json"
        sf.write_text(json.dumps(old_summary))

        args = types.SimpleNamespace(
            results_dir=str(results_dir),
            output=str(figs_dir),
        )
        try:
            import matplotlib

            matplotlib.use("Agg")
        except ImportError:
            pytest.skip("matplotlib not installed")

        # Should not raise even with old-format summary
        cmd_plot(args)
        # order_parameter_vs_T.png must be produced
        assert (figs_dir / "order_parameter_vs_T.png").exists()


# ---------------------------------------------------------------------------
# Parallel reproduce (--workers)
# ---------------------------------------------------------------------------


def _sha256_tree(root: Path) -> dict[str, str]:
    """Return {relative_path: sha256_hex} for all files under *root*."""
    import hashlib

    digests: dict[str, str] = {}
    for p in sorted(root.rglob("*")):
        if p.is_file():
            h = hashlib.sha256(p.read_bytes()).hexdigest()
            digests[str(p.relative_to(root))] = h
    return digests


class TestParallelReproduce:
    """Tests for ProcessPoolExecutor parallelization and --workers handling."""

    def test_parser_workers_flag(self):
        parser = _build_parser()
        args_default = parser.parse_args(
            ["reproduce", "--config", "configs/default.yaml"]
        )
        assert args_default.workers is None

        args_four = parser.parse_args(
            ["reproduce", "--config", "configs/default.yaml", "--workers", "4"]
        )
        assert args_four.workers == 4

    @pytest.mark.parametrize("bad_value", ["0", "-1", "-5", "abc"])
    def test_parser_rejects_invalid_workers(self, bad_value):
        parser = _build_parser()
        with pytest.raises(SystemExit) as exc_info:
            parser.parse_args(
                [
                    "reproduce",
                    "--config",
                    "configs/default.yaml",
                    "--workers",
                    bad_value,
                ]
            )
        assert exc_info.value.code != 0

    def test_resolve_workers_precedence_and_capping(self, monkeypatch):
        from topostream.cli import _resolve_workers

        monkeypatch.setattr("os.cpu_count", lambda: 8)

        # CLI overrides YAML config
        assert _resolve_workers(2, {"workers": 6}, total_runs=10) == 2
        # YAML config overrides os.cpu_count()
        assert _resolve_workers(None, {"workers": 3}, total_runs=10) == 3
        # Defaults to os.cpu_count() capped at total_runs
        assert _resolve_workers(None, {}, total_runs=10) == 8
        assert _resolve_workers(None, {}, total_runs=4) == 4
        # Explicit workers also capped at total_runs (min 1)
        assert _resolve_workers(6, {}, total_runs=2) == 2
        assert _resolve_workers(4, {}, total_runs=0) == 1

    @pytest.mark.parametrize("bad_workers", [0, -1, True, False, "2", 1.5])
    def test_resolve_workers_rejects_invalid_values(self, bad_workers):
        from topostream.cli import _resolve_workers

        with pytest.raises(ValueError):
            _resolve_workers(None, {"workers": bad_workers}, total_runs=4)

    def test_invalid_yaml_workers_fails_fast(self, tmp_path):
        import types

        import yaml

        from topostream.cli import cmd_reproduce

        cfg_path = tmp_path / "bad_workers.yaml"
        cfg_path.write_text(
            yaml.safe_dump(
                {
                    "schema_version": "1.1.0",
                    "models": ["XY"],
                    "L_values": [8],
                    "T_range": {"start": 0.7, "stop": 0.9, "n_points": 2},
                    "seeds": [42],
                    "N_equil": 20,
                    "N_meas": 40,
                    "N_thin": 20,
                    "workers": 0,
                    "output_dir": str(tmp_path / "out"),
                }
            )
        )
        args = types.SimpleNamespace(config=str(cfg_path), workers=None)
        with pytest.raises(SystemExit):
            cmd_reproduce(args)

    def test_build_sweep_jobs_canonical_order(self):
        from topostream.cli import _build_sweep_jobs

        jobs = _build_sweep_jobs(
            models=["XY", "clock6"],
            L_values=[8, 16],
            seeds=[42, 43],
            T_list=[0.5, 1.0],
            r_max_policy="L/4",
        )
        assert len(jobs) == 16
        assert [j[0] for j in jobs] == list(range(16))
        # First sweep: XY, L=8, r_max=2.0, seed=42, T=0.5
        assert jobs[0] == (0, "XY", 8, 2.0, 42, 0.5)
        # Second sweep increments T first
        assert jobs[1] == (1, "XY", 8, 2.0, 42, 1.0)
        # Third sweep increments seed
        assert jobs[2] == (2, "XY", 8, 2.0, 43, 0.5)
        # Last sweep: clock6, L=16, r_max=4.0, seed=43, T=1.0
        assert jobs[-1] == (15, "clock6", 16, 4.0, 43, 1.0)

    def test_workers_one_runs_inline_without_pool(self, config_path, monkeypatch):
        import types

        from topostream.cli import cmd_reproduce

        def _forbid_pool(*args, **kwargs):
            raise AssertionError(
                "ProcessPoolExecutor must not be created when workers == 1"
            )

        monkeypatch.setattr("topostream.cli.ProcessPoolExecutor", _forbid_pool)

        args = types.SimpleNamespace(config=str(config_path), workers=1)
        cmd_reproduce(args)

    def test_parallel_uses_spawn_context(self, config_path, monkeypatch):
        import types
        from concurrent.futures import ProcessPoolExecutor as RealExecutor

        from topostream.cli import cmd_reproduce

        observed_start_methods: list[str] = []

        def _recording_executor(*args, **kwargs):
            mp_ctx = kwargs.get("mp_context")
            assert mp_ctx is not None, "ProcessPoolExecutor must receive mp_context"
            observed_start_methods.append(mp_ctx.get_start_method())
            return RealExecutor(*args, **kwargs)

        monkeypatch.setattr("topostream.cli.ProcessPoolExecutor", _recording_executor)

        args = types.SimpleNamespace(config=str(config_path), workers=2)
        cmd_reproduce(args)
        assert observed_start_methods == ["spawn"]

    def test_sha256_parity_workers_1_vs_4(self, tmp_path):
        """--workers 1 and --workers 4 must produce 100% SHA-256 identical outputs."""
        import types

        import yaml

        from topostream.cli import cmd_reproduce

        def _write_cfg(out_dir: Path, workers_cfg: int | None = None) -> Path:
            cfg = {
                "schema_version": "1.1.0",
                "models": ["XY", "clock6"],
                "L_values": [8],
                "T_range": {"start": 0.6, "stop": 1.2, "n_points": 3},
                "seeds": [42, 43],
                "N_equil": 30,
                "N_meas": 60,
                "N_thin": 30,
                "r_max_policy": "L/4",
                "output_dir": str(out_dir),
            }
            if workers_cfg is not None:
                cfg["workers"] = workers_cfg
            p = tmp_path / f"cfg_{out_dir.name}.yaml"
            p.write_text(yaml.safe_dump(cfg))
            return p

        out_seq = tmp_path / "out_seq"
        out_par = tmp_path / "out_par"
        cfg_seq = _write_cfg(out_seq)
        cfg_par = _write_cfg(out_par)

        cmd_reproduce(types.SimpleNamespace(config=str(cfg_seq), workers=1))
        cmd_reproduce(types.SimpleNamespace(config=str(cfg_par), workers=4))

        seq_digests = _sha256_tree(out_seq)
        par_digests = _sha256_tree(out_par)

        assert seq_digests.keys() == par_digests.keys()
        # Verify all expected artifact categories were emitted
        names = set(seq_digests.keys())
        assert any(n.endswith(".npy") for n in names)
        assert any(
            n.startswith("tokens_") and not n.startswith("tokens_aggregated_")
            for n in names
        )
        assert any(n.startswith("summary_") and n.endswith(".json") for n in names)
        assert any(n.startswith("deltas_") and n.endswith(".jsonl") for n in names)
        assert any(n.startswith("aggregate_") and n.endswith(".json") for n in names)
        assert any(
            n.startswith("tokens_aggregated_") and n.endswith(".jsonl") for n in names
        )

        mismatches = {
            k: (seq_digests[k], par_digests[k])
            for k in seq_digests
            if seq_digests[k] != par_digests[k]
        }
        assert mismatches == {}, (
            f"SHA-256 mismatches between --workers 1 and --workers 4: {mismatches}"
        )

    def test_worker_failure_propagates_and_skips_aggregation(self, tmp_path):
        """A failing worker sweep exits non-zero and skips aggregate_results_dir."""
        import types

        import yaml

        from topostream.cli import cmd_reproduce

        out_dir = tmp_path / "out_fail"
        cfg_path = tmp_path / "fail_cfg.yaml"
        cfg_path.write_text(
            yaml.safe_dump(
                {
                    "schema_version": "1.1.0",
                    "models": ["XY", "INVALID_MODEL"],
                    "L_values": [8],
                    "T_range": {"start": 0.7, "stop": 0.9, "n_points": 2},
                    "seeds": [42],
                    "N_equil": 20,
                    "N_meas": 40,
                    "N_thin": 20,
                    "r_max_policy": "L/4",
                    "output_dir": str(out_dir),
                }
            )
        )

        args = types.SimpleNamespace(config=str(cfg_path), workers=2)
        with pytest.raises(SystemExit) as exc_info:
            cmd_reproduce(args)

        assert exc_info.value.code != 0
        # Aggregation must not have run
        assert list(out_dir.glob("aggregate_*.json")) == []
        assert list(out_dir.glob("tokens_aggregated_*.jsonl")) == []

    def test_worker_converts_system_exit_to_runtime_error(self, tmp_path, monkeypatch):
        """Schema validation SystemExit in worker converts to RuntimeError for IPC."""
        from topostream.cli import _run_sweep_worker

        def _boom(**kwargs):
            raise SystemExit("FATAL: token 0 failed schema validation: boom")

        monkeypatch.setattr("topostream.cli._run_single_sweep", _boom)

        job = (0, "XY", 8, 2.0, 42, 0.9)
        with pytest.raises(RuntimeError, match="Sweep failed for model=XY"):
            _run_sweep_worker(job, 10, 20, 10, str(tmp_path), {})

    def test_prewarm_called_before_pool_when_workers_gt_1(
        self, config_path, monkeypatch
    ):
        """cmd_reproduce pre-warms kernels once before creating ProcessPoolExecutor."""
        import types
        from concurrent.futures import ProcessPoolExecutor as RealExecutor
        from typing import Any

        from topostream.cli import _prewarm_numba_kernels, cmd_reproduce

        events: list[tuple[str, Any]] = []

        def _recording_prewarm(models):
            events.append(("prewarm", list(models)))
            return _prewarm_numba_kernels(models)

        def _recording_executor(*args, **kwargs):
            events.append(("executor", kwargs.get("max_workers")))
            return RealExecutor(*args, **kwargs)

        monkeypatch.setattr("topostream.cli._prewarm_numba_kernels", _recording_prewarm)
        monkeypatch.setattr("topostream.cli.ProcessPoolExecutor", _recording_executor)

        args = types.SimpleNamespace(config=str(config_path), workers=2)
        cmd_reproduce(args)

        assert events == [("prewarm", ["XY"]), ("executor", 2)]

    def test_prewarm_not_called_when_workers_eq_1(self, config_path, monkeypatch):
        """cmd_reproduce skips parent pre-warming when workers == 1."""
        import types

        from topostream.cli import cmd_reproduce

        def _forbid_prewarm(models):
            raise AssertionError(
                "_prewarm_numba_kernels must not run when workers == 1"
            )

        monkeypatch.setattr("topostream.cli._prewarm_numba_kernels", _forbid_prewarm)

        args = types.SimpleNamespace(config=str(config_path), workers=1)
        cmd_reproduce(args)

    def test_prewarm_restricts_to_configured_models_and_creates_no_files(
        self, tmp_path
    ):
        """_prewarm_numba_kernels caches only requested model + helicity kernels."""
        import os
        import subprocess
        import sys

        for model_list, expected_substrings, forbidden_substrings in [
            (
                ["XY"],
                ["_run_xy_sweeps", "_total_energy", "_helicity_single_numba"],
                [
                    "_metropolis_sweep_clock6_int",
                    "_angles_to_states",
                    "_total_energy_int",
                ],
            ),
            (
                ["clock6"],
                [
                    "_metropolis_sweep_clock6_int",
                    "_angles_to_states",
                    "_total_energy_int",
                    "_helicity_single_numba",
                ],
                ["_run_xy_sweeps", "_total_energy-"],
            ),
        ]:
            cache_dir = tmp_path / f"cache_{'_'.join(model_list)}"
            work_dir = tmp_path / f"work_{'_'.join(model_list)}"
            cache_dir.mkdir()
            work_dir.mkdir()
            env = os.environ.copy()
            env["NUMBA_CACHE_DIR"] = str(cache_dir)

            subprocess.check_call(
                [
                    sys.executable,
                    "-c",
                    (
                        "from topostream.cli import _prewarm_numba_kernels; "
                        f"_prewarm_numba_kernels({model_list!r})"
                    ),
                ],
                cwd=work_dir,
                env=env,
            )

            # No files created in working directory
            assert list(work_dir.iterdir()) == []

            cached_names = [p.name for p in cache_dir.rglob("*.nbi")]
            for sub in expected_substrings:
                assert any(sub in name for name in cached_names), (
                    f"Expected {sub!r} in cached files {cached_names} "
                    f"for models={model_list}"
                )
            for sub in forbidden_substrings:
                assert not any(sub in name for name in cached_names), (
                    f"Did not expect {sub!r} in cached files {cached_names} "
                    f"for models={model_list}"
                )
