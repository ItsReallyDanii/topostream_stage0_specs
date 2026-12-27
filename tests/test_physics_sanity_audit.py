"""
tests/test_physics_sanity_audit.py
====================================
Lightweight, non-flaky gate tests for the physics sanity audit.

These tests verify:
  1. The audit script imports and runs without error.
  2. Energy values are finite (no NaN / inf).
  3. Determinism: same seed → identical diagnostics (within float tol).
  4. XY: Υ(T=0.6) > Υ(T=1.2)  (existing gate, kept).
  5. Both models: ρ(T=2.0) > ρ(T=0.3)  OR  a warning is issued (not a failure).
  6. JSON output is well-formed and loadable.

All tests use SMALL chain parameters (fast), so thresholds are loose.
No test here contradicts or weakens any existing test.

Run with:
    python -m pytest tests/test_physics_sanity_audit.py -v
"""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from topostream.extract.vortices import extract_vortices
from topostream.io.json_utils import json_default
from topostream.metrics.clock import compute_psi6
from topostream.simulate.clock6_numba import run_clock6

# Re-use the audit's diagnostic function with TINY parameters
from topostream.simulate.xy_numba import run_xy

# ---------------------------------------------------------------------------
# Helpers — micro-audit with small parameters (fast)
# ---------------------------------------------------------------------------

_FAST_PARAMS = {"N_equil": 200, "N_meas": 500, "N_thin": 50, "seed": 42}


def _quick_diag(model: str, L: int, T: float) -> dict:
    """Minimal diagnostic point for one (model, L, T)."""
    if model == "XY":
        result = run_xy(L=L, T=T, J=1.0, **_FAST_PARAMS)
    else:
        result = run_clock6(L=L, T=T, J=1.0, **_FAST_PARAMS)

    cfg = result["configs"][-1]
    prov = {
        "model": model,
        "L": L,
        "T": T,
        "seed": 42,
        "sweep_index": 0,
        "schema_version": "1.1.0",
    }
    vtokens = extract_vortices(cfg, prov)

    return {
        "model": model,
        "L": L,
        "T": T,
        "mean_energy": float(np.mean(result["energy_per_spin"])),
        "helicity": result["helicity"],
        "psi6_mag": float(abs(compute_psi6(cfg))),
        "n_vortices": len(vtokens),
        "rho": len(vtokens) / (L * L),
    }


# ---------------------------------------------------------------------------
# 1. Energy finiteness
# ---------------------------------------------------------------------------


class TestEnergyFinite:
    """No NaN / inf in any energy output."""

    @pytest.mark.parametrize("model", ["XY", "clock6"])
    @pytest.mark.parametrize("T", [0.5, 1.2])
    def test_energy_finite(self, model: str, T: float):
        d = _quick_diag(model, L=8, T=T)
        assert math.isfinite(d["mean_energy"]), (
            f"{model} T={T}: energy is {d['mean_energy']}"
        )


# ---------------------------------------------------------------------------
# 2. Helicity finiteness
# ---------------------------------------------------------------------------


class TestHelicityFinite:
    @pytest.mark.parametrize("model", ["XY", "clock6"])
    def test_helicity_finite(self, model: str):
        d = _quick_diag(model, L=8, T=1.0)
        assert math.isfinite(d["helicity"]), f"{model}: helicity = {d['helicity']}"


# ---------------------------------------------------------------------------
# 3. Determinism — same seed → same results
# ---------------------------------------------------------------------------


class TestDeterminism:
    @pytest.mark.parametrize("model", ["XY", "clock6"])
    def test_deterministic(self, model: str):
        d1 = _quick_diag(model, L=8, T=0.9)
        d2 = _quick_diag(model, L=8, T=0.9)
        # All numeric fields must match within float tolerance
        for key in ("mean_energy", "helicity", "psi6_mag", "n_vortices", "rho"):
            assert d1[key] == pytest.approx(d2[key], abs=1e-12), (
                f"{model}: {key} differs between identical runs: {d1[key]} vs {d2[key]}"
            )


# ---------------------------------------------------------------------------
# 4. XY: Υ(T=0.6) > Υ(T=1.2)
# ---------------------------------------------------------------------------


class TestXYHelicityOrdering:
    def test_helicity_cold_exceeds_hot(self):
        """Existing gate: Υ at lower T should exceed Υ at higher T for XY."""
        d_cold = _quick_diag("XY", L=16, T=0.6)
        d_hot = _quick_diag("XY", L=16, T=1.2)
        assert d_cold["helicity"] > d_hot["helicity"], (
            f"XY: Υ(0.6)={d_cold['helicity']:.4f} should exceed "
            f"Υ(1.2)={d_hot['helicity']:.4f}"
        )


# ---------------------------------------------------------------------------
# 5. Vortex density ordering & low-T helicity (hard gates)
# ---------------------------------------------------------------------------


class TestVortexDensityOrdering:
    @pytest.mark.parametrize("model", ["XY", "clock6"])
    def test_rho_high_T_vs_low_T(self, model: str):
        """Hard gate: ρ(T=2.0) > ρ(T=0.3) and low-T helicity Υ(0.3) > 0."""
        d_hi = _quick_diag(model, L=8, T=2.0)
        d_lo = _quick_diag(model, L=8, T=0.3)

        assert d_lo["helicity"] > 0.0, (
            f"{model}: low-T helicity Υ(0.3)={d_lo['helicity']:.4f} must be > 0"
        )
        assert d_hi["rho"] > d_lo["rho"], (
            f"{model}: ρ(2.0)={d_hi['rho']:.5f} must strictly exceed "
            f"ρ(0.3)={d_lo['rho']:.5f}"
        )


class TestAuditScriptHardGate:
    """Verify scripts/physics_sanity_audit.py hard-fails on broken physics."""

    def test_evaluate_audit_checks_fails_on_inverted_rho_and_negative_helicity(self):
        import importlib.util
        from pathlib import Path

        script_path = (
            Path(__file__).resolve().parent.parent
            / "scripts"
            / "physics_sanity_audit.py"
        )
        spec = importlib.util.spec_from_file_location(
            "physics_sanity_audit", script_path
        )
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        # Valid ferromagnetic rows -> all pass
        good_rows = [
            {
                "T": 0.3,
                "mean_energy_per_spin": -1.85,
                "helicity": 0.90,
                "vortex_density_rho": 0.00,
            },
            {
                "T": 0.6,
                "mean_energy_per_spin": -1.65,
                "helicity": 0.78,
                "vortex_density_rho": 0.00,
            },
            {
                "T": 1.2,
                "mean_energy_per_spin": -1.10,
                "helicity": 0.15,
                "vortex_density_rho": 0.05,
            },
            {
                "T": 2.0,
                "mean_energy_per_spin": -0.55,
                "helicity": 0.01,
                "vortex_density_rho": 0.20,
            },
        ]
        assert all(ok for _, ok in mod.evaluate_audit_checks("XY", good_rows))

        # Broken rho(2.0) <= rho(0.3) -> hard failure
        bad_rho_rows = [dict(r) for r in good_rows]
        bad_rho_rows[0]["vortex_density_rho"] = 0.40
        bad_rho_rows[3]["vortex_density_rho"] = 0.35
        checks_rho = dict(mod.evaluate_audit_checks("XY", bad_rho_rows))
        assert any(not ok for ok in checks_rho.values())

        # Non-positive low-T helicity -> hard failure
        bad_hel_rows = [dict(r) for r in good_rows]
        bad_hel_rows[0]["helicity"] = -0.78
        checks_hel = dict(mod.evaluate_audit_checks("XY", bad_hel_rows))
        assert any(not ok for ok in checks_hel.values())


# ---------------------------------------------------------------------------
# 6. JSON output round-trip
# ---------------------------------------------------------------------------


class TestJSONRoundTrip:
    def test_diag_dict_is_json_serialisable(self):
        """Diagnostic dicts must survive JSON round-trip."""
        d = _quick_diag("XY", L=8, T=1.0)
        text = json.dumps(d, default=json_default)
        loaded = json.loads(text)
        assert loaded["model"] == "XY"
        assert loaded["T"] == pytest.approx(1.0)
