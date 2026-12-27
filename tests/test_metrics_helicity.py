"""
tests/test_metrics_helicity.py
================================
Gate tests for src/topostream/metrics/helicity.py.

Covers:
  - Υ returns finite values on uniform field.
  - Υ(low T) > Υ(high T) on physically motivated configs.
  - Determinism (same input → same output).
  - Ensemble + jackknife variant.

Run with:
    python -m pytest tests/test_metrics_helicity.py -v
"""

from __future__ import annotations

import math
import time

import numpy as np
import pytest

from tests.helpers import random_field, uniform_field
from topostream.metrics.helicity import compute_helicity, compute_helicity_ensemble

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _slightly_disordered(L: int = 32, sigma: float = 0.1, seed: int = 42) -> np.ndarray:
    """Nearly ordered: θ ≈ 0 + small Gaussian noise."""
    rng = np.random.default_rng(seed)
    return rng.normal(0.0, sigma, size=(L, L))


# ---------------------------------------------------------------------------
# Finite values / no crash
# ---------------------------------------------------------------------------


class TestHelicityBasic:
    def test_returns_tuple(self):
        theta = uniform_field(16)
        result = compute_helicity(theta, T=1.0)
        assert isinstance(result, tuple)
        assert len(result) == 2

    def test_finite_on_uniform(self):
        theta = uniform_field(16)
        ups, err = compute_helicity(theta, T=1.0)
        assert math.isfinite(ups)
        assert math.isfinite(err)

    def test_finite_on_random(self):
        theta = random_field(16)
        ups, err = compute_helicity(theta, T=1.0)
        assert math.isfinite(ups)
        assert math.isfinite(err)

    def test_invalid_T_raises(self):
        theta = uniform_field(16)
        with pytest.raises(ValueError, match="T must be"):
            compute_helicity(theta, T=0.0)
        with pytest.raises(ValueError, match="T must be"):
            compute_helicity(theta, T=-1.0)

    def test_non_square_raises(self):
        theta = np.zeros((16, 32))
        with pytest.raises(ValueError):
            compute_helicity(theta, T=1.0)


# ---------------------------------------------------------------------------
# Physical sanity: ordered field → high Υ
# ---------------------------------------------------------------------------


class TestHelicityPhysics:
    def test_uniform_field_high_upsilon(self):
        """A perfectly aligned field has cos(Δθ)=1 everywhere (max stiffness).
        Υ should be near J (=1.0) for any T, since the sin² term ≈ 0."""
        L = 32
        theta = uniform_field(L, angle=0.0)
        ups, _ = compute_helicity(theta, T=1.0, J=1.0)
        # For uniform: Σcos = L², Σsin = 0 → Υ = (1/L²)×L² = 1.0
        assert ups == pytest.approx(1.0, abs=1e-10)

    def test_uniform_nonzero_angle_same(self):
        """Constant field at angle=π/4 → same Υ as angle=0 (all Δθ=0)."""
        L = 32
        ups0, _ = compute_helicity(uniform_field(L, 0.0), T=1.0)
        ups_pi4, _ = compute_helicity(uniform_field(L, math.pi / 4), T=1.0)
        assert ups0 == pytest.approx(ups_pi4, abs=1e-10)

    def test_low_T_higher_than_high_T(self):
        """Near-ordered config: Υ at low T should be larger because the
        −(1/T)sin² penalty is smaller when near-aligned AND the (1/T)
        prefactor makes it less severe at high T—wait, actually:

        For a near-ordered config, Σsin ≈ 0 and Σcos ≈ L², so Υ ≈ J
        regardless of T.  The T-dependence only matters for thermal
        fluctuations that produce nonzero Σsin.

        Instead, use a weakly disordered config where sin² > 0.
        At low T, the (1/T)sin² penalty is LARGER, but Σcos is also
        high.   Actually Υ = (1/L²)[Σcos − (1/T)(Σsin)²].
        For fixed config:  Υ(T_low) < Υ(T_high) if sin² > 0.

        The physical statement is: *ensemble-averaged* Υ decreases with T.
        For a single fixed config the T-dependence is only through (1/T).

        We test with a slightly noisy config to get nontrivial sin²:
        Υ(T=5.0) > Υ(T=0.1) for a fixed config (since −(1/T)sin² is
        less punishing at high T).

        But the HANDOFF says: Υ(T=0.1) > Υ(T=1.5) on a converged XY config.
        A 'converged XY config' at T=0.1 is nearly ordered → Σsin ≈ 0,
        and at T=1.5 it is disordered → Σcos ≈ 0.  So we need TWO
        different configs (one per temperature).
        """
        L = 32
        # Config 1: nearly ordered (T=0.1 equilibrated)
        theta_cold = _slightly_disordered(L, sigma=0.05, seed=42)
        # Config 2: fully disordered (T=1.5 equilibrated)
        theta_hot = random_field(L, seed=43)

        ups_cold, _ = compute_helicity(theta_cold, T=0.1)
        ups_hot, _ = compute_helicity(theta_hot, T=1.5)

        assert ups_cold > ups_hot, (
            f"Υ(cold)={ups_cold:.4f} should exceed Υ(hot)={ups_hot:.4f}"
        )


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------


class TestHelicityDeterminism:
    def test_same_input_same_output(self):
        theta = random_field(16, seed=99)
        r1 = compute_helicity(theta, T=1.0)
        r2 = compute_helicity(theta, T=1.0)
        assert r1[0] == r2[0]
        assert r1[1] == r2[1]


# ---------------------------------------------------------------------------
# Ensemble / jackknife
# ---------------------------------------------------------------------------


class TestHelicityEnsemble:
    def test_single_config_zero_err(self):
        theta = uniform_field(16)
        _, err = compute_helicity_ensemble([theta], T=1.0)
        assert err == pytest.approx(0.0)

    def test_multiple_configs_finite_err(self):
        configs = [_slightly_disordered(16, sigma=0.1, seed=s) for s in range(4)]
        mean_val, err = compute_helicity_ensemble(configs, T=1.0)
        assert math.isfinite(mean_val)
        assert math.isfinite(err)
        assert err >= 0.0

    def test_empty_raises(self):
        with pytest.raises(ValueError):
            compute_helicity_ensemble([], T=1.0)

    def test_parity_against_reference_roll_and_delete(self):
        """Numerical parity against the reference np.roll + np.delete formulas."""

        def _ref_single(theta: np.ndarray, T: float, J: float) -> float:
            L = theta.shape[0]
            dtheta_x = theta - np.roll(theta, -1, axis=1)
            sum_cos = float(np.sum(np.cos(dtheta_x)))
            sum_sin = float(np.sum(np.sin(dtheta_x)))
            return (J / (L * L)) * (sum_cos - (J / T) * sum_sin * sum_sin)

        def _ref_ensemble(
            configs: list[np.ndarray], T: float, J: float = 1.0
        ) -> tuple[float, float]:
            samples = np.array(
                [_ref_single(c, T, J) for c in configs], dtype=np.float64
            )
            mean_val = float(np.mean(samples))
            n = len(samples)
            jk_estimates = np.empty(n, dtype=np.float64)
            for k in range(n):
                jk_estimates[k] = np.mean(np.delete(samples, k))
            jk_var = ((n - 1) / n) * np.sum((jk_estimates - np.mean(jk_estimates)) ** 2)
            return mean_val, float(np.sqrt(jk_var))

        rng = np.random.default_rng(42)
        for L in (16, 32):
            for n in (2, 16, 64):
                configs = [
                    rng.uniform(-math.pi, math.pi, size=(L, L)) for _ in range(n)
                ]
                for J in (1.0, 1.5):
                    got_mean, got_err = compute_helicity_ensemble(configs, T=0.9, J=J)
                    ref_mean, ref_err = _ref_ensemble(configs, T=0.9, J=J)
                    assert abs(got_mean - ref_mean) <= 1e-13
                    assert abs(got_err - ref_err) <= 1e-13

    def test_non_float64_list_and_sliced_inputs(self):
        """float32 arrays, Python lists, and non-contiguous slices match float64."""
        rng = np.random.default_rng(43)
        base_f64 = [rng.uniform(-math.pi, math.pi, size=(16, 16)) for _ in range(8)]
        ref_mean, ref_err = compute_helicity_ensemble(base_f64, T=0.9, J=1.0)

        # Python nested lists
        as_lists = [cfg.tolist() for cfg in base_f64]
        list_mean, list_err = compute_helicity_ensemble(as_lists, T=0.9, J=1.0)
        assert list_mean == pytest.approx(ref_mean, abs=1e-15)
        assert list_err == pytest.approx(ref_err, abs=1e-15)

        # Non-contiguous strided slices (every 2nd element from 32x32)
        padded = []
        for cfg in base_f64:
            big = np.zeros((32, 32), dtype=np.float64)
            big[::2, ::2] = cfg
            padded.append(big[::2, ::2])
        assert not padded[0].flags["C_CONTIGUOUS"]
        slice_mean, slice_err = compute_helicity_ensemble(padded, T=0.9, J=1.0)
        assert slice_mean == pytest.approx(ref_mean, abs=1e-15)
        assert slice_err == pytest.approx(ref_err, abs=1e-15)

        # Transposed (Fortran-ordered) views
        transposed = [cfg.T for cfg in base_f64]
        expected_t = [np.ascontiguousarray(cfg.T) for cfg in base_f64]
        t_mean, t_err = compute_helicity_ensemble(transposed, T=0.9, J=1.0)
        exp_t_mean, exp_t_err = compute_helicity_ensemble(expected_t, T=0.9, J=1.0)
        assert t_mean == pytest.approx(exp_t_mean, abs=1e-15)
        assert t_err == pytest.approx(exp_t_err, abs=1e-15)

        # float32 arrays
        as_f32 = [cfg.astype(np.float32) for cfg in base_f64]
        f32_as_f64 = [cfg.astype(np.float64) for cfg in as_f32]
        f32_mean, f32_err = compute_helicity_ensemble(as_f32, T=0.9, J=1.0)
        f32_ref_mean, f32_ref_err = compute_helicity_ensemble(f32_as_f64, T=0.9, J=1.0)
        assert f32_mean == pytest.approx(f32_ref_mean, abs=1e-15)
        assert f32_err == pytest.approx(f32_ref_err, abs=1e-15)

        # Single-config API with float32 and non-contiguous slice
        u_f32, err_f32 = compute_helicity(as_f32[0], T=0.9, J=1.0)
        u_f64, _ = compute_helicity(f32_as_f64[0], T=0.9, J=1.0)
        assert u_f32 == pytest.approx(u_f64, abs=1e-15)
        assert err_f32 == 0.0

        u_slice, _ = compute_helicity(padded[0], T=0.9, J=1.0)
        u_base, _ = compute_helicity(base_f64[0], T=0.9, J=1.0)
        assert u_slice == pytest.approx(u_base, abs=1e-15)

    def test_fast_scaling_n5000(self):
        """Linear jackknife + Numba kernel executes fast at n=5000."""
        rng = np.random.default_rng(44)
        configs = [rng.uniform(-math.pi, math.pi, size=(16, 16)) for _ in range(5000)]

        # Warm up Numba JIT before timing
        compute_helicity_ensemble(configs[:2], T=0.9, J=1.0)

        t0 = time.perf_counter()
        mean_val, err = compute_helicity_ensemble(configs, T=0.9, J=1.0)
        elapsed = time.perf_counter() - t0

        assert math.isfinite(mean_val)
        assert math.isfinite(err)
        assert err >= 0.0
        # Quadratic np.delete at n=5000 takes multiple seconds;
        # O(n) + Numba is well under 1s.
        assert elapsed < 2.0, f"compute_helicity_ensemble(n=5000) took {elapsed:.3f}s"


# ---------------------------------------------------------------------------
# J-scaling invariance and coupling edge cases
# ---------------------------------------------------------------------------


class TestHelicityCouplingScaling:
    def test_single_config_T_over_J_invariance(self):
        """Υ(L, k*T0, k*J0) / (k*J0) is invariant for all k > 0 at fixed T/J."""
        rng = np.random.default_rng(123)
        theta = rng.uniform(-math.pi, math.pi, size=(16, 16))
        # Ensure the fluctuation term (sum_sin)^2 is strictly nonzero
        dtheta_x = theta - np.roll(theta, -1, axis=1)
        assert abs(float(np.sum(np.sin(dtheta_x)))) > 1e-6

        T0, J0 = 0.9, 1.0
        base_ups, base_err = compute_helicity(theta, T=T0, J=J0)
        assert base_err == 0.0
        base_scaled = base_ups / J0

        for k in (0.25, 0.5, 1.5, 2.0, 3.7):
            ups, err = compute_helicity(theta, T=k * T0, J=k * J0)
            assert err == 0.0
            assert ups / (k * J0) == pytest.approx(base_scaled, rel=1e-12, abs=1e-12)

    def test_ensemble_T_over_J_invariance(self):
        """compute_helicity_ensemble scales mean and jackknife err linearly with J."""
        rng = np.random.default_rng(124)
        configs = [rng.uniform(-math.pi, math.pi, size=(16, 16)) for _ in range(12)]

        T0, J0 = 0.9, 1.0
        base_mean, base_err = compute_helicity_ensemble(configs, T=T0, J=J0)
        assert base_err > 0.0

        for k in (0.5, 1.5, 2.0, 4.0):
            mean_val, err_val = compute_helicity_ensemble(configs, T=k * T0, J=k * J0)
            assert mean_val / (k * J0) == pytest.approx(
                base_mean / J0, rel=1e-12, abs=1e-12
            )
            assert err_val / (k * J0) == pytest.approx(
                base_err / J0, rel=1e-12, abs=1e-12
            )

    def test_zero_coupling_returns_zero(self):
        """J = 0.0 returns 0.0 cleanly without numerical errors."""
        theta = random_field(16, seed=77)
        ups, err = compute_helicity(theta, T=0.9, J=0.0)
        assert ups == 0.0
        assert err == 0.0

        configs = [random_field(16, seed=s) for s in (77, 78, 79)]
        ens_mean, ens_err = compute_helicity_ensemble(configs, T=0.9, J=0.0)
        assert ens_mean == 0.0
        assert ens_err == 0.0
