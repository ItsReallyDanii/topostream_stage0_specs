"""
tests/test_sim_xy.py
======================
Gate tests for agents/01_sim_xy.md — XY model Metropolis MC.

Handoff gate requirements:
  - Uniform init at T=0.1 stays ordered (mean |cos θ| > 0.9)
  - At T=2.0, mean |cos θ| < 0.3 (disordered)
  - Υ(L=32, T=0.6) > Υ(L=32, T=1.2)
  - Energy trace convergence (thermalization check passes)
  - Determinism: fixed seed → identical output
  - Core sweep is Numba-jitted

Run with:
    python -m pytest tests/test_sim_xy.py -v
"""

from __future__ import annotations

import math
import time

import numba
import numpy as np
import pytest

from tests.helpers import reference_bond_energy_per_spin
from topostream.simulate._mc_common import (
    _run_xy_sweeps,
    _total_energy,
)
from topostream.simulate.xy_numba import (
    _STEP_SIZE,
    _make_rng_state,
    _metropolis_sweep,
    init_config,
    metropolis_sweep,
    run_xy,
)

# ---------------------------------------------------------------------------
# 1. init_config
# ---------------------------------------------------------------------------


class TestInitConfig:
    def test_shape(self):
        theta = init_config(16, seed=42)
        assert theta.shape == (16, 16)

    def test_dtype(self):
        theta = init_config(16, seed=42)
        assert theta.dtype == np.float64

    def test_range(self):
        theta = init_config(32, seed=42)
        assert np.all(theta >= -math.pi)
        assert np.all(theta < math.pi)

    def test_deterministic(self):
        t1 = init_config(16, seed=99)
        t2 = init_config(16, seed=99)
        np.testing.assert_array_equal(t1, t2)

    def test_different_seeds_differ(self):
        t1 = init_config(16, seed=42)
        t2 = init_config(16, seed=43)
        assert not np.allclose(t1, t2)


# ---------------------------------------------------------------------------
# 2. metropolis_sweep
# ---------------------------------------------------------------------------


class TestMetropolisSweep:
    def test_returns_theta_and_energy(self):
        theta = init_config(16, seed=42)
        theta_out, e = metropolis_sweep(theta, T=1.0, seed=42)
        assert isinstance(e, float)
        assert math.isfinite(e)
        assert theta_out is theta  # mutated in place

    def test_preserves_shape(self):
        theta = init_config(16, seed=42)
        metropolis_sweep(theta, T=1.0, seed=42)
        assert theta.shape == (16, 16)

    def test_values_in_range(self):
        """After sweep, all angles should remain in [−π, π]."""
        theta = init_config(16, seed=42)
        metropolis_sweep(theta, T=1.0, seed=42)
        assert np.all(theta >= -math.pi - 1e-10)
        assert np.all(theta <= math.pi + 1e-10)


# ---------------------------------------------------------------------------
# 3. run_xy — full chain
# ---------------------------------------------------------------------------


class TestRunXY:
    """Use small L and short chains to keep tests fast."""

    def test_returns_dict(self):
        result = run_xy(L=8, T=1.0, N_equil=10, N_meas=100, N_thin=10, seed=42)
        assert isinstance(result, dict)
        for key in (
            "configs",
            "helicity",
            "helicity_err",
            "energy_per_spin",
            "provenance",
        ):
            assert key in result, f"Missing key: {key}"

    def test_config_count(self):
        result = run_xy(L=8, T=1.0, N_equil=10, N_meas=100, N_thin=10, seed=42)
        # N_meas/N_thin = 10 configs (sweeps 0,10,20,...,90)
        assert len(result["configs"]) == 10

    def test_config_shapes(self):
        result = run_xy(L=8, T=1.0, N_equil=10, N_meas=50, N_thin=10, seed=42)
        for cfg in result["configs"]:
            assert cfg.shape == (8, 8)

    def test_energy_trace_length(self):
        result = run_xy(L=8, T=1.0, N_equil=10, N_meas=100, N_thin=10, seed=42)
        assert len(result["energy_per_spin"]) == 100

    def test_helicity_finite(self):
        result = run_xy(L=8, T=1.0, N_equil=10, N_meas=100, N_thin=10, seed=42)
        assert math.isfinite(result["helicity"])
        assert math.isfinite(result["helicity_err"])

    def test_provenance_complete(self):
        result = run_xy(L=8, T=1.0, N_equil=10, N_meas=50, N_thin=10, seed=42)
        prov = result["provenance"]
        assert prov["model"] == "XY"
        assert prov["L"] == 8
        assert prov["T"] == 1.0
        assert prov["seed"] == 42

    def test_invalid_L_raises(self):
        with pytest.raises(ValueError, match="L must be"):
            run_xy(L=4, T=1.0, N_equil=1, N_meas=1, N_thin=1)

    def test_invalid_T_raises(self):
        with pytest.raises(ValueError, match="T must be"):
            run_xy(L=8, T=0.0, N_equil=1, N_meas=1, N_thin=1)


# ---------------------------------------------------------------------------
# 4. Determinism
# ---------------------------------------------------------------------------


class TestDeterminism:
    def test_same_seed_same_configs(self):
        r1 = run_xy(L=8, T=1.0, N_equil=10, N_meas=50, N_thin=10, seed=42)
        r2 = run_xy(L=8, T=1.0, N_equil=10, N_meas=50, N_thin=10, seed=42)
        assert len(r1["configs"]) == len(r2["configs"])
        for c1, c2 in zip(r1["configs"], r2["configs"], strict=True):
            np.testing.assert_array_equal(c1, c2)

    def test_same_energy_trace(self):
        r1 = run_xy(L=8, T=1.0, N_equil=10, N_meas=50, N_thin=10, seed=42)
        r2 = run_xy(L=8, T=1.0, N_equil=10, N_meas=50, N_thin=10, seed=42)
        np.testing.assert_array_equal(r1["energy_per_spin"], r2["energy_per_spin"])

    def test_different_seeds_differ(self):
        r1 = run_xy(L=8, T=1.0, N_equil=10, N_meas=50, N_thin=10, seed=42)
        r2 = run_xy(L=8, T=1.0, N_equil=10, N_meas=50, N_thin=10, seed=43)
        # At least one config should differ
        any_diff = any(
            not np.allclose(c1, c2)
            for c1, c2 in zip(r1["configs"], r2["configs"], strict=True)
        )
        assert any_diff


# ---------------------------------------------------------------------------
# 5. Physical sanity — order vs disorder
# ---------------------------------------------------------------------------


class TestPhysicalSanity:
    """Handoff gate: low-T ferromagnetic order, high-T disorder, Υ ordering."""

    def test_cold_stays_ordered(self):
        """T=0.1: ferromagnetic order (signed bond alignment, magnetization, Υ > 0).

        Replaces the sign-blind mean(|cos θ|) check which passed on an
        antiferromagnetic checkerboard.
        """
        result = run_xy(L=8, T=0.1, N_equil=200, N_meas=200, N_thin=50, seed=42)
        cfg = result["configs"][-1]
        # Signed nearest-neighbor bond alignment:
        # <cos(θ_i - θ_j)> ≈ +1 (ferromagnet), -1 (antiferromagnet)
        bond_cos = -reference_bond_energy_per_spin(cfg, J=1.0) / 2.0
        # Global-rotation-invariant ferromagnetic vector magnetization |<exp(iθ)>|
        vec_mag = float(abs(np.mean(np.exp(1j * cfg))))
        assert bond_cos > 0.9, (
            f"Cold config: mean nearest-neighbor cos(Δθ) = {bond_cos:.4f}, "
            "expected > 0.9"
        )
        assert vec_mag > 0.85, (
            f"Cold config: ferromagnetic |<exp(iθ)>| = {vec_mag:.4f}, expected > 0.85"
        )
        assert result["helicity"] > 0.5, (
            f"Cold config: helicity Υ = {result['helicity']:.4f}, expected > 0.5"
        )

    def test_hot_is_disordered(self):
        """T=2.0: disordered → |⟨cos θ⟩| < 0.3."""
        result = run_xy(L=16, T=2.0, N_equil=200, N_meas=200, N_thin=50, seed=42)
        cfg = result["configs"][-1]
        mag = abs(float(np.mean(np.cos(cfg))))
        assert mag < 0.3, f"Hot config: |⟨cos θ⟩| = {mag:.3f}, expected < 0.3"

    def test_helicity_cold_exceeds_hot(self):
        """Υ(T=0.6) > Υ(T=1.2) on L=16 and Υ(T=0.6) > 0."""
        r_cold = run_xy(L=16, T=0.6, N_equil=500, N_meas=500, N_thin=50, seed=42)
        r_hot = run_xy(L=16, T=1.2, N_equil=500, N_meas=500, N_thin=50, seed=42)
        assert r_cold["helicity"] > 0.5, (
            f"Υ(T=0.6)={r_cold['helicity']:.4f} should be strongly positive (> 0.5)"
        )
        assert r_cold["helicity"] > r_hot["helicity"], (
            f"Υ(T=0.6)={r_cold['helicity']:.4f} should exceed "
            f"Υ(T=1.2)={r_hot['helicity']:.4f}"
        )


# ---------------------------------------------------------------------------
# 5b. Independent XY von Mises heat-bath equilibrium oracle
# ---------------------------------------------------------------------------


def _independent_xy_von_mises_heatbath(
    L: int,
    T: float,
    J: float = 1.0,
    n_equil: int = 200,
    n_meas: int = 400,
    n_thin: int = 20,
    seed: int = 101,
) -> tuple[float, float]:
    """Independent continuous-XY heat-bath sampler using conditional von Mises draws."""
    from topostream.metrics.helicity import compute_helicity_ensemble

    rng = np.random.default_rng(seed)
    theta = rng.uniform(-math.pi, math.pi, size=(L, L)).astype(np.float64)
    energies: list[float] = []
    configs: list[np.ndarray] = []

    for sw in range(n_equil + n_meas):
        for i in range(L):
            ip = (i + 1) % L
            im = (i - 1) % L
            for j in range(L):
                jp = (j + 1) % L
                jm = (j - 1) % L
                sc = (
                    math.cos(theta[ip, j])
                    + math.cos(theta[im, j])
                    + math.cos(theta[i, jp])
                    + math.cos(theta[i, jm])
                )
                ss = (
                    math.sin(theta[ip, j])
                    + math.sin(theta[im, j])
                    + math.sin(theta[i, jp])
                    + math.sin(theta[i, jm])
                )
                r_vec = math.hypot(sc, ss)
                if r_vec < 1e-12:
                    theta[i, j] = float(rng.uniform(-math.pi, math.pi))
                else:
                    mu = math.atan2(ss, sc)
                    kappa = J * r_vec / T
                    val = float(rng.vonmises(mu, kappa))
                    theta[i, j] = math.atan2(math.sin(val), math.cos(val))

        if sw >= n_equil:
            energies.append(reference_bond_energy_per_spin(theta, J=J))
            if (sw - n_equil) % n_thin == 0:
                configs.append(theta.copy())

    upsilon, _ = compute_helicity_ensemble(configs, T, J)
    return float(np.mean(energies)), float(upsilon)


class TestXYVonMisesHeatBathOracle:
    """Compare run_xy against an independent von Mises heat-bath sampler on L=8."""

    @pytest.mark.parametrize("T", [0.9, 1.5])
    def test_run_xy_matches_von_mises_heatbath_equilibrium(self, T: float):
        """Mean energy per spin (and low-T helicity) match independent heat-bath."""
        hb_seeds = (101, 102, 103)
        mc_seeds = (42, 43, 44, 45)

        hb_energies, hb_upsilons = [], []
        for s in hb_seeds:
            e_hb, u_hb = _independent_xy_von_mises_heatbath(
                L=8, T=T, J=1.0, n_equil=150, n_meas=300, n_thin=20, seed=s
            )
            hb_energies.append(e_hb)
            hb_upsilons.append(u_hb)

        mc_energies, mc_upsilons = [], []
        for s in mc_seeds:
            res = run_xy(L=8, T=T, J=1.0, N_equil=600, N_meas=1200, N_thin=30, seed=s)
            mc_energies.append(float(np.mean(res["energy_per_spin"])))
            mc_upsilons.append(float(res["helicity"]))

        mean_e_hb = float(np.mean(hb_energies))
        mean_e_mc = float(np.mean(mc_energies))
        assert abs(mean_e_mc - mean_e_hb) < 0.06, (
            f"L=8 XY T={T}: MC <E>/N={mean_e_mc:.4f} disagrees with "
            f"von Mises heat-bath <E>/N={mean_e_hb:.4f}"
        )
        assert mean_e_mc < 0.0, f"L=8 XY T={T}: ferromagnetic energy must be negative"

        if T == 0.9:
            mean_u_hb = float(np.mean(hb_upsilons))
            mean_u_mc = float(np.mean(mc_upsilons))
            assert mean_u_mc > 0.4, (
                f"L=8 XY T=0.9: helicity {mean_u_mc:.4f} not ferromagnetic"
            )
            assert abs(mean_u_mc - mean_u_hb) < 0.12, (
                f"L=8 XY T=0.9: MC Υ={mean_u_mc:.4f} disagrees with "
                f"von Mises heat-bath Υ={mean_u_hb:.4f}"
            )


# ---------------------------------------------------------------------------
# 6. Numba JIT guard
# ---------------------------------------------------------------------------


class TestNumbaJit:
    """The core sweep function must be Numba-jitted."""

    def test_metropolis_sweep_is_jitted(self):
        """_metropolis_sweep must be a Numba dispatcher."""
        assert isinstance(_metropolis_sweep, numba.core.registry.CPUDispatcher), (
            "_metropolis_sweep is not Numba-jitted!"
        )

    def test_cached_trig_helpers_are_jitted(self):
        """_total_energy and _run_xy_sweeps must be Numba dispatchers."""
        assert isinstance(_total_energy, numba.core.registry.CPUDispatcher), (
            "_total_energy is not Numba-jitted!"
        )
        assert isinstance(_run_xy_sweeps, numba.core.registry.CPUDispatcher), (
            "_run_xy_sweeps is not Numba-jitted!"
        )


# ---------------------------------------------------------------------------
# 7. Thermalization check
# ---------------------------------------------------------------------------


class TestThermalization:
    def test_converged_run_passes(self):
        """A well-equilibrated run should not raise."""
        # This implicitly tests _check_thermalization via run_xy
        result = run_xy(L=8, T=1.0, N_equil=200, N_meas=200, N_thin=50, seed=42)
        assert len(result["energy_per_spin"]) == 200

    def test_energy_decreases_on_average_for_cold(self):
        """At low T starting from random init, energy should decrease
        during equilibration (we see a downward trend in early energy)."""
        result = run_xy(L=8, T=0.3, N_equil=50, N_meas=200, N_thin=50, seed=42)
        # Early energy should be higher (less negative) than late energy
        n = len(result["energy_per_spin"])
        q = n // 4
        E_early = np.mean(result["energy_per_spin"][:q])
        E_late = np.mean(result["energy_per_spin"][-q:])
        # At low T, E_late should be ≤ E_early (more negative = lower energy)
        assert E_late <= E_early + 0.05, f"E_early={E_early:.4f}, E_late={E_late:.4f}"


# ---------------------------------------------------------------------------
# 8. Cached-trig equivalence, edge cases, and speedup regression
# ---------------------------------------------------------------------------


class TestCachedTrigEquivalenceAndRegression:
    def test_matches_direct_bond_energy_within_1e12(self):
        """Incremental energy trace matches direct bond-sum energy within 1e-12."""
        L, T, J = 16, 0.9, 1.0
        result = run_xy(L=L, T=T, J=J, N_equil=50, N_meas=200, N_thin=1, seed=42)
        for cfg, e_inc in zip(
            result["configs"], result["energy_per_spin"], strict=True
        ):
            e_direct = reference_bond_energy_per_spin(cfg, J=J)
            assert abs(e_inc - e_direct) <= 1e-12, (
                f"Incremental energy {e_inc} differs from direct {e_direct} "
                f"by {abs(e_inc - e_direct):.3e}"
            )

    def test_matches_baseline_metropolis_sweep_trajectory(self):
        """Batched cached-trig run_xy matches single-sweep _metropolis_sweep."""
        L, T, J = 16, 0.9, 1.0
        N_equil, N_meas, N_thin, seed = 40, 120, 15, 42

        # Baseline using _metropolis_sweep directly
        theta_ref = init_config(L, seed)
        rng_ref = _make_rng_state(seed)
        for _ in range(N_equil):
            _metropolis_sweep(theta_ref, L, T, J, rng_ref, _STEP_SIZE)
        configs_ref = []
        energy_ref = []
        for sweep_idx in range(N_meas):
            e = _metropolis_sweep(theta_ref, L, T, J, rng_ref, _STEP_SIZE)
            energy_ref.append(e)
            if sweep_idx % N_thin == 0:
                configs_ref.append(theta_ref.copy())

        result = run_xy(
            L=L, T=T, J=J, N_equil=N_equil, N_meas=N_meas, N_thin=N_thin, seed=seed
        )

        assert len(result["configs"]) == len(configs_ref)
        for c_opt, c_ref in zip(result["configs"], configs_ref, strict=True):
            np.testing.assert_allclose(c_opt, c_ref, atol=1e-12, rtol=0.0)
        np.testing.assert_allclose(
            result["energy_per_spin"], energy_ref, atol=1e-12, rtol=0.0
        )

    def test_edge_case_zero_equilibration_and_thin_one(self):
        """N_equil=0 and N_thin=1 capture every measurement sweep cleanly."""
        result = run_xy(L=8, T=1.0, N_equil=0, N_meas=25, N_thin=1, seed=42)
        assert len(result["configs"]) == 25
        assert len(result["energy_per_spin"]) == 25
        for cfg, e_inc in zip(
            result["configs"], result["energy_per_spin"], strict=True
        ):
            assert abs(e_inc - reference_bond_energy_per_spin(cfg)) <= 1e-12

    def test_edge_case_thin_greater_than_meas(self):
        """N_thin > N_meas captures only sweep 0 and records all N_meas energies."""
        result = run_xy(L=8, T=1.0, N_equil=5, N_meas=12, N_thin=50, seed=42)
        assert len(result["configs"]) == 1
        assert len(result["energy_per_spin"]) == 12
        assert (
            abs(
                result["energy_per_spin"][0]
                - reference_bond_energy_per_spin(result["configs"][0])
            )
            <= 1e-12
        )

    def test_edge_case_meas_not_divisible_by_thin(self):
        """N_meas not divisible by N_thin captures exact sweep_idx % N_thin == 0."""
        result = run_xy(L=8, T=1.0, N_equil=5, N_meas=23, N_thin=10, seed=42)
        # Captured at sweep indices 0, 10, 20 -> 3 configs
        assert len(result["configs"]) == 3
        assert len(result["energy_per_spin"]) == 23
        for idx, sweep_idx in enumerate((0, 10, 20)):
            assert (
                abs(
                    result["energy_per_spin"][sweep_idx]
                    - reference_bond_energy_per_spin(result["configs"][idx])
                )
                <= 1e-12
            )

    def test_edge_case_zero_meas_raises_no_configs(self):
        """N_meas=0 avoids indexing errors and raises ValueError in helicity."""
        with pytest.raises(ValueError, match="Need at least one configuration"):
            run_xy(L=8, T=1.0, N_equil=5, N_meas=0, N_thin=10, seed=42)

    def test_speedup_over_baseline_metropolis_sweep(self):
        """Optimized run_xy is significantly faster than the baseline sweep loop."""
        L, T, J = 32, 0.9, 1.0
        N_equil, N_meas, N_thin, seed = 200, 800, 50, 42

        # Warm up both JIT code paths
        run_xy(L=8, T=T, J=J, N_equil=2, N_meas=2, N_thin=1, seed=seed)
        theta_w = init_config(8, seed)
        rng_w = _make_rng_state(seed)
        _metropolis_sweep(theta_w, 8, T, J, rng_w, _STEP_SIZE)

        t0 = time.perf_counter()
        theta_ref = init_config(L, seed)
        rng_ref = _make_rng_state(seed)
        for _ in range(N_equil):
            _metropolis_sweep(theta_ref, L, T, J, rng_ref, _STEP_SIZE)
        for _sweep_idx in range(N_meas):
            _metropolis_sweep(theta_ref, L, T, J, rng_ref, _STEP_SIZE)
        t_base = time.perf_counter() - t0

        t0 = time.perf_counter()
        run_xy(L=L, T=T, J=J, N_equil=N_equil, N_meas=N_meas, N_thin=N_thin, seed=seed)
        t_opt = time.perf_counter() - t0

        speedup = t_base / t_opt
        assert speedup > 1.5, (
            f"Expected >1.5x speedup over baseline, got {speedup:.2f}x "
            f"(base={t_base:.4f}s, opt={t_opt:.4f}s)"
        )


# ---------------------------------------------------------------------------
# 9. L=8 XY equilibrium benchmark against independent von Mises heat-bath
# ---------------------------------------------------------------------------


def _xy_von_mises_heatbath_reference(
    L: int, T: float, J: float, n_equil: int, n_meas: int, n_thin: int, seed: int
) -> tuple[float, float]:
    """Independent checkerboard von Mises heat-bath sampler for the 2-D XY model."""
    from topostream.metrics.helicity import compute_helicity_ensemble

    rng = np.random.default_rng(seed)
    theta = rng.uniform(-math.pi, math.pi, size=(L, L))
    cb0 = [(i, j) for i in range(L) for j in range(L) if (i + j) % 2 == 0]
    cb1 = [(i, j) for i in range(L) for j in range(L) if (i + j) % 2 == 1]
    i0, j0 = np.array([p[0] for p in cb0]), np.array([p[1] for p in cb0])
    i1, j1 = np.array([p[0] for p in cb1]), np.array([p[1] for p in cb1])

    def update_sublattice(ii: np.ndarray, jj: np.ndarray) -> None:
        sx = (
            np.cos(theta[(ii + 1) % L, jj])
            + np.cos(theta[(ii - 1) % L, jj])
            + np.cos(theta[ii, (jj + 1) % L])
            + np.cos(theta[ii, (jj - 1) % L])
        )
        sy = (
            np.sin(theta[(ii + 1) % L, jj])
            + np.sin(theta[(ii - 1) % L, jj])
            + np.sin(theta[ii, (jj + 1) % L])
            + np.sin(theta[ii, (jj - 1) % L])
        )
        R = np.hypot(sx, sy)
        mu = np.arctan2(sy, sx)
        kappa = (J / T) * R
        new_angles = np.empty_like(R)
        zero_mask = kappa < 1e-12
        if np.any(zero_mask):
            new_angles[zero_mask] = rng.uniform(
                -math.pi, math.pi, size=int(np.sum(zero_mask))
            )
        if np.any(~zero_mask):
            new_angles[~zero_mask] = rng.vonmises(mu[~zero_mask], kappa[~zero_mask])
        theta[ii, jj] = np.arctan2(np.sin(new_angles), np.cos(new_angles))

    for _ in range(n_equil):
        update_sublattice(i0, j0)
        update_sublattice(i1, j1)

    energies = []
    configs = []
    for sw in range(n_meas):
        update_sublattice(i0, j0)
        update_sublattice(i1, j1)
        if sw % n_thin == 0:
            energies.append(reference_bond_energy_per_spin(theta, J=J))
            configs.append(theta.copy())

    hel, _ = compute_helicity_ensemble(configs, T, J)
    return float(np.mean(energies)), float(hel)


class TestEquilibriumBenchmarksXY:
    """Canonical equilibrium benchmarks verifying ferromagnetic exp(-H/T) sampling."""

    @pytest.mark.parametrize("T", [0.8, 1.5])
    def test_L8_equilibrium_matches_von_mises_heatbath(self, T: float):
        """L=8 run_xy agrees with independent von Mises heat-bath sampler."""
        mc_energies = []
        mc_helicities = []
        hb_energies = []
        hb_helicities = []
        for seed in (42, 43, 44, 45):
            res = run_xy(
                L=8, T=T, J=1.0, N_equil=500, N_meas=2000, N_thin=10, seed=seed
            )
            mc_energies.append(float(np.mean(res["energy_per_spin"])))
            mc_helicities.append(float(res["helicity"]))
            e_hb, h_hb = _xy_von_mises_heatbath_reference(
                8, T, 1.0, 200, 1000, 5, seed + 100
            )
            hb_energies.append(e_hb)
            hb_helicities.append(h_hb)

        mc_e = float(np.mean(mc_energies))
        hb_e = float(np.mean(hb_energies))
        mc_h = float(np.mean(mc_helicities))
        hb_h = float(np.mean(hb_helicities))

        assert mc_e < 0.0
        assert abs(mc_e - hb_e) < 0.05, (
            f"L=8 XY T={T}: MC <e>={mc_e:.4f} vs HB={hb_e:.4f}"
        )
        assert abs(mc_h - hb_h) < 0.08, (
            f"L=8 XY T={T}: MC Y={mc_h:.4f} vs HB={hb_h:.4f}"
        )
        if T < 1.0:
            assert mc_h > 0.5
