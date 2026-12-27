"""
tests/test_sim_clock6.py
==========================
Gate tests for src/topostream/simulate/clock6_numba.py.

Required gates (per task specification):
  1. Determinism: same seed → same configs.
  2. Value constraint: all angles are one of the 6 allowed values.
  3. Physical sanity: low T more ordered than high T using |ψ₆|.
  4. Numba-jit check: the sweep kernel is a Numba dispatcher.

Additional tests mirror the structure of test_sim_xy.py:
  - init_config_clock6: shape, dtype, range, determinism
  - metropolis_sweep_clock6: returns correct types, preserves constraint
  - run_clock6: dict keys, config count/shape, helicity finite, provenance
  - Error handling: L < 8, T ≤ 0

Run with:
    python -m pytest tests/test_sim_clock6.py -v
"""

from __future__ import annotations

import math

import numba
import numpy as np
import pytest

from topostream.simulate.clock6_numba import (
    run_clock6,
    init_config_clock6,
    metropolis_sweep_clock6,
    _metropolis_sweep_clock6,
    _metropolis_sweep_clock6_int,
    _total_energy_int,
    _make_rng_state,
    _ALLOWED_ANGLES,
    _STEP_SIZE,
)
from topostream.metrics.clock import compute_psi6
from tests.helpers import reference_bond_energy_per_spin


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _all_angles_valid(theta: np.ndarray, tol: float = 1e-10) -> bool:
    """Return True iff every site angle is within `tol` of one of the 6 allowed angles."""
    flat = theta.ravel()
    for angle in flat:
        # Find minimum angular distance to any allowed angle
        dists = [abs(math.atan2(math.sin(angle - a), math.cos(angle - a)))
                 for a in _ALLOWED_ANGLES]
        if min(dists) > tol:
            return False
    return True


# ---------------------------------------------------------------------------
# 1. init_config_clock6
# ---------------------------------------------------------------------------

class TestInitConfigClock6:
    def test_shape(self):
        theta = init_config_clock6(16, seed=42)
        assert theta.shape == (16, 16)

    def test_dtype(self):
        theta = init_config_clock6(16, seed=42)
        assert theta.dtype == np.float64

    def test_all_values_in_allowed_set(self):
        """VALUE CONSTRAINT gate: every site must be one of the 6 clock angles."""
        theta = init_config_clock6(32, seed=42)
        assert _all_angles_valid(theta), (
            "init_config_clock6 produced angles outside the 6-state allowed set."
        )

    def test_deterministic(self):
        t1 = init_config_clock6(16, seed=99)
        t2 = init_config_clock6(16, seed=99)
        np.testing.assert_array_equal(t1, t2)

    def test_different_seeds_differ(self):
        t1 = init_config_clock6(16, seed=42)
        t2 = init_config_clock6(16, seed=43)
        assert not np.allclose(t1, t2)

    def test_invalid_L_raises(self):
        with pytest.raises(ValueError, match="L must be"):
            init_config_clock6(4, seed=42)


# ---------------------------------------------------------------------------
# 2. metropolis_sweep_clock6
# ---------------------------------------------------------------------------

class TestMetropolisSweepClock6:
    def test_returns_theta_and_energy(self):
        theta = init_config_clock6(16, seed=42)
        theta_out, e = metropolis_sweep_clock6(theta, T=1.0, seed=42)
        assert isinstance(e, float)
        assert math.isfinite(e)
        assert theta_out is theta  # mutated in place

    def test_preserves_shape(self):
        theta = init_config_clock6(16, seed=42)
        metropolis_sweep_clock6(theta, T=1.0, seed=42)
        assert theta.shape == (16, 16)

    def test_values_remain_in_allowed_set(self):
        """VALUE CONSTRAINT gate: after a sweep, all angles must still be clock states."""
        theta = init_config_clock6(16, seed=42)
        metropolis_sweep_clock6(theta, T=1.0, seed=42)
        assert _all_angles_valid(theta), (
            "After metropolis_sweep_clock6, angles left the 6-state allowed set."
        )

    def test_values_constraint_at_high_T(self):
        """Constraint holds even at very high T where many proposals are accepted."""
        theta = init_config_clock6(16, seed=42)
        for _ in range(20):
            metropolis_sweep_clock6(theta, T=10.0, seed=42)
        assert _all_angles_valid(theta), (
            "After multiple high-T sweeps, angles left the allowed set."
        )


# ---------------------------------------------------------------------------
# 3. run_clock6 — full chain
# ---------------------------------------------------------------------------

class TestRunClock6:
    """Use small L and short chains to keep tests fast."""

    def test_returns_dict(self):
        result = run_clock6(L=8, T=1.0, N_equil=10, N_meas=100, N_thin=10, seed=42)
        assert isinstance(result, dict)
        for key in ("configs", "helicity", "helicity_err",
                    "energy_per_spin", "provenance"):
            assert key in result, f"Missing key: {key}"

    def test_config_count(self):
        result = run_clock6(L=8, T=1.0, N_equil=10, N_meas=100, N_thin=10, seed=42)
        # sweeps 0, 10, 20, ..., 90 → 10 configs
        assert len(result["configs"]) == 10

    def test_config_shapes(self):
        result = run_clock6(L=8, T=1.0, N_equil=10, N_meas=50, N_thin=10, seed=42)
        for cfg in result["configs"]:
            assert cfg.shape == (8, 8)

    def test_energy_trace_length(self):
        result = run_clock6(L=8, T=1.0, N_equil=10, N_meas=100, N_thin=10, seed=42)
        assert len(result["energy_per_spin"]) == 100

    def test_helicity_finite(self):
        result = run_clock6(L=8, T=1.0, N_equil=10, N_meas=100, N_thin=10, seed=42)
        assert math.isfinite(result["helicity"])
        assert math.isfinite(result["helicity_err"])

    def test_provenance_complete(self):
        result = run_clock6(L=8, T=1.0, N_equil=10, N_meas=50, N_thin=10, seed=42)
        prov = result["provenance"]
        assert prov["model"] == "clock6"
        assert prov["L"] == 8
        assert prov["T"] == 1.0
        assert prov["seed"] == 42

    def test_all_configs_valid_clock_states(self):
        """VALUE CONSTRAINT gate: every saved config must contain only allowed angles."""
        result = run_clock6(L=8, T=1.0, N_equil=10, N_meas=50, N_thin=10, seed=42)
        for i, cfg in enumerate(result["configs"]):
            assert _all_angles_valid(cfg), (
                f"Config {i} contains angles outside the 6-state allowed set."
            )

    def test_invalid_L_raises(self):
        with pytest.raises(ValueError, match="L must be"):
            run_clock6(L=4, T=1.0, N_equil=1, N_meas=1, N_thin=1)

    def test_invalid_T_raises(self):
        with pytest.raises(ValueError, match="T must be"):
            run_clock6(L=8, T=0.0, N_equil=1, N_meas=1, N_thin=1)


# ---------------------------------------------------------------------------
# 4. DETERMINISM gate: same seed → same configs
# ---------------------------------------------------------------------------

class TestDeterminismClock6:
    def test_same_seed_same_configs(self):
        """DETERMINISM gate: identical seed produces bit-identical output."""
        r1 = run_clock6(L=8, T=1.0, N_equil=10, N_meas=50, N_thin=10, seed=42)
        r2 = run_clock6(L=8, T=1.0, N_equil=10, N_meas=50, N_thin=10, seed=42)
        assert len(r1["configs"]) == len(r2["configs"])
        for c1, c2 in zip(r1["configs"], r2["configs"]):
            np.testing.assert_array_equal(c1, c2)

    def test_same_energy_trace(self):
        r1 = run_clock6(L=8, T=1.0, N_equil=10, N_meas=50, N_thin=10, seed=42)
        r2 = run_clock6(L=8, T=1.0, N_equil=10, N_meas=50, N_thin=10, seed=42)
        np.testing.assert_array_equal(r1["energy_per_spin"], r2["energy_per_spin"])

    def test_different_seeds_differ(self):
        r1 = run_clock6(L=8, T=1.0, N_equil=10, N_meas=50, N_thin=10, seed=42)
        r2 = run_clock6(L=8, T=1.0, N_equil=10, N_meas=50, N_thin=10, seed=43)
        any_diff = any(not np.allclose(c1, c2)
                       for c1, c2 in zip(r1["configs"], r2["configs"]))
        assert any_diff


# ---------------------------------------------------------------------------
# 5. PHYSICAL SANITY gate: low T more ordered than high T for Clock6
# ---------------------------------------------------------------------------

class TestPhysicalSanityClock6:
    """Gate: low T is ferromagnetically ordered and high T is disordered for Clock6.

    Implementation notes:
    ----------------------
    1) |ψ₆| ≡ 1 for all clock6 configs (exp(6i·k·π/3)=1), so it cannot
       discriminate temperature as a per-snapshot observable.

    2) Ferromagnetic equilibrium observables that directly verify the
       Metropolis acceptance sign and temperature ordering:
       a) Mean energy per spin at low T is strongly negative (E(0.3) < -1.5)
          and strictly lower than at high T (E(0.3) < E(2.5)).
       b) Low-T helicity modulus Υ(T=0.3) is strictly positive.
       c) Energy variance and fluctuations are lower at low T than at high T.
    """

    def test_low_T_is_ferromagnetically_ordered_vs_high_T(self):
        """SANITY gate: low-T Clock6 reaches negative ferromagnetic energy and positive Υ."""
        r_cold = run_clock6(L=16, T=0.3, N_equil=300, N_meas=500, N_thin=50, seed=42)
        r_hot = run_clock6(L=16, T=2.5, N_equil=300, N_meas=500, N_thin=50, seed=42)

        e_cold = float(np.mean(r_cold["energy_per_spin"]))
        e_hot = float(np.mean(r_hot["energy_per_spin"]))

        assert e_cold < -1.5, (
            f"Clock6 T=0.3 mean energy {e_cold:.4f} is not ferromagnetically ordered (< -1.5)"
        )
        assert e_cold < e_hot, (
            f"Clock6: E(0.3)={e_cold:.4f} should be < E(2.5)={e_hot:.4f}"
        )
        assert r_cold["helicity"] > 0.5, (
            f"Clock6 T=0.3 helicity {r_cold['helicity']:.4f} should be > 0.5"
        )

    def test_energy_variance_lower_at_low_T(self):
        """SANITY gate: energy variance is smaller at low T than at high T."""
        r_cold = run_clock6(L=16, T=0.3, N_equil=200, N_meas=1000,
                            N_thin=1, seed=42)
        r_hot = run_clock6(L=16, T=2.5, N_equil=200, N_meas=1000,
                           N_thin=1, seed=42)

        var_cold = float(np.var(r_cold["energy_per_spin"]))
        var_hot = float(np.var(r_hot["energy_per_spin"]))

        assert var_cold < var_hot, (
            f"Clock6: energy variance at T=0.3 ({var_cold:.6f}) should be "
            f"less than at T=2.5 ({var_hot:.6f})"
        )

    def test_config_diversity_higher_at_high_T(self):
        """SANITY gate: at high T, energy std is larger than at low T."""
        r_cold = run_clock6(L=8, T=0.3, N_equil=500, N_meas=500,
                            N_thin=1, seed=42)
        r_hot = run_clock6(L=8, T=2.5, N_equil=500, N_meas=500,
                           N_thin=1, seed=42)

        std_cold = float(np.std(r_cold["energy_per_spin"]))
        std_hot = float(np.std(r_hot["energy_per_spin"]))

        assert std_cold < std_hot, (
            f"Clock6: energy std at T=0.3 ({std_cold:.6f}) should be "
            f"< std at T=2.5 ({std_hot:.6f})"
        )

    def test_psi6_constraint_satisfied(self):
        """Document: |ψ₆| = 1.0 exactly for any clock6 config.

        Since exp(6i·k·π/3) = exp(2πi·k) = 1 for all k,
        |ψ₆| = 1.0 for ANY clock6 configuration by construction.
        """
        r = run_clock6(L=8, T=1.0, N_equil=10, N_meas=50, N_thin=10, seed=42)
        for cfg in r["configs"]:
            psi6_val = abs(compute_psi6(cfg))
            assert abs(psi6_val - 1.0) < 1e-9, (
                f"|ψ₆| = {psi6_val:.10f}, expected exactly 1.0 for clock6 configs"
            )


# ---------------------------------------------------------------------------
# 6. NUMBA-JIT guard: sweep kernel must be a Numba dispatcher
# ---------------------------------------------------------------------------

class TestNumbaJitClock6:
    """The core sweep function must be Numba-jitted (agents/00_repo_rules.md §CPU)."""

    def test_metropolis_sweep_clock6_is_jitted(self):
        """_metropolis_sweep_clock6 must be a Numba CPUDispatcher."""
        assert isinstance(_metropolis_sweep_clock6, numba.core.registry.CPUDispatcher), (
            "_metropolis_sweep_clock6 is not Numba-jitted! "
            "This violates agents/00_repo_rules.md §CPU."
        )

    def test_int_helpers_are_jitted(self):
        """Integer sweep kernel and total energy helper must be Numba CPUDispatchers."""
        assert isinstance(_metropolis_sweep_clock6_int, numba.core.registry.CPUDispatcher)
        assert isinstance(_total_energy_int, numba.core.registry.CPUDispatcher)


# ---------------------------------------------------------------------------
# 7. Incremental energy equivalence and integer kernel regression tests
# ---------------------------------------------------------------------------

class TestIncrementalEnergyAndIntKernel:
    """Verify incremental energy tracking and integer-state kernel equivalence."""

    @pytest.mark.parametrize("L", [8, 16, 32])
    @pytest.mark.parametrize("T", [0.3, 1.0, 2.5])
    def test_incremental_energy_matches_full_scan(self, L: int, T: float):
        """run_clock6 incremental energy matches full-lattice cosine scans."""
        n_thin = 5
        result = run_clock6(L=L, T=T, J=1.0, N_equil=20, N_meas=50, N_thin=n_thin, seed=42)
        for cfg_idx, cfg in enumerate(result["configs"]):
            sweep_idx = cfg_idx * n_thin
            e_inc = result["energy_per_spin"][sweep_idx]
            e_full = reference_bond_energy_per_spin(cfg, J=1.0)
            assert abs(e_inc - e_full) < 1e-12, (
                f"L={L}, T={T}, sweep={sweep_idx}: incremental={e_inc:.15f} "
                f"vs full={e_full:.15f}"
            )

    def test_incremental_energy_matches_total_energy_int_across_resync(self):
        """Incremental energy stays aligned with _total_energy_int across >1000 sweeps."""
        L = 8
        T = 1.2
        J = 1.0
        n_thin = 100
        result = run_clock6(L=L, T=T, J=J, N_equil=10, N_meas=1100, N_thin=n_thin, seed=42)
        for cfg_idx, cfg in enumerate(result["configs"]):
            sweep_idx = cfg_idx * n_thin
            e_inc = result["energy_per_spin"][sweep_idx]
            e_full = reference_bond_energy_per_spin(cfg, J=J)
            assert abs(e_inc - e_full) < 1e-12

    def test_float_and_int_sweep_kernels_match(self):
        """_metropolis_sweep_clock6 and _metropolis_sweep_clock6_int match bit-for-bit."""
        L = 16
        T = 1.0
        J = 1.0
        rng = np.random.default_rng(42)
        state = rng.integers(0, 6, size=(L, L)).astype(np.int8)
        theta = _ALLOWED_ANGLES[state].copy()

        rng_state_f = _make_rng_state(42)
        rng_state_i = _make_rng_state(42)
        order = np.empty(L * L, dtype=np.int64)
        energy = _total_energy_int(state, L, J)

        for _ in range(10):
            e_float = _metropolis_sweep_clock6(
                theta, L, T, J, rng_state_f, _STEP_SIZE, _ALLOWED_ANGLES
            )
            energy = _metropolis_sweep_clock6_int(
                state, L, T, J, rng_state_i, _STEP_SIZE, order, True, energy
            )
            np.testing.assert_array_equal(theta, _ALLOWED_ANGLES[state])
            assert abs(e_float - energy / (L * L)) < 1e-13
            assert rng_state_f[0] == rng_state_i[0]

    def test_float_sweep_maps_arbitrary_input_angles(self):
        """_metropolis_sweep_clock6 projects arbitrary unprojected angles to valid states."""
        rng = np.random.default_rng(7)
        theta = rng.uniform(-math.pi, math.pi, size=(12, 12)).astype(np.float64)
        rng_state = _make_rng_state(7)
        e_sweep = _metropolis_sweep_clock6(
            theta, 12, 1.0, 1.0, rng_state, _STEP_SIZE, _ALLOWED_ANGLES
        )
        assert _all_angles_valid(theta)
        e_full = reference_bond_energy_per_spin(theta, J=1.0)
        assert abs(e_sweep - e_full) < 1e-12

    @pytest.mark.parametrize(
        "L,N_equil,N_meas,N_thin",
        [
            (8, 0, 20, 5),      # N_equil=0
            (8, 5, 10, 1),      # N_thin=1
            (8, 5, 25, 10),     # N_meas not divisible by N_thin
            (10, 5, 25, 7),     # non-power-of-2 L and non-divisible N_meas
        ],
    )
    def test_run_clock6_batching_edge_cases_match_wrapper(
        self, L: int, N_equil: int, N_meas: int, N_thin: int
    ):
        """Batched run_clock6 matches single-sweep wrapper across edge cases and returns distinct arrays."""
        T, J, seed = 1.1, 1.0, 42
        res = run_clock6(
            L=L, T=T, J=J, N_equil=N_equil, N_meas=N_meas, N_thin=N_thin, seed=seed
        )

        theta = init_config_clock6(L, seed)
        rng_state = _make_rng_state(seed)
        for _ in range(N_equil):
            _metropolis_sweep_clock6(theta, L, T, J, rng_state, _STEP_SIZE, _ALLOWED_ANGLES)
        expected_configs: list[np.ndarray] = []
        expected_energy: list[float] = []
        for idx in range(N_meas):
            e = _metropolis_sweep_clock6(theta, L, T, J, rng_state, _STEP_SIZE, _ALLOWED_ANGLES)
            expected_energy.append(e)
            if idx % N_thin == 0:
                expected_configs.append(theta.copy())

        assert len(res["configs"]) == len(expected_configs)
        assert len(res["energy_per_spin"]) == N_meas
        for c_got, c_exp in zip(res["configs"], expected_configs):
            np.testing.assert_array_equal(c_got, c_exp)
            assert not np.shares_memory(c_got, _ALLOWED_ANGLES)
        for idx in range(len(res["configs"]) - 1):
            assert not np.shares_memory(res["configs"][idx], res["configs"][idx + 1])
        np.testing.assert_allclose(
            res["energy_per_spin"], expected_energy, atol=1e-12, rtol=0.0
        )

    def test_run_clock6_n_meas_zero_raises_on_empty_helicity(self):
        """N_meas=0 produces no measurement configs and raises ValueError in helicity, matching XY."""
        with pytest.raises(ValueError, match="Need at least one configuration"):
            run_clock6(L=8, T=1.1, J=1.0, N_equil=5, N_meas=0, N_thin=5, seed=42)

    def test_energy_resync_non_dyadic_J_across_resync_interval(self):
        """Incremental energy stays exact across >1000 sweeps even for non-dyadic J=0.7."""
        L, T, J, n_thin = 10, 1.2, 0.7, 50
        res = run_clock6(L=L, T=T, J=J, N_equil=10, N_meas=1150, N_thin=n_thin, seed=42)
        for cfg_idx, cfg in enumerate(res["configs"]):
            sweep_idx = cfg_idx * n_thin
            e_inc = res["energy_per_spin"][sweep_idx]
            e_full = reference_bond_energy_per_spin(cfg, J=J)
            assert abs(e_inc - e_full) < 1e-12


# ---------------------------------------------------------------------------
# 8. Exact 3x3 canonical & L=8 heat-bath equilibrium benchmarks
# ---------------------------------------------------------------------------

def _exact_3x3_clock6_mean_energy(T: float, J: float = 1.0) -> float:
    """Exact canonical <E>/N for periodic 3x3 q=6 clock model via 6^8 enumeration."""
    cos6 = np.cos(np.arange(6) * (math.pi / 3.0))
    grid4 = np.indices((6, 6, 6, 6), dtype=np.int8).reshape(4, -1)
    s5, s6, s7, s8 = grid4[0], grid4[1], grid4[2], grid4[3]
    base_e = -J * (
        cos6[(s6 - s7) % 6] + cos6[(s7 - s8) % 6] + cos6[(s8 - s6) % 6] + cos6[s6]
    )
    Z_tot = 0.0
    E_tot = 0.0
    for idx in range(grid4.shape[1]):
        s1, s2, s3, s4 = (
            int(grid4[0, idx]),
            int(grid4[1, idx]),
            int(grid4[2, idx]),
            int(grid4[3, idx]),
        )
        e_fixed = -J * (
            cos6[s1] + cos6[(s1 - s2) % 6] + cos6[s2]
            + cos6[(s3 - s4) % 6]
            + cos6[s3] + cos6[(s1 - s4) % 6]
        )
        e_cross = -J * (
            cos6[(s4 - s5) % 6] + cos6[(s5 - s3) % 6]
            + cos6[(s3 - s6) % 6] + cos6[(s4 - s7) % 6] + cos6[(s7 - s1) % 6]
            + cos6[(s2 - s5) % 6] + cos6[(s5 - s8) % 6] + cos6[(s8 - s2) % 6]
        )
        H = e_fixed + base_e + e_cross
        w = np.exp(-H / T)
        Z_tot += float(np.sum(w))
        E_tot += float(np.sum(w * H))
    return E_tot / Z_tot / 9.0


def _clock6_heatbath_reference(
    L: int, T: float, J: float, n_equil: int, n_meas: int, n_thin: int, seed: int
) -> tuple[float, float]:
    """Independent checkerboard discrete heat-bath sampler for q=6 clock model."""
    from topostream.metrics.helicity import compute_helicity_ensemble

    rng = np.random.default_rng(seed)
    state = rng.integers(0, 6, size=(L, L))
    cos_t = np.cos(np.subtract.outer(_ALLOWED_ANGLES, _ALLOWED_ANGLES))
    cb0 = [(i, j) for i in range(L) for j in range(L) if (i + j) % 2 == 0]
    cb1 = [(i, j) for i in range(L) for j in range(L) if (i + j) % 2 == 1]
    i0, j0 = np.array([p[0] for p in cb0]), np.array([p[1] for p in cb0])
    i1, j1 = np.array([p[0] for p in cb1]), np.array([p[1] for p in cb1])

    def update_sublattice(ii: np.ndarray, jj: np.ndarray) -> None:
        field = (
            cos_t[:, state[(ii + 1) % L, jj]]
            + cos_t[:, state[(ii - 1) % L, jj]]
            + cos_t[:, state[ii, (jj + 1) % L]]
            + cos_t[:, state[ii, (jj - 1) % L]]
        )
        logits = (J / T) * field
        logits -= np.max(logits, axis=0, keepdims=True)
        probs = np.exp(logits)
        probs /= np.sum(probs, axis=0, keepdims=True)
        cdf = np.cumsum(probs, axis=0)
        u = rng.uniform(0.0, 1.0, size=ii.shape[0])
        state[ii, jj] = np.argmax(cdf >= u[None, :], axis=0)

    for _ in range(n_equil):
        update_sublattice(i0, j0)
        update_sublattice(i1, j1)

    energies = []
    configs = []
    for sw in range(n_meas):
        update_sublattice(i0, j0)
        update_sublattice(i1, j1)
        if sw % n_thin == 0:
            cfg = _ALLOWED_ANGLES[state]
            energies.append(reference_bond_energy_per_spin(cfg, J=J))
            configs.append(cfg.copy())

    hel, _ = compute_helicity_ensemble(configs, T, J)
    return float(np.mean(energies)), float(hel)


class TestEquilibriumBenchmarksClock6:
    """Canonical equilibrium benchmarks verifying ferromagnetic exp(-H/T) sampling."""

    @pytest.mark.parametrize(
        "T,expected_exact",
        [
            (1.0, -1.46826130776678),
            (2.0, -0.715522622335544),
        ],
    )
    def test_exact_3x3_canonical_energy(self, T: float, expected_exact: float):
        """3x3 clock6 MC matches exact 6^8 canonical mean energy per spin."""
        exact_e = _exact_3x3_clock6_mean_energy(T=T, J=1.0)
        assert abs(exact_e - expected_exact) < 1e-12

        chain_means = []
        order = np.empty(9, dtype=np.int64)
        for seed in (42, 43, 44, 45, 46, 47, 48, 49):
            st = np.zeros((3, 3), dtype=np.int8)
            rng_state = _make_rng_state(seed)
            for _ in range(500):
                _metropolis_sweep_clock6_int(
                    st, 3, T, 1.0, rng_state, _STEP_SIZE, order, False, 0.0
                )
            en = _total_energy_int(st, 3, 1.0)
            total_e = 0.0
            n_meas = 4000
            for _ in range(n_meas):
                en = _metropolis_sweep_clock6_int(
                    st, 3, T, 1.0, rng_state, _STEP_SIZE, order, True, en
                )
                total_e += en / 9.0
            assert abs(en - _total_energy_int(st, 3, 1.0)) < 1e-11
            chain_means.append(total_e / n_meas)

        mc_mean = float(np.mean(chain_means))
        assert abs(mc_mean - exact_e) < 0.03, (
            f"3x3 clock6 T={T}: MC <e>={mc_mean:.5f} vs exact={exact_e:.5f}"
        )

    @pytest.mark.parametrize("T", [0.8, 1.5])
    def test_L8_equilibrium_matches_heatbath(self, T: float):
        """L=8 run_clock6 agrees with independent discrete heat-bath sampler."""
        mc_energies = []
        mc_helicities = []
        hb_energies = []
        hb_helicities = []
        for seed in (42, 43, 44, 45):
            res = run_clock6(L=8, T=T, J=1.0, N_equil=500, N_meas=2000, N_thin=10, seed=seed)
            mc_energies.append(float(np.mean(res["energy_per_spin"])))
            mc_helicities.append(float(res["helicity"]))
            e_hb, h_hb = _clock6_heatbath_reference(8, T, 1.0, 200, 1000, 5, seed + 100)
            hb_energies.append(e_hb)
            hb_helicities.append(h_hb)

        mc_e = float(np.mean(mc_energies))
        hb_e = float(np.mean(hb_energies))
        mc_h = float(np.mean(mc_helicities))
        hb_h = float(np.mean(hb_helicities))

        assert mc_e < 0.0
        assert abs(mc_e - hb_e) < 0.05, f"L=8 clock6 T={T}: MC <e>={mc_e:.4f} vs HB={hb_e:.4f}"
        assert abs(mc_h - hb_h) < 0.08, f"L=8 clock6 T={T}: MC Y={mc_h:.4f} vs HB={hb_h:.4f}"
        if T < 1.0:
            assert mc_h > 0.5

