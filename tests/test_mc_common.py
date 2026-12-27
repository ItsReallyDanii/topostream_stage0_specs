"""
tests/test_mc_common.py
=========================
Unit and regression tests for ``src/topostream/simulate/_mc_common.py`` and
the shared Monte Carlo unification across ``xy_numba.py``, ``clock6_numba.py``,
and ``metrics/clock.py``.

Covers:
  - Shared PRNG helpers (``_make_rng_state``, ``_xorshift_next``,
    ``_xorshift_uniform``, ``_xorshift_int``)
  - Normative angle wrapping (``_wrap``)
  - Thermalization checks (``_check_thermalization``)
  - Numba ``CPUDispatcher`` checks on ``_metropolis_sweep_core`` and wrappers
  - Shared ``CLOCK6_ALLOWED_ANGLES`` constant without importing ``numba`` in
    ``metrics/clock.py``
  - Bit-for-bit equivalence between ``_metropolis_sweep_core`` / ``_run_mc``
    and the public ``run_xy`` / ``run_clock6`` simulators.

Run with:
    python -m pytest tests/test_mc_common.py -v
"""

from __future__ import annotations

import logging
import math
import subprocess
import sys

import numba
import numpy as np
import pytest

from topostream.metrics.clock import CLOCK6_ALLOWED_ANGLES
from topostream.simulate._mc_common import (
    _STEP_SIZE,
    _angle_to_state,
    _angles_to_states,
    _check_thermalization,
    _make_rng_state,
    _metropolis_sweep_clock6_int,
    _metropolis_sweep_core,
    _run_mc,
    _run_xy_sweeps,
    _total_energy,
    _total_energy_int,
    _wrap,
    _xorshift_int,
    _xorshift_next,
    _xorshift_uniform,
)
from topostream.simulate.clock6_numba import (
    _ALLOWED_ANGLES,
    _metropolis_sweep_clock6,
    init_config_clock6,
    run_clock6,
)
from topostream.simulate.xy_numba import (
    _metropolis_sweep,
    init_config,
    run_xy,
)


# ---------------------------------------------------------------------------
# 1. Normative angle wrapping
# ---------------------------------------------------------------------------

class TestWrap:
    def test_wrap_is_jitted(self):
        assert isinstance(_wrap, numba.core.registry.CPUDispatcher)

    @pytest.mark.parametrize("angle", [-3.0, -1.5, 0.0, 1.5, 3.0])
    def test_wrap_identity_in_range(self, angle: float):
        assert _wrap(angle) == pytest.approx(angle, abs=1e-12)

    def test_wrap_above_pi(self):
        val = _wrap(math.pi + 0.25)
        assert val == pytest.approx(-math.pi + 0.25, abs=1e-12)

    def test_wrap_below_minus_pi(self):
        val = _wrap(-math.pi - 0.25)
        assert val == pytest.approx(math.pi - 0.25, abs=1e-12)

    def test_wrap_multiples_of_two_pi(self):
        assert _wrap(2.0 * math.pi) == pytest.approx(0.0, abs=1e-12)
        assert _wrap(-4.0 * math.pi) == pytest.approx(0.0, abs=1e-12)


# ---------------------------------------------------------------------------
# 2. Shared Xorshift64 PRNG helpers
# ---------------------------------------------------------------------------

class TestXorshiftPRNG:
    def test_prng_helpers_are_jitted(self):
        assert isinstance(_xorshift_next, numba.core.registry.CPUDispatcher)
        assert isinstance(_xorshift_uniform, numba.core.registry.CPUDispatcher)
        assert isinstance(_xorshift_int, numba.core.registry.CPUDispatcher)

    def test_make_rng_state_nonzero_seed(self):
        state = _make_rng_state(42)
        assert state.shape == (1,)
        assert state.dtype == np.uint64
        assert int(state[0]) == 42

    def test_make_rng_state_zero_seed_maps_to_one(self):
        state = _make_rng_state(0)
        assert state.shape == (1,)
        assert state.dtype == np.uint64
        assert int(state[0]) == 1

    def test_xorshift_next_deterministic_and_mutates_state(self):
        s1 = _make_rng_state(42)
        s2 = _make_rng_state(42)
        seq1 = [int(_xorshift_next(s1)) for _ in range(10)]
        seq2 = [int(_xorshift_next(s2)) for _ in range(10)]
        assert seq1 == seq2
        assert int(s1[0]) != 42

    def test_xorshift_different_seeds_differ(self):
        s1 = _make_rng_state(42)
        s2 = _make_rng_state(43)
        seq1 = [int(_xorshift_next(s1)) for _ in range(10)]
        seq2 = [int(_xorshift_next(s2)) for _ in range(10)]
        assert seq1 != seq2

    def test_xorshift_uniform_in_unit_interval(self):
        state = _make_rng_state(42)
        vals = [_xorshift_uniform(state) for _ in range(500)]
        assert all(0.0 <= v < 1.0 for v in vals)
        # Should not be constant
        assert min(vals) < 0.1
        assert max(vals) > 0.9

    def test_xorshift_int_bounds(self):
        state = _make_rng_state(42)
        for n in (1, 2, 6, 64):
            vals = [_xorshift_int(state, n) for _ in range(200)]
            assert all(0 <= v < n for v in vals)


# ---------------------------------------------------------------------------
# 3. Thermalization check
# ---------------------------------------------------------------------------

class TestCheckThermalization:
    def test_short_trace_warns(self, caplog: pytest.LogCaptureFixture):
        with caplog.at_level(logging.WARNING, logger="topostream.simulate._mc_common"):
            _check_thermalization([-1.0, -1.0, -1.0])
        assert any("Too few measurement sweeps" in rec.message for rec in caplog.records)

    def test_zero_late_energy_warns(self, caplog: pytest.LogCaptureFixture):
        trace = [0.0] * 20
        with caplog.at_level(logging.WARNING, logger="topostream.simulate._mc_common"):
            _check_thermalization(trace)
        assert any("E_late ≈ 0" in rec.message for rec in caplog.records)

    def test_converged_trace_emits_no_warning(self, caplog: pytest.LogCaptureFixture):
        trace = [-1.5] * 40
        with caplog.at_level(logging.WARNING, logger="topostream.simulate._mc_common"):
            _check_thermalization(trace)
        assert len(caplog.records) == 0

    def test_drifting_trace_warns(self, caplog: pytest.LogCaptureFixture):
        trace = [-1.0] * 20 + [-1.5] * 20
        with caplog.at_level(logging.WARNING, logger="topostream.simulate._mc_common"):
            _check_thermalization(trace)
        assert any("Thermalization check FAILED" in rec.message for rec in caplog.records)


# ---------------------------------------------------------------------------
# 4. Shared constants & import isolation
# ---------------------------------------------------------------------------

class TestSharedClockAngles:
    def test_clock6_aliases_metrics_constant(self):
        assert _ALLOWED_ANGLES is CLOCK6_ALLOWED_ANGLES
        assert CLOCK6_ALLOWED_ANGLES.shape == (6,)
        assert CLOCK6_ALLOWED_ANGLES.dtype == np.float64

    def test_metrics_clock_does_not_import_numba_or_simulate(self):
        code = (
            "import sys; "
            "import topostream.metrics.clock as c; "
            "assert 'numba' not in sys.modules, 'numba imported by metrics.clock'; "
            "assert 'topostream.simulate' not in sys.modules, 'simulate imported by metrics.clock'; "
            "assert len(c.CLOCK6_ALLOWED_ANGLES) == 6"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr


# ---------------------------------------------------------------------------
# 5. Sweep core & bit-for-bit equivalence of XY and Clock6 simulators
# ---------------------------------------------------------------------------

class TestSweepCoreAndEquivalence:
    def test_metropolis_sweep_core_is_jitted(self):
        assert isinstance(_metropolis_sweep_core, numba.core.registry.CPUDispatcher)
        assert isinstance(_total_energy, numba.core.registry.CPUDispatcher)
        assert isinstance(_run_xy_sweeps, numba.core.registry.CPUDispatcher)
        assert isinstance(_angle_to_state, numba.core.registry.CPUDispatcher)
        assert isinstance(_angles_to_states, numba.core.registry.CPUDispatcher)
        assert isinstance(_total_energy_int, numba.core.registry.CPUDispatcher)
        assert isinstance(_metropolis_sweep_clock6_int, numba.core.registry.CPUDispatcher)

    def test_xy_wrapper_matches_core_bit_for_bit(self):
        L, T, J, seed = 8, 0.9, 1.0, 42
        theta_wrap = init_config(L, seed)
        theta_core = theta_wrap.copy()
        rng_wrap = _make_rng_state(seed)
        rng_core = _make_rng_state(seed)

        for _ in range(10):
            e_wrap = _metropolis_sweep(theta_wrap, L, T, J, rng_wrap, _STEP_SIZE)
            e_core = _metropolis_sweep_core(
                theta_core, L, T, J, rng_core, _STEP_SIZE
            )
            assert e_wrap == e_core
            np.testing.assert_array_equal(theta_wrap, theta_core)
            np.testing.assert_array_equal(rng_wrap, rng_core)

    @pytest.mark.parametrize("seed", [42, 43])
    @pytest.mark.parametrize("T", [0.6, 1.2])
    def test_run_xy_bit_for_bit_matches_direct_wrapper_loop(self, seed: int, T: float):
        L, J, N_equil, N_meas, N_thin = 8, 1.0, 15, 40, 10
        res = run_xy(L=L, T=T, J=J, N_equil=N_equil, N_meas=N_meas, N_thin=N_thin, seed=seed)

        # Reproduce via explicit _metropolis_sweep calls
        theta = init_config(L, seed)
        rng_state = _make_rng_state(seed)
        for _ in range(N_equil):
            _metropolis_sweep(theta, L, T, J, rng_state, _STEP_SIZE)
        expected_configs: list[np.ndarray] = []
        expected_energy: list[float] = []
        for idx in range(N_meas):
            e = _metropolis_sweep(theta, L, T, J, rng_state, _STEP_SIZE)
            expected_energy.append(e)
            if idx % N_thin == 0:
                expected_configs.append(theta.copy())

        assert len(res["configs"]) == len(expected_configs)
        for c_got, c_exp in zip(res["configs"], expected_configs):
            np.testing.assert_allclose(c_got, c_exp, atol=1e-12, rtol=0.0)
        np.testing.assert_allclose(
            res["energy_per_spin"], expected_energy, atol=1e-12, rtol=0.0
        )
        assert res["provenance"]["model"] == "XY"
        assert res["provenance"]["schema_version"] == "1.1.0"

        # Repeated run must be bit-for-bit identical including configs, energies, and helicity
        res2 = run_xy(L=L, T=T, J=J, N_equil=N_equil, N_meas=N_meas, N_thin=N_thin, seed=seed)
        for c1, c2 in zip(res["configs"], res2["configs"]):
            np.testing.assert_array_equal(c1, c2)
        np.testing.assert_array_equal(res["energy_per_spin"], res2["energy_per_spin"])
        assert res["helicity"] == res2["helicity"]
        assert res["helicity_err"] == res2["helicity_err"]

    @pytest.mark.parametrize("seed", [42, 43])
    @pytest.mark.parametrize("T", [0.6, 1.2])
    def test_run_clock6_bit_for_bit_matches_direct_wrapper_loop(self, seed: int, T: float):
        L, J, N_equil, N_meas, N_thin = 8, 1.0, 15, 40, 10
        res = run_clock6(L=L, T=T, J=J, N_equil=N_equil, N_meas=N_meas, N_thin=N_thin, seed=seed)

        # Reproduce via explicit _metropolis_sweep_clock6 calls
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
        for c_got, c_exp in zip(res["configs"], expected_configs):
            np.testing.assert_array_equal(c_got, c_exp)
        np.testing.assert_allclose(
            res["energy_per_spin"], expected_energy, atol=1e-12, rtol=0.0
        )
        assert res["provenance"]["model"] == "clock6"
        assert res["provenance"]["schema_version"] == "1.1.0"

        # Repeated run must be bit-for-bit identical including configs, energies, and helicity
        res2 = run_clock6(L=L, T=T, J=J, N_equil=N_equil, N_meas=N_meas, N_thin=N_thin, seed=seed)
        for c1, c2 in zip(res["configs"], res2["configs"]):
            np.testing.assert_array_equal(c1, c2)
        np.testing.assert_array_equal(res["energy_per_spin"], res2["energy_per_spin"])
        assert res["helicity"] == res2["helicity"]
        assert res["helicity_err"] == res2["helicity_err"]

    def test_run_mc_validation_errors(self):
        with pytest.raises(ValueError, match="L must be"):
            _run_mc(
                model="XY",
                init_fn=init_config,
                L=4,
                T=1.0,
                J=1.0,
                N_equil=1,
                N_meas=1,
                N_thin=1,
                seed=42,
            )
        with pytest.raises(ValueError, match="T must be"):
            _run_mc(
                model="XY",
                init_fn=init_config,
                L=8,
                T=-0.5,
                J=1.0,
                N_equil=1,
                N_meas=1,
                N_thin=1,
                seed=42,
            )
        with pytest.raises(ValueError, match="N_thin must be"):
            _run_mc(
                model="XY",
                init_fn=init_config,
                L=8,
                T=1.0,
                J=1.0,
                N_equil=1,
                N_meas=1,
                N_thin=0,
                seed=42,
            )


# ---------------------------------------------------------------------------
# 6. Numba disk caching (cache=True) & read-only cache fallback
# ---------------------------------------------------------------------------

class TestNumbaDiskCache:
    """Verify all 14 @numba.njit kernels enable disk caching and serialize cleanly."""

    def test_all_14_kernels_enable_disk_cache(self):
        from numba.core.caching import FunctionCache
        from topostream.metrics.helicity import _helicity_single_numba

        kernels = [
            _wrap,
            _xorshift_next,
            _xorshift_uniform,
            _xorshift_int,
            _metropolis_sweep_core,
            _total_energy,
            _run_xy_sweeps,
            _angle_to_state,
            _angles_to_states,
            _total_energy_int,
            _metropolis_sweep_clock6_int,
            _metropolis_sweep,
            _metropolis_sweep_clock6,
            _helicity_single_numba,
        ]
        assert len(kernels) == 14
        for fn in kernels:
            assert isinstance(fn, numba.core.registry.CPUDispatcher)
            assert isinstance(fn._cache, FunctionCache), (
                f"{fn.__name__} does not have cache=True enabled"
            )

    def test_cold_vs_warm_cache_bit_for_bit_and_globals_serialization(self, tmp_path):
        import os

        cache_dir = tmp_path / "numba_cache"
        cache_dir.mkdir()
        env = os.environ.copy()
        env["NUMBA_CACHE_DIR"] = str(cache_dir)

        probe = (
            "from topostream.simulate.xy_numba import run_xy, metropolis_sweep, init_config, _metropolis_sweep\n"
            "from topostream.simulate.clock6_numba import run_clock6, metropolis_sweep_clock6, init_config_clock6, _metropolis_sweep_clock6\n"
            "from topostream.simulate import _mc_common\n"
            "from topostream.metrics import helicity\n"
            "r_xy = run_xy(L=8, T=0.9, J=1.0, N_equil=2, N_meas=4, N_thin=2, seed=42)\n"
            "r_c6 = run_clock6(L=8, T=0.9, J=1.0, N_equil=2, N_meas=4, N_thin=2, seed=42)\n"
            "_, e_xy = metropolis_sweep(init_config(8, 42), 0.9, 1.0, 42)\n"
            "_, e_c6 = metropolis_sweep_clock6(init_config_clock6(8, 42), 0.9, 1.0, 42)\n"
            "hits = sum(sum(fn.stats.cache_hits.values()) for fn in (\n"
            "    _mc_common._run_xy_sweeps, _mc_common._total_energy,\n"
            "    _mc_common._angles_to_states, _mc_common._total_energy_int,\n"
            "    _mc_common._metropolis_sweep_clock6_int, _metropolis_sweep,\n"
            "    _metropolis_sweep_clock6, helicity._helicity_single_numba,\n"
            "))\n"
            "misses = sum(sum(fn.stats.cache_misses.values()) for fn in (\n"
            "    _mc_common._run_xy_sweeps, _mc_common._total_energy,\n"
            "    _mc_common._angles_to_states, _mc_common._total_energy_int,\n"
            "    _mc_common._metropolis_sweep_clock6_int, _metropolis_sweep,\n"
            "    _metropolis_sweep_clock6, helicity._helicity_single_numba,\n"
            "))\n"
            "print(f\"{r_xy['helicity']!r}|{r_c6['helicity']!r}|{e_xy!r}|{e_c6!r}|{hits}|{misses}\")\n"
        )
        cold = subprocess.check_output([sys.executable, "-c", probe], env=env, text=True).strip()
        warm = subprocess.check_output([sys.executable, "-c", probe], env=env, text=True).strip()

        c_xy, c_c6, c_exy, c_ec6, c_hits, c_misses = cold.split("|")
        w_xy, w_c6, w_exy, w_ec6, w_hits, w_misses = warm.split("|")

        assert c_xy == w_xy
        assert c_c6 == w_c6
        assert c_exy == w_exy
        assert c_ec6 == w_ec6
        assert int(c_hits) == 0
        assert int(w_hits) == 8
        assert int(w_misses) == 0

    def test_readonly_numba_cache_dir_succeeds(self, tmp_path):
        import os
        import stat

        ro_dir = tmp_path / "ro_cache"
        ro_dir.mkdir()
        os.chmod(ro_dir, stat.S_IRUSR | stat.S_IXUSR)
        try:
            env = os.environ.copy()
            env["NUMBA_CACHE_DIR"] = str(ro_dir)
            probe = (
                "from topostream.simulate.xy_numba import run_xy\n"
                "from topostream.simulate.clock6_numba import run_clock6\n"
                "r_xy = run_xy(L=8, T=0.9, J=1.0, N_equil=2, N_meas=4, N_thin=2, seed=42)\n"
                "r_c6 = run_clock6(L=8, T=0.9, J=1.0, N_equil=2, N_meas=4, N_thin=2, seed=42)\n"
                "print(f\"{r_xy['helicity']!r}|{r_c6['helicity']!r}\")\n"
            )
            res = subprocess.run(
                [sys.executable, "-c", probe],
                env=env,
                capture_output=True,
                text=True,
            )
            assert res.returncode == 0, f"Read-only cache run failed: {res.stderr}"
            ro_xy, ro_c6 = res.stdout.strip().split("|")
            ref_xy = run_xy(L=8, T=0.9, J=1.0, N_equil=2, N_meas=4, N_thin=2, seed=42)
            ref_c6 = run_clock6(L=8, T=0.9, J=1.0, N_equil=2, N_meas=4, N_thin=2, seed=42)
            assert ro_xy == repr(ref_xy["helicity"])
            assert ro_c6 == repr(ref_c6["helicity"])
        finally:
            os.chmod(ro_dir, stat.S_IRWXU)


# ---------------------------------------------------------------------------
# 7. Independent single-site Hamiltonian transition oracle & equilibrium gate
# ---------------------------------------------------------------------------

def _independent_full_hamiltonian(theta: np.ndarray, J: float = 1.0) -> float:
    """Independent slow reference: H = -J sum_{right, down} cos(theta_i - theta_j)."""
    L = theta.shape[0]
    total = 0.0
    for i in range(L):
        ip = (i + 1) % L
        for j in range(L):
            jp = (j + 1) % L
            total -= J * math.cos(float(theta[i, j]) - float(theta[i, jp]))
            total -= J * math.cos(float(theta[i, j]) - float(theta[ip, j]))
    return total


def _replay_xy_oracle_sweep(
    theta_in: np.ndarray, L: int, T: float, J: float, seed: int, step_size: float
) -> tuple[np.ndarray, float]:
    """Replay one XY sweep using independent H_after - H_before Metropolis oracle."""
    theta = theta_in.copy()
    rng_state = _make_rng_state(seed)
    n_sites = L * L
    order = np.arange(n_sites, dtype=np.int64)
    for k in range(n_sites - 1, 0, -1):
        j_idx = int(_xorshift_int(rng_state, k + 1))
        order[k], order[j_idx] = order[j_idx], order[k]

    for idx in range(n_sites):
        site = int(order[idx])
        i, j = site // L, site % L
        theta_old = float(theta[i, j])
        r1 = float(_xorshift_uniform(rng_state))
        dtheta = step_size * (2.0 * r1 - 1.0)
        theta_new = float(_wrap(theta_old + dtheta))

        h_before = _independent_full_hamiltonian(theta, J)
        theta[i, j] = theta_new
        h_after = _independent_full_hamiltonian(theta, J)
        delta_h = h_after - h_before

        if delta_h < 0.0:
            accepted = True
        else:
            r2 = float(_xorshift_uniform(rng_state))
            accepted = r2 < math.exp(-delta_h / T)
        if not accepted:
            theta[i, j] = theta_old

    return theta, _independent_full_hamiltonian(theta, J)


def _replay_clock6_oracle_sweep(
    state_in: np.ndarray, L: int, T: float, J: float, seed: int, step_size: float
) -> tuple[np.ndarray, float]:
    """Replay one Clock6 sweep using independent H_after - H_before Metropolis oracle."""
    state = state_in.copy()
    rng_state = _make_rng_state(seed)
    n_sites = L * L
    order = np.arange(n_sites, dtype=np.int64)
    for k in range(n_sites - 1, 0, -1):
        j_idx = int(_xorshift_int(rng_state, k + 1))
        order[k], order[j_idx] = order[j_idx], order[k]

    half_step = math.pi / 6.0
    for idx in range(n_sites):
        site = int(order[idx])
        i, j = site // L, site % L
        s_old = int(state[i, j])
        r1 = float(_xorshift_uniform(rng_state))
        dtheta = step_size * (2.0 * r1 - 1.0)
        if dtheta > half_step:
            s_new = (s_old + 1) % 6
        elif dtheta < -half_step:
            s_new = (s_old - 1) % 6
        else:
            _xorshift_next(rng_state)
            continue

        h_before = _independent_full_hamiltonian(CLOCK6_ALLOWED_ANGLES[state], J)
        state[i, j] = np.int8(s_new)
        h_after = _independent_full_hamiltonian(CLOCK6_ALLOWED_ANGLES[state], J)
        delta_h = h_after - h_before

        if delta_h < 0.0:
            accepted = True
        else:
            r2 = float(_xorshift_uniform(rng_state))
            accepted = r2 < math.exp(-delta_h / T)
        if not accepted:
            state[i, j] = np.int8(s_old)

    return state, _independent_full_hamiltonian(CLOCK6_ALLOWED_ANGLES[state], J)


class TestIndependentHamiltonianOracle:
    """Independent full-Hamiltonian transition oracle for all three sweep kernels.

    Unlike cross-kernel parity tests, this oracle computes delta_H = H_after - H_before
    from the full lattice Hamiltonian H = -J sum cos(theta_i - theta_j) and fails
    immediately if the Metropolis energy sign is inverted in any kernel.
    """

    def test_controlled_aligned_neighborhood_uphill_and_downhill(self):
        """4 aligned neighbors at 0, J=T=1: move 0->pi/3 costs +2; reverse costs -2."""
        L, J, T = 3, 1.0, 1.0
        aligned = np.zeros((L, L), dtype=np.float64)
        perturbed = aligned.copy()
        perturbed[1, 1] = math.pi / 3.0

        h_aligned = _independent_full_hamiltonian(aligned, J)
        h_perturbed = _independent_full_hamiltonian(perturbed, J)
        delta_up = h_perturbed - h_aligned
        delta_down = h_aligned - h_perturbed

        assert delta_up == pytest.approx(2.0, abs=1e-12)
        assert delta_down == pytest.approx(-2.0, abs=1e-12)
        assert math.exp(-delta_up / T) == pytest.approx(math.exp(-2.0), abs=1e-12)
        assert 0.10 < math.exp(-delta_up / T) < 0.50

        # Wraparound consistency: -pi and +pi have identical energy
        wrapped = aligned.copy()
        wrapped[1, 1] = -math.pi
        wrapped_pos = aligned.copy()
        wrapped_pos[1, 1] = math.pi
        assert _independent_full_hamiltonian(wrapped, J) == pytest.approx(
            _independent_full_hamiltonian(wrapped_pos, J), abs=1e-12
        )

    @pytest.mark.parametrize("J", [0.5, 1.0, 2.0])
    @pytest.mark.parametrize("T", [0.3, 1.0, 2.0])
    def test_xy_kernels_match_independent_hamiltonian_oracle(self, J: float, T: float):
        """_metropolis_sweep_core and _run_xy_sweeps match H_after - H_before replay."""
        L, seed = 3, 42
        rng = np.random.default_rng(seed)
        theta0 = rng.uniform(-math.pi, math.pi, size=(L, L)).astype(np.float64)

        theta_ref, h_ref = _replay_xy_oracle_sweep(theta0, L, T, J, seed, _STEP_SIZE)

        # 1. _metropolis_sweep_core
        theta_core = theta0.copy()
        e_core = _metropolis_sweep_core(
            theta_core, L, T, J, _make_rng_state(seed), _STEP_SIZE
        )
        np.testing.assert_allclose(theta_core, theta_ref, atol=1e-12, rtol=0.0)
        assert e_core == pytest.approx(h_ref / (L * L), abs=1e-12)

        # 2. _run_xy_sweeps (track_energy=True and False)
        for track in (True, False):
            theta_xy = theta0.copy()
            cos_t = np.cos(theta_xy)
            sin_t = np.sin(theta_xy)
            order = np.empty(L * L, dtype=np.int64)
            e0 = _total_energy(cos_t, sin_t, L, J) if track else 0.0
            e_out = np.empty(1 if track else 0, dtype=np.float64)
            e_final = _run_xy_sweeps(
                theta_xy, cos_t, sin_t, order, L, T, J, _make_rng_state(seed),
                _STEP_SIZE, 1, track, e0, e_out,
            )
            np.testing.assert_allclose(theta_xy, theta_ref, atol=1e-12, rtol=0.0)
            if track:
                assert e_final == pytest.approx(h_ref, abs=1e-12)
                assert e_out[0] == pytest.approx(h_ref / (L * L), abs=1e-12)

    @pytest.mark.parametrize("J", [0.5, 1.0, 2.0])
    @pytest.mark.parametrize("T", [0.3, 1.0, 2.0])
    def test_clock6_int_kernel_matches_independent_hamiltonian_oracle(
        self, J: float, T: float
    ):
        """_metropolis_sweep_clock6_int matches H_after - H_before replay."""
        L, seed = 3, 42
        rng = np.random.default_rng(seed)
        state0 = rng.integers(0, 6, size=(L, L), dtype=np.int8)

        state_ref, h_ref = _replay_clock6_oracle_sweep(
            state0, L, T, J, seed, _STEP_SIZE
        )

        for track in (True, False):
            state_prod = state0.copy()
            order = np.empty(L * L, dtype=np.int64)
            e0 = _total_energy_int(state_prod, L, J) if track else 0.0
            e_final = _metropolis_sweep_clock6_int(
                state_prod, L, T, J, _make_rng_state(seed), _STEP_SIZE,
                order, track, e0,
            )
            np.testing.assert_array_equal(state_prod, state_ref)
            if track:
                assert e_final == pytest.approx(h_ref, abs=1e-12)

    def test_clock6_exhaustive_15552_transitions_match_full_hamiltonian(self):
        """Exhaust all 6^4 neighborhoods x 6 old states x 2 adjacent moves (15,552 cases)."""
        from topostream.simulate._mc_common import _COS_TABLE

        J = 1.0
        n_total = 0
        n_ties = 0
        max_err = 0.0

        for n0 in range(6):
            for n1 in range(6):
                for n2 in range(6):
                    for n3 in range(6):
                        nbrs = (n0, n1, n2, n3)
                        for s_old in range(6):
                            for delta_s in (-1, +1):
                                s_new = (s_old + delta_s) % 6
                                n_total += 1
                                # Independent full-neighborhood delta_H = H_after - H_before
                                h_before = -J * sum(
                                    math.cos(
                                        CLOCK6_ALLOWED_ANGLES[s_old]
                                        - CLOCK6_ALLOWED_ANGLES[nk]
                                    )
                                    for nk in nbrs
                                )
                                h_after = -J * sum(
                                    math.cos(
                                        CLOCK6_ALLOWED_ANGLES[s_new]
                                        - CLOCK6_ALLOWED_ANGLES[nk]
                                    )
                                    for nk in nbrs
                                )
                                delta_h_ref = h_after - h_before
                                if abs(delta_h_ref) < 1e-10:
                                    n_ties += 1
                                # Kernel formula used in _metropolis_sweep_clock6_int
                                dE_kernel = sum(
                                    _COS_TABLE[s_new, nk] - _COS_TABLE[s_old, nk]
                                    for nk in nbrs
                                ) * (-J)
                                err = abs(dE_kernel - delta_h_ref)
                                if err > max_err:
                                    max_err = err

        assert n_total == 15552
        assert n_ties == 2376
        assert max_err < 1e-12

    def test_equilibrium_gate_passes_on_verified_samplers(self):
        """Shared verify_equilibrium_gate() passes on corrected kernels."""
        from topostream.simulate.equilibrium_gate import verify_equilibrium_gate

        gate = verify_equilibrium_gate()
        assert gate["passed"] is True
        assert gate["checks"]["single_site_hamiltonian_oracle"]["passed"] is True
        assert gate["checks"]["ferromagnetic_equilibrium_ordering"]["passed"] is True
        assert isinstance(gate["source_commit"], str) and len(gate["source_commit"]) > 0


