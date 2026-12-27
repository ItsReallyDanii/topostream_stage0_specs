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
        assert any(
            "Too few measurement sweeps" in rec.message for rec in caplog.records
        )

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
        assert any(
            "Thermalization check FAILED" in rec.message for rec in caplog.records
        )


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
            "assert 'topostream.simulate' not in sys.modules, "
            "'simulate imported by metrics.clock'; "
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
        assert isinstance(
            _metropolis_sweep_clock6_int, numba.core.registry.CPUDispatcher
        )

    def test_xy_wrapper_matches_core_bit_for_bit(self):
        L, T, J, seed = 8, 0.9, 1.0, 42
        theta_wrap = init_config(L, seed)
        theta_core = theta_wrap.copy()
        rng_wrap = _make_rng_state(seed)
        rng_core = _make_rng_state(seed)

        for _ in range(10):
            e_wrap = _metropolis_sweep(theta_wrap, L, T, J, rng_wrap, _STEP_SIZE)
            e_core = _metropolis_sweep_core(theta_core, L, T, J, rng_core, _STEP_SIZE)
            assert e_wrap == e_core
            np.testing.assert_array_equal(theta_wrap, theta_core)
            np.testing.assert_array_equal(rng_wrap, rng_core)

    @pytest.mark.parametrize("seed", [42, 43])
    @pytest.mark.parametrize("T", [0.6, 1.2])
    def test_run_xy_bit_for_bit_matches_direct_wrapper_loop(self, seed: int, T: float):
        L, J, N_equil, N_meas, N_thin = 8, 1.0, 15, 40, 10
        res = run_xy(
            L=L, T=T, J=J, N_equil=N_equil, N_meas=N_meas, N_thin=N_thin, seed=seed
        )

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
        for c_got, c_exp in zip(res["configs"], expected_configs, strict=True):
            np.testing.assert_allclose(c_got, c_exp, atol=1e-12, rtol=0.0)
        np.testing.assert_allclose(
            res["energy_per_spin"], expected_energy, atol=1e-12, rtol=0.0
        )
        assert res["provenance"]["model"] == "XY"
        assert res["provenance"]["schema_version"] == "1.1.0"

        # Repeated run must be bit-for-bit identical (configs, energies, helicity)
        res2 = run_xy(
            L=L, T=T, J=J, N_equil=N_equil, N_meas=N_meas, N_thin=N_thin, seed=seed
        )
        for c1, c2 in zip(res["configs"], res2["configs"], strict=True):
            np.testing.assert_array_equal(c1, c2)
        np.testing.assert_array_equal(res["energy_per_spin"], res2["energy_per_spin"])
        assert res["helicity"] == res2["helicity"]
        assert res["helicity_err"] == res2["helicity_err"]

    @pytest.mark.parametrize("seed", [42, 43])
    @pytest.mark.parametrize("T", [0.6, 1.2])
    def test_run_clock6_bit_for_bit_matches_direct_wrapper_loop(
        self, seed: int, T: float
    ):
        L, J, N_equil, N_meas, N_thin = 8, 1.0, 15, 40, 10
        res = run_clock6(
            L=L, T=T, J=J, N_equil=N_equil, N_meas=N_meas, N_thin=N_thin, seed=seed
        )

        # Reproduce via explicit _metropolis_sweep_clock6 calls
        theta = init_config_clock6(L, seed)
        rng_state = _make_rng_state(seed)
        for _ in range(N_equil):
            _metropolis_sweep_clock6(
                theta, L, T, J, rng_state, _STEP_SIZE, _ALLOWED_ANGLES
            )
        expected_configs: list[np.ndarray] = []
        expected_energy: list[float] = []
        for idx in range(N_meas):
            e = _metropolis_sweep_clock6(
                theta, L, T, J, rng_state, _STEP_SIZE, _ALLOWED_ANGLES
            )
            expected_energy.append(e)
            if idx % N_thin == 0:
                expected_configs.append(theta.copy())

        assert len(res["configs"]) == len(expected_configs)
        for c_got, c_exp in zip(res["configs"], expected_configs, strict=True):
            np.testing.assert_array_equal(c_got, c_exp)
        np.testing.assert_allclose(
            res["energy_per_spin"], expected_energy, atol=1e-12, rtol=0.0
        )
        assert res["provenance"]["model"] == "clock6"
        assert res["provenance"]["schema_version"] == "1.1.0"

        # Repeated run must be bit-for-bit identical (configs, energies, helicity)
        res2 = run_clock6(
            L=L, T=T, J=J, N_equil=N_equil, N_meas=N_meas, N_thin=N_thin, seed=seed
        )
        for c1, c2 in zip(res["configs"], res2["configs"], strict=True):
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
            "from topostream.simulate.xy_numba import (\n"
            "    run_xy, metropolis_sweep, init_config, _metropolis_sweep,\n"
            ")\n"
            "from topostream.simulate.clock6_numba import (\n"
            "    run_clock6, metropolis_sweep_clock6,\n"
            "    init_config_clock6, _metropolis_sweep_clock6,\n"
            ")\n"
            "from topostream.simulate import _mc_common\n"
            "from topostream.metrics import helicity\n"
            "r_xy = run_xy(L=8, T=0.9, J=1.0, N_equil=2, N_meas=4, N_thin=2, seed=42)\n"
            "r_c6 = run_clock6(\n"
            "    L=8, T=0.9, J=1.0, N_equil=2, N_meas=4, N_thin=2, seed=42\n"
            ")\n"
            "_, e_xy = metropolis_sweep(init_config(8, 42), 0.9, 1.0, 42)\n"
            "_, e_c6 = metropolis_sweep_clock6(\n"
            "    init_config_clock6(8, 42), 0.9, 1.0, 42\n"
            ")\n"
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
        cold = subprocess.check_output(
            [sys.executable, "-c", probe], env=env, text=True
        ).strip()
        warm = subprocess.check_output(
            [sys.executable, "-c", probe], env=env, text=True
        ).strip()

        c_xy, c_c6, c_exy, c_ec6, c_hits, _c_misses = cold.split("|")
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
                "r_xy = run_xy(\n"
                "    L=8, T=0.9, J=1.0, N_equil=2, N_meas=4, N_thin=2, seed=42\n"
                ")\n"
                "r_c6 = run_clock6(\n"
                "    L=8, T=0.9, J=1.0, N_equil=2, N_meas=4, N_thin=2, seed=42\n"
                ")\n"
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
            ref_c6 = run_clock6(
                L=8, T=0.9, J=1.0, N_equil=2, N_meas=4, N_thin=2, seed=42
            )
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
    """Replay one Clock6 sweep with independent H_after - H_before oracle."""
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
                theta_xy,
                cos_t,
                sin_t,
                order,
                L,
                T,
                J,
                _make_rng_state(seed),
                _STEP_SIZE,
                1,
                track,
                e0,
                e_out,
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
                state_prod,
                L,
                T,
                J,
                _make_rng_state(seed),
                _STEP_SIZE,
                order,
                track,
                e0,
            )
            np.testing.assert_array_equal(state_prod, state_ref)
            if track:
                assert e_final == pytest.approx(h_ref, abs=1e-12)

    def test_clock6_exhaustive_15552_transitions_match_full_hamiltonian(self):
        """Exhaust all 6^4 neighborhoods x 6 states x 2 moves (15,552 cases)."""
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
                                # Independent neighborhood dH = H_after - H_before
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


# ---------------------------------------------------------------------------
# 8. Metropolis energy sign, single-site transitions & incremental tracking
# ---------------------------------------------------------------------------


def _full_hamiltonian(theta: np.ndarray, J: float = 1.0) -> float:
    """Independent slow reference: H = -J sum_{right, down} cos(theta_i - theta_j)."""
    e_h = np.cos(theta - np.roll(theta, -1, axis=1))
    e_v = np.cos(theta - np.roll(theta, -1, axis=0))
    return float(-J * np.sum(e_h + e_v))


def _first_site_rng_draws(L: int, seed: int) -> tuple[int, float, float]:
    """Return (first_site_index, r1, r2) consumed for the first visited site."""
    rng = _make_rng_state(seed)
    n_sites = L * L
    order = np.arange(n_sites, dtype=np.int64)
    for k in range(n_sites - 1, 0, -1):
        j_idx = _xorshift_int(rng, k + 1)
        order[k], order[j_idx] = order[j_idx], order[k]
    site0 = int(order[0])
    r1 = _xorshift_uniform(rng)
    r2 = _xorshift_uniform(rng)
    return site0, r1, r2


def _find_seed_first_site(
    L: int,
    target_site: int,
    r1_range: tuple[float, float],
    r2_range: tuple[float, float],
) -> tuple[int, float, float]:
    """Find a seed where `target_site` is visited first with given r1, r2."""
    for seed in range(1, 500_000):
        site0, r1, r2 = _first_site_rng_draws(L, seed)
        if (
            site0 == target_site
            and r1_range[0] <= r1 <= r1_range[1]
            and r2_range[0] <= r2 <= r2_range[1]
        ):
            return seed, r1, r2
    raise AssertionError("Failed to find matching seed")


class TestMetropolisEnergySignAndAcceptance:
    """Deterministic regression tests for dE = H_new - H_old across all 3 kernels."""

    def test_clock6_single_site_uphill_downhill_tie_and_wraparound(self):
        """Verify uphill/downhill/tie/wraparound on _metropolis_sweep_clock6_int."""
        L, J, T = 3, 1.0, 1.0
        order = np.empty(L * L, dtype=np.int64)

        # Site (1, 1) is index 4 on a 3x3 lattice.
        # Because Fisher-Yates visits each site once, site (1, 1) sees the exact
        # initial neighbors when visited first and is never modified again.
        # r1 in [0.80, 0.95] -> dtheta_prop > pi/6 -> +1 step ((s_old + 1) % 6).
        # r1 in [0.05, 0.20] -> dtheta_prop < -pi/6 -> -1 step ((s_old - 1) % 6).
        # At J=T=1, 4 aligned neighbors (0) and s_old=0 -> s_new=1 has
        # dE = +2.0, exp(-2) ≈ 0.1353.
        seed_up_acc, _, _ = _find_seed_first_site(L, 4, (0.80, 0.95), (0.01, 0.10))
        seed_up_rej, _, _ = _find_seed_first_site(L, 4, (0.80, 0.95), (0.40, 0.60))
        seed_down, _, _ = _find_seed_first_site(L, 4, (0.05, 0.20), (0.80, 0.99))

        # 1) Uphill accept (dE = +2.0, r2 < exp(-2))
        st = np.zeros((L, L), dtype=np.int8)
        en = _total_energy_int(st, L, J)
        en = _metropolis_sweep_clock6_int(
            st, L, T, J, _make_rng_state(seed_up_acc), _STEP_SIZE, order, True, en
        )
        assert int(st[1, 1]) == 1
        assert abs(en - _total_energy_int(st, L, J)) < 1e-12

        # 2) Uphill reject (dE = +2.0, r2 > exp(-2))
        st = np.zeros((L, L), dtype=np.int8)
        en = _total_energy_int(st, L, J)
        en = _metropolis_sweep_clock6_int(
            st, L, T, J, _make_rng_state(seed_up_rej), _STEP_SIZE, order, True, en
        )
        assert int(st[1, 1]) == 0
        assert abs(en - _total_energy_int(st, L, J)) < 1e-12

        # 3) Downhill accept (s_old=1 -> s_new=0, dE = -2.0; accept even if r2 > 0.8)
        st = np.zeros((L, L), dtype=np.int8)
        st[1, 1] = 1
        en = _total_energy_int(st, L, J)
        en = _metropolis_sweep_clock6_int(
            st, L, T, J, _make_rng_state(seed_down), _STEP_SIZE, order, True, en
        )
        assert int(st[1, 1]) == 0
        assert abs(en - _total_energy_int(st, L, J)) < 1e-12

        # 4) Tie (dE = 0.0): two neighbors at 0 and two at pi (state 3) -> zero field
        st = np.zeros((L, L), dtype=np.int8)
        st[0, 1] = 0
        st[2, 1] = 0
        st[1, 0] = 3
        st[1, 2] = 3
        st[1, 1] = 0
        en = _total_energy_int(st, L, J)
        en = _metropolis_sweep_clock6_int(
            st, L, T, J, _make_rng_state(seed_up_rej), _STEP_SIZE, order, True, en
        )
        assert int(st[1, 1]) == 1
        assert abs(en - _total_energy_int(st, L, J)) < 1e-12

        # 5) +/-pi wraparound: neighbors all at state 3 (pi),
        # s_old=4 (-2pi/3) -> s_new=3 (pi) is downhill (dE=-2)
        st = np.full((L, L), 3, dtype=np.int8)
        st[1, 1] = 4
        en = _total_energy_int(st, L, J)
        en = _metropolis_sweep_clock6_int(
            st, L, T, J, _make_rng_state(seed_down), _STEP_SIZE, order, True, en
        )
        assert int(st[1, 1]) == 3
        assert abs(en - _total_energy_int(st, L, J)) < 1e-12

    def test_xy_single_site_uphill_downhill_tie_and_wraparound(self):
        """Verify uphill/downhill/tie/+/-pi wraparound on both XY kernels."""
        L, J, T = 3, 1.0, 1.0
        order = np.empty(L * L, dtype=np.int64)
        energies_out = np.empty(1, dtype=np.float64)

        # r1 in [0.95, 1.0] -> dtheta_prop in [0.9 * pi/3, pi/3] ≈ [0.942, 1.047]
        # From 4 aligned neighbors at 0 and theta_old=0:
        #   dE = 4 * (1 - cos(dtheta_prop)) in [1.65, 2.0],
        #   so exp(-dE/T) in [0.135, 0.192].
        seed_up_acc, r1_acc, _ = _find_seed_first_site(L, 4, (0.95, 1.0), (0.01, 0.10))
        seed_up_rej, _, _ = _find_seed_first_site(L, 4, (0.95, 1.0), (0.40, 0.60))
        # Negative step for downhill from theta_old = +pi/3 toward 0
        seed_down, r1_down, _ = _find_seed_first_site(L, 4, (0.0, 0.05), (0.80, 0.99))

        def run_both_xy(
            theta_init: np.ndarray, seed: int, *, check_full_lattice: bool = True
        ) -> tuple[float, float]:
            t_core = theta_init.copy()
            _metropolis_sweep_core(t_core, L, T, J, _make_rng_state(seed), _STEP_SIZE)

            t_fast = theta_init.copy()
            cos_t = np.cos(t_fast)
            sin_t = np.sin(t_fast)
            e0 = _total_energy(cos_t, sin_t, L, J)
            e1 = _run_xy_sweeps(
                t_fast,
                cos_t,
                sin_t,
                order,
                L,
                T,
                J,
                _make_rng_state(seed),
                _STEP_SIZE,
                1,
                True,
                e0,
                energies_out,
            )
            if check_full_lattice:
                np.testing.assert_allclose(t_fast, t_core, atol=1e-12, rtol=0.0)
            else:
                assert float(t_fast[1, 1]) == pytest.approx(
                    float(t_core[1, 1]), abs=1e-12
                )
            assert abs(e1 - _full_hamiltonian(t_fast, J=J)) < 1e-12
            assert abs(energies_out[0] - e1 / (L * L)) < 1e-12
            return float(t_core[1, 1]), float(t_fast[1, 1])

        # 1) Uphill accept
        expected_acc = _wrap(_STEP_SIZE * (2.0 * r1_acc - 1.0))
        got_core, _ = run_both_xy(np.zeros((L, L), dtype=np.float64), seed_up_acc)
        assert got_core == pytest.approx(expected_acc, abs=1e-12)

        # 2) Uphill reject
        got_core, _ = run_both_xy(np.zeros((L, L), dtype=np.float64), seed_up_rej)
        assert got_core == pytest.approx(0.0, abs=1e-12)

        # 3) Downhill accept (from +pi/3 toward 0 with r2 > 0.8)
        t_down = np.zeros((L, L), dtype=np.float64)
        t_down[1, 1] = math.pi / 3.0
        expected_down = _wrap(math.pi / 3.0 + _STEP_SIZE * (2.0 * r1_down - 1.0))
        got_core, _ = run_both_xy(t_down, seed_down)
        assert got_core == pytest.approx(expected_down, abs=1e-12)

        # 4) Tie (dE == 0): two neighbors at 0, two at pi (zero net field).
        # Note: sin(pi) ≈ 1.22e-16 can cause +/-1e-16 tie-branching differences on
        # subsequent RNG draws between trig formulations; verify (1, 1) and energy.
        t_tie = np.zeros((L, L), dtype=np.float64)
        t_tie[1, 0] = math.pi
        t_tie[1, 2] = math.pi
        expected_tie = _wrap(
            _STEP_SIZE * (2.0 * _first_site_rng_draws(L, seed_up_rej)[1] - 1.0)
        )
        got_core, _ = run_both_xy(t_tie, seed_up_rej, check_full_lattice=False)
        assert got_core == pytest.approx(expected_tie, abs=1e-12)

        # 5) +/-pi wraparound: neighbors all at pi, center at pi - 0.5,
        # positive step crosses +pi -> (-pi, pi]
        t_wrap = np.full((L, L), math.pi, dtype=np.float64)
        t_wrap[1, 1] = math.pi - 0.5
        # Move by +dtheta ≈ +1.0 -> wraps to -(pi - 0.5) ≈ -2.64.
        # Choose 0.8 so new = wrap(pi - 0.8 + ~1.0) ≈ -pi + 0.2;
        # distance to pi is 0.2 < 0.8 -> strictly downhill!
        t_wrap[1, 1] = math.pi - 0.8
        expected_wrap = _wrap((math.pi - 0.8) + _STEP_SIZE * (2.0 * r1_acc - 1.0))
        assert expected_wrap < 0.0  # confirms branch-cut crossing from +pi to -pi side
        got_core, _ = run_both_xy(t_wrap, seed_up_acc)
        assert got_core == pytest.approx(expected_wrap, abs=1e-12)

    @pytest.mark.parametrize("J,T", [(1.0, 0.7), (1.0, 1.8), (1.5, 1.0)])
    def test_full_sweep_replay_matches_independent_hamiltonian_reference(
        self, J: float, T: float
    ):
        """RNG-stream replay of all 3 kernels matches slow full-Hamiltonian ref."""
        L = 4
        n_sites = L * L

        # --- Continuous XY (non-clock angles) ---
        rng_init = np.random.default_rng(123)
        theta_init = rng_init.uniform(-math.pi, math.pi, size=(L, L)).astype(np.float64)

        theta_ref = theta_init.copy()
        rng_ref = _make_rng_state(42)
        for _ in range(3):
            order_ref = np.arange(n_sites, dtype=np.int64)
            for k in range(n_sites - 1, 0, -1):
                j_idx = _xorshift_int(rng_ref, k + 1)
                order_ref[k], order_ref[j_idx] = order_ref[j_idx], order_ref[k]
            for site in order_ref:
                i, j = divmod(int(site), L)
                r1 = _xorshift_uniform(rng_ref)
                theta_new = _wrap(theta_ref[i, j] + _STEP_SIZE * (2.0 * r1 - 1.0))
                h_before = _full_hamiltonian(theta_ref, J=J)
                theta_prop = theta_ref.copy()
                theta_prop[i, j] = theta_new
                h_after = _full_hamiltonian(theta_prop, J=J)
                dH = h_after - h_before
                if dH < 0.0:
                    theta_ref[i, j] = theta_new
                else:
                    r2 = _xorshift_uniform(rng_ref)
                    if r2 < math.exp(-dH / T):
                        theta_ref[i, j] = theta_new

        theta_core = theta_init.copy()
        rng_core = _make_rng_state(42)
        for _ in range(3):
            e_core = _metropolis_sweep_core(theta_core, L, T, J, rng_core, _STEP_SIZE)

        theta_fast = theta_init.copy()
        cos_t = np.cos(theta_fast)
        sin_t = np.sin(theta_fast)
        order_buf = np.empty(n_sites, dtype=np.int64)
        energies_out = np.empty(3, dtype=np.float64)
        e0 = _total_energy(cos_t, sin_t, L, J)
        e_fast_tot = _run_xy_sweeps(
            theta_fast,
            cos_t,
            sin_t,
            order_buf,
            L,
            T,
            J,
            _make_rng_state(42),
            _STEP_SIZE,
            3,
            True,
            e0,
            energies_out,
        )

        np.testing.assert_allclose(theta_core, theta_ref, atol=1e-12, rtol=0.0)
        np.testing.assert_allclose(theta_fast, theta_ref, atol=1e-12, rtol=0.0)
        assert abs(e_core - _full_hamiltonian(theta_ref, J=J) / n_sites) < 1e-12
        assert abs(e_fast_tot - _full_hamiltonian(theta_ref, J=J)) < 1e-12
        assert (
            abs(energies_out[-1] - _full_hamiltonian(theta_ref, J=J) / n_sites) < 1e-12
        )

        # --- Discrete Clock6 ---
        # Verify single-site decisions against _full_hamiltonian across diverse
        # neighborhoods (both ties and non-ties) and verify 50-sweep incremental
        # energy tracking before any periodic resync.
        L3 = 3
        order3 = np.empty(L3 * L3, dtype=np.int64)
        seed_p_lo, _, r2_p_lo = _find_seed_first_site(L3, 4, (0.80, 0.95), (0.05, 0.15))
        seed_p_hi, _, r2_p_hi = _find_seed_first_site(L3, 4, (0.80, 0.95), (0.45, 0.55))
        seed_m_lo, _, r2_m_lo = _find_seed_first_site(L3, 4, (0.05, 0.20), (0.05, 0.15))
        seed_m_hi, _, r2_m_hi = _find_seed_first_site(L3, 4, (0.05, 0.20), (0.45, 0.55))

        for _ in range(50):
            base = rng_init.integers(0, 6, size=(L3, L3)).astype(np.int8)
            s_old = int(base[1, 1])
            for shift, (s_lo, r2_lo), (s_hi, r2_hi) in (
                (+1, (seed_p_lo, r2_p_lo), (seed_p_hi, r2_p_hi)),
                (-1, (seed_m_lo, r2_m_lo), (seed_m_hi, r2_m_hi)),
            ):
                s_new = (s_old + shift) % 6
                h_before = _full_hamiltonian(CLOCK6_ALLOWED_ANGLES[base], J=J)
                prop = base.copy()
                prop[1, 1] = np.int8(s_new)
                h_after = _full_hamiltonian(CLOCK6_ALLOWED_ANGLES[prop], J=J)
                dH = h_after - h_before
                for seed_case, r2_case in ((s_lo, r2_lo), (s_hi, r2_hi)):
                    st = base.copy()
                    en_s = _total_energy_int(st, L3, J)
                    en_s = _metropolis_sweep_clock6_int(
                        st,
                        L3,
                        T,
                        J,
                        _make_rng_state(seed_case),
                        _STEP_SIZE,
                        order3,
                        True,
                        en_s,
                    )
                    got_acc = int(st[1, 1]) == s_new
                    exp_acc = True if dH <= 1e-12 else (r2_case < math.exp(-dH / T))
                    assert got_acc == exp_acc
                    assert (
                        abs(en_s - _full_hamiltonian(CLOCK6_ALLOWED_ANGLES[st], J=J))
                        < 1e-12
                    )

        state_kern = rng_init.integers(0, 6, size=(L, L)).astype(np.int8)
        rng_c6 = _make_rng_state(42)
        en_c6 = _total_energy_int(state_kern, L, J)
        for _ in range(50):
            en_c6 = _metropolis_sweep_clock6_int(
                state_kern, L, T, J, rng_c6, _STEP_SIZE, order_buf, True, en_c6
            )
            assert (
                abs(en_c6 - _full_hamiltonian(CLOCK6_ALLOWED_ANGLES[state_kern], J=J))
                < 1e-12
            )
