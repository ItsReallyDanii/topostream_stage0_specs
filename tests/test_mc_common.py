"""
tests/test_mc_common.py
=========================
Unit and regression tests for ``src/topostream/simulate/_mc_common.py`` and
the shared Monte Carlo unification across ``xy_numba.py``, ``clock6_numba.py``,
and ``metrics/clock.py``.

Covers:
  - Shared PRNG helpers (``_make_rng_state``, ``_xorshift_next``,
    ``_xorshift_uniform``, ``_xorshift_int``)
  - Normative angle wrapping (``_wrap``) and clock projection (``_project_clock6``)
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
    _EMPTY_ALLOWED,
    _STEP_SIZE,
    _angle_to_state,
    _angles_to_states,
    _check_thermalization,
    _make_rng_state,
    _metropolis_sweep_clock6_int,
    _metropolis_sweep_core,
    _project_clock6,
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
# 1. Normative angle wrapping & Clock6 projection
# ---------------------------------------------------------------------------

class TestWrapAndProjection:
    def test_wrap_is_jitted(self):
        assert isinstance(_wrap, numba.core.registry.CPUDispatcher)

    def test_project_clock6_is_jitted(self):
        assert isinstance(_project_clock6, numba.core.registry.CPUDispatcher)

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

    def test_project_clock6_snaps_to_nearest_allowed(self):
        for ang in CLOCK6_ALLOWED_ANGLES:
            # Perturb slightly and confirm it snaps back to the same state
            snapped = _project_clock6(_wrap(float(ang) + 0.1), CLOCK6_ALLOWED_ANGLES)
            assert snapped == float(ang)
            snapped_neg = _project_clock6(_wrap(float(ang) - 0.1), CLOCK6_ALLOWED_ANGLES)
            assert snapped_neg == float(ang)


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
                theta_core, L, T, J, rng_core, _STEP_SIZE, False, _EMPTY_ALLOWED
            )
            assert e_wrap == e_core
            np.testing.assert_array_equal(theta_wrap, theta_core)
            np.testing.assert_array_equal(rng_wrap, rng_core)

    def test_clock6_wrapper_matches_core_bit_for_bit(self):
        L, T, J, seed = 8, 0.9, 1.0, 42
        theta_wrap = init_config_clock6(L, seed)
        theta_core = theta_wrap.copy()
        rng_wrap = _make_rng_state(seed)
        rng_core = _make_rng_state(seed)

        for _ in range(10):
            e_wrap = _metropolis_sweep_clock6(
                theta_wrap, L, T, J, rng_wrap, _STEP_SIZE, _ALLOWED_ANGLES
            )
            e_core = _metropolis_sweep_core(
                theta_core, L, T, J, rng_core, _STEP_SIZE, True, _ALLOWED_ANGLES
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
    """Verify all 15 @numba.njit kernels enable disk caching and serialize cleanly."""

    def test_all_15_kernels_enable_disk_cache(self):
        from numba.core.caching import FunctionCache
        from topostream.metrics.helicity import _helicity_single_numba

        kernels = [
            _wrap,
            _xorshift_next,
            _xorshift_uniform,
            _xorshift_int,
            _project_clock6,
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
        assert len(kernels) == 15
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

