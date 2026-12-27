"""
src/topostream/simulate/equilibrium_gate.py
=============================================
Fast, independent physics equilibrium verification gate for TopoStream spin
samplers (XY and q=6 Clock).

Used to gate golden benchmark regeneration (``run_benchmark.py --regenerate``)
and downstream token benchmark consumption (``scripts/run_token_benchmark.py``)
so that an inverted Metropolis energy sign or broken equilibrium ordering can
never silently overwrite golden artifacts or contaminate downstream outputs.
"""

from __future__ import annotations

import logging
import math
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

from topostream.extract.vortices import extract_vortices
from topostream.metrics.clock import CLOCK6_ALLOWED_ANGLES
from topostream.simulate._mc_common import (
    _STEP_SIZE,
    _make_rng_state,
    _metropolis_sweep_clock6_int,
    _metropolis_sweep_core,
    _run_xy_sweeps,
    _total_energy,
    _total_energy_int,
    _wrap,
    _xorshift_int,
    _xorshift_next,
    _xorshift_uniform,
)
from topostream.simulate.clock6_numba import run_clock6
from topostream.simulate.xy_numba import run_xy

logger = logging.getLogger(__name__)


def get_repo_commit(repo_root: Path | None = None) -> str:
    """Return current git HEAD commit SHA, or ``'unknown'`` if unavailable."""
    cwd = repo_root if repo_root is not None else Path(__file__).resolve().parents[3]
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(cwd),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "unknown"
    except (subprocess.SubprocessError, OSError):
        return "unknown"


def _full_hamiltonian(theta: np.ndarray, J: float = 1.0) -> float:
    """Independent full-lattice Hamiltonian H = -J sum_{right,down} cos(dtheta)."""
    L = theta.shape[0]
    total = 0.0
    for i in range(L):
        ip = (i + 1) % L
        for j in range(L):
            jp = (j + 1) % L
            total -= J * math.cos(float(theta[i, j]) - float(theta[i, jp]))
            total -= J * math.cos(float(theta[i, j]) - float(theta[ip, j]))
    return total


def _check_single_site_transition_oracle() -> dict[str, Any]:
    """Verify all 3 production kernels against an independent H_after - H_before."""
    L, T, J = 3, 1.0, 1.0
    seed = 42
    rng = np.random.default_rng(seed)
    theta0 = rng.uniform(-math.pi, math.pi, size=(L, L)).astype(np.float64)

    # Independent reference replay for continuous XY
    theta_ref = theta0.copy()
    rng_ref = _make_rng_state(seed)
    n_sites = L * L
    order = np.arange(n_sites, dtype=np.int64)
    for k in range(n_sites - 1, 0, -1):
        j_idx = int(_xorshift_int(rng_ref, k + 1))
        order[k], order[j_idx] = order[j_idx], order[k]

    for idx in range(n_sites):
        site = int(order[idx])
        i, j = site // L, site % L
        theta_old = float(theta_ref[i, j])
        r1 = float(_xorshift_uniform(rng_ref))
        dtheta = _STEP_SIZE * (2.0 * r1 - 1.0)
        theta_new = float(_wrap(theta_old + dtheta))
        h_before = _full_hamiltonian(theta_ref, J)
        theta_ref[i, j] = theta_new
        h_after = _full_hamiltonian(theta_ref, J)
        delta_h = h_after - h_before
        if delta_h < 0.0:
            accepted = True
        else:
            r2 = float(_xorshift_uniform(rng_ref))
            accepted = r2 < math.exp(-delta_h / T)
        if not accepted:
            theta_ref[i, j] = theta_old

    # Production _metropolis_sweep_core
    theta_core = theta0.copy()
    _metropolis_sweep_core(theta_core, L, T, J, _make_rng_state(seed), _STEP_SIZE)
    core_max_diff = float(np.max(np.abs(theta_core - theta_ref)))

    # Production _run_xy_sweeps
    theta_xy = theta0.copy()
    cos_t = np.cos(theta_xy)
    sin_t = np.sin(theta_xy)
    order_buf = np.empty(n_sites, dtype=np.int64)
    e0 = _total_energy(cos_t, sin_t, L, J)
    e_out = np.empty(1, dtype=np.float64)
    e1 = _run_xy_sweeps(
        theta_xy,
        cos_t,
        sin_t,
        order_buf,
        L,
        T,
        J,
        _make_rng_state(seed),
        _STEP_SIZE,
        1,
        True,
        e0,
        e_out,
    )
    xy_max_diff = float(np.max(np.abs(theta_xy - theta_ref)))
    xy_e_err = abs(e1 - _full_hamiltonian(theta_ref, J))

    # Independent reference replay for discrete clock6
    state0 = rng.integers(0, 6, size=(L, L), dtype=np.int8)
    state_ref = state0.copy()
    rng_c6_ref = _make_rng_state(seed)
    order_c6 = np.arange(n_sites, dtype=np.int64)
    for k in range(n_sites - 1, 0, -1):
        j_idx = int(_xorshift_int(rng_c6_ref, k + 1))
        order_c6[k], order_c6[j_idx] = order_c6[j_idx], order_c6[k]

    half_step = math.pi / 6.0
    for idx in range(n_sites):
        site = int(order_c6[idx])
        i, j = site // L, site % L
        s_old = int(state_ref[i, j])
        r1 = float(_xorshift_uniform(rng_c6_ref))
        dtheta = _STEP_SIZE * (2.0 * r1 - 1.0)
        if dtheta > half_step:
            s_new = (s_old + 1) % 6
        elif dtheta < -half_step:
            s_new = (s_old - 1) % 6
        else:
            _xorshift_next(rng_c6_ref)
            continue
        h_before = _full_hamiltonian(CLOCK6_ALLOWED_ANGLES[state_ref], J)
        state_ref[i, j] = np.int8(s_new)
        h_after = _full_hamiltonian(CLOCK6_ALLOWED_ANGLES[state_ref], J)
        delta_h = h_after - h_before
        if delta_h < 0.0:
            accepted = True
        else:
            r2 = float(_xorshift_uniform(rng_c6_ref))
            accepted = r2 < math.exp(-delta_h / T)
        if not accepted:
            state_ref[i, j] = np.int8(s_old)

    state_prod = state0.copy()
    e_c6_0 = _total_energy_int(state_prod, L, J)
    e_c6_1 = _metropolis_sweep_clock6_int(
        state_prod,
        L,
        T,
        J,
        _make_rng_state(seed),
        _STEP_SIZE,
        np.empty(n_sites, dtype=np.int64),
        True,
        e_c6_0,
    )
    c6_mismatches = int(np.sum(state_prod != state_ref))
    c6_e_err = abs(e_c6_1 - _full_hamiltonian(CLOCK6_ALLOWED_ANGLES[state_ref], J))

    passed = (
        core_max_diff < 1e-12
        and xy_max_diff < 1e-12
        and xy_e_err < 1e-12
        and c6_mismatches == 0
        and c6_e_err < 1e-12
    )
    return {
        "passed": passed,
        "core_max_diff": core_max_diff,
        "xy_max_diff": xy_max_diff,
        "xy_energy_err": xy_e_err,
        "clock6_state_mismatches": c6_mismatches,
        "clock6_energy_err": c6_e_err,
    }


def _check_ferromagnetic_equilibrium() -> dict[str, Any]:
    """Verify ferromagnetic low-T helicity > 0, negative E, and rho(2.0) > rho(0.3)."""
    xy_lo = run_xy(L=8, T=0.3, J=1.0, N_equil=300, N_meas=300, N_thin=50, seed=42)
    xy_hi = run_xy(L=8, T=2.0, J=1.0, N_equil=300, N_meas=300, N_thin=50, seed=42)
    c6_lo = run_clock6(L=8, T=0.3, J=1.0, N_equil=300, N_meas=300, N_thin=50, seed=42)
    c6_hi = run_clock6(L=8, T=2.0, J=1.0, N_equil=300, N_meas=300, N_thin=50, seed=42)

    prov_xy_lo = {
        "model": "XY",
        "L": 8,
        "T": 0.3,
        "seed": 42,
        "sweep_index": 0,
        "schema_version": "1.1.0",
    }
    prov_xy_hi = {
        "model": "XY",
        "L": 8,
        "T": 2.0,
        "seed": 42,
        "sweep_index": 0,
        "schema_version": "1.1.0",
    }
    prov_c6_lo = {
        "model": "clock6",
        "L": 8,
        "T": 0.3,
        "seed": 42,
        "sweep_index": 0,
        "schema_version": "1.1.0",
    }
    prov_c6_hi = {
        "model": "clock6",
        "L": 8,
        "T": 2.0,
        "seed": 42,
        "sweep_index": 0,
        "schema_version": "1.1.0",
    }

    xy_rho_lo = len(extract_vortices(xy_lo["configs"][-1], prov_xy_lo)) / 64.0
    xy_rho_hi = len(extract_vortices(xy_hi["configs"][-1], prov_xy_hi)) / 64.0
    c6_rho_lo = len(extract_vortices(c6_lo["configs"][-1], prov_c6_lo)) / 64.0
    c6_rho_hi = len(extract_vortices(c6_hi["configs"][-1], prov_c6_hi)) / 64.0

    xy_e_lo = float(np.mean(xy_lo["energy_per_spin"]))
    c6_e_lo = float(np.mean(c6_lo["energy_per_spin"]))

    passed = (
        xy_lo["helicity"] > 0.0
        and c6_lo["helicity"] > 0.0
        and xy_e_lo < -1.0
        and c6_e_lo < -1.0
        and xy_rho_hi > xy_rho_lo
        and c6_rho_hi > c6_rho_lo
    )
    return {
        "passed": passed,
        "xy_helicity_T0.3": float(xy_lo["helicity"]),
        "clock6_helicity_T0.3": float(c6_lo["helicity"]),
        "xy_energy_T0.3": xy_e_lo,
        "clock6_energy_T0.3": c6_e_lo,
        "xy_rho_T0.3": xy_rho_lo,
        "xy_rho_T2.0": xy_rho_hi,
        "clock6_rho_T0.3": c6_rho_lo,
        "clock6_rho_T2.0": c6_rho_hi,
    }


def verify_equilibrium_gate(repo_root: Path | None = None) -> dict[str, Any]:
    """Run all equilibrium gate checks and return a structured report.

    Returns
    -------
    dict with keys:
        passed        : bool — True iff all checks passed.
        source_commit : str  — current git HEAD commit SHA.
        checks        : dict[str, dict] — per-check metrics and pass/fail status.
    """
    transition = _check_single_site_transition_oracle()
    equilibrium = _check_ferromagnetic_equilibrium()
    checks = {
        "single_site_hamiltonian_oracle": transition,
        "ferromagnetic_equilibrium_ordering": equilibrium,
    }
    passed = all(c["passed"] for c in checks.values())
    if not passed:
        logger.error("Equilibrium verification gate FAILED: %s", checks)
    else:
        logger.info("Equilibrium verification gate PASSED.")
    return {
        "passed": passed,
        "source_commit": get_repo_commit(repo_root),
        "checks": checks,
    }
