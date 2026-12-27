"""
src/topostream/simulate/_mc_common.py
=======================================
Shared Numba-jitted helpers, Metropolis sweep core, and Monte Carlo run driver
used by both the 2-D XY simulator (``xy_numba.py``) and the 2-D q=6 Clock
simulator (``clock6_numba.py``).

Spec refs:   SPEC_ALGORITHMS.md §3-4, SPEC_FORMULAE.md §1 & §4,
             SPEC_UQ.md §4-5, agents/00_repo_rules.md.

CPU rule (agents/00_repo_rules.md):
    All per-site inner loops are @numba.njit.  No pure-Python per-spin loops
    exist in this module.

Determinism:
    With a fixed seed, RNG draw order and floating-point operation order are
    strictly deterministic.
"""

from __future__ import annotations

import logging
import math
from typing import Any, Callable

import numba
import numpy as np

from topostream.metrics.helicity import compute_helicity_ensemble

logger = logging.getLogger(__name__)

# Step size per SPEC_ALGORITHMS §3
_STEP_SIZE: float = math.pi / 3.0

# Empty float64 sentinel array passed to _metropolis_sweep_core when
# project_clock=False so Numba compiles a uniform array(float64, 1d, C) signature.
_EMPTY_ALLOWED: np.ndarray = np.empty(0, dtype=np.float64)


# ===================================================================
# Numba-jitted angle wrapping & Xorshift64 PRNG
# ===================================================================

@numba.njit
def _wrap(dtheta: float) -> float:
    """Normative angle wrap: arctan2(sin(Δθ), cos(Δθ)) — SPEC_FORMULAE §1."""
    return math.atan2(math.sin(dtheta), math.cos(dtheta))


@numba.njit
def _xorshift_next(state: np.ndarray) -> np.uint64:
    """Advance xorshift64 state and return raw 64-bit value."""
    x = state[0]
    x ^= x << np.uint64(13)
    x ^= x >> np.uint64(7)
    x ^= x << np.uint64(17)
    state[0] = x
    return x


@numba.njit
def _xorshift_uniform(state: np.ndarray) -> float:
    """Uniform float in [0, 1)."""
    v = _xorshift_next(state)
    return (v >> np.uint64(11)) / 9007199254740992.0  # / 2^53


@numba.njit
def _xorshift_int(state: np.ndarray, n: int) -> int:
    """Uniform integer in [0, n)."""
    v = _xorshift_next(state)
    return int(v % np.uint64(n))


@numba.njit
def _project_clock6(theta_prop: float, allowed: np.ndarray) -> float:
    """Project proposed angle to nearest q=6 clock state.

    Uses normative wrap for angular distance (SPEC_FORMULAE §1 & SPEC_ALGORITHMS §4).

    Parameters
    ----------
    theta_prop : proposed continuous angle (radians)
    allowed    : array of 6 allowed angles in (−π, π]

    Returns
    -------
    The nearest allowed angle.
    """
    best_ang = allowed[0]
    best_dist = math.fabs(_wrap(theta_prop - allowed[0]))
    for k in range(1, 6):
        dist = math.fabs(_wrap(theta_prop - allowed[k]))
        if dist < best_dist:
            best_dist = dist
            best_ang = allowed[k]
    return best_ang


# ===================================================================
# Shared Numba-jitted Metropolis sweep core
# ===================================================================

@numba.njit
def _metropolis_sweep_core(
    theta: np.ndarray,
    L: int,
    T: float,
    J: float,
    rng_state: np.ndarray,
    step_size: float,
    project_clock: bool,
    allowed: np.ndarray,
) -> float:
    """One full Metropolis sweep over all L² sites (random order).

    Shared core for both continuous XY (``project_clock=False``) and
    discrete q=6 Clock (``project_clock=True``) models.

    Parameters
    ----------
    theta         : (L, L) float64 — mutated in place.
    L             : lattice side.
    T             : temperature (> 0).
    J             : coupling constant.
    rng_state     : 1-element uint64 array used as xorshift64 state.
    step_size     : max angular proposal (π/3 per spec).
    project_clock : if True, project proposed angle via ``_project_clock6``.
    allowed       : 1-D float64 array of 6 allowed clock angles (used when
                    ``project_clock=True``).

    Returns
    -------
    energy_per_spin : float — total energy / L² after the sweep.
    """
    n_sites = L * L

    # Shuffle site visit order (Fisher-Yates in place)
    order = np.arange(n_sites)
    for k in range(n_sites - 1, 0, -1):
        j_idx = _xorshift_int(rng_state, k + 1)
        order[k], order[j_idx] = order[j_idx], order[k]

    for idx in range(n_sites):
        site = order[idx]
        i = site // L
        j = site % L

        # Nearest neighbours with PBC
        ip = (i + 1) % L
        im = (i - 1) % L
        jp = (j + 1) % L
        jm = (j - 1) % L

        theta_old = theta[i, j]

        # Propose: dtheta = step_size × (2 × rand − 1)
        r1 = _xorshift_uniform(rng_state)
        dtheta_prop = step_size * (2.0 * r1 - 1.0)
        theta_new = _wrap(theta_old + dtheta_prop)
        if project_clock:
            theta_new = _project_clock6(theta_new, allowed)

        # Energy change: dE = −J Σ_nn [cos(θ_new − θ_k) − cos(θ_old − θ_k)]
        dE = 0.0
        for theta_k in (theta[ip, j], theta[im, j], theta[i, jp], theta[i, jm]):
            dE += math.cos(theta_old - theta_k) - math.cos(theta_new - theta_k)
        dE *= -J

        # Metropolis accept / reject
        if dE < 0.0:
            theta[i, j] = theta_new
        else:
            r2 = _xorshift_uniform(rng_state)
            if r2 < math.exp(-dE / T):
                theta[i, j] = theta_new

    # Compute total energy for this configuration
    energy = 0.0
    for i in range(L):
        for j in range(L):
            # Only count right and down neighbours to avoid double counting
            jp = (j + 1) % L
            ip = (i + 1) % L
            energy -= J * math.cos(theta[i, j] - theta[i, jp])
            energy -= J * math.cos(theta[i, j] - theta[ip, j])
    return energy / n_sites


# ===================================================================
# Shared Python helpers & MC run driver
# ===================================================================

def _make_rng_state(seed: int) -> np.ndarray:
    """Create xorshift64 state from seed (must be nonzero)."""
    s = np.uint64(seed if seed != 0 else 1)
    return np.array([s], dtype=np.uint64)


def _check_thermalization(energy_trace: list[float]) -> None:
    """SPEC_UQ §4 thermalization check.

    E_early = mean energy/spin over first 25% of measurement sweeps.
    E_late  = mean energy/spin over last 25% of measurement sweeps.
    Assert: |E_late − E_early| / |E_late| < 0.01
    """
    n = len(energy_trace)
    if n < 4:
        logger.warning("Too few measurement sweeps for thermalization check.")
        return

    quarter = n // 4
    E_early = float(np.mean(energy_trace[:quarter]))
    E_late = float(np.mean(energy_trace[-quarter:]))

    if abs(E_late) < 1e-15:
        logger.warning("E_late ≈ 0; skipping thermalization ratio check.")
        return

    ratio = abs(E_late - E_early) / abs(E_late)
    if ratio >= 0.01:
        logger.warning(
            "Thermalization check FAILED: |E_late − E_early|/|E_late| = %.4f "
            "(threshold 0.01). E_early=%.6f, E_late=%.6f. "
            "Consider doubling N_equil.",
            ratio, E_early, E_late,
        )


def _run_mc(
    *,
    model: str,
    init_fn: Callable[[int, int], np.ndarray],
    L: int,
    T: float,
    J: float,
    N_equil: int,
    N_meas: int,
    N_thin: int,
    seed: int,
    project_clock: bool = False,
    allowed: np.ndarray | None = None,
) -> dict[str, Any]:
    """Shared Metropolis Monte Carlo run driver for XY and Clock6 models.

    Performs parameter validation, RNG state setup, equilibration sweeps,
    thinned measurement sampling, thermalization checks, helicity calculation,
    and provenance assembly.
    """
    if L < 8:
        raise ValueError(f"L must be ≥ 8; got {L}")
    if T <= 0:
        raise ValueError(f"T must be > 0; got {T}")

    # --- Initialise ---
    theta = init_fn(L, seed)
    rng_state = _make_rng_state(seed)
    allowed_arr = _EMPTY_ALLOWED if allowed is None else allowed

    # --- Equilibration ---
    for _ in range(N_equil):
        _metropolis_sweep_core(
            theta, L, T, J, rng_state, _STEP_SIZE, project_clock, allowed_arr
        )

    # --- Measurement ---
    configs: list[np.ndarray] = []
    energy_trace: list[float] = []

    for sweep_idx in range(N_meas):
        e = _metropolis_sweep_core(
            theta, L, T, J, rng_state, _STEP_SIZE, project_clock, allowed_arr
        )
        energy_trace.append(e)
        if sweep_idx % N_thin == 0:
            configs.append(theta.copy())

    # --- Thermalization check (SPEC_UQ §4) ---
    _check_thermalization(energy_trace)

    # --- Helicity modulus (SPEC_FORMULAE §4) ---
    helicity, helicity_err = compute_helicity_ensemble(configs, T, J)

    provenance = {
        "model": model,
        "L": L,
        "T": T,
        "J": J,
        "seed": seed,
        "N_equil": N_equil,
        "N_meas": N_meas,
        "N_thin": N_thin,
        "schema_version": "1.1.0",
    }

    return {
        "configs": configs,
        "helicity": helicity,
        "helicity_err": helicity_err,
        "energy_per_spin": energy_trace,
        "provenance": provenance,
    }
