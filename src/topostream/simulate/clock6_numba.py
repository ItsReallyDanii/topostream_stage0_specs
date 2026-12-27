"""
src/topostream/simulate/clock6_numba.py
=========================================
Numba-jitted Metropolis Monte Carlo for the 2-D q=6 Clock model on a square
lattice with periodic boundary conditions (PBC).

Spec refs:   SPEC_ALGORITHMS.md §4, SPEC_FORMULAE.md §1 & §4,
             agents/00_repo_rules.md §PHYSICS, §CPU, §REPRODUCIBILITY.

Algorithm (SPEC_ALGORITHMS §4):
    Identical to XY MC with one modification:
    After proposing theta_new, project to nearest q=6 state:
        allowed = [k × π/3 for k in range(6)]
        theta_new = allowed[argmin_k |wrap(theta_new − allowed[k])|]

CPU rule (agents/00_repo_rules.md):
    The per-site inner loop is @numba.njit.  No pure-Python per-spin loops
    exist in this module.

Determinism:
    With a fixed seed, output is exactly reproducible.

Allowed angles: {0, π/3, 2π/3, π, 4π/3, 5π/3}  (in [0, 2π) before wrapping)
After normative wrap to (−π, π]:
    0, π/3, 2π/3, π (= −π after wrap), −2π/3, −π/3
"""

from __future__ import annotations

import logging
import math
from typing import Any

import numba
import numpy as np

from topostream.metrics.helicity import compute_helicity_ensemble

logger = logging.getLogger(__name__)

# Allowed angles for q=6 clock model (stored as float64 array for Numba)
# These are k*pi/3 for k in 0..5, wrapped into (−π, π] using arctan2.
_Q = 6
_STEP_SIZE = math.pi / 3.0  # proposal step size per SPEC_ALGORITHMS §3

# Pre-compute allowed angles at module level for use in @njit functions.
# Numba can capture module-level numpy arrays as compile-time constants.
_ALLOWED_ANGLES: np.ndarray = np.array(
    [
        math.atan2(math.sin(k * math.pi / 3.0), math.cos(k * math.pi / 3.0))
        for k in range(_Q)
    ],
    dtype=np.float64,
)

# Pre-compute 6x6 cosine lookup table from _ALLOWED_ANGLES so energy
# differences match math.cos(theta_a - theta_b) bit-for-bit.
_COS_TABLE: np.ndarray = np.array(
    [
        [math.cos(_ALLOWED_ANGLES[a] - _ALLOWED_ANGLES[b]) for b in range(_Q)]
        for a in range(_Q)
    ],
    dtype=np.float64,
)

_INV_STEP_ANGLE: float = 3.0 / math.pi
_HALF_STEP: float = math.pi / 6.0
_ENERGY_RESYNC_INTERVAL: int = 1000


# ===================================================================
# Numba-jitted helpers (shared PRNG, identical to xy_numba.py)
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


# ===================================================================
# Clock6 projection: snap to nearest of 6 allowed angles
# ===================================================================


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


@numba.njit
def _angle_to_state(angle: float, allowed: np.ndarray) -> np.int8:
    """Map an arbitrary angle to its nearest q=6 clock state index (0..5)."""
    best_k = 0
    best_dist = math.fabs(_wrap(angle - allowed[0]))
    for k in range(1, 6):
        dist = math.fabs(_wrap(angle - allowed[k]))
        if dist < best_dist:
            best_dist = dist
            best_k = k
    return np.int8(best_k)


@numba.njit
def _total_energy_int(state: np.ndarray, L: int, J: float) -> float:
    """Compute total lattice energy from integer clock6 states (0..5)."""
    energy = 0.0
    for i in range(L):
        ip = (i + 1) % L
        for j in range(L):
            jp = (j + 1) % L
            s = state[i, j]
            energy -= J * _COS_TABLE[s, state[i, jp]]
            energy -= J * _COS_TABLE[s, state[ip, j]]
    return energy


# ===================================================================
# Core Numba-jitted Metropolis sweep — Clock6
# ===================================================================


@numba.njit
def _metropolis_sweep_clock6_int(
    state: np.ndarray,
    L: int,
    T: float,
    J: float,
    rng_state: np.ndarray,
    step_size: float,
    order: np.ndarray,
    track_energy: bool,
    energy: float,
) -> float:
    """One full Metropolis sweep over all L² sites using integer clock6 states.

    Uses an int8 lattice (0..5), precomputed _COS_TABLE, arithmetic projection,
    no-op short-circuiting with identical xorshift64 consumption, and optional
    incremental energy tracking.

    Parameters
    ----------
    state        : (L, L) int8 — mutated in place; values in 0..5.
    L            : lattice side.
    T            : temperature (> 0).
    J            : coupling constant.
    rng_state    : 1-element uint64 array used as xorshift64 state.
    step_size    : max angular proposal (π/3 per spec).
    order        : reusable 1-D int64 buffer of length L².
    track_energy : if True, update and return incremental total energy.
    energy       : current total lattice energy (used when track_energy=True).

    Returns
    -------
    energy : float — updated total lattice energy (or unchanged if not tracked).
    """
    n_sites = L * L
    Lm1 = L - 1
    fast_step = step_size <= _STEP_SIZE

    # Reinitialise and shuffle site visit order (Fisher-Yates in place)
    for k in range(n_sites):
        order[k] = k
    for k in range(n_sites - 1, 0, -1):
        j_idx = _xorshift_int(rng_state, k + 1)
        order[k], order[j_idx] = order[j_idx], order[k]

    for idx in range(n_sites):
        site = order[idx]
        i = site // L
        j = site - i * L

        s_old = int(state[i, j])

        # Propose continuous move and project arithmetically to nearest clock state
        r1 = _xorshift_uniform(rng_state)
        dtheta_prop = step_size * (2.0 * r1 - 1.0)
        if fast_step:
            if dtheta_prop > _HALF_STEP:
                s_new = s_old + 1
                if s_new == 6:
                    s_new = 0
            elif dtheta_prop < -_HALF_STEP:
                s_new = s_old - 1
                if s_new < 0:
                    s_new = 5
            else:
                # Preserve exact xorshift64 consumption from the dE == 0 else-branch
                _xorshift_next(rng_state)
                continue
        else:
            shift = int(np.floor(dtheta_prop * _INV_STEP_ANGLE + 0.5))
            s_new = (s_old + shift) % 6
            if s_new == s_old:
                _xorshift_next(rng_state)
                continue

        # Nearest neighbours with PBC
        ip = i + 1 if i < Lm1 else 0
        im = i - 1 if i > 0 else Lm1
        jp = j + 1 if j < Lm1 else 0
        jm = j - 1 if j > 0 else Lm1

        s_ip = state[ip, j]
        s_im = state[im, j]
        s_jp = state[i, jp]
        s_jm = state[i, jm]

        # Energy change using existing sign convention
        dE = (
            (_COS_TABLE[s_old, s_ip] - _COS_TABLE[s_new, s_ip])
            + (_COS_TABLE[s_old, s_im] - _COS_TABLE[s_new, s_im])
            + (_COS_TABLE[s_old, s_jp] - _COS_TABLE[s_new, s_jp])
            + (_COS_TABLE[s_old, s_jm] - _COS_TABLE[s_new, s_jm])
        ) * (-J)

        # Metropolis accept / reject
        if dE < 0.0:
            state[i, j] = np.int8(s_new)
            if track_energy:
                energy -= dE
        else:
            r2 = _xorshift_uniform(rng_state)
            if r2 < math.exp(-dE / T):
                state[i, j] = np.int8(s_new)
                if track_energy:
                    energy -= dE

    return energy


@numba.njit
def _metropolis_sweep_clock6(
    theta: np.ndarray,
    L: int,
    T: float,
    J: float,
    rng_state: np.ndarray,
    step_size: float,
    allowed: np.ndarray,
) -> float:
    """One full Metropolis sweep over all L² sites for the q=6 Clock model.

    SPEC_ALGORITHMS §4:
      - Identical to XY sweep, except proposed angle is projected to nearest
        allowed clock state before the Metropolis acceptance test.

    Parameters
    ----------
    theta      : (L, L) float64 — mutated in place; values in allowed set.
    L          : lattice side.
    T          : temperature (> 0).
    J          : coupling constant.
    rng_state  : 1-element uint64 array used as xorshift64 state.
    step_size  : max angular proposal (π/3 per spec).
    allowed    : 1-D array of 6 allowed angles.

    Returns
    -------
    energy_per_spin : float — total energy / L² after the sweep.
    """
    n_sites = L * L
    state = np.empty((L, L), dtype=np.int8)
    for i in range(L):
        for j in range(L):
            state[i, j] = _angle_to_state(theta[i, j], allowed)

    order = np.empty(n_sites, dtype=np.int64)
    _metropolis_sweep_clock6_int(
        state, L, T, J, rng_state, step_size, order, False, 0.0
    )

    for i in range(L):
        for j in range(L):
            theta[i, j] = allowed[state[i, j]]

    return _total_energy_int(state, L, J) / n_sites


# ===================================================================
# Internal helpers
# ===================================================================


def _make_rng_state(seed: int) -> np.ndarray:
    """Create xorshift64 state from seed (must be nonzero)."""
    s = np.uint64(seed if seed != 0 else 1)
    return np.array([s], dtype=np.uint64)


def _check_thermalization(energy_trace: list[float]) -> None:
    """SPEC_UQ §4 thermalization check (mirrored from xy_numba)."""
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
            ratio,
            E_early,
            E_late,
        )


# ===================================================================
# Public API
# ===================================================================


def init_config_clock6(L: int, seed: int) -> np.ndarray:
    """Initialise θ[L, L] with each site randomly chosen from the 6 clock states.

    Allowed angles are {k × π/3 for k in 0..5} wrapped into (−π, π].
    This is the normative clock6 initialisation.

    Parameters
    ----------
    L    : lattice side length (≥ 8).
    seed : RNG seed (deterministic).

    Returns
    -------
    theta : (L, L) float64 array with values in the 6-element allowed set.
    """
    if L < 8:
        raise ValueError(f"L must be ≥ 8; got {L}")
    rng = np.random.default_rng(seed)
    # Draw random indices 0..5 for each site
    idx = rng.integers(0, _Q, size=(L, L))
    return _ALLOWED_ANGLES[idx].astype(np.float64)


def metropolis_sweep_clock6(
    theta: np.ndarray,
    T: float,
    J: float = 1.0,
    seed: int = 42,
) -> tuple[np.ndarray, float]:
    """Convenience wrapper: one Metropolis sweep for Clock6 (public, testable).

    Parameters
    ----------
    theta : (L, L) float64 — mutated in place.
    T     : temperature (> 0).
    J     : coupling (default 1.0).
    seed  : RNG seed for this single sweep.

    Returns
    -------
    (theta, energy_per_spin) — theta is mutated in-place AND returned.
    """
    L = theta.shape[0]
    rng_state = _make_rng_state(seed)
    e = _metropolis_sweep_clock6(theta, L, T, J, rng_state, _STEP_SIZE, _ALLOWED_ANGLES)
    return theta, float(e)


def run_clock6(
    L: int,
    T: float,
    J: float = 1.0,
    N_equil: int = 10_000,
    N_meas: int = 50_000,
    N_thin: int = 50,
    seed: int = 42,
) -> dict[str, Any]:
    """Run Metropolis MC for the 2-D q=6 Clock model.

    Parameters
    ----------
    L       : int   Lattice side length (≥ 8).
    T       : float Temperature (> 0).
    J       : float Coupling constant (default 1.0).
    N_equil : int   Number of equilibration sweeps (discarded).
    N_meas  : int   Number of measurement sweeps.
    N_thin  : int   Keep every N_thin-th config.
    seed    : int   RNG seed (deterministic).

    Returns
    -------
    dict with keys:
        configs          : list[np.ndarray]  — thinned measurement configs
        helicity         : float             — Υ mean over configs
        helicity_err     : float             — Υ jackknife error
        energy_per_spin  : list[float]       — energy trace (every sweep)
        provenance       : dict              — run metadata
    """
    if L < 8:
        raise ValueError(f"L must be ≥ 8; got {L}")
    if T <= 0:
        raise ValueError(f"T must be > 0; got {T}")

    # --- Initialise ---
    rng = np.random.default_rng(seed)
    state = rng.integers(0, _Q, size=(L, L)).astype(np.int8)
    rng_state = _make_rng_state(seed)
    n_sites = L * L
    order = np.empty(n_sites, dtype=np.int64)

    # --- Equilibration ---
    for _ in range(N_equil):
        _metropolis_sweep_clock6_int(
            state, L, T, J, rng_state, _STEP_SIZE, order, False, 0.0
        )

    # --- Measurement ---
    configs: list[np.ndarray] = []
    energy_trace: list[float] = []
    energy = _total_energy_int(state, L, J)

    for sweep_idx in range(N_meas):
        energy = _metropolis_sweep_clock6_int(
            state, L, T, J, rng_state, _STEP_SIZE, order, True, energy
        )
        if (sweep_idx + 1) % _ENERGY_RESYNC_INTERVAL == 0:
            energy = _total_energy_int(state, L, J)
        energy_trace.append(energy / n_sites)
        if sweep_idx % N_thin == 0:
            configs.append(_ALLOWED_ANGLES[state].copy())

    # --- Thermalization check ---
    _check_thermalization(energy_trace)

    # --- Helicity modulus (SPEC_FORMULAE §4; same estimator for XY and Clock6) ---
    helicity, helicity_err = compute_helicity_ensemble(configs, T, J)

    provenance = {
        "model": "clock6",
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
