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
from collections.abc import Callable
from typing import Any

import numba
import numpy as np

from topostream.metrics.clock import CLOCK6_ALLOWED_ANGLES
from topostream.metrics.helicity import compute_helicity_ensemble

logger = logging.getLogger(__name__)

# Step size per SPEC_ALGORITHMS §3
_STEP_SIZE: float = math.pi / 3.0

# Empty float64 sentinel array passed to _metropolis_sweep_core when
# project_clock=False so Numba compiles a uniform array(float64, 1d, C) signature.
_EMPTY_ALLOWED: np.ndarray = np.empty(0, dtype=np.float64)

# Discrete q=6 Clock model constants and precomputed 6x6 cosine lookup table
# matching math.cos(CLOCK6_ALLOWED_ANGLES[a] - CLOCK6_ALLOWED_ANGLES[b]) bit-for-bit.
_Q: int = 6
_COS_TABLE: np.ndarray = np.array(
    [
        [
            math.cos(CLOCK6_ALLOWED_ANGLES[a] - CLOCK6_ALLOWED_ANGLES[b])
            for b in range(_Q)
        ]
        for a in range(_Q)
    ],
    dtype=np.float64,
)
_INV_STEP_ANGLE: float = 3.0 / math.pi
_HALF_STEP: float = math.pi / 6.0
_ENERGY_RESYNC_INTERVAL: int = 1000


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


@numba.njit
def _total_energy(
    cos_t: np.ndarray,
    sin_t: np.ndarray,
    L: int,
    J: float,
) -> float:
    """Compute total lattice energy from cached site cos/sin arrays."""
    energy = 0.0
    for i in range(L):
        ip = i + 1
        if ip == L:
            ip = 0
        for j in range(L):
            jp = j + 1
            if jp == L:
                jp = 0
            c_ij = cos_t[i, j]
            s_ij = sin_t[i, j]
            energy -= J * (c_ij * cos_t[i, jp] + s_ij * sin_t[i, jp])
            energy -= J * (c_ij * cos_t[ip, j] + s_ij * sin_t[ip, j])
    return energy


@numba.njit
def _run_xy_sweeps(
    theta: np.ndarray,
    cos_t: np.ndarray,
    sin_t: np.ndarray,
    order: np.ndarray,
    L: int,
    T: float,
    J: float,
    rng_state: np.ndarray,
    step_size: float,
    n_sweeps: int,
    track_energy: bool,
    energy: float,
    energies_out: np.ndarray,
) -> float:
    """Run ``n_sweeps`` XY Metropolis sweeps in place using cached site trig values.

    Reuses the preallocated ``order`` buffer, updates ``theta``, ``cos_t``, and
    ``sin_t`` in place, wraps accepted angles with ``math.atan2(s_new, c_new)``,
    and tracks total energy incrementally when ``track_energy`` is True.
    """
    n_sites = L * L

    for sweep in range(n_sweeps):
        # Reset and Fisher-Yates shuffle site visit order (exact xorshift64 sequence)
        for m in range(n_sites):
            order[m] = m
        for k in range(n_sites - 1, 0, -1):
            j_idx = _xorshift_int(rng_state, k + 1)
            order[k], order[j_idx] = order[j_idx], order[k]

        for idx in range(n_sites):
            site = order[idx]
            i = site // L
            j = site % L

            # Nearest neighbours with PBC
            ip = i + 1
            if ip == L:
                ip = 0
            im = i - 1
            if im < 0:
                im = L - 1
            jp = j + 1
            if jp == L:
                jp = 0
            jm = j - 1
            if jm < 0:
                jm = L - 1

            theta_old = theta[i, j]

            # Propose: dtheta = step_size × (2 × rand − 1)
            r1 = _xorshift_uniform(rng_state)
            dtheta_prop = step_size * (2.0 * r1 - 1.0)
            raw_new = theta_old + dtheta_prop
            s_new = math.sin(raw_new)
            c_new = math.cos(raw_new)

            c_old = cos_t[i, j]
            s_old = sin_t[i, j]
            sum_c = cos_t[ip, j] + cos_t[im, j] + cos_t[i, jp] + cos_t[i, jm]
            sum_s = sin_t[ip, j] + sin_t[im, j] + sin_t[i, jp] + sin_t[i, jm]

            # Match exact dE sign convention of _metropolis_sweep_core:
            # dE = -J * sum_nn [cos(theta_old - theta_k) - cos(theta_new - theta_k)]
            dE = -J * ((c_old - c_new) * sum_c + (s_old - s_new) * sum_s)

            # Metropolis accept / reject
            accepted = False
            if dE < 0.0:
                accepted = True
            else:
                r2 = _xorshift_uniform(rng_state)
                if r2 < math.exp(-dE / T):
                    accepted = True

            if accepted:
                # Normative angle wrap: arctan2(sin(raw_new), cos(raw_new))
                theta[i, j] = math.atan2(s_new, c_new)
                cos_t[i, j] = c_new
                sin_t[i, j] = s_new
                if track_energy:
                    energy -= dE

        if track_energy:
            energies_out[sweep] = energy / n_sites

    return energy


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
def _angles_to_states(theta: np.ndarray, allowed: np.ndarray) -> np.ndarray:
    """Map a 2-D angle lattice to integer q=6 clock states (0..5)."""
    L = theta.shape[0]
    state = np.empty((L, L), dtype=np.int8)
    for i in range(L):
        for j in range(L):
            state[i, j] = _angle_to_state(theta[i, j], allowed)
    return state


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
            ratio,
            E_early,
            E_late,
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

    Performs parameter validation, RNG state setup, equilibration and thinned
    measurement sweeps (using batched cached-trig sweeps with incremental
    energy tracking for continuous XY, and exact per-sweep projection for
    discrete Clock6), thermalization checks, helicity calculation, and
    provenance assembly.
    """
    if L < 8:
        raise ValueError(f"L must be ≥ 8; got {L}")
    if T <= 0:
        raise ValueError(f"T must be > 0; got {T}")
    if N_thin < 1:
        raise ValueError(f"N_thin must be ≥ 1; got {N_thin}")

    # --- Initialise ---
    theta = init_fn(L, seed)
    rng_state = _make_rng_state(seed)
    n_sites = L * L
    order = np.empty(n_sites, dtype=np.int64)

    configs: list[np.ndarray] = []

    if project_clock:
        # Discrete Clock6: integer-state kernel with cosine LUT and periodic
        # incremental energy resync.
        allowed_arr = CLOCK6_ALLOWED_ANGLES if allowed is None else allowed
        state = _angles_to_states(theta, allowed_arr)

        for _ in range(N_equil):
            _metropolis_sweep_clock6_int(
                state, L, T, J, rng_state, _STEP_SIZE, order, False, 0.0
            )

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
                configs.append(allowed_arr[state].copy())
    else:
        # Continuous XY: batched cached-trig sweeps with incremental energy tracking.
        cos_t = np.cos(theta)
        sin_t = np.sin(theta)

        # --- Equilibration ---
        if N_equil > 0:
            empty_energies = np.empty(0, dtype=np.float64)
            _run_xy_sweeps(
                theta,
                cos_t,
                sin_t,
                order,
                L,
                T,
                J,
                rng_state,
                _STEP_SIZE,
                N_equil,
                False,
                0.0,
                empty_energies,
            )

        # --- Measurement ---
        energy_arr = np.empty(max(N_meas, 0), dtype=np.float64)

        if N_meas > 0:
            energy = _total_energy(cos_t, sin_t, L, J)

            # Sweep 0: always captured because 0 % N_thin == 0
            energy = _run_xy_sweeps(
                theta,
                cos_t,
                sin_t,
                order,
                L,
                T,
                J,
                rng_state,
                _STEP_SIZE,
                1,
                True,
                energy,
                energy_arr[0:1],
            )
            configs.append(theta.copy())

            done = 1
            while done < N_meas:
                remaining = N_meas - done
                chunk = min(N_thin, remaining)
                # Refresh energy from cached (cos_t, sin_t) at chunk boundaries
                # to bound floating-point drift on long chains.
                energy = _total_energy(cos_t, sin_t, L, J)
                energy = _run_xy_sweeps(
                    theta,
                    cos_t,
                    sin_t,
                    order,
                    L,
                    T,
                    J,
                    rng_state,
                    _STEP_SIZE,
                    chunk,
                    True,
                    energy,
                    energy_arr[done : done + chunk],
                )
                done += chunk
                if remaining >= N_thin:
                    configs.append(theta.copy())

        energy_trace = energy_arr.tolist()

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
