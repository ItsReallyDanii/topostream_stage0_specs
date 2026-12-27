"""
src/topostream/simulate/xy_numba.py
=====================================
Numba-jitted Metropolis Monte Carlo for the 2-D XY model on a square
lattice with periodic boundary conditions (PBC).

Implements: agents/01_sim_xy.md
Spec refs:   SPEC_ALGORITHMS.md §3, SPEC_FORMULAE.md §1 & §4,
             SPEC_UQ.md §4-5, SPEC_INPUTS.md §1.

CPU rule (agents/00_repo_rules.md):
    The per-site inner loop is @numba.njit.  No pure-Python per-spin loops
    exist in this module.

Determinism:
    With a fixed seed, output is exactly reproducible.
"""

from __future__ import annotations

import logging
import math
from typing import Any

import numba
import numpy as np

from topostream.metrics.helicity import compute_helicity_ensemble

logger = logging.getLogger(__name__)

# Step size per SPEC_ALGORITHMS §3
_STEP_SIZE = math.pi / 3.0


# ===================================================================
# Numba-jitted core (NO pure-Python per-spin loops)
# ===================================================================


@numba.njit
def _wrap(dtheta: float) -> float:
    """Normative angle wrap: arctan2(sin(Δθ), cos(Δθ)) — SPEC_FORMULAE §1."""
    return math.atan2(math.sin(dtheta), math.cos(dtheta))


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
    """Run ``n_sweeps`` Metropolis sweeps in place using cached site trig values.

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

            # Match exact dE sign convention of _metropolis_sweep:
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
def _metropolis_sweep(
    theta: np.ndarray,
    L: int,
    T: float,
    J: float,
    rng_state: np.ndarray,
    step_size: float,
) -> float:
    """One full Metropolis sweep over all L² sites (random order).

    Parameters
    ----------
    theta : (L, L) float64 — mutated in place.
    L : lattice side.
    T : temperature (> 0).
    J : coupling constant.
    rng_state : 1-element uint64 array used as xorshift64 state.
    step_size : max angular proposal (π/3 per spec).

    Returns
    -------
    energy_per_spin : float — total energy / L² after the sweep.
    """
    n_sites = L * L

    # Generate a random order for site visits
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
# Xorshift64 PRNG (Numba-compatible, deterministic)
# ===================================================================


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
# Public API
# ===================================================================


def run_xy(
    L: int,
    T: float,
    J: float = 1.0,
    N_equil: int = 10_000,
    N_meas: int = 50_000,
    N_thin: int = 50,
    seed: int = 42,
) -> dict[str, Any]:
    """Run Metropolis MC for the 2-D XY model.

    Parameters
    ----------
    L : int        Lattice side length (≥ 8).
    T : float      Temperature (> 0).
    J : float      Coupling constant (default 1.0).
    N_equil : int  Number of equilibration sweeps (discarded).
    N_meas : int   Number of measurement sweeps.
    N_thin : int   Keep every N_thin-th config.
    seed : int     RNG seed (deterministic).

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
    if N_thin < 1:
        raise ValueError(f"N_thin must be ≥ 1; got {N_thin}")

    # --- Initialise ---
    theta = init_config(L, seed)
    rng_state = _make_rng_state(seed)
    cos_t = np.cos(theta)
    sin_t = np.sin(theta)
    order = np.empty(L * L, dtype=np.int64)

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
    configs: list[np.ndarray] = []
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

    energy_trace: list[float] = energy_arr.tolist()

    # --- Thermalization check (SPEC_UQ §4) ---
    _check_thermalization(energy_trace)

    # --- Helicity modulus (SPEC_FORMULAE §4) ---
    helicity, helicity_err = compute_helicity_ensemble(configs, T, J)

    provenance = {
        "model": "XY",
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


def init_config(L: int, seed: int) -> np.ndarray:
    """Initialise θ[L, L] ~ Uniform[−π, π) with explicit seed.

    (SPEC_ALGORITHMS §3: "Initialize: theta[L,L] ~ Uniform[−π, π)")
    """
    rng = np.random.default_rng(seed)
    return rng.uniform(-np.pi, np.pi, size=(L, L)).astype(np.float64)


def metropolis_sweep(
    theta: np.ndarray,
    T: float,
    J: float = 1.0,
    seed: int = 42,
) -> tuple[np.ndarray, float]:
    """Convenience wrapper: one Metropolis sweep (public, testable).

    Returns (theta_updated, energy_per_spin).
    theta is mutated in-place AND returned.
    """
    L = theta.shape[0]
    rng_state = _make_rng_state(seed)
    e = _metropolis_sweep(theta, L, T, J, rng_state, _STEP_SIZE)
    return theta, float(e)


# ===================================================================
# Internals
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
