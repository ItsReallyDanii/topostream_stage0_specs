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

from typing import Any

import numba
import numpy as np

from topostream.metrics.clock import CLOCK6_ALLOWED_ANGLES
from topostream.simulate._mc_common import (
    _COS_TABLE as _COS_TABLE,
)
from topostream.simulate._mc_common import (
    _ENERGY_RESYNC_INTERVAL as _ENERGY_RESYNC_INTERVAL,
)
from topostream.simulate._mc_common import (
    _HALF_STEP as _HALF_STEP,
)
from topostream.simulate._mc_common import (
    _INV_STEP_ANGLE as _INV_STEP_ANGLE,
)
from topostream.simulate._mc_common import (
    _Q,
    _STEP_SIZE,
    _angle_to_state,
    _make_rng_state,
    _metropolis_sweep_clock6_int,
    _run_mc,
    _total_energy_int,
)

# Alias canonical allowed angles from metrics/clock.py (shared single definition)
_ALLOWED_ANGLES: np.ndarray = CLOCK6_ALLOWED_ANGLES


# ===================================================================
# Core Numba-jitted Metropolis sweep — Clock6
# ===================================================================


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
    return _run_mc(
        model="clock6",
        init_fn=init_config_clock6,
        L=L,
        T=T,
        J=J,
        N_equil=N_equil,
        N_meas=N_meas,
        N_thin=N_thin,
        seed=seed,
        project_clock=True,
        allowed=_ALLOWED_ANGLES,
    )
