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

from typing import Any

import numba
import numpy as np

from topostream.simulate._mc_common import (
    _EMPTY_ALLOWED,
    _STEP_SIZE,
    _make_rng_state,
    _metropolis_sweep_core,
    _run_mc,
)
from topostream.simulate._mc_common import (
    _run_xy_sweeps as _run_xy_sweeps,
)
from topostream.simulate._mc_common import (
    _total_energy as _total_energy,
)

# ===================================================================
# Numba-jitted core (NO pure-Python per-spin loops)
# ===================================================================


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
    return _metropolis_sweep_core(
        theta, L, T, J, rng_state, step_size, False, _EMPTY_ALLOWED
    )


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
    return _run_mc(
        model="XY",
        init_fn=init_config,
        L=L,
        T=T,
        J=J,
        N_equil=N_equil,
        N_meas=N_meas,
        N_thin=N_thin,
        seed=seed,
        project_clock=False,
    )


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
