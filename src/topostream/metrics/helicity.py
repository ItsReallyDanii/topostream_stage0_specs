"""
src/topostream/metrics/helicity.py
====================================
Helicity modulus Υ(L, T) estimator for the XY / clock model.

Implements: agents/04_clock_metrics.md  —  helicity.py section
Spec refs:   SPEC_FORMULAE.md §4, SPEC_METRICS.md §1.1

Formula (SPEC_FORMULAE §4):

    Υ = (1/L²) × [ ⟨Σ_x cos(θᵢ − θⱼ)⟩ − (1/T) × ⟨(Σ_x sin(θᵢ − θⱼ))²⟩ ]

where Σ_x runs over ALL horizontal bonds only (twist in x-direction).

For a single configuration (no ensemble averaging), the ⟨⟩ simply evaluates
on that configuration.  When computing over *multiple* configs (jackknife),
each config contributes one sample of Σ_x cos(…) and Σ_x sin(…).
"""

from __future__ import annotations

import math

import numba
import numpy as np


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def compute_helicity(
    theta: np.ndarray,
    T: float,
    J: float = 1.0,
) -> tuple[float, float]:
    """Helicity modulus Υ for a single spin configuration.

    Parameters
    ----------
    theta:
        Shape ``(L, L)`` angle field, float64, radians, PBC assumed.
    T:
        Temperature (must be > 0).
    J:
        Coupling constant (default 1.0).

    Returns
    -------
    (Upsilon, Upsilon_err)
        For a single config the jackknife error is zero; callers that
        aggregate over seeds should use ``compute_helicity_ensemble``
        instead.
    """
    theta = np.asarray(theta, dtype=np.float64)
    L = theta.shape[0]
    if theta.ndim != 2 or theta.shape[1] != L:
        raise ValueError(f"theta must be (L, L); got {theta.shape}")
    if T <= 0:
        raise ValueError(f"T must be > 0; got {T}")

    upsilon = _helicity_single(theta, T, J)
    return (float(upsilon), 0.0)


def compute_helicity_ensemble(
    configs: list[np.ndarray],
    T: float,
    J: float = 1.0,
) -> tuple[float, float]:
    """Helicity modulus Υ averaged over multiple configurations with
    jackknife error estimate.

    Parameters
    ----------
    configs:
        List of shape ``(L, L)`` angle fields.
    T:
        Temperature.
    J:
        Coupling constant.

    Returns
    -------
    (Upsilon_mean, Upsilon_jackknife_err)
    """
    n = len(configs)
    if n == 0:
        raise ValueError("Need at least one configuration.")

    samples = np.empty(n, dtype=np.float64)
    for idx, c in enumerate(configs):
        samples[idx] = _helicity_single(c, T, J)
    mean_val = float(np.mean(samples))

    if n < 2:
        return (mean_val, 0.0)

    # Jackknife error (O(n) leave-one-out means)
    jk_estimates = (np.sum(samples) - samples) / (n - 1)
    jk_var = ((n - 1) / n) * np.sum((jk_estimates - np.mean(jk_estimates)) ** 2)
    jk_err = float(np.sqrt(jk_var))

    return (mean_val, jk_err)


# ---------------------------------------------------------------------------
# Internals — Numba-compiled per-site accumulation, no temporary (L, L) arrays
# ---------------------------------------------------------------------------

@numba.njit(cache=True)
def _helicity_single_numba(theta: np.ndarray, T: float, J: float) -> float:
    """Numba-compiled kernel for Υ on one configuration (SPEC_FORMULAE §4)."""
    L = theta.shape[0]
    sum_cos = 0.0
    sum_sin = 0.0
    for i in range(L):
        for j in range(L):
            j_next = j + 1 if j + 1 < L else 0
            dtheta = theta[i, j] - theta[i, j_next]
            sum_cos += math.cos(dtheta)
            sum_sin += math.sin(dtheta)
    return (J / (L * L)) * (sum_cos - (1.0 / T) * sum_sin * sum_sin)


def _helicity_single(theta: np.ndarray, T: float, J: float) -> float:
    """Compute Υ for one configuration (SPEC_FORMULAE §4).

    Υ = (1/L²) × [ Σ_x cos(Δθ) − (1/T) × (Σ_x sin(Δθ))² ]

    Σ_x sums over all L² horizontal bonds (site (i,j) → (i, (j+1)%L)).
    """
    theta_arr = np.asarray(theta, dtype=np.float64)
    return float(_helicity_single_numba(theta_arr, float(T), float(J)))
