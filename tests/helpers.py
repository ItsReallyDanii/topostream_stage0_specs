"""
tests/helpers.py
================
Shared test helpers for the topostream test suite.

Provides consolidated builders for schema-compliant provenance dicts,
vortex tokens, synthetic spin fields, low-temperature XY configurations,
vortex counts, and reference bond energies.
"""

from __future__ import annotations

import math

import numpy as np

SCHEMA_VERSION = "1.1.0"


def make_provenance(
    model: str = "XY",
    L: int = 16,
    T: float = 0.9,
    seed: int = 42,
    sweep_index: int = 0,
    schema_version: str = SCHEMA_VERSION,
) -> dict:
    """Build a minimal schema-compliant provenance block."""
    return {
        "model": model,
        "L": L,
        "T": T,
        "seed": seed,
        "sweep_index": sweep_index,
        "schema_version": schema_version,
    }


def make_vortex_token(
    x: float,
    y: float,
    charge: int = +1,
    *,
    vortex_id: str | None = None,
    seed: int = 42,
    model: str = "XY",
    L: int = 16,
    T: float = 0.9,
    sweep_index: int = 0,
    strength: float = 1.0,
    confidence: float = 1.0,
    provenance: dict | None = None,
    schema_version: str = SCHEMA_VERSION,
) -> dict:
    """Build a minimal schema-compliant vortex token."""
    if vortex_id is None:
        sign_char = "p" if charge > 0 else "m"
        row = int(y - 0.5) if y >= 0.5 else 0
        col = int(x - 0.5) if x >= 0.5 else 0
        vortex_id = f"v_{sign_char}_r{row:03d}_c{col:03d}"
    if provenance is None:
        provenance = make_provenance(
            model=model,
            L=L,
            T=T,
            seed=seed,
            sweep_index=sweep_index,
            schema_version=schema_version,
        )
    return {
        "schema_version": schema_version,
        "token_type": "vortex",
        "provenance": provenance,
        "vortex": {
            "id": vortex_id,
            "x": float(x),
            "y": float(y),
            "charge": int(charge),
            "strength": float(strength),
            "confidence": float(confidence),
        },
    }


def uniform_field(L: int = 32, angle: float = 0.0) -> np.ndarray:
    """Return an L×L spin field with all spins aligned at `angle`."""
    return np.full((L, L), angle, dtype=np.float64)


def random_field(L: int = 32, seed: int = 42) -> np.ndarray:
    """Return an L×L spin field with iid angles in [-π, π)."""
    rng = np.random.default_rng(seed)
    return rng.uniform(-math.pi, math.pi, size=(L, L))


def make_single_vortex_field(L: int = 32) -> np.ndarray:
    """Lattice vortex field with vortex at plaquette centre (L/2-0.5, L/2-0.5).

    Uses minimum-image wrapping so the branch cut stays localised.
    """
    theta = np.zeros((L, L), dtype=np.float64)
    cy = L / 2 - 0.5
    cx = L / 2 - 0.5
    for i in range(L):
        for j in range(L):
            dy = float(i) - cy
            dx = float(j) - cx
            dy -= L * round(dy / L)
            dx -= L * round(dx / L)
            theta[i, j] = math.atan2(dy, dx)
    return theta


def cold_xy_config(
    L: int = 16,
    seed: int = 42,
    *,
    T: float = 0.3,
    N_equil: int = 300,
    N_meas: int = 100,
    N_thin: int = 50,
) -> np.ndarray:
    """Run a short low-T XY MC simulation and return the final configuration."""
    from topostream.simulate.xy_numba import run_xy

    result = run_xy(
        L=L, T=T, N_equil=N_equil, N_meas=N_meas, N_thin=N_thin, seed=seed
    )
    return result["configs"][-1]


def count_vortices(
    theta: np.ndarray,
    *,
    model: str = "XY",
    L: int | None = None,
    T: float = 1.0,
    seed: int = 42,
    sweep_index: int = 0,
) -> int:
    """Extract vortices from `theta` and return the number of tokens."""
    from topostream.extract.vortices import extract_vortices

    lattice_l = int(theta.shape[0]) if L is None else L
    prov = make_provenance(
        model=model, L=lattice_l, T=T, seed=seed, sweep_index=sweep_index
    )
    return len(extract_vortices(theta, prov))


def reference_bond_energy_per_spin(theta: np.ndarray, J: float = 1.0) -> float:
    """Reference full-lattice nearest-neighbour bond energy per spin."""
    L = theta.shape[0]
    e_horiz = np.cos(theta - np.roll(theta, -1, axis=1))
    e_vert = np.cos(theta - np.roll(theta, -1, axis=0))
    return float(-J * np.sum(e_horiz + e_vert) / (L * L))
