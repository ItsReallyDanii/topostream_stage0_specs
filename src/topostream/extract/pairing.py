"""
src/topostream/extract/pairing.py
===================================
Hungarian min-cost vortex–antivortex pairing on a periodic lattice.

Implements: agents/03_pairing.md
Spec refs:   SPEC_ALGORITHMS.md §2 (normative algorithm),
             SPEC_FORMULAE.md  §5 (minimum-image separation),
             SPEC_METRICS.md   §1.3 (pairing fraction).

This module is the ONLY permitted pairing algorithm.  No nearest-
neighbour greedy, no Delaunay triangulation, no heuristic shortcuts.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import min_weight_full_bipartite_matching
from scipy.spatial import cKDTree

logger = logging.getLogger(__name__)

# Sentinel used to mask entries beyond r_max (SPEC_ALGORITHMS §2 step 2).
_INF_COST = 1e9

# Minimum dense matrix size (n_v * n_a) before using the sparse periodic solver.
_SPARSE_PAIRING_MIN_ENTRIES = 50_000


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def pair_vortices(
    vortices: list[dict],
    antivortices: list[dict],
    L: int,
    r_max: float | None = None,
    provenance: dict[str, Any] | None = None,
) -> dict:
    """Match vortices to antivortices via Hungarian min-cost assignment.

    Parameters
    ----------
    vortices :
        List of vortex token dicts.  Each **must** contain at minimum a
        ``vortex`` sub-dict with keys ``id``, ``x``, ``y``, ``charge``
        (charge == +1).
    antivortices :
        Same structure, but with charge == −1.
    L :
        Lattice side length (integer ≥ 8).  Used for minimum-image PBC
        distances.
    r_max :
        Maximum pairing separation in lattice units.  Default ``L / 4``
        per SPEC_ALGORITHMS §2.
    provenance :
        Provenance dict passed through to emitted pair tokens.  If
        ``None``, a minimal stub is used.

    Returns
    -------
    dict
        ``{"pairs": [...], "unmatched_vortex_ids": [...],
          "unmatched_antivortex_ids": [...], "f_paired": float}``

        Each item in ``pairs`` is a schema-compliant pair token.
    """
    if r_max is None:
        r_max = L / 4.0

    if provenance is None:
        provenance = {}

    n_v = len(vortices)
    n_a = len(antivortices)

    # ----- trivial cases -----
    if n_v == 0 or n_a == 0:
        return _empty_result(vortices, antivortices)

    # ----- step 1: build cost matrix (SPEC_ALGORITHMS §2.1) -----
    vx = np.fromiter(
        (v_tok["vortex"]["x"] for v_tok in vortices),
        dtype=np.float64,
        count=n_v,
    )
    vy = np.fromiter(
        (v_tok["vortex"]["y"] for v_tok in vortices),
        dtype=np.float64,
        count=n_v,
    )
    ax = np.fromiter(
        (a_tok["vortex"]["x"] for a_tok in antivortices),
        dtype=np.float64,
        count=n_a,
    )
    ay = np.fromiter(
        (a_tok["vortex"]["y"] for a_tok in antivortices),
        dtype=np.float64,
        count=n_a,
    )

    # ----- steps 1–3: solve min-cost bipartite matching (SPEC_ALGORITHMS §2) -----
    use_sparse = n_v * n_a >= _SPARSE_PAIRING_MIN_ENTRIES and 0.0 <= r_max < L / 2.0
    if use_sparse:
        try:
            matched_edges = _pair_vortices_sparse(vx, vy, ax, ay, L, r_max)
        except ValueError:
            logger.debug(
                "pair_vortices: sparse full matching infeasible; "
                "falling back to dense solver."
            )
            matched_edges = _pair_vortices_dense(vx, vy, ax, ay, L, r_max)
    else:
        matched_edges = _pair_vortices_dense(vx, vy, ax, ay, L, r_max)

    # ----- steps 4–5: classify matches vs unmatched -----
    matched_v: set[int] = set()
    matched_a: set[int] = set()
    pairs: list[dict] = []

    for i, j, separation_r in matched_edges:
        v_id = vortices[i]["vortex"]["id"]
        a_id = antivortices[j]["vortex"]["id"]
        pair_token = _make_pair_token(
            vortex_id=v_id,
            antivortex_id=a_id,
            separation_r=separation_r,
            r_max_used=float(r_max),
            provenance=provenance,
        )
        pairs.append(pair_token)
        matched_v.add(i)
        matched_a.add(j)

    unmatched_v_ids = [
        vortices[i]["vortex"]["id"] for i in range(n_v) if i not in matched_v
    ]
    unmatched_a_ids = [
        antivortices[j]["vortex"]["id"] for j in range(n_a) if j not in matched_a
    ]

    if unmatched_v_ids:
        logger.info("Unmatched vortex ids: %s", unmatched_v_ids)
    if unmatched_a_ids:
        logger.info("Unmatched antivortex ids: %s", unmatched_a_ids)

    # ----- pairing fraction (SPEC_ALGORITHMS §2, SPEC_METRICS §1.3) -----
    total_defects = n_v + n_a
    f_paired = (2.0 * len(pairs)) / total_defects if total_defects > 0 else 0.0

    logger.debug(
        "pair_vortices: %d vortices, %d antivortices → %d pairs "
        "(f_paired=%.3f, r_max=%.2f).",
        n_v,
        n_a,
        len(pairs),
        f_paired,
        r_max,
    )

    return {
        "pairs": pairs,
        "unmatched_vortex_ids": unmatched_v_ids,
        "unmatched_antivortex_ids": unmatched_a_ids,
        "f_paired": f_paired,
    }


def minimum_image_distance(
    px: float,
    py: float,
    qx: float,
    qy: float,
    L: int,
) -> float:
    """Minimum-image pair separation on an L×L PBC lattice (SPEC_FORMULAE §5).

    r_x = min(|px − qx|, L − |px − qx|)
    r_y = min(|py − qy|, L − |py − qy|)
    r   = sqrt(r_x² + r_y²)
    """
    dx = abs(px - qx)
    dy = abs(py - qy)
    rx = min(dx, L - dx)
    ry = min(dy, L - dy)
    return math.sqrt(rx * rx + ry * ry)


def wrap_periodic_coords(coords: np.ndarray, L: float) -> np.ndarray:
    """Wrap coordinates into [0, L) for periodic cKDTree queries.

    Clamps values >= L to 0.0 to guard against IEEE-754 rounding of tiny
    negative values (e.g. ``np.mod(-1e-17, L) == L``).
    """
    wrapped = np.mod(coords, L)
    wrapped[wrapped >= L] = 0.0
    return wrapped


def extract_and_pair_tokens(
    theta: np.ndarray,
    provenance: dict[str, Any],
    *,
    L: int | None = None,
    r_max: float | None = None,
    on_validation_error: Callable[[int, dict, Exception], None] | None = None,
) -> tuple[list[dict], dict, list[dict]]:
    """Extract vortices, pair opposite charges, and schema-validate all tokens."""
    from topostream.extract.vortices import extract_vortices
    from topostream.io.schema_validate import validate_token

    lattice_L = provenance["L"] if L is None else L
    vortex_tokens = extract_vortices(theta, provenance)
    vortices = [t for t in vortex_tokens if t["vortex"]["charge"] == +1]
    antivortices = [t for t in vortex_tokens if t["vortex"]["charge"] == -1]
    pair_result = pair_vortices(
        vortices,
        antivortices,
        lattice_L,
        r_max=r_max,
        provenance=provenance,
    )
    all_tokens = vortex_tokens + pair_result["pairs"]
    try:
        for _i, tok in enumerate(all_tokens):
            validate_token(tok)
    except Exception as e:
        if on_validation_error is not None:
            on_validation_error(_i, tok, e)
        raise
    return vortex_tokens, pair_result, all_tokens


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _pair_vortices_dense(
    vx: np.ndarray,
    vy: np.ndarray,
    ax: np.ndarray,
    ay: np.ndarray,
    L: int,
    r_max: float,
) -> list[tuple[int, int, float]]:
    """Solve periodic min-cost pairing with a dense cost matrix and Hungarian solver."""
    dx = np.abs(vx[:, None] - ax[None, :])
    dy = np.abs(vy[:, None] - ay[None, :])
    rx = np.minimum(dx, L - dx)
    ry = np.minimum(dy, L - dy)
    cost = np.sqrt(rx * rx + ry * ry)

    # Mask entries beyond r_max (SPEC_ALGORITHMS §2.2)
    cost_masked = np.where(cost > r_max, _INF_COST, cost)

    # Solve (SPEC_ALGORITHMS §2.3)
    row_ind, col_ind = linear_sum_assignment(cost_masked)

    matched: list[tuple[int, int, float]] = []
    for i, j in zip(row_ind, col_ind, strict=True):
        if cost_masked[i, j] >= _INF_COST:
            # Assigned but penalised → treat as unmatched (SPEC_ALGORITHMS §2.4)
            continue
        matched.append((int(i), int(j), float(cost[i, j])))
    return matched


def _pair_vortices_sparse(
    vx: np.ndarray,
    vy: np.ndarray,
    ax: np.ndarray,
    ay: np.ndarray,
    L: int,
    r_max: float,
) -> list[tuple[int, int, float]]:
    """Solve periodic min-cost pairing via cKDTree radius queries and sparse matching.

    Raises ValueError if no full matching of size ``min(len(vx), len(ax))``
    exists within ``r_max`` so the caller can fall back to ``_pair_vortices_dense``.
    """
    box = float(L)
    vx_mod = wrap_periodic_coords(vx, box)
    vy_mod = wrap_periodic_coords(vy, box)
    ax_mod = wrap_periodic_coords(ax, box)
    ay_mod = wrap_periodic_coords(ay, box)

    v_coords = np.column_stack((vx_mod, vy_mod))
    a_coords = np.column_stack((ax_mod, ay_mod))

    v_tree = cKDTree(v_coords, boxsize=box)
    a_tree = cKDTree(a_coords, boxsize=box)
    coo = v_tree.sparse_distance_matrix(
        a_tree,
        max_distance=r_max,
        output_type="coo_matrix",
    )

    if coo.nnz == 0:
        return []

    n_v = len(vx)
    n_a = len(ax)
    if coo.nnz < min(n_v, n_a):
        raise ValueError("no full matching exists")

    # Shift weights by +1.0 so zero-distance (r == 0.0) edges stay strictly
    # positive and are not dropped when constructing the CSR graph.
    graph = csr_matrix(
        (coo.data + 1.0, (coo.row, coo.col)),
        shape=(n_v, n_a),
    )
    row_ind, col_ind = min_weight_full_bipartite_matching(graph)

    return [
        (
            int(i),
            int(j),
            minimum_image_distance(
                float(vx_mod[i]),
                float(vy_mod[i]),
                float(ax_mod[j]),
                float(ay_mod[j]),
                L,
            ),
        )
        for i, j in zip(row_ind, col_ind, strict=True)
    ]


def _make_pair_token(
    *,
    vortex_id: str,
    antivortex_id: str,
    separation_r: float,
    r_max_used: float,
    provenance: dict[str, Any],
) -> dict:
    """Build a schema-compliant pair token.

    pair_id convention (from agents/03_pairing.md):
        ``"pair_{vortex_id}_{antivortex_id}"``
    """
    pair_id = f"pair_{vortex_id}_{antivortex_id}"
    return {
        "schema_version": "1.1.0",
        "token_type": "pair",
        "provenance": provenance,
        "pair": {
            "pair_id": pair_id,
            "vortex_id": vortex_id,
            "antivortex_id": antivortex_id,
            "separation_r": separation_r,
            "r_max_used": r_max_used,
        },
    }


def _empty_result(
    vortices: list[dict],
    antivortices: list[dict],
) -> dict:
    """Return value when one or both defect lists are empty."""
    return {
        "pairs": [],
        "unmatched_vortex_ids": [v["vortex"]["id"] for v in vortices],
        "unmatched_antivortex_ids": [a["vortex"]["id"] for a in antivortices],
        "f_paired": 0.0,
    }
