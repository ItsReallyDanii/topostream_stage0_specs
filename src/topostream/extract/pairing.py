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
from scipy.sparse import csr_matrix, eye, hstack
from scipy.sparse.csgraph import min_weight_full_bipartite_matching
from scipy.spatial import cKDTree

logger = logging.getLogger(__name__)

# Sentinel used to mask entries beyond r_max (SPEC_ALGORITHMS §2 step 2).
_INF_COST = 1e9

# Minimum dense matrix size (n_v * n_a) before using the sparse periodic solver.
_SPARSE_PAIRING_MIN_ENTRIES = 50_000

# Progressive sparse radius expansion parameters.
_PROGRESSIVE_RADIUS_INIT_FACTOR = 5.0
_PROGRESSIVE_RADIUS_GROWTH_FACTOR = 1.5
_DUAL_RELAX_TOL = 1e-12
_CERT_BOUND_TOL = 1e-9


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
    use_sparse = n_v * n_a >= _SPARSE_PAIRING_MIN_ENTRIES and r_max >= 0.0
    if use_sparse:
        try:
            matched_edges = _pair_vortices_sparse(vx, vy, ax, ay, L, r_max)
        except ValueError:
            logger.debug(
                "pair_vortices: sparse optimality not certified within L / 2.0 "
                "for r_max=%.3f; falling back to dense solver.",
                r_max,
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
    """Solve exact periodic min-cost pairing via progressive sparse radius expansion.

    Starts from a local radius scaled to the mean inter-defect spacing and
    expands by ``1.5x`` up to ``min(r_max, L / 2.0)``.  After each sparse
    full-matching solve at radius ``R < r_max``, an exact dual-potential
    optimality certificate verifies that no omitted edge with distance ``> R``
    can reduce total cost.

    Partial matchings (e.g., isolated defects with no partner within ``r_max``)
    are solved directly on the sparse graph at ``R == r_max`` using ``_INF_COST``
    dummy edges without falling back to ``_pair_vortices_dense``.

    Raises ValueError only if ``r_max > L / 2.0`` and expansion reaches
    ``L / 2.0`` without certifying global optimality, signalling the caller to
    fall back to ``_pair_vortices_dense``.
    """
    box = float(L)
    r_max_f = float(r_max)
    vx_mod = wrap_periodic_coords(vx, box)
    vy_mod = wrap_periodic_coords(vy, box)
    ax_mod = wrap_periodic_coords(ax, box)
    ay_mod = wrap_periodic_coords(ay, box)

    n_v = len(vx)
    n_a = len(ax)
    if n_v == 0 or n_a == 0:
        return []

    # Orient so n_row <= n_col; symmetry of minimum-image distance preserves
    # exact optimality while simplifying dual bounds and dummy augmentation.
    swapped = n_v > n_a
    if swapped:
        row_coords = np.column_stack((ax_mod, ay_mod))
        col_coords = np.column_stack((vx_mod, vy_mod))
        n_row, n_col = n_a, n_v
    else:
        row_coords = np.column_stack((vx_mod, vy_mod))
        col_coords = np.column_stack((ax_mod, ay_mod))
        n_row, n_col = n_v, n_a

    row_tree = cKDTree(row_coords, boxsize=box)
    col_tree = cKDTree(col_coords, boxsize=box)

    sparse_limit = min(r_max_f, box / 2.0)
    r_init = _PROGRESSIVE_RADIUS_INIT_FACTOR * math.sqrt((box * box) / max(n_v, n_a, 1))
    radius = min(r_init, sparse_limit)

    while True:
        at_rmax = radius >= r_max_f
        at_sparse_limit = radius >= sparse_limit

        coo = row_tree.sparse_distance_matrix(
            col_tree,
            max_distance=radius,
            output_type="coo_matrix",
        )

        if coo.nnz == 0:
            if at_rmax:
                return []
            if at_sparse_limit:
                raise ValueError("sparse optimality not certified within L / 2.0")
            radius = min(radius * _PROGRESSIVE_RADIUS_GROWTH_FACTOR, sparse_limit)
            continue

        # Shift weights by +1.0 in-place so zero-distance (r == 0.0) edges stay
        # strictly positive and are not dropped when constructing the CSR graph.
        coo.data += 1.0
        graph = csr_matrix(
            (coo.data, (coo.row, coo.col)),
            shape=(n_row, n_col),
        )
        del coo

        row_ind: np.ndarray | None = None
        col_ind: np.ndarray | None = None
        if graph.nnz >= n_row:
            try:
                row_ind, col_ind = min_weight_full_bipartite_matching(graph)
            except ValueError:
                row_ind = None

        if row_ind is not None and col_ind is not None:
            if at_rmax:
                return _format_sparse_matches(
                    row_ind,
                    col_ind,
                    vx_mod,
                    vy_mod,
                    ax_mod,
                    ay_mod,
                    L,
                    swapped,
                )
            if _certify_sparse_optimality(graph, row_ind, col_ind, radius):
                return _format_sparse_matches(
                    row_ind,
                    col_ind,
                    vx_mod,
                    vy_mod,
                    ax_mod,
                    ay_mod,
                    L,
                    swapped,
                )
        elif at_rmax:
            # All edges within r_max are materialized; solve exact partial
            # matching directly using sparse _INF_COST dummy edges.
            p_row, p_col = _solve_sparse_partial_matching(graph, n_row)
            real_mask = p_col < n_col
            return _format_sparse_matches(
                p_row[real_mask],
                p_col[real_mask],
                vx_mod,
                vy_mod,
                ax_mod,
                ay_mod,
                L,
                swapped,
            )

        if at_sparse_limit:
            raise ValueError("sparse optimality not certified within L / 2.0")

        radius = min(radius * _PROGRESSIVE_RADIUS_GROWTH_FACTOR, sparse_limit)


def _solve_sparse_partial_matching(
    graph: csr_matrix,
    n_row: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Solve partial min-cost matching on ``graph`` via sparse ``_INF_COST`` dummies.

    Appends ``n_row`` slack columns where row ``i`` connects to dummy column
    ``n_col + i`` with weight ``_INF_COST + 1.0`` (matching the ``+1.0`` shift
    on real edges).  Every row is guaranteed a feasible assignment, so
    ``min_weight_full_bipartite_matching`` always succeeds and matches the
    exact dense ``_INF_COST``-masked objective.
    """
    dummy = eye(n_row, format="csr", dtype=np.float64) * (_INF_COST + 1.0)
    augmented = hstack([graph, dummy], format="csr")
    return min_weight_full_bipartite_matching(augmented)


def _certify_sparse_optimality(
    graph: csr_matrix,
    row_ind: np.ndarray,
    col_ind: np.ndarray,
    radius: float,
) -> bool:
    """Certify global optimality of a sparse full matching via dual potentials.

    Given an optimal matching ``(row_ind, col_ind)`` on the ``(n_row, n_col)``
    CSR graph (with ``n_row <= n_col`` and edge weights ``d_ij + 1.0`` for all
    pairs with ``d_ij <= radius``), computes shortest-path column potentials
    ``v = p`` on the residual graph from a zero-weight super-source and sets
    ``u_i = d_{i, pi(i)} - v_{pi(i)}``.

    By LP duality, if ``u_i + v_j <= d_ij`` on all present edges, ``v_j = 0``
    on all unmatched columns, and ``max(u) + max(v) <= radius``, then
    ``u_i + v_j <= radius < d_ij`` for every omitted edge, certifying that the
    matching is globally optimal for any ``r_max >= radius``.
    """
    n_row, n_col = graph.shape
    pi = np.empty(n_row, dtype=np.intp)
    pi[row_ind] = col_ind

    inv_pi = np.full(n_col, -1, dtype=np.intp)
    inv_pi[col_ind] = row_ind

    matched_w = np.asarray(graph[row_ind, col_ind], dtype=np.float64).ravel()
    md_plus_1 = np.empty(n_row, dtype=np.float64)
    md_plus_1[row_ind] = matched_w

    indptr = graph.indptr
    indices = graph.indices
    data = graph.data
    row_lengths = np.diff(indptr)

    p = np.zeros(n_col, dtype=np.float64)
    frontier_rows = np.arange(n_row, dtype=np.intp)
    converged = False

    for iters in range(1, n_col + 1):
        if frontier_rows.size == 0:
            converged = True
            break

        if iters == 1:
            cand = data - np.repeat(md_plus_1, row_lengths)
            dst_e = indices
        else:
            starts = indptr[frontier_rows]
            lengths = row_lengths[frontier_rows]
            total = int(lengths.sum())
            if total == 0:
                converged = True
                break
            cum = np.cumsum(lengths)
            edge_idx = np.repeat(starts, lengths) + (
                np.arange(total, dtype=np.intp) - np.repeat(cum - lengths, lengths)
            )
            cand = (
                np.repeat(p[pi[frontier_rows]] - md_plus_1[frontier_rows], lengths)
                + data[edge_idx]
            )
            dst_e = indices[edge_idx]

        imp = cand < p[dst_e] - _DUAL_RELAX_TOL
        if not np.any(imp):
            converged = True
            break

        imp_dst = dst_e[imp]
        np.minimum.at(p, imp_dst, cand[imp])
        changed_cols = np.unique(imp_dst)
        next_rows = inv_pi[changed_cols]
        frontier_rows = next_rows[next_rows >= 0]

    if not converged:
        return False

    if n_row < n_col and np.any(p[inv_pi < 0] < -_DUAL_RELAX_TOL):
        return False

    u = (md_plus_1 - 1.0) - p[pi]
    bound = float(np.max(u) + np.max(p))
    return bound <= radius - _CERT_BOUND_TOL


def _format_sparse_matches(
    row_ind: np.ndarray,
    col_ind: np.ndarray,
    vx_mod: np.ndarray,
    vy_mod: np.ndarray,
    ax_mod: np.ndarray,
    ay_mod: np.ndarray,
    L: int,
    swapped: bool,
) -> list[tuple[int, int, float]]:
    """Convert matched sparse indices back to ``(vortex_idx, antivortex_idx, r)``."""
    v_indices = col_ind if swapped else row_ind
    a_indices = row_ind if swapped else col_ind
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
        for i, j in zip(v_indices, a_indices, strict=True)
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
