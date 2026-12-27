"""
src/topostream/aggregate/confidence.py
========================================
Multi-seed aggregation for vortex confidence and condition-level stability.

Implements SPEC_UQ §3:
    confidence = clip(1 − σ_count / max(μ_count, ε), 0, 1)

Two outputs:
  A) Condition-level global_detection_stability — scalar per (model, L, T).
  B) Per-vortex confidence — fraction of seeds in which a same-charge vortex
     is re-detected at the same location (within tolerance, minimum-image PBC).

No speculative tracker.  No heavy redesign.
"""

from __future__ import annotations

import json
import logging
import math
import os
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from topostream.extract.pairing import minimum_image_distance, wrap_periodic_coords
from topostream.io.json_utils import json_default

logger = logging.getLogger(__name__)

# Default match tolerance in plaquette (lattice) units.
DEFAULT_MATCH_TOLERANCE: float = 1.0

# Epsilon to avoid division by zero in stability formula.
_EPS: float = 1e-12

# Allowed provenance.model values (from schemas/topology_event_stream.schema.json).
ALLOWED_MODELS: frozenset[str] = frozenset({"XY", "clock6", "map_mode"})

# Reusable JSON encoders to avoid per-call encoder construction and unbuffered writes.
# Omit indent on _AGGREGATE_JSON_ENCODER so CPython uses its C _json.make_encoder fast path.
_AGGREGATE_JSON_ENCODER = json.JSONEncoder(default=json_default)
_TOKEN_JSON_ENCODER = json.JSONEncoder(default=json_default)


def _validate_model_name(model: Any) -> str:
    """Validate provenance.model against allowed schema identifiers.

    Rejects non-string/empty values, path separators, drive prefixes,
    null bytes, ``..`` segments, and models outside ``ALLOWED_MODELS``.
    """
    if not isinstance(model, str) or not model:
        raise ValueError(
            f"Invalid provenance.model: expected non-empty string, got {model!r}"
        )
    if model in ALLOWED_MODELS:
        return model
    if (
        "/" in model
        or "\\" in model
        or "\x00" in model
        or ":" in model
        or os.path.splitdrive(model)[0]
        or ".." in Path(model).parts
    ):
        raise ValueError(
            f"Invalid provenance.model {model!r}: path traversal or separator characters are not allowed"
        )
    raise ValueError(
        f"Unsupported provenance.model {model!r}; allowed models: {sorted(ALLOWED_MODELS)}"
    )


def _validate_condition_params(L: Any, T: Any, seed: Any | None = None) -> tuple[int, float]:
    """Validate numeric condition parameters interpolated into output filenames."""
    if isinstance(L, bool) or not isinstance(L, int) or L <= 0:
        raise ValueError(f"Invalid provenance.L: expected positive int, got {L!r}")
    if isinstance(T, bool) or not isinstance(T, (int, float)) or not math.isfinite(float(T)):
        raise ValueError(f"Invalid provenance.T: expected finite number, got {T!r}")
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
        raise ValueError(f"Invalid provenance.seed: expected int, got {seed!r}")
    return L, float(T)


def _resolve_contained_path(base_dir: Path, filename: str) -> Path:
    """Resolve *filename* inside *base_dir* and enforce direct containment.

    Resolves both *base_dir* and the target path (following symlinks) and
    raises ``ValueError`` if the resolved path escapes *base_dir* or is not
    a direct child of *base_dir*.
    """
    resolved_base = base_dir.resolve()
    candidate = (resolved_base / filename).resolve()
    if not candidate.is_relative_to(resolved_base) or candidate.parent != resolved_base:
        raise ValueError(
            f"Resolved path {candidate} escapes results directory {resolved_base}"
        )
    return candidate


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def aggregate_results_dir(
    results_dir: str | Path,
    match_tolerance: float = DEFAULT_MATCH_TOLERANCE,
) -> dict[tuple[str, int, float], dict]:
    """Aggregate all per-seed token files in *results_dir*.

    Scans for ``tokens_*.jsonl`` files, groups vortex tokens by
    (model, L, T), computes condition-level stability and per-vortex
    confidence, and writes aggregate artifacts back to *results_dir*.

    Returns
    -------
    dict[(model, L, T)] -> condition_summary dict
    """
    results_dir = Path(results_dir)
    token_files = sorted(
        f for f in results_dir.glob("tokens_*.jsonl")
        if not f.name.startswith("tokens_aggregated_")
    )
    if not token_files:
        logger.warning("No token files found in %s", results_dir)
        return {}

    # Collect vortex tokens grouped by condition key and cache tokens per resolved
    # file path (parsed dicts for vortex tokens, raw stripped strings for unmodified
    # non-vortex tokens) so _update_token_files avoids re-reading and re-encoding.
    condition_seeds: dict[tuple[str, int, float], dict[int, list[dict]]] = defaultdict(
        lambda: defaultdict(list)
    )
    parsed_tokens_by_file: dict[Path, list[dict | str]] = {}

    for tf in token_files:
        file_tokens: list[dict | str] = []
        validated_prov: dict[tuple[Any, ...], list[dict]] = {}
        with tf.open() as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                if '"vortex"' not in line and "\\u" not in line:
                    file_tokens.append(line)
                    continue
                tok = json.loads(line)
                if tok.get("token_type") != "vortex":
                    file_tokens.append(line)
                    continue
                file_tokens.append(tok)
                prov = tok.get("provenance")
                if not isinstance(prov, dict):
                    raise ValueError("Token missing valid 'provenance' object")
                raw_model = prov.get("model")
                raw_L = prov.get("L")
                raw_T = prov.get("T")
                raw_seed = prov.get("seed")
                prov_cache_key: tuple[Any, ...] | None = (
                    type(raw_model),
                    raw_model,
                    type(raw_L),
                    raw_L,
                    type(raw_T),
                    raw_T,
                    type(raw_seed),
                    raw_seed,
                )
                try:
                    target_list = validated_prov.get(prov_cache_key)
                except TypeError:
                    target_list = None
                    prov_cache_key = None
                if target_list is None:
                    model = _validate_model_name(raw_model)
                    L, T = _validate_condition_params(raw_L, raw_T, raw_seed)
                    key = (model, L, T)
                    seed = prov["seed"]
                    target_list = condition_seeds[key][seed]
                    if prov_cache_key is not None and raw_seed is not None:
                        validated_prov[prov_cache_key] = target_list
                target_list.append(tok)
        parsed_tokens_by_file[tf.resolve()] = file_tokens

    results: dict[tuple[str, int, float], dict] = {}

    for cond_key in sorted(condition_seeds.keys()):
        seeds_dict = condition_seeds.pop(cond_key)
        model, L, T = cond_key
        summary = compute_condition_aggregate(
            seeds_dict, model=model, L=L, T=T,
            match_tolerance=match_tolerance,
        )
        results[cond_key] = summary

        # Write condition-level aggregate artifact.
        agg_file = _resolve_contained_path(
            results_dir, f"aggregate_{model}_{L}x{L}_T{T:.4f}.json",
        )
        with agg_file.open("w") as f:
            f.write(_AGGREGATE_JSON_ENCODER.encode(summary))
        logger.info("Wrote aggregate: %s", agg_file.name)

        # Update per-seed token files with real confidence values.
        _update_token_files(
            results_dir,
            cond_key,
            summary,
            seeds_dict,
            parsed_tokens_by_file=parsed_tokens_by_file,
        )

    return results


def compute_condition_aggregate(
    seeds_dict: dict[int, list[dict]],
    *,
    model: str,
    L: int,
    T: float,
    match_tolerance: float = DEFAULT_MATCH_TOLERANCE,
) -> dict[str, Any]:
    """Compute condition-level stability and per-vortex confidence.

    Parameters
    ----------
    seeds_dict :
        Mapping from seed -> list of vortex tokens for that seed.
    model, L, T :
        Condition identifiers.
    match_tolerance :
        Maximum minimum-image distance (plaquette units) for two
        same-charge vortices to be considered the same detection.

    Returns
    -------
    dict with keys: model, L, T, N_seeds, mu_vortex_count,
    sigma_vortex_count, global_detection_stability, n_consensus_clusters,
    consensus_vortices (list of consensus vortex dicts with confidence).

    Notes
    -----
    Single-seed degeneracy: when N_seeds == 1, every detected vortex
    trivially gets confidence = 1.0 and global_detection_stability = 1.0.
    This is mathematically correct but does NOT indicate reliability —
    it simply means there is no cross-seed evidence to lower confidence.
    Downstream consumers should check N_seeds before interpreting
    confidence as evidence of robustness.
    """
    seeds = sorted(seeds_dict.keys())
    N_seeds = len(seeds)

    # --- A) Condition-level global detection stability ---
    counts = np.array([len(seeds_dict[s]) for s in seeds], dtype=np.float64)
    mu_count = float(np.mean(counts))
    sigma_count = float(np.std(counts, ddof=0))  # population std, matches spec
    global_detection_stability = float(
        np.clip(1.0 - sigma_count / max(mu_count, _EPS), 0.0, 1.0)
    )

    # --- B) Per-vortex confidence via consensus clustering ---
    consensus = compute_per_vortex_confidence(
        seeds_dict, L=L, match_tolerance=match_tolerance,
    )

    return {
        "model": model,
        "L": L,
        "T": T,
        "N_seeds": N_seeds,
        "mu_vortex_count": mu_count,
        "sigma_vortex_count": sigma_count,
        "global_detection_stability": global_detection_stability,
        "n_consensus_clusters": len(consensus),
        "consensus_vortices": consensus,
    }


def compute_per_vortex_confidence(
    seeds_dict: dict[int, list[dict]],
    *,
    L: int,
    match_tolerance: float = DEFAULT_MATCH_TOLERANCE,
) -> list[dict]:
    """Compute per-vortex confidence only (no condition summary).

    Returns list of consensus vortex dicts, each with a ``confidence``
    field = fraction of seeds that detected this vortex.
    """
    seeds = sorted(seeds_dict.keys())
    N_seeds = len(seeds)

    all_vortices: list[dict] = []
    for seed in seeds:
        for tok in seeds_dict[seed]:
            v = tok["vortex"]
            all_vortices.append({
                "x": v["x"],
                "y": v["y"],
                "charge": v["charge"],
                "strength": v["strength"],
                "seed": seed,
                "id": v["id"],
            })

    return _build_consensus_clusters(
        all_vortices, L=L, match_tolerance=match_tolerance, N_seeds=N_seeds,
    )


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _build_consensus_clusters(
    all_vortices: list[dict],
    *,
    L: int,
    match_tolerance: float,
    N_seeds: int,
) -> list[dict]:
    """Greedy consensus clustering of vortex detections across seeds.

    Algorithm:
    1. Separate vortices by charge (same-charge matching only).
    2. For each charge group, greedily cluster:
       - Take the first unassigned vortex as a cluster anchor.
       - Match all unassigned vortices from OTHER seeds that are within
         match_tolerance of the ANCHOR position (not a moving centroid).
       - Each seed contributes at most one member to a cluster.
       - Confidence = n_members / N_seeds.
    3. Return cluster centroids with confidence values.

    The anchor-based matching ensures results are invariant to the order
    in which seeds are processed.  Mean position is computed after all
    members are collected, purely for output — it does not affect matching.

    Conservative: simple greedy, no iterative EM.
    """
    clusters: list[dict] = []
    box_L = float(L)
    search_r = match_tolerance * (1.0 + _EPS) + _EPS

    for charge_val in [+1, -1]:
        candidates = [
            v for v in all_vortices if v["charge"] == charge_val
        ]
        if not candidates:
            continue

        all_neighbors = None
        if match_tolerance >= 0.0:
            coords = wrap_periodic_coords(
                np.array([(v["x"], v["y"]) for v in candidates], dtype=np.float64),
                box_L,
            )
            tree = cKDTree(coords, boxsize=[box_L, box_L])
            all_neighbors = tree.query_ball_point(coords, r=search_r)
        assigned = [False] * len(candidates)

        for i, cand in enumerate(candidates):
            if assigned[i]:
                continue

            # Start a new cluster with this vortex as the ANCHOR.
            assigned[i] = True
            member_seeds = {cand["seed"]}
            sum_x = float(cand["x"])
            sum_y = float(cand["y"])
            sum_strength = float(cand["strength"])
            n_members = 1

            # Anchor position — fixed for matching (never updated).
            ax, ay = cand["x"], cand["y"]

            # Find matches from other seeds against the anchor.
            if all_neighbors is not None:
                neighbor_indices = all_neighbors[i]
                if len(neighbor_indices) > 1:
                    neighbor_indices.sort()
                for j in neighbor_indices:
                    if j <= i or assigned[j]:
                        continue
                    other = candidates[j]
                    if other["seed"] in member_seeds:
                        # Same seed — do not merge (each seed contributes once).
                        continue
                    dist = minimum_image_distance(ax, ay, other["x"], other["y"], L)
                    if dist <= match_tolerance:
                        sum_x += float(other["x"])
                        sum_y += float(other["y"])
                        sum_strength += float(other["strength"])
                        n_members += 1
                        assigned[j] = True
                        member_seeds.add(other["seed"])

            confidence = n_members / N_seeds
            mean_strength = sum_strength / n_members

            # Compute mean position for output only (does not affect matching).
            mean_x = sum_x / n_members
            mean_y = sum_y / n_members

            clusters.append({
                "x": mean_x,
                "y": mean_y,
                "charge": charge_val,
                "strength": mean_strength,
                "confidence": confidence,
                "n_detections": n_members,
                "detection_seeds": sorted(member_seeds),
            })

    return clusters


def _build_centroid_index(
    consensus: list[dict],
    L: int,
) -> dict[int, tuple[cKDTree | None, list[dict]]]:
    """Build per-charge periodic cKDTree indices over consensus centroids.

    Preserves the original order of clusters within each charge group so
    exact distance ties break identically to linear scan order.
    """
    by_charge: dict[int, list[dict]] = defaultdict(list)
    for c in consensus:
        by_charge[c["charge"]].append(c)

    box_L = float(L)
    index: dict[int, tuple[cKDTree | None, list[dict]]] = {}
    for charge, charge_clusters in by_charge.items():
        if len(charge_clusters) == 1:
            index[charge] = (None, charge_clusters)
        else:
            coords = wrap_periodic_coords(
                np.array(
                    [(c["x"], c["y"]) for c in charge_clusters],
                    dtype=np.float64,
                ),
                box_L,
            )
            index[charge] = (cKDTree(coords, boxsize=[box_L, box_L]), charge_clusters)
    return index


def _update_token_files(
    results_dir: Path,
    cond_key: tuple[str, int, float],
    summary: dict,
    seeds_dict: dict[int, list[dict]],
    parsed_tokens_by_file: dict[Path, list[dict | str]] | None = None,
) -> None:
    """Write aggregated token files with updated vortex.confidence values.

    Non-destructive: original ``tokens_*.jsonl`` files are left untouched.
    Aggregated versions are written as ``tokens_aggregated_*.jsonl``.

    For each vortex token, the best-matching consensus cluster's confidence
    replaces the default 1.0 value.  Non-vortex tokens (pairs, sweep_deltas)
    are passed through unchanged.
    """
    results_dir = Path(results_dir)
    model, L, T = cond_key
    model = _validate_model_name(model)
    L, T = _validate_condition_params(L, T)
    consensus = summary["consensus_vortices"]
    centroid_index = _build_centroid_index(consensus, L)
    box_L = float(L)
    encode_token = _TOKEN_JSON_ENCODER.encode

    for seed, _ in seeds_dict.items():
        _validate_condition_params(L, T, seed)
        src_file = _resolve_contained_path(
            results_dir, f"tokens_{model}_{L}x{L}_T{T:.4f}_seed{seed:04d}.jsonl",
        )
        if not src_file.exists():
            continue

        dst_file = _resolve_contained_path(
            results_dir, f"tokens_aggregated_{model}_{L}x{L}_T{T:.4f}_seed{seed:04d}.jsonl",
        )

        cached_tokens = (
            parsed_tokens_by_file.pop(src_file, None)
            if parsed_tokens_by_file is not None
            else None
        )
        vortices_by_charge: dict[int, list[tuple[dict, float, float]]] = defaultdict(list)
        if cached_tokens is not None:
            tokens: list[dict | str] = cached_tokens
            for tok in tokens:
                if isinstance(tok, dict) and tok.get("token_type") == "vortex":
                    v = tok["vortex"]
                    vortices_by_charge[v["charge"]].append((tok, v["x"], v["y"]))
        else:
            tokens = []
            with src_file.open() as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    if '"vortex"' not in line and "\\u" not in line:
                        tokens.append(line)
                        continue
                    tok = json.loads(line)
                    if tok.get("token_type") == "vortex":
                        tokens.append(tok)
                        v = tok["vortex"]
                        vortices_by_charge[v["charge"]].append((tok, v["x"], v["y"]))
                    else:
                        tokens.append(line)

        for charge, items in vortices_by_charge.items():
            entry = centroid_index.get(charge)
            if entry is None:
                for tok, _, _ in items:
                    tok["vortex"]["confidence"] = 0.0
                continue

            tree, charge_clusters = entry
            if tree is None:
                # Single consensus cluster for this charge: index directly.
                conf = charge_clusters[0]["confidence"]
                for tok, _, _ in items:
                    tok["vortex"]["confidence"] = conf
                continue

            q_coords = wrap_periodic_coords(
                np.array([(x, y) for _, x, y in items], dtype=np.float64),
                box_L,
            )
            dists, idxs = tree.query(q_coords, k=2)

            for m, (tok, x, y) in enumerate(items):
                d1 = float(dists[m, 0])
                d2 = float(dists[m, 1])
                tie_radius = d1 * (1.0 + _EPS) + _EPS
                if d2 <= tie_radius:
                    cand_indices = tree.query_ball_point(q_coords[m], r=tie_radius)
                    cand_indices.sort()
                    best_dist = float("inf")
                    best_conf = 0.0
                    for idx in cand_indices:
                        c = charge_clusters[idx]
                        dist = minimum_image_distance(x, y, c["x"], c["y"], L)
                        if dist < best_dist:
                            best_dist = dist
                            best_conf = c["confidence"]
                    tok["vortex"]["confidence"] = best_conf
                else:
                    tok["vortex"]["confidence"] = charge_clusters[int(idxs[m, 0])]["confidence"]

        payload = (
            "\n".join([tok if isinstance(tok, str) else encode_token(tok) for tok in tokens]) + "\n"
            if tokens
            else ""
        )
        with dst_file.open("w") as f:
            f.write(payload)
