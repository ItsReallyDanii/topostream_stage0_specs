"""
tests/test_aggregate_confidence.py
====================================
Tests for multi-seed vortex aggregation (SPEC_UQ §3).

Covers:
  - Perfect repeatability across seeds → confidence 1.0
  - One missed detection across 4 seeds → confidence 0.75
  - Opposite charges do not merge
  - Periodic wrap matching works across boundaries
  - global_detection_stability matches expected formula
  - No schema breakage for updated token outputs
  - Edge cases: single seed, zero vortices
"""

from __future__ import annotations

import json
import math
import tempfile
from pathlib import Path

import numpy as np
import pytest

from topostream.aggregate.confidence import (
    compute_condition_aggregate,
    compute_per_vortex_confidence,
    minimum_image_distance,
    aggregate_results_dir,
)
from topostream.io.schema_validate import validate_token
from tests.helpers import make_provenance, make_vortex_token


# ---------------------------------------------------------------------------
# Tests: minimum_image_distance (PBC)
# ---------------------------------------------------------------------------

class TestMinimumImageDistance:
    """PBC distance function used for vortex matching."""

    def test_same_point(self):
        assert minimum_image_distance(5.5, 5.5, 5.5, 5.5, 16) == 0.0

    def test_simple_distance(self):
        d = minimum_image_distance(1.5, 1.5, 3.5, 1.5, 16)
        assert abs(d - 2.0) < 1e-12

    def test_periodic_wrap_x(self):
        """Point near right edge and point near left edge should be close."""
        L = 16
        d = minimum_image_distance(0.5, 5.5, 15.5, 5.5, L)
        # Direct distance: 15.0. Wrapped: 16 - 15 = 1.0
        assert abs(d - 1.0) < 1e-12

    def test_periodic_wrap_y(self):
        """Point near top edge and point near bottom edge should be close."""
        L = 16
        d = minimum_image_distance(5.5, 0.5, 5.5, 15.5, L)
        assert abs(d - 1.0) < 1e-12

    def test_periodic_wrap_diagonal(self):
        """Both axes wrap simultaneously."""
        L = 16
        d = minimum_image_distance(0.5, 0.5, 15.5, 15.5, L)
        expected = math.sqrt(1.0 + 1.0)  # sqrt(2)
        assert abs(d - expected) < 1e-12

    def test_midpoint_not_wrapped(self):
        """Distance within L/2 should not be wrapped."""
        L = 16
        d = minimum_image_distance(3.5, 3.5, 7.5, 3.5, L)
        assert abs(d - 4.0) < 1e-12


# ---------------------------------------------------------------------------
# Tests: Perfect repeatability → confidence 1.0
# ---------------------------------------------------------------------------

class TestPerfectRepeatability:
    """When all seeds detect the same vortex at the same location,
    confidence must be 1.0 and stability must be 1.0."""

    def test_all_seeds_identical(self):
        L = 16
        # 4 seeds, each detects exactly one vortex at (5.5, 5.5)
        seeds_dict = {}
        for seed in [42, 43, 44, 45]:
            seeds_dict[seed] = [
                make_vortex_token(5.5, 5.5, +1, seed=seed, L=L),
            ]

        summary = compute_condition_aggregate(
            seeds_dict, model="XY", L=L, T=0.9,
        )

        assert summary["N_seeds"] == 4
        assert summary["mu_vortex_count"] == 1.0
        assert summary["sigma_vortex_count"] == 0.0
        assert summary["global_detection_stability"] == 1.0
        assert summary["n_consensus_clusters"] == 1

        # The single consensus vortex should have confidence = 1.0
        cv = summary["consensus_vortices"]
        assert len(cv) == 1
        assert cv[0]["confidence"] == 1.0
        assert cv[0]["charge"] == +1

    def test_multiple_vortices_identical(self):
        """Multiple vortices, all detected identically across seeds."""
        L = 16
        seeds_dict = {}
        for seed in [42, 43, 44, 45]:
            seeds_dict[seed] = [
                make_vortex_token(3.5, 3.5, +1, seed=seed, L=L),
                make_vortex_token(10.5, 10.5, -1, seed=seed, L=L),
            ]

        summary = compute_condition_aggregate(
            seeds_dict, model="XY", L=L, T=0.9,
        )

        assert summary["mu_vortex_count"] == 2.0
        assert summary["sigma_vortex_count"] == 0.0
        assert summary["global_detection_stability"] == 1.0
        assert summary["n_consensus_clusters"] == 2

        for cv in summary["consensus_vortices"]:
            assert cv["confidence"] == 1.0


# ---------------------------------------------------------------------------
# Tests: One missed detection → confidence 0.75
# ---------------------------------------------------------------------------

class TestPartialDetection:
    """When one of 4 seeds misses a vortex, confidence = 3/4 = 0.75."""

    def test_one_missed_of_four(self):
        L = 16
        seeds_dict = {
            42: [make_vortex_token(5.5, 5.5, +1, seed=42, L=L)],
            43: [make_vortex_token(5.5, 5.5, +1, seed=43, L=L)],
            44: [make_vortex_token(5.5, 5.5, +1, seed=44, L=L)],
            45: [],  # seed 45 misses the vortex
        }

        summary = compute_condition_aggregate(
            seeds_dict, model="XY", L=L, T=0.9,
        )

        assert summary["N_seeds"] == 4
        # mu = (1+1+1+0)/4 = 0.75, sigma = std([1,1,1,0]) = sqrt(3/16)
        assert summary["n_consensus_clusters"] == 1

        cv = summary["consensus_vortices"]
        assert len(cv) == 1
        assert cv[0]["confidence"] == 0.75
        assert cv[0]["n_detections"] == 3

    def test_two_missed_of_four(self):
        """Two of four seeds miss → confidence = 0.5."""
        L = 16
        seeds_dict = {
            42: [make_vortex_token(5.5, 5.5, +1, seed=42, L=L)],
            43: [make_vortex_token(5.5, 5.5, +1, seed=43, L=L)],
            44: [],
            45: [],
        }

        consensus = compute_per_vortex_confidence(
            seeds_dict, L=L,
        )

        assert len(consensus) == 1
        assert consensus[0]["confidence"] == 0.5


# ---------------------------------------------------------------------------
# Tests: Opposite charges do not merge
# ---------------------------------------------------------------------------

class TestChargeIsolation:
    """Vortex (+1) and antivortex (-1) at the same location must NOT merge."""

    def test_same_position_different_charge(self):
        L = 16
        seeds_dict = {
            42: [
                make_vortex_token(5.5, 5.5, +1, seed=42, L=L),
                make_vortex_token(5.5, 5.5, -1, seed=42, L=L),
            ],
            43: [
                make_vortex_token(5.5, 5.5, +1, seed=43, L=L),
                make_vortex_token(5.5, 5.5, -1, seed=43, L=L),
            ],
        }

        summary = compute_condition_aggregate(
            seeds_dict, model="XY", L=L, T=0.9,
        )

        # Must get 2 clusters: one for +1, one for -1.
        assert summary["n_consensus_clusters"] == 2
        charges = sorted(c["charge"] for c in summary["consensus_vortices"])
        assert charges == [-1, +1]

        for cv in summary["consensus_vortices"]:
            assert cv["confidence"] == 1.0

    def test_only_positive_present_in_some_seeds(self):
        """Mix: seed 42 has +1 and -1; seed 43 has only +1.
        The +1 cluster: confidence 1.0 (both seeds).
        The -1 cluster: confidence 0.5 (only seed 42)."""
        L = 16
        seeds_dict = {
            42: [
                make_vortex_token(5.5, 5.5, +1, seed=42, L=L),
                make_vortex_token(5.5, 5.5, -1, seed=42, L=L),
            ],
            43: [
                make_vortex_token(5.5, 5.5, +1, seed=43, L=L),
            ],
        }

        summary = compute_condition_aggregate(
            seeds_dict, model="XY", L=L, T=0.9,
        )

        assert summary["n_consensus_clusters"] == 2
        by_charge = {c["charge"]: c for c in summary["consensus_vortices"]}
        assert by_charge[+1]["confidence"] == 1.0
        assert by_charge[-1]["confidence"] == 0.5


# ---------------------------------------------------------------------------
# Tests: Periodic boundary wrap matching
# ---------------------------------------------------------------------------

class TestPBCWrapMatching:
    """Vortices near opposite edges should match across boundaries."""

    def test_vortex_match_across_x_boundary(self):
        L = 16
        # Seed 42: vortex at x=0.5, seed 43: vortex at x=15.5
        # These are 1.0 apart under PBC, within default tolerance.
        seeds_dict = {
            42: [make_vortex_token(0.5, 5.5, +1, seed=42, L=L)],
            43: [make_vortex_token(15.5, 5.5, +1, seed=43, L=L)],
        }

        consensus = compute_per_vortex_confidence(
            seeds_dict, L=L, match_tolerance=1.0,
        )

        # Should merge into one cluster with confidence 1.0
        assert len(consensus) == 1
        assert consensus[0]["confidence"] == 1.0

    def test_vortex_match_across_y_boundary(self):
        L = 16
        seeds_dict = {
            42: [make_vortex_token(5.5, 0.5, -1, seed=42, L=L)],
            43: [make_vortex_token(5.5, 15.5, -1, seed=43, L=L)],
        }

        consensus = compute_per_vortex_confidence(
            seeds_dict, L=L, match_tolerance=1.0,
        )

        assert len(consensus) == 1
        assert consensus[0]["confidence"] == 1.0

    def test_vortex_no_match_when_too_far(self):
        """Vortices that are more than tolerance apart should not match."""
        L = 16
        seeds_dict = {
            42: [make_vortex_token(0.5, 5.5, +1, seed=42, L=L)],
            43: [make_vortex_token(5.5, 5.5, +1, seed=43, L=L)],
        }

        consensus = compute_per_vortex_confidence(
            seeds_dict, L=L, match_tolerance=1.0,
        )

        # 5.0 apart — should NOT merge. Each has confidence 0.5.
        assert len(consensus) == 2
        for c in consensus:
            assert c["confidence"] == 0.5


# ---------------------------------------------------------------------------
# Tests: global_detection_stability formula
# ---------------------------------------------------------------------------

class TestGlobalDetectionStability:
    """Verify the SPEC_UQ §3 formula:
    global_detection_stability = clip(1 − σ_count / max(μ_count, ε), 0, 1)
    """

    def test_all_identical_counts(self):
        """σ = 0 → stability = 1.0."""
        seeds_dict = {
            s: [make_vortex_token(5.5, 5.5, +1, seed=s)]
            for s in [42, 43, 44, 45]
        }
        summary = compute_condition_aggregate(
            seeds_dict, model="XY", L=16, T=0.9,
        )
        assert summary["global_detection_stability"] == 1.0

    def test_high_variance(self):
        """Counts = [0, 0, 0, 4] → μ=1, σ=sqrt(3) ≈ 1.732 → stability = clip(1-1.732, 0, 1) = 0."""
        seeds_dict = {
            42: [],
            43: [],
            44: [],
            45: [make_vortex_token(i+0.5, 0.5, +1, seed=45) for i in range(4)],
        }
        summary = compute_condition_aggregate(
            seeds_dict, model="XY", L=16, T=0.9,
        )
        # counts = [0, 0, 0, 4], mu=1.0, sigma=sqrt(3) ≈ 1.732
        # stability = clip(1 - 1.732/1.0, 0, 1) = 0.0
        assert summary["global_detection_stability"] == 0.0

    def test_moderate_variance(self):
        """Counts = [2, 2, 2, 0] → μ=1.5, σ=std(...) → check formula."""
        L = 16
        seeds_dict = {
            42: [make_vortex_token(1.5, 1.5, +1, seed=42, L=L),
                 make_vortex_token(3.5, 3.5, -1, seed=42, L=L)],
            43: [make_vortex_token(1.5, 1.5, +1, seed=43, L=L),
                 make_vortex_token(3.5, 3.5, -1, seed=43, L=L)],
            44: [make_vortex_token(1.5, 1.5, +1, seed=44, L=L),
                 make_vortex_token(3.5, 3.5, -1, seed=44, L=L)],
            45: [],  # seed 45 detects nothing
        }
        counts = np.array([2, 2, 2, 0], dtype=np.float64)
        mu = float(np.mean(counts))
        sigma = float(np.std(counts, ddof=0))
        expected = float(np.clip(1.0 - sigma / max(mu, 1e-12), 0.0, 1.0))

        summary = compute_condition_aggregate(
            seeds_dict, model="XY", L=L, T=0.9,
        )

        assert abs(summary["mu_vortex_count"] - mu) < 1e-12
        assert abs(summary["sigma_vortex_count"] - sigma) < 1e-12
        assert abs(summary["global_detection_stability"] - expected) < 1e-12

    def test_zero_vortices_all_seeds(self):
        """All seeds produce 0 vortices → μ=0, σ=0 → stability = 1.0
        (1 - 0/eps = 1 - 0 = 1, clipped to [0,1])."""
        seeds_dict = {42: [], 43: [], 44: [], 45: []}
        summary = compute_condition_aggregate(
            seeds_dict, model="XY", L=16, T=0.9,
        )
        assert summary["mu_vortex_count"] == 0.0
        assert summary["sigma_vortex_count"] == 0.0
        assert summary["global_detection_stability"] == 1.0
        assert summary["n_consensus_clusters"] == 0


# ---------------------------------------------------------------------------
# Tests: Schema compliance after aggregation
# ---------------------------------------------------------------------------

class TestSchemaAfterAggregation:
    """Updated tokens must still validate against the schema."""

    def test_updated_tokens_pass_schema(self):
        """Write token files to a temp dir, run aggregation, then validate."""
        L = 16
        T = 0.9
        model = "XY"

        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)

            # Write per-seed token files.
            for seed in [42, 43, 44, 45]:
                tokens = [
                    make_vortex_token(5.5, 5.5, +1, seed=seed, model=model, L=L, T=T),
                    make_vortex_token(10.5, 10.5, -1, seed=seed, model=model, L=L, T=T),
                ]
                fname = f"tokens_{model}_{L}x{L}_T{T:.4f}_seed{seed:04d}.jsonl"
                with (tmpdir / fname).open("w") as f:
                    for tok in tokens:
                        f.write(json.dumps(tok) + "\n")

            # Run aggregation.
            results = aggregate_results_dir(tmpdir)
            assert len(results) == 1

            # Re-read aggregated token files and validate against schema.
            for seed in [42, 43, 44, 45]:
                agg_fname = f"tokens_aggregated_{model}_{L}x{L}_T{T:.4f}_seed{seed:04d}.jsonl"
                assert (tmpdir / agg_fname).exists(), f"Missing {agg_fname}"
                with (tmpdir / agg_fname).open() as f:
                    for line in f:
                        tok = json.loads(line.strip())
                        validate_token(tok)
                        if tok["token_type"] == "vortex":
                            # Confidence should now be 1.0 (all seeds identical).
                            assert tok["vortex"]["confidence"] == 1.0

            # Originals must still exist unchanged.
            for seed in [42, 43, 44, 45]:
                orig_fname = f"tokens_{model}_{L}x{L}_T{T:.4f}_seed{seed:04d}.jsonl"
                assert (tmpdir / orig_fname).exists()

    def test_aggregate_artifact_written(self):
        """Verify the aggregate JSON artifact is created."""
        L = 16
        T = 0.9
        model = "XY"

        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)

            for seed in [42, 43]:
                tokens = [
                    make_vortex_token(5.5, 5.5, +1, seed=seed, model=model, L=L, T=T),
                ]
                fname = f"tokens_{model}_{L}x{L}_T{T:.4f}_seed{seed:04d}.jsonl"
                with (tmpdir / fname).open("w") as f:
                    for tok in tokens:
                        f.write(json.dumps(tok) + "\n")

            aggregate_results_dir(tmpdir)

            agg_file = tmpdir / f"aggregate_{model}_{L}x{L}_T{T:.4f}.json"
            assert agg_file.exists()

            with agg_file.open() as f:
                agg = json.load(f)

            # Check required fields.
            assert agg["model"] == model
            assert agg["L"] == L
            assert agg["T"] == T
            assert agg["N_seeds"] == 2
            assert "mu_vortex_count" in agg
            assert "sigma_vortex_count" in agg
            assert "global_detection_stability" in agg
            assert "n_consensus_clusters" in agg


# ---------------------------------------------------------------------------
# Tests: Edge cases
# ---------------------------------------------------------------------------

class TestEdgeCases:
    def test_single_seed(self):
        """With one seed, confidence = 1.0 and stability = 1.0.
        This is a DEGENERATE case: N_seeds=1 provides no cross-seed
        evidence, so confidence=1.0 means 'not contradicted', not
        'confirmed reliable'."""
        L = 16
        seeds_dict = {
            42: [make_vortex_token(5.5, 5.5, +1, seed=42, L=L)],
        }
        summary = compute_condition_aggregate(
            seeds_dict, model="XY", L=L, T=0.9,
        )
        assert summary["N_seeds"] == 1
        assert summary["global_detection_stability"] == 1.0
        assert summary["n_consensus_clusters"] == 1
        assert summary["consensus_vortices"][0]["confidence"] == 1.0

    def test_slightly_offset_positions_within_tolerance(self):
        """Vortices at slightly different positions (< tolerance) should merge."""
        L = 16
        seeds_dict = {
            42: [make_vortex_token(5.5, 5.5, +1, seed=42, L=L)],
            43: [make_vortex_token(5.8, 5.3, +1, seed=43, L=L)],
            44: [make_vortex_token(5.3, 5.7, +1, seed=44, L=L)],
        }

        consensus = compute_per_vortex_confidence(
            seeds_dict, L=L, match_tolerance=1.0,
        )

        # All within tolerance of each other → single cluster, confidence 1.0.
        assert len(consensus) == 1
        assert consensus[0]["confidence"] == 1.0

    def test_no_token_files(self):
        """Empty directory → empty result."""
        with tempfile.TemporaryDirectory() as tmpdir:
            results = aggregate_results_dir(tmpdir)
            assert results == {}

    def test_non_vortex_tokens_preserved(self):
        """Pair tokens in the aggregated file should be passed through unchanged."""
        L = 16
        T = 0.9
        model = "XY"

        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)

            prov = make_provenance(model=model, L=L, T=T, seed=42)
            vortex_tok = make_vortex_token(5.5, 5.5, +1, seed=42, model=model, L=L, T=T)
            pair_tok = {
                "schema_version": "1.1.0",
                "token_type": "pair",
                "provenance": prov,
                "pair": {
                    "pair_id": "pair_v_p_r005_c005_v_m_r010_c010",
                    "vortex_id": "v_p_r005_c005",
                    "antivortex_id": "v_m_r010_c010",
                    "separation_r": 5.0,
                    "r_max_used": 4.0,
                },
            }

            fname = f"tokens_{model}_{L}x{L}_T{T:.4f}_seed0042.jsonl"
            with (tmpdir / fname).open("w") as f:
                f.write(json.dumps(vortex_tok) + "\n")
                f.write(json.dumps(pair_tok) + "\n")

            aggregate_results_dir(tmpdir)

            # Re-read AGGREGATED file: pair token should be unchanged.
            agg_fname = f"tokens_aggregated_{model}_{L}x{L}_T{T:.4f}_seed0042.jsonl"
            with (tmpdir / agg_fname).open() as f:
                lines = [json.loads(l.strip()) for l in f if l.strip()]

            pair_lines = [l for l in lines if l["token_type"] == "pair"]
            assert len(pair_lines) == 1
            assert pair_lines[0]["pair"]["pair_id"] == pair_tok["pair"]["pair_id"]

            # Original file must still exist.
            assert (tmpdir / fname).exists()


# ---------------------------------------------------------------------------
# Tests: Order invariance
# ---------------------------------------------------------------------------

class TestOrderInvariance:
    """Confidence results must not depend on the order seeds are processed."""

    def test_permuted_seed_order_gives_same_confidence(self):
        """Build seeds_dict in two different key orders.
        Both must produce identical confidence and cluster count."""
        L = 16
        base = {
            42: [make_vortex_token(5.5, 5.5, +1, seed=42, L=L)],
            43: [make_vortex_token(5.5, 5.5, +1, seed=43, L=L)],
            44: [make_vortex_token(5.8, 5.3, +1, seed=44, L=L)],
            45: [],
        }

        # Forward order.
        summary_fwd = compute_condition_aggregate(
            dict(sorted(base.items())),
            model="XY", L=L, T=0.9,
        )

        # Reverse order.
        summary_rev = compute_condition_aggregate(
            dict(sorted(base.items(), reverse=True)),
            model="XY", L=L, T=0.9,
        )

        assert summary_fwd["n_consensus_clusters"] == summary_rev["n_consensus_clusters"]
        assert summary_fwd["global_detection_stability"] == summary_rev["global_detection_stability"]

        for cv_f, cv_r in zip(
            sorted(summary_fwd["consensus_vortices"], key=lambda c: (c["charge"], c["x"])),
            sorted(summary_rev["consensus_vortices"], key=lambda c: (c["charge"], c["x"])),
        ):
            assert cv_f["confidence"] == cv_r["confidence"]
            assert cv_f["n_detections"] == cv_r["n_detections"]
            assert cv_f["charge"] == cv_r["charge"]
            assert abs(cv_f["x"] - cv_r["x"]) < 1e-12
            assert abs(cv_f["y"] - cv_r["y"]) < 1e-12

    def test_permuted_with_offset_positions(self):
        """Slightly offset positions, permuted seed order."""
        L = 16
        base = {
            42: [make_vortex_token(5.5, 5.5, +1, seed=42, L=L)],
            43: [make_vortex_token(5.7, 5.3, +1, seed=43, L=L)],
            44: [make_vortex_token(5.3, 5.8, +1, seed=44, L=L)],
        }

        import itertools
        results = []
        for perm in itertools.permutations(base.keys()):
            d = {k: base[k] for k in perm}
            s = compute_condition_aggregate(d, model="XY", L=L, T=0.9)
            results.append(s)

        # All permutations must give the same confidence values.
        for s in results[1:]:
            assert s["n_consensus_clusters"] == results[0]["n_consensus_clusters"]
            for cv_a, cv_b in zip(
                sorted(s["consensus_vortices"], key=lambda c: c["charge"]),
                sorted(results[0]["consensus_vortices"], key=lambda c: c["charge"]),
            ):
                assert cv_a["confidence"] == cv_b["confidence"]


# ---------------------------------------------------------------------------
# Tests: Idempotence
# ---------------------------------------------------------------------------

class TestIdempotence:
    """Running aggregation twice must produce identical outputs."""

    def test_double_aggregation_idempotent(self):
        L = 16
        T = 0.9
        model = "XY"

        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)

            # Write per-seed token files.
            for seed in [42, 43, 44, 45]:
                tokens = [
                    make_vortex_token(5.5, 5.5, +1, seed=seed, model=model, L=L, T=T),
                    make_vortex_token(10.5, 10.5, -1, seed=seed, model=model, L=L, T=T),
                ]
                if seed == 45:
                    tokens = [tokens[0]]  # seed 45 misses the antivortex
                fname = f"tokens_{model}_{L}x{L}_T{T:.4f}_seed{seed:04d}.jsonl"
                with (tmpdir / fname).open("w") as f:
                    for tok in tokens:
                        f.write(json.dumps(tok) + "\n")

            # First aggregation.
            results_1 = aggregate_results_dir(tmpdir)

            # Read all outputs after first run.
            agg_file = tmpdir / f"aggregate_{model}_{L}x{L}_T{T:.4f}.json"
            with agg_file.open() as f:
                agg_1 = json.load(f)

            agg_tokens_1 = {}
            for seed in [42, 43, 44, 45]:
                agg_fname = f"tokens_aggregated_{model}_{L}x{L}_T{T:.4f}_seed{seed:04d}.jsonl"
                with (tmpdir / agg_fname).open() as f:
                    agg_tokens_1[seed] = [json.loads(l.strip()) for l in f if l.strip()]

            # Second aggregation.
            results_2 = aggregate_results_dir(tmpdir)

            # Read all outputs after second run.
            with agg_file.open() as f:
                agg_2 = json.load(f)

            agg_tokens_2 = {}
            for seed in [42, 43, 44, 45]:
                agg_fname = f"tokens_aggregated_{model}_{L}x{L}_T{T:.4f}_seed{seed:04d}.jsonl"
                with (tmpdir / agg_fname).open() as f:
                    agg_tokens_2[seed] = [json.loads(l.strip()) for l in f if l.strip()]

            # Aggregate JSON must be identical.
            assert agg_1 == agg_2

            # Aggregated token files must be identical.
            for seed in [42, 43, 44, 45]:
                assert agg_tokens_1[seed] == agg_tokens_2[seed]

            # Confidence values must match.
            key = (model, L, T)
            for cv_1, cv_2 in zip(
                sorted(results_1[key]["consensus_vortices"], key=lambda c: (c["charge"], c["x"])),
                sorted(results_2[key]["consensus_vortices"], key=lambda c: (c["charge"], c["x"])),
            ):
                assert cv_1["confidence"] == cv_2["confidence"]
                assert cv_1["n_detections"] == cv_2["n_detections"]


# ---------------------------------------------------------------------------
# Reference brute-force helpers for parity verification
# ---------------------------------------------------------------------------

def _bruteforce_consensus_clusters(
    seeds_dict: dict[int, list[dict]],
    *,
    L: int,
    match_tolerance: float,
) -> list[dict]:
    """Exact O(N^2) reference implementation of greedy consensus clustering."""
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

    clusters: list[dict] = []
    for charge_val in [+1, -1]:
        candidates = [v for v in all_vortices if v["charge"] == charge_val]
        if not candidates:
            continue
        assigned = [False] * len(candidates)
        for i, cand in enumerate(candidates):
            if assigned[i]:
                continue
            members = [cand]
            assigned[i] = True
            member_seeds = {cand["seed"]}
            ax, ay = cand["x"], cand["y"]
            for j in range(i + 1, len(candidates)):
                if assigned[j]:
                    continue
                other = candidates[j]
                if other["seed"] in member_seeds:
                    continue
                if minimum_image_distance(ax, ay, other["x"], other["y"], L) <= match_tolerance:
                    members.append(other)
                    assigned[j] = True
                    member_seeds.add(other["seed"])
            clusters.append({
                "x": float(np.mean([m["x"] for m in members])),
                "y": float(np.mean([m["y"] for m in members])),
                "charge": charge_val,
                "strength": float(np.mean([m["strength"] for m in members])),
                "confidence": len(members) / N_seeds,
                "n_detections": len(members),
                "detection_seeds": sorted(member_seeds),
            })
    return clusters


def _bruteforce_best_confidence(
    x: float, y: float, charge: int, consensus: list[dict], L: int,
) -> float:
    """Exact O(C) reference nearest-centroid lookup with earliest-index tie-breaking."""
    best_dist = float("inf")
    best_conf = 0.0
    for c in consensus:
        if c["charge"] != charge:
            continue
        dist = minimum_image_distance(x, y, c["x"], c["y"], L)
        if dist < best_dist:
            best_dist = dist
            best_conf = c["confidence"]
    return best_conf


def _write_seed_files(
    tmpdir: Path,
    seeds_dict: dict[int, list[dict]],
    *,
    model: str,
    L: int,
    T: float,
) -> None:
    for seed, toks in seeds_dict.items():
        fname = f"tokens_{model}_{L}x{L}_T{T:.4f}_seed{seed:04d}.jsonl"
        with (tmpdir / fname).open("w") as f:
            for tok in toks:
                f.write(json.dumps(tok) + "\n")


# ---------------------------------------------------------------------------
# Tests: Brute-force parity, tie-breaking, and cKDTree edge cases
# ---------------------------------------------------------------------------

class TestCKDTreeParityAndEdgeCases:
    """Verify cKDTree clustering and lookup match brute-force references identically."""

    def test_parity_across_periodic_boundaries_and_near_zero(self):
        """Boundary coordinates (0.0, L, -1e-17, L-1e-15, corners) match brute force."""
        L = 16
        T = 0.9
        model = "XY"
        seeds_dict = {
            42: [
                make_vortex_token(0.0, 0.0, +1, seed=42, model=model, L=L, T=T),
                make_vortex_token(15.6, 0.2, -1, seed=42, model=model, L=L, T=T),
            ],
            43: [
                make_vortex_token(-1e-17, L - 1e-15, +1, seed=43, model=model, L=L, T=T),
                make_vortex_token(0.2, 15.8, -1, seed=43, model=model, L=L, T=T),
            ],
            44: [
                make_vortex_token(0.4, 15.7, +1, seed=44, model=model, L=L, T=T),
            ],
        }

        ref_clusters = _bruteforce_consensus_clusters(seeds_dict, L=L, match_tolerance=1.0)
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            _write_seed_files(tmp, seeds_dict, model=model, L=L, T=T)
            results = aggregate_results_dir(tmp, match_tolerance=1.0)
            opt_clusters = results[(model, L, T)]["consensus_vortices"]
            assert opt_clusters == ref_clusters

            for seed, orig_toks in seeds_dict.items():
                agg_fname = f"tokens_aggregated_{model}_{L}x{L}_T{T:.4f}_seed{seed:04d}.jsonl"
                with (tmp / agg_fname).open() as f:
                    agg_toks = [json.loads(line) for line in f if line.strip()]
                for orig, agg in zip(orig_toks, agg_toks):
                    v = orig["vortex"]
                    expected_conf = _bruteforce_best_confidence(
                        v["x"], v["y"], v["charge"], ref_clusters, L,
                    )
                    assert agg["vortex"]["confidence"] == expected_conf

    def test_equidistant_centroid_tie_breaks_by_earliest_index(self):
        """Equidistant clusters must break ties identically to linear scan order."""
        from topostream.aggregate.confidence import _update_token_files

        L = 16
        T = 0.9
        model = "XY"
        # Two clusters of charge +1 equidistant from (4.0, 4.0):
        # Cluster 0 at (3.0, 4.0) (dist 1.0, conf 0.25) — appears first, must win.
        # Cluster 1 at (5.0, 4.0) (dist 1.0, conf 0.75)
        # Also test a periodic wrap equidistant tie: (0.0, 8.0) vs (15.0, 8.0) and (1.0, 8.0).
        consensus = [
            {"x": 3.0, "y": 4.0, "charge": +1, "strength": 1.0, "confidence": 0.25, "n_detections": 1, "detection_seeds": [42]},
            {"x": 5.0, "y": 4.0, "charge": +1, "strength": 1.0, "confidence": 0.75, "n_detections": 3, "detection_seeds": [42, 43, 44]},
            {"x": 15.0, "y": 8.0, "charge": +1, "strength": 1.0, "confidence": 0.50, "n_detections": 2, "detection_seeds": [42, 43]},
            {"x": 1.0, "y": 8.0, "charge": +1, "strength": 1.0, "confidence": 1.00, "n_detections": 4, "detection_seeds": [42, 43, 44, 45]},
            # Single cluster for charge -1 to exercise k=1 direct indexing path.
            {"x": 10.5, "y": 10.5, "charge": -1, "strength": 1.0, "confidence": 0.60, "n_detections": 3, "detection_seeds": [42, 43, 44]},
        ]
        summary = {"consensus_vortices": consensus}
        seeds_dict = {
            42: [
                make_vortex_token(4.0, 4.0, +1, seed=42, model=model, L=L, T=T),
                make_vortex_token(0.0, 8.0, +1, seed=42, model=model, L=L, T=T),
                make_vortex_token(2.0, 2.0, -1, seed=42, model=model, L=L, T=T),
                # Charge +2 has no consensus clusters -> must fall back to 0.0.
                make_vortex_token(6.0, 6.0, +2, seed=42, model=model, L=L, T=T),
            ],
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            _write_seed_files(tmp, seeds_dict, model=model, L=L, T=T)
            _update_token_files(tmp, (model, L, T), summary, seeds_dict)

            agg_fname = f"tokens_aggregated_{model}_{L}x{L}_T{T:.4f}_seed0042.jsonl"
            with (tmp / agg_fname).open() as f:
                agg_toks = [json.loads(line) for line in f if line.strip()]

            expected = [
                _bruteforce_best_confidence(
                    t["vortex"]["x"], t["vortex"]["y"], t["vortex"]["charge"], consensus, L,
                )
                for t in seeds_dict[42]
            ]
            actual = [t["vortex"]["confidence"] for t in agg_toks]
            assert actual == expected
            assert actual == [0.25, 0.50, 0.60, 0.0]

    def test_zero_match_tolerance_and_empty_charge_group(self):
        """match_tolerance == 0.0 matches only identical positions; empty charge groups work."""
        L = 16
        seeds_dict = {
            42: [
                make_vortex_token(5.5, 5.5, +1, seed=42, L=L),
                make_vortex_token(7.5, 7.5, +1, seed=42, L=L),
            ],
            43: [
                make_vortex_token(5.5, 5.5, +1, seed=43, L=L),
                make_vortex_token(7.5 + 1e-6, 7.5, +1, seed=43, L=L),
            ],
        }
        ref = _bruteforce_consensus_clusters(seeds_dict, L=L, match_tolerance=0.0)
        opt = compute_per_vortex_confidence(seeds_dict, L=L, match_tolerance=0.0)
        assert opt == ref
        assert len(opt) == 3
        assert sorted(c["confidence"] for c in opt) == [0.5, 0.5, 1.0]

    def test_dense_multiseed_parity_with_bruteforce(self):
        """Dense multi-seed lattice matches brute-force clusters and token confidences."""
        L = 64
        T = 0.9
        model = "XY"
        rng = np.random.default_rng(12345)
        seeds_dict: dict[int, list[dict]] = {}
        # 10 seeds x 120 vortices = 1200 vortices on L=64 (dense with overlaps & wraps).
        for s in range(10):
            seed = 42 + s
            # Use half-integer lattice centers to induce exact equidistant ties as well.
            xs = rng.integers(0, L, size=120) + 0.5
            ys = rng.integers(0, L, size=120) + 0.5
            charges = rng.choice([-1, 1], size=120)
            seeds_dict[seed] = [
                make_vortex_token(float(x), float(y), int(c), seed=seed, model=model, L=L, T=T)
                for x, y, c in zip(xs, ys, charges)
            ]

        ref_clusters = _bruteforce_consensus_clusters(seeds_dict, L=L, match_tolerance=1.0)
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            _write_seed_files(tmp, seeds_dict, model=model, L=L, T=T)
            results = aggregate_results_dir(tmp, match_tolerance=1.0)
            opt_clusters = results[(model, L, T)]["consensus_vortices"]
            assert opt_clusters == ref_clusters

            for seed, orig_toks in seeds_dict.items():
                agg_fname = f"tokens_aggregated_{model}_{L}x{L}_T{T:.4f}_seed{seed:04d}.jsonl"
                with (tmp / agg_fname).open() as f:
                    agg_toks = [json.loads(line) for line in f if line.strip()]
                assert len(agg_toks) == len(orig_toks)
                for orig, agg in zip(orig_toks, agg_toks):
                    v = orig["vortex"]
                    expected_conf = _bruteforce_best_confidence(
                        v["x"], v["y"], v["charge"], ref_clusters, L,
                    )
                    assert agg["vortex"]["confidence"] == expected_conf


# ---------------------------------------------------------------------------
# Tests: Scaling / timing regression at N=5000
# ---------------------------------------------------------------------------

class TestScalingRegression:
    """Ensure cKDTree acceleration keeps N=5000 aggregation fast."""

    def test_n5000_multiseed_timing_regression(self):
        """10-seed L=64 aggregation with N=5000 vortices completes well under 1.5s."""
        import time
        from topostream.aggregate.confidence import _update_token_files

        L = 64
        T = 0.9
        model = "XY"
        n_seeds = 10
        per_seed = 500
        rng = np.random.default_rng(42)
        seeds_dict: dict[int, list[dict]] = {}

        for s in range(n_seeds):
            seed = 42 + s
            xs = rng.uniform(0.0, float(L), size=per_seed)
            ys = rng.uniform(0.0, float(L), size=per_seed)
            charges = rng.choice([-1, 1], size=per_seed)
            seeds_dict[seed] = [
                make_vortex_token(float(x), float(y), int(c), seed=seed, model=model, L=L, T=T)
                for x, y, c in zip(xs, ys, charges)
            ]

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            _write_seed_files(tmp, seeds_dict, model=model, L=L, T=T)

            t0 = time.perf_counter()
            summary = compute_condition_aggregate(
                seeds_dict, model=model, L=L, T=T, match_tolerance=1.0,
            )
            _update_token_files(tmp, (model, L, T), summary, seeds_dict)
            elapsed = time.perf_counter() - t0

            assert summary["N_seeds"] == n_seeds
            assert summary["n_consensus_clusters"] > 0
            # Baseline O(N^2) + O(N*C) takes >3s-11s; cKDTree takes ~0.3s.
            assert elapsed < 1.5, f"N=5000 aggregation regressed: {elapsed:.3f}s"


# ---------------------------------------------------------------------------
# Tests: Path traversal & model validation protection (CWE-22)
# ---------------------------------------------------------------------------

class TestPathTraversalProtection:
    """Reject untrusted provenance.model values and enforce directory containment."""

    def test_rejects_traversal_model_with_prefix_subdir(self, tmp_path: Path):
        """Reproduces CWE-22 payload: model='/../../escaped_canary' with aggregate_/ subdir."""
        results_dir = tmp_path / "results"
        results_dir.mkdir()
        (results_dir / "aggregate_").mkdir()

        crafted_tok = make_vortex_token(
            1.0, 1.0, +1, seed=1, model="/../../escaped_canary", L=16, T=1.0,
        )
        token_file = results_dir / "tokens_test.jsonl"
        token_file.write_text(json.dumps(crafted_tok) + "\n")

        with pytest.raises(ValueError, match="provenance.model"):
            aggregate_results_dir(results_dir)

        canary = tmp_path / "escaped_canary_16x16_T1.0000.json"
        assert not canary.exists()

    @pytest.mark.parametrize(
        "bad_model",
        [
            "/../../escaped_canary",
            "../escape",
            "..\\escape",
            "XY/../../escape",
            "C:XY",
            "unknown_model",
            "",
            None,
            123,
        ],
    )
    def test_aggregate_results_dir_rejects_invalid_models(self, tmp_path: Path, bad_model):
        """All invalid, non-string, empty, or traversal model values raise ValueError."""
        results_dir = tmp_path / "results"
        results_dir.mkdir()

        tok = make_vortex_token(1.0, 1.0, +1, seed=42, model="XY", L=16, T=1.0)
        tok["provenance"]["model"] = bad_model
        (results_dir / "tokens_bad.jsonl").write_text(json.dumps(tok) + "\n")

        with pytest.raises(ValueError):
            aggregate_results_dir(results_dir)

    @pytest.mark.parametrize(
        "bad_model",
        [
            "/../../escaped_canary",
            "../escape",
            "unknown_model",
            "",
            None,
        ],
    )
    def test_update_token_files_rejects_invalid_models(self, tmp_path: Path, bad_model):
        """Direct calls to _update_token_files reject invalid/traversal model values."""
        from topostream.aggregate.confidence import _update_token_files

        results_dir = tmp_path / "results"
        results_dir.mkdir()
        (results_dir / "tokens_").mkdir()
        (results_dir / "tokens_aggregated_").mkdir()

        summary = {"consensus_vortices": []}
        seeds_dict = {1: [make_vortex_token(1.0, 1.0, +1, seed=1, L=16, T=1.0)]}

        with pytest.raises(ValueError):
            _update_token_files(results_dir, (bad_model, 16, 1.0), summary, seeds_dict)

        assert not list(tmp_path.glob("escaped_canary*"))

    def test_rejects_symlink_escape_for_aggregate_output(self, tmp_path: Path):
        """Symlink inside results_dir pointing outside must be rejected before writing."""
        results_dir = tmp_path / "results"
        results_dir.mkdir()
        outside_target = tmp_path / "outside.json"

        tok = make_vortex_token(5.5, 5.5, +1, seed=42, model="XY", L=16, T=1.0)
        (results_dir / "tokens_XY_16x16_T1.0000_seed0042.jsonl").write_text(
            json.dumps(tok) + "\n"
        )
        (results_dir / "aggregate_XY_16x16_T1.0000.json").symlink_to(outside_target)

        with pytest.raises(ValueError, match="escapes results directory"):
            aggregate_results_dir(results_dir)

        assert not outside_target.exists()

    def test_rejects_symlink_escape_for_token_src_and_dst(self, tmp_path: Path):
        """Symlinks at src_file or dst_file pointing outside results_dir must be rejected."""
        from topostream.aggregate.confidence import _update_token_files

        results_dir = tmp_path / "results"
        results_dir.mkdir()
        outside_src = tmp_path / "outside_src.jsonl"
        tok = make_vortex_token(5.5, 5.5, +1, seed=42, model="XY", L=16, T=1.0)
        outside_src.write_text(json.dumps(tok) + "\n")

        summary = compute_condition_aggregate({42: [tok]}, model="XY", L=16, T=1.0)

        # Case 1: src_file is a symlink pointing outside results_dir
        src_link = results_dir / "tokens_XY_16x16_T1.0000_seed0042.jsonl"
        src_link.symlink_to(outside_src)
        with pytest.raises(ValueError, match="escapes results directory"):
            _update_token_files(results_dir, ("XY", 16, 1.0), summary, {42: [tok]})
        src_link.unlink()

        # Case 2: dst_file is a symlink pointing outside results_dir
        src_real = results_dir / "tokens_XY_16x16_T1.0000_seed0042.jsonl"
        src_real.write_text(json.dumps(tok) + "\n")
        outside_dst = tmp_path / "outside_dst.jsonl"
        dst_link = results_dir / "tokens_aggregated_XY_16x16_T1.0000_seed0042.jsonl"
        dst_link.symlink_to(outside_dst)
        with pytest.raises(ValueError, match="escapes results directory"):
            _update_token_files(results_dir, ("XY", 16, 1.0), summary, {42: [tok]})
        assert not outside_dst.exists()

    @pytest.mark.parametrize("model", ["XY", "clock6", "map_mode"])
    def test_all_schema_valid_models_succeed(self, tmp_path: Path, model: str):
        """All schema-allowed model names produce expected aggregate and token files."""
        results_dir = tmp_path / "results"
        results_dir.mkdir()
        tok = make_vortex_token(5.5, 5.5, +1, seed=42, model=model, L=16, T=1.0)
        (results_dir / f"tokens_{model}_16x16_T1.0000_seed0042.jsonl").write_text(
            json.dumps(tok) + "\n"
        )

        results = aggregate_results_dir(results_dir)
        assert (model, 16, 1.0) in results
        assert (results_dir / f"aggregate_{model}_16x16_T1.0000.json").exists()
        assert (results_dir / f"tokens_aggregated_{model}_16x16_T1.0000_seed0042.jsonl").exists()

    def test_cli_aggregate_rejects_traversal_without_creating_canary(self, tmp_path: Path):
        """CLI `python -m topostream.cli aggregate` fails safely on traversal payload."""
        import subprocess
        import sys

        results_dir = tmp_path / "results"
        results_dir.mkdir()
        (results_dir / "aggregate_").mkdir()

        crafted_tok = make_vortex_token(
            1.0, 1.0, +1, seed=1, model="/../../escaped_canary", L=16, T=1.0,
        )
        (results_dir / "tokens_test.jsonl").write_text(json.dumps(crafted_tok) + "\n")

        proc = subprocess.run(
            [sys.executable, "-m", "topostream.cli", "aggregate", "--results-dir", str(results_dir)],
            capture_output=True,
            text=True,
        )
        assert proc.returncode != 0
        assert not (tmp_path / "escaped_canary_16x16_T1.0000.json").exists()


# ---------------------------------------------------------------------------
# Tests: Batched periodic cKDTree queries & scalar cluster means
# ---------------------------------------------------------------------------

class TestBatchedQueryAndScalarMeans:
    """Verify batched query_ball_point and scalar means match brute force and avoid regressions."""

    @staticmethod
    def _seeds_dict_to_vortices(seeds_dict: dict[int, list[dict]]) -> list[dict]:
        all_vortices: list[dict] = []
        for seed in sorted(seeds_dict.keys()):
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
        return all_vortices

    def test_periodic_wrap_parity_with_bruteforce(self):
        """Periodic wraps across x, y, and corners match brute force exactly."""
        from topostream.aggregate.confidence import _build_consensus_clusters

        L = 16
        seeds_dict = {
            42: [
                make_vortex_token(0.1, 0.2, +1, seed=42, L=L),
                make_vortex_token(15.8, 7.5, -1, seed=42, L=L),
                make_vortex_token(8.0, 15.9, +1, seed=42, L=L),
            ],
            43: [
                make_vortex_token(15.9, 15.8, +1, seed=43, L=L),
                make_vortex_token(0.2, 7.6, -1, seed=43, L=L),
                make_vortex_token(8.1, 0.1, +1, seed=43, L=L),
            ],
            44: [
                make_vortex_token(0.0, 15.9, +1, seed=44, L=L),
                make_vortex_token(15.7, 7.4, -1, seed=44, L=L),
            ],
        }
        vortices = self._seeds_dict_to_vortices(seeds_dict)
        ref = _bruteforce_consensus_clusters(seeds_dict, L=L, match_tolerance=1.0)
        opt = _build_consensus_clusters(vortices, L=L, match_tolerance=1.0, N_seeds=len(seeds_dict))
        assert opt == ref

    def test_negative_and_zero_match_tolerance_parity(self, monkeypatch):
        """Negative tolerance skips cKDTree and emits singletons; zero tolerance matches exact positions."""
        from topostream.aggregate import confidence as conf_mod
        from topostream.aggregate.confidence import _build_consensus_clusters

        L = 16
        seeds_dict = {
            42: [
                make_vortex_token(4.0, 4.0, +1, seed=42, L=L),
                make_vortex_token(10.0, 10.0, -1, seed=42, L=L),
            ],
            43: [
                make_vortex_token(4.0, 4.0, +1, seed=43, L=L),
                make_vortex_token(10.2, 10.0, -1, seed=43, L=L),
            ],
        }
        vortices = self._seeds_dict_to_vortices(seeds_dict)

        # Zero tolerance matches identical coordinates only.
        ref_zero = _bruteforce_consensus_clusters(seeds_dict, L=L, match_tolerance=0.0)
        opt_zero = _build_consensus_clusters(vortices, L=L, match_tolerance=0.0, N_seeds=len(seeds_dict))
        assert opt_zero == ref_zero
        assert len(opt_zero) == 3

        # Negative tolerance must skip cKDTree setup and emit one singleton per vortex.
        def _fail_ckdtree(*args, **kwargs):
            raise AssertionError("cKDTree must not be constructed when match_tolerance < 0.0")

        monkeypatch.setattr(conf_mod, "cKDTree", _fail_ckdtree)
        ref_neg = _bruteforce_consensus_clusters(seeds_dict, L=L, match_tolerance=-0.5)
        opt_neg = _build_consensus_clusters(vortices, L=L, match_tolerance=-0.5, N_seeds=len(seeds_dict))
        assert opt_neg == ref_neg
        assert len(opt_neg) == 4
        assert all(c["n_detections"] == 1 for c in opt_neg)

        # Integer input coordinates still produce Python float values.
        int_vortices = [
            {"x": 3, "y": 5, "charge": +1, "strength": 1, "seed": 42, "id": "v0"},
            {"x": 7, "y": 9, "charge": -1, "strength": 2, "seed": 43, "id": "v1"},
        ]
        int_clusters = _build_consensus_clusters(int_vortices, L=L, match_tolerance=-1.0, N_seeds=2)
        for c in int_clusters:
            assert type(c["x"]) is float
            assert type(c["y"]) is float
            assert type(c["strength"]) is float
            assert type(c["confidence"]) is float

    def test_duplicate_seeds_and_single_seed_parity(self):
        """Duplicate detections within a seed do not merge; single-seed inputs match brute force."""
        from topostream.aggregate.confidence import _build_consensus_clusters

        L = 16
        # Duplicate seeds: seed 42 has two +1 vortices within 0.2 of each other,
        # and seed 43 has two +1 vortices near them. Each seed contributes at most once per cluster.
        dup_seeds = {
            42: [
                make_vortex_token(5.0, 5.0, +1, seed=42, L=L),
                make_vortex_token(5.2, 5.0, +1, seed=42, L=L),
            ],
            43: [
                make_vortex_token(5.1, 5.1, +1, seed=43, L=L),
                make_vortex_token(5.3, 5.1, +1, seed=43, L=L),
            ],
        }
        dup_vortices = self._seeds_dict_to_vortices(dup_seeds)
        ref_dup = _bruteforce_consensus_clusters(dup_seeds, L=L, match_tolerance=1.0)
        opt_dup = _build_consensus_clusters(dup_vortices, L=L, match_tolerance=1.0, N_seeds=len(dup_seeds))
        assert opt_dup == ref_dup
        assert len(opt_dup) == 2
        assert all(c["n_detections"] == 2 for c in opt_dup)
        assert all(c["detection_seeds"] == [42, 43] for c in opt_dup)

        # Single-seed input with nearby vortices: none should merge with each other.
        single_seed = {
            42: [
                make_vortex_token(2.0, 2.0, +1, seed=42, L=L),
                make_vortex_token(2.1, 2.0, +1, seed=42, L=L),
                make_vortex_token(10.0, 10.0, -1, seed=42, L=L),
            ],
        }
        single_vortices = self._seeds_dict_to_vortices(single_seed)
        ref_single = _bruteforce_consensus_clusters(single_seed, L=L, match_tolerance=1.0)
        opt_single = _build_consensus_clusters(single_vortices, L=L, match_tolerance=1.0, N_seeds=1)
        assert opt_single == ref_single
        assert len(opt_single) == 3
        assert all(c["n_detections"] == 1 and c["confidence"] == 1.0 for c in opt_single)

    def test_single_batched_query_per_charge_group_and_no_np_mean(self, monkeypatch):
        """Regression: query_ball_point runs once per non-empty charge group and np.mean is not called."""
        from scipy.spatial import cKDTree as RealCKDTree
        from topostream.aggregate import confidence as conf_mod
        from topostream.aggregate.confidence import _build_consensus_clusters

        query_calls: list[tuple[int, int]] = []

        class CountingCKDTree:
            def __init__(self, data, *args, **kwargs):
                self._tree = RealCKDTree(data, *args, **kwargs)

            def query_ball_point(self, x, r, *args, **kwargs):
                arr = np.asarray(x)
                query_calls.append(arr.shape)
                return self._tree.query_ball_point(x, r, *args, **kwargs)

        def _forbid_np_mean(*args, **kwargs):
            raise AssertionError("np.mean must not be called inside _build_consensus_clusters")

        monkeypatch.setattr(conf_mod, "cKDTree", CountingCKDTree)
        monkeypatch.setattr(conf_mod.np, "mean", _forbid_np_mean)

        L = 16
        # Both +1 (4 vortices) and -1 (3 vortices) non-empty -> 2 batched calls total.
        vortices_both = [
            {"x": 1.0, "y": 1.0, "charge": +1, "strength": 1.0, "seed": 42, "id": "p0"},
            {"x": 1.2, "y": 1.0, "charge": +1, "strength": 1.1, "seed": 43, "id": "p1"},
            {"x": 8.0, "y": 8.0, "charge": +1, "strength": 0.9, "seed": 42, "id": "p2"},
            {"x": 8.1, "y": 8.2, "charge": +1, "strength": 1.0, "seed": 43, "id": "p3"},
            {"x": 3.0, "y": 3.0, "charge": -1, "strength": 1.0, "seed": 42, "id": "m0"},
            {"x": 3.1, "y": 3.0, "charge": -1, "strength": 1.2, "seed": 43, "id": "m1"},
            {"x": 12.0, "y": 12.0, "charge": -1, "strength": 0.8, "seed": 42, "id": "m2"},
        ]
        clusters_both = _build_consensus_clusters(vortices_both, L=L, match_tolerance=1.0, N_seeds=2)
        assert len(clusters_both) == 4
        assert query_calls == [(4, 2), (3, 2)]

        # Only +1 charge group non-empty -> 1 batched call total.
        query_calls.clear()
        vortices_pos_only = [v for v in vortices_both if v["charge"] == +1]
        clusters_pos = _build_consensus_clusters(vortices_pos_only, L=L, match_tolerance=1.0, N_seeds=2)
        assert len(clusters_pos) == 2
        assert query_calls == [(4, 2)]

        # Negative tolerance -> 0 query calls.
        query_calls.clear()
        clusters_neg = _build_consensus_clusters(vortices_both, L=L, match_tolerance=-1.0, N_seeds=2)
        assert len(clusters_neg) == len(vortices_both)
        assert query_calls == []


# ---------------------------------------------------------------------------
# Tests: Single-pass token caching, buffered JSON parity, and fast validation
# ---------------------------------------------------------------------------

class TestSinglePassCachingAndFastValidation:
    """Verify one-pass parsing, SHA-256 output parity, and fast model validation."""

    def test_aggregate_results_dir_single_pass_json_loads_and_sha256_parity(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ):
        """aggregate_results_dir parses only vortex lines, preserves token SHA-256, and writes compact aggregate JSON."""
        import hashlib
        import topostream.aggregate.confidence as conf_mod
        from topostream.io.json_utils import json_default

        assert conf_mod._AGGREGATE_JSON_ENCODER.indent is None

        L = 16
        conditions = [("XY", L, 0.8), ("clock6", L, 1.0)]
        seeds = [42, 43, 44, 45]

        cached_dir = tmp_path / "cached_run"
        baseline_dir = tmp_path / "baseline_run"
        cached_dir.mkdir()
        baseline_dir.mkdir()

        total_input_lines = 0
        total_vortex_lines = 0
        seed_tokens_by_cond: dict[tuple[str, int, float], dict[int, list[dict]]] = {}

        for model, size, temp in conditions:
            cond_key = (model, size, temp)
            seed_tokens_by_cond[cond_key] = {}
            for seed in seeds:
                prov = make_provenance(model=model, L=size, T=temp, seed=seed)
                v1 = make_vortex_token(5.5, 5.5, +1, seed=seed, model=model, L=size, T=temp)
                v2 = make_vortex_token(10.5, 10.5, -1, seed=seed, model=model, L=size, T=temp)
                pair_tok = {
                    "schema_version": "1.1.0",
                    "token_type": "pair",
                    "provenance": prov,
                    "pair": {
                        "pair_id": "pair_v_p_r005_c005_v_m_r010_c010",
                        "vortex_id": "v_p_r005_c005",
                        "antivortex_id": "v_m_r010_c010",
                        "separation_r": 5.0,
                        "r_max_used": 4.0,
                    },
                }
                toks = [v1, v2, pair_tok] if seed != 45 else [v1, pair_tok]
                vortex_toks = [t for t in toks if t["token_type"] == "vortex"]
                seed_tokens_by_cond[cond_key][seed] = vortex_toks

                fname = f"tokens_{model}_{size}x{size}_T{temp:.4f}_seed{seed:04d}.jsonl"
                raw_content = "".join(json.dumps(t) + "\n" for t in toks)
                (cached_dir / fname).write_text(raw_content)
                (baseline_dir / fname).write_text(raw_content)
                total_input_lines += len(toks)
                total_vortex_lines += len(vortex_toks)

        # Count json.loads calls during aggregate_results_dir.
        real_loads = json.loads
        loads_count = 0

        def counting_loads(*args, **kwargs):
            nonlocal loads_count
            loads_count += 1
            return real_loads(*args, **kwargs)

        monkeypatch.setattr(conf_mod.json, "loads", counting_loads)
        results = aggregate_results_dir(cached_dir)
        monkeypatch.undo()

        assert total_vortex_lines < total_input_lines
        assert loads_count == total_vortex_lines

        # Generate baseline artifacts using unbuffered json.dump(indent=2) and disk-fallback
        # _update_token_files(parsed_tokens_by_file=None) for comparison.
        for cond_key, seeds_dict in sorted(seed_tokens_by_cond.items()):
            model, size, temp = cond_key
            summary = compute_condition_aggregate(
                seeds_dict, model=model, L=size, T=temp,
            )
            baseline_agg = baseline_dir / f"aggregate_{model}_{size}x{size}_T{temp:.4f}.json"
            with baseline_agg.open("w") as f:
                json.dump(summary, f, indent=2, default=json_default)

            conf_mod._update_token_files(baseline_dir, cond_key, summary, seeds_dict)

            # Verify aggregate_*.json parsed JSON equality and compact encoding.
            cached_agg = cached_dir / baseline_agg.name
            cached_agg_text = cached_agg.read_text()
            baseline_agg_text = baseline_agg.read_text()
            assert json.loads(cached_agg_text) == json.loads(baseline_agg_text)
            assert cached_agg_text == json.dumps(summary, default=json_default)
            assert "\n" not in cached_agg_text
            assert len(cached_agg_text) < len(baseline_agg_text)

            # Verify every tokens_aggregated_*.jsonl byte parity and exact json.dumps lines.
            for seed in seeds:
                agg_tok_name = (
                    f"tokens_aggregated_{model}_{size}x{size}_T{temp:.4f}_seed{seed:04d}.jsonl"
                )
                cached_bytes = (cached_dir / agg_tok_name).read_bytes()
                baseline_bytes = (baseline_dir / agg_tok_name).read_bytes()
                assert hashlib.sha256(cached_bytes).hexdigest() == hashlib.sha256(
                    baseline_bytes
                ).hexdigest()

                # Also verify against per-line json.dumps(..., default=json_default) + "\n".
                parsed_lines = [json.loads(l) for l in cached_bytes.decode().splitlines()]
                expected_bytes = "".join(
                    json.dumps(t, default=json_default) + "\n" for t in parsed_lines
                ).encode()
                assert hashlib.sha256(cached_bytes).hexdigest() == hashlib.sha256(
                    expected_bytes
                ).hexdigest()

        assert len(results) == len(conditions)

    def test_update_token_files_pops_cache_and_falls_back_to_disk(self, tmp_path: Path):
        """_update_token_files pops used cache entries and reads disk on cache miss."""
        from topostream.aggregate.confidence import _update_token_files

        L, T, model = 16, 0.9, "XY"
        tok42 = make_vortex_token(5.5, 5.5, +1, seed=42, model=model, L=L, T=T)
        tok43 = make_vortex_token(5.5, 5.5, +1, seed=43, model=model, L=L, T=T)
        seeds_dict = {42: [tok42], 43: [tok43]}
        _write_seed_files(tmp_path, seeds_dict, model=model, L=L, T=T)
        summary = compute_condition_aggregate(seeds_dict, model=model, L=L, T=T)

        f42 = (tmp_path / f"tokens_{model}_{L}x{L}_T{T:.4f}_seed0042.jsonl").resolve()
        # Only seed 42 is cached; seed 43 must fall back to disk.
        cache: dict[Path, list[dict]] = {f42: [json.loads(json.dumps(tok42))]}

        _update_token_files(
            tmp_path, (model, L, T), summary, seeds_dict, parsed_tokens_by_file=cache,
        )

        # Cached entry for seed 42 was popped to release memory.
        assert f42 not in cache
        assert cache == {}

        # Both aggregated files exist and have updated confidence = 1.0.
        for seed in (42, 43):
            out = tmp_path / f"tokens_aggregated_{model}_{L}x{L}_T{T:.4f}_seed{seed:04d}.jsonl"
            assert out.exists()
            toks = [json.loads(line) for line in out.read_text().splitlines() if line.strip()]
            assert len(toks) == 1
            assert toks[0]["vortex"]["confidence"] == 1.0

    def test_validate_model_name_fast_path_and_rejections(
        self, monkeypatch: pytest.MonkeyPatch,
    ):
        """_validate_model_name bypasses Path/splitdrive for allowed models and preserves rejections."""
        import topostream.aggregate.confidence as conf_mod
        from topostream.aggregate.confidence import _validate_model_name

        # 1. Allowed models must not invoke Path() or os.path.splitdrive().
        def fail_path(*args, **kwargs):
            raise AssertionError("Path() should not be called for allowed models")

        def fail_splitdrive(*args, **kwargs):
            raise AssertionError("os.path.splitdrive() should not be called for allowed models")

        monkeypatch.setattr(conf_mod, "Path", fail_path)
        monkeypatch.setattr(conf_mod.os.path, "splitdrive", fail_splitdrive)

        for valid_model in ("XY", "clock6", "map_mode"):
            assert _validate_model_name(valid_model) == valid_model

        monkeypatch.undo()

        # 2. Empty and non-string inputs raise the non-empty string ValueError.
        for bad_type in ("", None, 123, ["XY"]):
            with pytest.raises(ValueError, match="expected non-empty string"):
                _validate_model_name(bad_type)

        # 3. Traversal, separator, drive, and null-byte inputs raise the traversal ValueError.
        for traversal in (
            "/../../escaped_canary",
            "../escape",
            "..\\escape",
            "XY/../../escape",
            "C:XY",
            "XY\x00evil",
            "..",
        ):
            with pytest.raises(
                ValueError, match="path traversal or separator characters are not allowed",
            ):
                _validate_model_name(traversal)

        # 4. Unknown non-traversal model names raise the unsupported model ValueError.
        with pytest.raises(ValueError, match="Unsupported provenance.model"):
            _validate_model_name("unknown_model")

    def test_unicode_escaped_token_type_is_parsed_and_non_vortex_preserved(
        self, tmp_path: Path,
    ):
        """Unicode-escaped vortex token_type is parsed; Unicode-escaped non-vortex passes through verbatim."""
        L, T, model = 16, 1.0, "XY"
        v42 = make_vortex_token(5.5, 5.5, +1, seed=42, model=model, L=L, T=T)
        v43 = make_vortex_token(5.5, 5.5, +1, seed=43, model=model, L=L, T=T)
        v42_escaped = json.dumps(v42).replace('"vortex"', '"\\u0076ortex"')
        assert '"vortex"' not in v42_escaped
        assert "\\u" in v42_escaped

        non_vortex_escaped = (
            '{"schema_version": "1.1.0", "token_type": "\\u0070air", "note":   "keep\\u0020raw"}'
        )

        (tmp_path / f"tokens_{model}_{L}x{L}_T{T:.4f}_seed0042.jsonl").write_text(
            v42_escaped + "\n" + non_vortex_escaped + "\n"
        )
        (tmp_path / f"tokens_{model}_{L}x{L}_T{T:.4f}_seed0043.jsonl").write_text(
            json.dumps(v43) + "\n"
        )

        results = aggregate_results_dir(tmp_path)
        assert (model, L, T) in results
        summary = results[(model, L, T)]
        assert summary["N_seeds"] == 2
        assert summary["n_consensus_clusters"] == 1
        assert summary["consensus_vortices"][0]["confidence"] == 1.0

        out_lines = (
            tmp_path / f"tokens_aggregated_{model}_{L}x{L}_T{T:.4f}_seed0042.jsonl"
        ).read_text().splitlines()
        assert len(out_lines) == 2
        assert json.loads(out_lines[0])["token_type"] == "vortex"
        assert json.loads(out_lines[0])["vortex"]["confidence"] == 1.0
        # Non-vortex line with \u escape must be passed through byte-identically.
        assert out_lines[1] == non_vortex_escaped

    def test_non_vortex_with_vortex_substring_passes_through_without_reencode(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ):
        """Non-vortex lines containing 'vortex' in other fields are preserved raw without re-encoding."""
        import topostream.aggregate.confidence as conf_mod

        L, T, model = 16, 1.0, "XY"
        v42 = make_vortex_token(5.5, 5.5, +1, seed=42, model=model, L=L, T=T)
        # Pair token with "vortex_id" (no quoted "vortex" substring) -> skips json.loads.
        pair_with_vortex_id = (
            '{"schema_version": "1.1.0", "token_type": "pair", '
            '"pair": {"vortex_id": "v_p_r005_c005",   "separation_r": 2.0}}'
        )
        # Non-vortex token with literal quoted "vortex" in another field -> parsed to check
        # token_type, then stored as raw stripped line and emitted verbatim.
        non_vortex_literal_vortex = (
            '{"schema_version": "1.1.0", "token_type":   "sweep_delta", '
            '"note": "vortex",   "delta": 0}'
        )

        (tmp_path / f"tokens_{model}_{L}x{L}_T{T:.4f}_seed0042.jsonl").write_text(
            json.dumps(v42) + "\n" + pair_with_vortex_id + "\n" + non_vortex_literal_vortex + "\n"
        )

        real_loads = json.loads
        loads_count = 0

        def counting_loads(*args, **kwargs):
            nonlocal loads_count
            loads_count += 1
            return real_loads(*args, **kwargs)

        real_encode = conf_mod._TOKEN_JSON_ENCODER.encode
        encode_count = 0

        class CountingEncoder:
            def encode(self, obj):
                nonlocal encode_count
                encode_count += 1
                return real_encode(obj)

        monkeypatch.setattr(conf_mod.json, "loads", counting_loads)
        monkeypatch.setattr(conf_mod, "_TOKEN_JSON_ENCODER", CountingEncoder())
        aggregate_results_dir(tmp_path)
        monkeypatch.undo()

        # json.loads runs for v42 and non_vortex_literal_vortex, but NOT pair_with_vortex_id.
        assert loads_count == 2
        # _TOKEN_JSON_ENCODER.encode runs only for the 1 vortex dict, not the 2 raw non-vortex strings.
        assert encode_count == 1

        out_lines = (
            tmp_path / f"tokens_aggregated_{model}_{L}x{L}_T{T:.4f}_seed0042.jsonl"
        ).read_text().splitlines()
        assert len(out_lines) == 3
        assert out_lines[1] == pair_with_vortex_id
        assert out_lines[2] == non_vortex_literal_vortex

    @pytest.mark.parametrize(
        "first_overrides,bad_overrides,match",
        [
            ({"L": 1, "T": 1.0, "seed": 42}, {"L": True, "T": 1.0, "seed": 42}, "Invalid provenance.L"),
            ({"L": 16, "T": 1, "seed": 42}, {"L": 16, "T": True, "seed": 42}, "Invalid provenance.T"),
            ({"L": 16, "T": 1.0, "seed": 1}, {"L": 16, "T": 1.0, "seed": True}, "Invalid provenance.seed"),
            ({"L": 16, "T": 1.0, "seed": 0}, {"L": 16, "T": 1.0, "seed": False}, "Invalid provenance.seed"),
        ],
    )
    def test_provenance_cache_distinguishes_bool_from_int(
        self, tmp_path: Path, first_overrides: dict, bad_overrides: dict, match: str,
    ):
        """Boolean provenance values must never hit integer cache entries and must raise ValueError."""
        tok_ok = make_vortex_token(1.5, 1.5, +1, seed=42, model="XY", L=16, T=1.0)
        tok_ok["provenance"].update(first_overrides)
        tok_bad = make_vortex_token(2.5, 2.5, -1, seed=42, model="XY", L=16, T=1.0)
        tok_bad["provenance"].update(bad_overrides)

        (tmp_path / "tokens_XY_16x16_T1.0000_seed0042.jsonl").write_text(
            json.dumps(tok_ok) + "\n" + json.dumps(tok_bad) + "\n"
        )

        with pytest.raises(ValueError, match=match):
            aggregate_results_dir(tmp_path)

    def test_provenance_cache_validates_once_per_unique_tuple_per_file(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ):
        """Repeated identical provenance blocks within a file invoke validators only once."""
        import topostream.aggregate.confidence as conf_mod

        L, T, model, seed = 16, 1.0, "XY", 42
        toks = [
            make_vortex_token(float(i) + 0.5, 5.5, +1, seed=seed, model=model, L=L, T=T)
            for i in range(5)
        ]
        (tmp_path / f"tokens_{model}_{L}x{L}_T{T:.4f}_seed{seed:04d}.jsonl").write_text(
            "".join(json.dumps(t) + "\n" for t in toks)
        )

        real_val_model = conf_mod._validate_model_name
        real_val_params = conf_mod._validate_condition_params
        model_calls = 0
        param_calls = 0

        def counting_val_model(*args, **kwargs):
            nonlocal model_calls
            model_calls += 1
            return real_val_model(*args, **kwargs)

        def counting_val_params(*args, **kwargs):
            nonlocal param_calls
            param_calls += 1
            return real_val_params(*args, **kwargs)

        monkeypatch.setattr(conf_mod, "_validate_model_name", counting_val_model)
        monkeypatch.setattr(conf_mod, "_validate_condition_params", counting_val_params)
        aggregate_results_dir(tmp_path)
        monkeypatch.undo()

        # 1 call during file ingestion + 1 call inside _update_token_files (for cond_key).
        assert model_calls == 2
        # 1 call during file ingestion + 2 calls inside _update_token_files (cond_key + seed).
        assert param_calls == 3

    @pytest.mark.parametrize(
        "field,bad_value,match",
        [
            ("model", ["XY"], "Invalid provenance.model"),
            ("L", [16], "Invalid provenance.L"),
            ("T", {"value": 1.0}, "Invalid provenance.T"),
            ("seed", [42], "Invalid provenance.seed"),
        ],
    )
    def test_unhashable_provenance_fields_raise_value_error(
        self, tmp_path: Path, field: str, bad_value, match: str,
    ):
        """Unhashable provenance fields must not raise TypeError and must raise ValueError."""
        tok = make_vortex_token(5.5, 5.5, +1, seed=42, model="XY", L=16, T=1.0)
        tok["provenance"][field] = bad_value
        (tmp_path / "tokens_XY_16x16_T1.0000_seed0042.jsonl").write_text(
            json.dumps(tok) + "\n"
        )

        with pytest.raises(ValueError, match=match):
            aggregate_results_dir(tmp_path)

    def test_update_token_files_handles_mixed_dict_and_str_cache_entries(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ):
        """_update_token_files emits str cache entries directly and encodes dict entries."""
        import topostream.aggregate.confidence as conf_mod
        from topostream.aggregate.confidence import _update_token_files

        L, T, model = 16, 0.9, "XY"
        tok42 = make_vortex_token(5.5, 5.5, +1, seed=42, model=model, L=L, T=T)
        raw_pair = '{"schema_version": "1.1.0", "token_type": "pair", "raw":   true}'
        dict_pair = {"schema_version": "1.1.0", "token_type": "pair", "from_dict": True}
        seeds_dict = {42: [tok42]}
        _write_seed_files(tmp_path, seeds_dict, model=model, L=L, T=T)
        summary = compute_condition_aggregate(seeds_dict, model=model, L=L, T=T)

        f42 = (tmp_path / f"tokens_{model}_{L}x{L}_T{T:.4f}_seed0042.jsonl").resolve()
        cache: dict[Path, list[dict | str]] = {
            f42: [json.loads(json.dumps(tok42)), raw_pair, dict_pair]
        }

        real_encode = conf_mod._TOKEN_JSON_ENCODER.encode
        encoded_objs: list[dict] = []

        class CountingEncoder:
            def encode(self, obj):
                encoded_objs.append(obj)
                return real_encode(obj)

        monkeypatch.setattr(conf_mod, "_TOKEN_JSON_ENCODER", CountingEncoder())
        _update_token_files(
            tmp_path, (model, L, T), summary, seeds_dict, parsed_tokens_by_file=cache,
        )
        monkeypatch.undo()

        # Only the 2 dict entries (tok42 and dict_pair) are encoded; raw_pair is emitted directly.
        assert len(encoded_objs) == 2
        out = tmp_path / f"tokens_aggregated_{model}_{L}x{L}_T{T:.4f}_seed0042.jsonl"
        out_lines = out.read_text().splitlines()
        assert len(out_lines) == 3
        assert json.loads(out_lines[0])["vortex"]["confidence"] == 1.0
        assert out_lines[1] == raw_pair
        assert json.loads(out_lines[2]) == dict_pair


