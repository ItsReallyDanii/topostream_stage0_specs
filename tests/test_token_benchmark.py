"""
tests/test_token_benchmark.py
================================
Tests for the downstream token-only analysis module.

Validates:
1. Token loading and extraction produce correct VortexRecord/PairRecord sets.
2. Spatial matching:
   - exact match gives recall=1.0, precision=1.0
   - no-overlap gives recall=0.0
   - charge-mismatch is not spuriously matched
3. PBC distance is correctly computed.
4. compare_token_streams reads only JSONL files and produces valid results.
5. The consumer is producer-agnostic: identical tokens from different
   provenance ("XY" vs "map_mode") produce identical comparison results.

These tests do NOT touch raw theta fields, vector maps, or simulator internals.
They directly construct token dicts and JSONL files to test the consumer.
"""

from __future__ import annotations

import json
import math

import numpy as np

from tests.helpers import make_provenance, make_vortex_token
from topostream.analysis.token_benchmark import (
    ComparisonResult,
    MatchResult,
    VortexRecord,
    compare_token_streams,
    extract_pair_set,
    extract_vortex_set,
    load_tokens,
    match_vortex_sets,
    result_to_dict,
)
from topostream.extract.pairing import minimum_image_distance

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_pair_token(v_id, a_id, sep_r, *, model="XY", L=16, T=0.9, seed=42):
    return {
        "schema_version": "1.1.0",
        "token_type": "pair",
        "provenance": make_provenance(model=model, L=L, T=T, seed=seed),
        "pair": {
            "pair_id": f"pair_{v_id}_{a_id}",
            "vortex_id": v_id,
            "antivortex_id": a_id,
            "separation_r": sep_r,
            "r_max_used": 4.0,
        },
    }


def _write_jsonl(tokens, path):
    with open(path, "w") as f:
        f.writelines(json.dumps(tok, sort_keys=True) + "\n" for tok in tokens)


# ---------------------------------------------------------------------------
# Tests: token loading
# ---------------------------------------------------------------------------


class TestTokenLoading:
    def test_load_tokens_reads_all_lines(self, tmp_path):
        tokens = [
            make_vortex_token(0.5, 0.5, +1),
            make_vortex_token(1.5, 1.5, -1),
        ]
        p = tmp_path / "tokens.jsonl"
        _write_jsonl(tokens, p)
        loaded = load_tokens(p)
        assert len(loaded) == 2
        assert loaded[0]["vortex"]["charge"] == +1

    def test_extract_vortex_set(self):
        tokens = [
            make_vortex_token(0.5, 0.5, +1),
            make_vortex_token(3.5, 3.5, -1),
            _make_pair_token("v1", "v2", 2.0),
        ]
        vortices = extract_vortex_set(tokens)
        assert len(vortices) == 2
        assert vortices[0].charge == +1
        assert vortices[1].charge == -1

    def test_extract_pair_set(self):
        tokens = [
            make_vortex_token(0.5, 0.5, +1),
            _make_pair_token("vp", "vm", 1.5),
        ]
        pairs = extract_pair_set(tokens)
        assert len(pairs) == 1
        assert pairs[0].separation_r == 1.5


# ---------------------------------------------------------------------------
# Tests: spatial matching
# ---------------------------------------------------------------------------


class TestSpatialMatching:
    def test_pbc_distance_simple(self):
        d = minimum_image_distance(0.5, 0.5, 1.5, 0.5, 16)
        assert abs(d - 1.0) < 1e-10

    def test_pbc_distance_wraps(self):
        # Distance across PBC boundary: should be 1.0, not 15.0
        d = minimum_image_distance(0.5, 0.5, 15.5, 0.5, 16)
        assert abs(d - 1.0) < 1e-10

    def test_exact_match_recall_precision(self):
        """Identical vortex sets → recall=1.0, precision=1.0."""
        vortices = [
            VortexRecord("v1", 0.5, 0.5, +1, 1.0, 1.0),
            VortexRecord("v2", 4.5, 4.5, -1, 1.0, 1.0),
        ]
        result = match_vortex_sets(vortices, vortices, L=16, tol=1.5)
        assert result.recall == 1.0
        assert result.precision == 1.0
        assert result.n_matched == 2

    def test_no_overlap(self):
        """Non-overlapping vortex sets → recall=0, precision=0."""
        ref = [VortexRecord("v1", 0.5, 0.5, +1, 1.0, 1.0)]
        cand = [VortexRecord("v2", 8.5, 8.5, +1, 1.0, 1.0)]
        result = match_vortex_sets(ref, cand, L=16, tol=1.5)
        assert result.recall == 0.0
        assert result.precision == 0.0
        assert result.n_matched == 0

    def test_charge_mismatch_not_matched(self):
        """Same position but different charge → no match."""
        ref = [VortexRecord("v1", 0.5, 0.5, +1, 1.0, 1.0)]
        cand = [VortexRecord("v2", 0.5, 0.5, -1, 1.0, 1.0)]
        result = match_vortex_sets(ref, cand, L=16, tol=1.5)
        assert result.n_matched == 0
        assert result.recall == 0.0

    def test_partial_match(self):
        """Ref has 2 vortices, cand has 1 matching + 1 extra → recall=0.5."""
        ref = [
            VortexRecord("r1", 0.5, 0.5, +1, 1.0, 1.0),
            VortexRecord("r2", 8.5, 8.5, +1, 1.0, 1.0),
        ]
        cand = [
            VortexRecord("c1", 0.5, 0.5, +1, 1.0, 1.0),
            VortexRecord("c2", 5.5, 5.5, +1, 1.0, 1.0),  # not near any ref
        ]
        result = match_vortex_sets(ref, cand, L=16, tol=1.5)
        assert result.n_matched == 1
        assert result.recall == 0.5
        assert result.precision == 0.5

    def test_empty_sets(self):
        result = match_vortex_sets([], [], L=16, tol=1.5)
        assert result.n_matched == 0
        assert result.recall == 0.0
        assert result.precision == 0.0

    def test_tol_zero_exact_coincidence_only(self):
        """tol=0.0 matches only exact coincident same-charge vortices."""
        ref = [
            VortexRecord("r1", 2.5, 3.5, +1, 1.0, 1.0),
            VortexRecord("r2", 8.5, 8.5, -1, 1.0, 1.0),
        ]
        cand = [
            VortexRecord("c1", 2.5, 3.5, +1, 1.0, 1.0),
            VortexRecord("c2", 8.5 + 1e-9, 8.5, -1, 1.0, 1.0),
        ]
        result = match_vortex_sets(ref, cand, L=16, tol=0.0)
        assert result.n_matched == 1
        assert result.matched_distances == [0.0]

    def test_negative_tol_returns_no_matches(self):
        """tol < 0.0 safely skips queries and returns zero matches."""
        vortices = [
            VortexRecord("v1", 0.5, 0.5, +1, 1.0, 1.0),
            VortexRecord("v2", 4.5, 4.5, -1, 1.0, 1.0),
        ]
        result = match_vortex_sets(vortices, vortices, L=16, tol=-0.5)
        assert result.n_ref == 2
        assert result.n_cand == 2
        assert result.n_matched == 0
        assert result.recall == 0.0
        assert result.precision == 0.0
        assert result.false_positive_rate == 1.0
        assert result.matched_distances == []

    def test_exact_boundary_distance_included(self):
        """Pairs at exact d == tol (axis-aligned and diagonal) are matched."""
        ref = [
            VortexRecord("r1", 1.0, 1.0, +1, 1.0, 1.0),
            VortexRecord("r2", 8.0, 8.0, -1, 1.0, 1.0),
        ]
        cand = [
            VortexRecord("c1", 2.5, 1.0, +1, 1.0, 1.0),  # d == 1.5
            VortexRecord("c2", 9.0, 9.0, -1, 1.0, 1.0),  # d == sqrt(2)
        ]
        r_axis = match_vortex_sets([ref[0]], [cand[0]], L=16, tol=1.5)
        assert r_axis.n_matched == 1
        assert r_axis.matched_distances == [1.5]

        diag = math.sqrt(2.0)
        r_diag = match_vortex_sets([ref[1]], [cand[1]], L=16, tol=diag)
        assert r_diag.n_matched == 1
        assert r_diag.matched_distances == [diag]

    def test_pbc_boundary_wrap_and_negative_eps_clamping(self):
        """Matches across x, y, and corner PBC boundaries and tiny negative coords."""
        L = 16
        ref = [
            VortexRecord("rx", 0.25, 5.0, +1, 1.0, 1.0),
            VortexRecord("ry", 7.0, 0.25, +1, 1.0, 1.0),
            VortexRecord("rc", 0.25, 0.25, -1, 1.0, 1.0),
            VortexRecord("re", -1e-17, 10.0, -1, 1.0, 1.0),
        ]
        cand = [
            VortexRecord("cx", 15.75, 5.0, +1, 1.0, 1.0),  # dx = 0.5
            VortexRecord("cy", 7.0, 15.75, +1, 1.0, 1.0),  # dy = 0.5
            VortexRecord("cc", 15.75, 15.75, -1, 1.0, 1.0),  # d = sqrt(0.5)
            VortexRecord("ce", 0.0, 10.0, -1, 1.0, 1.0),  # d ~ 1e-17
        ]
        result = match_vortex_sets(ref, cand, L=L, tol=1.0)
        assert result.n_matched == 4
        assert result.recall == 1.0
        assert result.precision == 1.0

    def test_equidistant_tie_breaking(self):
        """Equidistant candidates break ties by (d, i, j) identically to brute force."""
        # r0 at (5.0, 5.0) is equidistant (d=1.0) to c0 (4.0, 5.0) and c1 (6.0, 5.0).
        # r1 at (7.0, 5.0) is at d=1.0 from c1 and d=3.0 from c0.
        # Greedy (d, i, j) picks (1.0, 0, 0) first, leaving c1 free for r1 -> 2 matches.
        ref = [
            VortexRecord("r0", 5.0, 5.0, +1, 1.0, 1.0),
            VortexRecord("r1", 7.0, 5.0, +1, 1.0, 1.0),
        ]
        cand = [
            VortexRecord("c0", 4.0, 5.0, +1, 1.0, 1.0),
            VortexRecord("c1", 6.0, 5.0, +1, 1.0, 1.0),
        ]
        result = match_vortex_sets(ref, cand, L=16, tol=1.0)
        assert result.n_matched == 2
        assert result.matched_distances == [1.0, 1.0]

    def test_empty_charge_groups(self):
        """One charge group empty on ref or cand side does not error."""
        ref_pos = [VortexRecord("r1", 1.5, 1.5, +1, 1.0, 1.0)]
        cand_pos = [VortexRecord("c1", 1.5, 1.5, +1, 1.0, 1.0)]
        cand_neg = [VortexRecord("c2", 1.5, 1.5, -1, 1.0, 1.0)]

        res_same = match_vortex_sets(ref_pos, cand_pos, L=16, tol=1.5)
        assert res_same.n_matched == 1

        res_empty_ref_neg = match_vortex_sets(
            ref_pos, cand_pos + cand_neg, L=16, tol=1.5
        )
        assert res_empty_ref_neg.n_matched == 1
        assert res_empty_ref_neg.n_cand == 2

        res_one_side_empty = match_vortex_sets(ref_pos, [], L=16, tol=1.5)
        assert res_one_side_empty.n_matched == 0
        assert res_one_side_empty.n_ref == 1

    def test_equivalence_with_brute_force_dense_lattice(self):
        """Bit-for-bit identical MatchResult against brute-force reference."""
        rng = np.random.default_rng(42)
        L = 32
        n_ref = 160
        n_cand = 175

        ref = [
            VortexRecord(
                id=f"r_{k}",
                x=float(rng.uniform(0.0, L)),
                y=float(rng.uniform(0.0, L)),
                charge=+1 if k % 2 == 0 else -1,
                strength=1.0,
                confidence=1.0,
            )
            for k in range(n_ref)
        ]
        # Mix perturbed ref positions (including PBC wrap) and random positions
        cand = []
        for k in range(n_cand):
            if k < n_ref:
                base = ref[k]
                x = float((base.x + rng.normal(0.0, 0.7)) % L)
                y = float((base.y + rng.normal(0.0, 0.7)) % L)
                charge = base.charge
            else:
                x = float(rng.uniform(0.0, L))
                y = float(rng.uniform(0.0, L))
                charge = +1 if k % 2 == 0 else -1
            cand.append(VortexRecord(f"c_{k}", x, y, charge, 1.0, 1.0))

        def _brute_force(ref_list, cand_list, lattice_L, tol):
            matched_distances = []
            total_matched = 0
            for charge_val in (+1, -1):
                ref_c = [v for v in ref_list if v.charge == charge_val]
                cand_c = [v for v in cand_list if v.charge == charge_val]
                pairs = []
                for i, rv in enumerate(ref_c):
                    for j, cv in enumerate(cand_c):
                        d = minimum_image_distance(rv.x, rv.y, cv.x, cv.y, lattice_L)
                        if d <= tol:
                            pairs.append((d, i, j))
                pairs.sort()
                used_ref = set()
                used_cand = set()
                for d, i, j in pairs:
                    if i in used_ref or j in used_cand:
                        continue
                    used_ref.add(i)
                    used_cand.add(j)
                    matched_distances.append(d)
                    total_matched += 1
            nr = len(ref_list)
            nc = len(cand_list)
            return MatchResult(
                n_ref=nr,
                n_cand=nc,
                n_matched=total_matched,
                recall=total_matched / nr if nr > 0 else 0.0,
                precision=total_matched / nc if nc > 0 else 0.0,
                false_positive_rate=(nc - total_matched) / nc if nc > 0 else 0.0,
                matched_distances=matched_distances,
            )

        for tol in (-1.0, 0.0, 0.75, 1.5, 5.0, float(L)):
            actual = match_vortex_sets(ref, cand, L=L, tol=tol)
            expected = _brute_force(ref, cand, L, tol)
            assert actual == expected


# ---------------------------------------------------------------------------
# Tests: compare_token_streams
# ---------------------------------------------------------------------------


class TestCompareTokenStreams:
    def test_identical_streams_perfect_scores(self, tmp_path):
        """Same JSONL for ref and cand → recall=1, precision=1, PF_err=0."""
        tokens = [
            make_vortex_token(0.5, 0.5, +1, vortex_id="v_p_0_0"),
            make_vortex_token(2.5, 2.5, -1, vortex_id="v_m_2_2"),
            _make_pair_token("v_p_0_0", "v_m_2_2", 2.83),
        ]
        ref_path = tmp_path / "ref.jsonl"
        cand_path = tmp_path / "cand.jsonl"
        _write_jsonl(tokens, ref_path)
        _write_jsonl(tokens, cand_path)

        cr = compare_token_streams(ref_path, cand_path, L=16, condition_label="test")
        assert cr.match.recall == 1.0
        assert cr.match.precision == 1.0
        assert abs(cr.paired_fraction_error) < 1e-10
        assert abs(cr.mean_separation_error) < 1e-10

    def test_producer_agnostic(self, tmp_path):
        """Same vortex positions with different provenance model names
        produce identical comparison results.

        This is the core tokenisation claim: the consumer does not care
        which producer emitted the tokens.
        """
        ref_tokens = [
            make_vortex_token(0.5, 0.5, +1, model="XY"),
            make_vortex_token(4.5, 4.5, -1, model="XY"),
        ]
        cand_tokens_xy = [
            make_vortex_token(0.5, 0.5, +1, model="XY"),
            make_vortex_token(4.5, 4.5, -1, model="XY"),
        ]
        cand_tokens_map = [
            make_vortex_token(0.5, 0.5, +1, model="map_mode"),
            make_vortex_token(4.5, 4.5, -1, model="map_mode"),
        ]

        ref_path = tmp_path / "ref.jsonl"
        cand_xy = tmp_path / "cand_xy.jsonl"
        cand_map = tmp_path / "cand_map.jsonl"
        _write_jsonl(ref_tokens, ref_path)
        _write_jsonl(cand_tokens_xy, cand_xy)
        _write_jsonl(cand_tokens_map, cand_map)

        cr_xy = compare_token_streams(ref_path, cand_xy, L=16)
        cr_map = compare_token_streams(ref_path, cand_map, L=16)

        assert cr_xy.match.recall == cr_map.match.recall
        assert cr_xy.match.precision == cr_map.match.precision
        assert cr_xy.match.n_matched == cr_map.match.n_matched


# ---------------------------------------------------------------------------
# Tests: result formatting
# ---------------------------------------------------------------------------


class TestResultFormatting:
    def test_result_to_dict_keys(self):
        mr = MatchResult(
            n_ref=10,
            n_cand=12,
            n_matched=9,
            recall=0.9,
            precision=0.75,
            false_positive_rate=0.25,
        )
        cr = ComparisonResult(
            ref_path="ref.jsonl",
            cand_path="cand.jsonl",
            condition_label="test",
            match=mr,
            paired_fraction_ref=0.8,
            paired_fraction_cand=0.7,
            paired_fraction_error=0.1,
            mean_separation_ref=2.0,
            mean_separation_cand=2.3,
            mean_separation_error=0.3,
            mean_confidence_ref=1.0,
            mean_confidence_cand=1.0,
        )
        d = result_to_dict(cr)
        required_keys = {
            "condition_label",
            "ref_vortex_count",
            "cand_vortex_count",
            "matched_vortex_count",
            "recall",
            "precision",
            "false_positive_rate",
            "paired_fraction_ref",
            "paired_fraction_cand",
            "paired_fraction_error",
            "mean_separation_ref",
            "mean_separation_cand",
            "mean_separation_error",
            "mean_confidence_ref",
            "mean_confidence_cand",
            "match_tolerance_used",
        }
        assert required_keys.issubset(d.keys())


class TestTokenBenchmarkProvenanceGate:
    """Verify scripts/run_token_benchmark.py enforces commit & equilibrium gates."""

    def _load_script_module(self):
        import importlib.util
        from pathlib import Path

        script_path = (
            Path(__file__).resolve().parent.parent
            / "scripts"
            / "run_token_benchmark.py"
        )
        spec = importlib.util.spec_from_file_location(
            "run_token_benchmark", script_path
        )
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    def test_validate_provenance_accepts_verified_record(self, tmp_path):
        mod = self._load_script_module()
        prov_path = tmp_path / "provenance.json"
        prov_path.write_text(
            json.dumps({"source_commit": "abc123", "equilibrium_gate_passed": True}),
            encoding="utf-8",
        )
        loaded = mod.validate_benchmark_provenance(prov_path)
        assert loaded["source_commit"] == "abc123"
        assert loaded["equilibrium_gate_passed"] is True

    def test_validate_provenance_rejects_failed_or_missing_gate(self, tmp_path):
        import pytest

        mod = self._load_script_module()
        with pytest.raises(RuntimeError, match="Missing benchmark provenance"):
            mod.validate_benchmark_provenance(tmp_path / "missing.json")

        failed_path = tmp_path / "failed.json"
        failed_path.write_text(
            json.dumps({"source_commit": "abc123", "equilibrium_gate_passed": False}),
            encoding="utf-8",
        )
        with pytest.raises(RuntimeError, match="equilibrium_gate_passed"):
            mod.validate_benchmark_provenance(failed_path)

        no_commit_path = tmp_path / "no_commit.json"
        no_commit_path.write_text(
            json.dumps({"equilibrium_gate_passed": True}),
            encoding="utf-8",
        )
        with pytest.raises(RuntimeError, match="source_commit"):
            mod.validate_benchmark_provenance(no_commit_path)
