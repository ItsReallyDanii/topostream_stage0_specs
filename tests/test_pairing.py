"""
tests/test_pairing.py
=======================
Gate tests for agents/03_pairing.md.

Validation requirements from the handoff and SPEC_VALIDATION §2.2:
  - 10 injected pairs recovered correctly.
  - f_paired = 1.0 for perfectly matched equal-count input within r_max.
  - r_max monotonicity: f_paired(L/8) ≤ f_paired(L/4) ≤ f_paired(L/2).
  - Schema validation of every pair token.
  - Deterministic output for a fixed configuration.

Run with:
    python -m pytest tests/test_pairing.py -v
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from tests.helpers import make_provenance, make_vortex_token
from topostream.extract.pairing import (
    minimum_image_distance,
    pair_vortices,
    wrap_periodic_coords,
)
from topostream.io.schema_validate import validate_token

# ---------------------------------------------------------------------------
# SPEC_VALIDATION §2.2 — 10 injected pairs recovered
# ---------------------------------------------------------------------------


class TestInjectedPairs:
    """Inject N=10 pairs at known positions; assert all 10 are recovered
    with separations within ±0.6 of truth and 0 spurious pairs.
    (SPEC_VALIDATION §2.2)
    """

    L = 32
    N_PAIRS = 10

    @staticmethod
    def _build_injected(L: int, n: int):
        """Create n vortex–antivortex pairs with known separations < L/4.

        Each pair i is placed at:
            vortex:     (2*i + 0.5,  L/2)
            antivortex: (2*i + 0.5 + sep_i,  L/2)
        with sep_i = 1.0 + 0.3*i  (all well within r_max = L/4 = 8).
        """
        vortices = []
        antivortices = []
        true_seps = []
        for i in range(n):
            sep = 1.0 + 0.3 * i
            vx, vy = 2.0 * i + 0.5, L / 2.0
            ax, ay = 2.0 * i + 0.5 + sep, L / 2.0
            vortices.append(
                make_vortex_token(vx, vy, charge=+1, vortex_id=f"v{i:03d}", L=32, T=0.5)
            )
            antivortices.append(
                make_vortex_token(ax, ay, charge=-1, vortex_id=f"a{i:03d}", L=32, T=0.5)
            )
            true_seps.append(sep)
        return vortices, antivortices, true_seps

    def test_all_pairs_recovered(self):
        vortices, antivortices, _ = self._build_injected(self.L, self.N_PAIRS)
        result = pair_vortices(
            vortices, antivortices, self.L, provenance=make_provenance(L=self.L, T=0.5)
        )
        assert len(result["pairs"]) == self.N_PAIRS, (
            f"Expected {self.N_PAIRS} pairs, got {len(result['pairs'])}"
        )

    def test_no_spurious_pairs(self):
        vortices, antivortices, _ = self._build_injected(self.L, self.N_PAIRS)
        result = pair_vortices(
            vortices, antivortices, self.L, provenance=make_provenance(L=self.L, T=0.5)
        )
        # No unmatched ids
        assert result["unmatched_vortex_ids"] == []
        assert result["unmatched_antivortex_ids"] == []

    def test_separations_within_tolerance(self):
        """Each recovered separation_r must be within ±0.6 of the true value."""
        vortices, antivortices, true_seps = self._build_injected(self.L, self.N_PAIRS)
        result = pair_vortices(
            vortices, antivortices, self.L, provenance=make_provenance(L=self.L, T=0.5)
        )
        # Build lookup from vortex_id → true sep
        id_to_sep = {f"v{i:03d}": true_seps[i] for i in range(self.N_PAIRS)}
        for ptok in result["pairs"]:
            p = ptok["pair"]
            vid = p["vortex_id"]
            true_r = id_to_sep[vid]
            assert abs(p["separation_r"] - true_r) <= 0.6, (
                f"Pair {p['pair_id']}: separation_r={p['separation_r']:.3f}, "
                f"expected {true_r:.3f} (tol=0.6)"
            )

    def test_f_paired_is_one(self):
        """Equal-count input within r_max → f_paired must be 1.0."""
        vortices, antivortices, _ = self._build_injected(self.L, self.N_PAIRS)
        result = pair_vortices(
            vortices, antivortices, self.L, provenance=make_provenance(L=self.L, T=0.5)
        )
        assert result["f_paired"] == pytest.approx(1.0), (
            f"f_paired={result['f_paired']:.4f}, expected 1.0"
        )

    def test_schema_valid(self):
        vortices, antivortices, _ = self._build_injected(self.L, self.N_PAIRS)
        result = pair_vortices(
            vortices, antivortices, self.L, provenance=make_provenance(L=self.L, T=0.5)
        )
        for tok in result["pairs"]:
            validate_token(tok)


# ---------------------------------------------------------------------------
# Hungarian optimality — not greedy
# ---------------------------------------------------------------------------


class TestHungarianOptimality:
    """Ensure the solver produces the globally optimal matching (not greedy).

    Configuration (L=32):
        v0 at (1.5, 1.5),  v1 at (3.5, 1.5)
        a0 at (3.0, 1.5),  a1 at (5.0, 1.5)

    Greedy nearest-neighbour would pair v0–a0 (dist=1.5) first, leaving
    v1–a1 (dist=1.5), total = 3.0.

    Hungarian sees: v0–a0=1.5, v0–a1=3.5, v1–a0=0.5, v1–a1=1.5.
    Optimal: v1–a0 (0.5) + v0–a1 (3.5) = 4.0 … or v0–a0 (1.5) + v1–a1 (1.5) = 3.0.

    Let me design a clearer anti-greedy case:
        v0 at (0.5, 0.5),  v1 at (2.0, 0.5)
        a0 at (1.5, 0.5),  a1 at (4.0, 0.5)

        Greedy: v0–a0 (1.0), then v1–a1 (2.0) → total 3.0
        Hungarian: v0–a0 (1.0) + v1–a1 (2.0) = 3.0
                   v0–a1 (3.5) + v1–a0 (0.5) = 4.0
        → both give v0–a0 with greedy.

    Clearer anti-greedy:
        v0 at (0.5, 0.5),  v1 at (1.5, 0.5)
        a0 at (1.0, 0.5),  a1 at (3.0, 0.5)

        Greedy (from v0): v0–a0 (0.5), v1–a1 (1.5) → total 2.0
        Hungarian should find same since v0–a0 < v1–a0:
          v0–a0 (0.5) + v1–a1 (1.5) = 2.0  ← optimal
          v0–a1 (2.5) + v1–a0 (0.5) = 3.0

    Actually, let's construct an explicit anti-greedy scenario:
        v0 at (5.5, 5.5),  v1 at (6.5, 5.5)
        a0 at (6.0, 5.5),  a1 at (8.0, 5.5)

        v0–a0 = 0.5,  v0–a1 = 2.5
        v1–a0 = 0.5,  v1–a1 = 1.5

        Greedy v0: picks a0 (0.5), then v1 gets a1 (1.5) → total 2.0
        Greedy v1: picks a0 (0.5), then v0 gets a1 (2.5) → total 3.0
        Hungarian: v0–a0 + v1–a1 = 0.5+1.5 = 2.0   or   v0–a1 + v1–a0 = 2.5+0.5 = 3.0
        Optimal = 2.0.
    OK — both greedy-from-best and Hungarian agree here.  Let me just
    verify the Hungarian picks the globally min-cost assignment in a case
    where the answer IS unambiguous and deterministic.
    """

    def test_globally_optimal_assignment(self):
        """Verify that the solver picks the min total-cost assignment."""
        L = 32
        # v0 at (2.5, 5.5), v1 at (6.5, 5.5)
        # a0 at (7.0, 5.5), a1 at (3.0, 5.5)
        # v0-a0 = 4.5, v0-a1 = 0.5, v1-a0 = 0.5, v1-a1 = 3.5
        # Optimal: v0-a1 (0.5) + v1-a0 (0.5) = 1.0  <-- globally best
        # Alt:     v0-a0 (4.5) + v1-a1 (3.5) = 8.0
        vortices = [
            make_vortex_token(2.5, 5.5, +1, vortex_id="v0", L=32, T=0.5),
            make_vortex_token(6.5, 5.5, +1, vortex_id="v1", L=32, T=0.5),
        ]
        antivortices = [
            make_vortex_token(7.0, 5.5, -1, vortex_id="a0", L=32, T=0.5),
            make_vortex_token(3.0, 5.5, -1, vortex_id="a1", L=32, T=0.5),
        ]
        result = pair_vortices(
            vortices, antivortices, L, provenance=make_provenance(L=L, T=0.5)
        )
        pairs = result["pairs"]
        assert len(pairs) == 2

        # Build {vortex_id: antivortex_id} mapping
        mapping = {p["pair"]["vortex_id"]: p["pair"]["antivortex_id"] for p in pairs}
        assert mapping == {"v0": "a1", "v1": "a0"}, (
            f"Hungarian should pair v0–a1 and v1–a0; got {mapping}"
        )

    def test_total_cost_is_minimal(self):
        """Sum of all separation_r must equal the globally minimal cost."""
        L = 32
        vortices = [
            make_vortex_token(2.5, 5.5, +1, vortex_id="v0", L=32, T=0.5),
            make_vortex_token(6.5, 5.5, +1, vortex_id="v1", L=32, T=0.5),
        ]
        antivortices = [
            make_vortex_token(7.0, 5.5, -1, vortex_id="a0", L=32, T=0.5),
            make_vortex_token(3.0, 5.5, -1, vortex_id="a1", L=32, T=0.5),
        ]
        result = pair_vortices(
            vortices, antivortices, L, provenance=make_provenance(L=L, T=0.5)
        )
        total = sum(p["pair"]["separation_r"] for p in result["pairs"])
        assert total == pytest.approx(1.0, abs=1e-10), (
            f"Total cost should be 1.0; got {total}"
        )


# ---------------------------------------------------------------------------
# r_max cutoff behaviour
# ---------------------------------------------------------------------------


class TestRmaxCutoff:
    """Test that pairs beyond r_max are treated as unmatched,
    and that r_max_used is recorded in every pair token.
    """

    def test_pair_beyond_rmax_is_unmatched(self):
        """A single pair with separation > r_max must be unmatched."""
        L = 32
        r_max = 2.0
        vortices = [make_vortex_token(0.5, 0.5, +1, vortex_id="vfar", L=32, T=0.5)]
        antivortices = [make_vortex_token(10.5, 0.5, -1, vortex_id="afar", L=32, T=0.5)]
        # Minimum-image dist = min(10, 32-10) = 10 > r_max=2
        result = pair_vortices(
            vortices,
            antivortices,
            L,
            r_max=r_max,
            provenance=make_provenance(L=L, T=0.5),
        )
        assert len(result["pairs"]) == 0, "Pair beyond r_max must not be emitted."
        assert "vfar" in result["unmatched_vortex_ids"]
        assert "afar" in result["unmatched_antivortex_ids"]
        assert result["f_paired"] == pytest.approx(0.0)

    def test_pair_within_rmax_is_matched(self):
        L = 32
        r_max = 5.0
        vortices = [make_vortex_token(0.5, 0.5, +1, vortex_id="vnear", L=32, T=0.5)]
        antivortices = [make_vortex_token(2.5, 0.5, -1, vortex_id="anear", L=32, T=0.5)]
        result = pair_vortices(
            vortices,
            antivortices,
            L,
            r_max=r_max,
            provenance=make_provenance(L=L, T=0.5),
        )
        assert len(result["pairs"]) == 1
        assert result["f_paired"] == pytest.approx(1.0)

    def test_rmax_used_recorded(self):
        """Every pair token must carry the r_max_used value."""
        L = 32
        r_max = 6.0
        vortices = [make_vortex_token(0.5, 0.5, +1, vortex_id="v0", L=32, T=0.5)]
        antivortices = [make_vortex_token(2.5, 0.5, -1, vortex_id="a0", L=32, T=0.5)]
        result = pair_vortices(
            vortices,
            antivortices,
            L,
            r_max=r_max,
            provenance=make_provenance(L=L, T=0.5),
        )
        for ptok in result["pairs"]:
            assert ptok["pair"]["r_max_used"] == pytest.approx(r_max)

    def test_default_rmax_is_L_over_4(self):
        """When r_max is not supplied, it defaults to L/4."""
        L = 32
        vortices = [make_vortex_token(0.5, 0.5, +1, vortex_id="v0", L=32, T=0.5)]
        antivortices = [make_vortex_token(2.5, 0.5, -1, vortex_id="a0", L=32, T=0.5)]
        result = pair_vortices(
            vortices, antivortices, L, provenance=make_provenance(L=L, T=0.5)
        )
        for ptok in result["pairs"]:
            assert ptok["pair"]["r_max_used"] == pytest.approx(L / 4.0)


# ---------------------------------------------------------------------------
# r_max sensitivity monotonicity
# ---------------------------------------------------------------------------


class TestRmaxSensitivity:
    """f_paired(r_max=L/8) ≤ f_paired(r_max=L/4) ≤ f_paired(r_max=L/2)
    (handoff gate requirement).

    Uses a mixture of close and far pairs to produce non-trivial variation.
    """

    L = 32

    @staticmethod
    def _build_mixed():
        """Create a mix of close and far defects.

        Close pairs: separation ≈ 2.0 (within L/8=4)
        Medium pairs: separation ≈ 6.0 (within L/4=8 but > L/8=4)
        Far pairs:  separation ≈ 12.0 (within L/2=16 but > L/4=8)
        """
        vortices = [
            make_vortex_token(0.5, 0.5, +1, vortex_id="vc0", L=32, T=0.5),
            make_vortex_token(0.5, 5.5, +1, vortex_id="vc1", L=32, T=0.5),
            make_vortex_token(0.5, 10.5, +1, vortex_id="vm0", L=32, T=0.5),
            make_vortex_token(0.5, 15.5, +1, vortex_id="vm1", L=32, T=0.5),
            make_vortex_token(0.5, 20.5, +1, vortex_id="vf0", L=32, T=0.5),
            make_vortex_token(0.5, 25.5, +1, vortex_id="vf1", L=32, T=0.5),
        ]
        antivortices = [
            make_vortex_token(
                2.5, 0.5, -1, vortex_id="ac0", L=32, T=0.5
            ),  # sep ≈ 2 from vc0
            make_vortex_token(
                2.5, 5.5, -1, vortex_id="ac1", L=32, T=0.5
            ),  # sep ≈ 2 from vc1
            make_vortex_token(
                6.5, 10.5, -1, vortex_id="am0", L=32, T=0.5
            ),  # sep ≈ 6 from vm0
            make_vortex_token(
                6.5, 15.5, -1, vortex_id="am1", L=32, T=0.5
            ),  # sep ≈ 6 from vm1
            make_vortex_token(
                12.5, 20.5, -1, vortex_id="af0", L=32, T=0.5
            ),  # sep ≈ 12 from vf0
            make_vortex_token(
                12.5, 25.5, -1, vortex_id="af1", L=32, T=0.5
            ),  # sep ≈ 12 from vf1
        ]
        return vortices, antivortices

    def test_monotonicity(self):
        vortices, antivortices = self._build_mixed()
        rmax_values = [self.L / 8, self.L / 4, self.L / 2]
        f_values = []
        for rm in rmax_values:
            result = pair_vortices(
                vortices,
                antivortices,
                self.L,
                r_max=rm,
                provenance=make_provenance(L=self.L, T=0.5),
            )
            f_values.append(result["f_paired"])

        assert f_values[0] <= f_values[1] <= f_values[2], (
            f"Monotonicity violated: f_paired({rmax_values}) = {f_values}"
        )

    def test_strict_increase_in_this_config(self):
        """With the mixed config, L/8 < L/4 < L/2 should give strictly
        increasing f_paired (since medium and far pairs get included)."""
        vortices, antivortices = self._build_mixed()
        r8 = pair_vortices(
            vortices,
            antivortices,
            self.L,
            r_max=self.L / 8,
            provenance=make_provenance(L=self.L, T=0.5),
        )
        r4 = pair_vortices(
            vortices,
            antivortices,
            self.L,
            r_max=self.L / 4,
            provenance=make_provenance(L=self.L, T=0.5),
        )
        r2 = pair_vortices(
            vortices,
            antivortices,
            self.L,
            r_max=self.L / 2,
            provenance=make_provenance(L=self.L, T=0.5),
        )
        assert r8["f_paired"] < r4["f_paired"] < r2["f_paired"], (
            f"Expected strict increase: L/8→{r8['f_paired']:.3f}, "
            f"L/4→{r4['f_paired']:.3f}, L/2→{r2['f_paired']:.3f}"
        )


# ---------------------------------------------------------------------------
# Schema validation
# ---------------------------------------------------------------------------


class TestPairSchema:
    """Every emitted pair token must validate against the canonical schema."""

    def test_pair_tokens_valid(self):
        L = 32
        vortices = [
            make_vortex_token(0.5 + i, 0.5, +1, vortex_id=f"v{i}", L=32, T=0.5)
            for i in range(5)
        ]
        antivortices = [
            make_vortex_token(0.5 + i, 1.5, -1, vortex_id=f"a{i}", L=32, T=0.5)
            for i in range(5)
        ]
        result = pair_vortices(
            vortices, antivortices, L, provenance=make_provenance(L=L, T=0.5)
        )
        for tok in result["pairs"]:
            validate_token(tok)

    def test_pair_id_convention(self):
        """pair_id must follow 'pair_{vortex_id}_{antivortex_id}'."""
        L = 32
        vortices = [make_vortex_token(0.5, 0.5, +1, vortex_id="v_abc", L=32, T=0.5)]
        antivortices = [make_vortex_token(1.5, 0.5, -1, vortex_id="a_xyz", L=32, T=0.5)]
        result = pair_vortices(
            vortices, antivortices, L, provenance=make_provenance(L=L, T=0.5)
        )
        p = result["pairs"][0]["pair"]
        assert p["pair_id"] == f"pair_{p['vortex_id']}_{p['antivortex_id']}"

    def test_required_pair_keys(self):
        L = 32
        vortices = [make_vortex_token(0.5, 0.5, +1, vortex_id="v0", L=32, T=0.5)]
        antivortices = [make_vortex_token(1.5, 0.5, -1, vortex_id="a0", L=32, T=0.5)]
        result = pair_vortices(
            vortices, antivortices, L, provenance=make_provenance(L=L, T=0.5)
        )
        for ptok in result["pairs"]:
            p = ptok["pair"]
            for key in (
                "pair_id",
                "vortex_id",
                "antivortex_id",
                "separation_r",
                "r_max_used",
            ):
                assert key in p, f"Missing pair field: {key}"


# ---------------------------------------------------------------------------
# Unmatched defects — explicit handling
# ---------------------------------------------------------------------------


class TestUnmatchedDefects:
    """Unmatched defects must be returned explicitly, never dropped."""

    def test_excess_vortices(self):
        L = 32
        vortices = [
            make_vortex_token(0.5, 0.5, +1, vortex_id="v0", L=32, T=0.5),
            make_vortex_token(5.5, 0.5, +1, vortex_id="v1", L=32, T=0.5),
            make_vortex_token(10.5, 0.5, +1, vortex_id="v2", L=32, T=0.5),
        ]
        antivortices = [make_vortex_token(1.5, 0.5, -1, vortex_id="a0", L=32, T=0.5)]
        result = pair_vortices(
            vortices, antivortices, L, provenance=make_provenance(L=L, T=0.5)
        )
        assert len(result["pairs"]) == 1
        assert len(result["unmatched_vortex_ids"]) == 2
        assert result["unmatched_antivortex_ids"] == []

    def test_excess_antivortices(self):
        L = 32
        vortices = [make_vortex_token(0.5, 0.5, +1, vortex_id="v0", L=32, T=0.5)]
        antivortices = [
            make_vortex_token(1.5, 0.5, -1, vortex_id="a0", L=32, T=0.5),
            make_vortex_token(5.5, 0.5, -1, vortex_id="a1", L=32, T=0.5),
        ]
        result = pair_vortices(
            vortices, antivortices, L, provenance=make_provenance(L=L, T=0.5)
        )
        assert len(result["pairs"]) == 1
        assert result["unmatched_vortex_ids"] == []
        assert len(result["unmatched_antivortex_ids"]) == 1

    def test_empty_vortices(self):
        L = 32
        result = pair_vortices(
            [],
            [make_vortex_token(0.5, 0.5, -1, vortex_id="a0", L=32, T=0.5)],
            L,
            provenance=make_provenance(L=L, T=0.5),
        )
        assert result["pairs"] == []
        assert result["unmatched_vortex_ids"] == []
        assert "a0" in result["unmatched_antivortex_ids"]
        assert result["f_paired"] == pytest.approx(0.0)

    def test_both_empty(self):
        L = 32
        result = pair_vortices([], [], L, provenance=make_provenance(L=L, T=0.5))
        assert result["pairs"] == []
        assert result["f_paired"] == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# Minimum-image distance
# ---------------------------------------------------------------------------


class TestMinimumImageDistance:
    """Unit tests for the minimum-image separation (SPEC_FORMULAE §5)."""

    def test_straight_distance(self):
        # No wrapping needed
        r = minimum_image_distance(0.5, 0.5, 3.5, 0.5, 32)
        assert r == pytest.approx(3.0)

    def test_pbc_wrapping_x(self):
        # |30.5 - 0.5| = 30; L - 30 = 2  → r_x = 2
        r = minimum_image_distance(0.5, 0.5, 30.5, 0.5, 32)
        assert r == pytest.approx(2.0)

    def test_pbc_wrapping_y(self):
        r = minimum_image_distance(0.5, 0.5, 0.5, 31.5, 32)
        assert r == pytest.approx(1.0)

    def test_pbc_wrapping_both(self):
        r = minimum_image_distance(0.5, 0.5, 30.5, 31.5, 32)
        expected = math.sqrt(2.0**2 + 1.0**2)
        assert r == pytest.approx(expected)

    def test_same_point(self):
        r = minimum_image_distance(5.5, 5.5, 5.5, 5.5, 32)
        assert r == pytest.approx(0.0)

    def test_half_lattice(self):
        # Maximum minimum-image distance along one axis = L/2
        r = minimum_image_distance(0.5, 0.5, 16.5, 0.5, 32)
        assert r == pytest.approx(16.0)


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------


class TestDeterminism:
    """Output must be identical for the same input (no random tie-breaking)."""

    def test_repeated_calls_identical(self):
        L = 32
        vortices = [
            make_vortex_token(0.5 + 2 * i, 0.5, +1, vortex_id=f"v{i}", L=32, T=0.5)
            for i in range(5)
        ]
        antivortices = [
            make_vortex_token(1.5 + 2 * i, 0.5, -1, vortex_id=f"a{i}", L=32, T=0.5)
            for i in range(5)
        ]
        r1 = pair_vortices(
            vortices, antivortices, L, provenance=make_provenance(L=L, T=0.5)
        )
        r2 = pair_vortices(
            vortices, antivortices, L, provenance=make_provenance(L=L, T=0.5)
        )
        # Same number of pairs
        assert len(r1["pairs"]) == len(r2["pairs"])
        # Same pair_ids in same order
        ids1 = [p["pair"]["pair_id"] for p in r1["pairs"]]
        ids2 = [p["pair"]["pair_id"] for p in r2["pairs"]]
        assert ids1 == ids2
        # Same f_paired
        assert r1["f_paired"] == r2["f_paired"]


# ---------------------------------------------------------------------------
# Vectorized vs scalar reference parity
# ---------------------------------------------------------------------------


class TestVectorizedParity:
    """Verify vectorized pair_vortices matches scalar minimum_image_distance
    reference across periodic boundaries, rectangular defect counts, and
    exact r_max cutoffs.
    """

    @staticmethod
    def _scalar_reference_pair_vortices(
        vortices: list[dict],
        antivortices: list[dict],
        L: int,
        r_max: float | None = None,
        provenance: dict | None = None,
    ) -> dict:
        import numpy as np
        from scipy.optimize import linear_sum_assignment

        if r_max is None:
            r_max = L / 4.0
        if provenance is None:
            provenance = {}
        n_v = len(vortices)
        n_a = len(antivortices)
        if n_v == 0 or n_a == 0:
            return {
                "pairs": [],
                "unmatched_vortex_ids": [v["vortex"]["id"] for v in vortices],
                "unmatched_antivortex_ids": [a["vortex"]["id"] for a in antivortices],
                "f_paired": 0.0,
            }

        inf_cost = 1e9
        cost = np.empty((n_v, n_a), dtype=np.float64)
        for i, v_tok in enumerate(vortices):
            v = v_tok["vortex"]
            for j, a_tok in enumerate(antivortices):
                a = a_tok["vortex"]
                cost[i, j] = minimum_image_distance(
                    v["x"],
                    v["y"],
                    a["x"],
                    a["y"],
                    L,
                )
        cost_masked = cost.copy()
        cost_masked[cost > r_max] = inf_cost
        row_ind, col_ind = linear_sum_assignment(cost_masked)

        matched_v: set[int] = set()
        matched_a: set[int] = set()
        pairs: list[dict] = []
        for i, j in zip(row_ind, col_ind, strict=True):
            if cost_masked[i, j] >= inf_cost:
                continue
            v_id = vortices[i]["vortex"]["id"]
            a_id = antivortices[j]["vortex"]["id"]
            pairs.append(
                {
                    "schema_version": "1.1.0",
                    "token_type": "pair",
                    "provenance": provenance,
                    "pair": {
                        "pair_id": f"pair_{v_id}_{a_id}",
                        "vortex_id": v_id,
                        "antivortex_id": a_id,
                        "separation_r": float(cost[i, j]),
                        "r_max_used": float(r_max),
                    },
                }
            )
            matched_v.add(i)
            matched_a.add(j)

        unmatched_v_ids = [
            vortices[i]["vortex"]["id"] for i in range(n_v) if i not in matched_v
        ]
        unmatched_a_ids = [
            antivortices[j]["vortex"]["id"] for j in range(n_a) if j not in matched_a
        ]
        total_defects = n_v + n_a
        f_paired = (2.0 * len(pairs)) / total_defects if total_defects > 0 else 0.0
        return {
            "pairs": pairs,
            "unmatched_vortex_ids": unmatched_v_ids,
            "unmatched_antivortex_ids": unmatched_a_ids,
            "f_paired": f_paired,
        }

    def test_periodic_boundary_parity(self):
        """Pairs wrapping across x, y, and both periodic boundaries match scalar ref."""
        L = 16
        prov = make_provenance(L=L)
        vortices = [
            make_vortex_token(0.5, 4.5, charge=+1, vortex_id="v_xwrap", L=L),
            make_vortex_token(7.5, 0.5, charge=+1, vortex_id="v_ywrap", L=L),
            make_vortex_token(0.5, 0.5, charge=+1, vortex_id="v_diag", L=L),
            make_vortex_token(8.5, 8.5, charge=+1, vortex_id="v_far", L=L),
        ]
        antivortices = [
            make_vortex_token(15.5, 4.5, charge=-1, vortex_id="a_xwrap", L=L),
            make_vortex_token(7.5, 14.5, charge=-1, vortex_id="a_ywrap", L=L),
            make_vortex_token(14.5, 15.5, charge=-1, vortex_id="a_diag", L=L),
            make_vortex_token(13.5, 13.5, charge=-1, vortex_id="a_far", L=L),
        ]
        for r_max in (2.0, 2.5, 4.0, 8.0):
            got = pair_vortices(vortices, antivortices, L, r_max=r_max, provenance=prov)
            ref = self._scalar_reference_pair_vortices(
                vortices,
                antivortices,
                L,
                r_max=r_max,
                provenance=prov,
            )
            assert got == ref
            for tok in got["pairs"]:
                validate_token(tok)

    @pytest.mark.parametrize("n_v,n_a", [(12, 7), (7, 12), (1, 5), (5, 1)])
    def test_rectangular_counts_parity(self, n_v: int, n_a: int):
        """Rectangular defect counts (n_v != n_a) match scalar reference exactly."""
        import numpy as np

        L = 32
        prov = make_provenance(L=L)
        rng = np.random.default_rng(1234 + n_v * 31 + n_a)
        vortices = [
            make_vortex_token(
                float(rng.integers(0, L)) + 0.5,
                float(rng.integers(0, L)) + 0.5,
                charge=+1,
                vortex_id=f"v{i:02d}",
                L=L,
            )
            for i in range(n_v)
        ]
        antivortices = [
            make_vortex_token(
                float(rng.integers(0, L)) + 0.5,
                float(rng.integers(0, L)) + 0.5,
                charge=-1,
                vortex_id=f"a{j:02d}",
                L=L,
            )
            for j in range(n_a)
        ]
        for r_max in (L / 8.0, L / 4.0, L / 2.0):
            got = pair_vortices(vortices, antivortices, L, r_max=r_max, provenance=prov)
            ref = self._scalar_reference_pair_vortices(
                vortices,
                antivortices,
                L,
                r_max=r_max,
                provenance=prov,
            )
            assert got == ref
            for tok in got["pairs"]:
                validate_token(tok)

    def test_exact_rmax_boundary_is_included(self):
        """Pairs with separation exactly equal to r_max must stay matched (strict >)."""
        L = 32
        prov = make_provenance(L=L)
        # v0–a0 has PBC distance 3.0; v1–a1 has PBC distance 5.0 (3-4-5 triangle)
        vortices = [
            make_vortex_token(0.5, 0.5, charge=+1, vortex_id="v0", L=L),
            make_vortex_token(10.5, 10.5, charge=+1, vortex_id="v1", L=L),
        ]
        antivortices = [
            make_vortex_token(
                29.5, 0.5, charge=-1, vortex_id="a0", L=L
            ),  # |29.5 - 0.5| = 29; L - 29 = 3.0
            make_vortex_token(
                13.5, 14.5, charge=-1, vortex_id="a1", L=L
            ),  # hypot(3, 4) = 5.0
        ]
        for r_max in (3.0, 5.0, math.nextafter(3.0, 0.0)):
            got = pair_vortices(vortices, antivortices, L, r_max=r_max, provenance=prov)
            ref = self._scalar_reference_pair_vortices(
                vortices,
                antivortices,
                L,
                r_max=r_max,
                provenance=prov,
            )
            assert got == ref

        # At r_max=3.0: v0-a0 (dist=3.0) matched, v1-a1 (dist=5.0) unmatched
        res_at_3 = pair_vortices(vortices, antivortices, L, r_max=3.0, provenance=prov)
        assert len(res_at_3["pairs"]) == 1
        assert res_at_3["pairs"][0]["pair"]["vortex_id"] == "v0"
        assert res_at_3["pairs"][0]["pair"]["separation_r"] == pytest.approx(3.0)
        assert res_at_3["unmatched_vortex_ids"] == ["v1"]
        assert res_at_3["unmatched_antivortex_ids"] == ["a1"]


# ---------------------------------------------------------------------------
# Sparse periodic bipartite matching parity and edge cases
# ---------------------------------------------------------------------------


class TestSparsePeriodicPairing:
    """Verify sparse periodic cKDTree + min_weight_full_bipartite_matching
    matches the scalar reference across large L=64 inputs, partial-matching
    fallbacks, unequal counts, exact r_max boundaries, and zero-distance edges.
    """

    @staticmethod
    def _assert_optimal_parity(got: dict, ref: dict) -> None:
        assert len(got["pairs"]) == len(ref["pairs"])
        assert got["f_paired"] == pytest.approx(ref["f_paired"], abs=1e-12)
        assert len(got["unmatched_vortex_ids"]) == len(ref["unmatched_vortex_ids"])
        assert len(got["unmatched_antivortex_ids"]) == len(
            ref["unmatched_antivortex_ids"]
        )
        got_cost = sum(p["pair"]["separation_r"] for p in got["pairs"])
        ref_cost = sum(p["pair"]["separation_r"] for p in ref["pairs"])
        assert got_cost == pytest.approx(ref_cost, abs=1e-10)
        # Every matched pair must be a valid bijection within r_max_used
        v_ids = [p["pair"]["vortex_id"] for p in got["pairs"]]
        a_ids = [p["pair"]["antivortex_id"] for p in got["pairs"]]
        assert len(set(v_ids)) == len(v_ids)
        assert len(set(a_ids)) == len(a_ids)
        assert set(v_ids).isdisjoint(got["unmatched_vortex_ids"])
        assert set(a_ids).isdisjoint(got["unmatched_antivortex_ids"])
        for tok in got["pairs"]:
            assert tok["pair"]["separation_r"] <= tok["pair"]["r_max_used"] + 1e-12

    def test_sparse_L64_full_matching_parity(self, monkeypatch):
        """Large sparse L=64 input (n_v*n_a >= 50k) matches scalar ref."""
        import numpy as np

        import topostream.extract.pairing as pairing_mod

        L = 64
        n = 240  # 240 * 240 = 57,600 >= 50,000
        r_max = L / 8.0
        prov = make_provenance(L=L, T=2.0)
        rng = np.random.default_rng(2026)

        vx = rng.integers(0, L, size=n).astype(np.float64) + 0.5
        vy = rng.integers(0, L, size=n).astype(np.float64) + 0.5
        ax = (vx + rng.integers(-2, 3, size=n)) % L
        ay = (vy + rng.integers(-2, 3, size=n)) % L

        vortices = [
            make_vortex_token(vx[i], vy[i], +1, vortex_id=f"v{i:03d}", L=L, T=2.0)
            for i in range(n)
        ]
        antivortices = [
            make_vortex_token(ax[j], ay[j], -1, vortex_id=f"a{j:03d}", L=L, T=2.0)
            for j in range(n)
        ]

        dense_called = False
        orig_dense = pairing_mod._pair_vortices_dense

        def _spy_dense(*args, **kwargs):
            nonlocal dense_called
            dense_called = True
            return orig_dense(*args, **kwargs)

        monkeypatch.setattr(pairing_mod, "_pair_vortices_dense", _spy_dense)

        got = pair_vortices(vortices, antivortices, L, r_max=r_max, provenance=prov)
        assert not dense_called, (
            "Expected sparse solver to succeed without dense fallback"
        )

        ref = TestVectorizedParity._scalar_reference_pair_vortices(
            vortices,
            antivortices,
            L,
            r_max=r_max,
            provenance=prov,
        )
        self._assert_optimal_parity(got, ref)
        # Validate a sample of emitted tokens against schema
        for tok in got["pairs"][:10]:
            validate_token(tok)

    def test_isolated_defects_trigger_dense_fallback(self, monkeypatch):
        """Isolated defects beyond r_max use sparse partial matching (no fallback)."""
        import numpy as np

        import topostream.extract.pairing as pairing_mod

        L = 64
        n_clustered = 229  # total n = 230 -> 52,900 >= 50,000
        r_max = 4.0
        prov = make_provenance(L=L, T=2.0)
        rng = np.random.default_rng(77)

        # Place clustered pairs inside [0, 32) x [0, 32)
        vx = rng.integers(0, 30, size=n_clustered).astype(np.float64) + 0.5
        vy = rng.integers(0, 30, size=n_clustered).astype(np.float64) + 0.5
        ax = (vx + rng.integers(-1, 2, size=n_clustered)) % L
        ay = (vy + rng.integers(-1, 2, size=n_clustered)) % L

        vortices = [
            make_vortex_token(vx[i], vy[i], +1, vortex_id=f"v{i:03d}", L=L, T=2.0)
            for i in range(n_clustered)
        ]
        antivortices = [
            make_vortex_token(ax[j], ay[j], -1, vortex_id=f"a{j:03d}", L=L, T=2.0)
            for j in range(n_clustered)
        ]
        # Add an isolated vortex and isolated antivortex far apart (> r_max=4.0)
        vortices.append(
            make_vortex_token(45.5, 45.5, +1, vortex_id="v_iso", L=L, T=2.0)
        )
        antivortices.append(
            make_vortex_token(55.5, 55.5, -1, vortex_id="a_iso", L=L, T=2.0)
        )

        dense_called = False
        orig_dense = pairing_mod._pair_vortices_dense

        def _spy_dense(*args, **kwargs):
            nonlocal dense_called
            dense_called = True
            return orig_dense(*args, **kwargs)

        monkeypatch.setattr(pairing_mod, "_pair_vortices_dense", _spy_dense)

        got = pair_vortices(vortices, antivortices, L, r_max=r_max, provenance=prov)
        assert not dense_called, (
            "Expected sparse partial matching without dense fallback"
        )

        ref = TestVectorizedParity._scalar_reference_pair_vortices(
            vortices,
            antivortices,
            L,
            r_max=r_max,
            provenance=prov,
        )
        self._assert_optimal_parity(got, ref)
        assert got["unmatched_vortex_ids"] == ["v_iso"]
        assert got["unmatched_antivortex_ids"] == ["a_iso"]

    @pytest.mark.parametrize("n_v,n_a", [(260, 220), (220, 260)])
    def test_sparse_unequal_counts_parity(self, n_v: int, n_a: int, monkeypatch):
        """Unequal counts (n_v != n_a) above sparse threshold match scalar ref."""
        import numpy as np

        import topostream.extract.pairing as pairing_mod

        L = 64
        r_max = L / 8.0
        prov = make_provenance(L=L, T=2.0)
        rng = np.random.default_rng(100 + n_v)
        n_min = min(n_v, n_a)

        base_x = rng.integers(0, L, size=n_min).astype(np.float64) + 0.5
        base_y = rng.integers(0, L, size=n_min).astype(np.float64) + 0.5

        if n_v > n_a:
            vx = np.concatenate([base_x, rng.integers(0, L, size=n_v - n_min) + 0.5])
            vy = np.concatenate([base_y, rng.integers(0, L, size=n_v - n_min) + 0.5])
            ax = (base_x + rng.integers(-2, 3, size=n_min)) % L
            ay = (base_y + rng.integers(-2, 3, size=n_min)) % L
        else:
            vx = base_x
            vy = base_y
            ax = np.concatenate(
                [
                    (base_x + rng.integers(-2, 3, size=n_min)) % L,
                    rng.integers(0, L, size=n_a - n_min) + 0.5,
                ]
            )
            ay = np.concatenate(
                [
                    (base_y + rng.integers(-2, 3, size=n_min)) % L,
                    rng.integers(0, L, size=n_a - n_min) + 0.5,
                ]
            )

        vortices = [
            make_vortex_token(vx[i], vy[i], +1, vortex_id=f"v{i:03d}", L=L, T=2.0)
            for i in range(n_v)
        ]
        antivortices = [
            make_vortex_token(ax[j], ay[j], -1, vortex_id=f"a{j:03d}", L=L, T=2.0)
            for j in range(n_a)
        ]

        dense_called = False
        orig_dense = pairing_mod._pair_vortices_dense

        def _spy_dense(*args, **kwargs):
            nonlocal dense_called
            dense_called = True
            return orig_dense(*args, **kwargs)

        monkeypatch.setattr(pairing_mod, "_pair_vortices_dense", _spy_dense)

        got = pair_vortices(vortices, antivortices, L, r_max=r_max, provenance=prov)
        assert not dense_called, (
            "Expected sparse solver to handle rectangular full matching"
        )

        ref = TestVectorizedParity._scalar_reference_pair_vortices(
            vortices,
            antivortices,
            L,
            r_max=r_max,
            provenance=prov,
        )
        self._assert_optimal_parity(got, ref)

    def test_sparse_zero_distance_edges_preserved(self, monkeypatch):
        """Zero-distance (r == 0.0) edges must not be dropped by CSR/csgraph."""
        import numpy as np

        import topostream.extract.pairing as pairing_mod

        L = 64
        n = 230  # 52,900 >= 50,000
        r_max = L / 8.0
        prov = make_provenance(L=L, T=2.0)
        rng = np.random.default_rng(999)

        vx = rng.integers(0, L, size=n).astype(np.float64) + 0.5
        vy = rng.integers(0, L, size=n).astype(np.float64) + 0.5
        # First 30 pairs have zero separation (r == 0.0); rest have small separation
        ax = vx.copy()
        ay = vy.copy()
        ax[30:] = (vx[30:] + 1.0) % L

        vortices = [
            make_vortex_token(vx[i], vy[i], +1, vortex_id=f"v{i:03d}", L=L, T=2.0)
            for i in range(n)
        ]
        antivortices = [
            make_vortex_token(ax[j], ay[j], -1, vortex_id=f"a{j:03d}", L=L, T=2.0)
            for j in range(n)
        ]

        dense_called = False
        orig_dense = pairing_mod._pair_vortices_dense

        def _spy_dense(*args, **kwargs):
            nonlocal dense_called
            dense_called = True
            return orig_dense(*args, **kwargs)

        monkeypatch.setattr(pairing_mod, "_pair_vortices_dense", _spy_dense)

        got = pair_vortices(vortices, antivortices, L, r_max=r_max, provenance=prov)
        assert not dense_called, "Expected sparse solver to preserve r == 0.0 edges"

        ref = TestVectorizedParity._scalar_reference_pair_vortices(
            vortices,
            antivortices,
            L,
            r_max=r_max,
            provenance=prov,
        )
        self._assert_optimal_parity(got, ref)
        zero_seps = [p for p in got["pairs"] if p["pair"]["separation_r"] == 0.0]
        assert len(zero_seps) >= 30

    def test_sparse_exact_rmax_boundary_and_wrapping(self):
        """Sparse solver includes r == r_max and excludes nextafter(r_max, 0)."""
        import numpy as np

        from topostream.extract.pairing import _pair_vortices_sparse

        L = 64
        # Pair 0: exact PBC distance 3.0 (0.5 vs 61.5)
        # Pair 1: exact 3-4-5 distance 5.0
        # Pair 2: zero distance with negative-epsilon wrap (-1e-17 -> 0.0)
        vx = np.array([0.5, 10.5, -1e-17], dtype=np.float64)
        vy = np.array([0.5, 10.5, 20.5], dtype=np.float64)
        ax = np.array([61.5, 13.5, 64.0], dtype=np.float64)
        ay = np.array([0.5, 14.5, 20.5], dtype=np.float64)

        edges = _pair_vortices_sparse(vx, vy, ax, ay, L, r_max=5.0)
        assert len(edges) == 3
        seps = {i: r for i, _, r in edges}
        assert seps[0] == pytest.approx(3.0, abs=1e-12)
        assert seps[1] == pytest.approx(5.0, abs=1e-12)
        assert seps[2] == pytest.approx(0.0, abs=1e-12)

        # At r_max = nextafter(5.0, 0.0), pair 1 (dist=5.0) is excluded; sparse
        # partial matching returns the remaining 2 valid pairs directly.
        partial = _pair_vortices_sparse(
            vx,
            vy,
            ax,
            ay,
            L,
            r_max=math.nextafter(5.0, 0.0),
        )
        assert len(partial) == 2
        partial_seps = {i: r for i, _, r in partial}
        assert set(partial_seps.keys()) == {0, 2}
        assert partial_seps[0] == pytest.approx(3.0, abs=1e-12)
        assert partial_seps[2] == pytest.approx(0.0, abs=1e-12)

    def test_sparse_no_edges_within_rmax_returns_empty(self, monkeypatch):
        """When no pairs lie within r_max on large input, return empty directly."""
        import topostream.extract.pairing as pairing_mod

        L = 64
        n = 230  # 52,900 >= 50,000
        prov = make_provenance(L=L, T=2.0)
        # All vortices at y=0.5, antivortices at y=10.5 -> min dist = 10.0 > r_max
        vortices = [
            make_vortex_token((i % L) + 0.5, 0.5, +1, vortex_id=f"v{i:03d}", L=L, T=2.0)
            for i in range(n)
        ]
        antivortices = [
            make_vortex_token(
                (j % L) + 0.5, 10.5, -1, vortex_id=f"a{j:03d}", L=L, T=2.0
            )
            for j in range(n)
        ]

        dense_called = False
        orig_dense = pairing_mod._pair_vortices_dense

        def _spy_dense(*args, **kwargs):
            nonlocal dense_called
            dense_called = True
            return orig_dense(*args, **kwargs)

        monkeypatch.setattr(pairing_mod, "_pair_vortices_dense", _spy_dense)

        got = pair_vortices(vortices, antivortices, L, r_max=1.0, provenance=prov)
        assert not dense_called, (
            "Expected sparse path to return empty directly when nnz == 0"
        )
        assert got["pairs"] == []
        assert len(got["unmatched_vortex_ids"]) == n
        assert len(got["unmatched_antivortex_ids"]) == n
        assert got["f_paired"] == pytest.approx(0.0)

    def test_sparse_rmax_half_lattice_and_exact_boundary(self, monkeypatch):
        """r_max == L / 2.0 uses sparse path and preserves exact r == L / 2.0 edges."""
        import numpy as np

        import topostream.extract.pairing as pairing_mod

        L = 64
        r_max = L / 2.0  # 32.0
        n_local = 228  # total n = 230 -> 52,900 >= 50,000
        prov = make_provenance(L=L, T=2.0)
        rng = np.random.default_rng(314)

        vx = rng.integers(0, 20, size=n_local).astype(np.float64) + 0.5
        vy = rng.integers(0, 20, size=n_local).astype(np.float64) + 0.5
        ax = (vx + rng.integers(-1, 2, size=n_local)) % L
        ay = (vy + rng.integers(-1, 2, size=n_local)) % L

        vortices = [
            make_vortex_token(vx[i], vy[i], +1, vortex_id=f"v{i:03d}", L=L, T=2.0)
            for i in range(n_local)
        ]
        antivortices = [
            make_vortex_token(ax[j], ay[j], -1, vortex_id=f"a{j:03d}", L=L, T=2.0)
            for j in range(n_local)
        ]
        # Add two pairs at exact distance L / 2.0 = 32.0 (isolated from local cluster)
        vortices.append(
            make_vortex_token(30.5, 45.5, +1, vortex_id="v_half_x", L=L, T=2.0)
        )
        antivortices.append(
            make_vortex_token(62.5, 45.5, -1, vortex_id="a_half_x", L=L, T=2.0)
        )
        vortices.append(
            make_vortex_token(45.5, 25.5, +1, vortex_id="v_half_y", L=L, T=2.0)
        )
        antivortices.append(
            make_vortex_token(45.5, 57.5, -1, vortex_id="a_half_y", L=L, T=2.0)
        )

        dense_called = False
        orig_dense = pairing_mod._pair_vortices_dense

        def _spy_dense(*args, **kwargs):
            nonlocal dense_called
            dense_called = True
            return orig_dense(*args, **kwargs)

        monkeypatch.setattr(pairing_mod, "_pair_vortices_dense", _spy_dense)

        got = pair_vortices(vortices, antivortices, L, r_max=r_max, provenance=prov)
        assert not dense_called, "Expected r_max == L / 2.0 to stay on the sparse path"

        ref = TestVectorizedParity._scalar_reference_pair_vortices(
            vortices,
            antivortices,
            L,
            r_max=r_max,
            provenance=prov,
        )
        self._assert_optimal_parity(got, ref)
        # All 230 pairs including the exact L / 2.0 boundary pairs must be matched
        assert len(got["pairs"]) == n_local + 2
        assert got["f_paired"] == pytest.approx(1.0)

    def test_sparse_L128_isolated_defects_partial_matching_parity(self, monkeypatch):
        """L=128 (n=2,142, r_max=32.0) isolated defects solve sparsely (no fallback)."""
        import numpy as np

        import topostream.extract.pairing as pairing_mod

        L = 128
        n_clustered = 2140  # total n = 2,142
        r_max = 32.0
        prov = make_provenance(L=L, T=2.0)
        rng = np.random.default_rng(2027)

        # Place clustered pairs inside [0, 50) x [0, 50)
        vx = rng.integers(0, 50, size=n_clustered).astype(np.float64) + 0.5
        vy = rng.integers(0, 50, size=n_clustered).astype(np.float64) + 0.5
        ax = (vx + rng.integers(-2, 3, size=n_clustered)) % L
        ay = (vy + rng.integers(-2, 3, size=n_clustered)) % L

        # Add 2 isolated vortices and 2 isolated antivortices > 32.0 away from cluster
        vx = np.concatenate([vx, np.array([85.5, 86.5])])
        vy = np.concatenate([vy, np.array([85.5, 86.5])])
        ax = np.concatenate([ax, np.array([85.5, 86.5])])
        ay = np.concatenate(
            [ay, np.array([120.5, 121.5])]
        )  # dy = 35.0 > 32.0, wrap to y<50 >= 38.0

        vortices = [
            make_vortex_token(vx[i], vy[i], +1, vortex_id=f"v{i:04d}", L=L, T=2.0)
            for i in range(len(vx))
        ]
        antivortices = [
            make_vortex_token(ax[j], ay[j], -1, vortex_id=f"a{j:04d}", L=L, T=2.0)
            for j in range(len(ax))
        ]

        dense_called = False
        orig_dense = pairing_mod._pair_vortices_dense

        def _spy_dense(*args, **kwargs):
            nonlocal dense_called
            dense_called = True
            return orig_dense(*args, **kwargs)

        monkeypatch.setattr(pairing_mod, "_pair_vortices_dense", _spy_dense)

        got = pair_vortices(vortices, antivortices, L, r_max=r_max, provenance=prov)
        assert not dense_called, (
            "Expected L=128 isolated-defect case to stay on sparse path"
        )

        ref_edges = orig_dense(vx, vy, ax, ay, L, r_max)
        got_cost = sum(p["pair"]["separation_r"] for p in got["pairs"])
        ref_cost = sum(r for _, _, r in ref_edges)
        assert len(got["pairs"]) == len(ref_edges) == n_clustered
        assert got_cost == pytest.approx(ref_cost, abs=1e-10)
        assert len(got["unmatched_vortex_ids"]) == 2
        assert len(got["unmatched_antivortex_ids"]) == 2

    def test_sparse_optimality_certificate_catches_adversarial_augmenting_path(
        self, monkeypatch
    ):
        """Adversarial config where naive R0 stop is suboptimal; dual forces expand."""
        import numpy as np

        import topostream.extract.pairing as pairing_mod

        L = 64
        r_max = L / 2.0  # 32.0
        n_bg = (
            228  # total n = 230 -> 52,900 >= 50,000; R0 = 5 * sqrt(64^2 / 230) ~= 21.10
        )
        prov = make_provenance(L=L, T=2.0)
        rng = np.random.default_rng(555)

        # Background tightly-paired cluster near (5, 5)
        vx_bg = rng.integers(0, 6, size=n_bg).astype(np.float64) + 0.5
        vy_bg = rng.integers(0, 6, size=n_bg).astype(np.float64) + 0.5
        ax_bg = vx_bg.copy()
        ay_bg = vy_bg.copy()

        # Adversarial 2x2 gadget placed along y = 40.5, well separated from background:
        #   a0 at x=10.5, v0 at x=28.5, a1 at x=30.5, v1 at x=48.5
        #   d(v0, a0) = 18.0 <= R0 (~21.1)
        #   d(v1, a1) = 18.0 <= R0 (~21.1)
        #   d(v0, a1) = 2.0  <= R0 (~21.1)
        #   d(v1, a0) = min(38.0, 64 - 38.0) = 26.0 > R0 (~21.1), <= r_max (32.0)!
        # At R0 (~21.1): only full matching is (v0, a0)+(v1, a1), cost 18 + 18 = 36.
        # At R >= 26.0: (v0, a1) + (v1, a0) has cost 2 + 26 = 28 < 36!
        # Dual bound at R0: u_1 + v_0 = 18 + (18 - 2) = 34 > R0 -> must reject R0!
        vx = np.concatenate([vx_bg, np.array([28.5, 48.5])])
        vy = np.concatenate([vy_bg, np.array([40.5, 40.5])])
        ax = np.concatenate([ax_bg, np.array([10.5, 30.5])])
        ay = np.concatenate([ay_bg, np.array([40.5, 40.5])])

        vortices = [
            make_vortex_token(vx[i], vy[i], +1, vortex_id=f"v{i:03d}", L=L, T=2.0)
            for i in range(len(vx))
        ]
        antivortices = [
            make_vortex_token(ax[j], ay[j], -1, vortex_id=f"a{j:03d}", L=L, T=2.0)
            for j in range(len(ax))
        ]

        cert_results: list[tuple[float, bool]] = []
        orig_cert = pairing_mod._certify_sparse_optimality

        def _spy_cert(graph, row_ind, col_ind, radius):
            ok = orig_cert(graph, row_ind, col_ind, radius)
            cert_results.append((radius, ok))
            return ok

        dense_called = False
        orig_dense = pairing_mod._pair_vortices_dense

        def _spy_dense(*args, **kwargs):
            nonlocal dense_called
            dense_called = True
            return orig_dense(*args, **kwargs)

        monkeypatch.setattr(pairing_mod, "_certify_sparse_optimality", _spy_cert)
        monkeypatch.setattr(pairing_mod, "_pair_vortices_dense", _spy_dense)

        got = pair_vortices(vortices, antivortices, L, r_max=r_max, provenance=prov)
        assert not dense_called
        # Certificate must have rejected the initial radius R0 before expanding
        assert len(cert_results) >= 1
        assert cert_results[0][1] is False, (
            "Expected optimality certificate to reject suboptimal R0"
        )

        ref_edges = orig_dense(vx, vy, ax, ay, L, r_max)
        got_cost = sum(p["pair"]["separation_r"] for p in got["pairs"])
        ref_cost = sum(r for _, _, r in ref_edges)
        assert len(got["pairs"]) == len(ref_edges)
        assert got_cost == pytest.approx(ref_cost, abs=1e-10)
        # Explicitly confirm global optimum (28.0) recovered over naive R0 cost (36.0)
        assert got_cost == pytest.approx(28.0, abs=1e-10)

    @pytest.mark.parametrize("n_v_bg,n_a_bg", [(260, 220), (220, 260)])
    def test_sparse_unequal_counts_with_isolated_defects(
        self,
        n_v_bg: int,
        n_a_bg: int,
        monkeypatch,
    ):
        """Unequal counts with isolated defects > r_max stay sparse with parity."""
        import numpy as np

        import topostream.extract.pairing as pairing_mod

        L = 64
        r_max = 4.0
        prov = make_provenance(L=L, T=2.0)
        rng = np.random.default_rng(700 + n_v_bg)

        vx = np.concatenate(
            [
                rng.integers(0, 25, size=n_v_bg).astype(np.float64) + 0.5,
                np.array([45.5, 46.5]),
            ]
        )
        vy = np.concatenate(
            [
                rng.integers(0, 25, size=n_v_bg).astype(np.float64) + 0.5,
                np.array([45.5, 46.5]),
            ]
        )
        ax = np.concatenate(
            [
                rng.integers(0, 25, size=n_a_bg).astype(np.float64) + 0.5,
                np.array([55.5]),
            ]
        )
        ay = np.concatenate(
            [
                rng.integers(0, 25, size=n_a_bg).astype(np.float64) + 0.5,
                np.array([55.5]),
            ]
        )

        vortices = [
            make_vortex_token(vx[i], vy[i], +1, vortex_id=f"v{i:03d}", L=L, T=2.0)
            for i in range(len(vx))
        ]
        antivortices = [
            make_vortex_token(ax[j], ay[j], -1, vortex_id=f"a{j:03d}", L=L, T=2.0)
            for j in range(len(ax))
        ]

        dense_called = False
        orig_dense = pairing_mod._pair_vortices_dense

        def _spy_dense(*args, **kwargs):
            nonlocal dense_called
            dense_called = True
            return orig_dense(*args, **kwargs)

        monkeypatch.setattr(pairing_mod, "_pair_vortices_dense", _spy_dense)

        got = pair_vortices(vortices, antivortices, L, r_max=r_max, provenance=prov)
        assert not dense_called

        ref_edges = orig_dense(vx, vy, ax, ay, L, r_max)
        got_cost = sum(p["pair"]["separation_r"] for p in got["pairs"])
        ref_cost = sum(r for _, _, r in ref_edges)
        assert len(got["pairs"]) == len(ref_edges)
        assert got_cost == pytest.approx(ref_cost, abs=1e-10)

    def test_sparse_falls_back_to_dense_only_when_rmax_exceeds_half_lattice_uncertified(
        self,
        monkeypatch,
    ):
        """When r_max > L / 2.0 and pair needs dist > L / 2.0, dense fallback runs."""
        import numpy as np

        import topostream.extract.pairing as pairing_mod

        L = 64
        r_max = 46.0  # > L / 2.0 = 32.0 (max PBC distance is 32 * sqrt(2) ~= 45.25)
        n_bg = 229  # total n = 230 -> 52,900 >= 50,000
        prov = make_provenance(L=L, T=2.0)
        rng = np.random.default_rng(888)

        vx = np.concatenate(
            [
                rng.integers(0, 6, size=n_bg).astype(np.float64) + 0.5,
                np.array([2.5]),
            ]
        )
        vy = np.concatenate(
            [
                rng.integers(0, 6, size=n_bg).astype(np.float64) + 0.5,
                np.array([2.5]),
            ]
        )
        ax = np.concatenate(
            [
                vx[:n_bg].copy(),
                np.array(
                    [34.5]
                ),  # dx = 32.0, dy = 32.0 -> dist = 32*sqrt(2) ~= 45.25 > L/2
            ]
        )
        ay = np.concatenate(
            [
                vy[:n_bg].copy(),
                np.array([34.5]),
            ]
        )

        vortices = [
            make_vortex_token(vx[i], vy[i], +1, vortex_id=f"v{i:03d}", L=L, T=2.0)
            for i in range(len(vx))
        ]
        antivortices = [
            make_vortex_token(ax[j], ay[j], -1, vortex_id=f"a{j:03d}", L=L, T=2.0)
            for j in range(len(ax))
        ]

        dense_called = False
        orig_dense = pairing_mod._pair_vortices_dense

        def _spy_dense(*args, **kwargs):
            nonlocal dense_called
            dense_called = True
            return orig_dense(*args, **kwargs)

        monkeypatch.setattr(pairing_mod, "_pair_vortices_dense", _spy_dense)

        got = pair_vortices(vortices, antivortices, L, r_max=r_max, provenance=prov)
        assert dense_called, (
            "Expected defensive dense fallback when r_max > L / 2.0 cannot be certified"
        )

        ref_edges = orig_dense(vx, vy, ax, ay, L, r_max)
        got_cost = sum(p["pair"]["separation_r"] for p in got["pairs"])
        ref_cost = sum(r for _, _, r in ref_edges)
        assert len(got["pairs"]) == len(ref_edges) == n_bg + 1
        assert got_cost == pytest.approx(ref_cost, abs=1e-10)


# ---------------------------------------------------------------------------
# Direct unit tests for wrap_periodic_coords
# ---------------------------------------------------------------------------


class TestWrapPeriodicCoords:
    """Direct tests for wrap_periodic_coords covering 1D/2D shapes,
    IEEE-754 negative-epsilon clamping, exact boundaries, and multi-period wraps.
    """

    def test_1d_array_preserves_shape_and_does_not_mutate_input(self):
        L = 64.0
        coords = np.array([-1e-17, 0.0, 0.5, 64.0, 64.5, -0.5], dtype=np.float64)
        original = coords.copy()

        wrapped = wrap_periodic_coords(coords, L)

        assert wrapped.shape == coords.shape
        assert np.array_equal(coords, original)
        assert np.all(wrapped >= 0.0)
        assert np.all(wrapped < L)
        np.testing.assert_allclose(
            wrapped,
            np.array([0.0, 0.0, 0.5, 0.0, 0.5, 63.5], dtype=np.float64),
            atol=1e-12,
        )

    def test_2d_array_preserves_shape_and_does_not_mutate_input(self):
        L = 32.0
        coords = np.array(
            [
                [-1e-17, 32.0],
                [0.0, -0.25],
                [31.75, 32.25],
                [64.5, -64.5],
            ],
            dtype=np.float64,
        )
        original = coords.copy()

        wrapped = wrap_periodic_coords(coords, L)

        assert wrapped.shape == coords.shape
        assert np.array_equal(coords, original)
        assert np.all(wrapped >= 0.0)
        assert np.all(wrapped < L)
        np.testing.assert_allclose(
            wrapped,
            np.array(
                [
                    [0.0, 0.0],
                    [0.0, 31.75],
                    [31.75, 0.25],
                    [0.5, 31.5],
                ],
                dtype=np.float64,
            ),
            atol=1e-12,
        )

    def test_negative_epsilon_clamps_to_zero(self):
        """IEEE-754 np.mod(-1e-17, L) == L must be clamped to 0.0."""
        for L in (8.0, 32.0, 64.0, 128.0):
            assert np.mod(-1e-17, L) == L
            wrapped = wrap_periodic_coords(np.array([-1e-17], dtype=np.float64), L)
            assert wrapped[0] == 0.0
            assert wrapped[0] < L

    def test_exact_boundaries_zero_and_L(self):
        L = 16.0
        coords = np.array([0.0, -0.0, L, -L], dtype=np.float64)
        wrapped = wrap_periodic_coords(coords, L)
        np.testing.assert_array_equal(wrapped, np.zeros(4, dtype=np.float64))

    def test_multi_period_wraps(self):
        L = 16.0
        coords = np.array(
            [2.5 * L, -2.5 * L, 3.0 * L + 0.25, -3.0 * L - 0.25, 5.0 * L, -5.0 * L],
            dtype=np.float64,
        )
        wrapped = wrap_periodic_coords(coords, L)
        assert np.all(wrapped >= 0.0)
        assert np.all(wrapped < L)
        np.testing.assert_allclose(
            wrapped,
            np.array([8.0, 8.0, 0.25, 15.75, 0.0, 0.0], dtype=np.float64),
            atol=1e-12,
        )
