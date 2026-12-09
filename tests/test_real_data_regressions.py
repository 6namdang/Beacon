"""Regressions for defects that only a real screen exposed.

Every test here corresponds to something that was wrong in BEACON and that the
simulated benchmark could not reveal, because the simulation has a confident
structure, overwhelmingly depleting effects, and an exhaustively labelled truth
table. The Hanna et al. 2021 BRCA1 screens have none of those properties.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from beacon.benchmark import benchmark_table
from beacon.meta import HitCallConfig, call_hits, _structure_confidence


def _consensus(effects, pvals, n=None):
    n = n or len(effects)
    return pd.DataFrame({
        "protein_pos": np.arange(1, n + 1),
        "effect_meta": effects, "se_meta": [0.1] * n,
        "z_meta": np.array(effects) / 0.1,
        "p_meta": pvals, "fdr_meta": pvals,
        "n_screens": [4] * n, "frac_concordant": [1.0] * n,
        "i2": [0.0] * n, "n_guides_total": [3] * n,
    })


class TestDirectionalPriority:
    """`|effect|` ranked enriched residues alongside depleted ones.

    In a dropout screen that puts the library's upward drifters at the top of a
    loss-of-function list. BRCA1's non-targeting controls sit at +0.36 log2FC, so
    this is not a corner case on real data.
    """

    def test_enriched_residue_does_not_outrank_depleted_one(self):
        # equally significant, opposite directions
        con = _consensus([-1.0, +1.0], [1e-6, 1e-6])
        out = call_hits(con, config=HitCallConfig(direction="depleted"))
        out = out.set_index("protein_pos")
        assert out.loc[1, "priority_score"] > out.loc[2, "priority_score"], (
            "a depleted residue must outrank an equally significant enriched one "
            "when the analysis asks for depletion")

    def test_enriched_direction_reverses_the_ranking(self):
        con = _consensus([-1.0, +1.0], [1e-6, 1e-6])
        out = call_hits(con, config=HitCallConfig(direction="enriched")).set_index("protein_pos")
        assert out.loc[2, "priority_score"] > out.loc[1, "priority_score"]

    def test_both_directions_rank_by_magnitude(self):
        con = _consensus([-2.0, +1.0], [1e-6, 1e-3])
        out = call_hits(con, config=HitCallConfig(direction="both")).set_index("protein_pos")
        assert out.loc[1, "priority_score"] > out.loc[2, "priority_score"]

    def test_significance_term_is_one_sided_under_a_direction(self):
        """A wrong-direction residue must not win on its p-value alone."""
        # residue 2 is far more significant, but goes the wrong way
        con = _consensus([-0.3, +3.0], [1e-2, 1e-30])
        out = call_hits(con, config=HitCallConfig(direction="depleted")).set_index("protein_pos")
        assert out.loc[1, "priority_score"] > out.loc[2, "priority_score"]


class TestStructureConfidence:
    """Spatial evidence must be discounted on coordinates nobody believes.

    BRCA1's AlphaFold model has median pLDDT 31 -- AlphaFold's own guidance says
    below 50 should not be interpreted -- yet the spatial term carried full weight.
    """

    @pytest.mark.parametrize("plddt,expected", [
        (95.0, 1.0),    # very high
        (90.0, 1.0),    # top of the band
        (70.0, 0.5),    # confident/low boundary
        (50.0, 0.0),    # AlphaFold's "do not interpret" line
        (31.0, 0.0),    # BRCA1's median
    ])
    def test_plddt_maps_to_confidence(self, plddt, expected):
        hits = pd.DataFrame({"protein_pos": [1]})
        rf = pd.DataFrame({"protein_pos": [1], "plddt": [plddt]})
        got = _structure_confidence(hits, rf)
        assert got is not None
        assert got[0] == pytest.approx(expected, abs=1e-6)

    def test_absent_plddt_means_full_confidence(self):
        """An experimental structure has no pLDDT; its coordinates are taken as given."""
        hits = pd.DataFrame({"protein_pos": [1, 2]})
        rf = pd.DataFrame({"protein_pos": [1, 2], "rsa": [0.1, 0.5]})
        assert _structure_confidence(hits, rf) is None

    def test_fraction_scaled_plddt_is_rescaled(self):
        hits = pd.DataFrame({"protein_pos": [1]})
        rf = pd.DataFrame({"protein_pos": [1], "plddt": [0.95]})
        assert _structure_confidence(hits, rf)[0] == pytest.approx(1.0)


class TestPartialTruth:
    """A truth table that covers part of the protein says nothing about the rest.

    Saturation genome editing covered BRCA1's RING and BRCT domains only. Counting
    the other 265 tested residues as confirmed negatives invents true negatives,
    which deflates precision and drags ROC AUC toward chance.
    """

    @staticmethod
    def _hits():
        return pd.DataFrame({"protein_pos": [1, 2, 3, 4],
                             "hit_tier": ["consensus", "not_hit", "consensus", "not_hit"],
                             "priority_score": [0.9, 0.1, 0.8, 0.2]})

    def test_labelled_truth_drops_uncovered_positions(self):
        truth = pd.DataFrame({"protein_pos": [1, 2], "is_true_hit": [True, False]})
        m = benchmark_table(self._hits(), truth)
        assert sorted(m["protein_pos"]) == [1, 2]
        assert m.attrs["n_unlabelled_dropped"] == 2

    def test_bare_position_list_still_treats_absent_as_negative(self):
        """A list of true-hit positions does name every positive, by construction."""
        truth = pd.DataFrame({"protein_pos": [1, 3]})
        m = benchmark_table(self._hits(), truth)
        assert len(m) == 4
        assert m.set_index("protein_pos")["is_true_hit"].to_dict() == {
            1: True, 2: False, 3: True, 4: False}

    def test_negative_mode_restores_the_old_behaviour(self):
        truth = pd.DataFrame({"protein_pos": [1, 2], "is_true_hit": [True, False]})
        m = benchmark_table(self._hits(), truth, unlabelled="negative")
        assert len(m) == 4
        assert not m.set_index("protein_pos").loc[4, "is_true_hit"]

    def test_continuous_truth_is_also_partial(self):
        truth = pd.DataFrame({"protein_pos": [1, 2], "true_effect": [-2.0, 0.0]})
        m = benchmark_table(self._hits(), truth)
        assert sorted(m["protein_pos"]) == [1, 2]

    def test_invalid_mode_is_rejected(self):
        truth = pd.DataFrame({"protein_pos": [1], "is_true_hit": [True]})
        with pytest.raises(ValueError, match="auto/drop/negative"):
            benchmark_table(self._hits(), truth, unlabelled="sometimes")


class TestScoreColumnOrientation:
    """A lower-is-better score ranked as higher-is-better returns 1 - AUC.

    That reads as "slightly worse than chance" rather than as an inverted ranking,
    which is exactly how it survived the simulated benchmark: priority_score, the
    default, happens to be higher-is-better.
    """

    @staticmethod
    def _frames():
        hits = pd.DataFrame({
            "protein_pos": [1, 2, 3, 4],
            "hit_tier": ["consensus", "consensus", "not_hit", "not_hit"],
            "effect_meta": [-2.0, -1.5, 0.1, 0.2],
            "z_meta": [-8.0, -6.0, 0.4, 0.8],
            "fdr_meta": [1e-6, 1e-4, 0.8, 0.9],
            "priority_score": [0.9, 0.8, 0.1, 0.05],
        })
        truth = pd.DataFrame({"protein_pos": [1, 2, 3, 4],
                              "is_true_hit": [True, True, False, False]})
        return hits, truth

    @pytest.mark.parametrize("col", ["effect_meta", "z_meta", "fdr_meta", "priority_score"])
    def test_perfect_ranking_scores_one_whichever_column(self, col):
        from beacon.benchmark import evaluate_hits
        hits, truth = self._frames()
        res = evaluate_hits(hits, truth, score_col=col)
        assert res["ranking"]["roc_auc"] == pytest.approx(1.0), (
            f"{col} is perfectly separating; AUC near 0 means its sign is handled "
            f"the wrong way round")
