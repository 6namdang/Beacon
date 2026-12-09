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


class TestBystanderAttribution:
    """A residue whose every edit is silent must not be presented as the cause.

    One guide edits every target base in its window, so two residues can share a
    guide and inherit its entire effect, z and FDR. In the demo, guide g00058 makes
    W39R (missense, destabilizing) and Y37= (synonymous); both residues scored
    identically and Y37 came second in the hit table, described as "synonymous:
    does not change the protein sequence" -- a flat contradiction on a top hit, and
    an invitation to go and study the wrong residue.
    """

    @staticmethod
    def _variants():
        return pd.DataFrame({
            "guide_id": ["g1", "g1", "g2"],
            "protein_pos": [39, 37, 60],
            "aa_ref": ["W", "Y", "A"], "aa_alt": ["R", "Y", "V"],
            "consequence": ["missense_variant", "synonymous_variant", "missense_variant"],
            "hgvs_p": ["p.Trp39Arg", "p.Tyr37=", "p.Ala60Val"],
            "mechanism": ["destabilizing", "synonymous", "destabilizing"],
        })

    @staticmethod
    def _hits():
        return pd.DataFrame({
            "protein_pos": [37, 39, 60],
            "hit_tier": ["consensus"] * 3, "is_hit": [True] * 3,
            "effect_meta": [-6.7, -6.7, -2.0], "z_meta": [-9.5, -9.5, -4.0],
            "fdr_meta": [4e-20, 4e-20, 1e-4], "n_screens": [2, 2, 2],
            "n_concordant": [2, 2, 2], "frac_concordant": [1.0, 1.0, 1.0],
            "i2": [0.0] * 3, "n_guides_total": [1, 1, 1], "direction": ["depleted"] * 3,
            "priority_score": [0.96, 1.0, 0.5],
        })

    def test_silent_residue_is_marked_inherited_with_its_driver(self):
        from beacon.interpret import residue_attribution
        a = residue_attribution(self._variants()).set_index("protein_pos")
        assert a.loc[37, "attribution"] == "inherited"
        assert a.loc[37, "driver_positions"] == "39"
        assert a.loc[39, "attribution"] == "own"
        assert a.loc[60, "attribution"] == "own"

    def test_bundle_names_the_driver(self):
        from beacon.interpret import build_evidence_bundle
        b = build_evidence_bundle(37, hits=self._hits(), variants=self._variants())
        attr = b["attribution"]
        assert attr["has_own_coding_change"] is False
        assert attr["driver_positions"] == [39]
        assert any("Trp39Arg" in str(c) for c in b["caveats"]), b["caveats"]

    def test_narrative_does_not_call_a_top_hit_inconsequential(self):
        from beacon.interpret import build_evidence_bundle, narrate_residue
        b = build_evidence_bundle(37, hits=self._hits(), variants=self._variants())
        text = narrate_residue(b)
        assert "does not change the protein sequence" not in text
        assert "not at this residue" in text
        assert "p.Trp39Arg" in text

    def test_the_real_driver_is_narrated_normally(self):
        from beacon.interpret import build_evidence_bundle, narrate_residue
        b = build_evidence_bundle(39, hits=self._hits(), variants=self._variants())
        assert b["attribution"]["has_own_coding_change"] is True
        assert "not at this residue" not in narrate_residue(b)

    def test_a_silent_residue_with_no_coedited_driver_still_says_so(self):
        from beacon.interpret import build_evidence_bundle, narrate_residue
        v = pd.DataFrame({
            "guide_id": ["g9"], "protein_pos": [12], "aa_ref": ["L"], "aa_alt": ["L"],
            "consequence": ["synonymous_variant"], "hgvs_p": ["p.Leu12="],
            "mechanism": ["synonymous"],
        })
        h = pd.DataFrame({"protein_pos": [12], "hit_tier": ["consensus"], "is_hit": [True],
                          "effect_meta": [-3.0], "z_meta": [-5.0], "fdr_meta": [1e-6],
                          "n_screens": [2], "n_concordant": [2], "frac_concordant": [1.0],
                          "i2": [0.0], "n_guides_total": [1], "direction": ["depleted"],
                          "priority_score": [0.9]})
        b = build_evidence_bundle(12, hits=h, variants=v)
        assert b["attribution"]["driver_positions"] == []
        assert "every edit here is silent" in narrate_residue(b)

    def test_not_called_residues_are_left_alone(self):
        """Attribution only rewrites the story for residues that were called."""
        from beacon.interpret import build_evidence_bundle, narrate_residue
        h = self._hits()
        h.loc[h.protein_pos == 37, "hit_tier"] = "not_hit"
        h.loc[h.protein_pos == 37, "is_hit"] = False
        b = build_evidence_bundle(37, hits=h, variants=self._variants())
        assert "not at this residue" not in narrate_residue(b)


class TestSingleQCVerdict:
    """One screen, one verdict, one reason.

    screen_qc used to decide pass/fail against `replicate_r_min` and an AUC *band*,
    and the pipeline then recomputed the same decision against `replicate_r_mean`
    and an AUC *threshold* and overwrote qc_pass. So `beacon screens` and
    `beacon run` could disagree about the same screen, and the QC table's reason
    and the pipeline's warning were built by separate code that could drift.
    """

    @staticmethod
    def _screen(auc_sep: float, n: int = 120, seed: int = 0):
        """A normalised screen whose LoF controls separate by `auc_sep` sigma."""
        rng = np.random.default_rng(seed)
        pos = rng.normal(-auc_sep, 1.0, n // 4)
        neg = rng.normal(0.0, 1.0, n - n // 4)
        score = np.concatenate([pos, neg])
        df = pd.DataFrame({
            "guide_id": [f"g{i}" for i in range(n)],
            "score_norm": score,
            "rep::A": score + rng.normal(0, 0.3, n),
            "rep::B": score + rng.normal(0, 0.3, n),
        })
        ann = pd.DataFrame({
            "guide_id": df["guide_id"],
            "allele_consequence": ["stop_gained"] * (n // 4) + ["synonymous_variant"] * (n - n // 4),
            "category": ["targeting"] * (n // 4) + ["non_targeting"] * (n - n // 4),
        })
        return df, ann

    def test_reason_is_empty_exactly_when_it_passes(self):
        from beacon.screens import screen_qc
        for sep in (0.0, 3.0):
            df, ann = self._screen(sep)
            qc = screen_qc(df, guide_annotation=ann)
            assert bool(qc["qc_reason"]) != bool(qc["qc_pass"]), qc

    def test_reason_quotes_the_threshold_it_applied(self):
        from beacon.screens import screen_qc
        df, ann = self._screen(0.0)
        qc = screen_qc(df, guide_annotation=ann, min_control_auc=0.6)
        assert not qc["qc_pass"]
        assert "control_auc" in qc["qc_reason"] and "0.6" in qc["qc_reason"]

    def test_caller_thresholds_are_honoured(self):
        """The pipeline passes its own thresholds; screen_qc must apply those."""
        from beacon.screens import screen_qc
        df, ann = self._screen(0.6)
        strict = screen_qc(df, guide_annotation=ann, min_control_auc=0.99)
        lax = screen_qc(df, guide_annotation=ann, min_control_auc=0.50)
        assert not strict["qc_pass"] and lax["qc_pass"]
        assert "0.99" in strict["qc_reason"]

    def test_flags_describe_but_do_not_decide(self):
        """A weak replicate should be visible without being fatal on its own."""
        from beacon.screens import screen_qc
        df, ann = self._screen(3.0)
        qc = screen_qc(df, guide_annotation=ann)
        # strong separation: passes, whatever the descriptive flags say
        assert qc["qc_pass"]
        assert "control_auc" not in str(qc["qc_reason"])

    def test_pipeline_warning_is_the_table_reason_verbatim(self):
        """The warning must quote qc_reason, not rebuild it."""
        import re
        from beacon.simulate import simulate_dataset
        from beacon.pipeline import PipelineConfig, run_pipeline
        import tempfile, pathlib
        with tempfile.TemporaryDirectory() as td:
            ds = simulate_dataset(outdir=td, seed=7)
            cfg = PipelineConfig(fasta=ds.paths["fasta"], gtf=ds.paths["gtf"],
                                 gene="DEMOK1",
                                 library=ds.paths["library"],
                                 screens=ds.paths["manifest"],
                                 structure=ds.paths["structure"],
                                 outdir=str(pathlib.Path(td) / "out"),
                                 n_permutations=50)
            res = run_pipeline(cfg, verbose=False)
            failed = res.qc[~res.qc["qc_pass"].astype(bool)]
            assert len(failed), "the simulation plants one failing screen"
            for _, row in failed.iterrows():
                hits = [w for w in res.warnings if row["screen_id"] in w]
                assert hits, f"no warning for {row['screen_id']}"
                assert str(row["qc_reason"]) in hits[0], (
                    f"warning {hits[0]!r} does not quote qc_reason "
                    f"{row['qc_reason']!r} verbatim")
