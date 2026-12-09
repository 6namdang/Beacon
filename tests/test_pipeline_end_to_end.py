"""End-to-end pipeline, screen normalisation, and benchmark behaviour.

One module-scoped run of the real pipeline on the simulated dataset, then assertions
about its outputs. This is the test that would catch a stage-contract break (a renamed
column between two modules), which unit tests on each module cannot see.
"""

from __future__ import annotations

import json
import re
import os

import numpy as np
import pandas as pd
import pytest

from beacon.benchmark import evaluate_hits
from beacon.pipeline import PipelineConfig, run_pipeline
from beacon.screens import normalise_screen, screen_qc
from beacon.simulate import simulate_dataset


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    base = tmp_path_factory.mktemp("beacon")
    ds = simulate_dataset(str(base / "data"), seed=7)
    cfg = PipelineConfig(
        fasta=ds.paths["fasta"], gtf=ds.paths["gtf"], library=ds.paths["library"],
        screens=ds.paths["manifest"], structure=ds.paths["structure"],
        domains=ds.paths["domains"], sites=ds.paths["sites"],
        known_variants=ds.paths["known_variants"], truth=ds.paths["truth"],
        outdir=str(base / "out"), gene="DEMOK1", n_permutations=300, seed=0,
        n_narratives=5,
    )
    return ds, run_pipeline(cfg, verbose=False)


# --------------------------------------------------------------------------------------
# the simulated dataset itself
# --------------------------------------------------------------------------------------


def test_simulated_transcript_encodes_the_designed_protein(run):
    ds, res = run
    assert res.protein_seq == ds.meta["protein_sequence"]
    assert len(res.protein_seq) == ds.meta["protein_length"]
    assert res.gene == "DEMOK1"


def test_simulation_writes_every_declared_file(run):
    ds, res = run
    for key, path in ds.paths.items():
        assert os.path.exists(path), f"{key} missing"
        assert os.path.getsize(path) > 0, f"{key} empty"


def test_simulated_library_has_targeting_and_control_guides(run):
    ds, res = run
    lib = pd.read_csv(ds.paths["library"])
    counts = lib["category"].value_counts()
    assert counts.get("targeting", 0) > 50
    assert counts.get("non_targeting", 0) > 50


# --------------------------------------------------------------------------------------
# stage outputs and contracts
# --------------------------------------------------------------------------------------


def test_every_stage_produced_a_table(run):
    ds, res = run
    for name in ("edits", "guides", "guide_residue", "residue_features", "variants",
                 "per_screen", "qc", "consensus", "rra", "hits", "enrichment"):
        df = res.tables()[name]
        assert df is not None and len(df) > 0, f"{name} is empty"


def test_outputs_were_written_to_disk(run):
    ds, res = run
    for name in ("hits", "consensus", "per_screen", "qc", "report", "run"):
        assert name in res.paths and os.path.exists(res.paths[name]), name
    with open(res.paths["run"]) as fh:
        meta = json.load(fh)
    assert meta["gene"] == "DEMOK1"
    assert meta["protein_length"] == len(res.protein_seq)


def test_hits_cover_only_real_residues(run):
    ds, res = run
    pos = res.hits["protein_pos"]
    assert pos.min() >= 1 and pos.max() <= len(res.protein_seq)
    assert pos.is_unique, "a residue must appear at most once in the hits table"


def test_guide_residue_weights_sum_to_one_per_guide(run):
    """A guide's score is split across the residues it edits, so its weights must sum
    to 1 -- otherwise a multi-edit guide would count more than once in the collapse."""
    ds, res = run
    gr = res.guide_residue
    sums = gr.groupby(["guide_id", "editor"])["weight_norm"].sum()
    assert np.allclose(sums.to_numpy(), 1.0, atol=1e-6)


def test_bystander_guides_exist_and_map_to_several_residues(run):
    ds, res = run
    per_guide = res.guide_residue.groupby(["guide_id", "editor"]).size()
    assert (per_guide > 1).any(), "no bystander editing in the simulated library"


def test_consequence_classes_are_plausible(run):
    ds, res = run
    cons = res.guides["allele_consequence"].value_counts()
    assert cons.get("missense_variant", 0) > 0
    assert cons.get("synonymous_variant", 0) > 0
    # editors only reach bases in their window, so most guides make no coding change
    assert set(cons.index) <= {
        "missense_variant", "synonymous_variant", "stop_gained", "start_lost",
        "splice_donor_variant", "splice_acceptor_variant", "splice_region_variant",
        "intron_variant", "5_prime_utr_variant", "3_prime_utr_variant",
        "upstream_gene_variant", "downstream_gene_variant", "intergenic_variant",
        "stop_lost", "no_edit",
    }


def test_variant_features_are_joined_to_structure(run):
    ds, res = run
    v = res.variants
    coding = v[v["protein_pos"].notna()]
    assert len(coding) > 0
    assert coding["rsa"].notna().any(), "structural features did not reach the variants"
    assert coding["destab_score"].between(0, 1).all()
    assert coding["mechanism"].notna().all()


# --------------------------------------------------------------------------------------
# QC caught the deliberately broken screen
# --------------------------------------------------------------------------------------


def test_the_noise_screen_fails_qc_and_the_others_pass(run):
    """The simulation plants one pure-noise screen; QC must single it out."""
    ds, res = run
    qc = res.qc.set_index("screen_id")
    failed = qc.index[~qc["qc_pass"].astype(bool)].tolist()
    assert failed == ["S05_FAILED_QC"], f"unexpected QC outcome: {failed}"
    assert qc.loc["S05_FAILED_QC", "control_auc"] < 0.6
    # every working screen separates LoF guides from controls
    working = qc.drop(index="S05_FAILED_QC")
    assert (working["control_auc"] > 0.6).all()


def test_the_failed_screen_is_excluded_from_the_consensus(run):
    ds, res = run
    assert "S05_FAILED_QC" not in set(res.per_screen["screen_id"])
    assert any("S05_FAILED_QC" in w for w in res.warnings)


def test_the_sign_flipped_screen_is_corrected(run):
    """One screen reports enrichment-positive LFC (direction -1 in the manifest).

    After normalisation its LoF guides must be depleted like everyone else's, otherwise
    the meta-analysis would see spurious heterogeneity.
    """
    ds, res = run
    manifest = pd.read_csv(ds.paths["manifest"])
    flipped = manifest.loc[manifest["direction"] == -1, "screen_id"].tolist()
    assert flipped, "the simulation should include a sign-inverted screen"
    for sid in flipped:
        if sid not in set(res.per_screen["screen_id"]):
            continue
        sub = res.per_screen[res.per_screen["screen_id"] == sid]
        # compare on residues this screen's editor actually reaches
        strong = res.hits.nsmallest(15, "z_meta")["protein_pos"]
        agree = sub[sub["protein_pos"].isin(strong)]["effect"]
        if agree.empty:
            pytest.skip(f"{sid}'s editor reaches none of the strongest residues")
        assert (agree < 0).mean() > 0.5, f"{sid} still has an inverted sign"


# --------------------------------------------------------------------------------------
# benchmark
# --------------------------------------------------------------------------------------


def test_benchmark_beats_chance_substantially(run):
    ds, res = run
    b = res.benchmark
    assert b, "the benchmark stage did not run"
    assert b["ranking"]["roc_auc"] > 0.75, f"ROC AUC only {b['ranking']['roc_auc']:.3f}"
    assert b["overall"]["recall"] > 0.7
    assert b["n_true_hits"] > 5


def test_bystander_window_metric_is_at_least_as_good(run):
    """Crediting calls inside the editing window cannot lower precision."""
    ds, res = run
    b = res.benchmark
    assert b["windowed"]["precision"] >= b["overall"]["precision"] - 1e-9
    assert b["windowed"]["recall"] >= b["overall"]["recall"] - 1e-9


def test_benchmark_accepts_a_bare_position_list(run):
    ds, res = run
    truth = pd.read_csv(ds.paths["truth"])
    bare = pd.DataFrame({"position": truth.loc[truth["is_true_hit"], "protein_pos"]})
    out = evaluate_hits(res.hits, bare)
    assert out["n_true_hits"] == int(truth["is_true_hit"].sum()) or out["n_true_hits"] > 0
    assert 0.0 <= out["overall"]["precision"] <= 1.0


def test_benchmark_accepts_a_continuous_effect_column(run):
    ds, res = run
    truth = pd.read_csv(ds.paths["truth"])[["protein_pos", "true_effect"]]
    out = evaluate_hits(res.hits, truth, effect_threshold=-0.45)
    assert out["n_true_hits"] > 0
    assert out["ranking"]["roc_auc"] > 0.6


def test_shuffled_truth_destroys_the_signal(run):
    """A negative control: the benchmark must not report skill against random labels."""
    ds, res = run
    truth = pd.read_csv(ds.paths["truth"])
    rng = np.random.default_rng(0)
    shuffled = truth.copy()
    shuffled["is_true_hit"] = rng.permutation(truth["is_true_hit"].to_numpy())
    aucs = []
    for seed in range(8):
        rng = np.random.default_rng(seed)
        shuffled["is_true_hit"] = rng.permutation(truth["is_true_hit"].to_numpy())
        got = evaluate_hits(res.hits, shuffled)["ranking"]["roc_auc"]
        if got == got:
            aucs.append(got)
    assert abs(np.mean(aucs) - 0.5) < 0.2, f"mean AUC on shuffled truth {np.mean(aucs):.3f}"


# --------------------------------------------------------------------------------------
# interpretation and report
# --------------------------------------------------------------------------------------


def test_narratives_were_written_with_caveats(run):
    ds, res = run
    assert res.narratives, "no narratives produced"
    for pos, text in res.narratives:
        assert 1 <= pos <= len(res.protein_seq)
        assert len(text) > 80, "narrative is suspiciously short"


def test_summary_answers_the_unfolding_vs_function_question(run):
    ds, res = run
    s = res.summary
    assert "unfolding_vs_function" in s
    assert s["unfolding_vs_function"] in ("destabilizing", "functional_site", "mixed",
                                          "inconclusive")
    for key in ("frac_destabilizing", "frac_functional_site"):
        assert 0.0 <= float(s[key]) <= 1.0


def test_known_variant_overlap_is_found(run):
    ds, res = run
    assert len(res.known_overlap) > 0
    cols = set(res.known_overlap.columns)
    assert {"protein_pos", "hgvs_p", "catalogue_detail"} <= cols
    # the catalogue's clinical labels must survive into the overlap table
    detail = " ".join(res.known_overlap["catalogue_detail"].astype(str))
    assert "Pathogenic" in detail or "resistance" in detail


def test_report_is_a_self_contained_html_file(run):
    ds, res = run
    html = open(res.paths["report"]).read()
    assert html.startswith("<!DOCTYPE html>")
    assert html.rstrip().endswith("</html>")
    assert len(html) > 20_000
    assert "DEMOK1" in html
    assert "<svg" in html, "the report should contain server-rendered SVG"
    # no external stylesheet or script other than the optional 3D viewer CDN
    for tag in ('<link rel="stylesheet"', "<script src="):
        for chunk in html.split(tag)[1:]:
            url = chunk[:120]
            assert "3Dmol" in url or url.startswith(('"data:', "'data:")), \
                f"unexpected external asset: {url[:60]}"


def test_llm_is_off_by_default(run):
    ds, res = run
    assert res.llm_narrative is None, "the pipeline must not call an LLM unless asked"


# --------------------------------------------------------------------------------------
# normalisation, in isolation
# --------------------------------------------------------------------------------------


def _readout(values, categories=None):
    df = pd.DataFrame({"guide_id": [f"g{i}" for i in range(len(values))],
                       "score_raw": values})
    ann = None
    if categories is not None:
        ann = pd.DataFrame({"guide_id": df["guide_id"], "category": categories})
    return df, ann


def test_control_z_centres_on_the_controls_not_the_library():
    """The point of control-based z: a library full of real effects must not shift 0."""
    values = [0.0] * 20 + [-5.0] * 80                 # most guides are strongly depleted
    cats = ["non_targeting"] * 20 + ["targeting"] * 80
    df, ann = _readout(values, cats)
    norm, info = normalise_screen(df, method="control_z", guide_annotation=ann)
    ctrl = norm.loc[:19, "score_norm"]
    assert abs(ctrl.mean()) < 0.5, "controls should sit at zero"
    assert norm.loc[20:, "score_norm"].mean() < -1.0


def test_control_z_falls_back_when_there_are_too_few_controls():
    df, ann = _readout([0.0, 1.0, -1.0] * 20, ["non_targeting"] * 2 + ["targeting"] * 58)
    norm, info = normalise_screen(df, method="control_z", guide_annotation=ann,
                                  min_controls=20)
    assert info["method_used"] != "control_z", "should fall back with 2 controls"
    assert norm["score_norm"].notna().all()


def test_direction_minus_one_flips_the_sign():
    df, ann = _readout([1.0, 2.0, -1.0] * 10, ["targeting"] * 30)
    up, _ = normalise_screen(df, method="robust_z", direction=1, guide_annotation=ann)
    down, _ = normalise_screen(df, method="robust_z", direction=-1, guide_annotation=ann)
    assert np.allclose(up["score_norm"], -down["score_norm"])


def test_quantile_normalisation_is_rank_preserving():
    rng = np.random.default_rng(0)
    vals = rng.normal(size=200)
    df, ann = _readout(vals, ["targeting"] * 200)
    norm, _ = normalise_screen(df, method="quantile", guide_annotation=ann)
    assert np.allclose(np.argsort(np.argsort(vals)),
                       np.argsort(np.argsort(norm["score_norm"].to_numpy())))


def test_qc_control_auc_is_one_for_a_perfectly_separating_screen():
    n = 60
    df = pd.DataFrame({
        "guide_id": [f"g{i}" for i in range(n)],
        "score_norm": [-5.0] * 10 + [0.0] * 50,
        "screen_id": "S",
    })
    ann = pd.DataFrame({
        "guide_id": df["guide_id"],
        "allele_consequence": ["stop_gained"] * 10 + ["synonymous_variant"] * 50,
        "category": ["targeting"] * 10 + ["silent_control"] * 50,
    })
    qc = screen_qc(df, guide_annotation=ann)
    assert qc["control_auc"] == pytest.approx(1.0), \
        "a screen whose LoF guides are fully depleted must score 1.0"
    assert qc["control_separation"] > 0


def test_qc_control_auc_is_half_for_a_dead_screen():
    n = 60
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"guide_id": [f"g{i}" for i in range(n)],
                       "score_norm": rng.normal(size=n), "screen_id": "S"})
    ann = pd.DataFrame({
        "guide_id": df["guide_id"],
        "allele_consequence": ["stop_gained"] * 10 + ["synonymous_variant"] * 50,
        "category": ["targeting"] * 10 + ["silent_control"] * 50,
    })
    qc = screen_qc(df, guide_annotation=ann)
    assert 0.25 < qc["control_auc"] < 0.75
    assert "weak_control_separation" in qc["qc_flags"]


def test_hits_table_lists_only_called_residues(run):
    """The "Consensus hits" table must not pad itself with residues that were not called.

    It previously rendered every tested residue, so rows reading hit_tier = not_hit
    appeared under a heading saying "hits", with no filter option to remove them.
    """
    ds, res = run
    html = open(res.paths["report"]).read()
    table = html.split('id="hitstable"', 1)[1].split("</table>", 1)[0]
    n_called = int((res.hits["hit_tier"].astype(str) != "not_hit").sum())
    assert table.count("<tr") - 1 == n_called
    assert "not_hit" not in table
    # and the reader is told where the rest went
    assert "called residues" in html
    if len(res.hits) > n_called:
        assert "hits.csv" in html


def test_verdict_is_withheld_when_no_missense_edit_reaches_a_hit():
    """Percentages of a zero denominator are not a finding."""
    from beacon.report import build_report

    hits = pd.DataFrame({
        "protein_pos": [10, 20], "aa": ["L", "K"], "hit_tier": ["consensus"] * 2,
        "is_hit": True, "effect_meta": [-2.0, -1.5], "z_meta": [-4.0, -3.0],
        "fdr_meta": [0.001, 0.01], "n_screens": [3, 3], "frac_concordant": [1.0, 1.0],
        "i2": [0.1, 0.1], "priority_score": [1.0, 0.8],
    })
    summary = {"missense_hit_edits": 0, "frac_destabilizing": 0.75,
               "frac_functional_site": 0.25, "unfolding_vs_function": "destabilizing"}
    html = build_report(gene="G", transcript_id="T", protein_length=30, hits=hits,
                        variants=pd.DataFrame(), summary=summary)
    assert "Of 0 missense edits" not in html
    assert "No missense edit reached a called hit residue" in html

    summary["missense_hit_edits"] = 8
    html = build_report(gene="G", transcript_id="T", protein_length=30, hits=hits,
                        variants=pd.DataFrame(), summary=summary)
    assert "Of 8 missense edits at hit residues" in html


def test_report_embeds_the_logo_without_an_external_request():
    """The mark must travel inside the file, like every other asset in the report."""
    from beacon.report import build_report, _logo_data_uri

    uri = _logo_data_uri()
    assert uri.startswith("data:image/png;base64,"), "logo is not installed as package data"

    hits = pd.DataFrame({
        "protein_pos": [10], "aa": ["L"], "hit_tier": ["consensus"], "is_hit": True,
        "effect_meta": [-2.0], "z_meta": [-4.0], "fdr_meta": [0.001], "n_screens": [3],
        "frac_concordant": [1.0], "i2": [0.1], "priority_score": [1.0],
    })
    html = build_report(gene="G", transcript_id="T", protein_length=30, hits=hits,
                        variants=pd.DataFrame(), summary={})
    assert '<img class="logo" src="data:image/png;base64,' in html
    # the 3D viewer is the one documented exception; nothing else may be fetched
    external = set(re.findall(r'(?:src|href)="(https?://[^"]+)', html))
    assert external <= {"https://3Dmol.org/build/3Dmol-min.js"}, external
