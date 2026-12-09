"""End-to-end BEACON pipeline.

One function, :func:`run_pipeline`, takes a :class:`PipelineConfig` and runs every
stage in order:

1. transcript and protein sequence from a genome FASTA plus GTF
2. guide library mapped from mRNA coordinates onto protein positions (sub-aim 1.1)
3. structure loaded, aligned to the protein, and turned into residue features
4. each screen normalised, QC'd, and collapsed onto residues (sub-aim 1.2)
5. screens aggregated into a consensus, with spatial and domain expansion
6. hits called, then characterised by feature enrichment (sub-aim 2.1)
7. evidence bundles, narratives and an optional LLM synthesis (sub-aim 2.2)
8. a single-file interactive HTML report plus every intermediate table as CSV

Every stage writes its table to ``outdir``, so a run is inspectable and the CLI's
per-stage subcommands can pick up where a previous run left off. The orchestrator owns
no analysis logic of its own: it wires the modules together and records what happened.
"""

from __future__ import annotations

import json
import os
import time
import warnings
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .annotations import (
    AnnotationSet, load_domains, load_known_variants, load_sites,
    merge_annotation_sets, fetch_uniprot, resolve_uniprot_accession,
)
from .editors import get_editor
from .enrich import categorical_enrichment, feature_enrichment, model_importance
from .features import add_variant_features, build_residue_features
from .interpret import (
    build_evidence_bundle, build_llm_prompt, known_variant_overlap, llm_summarize,
    residue_attribution,
    narrate_residue, portfolio_summary,
)
from .library import load_library, map_library
from .meta import (
    HitCallConfig, call_hits, combine_screens, domain_burden, robust_rank_aggregation,
    spatial_hotspots,
)
from .report import write_report
from .screens import (
    collapse_to_residues, load_manifest, load_readout, normalise_screen, screen_qc,
)
from .seqio import FastaGenome
from .structure import align_structure_to_protein, load_structure
from .transcript import Transcript, transcripts_from_gtf

__all__ = ["PipelineConfig", "PipelineResult", "run_pipeline"]


# --------------------------------------------------------------------------------------
# configuration
# --------------------------------------------------------------------------------------


@dataclass
class PipelineConfig:
    """Everything a BEACON run needs. Only the first five fields are required."""

    # inputs
    fasta: str = ""
    gtf: str = ""
    library: str = ""
    screens: str = ""                      # manifest CSV/TSV
    outdir: str = "beacon_out"

    # which transcript
    gene: Optional[str] = None
    transcript_id: Optional[str] = None

    # editors: names from beacon.editors, or "name:A>G:4-8:NGG" specs
    editors: Sequence[str] = ("ABE8e", "BE4max")
    check_pam: bool = True
    locate_missing: bool = True

    # structure and annotation
    structure: Optional[str] = None
    structure_chain: Optional[str] = None
    domains: Optional[str] = None
    sites: Optional[str] = None
    known_variants: Optional[str] = None
    uniprot: Optional[str] = None          # accession, or "auto" to resolve from gene
    fetch_annotations: bool = False        # off by default: no network unless asked
    cache_dir: Optional[str] = None

    # screen handling
    normalisation: Optional[str] = None    # overrides the manifest when set
    min_screens: int = 1
    coding_only: bool = False
    drop_failed_qc: bool = True
    # control_auc is the primary gate: it asks directly whether the screen separated
    # LoF guides from controls. Replicate correlation is deliberately permissive,
    # because a tiling library is mostly neutral guides, so replicate r of raw LFC is
    # routinely 0.1-0.4 even in screens that worked perfectly well.
    qc_min_control_auc: float = 0.60
    qc_min_replicate_r: float = 0.10

    # aggregation and hit calling
    hits: HitCallConfig = field(default_factory=HitCallConfig)
    use_random_effects: bool = True
    spatial_radius: float = 12.0
    spatial_sigma: float = 6.0
    n_permutations: int = 2000
    seed: int = 0

    # interpretation
    n_narratives: int = 12
    llm: bool = False
    llm_model: Optional[str] = None
    llm_effort: str = "medium"

    # reporting / benchmarking
    report_name: str = "beacon_report.html"
    embed_structure: bool = True
    truth: Optional[str] = None            # ground-truth table for benchmarking

    def resolved_editors(self):
        return [get_editor(e) for e in self.editors]


@dataclass
class PipelineResult:
    """Tables and artefacts produced by a run."""

    config: PipelineConfig
    gene: str = ""
    transcript_id: str = ""
    protein_seq: str = ""
    edits: pd.DataFrame = field(default_factory=pd.DataFrame)
    guides: pd.DataFrame = field(default_factory=pd.DataFrame)
    guide_residue: pd.DataFrame = field(default_factory=pd.DataFrame)
    library_summary: pd.DataFrame = field(default_factory=pd.DataFrame)
    residue_features: pd.DataFrame = field(default_factory=pd.DataFrame)
    variants: pd.DataFrame = field(default_factory=pd.DataFrame)
    per_screen: pd.DataFrame = field(default_factory=pd.DataFrame)
    qc: pd.DataFrame = field(default_factory=pd.DataFrame)
    consensus: pd.DataFrame = field(default_factory=pd.DataFrame)
    rra: pd.DataFrame = field(default_factory=pd.DataFrame)
    spatial: pd.DataFrame = field(default_factory=pd.DataFrame)
    domain_burden: pd.DataFrame = field(default_factory=pd.DataFrame)
    hits: pd.DataFrame = field(default_factory=pd.DataFrame)
    enrichment: pd.DataFrame = field(default_factory=pd.DataFrame)
    categorical: pd.DataFrame = field(default_factory=pd.DataFrame)
    model: pd.DataFrame = field(default_factory=pd.DataFrame)
    known_overlap: pd.DataFrame = field(default_factory=pd.DataFrame)
    narratives: List[Tuple[int, str]] = field(default_factory=list)
    summary: Dict[str, object] = field(default_factory=dict)
    benchmark: Dict[str, object] = field(default_factory=dict)
    llm_narrative: Optional[str] = None
    annotations: Optional[AnnotationSet] = None
    warnings: List[str] = field(default_factory=list)
    paths: Dict[str, str] = field(default_factory=dict)
    timings: Dict[str, float] = field(default_factory=dict)

    def tables(self) -> Dict[str, pd.DataFrame]:
        return {
            "edits": self.edits, "guides": self.guides,
            "guide_residue": self.guide_residue, "library_summary": self.library_summary,
            "residue_features": self.residue_features, "variants": self.variants,
            "per_screen": self.per_screen, "qc": self.qc, "consensus": self.consensus,
            "rra": self.rra, "spatial": self.spatial,
            "domain_burden": self.domain_burden, "hits": self.hits,
            "enrichment": self.enrichment, "categorical": self.categorical,
            "model_importance": self.model, "known_overlap": self.known_overlap,
        }


# --------------------------------------------------------------------------------------
# stages
# --------------------------------------------------------------------------------------


def _pick_transcript(
    gtf: str, gene: Optional[str], transcript_id: Optional[str], genome
) -> Transcript:
    """Choose one transcript: the requested id, else the gene's longest-CDS isoform."""
    txs = transcripts_from_gtf(
        gtf,
        transcript_ids=[transcript_id] if transcript_id else None,
        gene_names=[gene] if gene and not transcript_id else None,
    )
    if not txs:
        what = transcript_id or gene or "any transcript"
        raise ValueError(f"no transcript matching {what!r} with CDS in {gtf}")
    coding = [t for t in txs.values() if t.cds_intervals]
    if not coding:
        raise ValueError(f"transcripts found in {gtf} but none has CDS records")
    if transcript_id:
        for t in coding:
            if t.transcript_id == transcript_id or t.transcript_id.split(".")[0] == transcript_id:
                return t
    return max(coding, key=lambda t: t.cds_length)


def _load_annotations(cfg: PipelineConfig, gene: str, protein_seq: str) -> AnnotationSet:
    """Local annotation files first; UniProt only when explicitly enabled."""
    sets: List[AnnotationSet] = []
    if cfg.domains:
        sets.append(AnnotationSet(gene=gene, domains=load_domains(cfg.domains, "file"),
                                  provenance={"domains": cfg.domains}))
    if cfg.sites:
        sets.append(AnnotationSet(gene=gene, sites=load_sites(cfg.sites, "file"),
                                  provenance={"sites": cfg.sites}))
    if cfg.known_variants:
        sets.append(AnnotationSet(
            gene=gene, known_variants=load_known_variants(cfg.known_variants, "file"),
            provenance={"known_variants": cfg.known_variants}))
    if cfg.fetch_annotations:
        acc = cfg.uniprot
        if acc in (None, "auto"):
            acc = resolve_uniprot_accession(gene, cache_dir=cfg.cache_dir)
        if acc:
            sets.append(fetch_uniprot(acc, cache_dir=cfg.cache_dir))
    merged = merge_annotation_sets(*sets) if sets else AnnotationSet(gene=gene)
    merged.gene = merged.gene or gene
    merged.protein_length = merged.protein_length or len(protein_seq)
    merged.sequence = merged.sequence or protein_seq
    return merged


def _run_screens(
    cfg: PipelineConfig, guide_residue: pd.DataFrame, guides: pd.DataFrame,
    warn: List[str],
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, float]]:
    """Normalise, QC and collapse every screen in the manifest.

    Returns the stacked per-residue, per-screen table, the QC table, and the weights to
    give each screen in the meta-analysis (a screen that fails QC gets weight 0 and is
    dropped unless ``drop_failed_qc`` is off).
    """
    specs = load_manifest(cfg.screens)
    if not specs:
        raise ValueError(f"no screens listed in {cfg.screens}")

    # one annotation row per guide, used for control selection and QC separation
    ann_cols = [c for c in ("guide_id", "category", "allele_consequence", "editor",
                            "protein_positions") if c in guides.columns]
    guide_ann = guides[ann_cols].copy() if ann_cols else None

    per_screen: List[pd.DataFrame] = []
    qc_rows: List[Dict[str, object]] = []
    weights: Dict[str, float] = {}

    for spec in specs:
        try:
            readout = load_readout(spec)
        except Exception as exc:                        # a bad file should not kill the run
            warn.append(f"screen {spec.screen_id}: could not be read ({exc}); skipped")
            continue

        ann = guide_ann
        if ann is not None and spec.editor and "editor" in ann.columns:
            sub = ann[ann["editor"] == spec.editor]
            ann = sub if len(sub) else ann

        method = cfg.normalisation or spec.normalisation
        norm, norm_info = normalise_screen(
            readout, method=method, direction=spec.direction, guide_annotation=ann,
        )
        qc = screen_qc(norm, guide_annotation=ann, spec=spec)
        qc.update({f"norm_{k}": v for k, v in norm_info.items()
                   if isinstance(v, (int, float, str, bool))})

        auc = qc.get("control_auc")
        rep_r = qc.get("replicate_r_mean")
        reasons = []
        if auc is not None and not pd.isna(auc) and float(auc) < cfg.qc_min_control_auc:
            reasons.append(f"control_auc {float(auc):.2f} < {cfg.qc_min_control_auc}")
        if rep_r is not None and not pd.isna(rep_r) and float(rep_r) < cfg.qc_min_replicate_r:
            reasons.append(f"replicate_r {float(rep_r):.2f} < {cfg.qc_min_replicate_r}")
        qc["qc_pass"] = not reasons
        qc["qc_reason"] = "; ".join(reasons)
        qc_rows.append(qc)

        if reasons and cfg.drop_failed_qc:
            warn.append(f"screen {spec.screen_id} failed QC ({qc['qc_reason']}); excluded")
            weights[spec.screen_id] = 0.0
            continue

        collapsed = collapse_to_residues(
            norm, guide_residue, screen_id=spec.screen_id,
            null_sigma=float(norm_info.get("null_sigma", 1.0) or 1.0),
            editor=spec.editor or None, coding_only=cfg.coding_only,
        )
        if not len(collapsed):
            warn.append(f"screen {spec.screen_id}: no guide mapped onto a residue; skipped")
            continue
        for col, val in (("editor", spec.editor), ("cell_line", spec.cell_line),
                         ("selection", spec.selection)):
            collapsed[col] = val
        per_screen.append(collapsed)
        weights[spec.screen_id] = float(spec.weight)

    if not per_screen:
        raise ValueError(
            "every screen was dropped; check the manifest's guide ids against the "
            "library, and QC thresholds (qc_min_control_auc / qc_min_replicate_r)"
        )
    return (pd.concat(per_screen, ignore_index=True),
            pd.DataFrame(qc_rows),
            {k: v for k, v in weights.items() if v > 0})


def _benchmark(hits: pd.DataFrame, truth_path: str) -> Dict[str, object]:
    from .benchmark import evaluate_hits          # local import: optional stage

    truth = pd.read_csv(truth_path)
    return evaluate_hits(hits, truth)


# --------------------------------------------------------------------------------------
# the pipeline
# --------------------------------------------------------------------------------------


def run_pipeline(cfg: PipelineConfig, verbose: bool = True) -> PipelineResult:
    """Run every stage and write all outputs to ``cfg.outdir``."""
    res = PipelineResult(config=cfg)
    t0 = time.time()
    os.makedirs(cfg.outdir, exist_ok=True)

    def step(name: str) -> None:
        res.timings[name] = round(time.time() - t0, 2)
        if verbose:
            print(f"[beacon] {name:<22s} {res.timings[name]:>6.2f}s", flush=True)

    # ---- 1. transcript -----------------------------------------------------
    genome = FastaGenome(cfg.fasta)
    tx = _pick_transcript(cfg.gtf, cfg.gene, cfg.transcript_id, genome)
    protein_seq = tx.protein_sequence(genome)
    if protein_seq.endswith("*"):
        protein_seq = protein_seq[:-1]
    if "*" in protein_seq:
        res.warnings.append(
            f"transcript {tx.transcript_id} translates with an internal stop codon; "
            "check the GTF frame and the genome build"
        )
    res.gene = tx.gene or cfg.gene or tx.transcript_id
    res.transcript_id = tx.transcript_id
    res.protein_seq = protein_seq
    step("transcript")

    # ---- 2. library mapping (sub-aim 1.1) ----------------------------------
    library = load_library(cfg.library)
    mapping = map_library(
        library, cfg.resolved_editors(), tx, genome,
        locate_missing=cfg.locate_missing, check_pam=cfg.check_pam,
    )
    res.edits, res.guides, res.guide_residue = mapping.edits, mapping.guides, mapping.guide_residue
    res.library_summary = mapping.summary()
    res.warnings.extend(mapping.warnings)
    step("library mapping")

    # ---- 3. structure and residue features ---------------------------------
    structure = alignment = None
    if cfg.structure:
        structure = load_structure(cfg.structure)
        alignment = align_structure_to_protein(
            structure, protein_seq, chain=cfg.structure_chain)
        if alignment.identity < 0.6:
            res.warnings.append(
                f"structure {os.path.basename(cfg.structure)} aligns to the protein at "
                f"only {alignment.identity:.0%} identity over {alignment.n_matched} "
                "residues; structural features may be mis-registered"
            )
    annotations = _load_annotations(cfg, res.gene, protein_seq)
    res.annotations = annotations
    res.residue_features = build_residue_features(
        protein_seq, structure=structure, alignment=alignment, annotations=annotations)
    res.variants = add_variant_features(res.edits, res.residue_features)
    step("residue features")

    # ---- 4. screens (harmonise + normalise) --------------------------------
    res.per_screen, res.qc, weights = _run_screens(
        cfg, res.guide_residue, res.guides, res.warnings)
    # Residue-level tables must only ever hold real residues. A CDS that includes its
    # stop codon, or a GTF whose CDS length disagrees with the translated sequence, can
    # otherwise push a position one past the end of the protein.
    n_res = len(protein_seq)
    over = res.per_screen["protein_pos"] > n_res
    if over.any():
        res.warnings.append(
            f"dropped {int(over.sum())} residue scores at positions beyond the "
            f"protein's {n_res} residues (stop codon or CDS/translation mismatch)")
        res.per_screen = res.per_screen[~over].reset_index(drop=True)
    step("screens")

    # ---- 5. aggregation across screens (sub-aim 1.2) -----------------------
    res.consensus = combine_screens(
        res.per_screen, screen_weights=weights, min_screens=cfg.min_screens,
        use_random_effects=cfg.use_random_effects)
    res.rra = robust_rank_aggregation(
        res.per_screen, n_permutations=cfg.n_permutations, seed=cfg.seed)
    if len(res.rra):
        keep = [c for c in ("protein_pos", "rra_rho", "rra_p", "rra_fdr", "rra_rank")
                if c in res.rra.columns]
        res.consensus = res.consensus.merge(res.rra[keep], on="protein_pos", how="left")

    coord_cols = [c for c in ("protein_pos", "x", "y", "z") if c in res.residue_features]
    if len(coord_cols) == 4 and res.residue_features["x"].notna().any():
        res.spatial = spatial_hotspots(
            res.consensus, res.residue_features[coord_cols], radius=cfg.spatial_radius,
            sigma=cfg.spatial_sigma, n_permutations=cfg.n_permutations, seed=cfg.seed)
    else:
        res.warnings.append(
            "no residue coordinates available, so no spatial hotspot expansion was run; "
            "pass --structure to enable it")
    if "domain" in res.residue_features.columns:
        res.domain_burden = domain_burden(
            res.consensus, res.residue_features, n_permutations=cfg.n_permutations,
            seed=cfg.seed)
    step("aggregation")

    # ---- 6. hit calling and enrichment (sub-aim 2.1) -----------------------
    res.hits = call_hits(
        res.consensus, spatial=res.spatial if len(res.spatial) else None,
        domains=res.domain_burden if len(res.domain_burden) else None,
        residue_features=res.residue_features, config=cfg.hits)

    # Mark residues whose every edit is silent: they share a guide's effect with a
    # co-edited residue and inherit its whole statistic, so the hit table has to say
    # which residue the signal actually belongs to.
    attr = residue_attribution(res.edits)
    if len(attr):
        res.hits = res.hits.merge(attr, on="protein_pos", how="left")
        res.hits["attribution"] = res.hits["attribution"].fillna("own")
        res.hits["has_own_coding_change"] = (
            res.hits["has_own_coding_change"].fillna(True).astype(bool))
        res.hits["driver_positions"] = res.hits["driver_positions"].fillna("")

    enrich_table = res.hits.merge(res.residue_features, on="protein_pos", how="left",
                                  suffixes=("", "_feat"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res.enrichment = feature_enrichment(enrich_table)
        res.categorical = categorical_enrichment(enrich_table)
        try:
            report = model_importance(enrich_table, seed=cfg.seed)
            res.model = report.importance
            res.summary["model"] = report.metrics
        except Exception as exc:
            res.warnings.append(f"multivariate model not fitted ({exc})")
    step("hits + enrichment")

    # ---- 7. interpretation (sub-aim 2.2) -----------------------------------
    res.known_overlap = known_variant_overlap(
        res.variants, hits=res.hits, annotations=annotations)
    res.summary.update(portfolio_summary(
        res.hits, res.variants, residue_features=res.residue_features,
        enrichment=res.enrichment, qc=res.qc, gene=res.gene))

    ranked = res.hits.sort_values("priority_score", ascending=False)
    top = ranked[ranked["hit_tier"].astype(str) != "not_hit"].head(cfg.n_narratives)
    bundles = []
    for pos in top["protein_pos"].tolist():
        bundle = build_evidence_bundle(
            int(pos), res.hits, variants=res.variants,
            residue_features=res.residue_features, per_screen=res.per_screen,
            annotations=annotations, gene=res.gene, transcript_id=res.transcript_id)
        bundles.append(bundle)
        res.narratives.append((int(pos), narrate_residue(bundle)))

    if cfg.llm:
        try:
            kwargs = {"summary": res.summary, "effort": cfg.llm_effort}
            if cfg.llm_model:
                kwargs["model"] = cfg.llm_model
            res.llm_narrative = llm_summarize(bundles, **kwargs)
        except Exception as exc:
            res.warnings.append(f"LLM synthesis skipped ({exc})")
    step("interpretation")

    # ---- 8. benchmark (optional) -------------------------------------------
    if cfg.truth:
        try:
            res.benchmark = _benchmark(res.hits, cfg.truth)
        except Exception as exc:
            res.warnings.append(f"benchmark skipped ({exc})")

    # ---- 9. write everything ----------------------------------------------
    for name, df in res.tables().items():
        if df is None or not len(df):
            continue
        p = os.path.join(cfg.outdir, f"{name}.csv")
        df.to_csv(p, index=False)
        res.paths[name] = p

    meta = {
        "gene": res.gene, "transcript_id": res.transcript_id,
        "protein_length": len(protein_seq), "editors": list(cfg.editors),
        "n_guides": int(len(library)), "n_screens_used": len(weights),
        "warnings": res.warnings, "timings": res.timings,
        "summary": {k: v for k, v in res.summary.items() if not isinstance(v, pd.DataFrame)},
        "benchmark": res.benchmark,
        "config": {k: (list(v) if isinstance(v, tuple) else
                       asdict(v) if hasattr(v, "__dataclass_fields__") else v)
                   for k, v in asdict(cfg).items()},
    }
    meta_path = os.path.join(cfg.outdir, "run.json")
    with open(meta_path, "w") as fh:
        json.dump(meta, fh, indent=2, default=str)
    res.paths["run"] = meta_path

    report_path = os.path.join(cfg.outdir, cfg.report_name)
    write_report(
        report_path, gene=res.gene, transcript_id=res.transcript_id,
        protein_length=len(protein_seq), hits=res.hits, variants=res.variants,
        per_screen=res.per_screen, qc=res.qc, enrichment=res.enrichment,
        categorical=res.categorical, model_importance=res.model,
        domains=annotations.domains if annotations else None,
        narratives=res.narratives, summary=res.summary,
        known_overlap=res.known_overlap,
        structure_pdb=cfg.structure if (cfg.structure and cfg.embed_structure) else None,
        structure_name=os.path.basename(cfg.structure) if cfg.structure else "",
        library_summary=res.library_summary, config=meta["config"],
        llm_narrative=res.llm_narrative, warnings_list=res.warnings,
    )
    res.paths["report"] = report_path
    step("report")
    return res
