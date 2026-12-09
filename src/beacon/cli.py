"""Command-line interface for BEACON.

    beacon demo                      build a synthetic dataset and analyse it end to end
    beacon run --config run.yaml     the full pipeline from a config file or flags
    beacon map                       library -> protein mapping only (sub-aim 1.1)
    beacon annotate                  residue feature matrix from a structure
    beacon screens                   normalise + QC each screen, collapse onto residues
    beacon aggregate                 meta-analysis across screens
    beacon hits                      call hits from an aggregated table
    beacon enrich                    feature enrichment for called hits (sub-aim 2.1)
    beacon interpret                 narratives / LLM synthesis for called hits
    beacon report                    rebuild the HTML report from existing tables
    beacon benchmark                 score called hits against ground truth
    beacon editors                   list the built-in base editors

Every subcommand writes CSVs into ``--outdir``, so stages can be run separately and
chained. ``run`` and ``demo`` do the whole thing in one call.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import fields
from typing import Tuple, Dict, List, Optional, Sequence

import pandas as pd

from . import __version__

__all__ = ["main", "build_parser"]


# --------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------


def _add_input_args(p: argparse.ArgumentParser, require: Sequence[str] = ()) -> None:
    req = set(require)
    p.add_argument("--fasta", required="fasta" in req, help="genome FASTA (bgzip or plain)")
    p.add_argument("--gtf", required="gtf" in req, help="GTF with exon and CDS records")
    p.add_argument("--library", required="library" in req, help="guide library table")
    p.add_argument("--screens", required="screens" in req,
                   help="screen manifest (CSV/TSV): screen_id, path, editor, ...")
    p.add_argument("-g", "--gene", help="gene symbol to analyse")
    p.add_argument("--transcript-id", help="transcript id (overrides --gene)")
    p.add_argument("--editor", action="append", dest="editors", metavar="NAME",
                   help="editor name or spec 'name:A>G:4-8:NGG'; repeatable")
    p.add_argument("--structure", help="PDB/mmCIF structure (AlphaFold model is fine)")
    p.add_argument("--structure-chain", help="chain to use (default: best match)")
    p.add_argument("--domains", help="domain table (name, start, end)")
    p.add_argument("--sites", help="functional site table (position, label)")
    p.add_argument("--known-variants",
                   help="known variant table (protein_change, significance); pass it to "
                        "`annotate` as well, which is where the recapitulation flags "
                        "are computed")
    p.add_argument("--uniprot", help="UniProt accession, or 'auto' to resolve from --gene")
    p.add_argument("--fetch-annotations", action="store_true",
                   help="allow network fetches from UniProt (off by default)")
    p.add_argument("--cache-dir", help="cache directory for fetched annotations")


def _add_analysis_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--normalisation", choices=["control_z", "robust_z", "quantile", "none"],
                   help="override the manifest's per-screen normalisation")
    p.add_argument("--min-screens", type=int, default=1,
                   help="residues seen in fewer screens are not aggregated (default 1)")
    p.add_argument("--coding-only", action="store_true",
                   help="drop guides whose only edits are non-coding")
    p.add_argument("--keep-failed-qc", action="store_true",
                   help="keep screens that fail QC instead of excluding them")
    p.add_argument("--qc-min-control-auc", type=float, default=0.60,
                   help="minimum LoF-vs-control separation for a screen to pass QC")
    p.add_argument("--qc-min-replicate-r", type=float, default=0.10,
                   help="minimum mean replicate correlation (permissive: a tiling "
                        "library is mostly neutral guides, so this is a weak signal; "
                        "--qc-min-control-auc is the real gate)")
    p.add_argument("--fdr", type=float, default=0.10, help="hit-calling FDR (default 0.10)")
    p.add_argument("--min-abs-effect", type=float, default=0.5,
                   help="minimum |effect| for a consensus hit")
    p.add_argument("--direction", choices=["both", "depleted", "enriched"],
                   default="both",
                   help="which direction of effect counts as a hit (depleted = "
                        "dropout/loss of function, enriched = gain/resistance)")
    p.add_argument("--spatial-radius", type=float, default=12.0,
                   help="hotspot neighbourhood radius in Angstrom")
    p.add_argument("--spatial-sigma", type=float, default=6.0,
                   help="hotspot Gaussian kernel width in Angstrom")
    p.add_argument("--permutations", type=int, default=2000,
                   help="permutations for RRA, hotspot and domain nulls")
    p.add_argument("--seed", type=int, default=0, help="random seed")


def _add_output_args(p: argparse.ArgumentParser, default_out: str = "beacon_out") -> None:
    p.add_argument("-o", "--outdir", default=default_out, help="output directory")
    p.add_argument("--report-name", default="beacon_report.html", help="HTML report filename")
    p.add_argument("--no-embed-structure", action="store_true",
                   help="do not embed structure coordinates in the HTML report")
    p.add_argument("--narratives", type=int, default=12, dest="n_narratives",
                   help="how many top residues get a written narrative")
    p.add_argument("--llm", action="store_true",
                   help="also write an LLM synthesis (needs an Anthropic API key)")
    p.add_argument("--llm-model", help="Claude model id (default: the module default)")
    p.add_argument("--llm-effort", default="medium", choices=["low", "medium", "high"],
                   help="reasoning effort for the LLM synthesis")
    p.add_argument("--truth", help="ground-truth table to benchmark the called hits against")
    p.add_argument("-q", "--quiet", action="store_true", help="suppress stage timings")


def _config_from_args(args: argparse.Namespace) -> "object":
    from .meta import HitCallConfig
    from .pipeline import PipelineConfig

    if getattr(args, "config", None):
        cfg = _load_config_file(args.config)
    else:
        cfg = PipelineConfig()

    known = {f.name for f in fields(PipelineConfig)}
    mapping = {
        "transcript_id": "transcript_id", "keep_failed_qc": None, "permutations": "n_permutations",
        "no_embed_structure": None, "quiet": None, "config": None, "func": None,
        "fdr": None, "min_abs_effect": None, "direction": None,
    }
    for key, value in vars(args).items():
        if value is None or key in ("func", "config"):
            continue
        target = mapping.get(key, key)
        if target and target in known:
            setattr(cfg, target, value)

    # flags whose names do not match the config field
    if getattr(args, "keep_failed_qc", False):
        cfg.drop_failed_qc = False
    if getattr(args, "no_embed_structure", False):
        cfg.embed_structure = False
    if getattr(args, "normalisation", None) == "none":
        cfg.normalisation = None
    if getattr(args, "editors", None):
        cfg.editors = list(args.editors)

    hc = cfg.hits if isinstance(cfg.hits, HitCallConfig) else HitCallConfig()
    for src, dst in (("fdr", "fdr"), ("min_abs_effect", "min_abs_effect"),
                     ("direction", "direction")):
        val = getattr(args, src, None)
        if val is not None:
            setattr(hc, dst, val)
    hc.min_screens = cfg.min_screens
    cfg.hits = hc
    return cfg


def _load_config_file(path: str):
    """Load a YAML or JSON config into a :class:`PipelineConfig`."""
    from .meta import HitCallConfig
    from .pipeline import PipelineConfig

    with open(path) as fh:
        text = fh.read()
    if path.endswith((".yaml", ".yml")):
        import yaml
        data = yaml.safe_load(text) or {}
    else:
        data = json.loads(text or "{}")

    hits = data.pop("hits", None)
    known = {f.name for f in fields(PipelineConfig)}
    unknown = set(data) - known
    if unknown:
        raise SystemExit(f"unknown config keys in {path}: {', '.join(sorted(unknown))}")
    cfg = PipelineConfig(**data)
    if isinstance(hits, dict):
        hk = {f.name for f in fields(HitCallConfig)}
        bad = set(hits) - hk
        if bad:
            raise SystemExit(f"unknown hits config keys in {path}: {', '.join(sorted(bad))}")
        cfg.hits = HitCallConfig(**hits)

    # relative paths in a config file resolve against the file's own directory
    base = os.path.dirname(os.path.abspath(path))
    for name in ("fasta", "gtf", "library", "screens", "structure", "domains", "sites",
                 "known_variants", "truth"):
        v = getattr(cfg, name, None)
        if v and not os.path.isabs(v):
            cand = os.path.join(base, v)
            if os.path.exists(cand):
                setattr(cfg, name, cand)
    return cfg


def _read(path: str) -> pd.DataFrame:
    sep = "\t" if path.endswith((".tsv", ".tab", ".txt")) else ","
    return pd.read_csv(path, sep=sep)


def _write(df: pd.DataFrame, outdir: str, name: str, quiet: bool = False) -> str:
    os.makedirs(outdir, exist_ok=True)
    p = os.path.join(outdir, f"{name}.csv")
    df.to_csv(p, index=False)
    if not quiet:
        print(f"[beacon] wrote {p} ({len(df)} rows)")
    return p


def _require(path: Optional[str], what: str) -> str:
    if not path:
        raise SystemExit(f"this subcommand needs {what}")
    if not os.path.exists(path):
        raise SystemExit(f"{what} not found: {path}")
    return path


# --------------------------------------------------------------------------------------
# subcommands
# --------------------------------------------------------------------------------------


def _shortest_distinct(paths: Sequence[str]) -> Tuple[str, List[str]]:
    """Name each path by as little of it as tells them apart.

    Two runs of the same gene give two files called ``structure.pdb``, and
    "using structure.pdb and ignoring structure.pdb" says nothing.
    """
    parts = [os.path.abspath(p).split(os.sep) for p in paths]
    depth = 1
    while depth < max(len(x) for x in parts):
        names = [os.sep.join(x[-depth:]) for x in parts]
        if len(set(names)) == len(names):
            break
        depth += 1
    names = [os.sep.join(x[-depth:]) for x in parts]
    return names[0], names[1:]


def _apply_detected_inputs(cfg, inputs: Sequence[str], quiet: bool = False) -> None:
    """Fill unset config fields from positional paths, by what each file is.

    An explicit flag or config value always wins; detection only fills the gaps. What
    was detected is printed, because a run that silently picks its own inputs is worse
    than one that asks for them.
    """
    if not inputs:
        return
    from .detect import ROLES, detect_inputs

    missing = [p for p in inputs if not os.path.exists(p)]
    if missing:
        raise SystemExit(f"[beacon] error: no such file or folder: {', '.join(missing)}")

    found = detect_inputs(inputs)
    applied, skipped = [], []
    for role in ROLES:
        path = found.roles.get(role)
        if path is None:
            continue
        if not hasattr(cfg, role):
            continue          # recognised, but not something `run` consumes
        if getattr(cfg, role, None):
            skipped.append(role)
        else:
            setattr(cfg, role, path)
            applied.append((role, path))

    if not quiet and applied:
        root = os.path.commonpath([os.path.abspath(p) for _, p in applied]) \
            if len(applied) > 1 else os.path.dirname(os.path.abspath(applied[0][1]))
        print(f"[beacon] {len(applied)} inputs detected in {root}", file=sys.stderr)
        width = max(len(r) for r, _ in applied)
        for role, path in applied:
            rel = os.path.relpath(os.path.abspath(path), root)
            print(f"[beacon]   {role:>{width}}  {rel}", file=sys.stderr)
    if not quiet and skipped:
        print(f"[beacon] kept the flags you gave for: {', '.join(skipped)}", file=sys.stderr)
    for role, extra in found.conflicts.items():
        # Only mention a clash for a role this command actually consumes; a spare
        # truth table is not a problem for `run`, which never reads one.
        if not hasattr(cfg, role):
            continue
        chosen, rest = _shortest_distinct([found.roles[role]] + list(extra))
        print(f"[beacon] warning: more than one {role} given; using {chosen} "
              f"and ignoring {', '.join(rest)}", file=sys.stderr)
    if found.unknown:
        shown = [os.path.basename(u) for u in found.unknown[:6]]
        more = len(found.unknown) - len(shown)
        print("[beacon] warning: could not tell what these are, so they were skipped: "
              + ", ".join(shown) + (f", and {more} more" if more > 0 else ""),
              file=sys.stderr)


def _infer_gene(cfg, quiet: bool = False) -> None:
    """If the annotation describes exactly one gene, analyse that one."""
    if getattr(cfg, "gene", None) or getattr(cfg, "transcript_id", None):
        return
    gtf = getattr(cfg, "gtf", None)
    if not gtf or not os.path.exists(gtf):
        return
    from .detect import genes_in_gtf

    genes = genes_in_gtf(gtf, limit=2)
    if len(genes) == 1:
        cfg.gene = genes[0]
        if not quiet:
            print(f"[beacon] the annotation holds one gene, {genes[0]}; analysing it",
                  file=sys.stderr)


def cmd_run(args: argparse.Namespace) -> int:
    from .pipeline import run_pipeline

    cfg = _config_from_args(args)
    _apply_detected_inputs(cfg, getattr(args, "inputs", None) or [], quiet=args.quiet)
    _infer_gene(cfg, quiet=args.quiet)
    for name, label in (("fasta", "--fasta"), ("gtf", "--gtf"),
                        ("library", "--library"), ("screens", "--screens")):
        _require(getattr(cfg, name, None), label)
    res = run_pipeline(cfg, verbose=not args.quiet)
    _print_run_summary(res)
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    from .pipeline import PipelineConfig, run_pipeline
    from .simulate import simulate_dataset

    outdir = args.outdir
    data_dir = os.path.join(outdir, "data")
    print(f"[beacon] simulating a dataset in {data_dir}")
    ds = simulate_dataset(data_dir, seed=args.seed, editors=args.editors or ("ABE8e", "BE4max"))
    print(f"[beacon] {ds.meta['n_guides']} guides, {ds.meta['n_screens']} screens, "
          f"{ds.meta['protein_length']} aa protein ({ds.meta['gene']})")

    cfg = PipelineConfig(
        fasta=ds.paths["fasta"], gtf=ds.paths["gtf"], library=ds.paths["library"],
        screens=ds.paths["manifest"], structure=ds.paths["structure"],
        domains=ds.paths["domains"], sites=ds.paths["sites"],
        known_variants=ds.paths["known_variants"],
        truth=None if args.no_truth else ds.paths["truth"],
        outdir=os.path.join(outdir, "analysis"), gene=str(ds.meta["gene"]),
        editors=list(ds.meta["editors"]), seed=args.seed,
        n_permutations=args.permutations, llm=args.llm, llm_model=args.llm_model,
        llm_effort=args.llm_effort, n_narratives=args.n_narratives,
    )
    res = run_pipeline(cfg, verbose=not args.quiet)
    _print_run_summary(res)
    return 0


def _print_run_summary(res) -> None:
    from .benchmark import format_benchmark

    s = res.summary
    print()
    print(f"gene {res.gene} ({res.transcript_id}), {len(res.protein_seq)} aa")
    tiers = res.hits["hit_tier"].value_counts().to_dict() if len(res.hits) else {}
    called = {k: v for k, v in tiers.items() if k != "not_hit"}
    print(f"hits: {sum(called.values())} called "
          + (f"({', '.join(f'{k} {v}' for k, v in sorted(called.items()))})" if called else ""))
    verdict = s.get("unfolding_vs_function")
    if verdict:
        print(f"mechanism: {verdict}")
    for key in ("frac_destabilizing", "frac_functional_site"):
        if key in s:
            print(f"  {key:<22s} {s[key]}")
    if len(res.known_overlap):
        print(f"known-variant overlaps: {len(res.known_overlap)}")
    if res.benchmark:
        print("\nbenchmark vs ground truth")
        print(format_benchmark(res.benchmark))
    if res.warnings:
        print(f"\n{len(res.warnings)} warning(s):")
        for w in res.warnings[:10]:
            print(f"  - {w}")
    print(f"\nreport: {res.paths.get('report')}")


def cmd_map(args: argparse.Namespace) -> int:
    from .library import load_library, map_library
    from .pipeline import _pick_transcript
    from .seqio import FastaGenome

    cfg = _config_from_args(args)
    genome = FastaGenome(_require(cfg.fasta, "--fasta"))
    tx = _pick_transcript(_require(cfg.gtf, "--gtf"), cfg.gene, cfg.transcript_id, genome)
    mapping = map_library(load_library(_require(cfg.library, "--library")),
                          cfg.resolved_editors(), tx, genome, check_pam=cfg.check_pam)
    for name, df in (("edits", mapping.edits), ("guides", mapping.guides),
                     ("guide_residue", mapping.guide_residue),
                     ("library_summary", mapping.summary())):
        _write(df, args.outdir, name, args.quiet)
    print(mapping.summary().to_string(index=False))
    for w in mapping.warnings[:10]:
        print(f"  - {w}")
    return 0


def cmd_annotate(args: argparse.Namespace) -> int:
    from .features import add_variant_features, build_residue_features
    from .pipeline import _load_annotations, _pick_transcript
    from .seqio import FastaGenome
    from .structure import align_structure_to_protein, load_structure

    cfg = _config_from_args(args)
    genome = FastaGenome(_require(cfg.fasta, "--fasta"))
    tx = _pick_transcript(_require(cfg.gtf, "--gtf"), cfg.gene, cfg.transcript_id, genome)
    protein = tx.protein_sequence(genome).rstrip("*")

    structure = alignment = None
    if cfg.structure:
        structure = load_structure(cfg.structure)
        alignment = align_structure_to_protein(structure, protein, chain=cfg.structure_chain)
        print(f"[beacon] structure aligned at offset {alignment.offset}, "
              f"{alignment.n_matched} residues, identity {alignment.identity:.0%}")
    ann = _load_annotations(cfg, tx.gene or cfg.gene or "", protein)
    feats = build_residue_features(protein, structure=structure, alignment=alignment,
                                   annotations=ann)
    _write(feats, args.outdir, "residue_features", args.quiet)
    if args.edits:
        _write(add_variant_features(_read(args.edits), feats), args.outdir, "variants",
               args.quiet)
    return 0


def cmd_screens(args: argparse.Namespace) -> int:
    from .pipeline import _run_screens

    cfg = _config_from_args(args)
    guide_residue = _read(_require(args.guide_residue, "--guide-residue"))
    guides = _read(args.guides) if args.guides else pd.DataFrame()
    warn: List[str] = []
    per_screen, qc, weights = _run_screens(cfg, guide_residue, guides, warn)
    _write(per_screen, args.outdir, "per_screen", args.quiet)
    _write(qc, args.outdir, "qc", args.quiet)
    cols = [c for c in ("screen_id", "n_guides", "replicate_r_mean", "control_auc",
                        "qc_pass", "qc_reason") if c in qc.columns]
    print(qc[cols].to_string(index=False))
    for w in warn:
        print(f"  - {w}")
    return 0


def cmd_aggregate(args: argparse.Namespace) -> int:
    from .meta import combine_screens, domain_burden, robust_rank_aggregation, spatial_hotspots

    cfg = _config_from_args(args)
    per_screen = _read(_require(args.per_screen, "--per-screen"))
    consensus = combine_screens(per_screen, min_screens=cfg.min_screens,
                                use_random_effects=cfg.use_random_effects)
    rra = robust_rank_aggregation(per_screen, n_permutations=cfg.n_permutations, seed=cfg.seed)
    if len(rra):
        keep = [c for c in ("protein_pos", "rra_rho", "rra_p", "rra_fdr", "rra_rank")
                if c in rra.columns]
        consensus = consensus.merge(rra[keep], on="protein_pos", how="left")
    _write(consensus, args.outdir, "consensus", args.quiet)
    _write(rra, args.outdir, "rra", args.quiet)

    if args.residue_features:
        feats = _read(args.residue_features)
        if {"x", "y", "z"} <= set(feats.columns) and feats["x"].notna().any():
            spatial = spatial_hotspots(consensus, feats[["protein_pos", "x", "y", "z"]],
                                       radius=cfg.spatial_radius, sigma=cfg.spatial_sigma,
                                       n_permutations=cfg.n_permutations, seed=cfg.seed)
            _write(spatial, args.outdir, "spatial", args.quiet)
        if "domain" in feats.columns:
            _write(domain_burden(consensus, feats, n_permutations=cfg.n_permutations,
                                 seed=cfg.seed), args.outdir, "domain_burden", args.quiet)
    return 0


def cmd_hits(args: argparse.Namespace) -> int:
    from .meta import call_hits

    cfg = _config_from_args(args)
    hits = call_hits(
        _read(_require(args.consensus, "--consensus")),
        spatial=_read(args.spatial) if args.spatial else None,
        domains=_read(args.domain_burden) if args.domain_burden else None,
        residue_features=_read(args.residue_features) if args.residue_features else None,
        config=cfg.hits,
    )
    _write(hits, args.outdir, "hits", args.quiet)
    print(hits["hit_tier"].value_counts().to_string())
    if cfg.truth:
        from .benchmark import evaluate_hits, format_benchmark
        print()
        print(format_benchmark(evaluate_hits(hits, _read(cfg.truth))))
    return 0


def cmd_enrich(args: argparse.Namespace) -> int:
    from .enrich import categorical_enrichment, feature_enrichment, model_importance

    hits = _read(_require(args.hits, "--hits"))
    feats = _read(_require(args.residue_features, "--residue-features"))
    table = hits.merge(feats, on="protein_pos", how="left", suffixes=("", "_feat"))
    _write(feature_enrichment(table), args.outdir, "enrichment", args.quiet)
    _write(categorical_enrichment(table), args.outdir, "categorical", args.quiet)
    try:
        rep = model_importance(table, seed=args.seed)
        _write(rep.importance, args.outdir, "model_importance", args.quiet)
        print(json.dumps(rep.metrics, indent=2, default=str))
    except Exception as exc:
        print(f"[beacon] multivariate model not fitted: {exc}", file=sys.stderr)
    return 0


def cmd_interpret(args: argparse.Namespace) -> int:
    from .annotations import (AnnotationSet, load_domains, load_known_variants,
                             load_sites, merge_annotation_sets)
    from .interpret import (build_evidence_bundle, known_variant_overlap,
                            llm_summarize, narrate_residue, portfolio_summary)

    hits = _read(_require(args.hits, "--hits"))
    variants = _read(args.variants) if args.variants else pd.DataFrame()
    feats = _read(args.residue_features) if args.residue_features else None
    per_screen = _read(args.per_screen) if args.per_screen else None

    # the same annotation sources the pipeline uses, so standalone output matches it
    sets = []
    if args.domains:
        sets.append(AnnotationSet(gene=args.gene, domains=load_domains(args.domains, "file")))
    if args.sites:
        sets.append(AnnotationSet(gene=args.gene, sites=load_sites(args.sites, "file")))
    if args.known_variants:
        sets.append(AnnotationSet(
            gene=args.gene, known_variants=load_known_variants(args.known_variants, "file")))
    ann = merge_annotation_sets(*sets) if sets else None

    if args.known_variants and len(variants):
        # The flags that mark an edit as recapitulating a catalogued variant are added
        # by `beacon annotate`, which needs --known-variants itself. Without them the
        # overlap is silently empty, so say so rather than reporting zero.
        gating = [c for c in ("recapitulates_known", "has_pathogenic", "has_resistance")
                  if c in variants.columns]
        flagged = any(variants[c].fillna(False).astype(bool).any() for c in gating)
        overlap = (known_variant_overlap(variants, hits=hits, annotations=ann)
                   if flagged else pd.DataFrame())
        if len(overlap):
            _write(overlap, args.outdir, "known_overlap", args.quiet)
        elif ann is not None and ann.known_variants:
            print(f"[beacon] {len(ann.known_variants)} catalogued variants were loaded "
                  "but no edit is flagged against them: the flags come from "
                  "`beacon annotate`, so pass --known-variants there too",
                  file=sys.stderr)

    summary = portfolio_summary(hits, variants, residue_features=feats, gene=args.gene)
    ranked = hits.sort_values("priority_score", ascending=False)
    top = ranked[ranked["hit_tier"].astype(str) != "not_hit"].head(args.n_narratives)

    narratives = []
    for pos in top["protein_pos"].tolist():
        bundle = build_evidence_bundle(int(pos), hits, variants=variants,
                                       residue_features=feats, per_screen=per_screen,
                                       annotations=ann, gene=args.gene)
        narratives.append((int(pos), narrate_residue(bundle)))

    os.makedirs(args.outdir, exist_ok=True)
    out = os.path.join(args.outdir, "narratives.md")
    with open(out, "w") as fh:
        fh.write(f"# {args.gene or 'BEACON'} - residue narratives\n\n")
        for pos, text in narratives:
            fh.write(f"## Residue {pos}\n\n{text}\n\n")
    print(f"[beacon] wrote {out} ({len(narratives)} narratives)")

    if args.llm:
        text = llm_summarize(summary, narratives, model=args.llm_model,
                             effort=args.llm_effort, gene=args.gene)
        p = os.path.join(args.outdir, "llm_summary.md")
        with open(p, "w") as fh:
            fh.write(text)
        print(f"[beacon] wrote {p}")
    else:
        print(json.dumps({k: v for k, v in summary.items()
                          if not isinstance(v, pd.DataFrame)}, indent=2, default=str))
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    from .report import write_report

    d = args.indir
    def opt(name: str) -> Optional[pd.DataFrame]:
        p = os.path.join(d, f"{name}.csv")
        return _read(p) if os.path.exists(p) else None

    hits = opt("hits")
    if hits is None:
        raise SystemExit(f"no hits.csv in {d}; run `beacon hits` first")
    run_meta = {}
    rp = os.path.join(d, "run.json")
    if os.path.exists(rp):
        with open(rp) as fh:
            run_meta = json.load(fh)

    out = os.path.join(args.outdir, args.report_name)
    os.makedirs(args.outdir, exist_ok=True)
    write_report(
        out, gene=args.gene or run_meta.get("gene", "gene"),
        transcript_id=args.transcript_id or run_meta.get("transcript_id", ""),
        protein_length=int(run_meta.get("protein_length") or (hits["protein_pos"].max())),
        hits=hits, variants=opt("variants") if opt("variants") is not None else pd.DataFrame(),
        per_screen=opt("per_screen"), qc=opt("qc"), enrichment=opt("enrichment"),
        categorical=opt("categorical"), model_importance=opt("model_importance"),
        known_overlap=opt("known_overlap"), library_summary=opt("library_summary"),
        structure_pdb=args.structure, summary=run_meta.get("summary"),
        structure_name=os.path.basename(args.structure) if args.structure else "",
        config=run_meta.get("config"), warnings_list=run_meta.get("warnings"),
    )
    print(f"[beacon] wrote {out}")
    return 0


def cmd_benchmark(args: argparse.Namespace) -> int:
    from .benchmark import evaluate_hits, format_benchmark

    result = evaluate_hits(
        _read(_require(args.hits, "--hits")), _read(_require(args.truth, "--truth")),
        effect_threshold=args.effect_threshold, score_col=args.score_col,
        restrict_to_tested=not args.all_positions,
        unlabelled=args.unlabelled,
    )
    print(format_benchmark(result))
    os.makedirs(args.outdir, exist_ok=True)
    p = os.path.join(args.outdir, "benchmark.json")
    with open(p, "w") as fh:
        json.dump(result, fh, indent=2, default=str)
    print(f"\n[beacon] wrote {p}")
    return 0


def cmd_editors(args: argparse.Namespace) -> int:
    from .editors import EDITORS

    seen, rows = set(), []
    for e in EDITORS.values():
        if e.name in seen:        # EDITORS is keyed by name and by alias
            continue
        seen.add(e.name)
        rows.append({"name": e.name, "kind": e.kind,
                     "edit": f"{e.base_from}>{e.base_to}",
                     "window": f"{e.window[0]}-{e.window[1]}",
                     "peak": f"{e.peak[0]}-{e.peak[1]}", "pam": e.pam,
                     "notes": e.notes})
    df = pd.DataFrame(rows).sort_values(["kind", "name"])
    print(df.to_string(index=False))
    return 0


def cmd_simulate(args: argparse.Namespace) -> int:
    from .simulate import simulate_dataset

    ds = simulate_dataset(args.outdir, gene=args.gene or "DEMOK1", seed=args.seed,
                          editors=args.editors or ("ABE8e", "BE4max"))
    print(f"[beacon] wrote {len(ds.paths)} files to {args.outdir}")
    for k, v in sorted(ds.paths.items()):
        print(f"  {k:<22s} {os.path.basename(v)}")
    print(f"\ntrue hits: {int(ds.truth['is_true_hit'].sum())} of {len(ds.truth)} residues")
    return 0


# --------------------------------------------------------------------------------------
# parser
# --------------------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="beacon",
        description="BEACON - integrative protein structure-function analysis of "
                    "base-editor tiling libraries and screens",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Start with:  beacon demo -o /tmp/beacon-demo",
    )
    p.add_argument("--version", action="version", version=f"beacon {__version__}")
    sub = p.add_subparsers(dest="command", metavar="SUBCOMMAND")

    # run
    r = sub.add_parser("run", help="the full pipeline")
    r.add_argument("inputs", nargs="*", metavar="PATH",
                   help="input files, or a folder holding them; each is recognised by "
                        "its type, so --fasta/--gtf/--library/... are only needed to "
                        "override what was detected")
    r.add_argument("--config", help="YAML/JSON config file; flags override its values")
    _add_input_args(r)
    _add_analysis_args(r)
    _add_output_args(r)
    r.set_defaults(func=cmd_run)

    # demo
    d = sub.add_parser("demo", help="simulate a dataset and analyse it end to end")
    d.add_argument("-o", "--outdir", default="beacon_demo", help="output directory")
    d.add_argument("--seed", type=int, default=7)
    d.add_argument("--permutations", type=int, default=2000)
    d.add_argument("--editor", action="append", dest="editors")
    d.add_argument("--no-truth", action="store_true", help="skip the benchmark step")
    d.add_argument("--narratives", type=int, default=12, dest="n_narratives")
    d.add_argument("--llm", action="store_true")
    d.add_argument("--llm-model")
    d.add_argument("--llm-effort", default="medium", choices=["low", "medium", "high"])
    d.add_argument("-q", "--quiet", action="store_true")
    d.set_defaults(func=cmd_demo)

    # map
    m = sub.add_parser("map", help="map a library from mRNA onto protein positions")
    _add_input_args(m, require=("fasta", "gtf", "library"))
    m.add_argument("-o", "--outdir", default="beacon_out")
    m.add_argument("-q", "--quiet", action="store_true")
    m.set_defaults(func=cmd_map)

    # annotate
    a = sub.add_parser("annotate", help="build the residue feature matrix")
    _add_input_args(a, require=("fasta", "gtf"))
    a.add_argument("--edits", help="edits.csv from `beacon map`, to add variant features")
    a.add_argument("-o", "--outdir", default="beacon_out")
    a.add_argument("-q", "--quiet", action="store_true")
    a.set_defaults(func=cmd_annotate)

    # screens
    s = sub.add_parser("screens", help="normalise, QC and collapse each screen")
    s.add_argument("--screens", required=True, help="screen manifest")
    s.add_argument("--guide-residue", required=True, help="guide_residue.csv from `beacon map`")
    s.add_argument("--guides", help="guides.csv from `beacon map` (improves control choice)")
    _add_analysis_args(s)
    s.add_argument("-o", "--outdir", default="beacon_out")
    s.add_argument("-q", "--quiet", action="store_true")
    s.set_defaults(func=cmd_screens)

    # aggregate
    g = sub.add_parser("aggregate", help="meta-analysis across screens")
    g.add_argument("--per-screen", required=True, help="per_screen.csv from `beacon screens`")
    g.add_argument("--residue-features", help="residue_features.csv, for spatial/domain tests")
    _add_analysis_args(g)
    g.add_argument("-o", "--outdir", default="beacon_out")
    g.add_argument("-q", "--quiet", action="store_true")
    g.set_defaults(func=cmd_aggregate)

    # hits
    h = sub.add_parser("hits", help="call hits from an aggregated table")
    h.add_argument("--consensus", required=True)
    h.add_argument("--spatial")
    h.add_argument("--domain-burden")
    h.add_argument("--residue-features")
    h.add_argument("--truth", help="also benchmark the calls")
    _add_analysis_args(h)
    h.add_argument("-o", "--outdir", default="beacon_out")
    h.add_argument("-q", "--quiet", action="store_true")
    h.set_defaults(func=cmd_hits)

    # enrich
    e = sub.add_parser("enrich", help="which protein features are enriched for hits")
    e.add_argument("--hits", required=True)
    e.add_argument("--residue-features", required=True)
    e.add_argument("--seed", type=int, default=0)
    e.add_argument("-o", "--outdir", default="beacon_out")
    e.add_argument("-q", "--quiet", action="store_true")
    e.set_defaults(func=cmd_enrich)

    # interpret
    i = sub.add_parser("interpret", help="narratives and optional LLM synthesis")
    i.add_argument("--hits", required=True)
    i.add_argument("--variants")
    i.add_argument("--residue-features")
    i.add_argument("--per-screen")
    i.add_argument("--domains", help="domain table, as passed to `beacon annotate`")
    i.add_argument("--sites", help="functional site table")
    i.add_argument("--known-variants",
                   help="known variant table, so overlaps are reported here too")
    i.add_argument("--gene")
    i.add_argument("--narratives", type=int, default=12, dest="n_narratives")
    i.add_argument("--llm", action="store_true")
    i.add_argument("--llm-model")
    i.add_argument("--llm-effort", default="medium", choices=["low", "medium", "high"])
    i.add_argument("-o", "--outdir", default="beacon_out")
    i.add_argument("-q", "--quiet", action="store_true")
    i.set_defaults(func=cmd_interpret)

    # report
    rp = sub.add_parser("report", help="rebuild the HTML report from existing tables")
    rp.add_argument("indir", help="directory holding hits.csv and friends")
    rp.add_argument("--gene")
    rp.add_argument("--transcript-id")
    rp.add_argument("--structure", help="structure to embed in the 3D panel")
    rp.add_argument("--report-name", default="beacon_report.html")
    rp.add_argument("-o", "--outdir", default=None)
    rp.set_defaults(func=cmd_report)

    # benchmark
    b = sub.add_parser("benchmark", help="score called hits against ground truth")
    b.add_argument("--hits", required=True)
    b.add_argument("--truth", required=True)
    b.add_argument("--effect-threshold", type=float, default=-0.75,
                   help="|effect| cut defining a true hit when truth has no label column")
    b.add_argument("--score-col", help="column to rank by (default: priority_score)")
    b.add_argument("--all-positions", action="store_true",
                   help="score every truth position, not only the ones the screens reach")
    b.add_argument("--unlabelled", choices=("auto", "drop", "negative"), default="auto",
                   help="what to do with a scored residue the truth table does not "
                        "cover: drop it (default for a labelled truth table, since a "
                        "partial truth set has no opinion on it) or count it negative "
                        "(default only for a bare list of true-hit positions)")
    b.add_argument("-o", "--outdir", default="beacon_out")
    b.set_defaults(func=cmd_benchmark)

    # simulate / editors
    sm = sub.add_parser("simulate", help="write a synthetic dataset without analysing it")
    sm.add_argument("-o", "--outdir", default="beacon_demo_data")
    sm.add_argument("--gene")
    sm.add_argument("--seed", type=int, default=7)
    sm.add_argument("--editor", action="append", dest="editors")
    sm.set_defaults(func=cmd_simulate)

    ed = sub.add_parser("editors", help="list the built-in base editors")
    ed.set_defaults(func=cmd_editors)
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "func", None):
        parser.print_help()
        return 1
    if getattr(args, "outdir", None) is None and getattr(args, "indir", None):
        args.outdir = args.indir
    try:
        return args.func(args)
    except KeyboardInterrupt:
        print("\n[beacon] interrupted", file=sys.stderr)
        return 130
    except SystemExit:
        raise
    except Exception as exc:
        print(f"[beacon] error: {exc}", file=sys.stderr)
        if os.environ.get("BEACON_TRACEBACK"):
            raise
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
