"""Interpretation of base-editing outcomes (Sub-aim 2.2).

Two layers, deliberately separated:

* **Evidence bundles** (:func:`build_evidence_bundle`) -- a structured, auditable JSON
  record of everything BEACON knows about a hit: screen statistics, the actual edits
  and substitutions, structural context, annotation overlaps and explicit caveats.
* **Narrative** -- :func:`narrate_residue` turns a bundle into prose with
  *deterministic, rule-based* biological reasoning, so every sentence is traceable to
  a number in the bundle and the pipeline needs no model to run.
  :func:`llm_summarize` optionally sends the bundles to Claude for a higher-level
  synthesis; it is off by default and never required.

The question an analyst actually asks -- "are these edits unfolding the protein, or
hitting a functional site?" -- is answered by :func:`portfolio_summary`, which
aggregates mechanisms across all hits rather than reasoning one residue at a time.
"""

from __future__ import annotations

import json
import os
import textwrap
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd

from .aaindex import AA_CLASS
from .annotations import AnnotationSet

__all__ = [
    "build_evidence_bundle",
    "narrate_residue",
    "portfolio_summary",
    "known_variant_overlap",
    "build_llm_prompt",
    "llm_summarize",
    "DEFAULT_LLM_MODEL",
]

DEFAULT_LLM_MODEL = "claude-opus-5-5"

_MECHANISM_PROSE = {
    "truncating": (
        "introduces a premature stop codon, so the expected consequence is loss of the "
        "protein product rather than a change in one residue"
    ),
    "splice_disrupting": (
        "disrupts a canonical splice site, so the expected consequence is exon skipping "
        "or intron retention rather than a single amino-acid change"
    ),
    "destabilizing": (
        "sits in the folded core and the substitution is predicted to be poorly "
        "tolerated there, consistent with destabilisation of the fold rather than a "
        "targeted change in activity"
    ),
    "active_site": (
        "falls on an annotated functional residue, so the likely mechanism is direct "
        "loss of catalysis or binding with the fold intact"
    ),
    "ligand_pocket": (
        "lines a ligand or cofactor pocket, so the likely mechanism is interference "
        "with binding rather than global unfolding"
    ),
    "interface": (
        "sits at a subunit interface in this structure, so the likely mechanism is "
        "disruption of the protein-protein contact"
    ),
    "buried_tolerated": (
        "is buried but the substitution is chemically conservative, so a phenotype here "
        "is more likely to reflect a specific packing or allosteric requirement than "
        "gross unfolding"
    ),
    "surface_tolerated": (
        "is solvent-exposed and conservatively substituted, so a phenotype here points "
        "to a specific surface function (an interaction site, a modification site) "
        "rather than folding"
    ),
    "synonymous": "does not change the protein sequence",
    "non_coding": "does not change the coding sequence of this transcript",
}

# Consequences that leave this residue's own protein sequence untouched. A residue
# whose every edit is one of these cannot itself be the cause of a phenotype: if it
# scores, the signal belongs to a residue co-edited by the same guide.
SILENT_CONSEQUENCES = frozenset({
    "synonymous_variant", "intron_variant", "5_prime_utr_variant",
    "3_prime_utr_variant", "no_edit", "", "nan",
})


# --------------------------------------------------------------------------------------
# evidence bundles
# --------------------------------------------------------------------------------------


def _clean(value):
    """Make numpy/pandas scalars JSON-serialisable and drop NaN."""
    if value is None:
        return None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        f = float(value)
        return None if np.isnan(f) else round(f, 6)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, float):
        return None if np.isnan(value) else round(value, 6)
    if isinstance(value, (pd.Timestamp,)):
        return str(value)
    if value is pd.NA:
        return None
    return value


def _row_dict(row: Optional[pd.Series], keys: Iterable[str]) -> Dict[str, object]:
    if row is None:
        return {}
    out = {}
    for k in keys:
        if k in row.index:
            v = _clean(row[k])
            if v is not None and v != "":
                out[k] = v
    return out


def residue_attribution(variants: pd.DataFrame) -> pd.DataFrame:
    """Per residue: does it carry a coding change of its own, or inherit one?

    One guide edits every target base in its window, so two residues can share a
    guide and therefore share its entire effect size, p-value and FDR. A residue
    whose own edits are all silent is still scored, still ranked, and - before this
    - still described by its own (synonymous) mechanism, which reads as a flat
    contradiction on a top-ranked hit.

    Returns ``protein_pos``, ``has_own_coding_change``, ``driver_positions`` (the
    co-edited residues that do change the protein) and ``attribution``, which is
    ``own`` or ``inherited``. Residues are only ever flagged ``inherited`` when the
    evidence says so; nothing here changes a statistic.
    """
    cols = ["protein_pos", "has_own_coding_change", "driver_positions", "attribution"]
    if variants is None or variants.empty:
        return pd.DataFrame(columns=cols)
    pos_col = "protein_pos" if "protein_pos" in variants.columns else "anchor_protein_pos"
    if pos_col not in variants.columns or "consequence" not in variants.columns:
        return pd.DataFrame(columns=cols)

    v = variants[variants[pos_col].notna()].copy()
    if v.empty:
        return pd.DataFrame(columns=cols)
    v["_pos"] = v[pos_col].astype(int)
    v["_coding"] = ~v["consequence"].astype(str).isin(SILENT_CONSEQUENCES)

    own = v.groupby("_pos")["_coding"].any()
    rows = []
    has_guide = "guide_id" in v.columns
    coding = v[v["_coding"]]
    for pos, flag in own.items():
        drivers: List[int] = []
        if not flag and has_guide:
            guides = set(v.loc[v["_pos"] == pos, "guide_id"])
            drivers = sorted({int(x) for x in
                              coding.loc[coding["guide_id"].isin(guides)
                                         & (coding["_pos"] != pos), "_pos"]})
        rows.append({"protein_pos": int(pos),
                     "has_own_coding_change": bool(flag),
                     "driver_positions": ";".join(str(d) for d in drivers),
                     "attribution": "own" if flag else "inherited"})
    return pd.DataFrame(rows, columns=cols)


def build_evidence_bundle(
    protein_pos: int,
    hits: pd.DataFrame,
    variants: Optional[pd.DataFrame] = None,
    residue_features: Optional[pd.DataFrame] = None,
    per_screen: Optional[pd.DataFrame] = None,
    annotations: Optional[AnnotationSet] = None,
    gene: Optional[str] = None,
    transcript_id: Optional[str] = None,
) -> Dict[str, object]:
    """Collect every piece of evidence BEACON holds for one residue into one record."""
    hrow = None
    sel = hits[hits["protein_pos"] == protein_pos]
    if not sel.empty:
        hrow = sel.iloc[0]

    frow = None
    if residue_features is not None:
        fsel = residue_features[residue_features["protein_pos"] == protein_pos]
        if not fsel.empty:
            frow = fsel.iloc[0]

    bundle: Dict[str, object] = {
        "gene": gene,
        "transcript_id": transcript_id,
        "protein_pos": int(protein_pos),
        "aa_wt": _clean(frow["aa"]) if frow is not None and "aa" in frow.index else None,
    }

    bundle["screen_evidence"] = _row_dict(hrow, [
        "hit_tier", "is_hit", "priority_score", "n_screens", "effect_meta", "se_meta",
        "z_meta", "p_meta", "fdr_meta", "z_stouffer", "fdr_stouffer", "i2", "tau2",
        "n_concordant", "frac_concordant", "direction", "effect_min", "effect_max",
        "n_guides_total", "screens", "per_screen_effect",
        "spatial_stat", "spatial_z", "spatial_p", "spatial_fdr", "spatial_n_neighbors",
        "domain_stat", "domain_p", "domain_fdr", "rra_rho", "rra_p", "rra_fdr",
    ])

    bundle["structure"] = _row_dict(frow, [
        "struct_label", "chain", "rsa", "rsa_class", "sasa", "ss", "ss3", "phi", "psi",
        "depth", "contact_number", "wcn", "plddt", "in_disulfide",
        "dist_ligand", "nearest_ligand", "is_ligand_contact",
        "dist_interface", "interface_chain", "is_interface", "has_structure",
    ])
    bundle["annotation"] = _row_dict(frow, [
        "domain", "domain_type", "regions", "in_domain",
        "dist_functional_site", "nearest_functional_site", "is_functional_site",
        "n_known_variants", "n_pathogenic", "n_resistance", "has_pathogenic",
        "has_resistance", "known_variant_labels", "conservation",
    ])

    # the actual edits reaching this residue
    edits_out: List[Dict[str, object]] = []
    mechanisms: List[str] = []
    if variants is not None and not variants.empty:
        pos_col = "protein_pos" if "protein_pos" in variants.columns else "anchor_protein_pos"
        vsel = variants[variants[pos_col] == protein_pos]
        for _, v in vsel.iterrows():
            rec = _row_dict(v, [
                "guide_id", "editor", "proto_pos", "position_weight", "consequence",
                "aa_ref", "aa_alt", "codon_ref", "codon_alt", "hgvs_c", "hgvs_p",
                "destab_score", "destab_class", "destab_source", "mechanism",
                "blosum62", "grantham", "recapitulates_known", "recapitulated_variant",
                "splice_site", "splice_offset", "intron_index", "exon_index",
            ])
            edits_out.append(rec)
            if rec.get("mechanism"):
                mechanisms.append(str(rec["mechanism"]))
    bundle["edits"] = edits_out
    bundle["substitutions"] = sorted({
        f"{e.get('aa_ref','?')}{protein_pos}{e.get('aa_alt','?')}"
        for e in edits_out if e.get("aa_ref") and e.get("aa_alt")
    })
    bundle["mechanisms"] = sorted(set(mechanisms))
    bundle["primary_mechanism"] = (
        max(set(mechanisms), key=mechanisms.count) if mechanisms else None
    )

    # Attribution. A base editor edits every target base in its window, so one guide
    # can change two residues at once and both inherit the guide's whole effect. If
    # every edit at THIS residue is silent, the residue cannot be the cause of the
    # phenotype, however strong its statistics look - the cause is a residue the same
    # guide also edited. Saying "synonymous: does not change the protein sequence"
    # about a top-ranked hit is worse than saying nothing, so find the real driver.
    own_coding = [e for e in edits_out
                  if str(e.get("consequence", "")) not in SILENT_CONSEQUENCES]
    drivers: List[Dict[str, object]] = []
    if not own_coding and variants is not None and not variants.empty:
        pos_col = "protein_pos" if "protein_pos" in variants.columns else "anchor_protein_pos"
        guides = {e.get("guide_id") for e in edits_out if e.get("guide_id")}
        if guides and "guide_id" in variants.columns:
            co = variants[variants["guide_id"].isin(guides)]
            co = co[(co[pos_col] != protein_pos) & co[pos_col].notna()]
            co = co[~co["consequence"].astype(str).isin(SILENT_CONSEQUENCES)]
            for _, c in co.iterrows():
                drivers.append({
                    "guide_id": _clean(c.get("guide_id")),
                    "protein_pos": int(c[pos_col]),
                    "hgvs_p": _clean(c.get("hgvs_p")),
                    "consequence": _clean(c.get("consequence")),
                    "mechanism": _clean(c.get("mechanism")),
                })
    bundle["attribution"] = {
        "has_own_coding_change": bool(own_coding),
        "driver_edits": drivers,
        "driver_positions": sorted({int(d["protein_pos"]) for d in drivers}),
    }
    bundle["editors"] = sorted({str(e["editor"]) for e in edits_out if e.get("editor")})

    if per_screen is not None and not per_screen.empty:
        psel = per_screen[per_screen["protein_pos"] == protein_pos]
        bundle["per_screen"] = [
            _row_dict(r, ["screen_id", "editor", "effect", "se", "z", "p_two_sided",
                          "n_guides", "effective_n"])
            for _, r in psel.iterrows()
        ]

    if annotations is not None:
        bundle["known_variants_here"] = [
            {
                "change": f"{v.aa_ref}{v.position}{v.aa_alt}",
                "significance": v.significance,
                "condition": v.condition,
                "drug": v.drug,
                "source": v.source,
                "identifier": v.identifier,
            }
            for v in annotations.variants_at(protein_pos)
        ]

    # caveats: everything that should temper the interpretation
    caveats: List[str] = []
    ev = bundle["screen_evidence"]
    attr = bundle["attribution"]
    if not attr["has_own_coding_change"] and edits_out:
        if attr["driver_positions"]:
            named = ", ".join(
                str(d.get("hgvs_p") or f"position {d['protein_pos']}")
                for d in attr["driver_edits"][:3]
            )
            caveats.append(
                "every edit at this residue is silent; the signal is inherited from "
                f"{named}, co-edited by the same guide, which is where the effect "
                "most likely belongs"
            )
        else:
            caveats.append(
                "every edit at this residue is silent, so the residue itself cannot "
                "explain the phenotype"
            )
    if ev.get("n_screens", 0) == 1:
        caveats.append("measured in a single screen; no cross-screen replication")
    if ev.get("frac_concordant") is not None and float(ev["frac_concordant"]) < 1.0 and ev.get("n_screens", 0) > 1:
        caveats.append(
            f"effect direction is not unanimous across screens "
            f"({ev.get('n_concordant')}/{ev.get('n_screens')} concordant)"
        )
    if ev.get("i2") is not None and float(ev["i2"]) > 0.5:
        caveats.append(f"substantial between-screen heterogeneity (I2 = {float(ev['i2']):.0%})")
    if ev.get("n_guides_total") is not None and int(ev["n_guides_total"]) <= 1:
        caveats.append("supported by a single guide, so guide-specific artefacts cannot be excluded")
    if any(len(str(e.get("hgvs_p", ""))) and e.get("mechanism") for e in edits_out):
        multi = [e for e in edits_out if e.get("consequence") == "missense_variant"]
        if len({e.get("aa_alt") for e in multi}) > 1:
            caveats.append(
                "more than one substitution is reachable at this residue; the measured "
                "effect is an average over the alleles the editor produces"
            )
    if not bundle["structure"].get("has_structure"):
        caveats.append("no structural coverage at this position; structural features unavailable")
    elif bundle["structure"].get("plddt") is not None and float(bundle["structure"]["plddt"]) < 70:
        caveats.append(
            f"predicted model confidence is low here (pLDDT {float(bundle['structure']['plddt']):.0f}); "
            "burial and contact features are unreliable"
        )
    if bundle["primary_mechanism"] in ("truncating", "splice_disrupting"):
        caveats.append(
            "the signal is explained by loss of the gene product, so it reports on gene "
            "essentiality rather than on this residue's function"
        )
    if any(e.get("destab_source") == "beacon_heuristic" for e in edits_out):
        caveats.append(
            "destabilisation is a transparent heuristic prior, not a computed ddG; "
            "run a ddG predictor and join it in to replace this estimate"
        )
    bundle["caveats"] = caveats
    return bundle


# --------------------------------------------------------------------------------------
# deterministic narrative
# --------------------------------------------------------------------------------------


def _fmt(value, spec: str = "", default: str = "n/a") -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return default
    try:
        return format(value, spec) if spec else str(value)
    except (TypeError, ValueError):
        return str(value)


def narrate_residue(bundle: Dict[str, object], width: int = 0) -> str:
    """Render one evidence bundle as traceable prose. No model involved."""
    pos = bundle["protein_pos"]
    aa = bundle.get("aa_wt") or "?"
    ev: Dict[str, object] = bundle.get("screen_evidence", {})  # type: ignore[assignment]
    st: Dict[str, object] = bundle.get("structure", {})        # type: ignore[assignment]
    an: Dict[str, object] = bundle.get("annotation", {})       # type: ignore[assignment]
    subs = bundle.get("substitutions") or []

    head = f"{aa}{pos}"
    if subs:
        head += " (" + ", ".join(subs) + ")"
    if an.get("domain"):
        head += f" - {an['domain']}"
    tier = str(ev.get("hit_tier", "not_hit"))
    lines = [f"### {head}", ""]

    tier_label = {
        "consensus": "Consensus hit",
        "structure_expanded": "Structure-expanded hit",
        "domain_expanded": "Domain-expanded hit",
        "nominal": "Nominal signal only",
        "not_hit": "Not called",
    }.get(tier, tier)

    stat = (
        f"**{tier_label}.** Meta effect {_fmt(ev.get('effect_meta'), '+.2f')} "
        f"(z = {_fmt(ev.get('z_meta'), '+.2f')}, FDR = {_fmt(ev.get('fdr_meta'), '.3g')}) "
        f"across {_fmt(ev.get('n_screens'))} screen(s); "
        f"{_fmt(ev.get('n_concordant'))}/{_fmt(ev.get('n_screens'))} concordant in direction "
        f"({ev.get('direction', 'n/a')})."
    )
    attr: Dict[str, object] = bundle.get("attribution", {})  # type: ignore[assignment]
    inherited = (not attr.get("has_own_coding_change", True)) and bool(bundle.get("edits"))
    if inherited and tier != "not_hit":
        # Lead with this. The statistics below are real but they are not this
        # residue's: reading them without the attribution is how a silent residue
        # becomes someone's next experiment.
        drivers = attr.get("driver_edits") or []
        if drivers:
            named = ", ".join(str(d.get("hgvs_p") or f"position {d['protein_pos']}")
                              for d in drivers[:3])
            stat = (
                f"**{tier_label}, but not at this residue.** Every edit here is silent, "
                f"so {aa}{pos} itself cannot cause a phenotype. The guide that reaches it "
                f"also makes {named}, and the statistics below belong to that change. "
            ) + stat[len(f"**{tier_label}.** "):]
        else:
            stat = (
                f"**{tier_label}, but every edit here is silent.** {aa}{pos} cannot itself "
                f"cause a phenotype, and no co-edited coding change was found to explain "
                f"the signal. "
            ) + stat[len(f"**{tier_label}.** "):]
    if tier == "structure_expanded":
        stat += (
            f" Recovered by its 3D neighbourhood (local z = {_fmt(ev.get('spatial_z'), '+.2f')}, "
            f"spatial FDR = {_fmt(ev.get('spatial_fdr'), '.3g')}) rather than on its own statistic."
        )
    elif ev.get("spatial_fdr") is not None and float(ev["spatial_fdr"]) <= 0.1:
        stat += (
            f" It also lies in a significant 3D hotspot "
            f"(local z = {_fmt(ev.get('spatial_z'), '+.2f')})."
        )
    lines += [stat, ""]

    # structural context
    if st.get("has_structure"):
        bits = []
        if st.get("rsa") is not None:
            bits.append(f"relative solvent accessibility {float(st['rsa']):.0%} ({st.get('rsa_class','?')})")
        ss_name = {"H": "an alpha-helix", "E": "a beta-strand", "C": "a loop/coil"}.get(
            str(st.get("ss3", "")), None
        )
        if ss_name:
            bits.append(f"in {ss_name}")
        if st.get("contact_number") is not None:
            bits.append(f"{int(float(st['contact_number']))} residue contacts within 10 A")
        if st.get("plddt") is not None:
            bits.append(f"pLDDT {float(st['plddt']):.0f}")
        if st.get("is_ligand_contact") and st.get("nearest_ligand"):
            bits.append(f"{float(st['dist_ligand']):.1f} A from {st['nearest_ligand']}")
        elif st.get("dist_ligand") is not None and float(st["dist_ligand"]) < 10:
            bits.append(f"{float(st['dist_ligand']):.1f} A from {st.get('nearest_ligand','a ligand')}")
        if st.get("is_interface"):
            bits.append(f"{float(st['dist_interface']):.1f} A from chain {st.get('interface_chain','?')}")
        if st.get("in_disulfide"):
            bits.append("engaged in a disulfide bond")
        if bits:
            lines += [f"**Structure** ({st.get('struct_label','')}): " + "; ".join(bits) + ".", ""]
    else:
        lines += ["**Structure**: no coverage at this position.", ""]

    # mechanism
    mech = bundle.get("primary_mechanism")
    if mech:
        prose = _MECHANISM_PROSE.get(str(mech), "has an unclassified mechanism")
        destabs = [e.get("destab_score") for e in bundle.get("edits", []) if e.get("destab_score") is not None]
        extra = ""
        if destabs:
            extra = f" (destabilisation prior {max(float(d) for d in destabs):.2f})"
        if inherited and tier != "not_hit":
            # The mechanism of a silent edit is a true statement about that edit and
            # a misleading one about the hit. Attribute it where it belongs.
            drv = ", ".join(str(d.get("hgvs_p") or f"position {d['protein_pos']}")
                            for d in (attr.get("driver_edits") or [])[:3])
            lines += [
                f"**Mechanism** - this residue's own edit is `{mech}` and carries no "
                f"phenotype; the mechanism to read is that of "
                f"{drv or 'the co-edited residue'}"
                + (f", classified `{attr['driver_edits'][0].get('mechanism')}`"
                   if (attr.get("driver_edits") or [])
                   and attr["driver_edits"][0].get("mechanism") else "")
                + ".", ""]
        else:
            lines += [f"**Mechanism** - `{mech}`: the edit {prose}{extra}.", ""]

    # prior knowledge
    known = bundle.get("known_variants_here") or []
    recap = [e for e in bundle.get("edits", []) if e.get("recapitulates_known")]
    if known or an.get("has_pathogenic") or an.get("has_resistance"):
        parts = []
        if recap:
            parts.append(
                "the edited allele **exactly recapitulates** a catalogued variant ("
                + ", ".join(sorted({str(e.get("recapitulated_variant")) for e in recap}))
                + ")"
            )
        if an.get("n_pathogenic"):
            parts.append(f"{int(an['n_pathogenic'])} pathogenic variant(s) reported at this residue")
        if an.get("n_resistance"):
            parts.append(f"{int(an['n_resistance'])} drug-resistance variant(s) reported here")
        labels = [k["change"] + (f" [{k['significance']}]" if k.get("significance") else "")
                  for k in known[:6]]
        if labels:
            parts.append("catalogued: " + ", ".join(labels))
        if parts:
            lines += ["**Prior knowledge**: " + "; ".join(parts) + ".", ""]
    if an.get("is_functional_site") and an.get("nearest_functional_site"):
        lines += [f"**Annotation**: {an['nearest_functional_site']}.", ""]

    # edits
    if bundle.get("edits"):
        lines += ["**Edits reaching this residue**:", ""]
        for e in bundle["edits"][:12]:  # type: ignore[index]
            lines.append(
                f"- `{e.get('guide_id','?')}` / {e.get('editor','?')} at protospacer "
                f"position {e.get('proto_pos','?')} (weight {_fmt(e.get('position_weight'), '.2f')}): "
                f"{e.get('hgvs_c','?')} -> {e.get('hgvs_p') or e.get('consequence')} "
                f"[{e.get('consequence')}]"
            )
        lines.append("")

    if bundle.get("caveats"):
        lines += ["**Caveats**:", ""]
        lines += [f"- {c}" for c in bundle["caveats"]]  # type: ignore[index]
        lines.append("")

    text = "\n".join(lines)
    if width:
        text = "\n".join(
            textwrap.fill(ln, width=width) if ln and not ln.startswith(("#", "-", "**")) else ln
            for ln in text.splitlines()
        )
    return text


# --------------------------------------------------------------------------------------
# portfolio-level questions
# --------------------------------------------------------------------------------------


def portfolio_summary(
    hits: pd.DataFrame,
    variants: pd.DataFrame,
    residue_features: Optional[pd.DataFrame] = None,
    enrichment: Optional[pd.DataFrame] = None,
    qc: Optional[pd.DataFrame] = None,
    gene: Optional[str] = None,
) -> Dict[str, object]:
    """Answer the screen-level questions directly, with numbers attached.

    Specifically: how many hits there are, whether they look like unfolding or like
    functional-site disruption, whether they recapitulate catalogued pathogenic or
    drug-resistance variants, and which features separate hits from non-hits.
    """
    out: Dict[str, object] = {"gene": gene}
    if hits.empty:
        out["n_residues_tested"] = 0
        return out

    hit_mask = hits.get("is_hit", pd.Series(False, index=hits.index)).fillna(False).astype(bool)
    out["n_residues_tested"] = int(len(hits))
    out["n_hits"] = int(hit_mask.sum())
    out["hit_rate"] = round(float(hit_mask.mean()), 4)
    if "hit_tier" in hits.columns:
        out["tier_counts"] = {k: int(v) for k, v in hits["hit_tier"].value_counts().items()}
    if "direction" in hits.columns:
        out["direction_counts"] = {
            k: int(v) for k, v in hits.loc[hit_mask, "direction"].value_counts().items()
        }

    hit_positions = set(hits.loc[hit_mask, "protein_pos"].tolist())
    pos_col = "protein_pos" if "protein_pos" in variants.columns else "anchor_protein_pos"
    vh = variants[variants[pos_col].isin(hit_positions)] if not variants.empty else variants

    if not vh.empty and "mechanism" in vh.columns:
        counts = vh["mechanism"].value_counts()
        out["mechanism_counts"] = {k: int(v) for k, v in counts.items()}
        coding = vh[vh["consequence"] == "missense_variant"] if "consequence" in vh.columns else vh
        n_coding = len(coding)
        if n_coding:
            destab = int((coding["mechanism"] == "destabilizing").sum())
            funct = int(coding["mechanism"].isin(["active_site", "ligand_pocket", "interface"]).sum())
            out["missense_hit_edits"] = n_coding
            out["frac_destabilizing"] = round(destab / n_coding, 4)
            out["frac_functional_site"] = round(funct / n_coding, 4)
            out["unfolding_vs_function"] = (
                "predominantly destabilising" if destab > 2 * max(1, funct)
                else "predominantly functional-site" if funct > 2 * max(1, destab)
                else "mixed"
            )
            if "destab_score" in coding.columns:
                out["median_destab_hits"] = round(float(coding["destab_score"].median()), 4)
                nonhit_coding = variants[
                    (~variants[pos_col].isin(hit_positions))
                    & (variants.get("consequence") == "missense_variant")
                ]
                if not nonhit_coding.empty and "destab_score" in nonhit_coding.columns:
                    out["median_destab_nonhits"] = round(
                        float(nonhit_coding["destab_score"].median()), 4
                    )

    if not vh.empty and "recapitulates_known" in vh.columns:
        rec = vh[vh["recapitulates_known"].fillna(False).astype(bool)]
        out["n_hit_edits_recapitulating_known"] = int(len(rec))
        out["recapitulated_variants"] = sorted({
            str(x) for x in rec.get("recapitulated_variant", pd.Series(dtype=str)).dropna() if x
        })[:50]

    if residue_features is not None and not residue_features.empty:
        rf = residue_features[residue_features["protein_pos"].isin(hit_positions)]
        if "has_pathogenic" in rf.columns:
            out["n_hit_residues_with_pathogenic"] = int(rf["has_pathogenic"].fillna(False).sum())
        if "has_resistance" in rf.columns:
            out["n_hit_residues_with_resistance"] = int(rf["has_resistance"].fillna(False).sum())
        if "domain" in rf.columns:
            out["top_hit_domains"] = {
                str(k): int(v) for k, v in rf["domain"].replace("", np.nan).dropna()
                .value_counts().head(8).items()
            }

    if enrichment is not None and not enrichment.empty:
        sig = enrichment[enrichment.get("significant", False) == True]  # noqa: E712
        out["top_enriched_features"] = [
            {
                "feature": r["feature"],
                "effect": r["effect_size"],
                "effect_type": r["effect_type"],
                "fdr": round(float(r["fdr"]), 5),
                "direction": r["direction"],
            }
            for _, r in sig.head(10).iterrows()
        ]

    if qc is not None and not qc.empty:
        out["screens"] = [
            {k: _clean(v) for k, v in r.items()
             if k in ("screen_id", "editor", "cell_line", "n_guides", "control_auc",
                      "replicate_r_mean", "qc_pass", "qc_flags")}
            for _, r in qc.iterrows()
        ]
        out["n_screens_failing_qc"] = int((~qc["qc_pass"].fillna(True).astype(bool)).sum())
    return out


def known_variant_overlap(
    variants: pd.DataFrame,
    hits: Optional[pd.DataFrame] = None,
    annotations: Optional[AnnotationSet] = None,
) -> pd.DataFrame:
    """Table of edits that reproduce catalogued pathogenic or drug-resistance variants."""
    if variants.empty:
        return pd.DataFrame()
    pos_col = "protein_pos" if "protein_pos" in variants.columns else "anchor_protein_pos"
    df = variants.copy()
    keep = df.get("recapitulates_known", pd.Series(False, index=df.index)).fillna(False).astype(bool)
    has_path = df.get("has_pathogenic", pd.Series(False, index=df.index)).fillna(False).astype(bool)
    has_res = df.get("has_resistance", pd.Series(False, index=df.index)).fillna(False).astype(bool)
    df = df[keep | has_path | has_res]
    if df.empty:
        return pd.DataFrame()

    cols = [c for c in (
        "guide_id", "editor", pos_col, "aa_ref", "aa_alt", "hgvs_p", "consequence",
        "mechanism", "destab_score", "recapitulates_known", "recapitulated_variant",
        "known_variant_labels", "n_pathogenic", "n_resistance", "domain",
    ) if c in df.columns]
    out = df[cols].copy()
    out = out.rename(columns={pos_col: "protein_pos"})

    if hits is not None and not hits.empty:
        hcols = [c for c in ("protein_pos", "hit_tier", "is_hit", "effect_meta",
                             "fdr_meta", "n_screens") if c in hits.columns]
        out = out.merge(hits[hcols], on="protein_pos", how="left")

    if annotations is not None:
        details = []
        for p, a, b in zip(out["protein_pos"], out.get("aa_ref", ""), out.get("aa_alt", "")):
            # A guide can carry a pathogenic flag from one edit while another of its
            # edits is intronic and has no residue at all, so protein_pos is NaN here
            # even though the row passed the flag filter. There is no catalogue entry
            # to look up for a position that does not exist.
            if p is None or pd.isna(p):
                details.append("")
                continue
            exact = annotations.exact_variants(int(p), str(a), str(b))
            pool = exact or annotations.variants_at(int(p))
            details.append("; ".join(
                f"{v.aa_ref}{v.position}{v.aa_alt} [{v.significance or 'n/a'}"
                + (f"; {v.drug}" if v.drug else "")
                + (f"; {v.condition[:40]}" if v.condition else "") + "]"
                for v in pool[:4]
            ))
        out["catalogue_detail"] = details
    sort_cols = [c for c in ("recapitulates_known", "is_hit", "n_resistance", "n_pathogenic")
                 if c in out.columns]
    if sort_cols:
        out = out.sort_values(sort_cols, ascending=False)
    return out.reset_index(drop=True)


# --------------------------------------------------------------------------------------
# optional LLM synthesis
# --------------------------------------------------------------------------------------

_SYSTEM_PROMPT = """You are assisting a molecular biologist interpreting a base-editor \
(BE) tiling screen. You will be given a machine-generated evidence pack: per-residue \
screen statistics, the actual nucleotide edits and the protein substitutions they \
produce, structural features computed from a 3D model, annotation overlaps, and an \
explicit list of caveats.

Rules:
- Ground every claim in the numbers provided. Cite the specific value you used.
- Never introduce facts that are not in the evidence pack. If the pack lacks something \
needed for a claim, say what is missing instead of guessing.
- Distinguish clearly between (a) edits whose signal is explained by loss of the gene \
product (nonsense, splice) and (b) edits that change one residue, since only the latter \
report on residue-level function.
- For missense hits, state whether the evidence favours destabilisation of the fold or \
disruption of a functional site, and say which numbers drive that call.
- Repeat the caveats that materially limit the interpretation; do not soften them.
- Write for an expert. Be concise and specific. No preamble."""


def build_llm_prompt(
    bundles: Sequence[Dict[str, object]],
    summary: Optional[Dict[str, object]] = None,
    question: Optional[str] = None,
    max_bundles: int = 40,
) -> Dict[str, str]:
    """Build the system + user prompt pair for LLM interpretation.

    Returned as plain strings so the pack can be inspected, logged, diffed, or sent to
    any model -- the pipeline never requires an API call.
    """
    payload = {
        "screen_summary": summary or {},
        "residues": list(bundles)[:max_bundles],
    }
    q = question or (
        "Summarise what this screen shows. Cover: (1) the overall picture, including "
        "whether hits look like unfolding or functional-site disruption; (2) the most "
        "informative individual residues and why; (3) any edits that recapitulate "
        "catalogued pathogenic or drug-resistance variants; (4) the main caveats and "
        "what experiment would resolve them."
    )
    user = (
        f"{q}\n\nEvidence pack (JSON):\n```json\n"
        + json.dumps(payload, indent=2, default=str)
        + "\n```"
    )
    return {"system": _SYSTEM_PROMPT, "user": user}


def llm_summarize(
    bundles: Sequence[Dict[str, object]],
    summary: Optional[Dict[str, object]] = None,
    question: Optional[str] = None,
    model: str = DEFAULT_LLM_MODEL,
    max_tokens: int = 16000,
    effort: str = "high",
    api_key: Optional[str] = None,
    max_bundles: int = 40,
) -> str:
    """Send the evidence pack to Claude for synthesis (optional; requires ``anthropic``).

    Install with ``pip install 'beacon-be[llm]'`` and authenticate with
    ``ant auth login`` or ``ANTHROPIC_API_KEY``. Everything else in BEACON runs
    without this.
    """
    try:
        import anthropic
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "LLM summarisation needs the 'anthropic' package: "
            "pip install 'beacon-be[llm]'"
        ) from exc

    prompt = build_llm_prompt(bundles, summary=summary, question=question,
                              max_bundles=max_bundles)
    client = anthropic.Anthropic(api_key=api_key) if api_key else anthropic.Anthropic()
    response = client.messages.create(
        model=model,
        max_tokens=max_tokens,
        system=prompt["system"],
        output_config={"effort": effort},
        messages=[{"role": "user", "content": prompt["user"]}],
    )
    if getattr(response, "stop_reason", None) == "refusal":
        details = getattr(response, "stop_details", None)
        cat = getattr(details, "category", None) if details else None
        return f"[model declined to answer{f' ({cat})' if cat else ''}]"
    return "\n".join(b.text for b in response.content if getattr(b, "type", "") == "text")
