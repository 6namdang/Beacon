"""Map a base-editor tiling library from mRNA/genome space onto protein annotations.

This is the Sub-aim 1.1 engine. Given a guide library, one or more editors, a
transcript model and a genome, it produces three linked tables:

``edits``
    one row per (guide, editor, individually edited base) with its single-edit
    protein consequence;
``guides``
    one row per (guide, editor) with the **allele-level** consequence of all
    bystander edits in the window resolved jointly;
``guide_residue``
    a weighted guide -> residue edge list, which is what lets screen readouts
    measured per guide be collapsed onto protein positions.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .editors import BaseEditor, get_editor, pam_matches
from .seqio import complement, revcomp
from .transcript import CONSEQUENCE_SEVERITY, Transcript, worst_consequence

__all__ = ["LibraryMapping", "load_library", "map_library", "CONTROL_CATEGORIES"]

CONTROL_CATEGORIES = ("non_targeting", "safe_harbor", "silent_control", "intron_control")

_COLUMN_SYNONYMS: Dict[str, Tuple[str, ...]] = {
    "guide_id": ("guide_id", "sgrna_id", "sgrna", "guide", "id", "name", "guide_name", "sgrna_name"),
    "sequence": ("sgrna_seq", "sgrna_sequence", "protospacer", "spacer", "sequence", "seq",
                 "guide_seq", "guide_sequence", "spacer_sequence"),
    "chrom": ("chrom", "chr", "chromosome", "contig", "seqname", "seqnames", "#chrom"),
    "start": ("start", "protospacer_start", "guide_start", "spacer_start", "chromstart", "pos"),
    "end": ("end", "protospacer_end", "guide_end", "spacer_end", "chromend", "stop"),
    "strand": ("strand", "guide_strand", "sgrna_strand", "spacer_strand"),
    "pam": ("pam", "pam_seq", "pam_sequence"),
    "category": ("category", "guide_type", "type", "control", "class", "guide_class"),
    "gene": ("gene", "gene_symbol", "symbol", "target_gene"),
}


_CONTROL_CATEGORIES = frozenset({
    "non_targeting", "non-targeting", "nontargeting", "control", "safe_harbor",
    "safe-harbour", "safe_harbour", "silent_control", "negative_control",
    # Positive controls in a tiling library are usually guides against a different,
    # essential gene (splice donors in pan-lethal genes, say). They are declared
    # controls with no target in the gene under study, not guides we failed to place.
    "positive_control", "positive-control", "essential_control", "lethal_control",
})


def _normalise_columns(df: pd.DataFrame) -> pd.DataFrame:
    lower = {c.lower().strip(): c for c in df.columns}
    rename: Dict[str, str] = {}
    for canon, options in _COLUMN_SYNONYMS.items():
        for opt in options:
            if opt in lower and lower[opt] not in rename:
                rename[lower[opt]] = canon
                break
    out = df.rename(columns=rename).copy()
    # drop duplicated canonical columns, keeping the first
    out = out.loc[:, ~out.columns.duplicated()]
    return out


def load_library(
    path: str,
    coord_base: int = 1,
    sep: Optional[str] = None,
) -> pd.DataFrame:
    """Read a guide library (CSV/TSV) and normalise its column names.

    Parameters
    ----------
    coord_base
        Set to ``0`` for BED-style half-open coordinates; they are converted to
        BEACON's 1-based inclusive convention.
    """
    if sep is None:
        sep = "\t" if str(path).endswith((".tsv", ".tsv.gz", ".txt", ".bed")) else ","
    df = pd.read_csv(path, sep=sep, comment="#", dtype=str, keep_default_na=False)
    df = _normalise_columns(df)

    if "guide_id" not in df.columns:
        if "sequence" in df.columns:
            df["guide_id"] = df["sequence"]
        else:
            df["guide_id"] = [f"guide_{i+1}" for i in range(len(df))]
    for col in ("start", "end"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    if coord_base == 0 and "start" in df.columns:
        df["start"] = df["start"] + 1
    for col in ("sequence", "pam"):
        if col in df.columns:
            df[col] = df[col].astype(str).str.upper().str.replace("U", "T", regex=False)
    if "strand" in df.columns:
        df["strand"] = df["strand"].astype(str).str.strip().replace(
            {"1": "+", "-1": "-", "plus": "+", "minus": "-", "fwd": "+", "rev": "-",
             "sense": "+", "antisense": "-", "": "."}
        )
    if df["guide_id"].duplicated().any():
        n = int(df["guide_id"].duplicated().sum())
        warnings.warn(f"{n} duplicate guide_id values in library; suffixing them", stacklevel=2)
        dup = df.groupby("guide_id").cumcount()
        df.loc[dup > 0, "guide_id"] = (
            df.loc[dup > 0, "guide_id"] + "_" + dup[dup > 0].astype(str)
        )
    return df.reset_index(drop=True)


# --------------------------------------------------------------------------------------
# coordinate helpers
# --------------------------------------------------------------------------------------


def _opt_int(value) -> Optional[int]:
    """Coerce a coordinate cell to ``int``, treating blanks/NA/NaN as missing.

    Library tables are read as strings so guide IDs are never mangled, which means an
    absent coordinate (e.g. a non-targeting control) arrives as ``""`` rather than NaN.
    """
    if value is None:
        return None
    if isinstance(value, float) and np.isnan(value):
        return None
    if isinstance(value, str):
        v = value.strip()
        if v == "" or v.upper() in ("NA", "N/A", "NAN", "NONE", "NULL", "."):
            return None
        try:
            return int(float(v))
        except ValueError:
            return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def proto_pos_to_genomic(start: int, end: int, strand: str, proto_pos: int) -> int:
    """Protospacer position (1-based, 5'->3' on the guide strand) -> genomic position."""
    return int(start + proto_pos - 1) if strand == "+" else int(end - proto_pos + 1)


def genomic_to_proto_pos(start: int, end: int, strand: str, pos: int) -> int:
    return int(pos - start + 1) if strand == "+" else int(end - pos + 1)


def fetch_protospacer(genome, contig: str, start: int, end: int, strand: str) -> str:
    seq = genome.fetch(contig, int(start), int(end))
    return seq if strand == "+" else revcomp(seq)


def locate_by_sequence(
    genome,
    contig: str,
    sequence: str,
    search_start: int,
    search_end: int,
) -> Optional[Tuple[int, int, str]]:
    """Find an exact protospacer match in a window; returns ``(start, end, strand)``."""
    if not sequence:
        return None
    hay = genome.fetch(contig, max(1, search_start), search_end)
    if not hay:
        return None
    offset = max(1, search_start)
    needle = sequence.upper()
    i = hay.find(needle)
    if i >= 0:
        if hay.find(needle, i + 1) >= 0:
            return None  # ambiguous
        s = offset + i
        return s, s + len(needle) - 1, "+"
    rc = revcomp(needle)
    j = hay.find(rc)
    if j >= 0:
        if hay.find(rc, j + 1) >= 0:
            return None
        s = offset + j
        return s, s + len(needle) - 1, "-"
    return None


def nearest_protein_pos(tx: Transcript, pos: int) -> Optional[int]:
    """Residue a (possibly non-coding) genomic position should be drawn at.

    The CDS includes the stop codon, so the last codon maps to a position one past the
    protein's last residue. Anchors are clamped to a real residue: a stop-codon edit is
    a ``stop_lost`` consequence, carried in the variant table, not a residue of its own.
    """
    n_residues = max(1, tx.protein_length)

    def clamp(p: Optional[int]) -> Optional[int]:
        return None if p is None else min(p, n_residues)

    direct = tx.genomic_to_protein(pos)
    if direct is not None:
        return clamp(direct)
    best: Optional[Tuple[int, int]] = None
    for s, e in tx.cds_intervals:
        for boundary in (s, e):
            d = abs(pos - boundary)
            if best is None or d < best[0]:
                best = (d, boundary)
    if best is None:
        return None
    return clamp(tx.genomic_to_protein(best[1]))


# --------------------------------------------------------------------------------------
# mapping result container
# --------------------------------------------------------------------------------------


@dataclass
class LibraryMapping:
    """Output of :func:`map_library`."""

    edits: pd.DataFrame
    guides: pd.DataFrame
    guide_residue: pd.DataFrame
    transcript: Transcript
    editors: List[BaseEditor]
    warnings: List[str]

    def summary(self) -> pd.DataFrame:
        """Per-editor counts of guides and consequence classes."""
        rows = []
        for ed in self.editors:
            g = self.guides[self.guides["editor"] == ed.name]
            e = self.edits[self.edits["editor"] == ed.name]
            row = {
                "editor": ed.name,
                "kind": ed.kind,
                "window": f"{ed.window[0]}-{ed.window[1]}",
                "guides": len(g),
                "guides_with_edit": int((g["n_editable"] > 0).sum()) if len(g) else 0,
                "guides_with_bystander": int((g["n_editable"] > 1).sum()) if len(g) else 0,
                "edits": len(e),
                "residues_hit": int(e["protein_pos"].notna().sum() and e["protein_pos"].nunique()),
            }
            for term in ("missense_variant", "stop_gained", "synonymous_variant",
                         "splice_donor_variant", "splice_acceptor_variant",
                         "splice_region_variant", "intron_variant", "start_lost"):
                row[term] = int((g["allele_consequence"] == term).sum()) if len(g) else 0
            rows.append(row)
        return pd.DataFrame(rows)

    def write(self, outdir: str, prefix: str = "") -> Dict[str, str]:
        import os

        os.makedirs(outdir, exist_ok=True)
        paths = {}
        for name, df in (
            ("edits", self.edits),
            ("guides", self.guides),
            ("guide_residue", self.guide_residue),
        ):
            p = os.path.join(outdir, f"{prefix}{name}.csv")
            df.to_csv(p, index=False)
            paths[name] = p
        return paths


# --------------------------------------------------------------------------------------
# the mapper
# --------------------------------------------------------------------------------------


def map_library(
    library: pd.DataFrame,
    editors: Sequence[BaseEditor] | Sequence[str],
    transcript: Transcript,
    genome,
    locate_missing: bool = True,
    locate_flank: int = 2000,
    check_pam: bool = True,
    protospacer_len: int = 20,
) -> LibraryMapping:
    """Map every guide x editor combination onto protein-level consequences."""
    eds: List[BaseEditor] = [e if isinstance(e, BaseEditor) else get_editor(e) for e in editors]
    tx = transcript
    msgs: List[str] = []

    lib = library.copy()
    has_coords = {"chrom", "start", "strand"}.issubset(lib.columns)
    if not has_coords and "sequence" not in lib.columns:
        raise ValueError(
            "library needs either genomic coordinates (chrom/start[/end]/strand) "
            "or a protospacer sequence column"
        )

    span_lo, span_hi = tx.span
    search_lo, search_hi = span_lo - locate_flank, span_hi + locate_flank

    # ---- resolve coordinates for every guide ---------------------------------
    resolved: List[Dict[str, object]] = []
    n_located = 0
    n_declared_controls = 0
    n_unplaced = 0
    for row in lib.to_dict("records"):
        gid = str(row["guide_id"])
        seq = str(row.get("sequence", "") or "")
        contig = str(row.get("chrom", "") or tx.contig)
        contig = contig[3:] if contig.lower().startswith("chr") else contig
        strand = str(row.get("strand", ".") or ".")
        start = row.get("start")
        end = row.get("end")

        start = _opt_int(start)
        end = _opt_int(end)
        if start is not None and end is None:
            end = start + (len(seq) if seq else protospacer_len) - 1

        placed = start is not None and end is not None and strand in ("+", "-")
        if not placed and locate_missing and seq:
            hit = locate_by_sequence(genome, tx.contig, seq, search_lo, search_hi)
            if hit:
                start, end, strand = hit
                contig = tx.contig
                placed = True
                n_located += 1
        if not placed:
            # A guide the library itself declares as a control is *meant* to have no
            # genomic target, so it is not an unplaced-guide problem to report.
            if str(row.get("category", "")).strip().lower() in _CONTROL_CATEGORIES:
                n_declared_controls += 1
            else:
                n_unplaced += 1
        resolved.append(
            {**row, "guide_id": gid, "chrom": contig, "start": start, "end": end,
             "strand": strand, "sequence": seq, "_placed": placed}
        )
    if n_located:
        msgs.append(f"located {n_located} guides by protospacer sequence alignment")
    if n_declared_controls:
        msgs.append(f"{n_declared_controls} control guides carry no genomic target, as expected")
    if n_unplaced:
        msgs.append(
            f"{n_unplaced} targeting guides could not be placed on {tx.contig} and are "
            "treated as non-targeting; check the library's coordinates or protospacer "
            "sequences against this genome build"
        )

    # ---- enumerate edits ------------------------------------------------------
    edit_rows: List[Dict[str, object]] = []
    guide_rows: List[Dict[str, object]] = []
    edge_rows: List[Dict[str, object]] = []
    n_seq_mismatch = 0

    for row in resolved:
        gid = str(row["guide_id"])
        placed = bool(row["_placed"])
        contig, start, end, strand = row["chrom"], row["start"], row["end"], row["strand"]
        declared_seq = str(row.get("sequence") or "")
        declared_cat = str(row.get("category") or "").strip().lower() or None

        genomic_seq = ""
        seq_match: Optional[bool] = None
        if placed:
            genomic_seq = fetch_protospacer(genome, str(contig), int(start), int(end), str(strand))
            if declared_seq:
                seq_match = genomic_seq == declared_seq
                if not seq_match:
                    n_seq_mismatch += 1
        protospacer = genomic_seq or declared_seq

        pam_obs = str(row.get("pam") or "")
        if placed and not pam_obs:
            if strand == "+":
                pam_obs = genome.fetch(str(contig), int(end) + 1, int(end) + 3)
            else:
                pam_obs = revcomp(genome.fetch(str(contig), int(start) - 3, int(start) - 1))

        for ed in eds:
            pam_ok = True
            if check_pam and pam_obs:
                pam_ok = pam_matches(ed.pam, pam_obs[: len(ed.pam)])

            positions = ed.editable_positions(protospacer) if (placed and pam_ok) else []
            edits_genomic: List[Tuple[int, str, str]] = []
            per_pos: List[Tuple[int, int, float, str, str]] = []
            for p in positions:
                gpos = proto_pos_to_genomic(int(start), int(end), str(strand), p)
                if str(strand) == "+":
                    g_ref, g_alt = ed.base_from, ed.base_to
                else:
                    g_ref, g_alt = complement(ed.base_from), complement(ed.base_to)
                edits_genomic.append((gpos, g_ref, g_alt))
                per_pos.append((p, gpos, ed.position_weight(p), g_ref, g_alt))

            single_terms: List[str] = []
            protein_positions_single: List[int] = []
            for (p, gpos, weight, g_ref, g_alt) in per_pos:
                cons = tx.call_edit(genome, gpos, g_ref, g_alt)
                single_terms.append(cons.consequence)
                anchor = nearest_protein_pos(tx, gpos)
                edit_rows.append(
                    {
                        "guide_id": gid,
                        "editor": ed.name,
                        "editor_kind": ed.kind,
                        "proto_pos": p,
                        "position_weight": round(weight, 4),
                        "chrom": contig,
                        "pos": gpos,
                        "ref": g_ref,
                        "alt": g_alt,
                        "guide_strand": strand,
                        "transcript_id": tx.transcript_id,
                        "gene": tx.gene,
                        "consequence": cons.consequence,
                        "region": cons.region,
                        "cds_pos": cons.cds_pos,
                        "protein_pos": cons.protein_pos,
                        "anchor_protein_pos": anchor,
                        "aa_ref": cons.aa_ref,
                        "aa_alt": cons.aa_alt,
                        "codon_ref": cons.codon_ref,
                        "codon_alt": cons.codon_alt,
                        "exon_index": cons.exon_index,
                        "intron_index": cons.intron_index,
                        "splice_site": cons.splice_site,
                        "splice_offset": cons.splice_offset,
                        "hgvs_c": cons.hgvs_c,
                        "hgvs_p": cons.hgvs_p,
                    }
                )
                if cons.protein_pos is not None:
                    protein_positions_single.append(cons.protein_pos)
                # guide -> residue edge (anchored, so splice edits still land on the protein)
                if anchor is not None and cons.consequence != "no_edit":
                    edge_rows.append(
                        {
                            "guide_id": gid,
                            "editor": ed.name,
                            "protein_pos": anchor,
                            "is_coding": cons.protein_pos is not None,
                            "consequence": cons.consequence,
                            "aa_ref": cons.aa_ref,
                            "aa_alt": cons.aa_alt,
                            "weight": round(weight, 4),
                            "proto_pos": p,
                        }
                    )

            allele = tx.call_allele(genome, edits_genomic) if edits_genomic else None
            category = declared_cat
            if category is None:
                if not placed:
                    category = "non_targeting"
                elif not edits_genomic:
                    category = "no_edit"
                elif allele is not None and allele.consequence in (
                    "synonymous_variant", "intron_variant", "5_prime_utr_variant",
                    "3_prime_utr_variant",
                ):
                    category = "silent_control"
                else:
                    category = "targeting"

            guide_rows.append(
                {
                    "guide_id": gid,
                    "editor": ed.name,
                    "editor_kind": ed.kind,
                    "chrom": contig,
                    "start": start,
                    "end": end,
                    "strand": strand,
                    "protospacer": protospacer,
                    "pam": pam_obs[: len(ed.pam)] if pam_obs else "",
                    "pam_ok": pam_ok,
                    "placed": placed,
                    "seq_match": seq_match,
                    "category": category,
                    "transcript_id": tx.transcript_id,
                    "gene": tx.gene,
                    "n_editable": len(positions),
                    "editable_proto_pos": ",".join(str(p) for p in positions),
                    "has_bystander": len(positions) > 1,
                    "allele_consequence": allele.consequence if allele else "no_edit",
                    "allele_protein_changes": ";".join(allele.protein_changes) if allele else "",
                    "allele_hgvs_p": (allele.hgvs_p or "") if allele else "",
                    "n_aa_changed": allele.n_aa_changed if allele else 0,
                    "worst_single_consequence": worst_consequence(single_terms),
                    "protein_positions": ";".join(
                        str(p) for p in sorted(set(protein_positions_single))
                    ),
                    "min_protein_pos": min(protein_positions_single) if protein_positions_single else None,
                    "max_protein_pos": max(protein_positions_single) if protein_positions_single else None,
                }
            )

    if n_seq_mismatch:
        msgs.append(
            f"{n_seq_mismatch} guide/editor rows had a protospacer that disagrees with the "
            "reference at the stated coordinates; the genomic sequence was used "
            "(check coordinate base and strand conventions)"
        )

    edits_df = pd.DataFrame(edit_rows)
    guides_df = pd.DataFrame(guide_rows)
    edges_df = pd.DataFrame(edge_rows)

    if not edges_df.empty:
        # normalise edge weights within guide x editor so each guide contributes once
        denom = edges_df.groupby(["guide_id", "editor"])["weight"].transform("sum")
        edges_df["weight_norm"] = np.where(denom > 0, edges_df["weight"] / denom, 0.0)
        edges_df["consequence_severity"] = edges_df["consequence"].map(
            lambda c: CONSEQUENCE_SEVERITY.get(c, 0)
        )

    return LibraryMapping(
        edits=edits_df,
        guides=guides_df,
        guide_residue=edges_df,
        transcript=tx,
        editors=eds,
        warnings=msgs,
    )
