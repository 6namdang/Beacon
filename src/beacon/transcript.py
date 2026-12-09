"""Transcript model: genomic <-> CDS <-> protein coordinate mapping and consequence calling.

This module is the backbone of Sub-aim 1.1 (mRNA-level library -> protein-level
annotation). Everything is 1-based inclusive in genomic space; CDS and protein
positions are 1-based with ``c.1`` = first base of the start codon.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from .seqio import AA1_TO_3, CODON_TABLE, complement, read_gtf, revcomp, translate

__all__ = [
    "Exon",
    "Transcript",
    "Consequence",
    "AlleleConsequence",
    "CONSEQUENCE_SEVERITY",
    "worst_consequence",
    "transcripts_from_gtf",
]

# VEP-like severity ordering restricted to single-nucleotide substitutions.
CONSEQUENCE_SEVERITY: Dict[str, int] = {
    "splice_donor_variant": 100,
    "splice_acceptor_variant": 95,
    "stop_gained": 90,
    "start_lost": 85,
    "stop_lost": 80,
    "missense_variant": 60,
    "splice_region_variant": 40,
    "synonymous_variant": 30,
    "5_prime_utr_variant": 20,
    "3_prime_utr_variant": 18,
    "intron_variant": 10,
    "upstream_gene_variant": 5,
    "downstream_gene_variant": 4,
    "intergenic_variant": 0,
    "no_edit": -1,
}

#: Consequence classes conventionally treated as loss-of-function by BE screens.
LOF_CONSEQUENCES = frozenset(
    {"stop_gained", "splice_donor_variant", "splice_acceptor_variant", "start_lost"}
)


def worst_consequence(consequences: Iterable[str]) -> str:
    """Return the most severe consequence term from an iterable."""
    terms = [c for c in consequences if c]
    if not terms:
        return "no_edit"
    return max(terms, key=lambda c: CONSEQUENCE_SEVERITY.get(c, 0))


@dataclass(frozen=True)
class Exon:
    start: int
    end: int

    @property
    def length(self) -> int:
        return self.end - self.start + 1


@dataclass
class Consequence:
    """Consequence of a single-nucleotide edit on one transcript."""

    consequence: str
    region: str = "unknown"            # cds | utr5 | utr3 | intron | outside
    cds_pos: Optional[int] = None
    protein_pos: Optional[int] = None
    aa_ref: Optional[str] = None
    aa_alt: Optional[str] = None
    codon_ref: Optional[str] = None
    codon_alt: Optional[str] = None
    codon_offset: Optional[int] = None  # 0,1,2 position within codon
    splice_site: Optional[str] = None   # donor | acceptor | None
    splice_offset: Optional[int] = None  # distance into the intron (1 = +1/-1 position)
    exon_index: Optional[int] = None     # 1-based, transcript order
    intron_index: Optional[int] = None
    hgvs_c: Optional[str] = None
    hgvs_p: Optional[str] = None
    strand_ref: Optional[str] = None     # ref base on the transcript strand
    strand_alt: Optional[str] = None

    @property
    def is_lof(self) -> bool:
        return self.consequence in LOF_CONSEQUENCES

    def as_dict(self) -> Dict[str, object]:
        return dict(self.__dict__)


@dataclass
class AlleleConsequence:
    """Consequence of a *set* of co-occurring edits (e.g. bystander edits in one window)."""

    consequence: str
    protein_changes: List[str] = field(default_factory=list)   # e.g. ["K41R", "D43G"]
    protein_positions: List[int] = field(default_factory=list)
    per_edit: List[Consequence] = field(default_factory=list)
    hgvs_p: Optional[str] = None
    n_aa_changed: int = 0
    n_edits: int = 0


def _cmpl(base: str) -> str:
    return complement(base)


class Transcript:
    """A single protein-coding transcript with full coordinate machinery."""

    def __init__(
        self,
        transcript_id: str,
        contig: str,
        strand: str,
        exons: Sequence[Exon],
        cds_start: Optional[int] = None,
        cds_end: Optional[int] = None,
        gene: Optional[str] = None,
        gene_id: Optional[str] = None,
        protein_id: Optional[str] = None,
    ):
        if strand not in ("+", "-"):
            raise ValueError(f"strand must be '+' or '-', got {strand!r}")
        if not exons:
            raise ValueError("transcript needs at least one exon")
        self.transcript_id = transcript_id
        self.contig = contig[3:] if contig.lower().startswith("chr") else contig
        self.strand = strand
        self.gene = gene
        self.gene_id = gene_id
        self.protein_id = protein_id
        self.exons: List[Exon] = sorted(exons, key=lambda e: e.start)
        self.cds_start = cds_start
        self.cds_end = cds_end
        self._cds_seq_cache: Optional[str] = None
        self._protein_cache: Optional[str] = None

    # ------------------------------------------------------------------ geometry
    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return (
            f"Transcript({self.transcript_id}, gene={self.gene}, {self.contig}:"
            f"{self.span[0]}-{self.span[1]}{self.strand}, {len(self.exons)} exons, "
            f"{self.cds_length} cds nt)"
        )

    @property
    def span(self) -> Tuple[int, int]:
        return self.exons[0].start, self.exons[-1].end

    @property
    def is_coding(self) -> bool:
        return self.cds_start is not None and self.cds_end is not None

    @property
    def introns(self) -> List[Tuple[int, int]]:
        """Genomic intron intervals, ascending."""
        out = []
        for a, b in zip(self.exons, self.exons[1:]):
            if b.start > a.end + 1:
                out.append((a.end + 1, b.start - 1))
        return out

    @property
    def exons_tx_order(self) -> List[Exon]:
        return self.exons if self.strand == "+" else list(reversed(self.exons))

    @property
    def cds_intervals(self) -> List[Tuple[int, int]]:
        """CDS pieces in *transcript* order (descending genomic for minus strand)."""
        if not self.is_coding:
            return []
        lo, hi = self.cds_start, self.cds_end
        pieces = []
        for ex in self.exons:
            s, e = max(ex.start, lo), min(ex.end, hi)
            if s <= e:
                pieces.append((s, e))
        pieces.sort()
        return pieces if self.strand == "+" else list(reversed(pieces))

    @property
    def cds_length(self) -> int:
        return sum(e - s + 1 for s, e in self.cds_intervals)

    @property
    def protein_length(self) -> int:
        """Residue count excluding the terminal stop codon."""
        n = self.cds_length // 3
        return max(0, n - 1) if self.has_terminal_stop() else n

    # --------------------------------------------------------------- coordinates
    def genomic_to_cds(self, pos: int) -> Optional[int]:
        """Genomic position -> 1-based CDS position, or ``None`` if not in the CDS."""
        acc = 0
        for s, e in self.cds_intervals:
            if s <= pos <= e:
                return acc + (pos - s + 1 if self.strand == "+" else e - pos + 1)
            acc += e - s + 1
        return None

    def cds_to_genomic(self, cds_pos: int) -> Optional[int]:
        """1-based CDS position -> genomic position."""
        if cds_pos < 1:
            return None
        acc = 0
        for s, e in self.cds_intervals:
            n = e - s + 1
            if cds_pos <= acc + n:
                off = cds_pos - acc - 1
                return s + off if self.strand == "+" else e - off
            acc += n
        return None

    def genomic_to_protein(self, pos: int) -> Optional[int]:
        """The 1-based residue number whose codon contains ``pos``, or None if ``pos``
        is not in the CDS (UTR, intron, or off the transcript)."""
        cds = self.genomic_to_cds(pos)
        return None if cds is None else (cds - 1) // 3 + 1

    def protein_to_genomic(self, protein_pos: int) -> List[int]:
        """The (up to 3) genomic positions of a residue's codon, in transcript order."""
        out = []
        for i in range(3):
            g = self.cds_to_genomic((protein_pos - 1) * 3 + 1 + i)
            if g is not None:
                out.append(g)
        return out

    def exon_index_of(self, pos: int) -> Optional[int]:
        for i, ex in enumerate(self.exons_tx_order, start=1):
            if ex.start <= pos <= ex.end:
                return i
        return None

    # ----------------------------------------------------------------- sequences
    def cds_sequence(self, genome) -> str:
        if self._cds_seq_cache is None:
            chunks = []
            for s, e in self.cds_intervals:
                piece = genome.fetch(self.contig, s, e)
                chunks.append(piece if self.strand == "+" else revcomp(piece))
            self._cds_seq_cache = "".join(chunks).upper()
        return self._cds_seq_cache

    def protein_sequence(self, genome) -> str:
        if self._protein_cache is None:
            aa = translate(self.cds_sequence(genome))
            self._protein_cache = aa[:-1] if aa.endswith("*") else aa
        return self._protein_cache

    def has_terminal_stop(self) -> bool:
        if self._cds_seq_cache is None:
            return True  # assumed; GTF CDS normally includes the stop codon
        seq = self._cds_seq_cache
        return len(seq) >= 3 and CODON_TABLE.get(seq[-3:], "X") == "*"

    def codon_at(self, genome, protein_pos: int) -> Optional[str]:
        seq = self.cds_sequence(genome)
        i = (protein_pos - 1) * 3
        return seq[i:i + 3] if i + 3 <= len(seq) else None

    def clear_cache(self) -> None:
        self._cds_seq_cache = None
        self._protein_cache = None

    # ------------------------------------------------------------- splice sites
    def splice_context(self, pos: int) -> Tuple[Optional[str], Optional[int], Optional[int]]:
        """Classify an intronic position.

        Returns ``(site, offset, intron_index)`` where ``site`` is ``"donor"`` or
        ``"acceptor"``, ``offset`` is 1 for the +1/-1 base, and ``intron_index`` is
        1-based in transcript order.
        """
        introns = self.introns
        if not introns:
            return None, None, None
        order = introns if self.strand == "+" else list(reversed(introns))
        for idx, (istart, iend) in enumerate(order, start=1):
            if not (istart <= pos <= iend):
                continue
            if self.strand == "+":
                donor_off = pos - istart + 1
                acceptor_off = iend - pos + 1
            else:
                donor_off = iend - pos + 1
                acceptor_off = pos - istart + 1
            if donor_off <= acceptor_off:
                return "donor", donor_off, idx
            return "acceptor", acceptor_off, idx
        return None, None, None

    def exonic_splice_distance(self, pos: int) -> Optional[int]:
        """Distance (nt) from an exonic position to the nearest intron-abutting boundary."""
        introns = self.introns
        if not introns:
            return None
        bounds: List[int] = []
        for istart, iend in introns:
            bounds.extend((istart - 1, iend + 1))  # last exonic base before / first after
        hits = [abs(pos - b) + 1 for b in bounds]
        return min(hits) if hits else None

    # --------------------------------------------------------- consequence call
    def call_edit(self, genome, pos: int, ref: str, alt: str) -> Consequence:
        """Consequence of a single substitution given on the **genomic plus strand**."""
        ref, alt = ref.upper(), alt.upper()
        if ref == alt:
            return Consequence(consequence="no_edit", region="unknown")

        lo, hi = self.span
        if not (lo <= pos <= hi):
            if self.strand == "+":
                term = "upstream_gene_variant" if pos < lo else "downstream_gene_variant"
            else:
                term = "downstream_gene_variant" if pos < lo else "upstream_gene_variant"
            return Consequence(consequence=term, region="outside")

        s_ref = ref if self.strand == "+" else _cmpl(ref)
        s_alt = alt if self.strand == "+" else _cmpl(alt)

        in_exon = self.exon_index_of(pos)
        if in_exon is None:
            site, off, intron_idx = self.splice_context(pos)
            if site == "donor" and off is not None and off <= 2:
                term = "splice_donor_variant"
            elif site == "acceptor" and off is not None and off <= 2:
                term = "splice_acceptor_variant"
            elif off is not None and off <= 8:
                term = "splice_region_variant"
            else:
                term = "intron_variant"
            return Consequence(
                consequence=term,
                region="intron",
                splice_site=site,
                splice_offset=off,
                intron_index=intron_idx,
                hgvs_c=self._hgvs_c_intronic(pos, s_ref, s_alt),
                strand_ref=s_ref,
                strand_alt=s_alt,
            )

        cds_pos = self.genomic_to_cds(pos)
        exon_dist = self.exonic_splice_distance(pos)
        near_junction = exon_dist is not None and exon_dist <= 3

        if cds_pos is None:
            # exonic but non-coding: 5' or 3' UTR
            if not self.is_coding:
                term = "intron_variant"
            else:
                if self.strand == "+":
                    utr5 = pos < self.cds_start
                else:
                    utr5 = pos > self.cds_end
                term = "5_prime_utr_variant" if utr5 else "3_prime_utr_variant"
            if near_junction:
                term = worst_consequence([term, "splice_region_variant"])
            return Consequence(
                consequence=term,
                region="utr5" if term.startswith("5") else ("utr3" if term.startswith("3") else "intron"),
                exon_index=in_exon,
                strand_ref=s_ref,
                strand_alt=s_alt,
            )

        cds_seq = self.cds_sequence(genome)
        codon_idx = (cds_pos - 1) // 3
        codon_off = (cds_pos - 1) % 3
        codon_ref = cds_seq[codon_idx * 3: codon_idx * 3 + 3]
        if len(codon_ref) < 3:
            return Consequence(
                consequence="synonymous_variant",
                region="cds",
                cds_pos=cds_pos,
                exon_index=in_exon,
                strand_ref=s_ref,
                strand_alt=s_alt,
            )

        observed = codon_ref[codon_off]
        codon_alt = codon_ref[:codon_off] + s_alt + codon_ref[codon_off + 1:]
        aa_ref = CODON_TABLE.get(codon_ref, "X")
        aa_alt = CODON_TABLE.get(codon_alt, "X")
        protein_pos = codon_idx + 1

        if aa_ref == aa_alt:
            term = "synonymous_variant"
        elif aa_alt == "*":
            term = "stop_gained"
        elif aa_ref == "*":
            term = "stop_lost"
        elif protein_pos == 1:
            term = "start_lost"
        else:
            term = "missense_variant"

        cons = Consequence(
            consequence=worst_consequence([term, "splice_region_variant"]) if near_junction and term == "synonymous_variant" else term,
            region="cds",
            cds_pos=cds_pos,
            protein_pos=protein_pos,
            aa_ref=aa_ref,
            aa_alt=aa_alt,
            codon_ref=codon_ref,
            codon_alt=codon_alt,
            codon_offset=codon_off,
            exon_index=in_exon,
            splice_site="exonic_near_junction" if near_junction else None,
            splice_offset=exon_dist if near_junction else None,
            hgvs_c=f"c.{cds_pos}{s_ref}>{s_alt}",
            hgvs_p=_hgvs_p(aa_ref, protein_pos, aa_alt),
            strand_ref=s_ref,
            strand_alt=s_alt,
        )
        if observed != s_ref:
            # reference mismatch: surface it rather than silently mis-calling
            cons.hgvs_c = (cons.hgvs_c or "") + f" [ref_mismatch:{observed}]"
        return cons

    def _hgvs_c_intronic(self, pos: int, s_ref: str, s_alt: str) -> Optional[str]:
        """``c.{n}+{k}`` / ``c.{n}-{k}`` style numbering for intronic positions."""
        if not self.is_coding:
            return None
        best: Optional[Tuple[int, str]] = None
        for s, e in self.cds_intervals:
            for boundary in (s, e):
                d = abs(pos - boundary)
                if best is None or d < best[0]:
                    cds_at = self.genomic_to_cds(boundary)
                    if cds_at is None:
                        continue
                    downstream = (pos > boundary) if self.strand == "+" else (pos < boundary)
                    sign = "+" if downstream else "-"
                    best = (d, f"c.{cds_at}{sign}{d}{s_ref}>{s_alt}")
        return best[1] if best else None

    # ------------------------------------------------------------ allele (set of edits)
    def call_allele(self, genome, edits: Sequence[Tuple[int, str, str]]) -> AlleleConsequence:
        """Consequence of several co-occurring substitutions (bystander window allele).

        ``edits`` is a sequence of ``(genomic_pos, ref, alt)`` on the plus strand.
        Edits in the same codon are resolved jointly, which single-edit calling cannot do.
        """
        per_edit = [self.call_edit(genome, p, r, a) for p, r, a in edits]
        cds_seq = self.cds_sequence(genome)
        mutable = list(cds_seq)
        touched_codons = set()
        for (pos, ref, alt), cons in zip(edits, per_edit):
            if cons.region != "cds" or cons.cds_pos is None:
                continue
            s_alt = alt.upper() if self.strand == "+" else _cmpl(alt.upper())
            idx = cons.cds_pos - 1
            if 0 <= idx < len(mutable):
                mutable[idx] = s_alt
                touched_codons.add(idx // 3)

        changes: List[str] = []
        positions: List[int] = []
        terms = [c.consequence for c in per_edit]
        for codon_idx in sorted(touched_codons):
            ref_codon = cds_seq[codon_idx * 3: codon_idx * 3 + 3]
            alt_codon = "".join(mutable[codon_idx * 3: codon_idx * 3 + 3])
            if len(ref_codon) < 3 or len(alt_codon) < 3:
                continue
            aa_ref = CODON_TABLE.get(ref_codon, "X")
            aa_alt = CODON_TABLE.get(alt_codon, "X")
            protein_pos = codon_idx + 1
            if aa_ref == aa_alt:
                terms.append("synonymous_variant")
                continue
            changes.append(f"{aa_ref}{protein_pos}{aa_alt}")
            positions.append(protein_pos)
            if aa_alt == "*":
                terms.append("stop_gained")
            elif aa_ref == "*":
                terms.append("stop_lost")
            elif protein_pos == 1:
                terms.append("start_lost")
            else:
                terms.append("missense_variant")

        hgvs_p = None
        if changes:
            parts = []
            for ch in changes:
                aa_ref, rest = ch[0], ch[1:]
                pos_str = "".join(c for c in rest if c.isdigit())
                aa_alt = rest[len(pos_str):]
                parts.append(f"{AA1_TO_3.get(aa_ref, 'Xaa')}{pos_str}{AA1_TO_3.get(aa_alt, 'Xaa')}")
            hgvs_p = f"p.[{';'.join(parts)}]" if len(parts) > 1 else f"p.{parts[0]}"

        return AlleleConsequence(
            consequence=worst_consequence(terms),
            protein_changes=changes,
            protein_positions=positions,
            per_edit=per_edit,
            hgvs_p=hgvs_p,
            n_aa_changed=len(changes),
            n_edits=len(edits),
        )


def _hgvs_p(aa_ref: str, pos: int, aa_alt: str) -> str:
    if aa_ref == aa_alt:
        return f"p.{AA1_TO_3.get(aa_ref, 'Xaa')}{pos}="
    return f"p.{AA1_TO_3.get(aa_ref, 'Xaa')}{pos}{AA1_TO_3.get(aa_alt, 'Xaa')}"


# --------------------------------------------------------------------------------------
# Building transcripts from GTF
# --------------------------------------------------------------------------------------


def transcripts_from_gtf(
    path: str,
    transcript_ids: Optional[Iterable[str]] = None,
    gene_names: Optional[Iterable[str]] = None,
) -> Dict[str, Transcript]:
    """Load transcripts (exons + CDS bounds) from a GTF/GFF file."""
    by_tx: Dict[str, Dict[str, object]] = {}
    for rec in read_gtf(
        path,
        features=("exon", "CDS", "start_codon", "stop_codon"),
        transcript_ids=transcript_ids,
        gene_names=gene_names,
    ):
        tid = rec.attrs.get("transcript_id") or rec.attrs.get("Parent") or ""
        if not tid:
            continue
        slot = by_tx.setdefault(
            tid,
            {
                "contig": rec.contig,
                "strand": rec.strand,
                "gene": rec.attrs.get("gene_name") or rec.attrs.get("gene"),
                "gene_id": rec.attrs.get("gene_id"),
                "protein_id": rec.attrs.get("protein_id"),
                "exons": [],
                "cds": [],
            },
        )
        if rec.attrs.get("protein_id") and not slot.get("protein_id"):
            slot["protein_id"] = rec.attrs["protein_id"]
        feat = rec.feature.lower()
        if feat == "exon":
            slot["exons"].append(Exon(rec.start, rec.end))  # type: ignore[union-attr]
        elif feat in ("cds", "start_codon", "stop_codon"):
            slot["cds"].append((rec.start, rec.end))  # type: ignore[union-attr]

    out: Dict[str, Transcript] = {}
    for tid, slot in by_tx.items():
        exons = slot["exons"] or [Exon(s, e) for s, e in slot["cds"]]  # type: ignore[union-attr]
        if not exons:
            continue
        cds = slot["cds"]  # type: ignore[assignment]
        cds_start = min(s for s, _ in cds) if cds else None
        cds_end = max(e for _, e in cds) if cds else None
        out[tid] = Transcript(
            transcript_id=tid,
            contig=str(slot["contig"]),
            strand=str(slot["strand"]),
            exons=exons,  # type: ignore[arg-type]
            cds_start=cds_start,
            cds_end=cds_end,
            gene=slot["gene"],  # type: ignore[arg-type]
            gene_id=slot["gene_id"],  # type: ignore[arg-type]
            protein_id=slot["protein_id"],  # type: ignore[arg-type]
        )
    return out
