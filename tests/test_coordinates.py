"""Coordinate mapping, consequence calling and splice-site orientation.

These are the tests that matter most: every downstream number in BEACON is anchored to
a genomic -> CDS -> protein mapping, and a sign error on the minus strand would be
invisible in the final report but wrong everywhere.
"""

from __future__ import annotations

import pytest

from beacon.seqio import InMemoryGenome, revcomp, translate
from beacon.transcript import (
    CONSEQUENCE_SEVERITY, Exon, Transcript, worst_consequence,
)


# A two-exon gene on each strand, sharing the same CDS so the two must agree.
#   CDS: ATG AAA CCC GGG TTT TGC CAT TAA   (M K P G F C H *)
CDS = "ATGAAACCCGGGTTTTGCCATTAA"
PROTEIN = "MKPGFCH"
INTRON = "GT" + "ACGTACGTAC" * 4 + "AG"      # 44 nt, canonical donor/acceptor


def _plus_strand():
    """Exon 1 holds the first 12 CDS bases, exon 2 the rest; plus strand."""
    pad = "CCCC" * 10                                  # 40 nt
    utr5, utr3 = "AAGCTTAAGC", "TTTTGCAATT"
    left, right = CDS[:12], CDS[12:]
    contig = pad + utr5 + left + INTRON + right + utr3 + pad
    off = len(pad)
    e1_start = off + len(utr5) + 1                     # 1-based, first CDS base
    e1_end = e1_start + len(left) - 1
    i_end = e1_end + len(INTRON)
    e2_start = i_end + 1
    e2_end = e2_start + len(right) - 1
    tx = Transcript(
        "T+", "chr1", "+",
        [Exon(e1_start - len(utr5), e1_end), Exon(e2_start, e2_end + len(utr3))],
        cds_start=e1_start, cds_end=e2_end, gene="G",
    )
    return InMemoryGenome({"chr1": contig}), tx, (e1_start, e1_end, e2_start, e2_end)


def _minus_strand():
    """The same transcript read on the minus strand, so the CDS is reverse-complemented."""
    pad = "CCCC" * 10
    utr5, utr3 = "AAGCTTAAGC", "TTTTGCAATT"
    g = revcomp(CDS)
    # on the plus strand the transcript's 3' end comes first
    right, left = g[:12], g[12:]
    contig = (pad + revcomp(utr3) + right + revcomp(INTRON) + left
              + revcomp(utr5) + pad)
    off = len(pad)
    e1_start = off + len(utr3) + 1
    e1_end = e1_start + len(right) - 1
    i_end = e1_end + len(INTRON)
    e2_start = i_end + 1
    e2_end = e2_start + len(left) - 1
    tx = Transcript(
        "T-", "chr1", "-",
        [Exon(e1_start - len(utr3), e1_end), Exon(e2_start, e2_end + len(utr5))],
        cds_start=e1_start, cds_end=e2_end, gene="G",
    )
    return InMemoryGenome({"chr1": contig}), tx, (e1_start, e1_end, e2_start, e2_end)


@pytest.fixture(params=["+", "-"])
def tx_fixture(request):
    return _plus_strand() if request.param == "+" else _minus_strand()


# --------------------------------------------------------------------------------------
# sequence and translation
# --------------------------------------------------------------------------------------


def test_cds_and_protein_round_trip(tx_fixture):
    genome, tx, _ = tx_fixture
    assert tx.cds_sequence(genome) == CDS
    assert tx.protein_sequence(genome).rstrip("*") == PROTEIN
    assert translate(CDS).rstrip("*") == PROTEIN


def test_cds_length_is_exon_sum(tx_fixture):
    genome, tx, _ = tx_fixture
    assert tx.cds_length == len(CDS)
    assert sum(e - s + 1 for s, e in tx.cds_intervals) == len(CDS)


def test_genomic_cds_protein_round_trip_every_base(tx_fixture):
    """Every CDS position must map to genomic coordinates and back, in both directions."""
    genome, tx, _ = tx_fixture
    for cds_pos in range(1, tx.cds_length + 1):
        g = tx.cds_to_genomic(cds_pos)
        assert g is not None, f"cds {cds_pos} has no genomic position"
        assert tx.genomic_to_cds(g) == cds_pos, f"round trip broke at cds {cds_pos}"


def test_protein_position_maps_to_its_own_codon(tx_fixture):
    """protein_to_genomic returns codon positions in *transcript* order.

    On the minus strand that means descending genomic coordinates, so reading the codon
    means complementing each base in the order given -- not reverse-complementing the
    joined string, which would reverse it a second time.
    """
    genome, tx, _ = tx_fixture
    comp = {"A": "T", "C": "G", "G": "C", "T": "A", "N": "N"}
    for aa_pos in range(1, len(PROTEIN) + 1):
        positions = tx.protein_to_genomic(aa_pos)
        assert len(positions) == 3, f"codon {aa_pos} did not yield 3 bases"
        if tx.strand == "-":
            assert positions == sorted(positions, reverse=True)
        bases = "".join(genome.fetch(tx.contig, p, p) for p in positions)
        if tx.strand == "-":
            bases = "".join(comp[b] for b in bases)
        assert translate(bases) == PROTEIN[aa_pos - 1]
        for p in positions:
            assert tx.genomic_to_protein(p) == aa_pos


# --------------------------------------------------------------------------------------
# consequence calling
# --------------------------------------------------------------------------------------


def test_synonymous_vs_missense_vs_nonsense(tx_fixture):
    genome, tx, _ = tx_fixture
    # codon 2 is AAA (Lys). Third base A->G gives AAG, still Lys: synonymous.
    third = tx.protein_to_genomic(2)[2]
    ref = genome.fetch(tx.contig, third, third)
    alt = revcomp("G") if tx.strand == "-" else "G"
    cons = tx.call_edit(genome, third, ref, alt)
    assert cons.consequence == "synonymous_variant"
    assert cons.aa_ref == cons.aa_alt == "K"

    # first base A->G gives GAA (Glu): missense
    first = tx.protein_to_genomic(2)[0]
    ref = genome.fetch(tx.contig, first, first)
    alt = revcomp("G") if tx.strand == "-" else "G"
    cons = tx.call_edit(genome, first, ref, alt)
    assert cons.consequence == "missense_variant"
    assert (cons.aa_ref, cons.protein_pos, cons.aa_alt) == ("K", 2, "E")
    assert cons.hgvs_p == "p.Lys2Glu"


def test_stop_gained_and_start_lost(tx_fixture):
    genome, tx, _ = tx_fixture
    # codon 7 is CAT (His); C->T gives TAT, not a stop. Use codon 6 TGC -> TGA via C->A?
    # A CBE reaches C->T only, so build the stop the editors can actually make:
    # codon 7 CAT: C->T gives TAT (Tyr). Instead use codon 5 TTT -> TTA? not a stop.
    # The reachable nonsense here is codon 6 TGC -> TGA, which needs C->A, so assert
    # stop_gained through the generic caller rather than an editor chemistry.
    pos = tx.protein_to_genomic(6)[2]
    ref = genome.fetch(tx.contig, pos, pos)
    alt = revcomp("A") if tx.strand == "-" else "A"
    cons = tx.call_edit(genome, pos, ref, alt)
    assert cons.consequence == "stop_gained"
    assert cons.aa_alt == "*"

    # start codon ATG, first base A->G
    start = tx.protein_to_genomic(1)[0]
    ref = genome.fetch(tx.contig, start, start)
    alt = revcomp("G") if tx.strand == "-" else "G"
    assert tx.call_edit(genome, start, ref, alt).consequence == "start_lost"


def test_splice_donor_and_acceptor_orientation(tx_fixture):
    """The donor is always at the intron's transcriptional 5' end, on either strand.

    This is the test that catches a strand bug: on the minus strand the donor sits at
    the *higher* genomic coordinate, so a naive implementation labels it an acceptor.
    """
    genome, tx, (e1_start, e1_end, e2_start, e2_end) = tx_fixture
    intron_lo, intron_hi = e1_end + 1, e2_start - 1

    site_lo, off_lo, _ = tx.splice_context(intron_lo)
    site_hi, off_hi, _ = tx.splice_context(intron_hi)
    if tx.strand == "+":
        assert site_lo == "donor" and site_hi == "acceptor"
    else:
        assert site_lo == "acceptor" and site_hi == "donor"

    for pos, expected in ((intron_lo, site_lo), (intron_hi, site_hi)):
        ref = genome.fetch(tx.contig, pos, pos)
        alt = "A" if ref != "A" else "C"
        cons = tx.call_edit(genome, pos, ref, alt)
        assert cons.consequence == f"splice_{expected}_variant"


def test_intronic_and_utr_positions(tx_fixture):
    genome, tx, (e1_start, e1_end, e2_start, e2_end) = tx_fixture
    deep = (e1_end + 1 + e2_start - 1) // 2          # middle of the intron
    ref = genome.fetch(tx.contig, deep, deep)
    alt = "A" if ref != "A" else "C"
    cons = tx.call_edit(genome, deep, ref, alt)
    assert cons.consequence in ("intron_variant", "splice_region_variant")
    assert cons.protein_pos is None

    utr = tx.span[0] if tx.strand == "+" else tx.span[1]
    ref = genome.fetch(tx.contig, utr, utr)
    alt = "A" if ref != "A" else "C"
    assert tx.call_edit(genome, utr, ref, alt).consequence == "5_prime_utr_variant"


def test_no_edit_when_ref_equals_alt(tx_fixture):
    genome, tx, _ = tx_fixture
    pos = tx.protein_to_genomic(3)[0]
    ref = genome.fetch(tx.contig, pos, pos)
    assert tx.call_edit(genome, pos, ref, ref).consequence == "no_edit"


# --------------------------------------------------------------------------------------
# allele-level (bystander) resolution
# --------------------------------------------------------------------------------------


def test_allele_resolves_two_edits_in_one_codon(tx_fixture):
    """Two edits in one codon must be translated together, not called independently.

    Codon 2 is AAA (Lys). Editing both of the first two bases A->G gives GGA (Gly).
    Calling each edit alone would report Glu and Arg, neither of which is the real
    protein change -- this is the whole point of allele-level calling.
    """
    genome, tx, _ = tx_fixture
    p1, p2, _ = tx.protein_to_genomic(2)
    alt = revcomp("G") if tx.strand == "-" else "G"
    edits = [(p1, genome.fetch(tx.contig, p1, p1), alt),
             (p2, genome.fetch(tx.contig, p2, p2), alt)]

    singles = {tx.call_edit(genome, p, r, a).aa_alt for p, r, a in edits}
    assert singles == {"E", "R"}, "per-edit calls should disagree with the joint call"

    allele = tx.call_allele(genome, edits)
    assert allele.consequence == "missense_variant"
    assert allele.protein_changes == ["K2G"]
    assert allele.hgvs_p == "p.Lys2Gly"


def test_allele_spanning_two_codons_lists_both(tx_fixture):
    genome, tx, _ = tx_fixture
    alt = revcomp("G") if tx.strand == "-" else "G"
    p_a = tx.protein_to_genomic(2)[0]         # K2 -> E
    p_b = tx.protein_to_genomic(5)[0]         # F5 (TTT) -> V? T->G gives GTT = Val
    edits = [(p_a, genome.fetch(tx.contig, p_a, p_a), alt),
             (p_b, genome.fetch(tx.contig, p_b, p_b), alt)]
    allele = tx.call_allele(genome, edits)
    assert allele.protein_changes == ["K2E", "F5V"]
    assert allele.consequence == "missense_variant"


def test_allele_takes_the_worst_consequence(tx_fixture):
    """A nonsense edit alongside a synonymous one must be reported as stop_gained."""
    genome, tx, _ = tx_fixture
    stop_pos = tx.protein_to_genomic(6)[2]
    syn_pos = tx.protein_to_genomic(2)[2]
    edits = [
        (stop_pos, genome.fetch(tx.contig, stop_pos, stop_pos),
         revcomp("A") if tx.strand == "-" else "A"),
        (syn_pos, genome.fetch(tx.contig, syn_pos, syn_pos),
         revcomp("G") if tx.strand == "-" else "G"),
    ]
    assert tx.call_allele(genome, edits).consequence == "stop_gained"


# --------------------------------------------------------------------------------------
# severity ordering
# --------------------------------------------------------------------------------------


def test_consequence_severity_ordering():
    sev = CONSEQUENCE_SEVERITY
    assert sev["splice_donor_variant"] > sev["stop_gained"] > sev["missense_variant"]
    assert sev["missense_variant"] > sev["synonymous_variant"] > sev["intron_variant"]
    assert sev["no_edit"] < sev["intergenic_variant"]


def test_worst_consequence_picks_the_most_severe():
    assert worst_consequence(["synonymous_variant", "stop_gained"]) == "stop_gained"
    assert worst_consequence(["intron_variant", "missense_variant",
                              "splice_acceptor_variant"]) == "splice_acceptor_variant"
    assert worst_consequence([]) == "no_edit"
