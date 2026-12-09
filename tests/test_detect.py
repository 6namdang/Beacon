"""Input type detection: the thing that lets `beacon run <folder>` work.

Getting this wrong silently analyses the wrong file, so the tests cover what each
role is recognised by, what must NOT be picked up, and what happens when two files
could fill the same role.
"""

from __future__ import annotations

import os

import pytest

from beacon.detect import classify_path, detect_inputs, genes_in_gtf


def _w(tmp_path, name, text):
    p = tmp_path / name
    p.write_text(text)
    return str(p)


# --------------------------------------------------------------------- by extension

@pytest.mark.parametrize("name,role", [
    ("genome.fa", "fasta"), ("genome.fasta", "fasta"), ("GRCh38.fna", "fasta"),
    ("gencode.gtf", "gtf"), ("genes.gff3", "gtf"),
    ("AF-P15056-F1.pdb", "structure"), ("1t29.cif", "structure"),
    ("model.ent", "structure"),
])
def test_extension_decides_the_obvious_cases(tmp_path, name, role):
    assert classify_path(_w(tmp_path, name, "x")) == role


def test_gzipped_names_are_unwrapped(tmp_path):
    import gzip
    p = tmp_path / "genome.fa.gz"
    with gzip.open(p, "wt") as fh:
        fh.write(">chr1\nACGT\n")
    assert classify_path(str(p)) == "fasta"


# ------------------------------------------------------------------ by column names

@pytest.mark.parametrize("header,role", [
    ("guide_id,chrom,start,end,strand", "library"),
    ("sgrna_seq,category", "library"),
    ("screen_id,path,editor,cell_line", "screens"),
    ("protein_change,significance,condition", "known_variants"),
    ("name,start,end", "domains"),
    ("position,label", "sites"),
    ("protein_pos,is_true_hit", "truth"),
])
def test_table_columns_decide_the_rest(tmp_path, header, role):
    assert classify_path(_w(tmp_path, "t.csv", header + "\n1,2,3\n")) == role


def test_tab_separated_is_read_too(tmp_path):
    assert classify_path(_w(tmp_path, "d.tsv", "name\tstart\tend\nRING\t1\t50\n")) == "domains"


def test_a_table_with_no_signature_is_not_guessed(tmp_path):
    assert classify_path(_w(tmp_path, "notes.csv", "alpha,beta\n1,2\n")) is None


# -------------------------------------------------------------------- by file content

def test_fasta_without_a_useful_extension(tmp_path):
    assert classify_path(_w(tmp_path, "sequence.dat", ">chr1\nACGTACGT\n")) == "fasta"


def test_pdb_without_a_useful_extension(tmp_path):
    body = "ATOM      1  N   MET A   1      11.1  22.2  33.3  1.00 90.0           N\n"
    assert classify_path(_w(tmp_path, "model.dat", body)) == "structure"


# ------------------------------------------------------------------------- exclusions

def test_index_and_output_sidecars_are_ignored(tmp_path):
    for name in ("genome.fa.fai", "report.html", "notes.md", "config.yaml", "fig.png"):
        assert classify_path(_w(tmp_path, name, "x")) is None, name


def test_sidecars_are_skipped_silently_not_reported_as_unknown(tmp_path):
    _w(tmp_path, "genome.fa", ">c\nACGT\n")
    _w(tmp_path, "genome.fa.fai", "c\t4\t3\t4\t5\n")
    found = detect_inputs([str(tmp_path)])
    assert found.roles["fasta"].endswith("genome.fa")
    assert found.unknown == []


def test_screen_files_named_by_the_manifest_are_not_mistaken_for_libraries(tmp_path):
    """Per-screen readouts are keyed by guide, so they look exactly like a library."""
    _w(tmp_path, "s1.csv", "guide_id,lfc\ng1,-2.0\n")
    _w(tmp_path, "s2.csv", "guide_id,lfc\ng1,-1.0\n")
    _w(tmp_path, "manifest.csv", "screen_id,path,editor\nS1,s1.csv,ABE8e\nS2,s2.csv,ABE8e\n")
    _w(tmp_path, "guides.csv", "guide_id,chrom,start,end,strand\ng1,chr1,1,20,+\n")

    found = detect_inputs([str(tmp_path)])
    assert found.roles["screens"].endswith("manifest.csv")
    assert found.roles["library"].endswith("guides.csv")
    assert found.conflicts == {}, found.conflicts


def test_two_candidates_for_one_role_are_reported_not_silently_picked(tmp_path):
    _w(tmp_path, "a.pdb", "ATOM\n")
    _w(tmp_path, "b.pdb", "ATOM\n")
    found = detect_inputs([str(tmp_path)])
    assert "structure" in found.roles
    assert len(found.conflicts["structure"]) == 1
    assert any("ignored" in line for line in found.describe())


def test_an_unrecognised_file_is_surfaced(tmp_path):
    _w(tmp_path, "mystery.csv", "alpha,beta\n1,2\n")
    assert detect_inputs([str(tmp_path)]).unknown


# ------------------------------------------------------------------------ directories

def test_a_directory_is_walked(tmp_path):
    (tmp_path / "sub").mkdir()
    _w(tmp_path, "genome.fa", ">c\nACGT\n")
    (tmp_path / "sub" / "model.pdb").write_text("ATOM\n")
    found = detect_inputs([str(tmp_path)])
    assert set(found.roles) == {"fasta", "structure"}


def test_hidden_files_are_left_alone(tmp_path):
    _w(tmp_path, ".hidden.fa", ">c\nACGT\n")
    assert detect_inputs([str(tmp_path)]).roles == {}


# ------------------------------------------------------------------------ gene lookup

def test_single_gene_annotation_is_recognised(tmp_path):
    gtf = _w(tmp_path, "a.gtf",
             'chr1\tx\texon\t1\t10\t.\t+\t.\tgene_name "BRAF"; transcript_id "T1";\n'
             'chr1\tx\tCDS\t1\t10\t.\t+\t0\tgene_name "BRAF"; transcript_id "T1";\n')
    assert genes_in_gtf(gtf) == ["BRAF"]


def test_several_genes_stop_the_lookup(tmp_path):
    gtf = _w(tmp_path, "b.gtf",
             'chr1\tx\texon\t1\t10\t.\t+\t.\tgene_name "BRAF";\n'
             'chr1\tx\texon\t1\t10\t.\t+\t.\tgene_name "KRAS";\n')
    assert len(genes_in_gtf(gtf, limit=2)) == 2


def test_comments_do_not_break_the_lookup(tmp_path):
    gtf = _w(tmp_path, "c.gtf",
             '##description: test\nchr1\tx\texon\t1\t10\t.\t+\t.\tgene_name "TP53";\n')
    assert genes_in_gtf(gtf) == ["TP53"]
