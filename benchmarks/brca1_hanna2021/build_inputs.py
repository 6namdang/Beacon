#!/usr/bin/env python3
"""Build BEACON inputs from the Hanna et al. 2021 BRCA1 base-editor tiling screens.

    Hanna RE, Hegde M, Fagre CR, et al. "Massively parallel assessment of human
    variants with base editor screens." Cell 184(4):1064-1080.e20 (2021).
    doi:10.1016/j.cell.2021.01.012

Everything this script needs is public:

  screens   Table_S2_filtered_BRCA1_v1.csv   figshare 19140497 (the authors' own
                                             filtered LFC file, 723 guides)
  truth     SGE_BRCA1.txt                    Findlay et al. 2018 saturation genome
                                             editing scores, as redistributed in the
                                             authors' analysis repo
  truth     clinvar_annotations_BRCA1_0422   ClinVar classifications, same repo
  model     ENST00000357654                  Ensembl REST (MANE Select, NM_007294.3)
  structure AF-P38398-F1                     AlphaFold DB

Nothing is committed to the repository: run this script and it fetches what it needs.

Two details decide whether the benchmark means anything, and both are easy to get
wrong silently:

1. Transcript choice. The screen file annotates against ENST00000471181 (BRCA1-209,
   1884 aa), but ClinVar and the SGE truth both number residues by NM_007294.3
   (1863 aa). BRCA1-209 carries a 21-residue insertion at codon 1453, so the two
   agree through the RING domain and disagree by 21 across the BRCT domain --
   exactly the region the SGE truth covers best. We therefore map against the MANE
   Select transcript ENST00000357654, whose numbering is NM_007294.3's, and the
   truth tables need no offset. `verify_numbering()` asserts this rather than
   trusting it.

2. Guide coordinates. "sgRNA genomic position" is the 5' end of the protospacer on
   the strand the guide is written on, and the file's sense/antisense is relative to
   the *gene*, which for BRCA1 is the genomic minus strand. So a gene-sense guide
   sits on the genomic minus strand. Checked for all 544 targeting guides.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import urllib.request
from pathlib import Path
from typing import Dict

import pandas as pd

ENSEMBL = "https://rest.ensembl.org"
TRANSCRIPT = "ENST00000357654"      # MANE Select, == NM_007294.3, 1863 aa
UNIPROT = "P38398"
CHROM = "17"

FIGSHARE = {"Table_S2_filtered_BRCA1_v1.csv": "https://ndownloader.figshare.com/files/34009226"}
GITHUB_RAW = ("https://raw.githubusercontent.com/ruth-hanna/"
              "base-editor-screen-analysis/master/brca-screens/")
GITHUB = {"SGE_BRCA1.txt": GITHUB_RAW + "SGE_BRCA1.txt",
          "clinvar_annotations_BRCA1_0422.txt": GITHUB_RAW + "clinvar_annotations_BRCA1_0422.txt"}
# Resolved through the API rather than hardcoded: AlphaFold DB bumps the model
# version periodically and the old file 404s when it does.
ALPHAFOLD_API = f"https://alphafold.ebi.ac.uk/api/prediction/{UNIPROT}"

# The four screen arms in the file. Two cell lines; MELJUSO also under cisplatin and
# under talazoparib (a PARP inhibitor). BRCA1 loss sensitises cells to PARP
# inhibition, so the talazoparib arm is expected to deplete LoF guides harder than
# the matched MELJUSO dropout arm -- a real effect the meta-analysis should keep,
# not average away.
ARMS = [
    ("HAP1_dropout",        "HAP1;Dropout",        "HAP1",    "dropout"),
    ("MELJUSO_dropout",     "MELJUSO;Dropout",     "MELJUSO", "dropout"),
    ("MELJUSO_cisplatin",   "MELJUSO;Cisplatin",   "MELJUSO", "cisplatin"),
    ("MELJUSO_talazoparib", "MELJUSO;Talazoparib", "MELJUSO", "talazoparib"),
]
REPLICATES = ("RepA", "RepB", "RepC")


def _ssl_context():
    """Use certifi's roots when present; otherwise the system default.

    Python installed from python.org ships without a usable CA bundle on macOS, so
    the default context fails on every HTTPS call. Returning None lets the caller
    fall back to curl rather than making the user run Install Certificates.command.
    """
    try:
        import certifi
        import ssl
        return ssl.create_default_context(cafile=certifi.where())
    except Exception:
        return None


def fetch(url: str, dest: Path, headers: Dict[str, str] | None = None) -> Path:
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"  fetching {dest.name} ...", flush=True)
    hdrs = headers or {"User-Agent": "beacon-benchmark"}
    req = urllib.request.Request(url, headers=hdrs)
    try:
        ctx = _ssl_context()
        kw = {"timeout": 180}
        if ctx is not None:
            kw["context"] = ctx
        with urllib.request.urlopen(req, **kw) as r, open(dest, "wb") as fh:
            fh.write(r.read())
    except Exception as exc:
        # curl carries the system trust store, which this interpreter may not see
        cmd = ["curl", "-sSL", "--fail", "--max-time", "180"]
        for k, v in hdrs.items():
            cmd += ["-H", f"{k}: {v}"]
        cmd += ["-o", str(dest), url]
        print(f"    urllib failed ({type(exc).__name__}); retrying with curl", flush=True)
        if subprocess.run(cmd).returncode != 0 or not dest.exists():
            raise SystemExit(f"could not download {url}")
    return dest


def rc(s: str) -> str:
    return s[::-1].translate(str.maketrans("ACGTacgt", "TGCAtgca"))


# --------------------------------------------------------------------------- model

def fetch_model(raw: Path):
    tx = json.loads(fetch(f"{ENSEMBL}/lookup/id/{TRANSCRIPT}?expand=1",
                          raw / "transcript.json",
                          {"Content-Type": "application/json"}).read_text())
    lo = min(e["start"] for e in tx["Exon"]) - 2000
    hi = max(e["end"] for e in tx["Exon"]) + 2000
    fa = fetch(f"{ENSEMBL}/sequence/region/human/{CHROM}:{lo}..{hi}:1",
               raw / "locus.fa", {"Content-Type": "text/x-fasta"}).read_text()
    seq = "".join(l for l in fa.split("\n")[1:] if l).upper()
    prot = fetch(f"{ENSEMBL}/sequence/id/{TRANSCRIPT}?type=protein",
                 raw / "protein.fa", {"Content-Type": "text/x-fasta"}).read_text()
    protein = "".join(l for l in prot.split("\n")[1:] if l)
    return tx, seq, lo, protein


def write_genome(out: Path, seq: str, lo: int) -> Path:
    """chr17 padded with N up to the locus, so every coordinate stays true GRCh38.

    Shifting to local coordinates would be smaller, but then every ClinVar position
    and every guide coordinate would need the same shift applied consistently, and a
    single place that forgot would corrupt the benchmark quietly.
    """
    path = out / "genome.fa"
    if path.exists():
        return path
    with open(path, "w") as fh:
        fh.write(f">{CHROM}\n")
        full = "N" * (lo - 1) + seq
        for i in range(0, len(full), 60):
            fh.write(full[i:i + 60] + "\n")
    return path


def write_gtf(out: Path, tx: dict) -> Path:
    path = out / "brca1.gtf"
    strand = "-" if tx["strand"] == -1 else "+"
    cds_lo, cds_hi = tx["Translation"]["start"], tx["Translation"]["end"]
    attrs = (f'gene_id "BRCA1"; transcript_id "{TRANSCRIPT}"; gene_name "BRCA1"; ')
    rows = [(CHROM, "ensembl", "transcript", tx["start"], tx["end"], ".", strand, ".", attrs)]
    for e in sorted(tx["Exon"], key=lambda x: x["start"]):
        rows.append((CHROM, "ensembl", "exon", e["start"], e["end"], ".", strand, ".", attrs))
        s, t = max(e["start"], cds_lo), min(e["end"], cds_hi)
        if s <= t:
            rows.append((CHROM, "ensembl", "CDS", s, t, ".", strand, "0", attrs))
    with open(path, "w") as fh:
        for r in rows:
            fh.write("\t".join(str(x) for x in r) + "\n")
    return path


def verify_numbering(protein: str, sge: pd.DataFrame) -> None:
    """Fail loudly if residue numbering disagrees with the truth table.

    A benchmark scored against the wrong isoform's numbering still produces
    plausible-looking numbers, so this is an assertion, not a warning.
    """
    s = sge.dropna(subset=["aa_pos", "aa_ref"]).copy()
    s["aa_pos"] = pd.to_numeric(s["aa_pos"], errors="coerce")
    s = s.dropna(subset=["aa_pos"])
    three = {"Ala": "A", "Arg": "R", "Asn": "N", "Asp": "D", "Cys": "C", "Gln": "Q",
             "Glu": "E", "Gly": "G", "His": "H", "Ile": "I", "Leu": "L", "Lys": "K",
             "Met": "M", "Phe": "F", "Pro": "P", "Ser": "S", "Thr": "T", "Trp": "W",
             "Tyr": "Y", "Val": "V"}
    ok = bad = 0
    for _, r in s.iterrows():
        p = int(r["aa_pos"])
        raw = str(r["aa_ref"]).strip()
        # the SGE table uses single-letter codes; accept three-letter too
        ref = raw.upper() if len(raw) == 1 else three.get(raw.capitalize())
        if not ref or ref not in "ACDEFGHIKLMNPQRSTVWY*" or not (1 <= p <= len(protein)):
            continue
        if protein[p - 1] == ref:
            ok += 1
        else:
            bad += 1
    total = ok + bad
    frac = ok / total if total else 0.0
    print(f"  numbering check: {ok}/{total} SGE reference residues match "
          f"{TRANSCRIPT} ({frac:.1%})")
    if frac < 0.98:
        raise SystemExit(
            f"FATAL: residue numbering disagrees with the SGE truth table ({frac:.1%} match).\n"
            f"       The screens annotate ENST00000471181 (1884 aa) but ClinVar and SGE use\n"
            f"       NM_007294.3 (1863 aa); they differ by a 21-residue insertion at 1453.\n"
            f"       Scoring across that boundary would be meaningless.")


# -------------------------------------------------------------------------- library

def build_library(screens: pd.DataFrame, seq: str, lo: int, out: Path) -> Path:
    """Guides -> BEACON library, with every targeting guide's placement verified."""
    rows, checked, failed = [], 0, []
    for _, r in screens.iterrows():
        gid = r["Construct Barcode"]
        sg = str(r["sgRNA sequence"])
        gene = r["Gene symbol"]
        if gene != "BRCA1":
            # Controls carry no genomic target. "Panlethal splice donor" guides do
            # target the genome, but elsewhere; they are the screen's positive
            # controls and BEACON uses them only to measure control separation.
            cat = {"Non-targeting control": "non_targeting",
                   "Intergenic control": "non_targeting",
                   "Panlethal splice donor": "positive_control"}.get(gene, "control")
            rows.append({"guide_id": gid, "sgrna_seq": sg, "category": cat,
                         "editor": "BE3", "chrom": "", "start": "", "end": "", "strand": ""})
            continue
        p = int(r["sgRNA genomic position"])
        # file's sense/antisense is relative to the gene; BRCA1 is on the minus strand
        if r["sgRNA strand"] == "antisense":
            start, end, strand = p, p + 19, "+"
            obs = seq[start - lo:end - lo + 1]
        else:
            start, end, strand = p - 19, p, "-"
            obs = rc(seq[start - lo:end - lo + 1])
        checked += 1
        if obs != sg:
            failed.append(gid)
        rows.append({"guide_id": gid, "sgrna_seq": sg, "category": "targeting",
                     "editor": "BE3", "chrom": CHROM, "start": start, "end": end,
                     "strand": strand})
    print(f"  guide placement: {checked - len(failed)}/{checked} targeting guides match "
          f"the reference sequence")
    if failed:
        raise SystemExit(f"FATAL: {len(failed)} guides do not match the genome at their "
                         f"stated coordinates, e.g. {failed[:5]}")
    path = out / "library.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


# -------------------------------------------------------------------------- screens

def build_screens(screens: pd.DataFrame, out: Path) -> Path:
    d = out / "screens"
    d.mkdir(parents=True, exist_ok=True)
    manifest = []
    for sid, prefix, cell, selection in ARMS:
        cols = [f"{prefix};{rep};LFC_pdna" for rep in REPLICATES]
        missing = [c for c in cols if c not in screens.columns]
        if missing:
            raise SystemExit(f"FATAL: screen file is missing {missing}")
        tab = screens[["Construct Barcode"] + cols].copy()
        tab.columns = ["guide_id"] + list(REPLICATES)
        tab.to_csv(d / f"{sid}.csv", index=False)
        manifest.append({
            "screen_id": sid, "path": f"screens/{sid}.csv", "editor": "BE3",
            "cell_line": cell, "selection": selection, "timepoint": "endpoint",
            "guide_col": "guide_id", "replicate_cols": "|".join(REPLICATES),
            "direction": 1, "weight": 1.0, "normalisation": "robust_z",
        })
    path = out / "screens.csv"
    pd.DataFrame(manifest).to_csv(path, index=False)
    return path


# ------------------------------------------------------------------- known variants

def build_known_variants(clinvar: pd.DataFrame, out: Path) -> Path:
    """ClinVar classifications, as the catalogue BEACON matches edits against."""
    c = clinvar.dropna(subset=["SNP amino acid change", "SNP clinical significance"]).copy()
    three = {"Ala": "A", "Arg": "R", "Asn": "N", "Asp": "D", "Cys": "C", "Gln": "Q",
             "Glu": "E", "Gly": "G", "His": "H", "Ile": "I", "Leu": "L", "Lys": "K",
             "Met": "M", "Phe": "F", "Pro": "P", "Ser": "S", "Thr": "T", "Trp": "W",
             "Tyr": "Y", "Val": "V", "Ter": "*"}
    import re
    rows = []
    for _, r in c.iterrows():
        m = re.fullmatch(r"([A-Z][a-z]{2})(\d+)([A-Z][a-z]{2}|=)",
                         str(r["SNP amino acid change"]).strip())
        if not m:
            continue
        ref, pos, alt = three.get(m.group(1)), int(m.group(2)), m.group(3)
        alt = ref if alt == "=" else three.get(alt)
        if not ref or not alt:
            continue
        rows.append({"protein_change": f"{ref}{pos}{alt}",
                     "significance": str(r["SNP clinical significance"]).strip(),
                     "source": "ClinVar", "identifier": str(r.get("SNP name", "")),
                     "condition": "hereditary breast and ovarian cancer"})
    df = pd.DataFrame(rows).drop_duplicates(subset=["protein_change", "significance"])
    path = out / "known_variants.csv"
    df.to_csv(path, index=False)
    print(f"  known variants: {len(df)} unique ClinVar entries "
          f"({(df.significance.str.contains('athogenic')).sum()} pathogenic/likely)")
    return path


# ----------------------------------------------------------------------- truth sets

def build_truth(sge: pd.DataFrame, clinvar: pd.DataFrame, out: Path) -> None:
    """Write the truth sets, and be honest about what each one can support.

    Two independent sources, with very different statistical power once you account
    for what a cytosine base editor can actually do:

    truth_sge_residue.csv
        Findlay et al. 2018 saturation genome editing: a residue is a true hit if
        ANY SNV at it was classified LOF. This is the obvious construction and it is
        the wrong one for a base editor, which is why it is written out but not used
        as the headline: SGE saturates all three substitutions at a codon, while a
        CBE makes only the C->T ones. A residue can be "LOF-capable" under SGE
        because some SNV the editor cannot make kills the protein. Scoring against
        it asks the method to predict edits that were never in the library.

    truth_sge_exact.csv
        The same data restricted to substitutions that match exactly, by
        (aa_ref, position, aa_alt). Correct, and tiny: the BE library reaches the
        RING and BRCT domains with only a few dozen substitutions SGE also measured,
        and most are functionally tolerated. Reported with its own n so nobody reads
        a precision computed on a handful of positives as a real estimate.

    truth_clinvar.csv
        ClinVar classifications at residues the library reaches. Pathogenic-only
        residues are positives, benign-only residues are negatives, and residues
        carrying both are dropped as ambiguous rather than forced either way. This
        is the best-powered of the three and matches the clinical question the
        screens were run to answer.
    """
    s = sge.dropna(subset=["aa_pos"]).copy()
    s["aa_pos"] = pd.to_numeric(s["aa_pos"], errors="coerce")
    s = s.dropna(subset=["aa_pos"])
    s["aa_pos"] = s["aa_pos"].astype(int)
    s = s[s["func.class"].isin(["LOF", "FUNC", "INT"])]

    grp = s.groupby("aa_pos").agg(
        n_snv=("func.class", "size"),
        n_lof=("func.class", lambda v: int((v == "LOF").sum())),
        min_score=("function.score.mean", "min"),
    ).reset_index().rename(columns={"aa_pos": "protein_pos"})
    grp["is_true_hit"] = grp["n_lof"] > 0
    grp.to_csv(out / "truth_sge_residue.csv", index=False)

    ex = s.dropna(subset=["aa_ref", "aa_alt"]).copy()
    ex["protein_pos"] = ex["aa_pos"]
    ex["is_true_hit"] = ex["func.class"] == "LOF"
    ex = ex[["protein_pos", "aa_ref", "aa_alt", "func.class",
             "function.score.mean", "is_true_hit"]]
    ex.to_csv(out / "truth_sge_exact.csv", index=False)

    import re
    cv = clinvar.dropna(subset=["SNP amino acid change", "SNP clinical significance"]).copy()
    rows = []
    for _, r in cv.iterrows():
        m = re.search(r"(\d+)", str(r["SNP amino acid change"]))
        if not m:
            continue
        sig = str(r["SNP clinical significance"])
        rows.append({"protein_pos": int(m.group(1)),
                     "pathogenic": "athogenic" in sig, "benign": "enign" in sig})
    c = pd.DataFrame(rows)
    if c.empty:
        return
    agg = c.groupby("protein_pos").agg(pathogenic=("pathogenic", "any"),
                                       benign=("benign", "any")).reset_index()
    clean = agg[agg["pathogenic"] != agg["benign"]].copy()   # drop residues with both
    clean["is_true_hit"] = clean["pathogenic"]
    clean[["protein_pos", "is_true_hit"]].to_csv(out / "truth_clinvar.csv", index=False)
    print(f"  truth: SGE residue-level {len(grp)} ({int(grp.is_true_hit.sum())} LOF-capable); "
          f"SGE exact {len(ex)} substitutions ({int(ex.is_true_hit.sum())} LOF); "
          f"ClinVar {len(clean)} residues "
          f"({int(clean.is_true_hit.sum())} pathogenic, "
          f"{int((~clean.is_true_hit).sum())} benign, "
          f"{len(agg) - len(clean)} ambiguous dropped)")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-o", "--outdir", default="brca1_inputs", type=Path)
    ap.add_argument("--raw", type=Path, default=None,
                    help="where downloads are cached (default: <outdir>/_raw)")
    a = ap.parse_args()
    out = a.outdir.resolve()
    raw = (a.raw or out / "_raw").resolve()
    out.mkdir(parents=True, exist_ok=True)

    print("downloading source data")
    for name, url in {**FIGSHARE, **GITHUB}.items():
        fetch(url, raw / name)
    meta = json.loads(fetch(ALPHAFOLD_API, raw / "alphafold.json").read_text())[0]
    print(f"  AlphaFold {meta['entryId']} v{meta['latestVersion']}, "
          f"residues {meta['uniprotStart']}-{meta['uniprotEnd']}")
    fetch(meta["pdbUrl"], raw / "structure.pdb")

    print("fetching transcript model from Ensembl")
    tx, seq, lo, protein = fetch_model(raw)
    print(f"  {TRANSCRIPT}: {len(protein)} aa, {len(tx['Exon'])} exons, "
          f"{'minus' if tx['strand'] == -1 else 'plus'} strand")

    screens = pd.read_csv(raw / "Table_S2_filtered_BRCA1_v1.csv", low_memory=False)
    sge = pd.read_csv(raw / "SGE_BRCA1.txt", sep="\t", low_memory=False)
    clinvar = pd.read_csv(raw / "clinvar_annotations_BRCA1_0422.txt", sep="\t",
                          low_memory=False)

    print("verifying residue numbering against the truth table")
    verify_numbering(protein, sge)

    print("writing BEACON inputs")
    write_genome(out, seq, lo)
    write_gtf(out, tx)
    build_library(screens, seq, lo, out)
    build_screens(screens, out)
    build_known_variants(clinvar, out)
    build_truth(sge, clinvar, out)
    (out / "structure.pdb").write_bytes((raw / "structure.pdb").read_bytes())

    print(f"\ninputs written to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
