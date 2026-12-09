"""Sequence and annotation I/O: FASTA (optionally .fai-indexed), GTF/GFF, genetic code.

Coordinate convention used throughout BEACON
--------------------------------------------
* Genomic coordinates are **1-based, inclusive** on both ends (GTF/VCF style).
* ``Interval(start, end)`` therefore has length ``end - start + 1``.
* Transcript / CDS / protein positions are 1-based.
"""

from __future__ import annotations

import gzip
import io
import os
import re
from dataclasses import dataclass, field
from typing import Dict, Iterable, Iterator, List, Optional, Tuple

__all__ = [
    "CODON_TABLE",
    "AA3_TO_1",
    "AA1_TO_3",
    "revcomp",
    "complement",
    "translate",
    "FastaGenome",
    "InMemoryGenome",
    "GtfRecord",
    "read_gtf",
]

# --------------------------------------------------------------------------------------
# Genetic code
# --------------------------------------------------------------------------------------

_BASES = "TCAG"
_AAS = "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG"
CODON_TABLE: Dict[str, str] = {
    b0 + b1 + b2: _AAS[i * 16 + j * 4 + k]
    for i, b0 in enumerate(_BASES)
    for j, b1 in enumerate(_BASES)
    for k, b2 in enumerate(_BASES)
}

AA3_TO_1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q",
    "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K",
    "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W",
    "TYR": "Y", "VAL": "V", "SEC": "U", "PYL": "O",
    # frequent modified/alternate residue names in PDB files
    "MSE": "M", "HSD": "H", "HSE": "H", "HSP": "H", "CYX": "C", "CSO": "C",
    "HID": "H", "HIE": "H", "HIP": "H", "ASH": "D", "GLH": "E", "LYN": "K",
    "ACE": "X", "NME": "X", "UNK": "X",
}
AA1_TO_3 = {
    "A": "Ala", "R": "Arg", "N": "Asn", "D": "Asp", "C": "Cys", "Q": "Gln",
    "E": "Glu", "G": "Gly", "H": "His", "I": "Ile", "L": "Leu", "K": "Lys",
    "M": "Met", "F": "Phe", "P": "Pro", "S": "Ser", "T": "Thr", "W": "Trp",
    "Y": "Tyr", "V": "Val", "*": "Ter", "X": "Xaa",
}

_COMPLEMENT = str.maketrans("ACGTURYKMSWBDHVNacgturykmswbdhvn",
                            "TGCAAYRMKSWVHDBNtgcaayrmkswvhdbn")


def complement(seq: str) -> str:
    """Base-wise complement (IUPAC aware, case preserving)."""
    return seq.translate(_COMPLEMENT)


def revcomp(seq: str) -> str:
    """Reverse complement."""
    return seq.translate(_COMPLEMENT)[::-1]


def translate(seq: str, stop_at_stop: bool = False) -> str:
    """Translate a nucleotide sequence in frame 0. Incomplete trailing codons are dropped."""
    seq = seq.upper().replace("U", "T")
    out: List[str] = []
    for i in range(0, len(seq) - len(seq) % 3, 3):
        aa = CODON_TABLE.get(seq[i:i + 3], "X")
        out.append(aa)
        if stop_at_stop and aa == "*":
            break
    return "".join(out)


def _open_text(path: str) -> io.TextIOBase:
    if str(path).endswith(".gz"):
        return gzip.open(path, "rt")
    return open(path, "rt")


# --------------------------------------------------------------------------------------
# FASTA access
# --------------------------------------------------------------------------------------


class InMemoryGenome:
    """Trivial genome backed by a ``{contig: sequence}`` dict (used by tests and demos)."""

    def __init__(self, sequences: Dict[str, str]):
        self._seqs = {self._norm(k): v.upper() for k, v in sequences.items()}

    @staticmethod
    def _norm(name: str) -> str:
        return name[3:] if name.lower().startswith("chr") else name

    @property
    def contigs(self) -> List[str]:
        return list(self._seqs)

    def length(self, contig: str) -> int:
        return len(self._seqs[self._norm(contig)])

    def fetch(self, contig: str, start: int, end: int) -> str:
        """1-based inclusive slice. Out-of-range requests are clipped."""
        seq = self._seqs[self._norm(contig)]
        s = max(1, int(start))
        e = min(len(seq), int(end))
        if e < s:
            return ""
        return seq[s - 1:e]


class FastaGenome:
    """Random-access FASTA reader.

    Uses a samtools ``.fai`` index when present; otherwise builds an equivalent index
    on first use (one pass over the file, offsets only -- sequence is never held in RAM).
    """

    def __init__(self, path: str):
        self.path = str(path)
        if not os.path.exists(self.path):
            raise FileNotFoundError(self.path)
        if self.path.endswith(".gz"):
            raise ValueError(
                "bgzipped FASTA is not supported for random access; "
                "decompress the file or use InMemoryGenome"
            )
        self._index: Dict[str, Tuple[int, int, int, int]] = {}  # name -> (len, offset, linebases, linewidth)
        fai = self.path + ".fai"
        if os.path.exists(fai):
            self._read_fai(fai)
        else:
            self._build_index()
        self._fh = open(self.path, "rb")

    # -- index ------------------------------------------------------------------
    @staticmethod
    def _norm(name: str) -> str:
        return name[3:] if name.lower().startswith("chr") else name

    def _read_fai(self, fai: str) -> None:
        with open(fai) as fh:
            for line in fh:
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 5:
                    continue
                name, ln, off, lb, lw = parts[:5]
                self._index[self._norm(name)] = (int(ln), int(off), int(lb), int(lw))

    def _build_index(self) -> None:
        with open(self.path, "rb") as fh:
            name: Optional[str] = None
            offset = 0
            length = 0
            linebases = 0
            linewidth = 0
            pos = 0
            while True:
                line = fh.readline()
                if not line:
                    break
                if line.startswith(b">"):
                    if name is not None:
                        self._index[name] = (length, offset, linebases, linewidth)
                    name = self._norm(line[1:].split()[0].decode())
                    pos += len(line)
                    offset = pos
                    length = 0
                    linebases = 0
                    linewidth = 0
                    continue
                pos += len(line)
                stripped = line.rstrip(b"\r\n")
                if linebases == 0:
                    linebases = len(stripped)
                    linewidth = len(line)
                length += len(stripped)
            if name is not None:
                self._index[name] = (length, offset, linebases, linewidth)
        # best-effort: persist so subsequent runs are cheap
        try:
            with open(self.path + ".fai", "w") as out:
                for name, (ln, off, lb, lw) in self._index.items():
                    out.write(f"{name}\t{ln}\t{off}\t{lb}\t{lw}\n")
        except OSError:
            pass

    # -- access -----------------------------------------------------------------
    @property
    def contigs(self) -> List[str]:
        return list(self._index)

    def length(self, contig: str) -> int:
        return self._index[self._norm(contig)][0]

    def fetch(self, contig: str, start: int, end: int) -> str:
        key = self._norm(contig)
        if key not in self._index:
            raise KeyError(f"contig {contig!r} not in FASTA {self.path}")
        ln, offset, linebases, linewidth = self._index[key]
        s = max(1, int(start))
        e = min(ln, int(end))
        if e < s:
            return ""
        n = e - s + 1
        start0 = s - 1
        byte_start = offset + (start0 // linebases) * linewidth + (start0 % linebases)
        # read generously then strip newlines
        n_lines = n // linebases + 2
        to_read = n + n_lines * (linewidth - linebases) + linewidth
        self._fh.seek(byte_start)
        raw = self._fh.read(to_read)
        seq = re.sub(rb"[\r\n]", b"", raw)[:n]
        return seq.decode().upper()

    def close(self) -> None:
        try:
            self._fh.close()
        except Exception:
            pass

    def __enter__(self) -> "FastaGenome":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


# --------------------------------------------------------------------------------------
# GTF / GFF
# --------------------------------------------------------------------------------------


@dataclass
class GtfRecord:
    contig: str
    source: str
    feature: str
    start: int
    end: int
    strand: str
    frame: Optional[int]
    attrs: Dict[str, str] = field(default_factory=dict)


_ATTR_GTF = re.compile(r'(\S+)\s+"([^"]*)"')
_ATTR_GFF = re.compile(r"([^=;]+)=([^;]*)")


def _parse_attrs(blob: str) -> Dict[str, str]:
    out = dict(_ATTR_GTF.findall(blob))
    if not out:
        out = {k.strip(): v.strip() for k, v in _ATTR_GFF.findall(blob)}
    return out


def read_gtf(
    path: str,
    features: Iterable[str] = ("exon", "CDS", "start_codon", "stop_codon"),
    transcript_ids: Optional[Iterable[str]] = None,
    gene_names: Optional[Iterable[str]] = None,
) -> Iterator[GtfRecord]:
    """Stream selected features from a GTF/GFF3 file.

    ``transcript_ids`` / ``gene_names`` filter on the fly. Version suffixes on
    transcript IDs (``ENST00000288602.11``) are matched with or without the suffix.
    """
    want_feat = {f.lower() for f in features} if features else None
    want_tx = set()
    if transcript_ids:
        for t in transcript_ids:
            want_tx.add(t)
            want_tx.add(t.split(".")[0])
    want_gene = {g.upper() for g in gene_names} if gene_names else None

    with _open_text(path) as fh:
        for line in fh:
            if not line or line[0] == "#":
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 9:
                continue
            contig, source, feature, start, end, _score, strand, frame, attrs_blob = parts[:9]
            if want_feat is not None and feature.lower() not in want_feat:
                continue
            attrs = _parse_attrs(attrs_blob)
            if want_tx:
                tid = attrs.get("transcript_id", "")
                if tid not in want_tx and tid.split(".")[0] not in want_tx:
                    continue
            if want_gene is not None:
                gname = (attrs.get("gene_name") or attrs.get("gene") or "").upper()
                if gname not in want_gene:
                    continue
            yield GtfRecord(
                contig=contig[3:] if contig.lower().startswith("chr") else contig,
                source=source,
                feature=feature,
                start=int(start),
                end=int(end),
                strand=strand,
                frame=None if frame == "." else int(frame),
                attrs=attrs,
            )
