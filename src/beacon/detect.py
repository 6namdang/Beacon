"""Work out what each input file is, so the user does not have to say.

A BEACON run needs a genome, an annotation, a guide library, a screen manifest and
usually a structure and a variant catalogue. Their file types already say which is
which: a ``.pdb`` is the structure, a ``.gtf`` is the annotation, and the four table
kinds are told apart by their column names. Naming each one on the command line is
typing out what the files already declare.

Detection is advisory. Every role can still be set explicitly, an explicit flag always
wins, and anything ambiguous is reported rather than guessed at.
"""

from __future__ import annotations

import gzip
import os
from typing import Dict, List, Optional, Sequence, Tuple

__all__ = ["classify_path", "detect_inputs", "DetectionResult", "genes_in_gtf",
           "is_output_dir"]

# Roles a file can fill, in the order they are reported.
ROLES = ("fasta", "gtf", "structure", "library", "screens",
         "known_variants", "domains", "sites")

_SUFFIX_ROLES = {
    "fa": "fasta", "fasta": "fasta", "fna": "fasta", "fas": "fasta", "seq": "fasta",
    "gtf": "gtf", "gff": "gtf", "gff3": "gtf",
    "pdb": "structure", "ent": "structure", "cif": "structure", "mmcif": "structure",
}
_TABLE_SUFFIXES = {"csv", "tsv", "txt", "tab"}

# Sidecars, indexes and run output. Present in any real working folder, never an
# input, and silently skipped rather than reported as unrecognised.
_IGNORE_SUFFIXES = {
    "fai", "gzi", "tbi", "csi", "bai", "crai", "idx", "dict",
    "md", "rst", "html", "htm", "log", "png", "jpg", "jpeg", "svg", "pdf",
    "yaml", "yml", "toml", "ini", "cfg", "lock", "zip", "tar", "bak", "json",
}

# Column signatures. The first match in this order wins; each entry is
# (role, required-any groups). A group is satisfied if any of its names is present.
_TABLE_SIGNATURES: Sequence[Tuple[str, Sequence[Sequence[str]]]] = (
    # a manifest points at other files, which nothing else does
    ("screens", (("screen_id", "screen", "sample_id"), ("path", "file", "filepath"))),
    ("known_variants", (("protein_change", "aa_change", "hgvs_p", "variant"),
                        ("significance", "clinical_significance", "clinsig",
                         "classification", "drug", "condition"))),
    ("library", (("guide_id", "sgrna_id", "sgrna", "protospacer", "spacer",
                  "sgrna_seq", "guide"),)),
    ("domains", (("name", "domain", "label"), ("start",), ("end", "stop"))),
    ("sites", (("position", "pos", "residue", "protein_pos"),
               ("label", "site", "annotation", "type"))),
    # not a pipeline input, but recognising it keeps it out of the warnings
    ("truth", (("is_true_hit", "true_hit", "label", "true_effect"),)),
)


class DetectionResult:
    """What each input path was taken to be."""

    def __init__(self) -> None:
        self.roles: Dict[str, str] = {}          # role -> path
        self.conflicts: Dict[str, List[str]] = {}  # role -> extra paths
        self.unknown: List[str] = []

    def describe(self) -> List[str]:
        lines = [f"{role}: {self.roles[role]}" for role in ROLES if role in self.roles]
        for role, extra in self.conflicts.items():
            lines.append(f"{role}: ignored {', '.join(extra)} (already matched)")
        for path in self.unknown:
            lines.append(f"unrecognised: {path}")
        return lines


def _open_text(path: str):
    if path.endswith(".gz"):
        return gzip.open(path, "rt", errors="replace")
    return open(path, "r", errors="replace")


def _suffixes(path: str) -> List[str]:
    name = os.path.basename(path).lower()
    if name.endswith(".gz"):
        name = name[:-3]
    return name.split(".")[1:]


def _header_fields(path: str) -> List[str]:
    """Column names of a delimited file, lowercased, or [] if it has none."""
    try:
        with _open_text(path) as fh:
            for raw in fh:
                line = raw.strip()
                if not line or line.startswith("#"):
                    continue
                sep = "\t" if line.count("\t") >= line.count(",") and "\t" in line else ","
                return [c.strip().strip('"').strip("'").lower() for c in line.split(sep)]
    except OSError:
        return []
    return []


def _classify_table(path: str) -> Optional[str]:
    cols = set(_header_fields(path))
    if not cols:
        return None
    for role, groups in _TABLE_SIGNATURES:
        if all(any(name in cols for name in group) for group in groups):
            # A library that also carries coordinates is still a library; guard the
            # domains signature, whose three generic names collide with many tables.
            if role == "domains" and ({"guide_id", "sgrna", "chrom"} & cols):
                continue
            return role
    # coordinates with no other signal is a library
    if {"chrom", "start"} <= cols or {"chromosome", "start"} <= cols:
        return "library"
    return None


def _sniff_content(path: str) -> Optional[str]:
    """Last resort for files whose extension says nothing (.txt, .dat, no suffix)."""
    try:
        with _open_text(path) as fh:
            head = fh.read(4096)
    except OSError:
        return None
    if not head:
        return None
    if head.startswith(">"):
        return "fasta"
    for line in head.splitlines():
        if line.startswith(("ATOM  ", "HETATM", "HEADER")):
            return "structure"
        if line.startswith(("data_", "loop_", "_atom_site")):
            return "structure"
        if not line.startswith("#") and line.count("\t") >= 8:
            fields = line.split("\t")
            if len(fields) >= 9 and fields[3].isdigit() and fields[4].isdigit():
                return "gtf"
        break
    return None


def classify_path(path: str) -> Optional[str]:
    """The role a single file fills, or None if it cannot be placed."""
    sufs = _suffixes(path)
    if sufs and sufs[-1] in _IGNORE_SUFFIXES:
        return None
    for suf in reversed(sufs):
        if suf in _SUFFIX_ROLES:
            return _SUFFIX_ROLES[suf]
        if suf in _TABLE_SUFFIXES:
            role = _classify_table(path)
            if role:
                return role
            break
    return _sniff_content(path)


# Written by every run into its output directory. A folder holding one is BEACON's
# own output, and its tables are results rather than inputs.
_RUN_MARKER = "run.json"


def is_output_dir(path: str) -> bool:
    """True if ``path`` is a directory BEACON has written a run into."""
    return os.path.isfile(os.path.join(path, _RUN_MARKER))


def _expand(paths: Sequence[str]) -> List[str]:
    """Files named directly, plus the files inside any directory named.

    A previous run's output directory is skipped. Its tables are keyed by guide and
    by residue, so ``edits.csv`` and ``guides.csv`` match the library signature and
    a re-run pointed at an earlier run's folder would analyse its own results. The
    directory is recognised by the ``run.json`` every run writes, so the check keeps
    working as the set of output tables changes.
    """
    out: List[str] = []
    for p in paths:
        if os.path.isdir(p):
            for root, dirs, names in os.walk(p):
                dirs[:] = sorted(d for d in dirs
                                 if not d.startswith(".")
                                 and not is_output_dir(os.path.join(root, d)))
                if root != p and is_output_dir(root):
                    continue
                for n in sorted(names):
                    if not n.startswith("."):
                        out.append(os.path.join(root, n))
        else:
            out.append(p)
    return out


def _manifest_targets(manifest: str) -> set:
    """Absolute paths of the per-screen files a manifest points at.

    Those files are the screens' own readouts. They look like guide libraries - they
    are keyed by guide - so without this they would be matched as one.
    """
    cols = _header_fields(manifest)
    if not cols:
        return set()
    for key in ("path", "file", "filepath"):
        if key in cols:
            idx = cols.index(key)
            break
    else:
        return set()
    base = os.path.dirname(os.path.abspath(manifest))
    out = set()
    try:
        with _open_text(manifest) as fh:
            header_seen = False
            for raw in fh:
                line = raw.strip()
                if not line or line.startswith("#"):
                    continue
                if not header_seen:
                    header_seen = True
                    continue
                sep = "\t" if "\t" in line else ","
                fields = [c.strip().strip('"').strip("'") for c in line.split(sep)]
                if idx < len(fields) and fields[idx]:
                    ref = fields[idx]
                    out.add(os.path.abspath(ref if os.path.isabs(ref)
                                            else os.path.join(base, ref)))
    except OSError:
        return set()
    return out


def detect_inputs(paths: Sequence[str]) -> DetectionResult:
    """Assign each of ``paths`` (files or directories) to a role."""
    res = DetectionResult()
    files = _expand(paths)
    classified = [(p, classify_path(p)) for p in files]

    # A manifest's own screen files are not separate inputs.
    referenced: set = set()
    for path, role in classified:
        if role == "screens":
            referenced |= _manifest_targets(path)
            break

    for path, role in classified:
        if role is None:
            if _suffixes(path) and _suffixes(path)[-1] in _IGNORE_SUFFIXES:
                continue
            res.unknown.append(path)
            continue
        if os.path.abspath(path) in referenced:
            continue
        if role in res.roles:
            res.conflicts.setdefault(role, []).append(path)
        else:
            res.roles[role] = path
    return res


def genes_in_gtf(path: str, limit: int = 2) -> List[str]:
    """Distinct gene names in a GTF, stopping once ``limit`` have been seen.

    Used only to fill in an omitted --gene when the annotation describes exactly one.
    It stops early, so pointing at a whole-genome GTF costs a short read rather than
    a full scan.
    """
    seen: List[str] = []
    try:
        with _open_text(path) as fh:
            for raw in fh:
                if raw.startswith("#"):
                    continue
                attrs = raw.rsplit("\t", 1)[-1]
                for key in ('gene_name "', 'gene_id "'):
                    i = attrs.find(key)
                    if i < 0:
                        continue
                    j = attrs.find('"', i + len(key))
                    if j < 0:
                        continue
                    name = attrs[i + len(key):j]
                    if name and name not in seen:
                        seen.append(name)
                        if len(seen) >= limit:
                            return seen
                    break
    except OSError:
        return []
    return seen
