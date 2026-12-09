"""Workspace layout and safe handling of uploaded files."""

from __future__ import annotations

import csv
import io
import json
import os
import re
import shutil
from pathlib import Path
from typing import BinaryIO, Dict, List, Optional, Tuple

from .config import get_settings

_SAFE = re.compile(r"[^A-Za-z0-9._-]+")
#: Extensions we accept. Everything here is plain text or a structure file; we never
#: execute an upload, and nothing is unpacked from an archive.
ALLOWED_SUFFIXES = {
    ".csv", ".tsv", ".txt", ".tab", ".fa", ".fasta", ".fna", ".gtf", ".gff", ".gff3",
    ".pdb", ".cif", ".mmcif", ".ent", ".json", ".yaml", ".yml", ".bed", ".gz",
}


def safe_name(name: str) -> str:
    """Strip any path component and reduce to a conservative character set."""
    base = os.path.basename(str(name or "")).strip() or "upload"
    base = _SAFE.sub("_", base).lstrip(".") or "upload"
    return base[:200]


def project_dir(project_id: str) -> Path:
    p = get_settings().projects_dir / project_id
    (p / "inputs").mkdir(parents=True, exist_ok=True)
    (p / "runs").mkdir(parents=True, exist_ok=True)
    return p


def inputs_dir(project_id: str) -> Path:
    return project_dir(project_id) / "inputs"


def run_dir(project_id: str, run_id: str) -> Path:
    d = project_dir(project_id) / "runs" / run_id
    d.mkdir(parents=True, exist_ok=True)
    return d


def delete_project_dir(project_id: str) -> None:
    d = get_settings().projects_dir / project_id
    if d.exists():
        shutil.rmtree(d, ignore_errors=True)


def resolve_within(root: Path, candidate: str) -> Path:
    """Resolve ``candidate`` and refuse anything that escapes ``root``."""
    root = root.resolve()
    p = (root / candidate).resolve() if not os.path.isabs(candidate) else Path(candidate).resolve()
    if root not in p.parents and p != root:
        raise ValueError(f"path {candidate!r} escapes the workspace")
    return p


def save_upload(project_id: str, filename: str, stream: BinaryIO) -> Tuple[Path, int]:
    """Stream an upload to disk, enforcing the size cap. Returns (path, bytes)."""
    settings = get_settings()
    name = safe_name(filename)
    suffix = "".join(Path(name).suffixes[-2:]).lower()
    if not any(name.lower().endswith(s) for s in ALLOWED_SUFFIXES):
        raise ValueError(
            f"{name!r}: unsupported file type. Allowed: "
            + ", ".join(sorted(ALLOWED_SUFFIXES))
        )
    dest = inputs_dir(project_id) / name
    if dest.exists():
        stem, ext = (name[: -len(suffix)], suffix) if suffix and name.endswith(suffix) else os.path.splitext(name)
        i = 2
        while dest.exists():
            dest = inputs_dir(project_id) / f"{stem}_{i}{ext}"
            i += 1
    total = 0
    chunk = 1024 * 1024
    with open(dest, "wb") as out:
        while True:
            buf = stream.read(chunk)
            if not buf:
                break
            total += len(buf)
            if total > settings.max_upload_bytes:
                out.close()
                dest.unlink(missing_ok=True)
                raise ValueError(
                    f"{name!r} exceeds the {settings.max_upload_bytes // 1024**2} MB upload limit"
                )
            out.write(buf)
    return dest, total


def sniff_table(path: Path, max_preview: int = 8) -> Dict[str, object]:
    """Peek at a delimited file: column names, a few rows, and a row count.

    Never loads the whole file; a genome FASTA or a huge table is summarised cheaply.
    """
    info: Dict[str, object] = {"columns": [], "preview": [], "n_rows": None}
    suffix = path.suffix.lower()
    if suffix in (".fa", ".fasta", ".fna"):
        names = []
        with open(path, "r", errors="replace") as fh:
            for line in fh:
                if line.startswith(">"):
                    names.append(line[1:].strip().split()[0])
                    if len(names) >= 20:
                        break
        info["columns"] = ["contig"]
        info["preview"] = [{"contig": n} for n in names[:max_preview]]
        return info
    if suffix in (".pdb", ".ent", ".cif", ".mmcif"):
        chains, n_atoms = set(), 0
        with open(path, "r", errors="replace") as fh:
            for line in fh:
                if line.startswith(("ATOM", "HETATM")):
                    n_atoms += 1
                    if len(line) > 21:
                        chains.add(line[21])
        info["columns"] = ["atoms", "chains"]
        info["preview"] = [{"atoms": n_atoms, "chains": ",".join(sorted(c for c in chains if c.strip()))}]
        return info
    if suffix in (".gtf", ".gff", ".gff3"):
        feats: Dict[str, int] = {}
        with open(path, "r", errors="replace") as fh:
            for line in fh:
                if line.startswith("#"):
                    continue
                parts = line.split("\t")
                if len(parts) > 2:
                    feats[parts[2]] = feats.get(parts[2], 0) + 1
        info["columns"] = ["feature", "n"]
        info["preview"] = [{"feature": k, "n": v} for k, v in sorted(feats.items(), key=lambda x: -x[1])[:max_preview]]
        return info

    # delimited text
    try:
        with open(path, "r", errors="replace") as fh:
            sample = fh.read(64 * 1024)
            fh.seek(0)
            delim = "\t" if sample.count("\t") > sample.count(",") else ","
            reader = csv.DictReader((l for l in fh if not l.startswith("#")), delimiter=delim)
            cols = reader.fieldnames or []
            rows = []
            for i, row in enumerate(reader):
                if i < max_preview:
                    rows.append({k: v for k, v in row.items() if k})
                if i > 2_000_000:
                    break
            info["columns"] = [c for c in cols if c]
            info["preview"] = rows
            info["n_rows"] = i + 1 if "i" in dir() else len(rows)
    except Exception as exc:
        info["error"] = str(exc)
    return info


def dir_size(path: Path) -> int:
    total = 0
    for root, _dirs, files in os.walk(path):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return total
