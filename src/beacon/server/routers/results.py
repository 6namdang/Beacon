"""Serving the tables, structures and interpretations a finished run produced."""

from __future__ import annotations

import json
import math
import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import FileResponse, PlainTextResponse, Response
from sqlalchemy.orm import Session

from ..db import InputFile, Run, RunStatus, get_db
from ..schemas import ResidueDetail, TablePage

router = APIRouter(prefix="/runs/{run_id}", tags=["results"])

#: Tables the API will serve. Anything else on disk stays private.
SERVABLE = {
    "hits", "variants", "edits", "guides", "guide_residue", "residue_features",
    "per_screen", "qc", "consensus", "rra", "spatial", "domain_burden",
    "enrichment", "categorical", "model_importance", "known_overlap",
    "library_summary",
}


def _run_or_404(db: Session, run_id: str) -> Run:
    r = db.get(Run, run_id)
    if r is None:
        raise HTTPException(404, f"run {run_id} not found")
    return r


def _outdir(run: Run) -> Path:
    if not run.outdir:
        raise HTTPException(409, "this run has no output directory yet")
    p = Path(run.outdir)
    if not p.exists():
        raise HTTPException(404, "run outputs are no longer on disk")
    return p


@lru_cache(maxsize=48)
def _read_csv_cached(path: str, mtime: float, size: int) -> pd.DataFrame:
    """Cache by (path, mtime, size) so a rerun invalidates the entry."""
    return pd.read_csv(path)


def _load(run: Run, name: str) -> pd.DataFrame:
    if name not in SERVABLE:
        raise HTTPException(404, f"unknown table {name!r}")
    p = _outdir(run) / f"{name}.csv"
    if not p.exists():
        raise HTTPException(404, f"this run produced no {name} table")
    st = p.stat()
    return _read_csv_cached(str(p), st.st_mtime, st.st_size)


def _jsonable_records(df: pd.DataFrame) -> List[Dict[str, Any]]:
    """Convert to records with NaN/Inf replaced by None so the JSON is valid."""
    out = df.replace({np.nan: None, np.inf: None, -np.inf: None})
    records = out.to_dict("records")
    for row in records:
        for k, v in list(row.items()):
            if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
                row[k] = None
            elif isinstance(v, (np.integer,)):
                row[k] = int(v)
            elif isinstance(v, (np.floating,)):
                f = float(v)
                row[k] = None if (math.isnan(f) or math.isinf(f)) else f
            elif isinstance(v, (np.bool_,)):
                row[k] = bool(v)
    return records


@router.get("/tables", response_model=List[str])
def list_tables(run_id: str, db: Session = Depends(get_db)) -> List[str]:
    run = _run_or_404(db, run_id)
    if not run.outdir or not Path(run.outdir).exists():
        return []
    return sorted(p.stem for p in Path(run.outdir).glob("*.csv") if p.stem in SERVABLE)


@router.get("/tables/{name}", response_model=TablePage)
def get_table(
    run_id: str,
    name: str,
    offset: int = Query(0, ge=0),
    limit: int = Query(200, ge=1, le=5000),
    sort: Optional[str] = None,
    order: str = Query("asc", pattern="^(asc|desc)$"),
    q: Optional[str] = Query(None, description="free-text filter across all columns"),
    where: Optional[str] = Query(
        None, description='JSON object of column filters, e.g. {"is_hit": true, "tier": "consensus"}'
    ),
    columns: Optional[str] = Query(None, description="comma-separated column subset"),
    db: Session = Depends(get_db),
) -> TablePage:
    run = _run_or_404(db, run_id)
    df = _load(run, name)

    if where:
        try:
            filters = json.loads(where)
        except json.JSONDecodeError as exc:
            raise HTTPException(400, f"where is not valid JSON: {exc}") from exc
        for col, val in (filters or {}).items():
            if col not in df.columns:
                continue
            if isinstance(val, dict):            # range filter {"min":..,"max":..}
                series = pd.to_numeric(df[col], errors="coerce")
                if val.get("min") is not None:
                    df = df[series >= float(val["min"])]
                    series = pd.to_numeric(df[col], errors="coerce")
                if val.get("max") is not None:
                    df = df[series <= float(val["max"])]
            elif isinstance(val, list):
                df = df[df[col].astype(str).isin([str(v) for v in val])]
            elif isinstance(val, bool):
                df = df[df[col].astype(str).str.lower().isin([str(val).lower()])]
            else:
                df = df[df[col].astype(str) == str(val)]

    if q:
        needle = q.strip().lower()
        mask = pd.Series(False, index=df.index)
        for col in df.columns:
            mask |= df[col].astype(str).str.lower().str.contains(needle, na=False, regex=False)
        df = df[mask]

    if sort and sort in df.columns:
        df = df.sort_values(sort, ascending=(order == "asc"), kind="mergesort",
                            na_position="last")

    total = int(len(df))
    if columns:
        wanted = [c.strip() for c in columns.split(",") if c.strip() in df.columns]
        if wanted:
            df = df[wanted]
    page = df.iloc[offset: offset + limit]
    return TablePage(
        rows=_jsonable_records(page), total=total, offset=offset, limit=limit,
        columns=[str(c) for c in df.columns],
    )


@router.get("/landscape")
def landscape(run_id: str, db: Session = Depends(get_db)) -> Dict[str, Any]:
    """Compact payload for the protein-wide view: every residue, plus domain blocks.

    The row set is the full 1..L protein, not just the residues a guide reached, so
    the frontend can draw coverage gaps -- which positions the library cannot edit is
    itself a result. Residues with no screen data carry nulls and ``covered: false``.
    """
    run = _run_or_404(db, run_id)
    hits = _load(run, "hits")
    try:
        rf = _load(run, "residue_features")
    except HTTPException:
        rf = pd.DataFrame({"protein_pos": hits.get("protein_pos", pd.Series(dtype=int))})

    protein_length = int(
        (run.summary_json or {}).get("protein_length")
        or (rf["protein_pos"].max() if len(rf) else 0)
        or (hits["protein_pos"].max() if len(hits) else 0)
    )

    base_cols = [c for c in ("protein_pos", "aa", "domain", "rsa", "ss3", "plddt",
                             "destab_score", "mechanism", "conservation")
                 if c in rf.columns]
    base = rf[base_cols].copy() if base_cols else pd.DataFrame({"protein_pos": []})
    if protein_length:
        spine = pd.DataFrame({"protein_pos": range(1, protein_length + 1)})
        base = spine.merge(base, on="protein_pos", how="left")

    hit_cols = [c for c in ("protein_pos", "z_meta", "effect_meta", "fdr_meta",
                            "hit_tier", "tier", "is_hit", "n_screens",
                            "frac_concordant", "spatial_z", "spatial_fdr",
                            "priority_score", "direction", "rra_fdr",
                            # Whose statistic this is. A hit whose every edit is
                            # silent inherits its numbers from a residue co-edited
                            # by the same guide, and cannot itself cause the
                            # phenotype; the frontend has to be able to say so.
                            "attribution", "driver_positions")
                if c in hits.columns]
    merged = base.merge(hits[hit_cols], on="protein_pos", how="left",
                        suffixes=("", "_hit"))
    merged["covered"] = merged["z_meta"].notna() if "z_meta" in merged.columns else False
    if "is_hit" in merged.columns:
        merged["is_hit"] = merged["is_hit"].fillna(False).astype(bool)
    if "hit_tier" in merged.columns:
        merged["hit_tier"] = merged["hit_tier"].fillna("not_covered")
    if "attribution" in merged.columns:
        merged["attribution"] = merged["attribution"].where(
            merged["attribution"].notna(), None)
    if "driver_positions" in merged.columns:
        # Stored as a ";"-joined string; give the client a list, and distinguish
        # "no driver was found" from "we did not look".
        merged["driver_positions"] = [
            [int(x) for x in str(v).split(";") if x.strip().isdigit()]
            if isinstance(v, str) and v.strip() else []
            for v in merged["driver_positions"]
        ]

    payload: Dict[str, Any] = {
        "residues": _jsonable_records(merged),
        "protein_length": protein_length,
        "gene": (run.summary_json or {}).get("gene", ""),
        "transcript_id": (run.summary_json or {}).get("transcript_id", ""),
        "n_covered": int(merged["covered"].sum()) if "covered" in merged else 0,
        "n_inherited": (
            int(((merged.get("attribution") == "inherited")
                 & merged.get("is_hit", False)).sum())
            if "attribution" in merged.columns else 0
        ),
    }

    # contiguous domain blocks, skipping blanks and NaN
    domains: List[Dict[str, Any]] = []
    if "domain" in rf.columns:
        cur: Optional[Dict[str, Any]] = None
        for _, row in rf[["protein_pos", "domain"]].sort_values("protein_pos").iterrows():
            raw = row["domain"]
            nm = "" if raw is None or (isinstance(raw, float) and math.isnan(raw)) else str(raw).strip()
            if nm.lower() in ("", "nan", "none"):
                cur = None
                continue
            pos = int(row["protein_pos"])
            if cur and cur["name"] == nm and pos == cur["end"] + 1:
                cur["end"] = pos
            else:
                cur = {"name": nm, "start": pos, "end": pos}
                domains.append(cur)
    payload["domains"] = domains

    try:
        ps = _load(run, "per_screen")
        keep = [c for c in ("screen_id", "protein_pos", "effect", "z", "n_guides",
                            "editor", "cell_line") if c in ps.columns]
        payload["per_screen"] = _jsonable_records(ps[keep])
        payload["screens"] = sorted(ps["screen_id"].astype(str).unique().tolist())
    except HTTPException:
        payload["per_screen"] = []
        payload["screens"] = []
    return payload


@router.get("/residues/{protein_pos}", response_model=ResidueDetail)
def residue_detail(run_id: str, protein_pos: int, db: Session = Depends(get_db)) -> ResidueDetail:
    """Full evidence for one residue, rebuilt from the run's persisted tables."""
    from ...interpret import build_evidence_bundle, narrate_residue
    from ..jobs import _jsonable

    run = _run_or_404(db, run_id)
    hits = _load(run, "hits")

    def opt(name: str) -> Optional[pd.DataFrame]:
        try:
            return _load(run, name)
        except HTTPException:
            return None

    variants = opt("variants")
    rf = opt("residue_features")
    per_screen = opt("per_screen")
    try:
        bundle = build_evidence_bundle(
            int(protein_pos), hits, variants=variants, residue_features=rf,
            per_screen=per_screen,
            gene=(run.summary_json or {}).get("gene"),
            transcript_id=(run.summary_json or {}).get("transcript_id"),
        )
        narrative = narrate_residue(bundle)
    except Exception as exc:
        raise HTTPException(400, f"could not build evidence for residue {protein_pos}: {exc}")

    edits: List[Dict[str, Any]] = []
    if variants is not None and "protein_pos" in variants.columns:
        edits = _jsonable_records(variants[variants["protein_pos"] == protein_pos])
    screens: List[Dict[str, Any]] = []
    if per_screen is not None and "protein_pos" in per_screen.columns:
        screens = _jsonable_records(per_screen[per_screen["protein_pos"] == protein_pos])

    return ResidueDetail(
        protein_pos=int(protein_pos), bundle=_jsonable(bundle), narrative=narrative,
        edits=edits, per_screen=screens,
    )


@router.get("/narratives")
def narratives(run_id: str, db: Session = Depends(get_db)) -> List[Dict[str, Any]]:
    run = _run_or_404(db, run_id)
    path = _outdir(run) / "run.json"
    if not path.exists():
        return []
    try:
        meta = json.loads(path.read_text())
    except json.JSONDecodeError:
        return []
    return meta.get("narratives", []) or []


@router.get("/summary")
def summary(run_id: str, db: Session = Depends(get_db)) -> Dict[str, Any]:
    run = _run_or_404(db, run_id)
    out = dict(run.summary_json or {})
    path = Path(run.outdir or "") / "run.json"
    if path.exists():
        try:
            out["run_meta"] = json.loads(path.read_text())
        except json.JSONDecodeError:
            pass
    return out


@router.get("/structure", response_class=PlainTextResponse)
def structure(run_id: str, db: Session = Depends(get_db)) -> PlainTextResponse:
    """The structure file this run used, as text, for the 3D viewer."""
    run = _run_or_404(db, run_id)
    cfg = run.config_json or {}
    path = (cfg.get("_paths") or {}).get("structure")
    if not path or not os.path.exists(path):
        raise HTTPException(404, "this run used no structure")
    fmt = "cif" if str(path).lower().endswith((".cif", ".mmcif")) else "pdb"
    text = Path(path).read_text(errors="replace")
    return PlainTextResponse(text, headers={"X-Structure-Format": fmt})


@router.get("/report", response_class=Response)
def report(run_id: str, db: Session = Depends(get_db)) -> Response:
    run = _run_or_404(db, run_id)
    name = (run.summary_json or {}).get("report_name", "beacon_report.html")
    p = _outdir(run) / name
    if not p.exists():
        raise HTTPException(404, "this run produced no report")
    return Response(p.read_text(errors="replace"), media_type="text/html")


@router.get("/download/{name}")
def download_table(run_id: str, name: str, db: Session = Depends(get_db)) -> FileResponse:
    run = _run_or_404(db, run_id)
    if name not in SERVABLE:
        raise HTTPException(404, f"unknown table {name!r}")
    p = _outdir(run) / f"{name}.csv"
    if not p.exists():
        raise HTTPException(404, f"this run produced no {name} table")
    return FileResponse(p, media_type="text/csv", filename=f"{run_id}_{name}.csv")
