"""Creating, monitoring and cancelling pipeline runs."""

from __future__ import annotations

import asyncio
import datetime as dt
import json
from pathlib import Path
from typing import Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..db import InputFile, Project, Run, RunStatus, get_db, session_scope
from ..jobs import request_cancel, submit
from ..schemas import RunCreate, RunDetail, RunOut
from ..storage import run_dir

router = APIRouter(tags=["runs"])

#: RunCreate field -> PipelineConfig field for the file references.
_FILE_FIELDS = {
    "fasta_id": "fasta", "gtf_id": "gtf", "library_id": "library",
    "screens_id": "screens", "structure_id": "structure", "domains_id": "domains",
    "sites_id": "sites", "known_variants_id": "known_variants", "truth_id": "truth",
}
_REQUIRED = ("fasta", "gtf", "library", "screens")


def _to_out(r: Run) -> RunOut:
    return RunOut(
        id=r.id, project_id=r.project_id, label=r.label, status=r.status.value,
        progress=r.progress, stage=r.stage, error=r.error, created_at=r.created_at,
        started_at=r.started_at, finished_at=r.finished_at, duration_s=r.duration_s,
        summary=r.summary_json or {},
    )


def _detail(r: Run) -> RunDetail:
    tables: List[str] = []
    if r.outdir and Path(r.outdir).exists():
        tables = sorted(p.stem for p in Path(r.outdir).glob("*.csv"))
    return RunDetail(**_to_out(r).model_dump(), config=r.config_json or {},
                     log=r.log or "", tables=tables)


def _resolve_paths(db: Session, project_id: str, body: RunCreate) -> Dict[str, str]:
    """Map project file ids to absolute paths, refusing ids from other projects."""
    paths: Dict[str, str] = {}
    for field, cfg_key in _FILE_FIELDS.items():
        file_id = getattr(body, field, None)
        if not file_id:
            continue
        f = db.get(InputFile, file_id)
        if f is None or f.project_id != project_id:
            raise HTTPException(400, f"{field}: file {file_id} is not in this project")
        if not Path(f.path).exists():
            raise HTTPException(400, f"{field}: {f.filename} is missing from the workspace")
        paths[cfg_key] = f.path
    missing = [k for k in _REQUIRED if k not in paths]
    if missing:
        raise HTTPException(
            400,
            "a run needs " + ", ".join(_REQUIRED) + f"; missing: {', '.join(missing)}. "
            "Upload the files and set their roles first.",
        )
    return paths


@router.post("/projects/{project_id}/runs", response_model=RunDetail, status_code=201)
def create_run(project_id: str, body: RunCreate, db: Session = Depends(get_db)) -> RunDetail:
    project = db.get(Project, project_id)
    if project is None:
        raise HTTPException(404, f"project {project_id} not found")

    paths = _resolve_paths(db, project_id, body)
    cfg = body.model_dump(exclude={*_FILE_FIELDS.keys(), "label"})
    cfg["hits"] = body.hits.model_dump()
    cfg["gene"] = body.gene or project.gene
    cfg["transcript_id"] = body.transcript_id or project.transcript_id
    cfg["_paths"] = paths

    run = Run(
        project_id=project_id,
        label=body.label or f"run {dt.datetime.now().strftime('%Y-%m-%d %H:%M')}",
        config_json=cfg,
        status=RunStatus.queued,
    )
    db.add(run)
    db.commit()
    run.outdir = str(run_dir(project_id, run.id))
    db.commit()
    submit(run.id)
    return _detail(run)


@router.get("/projects/{project_id}/runs", response_model=List[RunOut])
def list_runs(project_id: str, db: Session = Depends(get_db)) -> List[RunOut]:
    rows = db.scalars(
        select(Run).where(Run.project_id == project_id).order_by(Run.created_at.desc())
    ).all()
    return [_to_out(r) for r in rows]


@router.get("/runs", response_model=List[RunOut])
def list_all_runs(limit: int = 50, db: Session = Depends(get_db)) -> List[RunOut]:
    rows = db.scalars(select(Run).order_by(Run.created_at.desc()).limit(limit)).all()
    return [_to_out(r) for r in rows]


@router.get("/runs/{run_id}", response_model=RunDetail)
def get_run(run_id: str, db: Session = Depends(get_db)) -> RunDetail:
    r = db.get(Run, run_id)
    if r is None:
        raise HTTPException(404, f"run {run_id} not found")
    return _detail(r)


@router.post("/runs/{run_id}/cancel", response_model=RunOut)
def cancel_run(run_id: str, db: Session = Depends(get_db)) -> RunOut:
    r = db.get(Run, run_id)
    if r is None:
        raise HTTPException(404, f"run {run_id} not found")
    if r.status in (RunStatus.succeeded, RunStatus.failed, RunStatus.cancelled):
        return _to_out(r)
    request_cancel(run_id)
    if r.status == RunStatus.queued:
        r.status = RunStatus.cancelled
        r.finished_at = dt.datetime.now(dt.timezone.utc)
        db.commit()
    return _to_out(r)


@router.delete("/runs/{run_id}", status_code=204)
def delete_run(run_id: str, db: Session = Depends(get_db)) -> None:
    import shutil

    r = db.get(Run, run_id)
    if r is None:
        raise HTTPException(404, f"run {run_id} not found")
    outdir = r.outdir
    db.delete(r)
    db.commit()
    if outdir and Path(outdir).exists():
        shutil.rmtree(outdir, ignore_errors=True)


@router.get("/runs/{run_id}/events")
async def run_events(run_id: str) -> StreamingResponse:
    """Server-sent events carrying run progress until it reaches a terminal state."""

    async def stream():
        last = None
        for _ in range(3600):  # hard stop after ~1 hour of streaming
            with session_scope() as db:
                r = db.get(Run, run_id)
                if r is None:
                    yield "event: error\ndata: {\"error\":\"run not found\"}\n\n"
                    return
                payload = {
                    "id": r.id, "status": r.status.value, "stage": r.stage,
                    "progress": r.progress, "error": r.error,
                    "duration_s": r.duration_s,
                    "log_tail": "\n".join((r.log or "").splitlines()[-12:]),
                }
                terminal = r.status in (
                    RunStatus.succeeded, RunStatus.failed, RunStatus.cancelled
                )
            blob = json.dumps(payload)
            if blob != last:
                last = blob
                yield f"data: {blob}\n\n"
            if terminal:
                return
            await asyncio.sleep(1.0)

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no",
                 "Connection": "keep-alive"},
    )
