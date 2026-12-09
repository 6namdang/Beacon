"""Projects and their input files."""

from __future__ import annotations

import json
from typing import List, Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..db import FILE_ROLES, InputFile, Project, Run, get_db
from ..schemas import FileOut, ProjectCreate, ProjectDetail, ProjectOut, ProjectUpdate
from ..storage import delete_project_dir, inputs_dir, save_upload, sniff_table

router = APIRouter(prefix="/projects", tags=["projects"])


def _to_out(p: Project) -> ProjectOut:
    latest = p.runs[0] if p.runs else None
    return ProjectOut(
        id=p.id, name=p.name, gene=p.gene, transcript_id=p.transcript_id,
        description=p.description, created_at=p.created_at, updated_at=p.updated_at,
        n_files=len(p.files), n_runs=len(p.runs),
        latest_run_id=latest.id if latest else None,
        latest_run_status=latest.status.value if latest else None,
    )


def _file_out(f: InputFile) -> FileOut:
    return FileOut(
        id=f.id, role=f.role, filename=f.filename, size_bytes=f.size_bytes,
        n_rows=f.n_rows, created_at=f.created_at, columns=f.columns, preview=f.preview,
    )


def _get_project(db: Session, project_id: str) -> Project:
    p = db.get(Project, project_id)
    if p is None:
        raise HTTPException(404, f"project {project_id} not found")
    return p


@router.get("", response_model=List[ProjectOut])
def list_projects(db: Session = Depends(get_db)) -> List[ProjectOut]:
    rows = db.scalars(select(Project).order_by(Project.updated_at.desc())).all()
    return [_to_out(p) for p in rows]


@router.post("", response_model=ProjectDetail, status_code=201)
def create_project(body: ProjectCreate, db: Session = Depends(get_db)) -> ProjectDetail:
    p = Project(name=body.name, gene=body.gene, transcript_id=body.transcript_id,
                description=body.description)
    db.add(p)
    db.commit()
    inputs_dir(p.id)
    return ProjectDetail(**_to_out(p).model_dump(), files=[])


@router.get("/{project_id}", response_model=ProjectDetail)
def get_project(project_id: str, db: Session = Depends(get_db)) -> ProjectDetail:
    p = _get_project(db, project_id)
    return ProjectDetail(**_to_out(p).model_dump(), files=[_file_out(f) for f in p.files])


@router.patch("/{project_id}", response_model=ProjectDetail)
def update_project(project_id: str, body: ProjectUpdate,
                   db: Session = Depends(get_db)) -> ProjectDetail:
    p = _get_project(db, project_id)
    for field, value in body.model_dump(exclude_unset=True).items():
        setattr(p, field, value)
    db.commit()
    return ProjectDetail(**_to_out(p).model_dump(), files=[_file_out(f) for f in p.files])


@router.delete("/{project_id}", status_code=204)
def delete_project(project_id: str, db: Session = Depends(get_db)) -> None:
    p = _get_project(db, project_id)
    db.delete(p)
    db.commit()
    delete_project_dir(project_id)


@router.post("/{project_id}/files", response_model=List[FileOut], status_code=201)
async def upload_files(
    project_id: str,
    files: List[UploadFile] = File(...),
    roles: Optional[str] = Form(None),
    db: Session = Depends(get_db),
) -> List[FileOut]:
    """Upload one or more input files.

    ``roles`` is a JSON list parallel to ``files`` (or a single role applied to all).
    """
    p = _get_project(db, project_id)
    role_list: List[str] = []
    if roles:
        try:
            parsed = json.loads(roles)
            role_list = parsed if isinstance(parsed, list) else [str(parsed)] * len(files)
        except json.JSONDecodeError:
            role_list = [roles] * len(files)
    if len(role_list) < len(files):
        role_list += ["other"] * (len(files) - len(role_list))

    out: List[FileOut] = []
    for upload, role in zip(files, role_list):
        role = role if role in FILE_ROLES else "other"
        try:
            path, size = save_upload(project_id, upload.filename or "upload", upload.file)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        info = sniff_table(path)
        rec = InputFile(
            project_id=p.id, role=role, filename=path.name, path=str(path), size_bytes=size,
            n_rows=info.get("n_rows"),
            columns_json=json.dumps(info.get("columns") or []),
            preview_json=json.dumps(info.get("preview") or [], default=str),
        )
        db.add(rec)
        out.append(rec)
    db.commit()
    return [_file_out(f) for f in out]


@router.patch("/{project_id}/files/{file_id}", response_model=FileOut)
def set_file_role(project_id: str, file_id: str, role: str,
                  db: Session = Depends(get_db)) -> FileOut:
    f = db.get(InputFile, file_id)
    if f is None or f.project_id != project_id:
        raise HTTPException(404, "file not found in this project")
    if role not in FILE_ROLES:
        raise HTTPException(400, f"role must be one of {', '.join(FILE_ROLES)}")
    f.role = role
    db.commit()
    return _file_out(f)


@router.delete("/{project_id}/files/{file_id}", status_code=204)
def delete_file(project_id: str, file_id: str, db: Session = Depends(get_db)) -> None:
    import os

    f = db.get(InputFile, file_id)
    if f is None or f.project_id != project_id:
        raise HTTPException(404, "file not found in this project")
    try:
        os.remove(f.path)
    except OSError:
        pass
    db.delete(f)
    db.commit()
