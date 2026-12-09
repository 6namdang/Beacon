"""SQLite persistence for projects, input files and runs."""

from __future__ import annotations

import datetime as dt
import enum
import json
import uuid
from typing import Any, Dict, Iterator, Optional

from sqlalchemy import (
    JSON, DateTime, Enum, Float, ForeignKey, Integer, String, Text, create_engine, event,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, relationship, sessionmaker

from .config import get_settings


def _uid() -> str:
    return uuid.uuid4().hex[:12]


def _now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


class Base(DeclarativeBase):
    pass


class RunStatus(str, enum.Enum):
    queued = "queued"
    running = "running"
    succeeded = "succeeded"
    failed = "failed"
    cancelled = "cancelled"


#: Roles an uploaded file can play in a run. ``screen`` files are referenced by the
#: manifest; everything else is passed straight to :class:`PipelineConfig`.
FILE_ROLES = (
    "fasta", "gtf", "library", "screens", "screen",
    "structure", "domains", "sites", "known_variants", "truth", "other",
)


class Project(Base):
    __tablename__ = "projects"

    id: Mapped[str] = mapped_column(String(16), primary_key=True, default=_uid)
    name: Mapped[str] = mapped_column(String(200))
    gene: Mapped[Optional[str]] = mapped_column(String(80), default=None)
    transcript_id: Mapped[Optional[str]] = mapped_column(String(80), default=None)
    description: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=_now)
    updated_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True), default=_now, onupdate=_now
    )

    files: Mapped[list["InputFile"]] = relationship(
        back_populates="project", cascade="all, delete-orphan", order_by="InputFile.created_at"
    )
    runs: Mapped[list["Run"]] = relationship(
        back_populates="project", cascade="all, delete-orphan", order_by="Run.created_at.desc()"
    )


class InputFile(Base):
    __tablename__ = "input_files"

    id: Mapped[str] = mapped_column(String(16), primary_key=True, default=_uid)
    project_id: Mapped[str] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"))
    role: Mapped[str] = mapped_column(String(32))
    filename: Mapped[str] = mapped_column(String(300))
    path: Mapped[str] = mapped_column(Text)
    size_bytes: Mapped[int] = mapped_column(Integer, default=0)
    n_rows: Mapped[Optional[int]] = mapped_column(Integer, default=None)
    columns_json: Mapped[Optional[str]] = mapped_column(Text, default=None)
    preview_json: Mapped[Optional[str]] = mapped_column(Text, default=None)
    created_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=_now)

    project: Mapped[Project] = relationship(back_populates="files")

    @property
    def columns(self) -> list:
        return json.loads(self.columns_json) if self.columns_json else []

    @property
    def preview(self) -> list:
        return json.loads(self.preview_json) if self.preview_json else []


class Run(Base):
    __tablename__ = "runs"

    id: Mapped[str] = mapped_column(String(16), primary_key=True, default=_uid)
    project_id: Mapped[str] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"))
    label: Mapped[str] = mapped_column(String(200), default="")
    status: Mapped[RunStatus] = mapped_column(Enum(RunStatus), default=RunStatus.queued)
    progress: Mapped[float] = mapped_column(Float, default=0.0)
    stage: Mapped[str] = mapped_column(String(80), default="queued")
    config_json: Mapped[Dict[str, Any]] = mapped_column(JSON, default=dict)
    summary_json: Mapped[Dict[str, Any]] = mapped_column(JSON, default=dict)
    log: Mapped[str] = mapped_column(Text, default="")
    error: Mapped[Optional[str]] = mapped_column(Text, default=None)
    outdir: Mapped[Optional[str]] = mapped_column(Text, default=None)
    created_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=_now)
    started_at: Mapped[Optional[dt.datetime]] = mapped_column(DateTime(timezone=True), default=None)
    finished_at: Mapped[Optional[dt.datetime]] = mapped_column(DateTime(timezone=True), default=None)

    project: Mapped[Project] = relationship(back_populates="runs")

    @property
    def duration_s(self) -> Optional[float]:
        if not self.started_at:
            return None
        end = self.finished_at or _now()
        start = self.started_at
        if start.tzinfo is None:
            start = start.replace(tzinfo=dt.timezone.utc)
        if end.tzinfo is None:
            end = end.replace(tzinfo=dt.timezone.utc)
        return round((end - start).total_seconds(), 2)


_engine = None
_SessionLocal = None


def init_engine(db_path: Optional[str] = None):
    """Create the engine and tables. Safe to call repeatedly."""
    global _engine, _SessionLocal
    if _engine is not None:
        return _engine
    path = db_path or str(get_settings().db_path)
    _engine = create_engine(
        f"sqlite:///{path}",
        future=True,
        connect_args={"check_same_thread": False, "timeout": 30},
    )

    @event.listens_for(_engine, "connect")
    def _pragmas(dbapi_conn, _record):  # pragma: no cover - driver level
        cur = dbapi_conn.cursor()
        # WAL lets the worker thread write while the API thread reads.
        cur.execute("PRAGMA journal_mode=WAL")
        cur.execute("PRAGMA foreign_keys=ON")
        cur.execute("PRAGMA busy_timeout=30000")
        cur.close()

    Base.metadata.create_all(_engine)
    _SessionLocal = sessionmaker(bind=_engine, expire_on_commit=False, future=True)
    return _engine


def session_scope() -> Session:
    """A new session; caller is responsible for closing it."""
    if _SessionLocal is None:
        init_engine()
    return _SessionLocal()  # type: ignore[misc]


def get_db() -> Iterator[Session]:
    """FastAPI dependency."""
    db = session_scope()
    try:
        yield db
    finally:
        db.close()
