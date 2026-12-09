"""Background execution of pipeline runs.

Runs are CPU-bound, so they execute in a small thread pool rather than in the event
loop. Progress is derived from the stage lines :func:`run_pipeline` already prints,
which keeps the pipeline free of any server-specific callback plumbing.
"""

from __future__ import annotations

import datetime as dt
import io
import threading
import traceback
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional

from .config import get_settings
from .db import Run, RunStatus, session_scope
from .storage import run_dir

#: Pipeline stages in order, with the progress fraction reached once each completes.
STAGES: List[tuple] = [
    ("transcript", 0.08),
    ("library mapping", 0.20),
    ("residue features", 0.34),
    ("screens", 0.48),
    ("aggregation", 0.64),
    ("hits + enrichment", 0.82),
    ("interpretation", 0.92),
    ("report", 1.00),
]
_STAGE_PROGRESS = dict(STAGES)

_executor: Optional[ThreadPoolExecutor] = None
_lock = threading.Lock()
_cancelled: set = set()


def get_executor() -> ThreadPoolExecutor:
    global _executor
    with _lock:
        if _executor is None:
            _executor = ThreadPoolExecutor(
                max_workers=get_settings().max_workers, thread_name_prefix="beacon-run"
            )
    return _executor


def shutdown(wait: bool = False) -> None:
    global _executor
    with _lock:
        if _executor is not None:
            _executor.shutdown(wait=wait, cancel_futures=True)
            _executor = None


def request_cancel(run_id: str) -> None:
    """Mark a run cancelled. A run already past its first stage finishes its work."""
    _cancelled.add(run_id)


class _ProgressWriter(io.TextIOBase):
    """Tees pipeline stdout into the run's log and updates progress per stage line."""

    def __init__(self, run_id: str, flush_every: int = 1):
        self.run_id = run_id
        self.buffer_lines: List[str] = []
        self._pending = ""
        self._since_flush = 0
        self._flush_every = flush_every

    def write(self, s: str) -> int:  # type: ignore[override]
        self._pending += s
        while "\n" in self._pending:
            line, self._pending = self._pending.split("\n", 1)
            self._handle_line(line)
        return len(s)

    def _handle_line(self, line: str) -> None:
        line = line.rstrip()
        if not line:
            return
        self.buffer_lines.append(line)
        stage = None
        if line.startswith("[beacon]"):
            body = line[len("[beacon]"):].strip()
            for name, _frac in STAGES:
                if body.startswith(name):
                    stage = name
                    break
        self._since_flush += 1
        if stage or self._since_flush >= self._flush_every:
            self._since_flush = 0
            self._persist(stage)

    def _persist(self, stage: Optional[str]) -> None:
        with session_scope() as db:
            run = db.get(Run, self.run_id)
            if run is None:
                return
            run.log = "\n".join(self.buffer_lines[-400:])
            if stage:
                run.stage = stage
                run.progress = float(_STAGE_PROGRESS.get(stage, run.progress))
            db.commit()

    def flush(self) -> None:  # type: ignore[override]
        if self._pending.strip():
            self._handle_line(self._pending)
            self._pending = ""
        self._persist(None)


def _build_config(run: Run, outdir: Path):
    """Turn the stored run config into a :class:`PipelineConfig`."""
    from ..meta import HitCallConfig
    from ..pipeline import PipelineConfig

    cfg_in: Dict = dict(run.config_json or {})
    hits_in = dict(cfg_in.pop("hits", {}) or {})
    paths = dict(cfg_in.pop("_paths", {}) or {})

    allowed = {f for f in PipelineConfig.__dataclass_fields__}
    kwargs = {k: v for k, v in cfg_in.items() if k in allowed}
    kwargs.update({k: v for k, v in paths.items() if k in allowed and v})
    kwargs["outdir"] = str(outdir)
    kwargs["cache_dir"] = str(get_settings().cache_dir)
    if not get_settings().allow_network:
        kwargs["fetch_annotations"] = False
    hit_fields = {f for f in HitCallConfig.__dataclass_fields__}
    kwargs["hits"] = HitCallConfig(**{k: v for k, v in hits_in.items() if k in hit_fields})
    return PipelineConfig(**kwargs)


def _execute(run_id: str) -> None:
    from ..pipeline import run_pipeline

    with session_scope() as db:
        run = db.get(Run, run_id)
        if run is None:
            return
        if run_id in _cancelled:
            run.status = RunStatus.cancelled
            run.finished_at = dt.datetime.now(dt.timezone.utc)
            db.commit()
            return
        run.status = RunStatus.running
        run.stage = "starting"
        run.started_at = dt.datetime.now(dt.timezone.utc)
        project_id = run.project_id
        db.commit()

    outdir = run_dir(project_id, run_id)
    writer = _ProgressWriter(run_id)
    try:
        with session_scope() as db:
            cfg = _build_config(db.get(Run, run_id), outdir)
        with redirect_stdout(writer):
            result = run_pipeline(cfg, verbose=True)
        writer.flush()

        summary = {
            "gene": result.gene,
            "transcript_id": result.transcript_id,
            "protein_length": len(result.protein_seq),
            "n_guides": int(len(result.guides)) if result.guides is not None else 0,
            "n_edits": int(len(result.edits)) if result.edits is not None else 0,
            "n_screens": int(len(result.qc)) if result.qc is not None else 0,
            "warnings": list(result.warnings),
            "timings": dict(result.timings),
            "benchmark": dict(result.benchmark or {}),
            **{k: v for k, v in (result.summary or {}).items()},
        }
        tables = sorted(p.stem for p in Path(outdir).glob("*.csv"))
        summary["tables"] = tables
        summary["has_report"] = (Path(outdir) / cfg.report_name).exists()
        summary["report_name"] = cfg.report_name

        with session_scope() as db:
            run = db.get(Run, run_id)
            run.status = RunStatus.cancelled if run_id in _cancelled else RunStatus.succeeded
            run.progress = 1.0
            run.stage = "done"
            run.outdir = str(outdir)
            run.summary_json = _jsonable(summary)
            run.finished_at = dt.datetime.now(dt.timezone.utc)
            db.commit()
    except Exception as exc:
        writer.flush()
        tb = traceback.format_exc(limit=12)
        with session_scope() as db:
            run = db.get(Run, run_id)
            if run is not None:
                run.status = RunStatus.failed
                run.stage = "failed"
                run.error = f"{type(exc).__name__}: {exc}"
                run.log = (run.log or "") + "\n" + tb
                run.finished_at = dt.datetime.now(dt.timezone.utc)
                db.commit()
    finally:
        _cancelled.discard(run_id)


def _jsonable(obj):
    """Make numpy/pandas scalars JSON-safe."""
    import numpy as np

    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        f = float(obj)
        return None if f != f else f
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, float) and obj != obj:
        return None
    if hasattr(obj, "item") and callable(getattr(obj, "item", None)) and not isinstance(obj, (str, bytes)):
        try:
            return _jsonable(obj.item())
        except Exception:
            return str(obj)
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return str(obj)


def submit(run_id: str) -> None:
    """Queue a run for execution."""
    get_executor().submit(_execute, run_id)
