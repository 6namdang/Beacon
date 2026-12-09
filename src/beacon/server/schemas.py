"""Pydantic request/response models for the BEACON API."""

from __future__ import annotations

import datetime as dt
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field


class ORMModel(BaseModel):
    model_config = ConfigDict(from_attributes=True)


# ------------------------------------------------------------------ projects
class ProjectCreate(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    gene: Optional[str] = Field(default=None, max_length=80)
    transcript_id: Optional[str] = Field(default=None, max_length=80)
    description: str = ""


class ProjectUpdate(BaseModel):
    name: Optional[str] = Field(default=None, min_length=1, max_length=200)
    gene: Optional[str] = None
    transcript_id: Optional[str] = None
    description: Optional[str] = None


class FileOut(ORMModel):
    id: str
    role: str
    filename: str
    size_bytes: int
    n_rows: Optional[int] = None
    created_at: dt.datetime
    columns: List[str] = []
    preview: List[Dict[str, Any]] = []


class ProjectOut(ORMModel):
    id: str
    name: str
    gene: Optional[str] = None
    transcript_id: Optional[str] = None
    description: str = ""
    created_at: dt.datetime
    updated_at: dt.datetime
    n_files: int = 0
    n_runs: int = 0
    latest_run_id: Optional[str] = None
    latest_run_status: Optional[str] = None


class ProjectDetail(ProjectOut):
    files: List[FileOut] = []


# ---------------------------------------------------------------------- runs
class HitConfigIn(BaseModel):
    fdr: float = 0.1
    min_abs_effect: float = 0.5
    min_screens: int = 1
    min_frac_concordant: float = 0.6
    direction: str = "both"
    spatial_fdr: float = 0.1
    domain_fdr: float = 0.1


class RunCreate(BaseModel):
    """Everything the frontend can set for a run.

    File references are project file ids; the server resolves them to paths so a
    client can never name an arbitrary path on the host.
    """

    label: str = ""
    fasta_id: Optional[str] = None
    gtf_id: Optional[str] = None
    library_id: Optional[str] = None
    screens_id: Optional[str] = None
    structure_id: Optional[str] = None
    domains_id: Optional[str] = None
    sites_id: Optional[str] = None
    known_variants_id: Optional[str] = None
    truth_id: Optional[str] = None

    gene: Optional[str] = None
    transcript_id: Optional[str] = None
    editors: List[str] = ["ABE8e", "BE4max"]
    check_pam: bool = True
    structure_chain: Optional[str] = None

    normalisation: Optional[str] = None
    min_screens: int = 1
    coding_only: bool = False
    drop_failed_qc: bool = True
    qc_min_control_auc: float = 0.60
    qc_min_replicate_r: float = 0.10

    hits: HitConfigIn = Field(default_factory=HitConfigIn)
    spatial_radius: float = 12.0
    spatial_sigma: float = 6.0
    n_permutations: int = 2000
    seed: int = 0
    n_narratives: int = 12

    fetch_annotations: bool = False
    uniprot: Optional[str] = None
    llm: bool = False


class RunOut(ORMModel):
    id: str
    project_id: str
    label: str = ""
    status: str
    progress: float = 0.0
    stage: str = "queued"
    error: Optional[str] = None
    created_at: dt.datetime
    started_at: Optional[dt.datetime] = None
    finished_at: Optional[dt.datetime] = None
    duration_s: Optional[float] = None
    summary: Dict[str, Any] = {}


class RunDetail(RunOut):
    config: Dict[str, Any] = {}
    log: str = ""
    tables: List[str] = []


# ------------------------------------------------------------------- results
class TablePage(BaseModel):
    rows: List[Dict[str, Any]]
    total: int
    offset: int
    limit: int
    columns: List[str]


class ResidueDetail(BaseModel):
    protein_pos: int
    bundle: Dict[str, Any]
    narrative: str = ""
    edits: List[Dict[str, Any]] = []
    per_screen: List[Dict[str, Any]] = []


class EditorOut(BaseModel):
    name: str
    kind: str
    base_from: str
    base_to: str
    window: str
    pam: str
    is_transition: bool
    notes: str = ""


class DemoRequest(BaseModel):
    name: str = "Demo project"
    seed: int = 7
    editors: List[str] = ["ABE8e", "BE4max"]
    n_screens_per_editor: int = 2
    include_bad_screen: bool = True
    run: bool = True
