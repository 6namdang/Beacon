"""One-click demo: simulate a dataset, register it as a project, and run it."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from ..db import InputFile, Project, Run, RunStatus, get_db
from ..jobs import submit
from ..schemas import DemoRequest
from ..storage import inputs_dir, run_dir, sniff_table

router = APIRouter(tags=["demo"])

#: Which simulated artefact becomes which input role.
_ROLE_BY_KEY = {
    "fasta": "fasta", "gtf": "gtf", "library": "library", "manifest": "screens",
    "structure": "structure", "domains": "domains", "sites": "sites",
    "known_variants": "known_variants", "truth": "truth",
}


@router.post("/demo", status_code=201)
def create_demo(body: DemoRequest, db: Session = Depends(get_db)) -> Dict[str, object]:
    """Build a synthetic project so the platform can be explored without real data.

    The simulated screens include one that deliberately fails QC, so the QC gate and
    the cross-screen consensus both have something real to do.
    """
    from ...simulate import simulate_dataset

    project = Project(
        name=body.name, gene="DEMOK1",
        description="Synthetic base-editor tiling screens with known ground truth.",
    )
    db.add(project)
    db.commit()

    target = inputs_dir(project.id)
    try:
        sim = simulate_dataset(
            str(target), seed=body.seed, editors=tuple(body.editors),
            n_screens_per_editor=body.n_screens_per_editor,
            include_bad_screen=body.include_bad_screen,
        )
    except Exception as exc:
        db.delete(project)
        db.commit()
        raise HTTPException(500, f"simulation failed: {exc}") from exc

    project.transcript_id = str(sim.meta.get("transcript_id") or "")
    project.gene = str(sim.meta.get("gene") or "DEMOK1")

    registered: Dict[str, str] = {}
    for key, path in sim.paths.items():
        role = _ROLE_BY_KEY.get(key, "screen" if key.startswith("screen:") else "other")
        p = Path(path)
        if not p.exists():
            continue
        info = sniff_table(p)
        rec = InputFile(
            project_id=project.id, role=role, filename=p.name, path=str(p),
            size_bytes=p.stat().st_size, n_rows=info.get("n_rows"),
            columns_json=json.dumps(info.get("columns") or []),
            preview_json=json.dumps(info.get("preview") or [], default=str),
        )
        db.add(rec)
        db.flush()
        if role in ("fasta", "gtf", "library", "screens", "structure", "domains",
                    "sites", "known_variants", "truth"):
            registered[role] = rec.id
    db.commit()

    run_id = None
    if body.run:
        missing = [r for r in ("fasta", "gtf", "library", "screens") if r not in registered]
        if missing:
            raise HTTPException(500, f"simulation did not produce {', '.join(missing)}")
        cfg = {
            "gene": project.gene,
            "transcript_id": project.transcript_id,
            "editors": list(body.editors),
            "check_pam": True,
            "min_screens": 1,
            "coding_only": False,
            "drop_failed_qc": True,
            "qc_min_control_auc": 0.60,
            "qc_min_replicate_r": 0.10,
            "spatial_radius": 12.0,
            "spatial_sigma": 6.0,
            "n_permutations": 2000,
            "seed": body.seed,
            "n_narratives": 12,
            "fetch_annotations": False,
            "llm": False,
            "hits": {"fdr": 0.1, "min_abs_effect": 0.5, "min_screens": 1,
                     "min_frac_concordant": 0.6, "direction": "both",
                     "spatial_fdr": 0.1, "domain_fdr": 0.1},
            "_paths": {role: db.get(InputFile, fid).path for role, fid in registered.items()},
        }
        run = Run(project_id=project.id, label="demo run", config_json=cfg,
                  status=RunStatus.queued)
        db.add(run)
        db.commit()
        run.outdir = str(run_dir(project.id, run.id))
        db.commit()
        submit(run.id)
        run_id = run.id

    return {
        "project_id": project.id,
        "run_id": run_id,
        "files": registered,
        "meta": {k: v for k, v in sim.meta.items() if isinstance(v, (str, int, float, bool))},
    }
