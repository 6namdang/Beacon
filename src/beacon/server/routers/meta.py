"""Service metadata: health, editor registry, capabilities."""

from __future__ import annotations

from typing import Dict, List

from fastapi import APIRouter

from ... import __version__
from ...editors import EDITORS
from ...screens import NORMALISATION_METHODS
from ..config import get_settings
from ..schemas import EditorOut

router = APIRouter(tags=["meta"])


@router.get("/health")
def health() -> Dict[str, object]:
    s = get_settings()
    return {
        "status": "ok",
        "version": __version__,
        "workspace": str(s.workspace),
        "allow_network": s.allow_network,
        "max_workers": s.max_workers,
        "max_upload_mb": s.max_upload_bytes // 1024**2,
    }


@router.get("/editors", response_model=List[EditorOut])
def list_editors() -> List[EditorOut]:
    seen = {}
    for ed in EDITORS.values():
        if ed.name in seen:
            continue
        seen[ed.name] = EditorOut(
            name=ed.name, kind=ed.kind, base_from=ed.base_from, base_to=ed.base_to,
            window=f"{ed.window[0]}-{ed.window[1]}", pam=ed.pam,
            is_transition=ed.is_transition, notes=ed.notes,
        )
    return sorted(seen.values(), key=lambda e: (e.kind, e.name))


@router.get("/normalisations")
def list_normalisations() -> Dict[str, str]:
    return dict(NORMALISATION_METHODS) if isinstance(NORMALISATION_METHODS, dict) else {
        m: "" for m in NORMALISATION_METHODS
    }
