"""BEACON - Base Editor Analysis and CONsensus.

Integrative protein structure-function analysis of base-editor (BE) tiling
libraries and screening results.

Pipeline
--------
1. :mod:`beacon.library`    guide library (mRNA/genome space) -> protein consequences
2. :mod:`beacon.structure`  structure parsing, SASA, contacts, 3D neighbourhoods
3. :mod:`beacon.annotations` domains, known pathogenic / resistance variants, sites
4. :mod:`beacon.features`   per-residue feature matrix (sequence + structure + annotation)
5. :mod:`beacon.screens`    per-screen QC, normalisation, guide -> residue collapse
6. :mod:`beacon.meta`       cross-screen harmonisation, consensus hits, 3D hit expansion
7. :mod:`beacon.enrich`     feature enrichment, spatial hotspots, ML feature importance
8. :mod:`beacon.interpret`  evidence bundles + narrative / LLM-ready summaries
9. :mod:`beacon.report`     single-file interactive HTML portal
"""

from __future__ import annotations

__version__ = "0.1.0"

from .editors import EDITORS, BaseEditor, get_editor  # noqa: F401
from .library import LibraryMapping, load_library, map_library  # noqa: F401
from .seqio import FastaGenome, InMemoryGenome, revcomp, translate  # noqa: F401
from .transcript import (  # noqa: F401
    CONSEQUENCE_SEVERITY,
    Consequence,
    Exon,
    Transcript,
    transcripts_from_gtf,
    worst_consequence,
)

__all__ = [
    "__version__",
    "BaseEditor",
    "EDITORS",
    "get_editor",
    "Transcript",
    "Exon",
    "Consequence",
    "CONSEQUENCE_SEVERITY",
    "worst_consequence",
    "transcripts_from_gtf",
    "FastaGenome",
    "InMemoryGenome",
    "revcomp",
    "translate",
    "load_library",
    "map_library",
    "LibraryMapping",
]
