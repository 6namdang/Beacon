# BEACON

**B**ase **E**ditor **A**nalysis and **CON**sensus — integrative protein
structure-function analysis of base-editor (BE) tiling libraries and screening
results.

BEACON links mRNA-level base-editing libraries and screen readouts to protein
sequence, structure and annotation, then prioritises and interprets hits in that
context. It is built to run offline from plain tables plus a genome/transcript
model and a structure file.

## Pipeline

| Stage | Module | What it does |
| --- | --- | --- |
| 1 | `beacon.library` | guide library (genome/mRNA space) → protein consequences |
| 2 | `beacon.structure` | PDB/mmCIF parsing, SASA, secondary structure, 3D neighbourhoods |
| 3 | `beacon.annotations` | domains, functional sites, known pathogenic / resistance variants |
| 4 | `beacon.features` | per-residue feature matrix (sequence + structure + annotation) |
| 5 | `beacon.screens` | per-screen QC, normalisation, guide → residue collapse |
| 6 | `beacon.meta` | cross-screen harmonisation, consensus hits, structure-informed expansion |
| 7 | `beacon.enrich` | feature enrichment, spatial hotspots, ML feature importance |
| 8 | `beacon.interpret` | evidence bundles and narrative / LLM-ready summaries |
| 9 | `beacon.report` | single-file interactive HTML portal |

## Status

Under active development. See the commit history for the stage currently landed.

## Install

```bash
uv venv .venv
uv pip install --python .venv/bin/python -e '.[dev]'
```

## License

MIT
