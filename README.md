<img src="assets/logo.png" alt="" width="120" align="left">

# BEACON

**B**ase **E**ditor **A**nalysis and **CON**sensus — integrative protein
structure-function analysis of base-editor (BE) tiling libraries and screening results.

BE tiling mutagenesis introduces transition variants (A→G, C→T) across a gene, letting
you interrogate splice-altering, nonsense and missense mutations at scale. Interpreting
the result normally means ad-hoc scripting to join three incompatible things — an
mRNA-level guide library, the protein-level mutations it actually produces, and an
atomic-resolution structure — and then doing it again for every screen, editor and cell
line. BEACON is that work, done once and tested.

<br clear="left">

It answers two questions directly:

- **Are the edits unfolding the protein, or hitting a functional site?** Every called
  hit gets a mechanism (truncating, splice-disrupting, destabilizing, active site,
  ligand pocket, interface, buried-tolerated, surface-tolerated) derived from solvent
  accessibility, secondary structure, contacts and annotation — and the run reports the
  balance across the gene rather than leaving you to eyeball it.
- **Which edits recapitulate known drug-resistant or clinically actionable variants?**
  Each edit's protein consequence is matched against a variant catalogue, both at the
  position and as an exact substitution, so "this guide reproduces M25V" is a result,
  not a manual lookup.

Everything runs offline from plain tables plus a genome/transcript model and a structure
file. Network access (UniProt, AlphaFold) is opt-in and never required.

## Quick start

```bash
pip install -e .
```

```bash
beacon demo -o ./beacon-demo
```

That simulates a complete dataset — genome, two-exon minus-strand transcript, tiling
library, four working screens plus one deliberately broken one, a structure with a real
hydrophobic core, a variant catalogue and a ground-truth table — then runs the whole
pipeline on it and writes an interactive HTML report. It takes a few seconds and needs
no input of your own.

On your own data, put the files in a folder and point at it:

```bash
beacon run ./braf-screen -g BRAF
```

BEACON works out what each file is. A `.fa` is the genome, a `.gtf` the annotation,
a `.pdb` or `.cif` the structure; the tables are told apart by their columns, so a
file with `guide_id` is the library, one with `screen_id` and `path` the manifest,
one with `protein_change` and `significance` the variant catalogue. It prints what it
found before it runs. Index files, reports and notes in the folder are ignored, and
the per-screen readouts the manifest points at are not mistaken for a second library.

If the annotation covers one gene, `-g` is optional too:

```bash
beacon run ./braf-screen
```

Loose files work the same way, in any order:

```bash
beacon run genome.fa gencode.gtf guides.csv screens.csv AF-P15056-F1.pdb clinvar.csv -g BRAF
```

Nothing is hidden: every role still has a flag, and a flag always beats detection.
Use one when a folder holds two candidates for the same role, or to be explicit:

```bash
beacon run ./braf-screen -g BRAF --structure 1uwh.pdb -o ./out
```

## The web platform

The CLI writes a report; the platform keeps the analysis live. `beacon-serve` runs a
single process that serves both a REST API and a web UI, so nothing needs to be
rebuilt or re-exported to look at a result again.

```bash
uv pip install -e '.[server]'
beacon-serve
```

Then open <http://127.0.0.1:8000>. There is no build step: the UI ships prebuilt
inside the package.

A **project** holds the inputs for one target — guide library, screen manifest, genome
FASTA, GTF, and optionally a structure, domain track, functional sites and known
variants. A **run** is one analysis over those inputs, with its own configuration,
log and results. Projects keep their runs, so you can change the FDR or add a
structure and compare against what you had before.

The UI is organised around the questions rather than around the output files:

- an **editing landscape** — one needle per residue over a domain track, with zoom,
  and a greyed baseline for residues no guide reaches, so coverage gaps never read
  as negative results;
- a **per-screen heatmap** showing whether a consensus call rests on every screen or
  is carried by one;
- a **3D structure** coloured by effect, hit tier, burial or pLDDT, clickable;
- a **residue drawer** — click any residue for its combined statistics, per-screen
  evidence, structural features, the guides that reach it, and the written
  interpretation with its caveats;
- **sortable, filterable tables** for every stage, each exportable as CSV.

Click a residue anywhere — plot, heatmap, structure or table — and the whole view
follows. The URL carries the tab and the selected residue, so a specific residue in a
specific run is a link you can send to a collaborator.

### API

Every screen is backed by a documented REST endpoint; interactive docs are at
`/api/docs`. Runs execute in a worker thread and stream progress over
server-sent events (`GET /api/runs/{id}/events`), so the pipeline can be driven from a
notebook or a workflow engine just as easily as from the browser:

```bash
curl -X POST localhost:8000/api/projects -H 'content-type: application/json' \
     -d '{"name":"BRAF tiling","gene":"BRAF"}'
curl -X POST localhost:8000/api/demo          # simulated dataset, end to end
```

Uploads are referenced by project file id rather than by host path, are checked
against an extension allow-list and a size cap, and are resolved inside the project
directory, so an API client cannot reach the rest of the filesystem. Outbound network
fetches (UniProt, AlphaFold) stay off unless started with `--allow-network`.

### Developing the UI

The UI is a React + TypeScript single-page app under `frontend/`, built with Vite and
Tailwind. It is only needed to change the interface:

```bash
cd frontend && npm install
npm run dev     # Vite dev server on :5173, proxying /api to :8000
npm run build   # writes into src/beacon/server/static/, which is committed
```

## What a run produces

`run.json` plus a CSV per stage (`edits`, `guides`, `guide_residue`, `residue_features`,
`variants`, `per_screen`, `qc`, `consensus`, `rra`, `spatial`, `domain_burden`, `hits`,
`enrichment`, `known_overlap`), and `beacon_report.html` — one self-contained file with
a needle plot over a domain track, a residue × screen heatmap, sortable hit tables,
per-residue narratives and a 3D structure panel. The only external asset is the 3Dmol
viewer, and the report degrades gracefully to a message if it can't be fetched.

## Pipeline

| Stage | Module | What it does |
| --- | --- | --- |
| 1 | `beacon.transcript`, `beacon.seqio` | genomic ↔ CDS ↔ protein coordinates, consequence calling, HGVS |
| 2 | `beacon.editors` | 14 built-in editors (ABE/CBE windows, PAMs, per-position activity priors) |
| 3 | `beacon.library` | guide library → edits → protein consequences → weighted guide→residue edges |
| 4 | `beacon.structure` | PDB/mmCIF parsing, Shrake–Rupley SASA, DSSP-like secondary structure, contacts, depth, pLDDT |
| 5 | `beacon.annotations` | domains, functional sites, known pathogenic / resistance variants |
| 6 | `beacon.features` | per-residue feature matrix and an interpretable destabilization prior |
| 7 | `beacon.screens` | per-screen normalisation, QC, guide → residue collapse |
| 8 | `beacon.meta` | cross-screen meta-analysis, rank aggregation, 3D hotspots, domain burden, tiered hit calling |
| 9 | `beacon.enrich` | which protein features are enriched among hits |
| 10 | `beacon.interpret` | evidence bundles, caveats, narratives, optional Claude synthesis |
| 11 | `beacon.report` | single-file interactive HTML portal |
| — | `beacon.benchmark` | scoring against ground truth |
| — | `beacon.simulate` | synthetic dataset with known answers |

Each stage is also a subcommand (`beacon map`, `beacon annotate`, `beacon screens`,
`beacon aggregate`, `beacon hits`, `beacon enrich`, `beacon interpret`, `beacon report`,
`beacon benchmark`), so you can rerun one step without redoing the rest.

## Design decisions worth knowing

**Bystander edits are resolved jointly.** A guide that edits two bases in one codon
produces one amino-acid change, not two. Calling each edit separately gives answers that
are simply wrong — for codon `AAA`, two A→G edits give Gly, while per-edit calling
reports Glu and Arg. BEACON resolves the whole allele through the codon.

**A guide's score is split across the residues it reaches.** Weights come from the
editor's per-position activity prior and sum to 1 per guide, so a multi-edit guide never
counts more than once.

**Screens are combined, not pooled.** Inverse-variance and DerSimonian–Laird
meta-analysis with τ², Cochran's Q, I² and sign concordance, so a residue that two
screens disagree about is penalised rather than averaged into significance. Robust rank
aggregation runs alongside as a rank-based check.

**Hits come in tiers.** `consensus` (significant on its own), `structure_expanded`
(not individually significant, but inside a 3D hotspot and trending the same way),
`domain_expanded`, `nominal`, `not_hit`. The expanded tiers are the point of aggregating
structure with screens: they recover residues per-residue testing misses.

**The destabilization score is a prior, not a ΔΔG.** It is an interpretable weighted sum
(hydrophobic core loss, volume clash, buried charge, proline introduction, helix/sheet
propensity, broken disulfide, BLOSUM dissimilarity) that returns its components for
auditing. If you have real ΔΔG predictions, pass them and they override it.

**QC is gated on `control_auc`.** The real question is whether a screen separated
nonsense/splice guides from silent and non-targeting ones. Replicate correlation is a
weak signal in a tiling library, where most guides are neutral — routinely 0.1–0.4 in
screens that worked perfectly well — so it is deliberately permissive by default.

**The LLM layer is optional and never load-bearing.** Narratives are generated by
deterministic rules from an evidence bundle that carries an explicit caveat list (single
screen, discordant direction, high heterogeneity, single guide, several reachable
substitutions, no structure, low pLDDT, heuristic-not-ΔΔG). `--llm` adds a Claude
synthesis on top of that same grounded evidence; without it, every number is still
there.

## Benchmarked on real data

`benchmarks/brca1_hanna2021/` runs BEACON end to end on the BRCA1 base-editor
tiling screens of Hanna et al. 2021 (Cell) — 723 guides, four screen arms across two
cell lines and two drugs — and scores it against two independent truth sets: ClinVar
classifications, and the Findlay et al. 2018 saturation-genome-editing scores, a
different lab using a different technology. One script downloads everything and
builds the inputs; nothing is vendored.

BEACON recovers residues carrying truncating or splice-disrupting edits at ROC AUC
0.725, and separates ClinVar pathogenic from benign residues at 0.577. That second
number is weak, and it is weak because the assay is: mean log2FC for BRCA1 missense
guides is −0.17 against −0.01 for silent, which is what Hanna et al. also reported.
The write-up in that directory is explicit about which comparisons the data can
support and which it cannot.

That exercise found six real defects in BEACON that the simulation could not — among
them a `priority_score` that ranked by `|effect|` and so promoted *enriched*
residues in a dropout screen, a spatial term given full weight on an AlphaFold model
with median pLDDT 31, and a benchmark that counted residues outside a partial truth
table as confirmed negatives. All are fixed, with regression tests.

## Benchmarking

`beacon benchmark --hits hits.csv --truth truth.csv` scores calls against ground truth.
A truth table needs a position column plus either a label column, a continuous effect
column, or nothing at all (a bare list of true-hit positions).

It reports classification metrics at the called threshold, threshold-free ranking
metrics, per-tier precision, and — separately — metrics that credit a call landing
within the editing window of a true hit. That last one matters: a base editor edits
every target base in its window, so the neighbours of a true functional residue are
*expected* to score. Counting them as false positives measures the technology's
resolution limit, not the method's accuracy. On the built-in demo, precision is 0.50
residue-exact and 0.75 within ±2 residues, with ROC AUC ≈ 0.91.

By default only positions the screens actually reach are scored. Scoring a base editor
against residues it has no guide for measures the library's PAM and window coverage, not
the analysis.

## Inputs

**Library** (CSV/TSV): `guide_id` and either coordinates (`chrom`, `start`, `end`,
`strand`) or a 20-mer `sgrna_seq`, which BEACON will locate by alignment. An optional
`category` column marks non-targeting and safe-harbour controls.

**Screen manifest** (CSV/TSV): one row per screen — `screen_id`, `path`, `editor`,
`cell_line`, `timepoint`, `selection`, `guide_col`, either `score_col` or
`replicate_cols`, `direction` (`-1` if the readout's sign is inverted), `weight`,
`normalisation`.

**Structure**: any PDB or mmCIF file, including an AlphaFold model — pLDDT is read from
the B-factor column and carried through as a confidence feature.

**Known variants** (CSV/TSV): `protein_change` (e.g. `V600E`), `significance`, and
optionally `condition`, `drug`, `source`, `identifier`.

## Tests

```bash
pytest
```

103 tests, no network, a few seconds. They cover coordinate round-trips on both strands,
splice donor/acceptor orientation (the minus strand is where this goes wrong), joint
bystander resolution, published Grantham/BLOSUM/hydropathy values, Benjamini–Hochberg
against a worked example and under the null, meta-analysis behaviour under
heterogeneity, hotspot calibration on null data and recovery of a planted 3D cluster,
each hit tier's conditions, and a full pipeline run asserting that QC catches the planted
bad screen and that the benchmark beats chance but not shuffled labels.

## Limitations

- The destabilization score is a heuristic prior, not a physics-based ΔΔG.
- Spatial hotspot detection needs a structure; without one that tier is skipped and the
  run says so.
- Editing efficiency priors are position-weighted bell curves per editor, not
  sequence-context models — a real efficiency predictor would be a drop-in improvement.
- The simulated demo structure is procedurally generated. Its burial, secondary
  structure and bond lengths are sound, but loop backbone angles are approximate and it
  should not be read as a structural model of anything.
- Benchmarking on real data so far covers one gene and one editor: the BRCA1 BE3
  tiling screens of Hanna et al. 2021 (`benchmarks/brca1_hanna2021/`). BRCA1 is a
  hard case — large, largely disordered, weak missense phenotype — and the other
  genes in that paper (MCL1, BCL2L1) would test the structural machinery better.
