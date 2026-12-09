# BRCA1 base-editor tiling screens (Hanna et al. 2021)

The first benchmark of BEACON against real data rather than its own simulation.

> Hanna RE, Hegde M, Fagre CR, DeWeirdt PC, Sangree AK, Szegletes Z, Griffith A,
> Feeley MN, Sanson KR, Baidi Y, Koblan LW, Liu DR, Neal JT, Doench JG.
> *Massively parallel assessment of human variants with base editor screens.*
> Cell 184(4):1064–1080.e20 (2021). doi:10.1016/j.cell.2021.01.012

## Running it

```bash
python benchmarks/brca1_hanna2021/build_inputs.py -o ./brca1_inputs
```

Downloads everything (the authors' filtered LFC table from Figshare, the Findlay
SGE scores and ClinVar annotations from the authors' analysis repo, the transcript
model from Ensembl, the structure from AlphaFold DB) and writes BEACON inputs. No
data is committed here — only the recipe.

```bash
beacon run --fasta brca1_inputs/genome.fa --gtf brca1_inputs/brca1.gtf --gene BRCA1 \
  --library brca1_inputs/library.csv --screens brca1_inputs/screens.csv \
  --structure brca1_inputs/structure.pdb \
  --known-variants brca1_inputs/known_variants.csv \
  --editor BE3 --direction depleted -o ./brca1_out
```

```bash
beacon benchmark --hits brca1_out/hits.csv --truth brca1_inputs/truth_clinvar.csv --score-col effect_meta
```

## The data

A BE3 (C→T) library tiling BRCA1: **723 guides** — 544 targeting, 74 non-targeting
and 74 intergenic negative controls, 31 splice-donor guides in pan-lethal genes as
positive controls. **Four screen arms × 3 replicates**: HAP1 dropout, MELJUSO
dropout, MELJUSO + cisplatin, MELJUSO + talazoparib (a PARP inhibitor). BRCA1 is on
the minus strand of chr17, so this exercises the strand handling on real
coordinates.

All four arms pass QC, with control AUC 0.77–0.89 — the screens cleanly separate
pan-lethal splice guides from non-targeting controls.

Two things had to be right before any number meant anything, and the build script
asserts both rather than assuming them:

- **Transcript.** The screen file annotates against ENST00000471181 (BRCA1-209,
  1884 aa), but ClinVar and the SGE truth number residues by NM_007294.3 (1863 aa).
  BRCA1-209 carries a 21-residue insertion at codon 1453, so the two agree through
  the RING domain and disagree by 21 across BRCT — the region the SGE truth covers
  best. BEACON maps against MANE Select ENST00000357654, and the script checks all
  2803 SGE reference residues against the translated sequence (100% match) before
  proceeding.
- **Coordinates.** `sgRNA genomic position` is the protospacer's 5′ end on the
  strand the guide is written on, and the file's sense/antisense is relative to the
  *gene*. All 544 targeting guides are verified against the reference sequence.

## Results

Three truth sets, because they differ enormously in power once you account for what
a cytosine base editor can actually make.

| Comparison | n (pos/neg) | AUC, `effect_meta` | AUC, `priority_score` |
| --- | --- | --- | --- |
| Residues with a truncating/splice edit vs silent-only | 26 / 122 | **0.725** | 0.682 |
| ClinVar pathogenic vs benign residues | 51 / 68 | **0.577** | 0.539 |
| SGE residue-level (any SNV LOF) | 49 / 27 | 0.511 | 0.484 |

At the called threshold, against ClinVar: precision 0.436, recall 0.333 (0.538 /
0.392 crediting calls within ±2 residues). Against SGE residue-level: precision
0.615, recall 0.327 (0.769 / 0.551 within ±2). 118 of 341 tested residues are
called; 232 edits overlap a catalogued ClinVar variant.

### Reading these numbers honestly

**The strong result is the one the screens can actually support.** BEACON recovers
residues carrying truncating or splice-disrupting edits at AUC 0.725, and the raw
data says why that is the ceiling worth aiming at: mean LFC is −1.13 for nonsense
guides and −1.59 for splice-site guides, against −0.01 for silent ones. That signal
is real and large.

**Missense discrimination is weak, and that is a property of the screen.** Mean LFC
for BRCA1 missense guides is **−0.17** against −0.01 for silent — at the edge of
what three replicates resolve. Hanna et al. reached the same conclusion from the
same data: of 352 missense sgRNAs across BRCA1 and BRCA2, only a handful scored as
strong hits, 3 of 4 in BRCA1 localising to the RING domain. An AUC of 0.577 against
ClinVar is what a genuinely weak signal looks like; no analysis method recovers
information the assay did not capture.

**The SGE residue-level comparison is the wrong question, and is shown to make that
point.** Saturation genome editing measures all three substitutions at a codon; a
CBE makes only the C→T ones. Calling a residue a true hit because *some* SNV at it
is LOF asks the method to predict edits that were never in the library. Scored
correctly — matching exact (ref, position, alt) substitutions — the BE library and
SGE overlap on just **45 substitutions, of which 4 are LOF**. That is too few to
estimate precision from, so it is reported as a count rather than dressed up as a
metric.

**`priority_score` tracks but does not beat `effect_meta` here.** Its corroborating
terms are spatial clustering and cross-screen concordance, and on this dataset
neither carries information: BRCA1's AlphaFold model has median pLDDT 31 (83% of
residues below 70), and three of the four arms are the same cell line, so
concordance is near-saturated. The weights were not tuned to close that gap, which
would be fitting the benchmark; `--score-col effect_meta` is available and is the
better ranker for data shaped like this.

## What this found in BEACON

Six defects, none of which the simulated benchmark could expose — it has a
confident structure, overwhelmingly depleting effects, exhaustively labelled truth,
and positive controls inside the gene under study. All are fixed, with regression
tests in `tests/test_real_data_regressions.py`.

1. **`priority_score` ranked by `|effect|`**, so an enriched residue outranked an
   equally significant depleted one in a dropout screen. BRCA1's non-targeting
   controls sit at +0.36 log2FC, so this was not hypothetical: 20 of 138 called hits
   were enriched.
2. **The significance term was two-sided**, with the same consequence: a residue
   moving hard in the wrong direction scored as strongly as one moving the right
   way. Now one-sided when a direction is given — measured to lift ClinVar AUC from
   0.477 to 0.559 on the significance term alone.
3. **Spatial evidence carried full weight on coordinates nobody believes.** The
   hotspot term is now scaled per residue by pLDDT (full weight ≥ 90, none below
   50, following AlphaFold's own bands). On BRCA1 that suppresses it for 74% of
   residues.
4. **Corroboration outvoted the measurement.** Spatial and concordance carried 1.5
   weight between them against 1.0 for the statistical evidence. Rebalanced so
   direct evidence dominates (1.0 significance + 0.75 effect, 0.25 each for
   support); this alone moved the truncating-vs-silent AUC from 0.637 to 0.682.
5. **Residues absent from a partial truth table were scored as confirmed
   negatives.** SGE covers only RING and BRCT, so 265 of 341 tested residues were
   being counted as true negatives, inventing a majority class. `benchmark_table`
   now drops unlabelled positions unless the truth is a bare list of true-hit
   positions, which by construction does name every positive.
6. **`--score-col effect_meta` silently returned 1 − AUC.** The sign-handling list
   covered `z_meta` and `rra_rho` but not the effect columns or p-values, and an
   inverted ranking reads as "slightly worse than chance" rather than as a bug.

A seventh, found later by the side-chat session reviewing the demo and confirmed to
be worse on real data: a residue whose every edit is **silent** still inherits the
full effect, z and FDR of the guide that reaches it, because one guide edits every
target base in its window. In the demo, guide g00058 makes W39R (destabilizing) and
Y37= (synonymous); both scored identically and Y37 ranked second in the hit table,
described as "synonymous: does not change the protein sequence". On BRCA1, **25 of
118 called hits (21%)** are in that position. The hits table now carries
`attribution` (`own` / `inherited`) and `driver_positions` naming the co-edited
residue the signal belongs to, and the narrative leads with it instead of calling a
top-ranked hit inconsequential. No statistic changed — only what BEACON claims
about whose statistic it is.

Two smaller gaps also surfaced: a declared positive control targeting a different
gene was treated as a guide BEACON had failed to place (cross-gene positive controls
are standard practice, and now count toward control separation), and
`known_variant_overlap` crashed on a guide whose pathogenic flag came from one edit
while another of its edits was intronic.

## Limitations

- One gene. BRCA1 is unusually hard — large, ~80% intrinsically disordered, and with
  a weak missense phenotype in these lines. MCL1 and BCL2L1 from the same paper are
  small, well-folded, and would test the structural machinery properly; they are the
  obvious next additions.
- One editor (BE3, C→T). Nothing here exercises ABE behaviour on real data.
- The ClinVar truth is residue-level, not substitution-level, so a residue counts as
  pathogenic even when the specific C→T change the editor makes is not the
  catalogued variant. This is the same bias described above for SGE, and it inflates
  the apparent positive class. The exact-substitution comparison avoids it and is
  too small to be conclusive.
- The drug arms are scored as LFC vs pDNA, as the authors supplied them. The
  comparison that isolates PARP-inhibitor sensitivity is drug vs untreated, which
  would need the raw counts re-processed.
