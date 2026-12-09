"""Protein-level annotation overlays: domains, functional sites and known variants.

Everything can be supplied as plain tables, so BEACON runs fully offline. Optional
helpers fetch domains/sites from UniProt and a predicted structure from AlphaFold DB
when network access is allowed (``--online``). Only public accessions are ever sent.
"""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

__all__ = [
    "Domain",
    "Site",
    "KnownVariant",
    "AnnotationSet",
    "load_domains",
    "load_sites",
    "load_known_variants",
    "fetch_uniprot",
    "fetch_alphafold_model",
    "resolve_uniprot_accession",
    "PATHOGENIC_TERMS",
    "RESISTANCE_TERMS",
]

USER_AGENT = "BEACON/0.1 (base-editor screen analysis; python-urllib)"

PATHOGENIC_TERMS = ("pathogenic", "likely pathogenic", "lp", "p")
BENIGN_TERMS = ("benign", "likely benign", "lb", "b")
RESISTANCE_TERMS = ("resistance", "drug resistance", "resistant", "gatekeeper")

_UNIPROT_DOMAIN_TYPES = {
    "Domain", "Region", "Repeat", "Zinc finger", "DNA binding", "Coiled coil",
    "Compositional bias", "Motif", "Transmembrane", "Topological domain",
}
_UNIPROT_SITE_TYPES = {
    "Active site", "Binding site", "Site", "Metal binding", "Modified residue",
    "Glycosylation", "Disulfide bond", "Cross-link", "Lipidation",
}


# --------------------------------------------------------------------------------------
# records
# --------------------------------------------------------------------------------------


@dataclass
class Domain:
    name: str
    start: int
    end: int
    type: str = "domain"
    source: str = ""
    note: str = ""

    def contains(self, pos: int) -> bool:
        return self.start <= pos <= self.end

    @property
    def length(self) -> int:
        return self.end - self.start + 1


@dataclass
class Site:
    """A single-residue (or short) functional annotation."""

    position: int
    label: str
    type: str = "site"
    source: str = ""
    end: Optional[int] = None

    @property
    def span(self) -> Tuple[int, int]:
        return self.position, self.end or self.position


@dataclass
class KnownVariant:
    position: int
    aa_ref: str
    aa_alt: str
    significance: str = ""
    source: str = ""
    condition: str = ""
    drug: str = ""
    identifier: str = ""

    @property
    def key(self) -> Tuple[int, str, str]:
        return (self.position, self.aa_ref.upper(), self.aa_alt.upper())

    @property
    def is_pathogenic(self) -> bool:
        s = self.significance.lower()
        return any(t in s for t in ("pathogenic",)) and "conflict" not in s and "non-path" not in s

    @property
    def is_benign(self) -> bool:
        s = self.significance.lower()
        return "benign" in s

    @property
    def is_resistance(self) -> bool:
        s = (self.significance + " " + self.condition + " " + self.drug).lower()
        return any(t in s for t in RESISTANCE_TERMS) or bool(self.drug)


# --------------------------------------------------------------------------------------
# container
# --------------------------------------------------------------------------------------


@dataclass
class AnnotationSet:
    """All protein-level annotations for one target."""

    gene: Optional[str] = None
    uniprot: Optional[str] = None
    protein_length: Optional[int] = None
    sequence: Optional[str] = None
    domains: List[Domain] = field(default_factory=list)
    sites: List[Site] = field(default_factory=list)
    known_variants: List[KnownVariant] = field(default_factory=list)
    conservation: Dict[int, float] = field(default_factory=dict)
    provenance: Dict[str, str] = field(default_factory=dict)

    # ---------------------------------------------------------------- lookups
    def domains_at(self, pos: int) -> List[Domain]:
        return [d for d in self.domains if d.contains(pos)]

    def domain_name_at(self, pos: int) -> str:
        hits = [d for d in self.domains_at(pos) if d.type.lower() in ("domain", "repeat", "zinc finger", "dna binding")]
        hits = hits or self.domains_at(pos)
        return hits[0].name if hits else ""

    def nearest_site_distance(self, pos: int, types: Optional[Iterable[str]] = None) -> Tuple[Optional[int], str]:
        want = {t.lower() for t in types} if types else None
        best: Optional[Tuple[int, str]] = None
        for s in self.sites:
            if want and s.type.lower() not in want:
                continue
            lo, hi = s.span
            d = 0 if lo <= pos <= hi else min(abs(pos - lo), abs(pos - hi))
            if best is None or d < best[0]:
                best = (d, s.label)
        return (best[0], best[1]) if best else (None, "")

    def variants_at(self, pos: int) -> List[KnownVariant]:
        return [v for v in self.known_variants if v.position == pos]

    def exact_variants(self, pos: int, aa_ref: str, aa_alt: str) -> List[KnownVariant]:
        key = (pos, (aa_ref or "").upper(), (aa_alt or "").upper())
        return [v for v in self.known_variants if v.key == key]

    # ---------------------------------------------------------------- summary
    def residue_annotation_table(self, protein_length: Optional[int] = None) -> pd.DataFrame:
        """One row per residue with annotation-derived columns."""
        L = protein_length or self.protein_length
        if not L:
            if self.sequence:
                L = len(self.sequence)
            elif self.domains:
                L = max(d.end for d in self.domains)
            else:
                raise ValueError("protein_length is required to build the annotation table")
        rows = []
        for p in range(1, int(L) + 1):
            doms = self.domains_at(p)
            d_act, act_label = self.nearest_site_distance(p, ("active site", "binding site", "metal binding"))
            path = [v for v in self.variants_at(p) if v.is_pathogenic]
            ben = [v for v in self.variants_at(p) if v.is_benign]
            res = [v for v in self.variants_at(p) if v.is_resistance]
            rows.append(
                {
                    "protein_pos": p,
                    "domain": self.domain_name_at(p),
                    "domain_type": doms[0].type if doms else "",
                    "n_domains": len(doms),
                    "in_domain": bool(doms),
                    "regions": ";".join(sorted({d.name for d in doms})),
                    "dist_functional_site": d_act,
                    "nearest_functional_site": act_label,
                    "is_functional_site": (d_act == 0) if d_act is not None else False,
                    "n_known_variants": len(self.variants_at(p)),
                    "n_pathogenic": len(path),
                    "n_benign": len(ben),
                    "n_resistance": len(res),
                    "has_pathogenic": bool(path),
                    "has_resistance": bool(res),
                    "known_variant_labels": ";".join(
                        f"{v.aa_ref}{v.position}{v.aa_alt}" for v in self.variants_at(p)[:8]
                    ),
                    "conservation": self.conservation.get(p, np.nan),
                }
            )
        return pd.DataFrame(rows)

    def describe(self) -> str:
        return (
            f"AnnotationSet(gene={self.gene}, uniprot={self.uniprot}, "
            f"L={self.protein_length}, {len(self.domains)} domains, "
            f"{len(self.sites)} sites, {len(self.known_variants)} known variants)"
        )


# --------------------------------------------------------------------------------------
# table loaders
# --------------------------------------------------------------------------------------


def _read_table(path: str) -> pd.DataFrame:
    sep = "\t" if str(path).endswith((".tsv", ".txt", ".tab")) else ","
    df = pd.read_csv(path, sep=sep, comment="#", dtype=str, keep_default_na=False)
    df.columns = [c.strip().lower() for c in df.columns]
    return df


def _pick(df: pd.DataFrame, *names: str) -> Optional[str]:
    for n in names:
        if n in df.columns:
            return n
    return None


def load_domains(path: str, source: str = "") -> List[Domain]:
    """Load a domain/region track.

    Expected columns (case-insensitive, flexible names):
    ``name``, ``start``, ``end``, optional ``type``, ``source``, ``note``.
    """
    df = _read_table(path)
    c_name = _pick(df, "name", "domain", "domain_name", "label", "feature", "description")
    c_start = _pick(df, "start", "begin", "from", "start_pos")
    c_end = _pick(df, "end", "stop", "to", "end_pos")
    if not (c_name and c_start and c_end):
        raise ValueError(f"{path}: domain table needs name/start/end columns, got {list(df.columns)}")
    c_type = _pick(df, "type", "feature_type", "category")
    c_note = _pick(df, "note", "description", "comment")
    out = []
    for r in df.to_dict("records"):
        try:
            start, end = int(float(r[c_start])), int(float(r[c_end]))
        except (TypeError, ValueError):
            continue
        out.append(
            Domain(
                name=str(r[c_name]).strip(),
                start=min(start, end),
                end=max(start, end),
                type=str(r.get(c_type, "domain") or "domain").strip() if c_type else "domain",
                source=source or str(r.get("source", "") or ""),
                note=str(r.get(c_note, "") or "") if c_note else "",
            )
        )
    return out


def load_sites(path: str, source: str = "") -> List[Site]:
    """Load a functional-site track: ``position``, ``label``, optional ``type``/``end``."""
    df = _read_table(path)
    c_pos = _pick(df, "position", "pos", "protein_pos", "residue", "start")
    c_label = _pick(df, "label", "name", "description", "site", "note")
    if not c_pos:
        raise ValueError(f"{path}: site table needs a position column, got {list(df.columns)}")
    c_type = _pick(df, "type", "site_type", "category")
    c_end = _pick(df, "end", "stop")
    out = []
    for r in df.to_dict("records"):
        try:
            pos = int(float(r[c_pos]))
        except (TypeError, ValueError):
            continue
        end = None
        if c_end and str(r.get(c_end, "")).strip():
            try:
                end = int(float(r[c_end]))
            except (TypeError, ValueError):
                end = None
        out.append(
            Site(
                position=pos,
                label=str(r.get(c_label, "") or "site") if c_label else "site",
                type=str(r.get(c_type, "site") or "site").strip() if c_type else "site",
                source=source,
                end=end,
            )
        )
    return out


_HGVS_P = re.compile(r"^p?\.?([A-Z][a-z]{2}|[A-Z*])(\d+)([A-Z][a-z]{2}|[A-Z*=])$")
_AA3 = {
    "Ala": "A", "Arg": "R", "Asn": "N", "Asp": "D", "Cys": "C", "Gln": "Q", "Glu": "E",
    "Gly": "G", "His": "H", "Ile": "I", "Leu": "L", "Lys": "K", "Met": "M", "Phe": "F",
    "Pro": "P", "Ser": "S", "Thr": "T", "Trp": "W", "Tyr": "Y", "Val": "V", "Ter": "*",
}


def parse_protein_change(s: str) -> Optional[Tuple[str, int, str]]:
    """Parse ``V600E``, ``p.Val600Glu``, ``p.Gly12Asp`` -> ``("V", 600, "E")``."""
    if not s:
        return None
    m = _HGVS_P.match(str(s).strip())
    if not m:
        return None
    ref, pos, alt = m.group(1), int(m.group(2)), m.group(3)
    ref = _AA3.get(ref, ref if len(ref) == 1 else "X")
    alt = ref if alt == "=" else _AA3.get(alt, alt if len(alt) == 1 else "X")
    return ref.upper(), pos, alt.upper()


def load_known_variants(path: str, source: str = "") -> List[KnownVariant]:
    """Load known variants (ClinVar export, COSMIC resistance table, curated list...).

    Accepts either explicit ``protein_pos``/``aa_ref``/``aa_alt`` columns or a single
    protein-change column (``V600E`` / ``p.Val600Glu``).
    """
    df = _read_table(path)
    c_pos = _pick(df, "protein_pos", "position", "pos", "residue", "aa_pos")
    c_ref = _pick(df, "aa_ref", "ref_aa", "wt_aa", "ref", "wild_type")
    c_alt = _pick(df, "aa_alt", "alt_aa", "mut_aa", "alt", "mutant")
    c_change = _pick(df, "protein_change", "hgvs_p", "aa_change", "variant", "mutation", "name")
    c_sig = _pick(df, "significance", "clinical_significance", "clnsig", "interpretation", "classification")
    c_cond = _pick(df, "condition", "phenotype", "disease", "trait")
    c_drug = _pick(df, "drug", "therapy", "agent", "treatment")
    c_id = _pick(df, "identifier", "id", "rsid", "variation_id", "cosmic_id")

    out: List[KnownVariant] = []
    for r in df.to_dict("records"):
        pos = ref = alt = None
        if c_pos and str(r.get(c_pos, "")).strip():
            try:
                pos = int(float(r[c_pos]))
            except (TypeError, ValueError):
                pos = None
            ref = str(r.get(c_ref, "") or "").strip().upper() if c_ref else ""
            alt = str(r.get(c_alt, "") or "").strip().upper() if c_alt else ""
            if len(ref) == 3:
                ref = _AA3.get(ref.capitalize(), ref[:1])
            if len(alt) == 3:
                alt = _AA3.get(alt.capitalize(), alt[:1])
        if pos is None and c_change:
            parsed = parse_protein_change(str(r.get(c_change, "")))
            if parsed:
                ref, pos, alt = parsed
        if pos is None:
            continue
        out.append(
            KnownVariant(
                position=pos,
                aa_ref=(ref or "")[:1],
                aa_alt=(alt or "")[:1],
                significance=str(r.get(c_sig, "") or "") if c_sig else "",
                source=source or str(r.get("source", "") or ""),
                condition=str(r.get(c_cond, "") or "") if c_cond else "",
                drug=str(r.get(c_drug, "") or "") if c_drug else "",
                identifier=str(r.get(c_id, "") or "") if c_id else "",
            )
        )
    return out


# --------------------------------------------------------------------------------------
# optional online helpers (public databases only)
# --------------------------------------------------------------------------------------


def _http_get(url: str, timeout: float = 30.0, cache_dir: Optional[str] = None,
              binary: bool = False):
    cache_path = None
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        safe = re.sub(r"[^A-Za-z0-9._-]+", "_", url)[-180:]
        cache_path = os.path.join(cache_dir, safe)
        if os.path.exists(cache_path):
            mode = "rb" if binary else "r"
            with open(cache_path, mode) as fh:
                return fh.read()
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "*/*"})
    last: Optional[Exception] = None
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read()
            data = raw if binary else raw.decode("utf-8", "replace")
            if cache_path:
                mode = "wb" if binary else "w"
                with open(cache_path, mode) as fh:
                    fh.write(data)
            return data
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError) as exc:
            last = exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"failed to fetch {url}: {last}")


def resolve_uniprot_accession(
    gene: str, organism_id: int = 9606, cache_dir: Optional[str] = None
) -> Optional[str]:
    """Look up the reviewed UniProt accession for a gene symbol."""
    q = urllib.parse.quote(f'gene_exact:{gene} AND organism_id:{organism_id} AND reviewed:true')
    url = f"https://rest.uniprot.org/uniprotkb/search?query={q}&fields=accession&format=json&size=5"
    try:
        data = json.loads(_http_get(url, cache_dir=cache_dir))
    except Exception:
        return None
    results = data.get("results") or []
    return results[0].get("primaryAccession") if results else None


def fetch_uniprot(accession: str, cache_dir: Optional[str] = None) -> AnnotationSet:
    """Build an :class:`AnnotationSet` from a UniProt entry (domains, sites, variants)."""
    url = f"https://rest.uniprot.org/uniprotkb/{accession}.json"
    data = json.loads(_http_get(url, cache_dir=cache_dir))
    seq = (data.get("sequence") or {}).get("value")
    genes = data.get("genes") or []
    gene = (genes[0].get("geneName", {}) or {}).get("value") if genes else None

    domains: List[Domain] = []
    sites: List[Site] = []
    variants: List[KnownVariant] = []
    for feat in data.get("features") or []:
        ftype = feat.get("type", "")
        loc = feat.get("location") or {}
        start = ((loc.get("start") or {}).get("value"))
        end = ((loc.get("end") or {}).get("value"))
        desc = feat.get("description") or ftype
        if start is None:
            continue
        if ftype in _UNIPROT_DOMAIN_TYPES and end is not None:
            domains.append(
                Domain(name=str(desc)[:80], start=int(start), end=int(end),
                       type=ftype, source=f"UniProt:{accession}")
            )
        elif ftype in _UNIPROT_SITE_TYPES:
            sites.append(
                Site(position=int(start), label=str(desc)[:80], type=ftype,
                     source=f"UniProt:{accession}",
                     end=int(end) if end is not None and end != start else None)
            )
        elif ftype == "Natural variant":
            alt = feat.get("alternativeSequence") or {}
            orig = alt.get("originalSequence") or ""
            alts = alt.get("alternativeSequences") or []
            note = str(desc)
            variants.append(
                KnownVariant(
                    position=int(start),
                    aa_ref=orig[:1],
                    aa_alt=(alts[0][:1] if alts else ""),
                    significance="disease" if ("disease" in note.lower() or "in " in note[:4].lower()) else "natural variant",
                    source=f"UniProt:{accession}",
                    condition=note[:120],
                    identifier=";".join(
                        x.get("id", "") for x in (feat.get("featureCrossReferences") or [])
                    )[:40],
                )
            )
    return AnnotationSet(
        gene=gene,
        uniprot=accession,
        protein_length=len(seq) if seq else None,
        sequence=seq,
        domains=domains,
        sites=sites,
        known_variants=variants,
        provenance={"uniprot": url},
    )


def fetch_alphafold_model(
    accession: str, outdir: str, version: int = 4, cache_dir: Optional[str] = None
) -> str:
    """Download the AlphaFold DB predicted model for a UniProt accession; returns the path."""
    os.makedirs(outdir, exist_ok=True)
    dest = os.path.join(outdir, f"AF-{accession}-F1-model_v{version}.pdb")
    if os.path.exists(dest) and os.path.getsize(dest) > 1000:
        return dest
    last_err = None
    for v in (version, 4, 3):
        url = f"https://alphafold.ebi.ac.uk/files/AF-{accession}-F1-model_v{v}.pdb"
        try:
            raw = _http_get(url, cache_dir=cache_dir, binary=True)
            with open(dest, "wb") as fh:
                fh.write(raw)
            return dest
        except Exception as exc:  # pragma: no cover - network dependent
            last_err = exc
    raise RuntimeError(f"could not download AlphaFold model for {accession}: {last_err}")


# --------------------------------------------------------------------------------------
# merging
# --------------------------------------------------------------------------------------


def merge_annotation_sets(*sets: AnnotationSet) -> AnnotationSet:
    """Combine several annotation sources into one (later sources append)."""
    sets = tuple(s for s in sets if s is not None)
    if not sets:
        return AnnotationSet()
    base = AnnotationSet(
        gene=next((s.gene for s in sets if s.gene), None),
        uniprot=next((s.uniprot for s in sets if s.uniprot), None),
        protein_length=next((s.protein_length for s in sets if s.protein_length), None),
        sequence=next((s.sequence for s in sets if s.sequence), None),
    )
    seen_dom = set()
    seen_site = set()
    seen_var = set()
    for s in sets:
        for d in s.domains:
            k = (d.name, d.start, d.end, d.type)
            if k not in seen_dom:
                seen_dom.add(k)
                base.domains.append(d)
        for si in s.sites:
            k = (si.position, si.label, si.type)
            if k not in seen_site:
                seen_site.add(k)
                base.sites.append(si)
        for v in s.known_variants:
            k = (*v.key, v.source, v.significance)
            if k not in seen_var:
                seen_var.add(k)
                base.known_variants.append(v)
        base.conservation.update(s.conservation)
        base.provenance.update(s.provenance)
    base.domains.sort(key=lambda d: (d.start, d.end))
    base.sites.sort(key=lambda s: s.position)
    base.known_variants.sort(key=lambda v: v.position)
    return base
