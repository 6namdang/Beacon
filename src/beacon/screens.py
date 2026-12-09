"""Per-screen QC, normalisation and guide -> residue collapse.

A *screen* is one (editor x cell line x timepoint x selection) readout. Each screen
is normalised on its own scale before anything is combined across screens, which is
what makes results from different editors and cell lines comparable (Sub-aim 1.2).

Sign convention after normalisation: **negative = depleted / loss of fitness or
function, positive = enriched**, regardless of how the input was recorded. Set
``direction: -1`` in the manifest for screens whose raw score runs the other way.
"""

from __future__ import annotations

import os
import re
import warnings
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats

__all__ = [
    "ScreenSpec",
    "load_manifest",
    "load_readout",
    "normalise_screen",
    "screen_qc",
    "collapse_to_residues",
    "NORMALISATION_METHODS",
    "POSITIVE_CONTROL_CONSEQUENCES",
    "NEGATIVE_CONTROL_CONSEQUENCES",
]

NORMALISATION_METHODS = ("control_z", "robust_z", "zscore", "quantile", "none")

POSITIVE_CONTROL_CONSEQUENCES = ("stop_gained", "splice_donor_variant", "splice_acceptor_variant")
NEGATIVE_CONTROL_CONSEQUENCES = ("synonymous_variant", "intron_variant",
                                 "5_prime_utr_variant", "3_prime_utr_variant", "no_edit")


@dataclass
class ScreenSpec:
    """One screen's metadata and file location."""

    screen_id: str
    path: str
    editor: str = ""
    cell_line: str = ""
    timepoint: str = ""
    selection: str = ""
    score_col: Optional[str] = None
    replicate_cols: Tuple[str, ...] = ()
    guide_col: str = "guide_id"
    direction: int = 1
    weight: float = 1.0
    normalisation: str = "control_z"
    notes: str = ""

    @property
    def label(self) -> str:
        bits = [b for b in (self.editor, self.cell_line, self.timepoint, self.selection) if b]
        return f"{self.screen_id}" + (f" ({'/'.join(bits)})" if bits else "")

    def as_dict(self) -> Dict[str, object]:
        return {
            "screen_id": self.screen_id, "editor": self.editor, "cell_line": self.cell_line,
            "timepoint": self.timepoint, "selection": self.selection,
            "direction": self.direction, "weight": self.weight,
            "normalisation": self.normalisation, "notes": self.notes, "path": self.path,
        }


def load_manifest(path: str, base_dir: Optional[str] = None) -> List[ScreenSpec]:
    """Read a screen manifest (CSV/TSV).

    Required columns: ``screen_id``, ``path``. Optional: ``editor``, ``cell_line``,
    ``timepoint``, ``selection``, ``score_col``, ``replicate_cols`` (``;``-separated),
    ``guide_col``, ``direction`` (+1/-1), ``weight``, ``normalisation``, ``notes``.
    """
    sep = "\t" if str(path).endswith((".tsv", ".txt")) else ","
    df = pd.read_csv(path, sep=sep, comment="#", dtype=str, keep_default_na=False)
    df.columns = [c.strip().lower() for c in df.columns]
    if "screen_id" not in df.columns or "path" not in df.columns:
        raise ValueError(f"{path}: manifest needs 'screen_id' and 'path' columns")
    base = base_dir or os.path.dirname(os.path.abspath(path))
    out: List[ScreenSpec] = []
    for r in df.to_dict("records"):
        p = str(r["path"]).strip()
        if not os.path.isabs(p):
            p = os.path.join(base, p)
        # ';', '|' and ',' are all natural separators to reach for here; accept any,
        # so a manifest does not silently lose its replicates to a punctuation choice
        reps = tuple(x.strip() for x in re.split(r"[;|,]",
                     str(r.get("replicate_cols", "") or "")) if x.strip())
        try:
            direction = int(float(r.get("direction", 1) or 1))
        except ValueError:
            direction = 1
        try:
            weight = float(r.get("weight", 1.0) or 1.0)
        except ValueError:
            weight = 1.0
        out.append(
            ScreenSpec(
                screen_id=str(r["screen_id"]).strip(),
                path=p,
                editor=str(r.get("editor", "") or "").strip(),
                cell_line=str(r.get("cell_line", "") or "").strip(),
                timepoint=str(r.get("timepoint", "") or "").strip(),
                selection=str(r.get("selection", "") or "").strip(),
                score_col=(str(r.get("score_col", "") or "").strip() or None),
                replicate_cols=reps,
                guide_col=(str(r.get("guide_col", "") or "guide_id").strip() or "guide_id"),
                direction=1 if direction >= 0 else -1,
                weight=weight,
                normalisation=(str(r.get("normalisation", "") or "control_z").strip() or "control_z"),
                notes=str(r.get("notes", "") or "").strip(),
            )
        )
    return out


_SCORE_CANDIDATES = ("lfc", "log2fc", "log2_fold_change", "logfc", "score", "beta",
                     "effect", "gamma", "z", "zscore", "mean_lfc", "avg_lfc")


def load_readout(spec: ScreenSpec) -> pd.DataFrame:
    """Load one screen's per-guide readout as ``guide_id, score, [replicates...]``."""
    sep = "\t" if spec.path.endswith((".tsv", ".txt", ".tab")) else ","
    df = pd.read_csv(spec.path, sep=sep, comment="#")
    df.columns = [str(c).strip() for c in df.columns]
    lower = {c.lower(): c for c in df.columns}

    gcol = spec.guide_col if spec.guide_col in df.columns else None
    if gcol is None:
        for cand in ("guide_id", "sgrna", "sgrna_id", "guide", "id", "name"):
            if cand in lower:
                gcol = lower[cand]
                break
    if gcol is None:
        raise ValueError(f"{spec.path}: cannot find a guide identifier column")

    reps = [c for c in spec.replicate_cols if c in df.columns]
    if spec.replicate_cols and not reps:
        # Carrying on would quietly fall through to column sniffing and score the
        # wrong numbers, or none at all; the manifest named these columns, so a
        # typo in them has to stop the run.
        raise ValueError(
            f"{spec.screen_id}: none of the replicate columns {list(spec.replicate_cols)} "
            f"are in {os.path.basename(spec.path)}; it has "
            f"{[c for c in df.columns if c != gcol][:12]}"
        )
    if spec.replicate_cols and len(reps) < len(spec.replicate_cols):
        missing = [c for c in spec.replicate_cols if c not in df.columns]
        warnings.warn(f"{spec.screen_id}: replicate columns {missing} not found in "
                      f"{os.path.basename(spec.path)}; using {reps}", stacklevel=2)
    scol = spec.score_col if spec.score_col and spec.score_col in df.columns else None
    if scol is None and not reps:
        for cand in _SCORE_CANDIDATES:
            if cand in lower:
                scol = lower[cand]
                break
        if scol is None:
            numeric = [c for c in df.columns if c != gcol and pd.api.types.is_numeric_dtype(df[c])]
            if len(numeric) == 1:
                scol = numeric[0]
            elif numeric:
                reps = numeric
            else:
                raise ValueError(f"{spec.path}: no numeric score column found")

    out = pd.DataFrame({"guide_id": df[gcol].astype(str)})
    if reps:
        for c in reps:
            out[f"rep::{c}"] = pd.to_numeric(df[c], errors="coerce")
        out["score_raw"] = out[[c for c in out.columns if c.startswith("rep::")]].mean(axis=1)
    else:
        out["score_raw"] = pd.to_numeric(df[scol], errors="coerce")
    out["screen_id"] = spec.screen_id
    out = out[out["score_raw"].notna()].reset_index(drop=True)
    if out.empty:
        raise ValueError(f"{spec.path}: no usable numeric scores")
    return out


# --------------------------------------------------------------------------------------
# normalisation
# --------------------------------------------------------------------------------------


def _mad_sigma(x: np.ndarray) -> float:
    x = x[np.isfinite(x)]
    if x.size < 3:
        return float("nan")
    return float(1.4826 * np.median(np.abs(x - np.median(x))))


def _control_mask(
    readout: pd.DataFrame,
    guide_annotation: Optional[pd.DataFrame],
    control_categories: Sequence[str],
    control_consequences: Sequence[str],
) -> np.ndarray:
    n = len(readout)
    if guide_annotation is None or guide_annotation.empty:
        return np.zeros(n, dtype=bool)
    ann = guide_annotation.drop_duplicates(subset=["guide_id"]).set_index("guide_id")
    blank = pd.Series(index=readout.index, dtype=object)     # keeps the readout's index
    cat = (readout["guide_id"].map(ann["category"])
           if "category" in ann.columns else blank)
    cons = (readout["guide_id"].map(ann["allele_consequence"])
            if "allele_consequence" in ann.columns else blank)
    # np.asarray on a pandas boolean mask can hand back a read-only view, so build the
    # result as a fresh array rather than updating one in place
    by_cat = np.asarray(cat.isin(list(control_categories)).fillna(False), dtype=bool)
    by_cons = np.asarray(cons.isin(list(control_consequences)).fillna(False), dtype=bool)
    return by_cat | by_cons


def normalise_screen(
    readout: pd.DataFrame,
    method: str = "control_z",
    direction: int = 1,
    guide_annotation: Optional[pd.DataFrame] = None,
    control_categories: Sequence[str] = ("non_targeting", "safe_harbor", "silent_control"),
    control_consequences: Sequence[str] = NEGATIVE_CONTROL_CONSEQUENCES,
    min_controls: int = 20,
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Normalise one screen onto a comparable scale.

    ``control_z`` centres and scales on the negative-control guide distribution
    (non-targeting, safe-harbour and silent/intronic edits) -- the appropriate null
    for a base-editor tiling screen, because it absorbs editor- and cell-line-specific
    growth effects. It falls back to ``robust_z`` when too few controls are present.
    """
    if method not in NORMALISATION_METHODS:
        raise ValueError(f"unknown normalisation {method!r}; choose from {NORMALISATION_METHODS}")
    df = readout.copy()
    x = df["score_raw"].to_numpy(dtype=float) * (1 if direction >= 0 else -1)
    info: Dict[str, object] = {"method": method, "direction": direction, "n_guides": len(df)}

    ctrl = _control_mask(df, guide_annotation, control_categories, control_consequences)
    info["n_controls"] = int(ctrl.sum())

    used = method
    if method == "control_z":
        if ctrl.sum() >= min_controls:
            centre = float(np.median(x[ctrl]))
            sigma = _mad_sigma(x[ctrl])
        else:
            used = "robust_z"
            info["fallback_reason"] = (
                f"only {int(ctrl.sum())} control guides (<{min_controls}); used robust_z"
            )
            centre, sigma = float(np.median(x)), _mad_sigma(x)
    elif method == "robust_z":
        centre, sigma = float(np.median(x)), _mad_sigma(x)
    elif method == "zscore":
        centre, sigma = float(np.nanmean(x)), float(np.nanstd(x, ddof=1))
    elif method == "quantile":
        r = stats.rankdata(x, method="average") / (len(x) + 1)
        df["score_norm"] = stats.norm.ppf(r)
        info.update({"method_used": "quantile", "centre": 0.0, "sigma": 1.0, "null_sigma": 1.0})
        return df, info
    else:  # none
        df["score_norm"] = x
        info.update({"method_used": "none", "centre": 0.0, "sigma": 1.0, "null_sigma": 1.0})
        return df, info

    if not np.isfinite(sigma) or sigma <= 0:
        sigma = float(np.nanstd(x, ddof=1)) or 1.0
        info["sigma_fallback"] = True
    df["score_norm"] = (x - centre) / sigma
    # null sigma on the normalised scale (1.0 by construction for control_z)
    null_sigma = 1.0
    if ctrl.sum() >= 5:
        s = _mad_sigma(df.loc[ctrl, "score_norm"].to_numpy(dtype=float))
        if np.isfinite(s) and s > 0:
            null_sigma = float(s)
    info.update({
        "method_used": used, "centre": round(centre, 6), "sigma": round(float(sigma), 6),
        "null_sigma": round(null_sigma, 6),
    })
    return df, info


# --------------------------------------------------------------------------------------
# QC
# --------------------------------------------------------------------------------------


def screen_qc(
    normalised: pd.DataFrame,
    guide_annotation: Optional[pd.DataFrame] = None,
    spec: Optional[ScreenSpec] = None,
    min_replicate_r: float = 0.10,
    min_control_auc: float = 0.60,
    weak_auc_band: Tuple[float, float] = (0.35, 0.65),
) -> Dict[str, object]:
    """QC metrics and the pass/fail verdict for one normalised screen.

    ``control_auc`` is the key BE-screen diagnostic: the AUC separating nonsense /
    splice-disrupting guides from silent and non-targeting guides, oriented so that
    **1.0 is a screen that worked** and 0.5 is one that did not separate them at all.
    A screen near 0.5 contributes noise to any consensus.

    This function is the only place a screen is judged. It returns:

    ``qc_pass``
        The verdict, against ``min_control_auc`` and ``min_replicate_r``.
    ``qc_reason``
        Why it failed, in words, empty when it passed. Callers render this; they do
        not rebuild it. The pipeline used to recompute the same decision with a
        different replicate statistic and a different AUC rule, then overwrite
        ``qc_pass`` - so ``beacon screens`` and ``beacon run`` could disagree about
        the same screen, and the table and the warning could disagree with each
        other.
    ``qc_flags``
        Observations that colour the verdict without deciding it (``few_guides``,
        ``few_positive_controls``, ``weak_control_separation``).

    Pass the thresholds you intend to apply; the caller stays free to keep a
    borderline screen at a lower weight rather than dropping it.

    The gate reads mean replicate correlation while ``low_replicate_correlation``
    flags on the minimum: the mean is what the default was calibrated against, and
    one weak replicate out of three should be visible without being fatal.
    """
    out: Dict[str, object] = {
        "screen_id": spec.screen_id if spec else normalised.get("screen_id", pd.Series(["?"])).iloc[0],
        "n_guides": int(len(normalised)),
    }
    if spec:
        out.update({"editor": spec.editor, "cell_line": spec.cell_line,
                    "timepoint": spec.timepoint, "selection": spec.selection})

    reps = [c for c in normalised.columns if c.startswith("rep::")]
    if len(reps) >= 2:
        cors = []
        for i in range(len(reps)):
            for j in range(i + 1, len(reps)):
                a = normalised[reps[i]].to_numpy(dtype=float)
                b = normalised[reps[j]].to_numpy(dtype=float)
                ok = np.isfinite(a) & np.isfinite(b)
                if ok.sum() > 10:
                    cors.append(float(np.corrcoef(a[ok], b[ok])[0, 1]))
        out["n_replicates"] = len(reps)
        out["replicate_r_mean"] = round(float(np.mean(cors)), 4) if cors else np.nan
        out["replicate_r_min"] = round(float(np.min(cors)), 4) if cors else np.nan
    else:
        out["n_replicates"] = len(reps) or 1
        out["replicate_r_mean"] = np.nan
        out["replicate_r_min"] = np.nan

    x = normalised["score_norm"].to_numpy(dtype=float)
    out["score_sd"] = round(float(np.nanstd(x, ddof=1)), 4)
    out["score_median"] = round(float(np.nanmedian(x)), 4)

    if guide_annotation is not None and not guide_annotation.empty:
        ann = guide_annotation.drop_duplicates(subset=["guide_id"]).set_index("guide_id")
        cons = normalised["guide_id"].map(ann.get("allele_consequence", pd.Series(dtype=str)))
        cat = normalised["guide_id"].map(ann.get("category", pd.Series(dtype=str)))
        # A guide is a positive control either because BEACON called it LoF in this
        # gene, or because the library declared it one. The second case matters for
        # real libraries, whose positive controls usually target a different
        # essential gene and so have no consequence in the gene under study.
        pos = (
            cons.isin(POSITIVE_CONTROL_CONSEQUENCES).fillna(False).to_numpy()
            | cat.isin(["positive_control", "positive-control",
                        "essential_control", "lethal_control"]).fillna(False).to_numpy()
        )
        neg = (
            cons.isin(NEGATIVE_CONTROL_CONSEQUENCES).fillna(False).to_numpy()
            | cat.isin(["non_targeting", "safe_harbor", "silent_control"]).fillna(False).to_numpy()
        )
        out["n_positive_controls"] = int(pos.sum())
        out["n_negative_controls"] = int(neg.sum())
        if pos.sum() >= 3 and neg.sum() >= 3:
            a, b = x[pos], x[neg]
            a, b = a[np.isfinite(a)], b[np.isfinite(b)]
            try:
                u = stats.mannwhitneyu(a, b, alternative="two-sided")
                # Orient the AUC so that 1.0 means "LoF guides separate from controls in
                # the expected depleting direction" and 0.5 means no separation. The raw
                # U statistic is P(positive control > negative control), which for a
                # working screen is near 0, so it has to be flipped: every threshold,
                # here and downstream, reads this as higher-is-better.
                out["control_auc"] = round(1.0 - float(u.statistic) / (len(a) * len(b)), 4)
                out["control_auc_p"] = float(u.pvalue)
                out["control_separation"] = round(float(np.median(b) - np.median(a)), 4)
            except ValueError:
                out["control_auc"] = np.nan
        else:
            out["control_auc"] = np.nan
            out["control_auc_p"] = np.nan
            out["control_separation"] = np.nan
    qc_flags = []
    rmin = out.get("replicate_r_min")
    if rmin is not None and rmin == rmin and rmin < min_replicate_r:
        qc_flags.append("low_replicate_correlation")
    auc = out.get("control_auc")
    if auc == auc and auc is not None:
        if weak_auc_band[0] < float(auc) < weak_auc_band[1]:
            qc_flags.append("weak_control_separation")
    if out["n_guides"] < 50:
        qc_flags.append("few_guides")
    npos = out.get("n_positive_controls")
    if npos is not None and npos == npos and 0 < int(npos) < 5:
        # control_auc computed from a handful of LoF guides is unstable, so say so
        qc_flags.append("few_positive_controls")
    out["qc_flags"] = ";".join(qc_flags)

    # The verdict, and the single statement of why. Thresholds are explicit so the
    # reason can quote them.
    reasons = []
    auc_v = out.get("control_auc")
    if auc_v is not None and auc_v == auc_v and float(auc_v) < min_control_auc:
        reasons.append(f"control_auc {float(auc_v):.2f} < {min_control_auc}")
    rmean = out.get("replicate_r_mean")
    if rmean is not None and rmean == rmean and float(rmean) < min_replicate_r:
        reasons.append(f"replicate_r {float(rmean):.2f} < {min_replicate_r}")
    out["qc_reason"] = "; ".join(reasons)
    out["qc_pass"] = not reasons
    return out


# --------------------------------------------------------------------------------------
# guide -> residue collapse
# --------------------------------------------------------------------------------------


def collapse_to_residues(
    normalised: pd.DataFrame,
    guide_residue: pd.DataFrame,
    screen_id: str,
    null_sigma: float = 1.0,
    weight_col: str = "weight_norm",
    editor: Optional[str] = None,
    min_weight: float = 0.01,
    coding_only: bool = False,
) -> pd.DataFrame:
    """Collapse per-guide scores onto protein residues.

    A guide that edits several positions contributes a *fraction* of its score to each
    residue it can edit, weighted by the editor's position-efficiency prior (the
    ``weight_norm`` column from :func:`beacon.library.map_library`). The standard error
    of the residue estimate combines the empirical spread across guides with the
    screen's own null sigma, so residues covered by a single guide are not given
    spuriously tight intervals.
    """
    if guide_residue.empty or normalised.empty:
        return pd.DataFrame()
    edges = guide_residue.copy()
    if editor is not None and "editor" in edges.columns:
        edges = edges[edges["editor"] == editor]
    if coding_only and "is_coding" in edges.columns:
        edges = edges[edges["is_coding"].astype(bool)]
    if edges.empty:
        return pd.DataFrame()
    if weight_col not in edges.columns:
        edges[weight_col] = 1.0
    edges = edges[edges[weight_col] >= min_weight]

    scores = normalised[["guide_id", "score_norm"]].drop_duplicates(subset=["guide_id"])
    m = edges.merge(scores, on="guide_id", how="inner")
    if m.empty:
        return pd.DataFrame()

    m["w"] = m[weight_col].astype(float)
    m["wx"] = m["w"] * m["score_norm"].astype(float)

    grp = m.groupby("protein_pos")
    agg = grp.agg(
        sum_w=("w", "sum"),
        sum_w2=("w", lambda s: float(np.sum(np.asarray(s, dtype=float) ** 2))),
        sum_wx=("wx", "sum"),
        n_guides=("guide_id", "nunique"),
        n_edges=("w", "size"),
        raw_mean=("score_norm", "mean"),
        raw_sd=("score_norm", lambda s: float(np.std(np.asarray(s, dtype=float), ddof=1)) if len(s) > 1 else np.nan),
        min_score=("score_norm", "min"),
        max_score=("score_norm", "max"),
        consequences=("consequence", lambda s: ";".join(sorted(set(map(str, s))))),
        aa_changes=("aa_alt", lambda s: ";".join(sorted({str(v) for v in s if isinstance(v, str) and v}))),
        guides=("guide_id", lambda s: ";".join(sorted(set(map(str, s))))[:400]),
    ).reset_index()

    agg["effect"] = agg["sum_wx"] / agg["sum_w"].replace(0, np.nan)
    # SE of a weighted mean under a common per-guide noise sigma
    se_null = float(null_sigma) * np.sqrt(agg["sum_w2"]) / agg["sum_w"].replace(0, np.nan)
    se_emp = agg["raw_sd"] / np.sqrt(agg["n_guides"].clip(lower=1))
    agg["se"] = np.fmax(se_null, se_emp.fillna(0.0))
    agg["se"] = agg["se"].replace(0, np.nan).fillna(float(null_sigma))
    agg["z"] = agg["effect"] / agg["se"]
    agg["p_two_sided"] = 2.0 * stats.norm.sf(np.abs(agg["z"].to_numpy(dtype=float)))
    agg["screen_id"] = screen_id
    if editor is not None:
        agg["editor"] = editor
    agg["effective_n"] = (agg["sum_w"] ** 2) / agg["sum_w2"].replace(0, np.nan)
    cols = [
        "screen_id", "protein_pos", "effect", "se", "z", "p_two_sided", "n_guides",
        "n_edges", "effective_n", "raw_mean", "raw_sd", "min_score", "max_score",
        "consequences", "aa_changes", "guides",
    ]
    if editor is not None:
        cols.insert(1, "editor")
    return agg[cols].sort_values("protein_pos").reset_index(drop=True)
