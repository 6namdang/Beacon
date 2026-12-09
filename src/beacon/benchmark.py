"""Benchmark called hits against a ground-truth table.

The abstract asks for methods benchmarked on published and expert-provided datasets, so
this is deliberately not specific to the built-in simulation. A truth table needs only a
position column and one of:

* a boolean/0-1 column naming the true hits (``is_true_hit``, ``true_hit``, ``label``), or
* a continuous effect column (``true_effect``, ``effect``) plus a threshold, or
* a list of positions (every row is a true hit).

For a published screen the usual truth is a curated list of validated functional
residues, or a clinical label (pathogenic vs benign) per position; both fit the first
form. :func:`evaluate_hits` reports classification metrics at the called threshold and
threshold-free ranking metrics, because the two answer different questions: the first
tells you whether *this* FDR setting was sensible, the second whether the underlying
ranking is informative at all.

Tier-aware recall is reported separately, which is the point of sub-aim 1.2: a
structure-expanded hit that recovers a true functional residue missed by per-residue
testing is the method working as intended, not a false positive.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

__all__ = ["evaluate_hits", "confusion", "ranking_metrics", "benchmark_table"]

_POS_COLS = ("protein_pos", "position", "pos", "residue", "aa_pos")
_LABEL_COLS = ("is_true_hit", "true_hit", "is_hit_true", "label", "is_functional")
_EFFECT_COLS = ("true_effect", "effect_true", "effect", "true_lfc")


def _pick(df: pd.DataFrame, names: Sequence[str]) -> Optional[str]:
    lower = {c.lower(): c for c in df.columns}
    for n in names:
        if n in lower:
            return lower[n]
    return None


def _truth_labels(
    truth: pd.DataFrame, effect_threshold: float = -0.75
) -> pd.DataFrame:
    """Normalise any accepted truth format to ``protein_pos`` + ``is_true_hit``."""
    pos_col = _pick(truth, _POS_COLS)
    if pos_col is None:
        raise ValueError(
            f"truth table needs a position column (one of {', '.join(_POS_COLS)}); "
            f"found {list(truth.columns)}"
        )
    out = pd.DataFrame({"protein_pos": pd.to_numeric(truth[pos_col], errors="coerce")})
    out = out.dropna(subset=["protein_pos"])
    out["protein_pos"] = out["protein_pos"].astype(int)

    label_col = _pick(truth, _LABEL_COLS)
    effect_col = _pick(truth, _EFFECT_COLS)
    if label_col is not None:
        raw = truth.loc[out.index, label_col]
        if raw.dtype == object:
            out["is_true_hit"] = (raw.astype(str).str.strip().str.lower()
                                  .isin({"true", "1", "yes", "y", "hit", "pathogenic"}))
        else:
            out["is_true_hit"] = raw.astype(float) > 0.5
    elif effect_col is not None:
        out["is_true_hit"] = (pd.to_numeric(truth.loc[out.index, effect_col],
                                            errors="coerce") <= effect_threshold)
    else:
        out["is_true_hit"] = True          # a bare list of true-hit positions
    # A bare position list names the true hits and nothing else, so every position
    # it omits really is a negative. A table that carries labels or effect sizes
    # only speaks for the positions it covers: anything else is unknown, not benign.
    out.attrs["exhaustive"] = label_col is None and effect_col is None

    if effect_col is not None:
        out["true_effect"] = pd.to_numeric(truth.loc[out.index, effect_col],
                                           errors="coerce")
    for extra in ("is_active_site", "is_pocket", "burial", "significance"):
        col = _pick(truth, (extra,))
        if col is not None:
            out[extra] = truth.loc[out.index, col].values
    return out.drop_duplicates("protein_pos").reset_index(drop=True)


def confusion(called: np.ndarray, actual: np.ndarray) -> Dict[str, float]:
    """Precision, recall, F1, specificity and MCC for one threshold."""
    called = np.asarray(called, dtype=bool)
    actual = np.asarray(actual, dtype=bool)
    tp = int(np.sum(called & actual))
    fp = int(np.sum(called & ~actual))
    fn = int(np.sum(~called & actual))
    tn = int(np.sum(~called & ~actual))
    prec = tp / (tp + fp) if tp + fp else float("nan")
    rec = tp / (tp + fn) if tp + fn else float("nan")
    f1 = (2 * prec * rec / (prec + rec)
          if prec == prec and rec == rec and (prec + rec) > 0 else float("nan"))
    spec = tn / (tn + fp) if tn + fp else float("nan")
    denom = np.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = ((tp * tn - fp * fn) / denom) if denom > 0 else float("nan")
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": prec, "recall": rec,
            "f1": f1, "specificity": spec, "mcc": mcc}


def ranking_metrics(score: np.ndarray, actual: np.ndarray) -> Dict[str, float]:
    """ROC AUC and average precision, computed from ranks (ties handled properly).

    Higher ``score`` must mean "more likely to be a true hit".
    """
    score = np.asarray(score, dtype=float)
    actual = np.asarray(actual, dtype=bool)
    ok = np.isfinite(score)
    score, actual = score[ok], actual[ok]
    n_pos, n_neg = int(actual.sum()), int((~actual).sum())
    if n_pos == 0 or n_neg == 0:
        return {"roc_auc": float("nan"), "average_precision": float("nan"),
                "n_pos": n_pos, "n_neg": n_neg}

    # ROC AUC via the rank-sum identity, with mid-ranks for ties
    order = np.argsort(score, kind="mergesort")
    ranks = np.empty(len(score), dtype=float)
    sorted_score = score[order]
    i = 0
    while i < len(sorted_score):
        j = i
        while j + 1 < len(sorted_score) and sorted_score[j + 1] == sorted_score[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    auc = (ranks[actual].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)

    # average precision: step through the ranking from the best score down
    desc = np.argsort(-score, kind="mergesort")
    hit = actual[desc]
    tp_cum = np.cumsum(hit)
    precision = tp_cum / np.arange(1, len(hit) + 1)
    ap = float(precision[hit].sum() / n_pos)
    return {"roc_auc": float(auc), "average_precision": ap,
            "n_pos": n_pos, "n_neg": n_neg}


def benchmark_table(
    hits: pd.DataFrame,
    truth: pd.DataFrame,
    effect_threshold: float = -0.75,
    restrict_to_tested: bool = True,
    unlabelled: str = "auto",
) -> pd.DataFrame:
    """Join called hits to truth, one row per position, ready for metric computation.

    ``restrict_to_tested`` keeps only positions the screens could actually reach. Scoring
    a base editor against residues it has no guide for measures the library's PAM and
    window coverage, not the analysis method, and silently dominates recall.

    ``unlabelled`` decides what to do with a scored position the truth table says
    nothing about. Real truth sets are usually partial -- saturation genome editing
    covers the domains someone chose to saturate, a variant database covers what has
    been submitted -- and treating every unmentioned residue as a confirmed negative
    invents true negatives, which deflates precision and drags ROC AUC toward chance.
    "drop" scores only labelled positions; "negative" keeps the old behaviour;
    "auto" (the default) drops them unless the truth was a bare list of positions,
    which by construction does name every true hit.
    """
    if unlabelled not in ("auto", "drop", "negative"):
        raise ValueError(f"unlabelled must be auto/drop/negative, got {unlabelled!r}")
    t = _truth_labels(truth, effect_threshold=effect_threshold)
    exhaustive = bool(t.attrs.get("exhaustive", False))
    h = hits.copy()
    if "protein_pos" not in h.columns:
        raise ValueError("hits table has no protein_pos column")
    h["protein_pos"] = h["protein_pos"].astype(int)

    how = "left" if restrict_to_tested else "outer"
    merged = h.merge(t, on="protein_pos", how=how)
    drop_unlabelled = (unlabelled == "drop") or (unlabelled == "auto" and not exhaustive)
    if drop_unlabelled:
        keep = merged["is_true_hit"].notna()
        merged.attrs["n_unlabelled_dropped"] = int((~keep).sum())
        merged = merged[keep].reset_index(drop=True)
    merged["is_true_hit"] = merged["is_true_hit"].fillna(False).astype(bool)
    if "hit_tier" not in merged.columns:
        merged["hit_tier"] = np.where(merged.get("is_hit", False), "nominal", "not_hit")
    merged["is_called"] = merged["hit_tier"].astype(str) != "not_hit"
    merged["hit_tier"] = merged["hit_tier"].fillna("not_tested").astype(str)
    return merged


def _windowed_confusion(merged: pd.DataFrame, window: int) -> Dict[str, float]:
    """Confusion counts that forgive calls landing inside the editing window of a hit.

    A base editor edits every target base in its activity window, so a guide's effect
    cannot be attributed to one residue: the neighbours of a true functional residue are
    expected to score too. Counting those as false positives measures the technology's
    resolution limit rather than the method's accuracy. Here a call is credited if a
    true hit lies within ``window`` residues, and a true hit counts as recovered if any
    call lies within ``window`` of it - so both precision and recall are evaluated at
    the resolution base editing actually provides.
    """
    if not len(merged) or window <= 0:
        return {}
    pos = merged["protein_pos"].to_numpy(dtype=int)
    called = merged["is_called"].to_numpy(dtype=bool)
    actual = merged["is_true_hit"].to_numpy(dtype=bool)
    true_pos, call_pos = pos[actual], pos[called]
    if not len(true_pos):
        return {}

    def within(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        if not len(a) or not len(b):
            return np.zeros(len(a), dtype=bool)
        return (np.abs(a[:, None] - b[None, :]) <= window).any(axis=1)

    tp = int(within(call_pos, true_pos).sum())          # calls near a true hit
    fp = int(len(call_pos) - tp)
    recovered = int(within(true_pos, call_pos).sum())   # true hits near a call
    fn = int(len(true_pos) - recovered)
    prec = tp / len(call_pos) if len(call_pos) else float("nan")
    rec = recovered / len(true_pos)
    f1 = (2 * prec * rec / (prec + rec)
          if prec == prec and (prec + rec) > 0 else float("nan"))
    return {"tp": tp, "fp": fp, "fn": fn, "precision": prec, "recall": rec, "f1": f1}


def evaluate_hits(
    hits: pd.DataFrame,
    truth: pd.DataFrame,
    effect_threshold: float = -0.75,
    score_col: Optional[str] = None,
    restrict_to_tested: bool = True,
    bystander_window: int = 2,
    unlabelled: str = "auto",
) -> Dict[str, object]:
    """Score called hits against ground truth.

    Returns a dict with ``overall`` (classification metrics at the called threshold),
    ``ranking`` (threshold-free), ``by_tier`` (how many true hits each tier recovers,
    including the structure- and domain-expanded tiers that per-residue testing misses),
    and ``consensus_only`` (metrics if the expanded tiers were ignored), so the value of
    the expansion is explicit rather than buried in a single number.
    """
    merged = benchmark_table(hits, truth, effect_threshold, restrict_to_tested,
                             unlabelled=unlabelled)
    actual = merged["is_true_hit"].to_numpy()
    called = merged["is_called"].to_numpy()

    if score_col is None:
        for cand in ("priority_score", "neg_log10_fdr", "rra_rho", "z_meta"):
            if cand in merged.columns and merged[cand].notna().any():
                score_col = cand
                break
    score = (merged[score_col].to_numpy(dtype=float) if score_col
             else np.full(len(merged), np.nan))
    # ranking_metrics wants higher = more likely a true hit. Several of the columns
    # worth ranking by run the other way: a depleted residue has a very negative
    # effect and z, RRA's rho and every p-value are small when the evidence is
    # strong. Getting this list wrong does not look like a bug -- it silently
    # returns 1 - AUC, which reads as "slightly worse than chance" rather than as
    # an inverted ranking.
    _LOWER_IS_BETTER = (
        "z_meta", "z_stouffer", "rra_rho", "effect_meta", "effect_fixed",
        "p_meta", "fdr_meta", "p_stouffer", "fdr_stouffer", "rra_p", "rra_fdr",
        "spatial_p", "spatial_fdr", "rra_rank",
    )
    if score_col in _LOWER_IS_BETTER:
        score = -score

    out: Dict[str, object] = {
        "n_positions": int(len(merged)),
        "n_true_hits": int(actual.sum()),
        "n_called": int(called.sum()),
        "score_col": score_col,
        "effect_threshold": effect_threshold,
        "restricted_to_tested": bool(restrict_to_tested),
        "n_unlabelled_dropped": int(merged.attrs.get("n_unlabelled_dropped", 0)),
        "overall": confusion(called, actual),
        "ranking": ranking_metrics(score, actual),
        "windowed": _windowed_confusion(merged, bystander_window),
        "bystander_window": bystander_window,
    }

    tier_rows: List[Dict[str, object]] = []
    for tier, grp in merged.groupby("hit_tier", dropna=False):
        tier_rows.append({
            "hit_tier": str(tier), "n": int(len(grp)),
            "n_true_hits": int(grp["is_true_hit"].sum()),
            "precision": (float(grp["is_true_hit"].mean())
                          if str(tier) != "not_hit" and len(grp) else float("nan")),
        })
    out["by_tier"] = sorted(tier_rows, key=lambda r: -r["n_true_hits"])

    consensus_called = merged["hit_tier"].astype(str).isin(("consensus",)).to_numpy()
    if consensus_called.any():
        out["consensus_only"] = confusion(consensus_called, actual)
        expanded = merged[
            merged["hit_tier"].astype(str).isin(("structure_expanded", "domain_expanded"))
            & merged["is_true_hit"]
        ]
        out["recovered_by_expansion"] = {
            "n": int(len(expanded)),
            "positions": [int(p) for p in expanded["protein_pos"].tolist()],
        }
    return out


def format_benchmark(result: Dict[str, object]) -> str:
    """A short human-readable rendering, for the CLI and the report."""
    o = result.get("overall", {})
    r = result.get("ranking", {})
    lines = []
    if result.get("n_unlabelled_dropped"):
        lines.append(
            f"not scored            {result['n_unlabelled_dropped']} tested residues the "
            f"truth table does not cover")
    lines += [
        f"positions scored      {result.get('n_positions')} "
        f"({result.get('n_true_hits')} true hits, {result.get('n_called')} called)",
        f"precision / recall    {o.get('precision', float('nan')):.3f} / "
        f"{o.get('recall', float('nan')):.3f}   (F1 {o.get('f1', float('nan')):.3f})",
        f"specificity / MCC     {o.get('specificity', float('nan')):.3f} / "
        f"{o.get('mcc', float('nan')):.3f}",
        f"ROC AUC / avg prec.   {r.get('roc_auc', float('nan')):.3f} / "
        f"{r.get('average_precision', float('nan')):.3f}   "
        f"(ranked by {result.get('score_col')})",
    ]
    w = result.get("windowed")
    if isinstance(w, dict) and w:
        lines.append(
            f"within +/-{result.get('bystander_window')} aa   "
            f"precision {w.get('precision', float('nan')):.3f} / "
            f"recall {w.get('recall', float('nan')):.3f}   "
            f"(credits bystander-window calls)")
    co = result.get("consensus_only")
    if isinstance(co, dict):
        lines.append(
            f"consensus tier only   precision {co.get('precision', float('nan')):.3f} / "
            f"recall {co.get('recall', float('nan')):.3f}")
    rec = result.get("recovered_by_expansion")
    if isinstance(rec, dict) and rec.get("n"):
        pos = ", ".join(str(p) for p in rec["positions"][:12])
        lines.append(f"recovered by expansion {rec['n']} true hits ({pos})")
    for row in result.get("by_tier", []):
        if row["hit_tier"] == "not_hit":
            continue
        lines.append(f"  tier {row['hit_tier']:<20s} n={row['n']:<4d} "
                     f"true={row['n_true_hits']:<4d} precision={row['precision']:.3f}")
    return "\n".join(lines)
