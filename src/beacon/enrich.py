"""Feature enrichment and predictive modelling of hit status (Aim 2.1).

Which protein features are enriched among impactful edits? Three complementary views:

* ``feature_enrichment`` -- univariate tests per feature (Mann--Whitney with an AUC
  effect size for continuous features, Fisher's exact with an odds ratio for binary
  ones), BH-corrected across features.
* ``categorical_enrichment`` -- per-level enrichment for categorical annotations
  (secondary structure, mechanism, domain, burial class).
* ``model_importance`` -- multivariate importance from a cross-validated L2 logistic
  regression and a gradient-boosted tree, with permutation importance. Multivariate
  importance is what separates genuinely informative features from ones that merely
  correlate with burial.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats

from .meta import benjamini_hochberg

__all__ = [
    "feature_enrichment",
    "categorical_enrichment",
    "model_importance",
    "ModelReport",
    "DEFAULT_CONTINUOUS_FEATURES",
    "DEFAULT_BINARY_FEATURES",
    "DEFAULT_CATEGORICAL_FEATURES",
]

DEFAULT_CONTINUOUS_FEATURES = [
    "rsa", "depth", "contact_number", "wcn", "plddt", "conservation",
    "dist_ligand", "dist_interface", "dist_functional_site",
    "destab_score", "blosum62", "grantham",
    "d_hydropathy", "d_volume", "d_charge", "d_polarity", "d_flexibility",
    "hydropathy", "volume", "helix_penalty", "sheet_propensity", "flexibility",
    "rel_position", "n_known_variants", "n_pathogenic",
]

DEFAULT_BINARY_FEATURES = [
    "in_domain", "is_functional_site", "is_ligand_contact", "is_interface",
    "in_disulfide", "has_pathogenic", "has_resistance", "introduces_proline",
    "removes_glycine", "introduces_charge", "loses_hydrophobic", "aa_class_change",
    "recapitulates_known",
]

DEFAULT_CATEGORICAL_FEATURES = ["ss3", "rsa_class", "mechanism", "domain", "aa_class_ref", "destab_class"]


def _auc_from_u(u: float, n1: int, n2: int) -> float:
    return float(u) / (n1 * n2) if n1 and n2 else float("nan")


def feature_enrichment(
    table: pd.DataFrame,
    hit_col: str = "is_hit",
    continuous: Optional[Sequence[str]] = None,
    binary: Optional[Sequence[str]] = None,
    min_group: int = 5,
) -> pd.DataFrame:
    """Univariate enrichment of each feature between hits and non-hits.

    For continuous features the effect size is the Mann--Whitney AUC: 0.5 means no
    separation, >0.5 means hits have higher values. For binary features it is the
    odds ratio from Fisher's exact test (Haldane-corrected when a cell is zero).
    """
    if hit_col not in table.columns:
        raise ValueError(f"hit column {hit_col!r} not in table")
    y = table[hit_col].fillna(False).astype(bool).to_numpy()
    if y.sum() < min_group or (~y).sum() < min_group:
        warnings.warn(
            f"too few observations for enrichment (hits={int(y.sum())}, "
            f"non-hits={int((~y).sum())}); returning empty table", stacklevel=2
        )
        return pd.DataFrame()

    cont = [c for c in (continuous if continuous is not None else DEFAULT_CONTINUOUS_FEATURES)
            if c in table.columns]
    binr = [c for c in (binary if binary is not None else DEFAULT_BINARY_FEATURES)
            if c in table.columns]

    rows: List[Dict[str, object]] = []
    for col in cont:
        v = pd.to_numeric(table[col], errors="coerce").to_numpy(dtype=float)
        ok = np.isfinite(v)
        a, b = v[ok & y], v[ok & ~y]
        if a.size < min_group or b.size < min_group:
            continue
        try:
            u = stats.mannwhitneyu(a, b, alternative="two-sided")
        except ValueError:
            continue
        auc = _auc_from_u(u.statistic, a.size, b.size)
        pooled_sd = np.sqrt((np.var(a, ddof=1) * (a.size - 1) + np.var(b, ddof=1) * (b.size - 1))
                            / max(1, a.size + b.size - 2))
        rows.append({
            "feature": col, "type": "continuous", "n_hit": int(a.size), "n_nonhit": int(b.size),
            "hit_median": round(float(np.median(a)), 4),
            "nonhit_median": round(float(np.median(b)), 4),
            "hit_mean": round(float(np.mean(a)), 4),
            "nonhit_mean": round(float(np.mean(b)), 4),
            "effect_size": round(auc, 4), "effect_type": "AUC",
            "cohens_d": round(float((np.mean(a) - np.mean(b)) / pooled_sd), 4) if pooled_sd > 0 else np.nan,
            "p_value": float(u.pvalue),
            "direction": "higher_in_hits" if auc > 0.5 else "lower_in_hits",
        })

    for col in binr:
        raw = table[col]
        v = raw.map({True: True, False: False, "True": True, "False": False,
                     1: True, 0: False, 1.0: True, 0.0: False})
        v = v.where(v.notna(), pd.to_numeric(raw, errors="coerce") > 0)
        ok = v.notna().to_numpy()
        vb = v.fillna(False).astype(bool).to_numpy()
        a11 = int(np.sum(ok & y & vb))
        a10 = int(np.sum(ok & y & ~vb))
        a01 = int(np.sum(ok & ~y & vb))
        a00 = int(np.sum(ok & ~y & ~vb))
        if (a11 + a10) < min_group or (a01 + a00) < min_group or (a11 + a01) == 0:
            continue
        table22 = [[a11, a10], [a01, a00]]
        try:
            orr, p = stats.fisher_exact(table22, alternative="two-sided")
        except ValueError:
            continue
        if not np.isfinite(orr) or orr == 0:
            orr = ((a11 + 0.5) * (a00 + 0.5)) / ((a10 + 0.5) * (a01 + 0.5))
        rows.append({
            "feature": col, "type": "binary", "n_hit": a11 + a10, "n_nonhit": a01 + a00,
            "hit_median": round(a11 / max(1, a11 + a10), 4),
            "nonhit_median": round(a01 / max(1, a01 + a00), 4),
            "hit_mean": round(a11 / max(1, a11 + a10), 4),
            "nonhit_mean": round(a01 / max(1, a01 + a00), 4),
            "effect_size": round(float(orr), 4), "effect_type": "odds_ratio",
            "cohens_d": np.nan, "p_value": float(p),
            "direction": "higher_in_hits" if orr > 1 else "lower_in_hits",
            "n_hit_positive": a11, "n_nonhit_positive": a01,
        })

    if not rows:
        return pd.DataFrame()
    out = pd.DataFrame(rows)
    out["fdr"] = benjamini_hochberg(out["p_value"])
    out["significant"] = out["fdr"] <= 0.10
    # rank by how far the effect is from the null, then significance
    out["abs_effect"] = np.where(
        out["effect_type"] == "AUC", (out["effect_size"] - 0.5).abs(),
        np.log2(out["effect_size"].clip(lower=1e-6)).abs(),
    )
    return out.sort_values(["significant", "abs_effect"], ascending=[False, False]).reset_index(drop=True)


def categorical_enrichment(
    table: pd.DataFrame,
    hit_col: str = "is_hit",
    columns: Optional[Sequence[str]] = None,
    min_level_n: int = 5,
    max_levels: int = 40,
) -> pd.DataFrame:
    """One-vs-rest Fisher enrichment for every level of each categorical column."""
    if hit_col not in table.columns:
        raise ValueError(f"hit column {hit_col!r} not in table")
    y = table[hit_col].fillna(False).astype(bool).to_numpy()
    cols = [c for c in (columns if columns is not None else DEFAULT_CATEGORICAL_FEATURES)
            if c in table.columns]
    rows: List[Dict[str, object]] = []
    for col in cols:
        s = table[col].astype(str).replace({"nan": "", "None": ""}).fillna("")
        levels = [lv for lv, n in s.value_counts().items() if lv and n >= min_level_n]
        if len(levels) > max_levels:
            levels = levels[:max_levels]
        for lv in levels:
            v = (s == lv).to_numpy()
            a11 = int(np.sum(y & v)); a10 = int(np.sum(y & ~v))
            a01 = int(np.sum(~y & v)); a00 = int(np.sum(~y & ~v))
            if (a11 + a01) < min_level_n:
                continue
            try:
                orr, p = stats.fisher_exact([[a11, a10], [a01, a00]], alternative="two-sided")
            except ValueError:
                continue
            if not np.isfinite(orr) or orr == 0:
                orr = ((a11 + 0.5) * (a00 + 0.5)) / ((a10 + 0.5) * (a01 + 0.5))
            rows.append({
                "column": col, "level": lv, "n_total": a11 + a01, "n_hit": a11,
                "frac_of_hits": round(a11 / max(1, a11 + a10), 4),
                "frac_of_nonhits": round(a01 / max(1, a01 + a00), 4),
                "hit_rate": round(a11 / max(1, a11 + a01), 4),
                "odds_ratio": round(float(orr), 4), "p_value": float(p),
            })
    if not rows:
        return pd.DataFrame()
    out = pd.DataFrame(rows)
    out["fdr"] = benjamini_hochberg(out["p_value"])
    out["significant"] = out["fdr"] <= 0.10
    return out.sort_values(["significant", "odds_ratio"], ascending=[False, False]).reset_index(drop=True)


# --------------------------------------------------------------------------------------
# multivariate models
# --------------------------------------------------------------------------------------


@dataclass
class ModelReport:
    """Cross-validated model performance and feature importances."""

    importance: pd.DataFrame
    metrics: Dict[str, float] = field(default_factory=dict)
    features_used: List[str] = field(default_factory=list)
    n_samples: int = 0
    n_positive: int = 0
    notes: str = ""

    def as_dict(self) -> Dict[str, object]:
        return {
            "metrics": self.metrics, "features_used": self.features_used,
            "n_samples": self.n_samples, "n_positive": self.n_positive, "notes": self.notes,
        }


def model_importance(
    table: pd.DataFrame,
    hit_col: str = "is_hit",
    features: Optional[Sequence[str]] = None,
    categorical: Optional[Sequence[str]] = None,
    n_splits: int = 5,
    n_repeats: int = 10,
    seed: int = 0,
    max_missing_frac: float = 0.5,
) -> ModelReport:
    """Cross-validated multivariate importance (logistic regression + gradient boosting).

    Features with more than ``max_missing_frac`` missing values are dropped; the rest
    are median-imputed and standardised. Returns permutation importance (the honest
    measure: how much held-out AUC drops when a feature is shuffled) alongside
    standardised logistic coefficients, which carry a direction.
    """
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.inspection import permutation_importance
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score, roc_auc_score
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    y = table[hit_col].fillna(False).astype(bool).to_numpy().astype(int)
    cand = list(features if features is not None
                else DEFAULT_CONTINUOUS_FEATURES + DEFAULT_BINARY_FEATURES)
    cand = [c for c in cand if c in table.columns]

    X_parts: List[pd.Series] = []
    names: List[str] = []
    for c in cand:
        col = table[c]
        if col.dtype == bool:
            v = col.astype(float)
        else:
            v = pd.to_numeric(col, errors="coerce")
            if v.notna().sum() == 0:
                mapped = col.map({True: 1.0, False: 0.0, "True": 1.0, "False": 0.0})
                if mapped.notna().sum() == 0:
                    continue
                v = mapped.astype(float)
        if v.isna().mean() > max_missing_frac or v.nunique(dropna=True) < 2:
            continue
        X_parts.append(v.astype(float))
        names.append(c)

    for c in (categorical or []):
        if c not in table.columns:
            continue
        dummies = pd.get_dummies(table[c].astype(str), prefix=c)
        for dc in dummies.columns:
            if dummies[dc].sum() >= 5:
                X_parts.append(dummies[dc].astype(float))
                names.append(dc)

    if not X_parts or y.sum() < 10 or (len(y) - y.sum()) < 10:
        return ModelReport(
            importance=pd.DataFrame(), n_samples=len(y), n_positive=int(y.sum()),
            notes="not enough signal or features for multivariate modelling",
        )

    X = pd.concat(X_parts, axis=1)
    X.columns = names
    Xv = X.to_numpy(dtype=float)

    n_splits = int(min(n_splits, max(2, y.sum(), len(y) - y.sum())))
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    logit = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
        ("clf", LogisticRegression(penalty="l2", C=1.0, max_iter=2000,
                                   class_weight="balanced", random_state=seed)),
    ])
    gbm = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("clf", HistGradientBoostingClassifier(max_depth=3, learning_rate=0.08,
                                               max_iter=250, random_state=seed)),
    ])

    metrics: Dict[str, float] = {}
    for label, model in (("logistic", logit), ("gbm", gbm)):
        try:
            prob = cross_val_predict(model, Xv, y, cv=cv, method="predict_proba")[:, 1]
            metrics[f"{label}_auc"] = round(float(roc_auc_score(y, prob)), 4)
            metrics[f"{label}_ap"] = round(float(average_precision_score(y, prob)), 4)
        except Exception as exc:  # pragma: no cover
            metrics[f"{label}_auc"] = float("nan")
            metrics[f"{label}_error"] = str(exc)[:120]
    metrics["baseline_ap"] = round(float(y.mean()), 4)

    logit.fit(Xv, y)
    coefs = logit.named_steps["clf"].coef_[0]

    gbm.fit(Xv, y)
    try:
        perm = permutation_importance(
            gbm, Xv, y, n_repeats=n_repeats, random_state=seed, scoring="roc_auc"
        )
        perm_mean, perm_sd = perm.importances_mean, perm.importances_std
    except Exception:  # pragma: no cover
        perm_mean = np.full(len(names), np.nan)
        perm_sd = np.full(len(names), np.nan)

    imp = pd.DataFrame({
        "feature": names,
        "logistic_coef": np.round(coefs, 4),
        "logistic_direction": np.where(coefs > 0, "increases_hit_odds", "decreases_hit_odds"),
        "permutation_importance": np.round(perm_mean, 5),
        "permutation_sd": np.round(perm_sd, 5),
        "missing_frac": np.round(X.isna().mean().to_numpy(), 4),
    })
    imp["abs_logistic_coef"] = imp["logistic_coef"].abs()
    imp = imp.sort_values("permutation_importance", ascending=False).reset_index(drop=True)
    imp["rank"] = np.arange(1, len(imp) + 1)

    return ModelReport(
        importance=imp, metrics=metrics, features_used=names,
        n_samples=len(y), n_positive=int(y.sum()),
        notes=(
            "permutation_importance = mean drop in ROC AUC when the feature is shuffled "
            "(gradient-boosted model); logistic_coef is standardised and carries direction."
        ),
    )
