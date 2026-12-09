"""Cross-screen harmonisation, consensus hit calling and structure-informed expansion.

This module implements Sub-aim 1.2. Three ideas:

1. **Meta-analysis across screens.** Residue-level effects from independent screens
   (different editors, cell lines, timepoints) are combined by inverse-variance
   meta-analysis with a DerSimonian--Laird random-effects term, plus a weighted
   Stouffer Z. Heterogeneity (Cochran's Q, I^2) and sign concordance are reported, so
   a residue that is only a hit in one noisy screen is not promoted.

2. **Rank-based consensus.** Robust rank aggregation (Stuart order statistics with a
   permutation null) gives a scale-free consensus that does not assume comparable
   effect sizes across assays.

3. **Structure-informed hit expansion.** Residues are rarely isolated: destabilising
   or functional edits cluster in 3D. A Gaussian kernel over inter-residue distances
   gives each residue a local neighbourhood statistic whose null is obtained by
   permuting residue labels on the same spatial graph (a Getis--Ord G* style local
   test). Residues that individually miss the significance cut but sit inside a
   significant 3D hotspot -- or inside a domain with significant burden -- are
   recovered as *expanded* hits, which is where single-residue testing loses power.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats

__all__ = [
    "benjamini_hochberg",
    "combine_screens",
    "robust_rank_aggregation",
    "spatial_hotspots",
    "domain_burden",
    "call_hits",
    "HitCallConfig",
]


def benjamini_hochberg(p: Iterable[float]) -> np.ndarray:
    """Benjamini--Hochberg FDR (q-values); NaN inputs propagate as NaN."""
    p = np.asarray(list(p), dtype=float)
    q = np.full(p.shape, np.nan)
    ok = np.isfinite(p)
    if not ok.any():
        return q
    pv = p[ok]
    n = pv.size
    order = np.argsort(pv)
    ranked = pv[order]
    adj = ranked * n / (np.arange(n) + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.clip(adj, 0, 1)
    q[ok] = out
    return q


# --------------------------------------------------------------------------------------
# meta-analysis
# --------------------------------------------------------------------------------------


def combine_screens(
    residue_scores: pd.DataFrame,
    screen_weights: Optional[Dict[str, float]] = None,
    min_screens: int = 1,
    use_random_effects: bool = True,
) -> pd.DataFrame:
    """Combine per-screen residue statistics into one consensus table.

    Parameters
    ----------
    residue_scores
        Long table with ``screen_id``, ``protein_pos``, ``effect``, ``se``, ``z``
        and (optionally) ``effective_n`` -- i.e. the concatenated output of
        :func:`beacon.screens.collapse_to_residues`.
    screen_weights
        Optional per-screen multiplier (e.g. down-weight a screen that failed QC).
    """
    required = {"screen_id", "protein_pos", "effect", "se", "z"}
    missing = required - set(residue_scores.columns)
    if missing:
        raise ValueError(f"residue_scores is missing columns: {sorted(missing)}")
    df = residue_scores.copy()
    df = df[np.isfinite(df["effect"]) & np.isfinite(df["se"]) & (df["se"] > 0)]
    if df.empty:
        return pd.DataFrame()
    sw = screen_weights or {}
    df["screen_weight"] = df["screen_id"].map(lambda s: float(sw.get(s, 1.0)))

    rows: List[Dict[str, object]] = []
    for pos, g in df.groupby("protein_pos"):
        k = len(g)
        eff = g["effect"].to_numpy(dtype=float)
        se = g["se"].to_numpy(dtype=float)
        z = g["z"].to_numpy(dtype=float)
        sweight = g["screen_weight"].to_numpy(dtype=float)
        v = se ** 2

        # inverse-variance fixed effect
        w = sweight / v
        sum_w = float(np.sum(w))
        beta_fe = float(np.sum(w * eff) / sum_w)
        se_fe = float(np.sqrt(1.0 / sum_w))

        # DerSimonian-Laird random effects
        Q = float(np.sum(w * (eff - beta_fe) ** 2))
        if k > 1:
            c = sum_w - float(np.sum(w ** 2)) / sum_w
            tau2 = max(0.0, (Q - (k - 1)) / c) if c > 0 else 0.0
            i2 = max(0.0, (Q - (k - 1)) / Q) if Q > 0 else 0.0
        else:
            tau2, i2 = 0.0, 0.0
        wr = sweight / (v + tau2)
        sum_wr = float(np.sum(wr))
        beta_re = float(np.sum(wr * eff) / sum_wr)
        se_re = float(np.sqrt(1.0 / sum_wr))

        beta = beta_re if use_random_effects else beta_fe
        se_meta = se_re if use_random_effects else se_fe
        z_meta = beta / se_meta if se_meta > 0 else np.nan

        # weighted Stouffer on the per-screen z's
        n_eff = g["effective_n"].to_numpy(dtype=float) if "effective_n" in g.columns else np.ones(k)
        n_eff = np.where(np.isfinite(n_eff) & (n_eff > 0), n_eff, 1.0)
        ws = sweight * np.sqrt(n_eff)
        z_stouffer = float(np.sum(ws * z) / np.sqrt(np.sum(ws ** 2))) if np.sum(ws ** 2) > 0 else np.nan

        sign = np.sign(beta) if beta != 0 else 1.0
        concordant = int(np.sum(np.sign(eff) == sign))

        rows.append(
            {
                "protein_pos": int(pos),
                "n_screens": k,
                "effect_meta": round(beta, 5),
                "se_meta": round(se_meta, 5),
                "z_meta": round(float(z_meta), 4) if z_meta == z_meta else np.nan,
                "effect_fixed": round(beta_fe, 5),
                "se_fixed": round(se_fe, 5),
                "z_stouffer": round(z_stouffer, 4) if z_stouffer == z_stouffer else np.nan,
                "tau2": round(tau2, 5),
                "cochran_q": round(Q, 4),
                "i2": round(i2, 4),
                "n_concordant": concordant,
                "frac_concordant": round(concordant / k, 4),
                "direction": "depleted" if beta < 0 else "enriched",
                "effect_min": round(float(np.min(eff)), 4),
                "effect_max": round(float(np.max(eff)), 4),
                "n_guides_total": int(g["n_guides"].sum()) if "n_guides" in g.columns else np.nan,
                "screens": ";".join(map(str, g["screen_id"].tolist())),
                "per_screen_effect": ";".join(f"{s}={e:.3f}" for s, e in zip(g["screen_id"], eff)),
            }
        )

    out = pd.DataFrame(rows)
    out = out[out["n_screens"] >= min_screens].copy()
    if out.empty:
        return out
    out["p_meta"] = 2.0 * stats.norm.sf(np.abs(out["z_meta"].to_numpy(dtype=float)))
    out["p_stouffer"] = 2.0 * stats.norm.sf(np.abs(out["z_stouffer"].to_numpy(dtype=float)))
    out["fdr_meta"] = benjamini_hochberg(out["p_meta"])
    out["fdr_stouffer"] = benjamini_hochberg(out["p_stouffer"])
    return out.sort_values("protein_pos").reset_index(drop=True)


# --------------------------------------------------------------------------------------
# rank aggregation
# --------------------------------------------------------------------------------------


def robust_rank_aggregation(
    residue_scores: pd.DataFrame,
    value_col: str = "effect",
    ascending: bool = True,
    n_permutations: int = 2000,
    seed: int = 0,
) -> pd.DataFrame:
    """Robust rank aggregation (Stuart order statistics) across screens.

    For each residue the normalised ranks of its effect in every screen are sorted;
    ``rho`` is the smallest Beta(i, k-i+1) tail probability over the order statistics.
    A permutation null over random rank vectors of the same length gives a p-value,
    so residues measured in few screens are not unfairly favoured.

    ``ascending=True`` ranks the most negative (depleted) effects first.
    """
    need = {"screen_id", "protein_pos", value_col}
    if need - set(residue_scores.columns):
        raise ValueError(f"robust_rank_aggregation needs columns {sorted(need)}")
    df = residue_scores[["screen_id", "protein_pos", value_col]].copy()
    df = df[np.isfinite(df[value_col])]
    if df.empty:
        return pd.DataFrame()

    # normalised ranks within each screen
    parts = []
    for sid, g in df.groupby("screen_id"):
        vals = g[value_col].to_numpy(dtype=float)
        r = stats.rankdata(vals if ascending else -vals, method="average")
        parts.append(pd.DataFrame({
            "screen_id": sid, "protein_pos": g["protein_pos"].to_numpy(),
            "nrank": r / (len(r) + 1.0),
        }))
    ranks = pd.concat(parts, ignore_index=True)

    rng = np.random.default_rng(seed)
    null_cache: Dict[int, np.ndarray] = {}

    def rho_of(sorted_ranks: np.ndarray) -> float:
        k = sorted_ranks.size
        i = np.arange(1, k + 1)
        betas = stats.beta.cdf(sorted_ranks, i, k - i + 1)
        return float(np.min(betas))

    def null_for(k: int) -> np.ndarray:
        if k not in null_cache:
            u = np.sort(rng.random((n_permutations, k)), axis=1)
            i = np.arange(1, k + 1)
            betas = stats.beta.cdf(u, i, k - i + 1)
            null_cache[k] = np.sort(betas.min(axis=1))
        return null_cache[k]

    rows = []
    for pos, g in ranks.groupby("protein_pos"):
        sr = np.sort(g["nrank"].to_numpy(dtype=float))
        k = sr.size
        rho = rho_of(sr)
        null = null_for(k)
        p = (np.searchsorted(null, rho, side="right") + 1) / (null.size + 1)
        rows.append({"protein_pos": int(pos), "rra_k": k, "rra_rho": round(rho, 6),
                     "rra_p": float(min(1.0, p))})
    out = pd.DataFrame(rows)
    out["rra_fdr"] = benjamini_hochberg(out["rra_p"])
    out["rra_rank"] = out["rra_p"].rank(method="min").astype(int)
    return out.sort_values("rra_p").reset_index(drop=True)


# --------------------------------------------------------------------------------------
# structure-informed expansion
# --------------------------------------------------------------------------------------


def spatial_hotspots(
    consensus: pd.DataFrame,
    coords: pd.DataFrame,
    stat_col: str = "z_meta",
    radius: float = 12.0,
    sigma: float = 6.0,
    n_permutations: int = 2000,
    seed: int = 0,
    min_neighbors: int = 3,
) -> pd.DataFrame:
    """Local 3D hotspot statistic with a label-permutation null.

    Parameters
    ----------
    consensus
        Table with ``protein_pos`` and the statistic to smooth (default ``z_meta``).
    coords
        Table with ``protein_pos``, ``x``, ``y``, ``z`` (from the residue feature matrix).
    radius
        Neighbourhood cut-off in Angstrom.
    sigma
        Gaussian kernel width in Angstrom; weight = exp(-d^2 / 2 sigma^2).

    Returns
    -------
    Per-residue ``spatial_stat`` (kernel-weighted mean of the neighbourhood),
    ``spatial_z`` (standardised against the permutation null for that residue's own
    neighbourhood), ``spatial_p`` and ``spatial_fdr``.
    """
    c = coords[["protein_pos", "x", "y", "z"]].dropna()
    if c.empty:
        return pd.DataFrame()
    m = consensus[["protein_pos", stat_col]].merge(c, on="protein_pos", how="inner")
    m = m[np.isfinite(m[stat_col])]
    if len(m) < max(10, min_neighbors + 1):
        return pd.DataFrame()

    pts = m[["x", "y", "z"]].to_numpy(dtype=float)
    x = m[stat_col].to_numpy(dtype=float)
    n = len(m)

    d = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=2)
    W = np.exp(-(d ** 2) / (2.0 * sigma ** 2))
    W[d > radius] = 0.0
    np.fill_diagonal(W, 1.0)
    n_neigh = (W > 0).sum(axis=1) - 1
    row_sum = W.sum(axis=1)
    Wn = W / row_sum[:, None]

    observed = Wn @ x

    rng = np.random.default_rng(seed)
    perm = np.empty((n, n_permutations))
    for b in range(n_permutations):
        perm[:, b] = x[rng.permutation(n)]
    null = Wn @ perm                        # (n, n_permutations)
    mu = null.mean(axis=1)
    sd = null.std(axis=1, ddof=1)
    sd[sd <= 0] = np.nan
    zloc = (observed - mu) / sd
    # two-sided empirical p (how often the permuted local stat is at least as extreme)
    centered = np.abs(null - mu[:, None])
    p = (np.sum(centered >= np.abs(observed - mu)[:, None], axis=1) + 1) / (n_permutations + 1)

    out = pd.DataFrame({
        "protein_pos": m["protein_pos"].to_numpy(),
        "spatial_stat": np.round(observed, 4),
        "spatial_z": np.round(zloc, 4),
        "spatial_p": p,
        "spatial_n_neighbors": n_neigh,
    })
    out.loc[out["spatial_n_neighbors"] < min_neighbors, ["spatial_z", "spatial_p"]] = np.nan
    out["spatial_fdr"] = benjamini_hochberg(out["spatial_p"])
    out["spatial_direction"] = np.where(out["spatial_stat"] < 0, "depleted", "enriched")
    return out


def domain_burden(
    consensus: pd.DataFrame,
    residue_features: pd.DataFrame,
    stat_col: str = "z_meta",
    domain_col: str = "domain",
    n_permutations: int = 5000,
    seed: int = 0,
    min_residues: int = 4,
) -> pd.DataFrame:
    """Per-domain burden test: is this domain's aggregate effect stronger than chance?

    Uses the mean statistic over the domain's measured residues with a null from
    random residue sets of the same size drawn from the same protein.
    """
    if domain_col not in residue_features.columns:
        return pd.DataFrame()
    m = consensus[["protein_pos", stat_col]].merge(
        residue_features[["protein_pos", domain_col]], on="protein_pos", how="inner"
    )
    m = m[np.isfinite(m[stat_col])]
    m[domain_col] = m[domain_col].fillna("")
    pool = m[stat_col].to_numpy(dtype=float)
    if pool.size < min_residues * 2:
        return pd.DataFrame()
    rng = np.random.default_rng(seed)

    rows = []
    for dom, g in m.groupby(domain_col):
        if not dom or len(g) < min_residues:
            continue
        k = len(g)
        obs = float(np.mean(g[stat_col].to_numpy(dtype=float)))
        idx = rng.integers(0, pool.size, size=(n_permutations, k))
        null = pool[idx].mean(axis=1)
        p = (np.sum(np.abs(null) >= abs(obs)) + 1) / (n_permutations + 1)
        rows.append({
            "domain": dom, "n_residues": k, "domain_stat": round(obs, 4),
            "domain_p": float(p),
            "domain_direction": "depleted" if obs < 0 else "enriched",
        })
    if not rows:
        return pd.DataFrame()
    out = pd.DataFrame(rows)
    out["domain_fdr"] = benjamini_hochberg(out["domain_p"])
    return out.sort_values("domain_p").reset_index(drop=True)


# --------------------------------------------------------------------------------------
# hit calling
# --------------------------------------------------------------------------------------


@dataclass
class HitCallConfig:
    """Thresholds for consensus and expanded hit calling."""

    fdr: float = 0.10
    min_abs_effect: float = 0.5
    min_screens: int = 1
    min_frac_concordant: float = 0.6
    direction: str = "both"            # both | depleted | enriched
    spatial_fdr: float = 0.10
    spatial_nominal_z: float = 1.0     # residue must at least trend to be expanded
    domain_fdr: float = 0.10
    domain_nominal_z: float = 1.5
    max_i2: float = 0.95

    def as_dict(self) -> Dict[str, object]:
        return dict(self.__dict__)



def _structure_confidence(
    df: pd.DataFrame, residue_features: Optional[pd.DataFrame]
) -> Optional[np.ndarray]:
    """Per-residue weight in [0, 1] for anything derived from 3D coordinates.

    Driven by pLDDT when the structure is a predicted model. AlphaFold's own bands
    are the reference points: >= 90 very high, 70-90 confident, 50-70 low, < 50
    "should not be interpreted", which is where a disordered region sits. Returns
    None for an experimental structure with no pLDDT column, where coordinates are
    taken at face value.
    """
    if residue_features is None or residue_features.empty:
        return None
    col = next((c for c in ("plddt", "pLDDT", "bfactor_mean", "confidence")
                if c in residue_features.columns), None)
    pos_col = next((c for c in ("protein_pos", "resnum", "position")
                    if c in residue_features.columns), None)
    if col is None or pos_col is None or "protein_pos" not in df.columns:
        return None
    lut = (residue_features.drop_duplicates(subset=[pos_col])
           .set_index(pos_col)[col])
    vals = pd.to_numeric(df["protein_pos"].map(lut), errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(vals).any():
        return None
    # pLDDT is 0-100; some tools store it 0-1
    if np.nanmax(vals) <= 1.5:
        vals = vals * 100.0
    conf = (vals - 50.0) / 40.0
    return np.clip(np.nan_to_num(conf, nan=0.0), 0.0, 1.0)


def call_hits(
    consensus: pd.DataFrame,
    spatial: Optional[pd.DataFrame] = None,
    domains: Optional[pd.DataFrame] = None,
    residue_features: Optional[pd.DataFrame] = None,
    config: Optional[HitCallConfig] = None,
) -> pd.DataFrame:
    """Assign every residue a hit tier.

    Tiers
    -----
    ``consensus``
        Significant on its own across screens (FDR, effect size, concordance).
    ``structure_expanded``
        Not individually significant, but inside a significant 3D hotspot and
        trending in the same direction -- recovered by borrowing spatial strength.
    ``domain_expanded``
        Not individually significant, but inside a domain with significant burden.
    ``nominal``
        Nominally significant only (p < 0.05) -- reported, not called.
    ``not_hit``
        Everything else.
    """
    cfg = config or HitCallConfig()
    df = consensus.copy()
    if df.empty:
        return df
    if spatial is not None and not spatial.empty:
        df = df.merge(spatial, on="protein_pos", how="left")
    if residue_features is not None and "domain" in residue_features.columns:
        df = df.merge(residue_features[["protein_pos", "domain"]], on="protein_pos", how="left")
    if domains is not None and not domains.empty and "domain" in df.columns:
        df = df.merge(domains[["domain", "domain_stat", "domain_p", "domain_fdr",
                               "domain_direction", "n_residues"]],
                      on="domain", how="left")

    z = df["z_meta"].to_numpy(dtype=float)
    eff = df["effect_meta"].to_numpy(dtype=float)
    fdr = df["fdr_meta"].to_numpy(dtype=float)
    i2 = df["i2"].to_numpy(dtype=float) if "i2" in df.columns else np.zeros(len(df))

    dir_ok = np.ones(len(df), dtype=bool)
    # accept both the analytical names and the plain ones the CLI exposes
    want = str(cfg.direction or "both").strip().lower()
    if want in ("depleted", "down", "negative", "loss"):
        dir_ok = eff < 0
    elif want in ("enriched", "up", "positive", "gain"):
        dir_ok = eff > 0
    elif want not in ("both", "any", ""):
        raise ValueError(
            f"direction must be both/depleted(down)/enriched(up), got {cfg.direction!r}")

    primary = (
        (fdr <= cfg.fdr)
        & (np.abs(eff) >= cfg.min_abs_effect)
        & (df["n_screens"].to_numpy() >= cfg.min_screens)
        & (df["frac_concordant"].to_numpy(dtype=float) >= cfg.min_frac_concordant)
        & (i2 <= cfg.max_i2)
        & dir_ok
    )

    spat_ok = np.zeros(len(df), dtype=bool)
    if "spatial_fdr" in df.columns:
        sf = df["spatial_fdr"].to_numpy(dtype=float)
        ss = df["spatial_stat"].to_numpy(dtype=float)
        same_dir = np.sign(np.nan_to_num(ss)) == np.sign(np.nan_to_num(eff))
        spat_ok = (
            (sf <= cfg.spatial_fdr)
            & (np.abs(z) >= cfg.spatial_nominal_z)
            & same_dir
            & dir_ok
        )
        spat_ok = np.nan_to_num(spat_ok, nan=False).astype(bool)

    dom_ok = np.zeros(len(df), dtype=bool)
    if "domain_fdr" in df.columns:
        dfdr = df["domain_fdr"].to_numpy(dtype=float)
        dstat = df["domain_stat"].to_numpy(dtype=float)
        same_dir = np.sign(np.nan_to_num(dstat)) == np.sign(np.nan_to_num(eff))
        dom_ok = (
            (dfdr <= cfg.domain_fdr)
            & (np.abs(z) >= cfg.domain_nominal_z)
            & same_dir
            & dir_ok
        )
        dom_ok = np.nan_to_num(dom_ok, nan=False).astype(bool)

    nominal = (df["p_meta"].to_numpy(dtype=float) < 0.05) & dir_ok

    tier = np.full(len(df), "not_hit", dtype=object)
    tier[nominal] = "nominal"
    tier[dom_ok & ~primary] = "domain_expanded"
    tier[spat_ok & ~primary] = "structure_expanded"
    tier[primary] = "consensus"
    df["hit_tier"] = tier
    df["is_hit"] = np.isin(df["hit_tier"], ["consensus", "structure_expanded", "domain_expanded"])
    df["is_consensus_hit"] = df["hit_tier"] == "consensus"

    # A single interpretable priority score for ranking the table.
    #
    # The weights encode one rule: direct evidence outranks corroboration. The
    # one-sided significance of the effect and its size are the measurement
    # (1.0 + 0.75); spatial clustering and cross-screen concordance corroborate it
    # and break ties (0.25 each). They used to carry 1.5 between them against 1.0
    # for the measurement, so a residue with no real effect could out-rank a
    # clearly depleted one on support alone -- which is how the composite ended up
    # ranking worse than its own effect term on a real screen.
    #
    # Every term here has to respect the direction being tested. p_meta is
    # two-sided, so on its own it ranks a strongly ENRICHED residue exactly as
    # highly as an equally strongly depleted one -- in a dropout screen that puts
    # the library's upward drifters at the top of the loss-of-function list. When a
    # direction is given we convert to the one-sided evidence in that direction:
    # p/2 when the sign agrees, 1 - p/2 when it does not.
    want = str(getattr(cfg, "direction", "both") or "both").strip().lower()
    p_two = np.clip(df["p_meta"].to_numpy(dtype=float), 1e-300, 1.0)
    if want in ("depleted", "down", "negative", "loss"):
        agrees = eff < 0
    elif want in ("enriched", "up", "positive", "gain"):
        agrees = eff > 0
    else:
        agrees = None
    if agrees is None:
        p_dir = p_two
    else:
        agrees = np.nan_to_num(agrees, nan=False).astype(bool)
        p_dir = np.where(agrees, p_two / 2.0, 1.0 - p_two / 2.0)
    comps = [-np.log10(np.clip(p_dir, 1e-300, 1.0))]
    w = [1.0]
    conf_note = None
    if "spatial_p" in df.columns:
        spat = -np.log10(np.clip(np.nan_to_num(df["spatial_p"].to_numpy(dtype=float),
                                               nan=1.0), 1e-300, 1.0))
        # A 3D hotspot is only as trustworthy as the coordinates it was computed on.
        # On a predicted model of a largely disordered protein (BRCA1's AlphaFold
        # model has median pLDDT around 31) the neighbourhoods are arbitrary, and
        # giving this term its full weight actively degrades the ranking. Scale it
        # per residue by confidence: full weight at pLDDT >= 90, none below 50.
        conf = _structure_confidence(df, residue_features)
        if conf is not None:
            spat = spat * conf
            conf_note = float(np.nanmean(conf))
        comps.append(spat)
        w.append(0.25)
    # Effect size must enter with its direction. Ranking a depletion screen by
    # |effect| puts strongly ENRICHED residues at the top of a list of depleted
    # hits, which is how a tiling screen's upward drifters end up looking like the
    # strongest loss-of-function calls.
    if want in ("depleted", "down", "negative", "loss"):
        signed = -eff
    elif want in ("enriched", "up", "positive", "gain"):
        signed = eff
    else:
        signed = np.abs(eff)
    comps.append(signed)
    w.append(0.75)
    comps.append(df["frac_concordant"].to_numpy(dtype=float))
    w.append(0.25)
    score = np.zeros(len(df))
    for c, wi in zip(comps, w):
        c = np.nan_to_num(c, nan=0.0)
        rng_ = np.nanmax(c) - np.nanmin(c)
        cn = (c - np.nanmin(c)) / rng_ if rng_ > 0 else np.zeros_like(c)
        score += wi * cn
    df["priority_score"] = np.round(score / sum(w), 4)
    if conf_note is not None:
        df.attrs["mean_structure_confidence"] = round(conf_note, 3)
    return df.sort_values(["is_hit", "priority_score"], ascending=[False, False]).reset_index(drop=True)
