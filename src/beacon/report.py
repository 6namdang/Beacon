"""Single-file interactive HTML report.

Everything is inlined: SVG figures are generated server-side, tables and narratives are
embedded, and the structure is embedded as PDB text. The only external resource is the
3Dmol.js viewer, loaded from a CDN; without network access every other part of the
report still works and the 3D panel explains itself.
"""

from __future__ import annotations

import base64
import datetime as _dt
import html
import json
import math
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

__all__ = ["build_report", "write_report"]


def _logo_data_uri() -> str:
    """The BEACON mark as a data URI, or "" if it is not installed.

    Inlined rather than linked so the report stays one portable file. A missing
    logo is not an error: the header simply renders without it.
    """
    try:
        from importlib.resources import files

        raw = (files("beacon") / "assets" / "logo.png").read_bytes()
    except Exception:
        return ""
    return "data:image/png;base64," + base64.b64encode(raw).decode("ascii")

# ---------------------------------------------------------------------------- palette
C_BG = "#fbfaf9"
C_PANEL = "#ffffff"
C_INK = "#1c1917"
C_MUTED = "#78716c"
C_LINE = "#e7e5e4"
C_DEPLETED = "#1d4ed8"
C_ENRICHED = "#b91c1c"
C_GRID = "#f0efed"

TIER_COLORS = {
    "consensus": "#0f766e",
    "structure_expanded": "#7c3aed",
    "domain_expanded": "#ea580c",
    "nominal": "#a8a29e",
    "not_hit": "#d6d3d1",
}
MECH_COLORS = {
    "truncating": "#111827",
    "splice_disrupting": "#4c1d95",
    "destabilizing": "#b91c1c",
    "active_site": "#0f766e",
    "ligand_pocket": "#0891b2",
    "interface": "#ca8a04",
    "buried_tolerated": "#78716c",
    "surface_tolerated": "#a8a29e",
    "synonymous": "#d6d3d1",
    "non_coding": "#e7e5e4",
}
DOMAIN_PALETTE = ["#0f766e", "#7c3aed", "#ea580c", "#0369a1", "#a16207",
                  "#be185d", "#4d7c0f", "#9333ea", "#0e7490", "#b45309"]


def _e(x) -> str:
    return html.escape("" if x is None else str(x), quote=True)


def _num(x, spec: str = ".3g", default: str = "") -> str:
    if x is None:
        return default
    try:
        f = float(x)
    except (TypeError, ValueError):
        return _e(x)
    if math.isnan(f):
        return default
    return format(f, spec)


# ---------------------------------------------------------------------------- figures


def _lollipop_svg(
    hits: pd.DataFrame,
    protein_length: int,
    domains: Optional[Sequence] = None,
    width: int = 1180,
    height: int = 400,
) -> str:
    """Needle plot of meta effect along the protein, with a domain track."""
    if hits.empty or protein_length < 1:
        return "<p class='empty'>No residue-level results to plot.</p>"
    pad_l, pad_r, pad_t = 62, 18, 18
    track_h, axis_h = 26, 46
    plot_h = height - pad_t - track_h - axis_h
    plot_w = width - pad_l - pad_r

    eff = hits["effect_meta"].to_numpy(dtype=float)
    finite = eff[np.isfinite(eff)]
    vmax = float(np.nanmax(np.abs(finite))) if finite.size else 1.0
    vmax = max(vmax * 1.12, 0.6)

    def X(pos: float) -> float:
        return pad_l + (pos - 1) / max(1, protein_length - 1) * plot_w

    def Y(val: float) -> float:
        return pad_t + plot_h / 2 - (val / vmax) * (plot_h / 2)

    parts: List[str] = [
        f'<svg viewBox="0 0 {width} {height}" class="fig" role="img" '
        f'aria-label="Per-residue consensus effect along the protein">'
    ]
    # y grid + labels
    for frac in (-1.0, -0.5, 0.0, 0.5, 1.0):
        v = vmax * frac
        y = Y(v)
        parts.append(
            f'<line x1="{pad_l}" y1="{y:.1f}" x2="{pad_l+plot_w}" y2="{y:.1f}" '
            f'stroke="{C_GRID if frac else C_LINE}" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{pad_l-8}" y="{y+3.5:.1f}" text-anchor="end" class="ax">{v:+.1f}</text>'
        )
    parts.append(
        f'<text x="14" y="{pad_t+plot_h/2:.1f}" class="ax ylab" '
        f'transform="rotate(-90 14 {pad_t+plot_h/2:.1f})" text-anchor="middle">'
        f'consensus effect (z-units)</text>'
    )

    # needles, drawn so that called hits sit on top
    order = hits.assign(_r=hits.get("is_hit", False).fillna(False).astype(int)).sort_values("_r")
    for r in order.itertuples(index=False):
        pos = getattr(r, "protein_pos", None)
        val = getattr(r, "effect_meta", None)
        if pos is None or val is None or not np.isfinite(float(val)):
            continue
        tier = str(getattr(r, "hit_tier", "not_hit"))
        is_hit = bool(getattr(r, "is_hit", False))
        col = TIER_COLORS.get(tier, "#d6d3d1")
        x, y, y0 = X(float(pos)), Y(float(val)), Y(0.0)
        rad = 4.6 if is_hit else 2.0
        op = 0.95 if is_hit else 0.45
        parts.append(
            f'<line x1="{x:.1f}" y1="{y0:.1f}" x2="{x:.1f}" y2="{y:.1f}" '
            f'stroke="{col}" stroke-width="{1.5 if is_hit else 0.8}" opacity="{op}"/>'
        )
        aa = _e(getattr(r, "aa", "") or "")
        dom = _e(getattr(r, "domain", "") or "")
        tip = (
            f"{aa}{int(pos)}"
            + (f" · {dom}" if dom else "")
            + f" · effect {float(val):+.2f} · FDR {_num(getattr(r,'fdr_meta',None),'.2g')}"
            + f" · {int(getattr(r,'n_screens',0) or 0)} screen(s) · {tier}"
        )
        parts.append(
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{rad}" fill="{col}" opacity="{op}" '
            f'class="dot" data-pos="{int(pos)}"><title>{tip}</title></circle>'
        )

    # domain track
    ty = pad_t + plot_h + 12
    parts.append(
        f'<rect x="{pad_l}" y="{ty}" width="{plot_w}" height="{track_h-10}" '
        f'fill="#f5f5f4" stroke="{C_LINE}"/>'
    )
    for i, d in enumerate(domains or []):
        try:
            s, e2, name = int(d.start), int(d.end), str(d.name)
        except AttributeError:
            continue
        s, e2 = max(1, s), min(protein_length, e2)
        if e2 < s:
            continue
        x0, x1 = X(s), X(e2)
        col = DOMAIN_PALETTE[i % len(DOMAIN_PALETTE)]
        parts.append(
            f'<rect x="{x0:.1f}" y="{ty}" width="{max(1.5, x1-x0):.1f}" height="{track_h-10}" '
            f'fill="{col}" opacity="0.75" rx="2"><title>{_e(name)} ({s}-{e2})</title></rect>'
        )
        if x1 - x0 > 46:
            parts.append(
                f'<text x="{(x0+x1)/2:.1f}" y="{ty+11.5}" text-anchor="middle" '
                f'class="domlab">{_e(name[:22])}</text>'
            )

    # x axis
    ay = ty + track_h + 4
    parts.append(
        f'<line x1="{pad_l}" y1="{ay}" x2="{pad_l+plot_w}" y2="{ay}" stroke="{C_MUTED}"/>'
    )
    step = max(1, int(round(protein_length / 10 / 10) * 10)) or 10
    ticks = list(range(1, protein_length + 1, step))
    if ticks[-1] != protein_length:
        ticks.append(protein_length)
    for t in ticks:
        x = X(t)
        parts.append(f'<line x1="{x:.1f}" y1="{ay}" x2="{x:.1f}" y2="{ay+4}" stroke="{C_MUTED}"/>')
        parts.append(f'<text x="{x:.1f}" y="{ay+16}" text-anchor="middle" class="ax">{t}</text>')
    parts.append(
        f'<text x="{pad_l+plot_w/2:.1f}" y="{ay+33}" text-anchor="middle" class="ax">'
        f'residue position</text>'
    )
    parts.append("</svg>")
    return "".join(parts)


def _heatmap_svg(
    per_screen: pd.DataFrame,
    protein_length: int,
    width: int = 1180,
    row_h: int = 22,
) -> str:
    """Residue x screen heatmap of per-screen effects."""
    if per_screen.empty:
        return "<p class='empty'>No per-screen residue table supplied.</p>"
    screens = sorted(per_screen["screen_id"].astype(str).unique())
    pad_l, pad_r, pad_t = 150, 18, 10
    plot_w = width - pad_l - pad_r
    height = pad_t + row_h * len(screens) + 30

    vals = per_screen["effect"].to_numpy(dtype=float)
    finite = vals[np.isfinite(vals)]
    vmax = float(np.nanpercentile(np.abs(finite), 98)) if finite.size else 1.0
    vmax = max(vmax, 0.5)

    def colour(v: float) -> str:
        if not np.isfinite(v):
            return "#f5f5f4"
        t = max(-1.0, min(1.0, v / vmax))
        if t < 0:
            a = abs(t)
            return f"rgb({int(255-(255-29)*a)},{int(255-(255-78)*a)},{int(255-(255-216)*a)})"
        return f"rgb({int(255-(255-185)*t)},{int(255-(255-28)*t)},{int(255-(255-28)*t)})"

    cell_w = plot_w / max(1, protein_length)
    parts = [f'<svg viewBox="0 0 {width} {height}" class="fig" role="img" '
             f'aria-label="Per-screen residue effect heatmap">']
    for i, sid in enumerate(screens):
        y = pad_t + i * row_h
        parts.append(
            f'<text x="{pad_l-8}" y="{y+row_h/2+3.5:.1f}" text-anchor="end" class="ax">'
            f'{_e(sid[:24])}</text>'
        )
        parts.append(
            f'<rect x="{pad_l}" y="{y}" width="{plot_w}" height="{row_h-3}" fill="#faf9f8"/>'
        )
        sub = per_screen[per_screen["screen_id"].astype(str) == sid]
        for r in sub.itertuples(index=False):
            pos = int(getattr(r, "protein_pos"))
            v = float(getattr(r, "effect"))
            x = pad_l + (pos - 1) * cell_w
            parts.append(
                f'<rect x="{x:.2f}" y="{y}" width="{max(1.0, cell_w):.2f}" height="{row_h-3}" '
                f'fill="{colour(v)}"><title>{_e(sid)} · residue {pos} · '
                f'effect {v:+.2f}</title></rect>'
            )
    # legend
    ly = pad_t + row_h * len(screens) + 12
    for k in range(60):
        v = -vmax + 2 * vmax * k / 59
        parts.append(
            f'<rect x="{pad_l + k*3}" y="{ly}" width="3" height="9" fill="{colour(v)}"/>'
        )
    parts.append(f'<text x="{pad_l-8}" y="{ly+8}" text-anchor="end" class="ax">effect</text>')
    parts.append(f'<text x="{pad_l}" y="{ly+22}" class="ax">{-vmax:+.1f}</text>')
    parts.append(f'<text x="{pad_l+180}" y="{ly+22}" text-anchor="end" class="ax">{vmax:+.1f}</text>')
    parts.append("</svg>")
    return "".join(parts)


def _bar_svg(
    labels: Sequence[str],
    values: Sequence[float],
    colors: Optional[Sequence[str]] = None,
    width: int = 560,
    bar_h: int = 20,
    value_fmt: str = "{:.2f}",
    centre: Optional[float] = None,
    title: str = "",
) -> str:
    if not len(labels):
        return "<p class='empty'>Nothing to show.</p>"
    pad_l, pad_r, pad_t = 190, 60, 8
    plot_w = width - pad_l - pad_r
    height = pad_t + bar_h * len(labels) + 16
    vals = np.asarray(values, dtype=float)
    if centre is None:
        vmax = float(np.nanmax(np.abs(vals))) or 1.0
        zero_x = pad_l
        scale = plot_w / vmax
    else:
        dev = float(np.nanmax(np.abs(vals - centre))) or 1.0
        vmax = dev
        zero_x = pad_l + plot_w / 2
        scale = (plot_w / 2) / dev

    parts = [f'<svg viewBox="0 0 {width} {height}" class="fig" role="img" aria-label="{_e(title)}">']
    if centre is not None:
        parts.append(
            f'<line x1="{zero_x}" y1="{pad_t}" x2="{zero_x}" y2="{height-16}" '
            f'stroke="{C_LINE}" stroke-dasharray="3 3"/>'
        )
    for i, (lab, v) in enumerate(zip(labels, vals)):
        y = pad_t + i * bar_h
        if centre is None:
            x0, w = pad_l, max(1.0, abs(v) * scale)
            col = (colors[i] if colors else C_DEPLETED)
        else:
            d = (v - centre) * scale
            x0 = zero_x + min(0.0, d)
            w = max(1.0, abs(d))
            col = (colors[i] if colors else (C_ENRICHED if v > centre else C_DEPLETED))
        parts.append(
            f'<rect x="{x0:.1f}" y="{y}" width="{w:.1f}" height="{bar_h-6}" fill="{col}" '
            f'opacity="0.85" rx="2"/>'
        )
        parts.append(
            f'<text x="{pad_l-8}" y="{y+bar_h-9}" text-anchor="end" class="ax">'
            f'{_e(str(lab)[:30])}</text>'
        )
        parts.append(
            f'<text x="{width-pad_r+6}" y="{y+bar_h-9}" class="ax">'
            f'{_e(value_fmt.format(v))}</text>'
        )
    parts.append("</svg>")
    return "".join(parts)


# ----------------------------------------------------------------------------- tables


def _html_table(df: pd.DataFrame, columns: Sequence[str], table_id: str,
                formats: Optional[Dict[str, str]] = None,
                max_rows: int = 1500) -> str:
    formats = formats or {}
    cols = [c for c in columns if c in df.columns]
    if not cols or df.empty:
        return "<p class='empty'>No rows.</p>"
    head = "".join(
        f'<th data-col="{i}" tabindex="0" role="button">{_e(c.replace("_", " "))}</th>'
        for i, c in enumerate(cols)
    )
    body: List[str] = []
    for r in df[cols].head(max_rows).itertuples(index=False):
        tds = []
        for c, v in zip(cols, r):
            if c in formats:
                txt = _num(v, formats[c])
            elif isinstance(v, (float, np.floating)):
                txt = _num(v, ".4g")
            elif isinstance(v, (bool, np.bool_)):
                txt = "yes" if v else ""
            else:
                txt = _e(v)
            cls = ""
            if c == "hit_tier":
                cls = f' class="tier t-{_e(str(v))}"'
            tds.append(f"<td{cls}>{txt}</td>")
        body.append("<tr>" + "".join(tds) + "</tr>")
    return (
        f'<div class="tablewrap"><table id="{table_id}" class="data">'
        f"<thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody></table></div>"
    )


# ----------------------------------------------------------------------------- report


def build_report(
    gene: str,
    transcript_id: str,
    protein_length: int,
    hits: pd.DataFrame,
    variants: pd.DataFrame,
    per_screen: Optional[pd.DataFrame] = None,
    qc: Optional[pd.DataFrame] = None,
    enrichment: Optional[pd.DataFrame] = None,
    categorical: Optional[pd.DataFrame] = None,
    model_importance: Optional[pd.DataFrame] = None,
    domains: Optional[Sequence] = None,
    narratives: Optional[Sequence[Tuple[int, str]]] = None,
    summary: Optional[Dict[str, object]] = None,
    known_overlap: Optional[pd.DataFrame] = None,
    structure_pdb: Optional[str] = None,
    structure_name: str = "",
    library_summary: Optional[pd.DataFrame] = None,
    config: Optional[Dict[str, object]] = None,
    llm_narrative: Optional[str] = None,
    warnings_list: Optional[Sequence[str]] = None,
) -> str:
    """Assemble the full single-file HTML report."""
    now = _dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    summary = summary or {}
    hits = hits.copy() if hits is not None else pd.DataFrame()

    # ---- headline numbers
    n_hits = int(summary.get("n_hits", 0) or 0)
    tiers = summary.get("tier_counts", {}) or {}
    cards = [
        ("residues tested", f"{int(summary.get('n_residues_tested', 0) or 0):,}"),
        ("hits called", f"{n_hits:,}"),
        ("consensus", f"{int(tiers.get('consensus', 0)):,}"),
        ("structure-expanded", f"{int(tiers.get('structure_expanded', 0)):,}"),
        ("screens", f"{len(summary.get('screens', []) or []) or (len(qc) if qc is not None else 0)}"),
    ]
    if summary.get("unfolding_vs_function"):
        cards.append(("hit mechanism", str(summary["unfolding_vs_function"])))
    card_html = "".join(
        f'<div class="card"><div class="cval">{_e(v)}</div>'
        f'<div class="clab">{_e(k)}</div></div>'
        for k, v in cards
    )

    # ---- verdict block: the question the abstract poses
    verdict_bits: List[str] = []
    n_missense_hit = int(summary.get("missense_hit_edits", 0) or 0)
    if summary.get("frac_destabilizing") is not None and n_missense_hit > 0:
        fd = float(summary["frac_destabilizing"])
        ff = float(summary.get("frac_functional_site", 0) or 0)
        verdict_bits.append(
            f"Of {n_missense_hit} missense edits at hit residues, "
            f"<strong>{fd:.0%}</strong> are classified as destabilising the fold and "
            f"<strong>{ff:.0%}</strong> as disrupting a functional site, ligand pocket or "
            f"interface &mdash; overall <strong>{_e(summary.get('unfolding_vs_function',''))}</strong>."
        )
    elif summary.get("frac_destabilizing") is not None:
        # percentages of nothing are not a finding: say why there is no verdict
        verdict_bits.append(
            "No missense edit reached a called hit residue, so no fold-versus-function "
            "verdict can be given. Any signal here is from truncating, splice-altering "
            "or non-coding edits."
        )
    if summary.get("median_destab_hits") is not None:
        verdict_bits.append(
            f"Median destabilisation prior is {float(summary['median_destab_hits']):.2f} at hit "
            f"residues versus {_num(summary.get('median_destab_nonhits'), '.2f')} elsewhere."
        )
    if summary.get("n_hit_edits_recapitulating_known"):
        rec = summary.get("recapitulated_variants", []) or []
        verdict_bits.append(
            f"<strong>{int(summary['n_hit_edits_recapitulating_known'])}</strong> hit edits exactly "
            f"recapitulate a catalogued variant"
            + (f" ({_e(', '.join(rec[:10]))})" if rec else "")
            + "."
        )
    if summary.get("n_hit_residues_with_resistance"):
        verdict_bits.append(
            f"{int(summary['n_hit_residues_with_resistance'])} hit residues carry a reported "
            f"drug-resistance variant."
        )
    if summary.get("n_screens_failing_qc"):
        verdict_bits.append(
            f"<em>{int(summary['n_screens_failing_qc'])} screen(s) failed QC</em> and should be "
            f"down-weighted or excluded."
        )
    verdict = (
        "<div class='verdict'>" + "".join(f"<p>{b}</p>" for b in verdict_bits) + "</div>"
        if verdict_bits else ""
    )

    # ---- figures
    fig_lolli = _lollipop_svg(hits, protein_length, domains)
    fig_heat = _heatmap_svg(per_screen if per_screen is not None else pd.DataFrame(), protein_length)

    mech_counts = summary.get("mechanism_counts", {}) or {}
    mech_items = sorted(mech_counts.items(), key=lambda kv: -kv[1])[:10]
    fig_mech = _bar_svg(
        [k for k, _ in mech_items], [float(v) for _, v in mech_items],
        colors=[MECH_COLORS.get(k, "#78716c") for k, _ in mech_items],
        value_fmt="{:.0f}", title="Mechanism of hit edits",
    ) if mech_items else "<p class='empty'>No mechanism assignments.</p>"

    fig_enrich = "<p class='empty'>Enrichment not computed.</p>"
    if enrichment is not None and not enrichment.empty:
        en = enrichment.head(14).copy()
        aucs = en[en["effect_type"] == "AUC"]
        if not aucs.empty:
            fig_enrich = _bar_svg(
                aucs["feature"].tolist(), aucs["effect_size"].astype(float).tolist(),
                centre=0.5, value_fmt="{:.2f}",
                title="Univariate feature enrichment (Mann-Whitney AUC)",
            )
        ors = en[en["effect_type"] == "odds_ratio"]
        if not ors.empty:
            fig_enrich += _bar_svg(
                ors["feature"].tolist(),
                np.log2(ors["effect_size"].astype(float).clip(lower=1e-3)).tolist(),
                centre=0.0, value_fmt="{:+.2f}",
                title="Binary feature enrichment (log2 odds ratio)",
            )

    fig_import = "<p class='empty'>Multivariate model not fitted.</p>"
    if model_importance is not None and not model_importance.empty:
        mi = model_importance.head(14)
        fig_import = _bar_svg(
            mi["feature"].tolist(),
            mi["permutation_importance"].astype(float).tolist(),
            value_fmt="{:.3f}", title="Permutation importance (drop in held-out AUC)",
        )

    # ---- tables
    # Show the residues that were actually called, best first. The full table still
    # holds every tested residue, so the tier filter below can bring the rest back;
    # listing them by default put 23 "not_hit" rows under a heading saying "hits".
    hits_called = hits
    if "hit_tier" in hits.columns:
        called = hits["hit_tier"].astype(str) != "not_hit"
        if called.any():
            hits_called = hits[called]
    if "priority_score" in hits_called.columns:
        hits_called = hits_called.sort_values("priority_score", ascending=False)
    n_not_called = int(len(hits) - len(hits_called))
    n_inherited = 0
    if "attribution" in hits_called.columns:
        n_inherited = int((hits_called["attribution"].astype(str) == "inherited").sum())
    hits_caption = (
        f"{len(hits_called)} called residues, highest priority first."
        + (f" {n_not_called} further tested residues were not called and are not listed;"
           " their numbers are in hits.csv." if n_not_called else "")
        + (f" {n_inherited} carry no coding change of their own and inherit their "
           "statistic from a residue co-edited by the same guide (attribution = "
           "inherited); the driver is named in driver_positions."
           if n_inherited else "")
    )

    hits_tbl = _html_table(
        hits_called,
        ["protein_pos", "aa", "hit_tier", "attribution", "driver_positions", "domain",
         "effect_meta", "z_meta", "fdr_meta",
         "n_screens", "frac_concordant", "i2", "spatial_z", "spatial_fdr",
         "priority_score", "per_screen_effect"],
        "hitstable",
        formats={"effect_meta": "+.3f", "z_meta": "+.2f", "fdr_meta": ".2g",
                 "frac_concordant": ".2f", "i2": ".2f", "spatial_z": "+.2f",
                 "spatial_fdr": ".2g", "priority_score": ".3f"},
    )
    var_cols = ["guide_id", "editor", "protein_pos", "hgvs_c", "hgvs_p", "consequence",
                "mechanism", "destab_score", "destab_class", "rsa", "ss3", "domain",
                "grantham", "recapitulates_known", "recapitulated_variant"]
    variants_tbl = _html_table(
        variants, var_cols, "vartable",
        formats={"destab_score": ".2f", "rsa": ".2f", "grantham": ".0f"},
    )
    qc_tbl = _html_table(
        qc if qc is not None else pd.DataFrame(),
        ["screen_id", "editor", "cell_line", "timepoint", "n_guides", "n_replicates",
         "replicate_r_mean", "n_positive_controls", "n_negative_controls",
         "control_auc", "control_separation", "score_sd", "qc_pass", "qc_flags"],
        "qctable",
        formats={"replicate_r_mean": ".3f", "control_auc": ".3f",
                 "control_separation": ".2f", "score_sd": ".2f"},
    )
    enrich_tbl = _html_table(
        enrichment if enrichment is not None else pd.DataFrame(),
        ["feature", "type", "effect_size", "effect_type", "hit_median", "nonhit_median",
         "cohens_d", "p_value", "fdr", "direction", "n_hit", "n_nonhit"],
        "entable",
        formats={"effect_size": ".3f", "hit_median": ".3g", "nonhit_median": ".3g",
                 "cohens_d": "+.2f", "p_value": ".2g", "fdr": ".2g"},
    )
    cat_tbl = _html_table(
        categorical if categorical is not None else pd.DataFrame(),
        ["column", "level", "n_total", "n_hit", "hit_rate", "odds_ratio", "p_value", "fdr"],
        "cattable",
        formats={"hit_rate": ".3f", "odds_ratio": ".2f", "p_value": ".2g", "fdr": ".2g"},
    )
    known_tbl = _html_table(
        known_overlap if known_overlap is not None else pd.DataFrame(),
        ["protein_pos", "aa_ref", "aa_alt", "hgvs_p", "editor", "guide_id", "mechanism",
         "hit_tier", "effect_meta", "fdr_meta", "recapitulates_known",
         "recapitulated_variant", "catalogue_detail"],
        "knowntable",
        formats={"effect_meta": "+.3f", "fdr_meta": ".2g"},
    )
    lib_tbl = _html_table(
        library_summary if library_summary is not None else pd.DataFrame(),
        ["editor", "kind", "window", "guides", "guides_with_edit", "guides_with_bystander",
         "edits", "missense_variant", "stop_gained", "synonymous_variant",
         "splice_donor_variant", "splice_acceptor_variant", "intron_variant"],
        "libtable",
    )
    imp_tbl = _html_table(
        model_importance if model_importance is not None else pd.DataFrame(),
        ["rank", "feature", "permutation_importance", "permutation_sd", "logistic_coef",
         "logistic_direction", "missing_frac"],
        "imptable",
        formats={"permutation_importance": ".4f", "permutation_sd": ".4f",
                 "logistic_coef": "+.3f", "missing_frac": ".2f"},
    )

    # ---- narratives
    narr_html = "<p class='empty'>No hit narratives generated.</p>"
    if narratives:
        blocks = []
        for pos, text in narratives:
            body = _md_to_html(text)
            blocks.append(
                f"<details class='narr'><summary>residue {int(pos)}</summary>{body}</details>"
            )
        narr_html = "".join(blocks)

    llm_html = ""
    if llm_narrative:
        llm_html = (
            "<section id='llm'><h2>Model-written synthesis</h2>"
            "<p class='note'>Generated by a language model from the evidence pack below. "
            "Every claim should be checkable against the tables above; treat it as a "
            "draft interpretation, not a result.</p>"
            f"<div class='llmbox'>{_md_to_html(llm_narrative)}</div></section>"
        )

    # ---- 3D viewer
    struct_html = (
        "<p class='empty'>No structure supplied, so the 3D panel is unavailable. "
        "Pass <code>--structure</code> (a PDB/mmCIF file or an AlphaFold model) to enable it.</p>"
    )
    struct_js = "null"
    colour_js = "{}"
    if structure_pdb:
        struct_html = (
            '<div id="viewer" class="viewer"></div>'
            '<div class="vlegend">'
            f'<span><i style="background:{C_DEPLETED}"></i>depleted</span>'
            f'<span><i style="background:#e7e5e4"></i>no effect / untested</span>'
            f'<span><i style="background:{C_ENRICHED}"></i>enriched</span>'
            '<span class="muted">grey ribbon = residues the library does not reach</span>'
            "</div>"
            '<p id="viewerfallback" class="empty" hidden>The 3D viewer script could not be '
            "loaded (it comes from a CDN). Everything else in this report works offline.</p>"
        )
        struct_js = json.dumps(structure_pdb)
        cmap: Dict[str, str] = {}
        if not hits.empty:
            eff = hits["effect_meta"].to_numpy(dtype=float)
            fin = eff[np.isfinite(eff)]
            vmax = float(np.nanpercentile(np.abs(fin), 98)) if fin.size else 1.0
            vmax = max(vmax, 0.5)
            for r in hits.itertuples(index=False):
                v = getattr(r, "effect_meta", None)
                p = getattr(r, "protein_pos", None)
                if p is None or v is None or not np.isfinite(float(v)):
                    continue
                t = max(-1.0, min(1.0, float(v) / vmax))
                if t < 0:
                    a = abs(t)
                    col = f"rgb({int(255-(255-29)*a)},{int(255-(255-78)*a)},{int(255-(255-216)*a)})"
                else:
                    col = f"rgb({int(255-(255-185)*t)},{int(255-(255-28)*t)},{int(255-(255-28)*t)})"
                cmap[str(int(p))] = col
        colour_js = json.dumps(cmap)

    cfg_html = ""
    if config:
        cfg_html = (
            "<pre class='cfg'>" + _e(json.dumps(config, indent=2, default=str)) + "</pre>"
        )
    warn_html = ""
    if warnings_list:
        warn_html = (
            "<div class='warn'><strong>Notes from the pipeline</strong><ul>"
            + "".join(f"<li>{_e(w)}</li>" for w in warnings_list)
            + "</ul></div>"
        )

    _logo = _logo_data_uri()
    return _TEMPLATE.format(
        title=_e(f"BEACON — {gene or transcript_id}"),
        gene=_e(gene or "—"),
        transcript=_e(transcript_id or "—"),
        plen=protein_length,
        structure_name=_e(structure_name or "none"),
        generated=_e(now),
        cards=card_html,
        verdict=verdict,
        warn=warn_html,
        fig_lolli=fig_lolli,
        fig_heat=fig_heat,
        fig_mech=fig_mech,
        fig_enrich=fig_enrich,
        fig_import=fig_import,
        hits_tbl=hits_tbl,
        hits_caption=hits_caption,
        logo=(f'<img class="logo" src="{_logo}" alt="">' if _logo else ""),
        variants_tbl=variants_tbl,
        qc_tbl=qc_tbl,
        enrich_tbl=enrich_tbl,
        cat_tbl=cat_tbl,
        known_tbl=known_tbl,
        lib_tbl=lib_tbl,
        imp_tbl=imp_tbl,
        narratives=narr_html,
        llm=llm_html,
        struct=struct_html,
        struct_js=struct_js,
        colour_js=colour_js,
        cfg=cfg_html,
        css=_CSS,
        js=_JS,
    )


def _md_to_html(text: str) -> str:
    """Minimal markdown rendering for the generated narratives (headings/bold/code/lists)."""
    import re

    out: List[str] = []
    in_ul = False
    for raw in text.splitlines():
        line = raw.rstrip()
        if not line:
            if in_ul:
                out.append("</ul>")
                in_ul = False
            continue
        esc = _e(line)
        esc = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", esc)
        esc = re.sub(r"`(.+?)`", r"<code>\1</code>", esc)
        if line.startswith("### "):
            if in_ul:
                out.append("</ul>")
                in_ul = False
            out.append(f"<h4>{esc[4:]}</h4>")
        elif line.startswith("## "):
            if in_ul:
                out.append("</ul>")
                in_ul = False
            out.append(f"<h3>{esc[3:]}</h3>")
        elif line.startswith("- "):
            if not in_ul:
                out.append("<ul>")
                in_ul = True
            out.append(f"<li>{esc[2:]}</li>")
        else:
            if in_ul:
                out.append("</ul>")
                in_ul = False
            out.append(f"<p>{esc}</p>")
    if in_ul:
        out.append("</ul>")
    return "".join(out)


def write_report(path: str, **kwargs) -> str:
    html_text = build_report(**kwargs)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(html_text)
    return path


# ---------------------------------------------------------------------------- assets

_CSS = f"""
:root {{
  --bg: {C_BG}; --panel: {C_PANEL}; --ink: {C_INK}; --muted: {C_MUTED};
  --line: {C_LINE}; --dep: {C_DEPLETED}; --enr: {C_ENRICHED};
}}
* {{ box-sizing: border-box; }}
body {{
  margin: 0; background: var(--bg); color: var(--ink);
  font: 15px/1.55 ui-sans-serif, -apple-system, "Segoe UI", Inter, Roboto, sans-serif;
  -webkit-font-smoothing: antialiased;
}}
.wrap {{ max-width: 1240px; margin: 0 auto; padding: 32px 24px 96px; }}
header.top {{ border-bottom: 2px solid var(--ink); padding-bottom: 18px; margin-bottom: 26px; }}
.brandrow {{ display: flex; align-items: center; gap: 18px; }}
.brandtext {{ min-width: 0; }}
.brandrow .logo {{ width: 64px; height: 64px; flex: none; image-rendering: pixelated; }}
@media (max-width: 560px) {{ .brandrow .logo {{ width: 44px; height: 44px; }} }}
h1 {{ font-size: 27px; margin: 0 0 6px; letter-spacing: -0.015em; font-weight: 650; }}
h1 .brand {{ font-weight: 400; color: var(--muted); }}
.meta {{ color: var(--muted); font-size: 13.5px; }}
.meta code {{ background: #f2f1ef; padding: 1px 5px; border-radius: 3px; font-size: 12.5px; }}
h2 {{ font-size: 18.5px; margin: 42px 0 12px; letter-spacing: -0.01em; font-weight: 620; }}
h3 {{ font-size: 15px; margin: 24px 0 8px; font-weight: 620; }}
h4 {{ font-size: 14.5px; margin: 14px 0 6px; font-weight: 620; }}
p {{ margin: 8px 0; }}
.note, .empty {{ color: var(--muted); font-size: 13.5px; }}
.empty {{ font-style: italic; padding: 10px 0; }}
.cards {{ display: flex; flex-wrap: wrap; gap: 10px; margin: 20px 0 8px; }}
.card {{
  background: var(--panel); border: 1px solid var(--line); border-radius: 8px;
  padding: 13px 17px; min-width: 128px; flex: 1 1 128px;
}}
.cval {{ font-size: 23px; font-weight: 640; letter-spacing: -0.02em; }}
.clab {{ color: var(--muted); font-size: 11.5px; text-transform: uppercase;
         letter-spacing: 0.055em; margin-top: 3px; }}
.verdict {{
  background: #fffdf7; border: 1px solid #efe6cf; border-left: 3px solid #b45309;
  border-radius: 7px; padding: 14px 18px; margin: 18px 0 6px; font-size: 14.5px;
}}
.verdict p {{ margin: 6px 0; }}
.warn {{
  background: #fef7f6; border: 1px solid #f3dedb; border-left: 3px solid var(--enr);
  border-radius: 7px; padding: 12px 18px; margin: 16px 0; font-size: 13.5px;
}}
.warn ul {{ margin: 6px 0 0; padding-left: 20px; }}
section {{
  background: var(--panel); border: 1px solid var(--line); border-radius: 10px;
  padding: 6px 22px 22px; margin: 20px 0;
}}
.fig {{ width: 100%; height: auto; display: block; margin: 6px 0 2px; }}
text.ax {{ font: 11px ui-sans-serif, sans-serif; fill: {C_MUTED}; }}
text.ylab {{ font-size: 11.5px; }}
text.domlab {{ font: 10px ui-sans-serif, sans-serif; fill: #fff; font-weight: 600; }}
circle.dot {{ cursor: pointer; }}
circle.dot:hover {{ stroke: #000; stroke-width: 1.4; }}
.legend {{ display: flex; flex-wrap: wrap; gap: 14px; font-size: 12.5px;
           color: var(--muted); margin: 4px 0 14px; }}
.legend span {{ display: inline-flex; align-items: center; gap: 6px; }}
.legend i, .vlegend i {{ width: 11px; height: 11px; border-radius: 3px; display: inline-block; }}
.twocol {{ display: grid; grid-template-columns: 1fr 1fr; gap: 24px; }}
@media (max-width: 900px) {{ .twocol {{ grid-template-columns: 1fr; }} }}
.tablewrap {{ overflow: auto; max-height: 560px; border: 1px solid var(--line);
              border-radius: 7px; margin-top: 10px; }}
table.data {{ border-collapse: collapse; width: 100%; font-size: 12.5px;
              font-variant-numeric: tabular-nums; }}
table.data th {{
  position: sticky; top: 0; background: #f7f6f4; text-align: left; padding: 8px 10px;
  border-bottom: 1px solid var(--line); font-weight: 620; white-space: nowrap;
  cursor: pointer; user-select: none; font-size: 11.5px; text-transform: uppercase;
  letter-spacing: 0.03em; color: #57534e;
}}
table.data th:hover {{ background: #efedea; }}
table.data td {{ padding: 6px 10px; border-bottom: 1px solid #f5f4f2; white-space: nowrap; }}
table.data tbody tr:hover {{ background: #fcfbf9; }}
td.tier {{ font-weight: 600; }}
td.t-consensus {{ color: {TIER_COLORS['consensus']}; }}
td.t-structure_expanded {{ color: {TIER_COLORS['structure_expanded']}; }}
td.t-domain_expanded {{ color: {TIER_COLORS['domain_expanded']}; }}
td.t-nominal, td.t-not_hit {{ color: var(--muted); }}
.toolbar {{ display: flex; gap: 10px; align-items: center; margin: 12px 0 0;
            flex-wrap: wrap; }}
.toolbar input, .toolbar select {{
  font: inherit; font-size: 13px; padding: 6px 10px; border: 1px solid var(--line);
  border-radius: 6px; background: #fff; color: var(--ink);
}}
.toolbar input {{ min-width: 240px; }}
.viewer {{ width: 100%; height: 480px; border: 1px solid var(--line);
           border-radius: 8px; position: relative; background: #fff; }}
.vlegend {{ display: flex; gap: 14px; font-size: 12.5px; color: var(--muted);
            margin-top: 10px; flex-wrap: wrap; align-items: center; }}
details.narr {{ border: 1px solid var(--line); border-radius: 7px; padding: 4px 14px;
                margin: 8px 0; background: #fff; }}
details.narr summary {{ cursor: pointer; font-weight: 600; padding: 7px 0;
                        font-size: 13.5px; }}
details.narr[open] summary {{ border-bottom: 1px solid var(--line); margin-bottom: 8px; }}
details.narr p, details.narr li {{ font-size: 13.5px; }}
code {{ font: 12.5px ui-monospace, SFMono-Regular, Menlo, monospace;
        background: #f2f1ef; padding: 1px 5px; border-radius: 3px; }}
pre.cfg {{ background: #f7f6f4; border: 1px solid var(--line); border-radius: 7px;
           padding: 14px; overflow: auto; font-size: 12px; max-height: 320px; }}
.llmbox {{ background: #fafaf9; border: 1px solid var(--line); border-radius: 7px;
           padding: 14px 18px; }}
footer {{ color: var(--muted); font-size: 12.5px; margin-top: 40px;
          border-top: 1px solid var(--line); padding-top: 16px; }}
"""

_JS = """
// sortable tables
document.querySelectorAll('table.data').forEach(function (tbl) {
  tbl.querySelectorAll('th').forEach(function (th, idx) {
    var dir = 0;
    function sort() {
      dir = dir === 1 ? -1 : 1;
      var tb = tbl.querySelector('tbody');
      var rows = Array.prototype.slice.call(tb.querySelectorAll('tr'));
      rows.sort(function (a, b) {
        var x = a.children[idx] ? a.children[idx].textContent.trim() : '';
        var y = b.children[idx] ? b.children[idx].textContent.trim() : '';
        var nx = parseFloat(x), ny = parseFloat(y);
        var bothNum = !isNaN(nx) && !isNaN(ny) && /^[-+0-9.eE]+$/.test(x) && /^[-+0-9.eE]+$/.test(y);
        if (bothNum) return (nx - ny) * dir;
        return x.localeCompare(y) * dir;
      });
      rows.forEach(function (r) { tb.appendChild(r); });
    }
    th.addEventListener('click', sort);
    th.addEventListener('keydown', function (ev) {
      if (ev.key === 'Enter' || ev.key === ' ') { ev.preventDefault(); sort(); }
    });
  });
});

// text filters
function wireFilter(inputId, tableId, selectId) {
  var input = document.getElementById(inputId);
  var table = document.getElementById(tableId);
  var select = selectId ? document.getElementById(selectId) : null;
  if (!input || !table) return;
  function apply() {
    var q = input.value.toLowerCase();
    var tier = select ? select.value : '';
    table.querySelectorAll('tbody tr').forEach(function (tr) {
      var txt = tr.textContent.toLowerCase();
      var okQ = !q || txt.indexOf(q) !== -1;
      var okT = !tier || txt.indexOf(tier.toLowerCase()) !== -1;
      tr.hidden = !(okQ && okT);
    });
  }
  input.addEventListener('input', apply);
  if (select) select.addEventListener('change', apply);
}
wireFilter('hitfilter', 'hitstable', 'tierfilter');
wireFilter('varfilter', 'vartable');

// clicking a needle filters the hit table to that residue
document.querySelectorAll('circle.dot').forEach(function (c) {
  c.addEventListener('click', function () {
    var f = document.getElementById('hitfilter');
    if (!f) return;
    f.value = c.getAttribute('data-pos');
    f.dispatchEvent(new Event('input'));
    var t = document.getElementById('hitstable');
    if (t) t.scrollIntoView({ behavior: 'smooth', block: 'center' });
  });
});

// 3D structure
(function () {
  var pdb = window.__BEACON_PDB__;
  var colours = window.__BEACON_COLOURS__ || {};
  if (!pdb) return;
  function start() {
    if (typeof window.$3Dmol === 'undefined') {
      var fb = document.getElementById('viewerfallback');
      if (fb) fb.hidden = false;
      var v = document.getElementById('viewer');
      if (v) v.style.display = 'none';
      return;
    }
    var el = document.getElementById('viewer');
    if (!el) return;
    var viewer = window.$3Dmol.createViewer(el, { backgroundColor: 'white' });
    viewer.addModel(pdb, 'pdb');
    viewer.setStyle({}, { cartoon: { color: '#e7e5e4' } });
    Object.keys(colours).forEach(function (pos) {
      viewer.setStyle({ resi: parseInt(pos, 10) },
                      { cartoon: { color: colours[pos] } });
    });
    viewer.addStyle({ hetflag: true }, { stick: { radius: 0.18, colorscheme: 'greenCarbon' } });
    viewer.zoomTo();
    viewer.render();
    window.addEventListener('resize', function () { viewer.resize(); viewer.render(); });
  }
  if (document.readyState === 'complete') { start(); }
  else { window.addEventListener('load', start); }
})();
"""

_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>{css}</style>
</head>
<body>
<div class="wrap">

<header class="top">
  <div class="brandrow">
    {logo}
    <div class="brandtext">
      <h1><span class="brand">BEACON ·</span> {gene}</h1>
      <div class="meta">
        transcript <code>{transcript}</code> · {plen} residues · structure <code>{structure_name}</code>
        · generated {generated}
      </div>
    </div>
  </div>
</header>

<div class="cards">{cards}</div>
{verdict}
{warn}

<section id="landscape">
  <h2>Editing landscape along the protein</h2>
  <p class="note">Each needle is one residue; height is the cross-screen consensus effect
  (negative = depleted). Filled circles are called hits, coloured by tier. Click a needle
  to filter the hit table.</p>
  <div class="legend">
    <span><i style="background:#0f766e"></i>consensus hit</span>
    <span><i style="background:#7c3aed"></i>structure-expanded</span>
    <span><i style="background:#ea580c"></i>domain-expanded</span>
    <span><i style="background:#a8a29e"></i>nominal</span>
    <span><i style="background:#d6d3d1"></i>not called</span>
  </div>
  {fig_lolli}
  <h3>Per-screen effects</h3>
  <p class="note">The same residues, one row per screen, before combination — the quickest
  way to see whether a consensus hit is driven by one screen or by all of them.</p>
  {fig_heat}
</section>

<section id="structure">
  <h2>Structural view</h2>
  <p class="note">The model coloured by consensus effect. Residues the library cannot reach
  stay grey, which makes coverage gaps visible.</p>
  {struct}
</section>

<section id="mechanism">
  <h2>Mechanism of the hits</h2>
  <p class="note">Each edit at a hit residue is assigned a mechanism from its structural
  and annotation context, separating loss of the gene product (nonsense, splice) from
  destabilisation of the fold and from functional-site disruption.</p>
  <div class="twocol">
    <div>{fig_mech}</div>
    <div>{cat_tbl}</div>
  </div>
</section>

<section id="hits">
  <h2>Consensus hits</h2>
  <p class="note">{hits_caption}</p>
  <div class="toolbar">
    <input id="hitfilter" type="search" placeholder="filter residues, domains, screens…"
           aria-label="Filter hits">
    <select id="tierfilter" aria-label="Filter by tier">
      <option value="">all tiers</option>
      <option value="consensus">consensus</option>
      <option value="structure_expanded">structure-expanded</option>
      <option value="domain_expanded">domain-expanded</option>
      <option value="nominal">nominal</option>
    </select>
  </div>
  {hits_tbl}
</section>

<section id="features">
  <h2>Which protein features mark an impactful edit</h2>
  <div class="twocol">
    <div>
      <h3>Univariate enrichment</h3>
      {fig_enrich}
    </div>
    <div>
      <h3>Multivariate importance</h3>
      {fig_import}
      {imp_tbl}
    </div>
  </div>
  <h3>Full enrichment table</h3>
  {enrich_tbl}
</section>

<section id="known">
  <h2>Overlap with catalogued variants</h2>
  <p class="note">Edits whose protein change matches, or whose residue carries, a known
  pathogenic or drug-resistance variant.</p>
  {known_tbl}
</section>

<section id="narratives">
  <h2>Per-residue interpretation</h2>
  <p class="note">Rule-based summaries generated from the evidence bundles; every number
  quoted appears in the tables above.</p>
  {narratives}
</section>

{llm}

<section id="variants">
  <h2>All predicted edits</h2>
  <div class="toolbar">
    <input id="varfilter" type="search" placeholder="filter guides, editors, consequences…"
           aria-label="Filter variants">
  </div>
  {variants_tbl}
</section>

<section id="qc">
  <h2>Screen QC</h2>
  <p class="note"><code>control_auc</code> separates nonsense/splice guides from silent and
  non-targeting guides. A value near 0.5 means the screen did not work; such screens should
  be down-weighted before taking a consensus.</p>
  {qc_tbl}
  <h3>Library composition</h3>
  {lib_tbl}
</section>

<section id="methods">
  <h2>Methods and provenance</h2>
  <p class="note">Run configuration, so the report is reproducible from it.</p>
  {cfg}
</section>

<footer>
  Generated by BEACON (Base Editor Analysis and CONsensus). Solvent accessibility is
  computed by Shrake&ndash;Rupley; secondary structure by a DSSP-like hydrogen-bond
  assignment; destabilisation is an interpretable heuristic prior, not a computed
  &Delta;&Delta;G &mdash; join external predictions in to replace it. 3D viewer by 3Dmol.js.
</footer>

</div>
<script>window.__BEACON_PDB__ = {struct_js}; window.__BEACON_COLOURS__ = {colour_js};</script>
<script src="https://3Dmol.org/build/3Dmol-min.js" defer></script>
<script>{js}</script>
</body>
</html>
"""
