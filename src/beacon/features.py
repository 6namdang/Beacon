"""Per-residue and per-variant feature assembly.

``build_residue_features`` produces the residue-level matrix used by Aim 2.1
(enrichment, spatial statistics, ML) by joining:

* sequence-derived properties of the wild-type residue,
* structural features from :mod:`beacon.structure` (mapped through a
  :class:`~beacon.structure.StructureAlignment`),
* annotation overlays from :mod:`beacon.annotations`,
* any externally computed columns (``extra_tables``) -- e.g. real DSSP, FoldX /
  ThermoMPNN ddG, ESM / conservation scores.

``add_variant_features`` adds substitution-specific columns to an edit table and
assigns each variant a **mechanism** label, separating "this edit destabilises the
fold" from "this edit hits a functional site without unfolding anything".
"""

from __future__ import annotations

import json
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .aaindex import (
    AA_CLASS,
    CHARGE,
    FLEXIBILITY,
    HELIX_PENALTY,
    HYDROPATHY,
    POLARITY,
    SHEET_PROPENSITY,
    VOLUME,
    blosum62,
    grantham,
    is_charged,
    is_hydrophobic,
)
from .annotations import AnnotationSet
from .structure import Structure, StructureAlignment

__all__ = [
    "build_residue_features",
    "add_variant_features",
    "destabilization_score",
    "DESTAB_WEIGHTS",
    "MECHANISMS",
    "RESIDUE_FEATURE_COLUMNS",
]

#: Weights of the interpretable destabilisation heuristic (see :func:`destabilization_score`).
DESTAB_WEIGHTS: Dict[str, float] = {
    "hydrophobic_core_loss": 1.00,
    "volume_clash": 0.80,
    "cavity_creation": 0.60,
    "buried_charge": 0.90,
    "proline_introduced": 1.20,
    "glycine_special_loss": 0.70,
    "helix_propensity": 0.50,
    "sheet_propensity": 0.45,
    "disulfide_broken": 1.30,
    "dissimilarity": 0.45,
}

MECHANISMS = (
    "truncating",
    "splice_disrupting",
    "destabilizing",
    "active_site",
    "ligand_pocket",
    "interface",
    "buried_tolerated",
    "surface_tolerated",
    "non_coding",
    "synonymous",
)


# --------------------------------------------------------------------------------------
# residue-level matrix
# --------------------------------------------------------------------------------------

RESIDUE_FEATURE_COLUMNS = [
    "rsa", "sasa", "depth", "contact_number", "wcn", "plddt", "bfactor",
    "dist_ligand", "dist_interface", "dist_functional_site", "conservation",
    "hydropathy", "volume", "charge", "polarity", "flexibility",
    "helix_penalty", "sheet_propensity",
]


def build_residue_features(
    protein_seq: str,
    structure: Optional[Structure] = None,
    alignment: Optional[StructureAlignment] = None,
    annotations: Optional[AnnotationSet] = None,
    structure_table: Optional[pd.DataFrame] = None,
    extra_tables: Optional[Sequence[pd.DataFrame]] = None,
    window: int = 7,
) -> pd.DataFrame:
    """Assemble the per-residue feature matrix for a protein.

    Parameters
    ----------
    protein_seq
        Wild-type protein sequence of the transcript being screened (defines numbering).
    structure, alignment
        A parsed structure plus its mapping onto ``protein_seq``. If ``structure_table``
        is given it is used directly instead of recomputing features.
    annotations
        Domains / sites / known variants to overlay.
    extra_tables
        DataFrames with a ``protein_pos`` column, joined on protein position. Use this
        to bring in externally computed scores (real DSSP, FoldX ddG, conservation).
    """
    L = len(protein_seq)
    df = pd.DataFrame({"protein_pos": np.arange(1, L + 1), "aa": list(protein_seq)})

    # ---- sequence-derived -----------------------------------------------------
    df["hydropathy"] = df["aa"].map(HYDROPATHY)
    df["volume"] = df["aa"].map(VOLUME)
    df["charge"] = df["aa"].map(CHARGE)
    df["polarity"] = df["aa"].map(POLARITY)
    df["flexibility"] = df["aa"].map(FLEXIBILITY)
    df["helix_penalty"] = df["aa"].map(HELIX_PENALTY)
    df["sheet_propensity"] = df["aa"].map(SHEET_PROPENSITY)
    df["aa_class"] = df["aa"].map(AA_CLASS).fillna("other")
    half = max(1, window // 2)
    df["local_hydropathy"] = (
        df["hydropathy"].rolling(2 * half + 1, center=True, min_periods=1).mean().round(3)
    )
    df["rel_position"] = (df["protein_pos"] / L).round(4)

    # ---- structural -----------------------------------------------------------
    struct_cols = [
        "chain", "resnum", "struct_label", "aa_struct", "rsa", "sasa", "rsa_class",
        "ss", "ss3", "phi", "psi", "contact_number", "wcn", "bfactor", "plddt",
        "dist_ligand", "nearest_ligand", "dist_interface", "interface_chain",
        "in_disulfide", "depth", "is_ligand_contact", "is_interface", "x", "y", "z",
    ]
    stable = structure_table
    if stable is None and structure is not None:
        stable = structure.residue_table()
    if stable is not None and not stable.empty:
        st = stable.copy()
        if alignment is not None and alignment.mapping:
            keys = list(zip(st["chain"], st["resnum"], st.get("icode", pd.Series([""] * len(st))).fillna("")))
            mapped = []
            for ch, rn, ic in keys:
                mapped.append(
                    alignment.mapping.get((ch, int(rn), ic if ic else " "))
                    or alignment.mapping.get((ch, int(rn), " "))
                    or alignment.mapping.get((ch, int(rn), ""))
                )
            st["protein_pos"] = mapped
            if alignment.chain:
                st = st[st["chain"] == alignment.chain]
        else:
            st["protein_pos"] = st["resnum"]
        st = st[st["protein_pos"].notna()].copy()
        st["protein_pos"] = st["protein_pos"].astype(int)
        st = st.drop_duplicates(subset=["protein_pos"], keep="first")
        keep = ["protein_pos"] + [c for c in struct_cols if c in st.columns]
        df = df.merge(st[keep], on="protein_pos", how="left")
        df["has_structure"] = df["rsa"].notna()
        df["aa_matches_structure"] = np.where(
            df["aa_struct"].notna(), df["aa"] == df["aa_struct"], np.nan
        )
    else:
        for c in struct_cols:
            df[c] = np.nan
        df["has_structure"] = False
        df["aa_matches_structure"] = np.nan

    # ---- annotations ----------------------------------------------------------
    if annotations is not None:
        ann = annotations.residue_annotation_table(protein_length=L)
        df = df.merge(ann, on="protein_pos", how="left")
    else:
        for c in ("domain", "domain_type", "in_domain", "regions", "dist_functional_site",
                  "nearest_functional_site", "is_functional_site", "n_known_variants",
                  "n_pathogenic", "n_benign", "n_resistance", "has_pathogenic",
                  "has_resistance", "known_variant_labels", "conservation"):
            df[c] = np.nan
        df["in_domain"] = False
        df["is_functional_site"] = False
        df["has_pathogenic"] = False
        df["has_resistance"] = False

    # ---- external columns -----------------------------------------------------
    for extra in extra_tables or []:
        if extra is None or extra.empty:
            continue
        ex = extra.copy()
        ex.columns = [c.strip() for c in ex.columns]
        if "protein_pos" not in ex.columns:
            raise ValueError("extra feature tables must contain a 'protein_pos' column")
        ex["protein_pos"] = ex["protein_pos"].astype(int)
        overlap = [c for c in ex.columns if c in df.columns and c != "protein_pos"]
        if overlap:
            # external data wins, but keep the internal estimate for transparency
            df = df.rename(columns={c: f"{c}_internal" for c in overlap})
        df = df.merge(ex.drop_duplicates(subset=["protein_pos"]), on="protein_pos", how="left")

    for flag in ("in_domain", "is_functional_site", "has_pathogenic", "has_resistance",
                 "in_disulfide", "is_ligand_contact", "is_interface", "has_structure"):
        if flag in df.columns:
            df[flag] = df[flag].fillna(False).astype(bool)
    if "ss3" in df.columns:
        df["ss3"] = df["ss3"].fillna("U")
    return df


# --------------------------------------------------------------------------------------
# destabilisation heuristic
# --------------------------------------------------------------------------------------


def destabilization_score(
    aa_ref: str,
    aa_alt: str,
    rsa: Optional[float] = None,
    ss3: Optional[str] = None,
    phi: Optional[float] = None,
    in_disulfide: bool = False,
    return_components: bool = False,
):
    """Interpretable prior on how destabilising a substitution is (0 = benign, 1 = severe).

    This is **not** a ddG prediction. It is a transparent weighted combination of
    well-established structural determinants of protein stability, designed to rank
    base-editable substitutions when no ddG predictor has been run. Supply real
    predictions via ``extra_tables`` (a ``ddg`` column) to override it.

    Components
    ----------
    hydrophobic_core_loss
        Hydrophobic -> polar substitution scaled by burial.
    volume_clash / cavity_creation
        Over/under-packing of a buried position.
    buried_charge
        Introducing formal charge into the core.
    proline_introduced
        Proline inside a helix or strand breaks backbone hydrogen bonding.
    glycine_special_loss
        Replacing a glycine that occupies a left-handed (positive phi) conformation.
    helix_propensity / sheet_propensity
        Secondary-structure-specific propensity penalties.
    disulfide_broken
        Loss of a cysteine engaged in a disulfide bond.
    dissimilarity
        Generic BLOSUM62 dissimilarity, as a floor.
    """
    # A non-coding edit carries a missing amino acid, which arrives from pandas as NaN
    # rather than None - and NaN is truthy, so `or "X"` alone would let it through.
    def _aa(v) -> str:
        if v is None or not isinstance(v, str):
            return "X"
        return v.upper() or "X"

    aa_ref, aa_alt = _aa(aa_ref), _aa(aa_alt)
    comp: Dict[str, float] = {k: 0.0 for k in DESTAB_WEIGHTS}

    if aa_alt == "*":
        out = 1.0
        return (out, {"truncating": 1.0}) if return_components else out
    if aa_ref == aa_alt or aa_ref not in HYDROPATHY or aa_alt not in HYDROPATHY:
        return (0.0, comp) if return_components else 0.0

    r = 0.5 if rsa is None or (isinstance(rsa, float) and np.isnan(rsa)) else float(rsa)
    burial = float(np.clip(1.0 - r / 0.35, 0.0, 1.0))
    ss = (ss3 or "U").upper()

    dh = HYDROPATHY[aa_ref] - HYDROPATHY[aa_alt]
    comp["hydrophobic_core_loss"] = burial * float(np.clip(dh / 9.0, 0.0, 1.0))
    dv = VOLUME[aa_alt] - VOLUME[aa_ref]
    comp["volume_clash"] = burial * float(np.clip(dv / 100.0, 0.0, 1.0))
    comp["cavity_creation"] = burial * float(np.clip(-dv / 100.0, 0.0, 1.0))
    comp["buried_charge"] = burial * float(
        np.clip(abs(CHARGE[aa_alt]) - abs(CHARGE[aa_ref]), 0.0, 1.0)
    )
    if aa_alt == "P":
        comp["proline_introduced"] = 1.0 if ss in ("H", "E") else 0.35
    if aa_ref == "G":
        pos_phi = phi is not None and not (isinstance(phi, float) and np.isnan(phi)) and phi > 0
        comp["glycine_special_loss"] = 1.0 if pos_phi else (0.45 if ss == "C" else 0.25)
    if ss == "H":
        comp["helix_propensity"] = float(
            np.clip((HELIX_PENALTY[aa_alt] - HELIX_PENALTY[aa_ref]) / 1.5, 0.0, 1.0)
        )
    if ss == "E":
        comp["sheet_propensity"] = float(
            np.clip((SHEET_PROPENSITY[aa_ref] - SHEET_PROPENSITY[aa_alt]) / 1.0, 0.0, 1.0)
        )
    if in_disulfide and aa_ref == "C":
        comp["disulfide_broken"] = 1.0
    comp["dissimilarity"] = float(np.clip((2.0 - blosum62(aa_ref, aa_alt)) / 8.0, 0.0, 1.0))

    total = sum(DESTAB_WEIGHTS[k] * v for k, v in comp.items())
    norm = float(np.clip(total / 2.4, 0.0, 1.0))
    return (round(norm, 4), {k: round(v, 4) for k, v in comp.items()}) if return_components else round(norm, 4)


# --------------------------------------------------------------------------------------
# variant-level features + mechanism
# --------------------------------------------------------------------------------------


def _mechanism(row: pd.Series, destab_hi: float, rsa_core: float) -> str:
    cons = str(row.get("consequence", ""))
    if cons in ("stop_gained", "start_lost"):
        return "truncating"
    if cons in ("splice_donor_variant", "splice_acceptor_variant"):
        return "splice_disrupting"
    if cons == "synonymous_variant":
        return "synonymous"
    if cons in ("intron_variant", "5_prime_utr_variant", "3_prime_utr_variant",
                "splice_region_variant", "upstream_gene_variant", "downstream_gene_variant"):
        return "non_coding"
    if cons not in ("missense_variant", "stop_lost"):
        return "non_coding"

    destab = row.get("destab_score", np.nan)
    destab = 0.0 if destab != destab else float(destab)
    rsa = row.get("rsa", np.nan)
    d_site = row.get("dist_functional_site", np.nan)
    d_lig = row.get("dist_ligand", np.nan)
    d_iface = row.get("dist_interface", np.nan)

    if d_site == d_site and d_site is not None and float(d_site) <= 0.5:
        return "active_site"
    if destab >= destab_hi:
        return "destabilizing"
    if d_lig == d_lig and float(d_lig) <= 4.5:
        return "ligand_pocket"
    if d_iface == d_iface and float(d_iface) <= 5.0:
        return "interface"
    if rsa == rsa and float(rsa) <= rsa_core:
        return "buried_tolerated"
    return "surface_tolerated"


def add_variant_features(
    edits: pd.DataFrame,
    residue_features: pd.DataFrame,
    position_col: str = "protein_pos",
    destab_high: float = 0.45,
    rsa_core: float = 0.10,
    ddg_col: str = "ddg",
) -> pd.DataFrame:
    """Join residue features onto an edit table and add substitution-specific columns."""
    if edits.empty:
        return edits.copy()

    res = residue_features.copy()
    join_cols = [
        c for c in (
            "protein_pos", "aa", "rsa", "rsa_class", "sasa", "ss", "ss3", "phi", "psi",
            "depth", "contact_number", "wcn", "plddt", "bfactor", "in_disulfide",
            "dist_ligand", "nearest_ligand", "dist_interface", "interface_chain",
            "is_ligand_contact", "is_interface", "domain", "domain_type", "in_domain",
            "regions", "dist_functional_site", "nearest_functional_site",
            "is_functional_site", "n_known_variants", "n_pathogenic", "n_resistance",
            "has_pathogenic", "has_resistance", "known_variant_labels", "conservation",
            "has_structure", "struct_label", "chain", "x", "y", "z", ddg_col,
        ) if c in res.columns
    ]
    out = edits.copy()
    out["_join_pos"] = out[position_col].fillna(out.get("anchor_protein_pos"))
    out = out.merge(
        res[join_cols].rename(columns={"protein_pos": "_join_pos", "aa": "aa_wt_transcript"}),
        on="_join_pos",
        how="left",
    )

    # substitution deltas
    ref = out.get("aa_ref").fillna("") if "aa_ref" in out.columns else pd.Series([""] * len(out))
    alt = out.get("aa_alt").fillna("") if "aa_alt" in out.columns else pd.Series([""] * len(out))
    out["blosum62"] = [blosum62(a, b) if a and b else np.nan for a, b in zip(ref, alt)]
    out["grantham"] = [grantham(a, b) if a and b else np.nan for a, b in zip(ref, alt)]
    for name, table in (("hydropathy", HYDROPATHY), ("volume", VOLUME), ("charge", CHARGE),
                        ("polarity", POLARITY), ("flexibility", FLEXIBILITY)):
        out[f"d_{name}"] = [
            (table.get(b, np.nan) - table.get(a, np.nan)) if (a in table and b in table) else np.nan
            for a, b in zip(ref, alt)
        ]
    out["introduces_proline"] = alt.eq("P")
    out["removes_glycine"] = ref.eq("G")
    out["introduces_charge"] = [
        bool(b and is_charged(b) and not is_charged(a)) for a, b in zip(ref, alt)
    ]
    out["loses_hydrophobic"] = [
        bool(a and is_hydrophobic(a) and b and not is_hydrophobic(b)) for a, b in zip(ref, alt)
    ]
    out["aa_class_ref"] = [AA_CLASS.get(a, "") for a in ref]
    out["aa_class_alt"] = [AA_CLASS.get(b, "") for b in alt]
    out["aa_class_change"] = out["aa_class_ref"] != out["aa_class_alt"]

    # destabilisation
    scores: List[float] = []
    comps: List[str] = []
    for r in out.itertuples(index=False):
        s, c = destabilization_score(
            getattr(r, "aa_ref", "") or "",
            getattr(r, "aa_alt", "") or "",
            rsa=getattr(r, "rsa", np.nan),
            ss3=getattr(r, "ss3", None),
            phi=getattr(r, "phi", np.nan),
            in_disulfide=bool(getattr(r, "in_disulfide", False)),
            return_components=True,
        )
        scores.append(s)
        comps.append(json.dumps({k: v for k, v in c.items() if v > 0}))
    out["destab_score"] = scores
    out["destab_components"] = comps
    out["destab_source"] = "beacon_heuristic"
    if ddg_col in out.columns and out[ddg_col].notna().any():
        # external ddG (kcal/mol, destabilising positive) takes precedence where present
        ext = out[ddg_col].astype(float)
        scaled = (ext / 3.0).clip(0, 1)
        out["destab_score"] = np.where(ext.notna(), scaled.round(4), out["destab_score"])
        out["destab_source"] = np.where(ext.notna(), f"external:{ddg_col}", "beacon_heuristic")
    out["destab_class"] = pd.cut(
        out["destab_score"].fillna(0),
        bins=[-0.01, 0.2, destab_high, 1.01],
        labels=["low", "moderate", "high"],
    ).astype(str)

    # known-variant recapitulation
    out["recapitulates_known"] = False
    out["recapitulated_variant"] = ""
    if "known_variant_labels" in out.columns:
        labels = out["known_variant_labels"].fillna("")
        matches = []
        hits = []
        for lab, a, p, b in zip(labels, ref, out["_join_pos"], alt):
            if not lab or not a or not b or p != p:
                matches.append(False)
                hits.append("")
                continue
            want = f"{a}{int(p)}{b}"
            found = want in str(lab).split(";")
            matches.append(found)
            hits.append(want if found else "")
        out["recapitulates_known"] = matches
        out["recapitulated_variant"] = hits

    out["mechanism"] = out.apply(lambda r: _mechanism(r, destab_high, rsa_core), axis=1)
    out = out.drop(columns=["_join_pos"])
    return out
