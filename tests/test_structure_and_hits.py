"""Structure parsing/geometry, editor windows, hit tiers, and the guide->residue split.

The structure tests use the simulated bundle rather than a downloaded PDB entry so the
suite stays offline; the bundle's own invariants (ideal bond lengths, no clashes, four
helices where they were designed, a hydrophobic core) are what the structure code is
asked to recover. The hit-tier tests construct each tier's condition directly, because
whether a given dataset happens to trigger the expansion tiers is a property of that
dataset, not of the code.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from beacon.editors import EDITORS, get_editor, editor_from_spec
from beacon.features import build_residue_features, destabilization_score
from beacon.meta import HitCallConfig, call_hits, spatial_hotspots
from beacon.simulate import build_helix_bundle
from beacon.structure import load_structure


@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    structure, seq, meta = build_helix_bundle(seed=7)
    path = tmp_path_factory.mktemp("struct") / "bundle.pdb"
    path.write_text(structure.to_pdb_string())
    return structure, seq, meta, str(path)


# --------------------------------------------------------------------------------------
# structure geometry
# --------------------------------------------------------------------------------------


def test_pdb_round_trip(bundle):
    """Writing and re-reading a structure must preserve atoms and coordinates."""
    structure, seq, meta, path = bundle
    reloaded = load_structure(path)
    assert len(reloaded.atoms) == len(structure.atoms)
    a = np.array([at.coord for at in structure.atoms])
    b = np.array([at.coord for at in reloaded.atoms])
    assert np.allclose(a, b, atol=1e-3)         # PDB holds 3 decimal places


def test_bond_lengths_are_ideal(bundle):
    structure, seq, meta, path = bundle
    byres: dict = {}
    for at in structure.atoms:
        if not at.hetatm:
            byres.setdefault(at.resnum, {})[at.name] = at.coord
    for name, (x, y), expect in (("N-CA", ("N", "CA"), 1.458),
                                 ("CA-C", ("CA", "C"), 1.525),
                                 ("C-O", ("C", "O"), 1.231),
                                 ("CA-CB", ("CA", "CB"), 1.530)):
        got = [np.linalg.norm(r[x] - r[y]) for r in byres.values() if x in r and y in r]
        assert got, f"no {name} bonds found"
        assert np.allclose(got, expect, atol=0.01), f"{name} drifted from ideal"


def test_no_atom_clashes(bundle):
    """No two atoms of non-adjacent residues may overlap."""
    structure, seq, meta, path = bundle
    atoms = [a for a in structure.atoms if not a.hetatm]
    xyz = np.array([a.coord for a in atoms])
    rn = np.array([a.resnum for a in atoms])
    d = np.linalg.norm(xyz[:, None] - xyz[None, :], axis=2)
    np.fill_diagonal(d, np.inf)
    nonlocal_d = np.where(np.abs(rn[:, None] - rn[None, :]) <= 1, np.inf, d)
    assert nonlocal_d.min() > 2.0, f"closest non-bonded contact {nonlocal_d.min():.2f} A"


def test_secondary_structure_finds_the_designed_helices(bundle):
    structure, seq, meta, path = bundle
    ss = "".join(structure.residue_table()["ss3"])
    for start, end in meta["helix_spans"]:
        span = ss[start - 1:end]
        frac = span.count("H") / len(span)
        assert frac > 0.9, f"helix {start}-{end} only {frac:.0%} helical"
    for start, end in meta["loop_spans"]:
        span = ss[start - 1:end]
        assert span.count("H") == 0, f"loop {start}-{end} was called helical"


def test_solvent_accessibility_is_bounded_and_partitions_the_core(bundle):
    structure, seq, meta, path = bundle
    df = structure.residue_table()
    assert df["rsa"].min() >= 0.0
    assert df["rsa"].max() <= 1.6          # RSA can exceed 1 for extended termini
    assert df["sasa"].min() >= 0.0

    buried = df["rsa"] < 0.15
    assert buried.sum() >= 10, "a four-helix bundle must have a buried core"
    hydrophobic = set("AVLIMFWC")
    frac_buried_hydrophobic = np.mean([seq[i] in hydrophobic
                                       for i in np.flatnonzero(buried.to_numpy())])
    frac_exposed_hydrophobic = np.mean([seq[i] in hydrophobic
                                        for i in np.flatnonzero((df["rsa"] > 0.4).to_numpy())])
    assert frac_buried_hydrophobic > 0.7
    assert frac_exposed_hydrophobic < frac_buried_hydrophobic


def test_contacts_and_ligand_distance(bundle):
    structure, seq, meta, path = bundle
    df = structure.residue_table()
    assert df["contact_number"].min() >= 0
    assert df["contact_number"].max() > 5
    # buried residues have more neighbours than exposed ones
    assert (df.loc[df["rsa"] < 0.15, "contact_number"].mean()
            > df.loc[df["rsa"] > 0.4, "contact_number"].mean())
    near = df.loc[df["resnum"].isin(meta["active_site"]), "dist_ligand"]
    assert near.notna().all() and near.max() < 12.0


def test_residue_features_cover_every_position(bundle):
    structure, seq, meta, path = bundle
    feats = build_residue_features(seq, structure=structure)
    assert len(feats) == len(seq)
    assert feats["protein_pos"].tolist() == list(range(1, len(seq) + 1))
    assert feats["aa"].tolist() == list(seq)
    assert feats["rsa"].notna().sum() > 0.9 * len(seq)


# --------------------------------------------------------------------------------------
# editors
# --------------------------------------------------------------------------------------


def test_builtin_editors_are_coherent():
    # EDITORS is keyed by normalised (lower-case) name; get_editor does the normalising
    assert get_editor("ABE8e") is not None and get_editor("BE4max") is not None
    for ed in EDITORS.values():
        assert ed.window[0] <= ed.window[1]
        assert 1 <= ed.window[0] <= ed.protospacer_len
        assert ed.peak[0] <= ed.peak[1]
        assert ed.window[0] <= ed.peak[0] and ed.peak[1] <= ed.window[1]
        assert ed.kind in ("ABE", "CBE", "C>G")
        # the catalogue is mostly transition editors, plus CGBE1, a C>G transversion;
        # is_transition must tell them apart, since only transitions are what BE tiling
        # mutagenesis as described in the literature introduces
        if ed.is_transition:
            assert (ed.base_from, ed.base_to) in (("A", "G"), ("C", "T"))
        else:
            assert (ed.base_from, ed.base_to) == ("C", "G")
        assert ed.pam


def test_abe_and_cbe_chemistries():
    abe, cbe = get_editor("ABE8e"), get_editor("BE4max")
    assert (abe.base_from, abe.base_to) == ("A", "G") and abe.kind == "ABE"
    assert (cbe.base_from, cbe.base_to) == ("C", "T") and cbe.kind == "CBE"


def test_editor_from_spec_round_trip():
    ed = editor_from_spec("myABE:A>G:3-9:NG")
    assert ed.name == "myABE" and ed.window == (3, 9) and ed.pam == "NG"
    assert (ed.base_from, ed.base_to) == ("A", "G")


def test_position_weight_peaks_inside_the_window():
    ed = get_editor("ABE8e")
    lo, hi = ed.window
    inside = [ed.position_weight(p) for p in range(lo, hi + 1)]
    assert min(inside) > 0
    assert ed.position_weight(lo - 2) < min(inside)
    assert ed.position_weight(hi + 2) < min(inside)
    assert ed.position_weight(0) == 0 or ed.position_weight(0) < min(inside)


def test_unknown_editor_is_rejected():
    with pytest.raises((KeyError, ValueError)):
        get_editor("NotAnEditor")


# --------------------------------------------------------------------------------------
# hit tiers
# --------------------------------------------------------------------------------------


def _consensus(n=20, seed=0):
    """A consensus table where nothing is individually significant."""
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "protein_pos": np.arange(1, n + 1),
        "n_screens": 4,
        "effect_meta": rng.normal(0, 0.1, n),
        "se_meta": 0.5,
        "z_meta": rng.normal(0, 0.3, n),
        "p_meta": 0.9,
        "fdr_meta": 0.9,
        "frac_concordant": 1.0,
        "i2": 0.1,
    })


def test_consensus_tier_requires_fdr_effect_and_concordance():
    df = _consensus()
    df.loc[0, ["p_meta", "fdr_meta", "effect_meta", "z_meta"]] = [1e-6, 0.001, -2.0, -5.0]
    # strong and significant, but the screens disagree on direction
    df.loc[1, ["p_meta", "fdr_meta", "effect_meta", "z_meta", "frac_concordant"]] = [1e-6, 0.001, -2.0, -5.0, 0.25]
    # significant and concordant, but the effect is tiny
    df.loc[2, ["p_meta", "fdr_meta", "effect_meta", "z_meta"]] = [1e-6, 0.001, -0.01, -5.0]

    out = call_hits(df, config=HitCallConfig(fdr=0.1, min_abs_effect=0.5,
                                             min_frac_concordant=0.6))
    tier = dict(zip(out["protein_pos"], out["hit_tier"]))
    assert tier[1] == "consensus"
    # Both failures fall back to "nominal": nominally significant, reported but not
    # called. What matters is that neither reaches the consensus tier.
    assert tier[2] == "nominal", "discordant direction must not be a consensus hit"
    assert tier[3] == "nominal", "sub-threshold effect must not be a consensus hit"
    assert not out.loc[out["protein_pos"].isin([2, 3]), "is_consensus_hit"].any()


def test_structure_expanded_tier_recovers_a_trending_residue():
    """A residue that is not individually significant but sits in a 3D hotspot.

    This is sub-aim 1.2's mechanism, so it is tested on a constructed case: whether any
    particular dataset triggers it depends on that dataset's power.
    """
    df = _consensus()
    df.loc[5, ["effect_meta", "z_meta"]] = [-0.8, -1.6]      # trending, fdr still 0.9
    spatial = pd.DataFrame({
        "protein_pos": df["protein_pos"],
        "spatial_stat": np.where(df["protein_pos"] == 6, -2.5, 0.0),
        "spatial_z": np.where(df["protein_pos"] == 6, -3.5, 0.0),
        "spatial_p": np.where(df["protein_pos"] == 6, 0.0005, 0.6),
        "spatial_fdr": np.where(df["protein_pos"] == 6, 0.01, 0.6),
        "spatial_n_neighbors": 10,
        "spatial_direction": "depleted",
    })
    out = call_hits(df, spatial=spatial,
                    config=HitCallConfig(fdr=0.1, spatial_fdr=0.1, spatial_nominal_z=1.0))
    tier = dict(zip(out["protein_pos"], out["hit_tier"]))
    assert tier[6] == "structure_expanded"
    assert out["hit_tier"].value_counts().get("structure_expanded", 0) == 1


def test_structure_expansion_requires_the_same_direction():
    """A residue trending *up* inside a depleted hotspot must not be rescued."""
    df = _consensus()
    df.loc[5, ["effect_meta", "z_meta"]] = [+0.8, +1.6]
    spatial = pd.DataFrame({
        "protein_pos": df["protein_pos"],
        "spatial_stat": np.where(df["protein_pos"] == 6, -2.5, 0.0),
        "spatial_z": np.where(df["protein_pos"] == 6, -3.5, 0.0),
        "spatial_p": 0.0005, "spatial_fdr": 0.01,
        "spatial_n_neighbors": 10, "spatial_direction": "depleted",
    })
    out = call_hits(df, spatial=spatial, config=HitCallConfig(fdr=0.1, spatial_fdr=0.1))
    tier = dict(zip(out["protein_pos"], out["hit_tier"]))
    assert tier[6] == "not_hit"


def test_domain_expanded_tier():
    df = _consensus()
    df.loc[7, ["effect_meta", "z_meta"]] = [-0.9, -1.8]
    feats = pd.DataFrame({"protein_pos": df["protein_pos"],
                          "domain": ["Kinase"] * 10 + [""] * 10})
    domains = pd.DataFrame([{"domain": "Kinase", "domain_stat": -2.0, "domain_p": 0.001,
                             "domain_fdr": 0.01, "domain_direction": "depleted",
                             "n_residues": 10}])
    out = call_hits(df, domains=domains, residue_features=feats,
                    config=HitCallConfig(fdr=0.1, domain_fdr=0.1, domain_nominal_z=1.5))
    tier = dict(zip(out["protein_pos"], out["hit_tier"]))
    assert tier[8] == "domain_expanded"


def test_direction_filter_accepts_both_vocabularies():
    df = _consensus()
    df.loc[0, ["p_meta", "fdr_meta", "effect_meta", "z_meta"]] = [1e-6, 0.001, -2.0, -5.0]
    df.loc[1, ["p_meta", "fdr_meta", "effect_meta", "z_meta"]] = [1e-6, 0.001, +2.0, +5.0]
    for word in ("depleted", "down"):
        out = call_hits(df, config=HitCallConfig(direction=word))
        tier = dict(zip(out["protein_pos"], out["hit_tier"]))
        assert tier[1] == "consensus" and tier[2] == "not_hit", word
    for word in ("enriched", "up"):
        out = call_hits(df, config=HitCallConfig(direction=word))
        tier = dict(zip(out["protein_pos"], out["hit_tier"]))
        assert tier[1] == "not_hit" and tier[2] == "consensus", word
    with pytest.raises(ValueError):
        call_hits(df, config=HitCallConfig(direction="sideways"))


def test_spatial_hotspot_null_is_calibrated():
    """With no spatial signal, hotspot FDRs must not be significant."""
    rng = np.random.default_rng(0)
    n = 60
    consensus = pd.DataFrame({"protein_pos": np.arange(1, n + 1),
                              "z_meta": rng.normal(size=n)})
    coords = pd.DataFrame({"protein_pos": np.arange(1, n + 1),
                           "x": rng.uniform(0, 30, n), "y": rng.uniform(0, 30, n),
                           "z": rng.uniform(0, 30, n)})
    out = spatial_hotspots(consensus, coords, n_permutations=500, seed=1)
    assert len(out) == n
    assert (out["spatial_fdr"] < 0.05).sum() == 0


def test_spatial_hotspot_detects_a_planted_cluster():
    rng = np.random.default_rng(2)
    n = 60
    coords = pd.DataFrame({"protein_pos": np.arange(1, n + 1),
                           "x": rng.uniform(0, 40, n), "y": rng.uniform(0, 40, n),
                           "z": rng.uniform(0, 40, n)})
    # put ten residues close together and give them all a strong depleted z
    cluster = np.arange(10)
    coords.loc[cluster, ["x", "y", "z"]] = rng.normal(5, 1.5, (len(cluster), 3))
    z = rng.normal(size=n)
    z[cluster] = rng.normal(-3.5, 0.3, len(cluster))
    consensus = pd.DataFrame({"protein_pos": coords["protein_pos"], "z_meta": z})

    out = spatial_hotspots(consensus, coords, n_permutations=1000, seed=3)
    hot = out[out["spatial_fdr"] < 0.1]["protein_pos"].tolist()
    planted = set(coords.loc[cluster, "protein_pos"])
    assert hot, "a planted 3D cluster was not detected"
    # the cluster must be found, and most calls must be inside it. A Gaussian kernel of
    # this width legitimately reaches a little past the cluster edge, which is the
    # point of the method - so this checks concentration, not a hard boundary.
    assert len(planted & set(hot)) >= 0.6 * len(planted)
    assert len(planted & set(hot)) / len(hot) >= 0.6


# --------------------------------------------------------------------------------------
# destabilization heuristic
# --------------------------------------------------------------------------------------


def test_destabilization_is_monotone_in_burial():
    buried = destabilization_score("L", "D", rsa=0.02, ss3="H")
    exposed = destabilization_score("L", "D", rsa=0.70, ss3="H")
    assert buried > exposed


def test_destabilization_ranks_known_severities():
    # proline into a helix, and a buried charge, should outrank a conservative swap
    pro = destabilization_score("A", "P", rsa=0.05, ss3="H")
    charge = destabilization_score("V", "E", rsa=0.03, ss3="H")
    mild = destabilization_score("L", "I", rsa=0.05, ss3="H")
    assert pro > mild and charge > mild


def test_truncating_and_synonymous_edges():
    assert destabilization_score("L", "*", rsa=0.5) == pytest.approx(1.0)
    assert destabilization_score("L", "L", rsa=0.5) == 0.0


def test_missing_amino_acid_does_not_crash():
    """Non-coding edits arrive with NaN amino acids from pandas."""
    assert destabilization_score(np.nan, np.nan, rsa=0.5) == 0.0
    assert destabilization_score(None, "G", rsa=0.5) == 0.0


def test_components_are_returned_for_auditing():
    score, comp = destabilization_score("L", "P", rsa=0.03, ss3="H",
                                        return_components=True)
    assert score > 0
    assert comp["proline_introduced"] > 0
    assert all(v >= 0 for v in comp.values())
