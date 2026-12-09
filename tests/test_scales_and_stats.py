"""Amino-acid property scales and the statistics used for aggregation.

The scale tests check published values, so a typo in a table is caught rather than
silently shifting every destabilization score. The statistics tests check the
properties that matter (monotonicity, calibration under the null) instead of
re-deriving the formulae.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from beacon.aaindex import BLOSUM62, HYDROPATHY, VOLUME, grantham
from beacon.benchmark import confusion, ranking_metrics
from beacon.meta import benjamini_hochberg, combine_screens


# --------------------------------------------------------------------------------------
# property scales: published reference values
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("a,b,expected", [
    ("S", "W", 177),      # the classic extreme pair
    ("L", "I", 5),        # conservative aliphatic swap
    ("I", "V", 29),
    ("C", "W", 215),      # the maximum of the matrix
    ("G", "A", 60),
    ("D", "E", 45),
    ("F", "Y", 22),
])
def test_grantham_distance_matches_published_values(a, b, expected):
    """Grantham (1974) distances, computed from the formula rather than stored."""
    assert grantham(a, b) == pytest.approx(expected, abs=1.0)


def test_grantham_is_symmetric_and_zero_on_the_diagonal():
    aas = "ARNDCQEGHILKMFPSTWYV"
    for a in aas:
        assert grantham(a, a) == 0
        for b in aas:
            assert grantham(a, b) == pytest.approx(grantham(b, a), abs=1e-9)


def test_kyte_doolittle_hydropathy_anchors():
    assert HYDROPATHY["I"] == pytest.approx(4.5)
    assert HYDROPATHY["R"] == pytest.approx(-4.5)
    assert HYDROPATHY["G"] == pytest.approx(-0.4)
    # ordering: the canonical hydrophobic core residues sit above the charged ones
    assert min(HYDROPATHY[a] for a in "IVLFCMA") > max(HYDROPATHY[a] for a in "RKDEQN")


def test_volume_ordering():
    assert VOLUME["G"] < VOLUME["A"] < VOLUME["V"] < VOLUME["L"] < VOLUME["W"]
    assert VOLUME["W"] == max(VOLUME.values())


def test_blosum62_properties():
    assert BLOSUM62[("W", "W")] == 11          # highest self-score
    assert BLOSUM62[("L", "I")] == 2           # conservative
    assert BLOSUM62[("W", "D")] == -4
    aas = "ARNDCQEGHILKMFPSTWYV"
    for a in aas:
        assert BLOSUM62[(a, a)] > 0
        for b in aas:
            assert BLOSUM62[(a, b)] == BLOSUM62[(b, a)]


# --------------------------------------------------------------------------------------
# Benjamini-Hochberg
# --------------------------------------------------------------------------------------


def test_bh_matches_a_worked_example():
    p = [0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.074, 0.205, 0.212, 0.216]
    got = benjamini_hochberg(p)
    # step-up: q_i = min over j >= i of (n/j) * p_j, on the sorted p-values
    expected = [0.01, 0.04, 0.084, 0.084, 0.084, 0.1, 0.105714,
                0.216, 0.216, 0.216]
    assert np.allclose(got, expected, atol=1e-4)


def test_bh_is_monotone_and_bounded():
    rng = np.random.default_rng(0)
    p = rng.uniform(size=500)
    q = benjamini_hochberg(p)
    assert q.min() >= 0 and q.max() <= 1
    # sorting by p, the adjusted values never decrease
    order = np.argsort(p)
    assert np.all(np.diff(q[order]) >= -1e-12)
    # every adjusted value is at least as large as the raw one
    assert np.all(q >= p - 1e-12)


def test_bh_controls_fdr_under_the_null():
    """With all-null p-values, almost nothing should pass at q <= 0.05."""
    rng = np.random.default_rng(1)
    rejected = [int((benjamini_hochberg(rng.uniform(size=200)) <= 0.05).sum())
                for _ in range(40)]
    assert np.mean(rejected) < 2.0


def test_bh_preserves_input_order():
    p = [0.5, 0.01, 0.2]
    q = benjamini_hochberg(p)
    assert np.argmin(q) == 1          # the smallest p is still at index 1


# --------------------------------------------------------------------------------------
# meta-analysis
# --------------------------------------------------------------------------------------


def _residue_scores(effects, ses, pos=1):
    """A per-screen residue table shaped like collapse_to_residues' output."""
    effects, ses = np.asarray(effects, dtype=float), np.asarray(ses, dtype=float)
    return pd.DataFrame({
        "protein_pos": [pos] * len(effects),
        "screen_id": [f"S{i}" for i in range(len(effects))],
        "effect": effects, "se": ses, "z": effects / ses,
        "n_guides": [3] * len(effects),
    })


def test_fixed_effect_is_an_inverse_variance_weighted_mean():
    # combine_screens rounds its outputs for presentation, hence the loose tolerances
    df = _residue_scores([-1.0, -2.0], [1.0, 1.0])
    out = combine_screens(df, use_random_effects=False)
    row = out.iloc[0]
    assert row["effect_fixed"] == pytest.approx(-1.5)
    assert row["se_fixed"] == pytest.approx(1.0 / np.sqrt(2), abs=1e-4)


def test_a_precise_screen_outweighs_a_noisy_one():
    df = _residue_scores([-2.0, 0.0], [0.1, 10.0])
    row = combine_screens(df, use_random_effects=False).iloc[0]
    assert row["effect_fixed"] == pytest.approx(-2.0, abs=0.01)


def test_heterogeneity_inflates_the_random_effects_interval():
    agree = combine_screens(_residue_scores([-1.0, -1.0, -1.0], [0.2] * 3)).iloc[0]
    disagree = combine_screens(_residue_scores([-3.0, -1.0, 1.0], [0.2] * 3)).iloc[0]
    assert agree["i2"] < 0.1 and disagree["i2"] > 0.8
    assert agree["tau2"] == pytest.approx(0.0, abs=1e-9)
    assert disagree["tau2"] > 0
    # same number of screens, but the discordant residue gets a much weaker z
    assert abs(disagree["z_meta"]) < abs(agree["z_meta"])


def test_concordance_is_reported():
    row = combine_screens(_residue_scores([-1.0, -1.0, 1.0], [0.3] * 3)).iloc[0]
    assert row["n_screens"] == 3
    assert row["frac_concordant"] == pytest.approx(2 / 3, abs=1e-3)
    assert row["direction"] == "depleted"


def test_min_screens_filters():
    df = pd.concat([_residue_scores([-1.0], [0.3], pos=1),
                    _residue_scores([-1.0, -1.1], [0.3, 0.3], pos=2)])
    out = combine_screens(df, min_screens=2)
    assert out["protein_pos"].tolist() == [2]


def test_stouffer_agrees_in_sign_with_the_weighted_mean():
    row = combine_screens(_residue_scores([-1.0, -1.4, -0.8], [0.3] * 3)).iloc[0]
    assert row["z_stouffer"] < 0 and row["z_meta"] < 0


# --------------------------------------------------------------------------------------
# benchmark metrics
# --------------------------------------------------------------------------------------


def test_confusion_counts_and_derived_rates():
    called = np.array([1, 1, 1, 0, 0, 0], dtype=bool)
    actual = np.array([1, 1, 0, 0, 1, 0], dtype=bool)
    c = confusion(called, actual)
    assert (c["tp"], c["fp"], c["fn"], c["tn"]) == (2, 1, 1, 2)
    assert c["precision"] == pytest.approx(2 / 3)
    assert c["recall"] == pytest.approx(2 / 3)
    assert c["f1"] == pytest.approx(2 / 3)
    assert c["specificity"] == pytest.approx(2 / 3)


def test_ranking_metrics_perfect_and_random():
    actual = np.array([1, 1, 1, 0, 0, 0], dtype=bool)
    perfect = ranking_metrics(np.array([5.0, 4, 3, 2, 1, 0]), actual)
    assert perfect["roc_auc"] == pytest.approx(1.0)
    assert perfect["average_precision"] == pytest.approx(1.0)

    inverted = ranking_metrics(np.array([0.0, 1, 2, 3, 4, 5]), actual)
    assert inverted["roc_auc"] == pytest.approx(0.0)

    tied = ranking_metrics(np.zeros(6), actual)
    assert tied["roc_auc"] == pytest.approx(0.5), "all-tied scores must give AUC 0.5"


def test_roc_auc_matches_mann_whitney():
    rng = np.random.default_rng(3)
    score = rng.normal(size=200)
    actual = rng.uniform(size=200) < 0.3
    got = ranking_metrics(score, actual)["roc_auc"]
    u = stats.mannwhitneyu(score[actual], score[~actual], alternative="two-sided")
    expected = u.statistic / (actual.sum() * (~actual).sum())
    assert got == pytest.approx(expected, abs=1e-9)
