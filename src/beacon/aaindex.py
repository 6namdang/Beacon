"""Amino-acid property scales and substitution matrices used for feature engineering."""

from __future__ import annotations

import math
from typing import Dict, Tuple

__all__ = [
    "AA_ORDER", "HYDROPATHY", "VOLUME", "CHARGE", "POLARITY", "HELIX_PENALTY",
    "SHEET_PROPENSITY", "FLEXIBILITY", "BLOSUM62", "blosum62", "grantham",
    "is_hydrophobic", "is_charged", "is_polar", "AA_CLASS",
]

AA_ORDER = "ARNDCQEGHILKMFPSTWYV"

#: Kyte & Doolittle hydropathy index (higher = more hydrophobic).
HYDROPATHY: Dict[str, float] = {
    "A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5, "Q": -3.5, "E": -3.5,
    "G": -0.4, "H": -3.2, "I": 4.5, "L": 3.8, "K": -3.9, "M": 1.9, "F": 2.8,
    "P": -1.6, "S": -0.8, "T": -0.7, "W": -0.9, "Y": -1.3, "V": 4.2,
}

#: Residue volume in A^3 (Zamyatnin 1972).
VOLUME: Dict[str, float] = {
    "A": 88.6, "R": 173.4, "N": 114.1, "D": 111.1, "C": 108.5, "Q": 143.8,
    "E": 138.4, "G": 60.1, "H": 153.2, "I": 166.7, "L": 166.7, "K": 168.6,
    "M": 162.9, "F": 189.9, "P": 112.7, "S": 89.0, "T": 116.1, "W": 227.8,
    "Y": 193.6, "V": 140.0,
}

#: Formal side-chain charge at pH 7 (histidine partially protonated).
CHARGE: Dict[str, float] = {
    "D": -1.0, "E": -1.0, "K": 1.0, "R": 1.0, "H": 0.1,
    **{a: 0.0 for a in "ANCQGILMFPSTWYV"},
}

#: Grantham polarity.
POLARITY: Dict[str, float] = {
    "A": 8.1, "R": 10.5, "N": 11.6, "D": 13.0, "C": 5.5, "Q": 10.5, "E": 12.3,
    "G": 9.0, "H": 10.4, "I": 5.2, "L": 4.9, "K": 11.3, "M": 5.7, "F": 5.2,
    "P": 8.0, "S": 9.2, "T": 8.6, "W": 5.4, "Y": 6.2, "V": 5.9,
}

#: Grantham atomic composition.
_COMPOSITION: Dict[str, float] = {
    "A": 0.00, "R": 0.65, "N": 1.33, "D": 1.38, "C": 2.75, "Q": 0.89, "E": 0.92,
    "G": 0.74, "H": 0.58, "I": 0.00, "L": 0.00, "K": 0.33, "M": 0.00, "F": 0.00,
    "P": 0.39, "S": 1.42, "T": 0.71, "W": 0.13, "Y": 0.20, "V": 0.00,
}

#: Grantham molecular volume (distinct from :data:`VOLUME`; used only in the formula).
_GRANTHAM_VOLUME: Dict[str, float] = {
    "A": 31.0, "R": 124.0, "N": 56.0, "D": 54.0, "C": 55.0, "Q": 85.0, "E": 83.0,
    "G": 3.0, "H": 96.0, "I": 111.0, "L": 111.0, "K": 119.0, "M": 105.0,
    "F": 132.0, "P": 32.5, "S": 32.0, "T": 61.0, "W": 170.0, "Y": 136.0, "V": 84.0,
}

#: Helix propensity in kcal/mol (Pace & Scholtz 1998); 0 = best helix former.
HELIX_PENALTY: Dict[str, float] = {
    "A": 0.0, "L": 0.21, "R": 0.21, "M": 0.24, "K": 0.26, "Q": 0.39, "E": 0.40,
    "I": 0.41, "W": 0.49, "S": 0.50, "Y": 0.53, "F": 0.54, "H": 0.61, "V": 0.61,
    "N": 0.65, "T": 0.66, "C": 0.68, "D": 0.69, "G": 1.00, "P": 3.16,
}

#: Chou-Fasman beta-sheet propensity (>1 favours strand).
SHEET_PROPENSITY: Dict[str, float] = {
    "A": 0.83, "R": 0.93, "N": 0.89, "D": 0.54, "C": 1.19, "Q": 1.10, "E": 0.37,
    "G": 0.75, "H": 0.87, "I": 1.60, "L": 1.30, "K": 0.74, "M": 1.05, "F": 1.38,
    "P": 0.55, "S": 0.75, "T": 1.19, "W": 1.37, "Y": 1.47, "V": 1.70,
}

#: Normalised backbone flexibility (Vihinen 1994).
FLEXIBILITY: Dict[str, float] = {
    "A": 0.984, "R": 1.008, "N": 1.048, "D": 1.068, "C": 0.906, "Q": 1.037,
    "E": 1.094, "G": 1.031, "H": 0.950, "I": 0.927, "L": 0.935, "K": 1.102,
    "M": 0.952, "F": 0.915, "P": 1.049, "S": 1.046, "T": 0.997, "W": 0.904,
    "Y": 0.929, "V": 0.931,
}

AA_CLASS: Dict[str, str] = {
    **{a: "hydrophobic" for a in "AVLIMFWC"},
    **{a: "polar" for a in "STNQYG"},
    "P": "special",
    **{a: "positive" for a in "KRH"},
    **{a: "negative" for a in "DE"},
}

_BLOSUM62_ROWS = """
 4 -1 -2 -2  0 -1 -1  0 -2 -1 -1 -1 -1 -2 -1  1  0 -3 -2  0
-1  5  0 -2 -3  1  0 -2  0 -3 -2  2 -1 -3 -2 -1 -1 -3 -2 -3
-2  0  6  1 -3  0  0  0  1 -3 -3  0 -2 -3 -2  1  0 -4 -2 -3
-2 -2  1  6 -3  0  2 -1 -1 -3 -4 -1 -3 -3 -1  0 -1 -4 -3 -3
 0 -3 -3 -3  9 -3 -4 -3 -3 -1 -1 -3 -1 -2 -3 -1 -1 -2 -2 -1
-1  1  0  0 -3  5  2 -2  0 -3 -2  1  0 -3 -1  0 -1 -2 -1 -2
-1  0  0  2 -4  2  5 -2  0 -3 -3  1 -2 -3 -1  0 -1 -3 -2 -2
 0 -2  0 -1 -3 -2 -2  6 -2 -4 -4 -2 -3 -3 -2  0 -2 -2 -3 -3
-2  0  1 -1 -3  0  0 -2  8 -3 -3 -1 -2 -1 -2 -1 -2 -2  2 -3
-1 -3 -3 -3 -1 -3 -3 -4 -3  4  2 -3  1  0 -3 -2 -1 -3 -1  3
-1 -2 -3 -4 -1 -2 -3 -4 -3  2  4 -2  2  0 -3 -2 -1 -2 -1  1
-1  2  0 -1 -3  1  1 -2 -1 -3 -2  5 -1 -3 -1  0 -1 -3 -2 -2
-1 -1 -2 -3 -1  0 -2 -3 -2  1  2 -1  5  0 -2 -1 -1 -1 -1  1
-2 -3 -3 -3 -2 -3 -3 -3 -1  0  0 -3  0  6 -4 -2 -2  1  3 -1
-1 -2 -2 -1 -3 -1 -1 -2 -2 -3 -3 -1 -2 -4  7 -1 -1 -4 -3 -2
 1 -1  1  0 -1  0  0  0 -1 -2 -2  0 -1 -2 -1  4  1 -3 -2 -2
 0 -1  0 -1 -1 -1 -1 -2 -2 -1 -1 -1 -1 -2 -1  1  5 -2 -2  0
-3 -3 -4 -4 -2 -2 -3 -2 -2 -3 -2 -3 -1  1 -4 -3 -2 11  2 -3
-2 -2 -2 -3 -2 -1 -2 -3  2 -1 -1 -2 -1  3 -3 -2 -2  2  7 -1
 0 -3 -3 -3 -1 -2 -2 -3 -3  3  1 -2  1 -1 -2 -2  0 -3 -1  4
"""

BLOSUM62: Dict[Tuple[str, str], int] = {}
for _i, _line in enumerate(_BLOSUM62_ROWS.strip().splitlines()):
    for _j, _v in enumerate(_line.split()):
        BLOSUM62[(AA_ORDER[_i], AA_ORDER[_j])] = int(_v)


def blosum62(a: str, b: str) -> float:
    """BLOSUM62 substitution score; stop codons and unknowns score very negatively."""
    a, b = (a or "X").upper(), (b or "X").upper()
    if a == b and a in AA_ORDER:
        return float(BLOSUM62[(a, a)])
    if "*" in (a, b):
        return -10.0
    v = BLOSUM62.get((a, b))
    return float(v) if v is not None else -4.0


_GRANTHAM_ALPHA, _GRANTHAM_BETA, _GRANTHAM_GAMMA, _GRANTHAM_RHO = 1.833, 0.1018, 0.000399, 50.723


def grantham(a: str, b: str) -> float:
    """Grantham (1974) chemical distance between two residues (0-215).

    Computed from Grantham's composition / polarity / volume vectors rather than a
    stored matrix. Substitutions to or from a stop codon return 215 (the maximum).
    """
    a, b = (a or "X").upper(), (b or "X").upper()
    if a == b:
        return 0.0
    if a not in _COMPOSITION or b not in _COMPOSITION:
        return 215.0
    dc = _COMPOSITION[a] - _COMPOSITION[b]
    dp = POLARITY[a] - POLARITY[b]
    dv = _GRANTHAM_VOLUME[a] - _GRANTHAM_VOLUME[b]
    inner = _GRANTHAM_ALPHA * dc * dc + _GRANTHAM_BETA * dp * dp + _GRANTHAM_GAMMA * dv * dv
    return round(_GRANTHAM_RHO * math.sqrt(inner), 2)


def is_hydrophobic(aa: str) -> bool:
    return (aa or "").upper() in "AVLIMFWC"


def is_charged(aa: str) -> bool:
    return (aa or "").upper() in "DEKR"


def is_polar(aa: str) -> bool:
    return (aa or "").upper() in "STNQYHDEKR"
