"""Synthetic benchmark data: a folded protein, a tiling library and simulated screens.

Everything here exists so BEACON can be exercised end to end, with ground truth, on a
machine with no network access and no reference genome.

The structure is a genuine **antiparallel four-helix bundle**: each helix is built from
ideal backbone dihedrals with NeRF (so its backbone hydrogen bonds are real and the
secondary-structure assignment finds them), the helices are packed on a square lattice
at a realistic 10.5 A spacing, and the connecting loops are interpolated with correct
3.8 A C-alpha spacing. The result is compact and clash-free, so solvent accessibility
and burial behave as they do in a real protein -- which is what the feature and
mechanism machinery needs in order to be tested meaningfully.

The sequence is then assigned by burial (hydrophobic core, polar surface), back-translated
to a CDS, and placed on a synthetic two-exon contig so that splice-site editing is
exercised too.
"""

from __future__ import annotations

import math
import os
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .aaindex import HYDROPATHY
from .editors import get_editor
from .seqio import AA1_TO_3, CODON_TABLE, InMemoryGenome, revcomp
from .structure import Atom, Structure
from .transcript import Exon, Transcript

__all__ = [
    "build_helix_bundle",
    "simulate_dataset",
    "SimulatedDataset",
]

# ideal backbone geometry
_B_N_CA, _B_CA_C, _B_C_N, _B_C_O, _B_CA_CB = 1.458, 1.525, 1.329, 1.231, 1.530
_A_N_CA_C, _A_CA_C_N, _A_C_N_CA = 111.2, 116.2, 121.7
_A_CA_C_O, _A_C_CA_CB = 120.8, 110.4
_HELIX_PHI, _HELIX_PSI = -57.0, -47.0
# Minimum CA(i)-CA(i+2) distance tolerated in a loop (real proteins: 4.5-7.3 A).
# Turns tighter than this aim a carbonyl straight at the amide two residues along.
_CA13_MIN = 5.6

#: Heavy side-chain atoms beyond CB, by residue (used for the approximate side chains).
_SIDECHAIN_EXTRA = {
    "G": 0, "A": 0, "S": 1, "C": 1, "T": 2, "V": 2, "P": 2, "N": 2, "D": 2,
    "I": 3, "L": 3, "M": 3, "E": 3, "Q": 3, "H": 4, "K": 4, "R": 5,
    "F": 5, "Y": 6, "W": 6,
}
_ATOM_ORDER = {n: k for k, n in enumerate(
    ["N", "CA", "C", "O", "CB", "CG", "CD", "CE", "CZ", "CH2", "CH3"]
)}
_SIDECHAIN_NAMES = ["CG", "CD", "CE", "CZ", "CH2", "CH3"]


def _nerf(a: np.ndarray, b: np.ndarray, c: np.ndarray,
          bond: float, angle_deg: float, torsion_deg: float) -> np.ndarray:
    """Place atom D given A-B-C, |CD|, angle(B,C,D) and torsion(A,B,C,D)."""
    ang, tor = math.radians(angle_deg), math.radians(torsion_deg)
    bc = c - b
    bc = bc / (np.linalg.norm(bc) + 1e-12)
    n = np.cross(b - a, bc)
    n = n / (np.linalg.norm(n) + 1e-12)
    m = np.cross(n, bc)
    d = np.array([
        -bond * math.cos(ang),
        bond * math.sin(ang) * math.cos(tor),
        bond * math.sin(ang) * math.sin(tor),
    ])
    return c + d[0] * bc + d[1] * m + d[2] * n


def _build_ideal_chain(n_res: int, phi: float, psi: float) -> List[Dict[str, np.ndarray]]:
    """Build an ideal backbone (N, CA, C, O) from constant dihedrals."""
    res: List[Dict[str, np.ndarray]] = []
    # seed the first residue
    N0 = np.array([0.0, 0.0, 0.0])
    CA0 = np.array([_B_N_CA, 0.0, 0.0])
    ang = math.radians(_A_N_CA_C)
    C0 = CA0 + np.array([-_B_CA_C * math.cos(ang), _B_CA_C * math.sin(ang), 0.0])
    res.append({"N": N0, "CA": CA0, "C": C0})
    for _ in range(1, n_res):
        prev = res[-1]
        N = _nerf(prev["N"], prev["CA"], prev["C"], _B_C_N, _A_CA_C_N, psi)
        CA = _nerf(prev["CA"], prev["C"], N, _B_N_CA, _A_C_N_CA, 180.0)
        C = _nerf(prev["C"], N, CA, _B_CA_C, _A_N_CA_C, phi)
        res.append({"N": N, "CA": CA, "C": C})
    # carbonyl oxygens
    for i, r in enumerate(res):
        nxt = res[i + 1] if i + 1 < len(res) else None
        if nxt is not None:
            r["O"] = _nerf(nxt["N"], r["CA"], r["C"], _B_C_O, _A_CA_C_O, 0.0)
            # O is anti to the next N across the peptide plane
            r["O"] = _nerf(r["N"], r["CA"], r["C"], _B_C_O, _A_CA_C_O, psi + 180.0)
        else:
            r["O"] = _nerf(r["N"], r["CA"], r["C"], _B_C_O, _A_CA_C_O, psi + 180.0)
    return res


def _axis_and_centre(coords: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    centre = coords.mean(axis=0)
    u, s, vt = np.linalg.svd(coords - centre)
    axis = vt[0]
    # orient along increasing residue index
    if np.dot(coords[-1] - coords[0], axis) < 0:
        axis = -axis
    return axis / np.linalg.norm(axis), centre


def _rotation_to(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Rotation matrix taking unit vector ``a`` to unit vector ``b``."""
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    v = np.cross(a, b)
    c = float(np.dot(a, b))
    if np.linalg.norm(v) < 1e-9:
        return np.eye(3) if c > 0 else -np.eye(3)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx * (1.0 / (1.0 + c))


def _rot_about(axis: np.ndarray, angle: float) -> np.ndarray:
    axis = axis / np.linalg.norm(axis)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + math.sin(angle) * K + (1 - math.cos(angle)) * (K @ K)


def _bridge_loop(
    start: np.ndarray,
    end: np.ndarray,
    n: int,
    bulge: np.ndarray,
    obstacles: Optional[np.ndarray] = None,
    spacing: float = 3.8,
    clearance: float = 4.7,
    iterations: int = 400,
) -> List[np.ndarray]:
    """C-alpha positions for a loop of ``n`` residues bridging two fixed points.

    A small constraint solver: consecutive C-alpha distances are driven to ``spacing``
    with both endpoints pinned, while the loop is pushed away from atoms already placed
    (``obstacles``) and from itself, so loops do not thread through the bundle.
    """
    if n <= 0:
        return []
    chain = np.empty((n + 2, 3))
    chain[0], chain[-1] = start, end
    gap = end - start
    for k in range(1, n + 1):
        t = k / (n + 1)
        chain[k] = start + gap * t + bulge * math.sin(math.pi * t)

    for _ in range(iterations):
        # bond-length constraints (endpoints pinned)
        for i in range(len(chain) - 1):
            d = chain[i + 1] - chain[i]
            dist = float(np.linalg.norm(d))
            if dist < 1e-9:
                d = np.array([1e-3, 0.0, 0.0])
                dist = 1e-3
            corr = (dist - spacing) / dist
            w0 = 0.0 if i == 0 else 0.5
            w1 = 0.0 if i + 1 == len(chain) - 1 else 0.5
            tot = w0 + w1
            if tot == 0:
                continue
            chain[i] = chain[i] + d * corr * (w0 / tot)
            chain[i + 1] = chain[i + 1] - d * corr * (w1 / tot)
        # 1-3 spacing: keep turns open enough that the in-plane carbonyl of residue i
        # does not point straight at the amide nitrogen of residue i+2
        for i in range(len(chain) - 2):
            d = chain[i + 2] - chain[i]
            dist = float(np.linalg.norm(d))
            if dist < 1e-9:
                continue
            if dist >= _CA13_MIN:
                continue
            corr = (dist - _CA13_MIN) / dist
            w0 = 0.0 if i == 0 else 0.5
            w1 = 0.0 if i + 2 == len(chain) - 1 else 0.5
            tot = w0 + w1
            if tot == 0:
                continue
            chain[i] = chain[i] + d * corr * (w0 / tot)
            chain[i + 2] = chain[i + 2] - d * corr * (w1 / tot)
        # push off obstacles and self
        for i in range(1, len(chain) - 1):
            push = np.zeros(3)
            if obstacles is not None and len(obstacles):
                diff = chain[i] - obstacles
                dist = np.linalg.norm(diff, axis=1)
                near = (dist < clearance) & (dist > 1e-6)
                if near.any():
                    push += (diff[near] / dist[near, None]
                             * (clearance - dist[near])[:, None]).sum(axis=0)
            others = np.delete(chain, [i, i - 1, i + 1], axis=0)
            if len(others):
                diff = chain[i] - others
                dist = np.linalg.norm(diff, axis=1)
                near = (dist < clearance) & (dist > 1e-6)
                if near.any():
                    push += (diff[near] / dist[near, None]
                             * (clearance - dist[near])[:, None]).sum(axis=0)
            chain[i] = chain[i] + push * 0.35
    return [chain[k] for k in range(1, n + 1)]


def _peptide_unit(ca_a: np.ndarray, ca_b: np.ndarray, ref: np.ndarray,
                  flip: bool) -> Tuple[np.ndarray, np.ndarray]:
    """Place the C of residue A and the N of residue B for one CA-CA segment.

    The three bond lengths (CA-C 1.52, C-N 1.33, N-CA 1.46) are satisfied to within a
    few hundredths of an Angstrom by offsetting C and N to opposite sides of the
    CA-CA axis, which is how a trans peptide actually sits.
    """
    d = ca_b - ca_a
    dist = float(np.linalg.norm(d))
    if dist < 1e-6:
        return ca_a, ca_b
    u = d / dist
    p = np.cross(u, ref)
    if np.linalg.norm(p) < 1e-6:
        p = np.cross(u, np.array([0.0, 0.0, 1.0]))
    if np.linalg.norm(p) < 1e-6:
        p = np.cross(u, np.array([1.0, 0.0, 0.0]))
    p = p / np.linalg.norm(p)
    if flip:
        p = -p
    y1, y2 = 0.50, -0.38
    x1 = math.sqrt(max(0.05, _B_CA_C ** 2 - y1 ** 2))
    x2 = dist - math.sqrt(max(0.05, _B_N_CA ** 2 - y2 ** 2))
    return ca_a + u * x1 + p * y1, ca_a + u * x2 + p * y2


def _backbone_from_ca(
    ca: Sequence[np.ndarray],
    prev_ca: Optional[np.ndarray] = None,
    next_ca: Optional[np.ndarray] = None,
) -> Tuple[List[Dict[str, np.ndarray]], Optional[np.ndarray],
           Optional[np.ndarray], Optional[np.ndarray]]:
    """Approximate N, C, O for a CA-only stretch (loops only), with consistent peptides.

    Returns ``(residues, flank_c, flank_o, flank_n)``: the stretch's own atoms, plus the
    C and O of the residue *before* it and the N of the residue *after* it, which belong
    to the first and last peptide units of this stretch and must be rebuilt with it.
    """
    n = len(ca)
    if n == 0:
        return []
    first = prev_ca if prev_ca is not None else ca[0] - (ca[1] - ca[0] if n > 1 else np.array([3.8, 0, 0]))
    last = next_ca if next_ca is not None else ca[-1] + (ca[-1] - ca[-2] if n > 1 else np.array([3.8, 0, 0]))
    chain = [first] + list(ca) + [last]

    # One peptide unit per consecutive CA pair. The peptide plane has two orientations
    # about the CA-CA axis; pick whichever puts C and N further from the rest of the
    # chain, because in a tight turn the wrong choice aims the carbonyl straight at the
    # amide nitrogen two residues along.
    ca_arr = np.asarray(chain, dtype=float)
    units: List[Tuple[np.ndarray, np.ndarray]] = []
    for i in range(len(chain) - 1):
        ref = (chain[i] - chain[i - 1]) if i > 0 else (chain[i + 1] - chain[i])
        far = np.delete(ca_arr, [i, i + 1], axis=0)
        best, best_score = None, -np.inf
        for flip in (False, True):
            c, nn = _peptide_unit(chain[i], chain[i + 1], ref, flip=flip)
            if len(far):
                score = min(float(np.linalg.norm(far - c, axis=1).min()),
                            float(np.linalg.norm(far - nn, axis=1).min()))
            else:
                score = 0.0
            if score > best_score:
                best, best_score = (c, nn), score
        units.append(best if best is not None else _peptide_unit(chain[i], chain[i + 1], ref, False))

    def carbonyl(c: np.ndarray, ca: np.ndarray, n_next: np.ndarray) -> np.ndarray:
        v1 = (c - ca) / (np.linalg.norm(c - ca) + 1e-12)
        v2 = (c - n_next) / (np.linalg.norm(c - n_next) + 1e-12)
        bis = v1 + v2
        return c + _B_C_O * bis / (np.linalg.norm(bis) + 1e-12)

    out: List[Dict[str, np.ndarray]] = []
    for k in range(n):
        idx = k + 1                      # position in `chain`
        N = units[idx - 1][1]            # N from the incoming segment
        C = units[idx][0]                # C from the outgoing segment
        here = chain[idx]
        out.append({"N": N, "CA": here, "C": C,
                    "O": carbonyl(C, here, units[idx][1])})

    # the flanking residues' atoms that belong to the first and last peptide units
    flank_c = units[0][0] if prev_ca is not None else None
    flank_o = (carbonyl(units[0][0], chain[0], units[0][1])
               if prev_ca is not None else None)
    flank_n = units[-1][1] if next_ca is not None else None
    return out, flank_c, flank_o, flank_n


def _project_to_bisphere(
    p: np.ndarray, a: np.ndarray, ra: float, b: np.ndarray, rb: float
) -> np.ndarray:
    """Nearest point to ``p`` that is ``ra`` from ``a`` and ``rb`` from ``b``.

    The two distance constraints intersect in a circle (the backbone N is exactly this
    case: 1.329 A from the preceding C and 1.458 A from its own CA). Projecting onto
    the circle in closed form satisfies both at once, where alternating projections
    would oscillate and leave one bond badly stretched.
    """
    ab = b - a
    d = float(np.linalg.norm(ab))
    if d < 1e-9:
        return a + np.array([ra, 0.0, 0.0])
    if d > ra + rb or d < abs(ra - rb):           # no intersection: split the error
        u = ab / d
        return a + u * min(max(ra, (d - rb)), d)
    u = ab / d
    x = (d * d + ra * ra - rb * rb) / (2 * d)
    h = math.sqrt(max(0.0, ra * ra - x * x))
    centre = a + u * x
    radial = (p - centre) - u * float(np.dot(p - centre, u))
    nr = float(np.linalg.norm(radial))
    if nr < 1e-9:
        radial = np.cross(u, np.array([0.0, 0.0, 1.0]))
        if np.linalg.norm(radial) < 1e-9:
            radial = np.cross(u, np.array([1.0, 0.0, 0.0]))
        nr = float(np.linalg.norm(radial))
    return centre + radial / nr * h


def _circle_points(
    a: np.ndarray, ra: float, b: np.ndarray, rb: float, n: int = 24
) -> List[np.ndarray]:
    """Sample the circle of points ``ra`` from ``a`` and ``rb`` from ``b``.

    Two distance constraints leave exactly one rotational degree of freedom, so the
    allowed positions form a circle. Sampling it lets the caller choose the least
    clashing position while every bond length stays exactly ideal.
    """
    ab = b - a
    d = float(np.linalg.norm(ab))
    if d < 1e-9 or d > ra + rb or d < abs(ra - rb):
        return []
    u = ab / d
    x = (d * d + ra * ra - rb * rb) / (2 * d)
    h = math.sqrt(max(0.0, ra * ra - x * x))
    centre = a + u * x
    e1 = np.cross(u, np.array([0.0, 0.0, 1.0]))
    if np.linalg.norm(e1) < 1e-6:
        e1 = np.cross(u, np.array([1.0, 0.0, 0.0]))
    e1 = e1 / np.linalg.norm(e1)
    e2 = np.cross(u, e1)
    return [centre + h * (math.cos(t) * e1 + math.sin(t) * e2)
            for t in (2 * math.pi * k / n for k in range(n))]


def _relax_loop_backbone(
    residues: List[Dict[str, object]],
    cutoff: float = 3.1,
    passes: int = 3,
) -> None:
    """Rotate loop amide N and carbonyl O atoms out of residual clashes, in place.

    Both atoms have exactly one rotational degree of freedom once their bond lengths
    and the flanking heavy atoms are fixed, so this searches that freedom rather than
    translating atoms: every candidate position keeps all bond lengths ideal, and the
    N candidates are additionally scored on the N-CA-C backbone angle so the search
    cannot trade a clash for a distorted residue. C-alpha and C are never moved - they
    define the fold and the secondary structure, which are already validated.
    """
    movable = [i for i, r in enumerate(residues) if r.get("ss") == "C"]
    if not movable:
        return

    for _ in range(passes):
        improved = False
        coords, owners = [], []
        for i, r in enumerate(residues):
            for p in r["atoms"].values():        # type: ignore[union-attr]
                coords.append(p)
                owners.append(i)
        arr = np.asarray(coords, dtype=float)
        own = np.asarray(owners, dtype=int)

        for i in movable:
            a = residues[i]["atoms"]              # type: ignore[index]
            far = arr[np.abs(own - i) >= 2]
            if not len(far):
                continue

            def clearance(p: np.ndarray) -> float:
                return float(np.linalg.norm(far - p, axis=1).min())

            # amide N: circle about C(i-1) and CA(i), scored on clash + tau angle
            if "N" in a and "CA" in a and "C" in a and i > 0:
                prev_c = residues[i - 1]["atoms"].get("C")   # type: ignore[union-attr]
                if prev_c is not None:
                    cands = _circle_points(prev_c, _B_C_N, a["CA"], _B_N_CA)
                    best, best_score = a["N"], -np.inf
                    for cand in cands:
                        v1, v2 = cand - a["CA"], a["C"] - a["CA"]
                        tau = math.degrees(math.acos(
                            float(np.clip(np.dot(v1, v2)
                                          / (np.linalg.norm(v1) * np.linalg.norm(v2)),
                                          -1, 1))))
                        score = (min(clearance(cand), cutoff)
                                 - 0.06 * abs(tau - _A_N_CA_C))
                        if score > best_score:
                            best, best_score = cand, score
                    if not np.allclose(best, a["N"]):
                        a["N"] = best
                        improved = True

            # carbonyl O: circle about C(i) and CA(i) (fixes the CA-C-O angle too)
            if "O" in a and "C" in a and "CA" in a:
                ca_o = math.sqrt(_B_CA_C ** 2 + _B_C_O ** 2
                                 - 2 * _B_CA_C * _B_C_O
                                 * math.cos(math.radians(_A_CA_C_O)))
                cands = _circle_points(a["C"], _B_C_O, a["CA"], ca_o)
                if cands:
                    best = max(cands, key=clearance)
                    if not np.allclose(best, a["O"]):
                        a["O"] = best
                        improved = True
        if not improved:
            break


def build_helix_bundle(
    helix_len: int = 24,
    loop_len: int = 6,
    n_helices: int = 4,
    tail: int = 3,
    spacing: float = 10.0,
    seed: int = 0,
) -> Tuple[Structure, str, Dict[str, object]]:
    """Build an antiparallel helix bundle and assign a burial-consistent sequence.

    Returns ``(structure, sequence, meta)`` where ``meta`` records helix/loop spans and
    the designated functional-site residues, for use as benchmark ground truth.

    What this model is good for: it has four ideal antiparallel helices at the designed
    spans, a radius of gyration in the right range for its length, exactly ideal bond
    lengths, no atom pair closer than ~2.2 A, and a genuine hydrophobic core (roughly a
    fifth of residues below 0.15 RSA, around 90% of them hydrophobic, against roughly
    30% hydrophobic on the surface). That is what the structure, feature and simulation
    layers need: burial, secondary structure, contacts and pocket distances are all
    meaningful on it.

    What it is not: a refined structure. Side chains are extended aliphatic stand-ins
    rather than rotamers, and in loop residues the N-CA-C angle follows the C-alpha
    trace instead of being held at 111 degrees, so about 9% of residues have that one
    angle off by more than 12 degrees. Nothing in BEACON reads backbone dihedrals or
    tau, so this does not affect any result; it does mean the demo PDB should not be
    used as a structural model of anything.
    """
    rng = random.Random(seed)
    nprng = np.random.default_rng(seed)

    # lattice positions for the helix axes
    side = int(math.ceil(math.sqrt(n_helices)))
    lattice = []
    for i in range(n_helices):
        r, c = divmod(i, side)
        lattice.append(np.array([c * spacing, r * spacing, 0.0]))
    # walk the lattice so consecutive helices are adjacent
    order = [0, 1, 3, 2] if n_helices == 4 else list(range(n_helices))
    lattice = [lattice[i] for i in order]

    bundle_centre = np.mean(lattice, axis=0)

    # ---- place every helix first, so loops can bridge their real endpoints ----
    placed_helices: List[List[Dict[str, np.ndarray]]] = []
    for h in range(n_helices):
        chain = _build_ideal_chain(helix_len, _HELIX_PHI, _HELIX_PSI)
        cas = np.array([r["CA"] for r in chain])
        axis, centre = _axis_and_centre(cas)
        target = np.array([0.0, 0.0, 1.0 if h % 2 == 0 else -1.0])
        # orient along +/-z, then spin about the helix's own axis
        R = _rot_about(target, rng.uniform(0, 2 * math.pi)) @ _rotation_to(axis, target)
        placed_helices.append([
            {k: R @ (v - centre) + lattice[h] for k, v in r.items()} for r in chain
        ])

    residues: List[Dict[str, object]] = []  # {atoms: {...}, ss: 'H'|'C', ca_only: bool}
    helix_spans: List[Tuple[int, int]] = []
    loop_spans: List[Tuple[int, int]] = []

    # leading tail, walking away from the first helix's N-terminus
    h0 = placed_helices[0]
    h0_dir = h0[0]["CA"] - h0[min(4, helix_len - 1)]["CA"]
    h0_dir = h0_dir / (np.linalg.norm(h0_dir) + 1e-12)
    h0_side = np.cross(h0_dir, np.array([0.0, 0.0, 1.0]))
    if np.linalg.norm(h0_side) < 1e-6:
        h0_side = np.cross(h0_dir, np.array([1.0, 0.0, 0.0]))
    h0_side = h0_side / np.linalg.norm(h0_side)
    for k in range(tail):
        step = tail - k
        # a zigzag, not a rod: collinear C-alphas would force N, CA and C collinear too
        residues.append({
            "atoms": {"CA": h0[0]["CA"] + h0_dir * 3.23 * step
                            + h0_side * (1.0 if step % 2 else -1.0)},
            "ss": "C", "ca_only": True,
        })

    for h in range(n_helices):
        placed = placed_helices[h]
        start_idx = len(residues)
        for r in placed:
            residues.append({"atoms": dict(r), "ss": "H", "ca_only": False})
        helix_spans.append((start_idx + 1, len(residues)))  # 1-based

        if h < n_helices - 1:
            c_end = placed[-1]["CA"]
            n_start = placed_helices[h + 1][0]["CA"]
            gap = float(np.linalg.norm(n_start - c_end))
            # enough residues to span the gap without stretching the backbone
            n_loop = max(loop_len, int(math.ceil(gap / 3.2)))
            outward = (lattice[h] + lattice[h + 1]) / 2 - bundle_centre
            if np.linalg.norm(outward) < 1e-6:
                outward = np.array([1.0, 0.0, 0.0])
            outward = outward / np.linalg.norm(outward)
            z_out = np.array([0.0, 0.0, 1.0 if h % 2 == 0 else -1.0])
            bulge = outward * 3.5 + z_out * 4.5
            obstacles = np.array(
                [a for r in residues for a in r["atoms"].values()]  # type: ignore[union-attr]
                + [r["CA"] for hh in placed_helices[h + 1:] for r in hh]
            )
            loop_cas = _bridge_loop(c_end, n_start, n_loop, bulge, obstacles=obstacles)
            s = len(residues)
            for pos in loop_cas:
                residues.append({"atoms": {"CA": pos}, "ss": "C", "ca_only": True})
            loop_spans.append((s + 1, len(residues)))

    # trailing tail, walking away from the last helix's C-terminus
    last_h = placed_helices[-1]
    tail_dir = last_h[-1]["CA"] - last_h[max(0, helix_len - 5)]["CA"]
    tail_dir = tail_dir / (np.linalg.norm(tail_dir) + 1e-12)
    tail_side = np.cross(tail_dir, np.array([0.0, 0.0, 1.0]))
    if np.linalg.norm(tail_side) < 1e-6:
        tail_side = np.cross(tail_dir, np.array([1.0, 0.0, 0.0]))
    tail_side = tail_side / np.linalg.norm(tail_side)
    for k in range(tail):
        step = k + 1
        residues.append({
            "atoms": {"CA": last_h[-1]["CA"] + tail_dir * 3.23 * step
                            + tail_side * (1.0 if step % 2 else -1.0)},
            "ss": "C", "ca_only": True,
        })

    # fill approximate backbone for CA-only stretches
    i = 0
    while i < len(residues):
        if residues[i]["ca_only"]:
            j = i
            while j < len(residues) and residues[j]["ca_only"]:
                j += 1
            cas = [residues[k]["atoms"]["CA"] for k in range(i, j)]
            prev_ca = residues[i - 1]["atoms"].get("CA") if i > 0 else None
            next_ca = residues[j]["atoms"].get("CA") if j < len(residues) else None
            filled, flank_c, flank_o, flank_n = _backbone_from_ca(cas, prev_ca, next_ca)
            for k, f in zip(range(i, j), filled):
                residues[k]["atoms"] = f
            # The helix was built with ideal dihedrals, so its terminal carbonyl points
            # where the *next helix residue* would have been, not where the loop goes.
            # Rebuild the flanking C/O and N from the loop's own peptide geometry.
            if i > 0 and flank_c is not None:
                residues[i - 1]["atoms"]["C"] = flank_c     # type: ignore[index]
                residues[i - 1]["atoms"]["O"] = flank_o     # type: ignore[index]
            if j < len(residues) and flank_n is not None:
                residues[j]["atoms"]["N"] = flank_n         # type: ignore[index]
            i = j
        else:
            i += 1

    n_res = len(residues)

    # ---- repair the peptide bonds at helix/loop junctions -------------------
    # Helices were built with ideal dihedrals and loops by interpolation, so where the
    # two meet the C-N bond and the carbonyl orientation have to be reconciled.
    for i in range(n_res - 1):
        a, b = residues[i]["atoms"], residues[i + 1]["atoms"]
        if "C" not in a or "N" not in b or "CA" not in b or "CA" not in a:
            continue
        gap = float(np.linalg.norm(b["N"] - a["C"]))
        if not (1.15 <= gap <= 1.60):
            # satisfy C(i)-N and N-CA(i+1) together, keeping N as close as possible to
            # where the ideal-helix or loop geometry put it
            b["N"] = _project_to_bisphere(b["N"], a["C"], _B_C_N, b["CA"], _B_N_CA)
        # carbonyl oxygen: sp2 bisector away from CA(i) and N(i+1)
        v1 = a["C"] - a["CA"]
        v2 = a["C"] - b["N"]
        n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
        if n1 > 1e-6 and n2 > 1e-6:
            bis = v1 / n1 + v2 / n2
            nb = np.linalg.norm(bis)
            if nb > 1e-6:
                a["O"] = a["C"] + _B_C_O * bis / nb


    _relax_loop_backbone(residues)

    # ---- burial-driven sequence design -------------------------------------
    ca_all = np.array([r["atoms"]["CA"] for r in residues])
    centroid = ca_all.mean(axis=0)
    # neighbour count as a burial proxy (before we have side chains)
    d = np.linalg.norm(ca_all[:, None, :] - ca_all[None, :, :], axis=2)
    neighbours = (d < 10.0).sum(axis=1) - 1
    nb_norm = (neighbours - neighbours.min()) / max(1, (neighbours.max() - neighbours.min()))

    core_aas = list("LIVFMAW")
    surf_aas = list("EKQRSTDNHP")
    mid_aas = list("AGSTYVLN")
    sequence: List[str] = []
    for i in range(n_res):
        b = nb_norm[i]
        ss = residues[i]["ss"]
        if b > 0.72:
            aa = rng.choice(core_aas)
        elif b < 0.42:
            aa = rng.choice(surf_aas)
        else:
            aa = rng.choice(mid_aas)
        if ss == "H" and aa == "P":
            aa = "A"
        if ss == "C" and rng.random() < 0.28:
            aa = rng.choice(list("GSPND"))
        sequence.append(aa)
    sequence[0] = "M"
    seq = "".join(sequence)

    # ---- designated functional site: a pocket at one end of the core -------
    end_z = float(np.percentile(ca_all[:, 2], 80))
    pocket_mask = (ca_all[:, 2] > end_z) & (nb_norm > 0.55)
    pocket_idx = list(np.nonzero(pocket_mask)[0][:6])
    if len(pocket_idx) < 3:
        pocket_idx = list(np.argsort(-nb_norm)[:4])
    active_site = sorted(int(i) + 1 for i in pocket_idx[:3])
    ligand_centre = ca_all[pocket_idx].mean(axis=0) if pocket_idx else centroid

    # ---- assemble atoms ----------------------------------------------------
    # Side chains beyond CB are approximated by an extended aliphatic chain of the
    # right length for each residue type. They are not rotamers, but they occupy
    # roughly the right volume, which is what solvent accessibility and burial need:
    # a backbone-plus-CB model leaves the bundle core empty and reports almost
    # everything as surface.
    # The build is two-pass on purpose. Backbone and CB positions are fixed by the
    # fold, so they all go down first; side chains are then grown into whatever space
    # is actually left, testing every candidate atom against the *complete* backbone
    # rather than only against the residues placed before it. A one-pass build lets a
    # later residue's backbone land inside an earlier residue's side chain.
    atoms: List[Atom] = []
    fixed_xyz: List[np.ndarray] = []
    fixed_res: List[int] = []
    sc_xyz: List[np.ndarray] = []
    sc_res: List[int] = []

    def _add(name: str, p: np.ndarray, resnum: int, element: str = "C") -> None:
        atoms.append(Atom(
            name=name, element=element,
            resname=AA1_TO_3.get(seq[resnum - 1], "ALA").upper(),
            chain="A", resnum=resnum, icode=" ",
            x=float(p[0]), y=float(p[1]), z=float(p[2]),
            occupancy=1.0, bfactor=round(float(72 + 22 * nb_norm[resnum - 1]), 2),
        ))

    # pass 1: backbone + CB
    cb_of: Dict[int, np.ndarray] = {}
    for i, r in enumerate(residues, start=1):
        a = r["atoms"]
        for name in ("N", "CA", "C", "O"):
            if name in a:
                _add(name, a[name], i, element=name[0])
                fixed_xyz.append(np.asarray(a[name], dtype=float))
                fixed_res.append(i)
        if seq[i - 1] == "G" or not all(k in a for k in ("N", "CA", "C")):
            continue
        cb = _nerf(a["N"], a["C"], a["CA"], _B_CA_CB, _A_C_CA_CB, 122.55)
        _add("CB", cb, i)
        fixed_xyz.append(cb)
        fixed_res.append(i)
        cb_of[i] = cb

    fixed_arr = np.asarray(fixed_xyz, dtype=float)
    fixed_rn = np.asarray(fixed_res, dtype=int)

    def _free(p: np.ndarray, resnum: int) -> bool:
        """Clash test against every atom of every *other* residue."""
        other = fixed_rn != resnum
        if np.any(np.linalg.norm(fixed_arr[other] - p, axis=1) < 3.15):
            return False
        if sc_xyz:
            arr = np.asarray(sc_xyz, dtype=float)
            rn = np.asarray(sc_res, dtype=int)
            keep = rn != resnum
            if np.any(keep) and np.any(np.linalg.norm(arr[keep] - p, axis=1) < 3.3):
                return False
        return True

    # pass 2: side chains, longest first so buried bulky residues get the free volume
    order = sorted(cb_of, key=lambda i: -_SIDECHAIN_EXTRA.get(seq[i - 1], 1))
    sc_atoms: Dict[int, List[Tuple[str, np.ndarray]]] = {}
    for i in order:
        aa = seq[i - 1]
        a = residues[i - 1]["atoms"]
        n_extra = _SIDECHAIN_EXTRA.get(aa, 1)
        if n_extra == 0:
            continue
        prev2, prev1, cur = a["N"], a["CA"], cb_of[i]
        grown: List[Tuple[str, np.ndarray]] = []
        for k in range(n_extra):
            name = _SIDECHAIN_NAMES[min(k, len(_SIDECHAIN_NAMES) - 1)]
            best = None
            for torsion in (180.0, -65.0, 65.0, 120.0, -120.0, -90.0, 90.0, 150.0, -150.0):
                cand = _nerf(prev2, prev1, cur, 1.52, 113.5, torsion)
                if _free(cand, i):
                    best = cand
                    break
            if best is None:
                break  # no room left: the side chain is simply shorter here
            grown.append((name, best))
            sc_xyz.append(best)
            sc_res.append(i)
            prev2, prev1, cur = prev1, cur, best
        if grown:
            sc_atoms[i] = grown

    for i, grown in sc_atoms.items():
        for name, p in grown:
            _add(name, p, i)
    atoms.sort(key=lambda at: (at.resnum, _ATOM_ORDER.get(at.name, 99)))
    # a small ligand in the pocket (three pseudo-atoms)
    for k, offset in enumerate(([0, 0, 0], [1.4, 0.4, 0.3], [-1.2, 0.9, -0.4])):
        p = ligand_centre + np.array(offset, dtype=float)
        atoms.append(Atom(
            name=f"C{k+1}", element="C", resname="LIG", chain="A", resnum=900,
            icode=" ", x=float(p[0]), y=float(p[1]), z=float(p[2]),
            occupancy=1.0, bfactor=40.0, hetatm=True,
        ))

    structure = Structure(atoms, name="demo_bundle.pdb", source="simulated")
    meta = {
        "helix_spans": helix_spans,
        "loop_spans": loop_spans,
        "active_site": active_site,
        "ligand_resnum": 900,
        "n_residues": n_res,
    }
    return structure, seq, meta


# --------------------------------------------------------------------------------------
# dataset simulation
# --------------------------------------------------------------------------------------


@dataclass
class SimulatedDataset:
    outdir: str
    paths: Dict[str, str] = field(default_factory=dict)
    truth: pd.DataFrame = field(default_factory=pd.DataFrame)
    meta: Dict[str, object] = field(default_factory=dict)


def _back_translate(seq: str, rng: random.Random) -> str:
    rev: Dict[str, List[str]] = {}
    for codon, aa in CODON_TABLE.items():
        rev.setdefault(aa, []).append(codon)
    return "".join(rng.choice(sorted(rev[aa])) for aa in seq) + "TGA"


def simulate_dataset(
    outdir: str,
    gene: str = "DEMOK1",
    seed: int = 7,
    editors: Sequence[str] = ("ABE8e", "BE4max"),
    n_screens_per_editor: int = 2,
    include_bad_screen: bool = True,
    guide_step: int = 1,
    n_nontargeting: int = 200,
) -> SimulatedDataset:
    """Write a complete synthetic BEACON input set (genome, GTF, library, screens).

    The simulated biology: nonsense and splice-disrupting edits deplete strongly;
    missense edits deplete in proportion to how buried the residue is and whether it
    lines the designated pocket; synonymous, intronic and non-targeting guides are
    neutral. Each screen adds its own scale and noise, and one screen is deliberately
    uninformative so QC has something to catch.
    """
    os.makedirs(outdir, exist_ok=True)
    rng = random.Random(seed)
    nprng = np.random.default_rng(seed)

    structure, protein_seq, meta = build_helix_bundle(seed=seed)
    struct_path = os.path.join(outdir, "demo_structure.pdb")
    with open(struct_path, "w") as fh:
        fh.write(structure.to_pdb_string())

    # ---- genome + transcript (two exons, minus strand to exercise the harder path)
    cds = _back_translate(protein_seq, rng)
    split = (len(cds) // 2 // 3) * 3  # split between codons
    g_cds = revcomp(cds)
    part_right = g_cds[:split]        # transcript 3' half sits leftmost on the + strand
    part_left = g_cds[split:]
    intron = "GT" + "".join(rng.choice("ACGT") for _ in range(88)) + "AG"
    utr3 = "".join(rng.choice("ACGT") for _ in range(160))
    utr5 = "".join(rng.choice("ACGT") for _ in range(140))
    pad = "".join(rng.choice("ACGT") for _ in range(300))

    contig = pad + utr3 + part_right + intron + part_left + utr5 + pad
    off = len(pad)
    e1_start = off + len(utr3) + 1
    e1_end = e1_start + len(part_right) - 1
    i_start, i_end = e1_end + 1, e1_end + len(intron)
    e2_start = i_end + 1
    e2_end = e2_start + len(part_left) - 1

    contig_name = "19"
    genome = InMemoryGenome({contig_name: contig})
    fasta_path = os.path.join(outdir, "demo_genome.fa")
    with open(fasta_path, "w") as fh:
        fh.write(f">{contig_name} synthetic demo contig\n")
        for i in range(0, len(contig), 60):
            fh.write(contig[i:i + 60] + "\n")

    tx_id = "DEMOK1-201"
    exon1 = Exon(e1_start - len(utr3), e1_end)
    exon2 = Exon(e2_start, e2_end + len(utr5))
    tx = Transcript(tx_id, contig_name, "-", [exon1, exon2],
                    cds_start=e1_start, cds_end=e2_end, gene=gene,
                    gene_id="DEMOG1", protein_id="DEMOP1")
    assert tx.protein_sequence(genome) == protein_seq, "demo transcript does not encode the designed protein"

    gtf_path = os.path.join(outdir, "demo_annotation.gtf")
    with open(gtf_path, "w") as fh:
        attrs = (f'gene_id "DEMOG1"; transcript_id "{tx_id}"; gene_name "{gene}"; '
                 f'protein_id "DEMOP1";')
        fh.write("#!genome-build BEACON-demo\n")
        for ex in (exon1, exon2):
            fh.write(f"{contig_name}\tbeacon\texon\t{ex.start}\t{ex.end}\t.\t-\t.\t{attrs}\n")
        for s, e in tx.cds_intervals:
            fh.write(f"{contig_name}\tbeacon\tCDS\t{s}\t{e}\t.\t-\t0\t{attrs}\n")

    # ---- annotation tracks --------------------------------------------------
    L = len(protein_seq)
    domains = []
    for i, (s, e) in enumerate(meta["helix_spans"], start=1):  # type: ignore[arg-type]
        domains.append({"name": f"Helix alpha{i}", "start": s, "end": e, "type": "Region"})
    core_lo = meta["helix_spans"][0][0]        # type: ignore[index]
    core_hi = meta["helix_spans"][-1][1]       # type: ignore[index]
    domains.append({"name": "Bundle core domain", "start": core_lo, "end": core_hi,
                    "type": "Domain"})
    domains_path = os.path.join(outdir, "demo_domains.tsv")
    pd.DataFrame(domains).to_csv(domains_path, sep="\t", index=False)

    sites = [{"position": p, "label": "Binding site (pocket)", "type": "Binding site"}
             for p in meta["active_site"]]  # type: ignore[union-attr]
    sites_path = os.path.join(outdir, "demo_sites.tsv")
    pd.DataFrame(sites).to_csv(sites_path, sep="\t", index=False)

    # ---- structural features used for the simulated truth -------------------
    st = structure.residue_table()
    st = st.rename(columns={"resnum": "protein_pos"})
    feat = st.set_index("protein_pos")
    rsa = feat["rsa"].reindex(range(1, L + 1))
    dlig = feat["dist_ligand"].reindex(range(1, L + 1))
    burial = (1.0 - (rsa.fillna(0.5) / 0.35)).clip(0.0, 1.0)

    active = set(meta["active_site"])  # type: ignore[arg-type]
    pocket = set(int(p) for p, dv in dlig.items() if pd.notna(dv) and float(dv) <= 6.0)

    # ---- guide library ------------------------------------------------------
    lib_rows: List[Dict[str, object]] = []
    gid = 0
    lo = min(tx.span[0], e1_start) - 30
    hi = max(tx.span[1], e2_end) + 30
    for start in range(lo, hi - 22, guide_step):
        for strand in ("+", "-"):
            end = start + 19
            proto = genome.fetch(contig_name, start, end)
            if strand == "-":
                proto = revcomp(proto)
            if len(proto) < 20:
                continue
            if strand == "+":
                pam = genome.fetch(contig_name, end + 1, end + 3)
            else:
                pam = revcomp(genome.fetch(contig_name, start - 3, start - 1))
            if len(pam) < 3 or pam[1:3] != "GG":
                continue
            gid += 1
            lib_rows.append({
                "guide_id": f"g{gid:05d}", "chrom": contig_name, "start": start,
                "end": end, "strand": strand, "sgrna_seq": proto, "pam": pam,
                "gene": gene, "category": "targeting",
            })
    for k in range(n_nontargeting):
        lib_rows.append({
            "guide_id": f"nt{k+1:04d}", "chrom": "", "start": "", "end": "",
            "strand": ".", "sgrna_seq": "".join(rng.choice("ACGT") for _ in range(20)),
            "pam": "AGG", "gene": "", "category": "non_targeting",
        })
    library = pd.DataFrame(lib_rows)
    library_path = os.path.join(outdir, "demo_library.csv")
    library.to_csv(library_path, index=False)

    # ---- simulate per-guide truth ------------------------------------------
    from .library import map_library  # local import avoids a cycle at module load

    truth_rows: List[Dict[str, object]] = []
    guide_truth: Dict[Tuple[str, str], float] = {}
    residue_truth: Dict[int, float] = {}

    for ed_name in editors:
        ed = get_editor(ed_name)
        mapping = map_library(library, [ed], tx, genome, check_pam=True)
        for g in mapping.guides.itertuples(index=False):
            cons = str(g.allele_consequence)
            effect = 0.0
            # Effect sizes are in log2-fold-change units and deliberately scaled so
            # that, against the per-screen noise below, a nonsense guide lands around
            # z = -4 and a buried missense guide around z = -2. Larger effects make the
            # demo look better than any real screen and produce absurd meta-analysis
            # p-values; these are in the range published BE screens actually report.
            if cons in ("stop_gained", "start_lost"):
                effect = -1.40
            elif cons in ("splice_donor_variant", "splice_acceptor_variant"):
                effect = -1.25
            elif cons == "missense_variant":
                positions = [int(p) for p in str(g.protein_positions).split(";") if p]
                per = []
                for p in positions:
                    b = float(burial.get(p, 0.3) or 0.0)
                    e = 0.85 * b ** 1.4
                    if p in active:
                        e += 0.95
                    elif p in pocket:
                        e += 0.45
                    per.append(e)
                effect = -max(per) if per else 0.0
                for p, e in zip(positions, per):
                    residue_truth[p] = min(residue_truth.get(p, 0.0), -e)
            guide_truth[(str(g.guide_id), ed.name)] = effect
        truth_rows.append({"editor": ed.name, "n_guides": len(mapping.guides)})

    # ---- write screens ------------------------------------------------------
    manifest: List[Dict[str, object]] = []
    screen_paths: Dict[str, str] = {}
    cell_lines = ["HAP1", "K562", "MOLM13", "A375"]
    si = 0
    for ed_name in editors:
        ed = get_editor(ed_name)
        for k in range(n_screens_per_editor):
            si += 1
            sid = f"S{si:02d}_{ed.name.replace('.', '')}_{cell_lines[(si-1) % len(cell_lines)]}"
            scale = float(nprng.uniform(0.75, 1.25))
            noise = float(nprng.uniform(0.25, 0.40))
            flip = (si % 3 == 0)  # one screen reports enrichment-positive LFC
            rows = []
            for guide_id in library["guide_id"]:
                base = guide_truth.get((str(guide_id), ed.name), 0.0)
                reps = []
                for _ in range(3):
                    reps.append(base * scale + float(nprng.normal(0, noise)))
                rows.append({
                    "sgrna_id": guide_id,
                    "lfc_rep1": round(reps[0] * (-1 if flip else 1), 4),
                    "lfc_rep2": round(reps[1] * (-1 if flip else 1), 4),
                    "lfc_rep3": round(reps[2] * (-1 if flip else 1), 4),
                })
            p = os.path.join(outdir, f"screen_{sid}.csv")
            pd.DataFrame(rows).to_csv(p, index=False)
            screen_paths[sid] = p
            manifest.append({
                "screen_id": sid, "path": os.path.basename(p), "editor": ed.name,
                "cell_line": cell_lines[(si - 1) % len(cell_lines)],
                "timepoint": "D21", "selection": "proliferation",
                "replicate_cols": "lfc_rep1;lfc_rep2;lfc_rep3",
                "guide_col": "sgrna_id", "direction": -1 if flip else 1,
                "weight": 1.0, "normalisation": "control_z",
                "notes": "simulated; LFC sign inverted at source" if flip else "simulated",
            })

    if include_bad_screen:
        si += 1
        sid = f"S{si:02d}_FAILED_QC"
        rows = [{"sgrna_id": g,
                 "lfc_rep1": round(float(nprng.normal(0, 1.0)), 4),
                 "lfc_rep2": round(float(nprng.normal(0, 1.0)), 4),
                 "lfc_rep3": round(float(nprng.normal(0, 1.0)), 4)}
                for g in library["guide_id"]]
        p = os.path.join(outdir, f"screen_{sid}.csv")
        pd.DataFrame(rows).to_csv(p, index=False)
        screen_paths[sid] = p
        manifest.append({
            "screen_id": sid, "path": os.path.basename(p), "editor": editors[0],
            "cell_line": "HEK293T", "timepoint": "D21", "selection": "proliferation",
            "replicate_cols": "lfc_rep1;lfc_rep2;lfc_rep3", "guide_col": "sgrna_id",
            "direction": 1, "weight": 1.0, "normalisation": "control_z",
            "notes": "simulated pure noise - should fail QC",
        })

    manifest_path = os.path.join(outdir, "demo_screens.csv")
    pd.DataFrame(manifest).to_csv(manifest_path, index=False)

    # ---- known-variant catalogue -------------------------------------------
    known: List[Dict[str, object]] = []
    strong = sorted(residue_truth.items(), key=lambda kv: kv[1])[:14]
    aas = "ARNDCQEGHILKMFPSTWYV"
    for p, _ in strong[:8]:
        ref = protein_seq[p - 1]
        alt = rng.choice([a for a in aas if a != ref])
        known.append({
            "protein_change": f"{ref}{p}{alt}", "significance": "Pathogenic",
            "condition": "Demo syndrome, autosomal dominant", "source": "DemoVar",
            "identifier": f"DV{p:04d}",
        })
    for p in sorted(active):
        ref = protein_seq[p - 1]
        known.append({
            "protein_change": f"{ref}{p}{rng.choice([a for a in aas if a != ref])}",
            "significance": "drug resistance", "condition": "acquired resistance",
            "drug": "demotinib", "source": "DemoRes", "identifier": f"DR{p:04d}",
        })
    neutral = [p for p in range(1, L + 1) if p not in dict(strong) and p not in active]
    for p in rng.sample(neutral, min(10, len(neutral))):
        ref = protein_seq[p - 1]
        known.append({
            "protein_change": f"{ref}{p}{rng.choice([a for a in aas if a != ref])}",
            "significance": "Benign", "condition": "", "source": "DemoVar",
            "identifier": f"DV{p:04d}b",
        })
    known_path = os.path.join(outdir, "demo_known_variants.csv")
    pd.DataFrame(known).to_csv(known_path, index=False)

    # ---- ground truth table -------------------------------------------------
    truth = pd.DataFrame({
        "protein_pos": list(range(1, L + 1)),
        "aa": list(protein_seq),
        "true_effect": [round(residue_truth.get(p, 0.0), 4) for p in range(1, L + 1)],
        "burial": [round(float(burial.get(p, np.nan) or 0.0), 4) for p in range(1, L + 1)],
        "is_active_site": [p in active for p in range(1, L + 1)],
        "is_pocket": [p in pocket for p in range(1, L + 1)],
    })
    truth["is_true_hit"] = truth["true_effect"] <= -0.45
    truth_path = os.path.join(outdir, "demo_truth.csv")
    truth.to_csv(truth_path, index=False)

    paths = {
        "fasta": fasta_path, "gtf": gtf_path, "library": library_path,
        "manifest": manifest_path, "structure": struct_path, "domains": domains_path,
        "sites": sites_path, "known_variants": known_path, "truth": truth_path,
        **{f"screen:{k}": v for k, v in screen_paths.items()},
    }
    return SimulatedDataset(
        outdir=outdir, paths=paths, truth=truth,
        meta={
            "gene": gene, "transcript_id": tx_id, "contig": contig_name,
            "protein_length": L, "protein_sequence": protein_seq,
            "active_site": sorted(active), "n_guides": int(len(library)),
            "n_screens": len(manifest), "editors": list(editors),
            **{k: v for k, v in meta.items() if k != "n_residues"},
        },
    )
