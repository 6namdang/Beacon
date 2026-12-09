"""Atomic-resolution structure layer: parsing, SASA, secondary structure, 3D neighbourhoods.

Dependency-light on purpose: PDB/mmCIF parsing, Shrake--Rupley solvent accessibility
and a DSSP-like hydrogen-bond secondary-structure assignment are implemented here so
BEACON runs without DSSP/Biopython installed. Where a gold-standard external tool is
available (mkdssp, FreeSASA, FoldX, Rosetta, ThermoMPNN) its output can be joined in
as extra per-residue columns -- see :mod:`beacon.features`.
"""

from __future__ import annotations

import gzip
import math
import os
import warnings
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .seqio import AA3_TO_1

__all__ = [
    "Atom",
    "Residue",
    "Structure",
    "load_structure",
    "MAX_ACC",
    "VDW_RADII",
    "align_structure_to_protein",
]

#: Bondi-style van der Waals radii by element symbol (Angstrom).
VDW_RADII: Dict[str, float] = {
    "H": 1.20, "C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80, "P": 1.80,
    "SE": 1.90, "F": 1.47, "CL": 1.75, "BR": 1.85, "I": 1.98,
    "FE": 1.80, "ZN": 1.39, "MG": 1.73, "MN": 1.80, "CA": 1.95, "NA": 2.27,
    "K": 2.75, "CU": 1.40, "NI": 1.63, "CO": 1.80, "CD": 1.58, "HG": 1.55,
}
_DEFAULT_RADIUS = 1.70

#: Theoretical maximum residue solvent accessibility (Tien et al. 2013, PLoS ONE), A^2.
MAX_ACC: Dict[str, float] = {
    "A": 129.0, "R": 274.0, "N": 195.0, "D": 193.0, "C": 167.0, "Q": 225.0,
    "E": 223.0, "G": 104.0, "H": 224.0, "I": 197.0, "L": 201.0, "K": 236.0,
    "M": 224.0, "F": 240.0, "P": 159.0, "S": 155.0, "T": 172.0, "W": 285.0,
    "Y": 263.0, "V": 174.0, "X": 200.0, "U": 167.0, "O": 236.0,
}

_WATER = {"HOH", "DOD", "WAT", "H2O", "TIP", "SOL"}
#: Common crystallisation additives that are usually not biologically meaningful ligands.
_CRYO = {
    "GOL", "EDO", "PEG", "PGE", "P6G", "1PE", "2PE", "MPD", "DMS", "TRS", "MES",
    "EPE", "ACT", "ACY", "FMT", "IMD", "BME", "NO3", "SO4", "PO4", "CIT", "TAR",
    "MLI", "IOD", "BR", "CL", "NA", "K", "CS", "RB", "LI", "SCN", "AZI", "UNX",
}
_IONS = {"ZN", "MG", "MN", "FE", "FE2", "CU", "CU1", "CA", "NI", "CO", "CD", "HG", "SR", "BA"}


def _elem_radius(element: str, name: str = "") -> float:
    e = (element or "").strip().upper()
    if not e and name:
        e = name.strip()[0].upper()
    return VDW_RADII.get(e, _DEFAULT_RADIUS)


# --------------------------------------------------------------------------------------
# data classes
# --------------------------------------------------------------------------------------


@dataclass
class Atom:
    name: str
    element: str
    resname: str
    chain: str
    resnum: int
    icode: str
    x: float
    y: float
    z: float
    occupancy: float = 1.0
    bfactor: float = 0.0
    hetatm: bool = False
    altloc: str = ""
    model: int = 1

    @property
    def coord(self) -> np.ndarray:
        return np.array([self.x, self.y, self.z], dtype=float)

    @property
    def radius(self) -> float:
        return _elem_radius(self.element, self.name)


@dataclass
class Residue:
    chain: str
    resnum: int
    icode: str
    resname: str
    atoms: List[Atom] = field(default_factory=list)

    @property
    def aa(self) -> str:
        return AA3_TO_1.get(self.resname.upper(), "X")

    @property
    def key(self) -> Tuple[str, int, str]:
        return (self.chain, self.resnum, self.icode)

    @property
    def label(self) -> str:
        return f"{self.chain}:{self.resnum}{self.icode.strip()}"

    def atom(self, name: str) -> Optional[Atom]:
        for a in self.atoms:
            if a.name.strip() == name:
                return a
        return None

    @property
    def is_amino_acid(self) -> bool:
        return self.resname.upper() in AA3_TO_1 and self.atom("CA") is not None

    def center(self, sidechain_only: bool = False) -> np.ndarray:
        bb = {"N", "CA", "C", "O"}
        sel = [a for a in self.atoms if not sidechain_only or a.name.strip() not in bb]
        sel = sel or self.atoms
        return np.mean([a.coord for a in sel], axis=0)

    def representative(self) -> np.ndarray:
        """CB when present (CA for glycine) -- the usual anchor for contact counting."""
        for nm in ("CB", "CA"):
            a = self.atom(nm)
            if a is not None:
                return a.coord
        return self.center()


# --------------------------------------------------------------------------------------
# parsing
# --------------------------------------------------------------------------------------


def _open_maybe_gz(path: str):
    return gzip.open(path, "rt") if str(path).endswith(".gz") else open(path, "rt")


def _parse_pdb(path: str, model: int = 1) -> List[Atom]:
    atoms: List[Atom] = []
    cur_model = 1
    with _open_maybe_gz(path) as fh:
        for line in fh:
            rec = line[:6]
            if rec == "MODEL ":
                try:
                    cur_model = int(line[10:14])
                except ValueError:
                    cur_model += 1
                continue
            if rec == "ENDMDL":
                if cur_model >= model:
                    break
                continue
            if rec not in ("ATOM  ", "HETATM"):
                continue
            if cur_model != model:
                continue
            altloc = line[16]
            if altloc not in (" ", "A", "1"):
                continue
            try:
                x, y, z = float(line[30:38]), float(line[38:46]), float(line[46:54])
            except ValueError:
                continue
            try:
                resnum = int(line[22:26])
            except ValueError:
                continue
            occ = line[54:60].strip()
            bf = line[60:66].strip()
            atoms.append(
                Atom(
                    name=line[12:16].strip(),
                    element=line[76:78].strip(),
                    resname=line[17:20].strip(),
                    chain=(line[21].strip() or "A"),
                    resnum=resnum,
                    icode=line[26],
                    x=x, y=y, z=z,
                    occupancy=float(occ) if occ else 1.0,
                    bfactor=float(bf) if bf else 0.0,
                    hetatm=(rec == "HETATM"),
                    altloc=altloc.strip(),
                    model=cur_model,
                )
            )
    return atoms


def _parse_cif(path: str, model: int = 1) -> List[Atom]:
    """Minimal mmCIF ``_atom_site`` loop parser (handles the standard column set)."""
    atoms: List[Atom] = []
    with _open_maybe_gz(path) as fh:
        lines = fh.read().splitlines()
    i = 0
    n = len(lines)
    while i < n:
        line = lines[i].strip()
        if line.lower() == "loop_":
            headers: List[str] = []
            j = i + 1
            while j < n and lines[j].strip().startswith("_"):
                headers.append(lines[j].strip().split()[0])
                j += 1
            if headers and headers[0].startswith("_atom_site."):
                idx = {h.split(".", 1)[1]: k for k, h in enumerate(headers)}
                need = ("group_PDB", "label_atom_id", "label_comp_id", "Cartn_x", "Cartn_y", "Cartn_z")
                if not all(k in idx for k in need):
                    i = j
                    continue
                while j < n:
                    row = lines[j]
                    s = row.strip()
                    if not s or s.startswith("#") or s.startswith("loop_") or s.startswith("_"):
                        break
                    parts = _split_cif_row(s)
                    j += 1
                    if len(parts) < len(headers):
                        continue

                    def g(key: str, default: str = "") -> str:
                        k = idx.get(key)
                        if k is None:
                            return default
                        v = parts[k]
                        return default if v in (".", "?") else v

                    mdl = g("pdbx_PDB_model_num", "1")
                    try:
                        mdl_i = int(mdl)
                    except ValueError:
                        mdl_i = 1
                    if mdl_i != model:
                        continue
                    alt = g("label_alt_id", "")
                    if alt not in ("", ".", "A", "1"):
                        continue
                    resnum_s = g("auth_seq_id") or g("label_seq_id", "0")
                    try:
                        resnum = int(resnum_s)
                    except ValueError:
                        continue
                    try:
                        x, y, z = float(g("Cartn_x")), float(g("Cartn_y")), float(g("Cartn_z"))
                    except ValueError:
                        continue
                    occ, bf = g("occupancy", "1.0"), g("B_iso_or_equiv", "0.0")
                    atoms.append(
                        Atom(
                            name=g("label_atom_id").strip('"'),
                            element=g("type_symbol", ""),
                            resname=g("auth_comp_id") or g("label_comp_id"),
                            chain=(g("auth_asym_id") or g("label_asym_id") or "A"),
                            resnum=resnum,
                            icode=(g("pdbx_PDB_ins_code", " ") or " ")[0],
                            x=x, y=y, z=z,
                            occupancy=float(occ) if occ else 1.0,
                            bfactor=float(bf) if bf else 0.0,
                            hetatm=(g("group_PDB") == "HETATM"),
                            altloc=alt,
                            model=mdl_i,
                        )
                    )
                i = j
                continue
            i = j
            continue
        i += 1
    return atoms


def _split_cif_row(s: str) -> List[str]:
    out: List[str] = []
    buf = ""
    quote: Optional[str] = None
    for ch in s:
        if quote:
            if ch == quote:
                quote = None
            else:
                buf += ch
            continue
        if ch in ("'", '"'):
            quote = ch
            continue
        if ch.isspace():
            if buf:
                out.append(buf)
                buf = ""
            continue
        buf += ch
    if buf:
        out.append(buf)
    return out


# --------------------------------------------------------------------------------------
# geometry helpers
# --------------------------------------------------------------------------------------


def _sphere_points(n: int) -> np.ndarray:
    """Golden-spiral points on the unit sphere."""
    k = np.arange(n, dtype=float) + 0.5
    phi = np.arccos(1.0 - 2.0 * k / n)
    theta = math.pi * (1.0 + 5.0 ** 0.5) * k
    return np.stack(
        [np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)], axis=1
    )


def _dihedral(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
    b0, b1, b2 = p0 - p1, p2 - p1, p3 - p2
    n1 = np.cross(b0, b1)
    n2 = np.cross(b1, b2)
    m = np.cross(n1, b1 / (np.linalg.norm(b1) + 1e-12))
    x = float(np.dot(n1, n2))
    y = float(np.dot(m, n2))
    return float(math.degrees(math.atan2(y, x)))


# --------------------------------------------------------------------------------------
# Structure
# --------------------------------------------------------------------------------------


class Structure:
    """A parsed structure with derived per-residue biophysical features."""

    def __init__(self, atoms: Sequence[Atom], name: str = "structure", source: str = ""):
        self.name = name
        self.source = source
        self.atoms: List[Atom] = list(atoms)
        self._residues: List[Residue] = []
        self._hetero: List[Residue] = []
        self._build_residues()
        self._sasa: Optional[Dict[Tuple[str, int, str], float]] = None
        self._ss: Optional[Dict[Tuple[str, int, str], str]] = None

    # -------------------------------------------------------------- construction
    def _build_residues(self) -> None:
        buckets: Dict[Tuple[str, int, str, str], Residue] = {}
        order: List[Tuple[str, int, str, str]] = []
        for a in self.atoms:
            key = (a.chain, a.resnum, a.icode, a.resname)
            if key not in buckets:
                buckets[key] = Residue(a.chain, a.resnum, a.icode, a.resname)
                order.append(key)
            buckets[key].atoms.append(a)
        for key in order:
            res = buckets[key]
            if res.is_amino_acid and not all(at.hetatm for at in res.atoms):
                self._residues.append(res)
            elif res.resname.upper() in AA3_TO_1 and res.atom("CA") is not None:
                # MSE and friends arrive as HETATM but are part of the chain
                self._residues.append(res)
            else:
                self._hetero.append(res)

    # ------------------------------------------------------------------ accessors
    def __len__(self) -> int:
        return len(self._residues)

    def __repr__(self) -> str:  # pragma: no cover
        return (
            f"Structure({self.name}, {len(self._residues)} residues, "
            f"chains={','.join(self.chains)}, {len(self._hetero)} hetero groups)"
        )

    @property
    def residues(self) -> List[Residue]:
        return self._residues

    @property
    def chains(self) -> List[str]:
        seen: List[str] = []
        for r in self._residues:
            if r.chain not in seen:
                seen.append(r.chain)
        return seen

    def chain_residues(self, chain: str) -> List[Residue]:
        return [r for r in self._residues if r.chain == chain]

    def sequence(self, chain: Optional[str] = None) -> str:
        res = self.chain_residues(chain) if chain else self._residues
        return "".join(r.aa for r in res)

    def ligands(self, include_ions: bool = True, include_cryo: bool = False) -> List[Residue]:
        out = []
        for r in self._hetero:
            nm = r.resname.upper()
            if nm in _WATER:
                continue
            if nm in _IONS and not include_ions:
                continue
            if nm in _CRYO and not include_cryo and nm not in _IONS:
                continue
            out.append(r)
        return out

    @property
    def is_predicted_model(self) -> bool:
        """AlphaFold/ESMFold models store pLDDT in the B-factor column (0-100, mean > 1)."""
        bfs = np.array([a.bfactor for a in self.atoms if not a.hetatm], dtype=float)
        if bfs.size == 0:
            return False
        return bool(bfs.min() >= 0.0 and bfs.max() <= 100.0 and np.median(bfs) > 25.0
                    and len(self.ligands()) == 0)

    # ----------------------------------------------------------------------- SASA
    def sasa(self, n_points: int = 100, probe: float = 1.4,
             include_hetero: bool = False) -> Dict[Tuple[str, int, str], float]:
        """Per-residue solvent-accessible surface area (Shrake--Rupley), A^2."""
        if self._sasa is not None:
            return self._sasa
        from scipy.spatial import cKDTree

        pool = [a for a in self.atoms if include_hetero or not a.hetatm or
                a.resname.upper() in AA3_TO_1]
        pool = [a for a in pool if a.element.strip().upper() != "H" and not a.name.startswith("H")]
        if not pool:
            self._sasa = {}
            return self._sasa
        coords = np.array([[a.x, a.y, a.z] for a in pool], dtype=float)
        radii = np.array([a.radius for a in pool], dtype=float) + probe
        tree = cKDTree(coords)
        pts = _sphere_points(n_points)
        max_r = float(radii.max())

        per_atom = np.zeros(len(pool), dtype=float)
        for i in range(len(pool)):
            ri = radii[i]
            cand = tree.query_ball_point(coords[i], ri + max_r)
            cand = [j for j in cand if j != i]
            if cand:
                nb = coords[cand]
                nbr = radii[cand]
                test = coords[i] + pts * ri
                d2 = ((test[:, None, :] - nb[None, :, :]) ** 2).sum(axis=2)
                buried = (d2 < (nbr[None, :] ** 2)).any(axis=1)
                frac = 1.0 - buried.mean()
            else:
                frac = 1.0
            per_atom[i] = 4.0 * math.pi * ri * ri * frac

        out: Dict[Tuple[str, int, str], float] = {}
        for a, s in zip(pool, per_atom):
            key = (a.chain, a.resnum, a.icode)
            out[key] = out.get(key, 0.0) + float(s)
        self._sasa = out
        return out

    # ------------------------------------------------------- secondary structure
    def secondary_structure(self) -> Dict[Tuple[str, int, str], str]:
        """DSSP-like assignment from Kabsch--Sander backbone hydrogen bonds.

        Returns one of ``H`` (alpha-helix), ``G`` (3-10), ``I`` (pi), ``E``
        (beta-strand/bridge), ``T`` (hydrogen-bonded turn) or ``C`` (coil).
        """
        if self._ss is not None:
            return self._ss
        assign: Dict[Tuple[str, int, str], str] = {r.key: "C" for r in self._residues}
        for chain in self.chains:
            res = [r for r in self.chain_residues(chain)]
            n = len(res)
            if n < 4:
                continue
            nan3 = np.full(3, np.nan)

            def coords_of(name: str) -> np.ndarray:
                return np.array(
                    [(r.atom(name).coord if r.atom(name) is not None else nan3) for r in res],
                    dtype=float,
                )

            Nc, Cc, Oc = coords_of("N"), coords_of("C"), coords_of("O")
            # amide hydrogen: N-H antiparallel to the preceding C=O (DSSP's placement)
            Hc = np.full((n, 3), np.nan)
            v = Cc[:-1] - Oc[:-1]
            nv = np.linalg.norm(v, axis=1, keepdims=True)
            with np.errstate(invalid="ignore", divide="ignore"):
                Hc[1:] = Nc[1:] + v / np.where(nv < 1e-6, np.nan, nv)
            for i, r in enumerate(res):
                if r.resname.upper() == "PRO":
                    Hc[i] = np.nan  # proline has no amide proton

            def pdist(a: np.ndarray, b: np.ndarray) -> np.ndarray:
                """pdist[i, j] = |a_i - b_j|"""
                return np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)

            with np.errstate(invalid="ignore", divide="ignore"):
                rON = pdist(Nc, Oc)      # donor N (i) to acceptor O (j)
                rCH = pdist(Hc, Cc)      # donor H (i) to acceptor C (j)
                rOH = pdist(Hc, Oc)
                rCN = pdist(Nc, Cc)
                energy = 27.888 * (1.0 / rON + 1.0 / rCH - 1.0 / rOH - 1.0 / rCN)
            idx = np.arange(n)
            too_close = np.abs(idx[:, None] - idx[None, :]) < 2
            bad = ~np.isfinite(energy) | too_close
            bad |= np.minimum.reduce([rON, rCH, rOH, rCN]) < 0.5
            HB = np.where(bad, False, energy < -0.5)

            def hbond(donor: int, acceptor: int) -> bool:
                """N-H of ``donor`` donates to C=O of ``acceptor``."""
                if not (0 <= donor < n and 0 <= acceptor < n):
                    return False
                return bool(HB[donor, acceptor])

            # DSSP n-turn(i): C=O of i to N-H of i+n  ->  hbond(donor=i+n, acceptor=i)
            def nturn(i: int, k: int) -> bool:
                return hbond(i + k, i)

            # helices
            for i in range(n):
                if nturn(i, 4) and nturn(i + 1, 4):
                    for j in range(i + 1, min(i + 5, n)):
                        assign[res[j].key] = "H"
            for i in range(n):
                if assign[res[i].key] != "C":
                    continue
                if nturn(i, 3) and nturn(i + 1, 3):
                    for j in range(i + 1, min(i + 4, n)):
                        if assign[res[j].key] == "C":
                            assign[res[j].key] = "G"
                if nturn(i, 5) and nturn(i + 1, 5):
                    for j in range(i + 1, min(i + 6, n)):
                        if assign[res[j].key] == "C":
                            assign[res[j].key] = "I"
            # bridges -> strands (vectorised over all residue pairs)
            HBp = np.zeros((n + 2, n + 2), dtype=bool)
            HBp[1:-1, 1:-1] = HB
            I, J = np.meshgrid(idx, idx, indexing="ij")
            anti = (HBp[J + 1, I + 1] & HBp[I + 1, J + 1]) | (HBp[J + 2, I] & HBp[I + 2, J])
            para = (HBp[J + 1, I] & HBp[I + 2, J + 1]) | (HBp[I + 1, J] & HBp[J + 2, I + 1])
            bridge = (anti | para) & (np.abs(I - J) >= 3)
            in_bridge = bridge.any(axis=1)
            for k in np.nonzero(in_bridge)[0]:
                if assign[res[k].key] in ("C", "T"):
                    assign[res[k].key] = "E"
            # remaining hydrogen-bonded turns
            for i in range(n):
                if assign[res[i].key] == "C" and any(nturn(i - k, k) for k in (3, 4, 5)):
                    assign[res[i].key] = "T"
        self._ss = assign
        return assign

    # ------------------------------------------------------------------- features
    def residue_table(
        self,
        sasa_points: int = 100,
        contact_radius: float = 10.0,
        ligand_include_ions: bool = True,
        ligand_include_cryo: bool = False,
    ) -> pd.DataFrame:
        """Per-residue biophysical feature table for every residue in the structure."""
        from scipy.spatial import cKDTree

        res = self._residues
        if not res:
            return pd.DataFrame()
        sasa = self.sasa(n_points=sasa_points)
        ss = self.secondary_structure()

        rep = np.array([r.representative() for r in res], dtype=float)
        tree = cKDTree(rep)
        neigh_counts = np.array(
            [len(tree.query_ball_point(rep[i], contact_radius)) - 1 for i in range(len(res))],
            dtype=float,
        )
        # weighted contact number: sum of 1/d^2 over all other representative atoms
        wcn = np.zeros(len(res))
        for i in range(len(res)):
            d = np.linalg.norm(rep - rep[i], axis=1)
            d[i] = np.inf
            wcn[i] = float(np.sum(1.0 / np.clip(d, 1.0, None) ** 2))

        # ligand distances (all heavy atoms of each ligand vs all heavy atoms of the residue)
        ligs = self.ligands(include_ions=ligand_include_ions, include_cryo=ligand_include_cryo)
        lig_coords = []
        lig_names = []
        for lg in ligs:
            for a in lg.atoms:
                if a.element.strip().upper() == "H":
                    continue
                lig_coords.append([a.x, a.y, a.z])
                lig_names.append(f"{lg.resname}:{lg.chain}{lg.resnum}")
        lig_coords_arr = np.array(lig_coords, dtype=float) if lig_coords else None

        # per-chain atom clouds for interface distances
        chain_atoms: Dict[str, np.ndarray] = {}
        for ch in self.chains:
            pts = [
                [a.x, a.y, a.z]
                for r in self.chain_residues(ch)
                for a in r.atoms
                if a.element.strip().upper() != "H"
            ]
            if pts:
                chain_atoms[ch] = np.array(pts, dtype=float)

        # disulfides
        sg = [(i, r.atom("SG")) for i, r in enumerate(res) if r.aa == "C" and r.atom("SG")]
        disulf = set()
        for ai in range(len(sg)):
            for bj in range(ai + 1, len(sg)):
                if np.linalg.norm(sg[ai][1].coord - sg[bj][1].coord) < 2.5:
                    disulf.add(sg[ai][0])
                    disulf.add(sg[bj][0])

        rows: List[Dict[str, object]] = []
        # phi/psi need chain-local neighbours
        chain_index: Dict[str, List[int]] = {}
        for i, r in enumerate(res):
            chain_index.setdefault(r.chain, []).append(i)

        for ch, idxs in chain_index.items():
            for k, i in enumerate(idxs):
                r = res[i]
                phi = psi = np.nan
                try:
                    if k > 0:
                        prev = res[idxs[k - 1]]
                        if prev.resnum == r.resnum - 1 and all(
                            x is not None for x in (prev.atom("C"), r.atom("N"), r.atom("CA"), r.atom("C"))
                        ):
                            phi = _dihedral(prev.atom("C").coord, r.atom("N").coord,
                                            r.atom("CA").coord, r.atom("C").coord)
                    if k < len(idxs) - 1:
                        nxt = res[idxs[k + 1]]
                        if nxt.resnum == r.resnum + 1 and all(
                            x is not None for x in (r.atom("N"), r.atom("CA"), r.atom("C"), nxt.atom("N"))
                        ):
                            psi = _dihedral(r.atom("N").coord, r.atom("CA").coord,
                                            r.atom("C").coord, nxt.atom("N").coord)
                except Exception:
                    pass

                heavy = np.array(
                    [[a.x, a.y, a.z] for a in r.atoms if a.element.strip().upper() != "H"],
                    dtype=float,
                )
                if heavy.size == 0:
                    heavy = r.center().reshape(1, 3)

                d_lig = np.nan
                nearest_lig = ""
                if lig_coords_arr is not None:
                    dd = np.linalg.norm(lig_coords_arr[None, :, :] - heavy[:, None, :], axis=2)
                    jmin = int(np.argmin(dd.min(axis=0)))
                    d_lig = float(dd.min())
                    nearest_lig = lig_names[jmin]

                d_iface = np.nan
                iface_chain = ""
                for och, cloud in chain_atoms.items():
                    if och == r.chain:
                        continue
                    dd = float(np.min(np.linalg.norm(cloud[None, :, :] - heavy[:, None, :], axis=2)))
                    if np.isnan(d_iface) or dd < d_iface:
                        d_iface = dd
                        iface_chain = och

                area = float(sasa.get(r.key, np.nan))
                rsa = area / MAX_ACC.get(r.aa, 200.0) if not math.isnan(area) else np.nan
                ss_code = ss.get(r.key, "C")
                bfs = [a.bfactor for a in r.atoms if a.element.strip().upper() != "H"]
                rows.append(
                    {
                        "chain": r.chain,
                        "resnum": r.resnum,
                        "icode": r.icode.strip(),
                        "struct_label": r.label,
                        "aa_struct": r.aa,
                        "resname": r.resname,
                        "sasa": round(area, 2) if not math.isnan(area) else np.nan,
                        "rsa": round(float(rsa), 4) if rsa == rsa else np.nan,
                        "ss": ss_code,
                        "ss3": {"H": "H", "G": "H", "I": "H", "E": "E", "B": "E"}.get(ss_code, "C"),
                        "phi": round(phi, 1) if phi == phi else np.nan,
                        "psi": round(psi, 1) if psi == psi else np.nan,
                        "contact_number": float(neigh_counts[i]),
                        "wcn": round(float(wcn[i]), 4),
                        "bfactor": round(float(np.mean(bfs)), 2) if bfs else np.nan,
                        "dist_ligand": round(d_lig, 2) if d_lig == d_lig else np.nan,
                        "nearest_ligand": nearest_lig,
                        "dist_interface": round(d_iface, 2) if d_iface == d_iface else np.nan,
                        "interface_chain": iface_chain,
                        "in_disulfide": i in disulf,
                        "x": round(float(rep[i][0]), 3),
                        "y": round(float(rep[i][1]), 3),
                        "z": round(float(rep[i][2]), 3),
                    }
                )

        df = pd.DataFrame(rows)
        if df.empty:
            return df
        # burial classes and approximate residue depth
        df["rsa_class"] = pd.cut(
            df["rsa"].fillna(0.5),
            bins=[-0.01, 0.05, 0.25, 1.01],
            labels=["core", "boundary", "surface"],
        ).astype(str)
        surf = df[df["rsa"].fillna(0) > 0.30][["x", "y", "z"]].to_numpy()
        if len(surf) >= 3:
            pts = df[["x", "y", "z"]].to_numpy()
            d = np.linalg.norm(pts[:, None, :] - surf[None, :, :], axis=2)
            df["depth"] = np.round(d.min(axis=1), 2)
        else:
            df["depth"] = np.nan
        if self.is_predicted_model:
            df["plddt"] = df["bfactor"]
        else:
            df["plddt"] = np.nan
        df["is_ligand_contact"] = df["dist_ligand"] <= 4.5
        df["is_interface"] = df["dist_interface"] <= 5.0
        return df

    # --------------------------------------------------------- 3D neighbourhoods
    def neighbor_pairs(
        self, radius: float = 8.0, chain: Optional[str] = None
    ) -> List[Tuple[Tuple[str, int, str], Tuple[str, int, str], float]]:
        """All residue pairs whose representative atoms are within ``radius`` A."""
        from scipy.spatial import cKDTree

        res = self.chain_residues(chain) if chain else self._residues
        if len(res) < 2:
            return []
        rep = np.array([r.representative() for r in res], dtype=float)
        tree = cKDTree(rep)
        out = []
        for i, j in tree.query_pairs(radius):
            d = float(np.linalg.norm(rep[i] - rep[j]))
            out.append((res[i].key, res[j].key, round(d, 3)))
        return out

    def distance_matrix(self, chain: Optional[str] = None) -> Tuple[List[Residue], np.ndarray]:
        res = self.chain_residues(chain) if chain else self._residues
        rep = np.array([r.representative() for r in res], dtype=float)
        d = np.linalg.norm(rep[:, None, :] - rep[None, :, :], axis=2)
        return res, d

    def to_pdb_string(self, max_atoms: int = 200_000) -> str:
        """Serialise back to PDB text (used to embed the structure in the HTML report)."""
        lines = []
        for i, a in enumerate(self.atoms[:max_atoms], start=1):
            rec = "HETATM" if a.hetatm else "ATOM  "
            name = a.name if len(a.name) >= 4 else f" {a.name:<3}"
            lines.append(
                f"{rec}{i:5d} {name:<4}{'':1}{a.resname:>3} {a.chain[:1]}"
                f"{a.resnum:4d}{a.icode:1}   {a.x:8.3f}{a.y:8.3f}{a.z:8.3f}"
                f"{a.occupancy:6.2f}{a.bfactor:6.2f}          {a.element:>2}"
            )
        lines.append("END")
        return "\n".join(lines)


def load_structure(path: str, model: int = 1, name: Optional[str] = None) -> Structure:
    """Load a PDB or mmCIF file (optionally gzipped)."""
    p = str(path)
    low = p.lower()
    if low.endswith(".gz"):
        low = low[:-3]
    if low.endswith((".cif", ".mmcif")):
        atoms = _parse_cif(p, model=model)
    elif low.endswith((".pdb", ".ent", ".pdb1", ".brk")):
        atoms = _parse_pdb(p, model=model)
    else:
        atoms = _parse_pdb(p, model=model) or _parse_cif(p, model=model)
    if not atoms:
        raise ValueError(f"no ATOM/HETATM records parsed from {path}")
    return Structure(atoms, name=name or os.path.basename(p), source=p)


# --------------------------------------------------------------------------------------
# structure numbering  <->  transcript protein numbering
# --------------------------------------------------------------------------------------


@dataclass
class StructureAlignment:
    """Mapping from structure residues to transcript protein positions."""

    offset: int
    identity: float
    n_matched: int
    n_structure: int
    chain: Optional[str]
    mapping: Dict[Tuple[str, int, str], int] = field(default_factory=dict)

    @property
    def is_trustworthy(self) -> bool:
        return self.identity >= 0.8 and self.n_matched >= 10


def align_structure_to_protein(
    structure: Structure,
    protein_seq: str,
    chain: Optional[str] = None,
    max_offset: int = 2000,
) -> StructureAlignment:
    """Find the residue-numbering offset that best maps a structure onto ``protein_seq``.

    PDB author numbering and AlphaFold models usually already agree with UniProt
    numbering, so offset 0 is tested first; otherwise the best constant shift is
    searched. The returned ``identity`` should be checked before trusting features.
    """
    res = structure.chain_residues(chain) if chain else structure.residues
    res = [r for r in res if r.aa != "X"]
    if not res or not protein_seq:
        return StructureAlignment(0, 0.0, 0, len(res), chain, {})

    L = len(protein_seq)

    def score(off: int) -> Tuple[int, int]:
        matched = 0
        total = 0
        for r in res:
            p = r.resnum + off
            if 1 <= p <= L:
                total += 1
                if protein_seq[p - 1] == r.aa:
                    matched += 1
        return matched, total

    best_off = 0
    best_matched, best_total = score(0)
    # candidate offsets: 0, then those implied by aligning the structure sequence
    cands = {0}
    seq = "".join(r.aa for r in res)
    idx = protein_seq.find(seq[: min(30, len(seq))])
    if idx >= 0:
        cands.add(idx + 1 - res[0].resnum)
    lo = -min(max_offset, res[0].resnum + L)
    hi = min(max_offset, L)
    cands.update(range(lo, hi + 1))
    for off in cands:
        m, t = score(off)
        if t >= 5 and (m > best_matched or (m == best_matched and abs(off) < abs(best_off))):
            best_off, best_matched, best_total = off, m, t

    mapping = {}
    for r in res:
        p = r.resnum + best_off
        if 1 <= p <= L:
            mapping[r.key] = p
    identity = best_matched / best_total if best_total else 0.0
    if identity < 0.8:
        warnings.warn(
            f"structure {structure.name} aligns to the transcript protein with only "
            f"{identity:.0%} identity ({best_matched}/{best_total}); structural features "
            "may be mis-assigned. Check that the structure matches this isoform.",
            stacklevel=2,
        )
    return StructureAlignment(
        offset=best_off,
        identity=round(identity, 4),
        n_matched=best_matched,
        n_structure=len(res),
        chain=chain,
        mapping=mapping,
    )
