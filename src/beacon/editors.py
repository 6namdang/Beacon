"""Base-editor definitions: editing chemistry, activity window and PAM requirement.

Positions are 1-based along the protospacer, 5'->3' on the strand the sgRNA targets
(position 20 is adjacent to the PAM for a canonical 20-nt SpCas9 spacer).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Tuple

__all__ = ["BaseEditor", "EDITORS", "get_editor", "editor_from_spec", "pam_regex", "pam_matches"]

_IUPAC = {
    "A": "A", "C": "C", "G": "G", "T": "T", "U": "T",
    "R": "[AG]", "Y": "[CT]", "S": "[GC]", "W": "[AT]", "K": "[GT]", "M": "[AC]",
    "B": "[CGT]", "D": "[AGT]", "H": "[ACT]", "V": "[ACG]", "N": "[ACGT]",
}


def pam_regex(pam: str) -> re.Pattern:
    """Compile an IUPAC PAM string (e.g. ``NGG``, ``NRN``) into a regex."""
    return re.compile("^" + "".join(_IUPAC.get(c.upper(), "[ACGT]") for c in pam) + "$")


def pam_matches(pam_spec: str, observed: str) -> bool:
    if not pam_spec or not observed:
        return True
    if len(observed) != len(pam_spec):
        return False
    return bool(pam_regex(pam_spec).match(observed.upper()))


@dataclass(frozen=True)
class BaseEditor:
    """A base editor's editing chemistry and activity profile.

    Attributes
    ----------
    base_from, base_to
        Edited base and its product, written on the **protospacer strand**.
    window
        Inclusive 1-based protospacer positions with appreciable activity.
    peak
        Sub-window of maximal activity, used to build the position weight profile.
    pam
        IUPAC PAM requirement, checked when the library provides PAM sequence.
    protospacer_len
        Expected spacer length; used to sanity-check library input.
    is_transition
        ``True`` for A>G / C>T chemistries (the transitions BE tiling relies on).
    """

    name: str
    base_from: str
    base_to: str
    window: Tuple[int, int]
    peak: Optional[Tuple[int, int]] = None
    pam: str = "NGG"
    protospacer_len: int = 20
    aliases: Tuple[str, ...] = ()
    notes: str = ""
    weights: Optional[Dict[int, float]] = field(default=None, compare=False)

    # ------------------------------------------------------------------ helpers
    @property
    def kind(self) -> str:
        if (self.base_from, self.base_to) == ("A", "G"):
            return "ABE"
        if (self.base_from, self.base_to) == ("C", "T"):
            return "CBE"
        return f"{self.base_from}>{self.base_to}"

    @property
    def is_transition(self) -> bool:
        return (self.base_from, self.base_to) in (("A", "G"), ("C", "T"), ("G", "A"), ("T", "C"))

    @property
    def window_positions(self) -> List[int]:
        return list(range(self.window[0], self.window[1] + 1))

    def position_weight(self, pos: int) -> float:
        """Relative editing efficiency prior at protospacer position ``pos`` (0-1).

        A smooth bell over the activity window, flat across ``peak``. These are
        *priors* for weighting guides, not calibrated efficiencies -- supply
        measured per-position efficiencies via ``weights`` when available.
        """
        if self.weights:
            return float(self.weights.get(pos, 0.0))
        lo, hi = self.window
        if pos < lo or pos > hi:
            return 0.0
        plo, phi = self.peak if self.peak else (lo, hi)
        if plo <= pos <= phi:
            return 1.0
        if pos < plo:
            d = plo - pos
            span = max(1, plo - lo)
        else:
            d = pos - phi
            span = max(1, hi - phi)
        return float(math.exp(-0.5 * (d / max(0.75, span / 1.5)) ** 2))

    def editable_positions(self, protospacer: str) -> List[int]:
        """1-based protospacer positions carrying the editable base within the window."""
        seq = protospacer.upper().replace("U", "T")
        return [
            p for p in self.window_positions
            if 1 <= p <= len(seq) and seq[p - 1] == self.base_from
        ]

    def as_dict(self) -> Dict[str, object]:
        return {
            "editor": self.name,
            "kind": self.kind,
            "base_from": self.base_from,
            "base_to": self.base_to,
            "window": f"{self.window[0]}-{self.window[1]}",
            "pam": self.pam,
            "notes": self.notes,
        }


def _E(*args, **kwargs) -> BaseEditor:
    return BaseEditor(*args, **kwargs)


#: Built-in editor registry. Windows follow the ranges most commonly reported for
#: each editor on canonical 20-nt NGG spacers; override per experiment if your
#: amplicon data say otherwise.
EDITORS: Dict[str, BaseEditor] = {
    e.name.lower(): e
    for e in [
        _E("ABE7.10", "A", "G", (4, 7), peak=(5, 6), aliases=("abe",),
           notes="First-generation adenine base editor; narrow window."),
        _E("ABEmax", "A", "G", (4, 8), peak=(5, 7),
           notes="Codon/NLS-optimised ABE7.10."),
        _E("ABE8e", "A", "G", (3, 9), peak=(4, 8), aliases=("abe8", "abe8e-v106"),
           notes="High-activity TadA-8e ABE; broader window, more bystander editing."),
        _E("ABE8.20", "A", "G", (3, 9), peak=(4, 8),
           notes="Evolved ABE with ABE8e-like window."),
        _E("BE3", "C", "T", (4, 8), peak=(5, 7),
           notes="First-generation cytosine base editor."),
        _E("BE4max", "C", "T", (4, 8), peak=(5, 7), aliases=("be4", "cbe"),
           notes="Codon-optimised BE4 with two UGI copies."),
        _E("AncBE4max", "C", "T", (4, 8), peak=(5, 7),
           notes="Ancestral APOBEC1 BE4max; reduced RNA off-target."),
        _E("evoAPOBEC1-BE4max", "C", "T", (2, 10), peak=(4, 8), aliases=("evobe4max",),
           notes="Evolved APOBEC1; wide window, strong bystander editing."),
        _E("A3A-BE3", "C", "T", (2, 13), peak=(4, 8), aliases=("a3a",),
           notes="APOBEC3A deaminase; very wide window, GpC-tolerant."),
        _E("Target-AID", "C", "T", (2, 5), peak=(3, 4), aliases=("targetaid", "pmcda1"),
           notes="PmCDA1 deaminase; window shifted 5'."),
        _E("CGBE1", "C", "G", (5, 7), peak=(5, 7),
           notes="C>G transversion editor (not a transition); UNG-dependent."),
        _E("ABE8e-SpRY", "A", "G", (3, 9), peak=(4, 8), pam="NRN",
           notes="Near-PAMless SpRY variant; NRN > NYN activity."),
        _E("BE4max-SpRY", "C", "T", (4, 8), peak=(5, 7), pam="NRN",
           notes="Near-PAMless SpRY CBE."),
        _E("ABE8e-NG", "A", "G", (3, 9), peak=(4, 8), pam="NG",
           notes="SpCas9-NG ABE; relaxed NG PAM."),
    ]
}
# register aliases
for _e in list(EDITORS.values()):
    for _a in _e.aliases:
        EDITORS.setdefault(_a.lower(), _e)


_SPEC = re.compile(
    r"^(?P<name>[\w.\-+]+)?:?(?P<frm>[ACGT])>(?P<to>[ACGT]):(?P<lo>\d+)-(?P<hi>\d+)(?::(?P<pam>[A-Za-z]+))?$"
)


def editor_from_spec(spec: str) -> BaseEditor:
    """Build a custom editor from a compact spec, e.g. ``"myABE:A>G:4-8:NGG"``."""
    m = _SPEC.match(spec.strip())
    if not m:
        raise ValueError(
            f"cannot parse editor spec {spec!r}; expected '[name:]A>G:4-8[:NGG]'"
        )
    lo, hi = int(m.group("lo")), int(m.group("hi"))
    if lo > hi:
        raise ValueError(f"editor spec window {lo}-{hi} is inverted")
    return BaseEditor(
        name=m.group("name") or f"{m.group('frm')}to{m.group('to')}_{lo}_{hi}",
        base_from=m.group("frm").upper(),
        base_to=m.group("to").upper(),
        window=(lo, hi),
        peak=(lo, hi),
        pam=(m.group("pam") or "NGG").upper(),
        notes="user-defined",
    )


def get_editor(name_or_spec: str) -> BaseEditor:
    """Look an editor up by name/alias, or parse it as a custom spec."""
    key = name_or_spec.strip().lower()
    if key in EDITORS:
        return EDITORS[key]
    if ">" in name_or_spec:
        return editor_from_spec(name_or_spec)
    raise KeyError(
        f"unknown editor {name_or_spec!r}. Known: "
        + ", ".join(sorted({e.name for e in EDITORS.values()}))
        + " -- or pass a spec like 'A>G:4-8:NGG'."
    )


def resolve_editors(names: Iterable[str]) -> List[BaseEditor]:
    return [get_editor(n) for n in names]
