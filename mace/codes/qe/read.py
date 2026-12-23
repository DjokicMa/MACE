"""The pw.x input reader and output reader (contracts/QE.md Q4, Q11; PQ-C brief §1.3-§1.8).

Input side: ``parse_input`` reads a pw.x input MACE never wrote (ruling B13 "b"): the namelists, every card,
every ``ibrav`` (INPUT_PW.def 7.4.1 ``:586-692``), every ``CELL_PARAMETERS``/``ATOMIC_POSITIONS`` unit and
every ``K_POINTS`` form, with INPUT_PW's coordinate algebra (a small evaluator, never ``eval``). It never
raises on content: a problem is ``QEInput.refusal`` (one ``lint_reason`` line); features MACE does not check
are listed verbatim in ``unvalidated_features`` (QE_PARITY §5 Q6: "run as written ... list the features").

Output side: the copied-back ``<name>.xml`` is authoritative (Hartree atomic units); the stdout ``<name>.pwo``
gives counts, classes, ``JOB DONE.`` and the last geometry of an unfinished run; the sibling ``.pwi`` gives
the intent, the periodicity and ``unvalidated_features``. Units are converted here and only here (CORE U2).
Stdlib, ``mace.core`` and ``mace.constants`` at import (CODES L6); spglib only inside ``extract``.
"""
import dataclasses
import json
import math
import os
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

from mace.codes.qe import classify as _classify
from mace.codes.qe.classify import HA_PER_BOHR3_TO_GPA, read_text
from mace.constants import AVOGADRO_PER_MOL, BOHR_TO_ANGSTROM, HARTREE_TO_EV
from mace.core.identity import freeze
from mace.core.intent import Intent
from mace.core.kmesh import KMesh
from mace.core.methods import MethodDescriptor
from mace.core.run import FermiLevel, Outcome, RunFacts
from mace.core.structure import Structure
from mace.core.units import RY_TO_EV

__all__ = ["QEInput", "KPoints", "QEInputError", "parse_input", "parse_card_header", "evaluate", "input_structure",
           "xml_source_path", "dispersion_of", "kmesh_of", "intent_from_input", "detect_version", "facts",
           "final_structure", "fermi", "extract", "symmetry_count", "HA_PER_BOHR3_TO_GPA"]

ELEMENTS = (
    "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne", "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar", "K", "Ca",
    "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ga", "Ge", "As", "Se", "Br", "Kr", "Rb", "Sr", "Y",
    "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn", "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce",
    "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir",
    "Pt", "Au", "Hg", "Tl", "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th", "Pa", "U", "Np", "Pu", "Am", "Cm",
    "Bk", "Cf", "Es", "Fm", "Md", "No", "Lr", "Rf", "Db", "Sg", "Bh", "Hs", "Mt", "Ds", "Rg", "Cn", "Nh", "Fl", "Mc",
    "Lv", "Ts", "Og")
_Z = {s: i + 1 for i, s in enumerate(ELEMENTS)}

CARD_NAMES = ("ATOMIC_SPECIES", "ATOMIC_POSITIONS", "K_POINTS", "ADDITIONAL_K_POINTS", "CELL_PARAMETERS",
              "REF_CELL_PARAMETERS", "CONSTRAINTS", "OCCUPATIONS", "ATOMIC_VELOCITIES", "ATOMIC_FORCES",
              "SOLVENTS", "HUBBARD")
IBRAV_VALUES = (0, 1, 2, 3, -3, 4, 5, -5, 6, 7, 8, 9, -9, 91, 10, 11, 12, -12, 13, -13, 14)
KPOINT_KINDS = ("automatic", "gamma", "tpiba", "crystal", "tpiba_b", "crystal_b", "tpiba_c", "crystal_c")
# QE_PARITY §1.3 "Dispersion"; INPUT_PW:1789-1830 vdw_corr
D3_SPELLINGS = ("grimme-d3", "Grimme-D3", "DFT-D3", "dft-d3")
#: the other vdw_corr values and aliases of the names MACE offers (PQ-B2c; INPUT_PW.def@qe-7.4.1 :1800, :1813,
#: :1821, exactly as listed there) -> the MACE dispersion name; XDM (:1828) is not offered and stays recorded
VDW_SPELLINGS = {"grimme-d2": "D2", "Grimme-D2": "D2", "DFT-D": "D2", "dft-d": "D2",
                 "TS": "TS", "ts": "TS", "ts-vdw": "TS", "ts-vdW": "TS", "tkatchenko-scheffler": "TS",
                 "MBD": "MBD", "mbd": "MBD", "many-body-dispersion": "MBD", "mbd_vdw": "MBD"}
# the short names pw.x 7.4.1 reads as a broken functional (PQ_H0 §8, §13 item 4; contracts/QE.md Q8 E3)
BROKEN_SHORT_NAMES = ("HSESOL", "PBESOL0")
# INPUT_PW.def :396-531, :779, :1203, :1501, :1590, :1597, :1744 and the cards :4010-4307 (brief §1.3)
_RECORDED_TRUE = ("noncolin", "lspinorb", "tefield", "dipfield", "lelfield", "lberry", "lorbm", "gate", "lfcp",
                  "trism", "lgcscf", "london", "xdm")
_RECORDED_CARDS = ("HUBBARD", "CONSTRAINTS", "OCCUPATIONS", "ATOMIC_FORCES", "SOLVENTS", "ADDITIONAL_K_POINTS")
_MP = ("makov-payne", "m-p", "mp")
_MT = ("mt", "m-t", "martyna-tuckerman")
#: pw.x's Makov-Payne total (Modules/makov_payne.f90:215, :226@qe-7.4.1), in Ry or, with output_in_hartree, in Ha
_MP_TOTAL_RE = re.compile(r"^!\s+Total\+Makov-Payne energy\s+=\s+(-?\d+\.\d+)\s+(Ry|Ha)\b", re.M)
#: a 0D Makov-Payne run stores pw.x's corrected total (an isolated molecule or ion in a cubic box: no screening is
#: missing); {e} the uncorrected total in Ha
NOTE_MP_0D = "the total energy is pw.x's Total+Makov-Payne energy; the uncorrected total is {e} Ha"
#: pw.x's Makov-Payne block, the Madelung line to the corrected total (Modules/makov_payne.f90:201-227@qe-7.4.1): on a
#: 3D cell its lines go to the notes ("i htink a is best?", Marcus Djokic, 2026-11-14: kept as notes, the uncorrected
#: total stored)
_MP_BLOCK_RE = re.compile(r"^[ \t]*Makov-Payne correction with Madelung constant.*?"
                          r"^!\s+Total\+Makov-Payne energy[^\n]*", re.M | re.S)
_PERIODICITY_PBC = {3: (True, True, True), 2: (True, True, False), 1: (True, False, False), 0: (False, False, False)}


class QEInputError(ValueError):
    """A pw.x input MACE cannot turn into a structure; the message is ``QEInput.refusal``."""


class _Refusal(Exception):
    pass


@dataclasses.dataclass(frozen=True)
class KPoints:
    """The ``K_POINTS`` card: ``kind`` in KPOINT_KINDS; ``grid``/``shift`` for automatic and gamma;
    ``points`` ``(x, y, z, w)`` for the listed forms, as read (INPUT_PW:3781-3791)."""
    kind: str
    grid: Optional[Tuple[int, int, int]] = None
    shift: Optional[Tuple[int, int, int]] = None
    points: Tuple[Tuple[float, float, float, float], ...] = ()


@dataclasses.dataclass(frozen=True)
class QEInput:
    """What ``parse_input`` read. ``namelists`` maps a lower-case namelist name to its lower-case keys
    (indexed keys kept as ``starting_magnetization(2)``); ``cards`` maps a card name to
    ``{"option": str, "lines": tuple}``. Å everywhere; ``refusal`` is None when the structure is usable."""
    namelists: Any = dataclasses.field(default_factory=dict)
    cards: Any = dataclasses.field(default_factory=dict)
    cell_A: Optional[Tuple[Tuple[float, float, float], ...]] = None
    positions_A: Tuple[Tuple[float, float, float], ...] = ()
    labels: Tuple[str, ...] = ()
    if_pos: Tuple[Tuple[int, int, int], ...] = ()
    kpoints: Optional[KPoints] = None
    pbc: Tuple[bool, bool, bool] = (True, True, True)
    notes: Tuple[str, ...] = ()
    unvalidated_features: Tuple[str, ...] = ()
    refusal: Optional[str] = None
    species: Any = dataclasses.field(default_factory=dict)     # label -> (mass in amu, pseudopotential file)
    spin_mode_input: str = "closed"                            # closed / collinear / noncollinear


# --- namelists --------------------------------------------------------------------------------------

def _strip_comment(line: str) -> str:
    """``line`` without its ``!`` comment (quotes respected)."""
    quote = None
    for i, ch in enumerate(line):
        if quote:
            if ch == quote:
                quote = None
        elif ch in "'\"":
            quote = ch
        elif ch == "!":
            return line[:i]
    return line


def _split_top(text: str) -> List[str]:
    """The assignments and values of a namelist line: commas or blanks separate them outside quotes and parentheses
    (Fortran namelist input separates values by commas or blanks, as pw.x reads ``ibrav=1 celldm(1)=10.2``), and
    ``key = value`` with blanks around the ``=`` is one ``key=value`` piece."""
    words, depth, quote, start = [], 0, None, 0

    def cut(i):
        if text[start:i].strip():
            words.append(text[start:i].strip())
    for i, ch in enumerate(text):
        if quote:
            if ch == quote:
                quote = None
        elif ch in "'\"":
            quote = ch
        elif ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        elif depth == 0 and (ch == "," or ch.isspace() or ch == "="):
            cut(i)
            if ch == "=":
                words.append("=")
            start = i + 1
    cut(len(text))
    out, i = [], 0
    while i < len(words):
        if i + 1 < len(words) and words[i + 1] == "=" and words[i] != "=":
            value = words[i + 2] if i + 2 < len(words) and words[i + 2] != "=" else ""
            out.append("%s=%s" % (words[i], value))
            i += 3 if value else 2
        else:
            out.append(words[i])
            i += 1
    return out


_FLOAT_RE = re.compile(r"^[-+]?(?:\d+\.?\d*|\.\d+)(?:[eEdD][-+]?\d+)?$")
_INT_RE = re.compile(r"^[-+]?\d+$")


def _value(token: str) -> Any:
    """A Fortran literal: a quoted string, a logical (``.true.``, ``.t.``, ``T``), an int or a real (``d``
    exponents); anything else is kept as its text."""
    t = token.strip()
    if len(t) >= 2 and t[0] == t[-1] and t[0] in "'\"":
        return t[1:-1].replace(t[0] * 2, t[0])
    low = t.lower()
    if low in (".true.", ".t.", "t", "true"):
        return True
    if low in (".false.", ".f.", "f", "false"):
        return False
    if _INT_RE.match(t):
        return int(t)
    if _FLOAT_RE.match(t):
        return float(t.replace("d", "e").replace("D", "e"))
    return t


def _key(text: str) -> str:
    return re.sub(r"\s+", "", text).lower()


def _end_slash(text: str) -> int:
    """Index of the first ``/`` outside quotes (the namelist terminator), else -1."""
    quote = None
    for i, ch in enumerate(text):
        if quote:
            if ch == quote:
                quote = None
        elif ch in "'\"":
            quote = ch
        elif ch == "/":
            return i
    return -1


def _is_card(line: str) -> bool:
    words = line.split()
    return bool(words) and re.split(r"[\s({]", words[0])[0].upper() in CARD_NAMES


def _parse_namelists(lines: List[str]) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Dict[str, str]], int]:
    """The namelists of ``lines``, the raw text of each value, and the index of the first card line."""
    namelists: Dict[str, Dict[str, Any]] = {}
    raw: Dict[str, Dict[str, str]] = {}
    current = None
    last_key = None
    i = 0
    while i < len(lines):
        text = _strip_comment(lines[i])
        i += 1
        if current is None:
            m = re.match(r"^\s*&(\w+)(.*)$", text)
            if m:
                current = m.group(1).lower()
                namelists.setdefault(current, {})
                raw.setdefault(current, {})
                last_key = None
                text = m.group(2)
            elif _is_card(text):
                return namelists, raw, i - 1
            else:
                continue
        if re.match(r"^\s*&end\b", text, re.I):
            current = None
            continue
        cut = _end_slash(text)
        body = text if cut < 0 else text[:cut]
        for piece in _split_top(body):
            if not piece:
                continue
            if "=" in piece and not (piece[0] in "'\"" and piece.index("=") > 0):
                k, v = piece.split("=", 1)
                last_key = _key(k)
            elif last_key is not None:
                # Fortran namelist semantics: "celldm(1) = 10.0, 1.0" also sets celldm(2); "celldm = 10.0, 1.0"
                # sets celldm(1) and celldm(2)
                m = re.match(r"^(\w+)(?:\((\d+)\))?$", last_key)
                if not m:
                    continue
                if m.group(2) is None:
                    namelists[current][last_key + "(1)"] = namelists[current].pop(last_key)
                    raw[current][last_key + "(1)"] = raw[current].pop(last_key)
                last_key = "%s(%d)" % (m.group(1), int(m.group(2) or 1) + 1)
                v = piece
            else:
                continue
            namelists[current][last_key] = _value(v)
            raw[current][last_key] = v.strip()
        if cut >= 0:
            current = None
    return namelists, raw, len(lines)


# --- cards ------------------------------------------------------------------------------------------

def parse_card_header(line: str) -> Tuple[str, str, Optional[float]]:
    """``(card name, option, alat)`` of a card header: ``CELL_PARAMETERS angstrom`` (input),
    ``CELL_PARAMETERS (angstrom)`` and ``CELL_PARAMETERS (alat= 4.6474)`` (stdout), ``{crystal}``; option
    lower case, ``""`` when absent; ``alat`` (bohr) only for the stdout form."""
    m = re.match(r"^\s*([A-Za-z_]+)\s*(.*?)\s*$", line)
    if not m:
        return "", "", None
    name, rest = m.group(1).upper(), m.group(2).strip()
    if rest[:1] in "({" and rest[-1:] in ")}":
        rest = rest[1:-1].strip()
    alat = None
    am = re.match(r"^alat\s*=\s*([-+0-9.eEdD]+)$", rest, re.I)
    if am:
        rest, alat = "alat", float(am.group(1).replace("d", "e").replace("D", "e"))
    return name, rest.lower(), alat


def _parse_cards(lines: List[str]) -> Tuple[Dict[str, Dict[str, Any]], List[str]]:
    cards: Dict[str, Dict[str, Any]] = {}
    notes: List[str] = []
    current = None
    for line in lines:
        s = line.strip()
        if not s or s[0] in "!#":
            continue
        s = _strip_comment(s).strip()
        if not s:
            continue
        if _is_card(s):
            name, option, alat = parse_card_header(s)
            current = {"option": option, "alat": alat, "lines": []}
            cards[name] = current
        elif current is not None:
            current["lines"].append(s)
        elif "text outside a card" not in " ".join(notes):
            notes.append("text outside a card was ignored (%d characters)" % len(s))
    return {k: {"option": v["option"], "alat": v["alat"], "lines": tuple(v["lines"])} for k, v in cards.items()}, notes


# --- coordinate algebra (INPUT_PW:3707-3722) -------------------------------------------------------

_TOKEN_RE = re.compile(r"\s*(?:(\d+\.?\d*(?:[eEdD][-+]?\d+)?|\.\d+(?:[eEdD][-+]?\d+)?)|([-+*/^()]))")


class _ExprError(Exception):
    pass


def evaluate(text: str) -> float:
    """INPUT_PW's coordinate algebra: numbers, ``+ - * / ^`` and parentheses, no blanks, no leading ``+``
    (``1/2`` is 0.5; ``3^(-1/2)``). A recursive-descent parser, never ``eval``; ``ValueError`` names the
    problem. ``-a^b`` is read as ``-(a^b)`` (pw.x's precedence for it is unverified)."""
    if not isinstance(text, str) or not text or len(text) > 200:
        raise ValueError("not a simple expression")
    if text.startswith("+"):
        raise ValueError("starts with a + sign")
    tokens, pos = [], 0
    while pos < len(text):
        m = _TOKEN_RE.match(text, pos)
        if not m or m.end() == pos:
            raise ValueError("unexpected %r" % text[pos:pos + 12])
        tokens.append(("n", float(m.group(1).replace("d", "e").replace("D", "e"))) if m.group(1) else ("o", m.group(2)))
        pos = m.end()
    state = {"i": 0}

    def peek():
        return tokens[state["i"]] if state["i"] < len(tokens) else (None, None)

    def take():
        tok = peek()
        state["i"] += 1
        return tok

    def expr():
        v = term()
        while peek() in (("o", "+"), ("o", "-")):
            op = take()[1]
            v = v + term() if op == "+" else v - term()
        return v

    def term():
        v = signed()
        while peek() in (("o", "*"), ("o", "/")):
            op = take()[1]
            w = signed()
            v = v * w if op == "*" else v / w
        return v

    def signed():
        if peek() == ("o", "-"):
            take()
            return -signed()
        return power()

    def power():
        base = atom()
        if peek() == ("o", "^"):
            take()
            return base ** signed()
        return base

    def atom():
        kind, val = take()
        if kind == "n":
            return val
        if (kind, val) == ("o", "("):
            v = expr()
            if take() != ("o", ")"):
                raise _ExprError("a parenthesis is not closed")
            return v
        raise _ExprError("unexpected %r" % (val,))

    try:
        value = expr()
        if state["i"] != len(tokens):
            raise _ExprError("unexpected %r" % (tokens[state["i"]][1],))
    except _ExprError as e:
        raise ValueError(str(e))
    except (ZeroDivisionError, OverflowError) as e:
        raise ValueError(type(e).__name__)
    if not isinstance(value, float) or not math.isfinite(value):
        raise ValueError("not a finite real number")
    return value


def _coordinate(token: str) -> float:
    try:
        return evaluate(token)
    except ValueError:
        raise _Refusal("coordinate %r is not a number or a simple expression (+ - * / ^)" % token[:40])


# --- lattice ----------------------------------------------------------------------------------------

def _num(nl: Dict[str, Any], key: str, default: float = 0.0) -> float:
    v = nl.get(key, default)
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise _Refusal("%s must be a number" % key)
    return float(v)


def _bravais(ibrav: int, a: float, b: float, c: float, ca: float, cb: float, cg: float) -> List[List[float]]:
    """INPUT_PW.def 7.4.1 :586-692 vectors (Å) from a, b, c and the cosines cos(bc), cos(ac), cos(ab);
    the validity checks are latgen.f90's."""
    need_b = ibrav in (8, 9, -9, 91, 10, 11, 12, -12, 13, -13, 14)
    need_c = ibrav in (4, 6, 7, 8, 9, -9, 91, 10, 11, 12, -12, 13, -13, 14)
    if need_b and b <= 0:
        raise _Refusal("ibrav %d needs b > 0: give celldm(2) or B" % ibrav)
    if need_c and c <= 0:
        raise _Refusal("ibrav %d needs c > 0: give celldm(3) or C" % ibrav)
    s3 = math.sqrt(3.0)
    if ibrav == 1:
        return [[a, 0.0, 0.0], [0.0, a, 0.0], [0.0, 0.0, a]]
    if ibrav == 2:
        return [[-a / 2, 0.0, a / 2], [0.0, a / 2, a / 2], [-a / 2, a / 2, 0.0]]
    if ibrav == 3:
        return [[a / 2, a / 2, a / 2], [-a / 2, a / 2, a / 2], [-a / 2, -a / 2, a / 2]]
    if ibrav == -3:
        return [[-a / 2, a / 2, a / 2], [a / 2, -a / 2, a / 2], [a / 2, a / 2, -a / 2]]
    if ibrav == 4:
        return [[a, 0.0, 0.0], [-a / 2, a * s3 / 2, 0.0], [0.0, 0.0, c]]
    if ibrav in (5, -5):
        if not -0.5 < cg < 1.0:
            raise _Refusal("ibrav %d needs -0.5 < cos(gamma) < 1: give celldm(4) or cosAB" % ibrav)
        tx, ty, tz = math.sqrt((1 - cg) / 2), math.sqrt((1 - cg) / 6), math.sqrt((1 + 2 * cg) / 3)
        if ibrav == 5:
            return [[a * tx, -a * ty, a * tz], [0.0, 2 * a * ty, a * tz], [-a * tx, -a * ty, a * tz]]
        u, v, ap = tz - 2 * math.sqrt(2) * ty, tz + math.sqrt(2) * ty, a / s3      # the <111> star (:615-617)
        return [[ap * u, ap * v, ap * v], [ap * v, ap * u, ap * v], [ap * v, ap * v, ap * u]]
    if ibrav == 6:
        return [[a, 0.0, 0.0], [0.0, a, 0.0], [0.0, 0.0, c]]
    if ibrav == 7:
        return [[a / 2, -a / 2, c / 2], [a / 2, a / 2, c / 2], [-a / 2, -a / 2, c / 2]]
    if ibrav == 8:
        return [[a, 0.0, 0.0], [0.0, b, 0.0], [0.0, 0.0, c]]
    if ibrav == 9:
        return [[a / 2, b / 2, 0.0], [-a / 2, b / 2, 0.0], [0.0, 0.0, c]]
    if ibrav == -9:
        return [[a / 2, -b / 2, 0.0], [a / 2, b / 2, 0.0], [0.0, 0.0, c]]
    if ibrav == 91:
        return [[a, 0.0, 0.0], [0.0, b / 2, -c / 2], [0.0, b / 2, c / 2]]
    if ibrav == 10:
        return [[a / 2, 0.0, c / 2], [a / 2, b / 2, 0.0], [0.0, b / 2, c / 2]]
    if ibrav == 11:
        return [[a / 2, b / 2, c / 2], [-a / 2, b / 2, c / 2], [-a / 2, -b / 2, c / 2]]
    if ibrav in (12, 13):
        if abs(cg) >= 1:
            raise _Refusal("ibrav %d needs |cos(gamma)| < 1: give celldm(4) or cosAB" % ibrav)
        sg = math.sqrt(1 - cg * cg)
        if ibrav == 12:
            return [[a, 0.0, 0.0], [b * cg, b * sg, 0.0], [0.0, 0.0, c]]
        return [[a / 2, 0.0, -c / 2], [b * cg, b * sg, 0.0], [a / 2, 0.0, c / 2]]
    if ibrav in (-12, -13):
        if abs(cb) >= 1:
            raise _Refusal("ibrav %d needs |cos(beta)| < 1: give celldm(5) or cosAC" % ibrav)
        sb = math.sqrt(1 - cb * cb)
        if ibrav == -12:
            return [[a, 0.0, 0.0], [0.0, b, 0.0], [c * cb, 0.0, c * sb]]
        return [[a / 2, b / 2, 0.0], [-a / 2, b / 2, 0.0], [c * cb, 0.0, c * sb]]
    if ibrav == 14:
        if max(abs(ca), abs(cb), abs(cg)) >= 1:
            raise _Refusal("ibrav 14 needs every |cosine| < 1: give celldm(4-6) or cosBC, cosAC, cosAB")
        term = 1 + 2 * ca * cb * cg - ca * ca - cb * cb - cg * cg
        if term <= 0:
            raise _Refusal("ibrav 14: the three angles do not make a cell")
        sg = math.sqrt(1 - cg * cg)
        return [[a, 0.0, 0.0], [b * cg, b * sg, 0.0], [c * cb, c * (ca - cb * cg) / sg, c * math.sqrt(term) / sg]]
    raise _Refusal("ibrav %d is not a pw.x Bravais lattice" % ibrav)


def _rows(lines: Tuple[str, ...], card: str, n: int) -> List[List[float]]:
    if len(lines) < n:
        raise _Refusal("%s needs %d lines, found %d" % (card, n, len(lines)))
    out = []
    for line in lines[:n]:
        words = line.split()
        if len(words) < 3:
            raise _Refusal("%s line %r needs three numbers" % (card, line[:40]))
        out.append([_coordinate(w) for w in words[:3]])
    return out


def _cell(nl: Dict[str, Any], cards: Dict[str, Any], notes: List[str]) -> Tuple[List[List[float]], float]:
    """The cell (Å rows) and alat (Å): cell_base.f90 ``cell_base_init`` and latgen.f90 rules."""
    if "ibrav" not in nl:
        if "space_group" in nl:
            raise _Refusal("space_group input is not read yet: give ibrav and every atom")
        raise _Refusal("ibrav is missing from &SYSTEM")
    ibrav = nl["ibrav"]
    if isinstance(ibrav, bool) or not isinstance(ibrav, int) or ibrav not in IBRAV_VALUES:
        raise _Refusal("ibrav %s is not a pw.x Bravais lattice" % (ibrav,))
    cd1 = _num(nl, "celldm(1)")
    a_ang = _num(nl, "a")
    if cd1 != 0 and a_ang != 0:
        raise _Refusal("give either celldm or A, B, C, cosAB, cosAC, cosBC, not both")
    cellcard = cards.get("CELL_PARAMETERS")
    if ibrav == 0:
        if cellcard is None:
            raise _Refusal("ibrav = 0 needs a CELL_PARAMETERS card")
        rows = _rows(cellcard["lines"], "CELL_PARAMETERS", 3)
        unit = cellcard["option"]
        if unit in ("bohr", "angstrom"):
            if cd1 != 0 or a_ang != 0:
                raise _Refusal("lattice parameter specified twice: CELL_PARAMETERS %s with celldm(1) or A" % unit)
            scale = BOHR_TO_ANGSTROM if unit == "bohr" else 1.0
        elif unit in ("alat", ""):
            if cd1 != 0:
                scale = cd1 * BOHR_TO_ANGSTROM
            elif a_ang != 0:
                scale = a_ang
            elif unit == "alat":
                raise _Refusal("CELL_PARAMETERS alat needs celldm(1) or A")
            else:
                scale = BOHR_TO_ANGSTROM
            if unit == "":
                notes.append("CELL_PARAMETERS without a unit is read as %s (deprecated in INPUT_PW)"
                             % ("alat" if (cd1 or a_ang) else "bohr"))
        else:
            raise _Refusal("CELL_PARAMETERS unit %r is not alat, bohr or angstrom" % unit)
        cell = [[x * scale for x in r] for r in rows]
        if cd1 != 0:
            alat = cd1 * BOHR_TO_ANGSTROM
        elif a_ang != 0:
            alat = a_ang
        else:
            alat = math.sqrt(sum(x * x for x in cell[0]))
        return cell, alat
    if cellcard is not None:
        raise _Refusal("CELL_PARAMETERS must be absent when ibrav is not 0")
    if cd1 != 0:
        a = cd1 * BOHR_TO_ANGSTROM
        b, c = a * _num(nl, "celldm(2)"), a * _num(nl, "celldm(3)")
        c4, c5, c6 = _num(nl, "celldm(4)"), _num(nl, "celldm(5)"), _num(nl, "celldm(6)")
        # celldm slots (INPUT_PW table): 5, -5, 12, 13 cos(ab) in (4); -12, -13 cos(ac) in (5); 14 (4)-(6)
        ca, cb, cg = (c4, c5, c6) if ibrav == 14 else (0.0, c5 if ibrav in (-12, -13) else 0.0,
                                                        c4 if ibrav in (5, -5, 12, 13) else 0.0)
    elif a_ang != 0:
        a, b, c = a_ang, _num(nl, "b"), _num(nl, "c")
        ca, cb, cg = _num(nl, "cosbc"), _num(nl, "cosac"), _num(nl, "cosab")
        if ibrav != 14:     # latgen.f90:653-673 abc2celldm keeps only the slot each ibrav reads
            ca, cb, cg = 0.0, cb if ibrav in (-12, -13) else 0.0, cg if ibrav in (5, -5, 12, 13) else 0.0
    else:
        raise _Refusal("ibrav %d needs celldm(1) or A" % ibrav)
    if a <= 0:
        raise _Refusal("the lattice parameter must be positive")
    if ibrav == -13:
        notes.append("ibrav=-13 is read with the axes of Quantum ESPRESSO 6.5 and later (6.4.1 and earlier swapped v1 "
                     "and v2)")
    return _bravais(ibrav, a, b, c, ca, cb, cg), a


# --- labels, positions, k-points --------------------------------------------------------------------

def element_of(label: str) -> Optional[str]:
    """The element of a species label: the two-letter prefix when it is a symbol (second letter lower case),
    else the one-letter one (``Fe1`` Fe, ``C_h`` C, ``Ni2`` Ni); None for ``X`` and unknown symbols."""
    two, one = label[:2], label[:1]
    if len(two) == 2 and two[1].islower() and two in _Z:
        return two
    if one in _Z and one != "X":
        return one
    return None


def _positions(card, alat: float, cell: List[List[float]], nat: Optional[int], notes: List[str]):
    if card is None:
        raise _Refusal("the ATOMIC_POSITIONS card is missing")
    unit = card["option"]
    if unit == "crystal_sg":
        raise _Refusal("Wyckoff-position input (crystal_sg) is not read yet: give every atom")
    if unit not in ("", "alat", "bohr", "angstrom", "crystal"):
        raise _Refusal("ATOMIC_POSITIONS unit %r is not alat, bohr, angstrom or crystal" % unit)
    if unit == "":
        notes.append("ATOMIC_POSITIONS without a unit is read as alat (deprecated in INPUT_PW)")
    lines = card["lines"]
    if nat is not None and len(lines) != nat:
        raise _Refusal("ATOMIC_POSITIONS lists %d atoms but nat = %d" % (len(lines), nat))
    labels, pos, if_pos = [], [], []
    for line in lines:
        words = line.split()
        if len(words) < 4:
            raise _Refusal("ATOMIC_POSITIONS line %r needs a label and three coordinates" % line[:40])
        xyz = [_coordinate(w) for w in words[1:4]]
        if unit == "crystal":
            xyz = [sum(xyz[k] * cell[k][j] for k in range(3)) for j in range(3)]
        elif unit == "bohr":
            xyz = [x * BOHR_TO_ANGSTROM for x in xyz]
        elif unit in ("alat", ""):
            xyz = [x * alat for x in xyz]
        flags = (1, 1, 1)
        if len(words) >= 7:
            try:
                flags = tuple(int(w) for w in words[4:7])
            except ValueError:
                raise _Refusal("ATOMIC_POSITIONS if_pos %r must be 0 or 1" % " ".join(words[4:7]))
            if any(f not in (0, 1) for f in flags):
                raise _Refusal("ATOMIC_POSITIONS if_pos %r must be 0 or 1" % " ".join(words[4:7]))
        labels.append(words[0])
        pos.append(tuple(xyz))
        if_pos.append(flags)
    return tuple(labels), tuple(pos), tuple(if_pos)


def _kpoints(card) -> KPoints:
    kind = card["option"] or "tpiba"        # INPUT_PW:3781-3784, tpiba when no option is given
    if kind not in KPOINT_KINDS:
        raise _Refusal("K_POINTS option %r is not a pw.x form" % kind)
    lines = card["lines"]
    if kind == "gamma":
        return KPoints("gamma", grid=(1, 1, 1), shift=(0, 0, 0))
    if kind == "automatic":
        words = lines[0].split() if lines else []
        try:
            vals = [int(w) for w in words[:6]]
        except ValueError:
            vals = []
        if len(vals) != 6 or min(vals[:3]) < 1 or any(s not in (0, 1) for s in vals[3:]):
            raise _Refusal("K_POINTS automatic needs nk1 nk2 nk3 (>= 1) and k1 k2 k3 (0 or 1)")
        return KPoints("automatic", grid=tuple(vals[:3]), shift=tuple(vals[3:]))
    try:
        nks = int(lines[0].split()[0])
    except (IndexError, ValueError):
        raise _Refusal("K_POINTS %s needs the number of k-points first" % kind)
    if kind.endswith("_c") and nks != 3:
        raise _Refusal("K_POINTS %s needs exactly 3 k-points, found %d" % (kind, nks))
    if len(lines) < nks + 1:
        raise _Refusal("K_POINTS %s lists fewer than %d k-points" % (kind, nks))
    points = []
    for line in lines[1:nks + 1]:
        words = line.split()
        try:
            points.append(tuple(float(w.replace("d", "e").replace("D", "e")) for w in words[:4]))
        except ValueError:
            raise _Refusal("K_POINTS %s line %r is not four numbers (labels are not read yet)" % (kind, line[:40]))
        if len(points[-1]) != 4:
            raise _Refusal("K_POINTS %s line %r is not four numbers" % (kind, line[:40]))
    return KPoints(kind, points=tuple(points))


# --- periodicity, features, input notes -------------------------------------------------------------

def _sidecar(inp: Path) -> Optional[Dict[str, Any]]:
    try:
        data = json.loads(Path(inp).with_suffix(".mace.json").read_text())
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _sidecar_method_json(inp: Path) -> Any:
    run = (_sidecar(inp) or {}).get("run")
    return run.get("method_json") if isinstance(run, dict) else None


def _qe_name(input_dft: str) -> Optional[str]:
    """The MACE name of a pw.x ``input_dft`` through ``mace.methods.dft.QE_INPUT_DFT`` (MACE name -> pw.x
    spelling), inverted and case-insensitive; None when the table or the row is absent."""
    from mace.methods import dft as _dft
    table = getattr(_dft, "QE_INPUT_DFT", None) or {}
    inverse = {str(v).strip().upper(): k for k, v in table.items()}
    return inverse.get(input_dft.strip().upper())


def _pbc(inp: Path, sysnl: Dict[str, Any], notes: List[str]) -> Tuple[bool, bool, bool]:
    """The sidecar's ``periodicity``; else ``assume_isolated`` (INPUT_PW:1597): '2D' and 'esm' -> 2, 'mt' -> 0; else
    3 ('mp' is 3 here and read from the vacuum once the cell is known, ``_mp_periodicity``)."""
    side = _sidecar(inp)
    if side is not None and "periodicity" in side:
        p = side["periodicity"]
        if not isinstance(p, bool) and p in _PERIODICITY_PBC:
            return _PERIODICITY_PBC[p]
        notes.append("the sidecar periodicity %r is not 0-3 and was ignored" % (p,))
    iso = str(sysnl.get("assume_isolated", "none")).lower()
    if iso in ("2d", "esm"):
        return _PERIODICITY_PBC[2]
    if iso in _MT:
        return _PERIODICITY_PBC[0]
    return _PERIODICITY_PBC[3]


def _mp_periodicity(labels, positions, cell) -> int:
    """0 when the vacuum makes all three axes non-periodic (``core.dimensionality.detect``, as ``mace convert``
    reads a CIF: ASE's covalent radii, or none without ASE), else 3: a Makov-Payne input is a molecule in a box or a
    charged crystal (pw.x's term on a cubic supercell)."""
    from mace.core.dimensionality import detect
    try:
        from ase.data import covalent_radii
        radii = [float(covalent_radii[_Z[element_of(x)]]) for x in labels]
    except ImportError:
        radii = [0.0] * len(labels)
    try:
        flags = detect(cell, positions, radii)
    except ValueError:
        return 3
    return 0 if not any(flags) else 3


def _features(nl: Dict[str, Dict[str, Any]], raw: Dict[str, Dict[str, str]], cards: Dict[str, Any],
              inp: Optional[Path] = None) -> List[str]:
    """The features MACE does not check, verbatim ``key=value`` (brief §1.3; R2). A ``tot_charge`` MACE wrote (the
    input's sidecar records the same net charge: MACE's charged-cell checks ran on it) is not one."""
    out = []
    every = {}
    for name, keys in nl.items():
        for k, v in keys.items():
            every[k] = (v, raw.get(name, {}).get(k, str(v)))

    def verbatim(k):
        v, r = every[k]
        return "%s=%s" % (k, v if isinstance(v, str) else r)

    vdw = every.get("vdw_corr")
    if vdw is not None and str(vdw[0]).lower() != "none" and vdw[0] not in D3_SPELLINGS \
            and vdw[0] not in VDW_SPELLINGS:
        out.append(verbatim("vdw_corr"))
    if vdw is not None and vdw[0] in D3_SPELLINGS and "dftd3_version" in every \
            and every["dftd3_version"][0] not in (3, 4):
        out.append(verbatim("dftd3_version"))
    for k in _RECORDED_TRUE:
        if k in every and every[k][0] is True:
            out.append(verbatim(k))
    if "tot_charge" in every and every["tot_charge"][0] not in (0, 0.0) and not _charge_written(inp, every):
        out.append(verbatim("tot_charge"))
    if "constrained_magnetization" in every and str(every["constrained_magnetization"][0]).lower() != "none":
        out.append(verbatim("constrained_magnetization"))
    out += [c for c in _RECORDED_CARDS if c in cards]
    return sorted(set(out))


def _charge_written(inp: Optional[Path], every: Mapping[str, Any]) -> bool:
    """The input's ``tot_charge`` is the net charge its MACE sidecar records (``run.charge``, ``qe/write.py``)."""
    run = (_sidecar(inp) or {}).get("run") if inp is not None else None
    charge = run.get("charge") if isinstance(run, dict) else None
    value = every["tot_charge"][0]
    try:
        return charge is not None and not isinstance(charge, bool) and float(charge) == float(value)
    except (TypeError, ValueError):
        return False


def dispersion_of(p: QEInput) -> Optional[str]:
    """The MACE dispersion name of the input's ``vdw_corr`` (QE_PARITY §1.3): a D3 spelling with
    ``dftd3_version`` 4 -> D3BJ, 3 (INPUT_PW:1875 default) -> D3ZERO, ``-3B`` while ``dftd3_threebody`` (default
    TRUE, :1902) holds; a ``VDW_SPELLINGS`` value -> its name (D2, TS, MBD); every other value (versions 2, 5,
    6, XDM) -> None."""
    sysnl = p.namelists.get("system", {})
    if sysnl.get("vdw_corr") in VDW_SPELLINGS:
        return VDW_SPELLINGS[sysnl["vdw_corr"]]
    if sysnl.get("vdw_corr") not in D3_SPELLINGS:
        return None
    version = sysnl.get("dftd3_version", 3)
    base = {3: "D3ZERO", 4: "D3BJ"}.get(version)
    if base is None:
        return None
    return base + ("-3B" if sysnl.get("dftd3_threebody", True) is True else "")


def _spin_mode_input(sysnl: Dict[str, Any]) -> str:
    if sysnl.get("noncolin") is True or sysnl.get("lspinorb") is True:
        return "noncollinear"
    return "collinear" if sysnl.get("nspin", 1) == 2 else "closed"


def parse_input(inp: Path) -> QEInput:
    """Read a pw.x input. Never raises on content (only ``OSError``); a problem is ``refusal``."""
    lines = read_text(inp).splitlines()
    namelists, raw, start = _parse_namelists(lines)
    cards, notes = _parse_cards(lines[start:])
    sysnl = namelists.get("system", {})
    pbc = _pbc(inp, sysnl, notes)
    spin = _spin_mode_input(sysnl)
    if spin == "noncollinear":
        notes.append("a noncollinear or spin-orbit input is read as collinear: spin-orbit coupling is not carried (N4)")
    dft = sysnl.get("input_dft")
    if isinstance(dft, str) and dft.strip().upper() in BROKEN_SHORT_NAMES:
        notes.append("pw.x accepts %s as a broken functional; not a MACE name" % dft.strip().upper())
    elif isinstance(dft, str) and dft.strip():
        if _qe_name(dft) is None:
            notes.append("input_dft '%s' has no MACE name in this version: the method is not carried" % dft.strip())
    elif not _sidecar_method_json(inp):
        notes.append("no input_dft and no MACE sidecar: the functional comes from the pseudopotential files")
    species = {}
    for line in cards.get("ATOMIC_SPECIES", {}).get("lines", ()):
        words = line.split()
        if len(words) >= 3:
            try:
                species[words[0]] = (float(words[1].replace("d", "e").replace("D", "e")), words[2])
            except ValueError:
                species[words[0]] = (None, words[2])
    fields = dict(namelists=freeze(namelists), cards=freeze(cards), pbc=pbc, species=freeze(species),
                  spin_mode_input=spin, unvalidated_features=tuple(_features(namelists, raw, cards, inp)))
    refusal = None
    try:
        kp = cards.get("K_POINTS")
        if kp is None:
            notes.append("no K_POINTS card: pw.x uses its default")
            fields["kpoints"] = None
        else:
            fields["kpoints"] = _kpoints(kp)
            k = fields["kpoints"]
            if k.kind not in ("automatic", "gamma"):
                notes.append("listed k-points (K_POINTS %s) are kept as read; no mesh" % k.kind)
            elif k.kind == "automatic" and any(not pbc[i] and (k.grid[i] != 1 or k.shift[i] != 0) for i in range(3)):
                notes.append("K_POINTS automatic %s %s %s has more than one point on a non-periodic axis; no mesh"
                             % k.grid)
        cell, alat = _cell(sysnl, cards, notes)
        nat = sysnl.get("nat")
        nat = nat if isinstance(nat, int) and not isinstance(nat, bool) else None
        labels, pos, if_pos = _positions(cards.get("ATOMIC_POSITIONS"), alat, cell, nat, notes)
        for label in labels:
            if element_of(label) is None:
                raise _Refusal("atom label %r is not an element symbol (X and unknown symbols are refused)" % label)
            if species and label not in species:
                raise _Refusal("atom label %r is not in ATOMIC_SPECIES" % label)
        fields.update(cell_A=tuple(tuple(r) for r in cell), positions_A=pos, labels=labels, if_pos=if_pos)
        if _sidecar(inp) is None and str(sysnl.get("assume_isolated", "none")).lower() in _MP:
            if _mp_periodicity(labels, pos, cell) == 0:
                fields["pbc"] = _PERIODICITY_PBC[0]
                k = fields["kpoints"]
                if k is not None and k.kind == "automatic" and (tuple(k.grid) != (1, 1, 1) or any(k.shift)):
                    notes.append("K_POINTS automatic %s %s %s has more than one point on a non-periodic axis; no "
                                 "mesh" % k.grid)
            else:
                notes.append("assume_isolated = '%s' is read as a 3D periodic cell"
                             % str(sysnl["assume_isolated"]).lower())
    except _Refusal as e:
        refusal = str(e)
    return QEInput(notes=tuple(notes), refusal=refusal, **fields)


def spin_orbit_run(out: Path) -> Optional[bool]:
    """Whether pw.x ran with spin-orbit coupling. Its output says "... calculation with spin-orbit" before the first
    iteration; without an output, ``lspinorb`` of the input beside it. A noncollinear run without it is no spin-orbit
    run: fcc Pt has the collinear run's energy to the last digit (tests/data/same_method/qe)."""
    out = Path(out)
    try:
        with open(out, encoding="utf-8", errors="replace") as fh:
            head = fh.read(400_000)
    except OSError:
        head = ""
    if "Program PWSCF" in head and "bravais-lattice index" in head:
        return bool(re.search(r"calculation with spin-orbit", head))
    pwi = out.with_suffix(".pwi")
    try:
        return parse_input(pwi).namelists.get("system", {}).get("lspinorb") is True if pwi.is_file() else None
    except (OSError, ValueError):
        return None


def input_structure(inp: Path) -> Structure:
    """The input's structure (box rows dropped on non-periodic axes, I3); ``QEInputError`` with the refusal."""
    p = parse_input(inp)
    if p.refusal is not None:
        raise QEInputError(p.refusal)
    return _structure(p.labels, p.positions_A, p.cell_A, p.pbc)


def _structure(labels, positions, cell, pbc, magmoms=()) -> Structure:
    numbers = []
    for label in labels:
        el = element_of(label)
        if el is None:
            raise QEInputError("atom label %r is not an element symbol" % label)
        numbers.append(_Z[el])
    extra = {"labels": tuple(labels)}
    if magmoms and len(magmoms) == len(labels):
        extra["magmoms"] = tuple(float(m) for m in magmoms)
    try:
        return Structure.from_cell(numbers, [tuple(p) for p in positions], cell, pbc=pbc, **extra)
    except ValueError as e:
        raise QEInputError("the structure is not valid: %s" % str(e).splitlines()[0][:150])


def xml_source_path(inp: Path) -> Path:
    """Where pw.x writes the XML for ``inp``: ``<outdir>/<prefix>.save/data-file-schema.xml`` with the INPUT_PW
    defaults ``prefix = 'pwscf'`` (:285-286) and ``outdir`` = ``$ESPRESSO_TMPDIR`` if set, else ``'./'``
    (:260-263); a relative ``outdir`` is relative to the input's folder (PQ_H0 §5 F27)."""
    control = parse_input(inp).namelists.get("control", {})
    prefix = control.get("prefix", "pwscf")
    outdir = control.get("outdir")
    if not isinstance(outdir, str):
        outdir = os.environ.get("ESPRESSO_TMPDIR") or "./"
    return Path(inp).parent / outdir / ("%s.save" % prefix) / "data-file-schema.xml"


def kmesh_of(inp: Path) -> Optional[KMesh]:
    """``K_POINTS automatic`` -> ``KMesh(rule="qe:automatic")``; ``gamma`` -> ``(1, 1, 1)`` ``qe:gamma``; the
    listed forms, a grid > 1 on a non-periodic axis and an unreadable input -> None (the note says why)."""
    p = parse_input(inp)
    k = p.kpoints
    if k is None or k.kind not in ("automatic", "gamma"):
        return None
    if any(not p.pbc[i] and (k.grid[i] != 1 or k.shift[i] != 0) for i in range(3)):
        return None
    cell = None
    if p.cell_A is not None:
        cell = tuple(tuple(r) if p.pbc[i] else None for i, r in enumerate(p.cell_A))
    return KMesh(k.grid, k.shift, cell=cell, pbc=p.pbc, rule="qe:%s" % k.kind)


def intent_from_input(inp: Path) -> Intent:
    """The intent of a pw.x input (contracts/QE.md Q11; brief §1.7): the method from ``input_dft`` through
    ``mace.methods.dft.QE_INPUT_DFT`` (inverted, case-insensitive), else the sidecar's method, else None; the
    dispersion from ``vdw_corr``; ``nspin`` 1 closed, 2 collinear (noncollinear read as collinear, N4);
    ``charge`` None (``tot_charge`` is only recorded); the k mesh from ``kmesh_of``."""
    p = parse_input(inp)
    sysnl = p.namelists.get("system", {})
    method = None
    dft = sysnl.get("input_dft")
    if isinstance(dft, str) and dft.strip():
        name = None if dft.strip().upper() in BROKEN_SHORT_NAMES else _qe_name(dft)
        if name is not None:
            from mace.methods.dft import descriptor
            method = descriptor(name)
    else:
        mj = _sidecar_method_json(inp)
        if mj:
            try:
                method = MethodDescriptor.from_dict(json.loads(mj) if isinstance(mj, str) else mj, strict=False)
            except (ValueError, TypeError, KeyError):
                method = None
    if method is not None:
        method = dataclasses.replace(method, dispersion=dispersion_of(p))
    spin = "closed" if p.spin_mode_input == "closed" else "collinear"
    return Intent(method=method, spin_mode=spin, charge=None, kmesh=kmesh_of(inp))


# === output side ===================================================================================

# PQ_H0 §2: "Program PWSCF v.7.4.1 starts on ..." at byte 6 of every banner; a module name as a fallback
_BANNER_RE = re.compile(r"Program PWSCF v\.(\d+\.\d+(?:\.\d+)?)")
_MODULE_RE = re.compile(r"QuantumESPRESSO/(\d+\.\d+(?:\.\d+)?)")
# PQ-C brief §1.6 (F03_diamond_pbe_scf.pwo:92, F10_fe_bcc_fm.pwo:94, F04_diamond_relax.pwo:96,
# F26_ec_mt_vac20.pwo:120 "No symmetry found", printed when nsym <= 1, summary.f90:496-497)
_SYM_RE = re.compile(r"^\s+(\d+) Sym\. Ops\.(?:, with inversion,| \(no inversion\)) found"
                     r"(?: \((\d+) have fractional translation\))?", re.M)
_NOSYM_RE = re.compile(r"^\s+No symmetry found", re.M)
_SYM_IGNORED_RE = re.compile(r"\(note:\s+(\d+) additional sym\.ops\. were found but ignored")      # summary.f90:516-519
_KCOUNT_RE = re.compile(r"number of k points=\s+(\d+)")                  # F03_diamond_pbe_scf.pwo:102
_WALL_RE = re.compile(r"^\s+PWSCF\s+:.*CPU\s+(.+?)\s+WALL", re.M)         # F03_diamond_pbe_scf.pwo:333
# the Fermi lines: fermi_level.qe_fermi_lines (the one reader of printed Fermi energies, test_fermi_shared.py)
_HOMO_RE = re.compile(r"highest occupied level \(ev\):\s+(-?\d+\.\d+)")   # F23_si_pbe_scf_fixed.pwo:315
_HOMO_LUMO_RE = re.compile(r"highest occupied, lowest unoccupied level \(ev\):\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)")
_D3_RE = re.compile(r"^\s+DFT-D3 Dispersion\s+=\s+(-?\d+\.\d+)\s+Ry", re.M)          # F12_si_pbesol_d3bj.pwo:492
_TOTMAG_RE = re.compile(r"^\s+total magnetization\s+=\s+(-?\d+\.\d+)\s+Bohr mag/cell", re.M)
_ABSMAG_RE = re.compile(r"^\s+absolute magnetization\s+=\s+(-?\d+\.\d+)\s+Bohr mag/cell", re.M)
_SITE_HDR = "Magnetic moment per site"
_SITE_RE = re.compile(r"^\s+atom\s+(\d+)\s+\(R=\s*[\d.]+\)\s+charge=\s*(-?\d+\.\d+)\s+magn=\s*(-?\d+\.\d+)")
_FORCE_HDR = "Forces acting on atoms (cartesian axes, Ry/au):"
_FORCE_RE = re.compile(r"^\s+atom\s+(\d+)\s+type\s+\d+\s+force =\s+(\S+)\s+(\S+)\s+(\S+)")
_STRESS_HDR_RE = re.compile(r"total\s+stress\s+\(Ry/bohr\*\*3\)")
_ALAT_RE = re.compile(r"lattice parameter \(alat\)\s+=\s+(\d+\.\d+)\s+a\.u\.")
_AXIS_RE = re.compile(r"^\s+a\((\d)\) = \(\s*(\S+)\s+(\S+)\s+(\S+)\s*\)", re.M)
_TAU_RE = re.compile(r"^\s+\d+\s+(\S+)\s+tau\(\s*\d+\) = \(\s*(\S+)\s+(\S+)\s+(\S+)\s*\)")
_SCF_NOT_RE = re.compile(r"^\s+convergence NOT achieved after\s+(\d+) iterations", re.M)
_SCF_CYCLES_RE = re.compile(r"^\s+number of scf cycles\s+=\s+(\d+)", re.M)            # F13b_relax_nstep2.pwo:435
_MT_RE = re.compile(r"Assuming isolated system, Martyna-Tuckerman method")              # F26_ec_mt_vac20.pwo:59
_2D_RE = re.compile(r"The code is running with the 2D cutoff")                          # F08a (PQ_H0 §5 F8a)
_DISP_BANNER_RE = re.compile(r"Dispersion Correction")
# the EXX loop of a hybrid (PQ-B2 §1.4): one "est. exchange err (dexx)" line per outer iteration
# (F06a_diamond_hse06_k4.pwo:315 "est. exchange err (dexx)  =       0.00019168 Ry", :358, :475 "5.1E-09 Ry"),
# then "EXX self-consistency reached" (:479)
_DEXX_RE = re.compile(r"^\s+est\. exchange err \(dexx\)\s+=\s+(\S+)\s+Ry", re.M)
_EXX_DONE_RE = re.compile(r"^\s+EXX self-consistency reached", re.M)
# a relax's "Final energy" and a vc-relax's "Final enthalpy" (F04_diamond_relax.pwo:523, F05_diamond_vcrelax.pwo:623)
_FINAL_E_RE = re.compile(r"^\s+Final (?:energy|enthalpy)\s+=\s+(-?\d+\.\d+)\s+Ry")
_CALC_KIND = {"scf": "SP", "relax": "OPT", "vc-relax": "OPT"}      # contracts/QE.md Q1 calc_kind_of_input
_VACUUM_NOTE = "per the cell's z length, which includes vacuum"   # contracts/QE.md Q11 stress row
_AMU_TO_G = 1.0 / AVOGADRO_PER_MOL


def detect_version(text: str) -> Optional[str]:
    """The pw.x version from the banner (PQ_H0 §2), else from a ``QuantumESPRESSO/<v>`` module name."""
    m = _BANNER_RE.search(text) or _MODULE_RE.search(text)
    return m.group(1) if m else None


# what ran in parallel (F456-186): "Number of MPI processes:  8" (NiO_afm_R-3m_dft_qe_sp_PBE_pdnc04.pwo:14),
# "K-points division:     npool     =       2" (:29), "R & G space division:  proc/nbgrp/npool/nimage =  4" (:30);
# no npool line for one pool (diamond_dft_qe_sp_HSE06-D3_pdnc04.pwo: 8 processes, R & G division 8)
_MPI_RE = re.compile(r"^\s+Number of MPI processes:\s+(\d+)", re.M)
_NPOOL_RE = re.compile(r"^\s+K-points division:\s+npool\s+=\s+(\d+)", re.M)
_RG_RE = re.compile(r"^\s+R & G space division:\s+proc/nbgrp/npool/nimage\s+=\s+(\d+)", re.M)


def parallel(text: str) -> Dict[str, int]:
    """``mpi_processes`` and ``pools`` (k-point pools) of a pw.x run, from its header's own lines; a count the
    lines do not give is left out (a serial run: neither). Without an npool line the run had one pool when the
    R & G space division holds every process (band groups or images split them otherwise: no count is guessed)."""
    out: Dict[str, int] = {}
    mpi, npool, rg = _MPI_RE.search(text), _NPOOL_RE.search(text), _RG_RE.search(text)
    if mpi:
        out["mpi_processes"] = int(mpi.group(1))
    if npool:
        out["pools"] = int(npool.group(1))
    elif mpi and rg and int(rg.group(1)) == int(mpi.group(1)):
        out["pools"] = 1
    return out


def symmetry_count(text: str) -> Dict[str, Any]:
    """``sym_ops``, ``sym_ops_fractional`` (0 when not printed), ``sym_ops_ignored`` (0 when not printed) and
    ``sym_ops_line`` (verbatim) of the last symmetry line; every value None when there is none."""
    found = [(m.start(), int(m.group(1)), int(m.group(2) or 0), m.group(0).strip()) for m in _SYM_RE.finditer(text)]
    found += [(m.start(), 1, 0, m.group(0).strip()) for m in _NOSYM_RE.finditer(text)]
    ignored = _SYM_IGNORED_RE.findall(text)
    if not found:
        return {"sym_ops": None, "sym_ops_fractional": None, "sym_ops_ignored": None, "sym_ops_line": None}
    _, ops, frac, line = max(found)
    return {"sym_ops": ops, "sym_ops_fractional": frac, "sym_ops_ignored": int(ignored[-1]) if ignored else 0,
            "sym_ops_line": line}


def _seconds(text: str) -> Optional[float]:
    """pw.x's clock text: ``3.34s``, ``1m30.25s``, ``1h 2m`` (clocks.f90 forms) in seconds."""
    m = re.match(r"^\s*(?:(\d+)d\s*)?(?:(\d+)h\s*)?(?:(\d+)m\s*)?(?:(\d+(?:\.\d+)?)s)?\s*$", text)
    if not m or not any(m.groups()):
        return None
    d, h, mi, s = (float(g) if g else 0.0 for g in m.groups())
    return round(((d * 24 + h) * 60 + mi) * 60 + s, 6)


def _xml_root(out: Path):
    try:
        root = ET.parse(str(Path(out).with_suffix(".xml"))).getroot()
    except (OSError, ET.ParseError):
        return None
    for el in root.iter():
        if isinstance(el.tag, str) and "}" in el.tag:
            el.tag = el.tag.split("}", 1)[1]
    return root


def _floats(el) -> List[float]:
    return [float(x) for x in (el.text or "").split()]


def _xfloat(root, path: str) -> Optional[float]:
    if root is None:
        return None
    el = root.find(path)
    if el is None or not (el.text or "").strip():
        return None
    try:
        return float(el.text)
    except ValueError:
        return None


class _Run:
    """One pw.x run read once: stdout text, XML root, sibling input and the class details."""

    def __init__(self, out: Path):
        self.out = Path(out)
        self.text = read_text(self.out)
        self.root = _xml_root(self.out)
        self.inp = None
        pwi = self.out.with_suffix(".pwi")
        if pwi.is_file():
            try:
                self.inp = parse_input(pwi)
            except OSError:
                self.inp = None
        self.info = _classify.analyze(self.text, press_kbar=_classify.press_kbar_of(self.out))
        self.notes: List[str] = list(self.inp.notes) if self.inp is not None else []

    @property
    def hybrid(self) -> bool:
        return self.info["hybrid"]

    def pbc(self) -> Tuple[bool, bool, bool]:
        if self.inp is not None:
            return self.inp.pbc
        side = _sidecar(self.out)
        if side is not None and not isinstance(side.get("periodicity"), bool) \
                and side.get("periodicity") in _PERIODICITY_PBC:
            return _PERIODICITY_PBC[side["periodicity"]]
        if _MT_RE.search(self.text):
            return _PERIODICITY_PBC[0]
        if _2D_RE.search(self.text):
            return _PERIODICITY_PBC[2]
        return _PERIODICITY_PBC[3]

    def system(self) -> Dict[str, Any]:
        return self.inp.namelists.get("system", {}) if self.inp is not None else {}

    def calc_kind(self) -> Optional[str]:
        if self.inp is not None:
            return _CALC_KIND.get(str(self.inp.namelists.get("control", {}).get("calculation", "scf")).lower())
        if "BFGS Geometry Optimization" in self.text:
            return "OPT"
        if "Self-consistent Calculation" in self.text:
            return "SP"
        return None

    def exit_status(self) -> Optional[int]:
        v = _xfloat(self.root, "exit_status")
        return None if v is None else int(v)

    def energy_ry(self) -> Optional[float]:
        """The final stdout energy (Ry): the last "!!" line for a hybrid (QC10), else the last "!" line."""
        if self.hybrid:
            found = _classify.DOUBLE_BANG_RE.findall(self.text)
        else:
            found = _classify.BANG_RE.findall(self.text)
        return float(found[-1]) if found else None

    def total_ha(self) -> Optional[float]:
        etot = _xfloat(self.root, "output/total_energy/etot")
        if etot is None:
            ry = self.energy_ry()
            etot = None if ry is None else ry / 2
        mp = self._mp_total_ha()
        if mp is None:
            self._mp_3d_notes()
            return etot
        note = NOTE_MP_0D.format(e=format(etot, ".10g")) if etot is not None else ""
        if etot is not None and note not in self.notes:
            self.notes.append(note)
        return mp

    def _mp_total_ha(self) -> Optional[float]:
        """A 0D Makov-Payne run's last ``Total+Makov-Payne energy`` (Ha), else None (on a 3D cell pw.x's term
        assumes no screening, so a crystal keeps the uncorrected total)."""
        iso = "" if self.inp is None else str(self.inp.namelists.get("system", {}).get("assume_isolated", "none"))
        if iso.lower() not in _MP or any(self.pbc()):
            return None
        found = _MP_TOTAL_RE.findall(self.text)
        if not found:
            return None
        value, unit = found[-1]
        return float(value) / 2 if unit == "Ry" else float(value)

    def _mp_3d_notes(self) -> None:
        """A 3D Makov-Payne run (a charged simple-cubic crystal): ``caps.N_MP_3D`` and pw.x's Makov-Payne lines (the
        last block) go to the notes; the stored total stays the uncorrected one."""
        iso = "" if self.inp is None else str(self.inp.namelists.get("system", {}).get("assume_isolated", "none"))
        if iso.lower() not in _MP or not all(self.pbc()):
            return
        found = _MP_BLOCK_RE.findall(self.text)
        if not found:
            return
        from mace.codes.qe import capabilities as caps
        for note in [caps.N_MP_3D] + ["pw.x: " + " ".join(line.split()) for line in found[-1].splitlines()
                                      if line.strip()]:
            if note not in self.notes:
                self.notes.append(note)

    def scf_cycles(self) -> Optional[int]:
        """The run's SCF cycles: a hybrid run's outer EXX iterations (exx_loop), else its last SCF's cycles."""
        if self.hybrid:
            outer = exx_loop(self.text)["outer_iterations"]
            if outer:
                return outer
        return self.scf_inner_cycles()

    def scf_inner_cycles(self) -> Optional[int]:
        """The cycles of the last SCF (of a hybrid run: its last inner loop): the XML's n_scf_steps, else the
        last "convergence has been achieved" / "convergence NOT achieved" line."""
        v = _xfloat(self.root, "output/convergence_info/scf_conv/n_scf_steps")
        if v is not None:
            return int(v)
        last = None
        for regex in (_classify.SCF_CONVERGED_RE, _SCF_NOT_RE):
            for m in regex.finditer(self.text):
                if last is None or m.start() > last[0]:
                    last = (m.start(), int(m.group(1)))
        return None if last is None else last[1]

    def kpoints_irreducible(self) -> Optional[int]:
        found = _KCOUNT_RE.findall(self.text)
        if found:
            return int(found[-1])
        v = _xfloat(self.root, "output/band_structure/nks")
        return None if v is None else int(v)

    def wall_time_s(self) -> Optional[float]:
        found = _WALL_RE.findall(self.text)
        return _seconds(found[-1]) if found else None

    def magnetization(self) -> Tuple[Optional[float], Optional[float]]:
        tot = _xfloat(self.root, "output/magnetization/total")
        ab = _xfloat(self.root, "output/magnetization/absolute")
        if self.root is None or self.root.find("output/magnetization") is None:
            t, a = _TOTMAG_RE.findall(self.text), _ABSMAG_RE.findall(self.text)
            tot = float(t[-1]) if t else None
            ab = float(a[-1]) if a else None
        return tot, ab

    def spin_polarized(self) -> Optional[bool]:
        if self.root is not None and self.root.find("output/magnetization/lsda") is not None:
            return (self.root.find("output/magnetization/lsda").text or "").strip() == "true"
        if self.inp is not None:
            return self.inp.spin_mode_input != "closed"
        return bool(_TOTMAG_RE.search(self.text)) or None

    def site_moments(self, nat: int) -> Tuple[float, ...]:
        """Moments in atom order: XML ``SiteMagnetization@atom`` (``@species`` is the element; E4), else the
        last stdout "Magnetic moment per site" block."""
        if self.root is not None:
            got = {}
            for el in self.root.iter("SiteMagnetization"):
                try:
                    got[int(el.get("atom"))] = float(el.text)
                except (TypeError, ValueError):
                    continue
            if got:
                return tuple(got[i] for i in range(1, nat + 1)) if set(got) == set(range(1, nat + 1)) else ()
        cut = self.text.rfind(_SITE_HDR)
        if cut < 0:
            return ()
        got = {}
        for line in self.text[cut:].splitlines()[1:nat + 1]:
            m = _SITE_RE.match(line)
            if m:
                got[int(m.group(1))] = float(m.group(3))
        return tuple(got[i] for i in range(1, nat + 1)) if set(got) == set(range(1, nat + 1)) else ()

    def stdout_steps(self) -> List[Dict[str, Any]]:
        """The geometry steps of a relax/vc-relax: the starting geometry (``source`` "input", or "header" without
        an input; ``line`` None), then every stdout ATOMIC_POSITIONS block in order (``source`` "output"; a "Begin
        final coordinates" block is one too): ``{line, source, labels, positions, cell, energy_ev}``. The start's
        energy is the first "!" line (the SCF before the first block). ``line``: the block's line (1-based);
        positions and cell in Å, the cell the last CELL_PARAMETERS block before it, else the input's cell, else
        the crystal axes of the header; both None when the block cannot be placed. ``energy_ev``: the first
        "!" line after the block and before the next (the SCF at that geometry; "!!" for a hybrid), else the
        "Final energy"/"Final enthalpy" line between the previous block and this one; Ry times RY_TO_EV; None
        when neither was printed (a cut-off run). [] when there is no block (an scf: no start step either)."""
        lines = self.text.splitlines()
        bang = _classify.DOUBLE_BANG_RE if self.hybrid else _classify.BANG_RE
        blocks, energies, finals, cell_k = [], [], [], None
        for i, l in enumerate(lines):
            if l.startswith("CELL_PARAMETERS"):
                cell_k = i
            elif l.startswith("ATOMIC_POSITIONS"):
                blocks.append((i, cell_k))
            elif l.startswith("!"):
                m = bang.match(l)
                if m:
                    energies.append((i, float(m.group(1))))
            elif "Final en" in l:
                m = _FINAL_E_RE.match(l)
                if m:
                    finals.append((i, float(m.group(1))))
        hdr_alat = _ALAT_RE.search(self.text)
        hdr_axes = None
        steps: List[Dict[str, Any]] = []
        for b, (i, k) in enumerate(blocks):
            _, unit, _ = parse_card_header(lines[i])
            labels, coords = [], []
            for line in lines[i + 1:]:
                words = line.split()
                if len(words) < 4:
                    break
                try:
                    coords.append([float(w) for w in words[1:4]])
                except ValueError:
                    break
                labels.append(words[0])
            cell, alat = None, None
            if hdr_alat:
                alat = float(hdr_alat.group(1)) * BOHR_TO_ANGSTROM
            if k is not None:
                _, cunit, calat = parse_card_header(lines[k])
                try:
                    rows = [[float(w) for w in lines[k + j].split()[:3]] for j in (1, 2, 3)]
                except (IndexError, ValueError):
                    rows = None
                if rows is not None and all(len(r) == 3 for r in rows):
                    if cunit == "alat" and calat is not None:
                        alat = calat * BOHR_TO_ANGSTROM
                        scale = alat
                    elif cunit == "bohr":
                        scale = BOHR_TO_ANGSTROM
                    elif cunit == "angstrom":
                        scale = 1.0
                    else:
                        scale = alat or BOHR_TO_ANGSTROM
                    cell = [[x * scale for x in r] for r in rows]
            if cell is None and self.inp is not None and self.inp.cell_A is not None:
                cell = [list(r) for r in self.inp.cell_A]
            if cell is None and alat is not None:
                if hdr_axes is None:
                    hdr_axes = {}
                    for m in _AXIS_RE.finditer(self.text):
                        hdr_axes.setdefault(int(m.group(1)), [float(m.group(j)) * alat for j in (2, 3, 4)])
                if set(hdr_axes) == {1, 2, 3}:
                    cell = [hdr_axes[1], hdr_axes[2], hdr_axes[3]]
            pos = None
            if cell is not None:
                if unit == "crystal":
                    pos = [[sum(c[k] * cell[k][j] for k in range(3)) for j in range(3)] for c in coords]
                elif unit == "bohr":
                    pos = [[x * BOHR_TO_ANGSTROM for x in c] for c in coords]
                elif unit == "angstrom":
                    pos = coords
                elif alat is not None:
                    pos = [[x * alat for x in c] for c in coords]
            nxt = blocks[b + 1][0] if b + 1 < len(blocks) else len(lines)
            prev = blocks[b - 1][0] if b else -1
            ry = next((e for j, e in energies if i < j < nxt), None)
            if ry is None:
                ry = next((e for j, e in reversed(finals) if prev < j < i), None)
            steps.append({"line": i + 1, "source": "output", "labels": labels, "positions": pos,
                          "cell": cell if pos is not None else None, "energy_ev": None if ry is None else ry * RY_TO_EV})
        if steps:
            # the starting geometry first (as CRYSTAL's steps start at "initial"): the input's, else the stdout
            # header's (about 7 digits; its note is not the final structure's, so it is not kept), with the first
            # SCF's energy, the "!" line before the first block
            if self.inp is not None and self.inp.refusal is None and self.inp.cell_A is not None:
                start = list(self.inp.labels), [list(p) for p in self.inp.positions_A], \
                    [list(r) for r in self.inp.cell_A], "input"
            else:
                kept = len(self.notes)
                got = self.header_geometry()
                del self.notes[kept:]
                start = (*got, "header") if got is not None else None
            if start is not None:
                ry = next((e for j, e in energies if j < blocks[0][0]), None)
                steps.insert(0, {"line": None, "source": start[3], "labels": start[0], "positions": start[1],
                                 "cell": start[2], "energy_ev": None if ry is None else ry * RY_TO_EV})
        return steps

    def stdout_geometry(self):
        """The last of ``stdout_steps`` with its cell (Å): the last CELL_PARAMETERS block before it, else the
        input's cell, else the crystal axes of the header. The header's geometry when there is no block; None
        when the last block cannot be placed."""
        steps = self.stdout_steps()
        if not steps:
            return self.header_geometry()
        last = steps[-1]
        if last["positions"] is None:
            return None
        return last["labels"], last["positions"], last["cell"]

    def header_geometry(self):
        """The starting geometry the stdout header prints (F04_diamond_relax.pwo:46 alat, :68 "a(1) = (...)",
        :102-103 "site n. atom positions (alat units)" / "tau(   1) = (...)"), about 7 digits; None if absent."""
        alat = _ALAT_RE.search(self.text)
        cut = self.text.find("positions (alat units)")
        if not alat or cut < 0:
            return None
        a = float(alat.group(1)) * BOHR_TO_ANGSTROM
        axes = {}
        for m in _AXIS_RE.finditer(self.text):
            axes.setdefault(int(m.group(1)), [float(m.group(j)) * a for j in (2, 3, 4)])
        if set(axes) != {1, 2, 3}:
            return None
        labels, pos = [], []
        for line in self.text[cut:].splitlines()[1:]:
            m = _TAU_RE.match(line)
            if not m:
                break
            labels.append(m.group(1))
            pos.append([float(m.group(j)) * a for j in (2, 3, 4)])
        if not labels:
            return None
        self.notes.append("structure from the stdout header (about 7 digits): no XML and no input")
        return labels, pos, [axes[1], axes[2], axes[3]]

    def geometry(self):
        """``(labels, positions Å, cell Å with every row, magmoms)`` of the final structure: the XML, else the
        last stdout block, else the input. None when nothing gives one."""
        if self.root is not None:
            st = self.root.find("output/atomic_structure")
            if st is not None and st.find("atomic_positions") is not None and st.find("cell") is not None:
                labels = [a.get("name") for a in st.find("atomic_positions").findall("atom")]
                pos = [[x * BOHR_TO_ANGSTROM for x in _floats(a)] for a in st.find("atomic_positions").findall("atom")]
                cell = [[x * BOHR_TO_ANGSTROM for x in _floats(st.find("cell/a%d" % i))] for i in (1, 2, 3)]
                return labels, pos, cell, self.site_moments(len(labels))
        got = self.stdout_geometry()
        if got is not None:
            labels, pos, cell = got
            return labels, pos, cell, self.site_moments(len(labels))
        if self.inp is not None and self.inp.refusal is None:
            return list(self.inp.labels), [list(p) for p in self.inp.positions_A], \
                [list(r) for r in self.inp.cell_A], ()
        return None


def final_structure(out: Path) -> Optional[Structure]:
    """The final structure (contracts/QE.md Q11): XML final cell and positions, else the last stdout
    ``CELL_PARAMETERS``/``ATOMIC_POSITIONS`` block, else the sibling input; ``magmoms`` by
    ``SiteMagnetization@atom``; the box rows on non-periodic axes dropped (Q4, I3). None when unreadable."""
    return _final_structure(_Run(out))


def _final_structure(run: _Run) -> Optional[Structure]:
    geo = run.geometry()
    if geo is None:
        return None
    labels, pos, cell, magmoms = geo
    try:
        return _structure(labels, pos, cell, run.pbc(), magmoms)
    except QEInputError:
        return None


def fermi(run: Path) -> FermiLevel:
    """The Fermi level (eV, ``source="output"``): XML ``<fermi_energy>`` with smearing, the highest occupied
    level with fixed occupations (``note="highest occupied level"``, F23); the stdout lines without XML."""
    r = _Run(run)
    return _fermi(r)


def _fermi(r: _Run) -> FermiLevel:
    root = r.root
    bs = root.find("output/band_structure") if root is not None else None
    if bs is not None:
        kind = (bs.findtext("occupations_kind") or "").strip()
        homo = _xfloat(bs, "highestOccupiedLevel")
        fe = _xfloat(bs, "fermi_energy")
        two = bs.find("two_fermi_energies")
        spin = tuple(x * HARTREE_TO_EV for x in _floats(two)) if two is not None else None
        spin = spin if spin is not None and len(spin) == 2 else None
        if kind == "fixed" and homo is not None:
            return FermiLevel(homo * HARTREE_TO_EV, "output", note="highest occupied level")
        if fe is not None or spin is not None:
            return FermiLevel(None if fe is None else fe * HARTREE_TO_EV, "output", spin_ev=spin)
        if homo is not None:
            return FermiLevel(homo * HARTREE_TO_EV, "output", note="highest occupied level")
    from mace.codes.crystal.properties.fermi_level import qe_fermi_lines
    text = r.text
    hits = qe_fermi_lines(text)
    for regex, kind in ((_HOMO_RE, "homo"), (_HOMO_LUMO_RE, "homo")):
        for m in regex.finditer(text):
            hits.append((m.start(), kind, m.groups()))
    if not hits:
        return FermiLevel(None, "unknown", note="no Fermi level in the output")
    _, kind, groups = max(hits)
    if kind == "fermi":
        return FermiLevel(float(groups[0]), "output")
    if kind == "two":
        return FermiLevel(None, "output", spin_ev=(float(groups[0]), float(groups[1])))
    return FermiLevel(float(groups[0]), "output", note="highest occupied level")


def exx_loop(text: str) -> Dict[str, Any]:
    """The EXX loop facts of a hybrid run's stdout: the outer iterations (dexx lines), each dexx (Ry), the last
    one (``est_exchange_err``, Ry) and whether pw.x printed "EXX self-consistency reached"."""
    dexx = [float(x.replace("D", "E").replace("d", "e")) for x in _DEXX_RE.findall(text)]
    return {"outer_iterations": len(dexx), "dexx": dexx, "est_exchange_err": dexx[-1] if dexx else None,
            "converged": _EXX_DONE_RE.search(text) is not None}


def facts(out: Path) -> RunFacts:
    """``RunFacts`` of a pw.x run (CODES §4; brief §1.5): the stdout class, the XML energy (else the final
    stdout energy), the final structure and the code-specific ``raw`` values."""
    r = _Run(out)
    info = r.info
    status = r.exit_status()
    tot, ab = r.magnetization()
    total_ha = r.total_ha()
    s = _final_structure(r)
    raw = {"exit_status": status, "exit_status_mismatch": _classify.exit_status_mismatch(info["error_class"], status),
           "error_routine": info["error_routine"], "kpoints_irreducible": r.kpoints_irreducible(),
           "wall_time_s": r.wall_time_s(), "total_magnetization_mub": tot, "absolute_magnetization_mub": ab,
           "site_magnetic_moments": list(s.magmoms) if s is not None and s.magmoms else None,
           "basis_drift_mev_per_atom": info["basis_drift_mev_per_atom"], "hybrid": info["hybrid"],
           "unvalidated_features": list(r.inp.unvalidated_features) if r.inp is not None else [],
           "input_notes": list(r.inp.notes) if r.inp is not None else [],
           "spin_mode_input": r.inp.spin_mode_input if r.inp is not None else None,
           "version": detect_version(r.text[:65536])}
    raw.update(symmetry_count(r.text))
    raw["exx"] = exx_loop(r.text) if r.hybrid else None             # PQ-B2 §1.4; None for a non-hybrid
    return RunFacts(outcome=Outcome(info["outcome"]), calc_kind=r.calc_kind(), error_class=info["error_class"],
                    energy_ev=None if total_ha is None else total_ha * HARTREE_TO_EV, final_structure=s,
                    scf_cycles=r.scf_cycles(), raw=raw)


# --- extract (the Q11 keys; PQ-G registers them and writes the rows) --------------------------------

def _vnorm(v) -> float:
    return math.sqrt(sum(x * x for x in v))


def _angle(u, v) -> float:
    c = sum(x * y for x, y in zip(u, v)) / (_vnorm(u) * _vnorm(v))
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def _cross(u, v):
    return [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]]


def _inverse(m):
    a, b, c = m
    det = a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0]) + a[2] * (b[0] * c[1] - b[1] * c[0])
    cols = [_cross(b, c), _cross(c, a), _cross(a, b)]
    return [[cols[j][i] / det for j in range(3)] for i in range(3)]


#: pw.x's "Starting magnetic structure" block: one "<label> <magnetization>" row per species
_START_MAG_RE = re.compile(r"^\s+Starting magnetic structure\s*\n\s+atomic species\s+magnetization\s*\n"
                           r"((?:\s+\S+\s+-?\d+\.\d+\s*\n)+)", re.M)


def starting_magnetizations(inp, text: str) -> Dict[str, float]:
    """{species label: starting magnetization}: the input's ``starting_magnetization(i)`` (i in ATOMIC_SPECIES
    order; a species without one has 0), else the output's "Starting magnetic structure" block; {} for neither."""
    if inp is not None and getattr(inp, "species", None):
        sysnl = inp.namelists.get("system", {})
        mags = {}
        for i, label in enumerate(inp.species, 1):
            v = sysnl.get("starting_magnetization(%d)" % i, sysnl.get("starting_magnetization") if i == 1 else None)
            mags[label] = float(v) if isinstance(v, (int, float)) else 0.0
        if any(mags.values()):
            return mags
    m = _START_MAG_RE.search(text or "")
    if m is None:
        return {}
    return {a: float(b) for a, b in (row.split() for row in m.group(1).strip().splitlines())}


def _spin_numbers(labels, mags: Dict[str, float]) -> List[int]:
    """spglib's species numbers: the element's, with the labels of one element kept apart only when their
    starting magnetizations differ (equal or absent: one number), so a magnetic cell gets the group of the cell
    as run (its spin arrangement) and a cell whose labels carry no moment keeps the group of its atoms."""
    seen: Dict[Tuple[int, float], int] = {}
    out = []
    for label in labels:
        z = _Z[element_of(label)]
        key = (z, round(float(mags.get(label) or 0.0), 6))
        if key not in seen:
            seen[key] = z if all(k[0] != z for k in seen) else 1000 * len(seen) + z
        out.append(seen[key])
    return out


def _spglib_groups(labels, pos, cell, pbc,
                   mags: Optional[Dict[str, float]] = None) -> Tuple[Optional[int], Optional[int]]:
    """(space group of a 3D cell, layer group of a 2D one in CRYSTAL's numbering, mace.core.layer_groups) by
    spglib, imported here only; None when absent. ``mags`` (starting_magnetizations): labels of one element
    with different starting magnetizations are different species for both calls (_spin_numbers)."""
    if pbc not in ((True, True, True), (True, True, False)):
        return None, None
    try:
        import spglib
    except ImportError:
        return None, None
    from mace.utils.spg import check_cell
    try:
        check_cell(cell, pos)
    except ValueError:
        return None, None
    inv = _inverse(cell)
    frac = [[sum(p[k] * inv[k][j] for k in range(3)) for j in range(3)] for p in pos]
    numbers = _spin_numbers(labels, mags or {})
    if pbc == (True, True, True):
        try:
            ds = spglib.get_symmetry_dataset((cell, frac, numbers), symprec=1e-3)
        except (ValueError, TypeError, RuntimeError):
            return None, None
        if ds is None:
            return None, None
        return int(getattr(ds, "number", None) or ds["number"]), None
    fn = getattr(spglib, "get_symmetry_layerdataset", None) or getattr(spglib, "get_layergroup", None)
    if fn is None:
        return None, None
    try:
        ds = fn((cell, frac, numbers), aperiodic_dir=2, symprec=1e-3)
    except (ValueError, TypeError, RuntimeError):
        return None, None
    if ds is None:
        return None, None
    # spglib numbers layer groups in the International Tables order; the database key holds CRYSTAL's
    # numbering (its centered-rectangular 16 is ITE 18), mapped by the Hermann-Mauguin symbol
    from mace.core.layer_groups import crystal_number
    get = (lambda k: ds.get(k)) if isinstance(ds, dict) else (lambda k: getattr(ds, k, None))  # noqa: E731
    return None, crystal_number(get("international"), get("number"))


def _point_group(labels, pos, pbc) -> Tuple[Optional[int], Optional[str]]:
    """(point group of a molecule in CRYSTAL's numbering, its Schoenflies symbol) by MACE's own finder
    (mace.utils.lowdim_groups.find) at the tolerance the space and layer groups are read at; (None, None)
    for a periodic cell. A relaxed molecule is mostly group 1 (C_1): few keep a symmetry to 1e-3 Å."""
    if tuple(bool(p) for p in pbc) != (False, False, False) or not len(pos):
        return None, None
    from mace.utils import lowdim_groups
    try:
        found = lowdim_groups.find(pos, [_Z[element_of(l)] for l in labels], tolerance=1e-3)
    except (ValueError, KeyError, ArithmeticError):
        return None, None
    return int(found.number), lowdim_groups.group_symbols("point", found.number)[1]


def _rod_group(labels, pos, cell, pbc) -> Tuple[Optional[int], Optional[str]]:
    """(rod group of a chain in CRYSTAL's numbering, its symbol) by MACE's own finder (mace.utils.lowdim_groups.find)
    at the tolerance the other groups are read at; (None, None) unless the cell is periodic along its first
    vector only. A relaxed chain is mostly group 1 (P 1): few keep a symmetry to 1e-3 Å."""
    if tuple(bool(p) for p in pbc) != (True, False, False) or not len(pos):
        return None, None
    from mace.utils import lowdim_groups
    try:
        found = lowdim_groups.find(pos, [_Z[element_of(l)] for l in labels], pbc=(True, False, False), cell=cell,
                                   tolerance=1e-3)
    except (ValueError, KeyError, ArithmeticError):
        return None, None
    return int(found.number), lowdim_groups.group_symbols("rod", found.number)[0]


def _structural(prefix: str, labels, pos, cell, pbc, species) -> Dict[str, Any]:
    """The lattice and structural keys of one geometry (none along a non-periodic axis)."""
    out: Dict[str, Any] = {}
    rows = [r if pbc[i] else None for i, r in enumerate(cell)]
    names = ("a", "b", "c")
    for i, n in enumerate(names):
        out["%sprimitive_%s" % (prefix, n)] = _vnorm(rows[i]) if rows[i] is not None else None
    for n, (i, j) in (("alpha", (1, 2)), ("beta", (0, 2)), ("gamma", (0, 1))):
        out["%sprimitive_%s" % (prefix, n)] = _angle(rows[i], rows[j]) if rows[i] and rows[j] else None
    dim = sum(pbc)
    vol = abs(sum(x * y for x, y in zip(cell[0], _cross(cell[1], cell[2]))))
    out["%sprimitive_cell_volume" % prefix] = vol if dim == 3 else None
    out["%sprimitive_cell_area" % prefix] = _vnorm(_cross(cell[0], cell[1])) if pbc == (True, True, False) else None
    out["%sprimitive_cell_length" % prefix] = _vnorm(cell[0]) if pbc == (True, False, False) else None
    masses = [species.get(l, (None, None))[0] for l in labels]
    out["%sdensity" % prefix] = (sum(masses) * _AMU_TO_G / (vol * 1e-24)
                                 if dim == 3 and masses and None not in masses and vol > 0 else None)
    out["atoms_in_unit_cell" if not prefix else "initial_atoms_count"] = len(labels)
    out["%satomic_positions" % prefix] = [{"element": element_of(l), "label": l, "x": p[0], "y": p[1], "z": p[2]}
                                          for l, p in zip(labels, pos)]
    return out


def _band_gaps(root) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    """(gap, alpha gap, beta gap) in eV from the XML eigenvalues and occupations (threshold 0.5)."""
    bs = root.find("output/band_structure") if root is not None else None
    if bs is None:
        return None, None, None
    lsda = (bs.findtext("lsda") or "").strip() == "true"
    nup = int(float(bs.findtext("nbnd_up") or 0)) if lsda else 0
    chans: Dict[str, Tuple[List[float], List[float]]] = {"all": ([], []), "up": ([], []), "dw": ([], [])}
    for ks in bs.findall("ks_energies"):
        e, o = _floats(ks.find("eigenvalues")), _floats(ks.find("occupations"))
        for idx, (x, w) in enumerate(zip(e, o)):
            side = 0 if w > 0.5 else 1
            chans["all"][side].append(x)
            if lsda:
                chans["up" if idx < nup else "dw"][side].append(x)

    def gap(name):
        occ, emp = chans[name]
        if not occ or not emp:
            return None
        return max(0.0, min(emp) - max(occ)) * HARTREE_TO_EV

    return gap("all"), gap("up") if lsda else None, gap("dw") if lsda else None


#: a gap below this (eV) is a numerical zero (a Dirac point or a smeared metal): stored as 0, with GAP_ZERO_NOTE
GAP_ZERO_EV = 1e-4
GAP_ZERO_NOTE = "below 0.1 meV: stored as 0"


def relaxes(out: Path) -> bool:
    """Whether the pw.x run of ``out`` is a relaxation (relax or vc-relax): the calculation kind the reader
    detects from the run (its input, else its output)."""
    return _Run(Path(out)).calc_kind() == "OPT"


def _stress(r: _Run, pbc) -> Tuple[Optional[float], Optional[List[List[float]]]]:
    """(pressure GPa, stress GPa) from the XML (Ha/bohr^3), else the last stdout block (Ry/bohr^3); none for
    0D ('mt' turns the stress off, input.f90:1368-1372); 2D in-plane, 1D sigma_xx only (Q11)."""
    if pbc == (False, False, False):
        return None, None
    m = None
    el = r.root.find("output/stress") if r.root is not None else None
    if el is not None and len(_floats(el)) == 9:
        v = _floats(el)
        m = [[v[3 * i + j] * HA_PER_BOHR3_TO_GPA for j in range(3)] for i in range(3)]
    else:
        lines = r.text.splitlines()
        at = [i for i, l in enumerate(lines) if _STRESS_HDR_RE.search(l)]
        if at:
            try:
                m = [[float(w) * HA_PER_BOHR3_TO_GPA / 2 for w in lines[at[-1] + k].split()[:3]] for k in (1, 2, 3)]
            except (IndexError, ValueError):
                m = None
            if m is not None and not all(len(row) == 3 for row in m):
                m = None
    if m is None:
        return None, None
    if pbc == (True, True, False):
        r.notes.append("2D stress: in-plane components only, " + _VACUUM_NOTE)
        return (m[0][0] + m[1][1]) / 2, [m[0][:2], m[1][:2]]
    if pbc == (True, False, False):
        r.notes.append("1D stress: σ_xx only, per the cell's cross-section, which includes vacuum in both other "
                       "directions")
        return m[0][0], [[m[0][0]]]
    return (m[0][0] + m[1][1] + m[2][2]) / 3, m


def _max_force(r: _Run) -> Optional[float]:
    """The largest per-atom force (eV/Å): XML ``<forces>`` (Ha/bohr), else the last stdout block (Ry/au)."""
    el = r.root.find("output/forces") if r.root is not None else None
    if el is not None and _floats(el) and len(_floats(el)) % 3 == 0:
        v = _floats(el)
        return max(_vnorm(v[i:i + 3]) for i in range(0, len(v), 3)) * HARTREE_TO_EV / BOHR_TO_ANGSTROM
    cut = r.text.rfind(_FORCE_HDR)
    if cut < 0:
        return None
    norms = []
    for line in r.text[cut:].splitlines()[1:]:
        m = _FORCE_RE.match(line)
        if m:
            try:
                norms.append(_vnorm([float(m.group(k)) for k in (2, 3, 4)]))
            except ValueError:
                return None
        elif norms:
            break
    return max(norms) * RY_TO_EV / BOHR_TO_ANGSTROM if norms else None


def extract(out: Path, material_id: str, calc_id: str) -> Dict[str, Any]:
    """The Q11 keys of a pw.x run (contracts/QE.md Q11; brief §1.8), each in its unit; no file and no DB row
    (PQ-G registers the keys, writes the rows and files). ``material_id`` and ``calc_id`` are the caller's."""
    r = _Run(out)
    info = r.info
    sysnl = r.system()
    pbc = r.pbc()
    ex: Dict[str, Any] = {}
    total_ha = r.total_ha()
    # dispersion: XML <total_energy><vdW_term> (Ha) for every run (E4); stdout only without XML and only for a
    # non-hybrid (the final "!!" block prints no components)
    vdw = _xfloat(r.root, "output/total_energy/vdW_term")
    has_disp = vdw is not None or bool(_DISP_BANNER_RE.search(r.text)) or \
        str(sysnl.get("vdw_corr", "none")).lower() != "none"
    is_d3 = bool(re.search(r"DFT-D3 Dispersion Correction", r.text)) or sysnl.get("vdw_corr") in D3_SPELLINGS
    if vdw is None and r.root is None and has_disp:
        if r.hybrid:
            r.notes.append("a hybrid run without its XML prints no final dispersion term")
        else:
            found = _D3_RE.findall(r.text)
            vdw = float(found[-1]) / 2 if found else None
    d3 = vdw if is_d3 else None
    ex["total_energy_plus_d3_au"] = total_ha
    ex["d3_dispersion_energy_au"] = d3
    if total_ha is None:
        ex["total_energy_au"] = None
    elif has_disp:
        ex["total_energy_au"] = None if vdw is None else total_ha - vdw
    else:
        ex["total_energy_au"] = total_ha
    ex["total_energy_corrected_au"] = total_ha          # = total incl. D3; QE has no gCP (Q11)
    for key in ("total_energy_plus_d3", "d3_dispersion_energy", "total_energy", "total_energy_corrected"):
        v = ex[key + "_au"]
        ex[key + "_ev"] = None if v is None else v * HARTREE_TO_EV
    fe = _fermi(r)
    xml_fe = None
    if r.root is not None and r.root.find("output/band_structure") is not None:
        bs = r.root.find("output/band_structure")
        xml_fe = _xfloat(bs, "highestOccupiedLevel") if (bs.findtext("occupations_kind") or "").strip() == "fixed" \
            else _xfloat(bs, "fermi_energy")
    ex["fermi_energy_au"] = xml_fe if xml_fe is not None else (None if fe.energy_ev is None
                                                                 else fe.energy_ev / HARTREE_TO_EV)
    gap, agap, bgap = _band_gaps(r.root)
    if gap is None and r.root is None:
        hl = _HOMO_LUMO_RE.findall(r.text)
        gap = max(0.0, float(hl[-1][1]) - float(hl[-1][0])) if hl else None
    ex["band_gap"], ex["alpha_band_gap"], ex["beta_band_gap"] = gap, agap, bgap
    for key in ("band_gap", "alpha_band_gap", "beta_band_gap"):
        if ex[key] is not None and 0 < ex[key] < GAP_ZERO_EV:
            ex[key], ex[key + "_note"] = 0.0, GAP_ZERO_NOTE
    tot, ab = r.magnetization()
    sp = r.spin_polarized()
    ex["spin_polarized"] = sp
    ex["magnetic_classification"] = "spin_polarized" if sp and ab is not None and ab > 0.01 else "non_magnetic"
    ex["qe_total_magnetization_mub"], ex["qe_absolute_magnetization_mub"] = tot, ab
    geo = r.geometry()
    ex["qe_site_magnetic_moments"] = list(geo[3]) if geo is not None and geo[3] else None
    ex["scf_cycles"] = r.scf_cycles()
    hybrid_outer = r.hybrid and bool(exx_loop(r.text)["outer_iterations"])
    ex["qe_scf_inner_cycles"] = r.scf_inner_cycles() if hybrid_outer else None
    if r.calc_kind() == "OPT":
        ex["optimization_converged"] = info["error_class"] in ("OPT_CONVERGED", "OPT_BASIS_DRIFT")
        conv = _classify.BFGS_CONVERGED_RE.search(r.text)
        cycles = _SCF_CYCLES_RE.findall(r.text)
        ex["optimization_cycles"] = int(conv.group(1)) if conv else (int(cycles[-1]) if cycles else None)
    else:
        ex["optimization_converged"] = ex["optimization_cycles"] = None
    ex["qe_final_max_force_ev_per_a"] = _max_force(r)
    ex["qe_final_pressure_gpa"], ex["qe_final_stress_gpa"] = _stress(r, pbc)
    ex["qe_basis_drift_mev_per_atom"] = info["basis_drift_mev_per_atom"]
    ecutwfc = sysnl.get("ecutwfc")
    ex["qe_ecutwfc_ry"] = ecutwfc
    ex["qe_ecutrho_ry"] = sysnl.get("ecutrho", 4 * ecutwfc if isinstance(ecutwfc, (int, float)) else None)
    k = r.inp.kpoints if r.inp is not None else None
    if k is None:
        ex["qe_kpoint_grid"] = None
    elif k.kind == "automatic":
        ex["qe_kpoint_grid"] = "%d %d %d %d %d %d" % (k.grid + k.shift)
    elif k.kind == "gamma":
        ex["qe_kpoint_grid"] = "gamma"
    else:
        ex["qe_kpoint_grid"] = "%s %d points" % (k.kind, len(k.points))
    ex["qe_kpoints_irreducible"] = r.kpoints_irreducible()
    ex["wall_time_s"] = r.wall_time_s()
    species = dict(r.inp.species) if r.inp is not None else {}
    space = layer = None
    point = rod = (None, None)
    if geo is not None:
        labels, pos, cell, _ = geo
        ex.update(_structural("", labels, pos, cell, pbc, species))
        space, layer = _spglib_groups(labels, pos, cell, pbc, starting_magnetizations(r.inp, r.text))
        point = _point_group(labels, pos, pbc)
        rod = _rod_group(labels, pos, cell, pbc)
    if r.inp is not None and r.inp.refusal is None:
        ex.update(_structural("initial_", r.inp.labels, r.inp.positions_A, r.inp.cell_A, pbc, species))
    ex["space_group_number"], ex["layer_group_number"] = space, layer
    ex["point_group_number"], ex["point_group_symbol"] = point
    ex["rod_group_number"], ex["rod_group_symbol"] = rod
    ex["qe_sym_ops"] = symmetry_count(r.text)["sym_ops"]
    ex["qe_unvalidated_features"] = list(r.inp.unvalidated_features) if r.inp is not None else []
    exx = exx_loop(r.text) if r.hybrid else None                     # PQ-B2's EXX loop; none for a non-hybrid
    for key in ("outer_iterations", "dexx", "est_exchange_err", "converged"):
        ex["qe_exx_" + key] = exx[key] if exx is not None else None
    ex["qe_notes"] = list(r.notes)
    return ex
