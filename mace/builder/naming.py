"""Variant tokens of Builder results (BUILDER §5, BK41-BK46; X1a-01, X1a-02, X1a-03, X1b-06).

``token = f"{r}-{h}"`` (or ``f"v{h}"`` without an allowed readable part ``r``), with ``h`` six hex digits of
``short_hash(canonical_json({"base": base, "variant": variant}))``. The token never contains the base id
(BK42): the base lives in ``BuildRecord.parent``. Residual risk (BK42, stated, not solved): where the older
substring folder lookup (``extract_core_material_name(material_id) in mat_dir.name``) is still present, a
material registered after the save whose core name is a substring of a variant's token can match the
variant's workflow folder; ``WorkflowEngine._folder_is_material`` is an exact match (the recorded id, the
exact name or ``<core>_<calc>[n]``), so the hazard holds only where the older test remains. It is the hazard
any two MACE ids have (``Co`` vs ``CoO``), not new to the Builder.

Guarded (BK3): standard library and ``mace.core`` only.
"""
from __future__ import annotations

import re
from typing import Any, Callable, Iterable, List, Mapping, Optional, Union

from mace.core.identity import canonical_json, short_hash
from mace.core.naming import CALC_WORDS, is_variant_token

__all__ = ["TECH_SEGMENTS", "TECH_SUBSTRINGS", "ELEMENTS", "MAX_SALT", "MIN_READABLE", "variant_token",
           "resalt_token", "matcher_conflicts", "readable_part", "token_passes"]

#: BK43: whole-part stop words of create_material_id_from_file and extract_core_material_name: the calc-type
#: words (mace.core.naming.CALC_WORDS, also with a number: opt2, sp10, ...), then the structure and functional words
TECH_SEGMENTS = CALC_WORDS + ("bulk", "optgeom", "crystal", "slab", "polymer", "molecule", "symm", "tz", "dz", "sz",
                              "pbe", "b3lyp", "hse06", "pbe0", "scan", "blyp", "bp86")
#: BK43: the substring rules of the same two matchers
TECH_SUBSTRINGS = ("pob", "tzvp", "dzvp", "d3", "bulk", "optgeom", "crystal", "pbe", "b3lyp")
#: The chemical element symbols, Z = 1 to 118 (stdlib data: no ase, BK42's element rule)
ELEMENTS = tuple((
    "H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr "
    "Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb "
    "Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf "
    "Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og").split())
MAX_SALT = 16                        # BK44: re-salt k = 1 ... 16, then refuse
MIN_READABLE = 3                     # GMB-Q2 (a): readable parts are at least 3 characters
_HASH_DIGITS = 6
_MAX_TOKEN = 48                      # core.naming.is_variant_token (CORE §13.2)
_MAX_READABLE = _MAX_TOKEN - 1 - _HASH_DIGITS
_ELEMENT_SET = frozenset(ELEMENTS)
_NUMBERED = re.compile(r"^(%s)\d*$" % "|".join(CALC_WORDS))
_STRIP = ("_symm", "_opt", "_sp")    # find_material_by_similarity's suffix stripping


def _formula_elements(text: str) -> Optional[set]:
    """The elements of ``text`` when it is a formula (symbols with optional counts), else None."""
    def parse(i: int, seen: frozenset) -> Optional[frozenset]:
        if i == len(text):
            return seen
        for n in (2, 1):
            sym = text[i:i + n]
            if len(sym) == n and sym in _ELEMENT_SET:
                j = i + n
                while j < len(text) and text[j].isdigit():
                    j += 1
                got = parse(j, seen | {sym})
                if got is not None:
                    return got
        return None
    found = parse(0, frozenset()) if text else None
    return set(found) if found is not None else None


def _sanitize(readable: str) -> str:
    r = re.sub(r"[^A-Za-z0-9-]+", "-", str(readable or ""))
    r = re.sub(r"-{2,}", "-", r).strip("-")
    return r[:_MAX_READABLE].rstrip("-")


def token_passes(token: str) -> bool:
    """BK43 on the whole token (``r``, ``-`` and ``h``, case-folded): no segment is a stop word and no
    stop substring occurs."""
    low = token.casefold()
    if any(s in low for s in TECH_SUBSTRINGS):
        return False
    return not any(seg in TECH_SEGMENTS or _NUMBERED.match(seg) for seg in low.split("-"))


def readable_part(readable: str, base: Optional[str]) -> str:
    """The allowed readable part ``r`` ("" when dropped): sanitized, at least 3 characters, not an element
    symbol or a formula of one or two elements, not containing ``base`` (case-sensitive), no stop word."""
    r = _sanitize(readable)
    if len(r) < MIN_READABLE:
        return ""
    els = _formula_elements(r)
    if els is not None and len(els) <= 2:
        return ""
    if base and base in r:
        return ""
    return r if token_passes(r) else ""


def _hash(base: Optional[str], variant: Mapping[str, Any], salt: int) -> str:
    obj = {"base": base, "variant": variant} if salt == 0 else {"base": base, "variant": variant, "salt": salt}
    return short_hash(canonical_json(obj), _HASH_DIGITS)


def _candidates(base: Optional[str], variant: Mapping[str, Any], r: str, start: int = 0):
    """``(salt, token)`` for k = start, start + 1, ... whose whole token passes BK43."""
    k = start
    while True:
        h = _hash(base, variant, k)
        token = f"{r}-{h}" if r else f"v{h}"
        if token_passes(token):
            yield k, token
        k += 1


def variant_token(variant: Mapping[str, Any], *, base: Optional[str], readable: str = "") -> str:
    """BK41-BK43: the token of one variant; deterministic (the first salt whose token passes is fixed by
    the inputs). ``base`` is never None for a sourced build (the source's material id, else its
    ``structure_fingerprint``)."""
    token = next(_candidates(base, variant, readable_part(readable, base)))[1]
    assert is_variant_token(token), token
    return token


def matcher_conflicts(token: str, existing: Iterable[str]) -> List[str]:
    """BK45: the names in ``existing`` the token would be confused with: equal case-folded, either a
    substring of the other, or either a prefix of the other after ``find_material_by_similarity``'s
    ``_symm``/``_opt``/``_sp`` stripping (case-sensitive, as the matchers are). ``existing`` holds every name
    a getter can resolve: material ids, file stems, and the ``material_aliases.alias`` values (X1b-06), all
    treated alike."""
    def strip(s: str) -> str:
        for suffix in _STRIP:
            s = s.replace(suffix, "")
        return s

    out: List[str] = []
    t, ts = token, strip(token)
    for e in existing:
        if e in out:
            continue
        es = strip(e)
        if (e.casefold() == t.casefold() or e in t or t in e or ts.startswith(es) or es.startswith(ts)):
            out.append(e)
    return out


def resalt_token(base: Optional[str], variant: Mapping[str, Any], *, readable: str = "",
                 taken: Iterable[str] = (), conflicts: Union[None, Iterable[str], Callable[[str], bool]] = None,
                 max_salt: int = MAX_SALT) -> Optional[str]:
    """BK44/BK45's one ladder: the first token, else drop ``r`` (``v{h}``), else re-salt ``k = 1 ...
    max_salt``, else None (the caller refuses). A longer hash is never used. ``taken``: the case-folded
    tokens already used (within a job, existing ids); ``conflicts``: existing names for
    ``matcher_conflicts`` or a predicate that says a token conflicts."""
    used = {t.casefold() for t in taken}
    if callable(conflicts):
        clash = conflicts
    else:
        names = list(conflicts or ())
        clash = lambda tok: bool(matcher_conflicts(tok, names))   # noqa: E731

    def ok(tok: str) -> bool:
        return tok.casefold() not in used and not clash(tok)

    r = readable_part(readable, base)
    if r:
        first = next(_candidates(base, variant, r))[1]
        if ok(first):
            return first
    for k, tok in _candidates(base, variant, ""):
        if k > max_salt:
            return None
        if ok(tok):
            return tok
    return None
