"""Naming grammar of run file names (CORE contract §13; SPEC §5.7; decisions 9 and 39).

    <material>_<class>_<code>_<calc>_<method>[_<basis>][_<tag>...]       e.g. SOD_dft_crys_opt_HSEsol3c

* ``parse_name``: a file stem -> ``NameParts`` (N1: the leftmost class/code/calc/method window), else ``None``.
  With the run record's ``name_tokens`` and ``written_slots`` it reads a reduced name: the omitted values
  come from the record, never from a guess.
* ``format_name``: ``NameParts`` -> ``FormattedName``. The material is always written and always first, and
  the name is read back before it is returned (N2); an omitted slot is written back when another run
  would get the same name (N3, the collision guard).
* ``token_policy``, ``effective_omit``, ``auto_omitted``: which slots a new name writes (N5; default
  ``legacy``, the code's own names).
* ``is_variant_token``: a Builder variant token, ``[A-Za-z0-9-]{1,48}``.

The material may hold ``_`` (no escaping): the leftmost window decides, and ``format_name`` refuses a
material that would read back otherwise. Slot tokens read case-insensitively and come back in canonical
spelling; the material and the method keep their case. Names written before this grammar (CRYSTAL keeps
them in 1.1.7, N6) do not parse here and keep the legacy material id rule. The vocabularies are closed:
adding a value is a reviewed change.

Stdlib only; nothing here imports another MACE module.
"""
import re
from dataclasses import dataclass, field, replace
from typing import FrozenSet, Iterable, Optional, Sequence, Tuple

__all__ = ["SLOTS", "OPTIONAL_SLOTS", "CLASS_TOKENS", "FF_CLASSES", "CODE_VOCAB", "RESERVED_CODE_TOKENS",
           "CODE_TOKENS", "BASIS_TOKENS", "FF_METHODS", "CALC_WORDS", "CALC_RE", "METHOD_RE", "TAG_RE", "MATERIAL_RE",
           "REASON", "NameParts", "FormattedName", "parse_name", "format_name", "TokenPolicy",
           "token_policy", "effective_omit", "auto_omitted", "is_variant_token"]

SLOTS = ("material", "class", "code", "calc", "method", "basis", "tag")
OPTIONAL_SLOTS = SLOTS[1:]                       # every slot a name may omit

CLASS_TOKENS = frozenset({"dft", "hf", "post", "xtb", "dftb", "mlip", "ff", "md"})
FF_CLASSES = frozenset({"ff", "md"})             # their method is a force-field token (FF_METHODS)
CODE_VOCAB = frozenset({"crys", "qe", "lmp"})    # CRYSTAL, Quantum ESPRESSO, LAMMPS
# Rejected like an unknown token until a code that writes grammar names claims one.
RESERVED_CODE_TOKENS = frozenset({"gmx", "gulp", "raspa", "pyscf", "g16", "xtb", "dftb", "ase", "crest", "vasp",
                                  "cp2k", "aims", "abacus"})
# code name -> code token, so names parse without importing a backend (CORE §13.3)
CODE_TOKENS = {"crystal": "crys", "qe": "qe", "lammps": "lmp"}
# a token after the method is the basis only when listed here; the QE PseudoDojo NC SR families
# v0.4 and v0.5 (QE.md QC16; never pdnc10)
BASIS_TOKENS = frozenset({"pdnc04", "pdnc05"})
FF_METHODS = frozenset({"UFF", "UFF4MOF"})       # force-field method tokens (LAMMPS.md LK7)

#: the calc-type words of run names, each with an optional run number (opt2, sp10): one table for the grammar's calc
#: token (CALC_RE), the 1.1.6 name parser's stop words (mace.database.materials.create_material_id_from_file) and the
#: calc part of the builder's stop words (mace.builder.naming.TECH_SEGMENTS); each keeps its own other words
CALC_WORDS = ("sp", "opt", "freq", "band", "doss", "transport", "tau", "charge", "potential", "chgpot", "orbitals",
              "elastic", "eos", "qha", "cphf", "phonopy", "coop", "xfac", "spolbp")

CALC_RE = re.compile(
    r"(?P<base>" + "|".join(CALC_WORDS) + r")(?P<n>\d*)"
    r"|(?P<ens>nve|nvt|npt|nph|muvt|osm)(?:(?P<t>\d+(?:p\d+)?)K)?(?:(?P<p>\d+(?:p\d+)?)(?P<unit>bar|GPa))?"
    r"(?:-(?P<bias>metad|umb))?"
    r"|(?P<train>train)", re.IGNORECASE | re.ASCII)
METHOD_RE = re.compile(r"[A-Za-z0-9+-]+")
TAG_RE = re.compile(r"[A-Za-z0-9-]+")
MATERIAL_RE = re.compile(r"[A-Za-z0-9-]+(?:_[A-Za-z0-9-]+)*")

REASON = "another run in this folder or the database differs only in %s"

_FORMS = ("full", "reduced")
_EXACT = frozenset({"material", "method"})       # compared with their case; every other slot without it


def _listed(values) -> str:
    return ", ".join(sorted(values)) or "none in this version"


def _canonical_calc(tok: str) -> Optional[str]:
    """The canonical spelling of a calc token (lowercase; the units ``K``, ``bar``, ``GPa``), else ``None``."""
    m = CALC_RE.fullmatch(tok)
    if m is None:
        return None
    if m.group("train") is not None:
        return "train"
    if m.group("base") is not None:
        return m.group("base").lower() + m.group("n")
    out = m.group("ens").lower()
    if m.group("t") is not None:
        out += m.group("t").lower() + "K"
    if m.group("p") is not None:
        out += m.group("p").lower() + ("bar" if m.group("unit").lower() == "bar" else "GPa")
    if m.group("bias") is not None:
        out += "-" + m.group("bias").lower()
    return out


@dataclass(frozen=True)
class NameParts:
    """The slots of one grammar name. ``form`` says how a name was read ("full" or "reduced"); it is not
    part of equality or the hash, so the full and the reduced name of one run give equal parts."""
    material: str
    cls: str
    code: str
    calc: str
    method: str
    basis: Optional[str] = None
    tags: Tuple[str, ...] = ()
    form: str = field(default="full", compare=False)

    def __post_init__(self):
        for name in ("material", "cls", "code", "calc", "method", "form"):
            if type(getattr(self, name)) is not str:
                raise ValueError("N0: NameParts.%s must be a str, got %r" % (name, getattr(self, name)))
        if self.basis is not None and type(self.basis) is not str:
            raise ValueError("N0: NameParts.basis must be None or a str, got %r" % (self.basis,))
        if type(self.tags) is not tuple or not all(type(t) is str for t in self.tags):
            raise ValueError("N0: NameParts.tags must be a tuple of str, got %r" % (self.tags,))
        if self.form not in _FORMS:
            raise ValueError("N0: NameParts.form must be one of %s, got %r" % (", ".join(_FORMS), self.form))
        if not MATERIAL_RE.fullmatch(self.material):
            raise ValueError("N0: material %r must be letters, digits and '-' in parts joined by single '_'"
                             % (self.material,))
        if self.cls not in CLASS_TOKENS:
            raise ValueError("N0: class %r is not one of %s" % (self.cls, _listed(CLASS_TOKENS)))
        if self.code not in CODE_VOCAB:
            raise ValueError("N0: code token %r is not one of %s" % (self.code, _listed(CODE_VOCAB)))
        if _canonical_calc(self.calc) != self.calc:
            raise ValueError("N0: calc %r is not a calc token in canonical spelling (lowercase; units K, bar, "
                             "GPa; 'p' as the decimal mark)" % (self.calc,))
        if not METHOD_RE.fullmatch(self.method):
            raise ValueError("N0: method %r must be letters, digits, '+' and '-'" % (self.method,))
        if self.cls in FF_CLASSES and self.method not in FF_METHODS:
            raise ValueError("N0: class %r needs a force-field method (%s), got %r"
                             % (self.cls, _listed(FF_METHODS), self.method))
        if self.basis is not None and self.basis not in BASIS_TOKENS:
            raise ValueError("N0: basis %r is not one of %s" % (self.basis, _listed(BASIS_TOKENS)))
        for tag in self.tags:
            if not TAG_RE.fullmatch(tag):
                raise ValueError("N0: tag %r must be letters, digits and '-'" % (tag,))
        if self.tags and self.tags[0].lower() in BASIS_TOKENS:
            raise ValueError("N0: the first tag %r would read back as the basis" % (self.tags[0],))

    def tokens(self) -> Tuple[Tuple[str, str], ...]:
        """(slot, value) pairs for ``RunRecord.name_tokens``: the five mandatory slots, the basis when set,
        one ``("tag", t)`` per tag in order."""
        out = [("material", self.material), ("class", self.cls), ("code", self.code), ("calc", self.calc),
               ("method", self.method)]
        if self.basis is not None:
            out.append(("basis", self.basis))
        out.extend(("tag", t) for t in self.tags)
        return tuple(out)

    @classmethod
    def from_tokens(cls, pairs: Iterable[Sequence[str]], *, form: str = "full") -> "NameParts":
        """The inverse of ``tokens``; ``ValueError`` on a missing, repeated or unknown slot."""
        single, tags = {}, []
        for slot, value in pairs:
            if slot not in SLOTS:
                raise ValueError("N0: unknown slot %r in name tokens (slots: %s)" % (slot, ", ".join(SLOTS)))
            if slot == "tag":
                tags.append(value)
            elif slot in single:
                raise ValueError("N0: slot %r appears twice in name tokens" % (slot,))
            else:
                single[slot] = value
        missing = [s for s in SLOTS[:5] if s not in single]
        if missing:
            raise ValueError("N0: name tokens lack the slot(s) %s" % ", ".join(missing))
        return cls(single["material"], single["class"], single["code"], single["calc"], single["method"],
                   single.get("basis"), tuple(tags), form)


@dataclass(frozen=True)
class FormattedName:
    name: str
    written_slots: Tuple[str, ...]
    written_back: Tuple[Tuple[str, str], ...]    # (slot, reason) restored by the collision guard


def _value(parts: NameParts, slot: str):
    if slot == "class":
        return parts.cls
    if slot == "tag":
        return parts.tags
    return getattr(parts, slot)


def _written(parts: NameParts, omitted) -> Tuple[str, ...]:
    """The slots a name of ``parts`` writes: the material, then every slot not omitted that holds a value."""
    return ("material",) + tuple(s for s in OPTIONAL_SLOTS if s not in omitted and _value(parts, s))


def _labeled(parts: NameParts, written) -> list:
    """The ``_``-separated tokens of the name, each with its slot."""
    out = [("material", t) for t in parts.material.split("_")]
    for slot in written[1:]:
        if slot == "tag":
            out.extend(("tag", t) for t in parts.tags)
        else:
            out.append((slot, _value(parts, slot)))
    return out


def _slot_set(written_slots) -> Optional[FrozenSet[str]]:
    if isinstance(written_slots, str):
        return None
    try:
        slots = frozenset(written_slots)
    except TypeError:
        return None
    if not all(isinstance(s, str) and s in SLOTS for s in slots):
        return None
    return slots


def _parse_full(stem: str) -> Optional[NameParts]:
    """N1: the leftmost window ``i >= 1`` with class, code, calc and a method; the rest is basis and tags."""
    if not stem.isascii():
        return None
    toks = stem.split("_")
    for i in range(1, len(toks) - 3):
        cls, code, calc, method = toks[i].lower(), toks[i + 1].lower(), _canonical_calc(toks[i + 2]), toks[i + 3]
        if cls not in CLASS_TOKENS or code not in CODE_VOCAB or calc is None or not METHOD_RE.fullmatch(method):
            continue
        if cls in FF_CLASSES and method not in FF_METHODS:
            continue
        break
    else:
        return None
    material, rest, basis = "_".join(toks[:i]), toks[i + 4:], None
    if rest and rest[0].lower() in BASIS_TOKENS:
        basis, rest = rest[0].lower(), rest[1:]
    if not MATERIAL_RE.fullmatch(material) or not all(TAG_RE.fullmatch(t) for t in rest):
        return None
    try:
        return NameParts(material, cls, code, calc, method, basis, tuple(rest))
    except ValueError:
        return None


def parse_name(stem: str, *, record: Optional[Sequence[Tuple[str, str]]] = None,
               written_slots: Optional[Sequence[str]] = None) -> Optional[NameParts]:
    """The parts of a grammar name, or ``None``; never raises on a str and never guesses.

    Without ``record``: the N1 parse of a full name (with ``written_slots`` too, it is kept only when the
    name writes exactly those slots). With ``record`` (``RunRecord.name_tokens``) and ``written_slots``:
    the record's parts when ``stem`` is the name of their written slots (form "reduced" when a slot holding
    a value is omitted), else ``None``. With ``record`` alone: the full parse when it equals the record."""
    if not isinstance(stem, str):
        raise TypeError("parse_name: stem must be a str, got %s" % type(stem).__name__)
    if record is None:
        parts = _parse_full(stem)
        if parts is None or written_slots is None:
            return parts
        return parts if _slot_set(written_slots) == frozenset(_written(parts, ())) else None
    try:
        rec = NameParts.from_tokens(record)
    except (TypeError, ValueError):
        return None
    if written_slots is None:
        parts = _parse_full(stem)
        return parts if parts == rec else None
    slots = _slot_set(written_slots)
    if slots is None or "material" not in slots or not stem.isascii():
        return None
    omitted = frozenset(OPTIONAL_SLOTS) - slots
    want, got = _labeled(rec, _written(rec, omitted)), stem.split("_")
    if len(got) != len(want):
        return None
    for tok, (slot, value) in zip(got, want):
        if tok != value and (slot in _EXACT or tok.lower() != value.lower()):
            return None
    reduced = any(_value(rec, s) for s in omitted)
    return replace(rec, form="reduced" if reduced else "full")


def _check_omit(omit) -> FrozenSet[str]:
    if isinstance(omit, str):
        raise ValueError("N2: omit must be a set of slot names, got the str %r" % (omit,))
    try:
        slots = frozenset(omit)
    except TypeError:
        raise ValueError("N2: omit must be a set of slot names, got %r" % (omit,)) from None
    if "material" in slots:
        raise ValueError("N2: the material is always written; it cannot be omitted (slots that can: %s)"
                         % ", ".join(OPTIONAL_SLOTS))
    bad = [s for s in slots if not (isinstance(s, str) and s in OPTIONAL_SLOTS)]
    if bad:
        raise ValueError("N2: unknown slot(s) %s in omit (slots that can be omitted: %s)"
                         % (", ".join(sorted(repr(s) for s in bad)), ", ".join(OPTIONAL_SLOTS)))
    return slots


def _check_reads_back(name: str, parts: NameParts, written: Tuple[str, ...]) -> None:
    """N2: the name reads back as ``parts`` through its record, and without it as ``parts`` (a full name)
    or as nothing or the same material (a reduced name)."""
    back = parse_name(name, record=parts.tokens(), written_slots=written)
    if back != parts:
        raise ValueError("N2: %r cannot be written: it reads back as %r" % (name, back))
    plain = parse_name(name)
    if written == _written(parts, ()):
        if plain != parts:
            raise ValueError("N2: %r cannot be written: it reads back as %r" % (name, plain))
    elif plain is not None and plain.material != parts.material:
        raise ValueError("N2: %r cannot be written: without its record it reads as material %r, not %r"
                         % (name, plain.material, parts.material))


def _folded(value):
    if isinstance(value, tuple):
        return tuple(t.lower() for t in value)
    return value.lower() if isinstance(value, str) else value


def _clashes(other: NameParts, parts: NameParts, written: Tuple[str, ...]) -> bool:
    """Another run (not equal to ``parts``) of the same material with the same values on every written slot;
    those compare without case, since a file system may ignore it."""
    return (other != parts and other.material == parts.material
            and all(_folded(_value(other, s)) == _folded(_value(parts, s)) for s in written))


def format_name(parts: NameParts, *, omit: FrozenSet[str] = frozenset(),
                existing: Iterable[NameParts] = ()) -> FormattedName:
    """The name of ``parts`` without the ``omit`` slots; ``ValueError("N2: ...")`` when it cannot be written
    (the caller sanitizes the material and retries).

    ``existing``: the parsed names of the target folder and the database (read once; no I/O here). An entry
    equal to ``parts`` is the same run, never a clash: reruns are the caller's decision and nothing is
    renamed. An omitted slot that holds no value is never written back."""
    if not isinstance(parts, NameParts):
        raise TypeError("format_name: parts must be NameParts, got %s" % type(parts).__name__)
    omitted = set(_check_omit(omit))
    others = tuple(existing)
    if not all(isinstance(e, NameParts) for e in others):
        raise TypeError("format_name: existing must hold NameParts (the parsed names of the folder and the "
                        "database)")
    written_back = []
    while True:
        # N3: one omitted slot back per round, in grammar order, while another run would get this name.
        written = _written(parts, omitted)
        clashes = [e for e in others if _clashes(e, parts, written)]
        slot = next((s for s in OPTIONAL_SLOTS if s in omitted and _value(parts, s)
                     and any(_value(e, s) != _value(parts, s) for e in clashes)), None)
        if slot is None:
            break
        omitted.discard(slot)
        written_back.append((slot, REASON % slot))
    name = "_".join(t for _, t in _labeled(parts, written))
    _check_reads_back(name, parts, written)
    return FormattedName(name, written, tuple(written_back))


# --- which slots a name writes (N5) ---------------------------------------------------------------

POLICY_WORDS = ("legacy", "full", "auto")
MATERIAL_ADDED = "material is always written (added)"
VARIANT_RE = re.compile(r"[A-Za-z0-9-]{1,48}")


@dataclass(frozen=True)
class TokenPolicy:
    mode: str                                    # "legacy" | "full" | "auto" | "list"
    slots: Tuple[str, ...]                       # "full": SLOTS; "list": the slots written, "material" first
    origin: str                                  # "flag" | "profile" | "site" | "default"
    notes: Tuple[str, ...] = ()


def _refuse_policy(value, origin: str, why: str):
    raise ValueError("N5: naming tokens %r (%s) %s; use legacy, full, auto or a comma list of the slots %s"
                     % (value, origin, why, ", ".join(SLOTS)))


def _policy(value: str, origin: str) -> TokenPolicy:
    if not isinstance(value, str):
        raise TypeError("token_policy: the %s value must be a str or None, got %s" % (origin, type(value).__name__))
    word = value.strip().lower()
    if word in POLICY_WORDS:
        return TokenPolicy(word, SLOTS if word == "full" else (), origin)
    if not word:
        _refuse_policy(value, origin, "is empty")
    items = [s.strip() for s in word.split(",")]
    bad = [s for s in items if s not in SLOTS]
    if bad:
        _refuse_policy(value, origin, "names no slot %s" % ", ".join(repr(s) for s in bad))
    notes = () if "material" in items else (MATERIAL_ADDED,)
    return TokenPolicy("list", tuple(s for s in SLOTS if s in items or s == "material"), origin, notes)


def token_policy(profile: Optional[str], site: Optional[str], flag: Optional[str]) -> TokenPolicy:
    """The naming tokens setting: ``flag`` (``--name-tokens``) over the profile over ``site.toml``; ``None``
    is unset and unset everywhere is ``legacy``. Only the value that wins is read. ``ValueError("N5: ...")``
    for an empty value, an unknown word or an unknown slot."""
    for origin, value in (("flag", flag), ("profile", profile), ("site", site)):
        if value is not None:
            return _policy(value, origin)
    return TokenPolicy("legacy", (), "default")


def effective_omit(policy: TokenPolicy, *, has_legacy_names: bool,
                   auto_omitted: FrozenSet[str] = frozenset()) -> Optional[FrozenSet[str]]:
    """The slots a new name omits, or ``None`` for "use the code's legacy names" (``legacy`` for a code that
    has them). A code without legacy names writes full names under ``legacy`` and ``auto`` in 1.1.7."""
    auto = _check_omit_policy(auto_omitted)
    if policy.mode == "full":
        return frozenset()
    if policy.mode == "list":
        return frozenset(OPTIONAL_SLOTS) - frozenset(policy.slots)
    if policy.mode == "legacy":
        return None if has_legacy_names else frozenset()
    if policy.mode == "auto":
        return auto if has_legacy_names else frozenset()
    raise ValueError("N5: unknown token policy mode %r (modes: legacy, full, auto, list)" % (policy.mode,))


def _check_omit_policy(slots) -> FrozenSet[str]:
    try:
        return _check_omit(slots)
    except ValueError as exc:
        raise ValueError("N5: " + str(exc)[len("N2: "):]) from None


def auto_omitted(enabled_codes: Iterable[str], enabled_classes: Iterable[str]) -> FrozenSet[str]:
    """``auto``'s omitted slots (inert in 1.1.7): ``code`` when exactly one distinct code name is enabled,
    ``class`` when exactly one distinct class is. Names are not looked up, so an unknown or hidden code
    counts as one more code and keeps the slot. The calc and the method are never omitted."""
    if isinstance(enabled_codes, str) or isinstance(enabled_classes, str):
        raise TypeError("auto_omitted: pass the enabled code names and classes as collections, not a str")
    out = set()
    if len(set(enabled_codes)) == 1:
        out.add("code")
    if len(set(enabled_classes)) == 1:
        out.add("class")
    return frozenset(out)


def is_variant_token(tok: str) -> bool:
    """A Builder variant token: 1 to 48 letters, digits and '-'."""
    return type(tok) is str and VARIANT_RE.fullmatch(tok) is not None
