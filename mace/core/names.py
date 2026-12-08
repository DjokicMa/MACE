"""Run names for inputs that share a name (one rule for every place that writes several inputs).

Every input of a request runs under a name of its own, settled before anything is written:

* A name only one input has stays as it is (``plan`` returns it unchanged and ``acted`` stays False).
* Inputs whose key is the same without case (``fold``) form a group; each member gets a part that tells
  it apart: the nearest folder that differs, or, inside one folder, the part of the file name that differs.
* The run name must read back as itself through every file name a route builds on it (``FORMS``); a
  group that fails with ``_`` is joined with ``-``; a member that still fails, or whose part is empty or
  repeats, takes ``<key>_s<6 hex>`` from the sha256 of its bytes and its path in the group.
* No input is ever dropped or folded into another: byte-identical inputs are noted (``identical_to``).

The key is what the target is named by: ``name`` (the material id rule) for a material target, ``stem``
(or the stem the site writes) for a file target. A folder the rule writes into keeps a small record of
which input wrote which file (``record``, ``RECORD_FILE``), never in a folder MACE stages for itself
(``is_stage``).

Standard library only; the material id rule is imported when ``name`` is first called.
"""
import contextlib
import errno
import hashlib
import json
import os
import re
import sys
import tempfile
import textwrap
import threading
import time
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Mapping, NamedTuple, Optional, Tuple

from mace.core.calc_types import kinds
from mace.core.identity import material_id_from_file
from mace.core.naming import MATERIAL_RE

__all__ = ["name", "stem", "fold", "plan", "run_name", "distinct", "same_input", "table", "rows", "parse_names",
           "is_stage", "passes", "locked", "record", "NamePlan", "NameRow", "Form", "FORMS", "STAGE_ENV",
           "RECORD_FILE", "RECORD_SCHEMA", "PART_MAX", "NAME_MAX_BYTES", "EXT_ROOM", "WHY_FOLDER", "WHY_REST",
           "WHY_TAKEN", "WHY_IDENTICAL", "WHY_WORKFLOW", "WHY_USER", "WHY_FIRST_STEP", "WHY_SETTINGS",
           "WHY_CONTINUES", "REFUSE_READ_AS", "REFUSE_TWO_INPUTS"]

STAGE_ENV = "MACE_NAMES_STAGE"
RECORD_FILE = ".mace_names.json"
RECORD_SCHEMA = "mace.names/1"
PART_MAX = 32               # the part added to a name is cut to this many characters
NAME_MAX_BYTES = 255        # a file name (one path component) on every file system MACE runs on
EXT_ROOM = len(".mace.json")  # the longest ending written after a run name (the sidecar's; .handoff, .final.cif fit)
LOCK_TIMEOUT = 10.0

# The Why column (the run name's reason). T-N2: a group; T-N3: added to a copy's Why; T-N5: a given name;
# T-N14: a step row of two decks of one material.
WHY_FOLDER = "{k} files are named {name}: each gets its folder"
WHY_REST = "{k} files are named {name}: each gets the rest of its file name"
WHY_TAKEN = "{name} is already used here by another input"
WHY_IDENTICAL = "identical to {path}"
WHY_WORKFLOW = "named in the workflow file"
WHY_USER = "named by you"
WHY_FIRST_STEP = "{TYPE}: the first step"
WHY_SETTINGS = "{TYPE}: the settings of the {TYPE} step; it runs on the optimized structure"
WHY_CONTINUES = "{TYPE}: continues {a}'s finished run as the {TYPE} step"

# T-N10: a given name that is refused
REFUSE_READ_AS = 'the name "{given}" would be read as the material "{read}"; choose another'
REFUSE_TWO_INPUTS = "two inputs are named {name} ({a}, {b})"
REFUSE_CHARACTERS = 'the name "{given}" can hold only letters, digits, "-" and "_"; choose another'
REFUSE_OWNED = 'the name "{given}" belongs to {source} here; choose another'
REFUSE_NOT_PAIR = '"{value}" is not FILE=NAME'
REFUSE_NOT_INPUT = "{file} is not one of the inputs"
REFUSE_NAMED_TWICE = "{file} is named twice ({a}, {b})"
REFUSE_LISTED_TWICE = "{file} is listed twice"


# --- keys ------------------------------------------------------------------------------------------

def name(path) -> str:
    """The material name of a file: the material id rule (``create_material_id_from_file``), nothing else."""
    return material_id_from_file(str(path))


def stem(path) -> str:
    """The file name without its last suffix: the key of a file target."""
    return Path(path).stem


def fold(s: str) -> str:
    """``s`` without case (and in one Unicode form): how two names are compared everywhere."""
    return unicodedata.normalize("NFC", s).casefold()


def _resolved(path) -> str:
    return str(Path(path).resolve())


def _absolute(path) -> str:
    return os.path.normpath(os.path.abspath(str(path)))


# --- the file names a route builds on a run name ---------------------------------------------------

class Form(NamedTuple):
    """One file name a route builds on a run name. ``build(run_name)`` gives the name without its ending
    (``EXT_ROOM`` is added for the length); ``reads_back``: the material id rule must read it as the run
    name; ``grammar``: a name in the naming grammar, built only on a name that fits ``MATERIAL_RE``."""
    label: str
    build: Callable[[str], str]
    reads_back: bool = True
    grammar: bool = False


_STEP_TYPES = tuple(k.name.lower() for k in kinds(domains={"electronic"}))   # the workflow's calculation types
_BRANCHES = tuple(range(1, 25))          # a magnetic-order fan-out's branches, _f1 to _f24
_DECK_TAIL = "_BULK_OPTGEOM_symm_PBE-D3_POB-TZVP-REV2"                  # a converted deck: dimension, type, ...
_FOLLOW_TAIL = "_sp_PBE-D3_optimized"                                     # its follow-up deck's addition
_SOC_TAIL = "_BULK_OPTGEOM_symm_PBE-D3_SOC_POB-TZVP-REV2_sp_PBE-D3_soc_optimized"   # the longest of them
_GRAMMAR = ("dft_qe_opt_PBE", "dft_qe_sp_PBE_pdnc04", "dft_crys_opt_HSEsol3c", "md_lmp_nvt300K_UFF",
            "mlip_lmp_npt300K1bar_MACE-MP-0", "ff_lmp_opt_UFF4MOF")


def _form(label, text, **kw):
    return Form(label, lambda n, _t=text: n + _t, **kw)


def _forms() -> Tuple[Form, ...]:
    out = [Form("bare", lambda n: n)]
    for t in ("opt", "sp", "sp2", "band", "doss", "freq", "phonon_band", "phonon_dos", "opt_optimized",
              "spolbp_pol", "opt_band", "opt_doss", "sp_band", "sp_doss", "sp_transport",
              "sp_charge+potential", "opt_elastcon_PBE", "opt_ph222_PBE"):
        out.append(_form("_" + t, "_" + t))
    out.append(_form("converted deck", _DECK_TAIL))
    out.append(_form("follow-up deck", _DECK_TAIL + _FOLLOW_TAIL))
    out.append(_form("follow-up of an output", "_opt" + _FOLLOW_TAIL))
    for t in _STEP_TYPES:
        for n in ("", "2"):
            out.append(_form("step %s%s" % (t, n), "_%s%s" % (t, n)))
            for i in _BRANCHES:
                out.append(_form("step %s%s branch %d" % (t, n, i), "_%s%s_f%d" % (t, n, i)))
    for g in _GRAMMAR:
        out.append(_form("grammar " + g, "_" + g, grammar=True))
        out.append(_form("grammar final " + g, "_%s.final" % g, grammar=True))
        for i in _BRANCHES:
            out.append(_form("grammar %s branch %d" % (g, i), "_%s_f%d" % (g, i), grammar=True))
    out.append(_form("job log", "-1234567890_99999", reads_back=False))
    out.append(_form("step folder", "_charge+potential99_f24", reads_back=False))
    out.append(_form("two-component follow-up deck", _SOC_TAIL, reads_back=False))
    return tuple(out)


FORMS: Tuple[Form, ...] = _forms()
_LONGEST = max(len(f.build("").encode("utf-8")) for f in FORMS) + EXT_ROOM


def _read_as(run_name: str) -> Optional[str]:
    """What the material id rule reads instead of ``run_name`` in the first form that does not read back."""
    grammar = MATERIAL_RE.fullmatch(run_name) is not None
    for f in FORMS:
        if not f.reads_back or (f.grammar and not grammar):
            continue
        got = name(f.build(run_name) + ".out")
        if got != run_name:
            return got
    return None


def passes(run_name: str, part: Optional[str] = None, *, material: bool = True) -> bool:
    """Whether a run name can be used: on a material target the added ``part`` fits ``MATERIAL_RE`` (the
    whole name when ``part`` is None) and every form of ``FORMS`` reads back as ``run_name``; on a file
    target only the length is checked. Every target: the longest form fits ``NAME_MAX_BYTES``."""
    if _longest(run_name) > NAME_MAX_BYTES:
        return False
    if not material:
        return True
    if MATERIAL_RE.fullmatch(run_name if part is None else part) is None:
        return False
    return _read_as(run_name) is None


def _longest(run_name: str) -> int:
    return len(run_name.encode("utf-8")) + _LONGEST


# --- the part that tells a member apart --------------------------------------------------------------

def _clean(part: str, limit: int = PART_MAX) -> str:
    part = re.sub(r"-+", "-", re.sub(r"[^A-Za-z0-9-]", "-", part)).strip("-")
    return part[:max(limit, 1)].strip("-")


def _ancestor(dirs: List[str]) -> str:
    try:
        return os.path.commonpath(dirs)
    except ValueError:              # two drives: no common folder
        return ""


def _chains(paths: List[str]) -> Tuple[str, Dict[str, List[str]]]:
    """The group's common folder and, per member, that folder's own name followed by the folders below it."""
    dirs = {p: os.path.dirname(_absolute(p)) for p in paths}
    top = _ancestor(list(dirs.values()))
    out = {}
    for p, d in dirs.items():
        rel = os.path.relpath(d, top) if top else d
        below = [] if rel == os.curdir else [c for c in Path(rel).parts if c not in (os.sep, "")]
        out[p] = [os.path.basename(top)] + below if top else below
    return top, out


def _folder_parts(paths: List[str]) -> Dict[str, str]:
    """The nearest folder that differs within the group; while any two members agree, the next folder up
    is put in front for the whole group."""
    _, chains = _chains(paths)
    depth = max(len(c) for c in chains.values())

    def at(p, k):
        c = chains[p]
        return c[-k] if k <= len(c) else None

    start = next((k for k in range(1, depth + 1) if len({fold(at(p, k) or "") for p in paths}) > 1), 1)
    top = start
    while True:
        parts = {p: "-".join(at(p, k) for k in range(top, start - 1, -1) if at(p, k)) for p in paths}
        folded = [fold(v) for v in parts.values()]
        if len(set(folded)) == len(folded) or top >= depth:
            return parts
        top += 1


def _rest_parts(paths: List[str]) -> Dict[str, str]:
    """Inside one folder: the tokens in which the stems differ; one stem with two suffixes: the suffix."""
    stems = {p: Path(p).stem for p in paths}
    if len({fold(s) for s in stems.values()}) == 1:
        return {p: Path(p).suffix.lstrip(".") for p in paths}
    toks = {p: s.split("_") for p, s in stems.items()}
    shortest = min(len(t) for t in toks.values())
    head = 0
    while head < shortest and len({fold(t[head]) for t in toks.values()}) == 1:
        head += 1
    tail = 0
    while tail < shortest - head and len({fold(t[len(t) - 1 - tail]) for t in toks.values()}) == 1:
        tail += 1
    return {p: "_".join(t[head:len(t) - tail]) for p, t in toks.items()}


def _hash_bytes(h, path) -> bool:
    """Feed the file's bytes to ``h``; False when it cannot be read."""
    try:
        with open(path, "rb") as fh:
            for block in iter(lambda: fh.read(1 << 20), b""):
                h.update(block)
    except OSError:
        return False
    return True


def _digest(path: str, top: str) -> str:
    """The hash form's digits: the member's bytes (none when it cannot be read) and its path in the group."""
    h = hashlib.sha256()
    _hash_bytes(h, path)
    rel = os.path.relpath(_absolute(path), top) if top else _absolute(path)
    h.update(b"\0" + Path(rel).as_posix().encode("utf-8"))
    return h.hexdigest()


def _hash_name(base: str, digest: str, used, material: bool) -> str:
    """``<base>_s<6 hex>``: the window moves along the digest until the name passes and is not used; then a
    counter (``-2``, ``-3``, ...) on the first window that passes. The loop always ends."""
    windows = [digest[i:i + 6] for i in range(len(digest) - 5)]
    good = []
    for w in windows:
        cand = "%s_s%s" % (base, w)
        if passes(cand, "s" + w, material=material):
            if fold(cand) not in used:
                return cand
            good.append(w)
    w = good[0] if good else windows[0]
    n = 2
    while fold("%s_s%s-%d" % (base, w, n)) in used:
        n += 1
    return "%s_s%s-%d" % (base, w, n)


def _fit(base: str, part: str, joiner: str) -> str:
    """The part cut further until the longest form of ``base + joiner + part`` fits."""
    room = NAME_MAX_BYTES - _LONGEST - len((base + joiner).encode("utf-8"))
    return _clean(part, min(PART_MAX, room))


def _distinct(members: List[Tuple[str, str]], used, material: bool) -> Tuple[Dict[str, str], str]:
    """Run names for one group: ``members`` are (path, key value); ``used``: the folded names taken so far.
    Returns {path: run name} and the kind of part ("folder" or "rest")."""
    paths = [p for p, _ in members]
    keyed = dict(members)
    one_folder = len({os.path.dirname(_absolute(p)) for p in paths}) == 1 and len(paths) > 1
    raw = _rest_parts(paths) if one_folder else _folder_parts(paths)
    kind = "rest" if one_folder else "folder"
    top = _ancestor([os.path.dirname(_absolute(p)) for p in paths])

    def parts_for(joiner):
        out = {p: _fit(keyed[p], raw[p], joiner) for p in paths}
        counts = {}
        for v in out.values():
            counts[fold(v)] = counts.get(fold(v), 0) + 1
        return {p: (v if v and counts[fold(v)] == 1 else None) for p, v in out.items()}

    result = {}
    for joiner in ("_", "-"):
        parts = parts_for(joiner)
        names_ = {p: keyed[p] + joiner + v for p, v in parts.items() if v is not None}
        ok = {}
        for p, n in names_.items():
            ok[p] = passes(n, parts[p], material=material)
            if joiner == "_" and not ok[p]:
                break                 # one member fails with "_": the whole group with "-"
        if joiner == "_" and not all(ok.values()):
            continue
        # a name already used (in the target or by another group) sends that member to the hash form
        result = {p: n for p, n in names_.items() if ok[p] and fold(n) not in used}
        break
    taken = set(used) | {fold(n) for n in result.values()}
    for p in sorted(paths):
        if p not in result:
            result[p] = _hash_name(keyed[p], _digest(p, top), taken, material)
            taken.add(fold(result[p]))
    return result, kind


def distinct(group, *, key=name, taken=()) -> Dict:
    """Run names for one group of one key (also a group of one): {path: run name}."""
    members = [(p, key(p)) for p in group]
    if not members:
        return {}
    out, _ = _distinct([(str(p), k) for p, k in members], {fold(t) for t in taken}, key is name)
    return {p: out[str(p)] for p in group}


# --- copies --------------------------------------------------------------------------------------------

def same_input(a, b) -> bool:
    """Whether two files hold the same bytes (never their parsed structures)."""
    try:
        if os.path.getsize(a) != os.path.getsize(b):
            return False
        with open(a, "rb") as fa, open(b, "rb") as fb:
            while True:
                x, y = fa.read(1 << 20), fb.read(1 << 20)
                if x != y:
                    return False
                if not x:
                    return True
    except OSError:
        return False


def _sha256(path) -> Optional[str]:
    h = hashlib.sha256()
    return h.hexdigest() if _hash_bytes(h, path) else None


# --- the plan ------------------------------------------------------------------------------------------

@dataclass
class NameRow:
    """One input: ``path`` as given, ``name`` what it is named by without the rule, ``key`` that name
    without case (the group), ``run_name``, ``why`` (empty when unchanged), ``identical_to`` (a path, or
    None)."""
    path: str
    name: str
    key: str
    run_name: str
    why: str = ""
    identical_to: Optional[str] = None


@dataclass
class NamePlan:
    rows: List[NameRow] = field(default_factory=list)
    acted: bool = False
    by_path: Dict[str, NameRow] = field(default_factory=dict)    # resolved path -> row


def _owns(entry: Mapping, path) -> bool:
    """Whether ``path`` wrote the file a record entry names: its resolved path is the stored source resolved
    from the record's folder, or its path relative to that folder is the stored one, or its bytes have the
    stored sha256."""
    source, folder = entry.get("source"), entry.get("folder")
    if isinstance(source, str) and folder:
        if _resolved(os.path.join(str(folder), source)) == _resolved(path):
            return True
        if Path(os.path.relpath(_absolute(path), _absolute(folder))).as_posix() == source:
            return True
    sha = entry.get("sha256")
    return isinstance(sha, str) and _sha256(path) == sha


def _why(kind: str, k: int, label: str) -> str:
    return (WHY_REST if kind == "rest" else WHY_FOLDER).format(k=k, name=label)


def _check_given(given: str, material: bool) -> None:
    if not given or "/" in given or os.sep in given or given in (".", ".."):
        raise ValueError(REFUSE_CHARACTERS.format(given=given))
    if material:
        if MATERIAL_RE.fullmatch(given) is None:
            raise ValueError(REFUSE_CHARACTERS.format(given=given))
        read = _read_as(given)
        if read is not None:
            raise ValueError(REFUSE_READ_AS.format(given=given, read=read))
    if _longest(given) > NAME_MAX_BYTES:
        raise ValueError(REFUSE_CHARACTERS.format(given=given))


def plan(inputs, *, key=name, taken=(), owners=None, explicit=None, studies=None, written=None,
         named=None) -> NamePlan:
    """Settle the run name of every input of one request (see the module's docstring).

    ``key``: what the target is named by (``name`` for a material target, ``stem`` or the stem the site
    writes for a file target). ``taken``: the keys the target holds. ``owners``: key -> the record entry
    (``record.read``'s, with its folder) for the keys whose writer is known. ``written``: the keys the target
    holds without a record entry (one input of that key keeps it; two or more are named apart). A key in
    ``taken`` and in neither belongs to another input. ``studies``: paths one magnetic study lists (never
    renamed). ``explicit``: resolved path -> a name given by the user (checked; ``ValueError`` with the
    reason). ``named``: resolved path -> the name to use in place of ``key(path)`` (renamed like a derived
    name). The result does not depend on the order of ``inputs``."""
    paths = [str(p) for p in inputs]
    seen = {}
    for p in paths:
        r = _resolved(p)
        if r in seen:
            raise ValueError(REFUSE_LISTED_TWICE.format(file=p))
        seen[r] = p
    paths.sort(key=lambda p: (_absolute(p), p))
    material = key is name
    owners = {fold(k): v for k, v in (owners or {}).items()}
    written_f = {fold(k) for k in (written or ())}
    held = {fold(k) for k in taken} | set(owners) | written_f
    study_set = {_resolved(p) for p in (studies or ())}
    explicit = {_resolved(p): v for p, v in (explicit or {}).items()}
    named = {_resolved(p): v for p, v in (named or {}).items()}
    for r in explicit:
        if r not in seen:
            raise ValueError(REFUSE_NOT_INPUT.format(file=r))

    out = NamePlan()
    label = {p: (named[_resolved(p)] if _resolved(p) in named else key(p)) for p in paths}
    run, why = {}, {}
    used = set()

    # given names first: they are checked, unique without case, and owned by nobody else in the target
    given_by = {}
    for p in paths:
        r = _resolved(p)
        if r not in explicit:
            continue
        g = str(explicit[r])
        _check_given(g, material)
        if fold(g) in given_by:
            raise ValueError(REFUSE_TWO_INPUTS.format(name=g, a=given_by[fold(g)], b=p))
        entry = owners.get(fold(g))
        if entry is not None and not _owns(entry, p):
            raise ValueError(REFUSE_OWNED.format(given=g, source=entry.get("source")))
        if fold(g) in held and entry is None and fold(g) not in written_f:
            raise ValueError(REFUSE_OWNED.format(given=g, source="another input"))
        given_by[fold(g)] = p
        run[p], why[p] = g, WHY_USER
        used.add(fold(g))

    rest = [p for p in paths if p not in run]
    for p in rest:                                   # a study's files keep their one name
        if _resolved(p) in study_set:
            run[p], why[p] = label[p], ""
            used.add(fold(label[p]))
    groups: Dict[str, List[str]] = {}
    for p in rest:
        if p not in run:
            groups.setdefault(fold(label[p]), []).append(p)

    keeps = {}
    for k, members in groups.items():
        if k in used and k not in held:
            keeps[k] = None                          # a given or a study's name: every member is named apart
        elif k not in held:
            keeps[k] = members[0] if len(members) == 1 else None
        elif k in owners:
            mine = [p for p in members if _owns(owners[k], p)]
            keeps[k] = mine[0] if mine else None
        elif k in written_f:
            keeps[k] = members[0] if len(members) == 1 else None
        else:
            keeps[k] = None                          # held by another input
        if keeps[k] is not None:
            run[keeps[k]], why[keeps[k]] = label[keeps[k]], ""
            used.add(k)
    used |= held

    for k in sorted(groups):
        members = [p for p in groups[k] if p != keeps[k]]
        if not members:
            continue
        group = groups[k]
        names_, kind = _distinct([(p, label[p]) for p in group], used | {fold(run[p]) for p in group if p in run},
                                 material)
        spellings = sorted(label[p] for p in group)
        shown = max(spellings, key=spellings.count)
        for p in members:
            run[p] = names_[p]
            why[p] = (_why(kind, len(group), shown) if len(group) > 1
                      else WHY_TAKEN.format(name=label[p]))
            used.add(fold(run[p]))

    first_of = {}
    for p in paths:
        row = NameRow(p, label[p], fold(label[p]), run[p], why[p])
        size = None
        try:
            size = os.path.getsize(p)
        except OSError:
            pass
        if size is not None:
            for q in first_of.get(size, []):
                if same_input(q, p):
                    row.identical_to = q
                    break
            first_of.setdefault(size, []).append(p)
        out.rows.append(row)
        out.by_path[_resolved(p)] = row
        if row.run_name != row.name or _resolved(p) in explicit:
            out.acted = True
    out.rows.sort(key=lambda r: (fold(r.run_name), r.run_name, r.path))
    return out


def run_name(input_names: Mapping, path) -> str:
    """The run name a plan gave ``path`` (``input_names``: resolved path -> run name), else ``name(path)``."""
    got = input_names.get(_resolved(path)) if input_names else None
    return got if got is not None else name(path)


# --- what is shown -------------------------------------------------------------------------------------

def _shown(path: str, relative_to) -> str:
    if relative_to is None:
        return path
    try:
        return os.path.relpath(_absolute(path), _absolute(relative_to))
    except ValueError:
        return path


def table(plan: NamePlan, *, relative_to=None, width: Optional[int] = None) -> List[str]:
    """The lines shown before anything is written: ``Inputs: <n> files.`` and the table File, Runs as,
    Why, sorted by run name.

    On a terminal (or to ``width`` columns, the room the caller prints the lines in) a Why cell longer
    than the room after the Why column goes on under that column, words never broken (``ui.wrap``'s
    rule); piped or captured, or with less than 20 columns of room, every row is one line."""
    if width is None:
        width = _terminal_columns()
    n = len(plan.rows)
    lines = ["Inputs: %d %s." % (n, "file" if n == 1 else "files")]
    cells = []
    for r in plan.rows:
        why = r.why
        if r.identical_to is not None:
            note = WHY_IDENTICAL.format(path=_shown(r.identical_to, relative_to))
            why = "%s; %s" % (why, note) if why else note
        cells.append((_shown(r.path, relative_to), r.run_name, why))
    w1 = max([len("File")] + [len(c[0]) for c in cells]) + 3
    w2 = max([len("Runs as")] + [len(c[1]) for c in cells]) + 3
    for c in [("File", "Runs as", "Why")] + cells:
        head = "  " + c[0].ljust(w1) + c[1].ljust(w2)
        room = None if width is None else width - len(head)
        if room is None or room < 20 or len(c[2]) <= room:
            lines.append((head + c[2]).rstrip())
            continue
        parts = textwrap.wrap(c[2], width=room, break_long_words=False, break_on_hyphens=False)
        lines.append((head + parts[0]).rstrip())
        lines.extend((" " * len(head) + p).rstrip() for p in parts[1:])
    return lines


def _terminal_columns() -> Optional[int]:
    """The column count of stdout when it is a terminal, else None (mace.utils.ui's rule; mace.core imports
    only the standard library)."""
    try:
        return os.get_terminal_size(sys.stdout.fileno()).columns if sys.stdout.isatty() else None
    except (AttributeError, OSError, ValueError):
        return None


def rows(plan: NamePlan) -> List[dict]:
    """The plan as JSON rows: file, name, runs_as, why, identical_to."""
    return [{"file": r.path, "name": r.name, "runs_as": r.run_name, "why": r.why, "identical_to": r.identical_to}
            for r in plan.rows]


def parse_names(values: Iterable[str], files: Iterable) -> Dict[str, str]:
    """``FILE=NAME`` values (``--name``, a workflow file's names) -> {resolved path: name}. ``ValueError``
    for a value without ``=``, a file that is not an input, a file named twice or two files given one name
    (compared without case). The names themselves are checked by ``plan``."""
    inputs = {_resolved(f) for f in files}
    out, given = {}, {}
    for value in values:
        file_, sep, given_name = str(value).partition("=")
        if not sep or not file_ or not given_name:
            raise ValueError(REFUSE_NOT_PAIR.format(value=value))
        r = _resolved(file_)
        if r not in inputs:
            raise ValueError(REFUSE_NOT_INPUT.format(file=file_))
        if r in out:
            raise ValueError(REFUSE_NAMED_TWICE.format(file=file_, a=out[r], b=given_name))
        if fold(given_name) in given:
            raise ValueError(REFUSE_TWO_INPUTS.format(name=given_name, a=given[fold(given_name)], b=file_))
        out[r], given[fold(given_name)] = given_name, file_
    return out


# --- stages and the folder record -------------------------------------------------------------------

def is_stage(folder) -> bool:
    """A folder MACE writes for itself (and moves or copies from): the variable ``STAGE_ENV`` is "1", or
    the folder's own name starts with ``.mace-``, or it is (or lies in) a folder MACE made in the temporary folder
    (one whose name starts with ``mace``: ``mace_gui_deck_*``, ``mace-next-*``, ...). A user's own folder in the
    temporary folder (a job's local scratch) is not a stage."""
    if os.environ.get(STAGE_ENV) == "1":
        return True
    p = Path(folder)
    if p.name.startswith(".mace-"):
        return True
    try:
        tmp = Path(tempfile.gettempdir()).resolve()
        here = p.resolve()
    except OSError:
        return False
    if tmp not in here.parents:
        return False
    return here.relative_to(tmp).parts[0].startswith(("mace", ".mace"))


_thread_locks: Dict[str, threading.Lock] = {}
_thread_guard = threading.Lock()
_NO_LOCKS = {errno.ENOLCK, errno.EOPNOTSUPP, errno.ENOSYS, errno.EINVAL}


class _Busy(OSError):
    pass


@contextlib.contextmanager
def locked(path):
    """Hold the product's file lock for ``path``: one thread per file in this process, then a POSIX record
    lock (``fcntl.lockf``) on ``<path>.lock``, which NFS and GPFS carry between nodes. Where file locks do
    not work the block runs without one. ``OSError`` when the lock is held past ``LOCK_TIMEOUT`` or the
    lock file cannot be made."""
    key = _absolute(path)
    with _thread_guard:
        tl = _thread_locks.setdefault(key, threading.Lock())
    with tl:
        try:
            import fcntl
        except ImportError:          # no POSIX locks on this system
            yield
            return
        fd = os.open(key + ".lock", os.O_RDWR | os.O_CREAT, 0o644)
        try:
            end = time.monotonic() + LOCK_TIMEOUT
            held = True
            while True:
                try:
                    fcntl.lockf(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except OSError as exc:
                    if exc.errno in _NO_LOCKS:
                        held = False
                        break
                    if exc.errno not in (errno.EAGAIN, errno.EACCES) or time.monotonic() > end:
                        raise _Busy(exc.errno, "the record is locked by another command") from None
                    time.sleep(0.02)
            try:
                yield
            finally:
                if held:
                    with contextlib.suppress(OSError):
                        fcntl.lockf(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


class record:
    """The folder record ``RECORD_FILE``: which input wrote each file the rule named in a folder the user
    named. ``{"schema": "mace.names/1", "names": {"<file>": {"source": "<path relative to the folder>",
    "sha256": "<the source's bytes>"}}}``. Nothing is read or written in a stage (``is_stage``)."""

    INVALID = "invalid"

    @staticmethod
    def path(folder) -> Path:
        return Path(folder) / RECORD_FILE

    @staticmethod
    def _load(folder):
        p = record.path(folder)
        try:
            text = p.read_text(encoding="utf-8")
        except FileNotFoundError:
            return {}
        except (OSError, UnicodeDecodeError):
            return record.INVALID
        try:
            data = json.loads(text)
        except ValueError:
            return record.INVALID
        if not isinstance(data, dict) or data.get("schema") != RECORD_SCHEMA:
            return record.INVALID
        names_ = data.get("names")
        if not isinstance(names_, dict) or not all(
                isinstance(k, str) and isinstance(v, dict) and isinstance(v.get("source"), str)
                and isinstance(v.get("sha256"), str) for k, v in names_.items()):
            return record.INVALID
        return names_

    @staticmethod
    def read(folder):
        """{file: {"source", "sha256", "folder"}} (``folder`` added, for ``plan``'s owners); ``{}`` when there
        is no record or the folder is a stage; ``record.INVALID`` when the file is not a valid record (the
        caller prints ``record.invalid_note``, and reads and writes no record this run)."""
        if is_stage(folder):
            return {}
        got = record._load(folder)
        if got == record.INVALID:
            return got
        return {k: dict(v, folder=str(folder)) for k, v in got.items()}

    @staticmethod
    def owner(folder, file_name: str, source) -> Optional[bool]:
        """True when ``source`` wrote ``file_name`` by the record, False when the record names another input,
        None when the record has no entry for it (or there is no valid record, or the folder is a stage)."""
        got = record.read(folder)
        if not isinstance(got, dict):
            return None
        entry = got.get(file_name)
        if entry is None:
            entry = next((v for k, v in got.items() if fold(k) == fold(file_name)), None)
        if entry is None:
            return None
        return _owns(entry, source)

    @staticmethod
    def invalid_note(folder) -> str:
        return "Note: %s is not a record of names MACE can read: it is kept as it is and not used." % (
            record.path(folder),)

    @staticmethod
    def write(folder, entries: Mapping, hashed: Optional[Mapping] = None) -> Optional[str]:
        """Record ``entries`` ({file written: its source path}) in the folder: the source relative to the
        folder and its sha256, merged with the record on disk under the lock, written to a temporary file and
        moved into place. ``hashed`` ({file written: the file its bytes were read from}) names the file to
        hash where that is not the source (a cube drawn from materials.db: its temporary copy). Returns None,
        or a ``Note:`` line for the caller to print when the record cannot be written (the command's files are
        written all the same). Does nothing in a stage."""
        if is_stage(folder) or not entries:
            return None
        folder = Path(folder)
        new = {}
        for file_name, source in entries.items():
            sha = _sha256((hashed or {}).get(file_name, source))
            if sha is None:
                continue
            rel = os.path.relpath(_absolute(source), _absolute(folder))
            new[str(file_name)] = {"source": Path(rel).as_posix(), "sha256": sha}
        if not new:
            return None
        target = record.path(folder)
        try:
            with locked(target):
                cur = record._load(folder)
                if cur == record.INVALID:
                    return record.invalid_note(folder)
                merged = dict(cur)
                merged.update(new)
                text = json.dumps({"schema": RECORD_SCHEMA, "names": merged}, indent=1, sort_keys=True) + "\n"
                fd, tmp = tempfile.mkstemp(prefix=RECORD_FILE + ".", suffix=".tmp", dir=str(folder))
                try:
                    with os.fdopen(fd, "w", encoding="utf-8") as fh:
                        fh.write(text)
                    os.chmod(tmp, 0o644)
                    os.replace(tmp, target)
                except BaseException:
                    with contextlib.suppress(OSError):
                        os.unlink(tmp)
                    raise
        except OSError as exc:
            return "Note: MACE could not keep its record of names in %s (%s); the files are written." % (
                folder, exc.strerror or exc)
        return None
