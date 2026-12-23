"""The command-line block of the Magnetic order control, shared by both ``mace convert`` front ends and the
workflow planner (MAG-SPEC §6.1, §6.2, §11.2).

- ``add_arguments(parser)``: the flags, built from ``mace.magnetic.specs.FIELDS`` (same names and help), with
  ``--magnetic-list`` and the two command-line values of ``--magnetic-order`` (``not-set``, ``ask``); every flag
  defaults to ``argparse.SUPPRESS``, so a run without them sees no magnetic attribute at all.
- ``request_from(namespace, options)``: the request of the flags or an options file; None when neither names an
  order. **A caller that gets None and runs with ``--batch`` or an options file returns at once and imports nothing
  more of ``mace.magnetic``** (the byte and question identity of MAG-SPEC §5.4).
- ``conflicts``: T-15, T-15b, T-25. ``table_lines``: the table of one structure. ``ask``: the question in CRYSTAL's
  and Quantum ESPRESSO's grammars, for one structure or a folder. ``expand``: plan, print, write, run per ordering.
- Folders: ``plan_folder`` plans every file before anything is written, ``folder_lines`` prints the summary,
  ``expand_folder`` writes; a file with several orderings and no pick rule stops the whole folder.

Standard library at import; ``mace.magnetic.study`` and the readers inside the functions.
"""
from __future__ import annotations

import argparse
import dataclasses
import textwrap
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from mace.magnetic import specs, texts

__all__ = ["add_arguments", "request_from", "conflicts", "table_lines", "ask", "expand", "plan_folder",
           "folder_lines", "expand_folder", "FolderPlan", "FolderRow", "FolderPickNeeded", "read_structure",
           "searched_structure"]

_METAVARS = {"magnetic.order": "ORDER", "magnetic.cell": "CELL", "magnetic.supercell": "A,B,C",
             "magnetic.pick": "IDS", "magnetic.moments": "EL=MUB", "magnetic.symprec": "LENGTH",
             "magnetic.lock_cycles": "CYCLES"}
LIST_HELP = "print the orderings and write nothing"


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """The flags of MAG-SPEC §6.1 on ``parser``, from ``specs.FIELDS``, plus ``--magnetic-list``."""
    for f in specs.FIELDS:
        kw: Dict[str, Any] = {"default": argparse.SUPPRESS, "help": f.help}
        if f.type == "bool":
            kw["action"] = "store_true"
        else:
            kw["metavar"] = _METAVARS[f.key]
        if f.key == "magnetic.order":
            kw["choices"] = ("not-set",) + tuple(f.choices) + ("ask",)
            kw["help"] = texts.ORDER_HELP.format(help=f.help, values=", ".join(kw["choices"]))
        elif f.key == "magnetic.cell":
            kw["choices"] = tuple(f.choices)
        elif f.key == "magnetic.moments":
            kw["action"] = "append"
            kw["dest"] = "magnetic_moments"
        elif f.key == "magnetic.symprec":
            kw["type"] = float
        elif f.key == "magnetic.lock_cycles":
            kw["type"] = int
        parser.add_argument(f.cli_flag, **kw)
    parser.add_argument("--magnetic-list", action="store_true", default=argparse.SUPPRESS, help=LIST_HELP)


def _given(namespace: Any) -> Dict[str, Any]:
    return {k: v for k, v in vars(namespace).items() if k.startswith("magnetic_")} if namespace is not None else {}


def _from_file(options: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """An options file's magnetic keys in the command line's spelling (``magnetic.cell`` -> ``magnetic_cell``)."""
    out: Dict[str, Any] = {}
    for k, v in (options or {}).items():
        k = str(k)
        if k.startswith(("magnetic.", "magnetic_")):
            name = "magnetic_" + k[len("magnetic."):]
            out["magnetic_moments" if name == "magnetic_moment" else name] = v
    return out


def request_from(namespace: Any, options: Optional[Mapping[str, Any]] = None):
    """``"not-set"``, ``"ask"``, a ``Request``, or None when neither the flags nor the options file name an order.
    The options file's keys (either spelling) are the base and each flag given replaces its own key only: a flag
    applies on top of a file that names the order, and ``--magnetic-order`` keeps the file's other keys. A magnetic
    flag with no order anywhere is refused by ``conflicts`` (never dropped)."""
    flags = {k: v for k, v in _given(namespace).items() if k != "magnetic_list"}
    if flags.get("magnetic_order") in ("not-set", "ask"):
        return flags["magnetic_order"]
    merged = _from_file(options)
    merged.update(flags)
    if merged.get("magnetic_order") is None:
        return None
    from mace.magnetic import study
    return study.Request.from_mapping(merged)


#: Custom with a searched cell (the GUI's sentence is ``texts.CUSTOM_CELL``)
CUSTOM_CELL = ("Custom sets the moments on this cell or a supercell, not on cells up to {n}x: give "
               "--magnetic-cell this or supercell")

def conflicts(namespace: Any, code: str, options: Optional[Mapping[str, Any]] = None) -> Optional[str]:
    """The refusal of flags that cannot go together (T-15, T-15b, T-25, Custom with a searched cell), or of a
    magnetic flag given while neither the command line nor the options file names an order ("--magnetic-cell needs
    --magnetic-order"), or None."""
    flags = _given(namespace)
    order = flags.get("magnetic_order")
    if order is None:
        order = _from_file(options).get("magnetic_order")
        if order is None:
            for f in specs.FIELDS[1:]:
                attr = "magnetic_moments" if f.key == "magnetic.moments" else f.key.replace(".", "_")
                if attr in flags:
                    return texts.NEEDS_ORDER.format(flag=f.cli_flag)
            if "magnetic_list" in flags:
                return texts.NEEDS_ORDER.format(flag="--magnetic-list")
            return None
    if order == "not-set":      # T-15c: a typed not-set takes no other typed magnetic flag (a file's keys stay)
        typed = [f.cli_flag for f in specs.FIELDS[1:] if (
            "magnetic_moments" if f.key == "magnetic.moments" else f.key.replace(".", "_")) in flags]
        typed += ["--magnetic-list"] if "magnetic_list" in flags else []
        return texts.T15C.format(flag=typed[0]) if typed and flags.get("magnetic_order") == "not-set" else None
    cell = flags.get("magnetic_cell") or _from_file(options).get("magnetic_cell")
    if order == "custom" and cell in ("2x", "4x"):
        return CUSTOM_CELL.format(n=cell[:-1])
    other = {"atomspin": "Starting spins", "qe_starting_magnetization": "Starting magnetization",
             "spin_initial_moment": "Starting magnetization"}
    for attr, label in other.items():
        if getattr(namespace, attr, None) not in (None, False, [], ""):
            return texts.T15.format(other=label)
    spin = getattr(namespace, "spin_polarized", None)
    if order == "nonmagnetic" and spin is True:
        return texts.T25
    if order not in ("nonmagnetic", "ask") and spin is False:
        return texts.T15B["cli"].format(Order=texts.ORDER_LABELS.get(order, order))
    return None


# --- the table of one structure ---------------------------------------------------------------------------------

def _wrap(line: str, width: int, indent: str = "") -> List[str]:
    if len(line) <= width - 1:
        return [line]
    return textwrap.wrap(line, width - 1, subsequent_indent=indent, break_long_words=False,
                         break_on_hyphens=False)


def _cut(text: str, room: int) -> str:
    """``text`` cut at a word to fit ``room`` columns, with "…"."""
    if len(text) <= room:
        return text
    words, out = text.split(" "), ""
    for w in words:
        nxt = (out + " " + w) if out else w
        if len(nxt) + 1 > room:
            break
        out = nxt
    return (out or text[:max(room - 1, 0)]) + "…"


def _number(x: float) -> str:
    x = abs(float(x))
    return "%d" % round(x) if abs(x - round(x)) < 1e-9 else "%.4g" % x


def _symmetry_text(o: Mapping[str, Any], parent_ops: Any) -> str:
    sym = o.get("symmetry") or {}
    if sym.get("number"):
        return "%s (%d)" % (sym["symbol"], sym["number"])
    return texts.TABLE["operations"].format(n=sym.get("operations"), total=parent_ops)


def _sites_text(o: Mapping[str, Any]) -> str:
    if o.get("cls") == "nonmagnetic":
        return "no spin"
    if o.get("cls") == "ferromagnetic":
        from mace.magnetic import sites as sites_mod
        counts: Dict[str, int] = {}
        st = o["structure"]
        for z, m in zip(st.numbers, st.magmoms or ()):
            if m:
                counts[sites_mod.symbol(z)] = counts.get(sites_mod.symbol(z), 0) + 1
        return ", ".join(texts.TABLE["fm_sites"].format(count=n, El=el) for el, n in counts.items())
    return texts.TABLE["sites"].format(up=o["up"], down=o["down"])


def _moments_text(study) -> str:
    return ", ".join("%s %s μB" % (row.label or row.element, _number(row.moment))
                     for row in study.table.rows if row.magnetic)


def table_lines(study, width: int = 80) -> List[str]:
    """The table of MAG-SPEC §6.1 for one structure: the header, T-32, one numbered line per listed ordering (a
    description that does not fit is cut at a word with "…"), the Notes (a blocked or capped list, T-8, T-22)."""
    req = study.request
    name = Path(study.source).name if study.source else "the structure"
    head = texts.TABLE["header"].format(file=name, group=study.parent.get("symbol") or "no space group",
                                        moments=_moments_text(study),
                                        where=texts.cli_text(texts.where(req.cell, req.supercell)))
    lines = _wrap(head, width, "  ")
    lines += [texts.cli_text(h) for h in study.header]
    for k, o in enumerate(study.listed(), 1):
        row = texts.TABLE["row"].format(number=k, id=o["id"], sites=_sites_text(o),
                                        net=texts.TABLE["net"].format(net=_number(o.get("net_mub") or 0.0)),
                                        symmetry=_symmetry_text(o, study.parent.get("operations")),
                                        cell="%dx" % o["multiple"] if o.get("multiple") else "")
        desc = o.get("description") or ""
        if desc:
            room = width - 1 - len(row) - 2
            row += texts.TABLE["description"].format(description=_cut(texts.cli_text(desc), room))
        lines.append(row.rstrip())
    if texts.T13 in study.notes or (study.listed() and texts.T13 in _entry_texts(study)):
        lines += _wrap("Note: " + texts.T13, width, "      ")       # a slab, chain or molecule, CRYSTAL
    for extra in (study.blocked, study.capped):
        if extra:
            lines += _wrap("Note: " + texts.cli_text(extra["text"]), width, "      ")
    lines += _wrap(texts.TABLE["note"], width, "      ")
    if study.more_at_2x:
        lines += _wrap(texts.T22["cli"].format(n=study.more_at_2x["count"]), width, "      ")
    return lines


def _entry_texts(study) -> List[str]:
    from mace.magnetic import study as study_mod
    return [t for o in study.listed() if o.get("cls") != "nonmagnetic" for t in study_mod._entry_notes(study, o)]


# --- the question -----------------------------------------------------------------------------------------------

#: how a refusal names the starting moments (--magnetic-moment)
MOMENT_KEY = "magnetic-moment"


def read_structure(path: Any):
    """The structure of a CIF or magnetic CIF as both codes read it (``mace.codes.cli._read_cif``)."""
    from mace.codes.cli import _read_cif
    from mace.core.structure import Structure
    return Structure.from_ase(_read_cif(Path(path)), pbc=(True, True, True))


def searched_structure(path: Any, kind: Optional[str] = None):
    """The structure of a file whose orderings are searched, listed and written: periodic along the vectors without
    vacuum only, so a slab or chain is never repeated across its vacuum. ``kind``: the typed one (CRYSTAL, SLAB, POLYMER
    or MOLECULE), else the one the vacuum shows. A turned slab's periodic vectors come first (``Structure``)."""
    from mace.codes import cli as codes_cli
    from mace.core.structure import Structure
    path = Path(path)
    atoms = codes_cli._read_cif(path)
    detected = codes_cli.detected_pbc(atoms)
    n = _PERIODIC.get(str(kind).upper(), 3) if kind else sum(detected)
    if n == 3:
        return Structure.from_ase(atoms, pbc=(True, True, True))
    return codes_cli._structure(atoms, codes_cli._pbc(detected, n), name=path.name)


_PERIODIC = {"CRYSTAL": 3, "SLAB": 2, "POLYMER": 1, "MOLECULE": 0}


def _oxidation(path: Any):
    if str(path).lower().endswith(".cif"):
        from mace.utils.mcif import oxidation_numbers
        return oxidation_numbers(Path(path)) or None
    return None


class _Back(Exception):
    """The grammar's ``BACK`` answer ("b" at a Quantum ESPRESSO prompt): go back one prompt."""


def ask(source: Any, code: str, *, grammar: str, read: Callable[[str], str] = input,
        write: Callable[[str], Any] = print, structure: Any = None, reader: Any = None, width: int = 80,
        grayed: Optional[Tuple[str, str]] = None):
    """The question of MAG-SPEC §6.2 for one structure (``source``: its file) or a folder (``source``: a list of
    files). ``grammar``: the code whose question it is (its texts: ``texts.for_code``), "crystal" (CRYSTAL and the
    planner) or "qe". Returns a ``Request``, or None for "Not set" (the caller goes on exactly as before and stores
    nothing). A wrong answer repeats the prompt after its sentence; the pick prompt has no default; in the Quantum
    ESPRESSO grammar "b" goes back one prompt. ``width``: the columns the table is drawn in (whole at 120).
    ``grayed``: (mark, reason) for a caller that takes "Not set" only (the workflow planner): choices 2 to 6 are
    listed with the mark, the reason follows the list in place of the hint, and choosing one of them says the reason
    and asks again."""
    from mace.magnetic import sites as sites_mod
    from mace.magnetic import study as study_mod
    own = texts.for_code(grammar)
    p = own["PROMPTS"]
    reader = reader or searched_structure
    folder = isinstance(source, (list, tuple))
    if folder:
        files = [Path(f) for f in source]
        found = []
        hit = 0
        for f in files:
            try:
                asked = sites_mod.asks(reader(f), _oxidation(f))
            except Exception:  # boundary: a file that cannot be read is the conversion's to report, not the question's
                continue
            hit += bool(asked)
            found += [e for e in asked if e not in found]
        first = texts.plural(texts.T28["folder"].format(k=hit, n=len(files), El=", ".join(found)))
        st = None
    else:
        st = structure if structure is not None else reader(source)
        asked = sites_mod.asks(st, _oxidation(source))
        form = texts.T28["one"] if len(asked) <= 1 else texts.T28["several"]
        first = form.format(file=Path(source).name, El=_and(asked))
    if (found if folder else asked):        # --magnetic-order ask on a structure no element announces: no T-28
        write(p["prefix"] + first)
    if grayed is not None:
        for line in own["CHOICE_LIST"][:1] + tuple(line + grayed[0] for line in own["CHOICE_LIST"][1:]):
            write(line)
        for line in _wrap(grayed[1], width):
            write(line)
    else:
        for line in own["CHOICE_LIST"][:5] + ((texts.CUSTOM_FOLDER,) if folder else own["CHOICE_LIST"][5:]):
            write(line)
        for line in texts.T27["cli"]:
            write(line)
    answers: Dict[str, Any] = {}
    history: List[str] = []
    while True:
        step = _next_step(answers, folder, grammar)
        if step is None:
            break
        try:
            value = _ask_step(step, answers, p, grammar, read, write, folder, st, source, code, width, grayed)
        except _Back:
            if history:
                answers.pop(history.pop(), None)
            continue
        answers[step] = value
        history.append(step)
        if step == "order" and value is None:
            return None
    return _request(answers)


def _and(names: Sequence[str]) -> str:
    names = list(names)
    if len(names) <= 1:
        return "".join(names)
    return ", ".join(names[:-1]) + " and " + names[-1]


_ORDER_BY_NUMBER = {1: None, 2: "nonmagnetic", 3: "ferromagnetic", 4: "antiferromagnetic", 5: "ferrimagnetic",
                    6: "custom"}
_CELL_BY_NUMBER = {1: "this", 2: "2x", 3: "4x", 4: "supercell"}


def _lockable(grammar: str, answers: Dict[str, Any]) -> bool:
    """Whether the question asks Hold the starting net spin: on a grammar whose code holds it, after Custom
    moments (the one place the question sets moments) with a net, or with the ferromagnetic state."""
    if grammar not in (specs.field("magnetic.lock_cycles").codes or ()):
        return False
    moments = answers.get("moments") or {}
    return bool(answers.get("with_fm")) or abs(sum(float(v) for v in moments.values())) > 1e-6


def _next_step(answers: Dict[str, Any], folder: bool, grammar: str = "") -> Optional[str]:
    if "order" not in answers:
        return "order"
    order = answers["order"]
    if order in (None, "nonmagnetic"):
        return None
    if order == "ferromagnetic":
        return None if "with_nm" in answers else "with_nm"
    if order == "custom":
        if "moments" not in answers:
            return "moments"
        for k in ("with_fm", "with_nm"):
            if k not in answers:
                return k
        if "lock_cycles" not in answers and _lockable(grammar, answers):
            return "lock_cycles"
        return None
    if "cell" not in answers:
        return "cell"
    if answers["cell"] == "supercell" and "supercell" not in answers:
        return "supercell"
    if "pick" not in answers:
        return "pick"
    for k in ("with_fm", "with_nm"):
        if k not in answers:
            return k
    return None


def _prompt(read, prompt: str, grammar: str) -> str:
    answer = read(prompt)
    answer = "" if answer is None else str(answer).strip()
    back = texts.for_code(grammar)["BACK"]
    if back is not None and answer.lower() == back:
        raise _Back()
    return answer


def _yes_no(read, write, prompt, grammar) -> bool:
    while True:
        a = _prompt(read, prompt, grammar).lower()
        if a in ("", "n", "no"):
            return False
        if a in ("y", "yes"):
            return True
        write(texts.WRONG["yes_no"])


def _ask_step(step, answers, p, grammar, read, write, folder, st, source, code, width=80, grayed=None):
    from mace.magnetic import study as study_mod
    if step == "order":
        while True:
            a = _prompt(read, p["order"], grammar)
            if a == "":
                return None
            if grayed is not None and a.isdigit() and 2 <= int(a) <= 6:
                for line in _wrap(grayed[1], width):          # not available here: why, then the prompt again
                    write(line)
                continue
            if a.isdigit() and 1 <= int(a) <= 6 and not (folder and int(a) == 6):
                return _ORDER_BY_NUMBER[int(a)]
            write(texts.WRONG["order_folder" if folder else "order"])
    if step in ("with_fm", "with_nm"):
        return _yes_no(read, write, p[step], grammar)
    if step == "cell":
        for line in texts.CELL_LIST[:3] + ((texts.CELL_FOLDER,) if folder else texts.CELL_LIST[3:]):
            write(line)
        top = 3 if folder else 4
        while True:
            a = _prompt(read, p["cell"], grammar)
            if a == "":
                return "this"
            if a.isdigit() and 1 <= int(a) <= top:
                return _CELL_BY_NUMBER[int(a)]
            write(texts.WRONG["cell_folder" if folder else "cell"])
    if step == "supercell":
        while True:
            a = _prompt(read, p["supercell"], grammar)
            values = a.replace(",", " ").split()
            if len(values) in (3, 9) and all(v.lstrip("-").isdigit() for v in values):
                return [int(v) for v in values]
            write(texts.WRONG["supercell"])
    if step == "pick":
        if folder:
            while True:
                a = _prompt(read, p["pick_folder"], grammar).lower()
                parsed = study_mod.parse_pick(a.replace(" ", ":", 1) if a.startswith("first ") else a)
                if parsed == "all" or (isinstance(parsed, str) and parsed.startswith("first:")):
                    return parsed
                write(texts.WRONG["pick_folder"])
        req = study_mod.Request(order=answers["order"], cell=answers["cell"], supercell=answers.get("supercell"))
        planned = study_mod.plan(st, req, code=code, source=source)
        for line in table_lines(planned, width):
            write(line)
        if len(planned.orderings) == 1:
            return (planned.orderings[0]["id"],)
        if not planned.orderings:
            return ()
        listed = planned.listed()
        while True:
            a = _prompt(read, p["pick"], grammar)
            parsed = study_mod.parse_pick(a)
            if parsed == "all":
                return parsed
            if isinstance(parsed, tuple) and parsed and all(isinstance(x, int) and 1 <= x <= len(listed)
                                                            for x in parsed):
                return tuple(listed[x - 1]["id"] for x in parsed)
            write(texts.WRONG["pick"])
    if step == "moments":
        return _ask_moments(read, write, p, grammar, st, source, code)
    if step == "lock_cycles":
        while True:
            a = _prompt(read, texts.LOCK_PROMPT, grammar)
            if a == "":
                return None
            if a.lstrip("-").isdigit():
                return int(a)
            write(texts.LOCK_WRONG)
    raise ValueError(step)


def _ask_moments(read, write, p, grammar, st, source, code):
    from mace.magnetic import sites as sites_mod
    table = sites_mod.sites(st, None, oxidation=_oxidation(source))
    out: Dict[Any, float] = {}
    for row in table.rows:
        if not row.magnetic:
            continue
        name = row.label or row.element
        default = _number(row.moment)
        n = len(row.atoms)
        key = "moment_split" if n > 1 else "moment"
        while True:
            a = _prompt(read, p[key].format(El=name, n=n, m=default), grammar)
            if a == "":
                out[name] = float(row.moment)
                break
            if a.lower() == "s" and n > 1:
                write("Note: " + _split_text(st, row, source, code))
                for i in row.atoms:
                    k = sum(1 for z in st.numbers[:i] if z == st.numbers[i - 1])     # Ni1, Ni2 ... by element
                    out[i] = _ask_atom(read, write, p, grammar, "%s%d" % (row.element, k), default, row.moment)
                break
            try:
                out[name] = float(a.replace("−", "-"))
                break
            except ValueError:
                write(texts.WRONG[key])
    return out


def _ask_atom(read, write, p, grammar, label, default, size) -> float:
    while True:
        a = _prompt(read, p["moment_atom"].format(label=label, m=default), grammar)
        if a == "":
            return float(size)
        try:
            return float(a.replace("−", "-"))
        except ValueError:
            write(texts.WRONG["moment"])


def _split_text(st, row, source, code) -> str:
    """T-1 (two equivalent atoms, with the group that keeps them opposite) or T-2 (more than two)."""
    from mace.magnetic import study as study_mod
    plain = study_mod.plan(st, study_mod.Request(order="ferromagnetic"), code=code, source=source)
    g = plain.parent.get("symbol") or "this structure"
    if len(row.atoms) == 2:
        a, b = row.atoms
        pair = study_mod.plan(st, study_mod.Request(order="custom", moments={a: row.moment, b: -row.moment}),
                              code=code, source=source)
        h = (pair.orderings[0].get("symmetry") or {}).get("symbol") or "a lower symmetry"
        return texts.T1.format(G=g, El=row.element, H=h)
    return texts.T2.format(G=g, n=len(row.atoms), El=row.element)


def _request(answers: Dict[str, Any]):
    from mace.magnetic import study as study_mod
    order = answers["order"]
    if order is None:
        return None
    kw: Dict[str, Any] = {"order": order, "with_fm": bool(answers.get("with_fm")),
                          "with_nm": bool(answers.get("with_nm"))}
    if order in ("antiferromagnetic", "ferrimagnetic"):
        kw["cell"] = answers.get("cell", "this")
        kw["supercell"] = answers.get("supercell")
        pick_value = answers.get("pick")
        kw["pick"] = pick_value if pick_value else None
    if order == "custom":
        kw["moments"] = answers.get("moments")
        kw["lock_cycles"] = answers.get("lock_cycles")
    return study_mod.Request(**kw)


# --- one structure: plan, print, write --------------------------------------------------------------------------

def _moment_problems(request, structures: Sequence[Any]) -> Tuple[Optional[str], List[str]]:
    """(refusal, notes) for starting moments given for what none of ``structures`` has, in the words of
    ``--atomspin`` (``schema.site_problem``): a site label or an atom number is refused; an element is a Note, since
    an options file keeps the moments by element for other structures (``Request.saved``)."""
    from mace.codes import schema
    from mace.magnetic import study as study_mod
    refusal, notes = None, []
    for given in request.moments or {}:
        keys = {study_mod.moment_key(given, st) for st in structures}
        key = keys.pop() if len(keys) == 1 else given
        if isinstance(key, int):
            found = ["" if 1 <= key <= len(st.numbers) else "'%s': the structure has no atom %d (it has %d)" % (
                MOMENT_KEY, key, len(st.numbers)) for st in structures]
        else:                       # one key at a time: an element and one of its sites may both be given
            found = [schema.site_problem(MOMENT_KEY, {key: 0}, st) for st in structures]
        if not found or not all(found):
            continue
        if key in schema._SYMBOLS:
            notes.append(found[0] if len(found) == 1 else "'%s': no structure has %s" % (MOMENT_KEY, key))
        else:
            refusal = refusal or found[0]
    return refusal, notes


def expand(structure, request, *, code: str, target: Any, name: str, run_one: Callable[..., Any],
           overwrite: bool = False, write: Callable[[str], Any] = print, list_only: bool = False,
           source: Any = None, oxidation: Any = None, width: int = 80) -> Dict[str, Any]:
    """Plan, print the table and the Notes (what an options file will not keep; T-21), and unless ``list_only``
    write the study and call ``run_one(mcif_path_or_None, folder, ordering)`` per picked ordering, then record
    what it returns (the inputs it wrote) with ``study.add_inputs``. Raises ``study.PickNeeded`` (T-26, exit 2 by
    the caller) when several orderings fit and none is named. ``{"study", "written", "plain"}``: ``plain`` for
    Nonmagnetic on a structure without magnetic sites (the caller writes its plain input, spin off). A moment for a
    site the structure lacks raises ``study.Refused``, one for an element it lacks is a Note."""
    from mace.magnetic import study as study_mod
    try:
        problem, missing = _moment_problems(request, [structure])
        if problem:
            raise study_mod.Refused(problem)
    except study_mod.Refused as exc:
        raise study_mod.Refused("%s: %s" % (Path(source).name if source is not None else name, exc)) from None
    if oxidation is None and source is not None:
        oxidation = _oxidation(source)
    st = study_mod.plan(structure, request, code=code, source=source, oxidation=oxidation)
    if st.plain:
        return {"study": st, "written": [], "plain": True}
    if request.order != "nonmagnetic":
        for line in table_lines(st, width):
            write(line)
    _, left = request.saved()
    if left:
        write(texts.SAVED_NOTE.format(what=", ".join(left)))
    for note in missing + st.notes:
        write("Note: " + note)
    if list_only:
        return {"study": st, "written": [], "plain": False}
    picked = study_mod.pick(st)
    before = len(st.notes)
    written = study_mod.write(st, picked, target, name=name, overwrite=overwrite)
    for note in st.notes[before:]:
        write(note)
    _run_all(st, written, run_one)
    return {"study": st, "written": written, "plain": False}


def _run_all(st, written, run_one: Callable[..., Any]) -> None:
    """``run_one`` per written ordering, given the study's lock basis (``study.lock_basis``), then the inputs and
    the lock it recorded (``entry["_lock"]``, a writer that holds the starting net spin) in the study file.
    ``entry["_source"]`` is the structure file: the study's folder can have another name (``study._study_dir``).
    When a writer fails or is stopped, the orderings without an input leave the study (``study.forget``)."""
    from mace.magnetic import study as study_mod
    basis = study_mod.lock_basis(st)
    try:
        for entry, path, folder in written:
            given = dict(entry, _basis=basis, _source=st.source)
            files = run_one(path, folder, given)
            if files:
                study_mod.add_inputs(folder.parent, entry["id"], list(files), lock=given.get("_lock"))
    except BaseException:                       # Ctrl-C and the end of the piped answers too
        study_mod.forget(written)
        raise


# --- folders ----------------------------------------------------------------------------------------------------

class FolderPickNeeded(ValueError):
    """Files with several orderings and no pick rule: nothing is written for any file."""

    def __init__(self, files: Sequence[str]):
        self.files = list(files)
        super().__init__(texts.T33["need_pick"])


@dataclasses.dataclass
class FolderRow:
    """One file of a folder plan: ``status`` "orderings", "as_usual", "own_moments", "nothing" or "none_chosen"."""
    file: str
    path: Path
    asks: List[str]
    status: str
    ids: List[str] = dataclasses.field(default_factory=list)
    symmetry: List[str] = dataclasses.field(default_factory=list)
    text: str = ""
    study: Any = None
    picked: List[Dict[str, Any]] = dataclasses.field(default_factory=list)

    @property
    def inputs(self) -> int:
        if self.status in ("as_usual", "own_moments"):
            return 1
        return len(self.picked) if self.status == "orderings" else 0


@dataclasses.dataclass
class FolderPlan:
    """The plan of every file of a folder under one rule (MAG-SPEC §11.2)."""
    request: Any
    code: str
    rows: List[FolderRow]
    notes: List[str] = dataclasses.field(default_factory=list)      # for the caller to say before the summary

    @property
    def needs_pick(self) -> List[str]:
        return [r.file for r in self.rows if r.status == "none_chosen"]

    @property
    def inputs(self) -> int:
        return sum(r.inputs for r in self.rows)


def _folder_refusal(request) -> Optional[str]:
    if request.order == "custom":
        return texts.FOLDER["custom"]
    if request.cell == "supercell" or request.supercell is not None:
        return texts.FOLDER["supercell"]
    if isinstance(request.pick, tuple):
        return texts.T33["ids_refused"]
    from mace.magnetic import study as study_mod
    if request.moments and any(study_mod.element_key(k) is None for k in request.moments):
        return texts.FOLDER["moments"]
    return None


def plan_folder(files: Sequence[Any], request, *, code: str, read: Callable[[Any], Any] = searched_structure,
                unread: Optional[List[Tuple[Path, str]]] = None) -> FolderPlan:
    """Plan every file of a folder under the one rule ``request`` before anything is written (MAG-SPEC §11.2):
    per file its asked elements, its status, the ids to write, the symmetry each leaves and the reason text.
    Raises ``study.Refused`` for a rule that names one structure (ids or numbers, Custom, a supercell, site or atom
    moments). A file that cannot be read raises its error; with a list ``unread`` it is left out of the plan and
    added there as (path, reason)."""
    from mace.core.structure import MOMENT_KNOWN_MUB
    from mace.magnetic import sites as sites_mod
    from mace.magnetic import study as study_mod
    from mace.magnetic import symmetry
    refusal = _folder_refusal(request)
    if refusal:
        raise study_mod.Refused(refusal)
    rows, structures = [], []
    for f in files:
        path = Path(f)
        try:
            st = read(path)
        except Exception as exc:  # boundary: with ``unread``, a file the reader fails on is that file's error
            if unread is None:
                raise
            from mace.codes.cli import UNREADABLE
            unread.append((path, str(exc) or UNREADABLE))
            continue
        try:
            study_mod.settle_moments(request.moments, st)
        except study_mod.Refused as exc:
            raise study_mod.Refused("%s: %s" % (path.name, exc)) from None
        structures.append(st)
        ox = _oxidation(path)
        asked = sites_mod.asks(st, ox)
        if st.magmoms and any(abs(m) >= MOMENT_KNOWN_MUB for m in st.magmoms):
            g = symmetry.parent_group(st, request.symprec)
            sym = ["%s (%d)" % (g["symbol"], g["number"])] if g.get("number") else []
            rows.append(FolderRow(path.name, path, asked, "own_moments", symmetry=sym,
                                  text=texts.T33["own_moments"]))
            continue
        if not asked:
            rows.append(FolderRow(path.name, path, asked, "as_usual", text=texts.T33["as_usual"]))
            continue
        rows.append(_plan_file(path, st, ox, asked, request, code))
    return FolderPlan(request, code, rows, _moment_problems(request, structures)[1])


def _plan_file(path, st, ox, asked, request, code) -> FolderRow:
    from mace.magnetic import study as study_mod
    planned = study_mod.plan(st, request, code=code, source=path, oxidation=ox)
    cls = request.order
    row = FolderRow(path.name, path, asked, "orderings", study=planned)
    reason = None
    try:
        picked = study_mod.pick(planned)
    except study_mod.PickNeeded as exc:
        row.status = "none_chosen"
        row.text = texts.T33["none_chosen"].format(n=exc.count)
        return row
    except study_mod.Refused:
        reason = texts.T33["nothing_too_many"].format(n=_tried(planned))
        picked = [o for o in (planned.fm,) if request.with_fm and o is not None]
        if planned.nm:
            picked.append(study_mod._nm_entry())
    if reason is None and cls in ("antiferromagnetic", "ferrimagnetic") and not planned.orderings:
        reason = _nothing_reason(planned, cls)
    row.picked = picked
    row.ids = [o["id"] for o in picked]
    row.symmetry = [_symmetry_text(o, planned.parent.get("operations")) for o in picked
                    if o.get("cls") != "nonmagnetic"]
    if reason is not None:
        if picked:
            row.text = texts.T33["nothing_with"].format(ids=", ".join(row.ids), reason=reason, **{"class": cls})
        else:
            row.status = "nothing"
            row.text = texts.T33["nothing"].format(reason=reason)
        row.symmetry = []
    else:
        row.text = ", ".join(row.ids)
    return row


def _tried(planned) -> int:
    """How many inputs the rule asked for when ``pick`` refused it: the class's picked orderings and the "also
    write" entries."""
    req = planned.request
    n = len(planned.orderings)
    if isinstance(req.pick, str) and req.pick.startswith("first:"):
        n = min(n, int(req.pick.split(":")[1]))
    return n + int(bool(req.with_fm and planned.fm is not None)) + int(bool(planned.nm))


def _nothing_reason(planned, cls) -> str:
    """Why the asked class gives nothing: the cap of 16 magnetic sites, else that no ordering of it fits."""
    req = planned.request
    for c in (planned.result.capped if planned.result is not None else []):
        if c["reason"] == "too_many_sites":
            return texts.T33["nothing_sites"].format(n=c["sites"])
        if c["reason"] == "sweep_cut" and not c.get("searched"):
            return texts.T33["nothing_sites"].format(n=_primitive_sites(planned))
    where = texts.cli_text(texts.where(req.cell, req.supercell))
    return texts.T33["nothing_none_fits"].format(where=where, **{"class": cls})


def _primitive_sites(planned) -> int:
    from mace.magnetic import cells
    par = cells.parent(planned.structure, planned.table.marks(), planned.request.symprec)
    return len(par.magnetic)


def _rule_text(request) -> str:
    parts = [texts.ORDER_LABELS[request.order]]
    if request.order in ("antiferromagnetic", "ferrimagnetic"):
        parts.append(texts.cli_text(texts.where(request.cell, short=True)))
        if request.pick == "all":
            parts.append(texts.RULE["all"])
        elif isinstance(request.pick, str) and request.pick.startswith("first:"):
            parts.append(texts.RULE["first"].format(n=int(request.pick.split(":")[1])))
    fm = request.with_fm and request.order in ("antiferromagnetic", "ferrimagnetic", "custom")
    nm = request.with_nm and request.order != "nonmagnetic"
    if fm and nm:
        parts.append(texts.RULE["both"])
    elif fm:
        parts.append(texts.RULE["fm"])
    elif nm:
        parts.append(texts.RULE["nm"])
    return ", ".join(parts)


def _cut_list(items: Sequence[str], room: int) -> str:
    text = ", ".join(items)
    if len(text) <= room:
        return text
    out = ""
    for it in items:
        nxt = (out + ", " + it) if out else it
        if len(nxt) + 2 > room:
            break
        out = nxt
    return (out + ", …") if out else "…"


def _cut_ids(ids: Sequence[str], room: int) -> str:
    """A list of ids cut to ``room`` columns with "…" and the count ("FM, FiM-1, …, 12 in all")."""
    tail = ", …, %d in all" % len(ids)
    out = ""
    for it in ids:
        nxt = (out + ", " + it) if out else it
        if len(nxt) + len(tail) > room:
            break
        out = nxt
    return out + tail


def folder_lines(plan: FolderPlan, width: int = 80) -> List[str]:
    """The summary of MAG-SPEC §11.2: the rule, one line per file (File, Magnetic, Writes, Symmetry left; a long
    symmetry list cut with "…" to fit), and the closing line (left out while a file needs a pick rule)."""
    lines = _wrap(texts.plural(texts.T33["header"].format(n=len(plan.rows), rule=_rule_text(plan.request))), width,
                  "  ")
    cols = texts.T33["columns"]
    lines.append(("  %-16s %-9s %-35s %s" % cols).rstrip())
    for r in plan.rows:
        start = "  %-16s %-9s " % (r.file, ", ".join(r.asks) if r.asks else "none")
        if r.symmetry and r.status in ("orderings", "own_moments"):
            text = r.text if len(r.text) <= 35 or not r.ids else _cut_ids(r.ids, 35)
            start += "%-35s " % text
            room = width - 1 - len(start)
            lines.append(start + _cut_list(r.symmetry, room))
        elif len(start + r.text) <= width - 1:
            lines.append((start + r.text).rstrip())
        else:                                   # a long reason continues under the Writes column
            lines += textwrap.wrap(r.text, width - 1, initial_indent=start, subsequent_indent=" " * len(start),
                                   break_long_words=False, break_on_hyphens=False)
    if not plan.needs_pick:
        counts = {"orderings": [r for r in plan.rows if r.status == "orderings"],
                  "own_moments": [r for r in plan.rows if r.status == "own_moments"],
                  "as_usual": [r for r in plan.rows if r.status == "as_usual"],
                  "nothing": [r for r in plan.rows if r.status == "nothing"]}
        parts = []
        for key in ("orderings", "own_moments", "as_usual", "nothing"):
            k = len(counts[key])
            if k:
                parts.append(texts.T33_PARTS[key].format(k=k, m=sum(r.inputs for r in counts[key])))
        lines += _wrap(texts.plural(texts.T33["closing"].format(inputs=plan.inputs, n=len(plan.rows),
                                                                 parts=", ".join(parts))), width, "  ")
    return lines


def reason(exc: Exception) -> str:
    """What a file's failed write says: the refusal's words, or for an error of the program its class too (the text
    of a KeyError is only the key)."""
    if isinstance(exc, (LookupError, TypeError, AttributeError, AssertionError, NameError)):
        return "internal error (%s: %s)" % (type(exc).__name__, exc)
    return str(exc)


def expand_folder(plan: FolderPlan, *, target: Any, run_one: Callable[..., Any], run_plain: Callable[[Path], Any],
                  overwrite: bool = False, write: Callable[[str], Any] = print, list_only: bool = False,
                  width: int = 80, failed: Optional[Callable[[Path, Exception], Any]] = None) -> List[Any]:
    """Print the summary and write every file of the plan: a study per file with orderings (``run_one`` per
    ordering, as ``expand``), ``run_plain(path)`` for a file written as usual or from its own moments (exactly the
    call a run without the rule makes), nothing for a file the rule gives nothing. Raises ``FolderPickNeeded``
    before writing anything when a file needs a pick rule. A file refused only while its inputs are written goes to
    ``failed`` (its path, the error) and the next one is written; without ``failed`` its error is raised."""
    from mace.magnetic import study as study_mod
    for line in folder_lines(plan, width):
        write(line)
    if plan.needs_pick:
        raise FolderPickNeeded(plan.needs_pick)
    if list_only:
        return []
    for r in plan.rows:                         # the whole folder is settled before its first file is written
        if r.status == "orderings" and r.picked:
            try:
                study_mod.check(r.study, r.picked, target, name=r.path.stem, overwrite=overwrite)
            except study_mod.Exists as exc:
                raise study_mod.Exists("%s: %s" % (r.file, exc)) from None
    done = []
    for r in plan.rows:
        try:
            if r.status in ("as_usual", "own_moments"):
                done.append(run_plain(r.path))
            elif r.status == "orderings" and r.picked:
                written = study_mod.write(r.study, r.picked, target, name=r.path.stem, overwrite=overwrite)
                _run_all(r.study, written, run_one)
                done.append(written)
        except EOFError:                        # the answers ended: the run's end, no file's error
            raise
        except Exception as exc:  # boundary: with ``failed``, what a writer refuses is that file's error
            if failed is None:
                raise
            failed(r.path, exc)
    return done
