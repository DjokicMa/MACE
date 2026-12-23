"""A code's generated command-line flags (CODES §10.4; QE.md Q18).

The glue between ``mace_cli`` and ``mace.codes.schema``: the flags of a (code, calculation type) come from
the code's option specs through ``schema.add_arguments``, the only flag generator; what the user typed comes
back through ``schema.values_from_namespace``; everything else resolves in ``schema.validate`` (the user's
value, then the parent's, the mapped value, MACE's deviation, the policy; CODES §9). No flag spelling, choice
list or default lives here, so every default stays a user override (decision 58).

A parser is built only when a subcommand that needs it is dispatched, never while ``mace --help`` builds the
top-level parser: this module imports the standard library only at module level, and the registry, the
generators and the selection types inside the functions that use them.

``convert_main`` is ``mace convert --code <name>`` for every code but the default (QL-H1b; QE.md Q18, LAMMPS.md
LK39): a CIF read through the GUI's and ``mace preopt``'s origin-resolving reader, or a finished run of any code
(another code's run through the cross-code handoff, ``mace.codes.next``'s read: the follow-up ``mace next`` writes);
the dimensionality detected from the structure (``--dimensionality`` overrides it); the code's generated flags, an
options file, the generated prompts or ``--batch``; then the run name (``format_name`` over the backend's
``name_parts``) and ``backend.write_input`` into the current folder (``--output-dir`` names another).
``convert_folder`` is ``--cif-dir``: each CIF of a folder in turn, as one CIF is written; ``--preview`` shows what
would be written and writes nothing.
"""
import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple


def _selection(code: str, calc_type: str, method: Optional[str], method_class: Optional[str],
               dimensionality: Optional[int] = None) -> Any:
    from mace.core.selection import PartialSelection
    extra = {"method_class": method_class} if method_class is not None else {}
    return PartialSelection(code=code, calc_type=calc_type, method=method, dimensionality=dimensionality, extra=extra)


def specs(code: str, calc_type: str, *, method: Optional[str] = None, method_class: Optional[str] = None,
          ctx: Any = None) -> Tuple[Any, ...]:
    """The option specs of ``code`` for ``calc_type`` (``schema.specs_for``). ``UnknownCode`` for a name that
    is not registered, ``CodeUnavailable`` (with its reason) for a code that cannot be loaded."""
    from mace.codes import schema
    return schema.specs_for(_selection(code, calc_type, method, method_class), ctx=ctx)


def add_arguments(parser: Any, code: str, calc_type: str, **selection: Any) -> Tuple[Any, ...]:
    """Add the generated flags of ``code`` for ``calc_type`` to ``parser`` (a parser or an argument group)
    and return the specs they came from. ``selection``: ``method``, ``method_class``, ``ctx``."""
    from mace.codes import schema
    out = specs(code, calc_type, **selection)
    schema.add_arguments(parser, out)
    return out


def subparser(code: str, calc_type: str, *, prog: Optional[str] = None,
              **selection: Any) -> Tuple[argparse.ArgumentParser, Tuple[Any, ...]]:
    """A fresh parser holding the generated flags of ``code`` for ``calc_type``, and its specs; built on
    demand, for the subcommand being dispatched."""
    from mace.utils import helpfmt
    parser = argparse.ArgumentParser(prog=prog, formatter_class=helpfmt.MaceHelpFormatter)
    return parser, add_arguments(parser, code, calc_type, **selection)


def values(ns: Any, specs: Sequence[Any]) -> Dict[str, Any]:
    """Only what the user typed, in canonical form (``ValueError`` with the codec's text for a bad value)."""
    from mace.codes import schema
    return schema.values_from_namespace(ns, specs)


def resolve(code: str, calc_type: str, typed: Mapping[str, Any], *,
            parent_values: Optional[Mapping[str, Any]] = None, ctx: Any = None,
            **selection: Any) -> Tuple[Dict[str, Any], List[Any]]:
    """The resolved values of every visible spec and the refusals (``schema.validate``): ``typed`` wins,
    then ``parent_values`` (a parent of the same code), then MACE's defaults.

    ``typed`` is what ``values`` returned: canonical values, already checked by the codec with the CLI's
    texts. They are validated as canonical (source ``plan``), so 1-based atom numbers are not shifted twice."""
    from mace.codes import schema
    found = specs(code, calc_type, ctx=ctx, **selection)
    sel = _selection(code, calc_type, selection.get("method"), selection.get("method_class"))
    return schema.validate(found, typed, sel, ctx=ctx, parent_values=parent_values, source="plan")


# --- mace convert --code <name> (QL-H1b) ------------------------------------------------------------------------

#: CRYSTAL's text for a missing ASE (``NewCifToD12.py``: the same words and exit status)
NO_ASE = "mace convert needs ase to read CIF files: pip install ase (or conda install -c conda-forge ase)"
NOT_A_SOURCE = ("mace convert --code {code} reads a CIF file, a {label} input or a finished {label} run: {name} is "
                "none of these")
#: the same refusal where only a finished run is read (``follow_up_values`` without ``inputs``: ``mace next``, the
#: workflow engine)
NOT_A_RUN_SOURCE = "mace convert --code {code} reads a CIF file or a finished {label} run: {name} is neither"
#: the parser error of a missing source
NO_SOURCE = "give a CIF file, a {label} input or a finished {label} run"
#: an input as the source (MAG-SPEC §4.9 (b)): its notes on the standard error, and an input MACE cannot read back
FROM_INPUT = "settings and geometry are read from the input itself, not from a finished run."
READ_ITSELF = "read from the input itself; not read: {unread}."
HAND_WRITTEN = "{name} was not written by MACE: its structure and model cannot be read from the script"
EDITED = "{name} was changed after MACE wrote it: its structure and model cannot be read from the script"
#: a read input whose functional is not read, written without one given (--batch)
NO_FUNCTIONAL = "the functional of {name} is not read from it: give {flag}"
#: the module that reads a hand-written or hand-edited input back, per code that has one
INPUT_READERS = {"qe": "mace.codes.qe.from_input"}
#: a code whose backend does not read finished runs yet (its ``final_structure`` raises ``NotImplementedError``)
SOURCE_LATER = ("mace convert --code {code} reads a CIF file; converting a finished {label} run arrives in a later "
                "MACE release")
NO_FINAL = "{name} holds no final structure (the run wrote none): convert its input's CIF instead"
#: a writer that needs ASE for a finished run's structure (``Structure.to_ase``); CIF sources get ``NO_ASE`` first
NO_ASE_WRITER = ("mace convert --code {code} needs ase to {purpose}: pip install ase (or conda install -c "
                 "conda-forge ase)")
ASE_PURPOSE = {"lammps": "type the force field"}
#: the method's specs of a code whose method is a spec (QE's functional and dispersion)
METHOD_KEYS = ("method.functional", "method.dispersion")
NAME_REFUSED = "the material name {m} cannot be written into a {label} run name: rename the CIF"
EXISTS = "{file} exists: rename it, move it, or give --overwrite"
#: what ``EXISTS`` adds before the first question when the name is the finished parent run's own input (U-318)
PARENT_OWN = "(the parent's own input has this name: give --output-dir DIR)"
#: --overwrite on the finished parent's own input: refused, the parent's input is never replaced
PARENT_OWN_KEPT = ("{file} is the input of the finished parent run, which --overwrite does not replace: give "
                   "--output-dir DIR to write the new input in another folder")
HIDDEN = "{label} runs inside MACE: mace convert writes inputs only for the codes mace convert --help lists"
OPTIONS_FILE = "{code}_options.json"
OPTIONS_SCHEMA = "mace.convert-options/1"
#: ``--opt-type`` (QE.md Q18, D28): CRYSTAL's words for what an optimization moves, as ``opt.cell_relax``
OPT_TYPES = {"ATOMONLY": False, "FULLOPTG": True}
OPT_TYPE_LABELS = {"ATOMONLY": "atoms only", "FULLOPTG": "cell and atoms"}
DEFAULT_CALC = "OPT"            # CRYSTAL's convert default (QE_PARITY.md §3.2 step 4), when the code runs it
DIMENSIONALITY_LABELS = {3: "3D (bulk)", 2: "2D (slab)", 1: "1D (polymer)", 0: "0D (molecule)"}
#: the question of a code whose method axis is its model (LAMMPS's force field, LK39)
MODEL_TEXT = {"forcefield": "force field"}
#: ``--cif-dir``: the lines of CRYSTAL's ``mace convert --cif-dir`` (``NewCifToD12.process_cifs`` and ``main``)
FOUND = "Found {n} CIF files to process"
NONE_FOUND = "No CIF files found in {folder}"
PROCESSING = "Processing {cif}..."
SKIPPED = "Error processing {cif}: {reason}"
#: the reason of a CIF the reader failed on without one
UNREADABLE = "it could not be read as a CIF file"
#: an input this run wrote from another CIF of the folder is never written over, with --overwrite too
WRITTEN_HERE = "{file} was written from {cif} in this run: it is not written over"
NONE_WRITTEN = "No {label} input was written for the {n} CIF file(s) in {folder}."
NOT_A_FOLDER = "{folder} is not a folder"
#: ``--preview``: each file the run would write, by name (the "Wrote <name>" line's form), then its text
WOULD_WRITE = "Would write {name}:"
#: MACE's own records beside an input (the run record, a checksum list): written with it, not shown by ``--preview``
RECORD_SUFFIXES = (".mace.json", ".sha256")


class _Refused(Exception):
    """A refusal of ``convert_main``: its text goes to stderr and the exit status is ``status``."""

    def __init__(self, text: str, status: int = 2):
        super().__init__(text)
        self.status = status


class _Unread(_Refused):
    """A CIF the reader fails on (``UNREADABLE`` and the reader's own words: no file name, the caller has it)."""

    def __init__(self, exc: Exception):
        super().__init__("%s (%s)" % (UNREADABLE, exc) if str(exc) else UNREADABLE, status=1)


def count_answers() -> None:
    """Rule B (S-71) for this command's questions: from here on every answer is counted, so that with no terminal a
    refused one keeps the command from writing (``piped_answers.stop_if_answers_refused`` before each file):
    ``menu_nav.set_command`` under the command's name, the one ``mace_cli`` gave ``piped_answers``."""
    from mace.codes.crystal.d12 import menu_nav
    from mace.utils import piped_answers
    menu_nav.set_command(piped_answers.COMMAND)


def saved_dimensionality(n: Optional[int], detected_n: Optional[int], given_n: Optional[int]) -> Optional[int]:
    """The dimensionality an options file keeps (U-304): ``n`` when a flag or an options file gave it (``given_n``)
    or it differs from the detected one; None for a detected value, which the next file detects itself. The one rule
    of ``--save-options``, the save question and GUI Setup's Options file."""
    return n if given_n is not None or n != detected_n else None


def _err(text: str) -> None:
    """A refusal or note on stderr, wrapped for a terminal there (``ui.wrap``; a pipe gets the text unchanged, U-310)."""
    from mace.utils import ui
    sys.stderr.write(ui.wrap(text.rstrip(), stream=sys.stderr) + "\n")


def _say(text: str) -> None:
    from mace.utils import ui
    ui.print(text)


#: a note of the written run's record, after its "Wrote <name>" lines (and after ``--preview``'s text)
NOTE_LINE = "Note: {text}"


def _say_notes(paths, code: str, say=_say, more: Sequence[str] = ()) -> None:
    """The notes of the run record among ``paths`` (``<name>.mace.json``: ``run.<code>.notes``, the writer's own
    words), each once and in the record's order, then ``more`` (the selection's version notes,
    ``versions.selection_notes``), one ``Note:`` line each through ``say``; nothing without notes."""
    import json
    texts: List[str] = []
    for p in paths:
        if not str(p).endswith(".mace.json"):
            continue
        try:
            run = json.loads(Path(p).read_text(encoding="utf-8")).get("run") or {}
        except (OSError, ValueError):
            break
        texts = list((run.get(code) or {}).get("notes") or ())
        break
    for text in dict.fromkeys(texts + list(more)):
        say(NOTE_LINE.format(text=text))


def _method_class(backend: Any) -> Optional[str]:
    """The code's first supported method class (QE ``dft``, LAMMPS ``forcefield``)."""
    for cls, row in backend.capabilities.method_classes.items():
        if row[0] == "supported":
            return cls
    return None


def _calc_types(backend: Any) -> List[str]:
    return [k for k, row in backend.capabilities.calc_kinds.items() if row[0] == "supported"]


def _models(backend: Any, method_class: Optional[str]) -> Tuple[str, ...]:
    """The method names of a code whose method axis is its model (LAMMPS's force fields; LK39); the first is the
    default (``ModelSupport.names`` order)."""
    support = backend.capabilities.models.get(method_class) if method_class else None
    return tuple(support.names) if support is not None else ()


def setting_choice(code: str, backend: Any, calc_type: str, method_class: Optional[str], value: Any) -> Optional[str]:
    """A Settings default of the method (QE's functional, LAMMPS's force field: ``folder_settings.CODE_SETUP_ENV``)
    as the method list names it, matched without regard to case; None when the list does not offer it for this
    calculation (never free text). The CLI and the GUI's Setup pane read a setting through this one check."""
    if not isinstance(value, str) or not value.strip():
        return None
    from mace.codes import schema
    want = value.strip().lower()
    listed = specs(code, calc_type, method_class=method_class)
    key = method_dest(listed, None)             # a method spec (QE's functional) first, as _parser's model flag
    found = next((s for s in listed if s.key == key), None)
    names: Sequence[Any] = ([c.value for c in schema._offered_choices(found, {}, None, code) if c.offered]
                            if found is not None else _models(backend, method_class))
    hit = next((n for n in names if str(n).lower() == want), None)
    if hit is None or axis_refusal(code, calc_type, "method", hit, method_class=method_class,
                                   ctx=version_context()) is not None:
        return None
    return hit


def axis_refusal(code: str, calc_type: str, axis: str, value: Any, *, method: Optional[str] = None,
                 method_class: Optional[str] = None, dimensionality: Optional[int] = None,
                 ctx: Any = None) -> Optional[str]:
    """The definition's reason for refusing ``value`` on ``axis`` (CODES §7, R30): the first ``base.evaluate``
    refusal that names the axis, the text ``options()`` lists; ``None`` when nothing refuses it. ``mace convert
    --code`` refuses a calculation type or a method with it before its parser's own choice error."""
    from mace.codes import base
    from mace.core.selection import OfferContext
    sel = _selection(code, calc_type, method, method_class, dimensionality).with_(axis, value)
    found = base.evaluate(sel, ctx if ctx is not None else OfferContext(), stop_at_first=False)[0]
    return next((r.reason for check, r in found if axis in check.axes), None)


def version_context(code: Optional[str] = None, paths: Sequence[Any] = (), *, structure: Any = None) -> Any:
    """An ``OfferContext`` (with ``structure``) holding the installed versions (``versions.offer_context``: the
    pinned version, the banner of a finished ``code`` run among ``paths``, the stored detection): the verdicts of
    ``mace convert --code`` are judged with it."""
    from mace.codes import versions
    from mace.core.selection import OfferContext
    return versions.offer_context(OfferContext(structure=structure), parents=versions.run_parents(code, paths))


def reads_runs(backend: Any) -> bool:
    """Whether ``backend`` reads a finished run's structure: its ``final_structure`` is not a later work package's
    stub (``NotImplementedError``). Probed on a path that cannot exist, so nothing is read or written."""
    import os
    try:
        backend.final_structure(Path(os.devnull) / "mace-convert-probe")
    except NotImplementedError:
        return False
    except Exception:  # boundary: a real reader failing on the probe path still reads runs
        return True
    return True


def opt_type_key(found: Sequence[Any]) -> str:
    """The key ``--opt-type`` sets: the code's own switch whose default is bound to ``opt.cell_relax`` (LAMMPS's
    ``lammps.box_relax``, C5, which refuses ``opt.cell_relax`` itself; REV-W18 finding 17), else ``opt.cell_relax``
    (QE, D28)."""
    return next((s.key for s in found if s.key != "opt.cell_relax" and s.type == "bool"
                 and getattr(s.default, "setting", None) == "opt.cell_relax"), "opt.cell_relax")


def method_dest(found: Sequence[Any], model_dest: Optional[str]) -> Optional[str]:
    """The dest of the flag that sets the method axis: the model flag, or the first ``method.*`` spec (QE's
    functional)."""
    return model_dest or next((s.key for s in found if s.key.startswith("method.")), None)


def _typed_method(argv: Sequence[str], parser: argparse.ArgumentParser, dest: Optional[str]) -> Optional[str]:
    """The method value typed on the command line, read before ``parser`` checks its choices."""
    flags = next((a.option_strings for a in parser._actions if a.dest == dest), ()) if dest else ()
    if not flags:
        return None
    p = argparse.ArgumentParser(add_help=False, exit_on_error=False)
    p.add_argument(*flags, dest="value", default=None)
    try:
        return p.parse_known_args(list(argv))[0].value
    except argparse.ArgumentError:           # a flag without its value: the full parser says so
        return None


def _pre_parser() -> argparse.ArgumentParser:
    from mace.utils.folder_settings import both_spellings
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--code")
    p.add_argument("--calc-type", dest="calc_type")
    p.add_argument("--options-file", dest="options_file", default=None)
    p.add_argument("--save-options", dest="save_options", action="store_true")
    p.add_argument("--batch", action="store_true")
    return both_spellings(p, ("--calc-type", "--options-file", "--save-options"))


def _options_path(code: str, pre: Any) -> Optional[Path]:
    """The options file read: ``--options_file``, else, with ``--batch``, ``<code>_options.json`` in the current
    folder when it exists (CRYSTAL's ``--batch`` reads its default file too; REV-W18 finding 18); ``None`` for none.
    With ``--save-options`` a named file that does not exist yet is the one written, not read."""
    if pre.options_file:
        named = Path(pre.options_file)
        return None if getattr(pre, "save_options", False) and not named.exists() else named
    default = Path(OPTIONS_FILE.format(code=code))
    return default if pre.batch and default.is_file() else None


def options_data(code: str, calc_type: Optional[str], dimensionality: Optional[int], method: Optional[str],
                 values: Mapping[str, Any]) -> Dict[str, Any]:
    """The options file's content (``{"schema", "code", "calc_type", "dimensionality", "method", "values"}``, the
    values canonical): what the save question, ``--save-options`` and the GUI's Options file section write, and
    ``--options-file`` reads."""
    from mace.codes import schema
    return {"schema": OPTIONS_SCHEMA, "code": code, "calc_type": calc_type, "dimensionality": dimensionality,
            "method": method, "values": schema._thaw(dict(values))}


def options_text(data: Mapping[str, Any]) -> str:
    """The options file's text (one writer for the CLI and the GUI)."""
    import json
    return json.dumps(data, indent=1, sort_keys=True) + "\n"


def save_options(path: Path, data: Mapping[str, Any]) -> None:
    """Write ``data`` (``options_data``) to ``path`` and say how to read it back (not after a refused piped answer,
    Rule B)."""
    from mace.utils.piped_answers import note_written, stop_if_answers_refused
    stop_if_answers_refused()
    path.write_text(options_text(data), encoding="utf-8")
    note_written(_shown_path(path))                     # w1's end-of-input sentence names it (U-311)
    _say("Saved the options to %s (mace convert --code %s --batch --options-file %s)" % (path.name, data["code"],
                                                                                         path.name))


def _shown_path(path: Path) -> str:
    """A written file as the user names it: relative to the working folder when it lies under it."""
    try:
        return str(Path(path).resolve().relative_to(Path.cwd().resolve()))
    except ValueError:
        return str(path)


#: the top-level keys of the saved form (``options_data``); the settings are in ``values``
OPTIONS_KEYS = ("schema", "code", "calc_type", "dimensionality", "method", "values")
NOT_OPTIONS = ('{file} is not a mace convert options file: it holds its settings in a "values" object beside '
               '"schema": "%s", as --save-options writes them' % OPTIONS_SCHEMA)


def read_options(path: Path, name: Any = None) -> Dict[str, Any]:
    """The content of the options file ``path`` as ``--options-file`` takes it (``mace convert --code`` and the code
    pane's Options file section): refused, named ``name`` (default the path), when it cannot be read or is not the
    form ``options_data`` writes (a ``values`` object, ``schema`` when given ``OPTIONS_SCHEMA``, no other top-level
    key), so no setting of the file is ever ignored (F-PXH-3)."""
    import json
    name = path if name is None else name
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise _Refused("%s cannot be read: %s" % (name, exc))
    if (not isinstance(data, dict) or not isinstance(data.get("values"), dict)
            or data.get("schema", OPTIONS_SCHEMA) != OPTIONS_SCHEMA or set(data) - set(OPTIONS_KEYS)):
        raise _Refused(NOT_OPTIONS.format(file=name))
    return data


def _load_options(path: Optional[Path]) -> Dict[str, Any]:
    """A saved options file (``{"schema", "code", "calc_type", "dimensionality", "method", "values"}``,
    ``read_options``); {} for none."""
    if path is None:
        return {}
    data = read_options(path)
    _say(_escape("Loaded options from %s" % path))
    return data


# --- the questions before the generated prompts: the selection axes (round 27 item 5; decision 54) ---------------

def _axis_prompt(label: str, text: str, n: int, default: str) -> str:
    return "Select %s %s (1-%d) [%s]: " % (label, text, n, default)


def _model_text(method_class: Optional[str]) -> str:
    return MODEL_TEXT.get(method_class or "", "model")


def _save_prompt(label: str, name: Optional[str] = None) -> str:
    """QE_PARITY.md §3.2 step 16 (CRYSTAL's "Save these options for future batch processing?" is a Setup known
    question, so the words differ: S1): the question names the file it writes (U-313; ``name``, default the code's
    ``<code>_options.json``)."""
    if name is None:
        from mace.codes import schema
        name = OPTIONS_FILE.format(code=schema._code_for(label) or label.lower())
    return "%s save these options to %s? [Y/n] " % (label, name)


def _save_line(name: str, default: bool) -> str:
    """The line printed before the save question (not part of it): what the file changes (U-313)."""
    if default:
        return "  Later --batch runs in this folder read %s." % name
    return "  Later runs read it with --options-file %s." % name


def axis_regexes(label: str) -> Dict[str, str]:
    """``answer_driver`` regexes of the questions ``convert_main`` asks itself: the dimensionality, the calculation
    type, the ensemble (MD), a model method (``Select <label> force field``), the save question and ``--cif-dir``'s
    question whether the first file's answers do for the others."""
    import re
    rx = {key: r"(?:^|\n)" + re.escape("Select %s %s" % (label, text)) + r" \(1-\d+\) \[[^\n]*\]: $"
          for key, text in (("dimensionality", "dimensionality"), ("calc_type", "calculation type"),
                            ("ensemble", "ensemble"))}
    texts = "|".join(re.escape(t) for t in sorted(set(MODEL_TEXT.values()) | {"model"}))
    rx["method"] = r"(?:^|\n)" + re.escape("Select %s " % label) + "(?:%s)" % texts + r" \(1-\d+\) \[[^\n]*\]: $"
    rx["save"] = r"(?:^|\n)" + re.escape("%s save these options to " % label) + r"[^\n?]+\? \[Y/n\] $"
    rx["reuse"] = r"(?:^|\n)" + re.escape("%s use these answers for the other " % label) + r"\d+ files?\? \[Y/n\] $"
    return rx


def _reuse_prompt(label: str, n: int) -> str:
    """``--cif-dir`` without ``--batch``: the first file's answers for the others (provisional words)."""
    return "%s use these answers for the other %d file%s? [Y/n] " % (label, n, "" if n == 1 else "s")


def _axis_items(choices: Sequence[Any]) -> List[Tuple[Any, str, bool, str, str, str]]:
    """(value, label, offered, caption, reason, note) of each choice: a ``(value, label)`` pair is offered; a
    ``Choice`` keeps its own (UX-1 §1.8; the note of an offered one: the installed version's)."""
    out = []
    for c in choices:
        if isinstance(c, tuple):
            out.append((c[0], c[1], True, "", "", ""))
        else:
            out.append((c.value, c.label, c.offered, c.short, c.reason, c.note if c.offered else ""))
    return out


def _axis_walk(questions: Sequence[Tuple[Any, ...]], answers: Dict[str, Any], start: int,
               label: str, read: Any, write: Any) -> None:
    """Ask ``questions`` from ``start``: Enter keeps the answer shown, "b" goes back one question.

    A question is ``(key, text, choices)`` or ``(key, text, choices, extra)``: ``choices`` are ``(value, label)``
    pairs or ``Choice``s (a grayed one listed ``n: <label> (not available: <caption>)``), or a function of the
    answers so far that returns them; ``extra`` may give a ``heading`` line over the list and a ``when(answers)``
    that skips the question. A list that offers one value is still asked (UX-1 §1.10). A grayed answer, Enter on a
    grayed default included, re-asks after ``<label> is not available: <reason>``; piped answers that keep naming
    it stop the run with the reason (exit 2), as a refused flag does."""
    from mace.codes.labels import DETECTED
    from mace.utils.piped_answers import MAX_INVALID_PIPED_ANSWERS, stdin_is_terminal, stop_if_out_of_step

    def shown_(i):
        when = questions[i][3].get("when") if len(questions[i]) > 3 else None
        return when is None or when(answers)

    j = start
    while 0 < j < len(questions) and not shown_(j):     # back into the axis questions: the last one shown
        j -= 1
    while j < len(questions):
        key, text, choices = questions[j][:3]
        extra = questions[j][3] if len(questions[j]) > 3 else {}
        if not shown_(j):
            j += 1
            continue
        every = _axis_items(choices(answers) if callable(choices) else choices)
        groups = extra.get("groups")
        groups = (groups(answers) if callable(groups) else groups) or []
        grouped = {kind for _, kinds in groups for kind in kinds}
        items = [it for it in every if it[0] not in grouped]     # a grouped kind is named, not numbered (U-321)
        if extra.get("heading"):
            write("  %s:" % extra["heading"])
        for n, (_, lab, offered, caption, _, note) in enumerate(items, 1):
            if offered:
                write("  %d: %s (%s)" % (n, lab, note) if note else "  %d: %s" % (n, lab))
            else:
                write("  %d: %s (not available: %s)" % (n, lab, caption) if caption else
                      "  %d: %s (not available)" % (n, lab))
        if groups:
            from mace.utils import ui
            for sentence, kinds in groups:       # the lines mace next --list prints
                head = "  %s: " % sentence
                write(head + ui.wrap(", ".join(kinds), indent=len(head)))
        shown = next((lab for v, lab, *_ in items if v == answers.get(key)), None)
        if shown is None:                        # the kept answer is not listed: the first offered one
            first = next((it for it in items if it[2]), items[0])
            answers[key], shown = first[0], first[1]
        prompt = _axis_prompt(label, text, len(items), shown)
        invalid = 0
        while True:
            answer = read(prompt).strip()
            low = answer.lower()
            if low in ("b", "back"):
                back = next((i for i in range(j - 1, -1, -1) if shown_(i)), None)
                if back is None:
                    write("nothing to go back to")
                    continue
                j = back
                break
            hit = None
            if answer.isdigit() and 1 <= int(answer) <= len(items):
                hit = items[int(answer) - 1]
            elif low == "":
                hit = next(it for it in items if it[0] == answers[key])
            else:                                # by name: a grouped kind too, which then says its reason
                hit = next((it for it in every if low in (it[1].lower(), str(it[0]).lower(),
                                                          it[1].lower().replace(DETECTED.lower(), ""))), None)
            if hit is not None and not hit[2]:
                invalid += 1
                plain = hit[1].replace(DETECTED, "")
                write("%s is not available: %s" % (plain, hit[4]) if hit[4] else "%s is not available" % plain)
                if invalid >= MAX_INVALID_PIPED_ANSWERS and not stdin_is_terminal():
                    raise _Refused(hit[4] or "%s is not available" % plain)
                continue
            if hit is not None:
                answers[key] = hit[0]
                j += 1
                break
            invalid += 1
            write("Enter a number from 1 to %d." % len(items))
            stop_if_out_of_step(invalid, prompt, "one of " + ", ".join(str(n) for n in range(1, len(items) + 1)))


def _parser(code: str, backend: Any, calc_type: str, method_class: Optional[str]
            ) -> Tuple[argparse.ArgumentParser, Tuple[Any, ...], Optional[str]]:
    """The full parser of ``mace convert --code <code>``: the generated flags of the code and calc type, then the
    convert flags (``--batch``, ``--options-file``, which reads as ``--options_file`` too). Returns the parser, the
    specs and the dest of the model flag (``None`` when the method is a spec, as QE's functional)."""
    from mace.codes import schema
    from mace.utils import helpfmt
    parser = argparse.ArgumentParser(prog="mace convert --code %s" % code, formatter_class=helpfmt.MaceHelpFormatter)
    found = specs(code, calc_type, method_class=method_class)
    sel = _selection(code, calc_type, None, method_class)
    make = getattr(backend, "prompt_layout", None)
    # one group per layout section, titled with its label, help lines and metavars from labels.py (UX-1 §1.10)
    schema.add_arguments(parser, [s for s in found if s.key != "opt.cell_relax" or opt_type_key(found) == s.key],
                         layout=make(sel) if make is not None else None, selection=sel)
    keys = {s.key for s in found}
    g = parser.add_argument_group("mace convert")
    g.add_argument("source", nargs="?", help=("a CIF file, a %s input, or a finished run of this code or of another "
                                              "code" if code in INPUT_READERS else
                                              "a CIF file, or a finished %s run of this code or of another code")
                   % backend.label if reads_runs(backend) else "a CIF file")
    g.add_argument("--code", default=code, help="the code whose input is written")
    if "calc_type" not in keys:
        g.add_argument("--calc-type", dest="calc_type", default=argparse.SUPPRESS,
                       choices=_calc_types(backend), help="calculation type (default %s)" % DEFAULT_CALC)
    model_dest = None
    models = _models(backend, method_class)
    if not any(k.startswith("method.") for k in keys) and models:
        model_dest = "convert_model"
        g.add_argument("--method-%s" % method_class.replace("_", "-"), dest=model_dest, choices=models,
                       default=None, help="the %s (default %s)" % (method_class, models[0]))
    g.add_argument("--dimensionality", type=int, choices=(0, 1, 2, 3), default=None,
                   help="periodic dimensions of the structure (default: detected from its vacuum)")
    g.add_argument("--cif-setting", dest="cif_setting", default=None, metavar="SETTING",
                   help="read a CIF without symmetry operators in this setting of its space group instead of the "
                        "one the file names: standard, a choice code (cab, b2, ...), origin1, origin2, hexagonal "
                        "or rhombohedral (default: as the file says)")
    if getattr(backend, "child_parent_values", None) is not None:      # the backend's own parent route (LK37)
        g.add_argument("--%s-supercell-from" % code.replace("_", "-"), dest="parent_supercell_from",
                       choices=("rule", "parent"), default=None,
                       help="a finished run whose supercell you set: the rule for this structure, or the parent's "
                            "supercell (asked when not given and the run's structure is a supercell, --batch then "
                            "takes the rule; otherwise the parent's is kept)")
    if reads_runs(backend):                        # another code's finished run: the handoff answers (mace next's)
        from mace.codes import next as code_next
        code_next.add_handoff_arguments(g)
    if "opt.cell_relax" in keys:
        g.add_argument("--opt-type", dest="opt_type", choices=tuple(OPT_TYPES), default=None,
                       help="what is optimized: " + ", ".join("%s = %s" % kv for kv in OPT_TYPE_LABELS.items()))
    if "min.force_tol" in keys:                    # LAMMPS's Convergence list by name (QE's --opt-tier counterpart)
        g.add_argument("--min-tier", dest="min_tier", choices=tuple(MIN_TIERS), default=None, metavar="TIER",
                       help=helpfmt.choices_help("the minimization's convergence tier: sets --min-force-tol to the "
                                                 "tier's value, as the Convergence list does (not with "
                                                 "--min-force-tol)", MIN_TIERS))
    from mace.core.whole import REJOIN
    g.add_argument("--rejoin", choices=REJOIN, default=None,
                   help="atoms on the two sides of a cell boundary the run does not repeat: touching = joined only "
                        "when bonded or in contact across it (default), nearest = always joined, off = written as "
                        "the file places them (default: the options file's \"rejoin\", then MACE_REJOIN, then the "
                        "folder file's [setup] rejoin, then touching)")
    g.add_argument("--rejoin-margin", dest="rejoin_margin", type=float, default=None, metavar="LENGTH",
                   help="touching: in contact up to the two covalent radii plus this many Å (default: the options "
                        "file's \"rejoin_margin\", then MACE_REJOIN_MARGIN, then [setup] rejoin_margin, then 2.5)")
    g.add_argument("--overwrite", action="store_true", help="replace an existing input of the same name")
    g.add_argument("--batch", action="store_true", help="ask nothing: the flags, the options file and the defaults")
    g.add_argument("--options-file", dest="options_file", default=None, metavar="FILE", help="the saved options (default with "
                   "--batch: %s in this folder, when it exists)" % OPTIONS_FILE.format(code=code))
    g.add_argument("--save-options", dest="save_options", action="store_true", help="save these answers to "
                   "--options-file FILE (default %s here) without asking" % OPTIONS_FILE.format(code=code))
    from mace.utils.folder_settings import both_spellings     # --options_file reads too (round 70 Q9 a)
    g.add_argument("--explain-defaults", dest="explain_defaults", action="store_true",
                   help="print every resolved default with its origin and write nothing")
    g.add_argument("--explain-defaults-all", dest="explain_defaults_all", action="store_true",
                   help="as --explain-defaults, and list the settings left at %s's defaults too"
                        % _program(code))
    both_spellings(parser, ("--calc-type", "--explain-defaults", "--explain-defaults-all", "--opt-type",
                            "--options-file", "--save-options"))
    _folder_arguments(parser)
    _magnetic_flags(parser, found)
    kinds = _calc_types(backend)
    if len(kinds) > 1:                             # the page lists one calculation type's flags (U-305)
        listed = "%s or %s" % (", ".join(kinds[:-1]), kinds[-1])
        parser.epilog = "More flags depend on the calculation type: add --calc-type %s before --help." % listed
    return parser, found, model_dest


def _folder_arguments(parser: argparse.ArgumentParser) -> None:
    """``--cif-dir``, ``--output-dir`` and ``--preview`` in a group of their own, each multi-word flag in either
    spelling (round 70 Q9 a). A folder is read as CRYSTAL's ``mace convert --cif-dir`` reads one: its ``*.cif``
    files, not its subfolders."""
    from mace.utils.folder_settings import both_spellings
    g = parser.add_argument_group("Folders and preview")
    g.add_argument("--cif-dir", dest="cif_dir", default=None, metavar="DIR",
                   help="every .cif and .mcif file of DIR (not its subfolders), by name, each written as one CIF "
                        "is; the questions are asked once (not with a CIF given)")
    g.add_argument("--output-dir", dest="output_dir", default=None, metavar="DIR",
                   help="the folder the inputs are written in (default: the --cif-dir folder, else this folder)")
    g.add_argument("--preview", action="store_true",
                   help="show each input file the run would write, by name, and write nothing")
    both_spellings(parser, ("--cif-dir", "--output-dir"))


def _magnetic_flags(parser: argparse.ArgumentParser, found: Sequence[Any]) -> None:
    """The Magnetic order flags the catalog generated (``schema.add_arguments``: the one declaration, MAG-SPEC §6.1)
    with the help and metavars CRYSTAL's carry (``mace.magnetic.cli``), ``--magnetic-order``'s two command-line
    values (``not-set``, ``ask``: never stored) in its help, and ``--magnetic-list`` beside them; nothing for a code
    whose catalog has none (a grayed row has no flag)."""
    from mace.codes import schema
    keys = {s.key for s in found if s.key.startswith(schema.ASKED_ELSEWHERE) and not s.grayed_reason}
    if not keys:
        return
    from mace.magnetic import cli as magnetic_cli
    from mace.magnetic import specs as magnetic_specs
    from mace.magnetic import texts as magnetic_texts
    group: Any = parser
    for g in parser._action_groups:
        if any(a.dest == "magnetic.order" for a in g._group_actions):
            group = g
    for action in parser._actions:
        if action.dest not in keys or action.help == argparse.SUPPRESS:
            continue
        f = magnetic_specs.field(action.dest)
        action.help = f.help
        if f.type != "bool":
            action.metavar = magnetic_cli._METAVARS[f.key]
        if f.key == "magnetic.order":
            values = ("not-set",) + tuple(f.choices) + ("ask",)
            action.help = magnetic_texts.ORDER_HELP.format(help=f.help, values=", ".join(values))
    group.add_argument("--magnetic-list", dest="magnetic_list", action="store_true", help=magnetic_cli.LIST_HELP)
    group.add_argument("--magnetic-lock-cycles", dest="magnetic_lock_cycles", type=int, default=argparse.SUPPRESS,
                       help=argparse.SUPPRESS)                  # CRYSTAL's: refused here (mace.magnetic.qe.request)


#: ``--magnetic-order``'s values on the command line only (``mace.magnetic.specs.EXTRA_ORDER_VALUES``): taken before
#: the codec, which knows the stored values alone
MAGNETIC_WORDS = ("not-set", "ask")


def _magnetic_word(ns: Any) -> Optional[str]:
    """``--magnetic-order not-set`` or ``ask`` (taken off ``ns``), else None. ``--magnetic-supercell A,B,C`` is
    written as its diagonal matrix for the codec (nine integers)."""
    cell = getattr(ns, "magnetic.supercell", None)
    if isinstance(cell, str) and len(_split_ints(cell)) == 3:
        a, b, c = _split_ints(cell)
        setattr(ns, "magnetic.supercell", "%s,0,0,0,%s,0,0,0,%s" % (a, b, c))
    word = getattr(ns, "magnetic.order", None)
    if isinstance(word, str) and word.strip().lower() in MAGNETIC_WORDS:
        delattr(ns, "magnetic.order")
        return word.strip().lower()
    return None


def _split_ints(text: str) -> List[str]:
    parts = [p for p in text.replace(",", " ").split() if p]
    return parts if all(p.lstrip("-").isdigit() for p in parts) else []


def _magnetic_request(code: str, ns: Any, typed: Dict[str, Any], word: Optional[str]) -> Any:
    """The Magnetic order request of this run after the conflict check (``mace.magnetic.qe.request``: a ``Request``,
    "not-set", "ask" or None), with the set's values taken out of ``typed`` (an ordering is written from its
    magnetic CIF; "Not set" writes today's input). None, and nothing of ``mace.magnetic`` imported, when neither a
    flag nor the options file names the set."""
    from mace.codes import schema
    values = {k: typed.pop(k) for k in [k for k in typed if k.startswith(schema.ASKED_ELSEWHERE)]}
    if not values and word is None and not getattr(ns, "magnetic_list", False):
        return None
    from mace.magnetic import qe as magnetic_qe
    try:
        return magnetic_qe.request(ns, values, word, code=code, lock=typed.get("spin.lock"))
    except ValueError as exc:                      # mace.magnetic.study.Refused: the sentence is the refusal
        raise _Refused(str(exc))


#: ``--min-tier`` names -> the deviation rows' tier (the Convergence list's choices, ``lammps/prompts.py`` TIER_TEXT)
MIN_TIERS = {"loose": "Loose", "standard": "Standard", "tight": "Tight", "very-tight": "VeryTight"}
MIN_TIER_BOTH = "give --min-tier or --min-force-tol, not both"


def _min_tier_values(tier: str, specs: Sequence[Any], code: str, calc_type: str,
                     method_class: Optional[str]) -> Dict[str, Any]:
    """``min.force_tol`` of tier ``tier``, resolved as the Convergence list's choice is (``schema.resolve_default``
    over the deviation rows); typed, so recorded with origin ``user`` as ``--min-force-tol`` is."""
    from mace.codes import schema
    spec = next(s for s in specs if s.key == "min.force_tol")
    value = schema.resolve_default(spec, code=code, selection=_selection(code, calc_type, None, method_class),
                                   tier=MIN_TIERS[tier]).value
    return {"min.force_tol": value}


def _typed(ns: Any, specs: Sequence[Any], options_file: Optional[Path]) -> Dict[str, Any]:
    """The options file's values (canonical), then the flags over them."""
    from mace.codes import schema
    out: Dict[str, Any] = {}
    if options_file is not None:
        import json
        try:
            data = json.loads(options_file.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise _Refused("%s cannot be read: %s" % (options_file, exc))
        by_key = {s.key: s for s in specs}
        for key, raw in dict(data.get("values") or {}).items():
            if key in REJOIN_VALUES:                    # how the CIF is read: under its flag, which wins
                i = REJOIN_VALUES.index(key)
                if _REJOIN_GIVEN[i] is None and raw is not None:
                    _REJOIN_GIVEN[i] = raw
                    _REJOIN_NAMES[i] = "%s: %s" % (options_file.name, key)
                continue
            if key == "magnetic.lock_cycles" and not getattr(by_key.get("magnetic.order"), "grayed_reason", "-"):
                from mace.magnetic.texts import LOCK_QE           # CRYSTAL's option, refused for this code
                raise _Refused("%s: %s" % (options_file.name, LOCK_QE))
            if key not in by_key:
                raise _Refused("%s: unknown setting %s" % (options_file.name, key))
            try:
                out[key] = schema.coerce(by_key[key], raw, source="plan")
            except ValueError as exc:
                raise _Refused("%s: %s" % (options_file.name, exc))
    try:
        flagged = values(ns, specs)
    except ValueError as exc:
        raise _Refused(str(exc))
    out.update(flagged)
    _FLAGS_GIVEN.clear()
    _FLAGS_GIVEN.update({s.key: schema._flag(s) for s in specs if s.key in flagged})
    _check_listed(getattr(ns, "code", None), specs, out)
    return out


def _as_typed(text: str) -> str:
    """A refusal's text with a setting the user gave as a flag named by that flag: the schema's "'<key>' does not
    apply to …" says "<flag> does not apply to …" (F456-154; ``schema._flag``, the spelling ``--help`` lists)."""
    for key, flag in _FLAGS_GIVEN.items():
        head = "'%s' does not apply to " % key
        if text.startswith(head):
            return flag + text[len(head) - len(" does not apply to "):]
    return text


def _check_listed(code: Optional[str], specs: Sequence[Any], typed: Mapping[str, Any]) -> None:
    """A typed value of a dynamic list (a free token) that the list does not name, refused with the code's own text
    (its schema's ``UNKNOWN_CHOICE``, e.g. QE's unknown pseudopotential family) when it has one; else ``validate``
    refuses it with the list."""
    from mace.codes import schema
    texts = schema._code_table(code, "UNKNOWN_CHOICE")
    for spec in specs:
        if spec.type == "dynamic_choice" and spec.key in typed and spec.key in texts:
            if typed[spec.key] not in schema._listed_values(spec, code):
                raise _Refused(texts[spec.key].format(value=typed[spec.key]))


def _read_cif(path: Path, setting: Optional[str] = None) -> Any:
    """``atoms`` of a CIF through the shared origin-resolving reader (``mace preopt``'s composition,
    ``mace/preopt/cli.py`` ``read_input``): ``cif_symbols.read_cif``, then ``gui.structures.cif_deck_origin``; each
    atom carries its CIF site label (``atoms.arrays["labels"]``, ``mcif.site_labels``) when the CIF names its sites.
    A magnetic CIF (``.mcif``) is expanded by ``mcif.read_mcif``: its labels and its collinear moments (muB, as
    ``initial_magmoms``) ride on the atoms; a file it does not read is refused with its reason. ``setting``
    (``--cif-setting``): the setting a CIF without operators is in (``mace.utils.read_as``), said in one line."""
    if setting is not None:
        from mace.utils import read_as
        try:
            atoms, line = read_as.read_atoms(path, setting)
        except ValueError as exc:       # no setting to choose, an unknown one, or one the atoms contradict
            raise _Refused(str(exc))
        _say(line)
        from mace.utils.mcif import site_labels
        labels = site_labels(path, atoms) if not atoms.has("labels") else None
        if labels is not None:
            atoms.new_array("labels", labels, dtype=object)
        return atoms
    if Path(path).suffix.lower() == ".mcif":
        from ase import Atoms
        from mace.utils.mcif import McifError, read_mcif
        try:
            cell = read_mcif(path)
        except McifError as exc:
            raise _Refused(str(exc))
        atoms = Atoms(cell.symbols, scaled_positions=cell.fractions, cell=list(cell.cellpar), pbc=True)
        atoms.new_array("labels", list(cell.labels), dtype=object)
        atoms.set_initial_magnetic_moments(cell.moments)
        return atoms
    import warnings
    from mace.utils.cif_symbols import CutShort, read_cif
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            atoms = read_cif(path)
        except CutShort as exc:
            raise _Unread(exc) from None
        except ValueError as exc:       # a setting that cannot be told (mace.utils.setting.SettingUnclear)
            raise _Refused(str(exc))
        except ImportError:             # not the file's error
            raise
        except Exception as exc:  # boundary: ASE has no error class for a file it fails on (StopIteration: no atoms)
            raise _Unread(exc) from exc
    from mace.gui.structures import cif_deck_origin
    try:
        atoms = cif_deck_origin(path, atoms)
    except ValueError as exc:
        raise _Refused(str(exc))
    from mace.utils.mcif import site_labels
    labels = site_labels(path, atoms) if not atoms.has("labels") else None
    if labels is not None:
        atoms.new_array("labels", labels, dtype=object)
    return atoms


def detected_pbc(atoms: Any) -> Tuple[bool, bool, bool]:
    """The periodic flags ``core.dimensionality.detect`` reads from the vacuum (ASE's covalent radii)."""
    from ase.data import covalent_radii
    from mace.core.dimensionality import detect
    radii = [float(covalent_radii[z]) for z in atoms.numbers]
    return tuple(bool(f) for f in detect(atoms.cell[:], atoms.positions, radii))


def _source(path: Path, code: str, backend: Any, answers: Optional[Mapping[str, str]] = None,
            setting: Optional[str] = None, read: Optional[List[Any]] = None
            ) -> Tuple[Any, Optional[Tuple[bool, bool, bool]], str, Optional[Mapping[str, Any]]]:
    """(atoms or structure, detected flags, material id, the parent's options) of a CIF or a finished run (the run
    read and checked by ``follow_up_values``, its refusal raised; ``answers``: the handoff flags, another code's MD
    frame among them); a magnetic CIF (``.mcif``) is a CIF here. ``setting`` (``--cif-setting``) is for a CIF:
    a finished run is refused with it. An input of ``code`` without its run is a source too (MAG-SPEC §4.9 (b)):
    its structure, its material and no parent's options (a new calculation of that structure); ``read`` (a list)
    then gets its ``FollowUp``, whose values and notes the caller gives the run."""
    if path.suffix.lower() in (".cif", ".mcif"):
        try:
            import ase.io  # noqa: F401  (reads the CIF files; a finished run's source needs no ase)
        except ImportError:
            raise _Refused(NO_ASE, status=1)
        from mace.core.identity import material_id_from_file
        atoms = _read_cif(path, setting)
        return atoms, detected_pbc(atoms), material_id_from_file(str(path)), None
    if setting is not None:
        from mace.utils.read_as import FROM_A_RUN
        raise _Refused(FROM_A_RUN.format(what=path.name))
    found = follow_up_values(path, code, None, answers=answers, inputs=True)
    if found.refusal is not None:
        raise _Refused(found.refusal)
    if isinstance(found, InputSource):
        if read is not None:
            read.append(found)
        return found.structure, None, found.material, None
    return found.structure, None, found.material, found.parent_options


def _structure(source: Any, pbc: Tuple[bool, bool, bool], name: Optional[str] = None) -> Any:
    from mace.core.structure import Structure
    if isinstance(source, Structure):
        return source
    return Structure.from_ase(_whole(source, pbc, name=name), pbc=pbc)


def _pbc(detected: Optional[Tuple[bool, bool, bool]], n: int) -> Tuple[bool, bool, bool]:
    from mace.core.dimensionality import pbc_for
    if detected is not None and sum(detected) == n:
        return detected
    return pbc_for(n)


# what the running ``mace convert`` was given as --rejoin and --rejoin-margin, else as the options file's "rejoin" and
# "rejoin_margin" values (None: not given), and the names a refusal of each gives
_REJOIN_GIVEN: List[Any] = [None, None]
_REJOIN_NAMES: List[str] = ["--rejoin", "--rejoin-margin"]
# key -> the flag of each setting the running ``mace convert`` was given as a flag (``_typed``): a refusal of it names
# the flag (F456-154), a value from the options file keeps the file's key
_FLAGS_GIVEN: Dict[str, str] = {}
#: the options file's keys of the rejoin setting (``values``; not option specs: they set how the CIF is read)
REJOIN_VALUES = ("rejoin", "rejoin_margin")
# the lines about moved atoms and far sides this process has said (a structure is built more than once per input)
_WHOLE_SAID: set = set()


def _note_once(text: str) -> None:
    """A ``Note:`` line on stderr, once per text in this process (U-445: as the moved-atoms lines, so Calculation
    Setup's preview shows it as a note; ``folder_settings.note`` prints a "MACE:" line)."""
    if text not in _WHOLE_SAID:
        _WHOLE_SAID.add(text)
        _err(NOTE_LINE.format(text=text))


#: the rejoin setting's rows as Setup and ``--explain-defaults`` name them
REJOIN_LABELS = {"rejoin": "Atoms across a cell boundary", "rejoin_margin": "Contact margin"}


def rejoin_origins(given: Sequence[Any] = (None, None), names: Sequence[str] = ("--rejoin", "--rejoin-margin"),
                   env: Optional[Mapping[str, str]] = None, start: Any = None) -> List[Tuple[str, Any, str]]:
    """[(key, value, origin)] of ``rejoin`` and ``rejoin_margin`` as ``folder_settings.rejoin_setting`` resolves them
    (``given``: the values of a flag, an options file's key or a form's row, named by ``names``), each with where
    it came from: that name, the variable, "setup.<key> in <path>" (the folder file) or "default". A value that is
    not allowed raises ``ValueError`` with the reader's text."""
    import os
    from mace.core.whole import ENV_MARGIN, ENV_REJOIN
    from mace.utils.folder_settings import rejoin_setting, rejoin_values
    e = os.environ if env is None else env
    mode, margin = rejoin_setting(*given, env=e, names=tuple(names), start=start)
    folder = rejoin_values(e, start)
    out: List[Tuple[str, Any, str]] = []
    for i, (key, var, value) in enumerate((("rejoin", ENV_REJOIN, mode), ("rejoin_margin", ENV_MARGIN, margin))):
        if given[i] not in (None, ""):
            origin = names[i]
        elif e.get(var):
            origin = var
        elif key in folder:
            origin = folder[key][1]
        else:
            origin = "default"
        out.append((key, value, origin))
    return out


def _whole(atoms: Any, pbc: Tuple[bool, bool, bool], name: Optional[str] = None) -> Any:
    """``atoms`` of a CIF made whole on the run's non-periodic axes (``core.whole``, the flags the run uses): the
    same object when no atom moves, else a copy with the moved positions. Only atoms that touch across a cell
    face are joined (``folder_settings.rejoin_setting``: ``mace convert``'s --rejoin and --rejoin-margin, else the options
    file's "rejoin" and "rejoin_margin", else MACE_REJOIN and MACE_REJOIN_MARGIN, else the folder file's [setup]
    keys). The setup says once, one line each, which atoms moved and which sides
    were too far apart to join (notes of the input, ``NOTE_LINE`` on stderr, which Calculation Setup shows under
    its preview), and which axis has no gap wider than a bond and is used as given; that note starts with the
    file's ``name`` when one is given (F456-206: a folder's files each get their own)."""
    from ase.data import covalent_radii
    from mace.core.whole import whole
    from mace.utils.folder_settings import rejoin_setting
    try:
        rejoin, margin = rejoin_setting(*_REJOIN_GIVEN, names=tuple(_REJOIN_NAMES))
    except ValueError as exc:
        raise _Refused(str(exc))
    got = whole(atoms.cell[:], atoms.positions, pbc, [float(covalent_radii[z]) for z in atoms.numbers],
                rejoin=rejoin, contact_pad=margin)
    for line in (got.joined or "").splitlines() + (got.far or "").splitlines():
        if line not in _WHOLE_SAID:
            _WHOLE_SAID.add(line)
            _err(NOTE_LINE.format(text=line))
    if got.note:
        _note_once(f"{name}: {got.note}" if name else got.note)
    if not got.moved:
        return atoms
    out = atoms.copy()
    out.positions = got.positions
    return out


def _method(backend: Any, method_class: Optional[str], values_: Mapping[str, Any], model: Optional[str]) -> Any:
    """The method of the run: the functional and dispersion specs (QE) or the model flag (LAMMPS)."""
    import dataclasses
    import mace.methods
    if "method.functional" in values_:
        desc = mace.methods.descriptor(values_["method.functional"])
        disp = values_.get("method.dispersion")
        return dataclasses.replace(desc, dispersion=None if disp in (None, "none") else disp)
    return mace.methods.descriptor(model or _models(backend, method_class)[0])


def _unique(reasons: Sequence[str]) -> List[str]:
    out: List[str] = []
    for r in reasons:
        if r not in out:
            out.append(r)
    return out


def written_names(backend: Any, calc_type: str, name: str) -> List[str]:
    """The files ``backend.write_input`` writes for the run name ``name``: the endings its writer module lists
    (``WRITTEN``: the input, its sidecar, its data file or pseudopotential record), else the input and its sidecar."""
    import importlib
    try:
        writer = importlib.import_module(type(backend).__module__.rpartition(".")[0] + ".write")
        endings = tuple(writer.WRITTEN)
    except (ImportError, AttributeError, TypeError):
        endings = (backend.capabilities.input_suffixes.get(calc_type, ""), ".mace.json")
    return [name + e for e in endings]


def _carried(backend: Any, path: Optional[Path]) -> Any:
    """The writer module's ``carried(path)`` (the numbers of an input MACE wrote and nobody changed, written again as
    printed) when ``path`` is given and the writer has it, else a context that changes nothing."""
    import contextlib
    import importlib
    if path is None:
        return contextlib.nullcontext()
    try:
        writer = importlib.import_module(type(backend).__module__.rpartition(".")[0] + ".write")
        return writer.carried(path)
    except (ImportError, AttributeError):
        return contextlib.nullcontext()


def run_name(backend: Any, calc: Any, resolved: Mapping[str, Any], structure: Any, tag: Optional[str] = None) -> str:
    """``format_name`` over the backend's ``name_parts`` (full names: ``effective_omit(..., has_legacy_names=False)``);
    a code without ``name_parts`` (a dev fake) writes its material token. ``tag``: a magnetic ordering's id, last in
    the name's tag slot (MAG-SPEC §5.2: the material token stays the structure's)."""
    from mace.core import naming
    material = str(calc.settings.get("material_id") or "")
    parts_of = getattr(backend, "name_parts", None)
    try:
        if parts_of is None:
            import re
            return re.sub(r"[^A-Za-z0-9_-]", "-", material) or "run"
        parts = parts_of(calc, resolved, structure)
        if tag:
            import dataclasses
            parts = dataclasses.replace(parts, tags=tuple(parts.tags) + (tag,))
        omit = naming.effective_omit(naming.token_policy(None, None, None), has_legacy_names=False)
        return naming.format_name(parts, omit=omit).name
    except ValueError:
        raise _Refused(NAME_REFUSED.format(m=material, label=backend.label))


def convert_main(argv: Sequence[str]) -> int:
    """``mace convert --code <name> ...`` for a code other than the default; the exit status (0 written, 1 failed,
    2 refused)."""
    try:
        return _convert(list(argv))
    except _Refused as exc:
        _err(str(exc))
        return exc.status
    finally:
        _REJOIN_GIVEN[:] = [None, None]                 # this command's --rejoin and --rejoin-margin end with it
        _REJOIN_NAMES[:] = ["--rejoin", "--rejoin-margin"]


def convert_folder(job: "_Job", folder: Path, typed: Mapping[str, Any]) -> int:
    """``--cif-dir``: every ``*.cif`` and ``*.mcif`` of ``folder`` (not its subfolders, as CRYSTAL's ``--cif-dir``), by
    name, each
    written as one CIF is, into ``--output-dir`` or ``folder``. Without ``--batch`` the questions are asked for the
    first file and, when the user says so, its answers write the others; ``--batch`` writes each from the flags and
    the options file. Magnetic order is asked once, in the first file's questions, when any file holds an element
    that can carry a moment; an order answered there is the rule for every file: each file's answers are kept and
    the folder is written by ``mace.magnetic.qe.convert_folder`` (its summary and confirmation first).
    The run names are settled before the first file (``mace.core.names``, the material name as the key): two CIFs of
    one name (``NiO.cif``, ``NiO.mcif``) are named apart and the table of names is printed; no file this run wrote is
    written over, ``--overwrite`` included.
    A file refused (its structure, a name that exists) or that cannot be read is reported with the reason and skipped;
    the exit status is then 1, once the others are written (1 too when CIFs were found and no input was written)."""
    import glob
    import os
    from mace.core import names
    ns = job.ns
    cifs = sorted(Path(p) for pattern in ("*.cif", "*.mcif")       # CRYSTAL's --cif-dir reads magnetic CIFs too
                  for p in glob.glob(os.path.join(glob.escape(str(folder)), pattern)))
    if not cifs:
        _say(NONE_FOUND.format(folder=folder))
        return 0
    out = Path(ns.output_dir) if ns.output_dir else folder
    if not (ns.preview or ns.explain_defaults):
        out.mkdir(parents=True, exist_ok=True)
    _say(FOUND.format(n=len(cifs)))
    plan = names.plan([str(c) for c in cifs])
    if plan.acted:
        for line in names.table(plan):
            _say(line)
    job.run_names = {Path(r.path): r.run_name for r in plan.rows if r.run_name != r.name}
    job.written_here = {}
    if _ordered(job.magnetic) and not ns.explain_defaults:      # one rule for every file (MAG-SPEC §11.2)
        from mace.magnetic import qe as magnetic_qe
        return magnetic_qe.convert_folder(job, cifs, typed, out)
    later = argparse.Namespace(**{**vars(ns), "save_options": False})    # --save-options saves the first file's
    asking = not (ns.batch or ns.explain_defaults)
    if asking and job.magnetic in (None, "ask"):    # Magnetic order: asked once, over the folder (MAG-SPEC §6.2)
        job.magnetic_files = tuple(cifs)
    reuse, decided, done, failed = None, not asking, 0, 0
    for i, cif in enumerate(cifs):
        if job.held is not None and reuse is not None:  # an order answered: the folder is written under one rule
            job.held.update((c, reuse) for c in cifs[i:])
            break
        _say(PROCESSING.format(cif=cif))
        try:
            job.convert(cif, typed, out, ns=ns if i == 0 else later, reuse=reuse)
            done += 1
        except _Refused as exc:
            _err(SKIPPED.format(cif=cif, reason=exc))
            failed += 1
        except Exception as exc:  # boundary: a file the reader or the writer fails on is this file's error
            _err(SKIPPED.format(cif=cif, reason=str(exc) or UNREADABLE))
            failed += 1
        left = len(cifs) - i - 1
        if not decided and job.answered is not None and left:
            decided = True
            if _reuse_answer(job.backend.label, left):
                reuse = job.answered
    if job.held is not None:                     # every file's answers, then the folder rule (MAG-SPEC §11.2)
        from mace.magnetic import qe as magnetic_qe
        status = magnetic_qe.convert_folder(job, [c for c in cifs if c in job.held], typed, out, answered=job.held)
        return status or (1 if failed else 0)
    if not done:
        _err(NONE_WRITTEN.format(label=job.backend.label, n=len(cifs), folder=folder))
        return 1
    return 1 if failed else 0


def _reuse_answer(label: str, n: int) -> bool:
    """Whether the first file's answers write the other ``n`` files (Enter: yes)."""
    from mace.codes import schema
    from mace.utils.piped_answers import read_answer, stop_if_out_of_step
    from mace.utils.ui import print as write
    return schema._ask_gate(read_answer, write, stop_if_out_of_step, _reuse_prompt(label, n), default_yes=True,
                            nothing=True) == "y"


def _convert(argv: List[str]) -> int:
    from mace import codes
    pre, _ = _pre_parser().parse_known_args(argv)
    code = pre.code
    try:
        backend = codes.get(code)
        entry = codes.entry(code)
    except codes.UnknownCode as exc:
        raise _Refused(str(exc))
    except codes.CodeUnavailable as exc:
        raise _Refused(exc.reason)
    if entry.hidden:
        raise _Refused(HIDDEN.format(label=entry.label))
    method_class = _method_class(backend)
    kinds = _calc_types(backend)
    options_file = _options_path(code, pre)
    saved = _load_options(options_file)
    calc_given = pre.calc_type or saved.get("calc_type")
    calc_type = calc_given or (DEFAULT_CALC if DEFAULT_CALC in kinds else kinds[0])
    vctx = version_context(code, [t for t in argv if not t.startswith("-")])
    while True:
        refused = axis_refusal(code, calc_type, "calc_type", calc_type, method_class=method_class, ctx=vctx)
        if refused is not None:
            raise _Refused(refused)
        if calc_type not in kinds:                      # a name the definition does not list
            raise _Refused("%s runs %s, not %s" % (backend.label, ", ".join(kinds), calc_type))
        parser, found, model_dest = _parser(code, backend, calc_type, method_class)
        typed_method = _typed_method(argv, parser, method_dest(found, model_dest))
        if typed_method is not None:
            refused = axis_refusal(code, calc_type, "method", typed_method, method_class=method_class, ctx=vctx)
            if refused is not None:
                raise _Refused(refused)
        ns = parser.parse_args(argv)
        # an input without its run, no calculation type given: the input's own (MAG-SPEC §4.9 (b))
        kind = (None if calc_given or ns.cif_dir is not None or ns.source is None
                else input_kind(Path(ns.source), backend))
        if kind is None or kind == calc_type or kind not in kinds:
            break
        calc_type = kind
    if getattr(ns, "explain_defaults_all", False):     # the long form of --explain-defaults (U-315)
        ns.explain_defaults = True
    _REJOIN_GIVEN[:] = [ns.rejoin, ns.rejoin_margin]
    folder = path = None
    if ns.cif_dir is not None:
        if ns.source is not None:
            parser.error("argument --cif-dir: not allowed with argument source")
        folder = Path(ns.cif_dir)
        if not folder.is_dir():
            raise _Refused(NOT_A_FOLDER.format(folder=folder) if folder.exists() else "%s does not exist" % folder)
    elif ns.source is None:
        parser.error(NO_SOURCE.format(label=backend.label) if reads_runs(backend) else "give a CIF file")
    if ns.preview and ns.save_options:                  # --preview writes nothing, an options file included
        parser.error("argument --preview: not allowed with argument --save-options")
    if folder is None:
        path = Path(ns.source)
        if not path.is_file():
            raise _Refused("%s does not exist" % path)
        path = run_beside(path, backend)                # an input with its run beside it: the run (a follow-up)
    word = _magnetic_word(ns)
    typed = _typed(ns, found, options_file)
    typed.pop("calc_type", None)                         # an axis: the selection holds it
    magnetic = _magnetic_request(code, ns, typed, word)
    if getattr(ns, "opt_type", None) is not None:
        typed.setdefault(opt_type_key(found), OPT_TYPES[ns.opt_type])
    if getattr(ns, "min_tier", None) is not None:
        if hasattr(ns, "min.force_tol"):                # the flag itself (an options file's value is replaced)
            raise _Refused(MIN_TIER_BOTH)
        typed.update(_min_tier_values(ns.min_tier, found, code, calc_type, method_class))
    job = _Job(backend, code, calc_type, method_class, found, model_dest, ns, saved, options_file,
               calc_given is not None)
    job.magnetic = magnetic
    if folder is not None:
        return convert_folder(job, folder, typed)
    out = Path(ns.output_dir) if ns.output_dir else None      # one CIF: this folder unless --output-dir is given
    if out is not None and not (ns.preview or ns.explain_defaults):
        out.mkdir(parents=True, exist_ok=True)
    try:
        return job.convert(path, typed, out)
    except _Unread as exc:
        raise _Refused(SKIPPED.format(cif=path, reason=exc), exc.status)


class _Job:
    """What every file of one ``mace convert --code`` run shares (one CIF, or each CIF of ``--cif-dir``): the code,
    the calculation type, the parsed flags, the options file. ``answered``: the last file's answers to the questions
    (``reuse`` gives them to the next files)."""

    def __init__(self, backend, code, calc_type, method_class, found, model_dest, ns, saved, options_file, calc_given):
        self.backend, self.code, self.calc_type, self.method_class = backend, code, calc_type, method_class
        self.found, self.model_dest, self.ns, self.saved = found, model_dest, ns, saved
        self.options_file, self.calc_given = options_file, calc_given
        self.answered: Optional[Tuple[Dict[str, Any], Optional[int], str, Optional[str]]] = None
        #: the Magnetic order request (``_magnetic_request``): a ``Request``, "not-set", "ask" or None
        self.magnetic: Any = None
        #: a folder's files while its Magnetic order question is still to be asked (``()`` once asked), else None
        self.magnetic_files: Optional[Tuple[Path, ...]] = None
        #: a folder under an order answered at the question: each file's answers (``answered``), written together
        self.held: Optional[Dict[Path, Any]] = None
        #: a folder's CIFs the name rule named apart: {path: run name} (``convert_folder``)
        self.run_names: Dict[Path, str] = {}
        #: the files a folder's run wrote: {resolved path: the CIF it was written from}
        self.written_here: Optional[Dict[str, Path]] = None

    def convert(self, path: Path, typed: Mapping[str, Any], out: Optional[Path], *, ns: Any = None,
                reuse: Optional[Tuple[Dict[str, Any], Optional[int], str, Optional[str]]] = None) -> int:
        """Write (or preview, or explain) the input of the CIF or finished run ``path`` into ``out`` (None: the current
        folder); ``reuse``: an earlier file's answers (``answered``), written with no question."""
        backend, code, calc_type, method_class = self.backend, self.code, self.calc_type, self.method_class
        found, model_dest, saved, options_file = self.found, self.model_dest, self.saved, self.options_file
        ns = self.ns if ns is None else ns
        typed = dict(typed)
        from mace.codes import next as code_next
        answers = code_next.handoff_answers(ns)
        read: List[Any] = []
        source, detected, material, parent_options = _source(path, code, backend, answers,
                                                             getattr(ns, "cif_setting", None), read=read)
        material = self.run_names.get(path, material)        # a folder's CIF named apart (convert_folder)
        given_n = ns.dimensionality if ns.dimensionality is not None else saved.get("dimensionality")
        model = (getattr(ns, model_dest) or saved.get("method")) if model_dest else None
        if read:                                 # an input as the source: its settings below the user's (§4.9 (b))
            given = input_values(read[0], found)
            if _ordered(self.magnetic):          # an order replaces the input's own starting moments
                from mace.magnetic import qe as magnetic_qe
                for key in magnetic_qe.OTHER_MOMENTS:
                    if key != "spin.polarized":
                        given.pop(key, None)
            typed = {**given, **typed}
            if model_dest and model is None:
                model = parent_model_of(read[0], backend, method_class)
            for note in read[0].notes:
                _note_once(note)
            if ns.batch and read[0].unread and "method.functional" in {s.key for s in found} \
                    and "method.functional" not in typed:
                from mace.codes import schema
                flag = schema._flag(next(s for s in found if s.key == "method.functional"))
                raise _Refused(NO_FUNCTIONAL.format(name=path.name, flag=flag))
        run = (_Preview if ns.preview else _Run)(backend, code, calc_type, method_class, path, source, detected,
                                                 material, parent_options)
        run.answers = answers
        run.out_dir = out
        run.written_here = self.written_here
        run.magnetic = self.magnetic
        run.magnetic_files = self.magnetic_files
        run.own_text = read[0].own_text if read else None    # an unchanged input MACE wrote: written again as printed
        run.supercell_from = getattr(ns, "parent_supercell_from", None)     # the LK37 answer typed, for every banner
        run.given_n = given_n                    # a flag's or the options file's dimensionality (U-304)
        if reuse is not None:                    # the answers of the first file: its values and axes, nothing asked
            answers, n, calc, chosen = reuse
            run.set_axes(n, calc, chosen)
            if self.held is not None:            # a folder under an order: written with the others
                self.held[path] = reuse
                return 0
            return run.write(dict(answers), ns, interactive=False, options_file=options_file)
        run.apply_setting(typed, model, model_dest, found)     # Settings › Calculation defaults' method, for a CIF
        if not (ns.batch or ns.explain_defaults):
            count_answers()                      # Rule B (S-71): a refused piped answer writes nothing
            run.check_name(typed, ns, given_n)   # before the first question (U-318)
            while True:
                try:
                    answers = run.ask(typed, given_n, self.calc_given, model_dest, model)
                    # the dimensionality answer goes to the next files only when it is not this file's detected one
                    n = saved_dimensionality(run.n, run.detected_n, given_n)
                    self.answered = (dict(answers), n, run.calc_type, run.model)
                    if getattr(run, "magnetic_answer", None) is not None:      # answered at the question
                        self.magnetic = run.magnetic = run.magnetic_answer
                    if self.magnetic_files is not None:     # a folder: asked once; an order is its rule
                        self.magnetic_files = ()
                        if _ordered(self.magnetic) and self.held is None:
                            self.held = {}
                    if self.held is not None:    # kept, with the save question; written with the folder
                        from mace.magnetic import qe as magnetic_qe
                        magnetic_qe.hold(self, run, answers, ns, options_file=options_file)
                        self.held[path] = self.answered
                        return 0
                    if _ordered(self.magnetic):  # one input per ordering (MAG-SPEC §6.1)
                        from mace.magnetic import qe as magnetic_qe
                        return magnetic_qe.convert(self, run, answers, ns, interactive=True,
                                                   options_file=options_file)
                    return run.write(answers, ns, interactive=True, options_file=options_file)
                except _BackFromSave:
                    run.back_from_save()
        run.set_axes(given_n, calc_type, model or run.parent_model(model_dest) or run.setting_model)  # unless typed
        if (ns.dimensionality is None and saved.get("dimensionality") is not None and options_file is not None
                and run.n != run.detected_n):     # the options file's dimensionality over the file's own (U-304)
            _note_once("%s: written as %dD from %s (detected: %dD)." % (path.name, run.n, options_file.name,
                                                                        run.detected_n))
        if ns.explain_defaults:                  # every resolved default with its origin (decision 4 on UX-1)
            from mace.codes import schema
            specs_ = run.asked_specs()
            keys = {s.key for s in specs_}
            lines = schema.banner_lines(specs_, run.selection(), label=run.label,
                                        values={k: v for k, v in typed.items() if k in keys}, ctx=run.context(),
                                        parent_values=run.follow_values(), mapped=run.mapped(), layout=run.layout(),
                                        full=True)
            if model_dest:                       # the model axis (LAMMPS's force field), with where it came from
                origin = "yours" if model else ("from the parent" if run.parent_model(model_dest) else
                                                "your settings" if run.setting_model else "MACE's default")
                at = next((i + 1 for i, ln in enumerate(lines) if ln.endswith("(value, origin):")), len(lines))
                lines.insert(at, "  %s: %s (%s)" % (_model_text(method_class).capitalize(),
                                                    run.model or _models(backend, method_class)[0], origin))
            if run.cross:                        # another code's run: decision 43's banner first
                lines[:0] = list(run.follow_up().banner)
            if not run.cross:                    # what the input these answers write holds (F456-60)
                lines = _as_written(run, typed, ns, specs_, lines)
            lines = _magnetic_explain(self, run, lines)
            if not run.cross and run.n is not None and run.n < 3:    # a CIF's non-periodic axes: how it is made whole
                try:
                    shown = rejoin_origins(tuple(_REJOIN_GIVEN), tuple(_REJOIN_NAMES))
                except ValueError as exc:
                    raise _Refused(str(exc))
                lines += ["  %s: %s (%s)" % (REJOIN_LABELS[k], ("%g Å" % v) if k == "rejoin_margin" else v, origin)
                          for k, v, origin in shown]
            for line in _unset_lines(lines, specs_, code, getattr(ns, "explain_defaults_all", False)):
                _say(_escape(run.relabel(line)))
            return 0
        if _ordered(self.magnetic):              # one input per ordering (MAG-SPEC §6.1), else today's one input
            from mace.magnetic import qe as magnetic_qe
            return magnetic_qe.convert(self, run, typed, ns, interactive=not ns.batch, options_file=options_file)
        return run.write(typed, ns, interactive=not ns.batch, options_file=options_file)


def _magnetic_explain(job: "_Job", run: "_Run", lines: List[str]) -> List[str]:
    """``--explain-defaults`` with the lines of Magnetic order after Spin polarized (MAG-SPEC §6.1,
    ``mace.magnetic.qe.explain_lines``) for a code whose catalog lists it (a grayed row: its reason); a structure
    without a magnetic site and no order set: the lines unchanged."""
    from mace.codes import schema
    mine = [s for s in schema.specs_for(run.selection()) if s.key == "magnetic.order"]
    if not mine:
        return lines
    from mace.magnetic import qe as magnetic_qe
    extra = magnetic_qe.explain_lines(run.structure, run.path, job.magnetic, grayed=mine[0].grayed_reason)
    at = next((i + 1 for i, ln in enumerate(lines) if ln.startswith("  Spin polarized:")), len(lines))
    return lines[:at] + extra + lines[at:]


def _ordered(magnetic: Any) -> bool:
    """Whether a Magnetic order request is a ``Request`` (an order to write), not "not-set", "ask" or None."""
    return magnetic is not None and not isinstance(magnetic, str)


def _escape(text: str) -> str:
    from mace.utils import ui
    return ui._escape(text)


def _program(code: str) -> str:
    from mace.codes import labels
    return labels.program(code)


#: the last ``--explain-defaults`` line when settings at the code's defaults are left out (U-315)
OTHER_KEYS = "{n} other {prog} {keys} at {prog}'s default{s} (--explain-defaults-all)"


def _unset_lines(lines: List[str], specs_: Sequence[Any], code: str, every: bool) -> List[str]:
    """``--explain-defaults``' lines without the settings left unset (at the code's own defaults), then one line
    that counts them (U-315); with ``--explain-defaults-all`` each of them with what the code does."""
    from mace.codes import labels, schema
    unset = ": - (none)"
    if every:
        by_head = {"  %s: " % schema._text(s, code): s for s in specs_}
        return [ln[:-len(unset) + 2] + labels.not_set_text(by_head[ln[:-len(unset) + 2]], code)
                if ln.endswith(unset) and ln[:-len(unset) + 2] in by_head else ln for ln in lines]
    kept = [ln for ln in lines if not ln.endswith(unset)]
    n = len(lines) - len(kept)
    if n:
        kept.append(OTHER_KEYS.format(n=n, prog=_program(code), keys="keys are" if n > 1 else "key is",
                                      s="s" if n > 1 else ""))
    return kept


#: an ``--explain-defaults`` line of a setting the written input does not use (its spec hidden for the written values)
NOT_WRITTEN = "- (not written for these settings)"
#: a line with no resolved value whose code keyword the written input sets: the input's own value
WRITTEN_AS = "{shown} (written; {key} in the input)"


def _as_written(run: "_Run", typed: Mapping[str, Any], ns: Any, specs_: Sequence[Any], lines: List[str]) -> List[str]:
    """``--explain-defaults``' ``lines`` with what the input these answers write holds (F456-60): the same writer into
    a private temporary folder (as ``--preview``), then for each setting's line the run record's value, origin and note
    where the writer set one beyond the resolved default (a policy: a 2D or 0D cell's treatment, the family's cutoff, a
    hybrid's atoms-only relaxation), ``NOT_WRITTEN`` where the written values hide the setting, and for a line still
    without a value the code keyword's value where the written input sets it (QE). A policy the resolved line leaves to
    the writing ("- (policy; …)": a seed drawn per run) keeps its line. The folder is removed; a writer that refuses
    leaves ``lines`` as they are (the run says the refusal when it is written)."""
    import argparse
    import json
    import shutil
    import tempfile
    from mace.codes import schema
    from mace.core.options import ResolvedDefault
    tmp = Path(tempfile.mkdtemp(prefix="mace-explain-"))
    keep, run.out_dir = run.out_dir, tmp
    run.report = lambda paths: None                   # nothing said: the explain lines are the output
    quiet = argparse.Namespace(**{**vars(ns), "overwrite": True, "save_options": False})
    try:
        try:
            run.write(dict(typed), quiet, interactive=False, options_file=None)
        except _Refused:
            return lines
        rec = next(iter(sorted(tmp.glob("*.mace.json"))), None)
        options = ((json.loads(rec.read_text(encoding="utf-8")).get("run") or {}).get("options") or {}) if rec else {}
        written = _written_keywords(run.code, tmp)
    finally:
        run.out_dir = keep
        del run.report
        shutil.rmtree(tmp, ignore_errors=True)
    sel, ctx = run.selection(), run.context()
    keys = {s.key for s in specs_}
    resolved, _ = schema.validate_with_origins(specs_, {k: v for k, v in typed.items() if k in keys}, sel, ctx=ctx,
                                               parent_values=run.follow_values(), mapped=run.mapped(), source="plan")
    values = {k: r.value for k, r in resolved.items()}
    values.update({k: e.get("value") for k, e in options.items() if (e or {}).get("origin") not in (None, "none")})
    mapping = dict(schema._mapping(sel, ctx, run.follow_values(), run.mapped()),
                   **{"field:" + k: v for k, v in values.items()})
    out = list(lines)
    for spec in specs_:
        if spec.section in schema.KEY_TABLE_SECTIONS:
            continue
        head = "  %s: " % schema._text(spec, run.code)
        i = next((j for j, ln in enumerate(out) if ln.startswith(head)), None)
        if i is None or out[i].startswith(head + "- (policy"):
            continue
        choices = (schema._offered_choices(spec, values, ctx, run.code)
                   if spec.type in ("choice", "dynamic_choice") else [])
        if spec.visible_when is not None and not spec.visible_when(mapping):
            out[i] = head + NOT_WRITTEN
            continue
        entry = options.get(spec.key) or {}
        if entry.get("origin") not in (None, "none") and entry.get("value") is not None:
            r = ResolvedDefault.from_dict(entry)
            shown = schema._without_position(schema._labels().fmt_value(spec, r.value, run.code, choices=choices))
            out[i] = head + "%s (%s%s)" % (shown, schema._origin_words(spec, r, run.code, sel),
                                           "; " + r.note if r.note else "")
            continue
        native = schema._native_key(run.backend, spec, run.calc_type, run.code)
        if out[i].endswith(": - (none)") and native and native.lower() in written:
            value = written[native.lower()]
            if spec.type in ("float", "int") and isinstance(value, str):
                try:
                    value = float(value)
                except ValueError:
                    pass
            shown = schema._without_position(schema._labels().fmt_value(spec, value, run.code, choices=choices))
            out[i] = head + WRITTEN_AS.format(shown=shown, key=native)
    return out


def _written_keywords(code: str, folder: Path) -> Dict[str, Any]:
    """{keyword: value} of the namelists of the pw.x input written into ``folder`` (QE: ``qe.read.parse_input``'s
    values); {} for another code."""
    if code != "qe":
        return {}
    from mace.codes.qe import read
    inp = next(iter(sorted(folder.glob("*.pwi"))), None)
    if inp is None:
        return {}
    return {k.lower(): v for nl in read.parse_input(inp).namelists.values() for k, v in nl.items()}


#: the files ``mace.magnetic.study.find`` reads for an input (the study file one folder up, the pointer file beside
#: it; ``study.STUDY_FILE``, ``study.POINTER_FILE``): a follow-up's parent without either is in no study
MAGNETIC_FILES = ("../magnetic_orderings.json", "magnetic_ordering.json")


class _BackFromSave(Exception):
    """"b" at the save question: ``_convert`` asks the last question again (``_Run.back_from_save``)."""


#: the questions of a cross-code verdict asked with the axes (``codes.handoff``'s asks; LK37's is the backend's own)
HANDOFF_ASKS = ("freq_geometry", "md_supercell")


class _Lazy:
    """A question's heading made when it is printed (a verdict's question depends on the axes answered before)."""

    def __init__(self, make):
        self.make = make

    def __str__(self) -> str:
        return str(self.make())

    def __bool__(self) -> bool:
        return True


def _replaying(replay: Sequence[str], read: Any, write: Any) -> Tuple[Any, Any, List[str]]:
    """(read, write, answers) for one ``schema.ask`` pass: ``replay``'s answers are given first and nothing written
    before the last of them is shown, so the first question asked live comes with its own lines only; ``answers``
    collects every answer of the pass."""
    pending: List[str] = list(replay)
    answers: List[str] = []

    def read_(prompt):
        answers.append(pending.pop(0) if pending else read(prompt))
        return answers[-1]

    def write_(text):
        if not pending:
            write(text)

    return read_, write_, answers


class _Run:
    """One ``mace convert --code`` run: the source, the selection axes, the questions and the files."""

    def __init__(self, backend, code, calc_type, method_class, path, source, detected, material, parent_options):
        self.backend, self.code, self.calc_type, self.method_class = backend, code, calc_type, method_class
        self.path, self.source, self.detected, self.material = path, source, detected, material
        self.parent_options = parent_options
        self.label = backend.label
        self.detected_n = sum(detected) if detected is not None else source.periodicity
        self.n, self.model = self.detected_n, None
        #: the Settings default of the method this run uses (a CIF source with no method given): the model (a code
        #: whose method is its model) or the spec key it was given to (QE's functional), else None
        self.setting_model = self.setting_key = self.setting_value = None
        #: the handoff answers (``--frame``, ``--freq-geometry``, ...) of another code's run, and those asked here
        self.answers: Dict[str, str] = {}

    def apply_setting(self, typed, model, model_dest, found):
        """The Settings › Calculation defaults method (``folder_settings.code_setup_default``) as the method's
        default of an input written from a CIF, when no method is given (flag or options file); a follow-up keeps
        its parent's. A model code's default model is ``setting_model``; QE's functional is given to ``typed`` (the
        prompts still ask it, with this value as their default). A value the code does not offer is not used."""
        from mace.utils import folder_settings
        if self.parent_options is not None:
            return
        mkey = None if model_dest else method_dest(found, None)
        if (model_dest and model) or (mkey and mkey in typed) or not (model_dest or mkey):
            return
        got = folder_settings.code_setup_default(self.code)
        if got is None:
            return
        value, where = got
        from mace.codes import schema
        text = _model_text(self.method_class) if model_dest else "functional"
        flag = ("--method-%s" % (self.method_class or "").replace("_", "-") if model_dest
                else schema._flag(next(s for s in found if s.key == mkey)))
        chosen = setting_choice(self.code, self.backend, self.calc_type, self.method_class, value)
        if chosen is None:
            _note_once("the default %s %s (%s) is not one mace convert --code %s offers; using the built-in "
                       "default" % (text, value, where, self.code))
            return
        if model_dest:
            self.setting_model = chosen
        else:
            typed[mkey] = chosen
            self.setting_key, self.setting_value = mkey, chosen
        _note_once("using %s %s (%s; pass %s to use another)" % (text, chosen, where, flag))

    def relabel(self, text: str) -> str:
        """A banner, summary or ``--explain-defaults`` line of the method given by the Settings default, with that
        origin ("· from your settings", "(your settings)") in place of a typed value's."""
        if not self.setting_key or not isinstance(text, str):
            return text
        from mace.codes import schema
        spec = next((s for s in schema.specs_for(self.selection()) if s.key == self.setting_key), None)
        if spec is None or not text.strip().startswith(schema._text(spec, self.code) + ":"):
            return text
        return text.replace(" · yours", " · from your settings").replace(" · your value", " · from your settings") \
            .replace("(user)", "(your settings)").replace("(user;", "(your settings;")

    def set_axes(self, n, calc_type, model):
        self.n = self.detected_n if n is None else int(n)
        self.calc_type, self.model = calc_type, model

    @property
    def structure(self):
        return _structure(self.source, _pbc(self.detected, self.n), name=self.path.name)

    def selection(self):
        return _selection(self.code, self.calc_type, None, self.method_class, self.n)

    def asked_specs(self):
        """The specs ``ask`` walks: the calculation type is an axis question, not a spec question."""
        from mace.codes import schema
        return tuple(s for s in schema.specs_for(self.selection())
                     if s.key != "calc_type" and not schema.asked_elsewhere(s))

    def intro(self) -> Tuple[str, ...]:
        st = self.structure
        return ("%s structure: %s, %d atoms, %dD (detected %dD)" % (self.label, self.path.name, len(st.numbers),
                                                                   self.n, self.detected_n),)

    def layout(self, back_out: bool = False):
        import dataclasses
        make = getattr(self.backend, "prompt_layout", None)
        if make is None:
            return None
        return dataclasses.replace(make(self.selection()), intro=self.intro(), back_out=back_out,
                                   detected=self.detected_n)

    def context(self):
        """The structure the questions resolve against, so a default read from it (QE's ``qe_periodicity:detected``,
        the k mesh) shows its value (REV-W18 finding 5); ``_resolve_run`` stays without it, as the writer resolves
        its written cell itself. Both hold the installed versions (``version_context``)."""
        return version_context(self.code, [self.path], structure=self.structure)

    def version_ctx(self):
        """The installed versions alone (no structure): the axis lists' and ``_resolve_run``'s context."""
        return version_context(self.code, [self.path])

    def banner(self, typed):
        from mace.codes import schema
        specs_ = self.asked_specs()
        keys = {s.key for s in specs_}
        return schema.banner_lines(specs_, self.selection(), label=self.label,
                                   values={k: v for k, v in typed.items() if k in keys}, ctx=self.context(),
                                   mapped=self.mapped(), layout=self.layout())

    def ask(self, typed, given_n, calc_given, model_dest, model):
        """The axis questions (dimensionality, calculation type, model) not given as flags, then the generated
        prompts (``schema.ask`` with the backend's ``prompt_layout``); "b" at the first generated prompt goes back
        to the last axis question. "Type b to go back" is printed once, before the first question (REV-W18
        finding 34). After ``back_from_save`` the answers before the last one are replayed unseen, so the user is
        at the last question again with the lines printed since the one before it."""
        from mace.codes import schema
        from mace.utils.piped_answers import read_answer
        from mace.utils.ui import print as write
        import dataclasses
        from mace.codes import base, labels
        from mace.core.calc_types import get_kind
        models = _models(self.backend, self.method_class)
        vctx = self.version_ctx()

        def axis(name, answers_):                # the axis's Choices (base.options), as the GUI lists them
            sel = _selection(self.code, answers_.get("calc_type") or self.calc_type, None, self.method_class,
                             answers_.get("dimensionality"))
            return base.options(sel, ctx=vctx)[name]

        def model_rows(answers_):                # the models as listed, each with its Choice's version verdict
            got = {c.value: c for c in axis("method", answers_)}
            return [dataclasses.replace(got[m], label=m) if m in got else (m, m) for m in models]

        def dims(answers_):                      # 3D (bulk) ... 0D (molecule), the detected one marked (UX-1 §1.9)
            got = {c.value: c for c in axis("dimensionality", answers_)}
            return [dataclasses.replace(got[d], label=labels.dimensionality_label(d, self.detected_n)) if d in got
                    else (d, labels.dimensionality_label(d, self.detected_n)) for d in (3, 2, 1, 0)]

        if given_n is not None:                  # a dimensionality the code does not run: refused before any question
            refused = axis_refusal(self.code, self.calc_type, "dimensionality", int(given_n),
                                   method_class=self.method_class, ctx=vctx)
            if refused is not None:
                raise _Refused(refused)
        timed = {k for k in _calc_types(self.backend) if getattr(get_kind(k), "time_evolution", False)}
        questions: List[Tuple[Any, ...]] = []
        if given_n is None:
            questions.append(("dimensionality", "dimensionality", dims))
        if not calc_given:
            questions.append(("calc_type", "calculation type", [(k, k) for k in _calc_types(self.backend)]))
        if timed and (not calc_given or self.calc_type in timed):
            questions.append(("ensemble", "ensemble", lambda a: axis("ensemble", a),
                              {"when": lambda a: (a.get("calc_type") or self.calc_type) in timed}))
        if model_dest and model is None and models:
            row = labels.MODEL_ROWS.get(self.method_class or "")
            questions.append(("method", _model_text(self.method_class), model_rows,
                              {"heading": row[1]} if row else {}))
        asks = tuple(a for a in HANDOFF_ASKS if self.answers.get(a) is None) if self.cross else ()
        for aid in asks:                         # another code's run: the verdict's questions no flag answered
            questions.append((aid, aid.replace("_", " "), lambda a, aid=aid: self._ask_choices(a, aid),
                              {"when": lambda a, aid=aid: self._pending(a, aid) is not None,
                               "heading": _Lazy(lambda aid=aid: self._pending(self.axis_answers, aid).question)}))
        self.questions = questions
        back, self.back = getattr(self, "back", None), None
        answers: Dict[str, Any] = getattr(self, "axis_answers", None) or {
            "dimensionality": self.detected_n if given_n is None else int(given_n),
            "calc_type": self.calc_type, "ensemble": None,
            "method": model or self.parent_model(model_dest) or self.setting_model or (models[0] if models else None)}
        self.axis_answers = answers

        def once(text):                          # schema.ask prints the hint again at each entry
            if text == schema.BACK_HINT:
                if getattr(self, "hint_shown", False):
                    return
                self.hint_shown = True
            write(self.relabel(text))

        if questions:
            once(schema.BACK_HINT)
        replay: Tuple[str, ...] = ()
        start = 0
        if back is not None:
            kind, replay = back
            start = len(questions) if kind == "replay" else max(len(questions) - 1, 0)
        while True:
            _axis_walk(questions, answers, start, self.label, read_answer, once)
            self.set_axes(answers["dimensionality"], answers["calc_type"], answers["method"] if model_dest else None)
            self.asked_answers = {aid: answers[aid] for aid in asks
                                  if answers.get(aid) is not None and self._pending(answers, aid) is not None}
            specs_ = self.asked_specs()
            keys = {s.key for s in specs_}
            given = {k: v for k, v in typed.items() if k in keys}
            layout = self.layout(back_out=bool(questions))
            if layout is not None:               # the Magnetic order question at its two places (MAG-SPEC §6.2)
                layout = self.magnetic_places(layout)
            kw = {"layout": layout} if layout is not None else {}
            read, show, self.asked = _replaying(replay, read_answer, once)
            replay = ()
            # a finished run's values are the shown defaults, as ``write`` resolves with them (``follow_up_values``:
            # the backend's own route at its question's default, as Enter there answers it)
            parent = self.follow_values()
            try:
                more = schema.ask(specs_, self.selection(), label=self.label, values=given, ctx=self.context(),
                                  parent_values=parent, mapped=self.mapped(), read=read, write=show, **kw)
            except schema.GoBack:
                start = len(questions) - 1
                continue
            return {**given, **more}

    def magnetic_places(self, layout: Any) -> Any:
        """``layout`` with the Magnetic order question after the defaults gate answered Yes and after Spin polarized
        answered yes (``PromptLayout.after``), for a code whose catalog lists the set and a structure the question
        is asked about (``mace.magnetic.sites.asks``) or ``--magnetic-order ask``; ``layout`` itself otherwise.
        A folder's first file (``magnetic_files``) asks it once, in the folder's form, when any file is asked about;
        the folder's other files do not ask it. The answer is ``magnetic_answer`` (a ``Request``, or None for "Not
        set")."""
        import dataclasses
        from mace.codes import schema
        self.magnetic_answer = None
        word = getattr(self, "magnetic", None)
        files = getattr(self, "magnetic_files", None)
        if word is not None and word != "ask" or self.parent_options is not None or files == ():
            return layout
        if not any(s.key == "magnetic.order" and not s.grayed_reason for s in schema.specs_for(self.selection())):
            return layout
        from mace.magnetic import qe as magnetic_qe
        if word != "ask" and not (magnetic_qe.asked_folder(files) if files else
                                  magnetic_qe.asked(self.structure, self.path)):
            return layout

        def block(answer):
            self.magnetic_answer = (magnetic_qe.ask(list(files) if files else self.path, self.code,
                                                    None if files else self.structure) if answer else None)
        return dataclasses.replace(layout, after={**layout.after, "defaults": block, "spin.polarized": block})

    def back_from_save(self) -> None:
        """"b" at the save question: the next ``ask`` starts at the last question answered (a generated one, else
        the last axis question)."""
        self.back = ("replay", tuple(self.asked[:-1])) if getattr(self, "asked", None) else ("axis", ())

    def can_go_back(self) -> bool:
        return bool(getattr(self, "asked", None) or getattr(self, "questions", None))

    def check_name(self, typed, ns, given_n) -> None:
        """Before the first question (U-318): the input name the flags, the options file and the defaults give,
        refused there with ``EXISTS`` when that input exists (the answers can still change the name: ``write``
        checks again). A finished run's own input adds ``PARENT_OWN``, and is refused with ``--overwrite`` too
        (``PARENT_OWN_KEPT``). No name is made up when it cannot be told here (another code's run, a refusal): the
        write says so."""
        if self.cross or getattr(ns, "preview", False) or (ns.overwrite and self.parent_options is None):
            return
        keep = self.n
        self.n = self.detected_n if given_n is None else int(given_n)
        try:
            structure = self.structure
            parent_values = self.parent_values(ns, structure, interactive=False)
            _, specs_, _, resolved, refusals, method = _resolve_run(
                self.backend, self.code, self.calc_type, self.method_class, self.n, typed, self.model,
                self.parent_options, parent_values, mapped=None, ctx=self.version_ctx())
            if refusals:
                return
            calc = _calc(self.backend, self.code, self.calc_type, method, specs_, resolved, self.material)
            name = run_name(self.backend, calc, {k: r.value for k, r in resolved.items()}, structure)
        except Exception:  # boundary: a name that cannot be made here is the write's to refuse
            return
        finally:
            self.n = keep
        out = getattr(self, "out_dir", None) or Path.cwd()
        target = out / (name + self.backend.capabilities.input_suffixes.get(self.calc_type, ""))
        if self.parent_own(target) and ns.overwrite:
            raise _Refused(PARENT_OWN_KEPT.format(file=target.name))
        self.check_written(out, name)
        there = next((f for f in written_names(self.backend, self.calc_type, name) if (out / f).exists()), None)
        if there is not None and not ns.overwrite:
            raise _Refused(EXISTS.format(file=there) + (" " + PARENT_OWN if self.parent_own(target) else ""))

    def check_written(self, out: Path, name: str) -> None:
        """``WRITTEN_HERE`` when a file of the run name ``name`` in ``out`` is one this folder's run wrote."""
        here = getattr(self, "written_here", None)
        for f in written_names(self.backend, self.calc_type, name) if here else ():
            first = here.get(str((out / f).resolve()))
            if first is not None:
                raise _Refused(WRITTEN_HERE.format(file=f, cif=first))

    def parent_own(self, target: Path) -> bool:
        """Whether ``target`` is the finished parent run's own input (its output's name with the input's suffix),
        there already."""
        return (self.parent_options is not None and target.exists()
                and target.resolve() == self.path.with_suffix(target.suffix).resolve())

    def write(self, typed, ns, *, interactive: bool, options_file: Optional[Path]) -> int:
        from mace.codes import schema
        from mace.core.refusal import RefusedError
        from mace.codes import next as code_next
        backend = self.backend
        found = self.handoff_follow(typed, interactive) if self.cross else None    # another code's run: its verdict
        structure = found.structure if found is not None else self.structure
        parent_values = None if found is not None else self.parent_values(ns, structure, interactive=interactive)
        verdict = code_next.mapped(found) if found is not None else None
        sel, specs_, vals, resolved, refusals, method = _resolve_run(backend, self.code, self.calc_type,
                                                                     self.method_class, self.n, typed, self.model,
                                                                     self.parent_options, parent_values,
                                                                     mapped=verdict, ctx=self.version_ctx())
        if refusals:
            raise _Refused("\n".join(_as_typed(r) for r in refusals))
        handoff = None
        if found is not None:                    # the step's answers and the mapped k mesh, as the engine's child
            handoff = dict(found.handoff["child"].settings.get("handoff") or {})
            kmesh = found.handoff["verdict"].kmesh
            if kmesh is not None:
                handoff["kmesh"] = kmesh.to_dict()
        calc = _calc(backend, self.code, self.calc_type, method, specs_, resolved, self.material, handoff=handoff)
        name = run_name(backend, calc, {k: r.value for k, r in resolved.items()}, structure,
                        tag=getattr(self, "tag", None))
        work = Path.cwd()
        out = getattr(self, "out_dir", None) or work         # --output-dir, a --cif-dir folder or --preview's
        target = out / (name + backend.capabilities.input_suffixes.get(self.calc_type, ""))
        if self.parent_own(target):              # --overwrite never replaces the finished parent's own input
            raise _Refused(PARENT_OWN_KEPT.format(file=target.name))
        self.check_written(out, name)            # a folder's run never writes over what it wrote (--overwrite too)
        there = next((f for f in written_names(backend, self.calc_type, name) if (out / f).exists()), None)
        if there is not None and not ns.overwrite:  # the input, its sidecar and its data file alike
            raise _Refused(EXISTS.format(file=there))
        save = getattr(ns, "save_options", False)       # --save-options: no question; the file named, else the default
        if interactive:
            self.summary(name, typed, specs_)
            if not save:
                self.offer_save(typed, options_file or work / OPTIONS_FILE.format(code=self.code))
        if save:
            save_options(Path(ns.options_file) if ns.options_file else work / OPTIONS_FILE.format(code=self.code),
                         self.options(typed))
        from mace.codes import parent_run               # a finished run's reference for the sidecar; none for a CIF
        parent = None if self.parent_options is None else parent_run.handle(
            self.path, self.material, found.handoff["parent_code"] if found is not None else self.code)
        from mace.utils.piped_answers import stop_if_answers_refused
        stop_if_answers_refused()                       # Rule B (S-71): a refused piped answer writes nothing
        try:
            with _carried(backend, getattr(self, "own_text", None)):
                paths = backend.write_input(calc, out, structure=structure, parent=parent, job_name=name)
            if found is not None:
                code_next.record_handoff(paths, found.handoff["verdict"], found.handoff["answers"], self.calc_type)
        except RefusedError as exc:
            raise _Refused("\n".join(_unique([r.reason for r in exc.refusals])))
        except NotImplementedError as exc:
            raise _Refused(str(exc))
        except ImportError as exc:
            from mace.core.structure import _ASE_NEEDED
            if str(exc) != _ASE_NEEDED:
                raise
            raise _Refused(NO_ASE_WRITER.format(code=self.code, purpose=ASE_PURPOSE.get(self.code, "write the input")),
                           status=1)
        self.written = list(paths)
        here = getattr(self, "written_here", None)
        if here is not None:
            here.update((str(Path(p).resolve()), self.path) for p in paths)
        if self.parent_options is not None and found is None:   # a follow-up stays a run of its ordering
            self.carry(typed, paths)
        from mace.codes import versions        # the written selection's version notes, as Setup shows them
        name_ = getattr(method, "name", None)
        self.version_notes = versions.selection_notes(sel.with_("method", name_) if name_ else sel,
                                                      self.version_ctx(), unknown=False,
                                                      values={k: r.value for k, r in resolved.items()})
        self.report(paths)
        return 0

    def carry(self, typed: Mapping[str, Any], paths: Sequence[Any]) -> None:
        """A follow-up of a finished run whose input a magnetic study lists (the study file one folder up, or the
        pointer file beside it: ``MAGNETIC_FILES``) gets the pointer that keeps it a run of its ordering
        (``mace.magnetic.qe.carry``, MAG-SPEC §5.3); any other follow-up imports nothing of ``mace.magnetic``."""
        suffixes = set(self.backend.capabilities.input_suffixes.values())
        parent = next((self.path.with_suffix(s) for s in sorted(suffixes) if self.path.with_suffix(s).is_file()), None)
        if parent is None or not any((parent.parent / f).is_file() for f in MAGNETIC_FILES):
            return
        from mace.magnetic import qe as magnetic_qe
        magnetic_qe.carry(self, typed, paths, getattr(self, "magnetic", None), parent_input=parent)

    def report(self, paths) -> None:
        """A "Wrote <name>" line per written file (each noted for w1's end-of-input sentence, U-311), then the run
        record's notes and the version notes."""
        from mace.utils.piped_answers import note_written
        for p in paths:
            note_written(_shown_path(Path(p)))
            # an ordering's input lies in its folder of the study: named with it (as the user would type it)
            _say("Wrote %s" % (_shown_path(Path(p)) if getattr(self, "tag", None) else Path(p).name))
        _say_notes(paths, self.code, more=getattr(self, "version_notes", ()))

    def parent_values(self, ns, structure, *, interactive: bool):
        """A finished run's values for the child (``follow_up_values`` with this run's selection), the backend's own
        question (LAMMPS's LK37 ask) asked here, ``--<code>-supercell-from`` under ``--batch``, else the ask's default;
        None for a CIF source. (``structure`` is the run's own: ``follow_up_values`` reads it from the run.)"""
        if self.parent_options is None or self.cross:
            return None
        answer = getattr(ns, "parent_supercell_from", None)
        found = self.follow_up(answer)
        ask = found.ask
        if ask is None or not interactive:
            return found.values
        from mace.utils.piped_answers import read_answer
        from mace.utils.ui import print as write
        answers = {ask.id: ask.default}
        write(_escape(ask.question))
        text = ask.id.replace(self.code + "_", "", 1).replace("_", " ")
        _axis_walk([(ask.id, text, [(c, c) for c in ask.choices])], answers, 0, self.label, read_answer, write)
        return self.follow_up(answers[ask.id]).values

    def parent_read(self) -> "FollowUp":
        """The run source read and checked once per run (``follow_up_values(path, code, None)``, kept)."""
        if getattr(self, "_parent_read", None) is None:
            self._parent_read = follow_up_values(self.path, self.code, None, answers=self.answers)
        return self._parent_read

    @property
    def cross(self) -> bool:
        """The source is another code's finished run (the cross-code follow-up, ``mace.codes.next``)."""
        return self.parent_options is not None and self.parent_read().handoff is not None

    def handoff_given(self, extra: Optional[Mapping[str, str]] = None) -> Dict[str, str]:
        """The handoff answers: the flags, then those asked (``asked_answers``), then ``extra``."""
        return {**self.answers, **(getattr(self, "asked_answers", None) or {}), **(extra or {})}

    def follow_up(self, answer: Optional[str] = None, *, selection: Any = None, answers: Optional[Mapping] = None,
                  options: Optional[Mapping[str, Any]] = None) -> "FollowUp":
        """``follow_up_values`` of this run's source for the selection of its axes (a refusal raised), from the one
        read of the run; another code's run with the handoff answers (``handoff_given``) and the method the user
        set (``options``)."""
        found = with_values(self.parent_read(), self.backend, selection or self.selection(), answer=answer,
                            answers=self.handoff_given() if answers is None else answers, options=options)
        if found.refusal is not None:
            raise _Refused(found.refusal)
        return found

    def follow_values(self, answer: Optional[str] = None) -> Optional[Dict[str, Any]]:
        """The parent values the prompts and ``--explain-defaults`` resolve with: ``answer``, else the typed
        ``--<code>-supercell-from`` (``supercell_from``), else the ask's default; None for a CIF source and for
        another code's run (its values are the mapped ones, ``mapped``)."""
        if self.parent_options is None or self.cross:
            return None
        return self.follow_up(answer if answer is not None else getattr(self, "supercell_from", None)).values

    def mapped(self) -> Any:
        """The verdict another code's run maps this child's defaults with (``next.mapped``), else None."""
        if self.parent_options is None or not self.cross:
            return None
        from mace.codes import next as code_next
        return code_next.mapped(self.follow_up())

    def _pending(self, answers: Mapping[str, Any], aid: str) -> Any:
        """The verdict's question ``aid`` for the axes answered so far, when no flag answered it; else None."""
        sel = _selection(self.code, answers.get("calc_type") or self.calc_type, None, self.method_class,
                         answers.get("dimensionality"))
        try:
            found = self.follow_up(selection=sel, answers=self.answers)
        except _Refused:
            return None
        return next((a for a in found.asks if a.id == aid), None)

    def _ask_choices(self, answers: Dict[str, Any], aid: str) -> List[Tuple[str, str]]:
        """The choices of the verdict's question ``aid``, its default kept as the shown answer."""
        ask = self._pending(answers, aid)
        if ask is None:
            return [("", "")]
        if answers.get(aid) not in ask.choices:
            answers[aid] = ask.default
        return [(c, c) for c in ask.choices]

    def handoff_follow(self, typed: Mapping[str, Any], interactive: bool) -> "FollowUp":
        """The verdict another code's run is written with: each question still open asked (interactive) or given its
        default with a line (``--batch``; the MD supercell question stops), a FREQ to reoptimize first named and
        refused, then the banner of decision 43 printed (the substitutions, notes and what is not carried)."""
        from mace.codes import next as code_next
        options = {k: typed[k] for k in METHOD_KEYS if k in typed}
        while True:
            found = self.follow_up(options=options)
            if not found.asks:
                break
            ask = found.asks[0]
            self.asked_answers = {**(getattr(self, "asked_answers", None) or {}),
                                  ask.id: code_next.answer_ask(ask, not interactive, self.label, found.structure)}
        code_next.stop_for_insert(found.handoff["verdict"], self.backend, self.calc_type, self.path)
        for line in found.banner:
            _say(_escape(line))
        return found

    def parent_model(self, model_dest: Optional[str]) -> Optional[str]:
        """The default of the model axis on a finished run: the parent's own model (``run.method_json``'s name, a
        LAMMPS force field or the fake code's method) when the code lists it; None for a CIF source or no model axis."""
        if not model_dest or self.parent_options is None:
            return None
        return parent_model_of(self.parent_read(), self.backend, self.method_class)

    def summary(self, name, typed, specs_):
        """QE_PARITY.md §3.2 step 15: the run name and every value the user set."""
        from mace.codes import schema
        by_key = {s.key: s for s in specs_}
        _say(_escape("%s run: %s" % (self.label, name)))
        for key, value in typed.items():
            if key in by_key:
                line = "  %s: %s (user)" % (schema._text(by_key[key]), schema._shown_default(by_key[key], value))
                _say(_escape(self.relabel(line) if key == self.setting_key and value == self.setting_value else line))

    def offer_save(self, typed, path: Path) -> None:
        """Step 16: the typed values (canonical) and the axes, readable by ``--batch --options_file``."""
        from mace.codes import schema
        from mace.utils.piped_answers import read_answer, stop_if_out_of_step
        from mace.utils.ui import print as write
        default = OPTIONS_FILE.format(code=self.code)
        here = path.parent.resolve() == Path.cwd().resolve()
        name = path.name if here else str(path)            # as typed (--options-file), else the default's name
        write(_escape(_save_line(name, here and path.name == default)))
        reply = schema._ask_gate(read_answer, write, stop_if_out_of_step, _save_prompt(self.label, name),
                                 default_yes=True, nothing=not self.can_go_back())
        if reply == "b":                          # back to the last question (REV-W18 finding 34)
            raise _BackFromSave()
        if reply != "y":
            return
        save_options(path, self.options(typed))

    def options(self, typed) -> Dict[str, Any]:
        """This run's options file content (``options_data``): the typed values (canonical) and the axes, and the
        rejoin setting when the flags or the options file gave it."""
        given = {k: v for k, v in zip(REJOIN_VALUES, _REJOIN_GIVEN) if v is not None}
        # the dimensionality is saved only when a flag, an options file or an answer that differs from the detected
        # one gave it, as the next files of a folder get it (U-304): a detected value is the next file's to detect
        n = saved_dimensionality(self.n, self.detected_n, getattr(self, "given_n", None))
        return options_data(self.code, self.calc_type, n, self.model, {**typed, **given})


class _Preview(_Run):
    """``--preview``: the run written by the same writer into a private folder of the system's temporary folder (the
    GUI Setup pane's Preview, ``gui.code_setup._preview``), each input file shown by name with its text, the folder
    removed; nothing is written where the run is, no options file included (no save question)."""

    def write(self, typed, ns, *, interactive: bool, options_file: Optional[Path]) -> int:
        import shutil
        import tempfile
        self.out_dir = Path(tempfile.mkdtemp(prefix="mace-preview-"))
        try:
            return super().write(typed, ns, interactive=interactive, options_file=options_file)
        finally:
            shutil.rmtree(self.out_dir, ignore_errors=True)

    def offer_save(self, typed, path: Path) -> None:
        return None

    def report(self, paths) -> None:
        """"Would write <name>:" and the file's text, for each file but MACE's own records (``RECORD_SUFFIXES``), then
        the record's notes on the standard error (a Batch Setup plan reads the files from the standard output)."""
        for p in paths:
            p = Path(p)
            if p.name.endswith(RECORD_SUFFIXES):
                continue
            _say(WOULD_WRITE.format(name=p.name))
            text = p.read_text(encoding="utf-8", errors="replace")
            sys.stdout.flush()
            sys.stdout.write(text if text.endswith("\n") else text + "\n")
            sys.stdout.flush()
        _say_notes(paths, self.code, say=_err,          # stderr: the standard output stays the files' text
                   more=getattr(self, "version_notes", ()))


def _resolve_run(backend, code, calc_type, method_class, n, typed, model, parent_options, parent_values=None, *,
                 mapped=None, ctx=None):
    """(selection, specs, values for validation, resolved with origins, refusal texts, method). ``mapped``: another
    code's verdict (``next.mapped``), resolved as the workflow engine resolves a foreign step (origin
    ``parent-mapped``), its method the run's unless the user set one. ``ctx``: the installed versions
    (``version_context``; None: no version known)."""
    from mace.codes import schema
    sel = _selection(code, calc_type, None, method_class, n)
    specs_ = schema.specs_for(sel)
    keys = {s.key for s in specs_}
    vals = {k: v for k, v in typed.items() if k in keys}
    if parent_values is None and parent_options:      # a caller without the builder: the builder's values step
        parent_values = with_values(FollowUp(None, "", parent_options, {}, None, None, None), backend, sel).values
    if "method.functional" in keys and mapped is None:  # the method's defaults, a parent's method left to rank as such
        first, _ = schema.validate_with_origins(specs_, vals, sel, ctx=ctx, parent_values=parent_values)
        for k in METHOD_KEYS:
            if k in first and k not in vals and k not in (parent_values or {}) and first[k].value is not None:
                vals[k] = first[k].value
    resolved, refusals = schema.validate_with_origins(specs_, vals, sel, ctx=ctx, parent_values=parent_values,
                                                      mapped=mapped, draw_seed=True)
    if mapped is not None and not any(k in vals for k in METHOD_KEYS):
        return sel, specs_, vals, resolved, _unique([r.reason for r in refusals]), mapped.intent.method
    method_vals = dict(vals)
    for k in METHOD_KEYS:
        if k not in method_vals and k in resolved and resolved[k].value is not None:
            method_vals[k] = resolved[k].value
    return sel, specs_, vals, resolved, _unique([r.reason for r in refusals]), _method(backend, method_class,
                                                                                       method_vals, model)


# --- the parent values of a follow-up (decision 43: a follow-up matches its parent and stays customizable) ---------

#: the origins a child carries from its parent's ``run.options`` (MIXED §2.5a): the values the parent was given;
#: a value its writer or MACE derived (origins policy, manual, deviation) is derived again for the child's own method
PARENT_ORIGINS = ("user", "parent", "parent-mapped")
#: a CIF given where a finished run is read (``follow_up_values``; ``mace convert`` reads a CIF itself first)
NOT_A_RUN = "{name} is a CIF file, not a finished {label} run"


from typing import NamedTuple  # noqa: E402  (the builder's record, beside it)


class FollowUp(NamedTuple):
    """What a follow-up of a finished run starts from (``follow_up_values``)."""
    structure: Any                       # the parent's final Structure (None with a refusal)
    material: str                        # the parent's material id
    parent_options: Mapping[str, Any]    # the parent's run.options as recorded (every origin)
    values: Dict[str, Any]               # the child's parent values, each applied with origin "parent"
    method: Any                          # the parent's MethodDescriptor from run.method_json (None if not recorded)
    ask: Any                             # the backend's pending question (LAMMPS LK37's supercell ask), else None
    refusal: Optional[str]               # why this run cannot be a source, else None
    # another code's run (the cross-code follow-up, ``mace.codes.next``):
    banner: Tuple[str, ...] = ()         # decision 43's lines: the substitutions, the notes, what is not carried
    handoff: Optional[Mapping[str, Any]] = None   # parent (RunHandle), parent_code, parent_label, frame, answers,
    #                                      verdict (check_handoff's), child (its CalculationSpec); None: same code
    asks: Tuple[Any, ...] = ()           # the verdict's questions nobody answered (FREQ geometry, MD supercell)


class InputSource(NamedTuple):
    """An input without its run as the source of a new calculation (MAG-SPEC §4.9 (b); ``follow_up_values(...,
    inputs=True)``): ``FollowUp``'s fields, then its Note lines and what it does not read. No parent."""
    structure: Any                       # the input's Structure (None with a refusal)
    material: str                        # its material id
    parent_options: Mapping[str, Any]    # the settings it gives, as run.options entries ({"value", "origin"})
    values: Dict[str, Any]               # for a selection: those settings as given values (``input_values``)
    method: Any                          # the method its record names, else None
    ask: Any                             # always None
    refusal: Optional[str]               # why this input cannot be a source, else None
    banner: Tuple[str, ...] = ()
    handoff: Optional[Mapping[str, Any]] = None
    asks: Tuple[Any, ...] = ()
    notes: Tuple[str, ...] = ()          # its Note lines (without "Note: "), in order
    unread: Tuple[str, ...] = ()         # what a hand-written or hand-edited input sets and MACE does not read
    own_text: Optional[Path] = None      # an unchanged input MACE wrote: its numbers kept as printed (_carried)


def given_values(parent_options: Optional[Mapping[str, Any]], keys: Optional[Any] = None,
                 origins: Sequence[str] = PARENT_ORIGINS) -> Dict[str, Any]:
    """{key: value} of the entries of a parent's ``run.options`` whose origin is one of ``origins`` (and whose key
    is in ``keys``, when given)."""
    out: Dict[str, Any] = {}
    for key, entry in (parent_options or {}).items():
        if keys is not None and key not in keys:
            continue
        if isinstance(entry, Mapping) and entry.get("value") is not None and entry.get("origin") in origins:
            out[key] = entry["value"]
    return out


#: the origins an input's values carry into a new calculation of its structure: the values the input was given
#: (its record's), and those read from its text (``origin`` "input", ``mace.codes.qe.from_input``)
INPUT_ORIGINS = PARENT_ORIGINS + ("input",)


def input_values(read: "InputSource", specs_: Sequence[Any]) -> Dict[str, Any]:
    """The values an input source (``follow_up_values(..., inputs=True)``: an ``InputSource``) gives a new
    calculation, as given values: its record's given options or the values read from its text, and, for a code
    whose method is a spec (``specs_`` lists it), the record's functional and dispersion."""
    values = given_values(read.parent_options, origins=INPUT_ORIGINS)
    values.pop("calc_type", None)                        # an axis: ``input_kind`` gives it
    keys = {s.key for s in specs_}
    if read.method is not None and "method.functional" in keys and "method.functional" not in values:
        values["method.functional"] = read.method.name
        if "method.dispersion" in keys:
            values["method.dispersion"] = read.method.dispersion or "none"
    return values


def _claimed_input(path: Path, backend: Any) -> bool:
    """``path`` is an input of ``backend``'s code (by content, as ``codes.for_input`` reads it), not a CIF."""
    from mace import codes
    if path.suffix.lower() in (".cif", ".mcif") or not path.is_file():
        return False
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            text = fh.read(codes.INPUT_TEXT_CAP)
    except OSError:
        return False
    return bool(backend.claims_input(path, text))


def run_beside(path: Path, backend: Any) -> Path:
    """The run an input of ``backend``'s code belongs to (its ``output_for``, there and claimed as that code's
    output), else ``path`` itself: an input with its run beside it is that run, as Calculation Setup opens it."""
    from mace import codes
    path = Path(path)
    if not _claimed_input(path, backend):
        return path
    out = Path(backend.output_for(path))
    try:
        with open(out, "rb") as fh:
            head = fh.read(codes.HEAD_BYTES)
    except OSError:
        return path
    return out if backend.claims_output(out, head) else path


def input_kind(path: Path, backend: Any) -> Optional[str]:
    """The calculation type of an input of ``backend``'s code without its run (the input written again by default),
    else None."""
    path = Path(path)
    if run_beside(path, backend) != path or not _claimed_input(path, backend):
        return None
    from mace import codes
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        text = fh.read(codes.INPUT_TEXT_CAP)
    return backend.calc_kind_of_input(path, text)


def _input_reader(code: str) -> Any:
    """The module that reads a hand-written or hand-edited input of ``code`` back (``INPUT_READERS``), else None."""
    import importlib
    name = INPUT_READERS.get(code)
    return importlib.import_module(name) if name else None


def _input_source(path: Path, code: str, backend: Any) -> Optional["InputSource"]:
    """An input of ``code`` without its run as the source of a new calculation (MAG-SPEC §4.9 (b)), or None when
    ``path`` is not one (``claims_input``). Written by MACE and unchanged since (its record beside it,
    ``foreign.input_state``): the structure (``input_structure``; Quantum ESPRESSO with the starting pattern as
    moments), the record's options with their origins, its method and material, and the Note ``FROM_INPUT``.
    Hand-written or hand-edited: what the code's reader gives back (``INPUT_READERS``) with the Note ``READ_ITSELF``
    naming what it does not read; a code without a reader refuses (``HAND_WRITTEN``, ``EDITED``). No parent."""
    import json
    if not _claimed_input(path, backend):
        return None
    from mace.codes.qe import foreign             # the one check of an input against its record (LAMMPS uses it too)

    def refused(text: str) -> InputSource:
        return InputSource(None, "", {}, {}, None, None, text)
    try:
        record = json.loads(path.with_suffix(".mace.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        record = None
    record = record if isinstance(record, Mapping) else None
    state = "foreign"
    if record is not None and foreign.mace_written(record):
        try:
            edited = foreign.input_state(path, record) == foreign.HAND_EDITED or foreign.hand_edited(record)
        except OSError:
            edited = True
        state = "edited" if edited else "written"
    reader = _input_reader(code)
    if state != "written" and reader is None:
        return refused((EDITED if state == "edited" else HAND_WRITTEN).format(name=path.name))
    notes: List[str] = []
    try:
        if reader is not None and hasattr(reader, "structure"):
            structure, sizes = reader.structure(path, record if state == "written" else None)
            if sizes:
                notes.append(sizes + ".")
        else:
            structure = backend.input_structure(path)
    except NotImplementedError:
        return None
    except (OSError, ValueError) as exc:
        return refused(str(exc))
    if structure is None:
        return refused(NOT_A_SOURCE.format(code=code, label=backend.label, name=path.name))
    from mace.core.identity import material_id_from_file
    material = str((record or {}).get("material_id") or material_id_from_file(str(path)))
    if state == "written":
        run = record.get("run") if isinstance(record.get("run"), Mapping) else {}
        method = None
        if run.get("method_json"):
            from mace.core.methods import MethodDescriptor
            try:
                method = MethodDescriptor.from_dict(json.loads(run["method_json"]), strict=False)
            except (TypeError, ValueError):
                method = None
        options = dict(run.get("options") or {})
        for key in getattr(reader, "RECORD_KEPT", ()):    # what the input's text fixes for its structure: kept
            entry = options.get(key)
            if isinstance(entry, Mapping) and entry.get("value") is not None and entry.get("origin") not in \
                    INPUT_ORIGINS:
                options[key] = {**entry, "origin": "input"}
        return InputSource(structure, material, options, {}, method, None, None,
                        notes=(FROM_INPUT,) + tuple(notes), own_text=path)
    options, unread = reader.values(path)
    return InputSource(structure, material, options, {}, None, None, None,
                    notes=(READ_ITSELF.format(unread="; ".join(unread)),) + tuple(notes), unread=tuple(unread))


def follow_up_values(path: Path, code: str, selection: Optional[Any], *, answer: Optional[str] = None,
                     answers: Optional[Mapping[str, str]] = None, options: Optional[Mapping[str, Any]] = None,
                     inputs: bool = False) -> FollowUp:
    """The parent values of a ``code`` follow-up of the finished run ``path`` (one builder for the prompts,
    ``--explain-defaults``, the written input and the GUI follow-up). It never raises for the parent: ``refusal``
    says why ``path`` cannot be a source (not a finished run of a registered code, a run that did not complete,
    classified before its record is read as the plan route does, no readable record, no final structure).

    Another code's run is the cross-code follow-up (``next.foreign_read`` and ``next.foreign_values``): its
    structure and ``handoff`` record, and for ``selection`` the verdict of ``codes.handoff.check_handoff`` with the
    handoff ``answers`` (``frame``, ``freq_geometry``, ``md_supercell``, ``dispersion_drop``) and the method the user
    set (``options``), its refusal as ``refusal``, its banner and open questions.

    ``selection`` is the child's ``PartialSelection``; with ``None`` the run is only read and checked (``values``
    empty, ``ask`` None). ``values`` are spec keys: the backend's own route where it has one (LAMMPS's
    ``child_parent_values``, its LK37 ask answered with ``answer``, else with the ask's default and the ask
    returned), else the parent's ``run.options`` entries of ``PARENT_ORIGINS``, and, for a code whose method is a
    spec (QE), the parent's functional and dispersion from ``run.method_json``. A user value outranks every one of
    them (CODES §9). ``method``'s name is the default of a code whose method is its model (LAMMPS, the fake code).

    ``inputs`` (``mace convert``): an input of ``code`` is a source too (MAG-SPEC §4.9 (b)): with its run beside it,
    that run; without, the input itself (``_input_source``: an ``InputSource``); without ``inputs`` (``mace next``,
    the workflow engine, Calculation Setup today) only a finished run is."""
    import json
    from mace import codes
    from mace.codes import handoff
    path = Path(path)

    def refused(text: str) -> FollowUp:
        return FollowUp(None, "", {}, {}, None, None, text)

    try:
        backend = codes.get(code)
    except codes.UnknownCode as exc:
        return refused(str(exc))
    except codes.CodeUnavailable as exc:
        return refused(exc.reason)
    if path.suffix.lower() in (".cif", ".mcif"):
        return refused(NOT_A_RUN.format(name=path.name, label=backend.label))
    other = codes.for_output(path)
    try:
        with open(path, "rb") as fh:
            head = fh.read(codes.HEAD_BYTES)
    except OSError:
        head = b""
    if not other.claims_output(path, head):
        if not inputs:
            return refused(NOT_A_RUN_SOURCE.format(code=code, label=backend.label, name=path.name))
        beside = run_beside(path, backend)
        if beside != path:                       # an input with its run beside it: that run
            return follow_up_values(beside, code, selection, answer=answer, answers=answers, options=options)
        read = _input_source(path, code, backend)
        if read is None:
            return refused(NOT_A_SOURCE.format(code=code, label=backend.label, name=path.name))
        return read if selection is None or read.refusal is not None else with_values(read, backend, selection)
    if other.name != code:                       # another code's run: the cross-code handoff (mace next's read)
        from mace.codes import next as code_next
        read = code_next.foreign_read(path, other, backend.label, answers)
        return read if selection is None else with_values(read, backend, selection, answers=answers, options=options)
    try:
        status = backend.classify(path)[0]
    except NotImplementedError:
        return refused(SOURCE_LATER.format(code=code, label=backend.label))
    except (OSError, ValueError) as exc:
        return refused(str(exc))
    side = path.with_suffix(".mace.json")
    no_record = "%s has no readable run record (%s)" % (path.name, side.name)
    try:
        record = json.loads(side.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        record = None
    if status != "completed":                    # the plan route's text (codes/handoff.py _parent_state)
        # a run that classifies "unknown" without its record (LAMMPS classifies through the record; the same holds
        # for any code): the missing record is the reason MACE gives, not the status
        if status == "unknown" and record is None:
            return refused(no_record)
        return refused(handoff.PARENT_NOT_COMPLETED.format(parent=backend.label, job=path.stem, status=status))
    if record is None:
        return refused(no_record)
    try:
        structure = backend.final_structure(path)
    except NotImplementedError:
        return refused(SOURCE_LATER.format(code=code, label=backend.label))
    except ValueError as exc:
        return refused(str(exc))
    if structure is None:
        return refused(NO_FINAL.format(name=path.name))
    run = record.get("run") if isinstance(record, Mapping) else None
    run = run if isinstance(run, Mapping) else {}
    options = run.get("options") or {}
    method = None
    if run.get("method_json"):
        from mace.core.methods import MethodDescriptor
        try:
            method = MethodDescriptor.from_dict(json.loads(run["method_json"]), strict=False)
        except (TypeError, ValueError):
            method = None
    read = FollowUp(structure, str(record.get("material_id") or ""), options, {}, method, None, None)
    return read if selection is None else with_values(read, backend, selection, answer=answer)


def with_values(read: FollowUp, backend: Any, selection: Any, *, answer: Optional[str] = None,
                answers: Optional[Mapping[str, str]] = None, options: Optional[Mapping[str, Any]] = None) -> FollowUp:
    """``read`` (``follow_up_values(path, code, None)``: a parent read and checked) with the child's parent values for
    ``selection`` (the values step of ``follow_up_values``, so a caller that keeps the read, ``_Run``, reads the
    parent once): the backend's own route where it has one (``child_parent_values``, its LK37 ask answered with
    ``answer``, else with the ask's default and the ask returned), else the entries of ``PARENT_ORIGINS`` and, for a
    code whose method is a spec (QE), the parent's functional and dispersion. A dispersion the child's functional
    cannot take does not rank as the default (``schema._parent_not_taken``). Another code's run (``read.handoff``):
    the verdict for ``selection`` (``next.foreign_values``, with the handoff ``answers`` and the user's method
    ``options``)."""
    if read.refusal is not None:
        return read
    if isinstance(read, InputSource):            # a new calculation of an input's structure: its given values
        from mace.codes import schema
        return read._replace(values=input_values(read, schema.specs_for(selection)))
    if read.handoff is not None:
        from mace.codes import next as code_next
        return code_next.foreign_values(read, backend, selection, answers=answers, options=options)
    ask = None
    hook = getattr(backend, "child_parent_values", None)
    if hook is not None:
        values, ask = hook(read.parent_options, read.structure, answer)
        if ask is not None:
            values = hook(read.parent_options, read.structure, ask.default)[0]
    else:
        from mace.codes import schema
        keys = {s.key for s in schema.specs_for(selection)}
        values = given_values(read.parent_options, keys)
        method = read.method
        if method is not None and "method.functional" in keys:
            values["method.functional"] = method.name
            if "method.dispersion" in keys:
                values["method.dispersion"] = method.dispersion or "none"
    return read._replace(values=dict(values), ask=ask)


def parent_model_of(found: FollowUp, backend: Any, method_class: Optional[str]) -> Optional[str]:
    """The default of the model axis on a finished run (the CLI's model question and the GUI follow-up's model row
    read this one filter): the parent's own model (``run.method_json``'s name, a LAMMPS force field or the fake
    code's method) when the code lists it for ``method_class``, else None (the code's first model)."""
    name = getattr(found.method, "name", None)
    return name if name is not None and name in _models(backend, method_class) else None


def _calc(backend, code, calc_type, method, specs_, resolved, material, *, handoff=None) -> Any:
    """The child's ``CalculationSpec``; ``handoff``: a cross-code child's handoff settings (the answers and the
    mapped k mesh the writer reads, as the workflow engine gives its foreign child)."""
    from mace.codes import schema
    from mace.core.calc_types import base_kind
    from mace.core.calculation import CalculationSpec
    md = None
    if base_kind(calc_type) == "MD":
        from mace.core.dynamics import MDIntent
        md = MDIntent()
    options = schema.provenance_settings(resolved, specs_)["options"]
    settings = {"options": options, "material_id": material}
    if handoff is not None:
        settings["handoff"] = handoff
    return CalculationSpec(method=method, calc_type=calc_type, code=code, md=md, settings=settings)

