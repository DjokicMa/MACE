"""Magnetic order in ``mace convert --code qe`` (MAG-SPEC §5.1, §6.1, §11.2).

The Quantum ESPRESSO writer is not touched: it already turns moments into species and keeps the magnetic cell. An
ordering is the job's own write (``mace.codes.cli._Run.write``) with the ordering's magnetic CIF as its structure,
the study's material as its material id and the ordering's id as the run name's tag (``qe/naming.py``,
``[_<tag>]``), into the ordering's folder; ``NM`` is the source structure with Spin polarized off, in ``NM/``.

- ``request``: the request of the flags and the options file after the conflict check (T-15, T-15b, T-25, a
  magnetic flag without an order: ``mace.magnetic.cli.conflicts``; a spin lock: the writer's own refusal).
- ``convert``: one structure through ``mace.magnetic.cli.expand``; ``convert_folder``: a folder through
  ``plan_folder`` and ``expand_folder``. ``run_one`` and ``run_plain`` are the writers those call.
- ``carry``: a follow-up of an input a study lists stays a run of its ordering (``mace.magnetic.study.carry``), with
  the state its parent's run stored as reached.

Standard library at import; ``mace.codes.cli`` and the rest of ``mace.magnetic`` inside the functions.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

__all__ = ["request", "convert", "convert_folder", "run_one", "run_plain", "carry", "stored_reached",
           "explain_lines", "asked", "ask"]

#: the settings of another source of starting moments, as ``mace.magnetic.cli.conflicts`` names them
OTHER_MOMENTS = {"qe.starting_magnetization": "qe_starting_magnetization",
                 "spin.initial_moment": "spin_initial_moment", "spin.polarized": "spin_polarized"}
#: the orders that change the parent's pattern: a follow-up written with one is not carried (MAG-SPEC §5.3)
NOT_CARRIED = ("nonmagnetic", "custom")


def _attr(key: str) -> str:
    return "magnetic_moments" if key == "magnetic.moments" else key.replace(".", "_")


def request(ns: Any, values: Mapping[str, Any], word: Optional[str], *, code: str, lock: Any = None):
    """The request of ``values`` (the set's canonical values: the flags typed on ``ns`` win over the options
    file's) and ``word`` (``--magnetic-order not-set`` or ``ask``): a ``Request``, "not-set", "ask" or None, after
    the conflict check; ``lock``: the spin lock given, which a written order refuses with the writer's sentence.
    Raises ``mace.magnetic.study.Refused`` with the refusal; Hold the starting net spin (CRYSTAL's SPINLOCK) is
    refused here from any route."""
    from mace.magnetic import cli, study, texts
    if getattr(ns, "magnetic_lock_cycles", None) is not None or "magnetic.lock_cycles" in values:
        raise study.Refused(texts.LOCK_QE)
    flags = {k: v for k, v in values.items() if hasattr(ns, k)}
    saved = {k: v for k, v in values.items() if k not in flags}
    given = argparse.Namespace(**{_attr(k): v for k, v in flags.items()})
    if word is not None:
        given.magnetic_order = word
    if getattr(ns, "magnetic_list", False):
        given.magnetic_list = True
    for key, attr in OTHER_MOMENTS.items():
        setattr(given, attr, getattr(ns, key) if hasattr(ns, key) else None)
    refusal = cli.conflicts(given, code, saved)
    if refusal is not None:
        raise study.Refused(refusal)
    req = cli.request_from(given, saved)
    if lock is not None and req is not None and not isinstance(req, str) and req.order != "nonmagnetic":
        from mace.codes.qe.write import LOCK_STARTING
        raise study.Refused(LOCK_STARTING)
    return req


def _quiet(ns: Any) -> argparse.Namespace:
    """``ns`` for the writes of the orderings: no options file is saved by each of them."""
    return argparse.Namespace(**{**vars(ns), "save_options": False})


def _with_saved(run: Any, typed: Mapping[str, Any], req: Any) -> Dict[str, Any]:
    """This run's options file content with the request's keys an options file keeps (``Request.saved``)."""
    data = run.options(typed)
    keep, _ = req.saved(".")
    data["values"] = {**data["values"], **json.loads(json.dumps(keep))}
    return data


def convert(job: Any, run: Any, typed: Mapping[str, Any], ns: Any, *, interactive: bool,
            options_file: Optional[Path]) -> int:
    """One structure with an order set: the table, the study and one input per picked ordering
    (``mace.magnetic.cli.expand``); ``--magnetic-list`` (and ``--preview``) print the table and write nothing.
    Nonmagnetic on a structure without a magnetic site, or on a finished run, writes today's input with Spin
    polarized off. The exit status; a refusal is ``mace.codes.cli._Refused``."""
    from mace.codes import cli as codes_cli
    from mace.magnetic import cli, study
    req = job.magnetic
    quiet = _quiet(ns)
    spin_off = {**typed, "spin.polarized": False}
    if req.order == "nonmagnetic" and run.parent_options is not None:
        return run.write(spin_off, quiet, interactive=False, options_file=options_file)
    listing = bool(getattr(ns, "magnetic_list", False) or getattr(ns, "preview", False))
    target = Path(getattr(run, "out_dir", None) or Path.cwd())
    # the material: a CIF's stem, else the source's own (a finished run's record, an input's), as its follow-up has it
    name = Path(run.path).stem if Path(run.path).suffix.lower() in (".cif", ".mcif") else run.material

    def one(mcif, folder, entry):
        return run_one(job, run, typed, quiet, mcif, folder, entry, material=name, options_file=options_file)
    if not listing:
        _save(job, run, typed, ns, req, interactive=interactive, options_file=options_file)
    write = codes_cli._say
    if getattr(run, "magnetic_answer", None) is req and req.order in ("antiferromagnetic", "ferrimagnetic"):
        # the question printed the table at its pick prompt: expand does not print it again
        write = _skipping(cli.table_lines(study.plan(run.structure, req, code=job.code, source=run.path)), write)
    try:
        got = cli.expand(run.structure, req, code=job.code, target=target, name=name, run_one=one,
                         overwrite=bool(getattr(ns, "overwrite", False)), write=write, list_only=listing,
                         source=run.path)
    except (study.Refused, study.PickNeeded) as exc:
        raise codes_cli._Refused(str(exc))
    if got["plain"] and not listing:
        return run.write(spin_off, quiet, interactive=False, options_file=options_file)
    return 0


def _skipping(lines: Sequence[str], say: Any):
    """``say`` that leaves out ``lines`` once, in their order (a table already printed)."""
    pending = list(lines)

    def write(line):
        if pending and line == pending[0]:
            pending.pop(0)
            return
        say(line)
    return write


def _save(job: Any, run: Any, typed: Mapping[str, Any], ns: Any, req: Any, *, interactive: bool,
          options_file: Optional[Path]) -> None:
    """``--save-options``, or the save question of an interactive run: the options file with the request's keys."""
    from mace.codes import cli as codes_cli
    work = Path.cwd()
    default = work / codes_cli.OPTIONS_FILE.format(code=job.code)
    if getattr(ns, "save_options", False):
        codes_cli.save_options(Path(ns.options_file) if ns.options_file else default, _with_saved(run, typed, req))
    elif interactive:
        keep, _ = req.saved(".")
        run.offer_save({**typed, **json.loads(json.dumps(keep))}, options_file or default)


def run_one(job: Any, run: Any, typed: Mapping[str, Any], ns: Any, mcif: Optional[Path], folder: Path,
            entry: Mapping[str, Any], *, material: str, options_file: Optional[Path]) -> List[Path]:
    """One ordering's input: the job's own write with ``mcif`` as its structure (``NM``, ``mcif`` None: the source
    structure with Spin polarized off), ``material`` as its material id and the ordering's id as the run name's
    tag, into ``folder``. Returns the main input written (the study lists it)."""
    from mace.codes import cli as codes_cli
    values = dict(typed)
    if mcif is None:
        path, source, detected = run.path, run.source, run.detected
        values["spin.polarized"] = False
    else:
        path = Path(mcif)
        source, detected, _, _ = codes_cli._source(path, job.code, job.backend)
    child = codes_cli._Run(job.backend, job.code, run.calc_type, job.method_class, path, source, detected, material,
                           None)
    child.answers = dict(run.answers)
    child.out_dir = Path(folder)
    child.given_n = getattr(run, "given_n", None)
    child.setting_model, child.setting_key, child.setting_value = (run.setting_model, run.setting_key,
                                                                   run.setting_value)
    child.set_axes(run.n, run.calc_type, run.model)
    child.tag = str(entry["id"])
    child.write(values, ns, interactive=False, options_file=options_file)
    suffix = job.backend.capabilities.input_suffixes.get(run.calc_type, "")
    return [Path(p) for p in getattr(child, "written", ()) if suffix and str(p).endswith(suffix)]


def run_plain(job: Any, typed: Mapping[str, Any], out: Optional[Path], path: Path, reuse: Any = None) -> int:
    """A file of a folder written as usual (no magnetic site, or its own moments): exactly the write of a run
    without the rule (``_Job.convert``), its request set aside; ``reuse``: that file's answers in an interactive
    run (``_Job.answered``), written as the folder's later files are, with no question."""
    keep, job.magnetic = job.magnetic, None
    held, job.held = job.held, None
    try:
        if reuse is not None:
            return job.convert(Path(path), typed, out, ns=_quiet(job.ns), reuse=reuse)
        return job.convert(Path(path), typed, out)
    finally:
        job.magnetic, job.held = keep, held


def hold(job: Any, run: Any, answers: Mapping[str, Any], ns: Any, *, options_file: Optional[Path]) -> None:
    """A folder's file answered under an order (the question's rule): the save question (or ``--save-options``)
    with the rule's keys, as for one structure; its input is written later, with the folder's
    (``convert_folder``)."""
    _save(job, run, answers, ns, job.magnetic, interactive=True, options_file=options_file)


def convert_folder(job: Any, files: Sequence[Path], typed: Mapping[str, Any], out: Path, *,
                   answered: Optional[Mapping[Path, Any]] = None) -> int:
    """``--cif-dir`` with an order set (MAG-SPEC §11.2): every file planned under the one rule before anything is
    written (``plan_folder``), the summary printed, and each file written (``expand_folder``): its orderings
    through ``run_one``, a file without a magnetic site or with its own moments as usual (``run_plain``). With
    several orderings fitting a file and no pick rule nothing is written (exit 2). ``answered``: an interactive
    run's answers per file (``_Job.answered``: the values and the axes), each file written from its own; the
    summary is then followed by "write N inputs for M structures?" (no: nothing is written). A file that cannot be
    read, or that is refused (its structure, or while it is written), is named and left out. The exit status: 1 with
    such a file, as without an order."""
    from mace.codes import cli as codes_cli
    from mace.magnetic import cli, study
    ns = job.ns
    req = job.magnetic
    quiet = _quiet(ns)
    listing = bool(getattr(ns, "magnetic_list", False) or getattr(ns, "preview", False))
    axes = dict(answered or {})
    unread: List[Any] = []
    try:
        plan = cli.plan_folder(list(files), req, code=job.code, read=_reader(job, axes), unread=unread)
    except study.Refused as exc:
        raise codes_cli._Refused(str(exc))
    def failed(path, exc):                      # refused while its inputs are written
        unread.append((path, cli.reason(exc) or codes_cli.UNREADABLE))
        codes_cli._err(codes_cli.SKIPPED.format(cif=path, reason=unread[-1][1]))

    def none_written():
        codes_cli._err(codes_cli.NONE_WRITTEN.format(label=job.backend.label, n=len(files),
                                                     folder=Path(files[0]).parent))
        return 1
    for path, reason in unread:
        codes_cli._err(codes_cli.SKIPPED.format(cif=path, reason=reason))
    if not plan.rows:
        return none_written()
    for note in plan.notes:
        codes_cli._say(codes_cli._escape("Note: " + note))
    runs: Dict[Path, Any] = {}

    def values(path):
        return dict(axes[Path(path)][0]) if Path(path) in axes else typed

    def one(mcif, folder, entry):
        run = runs[Path(entry["_source"])]
        return run_one(job, run, values(run.path), quiet, mcif, folder, entry, material=Path(run.path).stem,
                       options_file=job.options_file)

    def plain(path):
        return run_plain(job, typed, out, path, reuse=axes.get(Path(path)))
    for row in plan.rows:
        if row.status == "orderings" and row.picked:
            runs[row.path] = _run_of(job, row.path, out, axes.get(row.path))
    write = codes_cli._say
    try:
        if answered is not None and not listing:     # the summary, then the confirmation, then the files
            cli.expand_folder(plan, target=out, run_one=one, run_plain=plain, write=write, list_only=True)
            from mace.utils.piped_answers import stop_if_answers_refused
            stop_if_answers_refused()                # Rule B (S-71): a refused piped answer writes nothing
            if not _confirm(job, plan):
                return 0
            write = _skipping(cli.folder_lines(plan), write)
        cli.expand_folder(plan, target=out, run_one=one, run_plain=plain, failed=failed,
                          overwrite=bool(getattr(ns, "overwrite", False)), write=write, list_only=listing)
    except cli.FolderPickNeeded as exc:
        raise codes_cli._Refused(str(exc))
    except (study.Refused, study.PickNeeded) as exc:
        raise codes_cli._Refused(str(exc))
    if len(unread) == len(files):
        return none_written()
    return 1 if unread else 0


def _confirm(job: Any, plan: Any) -> bool:
    """"QE write N inputs for M structures? [Y/n]" (MAG-SPEC §11.2, in the code's grammar; Enter: yes)."""
    from mace.codes import schema
    from mace.magnetic import texts
    from mace.utils.piped_answers import read_answer, stop_if_out_of_step
    from mace.utils.ui import print as write
    text = texts.plural(texts.T33["confirm"].format(inputs=plan.inputs, n=len(plan.rows)))
    prompt = texts.for_code(job.code)["PROMPTS"]["prefix"] + text[0].lower() + text[1:]
    return schema._ask_gate(read_answer, write, stop_if_out_of_step, prompt, default_yes=True, nothing=True) == "y"


def _reader(job: Any, axes: Optional[Mapping[Path, Any]] = None):
    """The structure of a folder's file as a run of this job reads it (the run's own reader and dimensionality)."""
    def read(path):
        return _run_of(job, Path(path), None, (axes or {}).get(Path(path))).structure
    return read


def _run_of(job: Any, path: Path, out: Optional[Path], answered: Any = None):
    """A run of ``path`` set up as ``_Job.convert`` sets one up under ``--batch`` (no question); ``answered``: the
    file's answers in an interactive run, whose axes it takes (as ``_Job.convert``'s ``reuse``)."""
    from mace.codes import cli as codes_cli
    ns = job.ns
    source, detected, material, parent_options = codes_cli._source(path, job.code, job.backend, {},
                                                                    getattr(ns, "cif_setting", None))
    given_n = ns.dimensionality if ns.dimensionality is not None else job.saved.get("dimensionality")
    run = codes_cli._Run(job.backend, job.code, job.calc_type, job.method_class, path, source, detected, material,
                         parent_options)
    run.answers = {}
    run.out_dir = out
    run.given_n = given_n
    if answered is not None:
        _, n, calc, model = answered
        run.set_axes(n, calc, model)
        return run
    model = (getattr(ns, job.model_dest) or job.saved.get("method")) if job.model_dest else None
    run.set_axes(given_n, job.calc_type, model)
    return run


def asked_folder(files: Sequence[Any]) -> bool:
    """Whether the question is asked for a folder: any of its files is asked about (``asked``)."""
    from mace.magnetic import cli
    for f in files:
        try:
            st = cli.read_structure(f)
        except Exception:  # boundary: a file that cannot be read is the folder's to report, not the question's
            continue
        if asked(st, f):
            return True
    return False


# --- the question (MAG-SPEC §6.2) ----------------------------------------------------------------------------------

def asked(structure: Any, source: Any) -> bool:
    """Whether the question is asked about ``structure``: it holds an element that can carry a moment
    (``mace.magnetic.sites.asks``) and no moments of its own."""
    from mace.magnetic import cli, sites
    return bool(sites.asks(structure, cli._oxidation(source))) and not _own_moments(structure)


def ask(source: Any, code: str, structure: Any):
    """The question in Quantum ESPRESSO's grammar (``mace.magnetic.cli.ask``) on the run's own answers: a
    ``Request``, or None for "Not set". Each refused answer counts as the flow's own do (Rule B, S-71): with no
    terminal one keeps the run from writing (``stop_if_answers_refused`` before each file), three in a row stop it."""
    from mace.codes import cli as codes_cli
    from mace.magnetic import cli, texts
    from mace.utils import piped_answers
    wrong = {v for v in texts.WRONG.values() if isinstance(v, str)}
    state = {"prompt": "", "invalid": 0}

    def read(prompt):
        if prompt != state["prompt"]:
            state["prompt"], state["invalid"] = prompt, 0
        return piped_answers.read_answer(prompt)

    def write(line):
        codes_cli._say(codes_cli._escape(line))
        if line in wrong:
            state["invalid"] += 1
            expected = line[len("Enter "):].rstrip(".") if line.startswith("Enter ") else line
            piped_answers.stop_if_out_of_step(state["invalid"], state["prompt"], expected)
    return cli.ask(source, code, grammar="qe", read=read, write=write, structure=structure)


# --- --explain-defaults (MAG-SPEC §6.1) ---------------------------------------------------------------------------

#: the label of a request's value as ``--explain-defaults`` shows it: its own, else the default's
EXPLAIN = {"order": "  Magnetic order: {value} ({origin})", "cell": "  Search in: {value} ({origin})",
           "pick": "  Orderings: {value} ({origin})", "unset": "  Magnetic order: Not set ({what})",
           "moments": "  Starting moments: {moments}", "grayed": "  Magnetic order: - ({reason})"}
NOT_SET = "spin-polarized, no starting pattern"


def _own_moments(structure: Any) -> bool:
    """Whether the structure carries moments of its own (a magnetic CIF's): written from them, as the folder rule
    writes such a file, so neither asked about nor explained."""
    from mace.core.structure import MOMENT_KNOWN_MUB
    return any(abs(m) >= MOMENT_KNOWN_MUB for m in (getattr(structure, "magmoms", None) or ()))


def explain_lines(structure: Any, source: Any, req: Any, *, grayed: str = "") -> List[str]:
    """``--explain-defaults``' lines of Magnetic order: for a structure the question would be asked about (a
    magnetic site, ``sites.asks``) or with an order set; none otherwise. ``grayed``: the reason a code draws the row
    grayed (LAMMPS), its one line."""
    from mace.magnetic import cli, sites, specs, texts
    asked = sites.asks(structure, cli._oxidation(source)) and not _own_moments(structure)
    ordered = req is not None and not isinstance(req, str)
    if not asked and not ordered:
        return []
    if grayed:
        return [EXPLAIN["grayed"].format(reason=grayed)]
    if not ordered:
        table = sites.sites(structure, None, oxidation=cli._oxidation(source))
        parts = []
        for row in table.rows:
            name = row.label or row.element
            if row.magnetic:
                parts.append("%s %s μB (%s)" % (name, cli._number(row.moment), row.source))
            elif name not in [p.split(" ")[0] for p in parts]:
                parts.append("%s not magnetic" % name)
        return [EXPLAIN["unset"].format(what=NOT_SET), EXPLAIN["moments"].format(moments="; ".join(parts))]
    order = specs.field("magnetic.order")
    label = dict(zip(order.choices, order.choice_labels)).get(req.order, req.order)
    out = [EXPLAIN["order"].format(value=label, origin="user")]
    if req.order in ("antiferromagnetic", "ferrimagnetic"):
        cell = specs.field("magnetic.cell")
        where = texts.cli_text(dict(zip(cell.choices, cell.choice_labels)).get(req.cell, req.cell).rstrip("…"))
        out.append(EXPLAIN["cell"].format(value=where, origin="default" if req.cell == "this" else "user"))
        if req.pick is not None:
            value = req.pick if isinstance(req.pick, str) else ", ".join(str(p) for p in req.pick)
            out.append(EXPLAIN["pick"].format(value=value, origin="user: --magnetic-pick"))
    return out


# --- a follow-up stays a run of its ordering (MAG-SPEC §5.3, C2M-25) ---------------------------------------------

def carry(run: Any, typed: Mapping[str, Any], paths: Sequence[Any], magnetic: Any = None,
          parent_input: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    """The pointer of a follow-up written from a finished run whose input a study lists: ``study.carry`` of the
    parent's input into the folder of the new input, naming the new input, with the state the parent's run stored
    as reached (None when it stored none). Not made when the follow-up changes the pattern (Nonmagnetic or Custom
    set on it, Spin polarized off) or gives its own starting moments."""
    if magnetic is not None and not isinstance(magnetic, str) and magnetic.order in NOT_CARRIED:
        return None
    if typed.get("spin.polarized") is False or any(k in typed for k in OTHER_MOMENTS if k != "spin.polarized"):
        return None
    if parent_input is None:
        return None
    suffix = Path(parent_input).suffix
    main = [Path(p) for p in paths if str(p).endswith(suffix)]
    if not main:
        return None
    from mace.magnetic import study
    return study.carry(parent_input, main[0].parent, inputs=[main[0].name], reached=stored_reached(run.path))


def stored_reached(output: Any) -> Optional[List[int]]:
    """The reached signs the parent's run stored (``magnetic_order_details["reached"]`` in the nearest materials.db
    beside or above its output), else None."""
    import sqlite3
    try:
        from mace.database.arrays import find_db
        from mace.utils import db_build
        db = find_db(output)
        conn = db_build.open_ro(db) if db is not None else None
        if conn is None:
            return None
        try:
            calc = db_build.calc_for_output(conn, Path(output), db.parent)
            if calc is None:
                return None
            row = conn.execute("SELECT property_value_text FROM property_blobs WHERE calc_id = ? AND "
                               "property_name = 'magnetic_order_details'", (calc,)).fetchone()
        finally:
            conn.close()
        reached = json.loads(row[0]).get("reached") if row and row[0] else None
        return list(reached) if isinstance(reached, list) else None
    except (sqlite3.Error, OSError, ValueError, AttributeError):
        return None
