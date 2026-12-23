"""Magnetic order in CRYSTAL's ``mace convert`` (MAG-SPEC §5.1, §6.1, §6.2, §11.2).

The deck writer is not touched: an ordering is the existing conversion of its magnetic CIF (``process_cifs`` on the
ordering's folder, which holds that one ``.mcif``: the ``.mcif`` route sets the symmetry and writes ATOMSPIN), and
``NM`` is the source CIF with Spin polarized off, in ``NM/``. Every Note the route prints stays as it is.

- ``refusal``: the conflict check of the typed flags and the options (``mace.magnetic.cli.conflicts``) in CRYSTAL's
  terms: ``--atomspin`` is Starting spins, ``is_spin_polarized`` False in the options is spin turned off.
- ``question``: the hook ``main`` hands to the interactive questions (``d12_interactive``): the question of §6.2 for
  the structure, or once for a folder, when ``mace.magnetic.sites.asks`` is not empty; "Not set" keeps nothing.
- ``convert``: one structure through ``mace.magnetic.cli.expand``; ``convert_folder``: a folder through
  ``plan_folder`` and ``expand_folder``. ``run_one`` and ``run_plain`` are the writers those call.
- ``electrons``: the electron count of the cell CRYSTAL is given (T-24).
- ``carry``: a follow-up of a deck a study lists stays a run of its ordering (``mace.magnetic.study.carry``).
- ``spin_lock``: an ordering with a net moment whose starting moments are all explicit (yours or a magnetic CIF's)
  keeps its net spin for its first SCF cycles (SPINLOCK); ``run_one`` hands it the ordering and prints the Note.

Standard library at import; the converter and the rest of ``mace.magnetic`` inside the functions.
"""
from __future__ import annotations

import argparse
import math
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

__all__ = ["files", "refusal", "request", "question", "summary_line", "convert", "convert_folder", "run_one",
           "run_plain", "electrons", "carry", "width", "spin_lock", "nearest_spin", "opt_child"]

CODE = "crystal"


def width() -> int:
    """The terminal's columns (80 under a pipe): the table and the folder summary are drawn to fit them."""
    return max(shutil.get_terminal_size((80, 24)).columns, 40)


def _namespace(args: Any, options: Optional[Mapping[str, Any]]) -> argparse.Namespace:
    """The typed magnetic flags with CRYSTAL's other source of starting moments (``--atomspin``) and the spin
    setting: spin off when the options turn it off (CRYSTAL's parser has no spin flag)."""
    given = argparse.Namespace(**{k: v for k, v in vars(args).items() if k.startswith("magnetic_")})
    given.atomspin = getattr(args, "atomspin", None)
    off = options is not None and options.get("is_spin_polarized", options.get("spin_polarized")) is False
    given.spin_polarized = False if off else None
    return given


def refusal(args: Any, options: Optional[Mapping[str, Any]] = None) -> Optional[str]:
    """The refusal of the typed flags with the options (T-15, T-15b, T-15c, a flag without an order), or None."""
    from mace.magnetic import cli
    return cli.conflicts(_namespace(args, options), CODE, _saved(options))


def _saved(options: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    return {k: v for k, v in (options or {}).items() if str(k).startswith("magnetic_")}


def request(args: Any, options: Optional[Mapping[str, Any]] = None):
    """``"not-set"``, ``"ask"``, a ``Request`` or None from the typed flags over the options' magnetic keys; a value
    that names no order, moment or pick is refused (``mace convert: <sentence>``, exit status 2)."""
    from mace.magnetic import cli
    try:
        return cli.request_from(args, _saved(options))
    except ValueError as exc:       # mace.magnetic.study.Refused
        from mace.utils import ui
        ui.err("mace convert: %s" % exc)
        raise SystemExit(2)


def files(cif_dir: str) -> List[Path]:
    """The CIF and magnetic CIF files of a folder, as ``process_cifs`` finds them."""
    import glob
    found = glob.glob(os.path.join(cif_dir, "*.cif")) + glob.glob(os.path.join(cif_dir, "*.mcif"))
    return sorted(Path(p) for p in found)


def _own_moments(structure: Any) -> bool:
    from mace.core.structure import MOMENT_KNOWN_MUB
    return any(abs(m) >= MOMENT_KNOWN_MUB for m in (getattr(structure, "magmoms", None) or ()))


def _asked(path: Path, always: bool = False) -> bool:
    """Whether the question is asked about one file: an element that can carry a moment and no moments of its own
    (``always``: ``--magnetic-order ask``, every readable file without moments of its own)."""
    from mace.magnetic import cli, sites
    try:
        st = cli.read_structure(path)
    except Exception:  # boundary: a file that cannot be read is the conversion's to report, not the question's
        return False
    return not _own_moments(st) and (always or bool(sites.asks(st, cli._oxidation(path))))


def question(cif_dir: str, state: Dict[str, Any], *, always: bool = False, kind: Optional[str] = None) -> Callable:
    """The hook of the interactive questions: when called, it asks Magnetic order (MAG-SPEC §6.2) for the one
    structure of ``cif_dir``, or once for its files, when one of them is asked about; the answer is kept in
    ``state["request"]`` (None: Not set) and ``state["asked"]`` is True. A refused piped answer is kept as refused
    (Rule B, S-71: the run then writes nothing and ends with status 2); asked once per run. ``kind``: the typed
    dimensionality; ``options`` of the hook: the answers so far, which may hold another. The orderings listed are those
    of the structure ``convert`` writes from."""
    def hook(options=None):
        if state.get("asked"):
            return
        state["asked"] = True
        found = files(cif_dir)
        hit = [f for f in found if _asked(f, always)]
        if not hit:
            return
        from mace.codes.crystal.d12 import menu_nav
        from mace.magnetic import cli, texts
        wrong = {v for v in texts.WRONG.values() if isinstance(v, str)}
        seen = {"prompt": "", "invalid": 0}

        def read(prompt):
            if prompt != seen["prompt"]:
                seen["prompt"], seen["invalid"] = prompt, 0
            return input(prompt)

        def write(line):
            print(line)
            if line in wrong:
                seen["invalid"] += 1
                expected = line[len("Enter "):].rstrip(".") if line.startswith("Enter ") else line
                menu_nav.stop_if_out_of_step(seen["invalid"], seen["prompt"], expected)
        source: Any = [str(f) for f in found] if len(found) > 1 else str(found[0])
        typed = (options or {}).get("dimensionality") or kind
        state["request"] = cli.ask(source, CODE, grammar=CODE, read=read, write=write, width=width(),
                                   reader=lambda f: cli.searched_structure(f, typed))
    return hook


def summary_line(req: Any) -> Optional[str]:
    """The defaults screen's line of an order set ("Magnetic order: Antiferromagnetic, AFM-2"), else None."""
    if req is None or isinstance(req, str):
        return None
    from mace.magnetic import texts
    label = texts.ORDER_LABELS.get(req.order, req.order)
    pick = req.pick
    if isinstance(pick, str):
        pick = "first %s" % pick.split(":", 1)[1] if pick.startswith("first:") else pick
    elif pick:
        pick = ", ".join(str(p) for p in pick)
    return "Magnetic order: %s%s" % (label, ", %s" % pick if pick else "")


def electrons(path: Any, charge: Any = 0) -> int:
    """The electron count of the cell CRYSTAL is given for the CIF at ``path`` (its primitive cell, as CRYSTAL
    builds it from the space group), less the net charge."""
    from mace.codes import cli as codes_cli
    atoms = codes_cli._read_cif(Path(path))
    numbers = [int(z) for z in atoms.numbers]
    try:
        import spglib
        found = spglib.find_primitive((atoms.cell[:], atoms.get_scaled_positions(), numbers), symprec=1e-5)
        if found is not None:
            numbers = [int(z) for z in found[2]]
    except Exception:  # boundary: without spglib, or a cell it cannot reduce: the cell as given
        pass
    return int(sum(numbers) - float(charge or 0))


def _kind(path: Path, options: Mapping[str, Any]) -> str:
    """The structure's kind as the conversion takes it: the options', else the one its vacuum shows."""
    if options.get("dimensionality"):
        return str(options["dimensionality"])
    from mace.codes.crystal.d12.NewCifToD12 import detected_kind
    return detected_kind(str(path), options.get("cif_setting"))[0]


def _structure(path: Path, kind: str):
    """``path`` read as the conversion reads it, with the periodicity of its kind (T-13 below 3D). The file's own
    vacuum says which of its vectors are periodic; ``Structure`` turns the cell so that they are a and b (a chain's: a),
    the vectors CRYSTAL's SLAB and POLYMER take as periodic. A kind the vacuum does not show: a and b, or a."""
    from mace.magnetic import cli
    return cli.searched_structure(path, kind)


def _turned(structure: Any) -> bool:
    """Whether ``_structure`` turned the file's cell."""
    return any(key == "frame_rotation" for key, _ in structure.provenance)


def _turn_note(path: Path, kind: str, structure: Any) -> Optional[str]:
    """The conversion's own line about a cell turned for its deck, else None."""
    if not _turned(structure):
        return None
    from mace.codes.crystal.d12.NewCifToD12 import _KIND_WORDS, _TURN_WORDS
    kind = str(kind).upper()
    return "Note: %s: %s (every distance kept) for its %s deck." % (path.name, _TURN_WORDS[kind], _KIND_WORDS[kind])


def _one_file(path: Path, options: Mapping[str, Any], out: Path, interactive: bool) -> List[Path]:
    """``process_cifs`` on a folder of its own holding ``path`` alone (the temporary folder), into ``out``: the
    decks written."""
    from mace.codes.crystal.d12 import menu_nav
    from mace.codes.crystal.d12.NewCifToD12 import process_cifs
    stage = Path(tempfile.mkdtemp(prefix="mace-magnetic-"))
    try:
        shutil.copyfile(path, stage / path.name)
        before = len(menu_nav.WROTE)
        process_cifs(str(stage), dict(options), str(out), interactive=interactive)
        return [Path(p) for p in menu_nav.WROTE[before:]]
    finally:
        shutil.rmtree(stage, ignore_errors=True)


def nearest_spin(x: float, electrons: int) -> int:
    """The integer of the parity of ``electrons`` nearest to ``x`` (CRYSTAL refuses a SPINLOCK of the other
    parity); a tie goes away from zero, toward the larger moment."""
    par = int(electrons) % 2
    k = (float(x) - par) / 2.0
    low = math.floor(k)
    frac = k - low
    if abs(frac - 0.5) < 1e-9:
        k = low + 1 if k > 0 else low
    else:
        k = low + 1 if frac > 0.5 else low
    return int(2 * k + par)


def _detail(atoms, ratio: float) -> str:
    """"Cr 3 μB x 2": each magnetic element and starting moment with its count in the written cell."""
    from mace.magnetic import sites
    counts: Dict[Any, int] = {}
    for z, m in zip(atoms.numbers, atoms.get_initial_magnetic_moments()):
        if abs(m) >= 0.01:
            key = (sites.symbol(int(z)), round(float(m), 2))
            counts[key] = counts.get(key, 0) + 1
    return ", ".join("%s %g μB x %d" % (el, m, round(n * ratio)) for (el, m), n in counts.items())


def spin_lock(cif_file: str, spin: Any, options: Mapping[str, Any], lock: Dict[str, Any]) -> Dict[str, Any]:
    """The deck options of an ordering ``run_one`` marked for a lock (``lock``: its net moment and sites, the
    cycles, whether you set them): SPINLOCK n for the written cell (``spin.atomspin`` holds its magnetic atoms),
    n the net of the starting moments per magnetic site times those atoms, at the parity of the cell's electrons.
    Not with spin off, SMEAR or a geometry optimization unless you set the cycles. What was decided goes to
    ``lock["result"]``; the private key is never written on."""
    from mace.codes import cli as codes_cli
    out = {k: v for k, v in options.items() if k != "_magnetic_lock"}
    asked = lock.get("asked", False)
    reason = None
    if not out.get("is_spin_polarized", True):
        reason = "spin off"
    elif out.get("use_smearing") and not asked:
        reason = "smear"
    elif out.get("calculation_type") == "OPT" and not asked:
        reason = "opt"
    if reason is None:
        atoms = codes_cli._read_cif(Path(cif_file))
        magnetic = sum(1 for m in atoms.get_initial_magnetic_moments() if abs(m) >= 0.01)
        n_atoms = len(spin.atomspin)
        if not magnetic or not n_atoms or not lock.get("sites"):
            reason = "net 0"
        else:
            ratio = n_atoms / magnetic
            electrons = int(round(sum(int(z) for z in atoms.numbers) * ratio - float(out.get("net_charge") or 0)))
            x = float(lock["net"]) / int(lock["sites"]) * n_atoms
            n = nearest_spin(x, electrons)
            if n == 0:
                reason = "net 0"
            else:
                lock["result"] = {"nspin": n, "cycles": int(lock["cycles"]), "x": x, "electrons": electrons,
                                  "detail": _detail(atoms, ratio)}
                return dict(out, spinlock=n, spinlock_cycles=int(lock["cycles"]))
    lock["result"] = {"reason": reason}
    return out


def _lock_plan(entry: Mapping[str, Any], options: Mapping[str, Any]):
    """(the private options key for ``spin_lock``, None), or (None, why no lock): the study's ordering with a net
    moment, every magnetic site's starting moment explicit, no SPINLOCK of yours, cycles not 0."""
    from mace.magnetic import specs
    basis = entry.get("_basis") or {}
    if entry.get("class") == "nonmagnetic":
        return None, "spin off"
    if float(options.get("spinlock") or 0) != 0.0:
        return None, "user spinlock"
    cycles = basis.get("cycles")
    if cycles is not None and int(cycles) == 0:
        return None, "lock off"
    if abs(float(entry.get("net_mub") or 0.0)) < 1e-6:
        return None, "net 0"
    if not basis.get("explicit"):
        return None, "%s moments" % basis.get("from", "table")
    return {"net": float(entry["net_mub"]), "sites": len(entry.get("signs") or ()), "asked": cycles is not None,
            "cycles": int(cycles) if cycles is not None else specs.LOCK_CYCLES}, None


def _lock_note(entry: Mapping[str, Any], reason: str, basis: Mapping[str, Any]) -> Optional[str]:
    from mace.magnetic import texts
    form = texts.NO_LOCK.get(reason.split()[0])
    if form is None:
        return None
    return form.format(id=entry["id"], ions=basis.get("ions", ""), El=basis.get("first", "El"),
                       **{"class": entry.get("class", "")})


def _lock_record(entry: Mapping[str, Any], options: Mapping[str, Any], reason: Optional[str],
                 result: Optional[Mapping[str, Any]]) -> Optional[Dict[str, Any]]:
    """The study file's ``lock`` of the ordering: the lock written (``source`` rule or yours); None when none is
    written, so the study file of an ordering without a lock is the one written before (its reason is the Note)."""
    if result is not None and "nspin" in result:
        source = "yours" if (entry.get("_basis") or {}).get("cycles") is not None else "rule"
        return {"lock": {"nspin": result["nspin"], "cycles": result["cycles"], "source": source,
                         "x": round(result["x"], 6)}}
    if reason == "user spinlock":
        from mace.codes.crystal.d12.d12_writer import DEFAULT_SPINLOCK_CYCLES
        return {"lock": {"nspin": int(float(options["spinlock"])), "source": "yours",
                         "cycles": int(options.get("spinlock_cycles") or DEFAULT_SPINLOCK_CYCLES)}}
    return None


def run_one(source: Path, options: Mapping[str, Any], *, interactive: bool, kind: str, say: Callable = print):
    """The writer of one ordering (``mace.magnetic.cli.expand``'s ``run_one``): the ordering's ``.mcif`` converted
    in its own folder by the existing route, in the source's kind; ``NM`` (no ``.mcif``): the source CIF with Spin
    polarized off, into ``NM/``, with T-24 when the cell's electron count is odd. An ordering with a net moment
    and explicit starting moments holds its net spin (``spin_lock``); the Note says what was written or why not,
    and ``entry["_lock"]`` what the study file records. Returns the decks written."""
    from mace.codes.crystal.d12 import menu_nav
    from mace.codes.crystal.d12.NewCifToD12 import process_cifs
    opts = dict(options, dimensionality=kind)

    def one(mcif, folder, entry):
        folder = Path(folder)
        if mcif is None:
            off = dict(opts, is_spin_polarized=False, spin_polarized=False)
            n = electrons(source, options.get("net_charge"))
            if n % 2:
                from mace.magnetic import texts
                say("Note: " + texts.T24.format(n=n))
            return _one_file(Path(source), off, folder, interactive)
        plan, reason = _lock_plan(entry, opts)
        given = dict(opts, _magnetic_lock=plan) if plan else dict(opts)
        before = len(menu_nav.WROTE)
        process_cifs(str(folder), given, str(folder), interactive=interactive)
        wrote = [Path(p) for p in menu_nav.WROTE[before:]]
        result = (plan or {}).get("result")
        if result is not None and "reason" in result:
            reason = result["reason"]
        _say_lock(entry, reason, result, say)
        if isinstance(entry, dict):
            entry["_lock"] = _lock_record(entry, opts, reason, result)
        return wrote
    return one


def _say_lock(entry: Mapping[str, Any], reason: Optional[str], result: Optional[Mapping[str, Any]],
              say: Callable) -> None:
    from mace.magnetic import texts
    if result is not None and "nspin" in result:
        n, x = result["nspin"], result["x"]
        rounded = "" if abs(x - n) < 1e-6 else texts.LOCK_ROUNDED.format(x=round(x, 3), n=n, N=result["electrons"])
        form = texts.LOCK_NOTE if result["cycles"] > 0 else texts.LOCK_NOTE_ENERGY
        say(form.format(id=entry["id"], n=n, c=result["cycles"], detail=result["detail"], rounded=rounded))
        return
    note = _lock_note(entry, reason or "", entry.get("_basis") or {})
    if note:
        say(note)


def run_plain(options: Mapping[str, Any], out: Path, *, interactive: bool):
    """The writer of a folder's file written as usual (no magnetic site, or its own moments): the conversion of
    that file alone, as a run without the rule converts it."""
    def plain(path):
        return _one_file(Path(path), options, Path(out), interactive)
    return plain


def _skipping(lines: Sequence[str], say: Callable):
    """``say`` that leaves out ``lines`` once, in their order (the table the question already printed)."""
    pending = list(lines)

    def write(line):
        if pending and line == pending[0]:
            pending.pop(0)
            return
        say(line)
    return write


def convert(path: Path, req: Any, options: Mapping[str, Any], out: Path, *, interactive: bool, list_only: bool,
            asked: bool = False, say: Callable = print, unread: Optional[list] = None) -> Dict[str, Any]:
    """One structure with an order set: the table, the study and one deck per picked ordering
    (``mace.magnetic.cli.expand``); ``list_only`` prints the table and writes nothing. Nonmagnetic on a structure
    without a magnetic site: ``plain`` (the caller writes its deck as it always did, spin off). ``asked``: the
    order came from the question, which printed the table already. Raises ``study.Refused``, ``study.PickNeeded``. A
    file that cannot be read is said (``_say_unread``) and added to ``unread``; without that list its error is
    raised."""
    from mace.magnetic import cli, study
    path = Path(path)
    kind = _kind(path, options)
    try:
        st = _structure(path, kind)
    except Exception as exc:  # boundary: with ``unread``, a file the reader fails on is that file's error
        if unread is None:
            raise
        from mace.codes.cli import UNREADABLE
        unread.append((path, str(exc) or UNREADABLE))
        _say_unread(unread)
        return {"study": None, "written": [], "plain": False}
    note = _turn_note(path, kind, st)
    if note and req.order != "nonmagnetic":         # the source file's conversion says it itself
        say(note)
    cols = width()
    write = say
    if asked and req.order in ("antiferromagnetic", "ferrimagnetic"):
        write = _skipping(cli.table_lines(study.plan(st, req, code=CODE, source=path), cols), say)
    return cli.expand(st, req, code=CODE, target=Path(out), name=path.stem,
                      run_one=run_one(path, options, interactive=interactive, kind=kind, say=say), write=write,
                      list_only=list_only, source=path, width=cols)


def _say_unread(unread: Sequence[Any]) -> None:
    """Each (path, reason) of a file that cannot be read, in the words of a run without an order."""
    from mace.utils import ui
    for path, reason in unread:
        ui.err("Error processing %s: %s" % (path, reason))


def _confirm(plan: Any) -> bool:
    """"Write N inputs for M structures? [Y/n]" (MAG-SPEC §11.2; Enter: yes), counted as the run's answers."""
    from mace.codes.crystal.d12 import menu_nav
    from mace.magnetic import texts
    prompt = texts.plural(texts.T33["confirm"].format(inputs=plan.inputs, n=len(plan.rows)))
    invalid = 0
    while True:
        a = input(prompt).strip().lower()
        if a in ("", "y", "yes"):
            return True
        if a in ("n", "no"):
            return False
        invalid += 1
        print(texts.WRONG["yes_no"])
        menu_nav.stop_if_out_of_step(invalid, prompt, "y or n")


def convert_folder(files: Sequence[Path], req: Any, options: Mapping[str, Any], out: Path, *, interactive: bool,
                   list_only: bool, say: Callable = print, unread: Optional[list] = None) -> Any:
    """``--cif-dir`` with several files and an order set (MAG-SPEC §11.2): every file planned under the one rule
    before anything is written, the summary, then each file: its orderings through ``run_one``, a file without a
    magnetic site or with its own moments as usual (``run_plain``). An interactive run asks "Write N inputs for M
    structures?" after the summary (no: nothing is written). Returns the written lists, or None when the answer
    was no. A file that cannot be read, or is refused while its decks are written, is said and left out; ``unread``
    gets it as (path, reason). Raises
    ``cli.FolderPickNeeded``, ``study.Refused``."""
    from mace.codes.crystal.d12 import menu_nav
    from mace.codes.crystal.d12.NewCifToD12 import NoneWritten, content_mark
    from mace.magnetic import cli, study
    marks = {Path(f): content_mark(f) for f in files}
    kinds = {Path(f): _kind(Path(f), options) for f in files}
    unread = [] if unread is None else unread
    plan = cli.plan_folder([Path(f) for f in files], req, code=CODE,
                           read=lambda p: _structure(Path(p), kinds[Path(p)]), unread=unread)
    _say_unread(unread)
    if not plan.rows:
        return []
    for note in plan.notes:
        say("Note: " + note)
    for r in plan.rows:
        note = _turn_note(r.path, kinds[r.path], r.study.structure) if r.study is not None else None
        if note and req.order != "nonmagnetic":
            say(note)

    def one(mcif, folder, entry):
        src = Path(entry["_source"])
        return some(run_one(src, options, interactive=interactive, kind=kinds[src], say=say)(mcif, folder, entry))

    def some(decks):                    # the converter said why it wrote none: that file's error, not the folder's
        if not decks:
            raise NoneWritten()
        return decks

    def plain(path):
        return some(run_plain(options, out, interactive=interactive)(path))

    def failed(path, exc):
        unread.append((path, cli.reason(exc)))
        if not isinstance(exc, NoneWritten):
            _say_unread(unread[-1:])
    cols = width()
    write = say
    if interactive and not list_only:
        cli.expand_folder(plan, target=Path(out), run_one=one, run_plain=plain, write=say, list_only=True,
                          width=cols)
        menu_nav.stop_if_answers_refused()          # Rule B (S-71): a refused piped answer writes nothing
        if not _confirm(plan):
            return None
        for f, mark in marks.items():       # the plan was made from the files as they were
            if content_mark(f) != mark:
                raise study.Refused("%s changed while the question was open: nothing is written. Run mace convert "
                                    "again." % f.name)
        write = _skipping(cli.folder_lines(plan, cols), say)
    return cli.expand_folder(plan, target=Path(out), run_one=one, run_plain=plain, write=write,
                             list_only=list_only, width=cols, failed=failed)


def carry(parent_deck: Any, new_deck: Any, parent_output: Any = None) -> Optional[Dict[str, Any]]:
    """A follow-up deck written from a run whose deck a study lists, with the parent's ATOMSPIN carried: the
    pointer beside the new deck naming the parent's ordering (``study.carry``), with the reached state the
    parent's run stored, when it stored one (``mace.magnetic.qe.stored_reached`` reads materials.db for any
    code)."""
    from mace.magnetic import study
    from mace.magnetic.qe import stored_reached
    new = Path(os.path.abspath(new_deck))             # study.find reads the folders around a path as given
    reached = stored_reached(os.path.abspath(parent_output)) if parent_output else None
    return study.carry(Path(os.path.abspath(parent_deck)), new.parent, inputs=[new.name], reached=reached)


def opt_child(parent_deck: Any, options: Mapping[str, Any]) -> Mapping[str, Any]:
    """The options of a geometry optimization written from ``parent_deck``: without the parent's SPINLOCK when a
    magnetic study wrote that lock by its rule (the study file's ``lock``, ``source`` rule), with the Note; every
    other parent's lock, and yours, is kept as before: ``options`` itself is returned, also when anything about
    the study cannot be read."""
    try:
        if not options.get("spinlock"):
            return options
        from mace.magnetic import study, texts
        found = study.find(os.path.abspath(str(parent_deck)))
        if not found:
            return options
        data, o = found
        entry = next((e for e in data.get("orderings", []) if e.get("id") == o.get("id")), None) or {}
        lock = entry.get("lock") or {}
        if lock.get("source") != "rule" or int(float(options["spinlock"])) != lock.get("nspin"):
            return options
        note = texts.LOCK_OPT_CHILD.format(n=lock["nspin"], c=options.get("spinlock_cycles", lock.get("cycles")))
    except Exception:  # boundary: a study that cannot be read leaves the follow-up as it was
        return options
    from mace.utils import ui
    ui.info(note)
    return dict(options, spinlock=0, spinlock_explicit=False)
