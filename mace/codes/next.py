"""``mace next <run>``: the next calculation from a finished run of any registered code (decision 40; decision 43).

``offers(run)`` lists what each visible code can run after the run: the parent's own code from ``base.offer`` (with
``OfferContext(parent_code=..., structure=...)``), every other code from ``codes.handoff.check_handoff``, each row
grayed with its reason where it cannot. ``main(argv)`` is the command: it defaults to the parent's code and that code's
first offered calculation, and writes the input by one route per case:

- the parent's code, not CRYSTAL: ``cli.convert_main`` with the run as the source (``mace convert --code <code> <run>``
  byte for byte);
- a CRYSTAL run followed in CRYSTAL: handed to ``mace opt2d12 --out-file <run>`` or ``mace opt2d3 --input <run>``, the
  arguments passed through, so CRYSTAL's prompts are its own;
- another code: the cross-code follow-up, the verdict of ``check_handoff`` written by the child's backend (a QE or
  LAMMPS input through ``cli.convert_main``, a CRYSTAL deck through its ``write_input``, the cif2d12 route).

The cross-code read is here too (``foreign_read``, ``foreign_values``, ``record_handoff``): ``cli.follow_up_values``
and ``cli.with_values`` call it for another code's run, so ``mace convert --code``, GUI Setup and the MCP setup tools
take the follow-up ``mace next`` writes. The answers a verdict cannot give alone use the workflow's handoff flags
(``--frame``, ``--freq-geometry``, ``--md-supercell``, ``--handoff-dispersion-drop``, ``--lammps-supercell-from``).

Every import is lazy: nothing here runs at ``mace`` startup.
"""
import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

# --- texts (provisional) --------------------------------------------------------------------------------------------
NOT_A_RUN = ("mace next reads a finished run of a registered code (a CRYSTAL .out, a Quantum ESPRESSO .pwo, a LAMMPS "
             "log): {name} is not one")
#: a compressed output (the example suite ships its Quantum ESPRESSO outputs as .pwo.xz); {path} as typed
COMPRESSED = "mace next: {path} is compressed. Unpack it first: xz -d {path}"
NO_FILE = "{name} does not exist"
NOT_OFFERED = "{label} cannot run {kind} after {name}: {reason}"
NOT_A_KIND = "{label} runs {kinds}, not {kind}"
NOTHING_OFFERED = "{label} can run nothing after {name}: {reason}"
#: a CRYSTAL kind neither CRYSTAL follow-up script writes (TAU runs through ``mace tau``)
NO_CRYSTAL_ROUTE = "mace next hands CRYSTAL runs to mace opt2d12 and mace opt2d3, and neither writes {kind}"
FREQ_FIRST = ("{note}: write it with mace next --code {code} --calc-type OPT {run}, then run mace next on that OPT's "
              "output (or give --freq-geometry direct to run FREQ on this geometry)")
ASK_DEFAULT = "{flag} not given: {value} (the default)"
MD_SUPERCELL_FLAG = " (give {flag} use to run on it)"
BANNER_HEAD = "{child} from the {parent} run {name} (a cross-code follow-up):"
NOT_CARRIED = "not carried: {items}"
LIST_HEAD = "Next calculations after {name} ({label} run):"
#: the group of a kind another code's run cannot reach, beside its own reason (a row's ``group``; ``--list`` prints
#: one line per group): a kind that reads the child code's own SCF run, and a kind CRYSTAL writes only after one of
#: its own runs
GROUP_AFTER_SP = "After an SP in {child}"
GROUP_FROM_RUN = "From a finished {child} run only"
PARENT_TAG = " (the parent's code)"
HANDED = "Handing {name} to mace {command}"
#: the converter's symmetry options of a CRYSTAL deck from another code's run (R456-A-4): (flag, key, type or the
#: choices, metavar); --freq-rod-group is also mace opt2d12's own flag, handed to it after a CRYSTAL run
SYMMETRY_FLAGS = (("--low-dim-symmetry", "low_dim_symmetry", ("auto", "none"), None),
                  ("--point-group", "point_group", int, "N"),
                  ("--rod-group", "rod_group", int, "N"),
                  ("--layer-group", "layer_group", int, "N"),
                  ("--symmetry-tolerance", "symmetry_tolerance", float, "ANGSTROM"),
                  ("--freq-rod-group", "freq_rod_group", ("none", "keep"), None))
SYMMETRY_GROUP = ("The symmetry of a CRYSTAL deck from a Quantum ESPRESSO or LAMMPS run",
                  "the converter's options; --options-file FILE, mace convert's options with these six keys among "
                  "them, is read too; a flag wins over the file")
SYMMETRY_ELSEWHERE = ("{flags}: the symmetry of a CRYSTAL deck written from another code's run (mace next --code "
                      "crystal after a Quantum ESPRESSO or LAMMPS run), not of {what}")
OPTIONS_FILE_KEYS = "--options-file {name} names {keys}, which this route does not read (it reads: {allowed})"
OPTIONS_FILE_BAD = "--options-file {name}: {why}"
#: a CRYSTAL deck from another code's run: its settings come from one file (F456-173, decision 5)
SETTINGS_FILES = ("--options-file", "--config-file")
TWO_SETTINGS_FILES = ("--options-file and --config-file both set this deck's settings: give one (mace convert's "
                      "options, or an opt2d12 configuration)")
NOT_READ_HERE = ("a CRYSTAL deck from a {parent} run reads no {words}: set its settings in --options-file FILE "
                 "(mace convert's options) or --config-file FILE (an opt2d12 configuration)")

#: the calculation types of CRYSTAL's follow-up scripts (their ``--calc-type`` choices: ``CRYSTALOptToD12.py`` and
#: ``CRYSTALOptToD3.py``; ``tests/test_cli_next.py`` pins them to the parsers)
OPT2D12_KINDS = ("SP", "OPT", "FREQ", "ELASTIC", "EOS", "QHA", "CPHF", "PHONOPY")
OPT2D3_KINDS = ("BAND", "DOSS", "TRANSPORT", "CHARGE", "POTENTIAL", "CHARGE+POTENTIAL", "ORBITALS", "COOP", "XFAC", "SPOLBP")

#: the handoff flags (the spellings of ``mace workflow --spec``, ``run_mace.py``): (flag, answer key, help)
HANDOFF_FLAGS = (
    ("--frame", "frame", "the frame of an MD run the next calculation starts from (representative, last, a frame "
                         "number N, sample:K takes the first sampled frame; default representative)"),
    ("--freq-geometry", "freq_geometry", "a FREQ after another code or an MD run reoptimizes first, or runs on that "
                                         "geometry as it is (default reoptimize)"),
    ("--md-supercell", "md_supercell", "after a LAMMPS run whose frame is a supercell, run on that frame, or stop "
                                       "(default stop)"),
    ("--handoff-dispersion-drop", "dispersion_drop", "between two codes, drop a D3 correction the next code has no "
                                                     "parameters for, or refuse (default drop)"),
)
#: ``mace next``'s LAMMPS supercell answer, passed to the child code's ``--<code>-supercell-from`` (LK37)
SUPERCELL_FLAG = ("--lammps-supercell-from", "lammps_supercell")
#: a verdict's ask id -> the flag that answers it
ASK_FLAGS = {"freq_geometry": "--freq-geometry", "md_supercell": "--md-supercell",
             "lammps_supercell": "--lammps-supercell-from"}


def _choices(key: str) -> Tuple[str, ...]:
    from mace.codes.handoff import HANDOFF_ANSWERS
    return tuple(HANDOFF_ANSWERS[key])


def _frame_type(text: str) -> str:
    from mace.core.trajectory import parse_frame_rule
    try:
        parse_frame_rule(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc))
    return text.strip()


def add_handoff_arguments(group: Any) -> None:
    """The handoff flags on ``group`` (``mace next``, ``mace convert --code``): one vocabulary with the workflow's."""
    for flag, key, text in HANDOFF_FLAGS:
        if key == "frame":
            group.add_argument(flag, dest="handoff_frame", type=_frame_type, metavar="RULE", default=None, help=text)
        else:
            group.add_argument(flag, dest="handoff_" + key, choices=_choices(key), default=None, help=text)


def handoff_answers(ns: Any) -> Dict[str, str]:
    """The handoff answers given on the command line ({key: value}, unset keys left out)."""
    out = {}
    for _, key, _ in HANDOFF_FLAGS:
        value = getattr(ns, "handoff_" + key, None)
        if value is not None:
            out[key] = value
    return out


def handoff_argv(answers: Mapping[str, str]) -> List[str]:
    out: List[str] = []
    for flag, key, _ in HANDOFF_FLAGS:
        if answers.get(key) is not None:
            out += [flag, str(answers[key])]
    return out


# --- the cross-code read (``cli.follow_up_values`` / ``cli.with_values`` for another code's run) ----------------------

def _material(path: Path) -> str:
    """The run's material: its run record's ``material_id`` (QE, LAMMPS), else the id MACE gives its file (CRYSTAL)."""
    import json
    try:
        record = json.loads(path.with_suffix(".mace.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        record = None
    if isinstance(record, Mapping) and isinstance(record.get("material_id"), str) and record["material_id"]:
        return record["material_id"]
    from mace.core.identity import material_id_from_file
    return material_id_from_file(str(path))


def foreign_read(path: Path, parent_backend: Any, child_label: str, answers: Optional[Mapping[str, str]] = None):
    """The ``FollowUp`` of another code's run ``path`` read for a child of ``child_label``'s code (``selection`` None):
    the parent's state (``classify``), its structure (``handoff.parent_structure``, the MD frame of
    ``answers["frame"]``, by default the representative one), its material, ``parent_options`` ``{}`` (a run, not a
    CIF) and ``handoff`` (the parent's handle, code and frame rule). A refusal says why the run cannot be a source."""
    from mace.codes import cli, handoff, parent_run
    from mace.core.refusal import RefusedError
    from mace.core.trajectory import parse_frame_rule

    def refused(text):
        return cli.FollowUp(None, "", {}, {}, None, None, text)

    answers = dict(answers or {})
    try:
        status = parent_backend.classify(path)[0]
    except NotImplementedError:
        return refused(cli.SOURCE_LATER.format(code=parent_backend.name, label=parent_backend.label))
    except (OSError, ValueError) as exc:
        return refused(str(exc))
    if status != "completed":
        return refused(handoff.PARENT_NOT_COMPLETED.format(parent=parent_backend.label, job=path.stem, status=status))
    rule = None
    if answers.get("frame"):
        try:
            rule = parse_frame_rule(str(answers["frame"]))
        except ValueError as exc:
            return refused(str(exc))
    material = _material(path)
    parent = parent_run.handle(path, material, parent_backend.name)
    try:
        structure, _, _ = handoff.parent_structure(parent, frame=rule)
    except RefusedError as exc:
        return refused(exc.refusals[0].reason)
    record = {"parent": parent, "parent_code": parent_backend.name, "parent_label": parent_backend.label,
              "frame": rule, "answers": answers, "verdict": None, "child": None}
    return cli.FollowUp(structure, material, {}, {}, None, None, None, handoff=record)


def child_spec(code: str, kind: str, material: str, answers: Mapping[str, str],
               options: Optional[Mapping[str, Any]] = None):
    """The child ``CalculationSpec`` of a cross-code follow-up before its verdict: the workflow engine's
    (``WorkflowEngine._child_calc`` for a step with these ``handoff`` answers and ``options``; ``test_cli_next``
    compares the two): CRYSTAL's own default method (cif2d12's preset, HSE06 with D3), another code's default
    functional and dispersion, or the method the user set (``method_set``/``dispersion_set``, so the user's part
    wins over the ladder); ``MDIntent()`` for an MD kind."""
    import dataclasses
    import mace.methods
    from mace import codes
    from mace.codes import cli
    from mace.core.calc_types import get_kind
    from mace.core.calculation import CalculationSpec
    from mace.core.run import DEFAULT_CODE
    settings: Dict[str, Any] = {"handoff": {k: v for k, v in answers.items() if k != "frame" and v is not None},
                                "material_id": material}
    md = None
    if getattr(get_kind(kind), "time_evolution", False):
        from mace.core.dynamics import MDIntent
        md = MDIntent()
    if code == DEFAULT_CODE:
        # the step's settings through the one mapping (handoff_in.step_settings), as the engine's child has them:
        # ``options`` holds its keys and, under "_settings_file", the content of its settings file
        from mace.codes.crystal import handoff_in
        step = dict(options or {})
        data = step.pop("_settings_file", None)
        mapped = handoff_in.step_settings(step, kind, data)
        settings["overrides"] = mapped.overrides
        if mapped.method_set:
            settings["method_set"] = True
        if mapped.dispersion_set:
            settings["dispersion_set"] = True
        return CalculationSpec(method=mapped.method, calc_type=kind, code=code, md=md, settings=settings)
    from mace.codes import schema
    backend = codes.get(code)
    method_class = cli._method_class(backend)
    options = dict(options or {})
    functional, dispersion = options.get("method.functional"), options.get("method.dispersion")
    sel = cli._selection(code, kind, None, method_class)
    if functional is not None or dispersion is not None:
        first, _ = schema.validate_with_origins(schema.specs_for(sel), {}, sel)
        base = mace.methods.descriptor(str(functional if functional is not None else first["method.functional"].value))
        disp = dispersion if dispersion is not None else (
            first["method.dispersion"].value if "method.dispersion" in first else base.dispersion)
        method = dataclasses.replace(base, dispersion=None if disp in (None, "none") else disp)
        if functional is not None:
            settings["method_set"] = True
        if dispersion is not None:
            settings["dispersion_set"] = True
    else:
        method = cli._method(backend, method_class, {}, None)
        if "method.functional" in {s.key for s in cli.specs(code, kind, method_class=method_class)}:
            first, _ = schema.validate_with_origins(schema.specs_for(sel), {}, sel)
            method = cli._method(backend, method_class, {k: first[k].value for k in cli.METHOD_KEYS if k in first},
                                 None)
    return CalculationSpec(method=method, calc_type=kind, code=code, md=md, settings=settings)


def foreign_values(read: Any, backend: Any, selection: Any, *, answers: Optional[Mapping[str, str]] = None,
                   options: Optional[Mapping[str, Any]] = None):
    """``read`` (``foreign_read``) with the verdict of ``check_handoff`` for the child ``selection`` of ``backend``'s
    code: the child's structure, the mapped intent (``handoff["verdict"]``, what ``schema`` resolves the child's
    defaults with as ``mapped``), the banner lines (decision 43: the substitutions, the notes, what is not carried) and
    the questions nobody answered (``asks``). ``values`` stay empty (no same-code parent values). A refused verdict
    is its first refusal."""
    from mace.codes.handoff import check_handoff
    if read.refusal is not None or read.handoff is None or selection is None or not selection.calc_type:
        return read
    h = dict(read.handoff)
    given = dict(h.get("answers") or {})
    given.update({k: v for k, v in (answers or {}).items() if v is not None})
    from mace.core.run import DEFAULT_CODE
    kind_refused = None
    if backend.name == DEFAULT_CODE:             # CRYSTAL from another code's structure: the cif2d12 route's kinds
        from mace.codes.crystal import handoff_in
        if str(selection.calc_type).upper() not in handoff_in._KINDS:
            kind_refused = handoff_in.KIND_REFUSED.format(kind=selection.calc_type)
    try:
        child = child_spec(backend.name, selection.calc_type, read.material, given, options)
        verdict = check_handoff(h["parent"], child, frame=h["frame"], freq_geometry=given.get("freq_geometry"))
    except (KeyError, ValueError) as exc:          # a kind the calculation types do not know, an answer refused
        return read._replace(refusal=kind_refused or str(exc).strip("'\""), structure=None)
    if verdict.status == "refused":
        return read._replace(refusal=verdict.refusals[0].reason, structure=None)
    if kind_refused is not None:
        return read._replace(refusal=kind_refused, structure=None)
    h.update(answers=given, verdict=verdict, child=child)
    asks = tuple(a for a in verdict.asks if a.answered is None)
    return read._replace(structure=verdict.structure, values={}, handoff=h, asks=asks,
                         banner=banner(verdict, h["parent_label"], backend.label, h["parent"].job_name))


def banner(verdict: Any, parent_label: str, child_label: str, name: str) -> Tuple[str, ...]:
    """Decision 43's banner of a cross-code verdict: its substitutions, its notes, what is not carried."""
    lines = [BANNER_HEAD.format(child=child_label, parent=parent_label, name=name)]
    lines += ["  %s" % s.reason for s in verdict.substitutions]
    lines += ["  %s" % n for n in verdict.notes if "  %s" % n not in lines]
    if verdict.not_carried:
        lines.append("  " + NOT_CARRIED.format(items=", ".join(verdict.not_carried)))
    return tuple(lines)


def mapped(found: Any) -> Any:
    """The verdict ``schema`` resolves a cross-code child's defaults with (origin ``parent-mapped``), as the engine
    does for a foreign step: None for a same-code follow-up, a verdict with no mapped method (``geometry_only``, also
    while one of its questions is open: its intent is then the child's own, the method not carried) or none yet."""
    h = getattr(found, "handoff", None)
    verdict = h.get("verdict") if h else None
    if verdict is None or verdict.status not in ("ok", "ask") or verdict.intent is None \
            or verdict.intent.method is None or "method" in verdict.not_carried:
        return None
    return verdict


def handoff_record(verdict: Any, answers: Mapping[str, Any], kind: str) -> Tuple[Dict[str, Any], Dict[str, Any],
                                                                                  Any]:
    """(``settings.handoff``, the flags, the ``FrameChoice`` of an MD frame or None) a cross-code child records: the keys the workflow engine
    stores for the same edge (``WorkflowEngine._store_edge``: ``answers``, ``notes``, ``substitutions``,
    ``not_carried``, ``frame``, ``kmesh``; ``from_trajectory_frame``, ``frame_fallback``, ``nonstationary``)."""
    from mace.codes.handoff import HANDOFF_ANSWERS
    from mace.core.calc_types import base_kind
    given = {k: answers[k] for k in HANDOFF_ANSWERS if answers.get(k) is not None}
    given.update({a.id: a.answered for a in verdict.asks if a.answered is not None})
    record: Dict[str, Any] = {}
    if given:
        record["answers"] = given
    if verdict.notes:
        record["notes"] = list(verdict.notes)
    if verdict.substitutions:
        record["substitutions"] = [s.to_dict() for s in verdict.substitutions]
    if verdict.not_carried:
        record["not_carried"] = list(verdict.not_carried)
    frame, flags = verdict.frame, {}
    if frame is not None:
        record["frame"] = frame.to_dict()
        flags["from_trajectory_frame"] = {"rule": frame.rule.text(), "index": frame.indices[0]}
        if frame.method == "fallback_last":
            flags["frame_fallback"] = True
    if verdict.kmesh is not None:
        record["kmesh"] = verdict.kmesh.to_dict()
    if base_kind(kind) == "FREQ" and given.get("freq_geometry") == "direct":
        flags["nonstationary"] = True
    return record, flags, frame


def record_handoff(paths: Sequence[Any], verdict: Any, answers: Mapping[str, Any], kind: str) -> None:
    """Add the cross-code record (``handoff_record``) to the run record (``<job>.mace.json``) a writer wrote, so the
    queue's callback stores the columns and ``settings_json.handoff`` the engine's child of the same edge has."""
    import json
    from mace.core.identity import canonical_json
    side = next((Path(p) for p in paths if str(p).endswith(".mace.json")), None)
    if side is None:
        return
    record, flags, frame = handoff_record(verdict, answers, kind)
    data = json.loads(side.read_text(encoding="utf-8"))
    run = data.get("run") if isinstance(data, dict) else None
    if not isinstance(run, dict):
        return
    if record:
        run["handoff"] = record
    if frame is not None:                        # as RunRecord.settings_json_additions keeps a frame
        run.update(geometry_frame=frame.to_dict(), frame_rule=frame.rule.text(), frame_method=frame.method)
    if flags:
        try:
            have = json.loads(run.get("flags_json") or "{}")
        except (TypeError, ValueError):
            have = {}
        run["flags_json"] = canonical_json({**(have if isinstance(have, dict) else {}), **flags})
    with open(side, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(canonical_json(data) + "\n")


# --- the offers ----------------------------------------------------------------------------------------------------

def _parent_of(path: Path) -> Any:
    """The backend whose ``claims_output`` takes ``path`` (``codes.for_output``), else None."""
    from mace import codes
    try:
        with open(path, "rb") as fh:
            head = fh.read(codes.HEAD_BYTES)
    except OSError:
        return None
    backend = codes.for_output(path, head)
    return backend if backend.claims_output(path, head) else None


def _visible() -> List[Any]:
    """The listed codes (``codes.names()``) in the registry's category order (``codes.CATEGORIES``), then the rest."""
    from mace import codes
    order = [k for k, _ in codes.CATEGORIES]
    entries = [codes.entry(n) for n in codes.names()]
    return sorted(entries, key=lambda e: order.index(e.category) if e.category in order else len(order))


def _crystal_route(kind: str) -> Optional[str]:
    return "opt2d3" if kind in OPT2D3_KINDS else "opt2d12" if kind in OPT2D12_KINDS else None


def _same_structure(path: Path, backend: Any) -> Tuple[Any, Optional[str]]:
    """(the run's final structure, why it is not a source) for a follow-up in its own code."""
    from mace.codes import cli
    from mace.core.run import DEFAULT_CODE
    if backend.name != DEFAULT_CODE:
        found = cli.follow_up_values(path, backend.name, None)
        return found.structure, found.refusal
    try:
        status = backend.classify(path)[0]
        structure = backend.final_structure(path)
    except (OSError, ValueError) as exc:
        return None, str(exc)
    if status != "completed":
        from mace.codes.handoff import PARENT_NOT_COMPLETED
        return None, PARENT_NOT_COMPLETED.format(parent=backend.label, job=path.stem, status=status)
    if structure is None:
        return None, cli.NO_FINAL.format(name=path.name)
    return structure, None


def group_of(reason: str, kind: str, backend: Any, parent: Any) -> str:
    """The group sentence of a kind ``backend``'s code cannot run after ``parent``'s run, read from its ``reason``
    (``foreign_values``' refusal): ``GROUP_AFTER_SP`` for a kind that reads the child code's own SCF run
    (``handoff.RESTART_NEEDS_SAME_CODE``), ``GROUP_FROM_RUN`` for a kind CRYSTAL writes only after one of its own runs
    (``crystal.handoff_in.KIND_REFUSED``); "" for an offered kind or any other reason."""
    if not reason:
        return ""
    from mace.codes.handoff import RESTART_NEEDS_SAME_CODE
    from mace.core.run import DEFAULT_CODE
    if reason == RESTART_NEEDS_SAME_CODE.format(kind=kind, child=backend.label, parent=parent.label):
        return GROUP_AFTER_SP.format(child=backend.label)
    if backend.name == DEFAULT_CODE:
        from mace.codes.crystal import handoff_in
        if reason == handoff_in.KIND_REFUSED.format(kind=kind):
            return GROUP_FROM_RUN.format(child=backend.label)
    return ""


def offers(run: Any, *, answers: Optional[Mapping[str, str]] = None) -> List[Dict[str, Any]]:
    """What each visible code can run after the finished run ``run``, one row per (code, calculation type), the
    parent's code first, then the registry's category order: ``{"code", "product", "category", "kind", "offered",
    "reason", "short", "note", "route", "parent", "default", "asks", "group"}``. ``route`` is ``follow`` (``mace
    convert --code``), ``opt2d12``/``opt2d3`` (CRYSTAL's own) or ``handoff`` (another code); ``reason`` is the refusal
    of ``base.offer`` (the parent's code) or of ``check_handoff`` (another code), "" when offered; ``group`` the
    sentence that groups a refused row of another code with the rows refused for the same cause (``group_of``), "" for
    every other row; ``note`` an offered
    same-code row's note for the installed version (``base.options``; the run's banner, the pinned and the stored
    version); ``asks`` the verdict's questions; ``default`` marks the row ``mace next`` picks without
    ``--code``/``--calc-type``. ``ValueError`` for a file that is not a finished run of a registered code."""
    from mace import codes
    from mace.codes import base, cli, versions
    from mace.core.selection import OfferContext, PartialSelection
    path = Path(run)
    parent = _parent_of(path) if path.is_file() else None
    if parent is None:
        raise ValueError(NOT_A_RUN.format(name=path.name))
    answers = dict(answers or {})
    entries = _visible()
    entries.sort(key=lambda e: e.name != parent.name)
    rows: List[Dict[str, Any]] = []
    for e in entries:
        head = {"code": e.name, "product": e.display_name, "category": e.category, "parent": e.name == parent.name}
        try:
            backend = codes.get(e.name)
        except codes.CodeUnavailable as exc:
            rows.append({**head, "kind": None, "offered": False, "reason": exc.reason, "short": "", "note": "",
                         "route": None, "default": False, "asks": [], "group": ""})
            continue
        kinds = cli._calc_types(backend)
        if e.name == parent.name:
            structure, why = _same_structure(path, backend)
            ctx = versions.offer_context(OfferContext(structure=structure, parent_code=e.name, source="run"),
                                         parents={e.name: path})
            sel = PartialSelection(code=e.name, dimensionality=structure.periodicity if structure is not None else None)
            listed = {c.value: c for c in base.options(sel, ctx=ctx)["calc_type"]}
            for kind in kinds:
                route = _crystal_route(kind) if e.name == codes.code_or_default(None) else "follow"
                reason, short = why or "", ""
                if not reason and route is None:
                    reason = NO_CRYSTAL_ROUTE.format(kind=kind)
                c = listed.get(kind)
                if not reason and c is not None and not c.offered:
                    reason, short = c.reason, c.short
                rows.append({**head, "kind": kind, "offered": not reason, "reason": reason, "short": short,
                             "note": c.note if c is not None and not reason else "", "route": route, "default": False,
                             "asks": [], "group": ""})
            continue
        try:
            read = foreign_read(path, parent, backend.label, answers)
        except ImportError as exc:                 # an optional reader (ASE) this Python lacks: grayed with it
            read = cli.FollowUp(None, "", {}, {}, None, None, str(exc))
        for kind in kinds:
            try:
                found = foreign_values(read, backend, PartialSelection(code=e.name, calc_type=kind), answers=answers)
            except ImportError as exc:
                found = read._replace(refusal=str(exc))
            reason = found.refusal or ""
            rows.append({**head, "kind": kind, "offered": not reason, "reason": reason, "short": "", "note": "",
                         "route": "handoff", "default": False, "asks": [a.id for a in found.asks],
                         "group": group_of(reason, kind, backend, parent)})
    first = next((r for r in rows if r["parent"] and r["offered"]), None) or next((r for r in rows if r["offered"]),
                                                                                    None)
    if first is not None:
        first["default"] = True
    return rows


# --- the command ----------------------------------------------------------------------------------------------------

def _Stop(text: str, status: int = 2) -> Exception:
    """A refusal of ``mace next`` (``cli._Refused``: one kind on both commands, its text to stderr)."""
    from mace.codes.cli import _Refused
    return _Refused(text, status)


def _say(text: str) -> None:
    from mace.utils import ui
    ui.print(ui._escape(text))


def parser(source: bool = True) -> argparse.ArgumentParser:
    """The command's parser; ``source=False``: without the run's positional (``_main`` takes the run out first, so a
    forwarded flag's value is never read as the run)."""
    from mace.utils import helpfmt
    p = argparse.ArgumentParser(
        prog="mace next", formatter_class=helpfmt.MaceHelpFormatter,
        description="Set up the next calculation from a finished run of any code: list what each code can run "
                    "next (grayed with the reason where it cannot), then write it. The default is the parent's code "
                    "and its values. A CRYSTAL run followed in CRYSTAL goes to mace opt2d12 (SP, OPT, FREQ, ...) or "
                    "mace opt2d3 (BAND, DOSS, ...); another code's input is written through the cross-code handoff "
                    "(the closest-match functional, each substitution listed).",
        epilog="Every other flag goes to the writer of the chosen code: mace convert --code <code> for Quantum "
               "ESPRESSO and LAMMPS (mace convert --code qe --help lists them); a CRYSTAL run followed in CRYSTAL "
               "is handed to mace opt2d12 --out-file RUN or mace opt2d3 --input RUN, with --non-interactive for "
               "--batch. A CRYSTAL deck from a Quantum ESPRESSO or LAMMPS run reads --options-file FILE (mace "
               "convert's options) or --config-file FILE (an opt2d12 configuration) and refuses any other flag.\n\n"
               "Examples:\n"
               "  mace next --list relax.pwo\n"
               "      what each code can run after a Quantum ESPRESSO OPT\n"
               "  mace next --batch --calc-type SP relax.pwo\n"
               "      a Quantum ESPRESSO SP with the parent's values\n"
               "  mace next --code crystal --calc-type SP relax.pwo\n"
               "      a CRYSTAL SP from the Quantum ESPRESSO run\n"
               "  mace next --code qe --calc-type SP --frame last md.log\n"
               "  mace next --calc-type BAND optimized.out\n"
               "      handed to mace opt2d3")
    if source:
        p.add_argument("source", nargs="?", metavar="RUN",
                       help="a finished run (a CRYSTAL .out, a Quantum ESPRESSO .pwo, a LAMMPS log)")
    p.add_argument("--code", default=None, help="the code of the next calculation (default: the parent's)")
    p.add_argument("--calc-type", dest="calc_type", default=None, metavar="TYPE",
                   help="the next calculation type (default: the code's first one offered)")
    p.add_argument("--list", action="store_true", help="list what each code can run next and write nothing")
    p.add_argument("--json", action="store_true", help="with --list: the same rows as JSON")
    p.add_argument("--batch", action="store_true", help="ask nothing: the flags and the defaults")
    p.add_argument("--output-dir", dest="output_dir", default=None, metavar="DIR",
                   help="the folder the input is written in (default: this folder)")
    g = p.add_argument_group("Hand-off answers", "the spellings of a workflow spec's handoff options")
    add_handoff_arguments(g)
    g.add_argument(SUPERCELL_FLAG[0], dest="handoff_lammps_supercell", choices=_choices(SUPERCELL_FLAG[1]),
                   default=None, help="a LAMMPS run after a LAMMPS run whose supercell you set: the supercell rule for "
                                      "this structure, or the parent's supercell")
    s = p.add_argument_group(*SYMMETRY_GROUP)
    for flag, key, kind, metavar in SYMMETRY_FLAGS:
        if isinstance(kind, tuple):
            s.add_argument(flag, dest=key, choices=list(kind), type=str.lower, default=None,
                           help={"low_dim_symmetry": "auto: a molecule or chain in the point or rod group MACE finds; "
                                                     "none: every atom, group 1",
                                 "freq_rod_group": "a chain's FREQ or QHA deck: none = rod group 1 with every atom "
                                                   "(default), keep = the chain's rod group (also after a CRYSTAL "
                                                   "run)"}[key])
        else:
            s.add_argument(flag, dest=key, type=kind, metavar=metavar, default=None,
                           help={"point_group": "a MOLECULE deck in CRYSTAL's point group N (1-47)",
                                 "rod_group": "a POLYMER deck in CRYSTAL's rod group N (1-99)",
                                 "layer_group": "a SLAB deck in CRYSTAL's layer group N (1-80)",
                                 "symmetry_tolerance": "the symmetry tolerance in Å (default 1e-05)"}[key])
    from mace.utils.folder_settings import both_spellings      # --calc_type reads too, as on mace convert
    return both_spellings(p, ("--calc-type", "--output-dir") + tuple(f[0] for f in SYMMETRY_FLAGS))


def main(argv: Sequence[str]) -> int:
    """``mace next``: the exit status (0 written or listed, 1 failed, 2 refused)."""
    from mace.codes.cli import _Refused
    try:
        return _main(list(argv))
    except _Refused as exc:
        sys.stdout.flush()                       # the lines before the refusal first (a pipe buffers stdout)
        from mace.utils import ui                # wrapped on a terminal only (U-310)
        sys.stderr.write(ui.wrap(str(exc).rstrip(), stream=sys.stderr) + "\n")
        return exc.status


def _main(argv: List[str]) -> int:
    from mace import codes
    if any(a in ("-h", "--help") for a in argv):
        parser().parse_args(["--help"])
    p = parser(source=False)
    run, others = _split_source(argv, p)
    ns, rest = p.parse_known_args(others)
    if run is None:
        given = _words(others, p)
        if not given:
            parser().error("give a finished run")
        if given[-1].endswith(".xz") and Path(given[-1]).is_file():
            raise _Stop(COMPRESSED.format(path=given[-1]))
        raise _Stop((NOT_A_RUN.format(name=Path(given[-1]).name) if Path(given[-1]).is_file()
                     else NO_FILE.format(name=given[-1])))
    ns.source = run
    path = Path(run)
    parent = _parent_of(path)
    answers = handoff_answers(ns)
    if not ns.batch and not ns.list:
        from mace.codes.cli import count_answers
        count_answers()                          # Rule B (S-71): a refused piped answer writes nothing
    if ns.code is not None:
        try:
            entry = codes.entry(ns.code)
        except codes.UnknownCode as exc:
            raise _Stop(str(exc))
        if entry.hidden:
            from mace.codes.cli import HIDDEN
            raise _Stop(HIDDEN.format(label=entry.label))
    rows = offers(path, answers=answers)
    if ns.list:
        return _list(rows, path, parent, ns.json)
    code, kind = _choose(rows, ns, parent)
    row = next((r for r in rows if r["code"] == code and r["kind"] == kind), None)
    backend = codes.get(code)
    if row is None:
        from mace.codes import cli
        raise _Stop(NOT_A_KIND.format(label=backend.label, kinds=", ".join(cli._calc_types(backend)), kind=kind))
    if not row["offered"]:
        raise _Stop(NOT_OFFERED.format(label=backend.label, kind=kind, name=path.name, reason=row["reason"]))
    given = [f[0] for f in SYMMETRY_FLAGS if getattr(ns, f[1]) is not None
             and not (f[1] == "freq_rod_group" and row["route"] == "opt2d12")]   # opt2d12's own flag too
    crystal = code == codes.code_or_default(None)
    if given and (row["route"] in ("opt2d12", "opt2d3") or not crystal):
        what = ("mace %s's follow-up of a CRYSTAL run" % row["route"] if crystal
                else "a %s input" % backend.label)
        raise _Stop(SYMMETRY_ELSEWHERE.format(flags=", ".join(given), what=what))
    from mace.utils.piped_answers import stop_if_answers_refused
    stop_if_answers_refused()                    # the questions above refused a piped answer: nothing is handed on
    if row["route"] in ("opt2d12", "opt2d3"):
        if ns.freq_rod_group is not None:
            rest = ["--freq-rod-group", ns.freq_rod_group] + list(rest)
        return _hand_over(row["route"], path, kind, ns, rest)
    if crystal:
        return _write_crystal(path, parent, backend, kind, ns, answers, rest)
    argv2 = ["--code", code, "--calc-type", kind] + handoff_argv(answers if code != parent.name else {})
    if ns.handoff_lammps_supercell is not None and getattr(backend, "child_parent_values", None) is not None:
        argv2 += ["--%s-supercell-from" % code.replace("_", "-"), ns.handoff_lammps_supercell]
    if ns.batch:
        argv2.append("--batch")
    if ns.output_dir:
        argv2 += ["--output-dir", ns.output_dir]
    argv2 += rest + [str(path)]
    from mace.utils import folder_settings as fs        # the folder's [setup] preset, as mace convert --code reads it
    folder = fs.load()
    fs.warn_once(folder)
    argv2, msg = fs.preset_args("convert", argv2, folder, code=code)
    if msg:
        fs.note(msg)
    from mace.codes.cli import convert_main
    return convert_main(argv2)


def _words(argv: Sequence[str], p: argparse.ArgumentParser) -> List[str]:
    """The words of ``argv`` that are not flags nor the value of one of ``mace next``'s own flags."""
    valued = {s for a in p._actions if a.option_strings and a.nargs != 0 for s in a.option_strings}
    return [w for i, w in enumerate(argv) if not w.startswith("-") and not (i and argv[i - 1] in valued)]


def _split_source(argv: Sequence[str], p: argparse.ArgumentParser) -> Tuple[Optional[str], List[str]]:
    """(the run, the other arguments in their order): the last word that is a finished run of a registered code
    (``_parent_of``), so a forwarded flag's value (``--method-functional PBE``) stays after its flag wherever the
    run is given; of two or more such words, one right after a flag that takes a value in a writer ``mace next``
    hands to (opt2d3's ``--reference``: ``_forwarded_valued``) is that flag's value, not the run (R456-E-11);
    (None, argv) when no word is one."""
    words = set(_words(argv, p))
    runs = [i for i, w in enumerate(argv) if w in words and Path(w).is_file() and _parent_of(Path(w)) is not None]
    if len(runs) > 1:
        valued = _forwarded_valued()
        runs = [i for i in runs if not (i and argv[i - 1] in valued)] or runs
    if not runs:
        return None, list(argv)
    i = runs[-1]
    return argv[i], list(argv[:i]) + list(argv[i + 1:])


def _forwarded_valued() -> set:
    """The flags that take a value in the writers ``mace next`` hands a CRYSTAL run to (mace opt2d12, mace opt2d3:
    their own parsers, built by their ``main`` and read before it parses anything) and ``--options-file`` (theirs,
    ``mace convert``'s and the CRYSTAL deck's from another code's run)."""
    import importlib

    class _Built(Exception):
        pass

    def built(self, *args, **kwargs):
        raise _Built(self)

    out = {"--options-file", "--options_file"}
    for name in ("mace.codes.crystal.d12.CRYSTALOptToD12", "mace.codes.crystal.d3.CRYSTALOptToD3"):
        script = importlib.import_module(name)
        saved, parse = sys.argv, argparse.ArgumentParser.parse_args
        sys.argv, argparse.ArgumentParser.parse_args = ["mace"], built
        try:
            script.main()
        except _Built as exc:
            out |= {s for a in exc.args[0]._actions if a.option_strings and a.nargs != 0 for s in a.option_strings}
        finally:
            sys.argv, argparse.ArgumentParser.parse_args = saved, parse
    return out


def _symmetry_options(ns: Any, rest: Sequence[str], kind: str = "SP", parent_label: str = "QE"
                      ) -> Dict[str, Any]:
    """The settings of a CRYSTAL deck from another code's run (F456-173, decision 5), for ``handoff_in.step_settings``:
    one settings file, ``--options-file`` (mace convert's options: cif2d12's names, the converter's symmetry keys among
    them) or ``--config-file`` (an opt2d12 configuration, as a workflow step's settings file), read from the arguments
    ``mace next`` does not parse itself (the writers it hands to have their own), then the symmetry flags over it. Any
    other word is refused (rc 2), never ignored. Returns the step's keys with the file's content under
    ``"_settings_file"``."""
    import json
    from mace.codes.crystal import handoff_in
    from mace.codes.crystal.handoff_in import SYMMETRY_KEYS, symmetry_refusal
    q = argparse.ArgumentParser(add_help=False)
    q.add_argument("--options-file", "--options_file", dest="options_file", default=None)
    q.add_argument("--config-file", "--config_file", dest="config_file", default=None)
    found, unread = q.parse_known_args(list(rest))
    if unread:
        raise _Stop(NOT_READ_HERE.format(parent=parent_label, words=" ".join(unread)))
    if found.options_file is not None and found.config_file is not None:
        raise _Stop(TWO_SETTINGS_FILES)
    flag, given = ("--options-file", found.options_file) if found.options_file is not None else \
        ("--config-file", found.config_file)
    data: Any = None
    values: Dict[str, Any] = {}
    if given is not None:
        name = Path(given).name
        try:
            data = json.loads(Path(given).read_text())
        except OSError:
            raise _Stop(NO_FILE.format(name=given))
        except ValueError as exc:
            raise _Stop("%s %s: not JSON (%s)" % (flag, name, exc))
        if not isinstance(data, dict):
            raise _Stop("%s %s: not a JSON object" % (flag, name))
        values = {k: data.pop(k) for k in SYMMETRY_KEYS if k in data}       # the flags win over these
    for _flag, key, _kind, _m in SYMMETRY_FLAGS:
        if getattr(ns, key) is not None:
            values[key] = getattr(ns, key)
    for key in ("low_dim_symmetry", "freq_rod_group"):
        if key in values and isinstance(values[key], str):
            values[key] = values[key].upper()       # the converter's spelling
    why = symmetry_refusal(values, "mace next")
    if why:
        raise _Stop(why)
    try:                                         # the one mapping's refusals, by the file's key
        handoff_in.step_settings(values, kind, data)
    except handoff_in.StepSettingError as exc:
        raise _Stop("%s %s: %s: %s" % (flag, Path(given or "").name, exc.key, exc.reason) if given is not None
                    else "mace next: %s: %s" % (exc.key, exc.reason))
    if data is not None:
        values["_settings_file"] = data
    return values


def _list(rows: List[Dict[str, Any]], path: Path, parent: Any, as_json: bool) -> int:
    if as_json:
        import json
        sys.stdout.write(json.dumps({"run": path.name, "code": parent.name, "rows": rows}, indent=1) + "\n")
        return 0
    from mace import codes
    from mace.utils import ui
    _say(LIST_HEAD.format(name=path.name, label=parent.label))
    n = 0
    order = list(dict.fromkeys(r["code"] for r in rows))
    for code in order:
        mine = [r for r in rows if r["code"] == code]
        r = mine[0]
        cat = codes.category_label(r["category"]) if r["category"] else ""
        _say("  %s%s%s:" % (r["product"], " · " + cat if cat else "", PARENT_TAG if r["parent"] else ""))
        groups: Dict[str, List[str]] = {}

        def line(head: str, rest: str) -> None:   # wrapped for the terminal, the next lines under the text
            _say(head + ui.wrap(rest, indent=len(head)))

        for r in mine:
            if r["kind"] is None:
                line("    ", "(not available: %s)" % r["reason"])
                continue
            if not r["offered"] and r.get("group"):
                groups.setdefault(r["group"], []).append(r["kind"])
                continue
            n += 1
            tag = " (default)" if r["default"] else ""
            line("    %d: " % n, "%s%s%s" % (r["kind"], tag, " (%s)" % r["note"] if r["note"] else "")
                 if r["offered"] else "%s (not available: %s)" % (r["kind"], r["short"] or r["reason"]))
        for group, kinds in groups.items():
            line("    %s: " % group, ", ".join(kinds))
    return 0


def _choose(rows: List[Dict[str, Any]], ns: Any, parent: Any) -> Tuple[str, str]:
    """(code, kind): the flags, else the defaults (the parent's code, its first offered kind), asked unless
    ``--batch`` (the code, then the calculation type, numbered, grayed rows with their reasons)."""
    from mace import codes
    from mace.core.refusal import Choice
    code = ns.code or parent.name
    if ns.batch or (ns.code is not None and ns.calc_type is not None):
        kind = ns.calc_type or next((r["kind"] for r in rows if r["code"] == code and r["offered"]), None)
        if kind is None:
            why = next((r["reason"] for r in rows if r["code"] == code), "")
            raise _Stop(NOTHING_OFFERED.format(label=codes.get(code).label, name=Path(ns.source).name, reason=why))
        return code, kind
    from mace.codes import cli
    from mace.utils.piped_answers import read_answer
    from mace.utils.ui import print as write
    order: List[str] = []
    for r in rows:
        if r["code"] not in order:
            order.append(r["code"])

    def code_choices(_):
        out = []
        for c in order:
            mine = [r for r in rows if r["code"] == c]
            ok = [r for r in mine if r["offered"]]
            label = mine[0]["product"] + (PARENT_TAG if mine[0]["parent"] else "")
            out.append(Choice(c, label, bool(ok), reason="" if ok else (mine[0]["reason"] or "nothing offered"),
                              short="" if ok else "nothing to run after this run"))
        return out

    def kind_choices(a):
        return [Choice(r["kind"], r["kind"], r["offered"], reason=r["reason"], short=r["short"] or r["reason"],
                       note=r["note"]) for r in rows if r["code"] == a["code"] and r["kind"] is not None]

    questions: List[Tuple[Any, ...]] = []
    if ns.code is None:
        questions.append(("code", "code", code_choices))
    def groups(a):                               # the kinds another code's run cannot reach, by x's group (U-321)
        out: Dict[str, List[str]] = {}
        for r in rows:
            if r["code"] == a["code"] and r["kind"] is not None and not r["offered"] and r.get("group"):
                out.setdefault(r["group"], []).append(r["kind"])
        return list(out.items())

    if ns.calc_type is None:
        questions.append(("calc_type", "calculation type", kind_choices, {"groups": groups}))
    answers = {"code": code, "calc_type": ns.calc_type or next(
        (r["kind"] for r in rows if r["code"] == code and r["offered"]), None)}
    try:
        cli._axis_walk(questions, answers, 0, "next", read_answer, write)
    except cli._Refused as exc:
        raise _Stop(str(exc))
    return answers["code"], answers["calc_type"]


def _hand_over(route: str, path: Path, kind: str, ns: Any, rest: List[str]) -> int:
    """A CRYSTAL run followed in CRYSTAL (decision 40): ``mace opt2d12 --out-file <run>`` or ``mace opt2d3 --input
    <run>``, with the calculation type, ``--non-interactive`` for ``--batch``, ``--output-dir`` and every other
    argument passed through, the folder's preset read as ``mace_cli`` reads it; the script's prompts are its own."""
    argv = (["--out-file" if route == "opt2d12" else "--input", str(path), "--calc-type", kind]
            + (["--non-interactive"] if ns.batch else []) + (["--output-dir", ns.output_dir] if ns.output_dir else [])
            + rest)
    from mace.utils import folder_settings as fs
    folder = fs.load()
    fs.warn_once(folder)
    argv, msg = fs.preset_args(route, argv, folder)
    if msg:
        fs.note(msg)
    _say(HANDED.format(name=path.name, command=route))
    if route == "opt2d12":
        from mace.codes.crystal.d12.CRYSTALOptToD12 import main as script_main
    else:
        from mace.codes.crystal.d3.CRYSTALOptToD3 import main as script_main
    saved = sys.argv
    sys.argv = ["mace " + route] + argv
    try:
        got = script_main()
    finally:
        sys.argv = saved
    return got if isinstance(got, int) else 0


def _job_name(material: str, kind: str) -> str:
    import re
    core = re.sub(r"[^A-Za-z0-9_+-]", "-", material) or "run"
    return "%s_%s" % (core, kind.lower())


def _write_crystal(path: Path, parent: Any, backend: Any, kind: str, ns: Any, answers: Mapping[str, str],
                   rest: Sequence[str] = ()) -> int:
    """Another code's run followed in CRYSTAL: the verdict's structure and mapped method written by CRYSTAL's
    ``write_input`` (``handoff_in.write_deck``, the deck ``mace convert`` writes from that structure's CIF, the CIF and
    options kept in ``<job>.handoff/``), after the banner; the converter's symmetry options (``_symmetry_options``)
    are the step's overrides, as a workflow's CRYSTAL step after another code's step has them. An unanswered question takes its default with a line
    (``--batch``) or is asked; the MD supercell question stops unless answered, as the engine's edge does.

    Without ``--batch`` or a settings file the options the hand-off writes are shown and ``mace convert``'s questions
    follow (``_ask_options``); the answers that differ from them are the step's own ``overrides``. Before the deck is
    written the settings it holds are printed (``NewCifToD12.print_summary``)."""
    from mace.codes import cli
    from mace.core.selection import PartialSelection
    from mace import codes
    step = _symmetry_options(ns, rest, kind, codes.entry(parent.name).label)
    sel = PartialSelection(code=backend.name, calc_type=kind)
    given = dict(answers)

    def follow():
        found = cli.follow_up_values(path, backend.name, sel, answers=given, options=step)
        while found.refusal is None and found.asks:
            ask = found.asks[0]
            given[ask.id] = answer_ask(ask, ns.batch, backend.label, found.structure)
            found = cli.with_values(cli.follow_up_values(path, backend.name, None, answers=given), backend, sel,
                                    answers=given, options=step)
        if found.refusal is not None:
            raise _Stop(found.refusal)
        return found

    found = follow()
    h = found.handoff
    stop_for_insert(h["verdict"], backend, kind, path)
    for line in found.banner:
        _say(line)
    out = Path(ns.output_dir) if ns.output_dir else Path.cwd()
    job = _job_name(found.material, kind)
    target = out / (job + ".d12")
    if target.exists():                          # before the first question (U-318)
        raise _Stop(cli.EXISTS.format(file=target.name))
    files = "_settings_file" in step
    if not ns.batch and not files:
        changed = _ask_options(found, kind, step, job)
        if changed:                              # the answers that differ: the step's own cif2d12 options
            step = dict(step, overrides=changed)
            found = follow()
            h = found.handoff
    verdict = h["verdict"]
    calc = _deck_spec(verdict, h["child"])
    from mace.codes.crystal import handoff_in
    from mace.codes.crystal.d12 import NewCifToD12
    from mace.core.refusal import RefusedError
    try:
        NewCifToD12.print_summary(handoff_in.options_for(calc, _dimensionality(found.structure)))
    except (RefusedError, ValueError) as exc:
        raise _Stop(exc.refusals[0].reason if isinstance(exc, RefusedError) else str(exc))
    if ns.batch and not files:
        _say(BATCH_HINT)
    from mace.utils.piped_answers import note_written, stop_if_answers_refused
    stop_if_answers_refused()                    # Rule B (S-71): a refused piped answer writes nothing
    out.mkdir(parents=True, exist_ok=True)
    try:
        paths = backend.write_input(calc, out, structure=found.structure, parent=h["parent"], job_name=job)
    except (RefusedError, ValueError) as exc:
        raise _Stop(exc.refusals[0].reason if isinstance(exc, RefusedError) else str(exc))
    for p in paths:
        note_written(Path(p).name)
    record_crystal(out / (job + ".handoff"), h["parent"], backend, out, verdict, given, kind)
    for p in paths:
        _say("Wrote %s" % Path(p).name)
    return 0


#: after the settings block of ``mace next --batch`` writing a CRYSTAL deck from another code's run
BATCH_HINT = "Change them with --options-file FILE, or run mace next without --batch."
#: the two lines before the questions of a CRYSTAL deck from another code's run
DIMENSIONALITY_LINE = "Dimensionality: {shown} (the parent's structure)"
KIND_LINE = "Calculation type: {kind}"
#: the options the questions do not change (``handoff_in.options_for`` sets them) and the method's keys
_SET_BY_DECK = ("dimensionality", "symmetry_handling", "write_only_unique", "calculation_type")
_FLOW_METHOD_KEYS = ("method", "method_type", "functional", "dft_functional", "hf_method", "dispersion",
                     "use_dispersion", "dispersion_form", "custom_functional")


def _deck_spec(verdict: Any, child: Any) -> Any:
    """The child the deck is written for: its overrides (the step's settings) with the verdict's method (MIXED §2.2a:
    the user's parts, else the ladder's), else the child's own."""
    import dataclasses
    method = verdict.intent.method if verdict.intent is not None and verdict.intent.method is not None \
        else child.method
    return dataclasses.replace(child, method=method)


def _dimensionality(structure: Any) -> str:
    from mace.codes.crystal import handoff_in
    return handoff_in._DIMENSIONALITY[sum(bool(p) for p in structure.pbc)]


def _method_of(options: Mapping[str, Any]) -> Tuple[Any, ...]:
    """(method, name, D3, D3 form) of cif2d12 options: the same method whatever keys spell it."""
    if str(options.get("method") or options.get("method_type") or "").upper() == "HF":
        return ("HF", str(options.get("hf_method") or options.get("functional") or "").upper())
    name = str(options.get("dft_functional") or options.get("functional") or "")
    d3 = bool(options.get("use_dispersion") or options.get("dispersion")) or name.upper().endswith("-D3")
    base = name[:-3] if name.upper().endswith("-D3") else name
    return ("DFT", base.upper(), d3, options.get("dispersion_form") if d3 else None)


def _ask_options(found: Any, kind: str, step: Mapping[str, Any], job: str) -> Dict[str, Any]:
    """Round 225 "3 a": the questions ``mace convert`` asks for a CRYSTAL deck (``get_calculation_options_new``),
    after the options the hand-off writes (``handoff_in.options_for`` of the verdict's child: the ladder's method,
    CRYSTAL's preset, the carried dimensionality) are shown; the structure's dimensionality, the calculation type and
    the symmetry block (the hand-off's CIF is MACE's own asymmetric unit) are not asked, nor a symmetry its flag gave.
    The k-point mesh and the fixed atoms are checked on the hand-off's CIF (written once into the temporary folder).
    Returns the answers that differ from the shown options (the method's keys only when the method differs: they mark
    it as the user's, MIXED §2.2a); {} for Enter."""
    import shutil
    import tempfile
    from mace.codes.crystal import handoff_in
    from mace.codes.crystal.d12 import NewCifToD12, d12_interactive, menu_nav
    from mace.core.refusal import RefusedError
    h = found.handoff
    calc = _deck_spec(h["verdict"], h["child"])
    dim = _dimensionality(found.structure)
    folder = Path(tempfile.mkdtemp(prefix="mace-next-"))
    try:
        try:
            shown = handoff_in.options_for(calc, dim)
            prepared = handoff_in.prepare(calc, found.structure, folder, name=job)
        except (RefusedError, ValueError) as exc:
            raise _Stop(exc.refusals[0].reason if isinstance(exc, RefusedError) else str(exc))
        for note in prepared.notes:
            _say("  " + note)
        _say(DIMENSIONALITY_LINE.format(shown=d12_interactive.DIMENSIONALITY_SHOWN.get(dim, dim)))
        _say(KIND_LINE.format(kind=kind))
        cif = str(prepared.cif_path)
        deck = dict(prepared.options)            # a layer group the hand-off names is the deck's
        fixed: Dict[str, Any] = {"dimensionality": dim, "calculation_type": kind, "symmetry_handling": "CIF",
                                 "settings": shown}
        fixed.update({k: step[k] for k in ("low_dim_symmetry", "point_group", "rod_group", "freq_rod_group")
                      if step.get(k) is not None})
        try:
            got = d12_interactive.get_calculation_options_new(
                lambda o: NewCifToD12.deck_k_group(cif, {**deck, **o}),
                lambda o: NewCifToD12.deck_fixed_atoms_refusal(cif, {**deck, **o}), fixed=fixed)
        except EOFError:
            menu_nav.input_ended()
        d12_interactive.resolve_hf_default(got)
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    changed = {k: v for k, v in got.items() if k not in _SET_BY_DECK and k not in _FLOW_METHOD_KEYS
               and k not in fixed and shown.get(k) != v}
    if _method_of(got) != _method_of(shown):
        changed.update({k: got[k] for k in _FLOW_METHOD_KEYS if k in got})
    elif got.get("dft_grid") == shown.get("dft_grid"):
        changed.pop("dft_grid", None)
    return changed


#: the cross-code record beside a CRYSTAL child's deck (its ``<job>.handoff/`` folder: a deck has no run record)
HANDOFF_RECORD = "handoff.json"


def record_crystal(folder: Path, parent: Any, backend: Any, work_dir: Path, verdict: Any, answers: Mapping[str, Any],
                   kind: str) -> None:
    """The parent and the cross-code record of a CRYSTAL child (``handoff_record``; ``parent_run.entry``'s ``parent``
    and ``geometry_source_calc_id``) as ``<job>.handoff/handoff.json``, beside the CIF and options the deck was
    written from (``parent_run.write_record``, the record of every CRYSTAL follow-up deck)."""
    from mace.codes import parent_run
    record, flags, frame = handoff_record(verdict, answers, kind)
    output = parent_run.parent_output(parent, backend, ".d12") if parent is not None else None
    job = Path(folder).name[:-len(parent_run.RECORD_FOLDER)]
    parent_run.write_record(Path(work_dir) / (job + ".d12"), output, calc_id=getattr(parent, "calc_id", None),
                            handoff=record, flags=flags, frame=frame)


def deck_record(deck: Any, *, conn: Any = None, exclude: Optional[str] = None
                ) -> Tuple[Dict[str, Any], Dict[str, Any], Any]:
    """(run columns, settings, edge) the row of a CRYSTAL deck takes from the parent record beside it
    (``<deck stem>.handoff/handoff.json``, ``parent_run.load_record``). Columns: ``flags_json`` only, never an edge
    column. Settings: ``handoff``, ``parent`` and an MD frame's ``geometry_frame``, ``frame_rule``, ``frame_method``,
    as the engine's child of the same edge records them; ``parent`` carries the parent's calc id in the database
    ``conn`` is open on when it holds that parent, else the record's. Edge: ``parent_run.resolve`` in that database
    (``exclude``: the row's own calc id), stored only by ``run_record.store_edge``; None without ``conn``.
    ``({}, {}, None)`` for a deck without the record, so that row is made as before."""
    from mace.codes import parent_run
    from mace.core.identity import canonical_json
    deck = Path(deck)
    data = parent_run.load_record(deck)
    if data is None:
        return {}, {}, None
    parent = data.get("parent") if isinstance(data.get("parent"), dict) else None
    columns: Dict[str, Any] = {}
    if data.get("flags"):
        columns["flags_json"] = canonical_json(data["flags"])
    settings = {k: data[k] for k in ("handoff", "geometry_frame", "frame_rule", "frame_method") if data.get(k)}
    edge = None
    if parent is not None:
        if conn is not None:
            edge = parent_run.resolve(data, deck.parent, conn=conn, exclude=exclude, child=deck)
        settings["parent"] = edge.parent if edge is not None else dict(parent)
    return columns, settings, edge


def deck_lineage(deck: Any, *, conn: Any = None, exclude: Optional[str] = None
                 ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """(run columns, settings) of ``deck_record``: the edge apart, so no edge column is stored with the columns."""
    columns, settings, _edge = deck_record(deck, conn=conn, exclude=exclude)
    return columns, settings


def deck_edge(deck: Any, *, conn: Any, exclude: Optional[str] = None) -> Any:
    """The edge (``parent_run.Edge``) of ``deck_record``, or None."""
    return deck_record(deck, conn=conn, exclude=exclude)[2]


def store_deck_lineage(db: Any, calc_id: str, deck: Any) -> None:
    """``deck_record`` of ``deck`` stored on the row ``calc_id``, its edge through ``run_record.store_edge``
    (the folder build's, the queue's, a finished deck's and a recovery's route); nothing without the record."""
    if not deck:
        return
    with db._get_connection() as conn:
        columns, settings, edge = deck_record(deck, conn=conn, exclude=calc_id)
    if columns:
        db.store_run_columns(calc_id, **columns)
    if settings:
        db.update_calculation_settings(calc_id, settings, merge=True)
    if edge is not None:
        from mace.database.run_record import store_edge
        store_edge(db, calc_id, edge)


def answer_ask(ask: Any, batch: bool, label: str, structure: Any) -> str:
    """A verdict's question: asked as a numbered list (``cli._axis_walk``), or with ``--batch`` its default with a
    line naming the flag; the MD supercell question stops under ``--batch`` unless answered (ruling 11 "sure", as the
    engine's edge stores it), with the flag that runs on the frame."""
    from mace.codes import cli
    from mace.codes.handoff import MD_SUPERCELL_STOP, _supercell_copies
    flag = ASK_FLAGS.get(ask.id, "--" + ask.id.replace("_", "-"))
    if batch:
        if ask.id == "md_supercell":
            raise _Stop(MD_SUPERCELL_STOP.format(m=_supercell_copies(structure), child=label)
                        + MD_SUPERCELL_FLAG.format(flag=flag))
        _say(ASK_DEFAULT.format(flag=flag, value=ask.default))
        return ask.default
    from mace.utils.piped_answers import read_answer
    from mace.utils.ui import print as write
    got = {ask.id: ask.default}
    write(cli._escape(ask.question))
    try:
        cli._axis_walk([(ask.id, ask.id.replace("_", " "), [(c, c) for c in ask.choices])], got, 0, label,
                       read_answer, write)
    except cli._Refused as exc:
        raise _Stop(str(exc))
    return got[ask.id]


def stop_for_insert(verdict: Any, backend: Any, kind: str, path: Path) -> None:
    """A FREQ whose geometry is reoptimized first (the verdict's insert ``OPT@<code>``): the OPT is named, nothing is
    written (the workflow inserts that step; a single follow-up writes one input)."""
    if any(i.startswith("OPT@") for i in verdict.inserts):
        from mace.codes.handoff import FREQ_REOPTIMIZE
        raise _Stop(FREQ_FIRST.format(note=FREQ_REOPTIMIZE.format(child=backend.label), code=backend.name, run=path))
