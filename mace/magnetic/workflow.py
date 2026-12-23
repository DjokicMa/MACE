"""Several magnetic orderings in one workflow (MAG-SPEC §12.2): the declaration a spec gives, the branches of each
structure, the Nonmagnetic calculation's default and the job count before anything is submitted.

Only orderings MACE enumerated enter here (round 253): the rule of ``inputs.magnetic`` (form 1), studies MACE wrote
(form 2), and the files of one MACE study listed as files. A magnetic CIF no study lists is an ordinary input.

``structures`` plans every structure of a spec and returns what the plan keeps under ``plan["magnetic"]`` (the run
name of each structure is its key; ``branches`` maps the branch number, from 1, to the ordering's id), the lines the
check prints, and ``Refused`` with the sentence for a declaration MACE does not run. ``count`` gives the count line of
a plan. Nothing here names a code: a code's cell and texts come from the converters' own functions.

Standard library at import; ``mace.magnetic``'s modules, numpy and spglib inside the functions.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

__all__ = ["Refused", "Planned", "choice_available", "default_with_nm", "nm_electrons", "nm_runs", "check_choice",
           "structures", "count", "RULE_ALL", "RULE_LOWEST", "CHOICE_KEYS", "STUDIES_KEY"]

RULE_ALL = "all"
RULE_LOWEST = "lowest"
CHOICE_KEYS = ("rule", "within_mev", "if_lowest_changed")
IF_LOWEST_CHANGED = ("continue", "hold")
STUDIES_KEY = "studies"
STUDY_SCHEMA = "mace.magnetic-study/1"

NEEDS_V2 = 'inputs.magnetic needs a version 2 spec ("version": 2)'
NOT_BOTH = "inputs.magnetic: give a rule (order, …) or studies, not both"
UNKNOWN_KEY = "inputs.magnetic: unknown key(s) {keys} (allowed: {allowed})"
NOT_A_MAPPING = 'inputs.magnetic: a rule {"order": ..., ...} or {"studies": [PATH, ...]}'
NO_ORDER = ("inputs.magnetic.order: give the order of every structure (nonmagnetic, ferromagnetic, antiferromagnetic "
            "or ferrimagnetic)")
NOT_CIF = ('inputs.magnetic: orderings start from structure files ("type": "cif"); a d12 start runs its decks as '
           'they are')
STUDIES_LIST = "inputs.magnetic.studies must be a non-empty list of paths to magnetic_orderings.json files"
STUDY_MISSING = "inputs.magnetic.studies: {path} not found"
STUDY_NOT_ONE = "inputs.magnetic.studies: {path} is not a magnetic study (mace.magnetic-study/1)"
STUDY_EMPTY = "inputs.magnetic.studies: {path} lists no ordering"
STUDY_TWICE = "inputs.magnetic.studies lists {path} twice"
NOTHING = "inputs.magnetic: {file}: {text}"
NONE_CHOSEN = 'inputs.magnetic: {file}: {text}; give "pick": "all" or "first:N"'
ODD_NM = "inputs.magnetic.with_nm: {file}: {reason}"
SEVERAL_NEED_CHOICE = ('inputs.magnetic gives several orderings: add "magnetic_choice" to the first step '
                       '({"rule": "lowest"} continues with the lowest, {"rule": "all"} carries every ordering through)')
LOWEST_NOT_BUILT = ('steps.{key}.magnetic_choice: the rule "lowest" is not built into this version; use '
                    '{{"rule": "all"}}, or continue by hand (mace database --action orderings --select lowest '
                    '--copy-to DIR)')
CHOICE_FIRST_ONLY = "steps.{key}.magnetic_choice: only the first step chooses among the orderings"
CHOICE_SHAPE = 'steps.{key}.magnetic_choice: {{"rule": "lowest" or "all", "within_mev": N, "if_lowest_changed": ...}}'
CHOICE_UNKNOWN = "steps.{key}.magnetic_choice: unknown key(s) {keys} (allowed: {allowed})"
CHOICE_RULE = 'steps.{key}.magnetic_choice.rule must be "lowest" or "all"'
CHOICE_MEV = "steps.{key}.magnetic_choice.within_mev must be a number of 0 or more (meV per formula unit)"
CHOICE_CHANGED = 'steps.{key}.magnetic_choice.if_lowest_changed must be "continue" or "hold"'
CHOICE_WITH_LOWEST = 'steps.{key}.magnetic_choice.{k}: only with the rule "lowest"'
CHOICE_NO_ORDERINGS = ("steps.{key}.magnetic_choice: no input gives several orderings (inputs.magnetic, or the files "
                       "of one magnetic study)")
TAU_REFUSED = ("a fitted relaxation time (a TAU step) cannot be part of a workflow with several orderings; give "
               "TRANSPORT a relaxation time, or run it from the chosen ordering")
ARRAYS_REFUSED = ("execution.job_arrays: the first step of a workflow with several orderings writes one folder and "
                  "one job per ordering, not a job array")
SAMPLE_REFUSED = ("steps.{key}.handoff.frame: sampled frames cannot be part of a workflow with several orderings "
                  "(each ordering is already a branch)")
LISTED_NEEDS_V2 = ("inputs.files: {first} and {second} are two orderings of one magnetic study: running them side by "
                   'side needs a version 2 spec ("version": 2)')
NO_NM = "{name}: no nonmagnetic calculation: its cell holds an odd number of electrons"
LISTED = ("{name}: {n} orderings of one study listed as files: each runs through every step (give the study, "
          "inputs.magnetic.studies, to continue with the lowest)")
STUDY_LINE = "{name}: {ids} (the study {path})"
MESH_NOTE = ("{key} sets an explicit k mesh and the orderings do not share one cell ({cells}): each is sampled with "
             "that mesh, so their energies are compared at different k densities")
EVERY_ORDERING = "Every ordering runs through every step."
EXECUTE_ARRAYS = ("--array: the first step of a workflow with several orderings writes one folder and one job per "
                  "ordering, not a job array")
STUDY_UNREADABLE = "{name}: {path} is not a magnetic study it can read (mace.magnetic-study/1)"
NOT_PLANNED_SO = ("{name}: the orderings planned now ({now}) are not the ones the plan lists ({listed}); write the "
                  "plan again (mace workflow --spec ... --write-plan)")
NOT_WRITTEN = "not every ordering's input was written"
NO_NM_SOURCE = "{name}: the nonmagnetic calculation needs the study's structure file {file}, which is not beside it"
#: a follow-up deck of an ordering written without the ordering's starting spins (MAG-SPEC §12.3 item 7; ``why`` is
#: the converter's reason)
NOT_CARRIED = "the ordering's starting spins were not carried: {why}"


class Refused(ValueError):
    """A declaration MACE does not run; the message is the check's sentence."""


def choice_available() -> bool:
    """Whether the choice among branches is built in (``mace.magnetic.choice`` imports)."""
    try:
        import importlib
        importlib.import_module("mace.magnetic.choice")
    except ImportError:
        return False
    return True


def default_with_nm() -> bool:
    """The Nonmagnetic calculation's default under the rule "lowest": on when a run that ended nonmagnetic counts
    as the nonmagnetic state and the workflow writes it first (``states.ALL_ORDERINGS_LOSE``, ruled (c) in round
    242)."""
    from mace.magnetic import states
    return states.ALL_ORDERINGS_LOSE == "nm_first"


def nm_electrons(structure: Any, code: Optional[str] = None, charge: Any = 0) -> int:
    """The electron count of the cell a code's Nonmagnetic input computes for ``structure``, less ``charge``: the
    primitive cell of a periodic 3D structure (CRYSTAL builds it from the deck's group, Quantum ESPRESSO's writer
    writes it by default; both measured on MnO), the cell as given below 3D. The parity is that of the sum of the
    atomic numbers, which pseudopotentials and effective core potentials do not change."""
    numbers = [int(z) for z in structure.numbers]
    if getattr(structure, "periodicity", 3) == 3:
        try:
            import spglib
            atoms = structure.to_ase()
            found = spglib.find_primitive((atoms.cell[:], atoms.get_scaled_positions(), numbers), symprec=1e-5)
            if found is not None:
                numbers = [int(z) for z in found[2]]
        except Exception:  # boundary: without spglib, or a cell it cannot reduce: the cell as given
            pass
    return int(sum(numbers) - float(charge or 0))


def nm_runs(structure: Any, code: Optional[str] = None, charge: Any = 0) -> bool:
    """Whether a Nonmagnetic calculation of ``structure`` can exist: its cell holds an even number of electrons."""
    return nm_electrons(structure, code, charge) % 2 == 0


def check_choice(key: str, value: Any, *, first: bool) -> Dict[str, Any]:
    """The step key ``magnetic_choice`` checked: ``{}`` is the rule "lowest"; "lowest" is refused while
    ``choice_available()`` is false. Returns the plan's form ``{"rule", "within_mev", "if_lowest_changed"}``."""
    if not first:
        raise Refused(CHOICE_FIRST_ONLY.format(key=key))
    if not isinstance(value, Mapping):
        raise Refused(CHOICE_SHAPE.format(key=key))
    unknown = sorted(set(value) - set(CHOICE_KEYS))
    if unknown:
        raise Refused(CHOICE_UNKNOWN.format(key=key, keys=", ".join(unknown), allowed=", ".join(CHOICE_KEYS)))
    rule = value.get("rule", RULE_LOWEST)
    if rule not in (RULE_LOWEST, RULE_ALL):
        raise Refused(CHOICE_RULE.format(key=key))
    mev = value.get("within_mev")
    if mev is not None and (isinstance(mev, bool) or not isinstance(mev, (int, float)) or mev < 0):
        raise Refused(CHOICE_MEV.format(key=key))
    changed = value.get("if_lowest_changed")
    if changed is not None and changed not in IF_LOWEST_CHANGED:
        raise Refused(CHOICE_CHANGED.format(key=key))
    if rule == RULE_ALL:
        for k in ("within_mev", "if_lowest_changed"):
            if value.get(k) is not None:
                raise Refused(CHOICE_WITH_LOWEST.format(key=key, k=k))
    elif not choice_available():
        raise Refused(LOWEST_NOT_BUILT.format(key=key))
    return {"rule": rule, "within_mev": mev, "if_lowest_changed": changed or "continue"}


class Planned:
    """What ``structures`` gives: ``request`` (the rule's keys, or None), ``structures`` (run name -> the plan's
    entry), ``lines`` (printed by the check before the count line), ``notes`` (each printed as "Note: ..."),
    ``paths`` (run name -> the input files of that structure) and ``cells`` (run name -> the cell multiples of its
    branches)."""

    def __init__(self):
        self.request: Optional[Dict[str, Any]] = None
        self.structures: Dict[str, Dict[str, Any]] = {}
        self.lines: List[str] = []
        self.notes: List[str] = []
        self.paths: Dict[str, List[str]] = {}
        self.cells: Dict[str, List[int]] = {}

    def branched(self) -> List[str]:
        """The run names of the structures with more than one branch."""
        return [k for k, v in self.structures.items() if len(v["branches"]) > 1]

    def to_plan(self) -> Dict[str, Any]:
        return {"request": self.request, "structures": self.structures}


def parse(raw: Any, base_dir: Path) -> Dict[str, Any]:
    """``inputs.magnetic`` as given, its form checked: ``{"rule": {...}}`` or ``{"studies": [absolute paths]}``
    (each a study file that lists at least one ordering)."""
    from mace.magnetic import study
    if not isinstance(raw, Mapping) or not raw:
        raise Refused(NOT_A_MAPPING)
    allowed = tuple(study._FIELDS) + (STUDIES_KEY,)
    unknown = sorted(set(raw) - set(allowed))
    if unknown:
        raise Refused(UNKNOWN_KEY.format(keys=", ".join(unknown), allowed=", ".join(allowed)))
    if STUDIES_KEY not in raw:
        return {"rule": dict(raw)}
    if len(raw) > 1:
        raise Refused(NOT_BOTH)
    paths = raw[STUDIES_KEY]
    if not isinstance(paths, list) or not paths or not all(isinstance(p, str) and p for p in paths):
        raise Refused(STUDIES_LIST)
    out: List[str] = []
    for p in paths:
        f = (Path(base_dir) / p).resolve()
        if not f.is_file():
            raise Refused(STUDY_MISSING.format(path=p))
        data = _read_study(f)
        if data is None:
            raise Refused(STUDY_NOT_ONE.format(path=p))
        if not data.get("orderings"):
            raise Refused(STUDY_EMPTY.format(path=p))
        if str(f) in out:
            raise Refused(STUDY_TWICE.format(path=p))
        out.append(str(f))
    return {"studies": out}


def _read_study(path: Path) -> Optional[Dict[str, Any]]:
    try:
        data = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) and data.get("schema") == STUDY_SCHEMA else None


def listed_groups(files: Sequence[Path]) -> List[List[Path]]:
    """The ``.mcif`` files of ``files`` that one MACE study lists, two or more per study (``study.find``), in the
    order given; a magnetic CIF no study lists, or one study's single file, is left to the same-name rule."""
    from mace.magnetic import study
    groups: Dict[str, List[Path]] = {}
    for f in files:
        if Path(f).suffix.lower() != ".mcif":
            continue
        found = study.find(f)
        if found is None or not found[0].get("study"):
            continue
        groups.setdefault(str(found[0]["study"]), []).append(Path(f))
    return [g for g in groups.values() if len(g) > 1]


def study_material(path: Any) -> str:
    """The ``material`` of a study file (its folder's name when the file names none)."""
    data = _read_study(Path(path)) or {}
    return str(data.get("material") or Path(path).parent.name)


def _shown(path: Any, base_dir: Path) -> str:
    try:
        return Path(os.path.relpath(str(path), str(base_dir))).as_posix()
    except ValueError:
        return str(path)


def _multiple(entry: Mapping[str, Any]) -> int:
    m = entry.get("multiple")
    return int(m) if isinstance(m, (int, float)) and m else 1


def structures(*, rule: Optional[Mapping[str, Any]], studies: Sequence[str], files: Sequence[Path],
               listed: Sequence[Sequence[Path]], run_name: Callable[[Any], str], code: str, first_type: str,
               choice: Optional[Mapping[str, Any]], charge: Any = 0, base_dir: Path = Path("."),
               width: int = 80, kind: Optional[str] = None) -> Planned:
    """Plan every structure of a spec (MAG-SPEC §12.2): ``rule`` (form 1) over the structure files ``files`` by the
    batch rule (``mace.magnetic.cli.plan_folder``), the ``studies`` (form 2, absolute paths) and the ``listed``
    groups (one study's files). ``run_name``: the run name of an input path (a study file's: its run name among the
    request's inputs). ``choice``: the first step's ``magnetic_choice`` (``check_choice``'s form) or None. ``kind``:
    the dimensionality the CIF conversion's settings type, else each file's own. Raises ``Refused``."""
    from mace.magnetic import cli as mcli
    from mace.magnetic import study, texts
    out = Planned()
    lowest = bool(choice) and choice.get("rule") == RULE_LOWEST

    def add(name: str, source: Any, ids: Sequence[str], gated: bool, paths: Sequence[Any], cells: Sequence[int]):
        out.structures[name] = {"source": str(source),
                                "study_file": "step_001_%s/%s/%s" % (first_type, name, study.STUDY_FILE),
                                "branches": {str(i + 1): str(x) for i, x in enumerate(ids)},
                                "gated": bool(gated and len(ids) > 1)}
        out.paths[name] = [str(p) for p in paths]
        out.cells[name] = list(cells)

    if rule is not None:
        given_nm = "with_nm" in rule
        mapping = {"magnetic_" + k: v for k, v in rule.items()}
        if not given_nm:
            mapping["magnetic_with_nm"] = False
        try:
            request = study.Request.from_mapping(mapping)
        except study.Refused as e:
            raise Refused("inputs.magnetic: %s" % e)
        if request is None or request.order == "not-set":
            raise Refused(NO_ORDER)
        try:
            folder = mcli.plan_folder(list(files), request, code=code,
                                      read=lambda p: mcli.searched_structure(p, kind))
        except study.Refused as e:
            raise Refused("inputs.magnetic: %s" % e)
        for row in folder.rows:
            if row.status == "nothing":
                raise Refused(NOTHING.format(file=row.file, text=row.text))
            if row.status == "none_chosen":
                raise Refused(NONE_CHOSEN.format(file=row.file, text=row.text))
        out.request = dict(rule)
        table = mcli.folder_lines(folder, width)
        closing = texts.T33["closing"].split("{", 1)[0]           # the converter's "This writes ..." is the count's
        cut = next((i for i, line in enumerate(table) if line.startswith(closing)), len(table))
        out.lines += table[:cut]
        for row in folder.rows:
            if row.status != "orderings":
                continue
            name = run_name(row.path)
            ids = list(row.ids)
            st = row.study
            wants_nm = bool(rule.get("with_nm")) if given_nm else (lowest and default_with_nm())
            if st is not None and st.asks and not st.plain:
                n = nm_electrons(st.structure, code, charge)
                if given_nm and wants_nm and n % 2:
                    raise Refused(ODD_NM.format(file=row.file, reason=texts.T24.format(n=n)))
                if not given_nm and wants_nm:
                    if n % 2:
                        out.lines.append(NO_NM.format(name=name))
                    elif "NM" not in ids:
                        ids.append("NM")
            cells = [_multiple(o) for o in row.picked if o.get("cls") != "nonmagnetic"]
            add(name, row.path, ids, lowest, [row.path], cells)
    for f in studies:
        data = _read_study(Path(f)) or {}
        name = run_name(f)
        ids = [str(o["id"]) for o in data.get("orderings", [])]
        add(name, f, ids, lowest, [f], [_multiple(o) for o in data.get("orderings", []) if o.get("structure")])
        out.lines.append(STUDY_LINE.format(name=name, ids=", ".join(ids), path=_shown(f, base_dir)))
    for group in listed:
        found = [study.find(p) for p in group]
        data = found[0][0]
        ids = [str(o[1]["id"]) for o in found]
        order = [str(o.get("id")) for o in data.get("orderings", [])]
        ids.sort(key=lambda x: order.index(x) if x in order else len(order))
        name = run_name(group[0])
        source = Path(group[0]).parent.parent / study.STUDY_FILE
        if not source.is_file():
            pointer = study._read_json(Path(group[0]).parent / study.POINTER_FILE, study.POINTER_SCHEMA) or {}
            entry = (pointer.get("inputs") or {})
            entry = entry.get(Path(group[0]).name) or entry.get("*") or {}
            if entry.get("study_file"):
                source = (Path(group[0]).parent / entry["study_file"]).resolve()
        add(name, source, ids, False, group, [_multiple(o[1]) for o in found])
        out.lines.append(LISTED.format(name=name, n=len(ids)))
    return out


def mesh_note(planned: Planned, first_key: str, explicit_mesh: bool) -> Optional[str]:
    """The Note of an explicit k mesh in the first step when the orderings' cells differ, else None."""
    if not explicit_mesh:
        return None
    sizes = sorted({c for name in planned.branched() for c in planned.cells.get(name, [])})
    if len(sizes) < 2:
        return None
    return MESH_NOTE.format(key=first_key, cells=", ".join("%dx" % c for c in sizes))


def _steps(sequence: Sequence[str]) -> int:
    """The jobs of one chain: one per step, and the DOSS the engine adds for a TRANSPORT with no DOSS before it."""
    n = len(sequence)
    bases = [str(t).rstrip("0123456789") for t in sequence]
    if "TRANSPORT" in bases and "DOSS" not in bases[:bases.index("TRANSPORT")]:
        n += 1
    return n


def _plural(n: int, word: str, words: Optional[str] = None) -> str:
    return "%d %s" % (n, word if n == 1 else (words or word + "s"))


def count(plan: Mapping[str, Any]) -> str:
    """The count line of a plan with ``plan["magnetic"]`` (MAG-SPEC §12.2 "The count"), before anything is
    submitted: the rule "all" gives every branch every step; under "lowest" a gated structure's first-step runs and
    then the later steps of what continues (one ordering of each, at most all of them)."""
    mag = plan.get("magnetic") or {}
    structs = mag.get("structures") or {}
    seq = list(plan.get("workflow_sequence") or [])
    n = _steps(seq)
    later = n - 1
    first = "%s_1" % seq[0] if seq else None
    rule = (((plan.get("step_configurations") or {}).get(first) or {}).get("magnetic_choice") or {}).get("rule")
    sources = set()
    for name, s in structs.items():
        sources.add(os.path.realpath(str(s.get("source"))))
    plain = 0
    for f in ((plan.get("input_files") or {}).get("cif") or []):
        if os.path.realpath(str(f)) in sources or listed_file(f, structs):
            continue
        plain += 1
    total = len(structs) + plain
    gated = {k: v for k, v in structs.items() if v.get("gated") and rule == RULE_LOWEST}
    rest = {k: v for k, v in structs.items() if k not in gated}
    rest_jobs = sum(len(v.get("branches") or {}) * n for v in rest.values()) + plain * n
    tail = "not counting resubmitted jobs"
    if not gated:
        orderings = sum(len(v.get("branches") or {}) for v in structs.values())
        parts = ["%s × %s" % (_plural(orderings, "ordering"), _plural(n, "step"))] if structs else []
        if plain:
            parts.append("%s without orderings × %s" % (_plural(plain, "structure"), _plural(n, "step")))
        return "Jobs: %d (%s: %s; %s)" % (rest_jobs, _plural(total, "structure"), ", ".join(parts), tail)
    firsts = sum(len(v["branches"]) for v in gated.values())
    nms = sum(1 for v in gated.values() for x in v["branches"].values() if x == "NM")
    low = firsts + later * len(gated) + rest_jobs
    high = firsts + later * firsts + rest_jobs
    each = "one ordering continues" if len(gated) == 1 else "one ordering of each structure continues"
    if nms:
        what = "%s and %s" % (_plural(firsts - nms, "ordering"),
                              "the nonmagnetic calculation" if nms == 1 else "%d nonmagnetic calculations" % nms)
        runs = "%d first-step runs (%s), then %s for each one that continues" % (firsts, what, _plural(later, "step"))
    else:
        runs = "%d first-step runs, then %s for each ordering that continues" % (firsts, _plural(later, "step"))
    if rest_jobs:
        runs += ", and %d jobs of the other structures" % rest_jobs
    return "Jobs: %d if %s, at most %d (%s: %s; %s)" % (low, each, high, _plural(total, "structure"), runs, tail)


def listed_file(path: Any, structs: Mapping[str, Mapping[str, Any]]) -> bool:
    """Whether ``path`` is one of a listed study's files (a structure whose source is that study file)."""
    if Path(str(path)).suffix.lower() != ".mcif":
        return False
    from mace.magnetic import study
    found = study.find(path)
    if found is None:
        return False
    sid = found[0].get("study")
    for s in structs.values():
        src = Path(str(s.get("source")))
        if src.name == study.STUDY_FILE and (_read_study(src) or {}).get("study") == sid:
            return True
    return False


# --- the fan-out at the first step (MAG-SPEC §12.3) --------------------------------------------------------------

def branched(structure: Mapping[str, Any]) -> bool:
    """Whether a structure of ``plan["magnetic"]["structures"]`` runs as branches (more than one entry)."""
    return len(structure.get("branches") or {}) > 1


def branch_job(run_name: str, first_type: str, i: int) -> str:
    """A CRYSTAL branch's folder and job, named as the engine names a branch child: ``<core>_<type lower><n>_f<i>``
    (``NiO_sp_f2``); ``<core>`` is the engine's stem of the run name."""
    from mace.workflow.engine import WorkflowEngine
    core = WorkflowEngine.extract_core_material_name(None, run_name)
    base = str(first_type).rstrip("0123456789")
    num = str(first_type)[len(base):]
    suffix = "_%s%s" % (base.lower(), num if num and int(num) > 1 else "")
    return "%s%s_f%d" % (core, suffix, i)


def display(study_data: Mapping[str, Any], entry: Mapping[str, Any]) -> Dict[str, Any]:
    """The display copy a branch row keeps in ``settings_json.magnetic`` (the authority is what ``study.find``
    reads from the files)."""
    parent = study_data.get("parent") or {}
    return {"study": study_data.get("study"), "id": entry.get("id"), "class": entry.get("class"),
            "fingerprint": entry.get("fingerprint"), "multiple": entry.get("multiple"),
            "parent_space_group": parent.get("space_group")}


def nm_source(structure: Mapping[str, Any], study_data: Mapping[str, Any]) -> Optional[Path]:
    """The structure file of the ``NM`` entry (no ``.mcif``): the plan's CIF for a rule, else the study's source
    file beside the study the plan names or one folder up (the tree ``mace convert`` writes)."""
    src = Path(str(structure.get("source")))
    if src.suffix.lower() in (".cif", ".mcif"):
        return src
    name = ((study_data.get("source") or {}).get("file")) or ""
    origin = Path(str((study_data.get("copied_from") or {}).get("file") or src))
    for folder in (src.parent, src.parent.parent, origin.parent, origin.parent.parent):
        if name and (folder / name).is_file():
            return folder / name
    return None


def code_input(code: str, kind: str, options: Optional[Mapping[str, Any]], path: Path, parent: Path, *,
               material: str, tag: Optional[str], spin_off: bool = False,
               before: Optional[Callable[[Path], Any]] = None) -> Tuple[Path, List[Path]]:
    """Another code's first-step input of one ordering, written by that code's own writer as ``mace convert --code``
    resolves it (the options checked by the code's schema, the material ``material``) and named by the name its
    backend builds, ``tag`` last (``"f2"``: ``run_name(...) + "_f2"``, the engine's branch name); into the folder of
    that name under ``parent`` (no ``tag``: ``parent/<material>``, where the flat path writes). ``before(folder)``
    runs once the folder exists and before anything is written in it (the pointer). Returns (folder, written)."""
    from mace import codes
    from mace.codes import cli as code_cli, schema
    backend = codes.get(code)
    source, detected, _, _ = code_cli._source(Path(path), code, backend)
    method_class = code_cli._method_class(backend)
    n = sum(detected) if detected is not None else getattr(source, "periodicity", 3)
    sel = code_cli._selection(code, kind, None, method_class, n)
    by_key = {s.key: s for s in schema.specs_for(sel)}
    typed = {k: schema.coerce(by_key[k], v, source="plan") for k, v in (options or {}).items() if k in by_key}
    if spin_off:
        typed["spin.polarized"] = False
    _, specs_, _, resolved, refusals, method = code_cli._resolve_run(backend, code, kind, method_class, n, typed,
                                                                     None, None)
    if refusals:
        raise Refused("; ".join(refusals))
    calc = code_cli._calc(backend, code, kind, method, specs_, resolved, material)
    structure = code_cli._structure(source, code_cli._pbc(detected, n), name=Path(path).name)
    name = code_cli.run_name(backend, calc, {k: r.value for k, r in resolved.items()}, structure, tag=tag)
    folder = Path(parent) / (name if tag else material)
    folder.mkdir(parents=True, exist_ok=True)
    if before is not None:
        before(folder)
    written = [Path(p) for p in backend.write_input(calc, folder, structure=structure, job_name=name)]
    return folder, [p for p in written if backend.claims_input(p, p.read_text(errors="replace"))]
