"""Batch Setup (PLAN_submit T6-T8): many decks at once, through the CLI's
own batch routes, each follow-up keeping its own parent's settings.

1. **Scan** a folder: CIFs (new calculations), completed runs that need a
   follow-up (with eligibility: not already beside, in an earlier
   ``batch_*/batch.json``, in a database or next in a workflow plan; FREQ only
   from a converged OPT), or failed runs (with what can be done).
2. **Plan**: the template is a set of Setup answers (only what the user
   changed), applied to each file on its own through ``setup.run_setup``
   (each parent staged and asked separately, so its functional, basis and
   settings stay its own); an override changes one file only. The SOC
   keys of the CLI's settings file ("soc", "soc_ecp", ...; Setup's SOC
   section) come as ``template_patches`` (and ``override_patches`` per file),
   written into each file's options as Setup writes them.
3. **Write** ``batch_<calc>_<date>/``: ``options/`` (the CLI's saved answers,
   one file per CIF group or per parent, plus ``template.json``), ``inputs/``
   (cif2d12's CIF groups), ``decks/`` (what the commands write),
   ``commands.sh`` (every command, shell-quoted: ``bash commands.sh``
   re-creates the decks) and ``batch.json`` (the GUI's record). Nothing
   outside the batch folder is written; a replaced deck keeps a ``.bak``.

Another code (``code``: Quantum ESPRESSO, LAMMPS; round 70 Q7 a) batches
CIFs only: the template is that code's Setup form as its options file
(``code_template``), each file is previewed with ``mace convert --code
<code> --preview``, and Write makes ``batch_<code>_<calc>_<date>/`` with
``options/template.json``, ``inputs/`` (the CIFs), the inputs themselves,
``commands.sh`` (one ``mace convert --code ... --cif-dir`` line) and
``batch.json``.

Files that share a name get a run name of their own (``mace.core.names``,
settled before anything is written): a structure batch is keyed by the
material name (``slab/NiO.cif`` and ``bulk/NiO.cif`` run as ``NiO-slab`` and
``NiO-bulk``), a follow-up batch by the parent's file name (``A/NiO.out`` and
``B/NiO.out`` run as ``NiO_A`` and ``NiO_B``). The run name replaces the stem in
every file the batch writes for that file; ``batch.json`` keeps the rows
(``names``).

A magnetic order rule (MAG-SPEC §11.2): the Magnetic order rows of "Settings
for all files" are one rule for every structure (``magnetic_fields``), never a
Setup answer of one file. The Preview plans the selection once under the rule
(``mace.magnetic.cli.plan_folder``: each file's Magnetic, Writes and Symmetry
left, and the closing line); each settings file gets the rule's saved keys and
each command its flags (``--magnetic-order not-set`` without a rule); the
studies land in ``decks/<name>/<ID>/`` and ``batch.json`` records the rule.
"""
from __future__ import annotations

import difflib
import hashlib
import json
import os
import re
import secrets
import shlex
import shutil
import sqlite3
import tempfile
import threading
import time
from collections import OrderedDict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from . import clirun
from . import setup as S
from . import tasks as gui_tasks
from .submit import SubmitConflict, SubmitError, path_ok

NAME_RE = re.compile(r"^[A-Za-z0-9._+-]{1,80}$")
MAX_FILES = 5000
MAX_DEPTH = 3
FOLLOWUPS = ("SP", "OPT", "FREQ",
             "BAND", "DOSS", "TRANSPORT", "CHARGE", "POTENTIAL", "ORBITALS", "COOP", "XFAC", "SPOLBP")
D3_TYPES = ("BAND", "DOSS", "TRANSPORT", "CHARGE", "POTENTIAL", "ORBITALS", "COOP", "XFAC", "SPOLBP")
BUCKET_TYPE = {"complete": "OPT", "completesp": "SP", "completefreq": "FREQ", "completeband": "BAND",
               "completedoss": "DOSS", "completetransport": "TRANSPORT", "completecharge_potential": "CHARGE+POTENTIAL",
               "completeorbitals": "ORBITALS", "completecoop": "COOP", "completexfac": "XFAC", "completespolbp": "SPOLBP",
               "completeproperties": "PROPERTIES", "completeelastic": "ELASTIC",
               "completeeos": "EOS", "completeqha": "QHA", "completecphf": "CPHF"}
ERROR_BUCKETS = ("too_many_scf", "memory", "quota", "time", "geometry_small_dist", "shrink_error", "linear_basis",
                 "scratch", "opt_unconverged", "stopped", "potential", "screened_hybrid_odd",
                 "screened_hybrid_spin", "orbitals_no_files",
                 "cube_empty", "unknown", "ongoing")
FAILED_ROUTE = {
    "time": "Timed out: set up a restart from its last geometry with opt2d12 (OPT), or submit again with a longer walltime",
    "opt_unconverged": "Optimization did not converge: set up an OPT from its last geometry with opt2d12",
    "too_many_scf": "SCF did not converge: change FMIXING / smearing in Setup and set it up again",
    "memory": "Out of memory: submit again with more memory per core (mace submit -i)",
    "screened_hybrid_odd": ("HSE-type hybrid crashed on an odd-electron open-shell system: more memory won't help; "
                            "change the functional (PBE0 or PBEsol0 converged on such systems)"),
    "screened_hybrid_spin": ("HSE-type hybrid crashed on a high-spin open-shell state: more memory won't help; "
                             "change the functional (PBEsol0-3c converged where HSEsol-3c crashed)"),
    "ongoing": "No end marker: still running, or stopped without a message",
    "orbitals_no_files": "ORBITALS ended without writing its Molden files: check the ORBITALS records of its .d3",
    "cube_empty": "Charge/potential run wrote an empty cube file (e.g. ECH3 from a two-component molecule)",
}


#: Batch Setup of another code (round 70 Q7 a): new inputs from CIFs; its follow-ups are set up one at a time
#: (provisional words)
FOLLOWUP_OTHER = "Follow-up batches of {products} runs: set up one at a time (Calculation Setup on the run)"


class BatchError(SubmitError):
    pass


def other_code(code: Any) -> Optional[str]:
    """``code`` when it names a registered code other than the default one (its batch writes through ``mace convert
    --code``); None for none or the default code (CRYSTAL's batch)."""
    from mace import codes
    if not code or code == codes.code_or_default(None):
        return None
    try:
        entry = codes.entry(str(code))
    except codes.UnknownCode as exc:
        raise BatchError(str(exc))
    if entry.hidden:
        raise BatchError(f"{entry.label} runs inside MACE: Batch Setup writes inputs only for the codes mace convert "
                         "--help lists")
    return str(code)


def product(code: str) -> str:
    from mace import codes
    return codes.entry(code).display_name


def followup_other() -> str:
    """Why the follow-up and failed-run lists are CRYSTAL's: every other listed code by its product name."""
    from mace import codes
    default = codes.code_or_default(None)
    names = [codes.entry(n).display_name for n in codes.names() if n != default and not codes.entry(n).hidden]
    return FOLLOWUP_OTHER.format(products=" and ".join(names))


def _rel(root: Path, p: Path) -> str:
    return p.relative_to(root).as_posix()


# ------------------------------------------------------------------ scan
def bucket(p: Path) -> str:
    from .submit import out_bucket
    return out_bucket(p)


def _walk(folder: Path, pattern: str, recursive: bool) -> List[Path]:
    out: List[Path] = []

    def rec(d: Path, depth: int):
        try:
            entries = sorted(d.iterdir())
        except OSError:
            return
        for p in entries:
            if len(out) >= MAX_FILES:
                return
            if p.name.startswith(".") or p.is_symlink():
                continue
            if p.is_dir():
                if recursive and depth < MAX_DEPTH and not p.name.startswith("batch_"):
                    rec(p, depth + 1)
            elif p.match(pattern):
                out.append(p)
    rec(folder, 0)
    return out


# what opt2d3 refuses for a molecule (CRYSTALOptToD3.molecule_refusal; CRYSTAL23 manual pp.309, 320)
PERIODIC_ONLY = {"BAND": "CRYSTAL computes no bands for 0D", "DOSS": "CRYSTAL computes no DOSS for 0D",
                 "TRANSPORT": "transport comes from the bands", "COOP": "CRYSTAL computes no COOP or COHP for 0D",
                 "XFAC": "structure factors are a crystal's (CRYSTAL23 manual, p. 357)"}


def is_molecule(p: Path) -> bool:
    """A MOLECULE run: dimensionality 0 as the one reader reads the output (mace/codes/crystal/dimensionality.py)."""
    from mace.codes.crystal.dimensionality import of_output
    return of_output(p)[0] == 0


def followup_mode(calc: str) -> str:
    return "opt2d3" if calc in D3_TYPES else "opt2d12"


def followup_names(out: Path, calc: str) -> List[str]:
    """Glob patterns of the deck/output a follow-up of ``calc`` gets beside
    its parent (spike S4: opt2d12 writes <stem>_<calc>_<functional>_optimized.d12,
    opt2d3 writes <base>_<calc>.d3)."""
    if calc in D3_TYPES:
        base = S.d3_base(out.stem)
        c = calc.lower()
        return [f"{base}_{c}.d3", f"{base}_{c}.out", f"{base}_{c}[0-9]*.d3"]
    c = calc.lower()
    return [f"{out.stem}_{c}_*.d12", f"{out.stem}_{c}_*.out"]


def earlier_batches(folder: Path, root: Path) -> Dict[str, List[Dict[str, Any]]]:
    """{parent rel: [{calc, batch, deck_rel, state}]} from batch_*/batch.json below ``folder``."""
    from . import roots as gui_roots
    out: Dict[str, List[Dict[str, Any]]] = {}
    for bj in list(folder.glob("batch_*/batch.json")) + list(folder.glob("*/batch_*/batch.json"))[:200]:
        try:
            data = json.loads(bj.read_text())
        except (OSError, ValueError):
            continue
        for parent, deck in (data.get("parents") or {}).items():
            deck_p = root / str(deck)
            if gui_roots.recorded(root.resolve(), deck_p.with_suffix(".out"))[0] is None:
                continue                         # a deck the batch.json names outside the open folder, or hidden
            state = "written" if deck_p.exists() else "missing"
            if deck_p.with_suffix(".out").exists():
                state = "completed" if bucket(deck_p.with_suffix(".out")).startswith("complete") else "has an output"
            elif (data.get("job_ids") or {}).get(deck):
                state = f"submitted: {data['job_ids'][deck]}"
            out.setdefault(parent, []).append({"calc": data.get("calc"), "batch": bj.parent.name, "deck_rel": deck,
                                               "state": state})
    return out


def db_children(folder: Path) -> Dict[str, List[Tuple[str, str]]]:
    """{parent .out realpath: [(calc_type, status)]} of child calculations in
    the folder's materials.db and its workflow context databases (read-only):
    a row whose output is the parent names its material; every other row of
    that material is a child. A Builder screen's row (code "mlip") is a
    screening record, never a child (a database without the code column has
    none)."""
    out: Dict[str, List[Tuple[str, str]]] = {}
    dbs = [folder / "materials.db"] + [x for c in folder.glob(".mace_context_*") for x in c.rglob("*.db")]
    for db in dbs:
        if not db.is_file():
            continue
        try:
            con = sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=5)
            from mace.core.screen_rows import runs_sql
            rows = con.execute("SELECT material_id, calc_type, status, output_file, input_file FROM calculations "
                               f"WHERE {runs_sql(con)}").fetchall()
            con.close()
        except sqlite3.Error:
            continue
        by_mat: Dict[str, List[Tuple[str, str, str, str]]] = {}
        for mat, ct, stt, outf, inf in rows:
            by_mat.setdefault(mat, []).append((ct or "", stt or "", outf or "", inf or ""))
        for mat, calcs in by_mat.items():
            for ct, stt, outf, inf in calcs:
                for cand in (outf, str(Path(inf).with_suffix(".out")) if inf else ""):
                    if cand:
                        key = os.path.realpath(cand)
                        out.setdefault(key, [])
                        out[key] += [(c2, s2) for c2, s2, o2, i2 in calcs if (o2 or i2) and (o2 != outf or i2 != inf)]
    return out


def _plan_decks(plan: Path, data: Dict[str, Any]) -> List[str]:
    """The resolved paths of a workflow plan's decks: its ``input_files`` (absolute, or as typed where the plan
    was made: in its ``input_directory``, or the deck of that name there, as ``mace submit --progress`` writes
    them) and the paths its ``input_names`` lists."""
    base = Path(str(data.get("input_directory") or plan.parent.parent))
    out = []
    for f in ((data.get("input_files") or {}).get("d12") or []):
        p = Path(str(f))
        if not p.is_absolute():
            p = base / p if (base / p).exists() else base / p.name
        out.append(os.path.realpath(str(p)))
    names = data.get("input_names")
    if isinstance(names, dict):
        out += [os.path.realpath(str(k)) for k in names]
    return out


def workflow_next(folder: Path) -> Dict[str, Tuple[str, str]]:
    """{resolved deck path: (workflow id, next step)} from workflow plans under
    ``folder`` (read-only; no context is activated): the step after the last
    one with an output in the plan's folder. A plan names its decks by path,
    so another file of the same name is not one of them."""
    out: Dict[str, Tuple[str, str]] = {}
    # not the CIF-conversion copy, workflow_plan_<id>_updated.json
    plans = [p for p in folder.glob("workflow_configs/workflow_plan_*.json")
             if not p.stem.endswith("_updated")]
    for plan in sorted(plans)[-20:]:
        try:
            data = json.loads(plan.read_text())
        except (OSError, ValueError):
            continue
        if not isinstance(data, dict):
            continue
        seq = data.get("workflow_sequence") or []
        wid = data.get("workflow_id") or plan.stem
        for deck in _plan_decks(plan, data):
            if len(seq) > 1:
                out[deck] = (wid, seq[1])
    return out


def scan(root: Path, folder: Path, filt: str, followup: Optional[str], recursive: bool,
         code: Optional[str] = None) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    if code is not None and filt != "cif":              # another code: CIFs only
        raise BatchError(followup_other())
    if filt == "cif":
        # magnetic CIFs too, for every code (mace convert --cif-dir reads them); a folder without one keeps the walk's
        # own order
        mcifs = _walk(folder, "*.mcif", recursive)
        found = _walk(folder, "*.cif", recursive) + mcifs
        for p in sorted(found) if code or mcifs else found:
            ok = path_ok(p)
            rows.append({"rel": _rel(root, p), "kind": "cif", "eligible": ok,
                         "why_not": "" if ok else f"File names with spaces or shell characters cannot be submitted; rename {p.name}"})
        return {"rows": rows, "truncated": len(rows) >= MAX_FILES}
    if filt == "d12":
        # decks as their own parents (mace opt2d12 --d12-file): the CLI's own rule says which can be
        from mace.codes.crystal.d12.CRYSTALOptToD12 import deck_parent_refusal
        for p in _walk(folder, "*.d12", recursive):
            why = "" if path_ok(p) else f"File names with spaces or shell characters cannot be submitted; rename {p.name}"
            if not why:
                try:
                    why = deck_parent_refusal(str(p)) or ""
                except OSError as exc:
                    why = f"cannot read {p.name}: {exc}"
            rows.append({"rel": _rel(root, p), "kind": "d12", "eligible": not why, "why_not": why})
        return {"rows": rows, "truncated": len(rows) >= MAX_FILES}
    outs = _walk(folder, "*.out", recursive)
    if filt == "followup":
        calc = (followup or "SP").upper()
        if calc not in FOLLOWUPS:
            raise BatchError(f"follow-up type is one of {', '.join(FOLLOWUPS)}")
        earlier = earlier_batches(folder, root)
        children = db_children(folder)
        nxt = workflow_next(folder)
        for p in outs:
            b = bucket(p)
            ptype = BUCKET_TYPE.get(b)
            if ptype is None or ptype not in ("OPT", "SP"):
                continue
            rel = _rel(root, p)
            row = {"rel": rel, "kind": "out", "bucket": b, "calc_type": ptype, "eligible": True, "why_not": "",
                   "followups_present": []}
            why = ""
            if not path_ok(p):
                why = f"File names with spaces or shell characters cannot be submitted; rename {p.name}"
            elif calc in PERIODIC_ONLY and is_molecule(p):
                why = f"{calc} needs a periodic structure; this output is a molecule ({PERIODIC_ONLY[calc]})"
            elif calc == "ORBITALS" and S.parent_refusals(p).get(calc):
                # a two-component (SOC) run: CRYSTAL23 crashes on ORBITALS (kchoice.SOC_REFUSAL)
                why = S.parent_refusals(p)[calc]
            elif calc == "FREQ" and ptype != "OPT":
                why = "FREQ needs a converged OPT geometry (imaginary modes otherwise)"
            elif calc in D3_TYPES and S.find_wavefunction(p) is None:
                why = f"No wavefunction beside {p.name} ({S.d3_base(p.stem)}_sp.f9 or fort.9)"
            if not why:
                for pat in followup_names(p, calc):
                    hit = sorted(p.parent.glob(pat))
                    if hit:
                        row["followups_present"].append({"type": calc, "where": _rel(root, hit[0])})
                        why = f"{calc} already beside it: {hit[0].name}"
                        break
            if not why:
                for e in earlier.get(rel, []):
                    if (e.get("calc") or "").upper() == calc:
                        why = f"In {e['batch']} ({e['state']})"
                        break
            if not why:
                for ct, stt in children.get(os.path.realpath(str(p)), []):
                    if (ct or "").upper().rstrip("0123456789") == calc and (stt or "").lower() != "failed":
                        from mace.workflow.spec import _a
                        why = f"The database has {_a(calc)} of this material ({stt})"
                        break
            if not why:
                w = nxt.get(os.path.realpath(str(p.with_suffix(".d12"))))
                if w and w[1].rstrip("0123456789") == calc:
                    why = f"Workflow {w[0]} will run {calc} next"
            row["eligible"], row["why_not"] = not why, why
            rows.append(row)
        return {"rows": rows, "truncated": len(outs) >= MAX_FILES}
    if filt == "failed":
        for p in outs:
            b = bucket(p)
            if b not in ERROR_BUCKETS:
                continue
            tracked = bool(db_children(p.parent).get(os.path.realpath(str(p))) is not None
                           and (p.parent / "materials.db").is_file())
            db_rel = _rel(root, p.parent / "materials.db") if tracked else None
            rows.append({"rel": _rel(root, p), "kind": "out", "bucket": b, "eligible": False,
                         "why_not": FAILED_ROUTE.get(b, "Failed: see its .out"),
                         "tracked": tracked,
                         "recover": (f"mace recover --db {shlex.quote(db_rel)}" if tracked else None)})
        return {"rows": rows, "truncated": len(outs) >= MAX_FILES}
    raise BatchError("filter is cif, d12, followup or failed")


# ------------------------------------------------------------------ the magnetic order rule (MAG-SPEC §11.2)
#: the Magnetic order rows of "Settings for all files": one rule for every structure (no supercell, no ids, no
#: lock, the tolerance at its default)
MAGNETIC_ROWS = ("magnetic.order", "magnetic.cell", "magnetic.pick", "magnetic.with_fm", "magnetic.with_nm",
                 "magnetic.moments")
MAGNETIC_PREFIX = "magnetic."


def magnetic_fields(code: Optional[str] = None) -> List[Dict[str, Any]]:
    """The Magnetic order fields of the batch's form (``mace.magnetic.form.fields``, the one declaration), the rows of
    a rule for many structures only; the page draws them with the list in its batch mode."""
    from mace import codes
    from mace.magnetic import form
    return [f for f in form.fields(code or codes.code_or_default(None)) if f["key"] in MAGNETIC_ROWS]


def magnetic_values(answers: Dict[str, Any]) -> Dict[str, Any]:
    """The Magnetic order answers of ``answers`` (the form's ``magnetic.*`` keys), checked for their shape
    (``form.clean``); Antiferromagnetic or Ferrimagnetic without a pick is "All", as the batch's list shows it."""
    from mace.magnetic import form
    try:
        values = form.clean({k: v for k, v in answers.items() if str(k).startswith(MAGNETIC_PREFIX)})
    except ValueError as exc:
        raise BatchError(str(exc))
    if form.needs_pick(values):
        values[form.PICK] = "all"
    # a row its order hides is not part of the rule (an override to Ferromagnetic drops the template's pick)
    from mace.magnetic import specs
    shown = {f.key for f in specs.FIELDS if f.key == form.ORDER or form._shown(f, values)}
    return {k: v for k, v in values.items() if k in shown}


def magnetic_request(values: Dict[str, Any]):
    """The rule of ``values`` (``mace.magnetic.study.Request``), None when no order is set."""
    if not values.get("magnetic.order"):
        return None
    from mace.magnetic import study
    try:
        return study.Request.from_mapping(values)
    except ValueError as exc:
        raise BatchError(str(exc))


def with_rule(json_text: Optional[str], request) -> Optional[str]:
    """The settings file of a file with the rule's saved keys (``Request.saved``, CRYSTAL's spelling), so a later
    ``--batch`` with it applies the same rule; unchanged without a rule."""
    if request is None or not json_text:
        return json_text
    data = json.loads(json_text)
    data.update(request.saved("_")[0])
    return json.dumps(data, indent=2) + ("\n" if json_text.endswith("\n") else "")


def plan_magnetic(root: Path, b: "Batch", items: List[Dict[str, Any]], code: Optional[str]) -> Optional[Dict[str, Any]]:
    """The Preview's Magnetic, Writes and Symmetry left cells of each file and the closing line, from
    ``mace.magnetic.cli.plan_folder`` (once per rule: the template's, and each override's own); None when no file of
    the batch has a rule. A rule that names one structure (Custom, a supercell, ids, site moments) is refused."""
    from mace import codes
    from mace.magnetic import cli, study
    rules: "OrderedDict[str, Tuple[Any, List[Dict[str, Any]]]]" = OrderedDict()
    for it in items:
        values = it.get("magnetic_values") or {}
        if values.get("magnetic.order"):
            rules.setdefault(json.dumps(values, sort_keys=True), (magnetic_request(values), []))[1].append(it)
    if not rules:
        return None
    code = code or codes.code_or_default(None)
    rows = []
    for request, group in rules.values():
        try:
            typed = {root / it["rel"]: json.loads(it["json_text"] or "{}").get("dimensionality") for it in group}
            plan = cli.plan_folder(list(typed), request, code=code, read=lambda p: cli.searched_structure(p, typed[p]))
        except study.Refused as exc:
            raise BatchError(str(exc))
        for it, r in zip(group, plan.rows):
            it["magnetic"] = {"elements": ", ".join(r.asks) if r.asks else "none", "writes": r.text,
                              "symmetry": ", ".join(r.symmetry), "status": r.status, "inputs": r.inputs}
            rows.append(r)
    first = next(iter(rules.values()))[0]
    whole = cli.folder_lines(cli.FolderPlan(first, code, rows), width=100000)
    plain = [it for it in b.items.values() if it["status"] == "ok" and not (it.get("magnetic_values") or {}).get(
        "magnetic.order")]
    return {"header": whole[0].strip(), "closing": whole[-1].strip() if not any(r.status == "none_chosen" for r in rows)
            else None, "inputs": sum(r.inputs for r in rows) + len(plain),
            "needs_pick": [it["rel"] for it in items if (it.get("magnetic") or {}).get("status") == "none_chosen"]}


# ------------------------------------------------------------------ plan
class Batch:
    def __init__(self, bid: str, root_gen, folder: Path, files: List[Path], mode: str, calc: str):
        self.id, self.root_gen, self.folder, self.files, self.mode, self.calc = bid, root_gen, folder, files, mode, calc
        self.template: Dict[str, Any] = {}
        self.flags: Dict[str, Any] = {}         # Setup's charged-system switches (setup.charge_flags), on every command
        self.overrides: Dict[str, Dict[str, Any]] = {}
        self.template_patches: Dict[str, Any] = {}
        self.override_patches: Dict[str, Dict[str, Any]] = {}
        self.items: Dict[str, Dict[str, Any]] = {}          # rel -> plan
        self.representative: Optional[str] = None
        self.created = time.time()
        self.written: Optional[Dict[str, Any]] = None
        self.code: Optional[str] = None                     # another code's batch (mode "code"): mace convert --code
        self.selection: Dict[str, Any] = {}                 # its form's axes and values (plan_code)
        self.values: Dict[str, Any] = {}
        self.template_text: Optional[str] = None             # its options file (options/template.json)
        #: the page's Settings › Calculation defaults method of the code, as each ``setup/code/*`` body sends it
        #: (``qe_functional``/``lammps_force_field``), and the CLI child's environment with it (``code_setup``'s)
        self.setting: Dict[str, Any] = {}
        self.env: Optional[Dict[str, str]] = None
        self.explicit: Dict[str, str] = {}                  # rel -> the name typed in the Preview's "Runs as"
        self.magnetic: Optional[Dict[str, Any]] = None      # the Preview's magnetic summary (plan_magnetic)


class Store:
    def __init__(self):
        self.lock = threading.Lock()
        self.items: Dict[str, Batch] = {}

    def get(self, bid: str, root_gen) -> Batch:
        with self.lock:
            b = self.items.get(str(bid or ""))
        if b is None:
            raise SubmitConflict("No such batch; plan it again")
        if b.root_gen != root_gen:
            raise SubmitConflict("The folder changed; reload")
        return b

    def put(self, b: Batch) -> None:
        with self.lock:
            if len(self.items) > 20:
                for k in sorted(self.items, key=lambda k: self.items[k].created)[:5]:
                    del self.items[k]
            self.items[b.id] = b


def _setup_run(root: Path, p: Path, mode: str, calc: str, answers: Dict[str, Any], work: Path, cache, ctx, flags=None,
               patches: Optional[Dict[str, Any]] = None):
    rel = _rel(root, p)
    req = S.Request({"answers": answers, "patches": dict(patches or {}), "preview": True, "flags": flags or {}})
    get, put = cache
    return S.run_setup(req, mode, calc, work, p, rel, S.source_key(mode, p), get, put, ctx, schema_info=S.schema())


def stutsc_choice(ref: Dict[str, Any]) -> Dict[str, Any]:
    """``ref`` (setup.stutsc_refusals of the selected files) with ``choice``: the STUTSC entry of the form's
    Spin-orbit ECP list for the whole batch (U-022), named for the refused elements ("STUTSC (refused for Hf in 1 of 2
    files)"), not offered only when every file holds one, its reason the CLI's words per element; and ``note``: those
    words, with the files they hold and the files whose elements could not be read, one line each."""
    refused, every = ref.get("refused") or [], bool(ref.get("all"))
    lines = [f"{x['symbol']}: {x['why']}" + ("" if every else f" ({', '.join(f.split('/')[-1] for f in x['files'])})")
             for x in refused] + [f"STUTSC not checked: {u['why']}" for u in ref.get("unread") or []]
    choice: Dict[str, Any] = {"value": "stutsc", "label": "STUTSC", "offered": not every}
    if refused:
        n, els = len({f for x in refused for f in x["files"]}), ", ".join(x["symbol"] for x in refused)
        choice["label"] = f"STUTSC (refused for {els})" if every else f"STUTSC (refused for {els} in {n} of {ref.get('files')} files)"
        choice["reason" if every else "note"] = "; ".join(lines[:len(refused)])
    return {**ref, "choice": choice, "note": "\n".join(lines)}


def check_patches(patches: Any, what: str) -> Dict[str, Any]:
    """Batch patches: the SOC keys of the CLI's settings file (Setup's SOC
    section), each checked by the CLI's own checks (S.Request)."""
    if patches is None:
        return {}
    if not isinstance(patches, dict):
        raise BatchError(f"{what} is an object")
    bad = [k for k in patches if k not in S.SOC_KEYS]
    if bad:
        raise BatchError(f"{what}: {bad[0]} is not a setting Batch Setup writes by hand (it writes {', '.join(S.SOC_KEYS)})")
    try:
        S.Request({"patches": patches})
    except S.SetupError as exc:
        raise BatchError(str(exc))
    return dict(patches)


# the rows whose menu lists a choice it does not offer (setup.build_form: "Post-HF (not available: later)", a D3 form or
# gCP the functional or basis set refuses)
GRAYABLE = ("method", "dispersion_form", "gcp")


def _not_offered(doc: Optional[Dict[str, Any]], answers: Dict[str, Any]) -> List[Tuple[str, Dict[str, Any], Dict[str, Any]]]:
    """The answers whose choice ``doc`` (a run's mace.optionform/1 document) lists and does not offer, as
    (key, field, choice)."""
    fields = {f.get("key"): f for f in (doc or {}).get("fields") or []}
    out = []
    for k, v in answers.items():
        for c in (fields.get(k) or {}).get("choices") or []:
            if c.get("offered", True) is False and str(v) in (str(c.get("value")), str(c.get("num", ""))):
                out.append((k, fields[k], c))
    return out


def check_offered(root: Path, p: Path, b: Batch, answers: Dict[str, Any], patches: Dict[str, Any], r: Dict[str, Any],
                  work: Path, cache, ctx) -> None:
    """Refuse an answer whose choice this file's form does not offer (U-051), before any file is written: "Post-HF",
    D2 with HSE06, gCP with POB-TZVP-REV2, as Setup draws them grayed. The form is the run's with the answers (what is
    offered follows the file's functional and basis set); where the answer made the run fail, the file is asked again
    without the answers its default form grays, and that run's form decides."""
    bad = _not_offered(r.get("optionform"), answers)
    if not bad and not r.get("deck") and any(k in GRAYABLE for k in answers):
        try:
            d = _setup_run(root, p, b.mode, b.calc, {}, work / "o", cache, ctx)
        except S.SetupError:
            return                                     # refused whatever is answered: its row says why
        keys = {k for k, _f, _c in _not_offered(d.get("optionform"), answers)}
        if keys:
            rest = OrderedDict((k, v) for k, v in answers.items() if k not in keys)
            try:
                r2 = _setup_run(root, p, b.mode, b.calc, rest, work / "r", cache, ctx, b.flags, patches)
            except S.SetupError:
                r2 = d
            bad = [x for x in _not_offered(r2.get("optionform"), answers) if x[0] in keys]
    if bad:
        k, f, c = bad[0]
        own = b.overrides.get(_rel(root, p), {})
        mine = k in own and str(own[k]) != str(b.template.get(k))
        why = c.get('reason') or S.LATER_SHOWN
        verdict = "is not available yet." if why == S.LATER_SHOWN else f"is not available here: {why}"
        raise BatchError(f"{p.name + ': ' if mine else ''}{f.get('label') or k}: {c.get('label') or c.get('value')} "
                         f"{verdict}")


def plan(root: Path, b: Batch, template: Dict[str, Any], overrides: Dict[str, Dict[str, Any]], disk, cache, ctx,
         flags: Optional[Dict[str, Any]] = None, template_patches: Optional[Dict[str, Any]] = None,
         override_patches: Optional[Dict[str, Dict[str, Any]]] = None) -> Dict[str, Any]:
    """Each file through Setup with template + its override (answers, and
    the settings keys written by hand: the SOC keys) and the charged-system
    switches, plus its default deck (no answers, no patches, no switches)
    for the diff."""
    b.flags = dict(flags or {})
    b.template = OrderedDict((k, v) for k, v in (template or {}).items())
    b.overrides = {k: OrderedDict(v) for k, v in (overrides or {}).items() if isinstance(v, dict)}
    b.template_patches = OrderedDict((template_patches or {}).items())
    b.override_patches = {k: OrderedDict(v) for k, v in (override_patches or {}).items() if isinstance(v, dict)}
    out = []
    n = len(b.files)
    for i, p in enumerate(b.files):
        if ctx is not None:
            ctx.check()
            ctx.progress(i / max(n, 1), f"{p.name} ({i + 1} of {n})")
        rel = _rel(root, p)
        answers = OrderedDict(b.template)
        answers.update(b.overrides.get(rel, {}))
        # the Magnetic order rows are the batch's rule (plan_magnetic), not one file's Setup answers: each file's
        # preview is its deck without the rule, and its settings file gets the rule's saved keys
        mag = magnetic_values(answers) if b.mode == "cif2d12" else {}
        rule = magnetic_request(mag)
        answers = OrderedDict((k, v) for k, v in answers.items() if not str(k).startswith(MAGNETIC_PREFIX))
        patches = OrderedDict(b.template_patches)
        patches.update(b.override_patches.get(rel, {}))
        key = "batch-" + secrets.token_hex(6)
        work = disk.acquire(key)
        try:
            try:
                r = _setup_run(root, p, b.mode, b.calc, answers, work / "a", cache, ctx, b.flags, patches)
                d = _setup_run(root, p, b.mode, b.calc, {}, work / "d", cache, ctx) if answers or b.flags or patches else r
            except S.SetupError as exc:
                r, d = {"deck": None, "refused": str(exc), "json_text": None}, None
            check_offered(root, p, b, answers, patches, r, work, cache, ctx)
        finally:
            disk.release(key, remove=True)
        item = {"rel": rel, "json_text": with_rule(r.get("json_text"), rule), "deck": r.get("deck"),
                "deck_name": r.get("deck_name"), "magnetic_values": mag,
                "default_deck": (d or {}).get("deck"), "f9": r.get("f9"),
                "status": "ok" if r.get("deck") else "refused",
                "message": (r.get("refused") or "").strip().splitlines()[-1] if not r.get("deck") and r.get("refused") else "",
                "override": bool(b.overrides.get(rel) or b.override_patches.get(rel))}
        soc = r.get("soc") or {}
        if not r.get("deck") and soc.get("refusal"):
            item["message"] = soc["refusal"]            # the CLI's reason, as it said it
        # the CLI's SOC warnings for this file (all-electron atoms, f elements, metals), as it said them
        item["soc_warnings"] = [x["message"] for x in (r.get("problems") or [])
                                if x.get("field") == "soc" and x.get("severity") == "warning"]
        item["deck_sha"] = hashlib.sha256((item["deck"] or "").encode()).hexdigest()[:16] if item["deck"] else None
        if item["deck"] and item["default_deck"] is not None:
            diff = list(difflib.unified_diff(item["default_deck"].splitlines(), item["deck"].splitlines(), lineterm="", n=0))
            item["changed_lines"] = sum(1 for l in diff if l[:1] in "+-" and not l.startswith(("+++", "---")))
        b.items[rel] = item
        out.append(item)
    # cif2d12: files with byte-identical settings share one convert --batch run
    groups: Dict[str, int] = {}
    for it in out:
        if it["status"] != "ok":
            it["group"] = None
            continue
        if b.mode == "cif2d12":
            k = hashlib.sha256((it["json_text"] or "").encode()).hexdigest()
            it["group"] = groups.setdefault(k, len(groups) + 1)
        else:
            it["group"] = None
    b.representative = b.representative or (out[0]["rel"] if out else None)
    shown_names(root, b)
    ok = [it for it in out if it["status"] == "ok"]
    mag = b.magnetic = plan_magnetic(root, b, ok, None) if b.mode == "cif2d12" else None
    return {"batch_id": b.id, "mode": b.mode, "calc": b.calc,
            "files": [{k: v for k, v in it.items() if k not in HIDDEN} for it in out],
            "groups": len(groups), "refused": sum(1 for it in out if it["status"] != "ok"),
            **({"magnetic": mag} if mag is not None else {})}


#: what a plan's answer leaves out of each file (the page asks for a deck by its own route)
HIDDEN = ("json_text", "deck", "default_deck", "magnetic_values")


def code_template(st, code: str, rep: Path, selection: Dict[str, Any], values: Dict[str, Any],
                  setting: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """The options file of another code's batch: what the code pane's Options file section saves for the
    representative's form (``code_setup.options_of``: ``mace convert --code <code> --save-options`` of the pane's
    command), the page's Settings method (``setting``) taken as the pane takes it. The dimensionality is in it only
    when the form changed it, so each file keeps its own detected one."""
    from mace.codes import cli
    from . import code_setup
    ans = code_setup._checked(st, {**(setting or {}), "selection": {**selection, "code": code}, "values": values,
                                   "path": st.rel(rep)})
    if isinstance(ans, str):
        raise BatchError(f"{rep.name}: {ans}")
    try:
        data = code_setup.options_of(st, ans)
    except (ValueError, cli._Refused) as exc:
        raise BatchError(f"{rep.name}: {exc}")
    if ans.detected is not None and data["dimensionality"] == sum(ans.detected):
        data["dimensionality"] = None
    return data


def preview_files(text: str) -> List[Tuple[str, str]]:
    """(name, text) of each file ``mace convert --code <code> --preview`` showed (its "Would write <name>:" lines)."""
    from mace.codes import cli
    head = re.compile("^" + re.escape(cli.WOULD_WRITE).replace(re.escape("{name}"), "(.+)") + "$", re.M)
    marks = list(head.finditer(text))
    return [(m.group(1), text[m.end() + 1:marks[i + 1].start() if i + 1 < len(marks) else len(text)])
            for i, m in enumerate(marks)]


def _code_preview(code: str, cif: Path, options: Path, cwd: Path, ctx, env=None):
    """One file through ``mace convert --code <code> --batch --options-file <options> --preview <cif>``: (files, run).
    ``env``: the child's environment with the page's Settings method (``code_setup._child_env``), None for the default."""
    r = clirun.run(clirun.mace_argv("--no-banner", "convert", "--code", code, "--batch", "--options-file",
                                    str(options), "--preview", str(cif)), cwd, ctx, timeout=600, env=env)
    return (preview_files(r.stdout) if r.returncode == 0 else []), r


def plan_code(st, b: Batch, selection: Dict[str, Any], values: Dict[str, Any], ctx=None) -> Dict[str, Any]:
    """Another code's batch: the options file of the representative's form (``code_template``), then each file's
    input through ``--preview`` with it, and with the code's defaults for the diff (when the form changed any)."""
    from mace.codes import cli
    root = st.root
    rep = root / b.representative if b.representative else b.files[0]
    data = code_template(st, b.code, rep, selection, values, b.setting)
    b.selection, b.values = dict(selection), dict(values)
    b.template_text = cli.options_text(data)
    default = cli.options_text(cli.options_data(b.code, data["calc_type"], None, data["method"], {}))
    work = Path(tempfile.mkdtemp(prefix=".mace-batch-"))
    out = []
    try:
        (work / "template.json").write_text(b.template_text, encoding="utf-8")
        (work / "default.json").write_text(default, encoding="utf-8")
        n = len(b.files)
        for i, p in enumerate(b.files):
            if ctx is not None:
                ctx.check()
                ctx.progress(i / max(n, 1), f"{p.name} ({i + 1} of {n})")
            files, r = _code_preview(b.code, p, work / "template.json", b.folder, ctx, b.env)
            dfiles = _code_preview(b.code, p, work / "default.json", b.folder, ctx, b.env)[0] \
                if files and default != b.template_text else files
            rel = _rel(root, p)
            first = files[0] if files else (None, None)
            refused = " ".join((r.stderr.strip() or r.stdout.strip()).splitlines()) if r.returncode else ""
            item = {"rel": rel, "json_text": b.template_text, "deck": first[1], "deck_name": first[0],
                    "default_deck": dfiles[0][1] if dfiles else None, "f9": None, "group": None,
                    "files": [name for name, _ in files], "status": "ok" if files else "refused",
                    "message": refused if not files else "", "override": False, "soc_warnings": []}
            if not files and not refused:
                item["message"] = "mace convert showed no input"
            item["deck_sha"] = hashlib.sha256(first[1].encode()).hexdigest()[:16] if first[1] else None
            if item["deck"] and item["default_deck"] is not None:
                diff = difflib.unified_diff(item["default_deck"].splitlines(), item["deck"].splitlines(), lineterm="",
                                            n=0)
                item["changed_lines"] = sum(1 for l in diff if l[:1] in "+-" and not l.startswith(("+++", "---")))
            b.items[rel] = item
            out.append(item)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    b.representative = b.representative or (out[0]["rel"] if out else None)
    shown_names(root, b)
    return {"batch_id": b.id, "mode": b.mode, "calc": b.calc, "code": b.code, "product": product(b.code),
            "files": [{k: v for k, v in it.items() if k not in ("json_text", "deck", "default_deck")} for it in out],
            "groups": 0, "refused": sum(1 for it in out if it["status"] != "ok"), "template": b.template_text}


def deck_text(b: Batch, rel: str) -> Dict[str, Any]:
    it = b.items.get(rel)
    if it is None:
        raise BatchError(f"{rel} is not in this batch")
    return {"rel": rel, "deck_name": it["deck_name"], "deck": it["deck"], "json_text": it["json_text"],
            "status": it["status"], "message": it["message"]}


def deck_diff(b: Batch, rel: str, against: str) -> Dict[str, Any]:
    it = b.items.get(rel)
    if it is None or not it.get("deck"):
        raise BatchError(f"{rel} has no deck in this batch")
    if against == "template":
        other = b.items.get(b.representative or "")
        base, label = (other or {}).get("deck") or "", f"template file ({b.representative})"
    else:
        base, label = it.get("default_deck") or "", "default"
    diff = "\n".join(difflib.unified_diff(base.splitlines(), it["deck"].splitlines(), label, it["deck_name"] or rel,
                                          lineterm=""))
    return {"rel": rel, "against": against, "diff": diff or "(identical)"}


# ------------------------------------------------------------------ write
def default_name(calc: str, folder: Path) -> str:
    base = f"batch_{calc.replace('+', '_')}_{datetime.now().strftime('%Y-%m-%d')}"
    name, k = base, 2
    while (folder / name).exists():
        name, k = f"{base}_{k}", k + 1
    return name


def check_name(name: str) -> str:
    if not NAME_RE.fullmatch(name or "") or name.startswith(".") or name in (".", ".."):
        raise BatchError("The batch folder name: 1 to 80 letters, digits, . _ + - (not starting with a dot)")
    return name


def move_new_files(stage: Path, out_dir: Path, st, names: Optional[Dict[str, str]] = None,
                   soc_f9: Optional[Path] = None) -> Tuple[List[Path], List[str]]:
    """Move what a CLI run wrote into ``stage`` to ``out_dir`` (Write decks
    now's rules: no symlink followed, a replaced deck keeps a .bak). ``names``:
    file name -> the name it is written under (a file that shares its name
    with another file of the batch: its run name in place of the stem).
    ``soc_f9``: the parent's .f9 a SOC restart copied as <deck>.f20, which
    never replaces a different .f20. Each deck's parent record
    (``<stem>.handoff/``) moves with it, under its new stem."""
    from . import code_setup, saving
    made = sorted(x for x in stage.iterdir() if x.is_file() and not x.is_symlink())
    targets = [(x, out_dir / (names or {}).get(x.name, x.name)) for x in made]
    if any(x.name == "magnetic_ordering.json" for x in made):
        # a follow-up of an ordering's run: its pointer names the study and the parent deck from out_dir
        from mace.magnetic import study
        study.rebase_pointer(stage, out_dir)
    for src, target in targets:
        # the opt2d3 wavefunction copy may be written as Write decks now writes it: when the
        # target is absent, or holds the same copy (same size and mtime as the copy just made)
        st.check_write(target, allow=("wavefunction",))
        if target.is_dir():
            raise PermissionError(f"{st.rel_new(target)} is a folder; not overwritten")
        if target.suffix.lower() in (".f9", ".f98") and target.exists():
            a, c = target.stat(), src.stat()
            if a.st_size != c.st_size or int(a.st_mtime) != int(c.st_mtime):
                raise saving.ProtectedOutput(f"{target.name} holds a finished run's wavefunction; MACE never writes "
                                             "over it. Write the batch into another folder, or move it first.")
        why = saving.f20_refusal(target, soc_f9) if soc_f9 is not None else None
        if why:
            raise saving.ProtectedOutput(why)
    records = code_setup.record_moves(st, stage, out_dir, names)
    code_setup.move_records(st, stage, out_dir, names, moves=records)
    written, backups = [], []
    for src, target in targets:
        deck = target.suffix.lower() in (".d12", ".d3")
        if target.exists():
            if deck:
                bak = saving.keep_backup(target)
                if bak["created"]:
                    backups.append(st.rel_new(bak["path"]))
            shutil.copymode(target, src)
        os.replace(src, target)
        written.append(target)
    return written, backups


def move_studies(stage: Path, out_dir: Path, st) -> Tuple[List[Path], List[str]]:
    """Move each magnetic study a CLI run wrote into ``stage`` (``<name>/magnetic_orderings.json`` and one folder per
    ordering, MAG-SPEC §5.2) to ``out_dir/<name>/``; a study already there (Overwrite) is kept as ``<name>.bak/``.
    Returns the files moved in and the backups made."""
    written: List[Path] = []
    backups: List[str] = []
    for src in sorted(x for x in stage.iterdir() if x.is_dir() and not x.is_symlink()):
        if not (src / "magnetic_orderings.json").is_file():
            continue
        target = out_dir / src.name
        st.check_write(target / "magnetic_orderings.json")
        if target.is_symlink() or (target.exists() and not target.is_dir()):
            raise PermissionError(f"{st.rel_new(target)} is not a folder MACE wrote; not overwritten")
        if target.exists():
            bak = target.with_name(target.name + ".bak")
            if bak.exists() or bak.is_symlink():
                raise BatchError(f"{st.rel_new(target)} and {bak.name} exist: move one of them, or write the batch "
                                 "into another folder")
            os.replace(target, bak)
            backups.append(st.rel_new(bak))
        shutil.move(str(src), str(target))
        written += sorted(x for x in target.rglob("*") if x.is_file() and not x.is_symlink())
    return written, backups


#: Overwrite into a batch folder whose batch.json has no ``names`` (written before the names rule)
EARLIER_BATCH = "this batch folder was written by an earlier MACE; write the new batch into a new folder"


class Names:
    """The run name of each file of a batch (``mace.core.names.plan``): the key is the material name for a
    structure batch (cif2d12, another code's CIFs) and the parent's file name for a follow-up batch (opt2d12,
    opt2d3), so two follow-ups of one folder (``NiO_opt.out``, ``NiO_sp.out``) keep their names. ``rename(rel,
    text)``: ``text`` (a file name the CLI writes for that file) with the run name in place of the stem; a file
    whose name was not changed keeps every name as it was."""

    def __init__(self, root: Path, mode: str, rels: List[str], explicit: Optional[Dict[str, str]] = None,
                 owners: Optional[Dict[str, Dict[str, Any]]] = None):
        from mace.core import names
        self.root, self.mode = root, mode
        self.key = names.stem if mode in ("opt2d12", "opt2d3") else names.name
        paths = [root / r for r in rels]
        given = {str(root / r): v for r, v in (explicit or {}).items() if r in rels}
        # Overwrite: a file keeps the name the folder's batch.json gave it (that name stays its own)
        kept = {str(p): run for p in paths for run, e in (owners or {}).items() if names._owns(e, p)}
        self.plan = names.plan(paths, key=self.key, owners=owners, explicit=given, named=kept)
        self.rows = {_rel(root, Path(r.path)): r for r in self.plan.rows}
        self.acted = self.plan.acted or any(self.renamed(r) for r in self.rows)

    def renamed(self, rel: str) -> bool:
        r = self.rows.get(rel)
        return r is not None and (r.run_name != self.key(r.path) or bool(r.why))

    def old(self, rel: str) -> str:
        """The part of the CLI's file names the run name replaces: the stem (opt2d3: its base, ``S.d3_base``)."""
        stem = Path(rel).stem
        return S.d3_base(stem) if self.mode == "opt2d3" else stem

    def new(self, rel: str) -> str:
        from mace.core import names
        r = self.rows[rel]
        stem = Path(rel).stem
        if self.mode == "opt2d3" and r.run_name.startswith(stem) and r.why != names.WHY_USER:
            return self.old(rel) + r.run_name[len(stem):]      # NiO_opt.out run as NiO_opt_A: NiO_A_band.d3
        return r.run_name

    def rename(self, rel: str, text: str) -> str:
        if not self.renamed(rel):
            return text
        old = self.old(rel)
        return self.new(rel) + text[len(old):] if text.startswith(old) else f"{self.new(rel)}_{text}"

    def shown(self, rel: str) -> Dict[str, Any]:
        """The Preview's cells of a file the rule acted on: ``runs_as``, ``why``, ``identical_to``."""
        r = self.rows[rel]
        same = _rel(self.root, Path(r.identical_to)) if r.identical_to else None
        return {"runs_as": r.run_name, "why": r.why, "identical_to": same}

    def record(self) -> List[Dict[str, Any]]:
        """batch.json's ``names``: each file, the name it was written under, and why."""
        from mace.core import names
        return [{"file": rel, "runs_as": r.run_name, "why": r.why,
                 "identical_to": _rel(self.root, Path(r.identical_to)) if r.identical_to else None,
                 "sha256": names._sha256(r.path)} for rel, r in sorted(self.rows.items())]


def owners_of(root: Path, B: Path) -> Optional[Dict[str, Dict[str, Any]]]:
    """The names an existing batch folder ``B`` holds, for Overwrite: run name -> the file that wrote it (``names``
    of its batch.json, as ``mace.core.names.plan`` reads owners). None when ``B`` has no batch.json of its own; a
    batch.json without ``names`` (an earlier MACE's) is refused."""
    bj = B / "batch.json"
    if not bj.is_file() or bj.is_symlink():
        return None                                  # a link is refused with the other paths written
    try:
        data = json.loads(bj.read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    rows = data.get("names")
    if rows is None:
        raise BatchError(f"{B.name}: {EARLIER_BATCH}")
    out = {}
    for x in rows if isinstance(rows, list) else []:
        if isinstance(x, dict) and isinstance(x.get("runs_as"), str) and isinstance(x.get("file"), str):
            out[x["runs_as"]] = {"source": x["file"], "folder": str(root), "sha256": x.get("sha256")}
    return out


def batch_names(root: Path, b: Batch, items: List[Dict[str, Any]], owners=None) -> Names:
    """The run names of ``items`` (the files with a deck or input) with the names typed in the Preview; a typed
    name the rule refuses is a BatchError naming the file."""
    rels = [it["rel"] for it in items]
    try:
        return Names(root, b.mode, rels, b.explicit, owners)
    except ValueError as exc:
        bad = name_refusals(root, b, rels, owners)
        rel = next(iter(bad), None)
        raise BatchError(f"{Path(rel).name}: {bad[rel]}" if rel else str(exc))


def name_refusals(root: Path, b: Batch, rels: List[str], owners=None) -> Dict[str, str]:
    """rel -> why the rule refuses the name typed for it (each typed name alone, then the ones two files share)."""
    out = {}
    for rel, v in b.explicit.items():
        if rel not in rels:
            continue
        try:
            Names(root, b.mode, rels, {rel: v}, owners)
        except ValueError as exc:
            out[rel] = str(exc)
    if not out:
        try:
            Names(root, b.mode, rels, b.explicit, owners)
        except ValueError as exc:
            seen: Dict[str, str] = {}
            for rel, v in sorted(b.explicit.items()):
                if v.casefold() in seen:
                    out[rel] = str(exc)
                seen.setdefault(v.casefold(), rel)
    return out


def shown_names(root: Path, b: Batch) -> Dict[str, str]:
    """Each planned file's Preview cells when the rule acted (``runs_as``, ``why``, ``identical_to``, ``deck_as``:
    the deck or input as it will be written), and ``refused`` under a typed name the rule refuses; nothing is added
    for a batch without a repeated or typed name. Returns the refusals."""
    current = {_rel(root, p) for p in b.files}
    items = [it for it in b.items.values() if it["status"] == "ok" and it["rel"] in current]
    for it in b.items.values():
        for k in ("runs_as", "why", "identical_to", "deck_as", "refused"):
            it.pop(k, None)
    rels = [it["rel"] for it in items]
    refused = name_refusals(root, b, rels)
    keep = {r: v for r, v in b.explicit.items() if r not in refused}
    try:
        n = Names(root, b.mode, rels, keep)
    except ValueError:
        n = Names(root, b.mode, rels)
    if not n.acted and not refused:
        return refused
    for it in items:
        it.update(n.shown(it["rel"]))
        if it["rel"] in refused:
            it["runs_as"], it["refused"] = b.explicit[it["rel"]], refused[it["rel"]]
        elif it.get("deck_name"):
            it["deck_as"] = n.rename(it["rel"], it["deck_name"])
    return refused


def check_unique(names: Dict[str, List[str]]) -> None:
    """Refuse (before anything is written) when two parents would still
    write the same file."""
    clash = {n: rels for n, rels in names.items() if len(rels) > 1}
    if clash:
        n, rels = sorted(clash.items())[0]
        raise BatchError(f"{' and '.join(rels)} would write the same name ({n}) in the batch folder; "
                         "rename one of them, or set them up in separate batches")


def write(st, b: Batch, name: str, overwrite: bool, ctx=None) -> Dict[str, Any]:
    root = st.root
    name = check_name(name or default_name(b.calc, b.folder))
    B = b.folder / name
    st.check_write(B / "x")
    if B.is_symlink():
        raise PermissionError(f"{st.rel_new(B)} is a symbolic link; nothing written")
    if B.exists() and not overwrite:
        raise SubmitConflict(f"{st.rel_new(B)} already exists (tick Overwrite to write into it)")
    ok = [it for it in b.items.values() if it["status"] == "ok"]
    if not ok:
        raise BatchError("No file of this batch has a deck to write")
    # every name settled before anything is written: the run name replaces the stem of each file's files
    nm = batch_names(root, b, ok, owners_of(root, B) if overwrite else None)
    ren = nm.rename
    seen: Dict[str, List[str]] = {}
    for it in ok:
        rel = it["rel"]
        if it.get("deck_name"):
            seen.setdefault("decks/" + ren(rel, it["deck_name"]), []).append(rel)
        if b.mode == "cif2d12":
            seen.setdefault(f"inputs/g{it['group']}/" + ren(rel, Path(rel).name), []).append(rel)
        else:
            seen.setdefault("options/" + S.json_name(b.mode, b.calc, ren(rel, Path(rel).stem)), []).append(rel)
    check_unique(seen)
    from mace.codes import parent_run
    from . import code_setup, saving
    # the parent .f9 a SOC restart (soc_guess) copies as <deck>.f20
    soc_f9 = {it["rel"]: saving.soc_restart_matrix(it["json_text"] or "", root / it["rel"]) for it in ok} \
        if b.mode == "opt2d12" else {}
    soc_bytes = sum(f.stat().st_size for f in soc_f9.values() if f is not None)
    if b.mode == "opt2d3" or soc_bytes:
        need = sum((it.get("f9") or {}).get("bytes", 0) for it in ok) + soc_bytes + (1 << 30)
        free = shutil.disk_usage(b.folder).free
        if free < need:
            raise BatchError(f"The wavefunction copies need {need / 2**30:.1f} GB (plus 1 GB); "
                             f"{st.rel_new(b.folder) or '.'} has {free / 2**30:.1f} GB free")
    # an existing batch folder (Overwrite) may hold symbolic links: every path
    # written below is checked first, so nothing is written through one
    targets = [B / "options", B / "decks", B / "options" / "template.json", B / "commands.sh", B / "batch.json"]
    if b.mode == "cif2d12":
        for it in ok:
            targets += [B / "inputs", B / "inputs" / f"g{it['group']}",
                        B / "inputs" / f"g{it['group']}" / ren(it["rel"], Path(it["rel"]).name),
                        B / "options" / f"g{it['group']}_options.json"]
    else:
        targets += [B / "options" / S.json_name(b.mode, b.calc, ren(it["rel"], Path(it["rel"]).stem)) for it in ok]
    for t in targets:
        st.check_write(t)
    for sub_ in ("options", "decks"):
        (B / sub_).mkdir(parents=True, exist_ok=True)
    cwd = b.folder
    rel_b = _rel(cwd, B) if B != cwd else "."
    cmds: List[List[str]] = []
    cmd_rel: List[Optional[str]] = []      # follow-ups: the parent whose run name each command's files get
    cmd_f9: List[Optional[Path]] = []      # follow-ups: the .f9 a SOC restart copies as <deck>.f20
    written_opts: List[str] = []
    parents: Dict[str, str] = {}
    calc = b.calc
    if b.mode == "cif2d12":
        groups: Dict[int, List[Dict[str, Any]]] = {}
        for it in ok:
            groups.setdefault(it["group"], []).append(it)
        for g, items in sorted(groups.items()):
            inp = B / "inputs" / f"g{g}"
            inp.mkdir(parents=True, exist_ok=True)
            for it in items:
                shutil.copy2(root / it["rel"], inp / ren(it["rel"], Path(it["rel"]).name))
            opt = B / "options" / f"g{g}_options.json"
            opt.write_text(items[0]["json_text"])
            written_opts.append(_rel(root, opt))
            # the Magnetic order flags as Setup places them (after --batch); a group without a rule: not-set
            from mace.magnetic import form as magnetic_form
            cmds.append(["convert", "--batch", *magnetic_form.flags(items[0].get("magnetic_values") or {}),
                         "--options_file", f"{rel_b}/options/{opt.name}", "--cif_dir", f"{rel_b}/inputs/g{g}",
                         "--output_dir", f"{rel_b}/decks"])
    else:
        for it in ok:
            p = root / it["rel"]
            jn = S.json_name(b.mode, calc, ren(it["rel"], p.stem))
            opt = B / "options" / jn
            opt.write_text(it["json_text"])
            written_opts.append(_rel(root, opt))
            prel = os.path.relpath(p, cwd)
            cmd_rel.append(it["rel"] if nm.renamed(it["rel"]) else None)
            cmd_f9.append(soc_f9.get(it["rel"]))
            if b.mode == "opt2d12":
                cmds.append(["opt2d12", S.source_flag(prel), prel, "--config-file", f"{rel_b}/options/{jn}", "--yes",
                             "--output-dir", f"{rel_b}/decks"])
            else:
                cmds.append(["opt2d3", "-i", prel, "-t", calc, "--config-file", f"{rel_b}/options/{jn}",
                             "--output-dir", f"{rel_b}/decks"])
    charge = S.flag_args(b.flags, b.mode)
    cmds = [c + charge for c in cmds]
    rep = b.items.get(b.representative or "") or ok[0]
    (B / "options" / "template.json").write_text(rep["json_text"])
    # run each command into a private stage inside decks/, then move the files in
    decks_dir = B / "decks"
    written, backups, logs, codes = [], [], [], []
    renames: List[List[Tuple[str, str]]] = [[] for _ in cmds]
    records: List[List[Tuple[str, str]]] = [[] for _ in cmds]     # the parent record folders renamed with their decks
    for i, args in enumerate(cmds):
        if ctx is not None:
            ctx.check()
            ctx.progress(i / max(len(cmds), 1), "mace " + " ".join(args[:1]) + f" ({i + 1} of {len(cmds)})")
        stage = Path(tempfile.mkdtemp(prefix=".mace-decks-", dir=str(decks_dir)))
        try:
            flag = "--output_dir" if args[0] == "convert" else "--output-dir"
            run_args = list(args)
            run_args[run_args.index(flag) + 1] = str(stage)
            r = clirun.run(clirun.mace_argv("--no-banner", *run_args), cwd, ctx, timeout=900)
            logs.append(r.log.replace(str(stage), f"{rel_b}/decks"))
            codes.append(r.returncode)
            mine = cmd_rel[i] if i < len(cmd_rel) else None
            if mine:
                renames[i] = [(x.name, ren(mine, x.name)) for x in sorted(stage.iterdir())
                              if x.is_file() and not x.is_symlink()]
                records[i] = [(Path(a).stem + parent_run.RECORD_FOLDER, Path(z).stem + parent_run.RECORD_FOLDER)
                              for a, z in renames[i] if a != z and Path(a).suffix.lower() in code_setup.RECORD_DECKS
                              and parent_run.record_path(stage / a).is_file()]
            w, bk = move_new_files(stage, decks_dir, st, dict(renames[i]), cmd_f9[i] if i < len(cmd_f9) else None)
            written += w
            backups += bk
            w, bk = move_studies(stage, decks_dir, st)
            written += w
            backups += bk
        finally:
            shutil.rmtree(stage, ignore_errors=True)
    # parent -> deck map (by name: the CLI's names, read back)
    deck_names = {x.name for x in written if x.suffix in (".d12", ".d3")}
    for it in ok:
        dn = ren(it["rel"], it.get("deck_name") or "")
        if it.get("deck_name") and dn in deck_names:
            parents[it["rel"]] = _rel(root, decks_dir / dn)
    text = ["#!/bin/bash", f"# Re-create these decks with: bash commands.sh (run it in {st.rel_new(cwd) or 'the served folder'})",
            "# MACE Batch Setup: one command per line, as typed at the command line.", "set -e"]
    for i, (args, moves) in enumerate(zip(cmds, renames)):
        text.append("mace " + " ".join(shlex.quote(a) for a in args))
        # a file that shares its name with another of the batch is written under its run name
        text += [f"mv {shlex.quote(f'{rel_b}/decks/{a}')} {shlex.quote(f'{rel_b}/decks/{z}')}" for a, z in moves]
        # and its parent record (the CLI wrote it under the deck's first stem)
        for a, z in records[i]:
            a, z = f"{rel_b}/decks/{a}", f"{rel_b}/decks/{z}"
            text += [f"mkdir -p {shlex.quote(z)}",
                     f"mv {shlex.quote(a + '/' + parent_run.RECORD_NAME)} {shlex.quote(z + '/' + parent_run.RECORD_NAME)}",
                     f"rmdir {shlex.quote(a)}"]
    (B / "commands.sh").write_text("\n".join(text) + "\n")
    os.chmod(B / "commands.sh", 0o644)
    from mace import __version__
    record = {"version": 1, "mace_version": __version__, "created_at": datetime.now().isoformat(timespec="seconds"),
              "folder": st.rel_new(cwd), "calc": calc, "mode": b.mode, "selection": [it["rel"] for it in b.items.values()],
              "template_answers": b.template, "flags": b.flags, "overrides": b.overrides,
              "template_patches": b.template_patches, "override_patches": b.override_patches, "parents": parents,
              "representative": b.representative, "commands": [" ".join(shlex.quote(a) for a in c) for c in cmds],
              "job_ids": {}, "names": nm.record()}
    rules = {it["rel"]: it["magnetic_values"] for it in ok if (it.get("magnetic_values") or {}).get("magnetic.order")}
    if rules:
        # the batch's magnetic rule (the template's) and each file's own where an override sets another
        record["magnetic"] = {"rule": magnetic_values(b.template),
                              "files": {rel: v for rel, v in rules.items() if v != magnetic_values(b.template)}}
    (B / "batch.json").write_text(json.dumps(record, indent=1) + "\n")
    out = {"folder_rel": st.rel_new(B), "decks_rel": st.rel_new(decks_dir),
           "written": sorted(st.rel_new(x) for x in written), "backups": backups,
           "commands_rel": st.rel_new(B / "commands.sh"), "batch_json_rel": st.rel_new(B / "batch.json"),
           "template_options_rel": st.rel_new(B / "options" / "template.json"),
           "commands": text[4:], "code": max(codes) if codes else 0,
           "log": "\n".join(logs).replace(str(root) + os.sep, "")[-6000:],
           "one_file_per_parent": None if b.mode == "cif2d12" else (
               "opt2d12 and opt2d3 read one settings file per parent so each follow-up keeps its own parent's "
               "functional, basis and settings; template.json is the shared part"),
           "parents": parents}
    b.written = out
    return out


def write_code(st, b: Batch, name: str, overwrite: bool, ctx=None) -> Dict[str, Any]:
    """Another code's batch folder ``batch_<code>_<calc>_<date>/``: ``options/template.json`` (the options file),
    ``inputs/`` (the CIFs), the inputs ``mace convert --code <code>`` writes for them, ``commands.sh`` (its one
    command: ``bash commands.sh`` writes them again) and ``batch.json``. Nothing outside the folder is written."""
    root = st.root
    name = check_name(name or default_name(f"{b.code}_{b.calc}", b.folder))
    B = b.folder / name
    st.check_write(B / "x")
    if B.is_symlink():
        raise PermissionError(f"{st.rel_new(B)} is a symbolic link; nothing written")
    if B.exists() and not overwrite:
        raise SubmitConflict(f"{st.rel_new(B)} already exists (tick Overwrite to write into it)")
    ok = [it for it in b.items.values() if it["status"] == "ok"]
    if not ok:
        raise BatchError("No file of this batch has an input to write")
    # the CIFs are copied under their run names, so mace convert names each input after its own
    nm = batch_names(root, b, ok, owners_of(root, B) if overwrite else None)
    ren = nm.rename
    seen: Dict[str, List[str]] = {}
    for it in ok:                     # one inputs/ folder and one folder of inputs: every name once
        seen.setdefault("inputs/" + ren(it["rel"], Path(it["rel"]).name), []).append(it["rel"])
        for f in it["files"]:
            seen.setdefault(ren(it["rel"], f), []).append(it["rel"])
    check_unique(seen)
    targets = [B / "options", B / "inputs", B / "options" / "template.json", B / "commands.sh", B / "batch.json"]
    targets += [B / "inputs" / ren(it["rel"], Path(it["rel"]).name) for it in ok]
    targets += [B / ren(it["rel"], f) for it in ok for f in it["files"]]
    for t in targets:
        st.check_write(t)
    for sub_ in ("options", "inputs"):
        (B / sub_).mkdir(parents=True, exist_ok=True)
    for it in ok:
        shutil.copy2(root / it["rel"], B / "inputs" / ren(it["rel"], Path(it["rel"]).name))
    (B / "options" / "template.json").write_text(b.template_text or "", encoding="utf-8")
    cwd = b.folder
    rel_b = _rel(cwd, B)
    args = ["convert", "--code", b.code, "--batch", "--options-file", f"{rel_b}/options/template.json", "--cif-dir",
            f"{rel_b}/inputs", "--output-dir", rel_b]
    if ctx is not None:
        ctx.check()
        ctx.progress(0.1, f"mace convert --code {b.code} ({len(ok)} file{'' if len(ok) == 1 else 's'})")
    stage = Path(tempfile.mkdtemp(prefix=".mace-inputs-", dir=str(B)))
    try:
        run_args = list(args)
        run_args[run_args.index("--output-dir") + 1] = str(stage)
        r = clirun.run(clirun.mace_argv("--no-banner", *run_args), cwd, ctx, timeout=900, env=b.env)
        log = r.log.replace(str(stage), rel_b)
        written, backups = move_new_files(stage, B, st)
    finally:
        shutil.rmtree(stage, ignore_errors=True)
    made = {x.name for x in written}
    parents = {it["rel"]: _rel(root, B / ren(it["rel"], it["deck_name"])) for it in ok
               if it.get("deck_name") and ren(it["rel"], it["deck_name"]) in made}
    text = ["#!/bin/bash", f"# Re-create these inputs with: bash commands.sh (run it in {st.rel_new(cwd) or 'the served folder'})",
            "# MACE Batch Setup: one command per line, as typed at the command line.", "set -e",
            "mace " + " ".join(shlex.quote(a) for a in args)]
    (B / "commands.sh").write_text("\n".join(text) + "\n")
    os.chmod(B / "commands.sh", 0o644)
    from mace import __version__
    record = {"version": 1, "mace_version": __version__, "created_at": datetime.now().isoformat(timespec="seconds"),
              "folder": st.rel_new(cwd), "calc": b.calc, "mode": b.mode, "code": b.code,
              "selection": [it["rel"] for it in b.items.values()], "form_selection": b.selection,
              "form_values": b.values, "parents": parents, "representative": b.representative,
              "commands": [" ".join(shlex.quote(a) for a in args)], "job_ids": {}, "names": nm.record()}
    (B / "batch.json").write_text(json.dumps(record, indent=1) + "\n")
    out = {"folder_rel": st.rel_new(B), "decks_rel": st.rel_new(B), "code": r.returncode,
           "written": sorted(st.rel_new(x) for x in written), "backups": backups,
           "commands_rel": st.rel_new(B / "commands.sh"), "batch_json_rel": st.rel_new(B / "batch.json"),
           "template_options_rel": st.rel_new(B / "options" / "template.json"), "commands": text[4:],
           "log": log.replace(str(root) + os.sep, "")[-6000:], "one_file_per_parent": None, "parents": parents,
           "inputs": sorted(st.rel_new(x) for x in written if inputs_of(x))}
    b.written = out
    return out


def inputs_of(p: Path) -> bool:
    """A file another code's batch submits: its code claims it (``mace.codes.inputs``, ``mace submit``'s rule)."""
    from mace.codes.inputs import claimed_input
    return p.suffix not in (".d12", ".d3") and claimed_input(p) is not None


def record_jobs(root: Path, decks_rel: str, job_ids: List[str]) -> None:
    """After a submit of a batch's decks: its batch.json names the job ids (best effort)."""
    bj = (root / decks_rel).parent / "batch.json"
    if bj.is_symlink() or bj.parent.is_symlink():
        return
    try:
        data = json.loads(bj.read_text())
    except (OSError, ValueError):
        return
    decks = sorted(data.get("parents", {}).values())
    data["job_ids"] = {d: j for d, j in zip(decks, job_ids)} if len(decks) == len(job_ids) else {"all": job_ids}
    try:
        bj.write_text(json.dumps(data, indent=1) + "\n")
    except OSError:
        pass


# ------------------------------------------------------------------ routes
def _store(st) -> Store:
    s = getattr(st, "batches", None)
    if s is None:
        s = st.batches = Store()
    return s


def _folder(st, rel) -> Path:
    p = st.resolve(rel or ".", must_exist=True) if rel not in (None, "", ".") else st.root
    if not p.is_dir():
        raise BatchError("Batch Setup works on a folder")
    return p


def _plan_code_route(handler, st, gen, body: Dict[str, Any], folder: Path, paths: List[Path], code: str, calc: str):
    """batch/plan for another code: CIFs only, a calculation the code runs, the form's axes and values (``selection``:
    its method and ensemble; ``values``), each file through ``mace convert --code <code> --preview``."""
    from mace import codes
    from mace.codes import cli
    from .server import cli_task
    if not all(p.suffix.lower() in (".cif", ".mcif") for p in paths):
        raise BatchError(f"A {product(code)} batch is all CIFs")
    backend = codes.get(code)
    kinds = cli._calc_types(backend)
    calc = calc or (cli.DEFAULT_CALC if cli.DEFAULT_CALC in kinds else kinds[0])
    if calc not in kinds:
        raise BatchError(f"{backend.label} runs {', '.join(kinds)}, not {calc}")
    selection = body.get("selection") or {}
    values = body.get("values") or {}
    if not isinstance(selection, dict) or not isinstance(values, dict):
        raise BatchError("selection and values are objects")
    selection = {k: v for k, v in selection.items() if k in ("method", "ensemble", "dimensionality") and v not in
                 (None, "")}
    selection["calc_type"] = calc
    bid = str(body.get("batch_id") or "")
    store = _store(st)
    if bid:
        b = store.get(bid, gen)
        b.files, b.mode, b.calc, b.folder = paths, "code", calc, folder
        b.items = {}
    else:
        b = Batch("b" + secrets.token_hex(6), gen, folder, paths, "code", calc)
    b.code = code
    from . import code_setup
    from mace.utils.folder_settings import CODE_SETUP_ENV
    names = [key.split(".", 1)[1] for key, _ in CODE_SETUP_ENV.values()]    # the keys the page sends
    names += list(code_setup.REJOIN_ROWS)        # and the Settings rejoin setting (codeDefaults), as the code pane
    b.setting = {n: body[n] for n in names if n in body}
    b.env = code_setup._child_env(body, code)
    rep = body.get("representative")
    b.representative = st.rel(st.resolve(str(rep))) if rep else None
    store.put(b)
    t = cli_task(st, "batch-plan", f"Batch Setup: {len(paths)} {product(code)} {calc} input(s)",
                 lambda ctx: plan_code(st, b, selection, values, ctx),
                 client=handler.headers.get("X-Mace-Client"), supersede=("batch-plan", b.id))
    return gui_tasks.answer(handler, st.tasks, t, float(body.get("wait", gui_tasks.WAIT_S))
                            if isinstance(body.get("wait"), (int, float)) else gui_tasks.WAIT_S)


def post_route(handler, route: str, body: Dict[str, Any]):
    st = handler.state
    from .server import cli_task
    gen = getattr(st, "root_gen", 0)
    if route == "batch/scan":
        folder = _folder(st, body.get("folder"))
        filt = str(body.get("filter") or "cif")
        fu = body.get("followup_type")
        rec = bool(body.get("recursive"))
        code = other_code(body.get("code"))
        if code is not None and filt != "cif":          # another code: CIFs only (said before any task starts)
            raise BatchError(followup_other())
        named = {"code": code, "product": product(code), "why_cifs_only": followup_other()} if code else {}
        if filt == "cif" and code is None:
            # the Magnetic order rows of "Settings for all files" (one rule for every structure; MAG-SPEC §11.2)
            named["magnetic_fields"] = magnetic_fields()
        t = cli_task(st, "batch-scan", f"Batch Setup: scan {st.rel_new(folder) or '.'}",
                     lambda ctx: {**scan(st.root, folder, filt, fu, rec, code), "folder": st.rel_new(folder), **named},
                     client=handler.headers.get("X-Mace-Client"), supersede=("batch-scan", str(body.get("doc") or "")))
        return gui_tasks.answer(handler, st.tasks, t, float(body.get("wait", gui_tasks.WAIT_S))
                                if isinstance(body.get("wait"), (int, float)) else gui_tasks.WAIT_S)
    if route == "batch/stutsc":
        # the files' elements whose STUTSC the CLI refuses (soc_ecp.py): the SOC section grays it out
        files = body.get("files") or []
        if not isinstance(files, list) or len(files) > MAX_FILES or not all(isinstance(f, str) for f in files):
            raise BatchError("files is a list of the folder's files")
        paths = [st.resolve(f) for f in files]
        t = cli_task(st, "batch-stutsc", f"Batch Setup: elements of {len(paths)} file(s)",
                     lambda ctx: stutsc_choice(S.stutsc_refusals(paths, name=st.rel)),
                     client=handler.headers.get("X-Mace-Client"), supersede=("batch-stutsc", str(body.get("doc") or "")))
        return gui_tasks.answer(handler, st.tasks, t, float(body.get("wait", gui_tasks.WAIT_S))
                                if isinstance(body.get("wait"), (int, float)) else gui_tasks.WAIT_S)
    if route == "batch/plan" and "runs_as" in body and not body.get("files"):
        # a name typed in the Preview's "Runs as" (rel -> name; an empty name goes back to the rule's), checked by
        # the rule without planning the files again: each planned file's cells, and under a refused name why
        b = _store(st).get(str(body.get("batch_id") or ""), gen)
        typed = body.get("runs_as") or {}
        if not isinstance(typed, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in typed.items()):
            raise BatchError("runs_as is an object of file -> name")
        for rel, v in typed.items():
            if rel not in b.items:
                raise BatchError(f"{rel} is not in this batch")
            if v.strip():
                b.explicit[rel] = v.strip()
            else:
                b.explicit.pop(rel, None)
        shown_names(st.root, b)
        rels = [_rel(st.root, p) for p in b.files]
        out = [b.items[r] for r in rels if r in b.items]
        return handler._json({"batch_id": b.id, "mode": b.mode, "calc": b.calc,
                              **({"code": b.code, "product": product(b.code), "template": b.template_text}
                                 if b.code else {}),
                              "files": [{k: v for k, v in it.items() if k not in HIDDEN} for it in out],
                              "groups": len({it["group"] for it in out if it.get("group")}),
                              "refused": sum(1 for it in out if it["status"] != "ok"),
                              **({"magnetic": b.magnetic} if b.magnetic is not None else {})})
    if route == "batch/plan":
        folder = _folder(st, body.get("folder"))
        files = body.get("files") or []
        if not isinstance(files, list) or not files or len(files) > MAX_FILES:
            raise BatchError("files is a list of the folder's files")
        paths = [st.resolve(str(f)) for f in files]
        for p in paths:
            if not path_ok(p):
                raise BatchError(f"File names with spaces or shell characters cannot be submitted; rename {p.name}")
        calc = str(body.get("calc") or "").upper()
        code = other_code(body.get("code"))
        if code is not None:
            return _plan_code_route(handler, st, gen, body, folder, paths, code, calc)
        if all(p.suffix.lower() in (".cif", ".mcif") for p in paths):
            mode = "cif2d12"
            calc = calc or "OPT"
        elif all(p.suffix.lower() in S.OUT_SUFFIXES for p in paths):
            calc = calc or "SP"
            mode = followup_mode(calc)
        elif all(S.is_deck(p.name) for p in paths):
            calc = calc or "SP"
            if calc in S.CALC_TYPES["opt2d3"]:
                raise BatchError(S.deck_properties_refusal(paths[0].name, calc))
            mode = "opt2d12"
        else:
            raise BatchError("A batch is all CIFs, all .out files or all .d12 decks")
        S.check_calc(mode, calc)
        bid = str(body.get("batch_id") or "")
        store = _store(st)
        if bid:
            b = store.get(bid, gen)
            b.files, b.mode, b.calc, b.folder, b.code = paths, mode, calc, folder, None
        else:
            b = Batch("b" + secrets.token_hex(6), gen, folder, paths, mode, calc)
        rep = body.get("representative")
        if rep:
            b.representative = st.rel(st.resolve(str(rep)))
        store.put(b)
        template = body.get("template_answers") or {}
        overrides = body.get("overrides") or {}
        if not isinstance(template, dict) or not isinstance(overrides, dict):
            raise BatchError("template_answers and overrides are objects")
        flags = S.charge_flags(body.get("flags"), S.BATCH_CHARGE_FLAGS)
        tpatches = check_patches(body.get("template_patches"), "template_patches")
        opatches = body.get("override_patches") or {}
        if not isinstance(opatches, dict):
            raise BatchError("override_patches is an object")
        opatches = {str(k): check_patches(v, f"override_patches[{k}]") for k, v in opatches.items()}

        def get(k):
            return st.parse_cache.get(("setup",) + (json.dumps(k, default=str),))

        def put(k, v, n):
            st.parse_cache.put(("setup",) + (json.dumps(k, default=str),), v, n)
            st.ledger.enforce()
        t = cli_task(st, "batch-plan", f"Batch Setup: {len(paths)} {calc} deck(s)",
                     lambda ctx: plan(st.root, b, template, overrides, st.disk, (get, put), ctx, flags, tpatches, opatches),
                     client=handler.headers.get("X-Mace-Client"), supersede=("batch-plan", b.id))
        return gui_tasks.answer(handler, st.tasks, t, float(body.get("wait", gui_tasks.WAIT_S))
                                if isinstance(body.get("wait"), (int, float)) else gui_tasks.WAIT_S)
    if route == "batch/write":
        b = _store(st).get(str(body.get("batch_id") or ""), gen)
        name = str(body.get("name") or "") or default_name(f"{b.code}_{b.calc}" if b.code else b.calc, b.folder)
        check_name(name)
        B = b.folder / name
        st.check_write(B / "x")
        if B.exists() and not body.get("overwrite"):
            raise SubmitConflict(f"{st.rel_new(B)} already exists (tick Overwrite to write into it)")
        if B.exists():
            owners_of(st.root, B)                        # an earlier MACE's batch folder: refused before the task
        writer = write_code if b.code else write
        t = cli_task(st, "batch-write", f"Batch Setup: write {name}",
                     lambda ctx: writer(st, b, name, bool(body.get("overwrite")), ctx),
                     client=handler.headers.get("X-Mace-Client"))
        return gui_tasks.answer(handler, st.tasks, t, float(body.get("wait", gui_tasks.WAIT_S))
                                if isinstance(body.get("wait"), (int, float)) else gui_tasks.WAIT_S)
    raise BatchError(f"unknown batch route {route}")


def get_route(handler, route: str, query):
    st = handler.state
    q = lambda k, d=None: (query.get(k) or [d])[0]
    b = _store(st).get(q("batch_id", ""), getattr(st, "root_gen", 0))
    if route == "batch/deck":
        return handler._json(deck_text(b, q("rel", "")))
    if route == "batch/diff":
        against = q("against", "default")
        if against not in ("default", "template"):
            raise BatchError("against is default or template")
        return handler._json(deck_diff(b, q("rel", ""), against))
    raise BatchError(f"unknown batch route {route}")
