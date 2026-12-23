"""What a workflow is doing, derived on every call and never stored.

``mace workflow --status ID [--json]`` and ``mace workflow --list [--json]``
(and the GUI's Workflows view, which imports this module) read:

1. the plan, ``workflow_configs/workflow_plan_<id>.json`` (strict name: the
   ``*_updated.json`` copies are not plans);
2. the workflow's database, read-only: ``.mace_context_<id>/materials.db``,
   else its archive (``archived_workflows/<id>_<time>/``) or its exported
   results (``workflow_results/<id>/<id>_materials.db``), else the folder's
   ``materials.db`` (shared mode), rows whose settings carry the id;
3. your SLURM jobs, through the shared cached squeue reader
   (``mace.cluster.reader.squeue_own``);
4. the control file (``mace workflow --pause/--resume/--cancel``).

Each material x step gets one node state:

planned     not started, and its parent has not finished
waiting     its parent completed; the parent's job callback submits it
stale       waiting for longer than ``stale_minutes``: the callback did not
            run or failed (``mace engine --action process`` continues it)
held        its parent completed, and the plan has auto_progression off
paused / canceled
            its parent completed, and the workflow is paused / canceled
queued / running
            submitted; squeue (when available) says pending / running
ending      the database says queued/running, squeue no longer lists it: the
            job ended and its callback has not recorded it (yet)
completed / failed / canceled
recovering  the latest attempt was resubmitted by recovery
blocked     its parent failed or was canceled, or the parent was processed
            and this step was not created

A TAU step is one node for its job group (its strained single points):
``group`` counts them (done / total), ``tau`` is the fit's result once it is
there, and a TRANSPORT after it is ``waiting`` until then.

A row stands for the step its ``workflow_calc_type`` names when the plan's
sequence has that name (another code's ``calc_type`` holds its base kind: a
Quantum ESPRESSO OPT2 row says OPT), else for the step its ``calc_type``
names. A plan with ``plan_version`` (a mixed-code plan) also gives each node
its step's ``code``, where its geometry came from (``geometry_source``,
``geometry``), its ``flags``, the ``refused`` entry its parent stored when
the step could not follow it, the run's hand-off record (``handoff``: the
lines ``handoff_lines`` makes, which the Properties tab's run strip shows
too) and, for a sampled step and the steps after it in its branches, one
sub-node per frame (``frames``, step ``<KEY>#f<i>``) that the step's node
sums up in ``group``. A structure whose magnetic orderings are chosen among
(MAG-SPEC §12.4) has an entry in ``orderings``: the choice, or what it waits
for, with the lines the text prints under "Orderings:".

Works for workflows started from the CLI, the GUI, and plans written by
MACE 1.1.4 and 1.1.5 (ids without the random suffix included).
"""
import json
import re
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from mace.workflow.common.constants import CALC_TYPES, MODULE_STEP_TYPES
from mace.workflow.control import read_control, state_of

PLAN_RE = re.compile(r"^workflow_plan_(\d{8}_\d{6}(?:_[0-9a-f]{4})?)\.json$")
STALE_MINUTES = 30
STATUS_VERSION = 1

_DB_STATE = {
    "completed": "completed",
    "running": "running",
    "submitted": "queued", "pending": "queued", "queued": "queued",
    "failed": "failed", "error": "failed", "timeout": "failed",
    "cancelled": "canceled", "canceled": "canceled",  # british-ok: stored database value
    "resubmitted": "recovering",
    # waiting for a slot of the user-wide queue budget (mace/queue/budget.py)
    "held": "held",
}
HELD_REASON_WORDS = {"budget": "queue budget full", "workflow_cap": "the workflow's max_jobs reached",
                     "slurm_limit": "SLURM refused it (submit limit)",
                     "untrusted": "its database is not on your list of trusted databases"}
_ACTIVE = ("queued", "running", "ending", "waiting", "recovering")
_PROBLEM = ("failed", "blocked", "stale")
# the status node's geometry line (the mixed-code workflow contract §7) and the hand-off record's lines
GEOMETRY_FROM = "geometry from {parent} {kind}"
GEOMETRY_FROM_FRAME = "geometry from {parent} {kind}, frame {frame}"
NOT_STARTED = "not started: {reason}"
# a step whose settings are a deck the user gave with the material's first deck (the plan's input_steps)
SETTINGS_FROM = "{step}: settings from {deck}"
# a TRANSPORT waiting for the DOSS the engine added for it at run time (no trustworthy E_F), in a branch or not
ADDED_DOSS_WAIT = "waiting for the added DOSS ({calc_id})"
# the added DOSS ended without a Fermi energy for its step: the step cannot start (as after a failed parent)
ADDED_DOSS_ENDED = "the added DOSS ({calc_id}) {state}"


# ------------------------------------------------------------------ plans
def plan_files(folder: Union[str, Path]) -> Dict[str, Path]:
    """{workflow id: plan file} in ``folder/workflow_configs`` (strict names)."""
    out = {}
    configs = Path(folder) / "workflow_configs"
    try:
        entries = sorted(configs.iterdir())
    except OSError:
        return out
    for p in entries:
        m = PLAN_RE.match(p.name)
        if m and p.is_file():
            out[f"workflow_{m.group(1)}"] = p
    return out


def load_plan(folder: Union[str, Path], workflow_id: str) -> Optional[Dict[str, Any]]:
    path = plan_files(folder).get(workflow_id)
    if path is None:
        return None
    try:
        plan = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    return plan if isinstance(plan, dict) else None


# ------------------------------------------------------------------ database
def database_of(folder: Union[str, Path], workflow_id: str, plan: Optional[Dict[str, Any]] = None
                ) -> Optional[Path]:
    """The database holding the workflow's calculations, or None. A plan can name any file, and a link lead to one: MACE
    GUI opens a database in its folder only (``recorded_files.may_open``), and one it does not open counts as gone."""
    db = _database_of(Path(folder), workflow_id, plan)
    from mace.utils.recorded_files import may_open
    return db if db is not None and may_open(db) else None


def _database_of(folder: Path, workflow_id: str, plan: Optional[Dict[str, Any]]) -> Optional[Path]:
    own = folder / f".mace_context_{workflow_id}" / "materials.db"
    if own.is_file():
        return own
    try:
        archived = sorted((folder / "archived_workflows").glob(f"{workflow_id}_*/materials.db"))
    except OSError:
        archived = []
    if archived:
        return archived[-1]
    # post-completion action 'export_and_delete' (engine.py): the context
    # was deleted after its database was exported here
    exported = folder / "workflow_results" / workflow_id / f"{workflow_id}_materials.db"
    if exported.is_file():
        return exported
    shared = folder / ((plan or {}).get("database") or "materials.db")
    return shared if shared.is_file() else None


def is_archived(db_path: Optional[Union[str, Path]]) -> bool:
    """True for a finished workflow's archived or exported database (read
    only; nothing is processed there)."""
    if not db_path:
        return False
    return Path(db_path).parent.parent.name in ("archived_workflows", "workflow_results")


def _settings(row: Dict[str, Any]) -> Dict[str, Any]:
    try:
        s = json.loads(row.get("settings_json") or "{}")
    except (TypeError, ValueError):
        return {}
    return s if isinstance(s, dict) else {}


def read_rows(db_path: Optional[Path], workflow_id: str) -> List[Dict[str, Any]]:
    """The workflow's calculation rows, read-only (never creates or locks the
    file for writing). In a workflow's own database rows without a
    workflow_id belong to it; in a shared one only rows stamped with it. The
    displaced supercells of a phonon calculation are none of its steps."""
    from mace.core.displaced_rows import is_sample
    if db_path is None or not Path(db_path).is_file():
        return []
    own_db = Path(db_path).parent.name.startswith(".mace_context_") or is_archived(db_path)
    try:
        conn = sqlite3.connect(f"file:{Path(db_path).resolve()}?mode=ro", uri=True, timeout=5)
    except sqlite3.Error:
        return []
    try:
        conn.row_factory = sqlite3.Row
        rows = [dict(r) for r in conn.execute("SELECT * FROM calculations")]
    except sqlite3.Error:
        return []
    finally:
        conn.close()
    out = []
    own = None
    for r in rows:
        st = _settings(r)
        wid = st.get("workflow_id")
        if (wid == workflow_id or (own_db and not wid)) and not is_sample(r):
            if str(r.get("status") or "").lower() == "held" and not is_archived(db_path):
                from mace.queue import trust        # why it waits, as this user's drain sees it
                own = trust.trusted(db_path) if own is None else own
                if not own:
                    r["settings_json"] = json.dumps({**st, "held_reason": "untrusted"})
            out.append(r)
    out.sort(key=lambda r: (r.get("created_at") or "", r.get("submitted_at") or ""))
    return out


# ------------------------------------------------------------------ squeue
def squeue_rows() -> Optional[List[Dict[str, Any]]]:
    """Your jobs from the shared, cached squeue reader (the site's scheduler
    backend's own list); None when the queue cannot be read here (the
    database's states are shown as they are)."""
    try:
        from mace.cluster import reader
        if not reader.own_jobs_readable():
            return None
        res = reader.squeue_own(fresh=True)
    except Exception:
        return None
    if res is None or res.error or not isinstance(res.value, list):
        return None
    return res.value


def _squeue_row(rows: Optional[List[Dict[str, Any]]], job_id: Optional[str]) -> Optional[Dict[str, Any]]:
    if rows is None or not job_id:
        return None
    for r in rows:
        if str(r.get("id", "")).strip() == str(job_id).strip():
            return r
    return {}          # SLURM reachable and the job is not listed


def _squeue_state(rows: Optional[List[Dict[str, Any]]], job_id: Optional[str]) -> Optional[str]:
    r = _squeue_row(rows, job_id)
    if r is None:
        return None
    if not r:
        return ""
    return str(r.get("state") or "").upper() or "PENDING"


# ------------------------------------------------------------------ rules
def base_type(calc_type: str) -> str:
    return calc_type.rstrip("0123456789") or calc_type


def parent_index(sequence: List[str], i: int) -> Optional[int]:
    """The step a step is built from: the nearest earlier step of a type it
    depends on (CALC_TYPES), else the step before it."""
    if i <= 0:
        return None
    if base_type(sequence[i]) in MODULE_STEP_TYPES:
        # ELASTIC, EOS, QHA, CPHF: the nearest OPT (the engine's choice, as for
        # FREQ), the nearest SP in a chain without one
        for want in ("OPT", "SP"):
            for j in range(i - 1, -1, -1):
                if base_type(sequence[j]) == want:
                    return j
    deps = CALC_TYPES.get(base_type(sequence[i]), {}).get("depends_on") or []
    for j in range(i - 1, -1, -1):
        if base_type(sequence[j]) in deps:
            return j
    # nothing is built from a module step: an OPT after one starts from the step before it
    j = i - 1
    while j > 0 and base_type(sequence[j]) in MODULE_STEP_TYPES:
        j -= 1
    return j


# a job MACE submitted this recently and squeue does not list yet is queued (the
# own-jobs answer is cached for a poll interval), not finishing
JUST_SUBMITTED_MINUTES = 2.0


def _age_minutes(stamp: Optional[str], now: datetime) -> Optional[float]:
    if not stamp:
        return None
    try:
        t = datetime.fromisoformat(str(stamp).replace("Z", ""))
    except ValueError:
        return None
    if t.tzinfo is not None:
        t = t.replace(tzinfo=None)
    return (now - t).total_seconds() / 60.0


def _material_ids(plan: Dict[str, Any]) -> List[str]:
    files = []
    for kind in ("cif", "d12"):
        files += list(((plan.get("input_files") or {}).get(kind)) or [])
    ids = []
    # two inputs of one name run under the names the plan gave them (input_names: path -> run name)
    input_names = plan.get("input_names") or {}
    for f in files:
        try:
            from mace.core import names
            from mace.core.identity import material_id_from_file
            mid = names.run_name(input_names, f) if input_names else material_id_from_file(str(f))
        except Exception:        # never fail a status for the id helper
            mid = Path(f).stem
        if mid not in ids:
            ids.append(mid)
    return ids


def _node(row_list: List[Dict[str, Any]], sq: Optional[List[Dict[str, Any]]],
          now: Optional[datetime] = None) -> Dict[str, Any]:
    latest = row_list[-1]
    state = _DB_STATE.get(str(latest.get("status") or "").lower(), "queued")
    job = latest.get("slurm_job_id")
    in_queue = _squeue_state(sq, job)
    sq_row = _squeue_row(sq, job) or {}
    if state in ("queued", "running") and in_queue is not None:
        age = _age_minutes(latest.get("submitted_at") or latest.get("created_at"), now or datetime.now())
        if in_queue == "" and state == "queued" and age is not None and age < JUST_SUBMITTED_MINUTES:
            pass                      # a cached squeue answer may predate the submission
        elif in_queue == "":
            state = "ending"
        elif in_queue in ("RUNNING", "COMPLETING", "CONFIGURING"):
            state = "running"
        else:
            state = "queued"
    extra: Dict[str, Any] = {}
    if str(latest.get("status") or "").lower() == "held":
        st = _settings(latest)
        why = st.get("held_reason") or "budget"
        extra = {"held_reason": why, "held_since": st.get("held_since"),
                 "reason": HELD_REASON_WORDS.get(why, why)}
    return {
        **extra,
        "state": state,
        "calc_id": latest.get("calc_id"),
        "job_id": job,
        "squeue_state": in_queue or None,
        "attempts": len(row_list),
        "attempt_ids": [r.get("calc_id") for r in row_list],
        "db_status": latest.get("status"),
        "error_type": latest.get("error_type"),
        "input_file": latest.get("input_file"),
        "output_file": latest.get("output_file"),
        "submitted_at": latest.get("submitted_at"),
        "completed_at": latest.get("completed_at"),
        "processed": bool(_settings(latest).get("workflow_processed")),
        "elapsed": sq_row.get("elapsed"),
        "time_limit": sq_row.get("time_limit"),
    }


def _tau_node(row_list: List[Dict[str, Any]], sq: Optional[List[Dict[str, Any]]],
              now: Optional[datetime] = None) -> Dict[str, Any]:
    """A TAU step's node: its strained runs as one group (tau_step.py)."""
    from mace.workflow import tau_step
    work = next((Path(r["work_dir"]) for r in row_list if r.get("work_dir")), None)
    from mace.utils.recorded_files import may_open
    manifest, summary = (tau_step.read_json(work / f) if work and may_open(work / f) else None
                         for f in (tau_step.MANIFEST, tau_step.SUMMARY))
    names = {m["member"]: Path(m["deck"]).stem for m in (manifest or {}).get("members") or []}
    by: Dict[str, List[Dict[str, Any]]] = {}
    for r in row_list:
        m = tau_step._member_of(r, names) if names else r.get("calc_id")
        by.setdefault(m or r.get("calc_id"), []).append(r)
    members = [dict(_node(rs, sq, now), member=m) for m, rs in by.items()]
    states = [x["state"] for x in members]
    total = len(names) or len(members)
    node = _node(row_list, sq, now)
    if summary is not None:
        node["state"] = "completed"
    elif any(st in ("running", "ending") for st in states):
        node["state"] = "running"
    elif any(st in ("queued", "held", "recovering") for st in states):
        node["state"] = "queued"
    elif len(members) >= total and all(st in ("completed", "failed", "canceled") for st in states):
        node["state"] = "waiting"             # the fit waits for the BAND / DOSS runs (the masses)
        node["reason"] = "the strained runs have finished; the fit waits for the masses (BAND, DOSS)"
    node["group"] = {"total": total, "done": states.count("completed"),
                     "failed": sum(st in ("failed", "canceled") for st in states),
                     "running": sum(st in ("running", "ending") for st in states), "members": members}
    node["attempts"] = 1
    if summary is not None:
        node["tau"] = {k: summary.get(k) for k in ("used_fs", "computed_fs", "fallback", "reason",
                                                    "low_confidence", "held", "carrier", "carrier_reason",
                                                    "axis", "axes", "axes_reason", "results", "warnings",
                                                    "members", "temperature_k", "json")}
        if summary.get("to_go_on"):
            node["tau"]["to_go_on"] = summary["to_go_on"]
        node["tau"]["line"] = tau_step.line(summary)
        node["tau"]["dir"] = str(work)
    return node


def _row_step(row: Dict[str, Any], sequence: List[str]) -> Optional[str]:
    """The plan step a row stands for: its ``workflow_calc_type`` when the sequence has it (the engine's own rule;
    never counted by type, never its ``workflow_step``, which the CRYSTAL generators fill with the parent's step + 1
    or True), else its ``calc_type``."""
    wct = _settings(row).get("workflow_calc_type")
    if isinstance(wct, str) and wct in sequence:
        return wct
    return row.get("calc_type")


def _flags(row: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    try:
        f = json.loads((row or {}).get("flags_json") or "{}")
    except (TypeError, ValueError):
        return {}
    return f if isinstance(f, dict) else {}


def _unstarted(parent: Optional[Dict[str, Any]], parent_name: Optional[str], refused: Optional[Dict[str, Any]],
               control_state: str, auto_off: bool, now: datetime, stale_minutes: float) -> Dict[str, Any]:
    """The node of a step with no row yet, from the node it is built from (None: a first step). ``refused``: the
    entry the parent row stored when this step could not follow it (a plan with ``plan_version`` only)."""
    node: Dict[str, Any] = {"state": "planned", "attempts": 0}
    if parent is None:
        return node
    if parent["state"] == "completed":
        if refused is not None:
            node["state"] = "blocked"
            node["reason"] = str(refused.get("reason") or "")
        elif control_state in ("paused", "canceled"):
            node["state"] = control_state
        elif auto_off:
            node["state"] = "held"
        elif parent.get("processed"):
            node["state"] = "blocked"
            node["reason"] = "the parent was processed and this step was not created"
        else:
            age = _age_minutes(parent.get("completed_at"), now)
            node["state"] = "stale" if age is not None and age > stale_minutes else "waiting"
    elif parent["state"] in ("failed", "canceled", "blocked"):
        node["state"] = "blocked"
        node["reason"] = f"{parent_name} {parent['state']}"
    return node


def _refusal(rows: Optional[List[Dict[str, Any]]], key: str) -> Optional[Dict[str, Any]]:
    """The ``handoff_refused`` entry the latest of ``rows`` (a parent's) stored for the plan step ``key``."""
    if not rows:
        return None
    for e in _settings(rows[-1]).get("handoff_refused") or []:
        if isinstance(e, dict) and e.get("step") == key:
            return {"step": e.get("step"), "reason": e.get("reason"), "fix": e.get("fix")}
    return None


def _summary_state(states: List[str]) -> str:
    """The state of a sampled step's node from its frames' states."""
    if states and all(s == "completed" for s in states):
        return "completed"
    for group, state in ((("running", "ending"), "running"), (("queued", "held", "recovering"), "queued"),
                         (("waiting", "stale"), "waiting"), (("paused",), "paused"), (("planned",), "planned"),
                         (("failed",), "failed"), (("blocked",), "blocked"), (("canceled",), "canceled")):
        if any(s in group for s in states):
            return state
    return "planned"


def _frame_order(keys) -> List[Any]:
    try:
        return sorted(keys)
    except TypeError:
        return sorted(keys, key=str)


def _source_kind(row: Dict[str, Any]) -> str:
    """The geometry line's ``{kind}`` of a parent row: an MD run's ensemble in upper case (its run record's
    ``settings_json.md.ensemble``, as the run's code stores it; ``MD`` when it records none), else its step kind."""
    kind = base_type(str(row.get("calc_type") or "")) or "run"
    if kind == "MD":
        md = _settings(row).get("md")
        ens = md.get("ensemble") if isinstance(md, dict) else None
        return ens.upper() if isinstance(ens, str) and ens.strip() else "MD"
    return kind


def code_label(code: Optional[str], product: bool = False) -> str:
    """A code's short label (``QE``), or its product name (``Quantum ESPRESSO``); the name itself when unknown."""
    from mace import codes
    try:
        e = codes.entry(str(code))
    except codes.UnknownCode:         # never fail a status for a code this MACE does not know
        return str(code)
    return (e.product_name or e.label) if product else e.label


def geometry_text(code: Optional[str], kind: str, frame: Optional[int] = None) -> str:
    """``geometry from LAMMPS NVT, frame 100`` / ``geometry from QE OPT`` (the mixed-code workflow contract §7)."""
    if frame is None:
        return GEOMETRY_FROM.format(parent=code_label(code), kind=kind)
    return GEOMETRY_FROM_FRAME.format(parent=code_label(code), kind=kind, frame=frame)


def handoff_lines(settings: Optional[Dict[str, Any]], flags: Optional[Dict[str, Any]]) -> List[str]:
    """The hand-off record of a run as lines, read from its row: ``settings`` (its ``settings_json``; the record is
    ``settings["handoff"]``: answers, substitutions, not_carried, notes, frame, kmesh) and ``flags`` (its
    ``flags_json``: the trajectory frame, frame_fallback, nonstationary). The one formatter of
    ``mace workflow --status``, the GUI's workflow view and the Properties tab's run strip; [] when the row has none."""
    rec = settings.get("handoff") if isinstance(settings, dict) else None
    rec = rec if isinstance(rec, dict) else {}
    flags = flags if isinstance(flags, dict) else {}
    out: List[str] = []

    def add(line: str) -> None:
        if line and line not in out:
            out.append(line)
    frame = rec.get("frame") if isinstance(rec.get("frame"), dict) else {}
    taken = flags.get("from_trajectory_frame") if isinstance(flags.get("from_trajectory_frame"), dict) else {}
    index, rule = taken.get("index"), taken.get("rule")
    if index is None and frame.get("indices"):
        index = frame["indices"][0]
    if rule is None and isinstance(frame.get("rule"), dict):
        try:
            from mace.core.trajectory import FrameRule
            rule = FrameRule.from_dict(frame["rule"]).text()
        except (KeyError, TypeError, ValueError):     # a record this MACE cannot read: the index alone
            rule = None
    if index is not None:
        detail = [f"frame rule {rule}"] if rule and str(rule) != str(index) else []
        if frame.get("discarded"):
            detail.append(f"the first {frame['discarded']} frames cut as equilibration")
        add(f"Frame {index} of the parent's trajectory" + (f" ({'; '.join(detail)})" if detail else ""))
    marks = [word for key, word in (("nonstationary", "not a stationary point"), ("frame_fallback", "frame fallback"))
             if flags.get(key)]
    if marks:
        add("Flagged: " + ", ".join(marks))
    for sub in rec.get("substitutions") or []:
        if isinstance(sub, dict) and sub.get("reason"):
            add(str(sub["reason"]))
    carried = [str(x) for x in rec.get("not_carried") or [] if x]
    if carried:
        add("Not carried: " + ", ".join(carried))
    mesh = rec.get("kmesh") if isinstance(rec.get("kmesh"), dict) else {}
    if mesh.get("grid"):
        add("k mesh: " + "x".join(str(g) for g in mesh["grid"]) + (f" ({mesh['rule']})" if mesh.get("rule") else ""))
    answers = rec.get("answers") if isinstance(rec.get("answers"), dict) else {}
    if answers:
        from mace.codes.handoff import ANSWER_LABELS, ANSWER_WORDS
        for k, v in answers.items():
            words = ANSWER_WORDS.get((k, v), v) if isinstance(v, str) else v
            add(f"{ANSWER_LABELS.get(k, k)}: {words}")
    for note in rec.get("notes") or []:
        add(str(note))
    return out


# a FREQ after a "direct" hand-off (flags_json.nonstationary, contracts/MIXED.md §2.5: "flagged in plots and the GUI")
NONSTATIONARY_NOTE = ("This frequency run used its parent's geometry as it is (--freq-geometry direct), not an "
                      "optimized minimum: imaginary modes and shifted frequencies are expected.")


def plot_note(output, db=None) -> Optional[str]:
    """The note every plot of the run whose output is ``output`` carries (NONSTATIONARY_NOTE), or None: the one
    reader of the mode viewer, the spectra and ``mace plotting`` (GUI and CLI). The flag is read from the hand-off
    record beside the output (``<job>.handoff/handoff.json``, ``codes.next.record_crystal``), which wins, else from
    the run's materials.db row (``db``, else the nearest beside or above it; "none": no database)."""
    from mace.codes.parent_run import load_record, record_path
    from mace.utils.recorded_files import may_open
    out = Path(output)
    rec = load_record(out) if may_open(record_path(out)) else None
    flags = rec.get("flags") if rec is not None else None
    if not isinstance(flags, dict):
        from mace.database import arrays
        conn, calc_id = arrays._run_conn(out, db)
        flags = {}
        if conn is not None:
            try:
                row = conn.execute("SELECT flags_json FROM calculations WHERE calc_id = ?", (calc_id,)).fetchone()
                flags = json.loads(row[0] or "{}") if row else {}
            except (sqlite3.Error, ValueError):     # a database without the column (before 1.1.7), or a bad cell
                flags = {}
            finally:
                conn.close()
    return NONSTATIONARY_NOTE if isinstance(flags, dict) and flags.get("nonstationary") is True else None


def _frame_name(step_id: str) -> str:
    """A frame sub-node's id in words, as the Workflows view names it: ``SP_2#f100`` -> ``SP (step 2), frame 100``;
    an ordering's sub-node ``SP_1#AFM-2`` -> ``SP (step 1), ordering AFM-2``."""
    m = re.match(r"^(.*)_(\d+)#f(\d+)$", str(step_id or ""))
    if m:
        return f"{m.group(1)} (step {m.group(2)}), frame {m.group(3)}"
    m = re.match(r"^(.*)_(\d+)#(.+)$", str(step_id or ""))
    return f"{m.group(1)} (step {m.group(2)}), ordering {m.group(3)}" if m else str(step_id)


def _orderings_of(plan: Dict[str, Any]) -> Dict[str, Dict[str, str]]:
    """{material: {branch number: ordering id}} of every structure the plan runs with more than one magnetic ordering
    (``plan["magnetic"]["structures"]``, MAG-SPEC §12.2): every step of such a material is branched, one branch per
    ordering."""
    structures = (plan.get("magnetic") or {}).get("structures") if isinstance(plan.get("magnetic"), dict) else None
    out = {}
    for name, entry in (structures or {}).items():
        branches = entry.get("branches") if isinstance(entry, dict) else None
        if isinstance(branches, dict) and len(branches) > 1:
            out[str(name)] = {str(k): str(v) for k, v in branches.items()}
    return out


def _has_frames(mine: List[Dict[str, Any]], parent: Optional[Dict[str, Any]]) -> bool:
    """Whether a step of a sampled-frame branch has frames to show: rows of a branch, or a parent with frames."""
    return any(_settings(r).get("frame_branch") is not None for r in mine) or bool((parent or {}).get("frames"))


def _branched_node(step: str, key: str, mine: List[Dict[str, Any]], parent: Optional[Dict[str, Any]],
                   parent_name: Optional[str], rows_of: Dict[str, List[Dict[str, Any]]], step_of: Dict[str, str],
                   by_id: Dict[str, Dict[str, Any]], code: str, sq: Optional[List[Dict[str, Any]]], now: datetime,
                   control_state: str, auto_off: bool, stale_minutes: float,
                   added: Optional[Dict[Any, List[Dict[str, Any]]]] = None,
                   orderings: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
    """The node of a sampled step, or of a later step in its branches (round 38 "2a": one branch per sampled
    frame): one sub-node per frame (``frames``, step ``<KEY>#f<i>``, its rows those with ``frame_branch`` i; a later
    step's sub-node is built from the previous step's sub-node of the same frame), each with its own state and
    attempts, summed up in ``group`` (done / total). The K rows of one step are never read as retries. ``added``:
    {frame: the rows of the DOSS the engine added in that branch for this step}; a frame waits for its DOSS as an
    unbranched step does. ``orderings`` ({branch number: ordering id}, a material with several magnetic orderings):
    a branch is an ordering, its sub-node ``<KEY>#<id>`` with ``"ordering": "<id>"`` beside ``"frame"``."""
    by: Dict[Any, List[Dict[str, Any]]] = {}
    for r in mine:
        b = _settings(r).get("frame_branch")
        if b is None:
            step_of[r.get("calc_id")] = key
        else:
            by.setdefault(b, []).append(r)
    up_frames = {f["frame"]: f for f in (parent or {}).get("frames") or []}
    frames = []
    for b in _frame_order(set(by) | set(up_frames)):
        rs = by.get(b, [])
        up = up_frames.get(b) or parent
        ordering = (orderings or {}).get(str(b))
        sub_id = f"{key}#{ordering}" if ordering else f"{key}#f{b}"
        refused = None
        doss = (added or {}).get(b)
        doss_state = _node(doss, sq, now)["state"] if doss else None
        if rs:
            sub = _node(rs, sq, now)
        elif doss and doss_state not in ("completed", "failed", "canceled"):
            sub = {"state": "waiting", "attempts": 0,
                   "reason": ADDED_DOSS_WAIT.format(calc_id=doss[-1].get("calc_id"))}
        elif doss and doss_state != "completed":
            sub = {"state": "blocked", "attempts": 0,
                   "reason": ADDED_DOSS_ENDED.format(calc_id=doss[-1].get("calc_id"), state=doss_state)}
        else:
            refused = _refusal(rows_of.get(up["step"]) if up else None, key)
            sub = _unstarted(up, _frame_name(up["step"]) if b in up_frames else parent_name, refused, control_state,
                             auto_off, now, stale_minutes)
        sub["step"] = sub_id
        sub["calc_type"] = step
        sub["frame"] = b
        if ordering:
            sub["ordering"] = ordering
        sub["parent"] = up["step"] if up else None
        rows_of[sub_id] = rs
        step_of.update((r.get("calc_id"), sub_id) for r in rs)
        _v2_keys(sub, rs, code, by_id, step_of, refused)
        frames.append(sub)
    states = [f["state"] for f in frames]
    return {"state": _summary_state(states), "attempts": 1 if any(f["attempts"] for f in frames) else 0,
            "group": {"total": len(frames), "done": states.count("completed"),
                      "failed": sum(s in ("failed", "canceled") for s in states),
                      "running": sum(s in ("running", "ending") for s in states)},
            "frames": frames}


def _v2_keys(node: Dict[str, Any], mine: List[Dict[str, Any]], code: str, by_id: Dict[str, Dict[str, Any]],
             step_of: Dict[str, str], refused: Optional[Dict[str, Any]]) -> None:
    """The keys a node of a plan with ``plan_version`` adds, from its latest row: the step's code, the geometry's
    source (``{calc_id, step, code, frame}``) and its line, the flags, the refused edge, the hand-off lines."""
    latest = mine[-1] if mine else None
    flags = _flags(latest)
    source = text = None
    src_id = (latest or {}).get("geometry_source_calc_id")
    if src_id:
        src = by_id.get(src_id)
        taken = flags.get("from_trajectory_frame") if isinstance(flags.get("from_trajectory_frame"), dict) else {}
        frame = taken.get("index")
        from mace.core.run import code_of
        source = {"calc_id": src_id, "step": step_of.get(src_id), "code": code_of(src) if src else None,
                  "frame": frame}
        if src is not None:
            text = geometry_text(source["code"], _source_kind(src), frame)
    node["code"] = code
    node["geometry_source"] = source
    node["geometry"] = text
    node["flags"] = {"nonstationary": bool(flags.get("nonstationary")),
                     "frame_fallback": bool(flags.get("frame_fallback"))}
    node["refused"] = refused
    node["handoff"] = handoff_lines(_settings(latest), flags) if latest else []


def workflow_status(folder: Union[str, Path], workflow_id: str,
                    squeue: Optional[List[Dict[str, Any]]] = None, use_squeue: bool = True,
                    stale_minutes: float = STALE_MINUTES, now: Optional[datetime] = None,
                    eta: bool = False) -> Optional[Dict[str, Any]]:
    """The derived status of one workflow (a JSON-ready dict), or None when
    ``folder`` has no plan of that id. ``squeue`` injects squeue rows
    (tests, the GUI's own cache); else the shared reader is asked when
    ``use_squeue``. ``eta`` adds each running node's time left
    (``status_eta``)."""
    folder = Path(folder).resolve()
    plan = load_plan(folder, workflow_id)
    if plan is None:
        return None
    now = now or datetime.now()
    sequence = [str(s) for s in plan.get("workflow_sequence") or []]
    db = database_of(folder, workflow_id, plan)
    rows = read_rows(db, workflow_id)
    sq = squeue if squeue is not None else (squeue_rows() if use_squeue else None)
    control = read_control(folder, workflow_id)
    control_state = state_of(control)
    auto = (plan.get("execution_settings") or {}).get("auto_progression", True)
    if isinstance(auto, str):
        auto = auto.strip().lower() not in ("false", "no", "off", "0")
    auto_off = auto is False or auto == 0

    from mace.workflow.manual_progress import input_step_deck
    materials = _material_ids(plan)
    # the structures the plan runs with magnetic orderings, before any row exists (a spec of studies alone)
    for mid in ((plan.get("magnetic") or {}).get("structures") or {}) if isinstance(plan.get("magnetic"), dict) else ():
        if mid not in materials:
            materials.append(mid)
    orderings = _orderings_of(plan)
    for r in rows:
        if r.get("material_id") and r["material_id"] not in materials:
            materials.append(r["material_id"])

    # a plan with plan_version: each step's code (the plan's step_configurations, CRYSTAL when a step names none) and
    # the steps of the sampled-frame branches (a sample:K frame rule or frame_branches, and every step built from one)
    v2 = bool(plan.get("plan_version"))
    cfgs = plan.get("step_configurations") if isinstance(plan.get("step_configurations"), dict) else {}
    step_codes: List[str] = []
    branched = set()
    for i, step in enumerate(sequence):
        cfg = cfgs.get(f"{step}_{i + 1}") if isinstance(cfgs.get(f"{step}_{i + 1}"), dict) else {}
        step_codes.append(str(cfg.get("code") or "crystal"))
        frame = (cfg.get("handoff") or {}).get("frame") if isinstance(cfg.get("handoff"), dict) else None
        p = parent_index(sequence, i)
        if v2 and (cfg.get("frame_branches") or str(frame or "").startswith("sample:") or p in branched):
            branched.add(i)
    by_id = {r.get("calc_id"): r for r in rows if r.get("calc_id")}

    out_materials = []
    counts: Dict[str, int] = {}
    for mid in materials:
        nodes: List[Dict[str, Any]] = []
        added: Dict[int, Dict[str, Any]] = {}
        rows_of: Dict[str, List[Dict[str, Any]]] = {}     # node step id -> its rows (a plan with plan_version)
        step_of: Dict[str, str] = {}                     # calc id -> its node's step id
        # a material with several magnetic orderings is branched from its first step, one branch per ordering
        its_orderings = orderings.get(mid)
        its_branched = set(range(len(sequence))) if its_orderings else branched
        for i, step in enumerate(sequence):
            mine = [r for r in rows if r.get("material_id") == mid and _row_step(r, sequence) == step]
            key = f"{step}_{i + 1}"
            p = parent_index(sequence, i)
            if v2 and i in its_branched and _has_frames(mine, nodes[p] if p is not None else None):
                added_in: Dict[Any, List[Dict[str, Any]]] = {}
                for r in rows:
                    if r.get("material_id") == mid and _settings(r).get("inserted_for") == step \
                            and _settings(r).get("frame_branch") is not None:
                        added_in.setdefault(_settings(r)["frame_branch"], []).append(r)
                node = _branched_node(step, key, mine, nodes[p] if p is not None else None,
                                      sequence[p] if p is not None else None, rows_of, step_of, by_id,
                                      step_codes[i], sq, now, control_state, auto_off, stale_minutes, added_in,
                                      its_orderings)
                # a structure whose orderings are chosen among (MAG-SPEC §12.4, the decision file read, never the
                # rows): a later step waits for the choice as one node, then shows the chosen orderings only (one
                # node held or blocked with the decision's reason); a screening ordering the choice left out keeps its
                # node and is not counted in the workflow's state
                left_out = set()
                if its_orderings and (((plan.get("magnetic") or {}).get("structures") or {}).get(mid) or {}).get("gated"):
                    from mace.magnetic import choice
                    decision = choice.decision_of(plan, mid, rows, sequence, workflow_id)[1]
                    chosen = set(decision.get("chosen_branches") or []) if (decision or {}).get("state") == "chosen"                         else None
                    if i == 0 and chosen is not None:
                        left_out = {f["frame"] for f in node["frames"] if f["frame"] not in chosen}
                    elif i > 0 and chosen is not None:
                        node["frames"] = [f for f in node["frames"] if f["frame"] in chosen]
                        kept = [f["state"] for f in node["frames"]]
                        node.update(state=_summary_state(kept), group={
                            "total": len(kept), "done": kept.count("completed"),
                            "failed": sum(x in ("failed", "canceled") for x in kept),
                            "running": sum(x in ("running", "ending") for x in kept)})
                    elif i > 0:
                        node = {"state": "waiting" if decision is None else str(decision.get("state")), "attempts": 0,
                                "reason": choice.WAITS if decision is None else decision.get("reason"), "frames": [],
                                "group": {"total": 0, "done": 0, "failed": 0, "running": 0}}
                        counts[node["state"]] = counts.get(node["state"], 0) + 1
                node["step"] = key
                node["calc_type"] = step
                node["parent"] = None if p is None else f"{sequence[p]}_{p + 1}"
                _v2_keys(node, [], step_codes[i], by_id, step_of, None)
                nodes.append(node)
                for f in node["frames"]:
                    if f["frame"] not in left_out:
                        counts[f["state"]] = counts.get(f["state"], 0) + 1
                if added_in:
                    # the DOSS the engine added in each branch for this step: a node of its own after it (inserted
                    # below, as the unbranched one), one sub-node per branch built from the same parent as the step
                    doss = _branched_node("DOSS", f"DOSS (added for {step})",
                                          [r for b in _frame_order(added_in) for r in added_in[b]], None, None,
                                          rows_of, step_of, by_id, step_codes[i], sq, now, control_state, auto_off,
                                          stale_minutes, None, its_orderings)
                    served = {f["frame"]: f for f in node["frames"]}
                    for f in doss["frames"]:
                        f["parent"] = (served.get(f["frame"]) or {}).get("parent")
                        f["added_for"] = (served.get(f["frame"]) or {}).get("step")
                        counts[f["state"]] = counts.get(f["state"], 0) + 1
                    _v2_keys(doss, [], step_codes[i], by_id, step_of, None)
                    added[i] = doss
                continue
            # the entry the parent row stored when this step could not follow it (a plan with plan_version)
            refused = None
            if v2 and p is not None and not mine:
                refused = _refusal(rows_of.get(f"{sequence[p]}_{p + 1}"), key)
            tau = _tau_of(sequence, step)
            # a DOSS the engine added at run time for this TRANSPORT (no trustworthy E_F)
            ins = [r for r in rows if r.get("material_id") == mid and _settings(r).get("inserted_for") == step]
            if ins:
                added[i] = _node(ins, sq, now)
            if mine and base_type(step) == "TAU":
                node = _tau_node(mine, sq, now)
            elif mine:
                node = _node(mine, sq, now)
                rt = _settings(mine[-1]).get("relaxation_time")
                if isinstance(rt, dict) and rt.get("relaxation_time_fs") is not None:
                    node["relaxation_time"] = rt
            elif tau and nodes[sequence.index(tau)]["state"] != "completed":
                # a TRANSPORT after a TAU step starts once its tau is known
                t_node = nodes[sequence.index(tau)]
                node = {"state": "planned", "attempts": 0}
                if t_node["state"] in ("blocked", "canceled", "paused"):
                    node["state"] = t_node["state"]
                elif t_node["state"] != "planned":
                    node["state"] = "waiting"
                    node["reason"] = f"waiting for its relaxation time ({tau}_{sequence.index(tau) + 1})"
            elif ins and added[i]["state"] not in ("completed", "failed", "canceled"):
                node = {"state": "waiting", "attempts": 0,
                        "reason": ADDED_DOSS_WAIT.format(calc_id=ins[-1].get("calc_id"))}
            elif ins and added[i]["state"] != "completed":
                node = {"state": "blocked", "attempts": 0,
                        "reason": ADDED_DOSS_ENDED.format(calc_id=ins[-1].get("calc_id"), state=added[i]["state"])}
            elif tau and (nodes[sequence.index(tau)].get("tau") or {}).get("held"):
                node = {"state": "held", "attempts": 0,
                        "reason": f"the {tau} step is strict: {nodes[sequence.index(tau)]['tau']['line']}"}
            else:
                node = _unstarted(nodes[p] if p is not None else None, sequence[p] if p is not None else None,
                                  refused, control_state, auto_off, now, stale_minutes)
                if p is None and i == 0 and control_state == "canceled":
                    node["state"] = "canceled"
            node["step"] = key
            node["calc_type"] = step
            node["parent"] = None if p is None else f"{sequence[p]}_{p + 1}"
            settings_deck = input_step_deck(plan, mid, step)
            if settings_deck is not None:
                # two decks that are the steps of one material: this step's settings are the later deck's
                node["settings_from"] = settings_deck.name
            if v2:
                rows_of[key] = mine
                step_of.update((r.get("calc_id"), key) for r in mine)
                _v2_keys(node, mine, step_codes[i], by_id, step_of, refused)
            nodes.append(node)
            counts[node["state"]] = counts.get(node["state"], 0) + 1
            if i in added:
                counts[added[i]["state"]] = counts.get(added[i]["state"], 0) + 1
        # each added DOSS after the step it serves (the plan file is not rewritten)
        for i in sorted(added, reverse=True):
            node = added[i]
            node["step"] = f"DOSS (added for {sequence[i]})"
            node["calc_type"] = "DOSS"
            node["parent"] = nodes[i]["parent"]
            node["added_for"] = nodes[i]["step"]
            nodes.insert(i + 1, node)
        out_materials.append({"material_id": mid, "nodes": nodes})

    states = set(counts)
    if control_state in ("paused", "canceled"):
        overall = control_state
    elif not out_materials or not sequence:
        overall = "planned"
    elif states == {"completed"}:
        overall = "completed"
    elif states & set(_ACTIVE):
        overall = "running"
    elif states & set(_PROBLEM):
        overall = "attention"
    elif states <= {"planned"}:
        overall = "planned"
    else:
        overall = "running"

    held: Dict[str, int] = {}
    for m in out_materials:
        for n in m["nodes"]:
            if n.get("held_reason"):
                held[n["held_reason"]] = held.get(n["held_reason"], 0) + 1

    from mace.queue import trust as _trust
    trust = {"trusted": True} if db is None or is_archived(db) or _trust.trusted(db, workflow_id) else \
        {"trusted": False, "line": _trust.line(db, workflow_id=workflow_id), "command": _trust.command(db)}
    result = {
        "held": held,
        "version": STATUS_VERSION,
        "workflow_id": workflow_id,
        "label": plan.get("label"),
        "folder": str(folder),
        "plan_file": str(plan_files(folder)[workflow_id]),
        "created": plan.get("created"),
        "mode": plan.get("mode"),
        "input_type": plan.get("input_type"),
        "sequence": sequence,
        "auto_progression": not auto_off,
        "control": {"state": control_state, "updated": (control or {}).get("updated")},
        "database": str(db) if db else None,
        "archived": is_archived(db),
        "trust": trust,
        "squeue": {"available": sq is not None},
        "state": overall,
        "counts": counts,
        "materials": out_materials,
    }
    if v2:
        # the plan's codes with their short labels and product names (the view's code badges)
        result["plan_version"] = plan.get("plan_version")
        result["codes"] = {c: {"label": code_label(c), "name": code_label(c, product=True)}
                           for c in dict.fromkeys(step_codes)}
    if orderings and sequence:
        # the choice among the orderings of each structure whose orderings are chosen among (MAG-SPEC §12.4 "Where
        # it is seen"): choice.read's answer with the lines the status text and the Workflows view show
        from mace.magnetic import choice
        block = []
        for mid in materials:
            gated = choice.structure(plan, mid)
            got = choice.read(folder, workflow_id, mid, squeue=sq, now=now) if gated is not None else None
            if got is not None:
                block.append(ordering_entry(mid, f"{sequence[0]}_1", len(gated["branches"]), got, workflow_id))
        if block:
            result["orderings"] = block
    return status_eta(result) if eta else result


def _ordering_label(oid) -> str:
    """An ordering's id as the status and the orderings card name it ("Nonmagnetic" for ``NM``)."""
    return "Nonmagnetic" if str(oid) == "NM" else str(oid)


def _and(words) -> str:
    """"a", "a and b", "a, b and c"."""
    words = [str(w) for w in words]
    if len(words) < 2:
        return "".join(words)
    return ", ".join(words[:-1]) + " and " + words[-1]


#: what a run that ended in a state every cell has counts as, and the start its next step is written from
_ENDED = {"FM": ("ferromagnetic", "ferromagnetic"), "NM": ("nonmagnetic", "with no spin pattern")}


def ordering_entry(material: str, step: str, total: int, got: Dict[str, Any],
                   workflow_id: Optional[str] = None) -> Dict[str, Any]:
    """One entry of the status's ``orderings``: ``choice.read``'s answer ``got`` for the structure ``material`` (a
    decision, a waiting or a paused state) field for field, with ``material``, ``step`` (the screening step's key),
    ``of`` (how many orderings), the keys a state does not carry (``chosen``, ``table``, ``near``, ``warning``,
    ``reason``, ``waits_for``, ``command``) and ``line`` and ``notes`` (``[{"text", "warning", "command"}]``): the
    lines ``mace workflow --status`` prints under "Orderings:" and the Workflows view shows."""
    entry = {"material": material, "step": step, "of": total, "chosen": [], "table": [], "near": [],
             "warning": None, "reason": None, "waits_for": [], "command": None, **got}
    entry["line"], entry["notes"] = _ordering_text(entry, workflow_id)
    return entry


def _ordering_text(e: Dict[str, Any], workflow_id: Optional[str]):
    """(the line, the notes) of an ``orderings`` entry, each sentence of MAG-SPEC §12.4 "Where it is seen"."""
    from mace.magnetic.choice import KEPT
    from mace.properties.rows import display_mev
    lab = _ordering_label
    mid = e.get("material")
    head = f"{mid} {re.sub(r'_[0-9]+$', '', str(e.get('step') or ''))}"
    state = e.get("state")
    notes: List[Dict[str, Any]] = []

    def note(text, warning=False, command=None):
        notes.append({"text": text, "warning": warning, "command": command})
    if state == "waiting":
        waits = [w for w in e.get("waits_for") or [] if isinstance(w, dict)]
        if waits:
            line = (f"{head}: {e.get('finished')} of {e.get('total')} orderings finished; the choice waits for "
                    f"{_and(lab(w.get('id')) for w in waits)}")
        else:
            cmd = f"mace workflow --process {workflow_id}"
            line = (f"{head}: {e.get('total')} of {e.get('total')} orderings finished; the choice is made by the next "
                    f"completion step")
            note(f"{cmd} makes it now", command=cmd)
        for w in waits:
            cmd, oid, cause = w.get("command"), lab(w.get("id")), w.get("cause")
            if not cmd:
                continue
            if cause == "recovery postponed":
                note(f"{oid}: recovery is waiting: {cmd}", command=cmd)
            elif cause == "canceled":
                note(f"{oid}: canceled: {cmd} continues without it", command=cmd)
            elif cause == "not stored":
                note(f"{oid}: its results were not stored: {cmd}", command=cmd)
            elif w.get("job_in_queue") is False:
                note(f"{oid}'s job is no longer in the queue: {cmd} records how it ended", command=cmd)
        return line, notes
    if state == "paused":
        return (f"{head}: {e.get('finished')} of {e.get('total')} orderings finished; the choice is made when the "
                f"workflow is resumed"), notes
    table = [t for t in e.get("table") or [] if isinstance(t, dict)]
    delta = {str(t.get("id")): t.get("delta_mev") for t in table}
    chosen = [str(x) for x in e.get("chosen") or []]
    if state == "chosen" and chosen:
        others = sorted((round(float(d), 6), oid) for oid, d in delta.items()
                        if isinstance(d, (int, float)) and oid != chosen[0])
        line = f"{head}: chose {_and(lab(x) for x in chosen)} of {e.get('of')}"
        if others:
            line += f" ({', '.join(f'{lab(oid)} +{display_mev(d)}' for d, oid in others)} meV per formula unit)"
        near = [str(x) for x in e.get("near") or [] if isinstance(delta.get(str(x)), (int, float))]
        if near:
            note("near the lowest: " + ", ".join(f"{lab(x)} (+{display_mev(delta[x])} meV)" for x in near)
                 + "; cells of different size are compared, so this can be k-mesh noise")
    elif state == "held":
        line = f"{head}: not continued: {e.get('reason')}; " + KEPT.format(material=mid)
    else:
        line = f"{head}: no ordering to continue with: {e.get('reason')}"
    if e.get("kmesh_warning"):
        note(re.sub(r"^Warning: ", "", str(e["kmesh_warning"])), warning=True)
    for t in table:
        oid, this, as_ = str(t.get("id")), str(t.get("this") or ""), t.get("counts_as")
        if as_ in _ENDED and as_ != oid and t.get("state") == _ENDED[as_][0]:
            text = f"{lab(oid)} ended {_ENDED[as_][0]}: counted as {lab(as_)}"
            note(text + (f"; its next step starts {_ENDED[as_][1]}" if this == "chosen" else ""))
        elif this.startswith("duplicate of "):
            note(f"{lab(oid)} reached {lab(as_)}'s pattern: counted as {lab(as_)}, whose own run stands")
        elif this == "changed" and as_ and as_ != oid and as_ in delta:
            note(f"{lab(oid)} reached {lab(as_)}'s pattern, and {lab(as_)}'s own run did not keep it; not compared")
        elif this == "changed":
            note(f"{lab(oid)} ended in a pattern that was not set ({t.get('state')}); not compared")
    warning = e.get("warning")
    if warning and state == "chosen" and chosen == ["NM"] and warning == "every ordering ended nonmagnetic":
        note("continued without spin: every ordering ended nonmagnetic")
    elif warning:
        note(str(warning), warning=True)
    for t in table:
        if t.get("this") == "left out by you":
            note(f"{lab(t.get('id'))}: left out by you")
    return line, notes


# ------------------------------------------------------------------ ETA
def output_of(node: Dict[str, Any]) -> Optional[Path]:
    """The node's CRYSTAL output: the row's output_file, else the .out next
    to its input deck."""
    from mace.utils.recorded_files import may_open
    for key, swap in (("output_file", False), ("input_file", True)):
        val = node.get(key)
        if not val:
            continue
        path = Path(val).with_suffix(".out") if swap else Path(val)
        if path.is_file() and may_open(path):
            return path
    return None


def node_eta(node: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The running node's progress and time left, read from its .out by
    the same estimator as the Jobs view and ``mace cluster job``
    (``mace.cluster.progress``). None when there is no output to read."""
    out = output_of(node)
    if out is None:
        return None
    try:
        from mace.cluster import progress as progress_mod
        from mace.recovery.slurm_limits import parse_walltime
        elapsed = parse_walltime(node.get("elapsed")) if node.get("elapsed") else None
        limit = parse_walltime(node.get("time_limit")) if node.get("time_limit") else None
        prog = progress_mod.progress(out, job={"elapsed_s": elapsed, "limit_s": limit})
    except Exception:                 # never fail a status for an estimate
        return None
    eta = prog.get("eta") or {}
    low, high = eta.get("low_s"), eta.get("high_s")
    if low is None and high is None:
        text = eta.get("basis") or "time left unknown"
    elif high is None:
        text = f"at least {progress_mod._fmt_dur(low)} left"
    elif not low:
        text = f"up to {progress_mod._fmt_dur(high)} left"
    elif progress_mod._fmt_dur(low) == progress_mod._fmt_dur(high):
        text = f"about {progress_mod._fmt_dur(high)} left"
    else:
        text = f"{progress_mod._fmt_dur(low)} to {progress_mod._fmt_dur(high)} left"
    return {"low_s": low, "high_s": high, "confidence": eta.get("confidence"),
            "basis": eta.get("basis"), "stage": prog.get("stage"), "percent": prog.get("percent"),
            "summary": prog.get("summary"), "risk": prog.get("risk"), "text": text,
            "elapsed_s": elapsed, "limit_s": limit, "output": str(out)}


def status_eta(st: Dict[str, Any]) -> Dict[str, Any]:
    """Add ``eta`` to every running node of a ``workflow_status`` result
    (in place; returned for chaining)."""
    for m in st.get("materials") or []:
        for n in m.get("nodes") or []:
            if n.get("state") == "running":
                n["eta"] = node_eta(n)
    st["eta"] = True
    return st


def list_workflows(folder: Union[str, Path], use_squeue: bool = False,
                   squeue: Optional[List[Dict[str, Any]]] = None) -> List[Dict[str, Any]]:
    """Every workflow planned in ``folder`` (CLI, GUI, 1.1.4/1.1.5 plans),
    newest first, with its derived state and node counts."""
    folder = Path(folder).resolve()
    sq = squeue if squeue is not None else (squeue_rows() if use_squeue else None)
    out = []
    for wid in sorted(plan_files(folder), reverse=True):
        st = workflow_status(folder, wid, squeue=sq, use_squeue=False)
        if st is None:
            continue
        item = {k: st[k] for k in ("workflow_id", "label", "created", "mode", "input_type",
                                   "sequence", "state", "counts", "plan_file", "database", "archived")}
        item["held"] = st.get("held") or {}
        item["held_total"] = sum(item["held"].values())
        item["materials"] = len(st["materials"])
        item["control"] = st["control"]["state"]
        out.append(item)
    return out


# ------------------------------------------------------------------ text
def _tau_of(sequence: List[str], step: str) -> Optional[str]:
    if base_type(step) != "TRANSPORT":
        return None
    from mace.workflow.tau_step import tau_before
    return tau_before(sequence, step)


def format_status(st: Dict[str, Any]) -> str:
    lines = [f"Workflow {st['workflow_id']}" + (f" ({st['label']})" if st.get("label") else ""),
             f"  State:    {st['state']}" + ("" if st["auto_progression"] else "  (auto_progression off)"),
             f"  Sequence: {' -> '.join(st['sequence'])}",
             f"  Plan:     {st['plan_file']}",
             f"  Database: {st['database'] or '(none yet)'}"]
    if not (st.get("trust") or {}).get("trusted", True):
        lines.append(f"  {st['trust']['line']}")
    if not st["squeue"]["available"]:
        lines.append("  SLURM:    not reachable here; states are the database's")
    width = max([len(m["material_id"]) for m in st["materials"]] + [8])
    heads = list(st["sequence"])
    # a plan with several codes: each column names its step's code (``OPT (QE)``)
    first = {n["step"]: n.get("code") for n in (st["materials"][0]["nodes"] if st["materials"] else [])}
    step_codes = [first.get(f"{s}_{i + 1}") for i, s in enumerate(heads)]
    if st.get("plan_version") and len({c for c in step_codes if c}) > 1:
        heads = [f"{s} ({code_label(c)})" if c else s for s, c in zip(heads, step_codes)]
    cols = [max(11, len(h)) for h in heads] if st.get("plan_version") else [11] * len(heads)
    # the screening step's cell of a structure whose orderings were chosen among names the choice ("· chose AFM-2")
    chose = {(e.get("material"), e.get("step")): e for e in st.get("orderings") or [] if e.get("state") == "chosen"}
    table = []
    for m in st["materials"]:
        cells = []
        for n in m["nodes"]:
            cell = n["state"] + (f"x{n['attempts']}" if n.get("attempts", 0) > 1 else "")
            if n.get("group") and (n["state"] != "completed" or n.get("frames")):
                cell += f" {n['group']['done']}/{n['group']['total']}"
                if any(f.get("ordering") for f in n.get("frames") or []):
                    cell += " orderings"        # each branch of the step is a magnetic ordering, never "frames"
            made = chose.get((m["material_id"], n["step"]))
            if made:
                cell += " · chose " + ", ".join(_ordering_label(x) for x in made["chosen"])
            cells.append(cell)
        table.append((m["material_id"], cells))
    if st.get("plan_version"):
        # a column as wide as its longest cell too ("completed 3/3" of a sampled step), so each cell starts under
        # its header; a version 1 plan keeps its 11 characters
        for _, cells in table:
            for j, cell in enumerate(cells[:len(cols)]):
                cols[j] = max(cols[j], len(cell))
    lines.append("")
    lines.append(f"  {'Material':<{width}}  " + "  ".join(f"{s:<{w}}" for s, w in zip(heads, cols)))
    for mid, cells in table:
        lines.append(f"  {mid:<{width}}  " + "  ".join(f"{c:<{cols[j] if j < len(cols) else 11}}"
                                                       for j, c in enumerate(cells)))
    if st.get("orderings"):
        lines.append("")
        lines.append("  Orderings:")
        lines.extend(orderings_lines(st))
    handoffs = _handoff_block(st)
    if handoffs:
        lines.append("")
        lines.append("  Hand-offs:")
        lines.extend(handoffs)
    decks = [(m["material_id"], n) for m in st["materials"] for n in m["nodes"] if n.get("settings_from")]
    if decks:
        lines.append("")
        lines.append("  Settings:")
        for mid, n in decks:
            lines.append(f"    {mid} " + SETTINGS_FROM.format(step=n["calc_type"], deck=n["settings_from"]))
    taus = [(m["material_id"], n) for m in st["materials"] for n in m["nodes"] if n.get("tau")]
    if taus:
        lines.append("")
        lines.append("  Relaxation time:")
        for mid, n in taus:
            lines.append(f"    {mid} {n['step']}: {n['tau']['line']}")
    running = [(m["material_id"], n) for m in st["materials"] for n in m["nodes"] if n.get("eta")]
    if running:
        lines.append("")
        lines.append("  Running:")
        for mid, n in running:
            e = n["eta"]
            extra = f" ({e['summary']})" if e.get("summary") else ""
            lines.append(f"    {mid} {n['step']}: {e['text']}{extra}")
    if st["counts"]:
        lines.append("")
        lines.append("  " + ", ".join(f"{k}: {v}" for k, v in sorted(st["counts"].items())))
    if st.get("held"):
        lines.append("  Held (they start as queue slots free up): " + ", ".join(
            f"{v} {HELD_REASON_WORDS.get(k, k)}" for k, v in sorted(st["held"].items())))
    return "\n".join(lines)


def orderings_lines(st: Dict[str, Any]) -> List[str]:
    """The lines under ``Orderings:``: per structure its ``line``, then its notes (a warning's with "Warning: ")."""
    out = []
    for e in st.get("orderings") or []:
        out.append(f"    {e['line']}")
        out.extend(f"      {'Warning: ' if n['warning'] else ''}{n['text']}" for n in e.get("notes") or [])
    return out


def _handoff_block(st: Dict[str, Any]) -> List[str]:
    """The lines under ``Hand-offs:`` of a plan with ``plan_version``: per node (each frame of a sampled step) where
    its geometry came from and its hand-off record, or why it was not started (the stored refusal and its fix)."""
    if not st.get("plan_version"):
        return []
    from mace.workflow.spec import EDGE_FIX
    out = []
    for m in st["materials"]:
        for n in m["nodes"]:
            for x in n.get("frames") or [n]:
                head = f"    {m['material_id']} {x['step']}:"
                refused = x.get("refused")
                if refused:
                    fix = ""
                    if refused.get("fix"):
                        fix = EDGE_FIX.format(fix=refused["fix"], key=refused.get("step") or x["step"])
                    out.append(f"{head} " + NOT_STARTED.format(reason=refused.get("reason") or "") + fix)
                elif x.get("geometry") or x.get("handoff"):
                    out.append(head + (f" {x['geometry']}" if x.get("geometry") else ""))
                    out.extend(f"      {line}" for line in x.get("handoff") or [])
    return out


def format_list(items: List[Dict[str, Any]], folder: Union[str, Path]) -> str:
    if not items:
        return f"No workflow plans in {Path(folder).resolve()}/workflow_configs"
    names = [it["workflow_id"] + (f" ({it['label']})" if it.get("label") else "") for it in items]
    w = max(len(n) for n in names + ["Workflow"])
    lines = [f"{'Workflow':<{w}}  {'State':<10} {'Mat':>4}  Sequence"]
    for name, it in zip(names, items):
        lines.append(f"{name:<{w}}  {it['state']:<10} {it['materials']:>4}  {' -> '.join(it['sequence'])}")
    return "\n".join(lines)
