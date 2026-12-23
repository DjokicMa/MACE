"""`mace workflow` actions for workflows that already have a plan:
--status ID, --list, --spec ... --write-plan, --pause/--resume/--cancel ID,
--process ID, --choose ID.

--process and --resume start steps under the queue lock the job callbacks
hold (QUEUE_STATE_LOCK), so the two never submit the same step twice.

Each returns an exit code; with ``as_json`` stdout carries exactly one JSON
document (anything else MACE prints goes to stderr), which is what the GUI
reads.
"""
import contextlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from mace.workflow import control, status

# database states of a calculation that may still be in SLURM's queue
_LIVE = ("submitted", "pending", "queued", "running")
# how long --process/--resume wait for the queue lock a job's completion
# step holds (seconds)
LOCK_WAIT_S = 120


class QueueBusy(RuntimeError):
    """Another MACE process held the queue lock for LOCK_WAIT_S seconds."""


def _emit(obj: Any, as_json: bool, text: str = "") -> None:
    if as_json:
        print(json.dumps(obj, indent=2, default=str))
    elif text:
        print(text)


def _err(msg: str, as_json: bool, code: int = 1, **extra) -> int:
    if as_json:
        print(json.dumps(dict({"ok": False, "error": msg}, **extra), indent=2, default=str))
    else:
        print(f"Error: {msg}", file=sys.stderr)
    return code


def _known(folder: Path, workflow_id: str, as_json: bool) -> Optional[int]:
    if workflow_id not in status.plan_files(folder):
        known = ", ".join(sorted(status.plan_files(folder))) or "none"
        return _err(f"no plan of {workflow_id} in {folder}/workflow_configs (workflows here: {known})",
                    as_json)
    return None


# ------------------------------------------------------------------ read
def _not_yours(folder: Path, workflow_id: str, as_json: bool) -> Optional[int]:
    """The refusal of a command that continues a workflow whose database or plan is not the user's own
    (``mace.queue.trust``; asked first in a terminal), else None."""
    from mace.queue import trust
    db = status.database_of(folder, workflow_id, status.load_plan(folder, workflow_id))
    said: List[str] = []
    if db is None or status.is_archived(db) or trust.consent(
            db, workflow_id, out=lambda text: said.append(text) if text.startswith("MACE does") else print(text, file=sys.stderr)):
        return None
    return _err(f"{workflow_id}: nothing was started. {said[-1]}", as_json, code=2, trust=trust.command(db))


def cmd_status(folder: Path, workflow_id: str, as_json: bool) -> int:
    rc = _known(folder, workflow_id, as_json)
    if rc is not None:
        return rc
    st = status.workflow_status(folder, workflow_id, eta=True)
    _emit(st, as_json, status.format_status(st))
    return 0


def cmd_list(folder: Path, as_json: bool) -> int:
    items = status.list_workflows(folder, use_squeue=True)
    _emit({"folder": str(folder.resolve()), "workflows": items}, as_json,
          status.format_list(items, folder))
    return 0


# ------------------------------------------------------------------ spec
def cmd_spec(spec_path: str, folder: Path, db_path: str, write_plan: bool, as_json: bool,
             work_dir_given: bool = True, flags: Optional[Dict[str, Any]] = None) -> int:
    """``flags``: the command line's step keys (spec.fill_flags), filled in where the spec sets none."""
    from mace.workflow.spec import SpecError, build_plan, load_spec, resolve_defaults
    try:
        spec = load_spec(spec_path, flags)
    except SpecError as e:
        return _err(str(e), as_json, code=2)
    for m in spec.pop("_flag_notes", None) or []:
        print(f"Note: {m}", file=sys.stderr)
    # the run names of a CIF start (T-N1), printed when the rule acted: "Inputs: N files." and the table File, Runs
    # as, Why with the paths as the workflow file gives them (--json: the rows as "names"). A workflow file without
    # repeated names prints what it printed before (the check's lines are pinned as they are)
    # (two decks that are the steps of one material: their rows say which step each is, T-N14, and the first line
    # counts the materials to run)
    run_names = spec.pop("_names", None)
    names_lines: List[str] = []
    names_rows = None
    if run_names is not None and run_names.acted:
        from mace.core import names
        from mace.workflow.manual_progress import inputs_table
        steps = spec.get("_steps")
        names_lines = inputs_table(run_names, steps.steps if steps is not None else None,
                                   relative_to=Path(spec["_source"]).parent)
        names_rows = names.rows(run_names)
    # several orderings in one workflow (MAG-SPEC §12.2): each structure's orderings, then the count line before
    # anything is submitted (mace.magnetic.workflow.count)
    magnetic = spec.get("_magnetic")
    mag_lines: List[str] = []
    jobs = None
    if magnetic:
        from mace.magnetic.workflow import count
        mag_lines = list(magnetic["lines"])
        first = magnetic["first"]
        jobs = count({"magnetic": magnetic["plan"], "workflow_sequence": spec["sequence"],
                      "step_configurations": {first: {"magnetic_choice": magnetic["choice"]}},
                      "input_files": {"cif": spec["inputs"]["files"]}})
        for m in magnetic["notes"]:
            print(f"Note: {m}", file=sys.stderr)
    if write_plan and spec["inputs"]["type"] == "d12":
        # decks are submitted from their own folder, where `mace submit
        # --progress-plan` looks for the plan: write it there (the default),
        # never somewhere the launch would refuse
        decks = Path(spec["inputs"]["files"][0]).parent.resolve()
        if decks != Path(folder).resolve():
            if work_dir_given:
                return _err(f"the decks of this spec are submitted from their folder {decks}, so its plan "
                            f"goes there: use --work-dir {decks} (or leave --work-dir out)", as_json, code=2)
            folder = decks
    if not write_plan:
        # check only: what the plan would hold, nothing written; a version 2 spec's edges are checked first,
        # and each step names its code and its edge's verdict (never the structure)
        from mace.workflow.spec import check_edges, code_name, edge_line, edge_verdicts, step_code
        try:
            with contextlib.redirect_stdout(sys.stderr):
                edges = edge_verdicts(spec)
                applied, notes = check_edges(spec, edges)
                for m in notes:
                    print(f"Note: {m}")
                steps = resolve_defaults(spec, folder, applied)
        except SpecError as e:
            return _err(str(e), as_json, code=2)
        if spec["version"] == 2:
            for i, (k, v) in enumerate(steps.items()):
                v["code"] = step_code(spec, i)
                verdict = edges[k]["verdict"].to_dict() if k in edges else None
                if verdict is not None:
                    verdict.pop("structure", None)
                v["handoff"] = verdict
        def shown(v):
            return ", ".join("no account line" if rk == "account" and rv is None
                             else f"{rk}={rv} ({v['origins'].get(rk)})" for rk, rv in v["resources"].items()
                             if rk in ("ntasks", "walltime", "memory", "memory_per_cpu", "partition", "account",
                                       "constraint"))
        # each step with its code (a version 2 spec), each edge between two codes or from an MD run before its child;
        # another code's step lists no CRYSTAL job resources (its run takes its code's own)
        lines = []
        for k, v in steps.items():
            if k in edges:
                lines.append(edge_line(spec, k, edges[k]))
            name = f"{k} ({code_name(v['code'])})" if v.get("code") else k
            lines.append(f"{name}: settings {v['settings_origin']}"
                         + (f"; {shown(v)}" if shown(v) or not v.get("code") else ""))
        text = "\n".join(names_lines + mag_lines + lines + ([jobs] if jobs else []))
        doc = {"ok": True, "written": False, "sequence": spec["sequence"], "steps": steps}
        if names_rows is not None:
            doc["names"] = names_rows
        if magnetic:
            doc["magnetic"] = magnetic["plan"]
            doc["jobs"] = jobs
        _emit(doc, as_json, text + "\n\nNothing written; add --write-plan to write the plan.")
        return 0
    if names_rows is not None and not as_json:
        print("\n".join(names_lines))
    if magnetic and not as_json:
        print("\n".join(mag_lines + [jobs]))
    try:
        with contextlib.redirect_stdout(sys.stderr if as_json else sys.stdout):
            plan_file, workflow_id, plan = build_plan(spec, folder, db_path)
    except SpecError as e:
        return _err(str(e), as_json, code=2)
    if spec["inputs"]["type"] == "d12":
        files = spec["inputs"]["files"]
        target = files[0] if len(files) == 1 else str(Path(files[0]).parent)
        launch = ["mace", "submit", "--progress-plan", str(plan_file), target]
    else:
        launch = ["mace", "workflow", "--execute", str(plan_file)]
    doc = {"ok": True, "written": True, "workflow_id": workflow_id, "plan_file": str(plan_file),
           "sequence": plan.get("workflow_sequence"), "input_type": spec["inputs"]["type"], "launch": launch}
    if names_rows is not None:
        doc["names"] = names_rows
    if magnetic:
        doc["magnetic"] = plan.get("magnetic")
        doc["jobs"] = jobs
    _emit(doc, as_json,
          f"Workflow plan written: {plan_file}\n  Workflow ID: {workflow_id}\n"
          f"  Sequence:    {' -> '.join(plan.get('workflow_sequence') or [])}\n"
          f"  Launch it:   {' '.join(launch)}")
    return 0


# ------------------------------------------------------------------ control
def cmd_pause(folder: Path, workflow_id: str, as_json: bool) -> int:
    rc = _known(folder, workflow_id, as_json)
    if rc is not None:
        return rc
    data = control.write_control(folder, workflow_id, "paused")
    _emit({"ok": True, "workflow_id": workflow_id, "state": data["state"]}, as_json,
          f"{workflow_id} is paused: completions are recorded, no next step and no recovery job "
          f"is submitted.\n  Resume with: mace workflow --resume {workflow_id}")
    return 0


def cmd_resume(folder: Path, workflow_id: str, as_json: bool) -> int:
    rc = _known(folder, workflow_id, as_json)
    if rc is not None:
        return rc
    refused = _not_yours(folder, workflow_id, as_json)
    if refused is not None:
        return refused
    control.write_control(folder, workflow_id, "active")
    # a workflow that chooses among magnetic orderings: first what a job's completion step does (a job the
    # scheduler killed is recorded, and recovered where recovery applies)
    passed = _completion_pass(folder, workflow_id, as_json)
    # the steps held while paused, as `mace engine --action process` would
    # start them, restricted to this workflow
    try:
        started, db, shared = _process(folder, workflow_id, as_json)
    except QueueBusy as e:
        return _err(f"{workflow_id} is active again, but no held step was started: {e} (mace workflow "
                    f"--process {workflow_id} starts them)", as_json, state="active")
    if LEFT_OUT and not started:
        return _err(f"{workflow_id} is active again, but no held step was started; {_left_out_words()}", as_json,
                    state="active")
    _emit({"ok": True, "workflow_id": workflow_id, "state": "active", "steps_started": started,
           "database": str(db) if db else None, "shared_database": shared, **_left_out_fields(),
           **({"completion_pass": passed} if passed is not None else {})}, as_json,
          f"{workflow_id} is active again; {started} held step(s) started."
          + (f" Completion pass: {passed}." if passed is not None else "")
          + (f" {_left_out_words(True)}." if LEFT_OUT else ""))
    return 0


def _chooses(plan: Optional[Dict[str, Any]]) -> bool:
    """The plan has a structure whose orderings are chosen among (``plan["magnetic"]``, ``gated``)."""
    mag = (plan or {}).get("magnetic")
    structures = mag.get("structures") if isinstance(mag, dict) else None
    return any(isinstance(e, dict) and e.get("gated") for e in (structures or {}).values())


def _completion_pass(folder: Path, workflow_id: str, as_json: bool) -> Optional[str]:
    """For a workflow with a structure whose orderings are chosen among (MAG-SPEC §12.4, a screening job the
    scheduler killed): one completion pass of the queue manager on the workflow's own context, in the workflow's
    folder, as a job's completion step runs it (ended jobs recorded, failed runs that recovery covers resubmitted,
    held jobs submitted, the workflow progressed). What it did in words ("1 run recorded as failed, 1 resubmitted"),
    or None when the plan has no such structure (no manager is made)."""
    import os
    plan = status.load_plan(folder, workflow_id)
    if not _chooses(plan):
        return None
    db = status.database_of(folder, workflow_id, plan)
    if db is None or status.is_archived(db) or not db.parent.name.startswith(".mace_context_"):
        return None
    before = {r.get("calc_id"): r.get("status") for r in status.read_rows(db, workflow_id)}
    saved = {k: os.environ.get(k) for k in ("MACE_WORKFLOW_ID", "MACE_CONTEXT_DIR")}
    here = os.getcwd()
    with contextlib.redirect_stdout(sys.stderr if as_json else sys.stdout):
        try:
            os.environ.update(MACE_WORKFLOW_ID=workflow_id, MACE_CONTEXT_DIR=str(db.parent))
            os.chdir(folder)
            from mace.queue.manager import EnhancedCrystalQueueManager
            manager = EnhancedCrystalQueueManager(d12_dir=str(folder), db_path=str(db), max_jobs=950,
                                                  reserve_slots=50, enable_tracking=True,
                                                  enable_error_recovery=True, max_recovery_attempts=3)
            manager.run_callback_check("completion")
        finally:
            os.chdir(here)
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
    after = {r.get("calc_id"): r.get("status") for r in status.read_rows(db, workflow_id)}
    gone = [c for c, st in before.items() if st in _LIVE]
    failed = sum(after.get(c) in ("failed", "resubmitted") for c in gone)
    resubmitted = sum(after.get(c) == "resubmitted" for c in gone)
    completed = sum(after.get(c) == "completed" for c in gone)
    released = sum(st == "held" and after.get(c) in _LIVE for c, st in before.items())
    parts = []
    if failed:
        parts.append(f"{failed} run{'s' if failed != 1 else ''} recorded as failed")
    if resubmitted:
        parts.append(f"{resubmitted} resubmitted")
    if completed:
        parts.append(f"{completed} run{'s' if completed != 1 else ''} recorded as completed")
    if released:
        parts.append(f"{released} held job{'s' if released != 1 else ''} submitted")
    return ", ".join(parts) or "no job had ended unrecorded"


def _process(folder: Path, workflow_id: str, as_json: bool):
    """(steps started, database, shared?): the workflow's completed steps
    that nothing processed yet, processed as the job callback would
    (``process_completed_calculations``), restricted to this workflow."""
    db = status.database_of(folder, workflow_id, status.load_plan(folder, workflow_id))
    if db is None or status.is_archived(db):
        return 0, db, False
    # in a shared database (the folder's materials.db) only rows stamped with its id
    shared = not db.parent.name.startswith(".mace_context_")
    from mace.workflow.engine import WorkflowEngine
    from mace.queue.queue_lock_manager import QueueLockManager, QUEUE_STATE_LOCK
    with contextlib.redirect_stdout(sys.stderr if as_json else sys.stdout):
        # the lock the job callbacks hold while they progress this database
        # (manager.py: the context's .queue_locks, which is the database's
        # folder's): a callback generating the same step meanwhile would
        # otherwise submit it a second time
        # (Ctrl+C keeps its usual meaning here: the lock is released by
        # with_lock, and an OS lock goes with the process anyway)
        import signal
        handlers = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
        locks = QueueLockManager(lock_dir=Path(db).resolve().parent / ".queue_locks", lock_timeout=300)
        for sig, handler in handlers.items():
            signal.signal(sig, handler)

        def locked():
            from mace.queue import budget
            engine = WorkflowEngine(str(db), str(folder))
            # the next steps are held, then submitted by the queue drain in
            # the [queue] order (with the held work of every workflow this install registered)
            with budget.deferred():
                n = engine.process_completed_calculations(workflow_id=workflow_id)
                LEFT_OUT[:] = engine.left_out
            try:
                rep = budget.drain(dbs=[str(db)], out=print)
            except Exception as e:
                print(f"Queue drain skipped: {e}")
                rep = {}
            LAST_DRAIN.clear()
            LAST_DRAIN.update(rep)
            return n
        try:
            started = locks.with_lock(QUEUE_STATE_LOCK, locked, timeout=LOCK_WAIT_S)
        except TimeoutError:
            raise QueueBusy(f"another MACE process (a job's completion step or a sweep) held the queue "
                            f"lock for {LOCK_WAIT_S} s")
    return started, db, shared


# the materials the last _process left out (MACE GUI: a file they record is outside the open folder or hidden)
LEFT_OUT: List[str] = []


def _left_out_words(sentence: bool = False) -> str:
    return (f"{'Left' if sentence else 'left'} out: {', '.join(LEFT_OUT)}: a file of its runs is outside the folder MACE "
            "has open, or hidden. To go on, run mace workflow --process in a terminal")


def _left_out_fields() -> Dict[str, Any]:
    """The answer's fields when some steps were started and other materials were left out."""
    return {"left_out": list(LEFT_OUT), "left_out_text": _left_out_words(True) + "."} if LEFT_OUT else {}


# the queue drain report of the last _process (released, held by reason)
LAST_DRAIN: Dict[str, Any] = {}


def _drain_fields() -> Dict[str, Any]:
    rep = LAST_DRAIN or {}
    return {"released": len(rep.get("released") or []), "held": rep.get("held") or {}}


def cmd_process(folder: Path, workflow_id: str, as_json: bool) -> int:
    """Start the steps a missing completion step did not submit (a job that
    finished while its callback failed or never ran). A paused or canceled
    workflow is refused: --resume starts its held steps."""
    rc = _known(folder, workflow_id, as_json)
    if rc is not None:
        return rc
    refused = _not_yours(folder, workflow_id, as_json)
    if refused is not None:
        return refused
    held = control.state_of(control.read_control(folder, workflow_id))
    if held in control.HOLD_STATES:
        return _err(f"{workflow_id} is {held}: nothing was started (mace workflow --resume {workflow_id} "
                    f"starts its held steps)", as_json, state=held)
    passed = _completion_pass(folder, workflow_id, as_json)
    try:
        started, db, shared = _process(folder, workflow_id, as_json)
    except QueueBusy as e:
        return _err(f"{workflow_id}: nothing was started: {e}; run it again", as_json)
    if LEFT_OUT and not started:
        return _err(f"{workflow_id}: nothing was started; {_left_out_words()}", as_json)
    d = _drain_fields()
    held_n = sum(n for why, n in d["held"].items() if why != "untrusted")      # (the drain named those)
    _emit({"ok": True, "workflow_id": workflow_id, "steps_started": started,
           "database": str(db) if db else None, "shared_database": shared, **d, **_left_out_fields(),
           **({"completion_pass": passed} if passed is not None else {})}, as_json,
          f"{workflow_id}: {started} step(s) started."
          + (f" {d['released']} held job(s) submitted." if d["released"] else "")
          + (f" {held_n} job(s) held (they start as queue slots free up)." if held_n else "")
          + (f" Completion pass: {passed}." if passed is not None else "")
          + (f" {_left_out_words(True)}." if LEFT_OUT else ""))
    return 0


def cmd_choose(folder: Path, workflow_id: str, material: str, without: List[str], as_json: bool) -> int:
    """``mace workflow --choose ID --material NAME [--without IDS]``: the choice among the orderings of a structure
    made now, among its finished first-step runs (the ones named in ``without`` left out), recorded as yours, and
    the chosen ordering's next step started, under the queue lock the job callbacks hold. 0 when it decided, 2 when
    refused (one sentence)."""
    import os
    rc = _known(folder, workflow_id, as_json)
    if rc is not None:
        return rc
    refused = _not_yours(folder, workflow_id, as_json)
    if refused is not None:
        return refused
    held = control.state_of(control.read_control(folder, workflow_id))
    if held in control.HOLD_STATES:
        return _err(f"{workflow_id} is {held}: nothing was chosen (mace workflow --resume {workflow_id} first)",
                    as_json, code=2, state=held)
    plan = status.load_plan(folder, workflow_id)
    db = status.database_of(folder, workflow_id, plan)
    if db is None or status.is_archived(db):
        return _err(f"{workflow_id}: no database to choose in", as_json, code=2)
    from mace.workflow.engine import WorkflowEngine
    from mace.magnetic import choice
    from mace.queue.queue_lock_manager import QueueLockManager, QUEUE_STATE_LOCK
    saved = {k: os.environ.get(k) for k in ("MACE_WORKFLOW_ID", "MACE_CONTEXT_DIR")}
    with contextlib.redirect_stdout(sys.stderr if as_json else sys.stdout):
        locks = QueueLockManager(lock_dir=Path(db).resolve().parent / ".queue_locks", lock_timeout=300)

        def locked():
            from mace.queue import budget
            engine = WorkflowEngine(str(db), str(folder))
            with budget.deferred():
                got = choice.choose(engine, workflow_id, material, without)
            try:
                budget.drain(dbs=[str(db)], out=print)
            except Exception as e:  # boundary: a drain that fails leaves the held jobs to the next completion
                print(f"Queue drain skipped: {e}")
            return got
        try:
            os.environ["MACE_WORKFLOW_ID"] = workflow_id
            if db.parent.name.startswith(".mace_context_"):
                os.environ["MACE_CONTEXT_DIR"] = str(db.parent)
            code, line = locks.with_lock(QUEUE_STATE_LOCK, locked, timeout=LOCK_WAIT_S)
        except TimeoutError:
            return _err(f"{workflow_id}: nothing was chosen: another MACE process held the queue lock for "
                        f"{LOCK_WAIT_S} s; run it again", as_json, code=2)
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
    if code != 0:
        return _err(line, as_json, code=code)
    _emit({"ok": True, "workflow_id": workflow_id, "material": material, "without": list(without),
           "line": line}, as_json, line)
    return 0


def workflow_jobs(folder: Path, workflow_id: str,
                  squeue: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    """This workflow's jobs that SLURM lists among your own: its database
    rows that may be queued or running, kept only when a fresh squeue
    shows the same job id. ``squeue`` None asks SLURM; when SLURM cannot be
    asked nothing is confirmed (and nothing would be canceled).

    Asked here (``squeue`` None), each job's own scheduler is resolved
    (``_resolve``): a listing names a job only with its id in the job's
    folder, and the local queue's own record tells its jobs from another
    scheduler's."""
    plan = status.load_plan(folder, workflow_id)
    db = status.database_of(folder, workflow_id, plan)
    rows = [r for r in status.read_rows(db, workflow_id)
            if str(r.get("status") or "").lower() in _LIVE and r.get("slurm_job_id")]
    if squeue is None:
        try:
            from mace.cluster import reader
            res = reader.squeue_own(fresh=True, tag="workflow-cancel")
            listing = res.value if (res is not None and not res.error and isinstance(res.value, list)) else None
        except Exception:
            listing = None
        return _resolve(db, rows, listing)
    listed = {str(q.get("id", "")).strip(): q for q in squeue}
    confirmed, unconfirmed = [], []
    for r in rows:
        jid = str(r["slurm_job_id"]).strip()
        if jid in listed:
            confirmed.append({"job_id": jid, "calc_id": r.get("calc_id"), "material_id": r.get("material_id"),
                              "calc_type": r.get("calc_type"), "state": listed[jid].get("state")})
        else:
            unconfirmed.append(jid)
    return {"database": str(db) if db else None, "confirmed": confirmed, "unconfirmed": unconfirmed,
            "squeue": True}


def _same_folder(listed: Any, work_dir: Any) -> bool:
    """A listed job's folder names this row's job: the same folder (symbolic links resolved), or either is
    unknown, or the listed one is a job array's own folder (``.mace_arrays/<array>``, where its tasks run)."""
    a, b = str(listed or "").strip(), str(work_dir or "").strip()
    if not a or not b or a in ("(null)", "N/A"):
        return True
    try:
        pa = Path(a).resolve()
        return pa == Path(b).resolve() or pa.parent.name == ".mace_arrays"
    except (OSError, RuntimeError):
        return False


def _non_local_backend():
    """(the scheduler a job the local queue holds no record of was submitted to, None), or (it, why it cannot
    be asked here): the first registered backend other than the local queue that can act here (auto's order:
    SLURM, then e.g. PBS), else SLURM, as before."""
    from mace.submission import scheduler
    for name in scheduler.names():
        if name == "none":
            continue
        be = scheduler.get(name)
        if be.available()[0]:
            return be, None
    be = scheduler.get("slurm")
    return be, be.available()[1] or "it cannot act here"


def _listing(be):
    """({id: row} of ``be``'s own-jobs list, None), or (None, why it cannot be read)."""
    import subprocess
    from mace.cluster import reader
    try:
        p = subprocess.run(be.own_jobs_argv(reader.user(), reader.SQUEUE_FORMAT), capture_output=True, text=True,
                           timeout=60)
    except (OSError, subprocess.SubprocessError) as exc:
        return None, str(exc)
    if p.returncode != 0:
        return None, (p.stderr or "its job list could not be read").strip()[:200]
    return {str(q.get("id", "")).strip(): q for q in be.parse_own_jobs(p.stdout)}, None


def _resolve(db, rows: List[Dict[str, Any]], listing: Optional[List[Dict[str, Any]]]) -> Dict[str, Any]:
    """Each live row's job, from the scheduler that took it. A listing names a row's job only by its id in the
    row's folder (``_same_folder``; squeue's ``%Z``, the local queue's ``workdir``). The local queue's own
    record (its entries and the compact records of pruned ones: that id, in that folder) tells its jobs from
    another scheduler's:

    - under the local queue, a job it holds is its own (confirmed while live, else not in queue); a job it holds
      no record of is the other scheduler's (``_non_local_backend``): confirmed ``via`` it, not in queue, or
      ``unasked`` when it cannot be asked here;
    - under another scheduler, a job its listing names is its own; a live job the local queue holds is
      confirmed ``via`` none, also when the listing cannot be read;
    - a job both name (same id, same folder) is ``ambiguous``: nothing is canceled for it.

    -> {database, confirmed, unconfirmed, squeue, [unasked], [ambiguous]}."""
    from mace.cluster import reader
    from mace.submission.scheduler import local
    backend, _ = reader._scheduler()
    in_use = backend.name if backend is not None else "slurm"
    mine = {str(q.get("id", "")).strip(): q for q in listing} if listing is not None else None
    record = local.read_queue()
    held = {str(e.get("id")): e for e in record["jobs"]}
    pruned = record.get("pruned") or {}
    by_id = {str(r["slurm_job_id"]).strip(): r for r in rows}

    def local_claim(jid, wd):
        """(the local queue's record is this job, it is live)."""
        e = held.get(jid)
        if e is not None:
            return _same_folder(e.get("cwd"), wd), e.get("state") in local.LIVE
        if jid in pruned:
            return _same_folder(pruned[jid], wd), False
        return False, False

    def entry(r, state, via=None):
        out = {"job_id": str(r["slurm_job_id"]).strip(), "calc_id": r.get("calc_id"),
               "material_id": r.get("material_id"), "calc_type": r.get("calc_type"), "state": state}
        if via:
            out["via"] = via
        return out

    confirmed, unconfirmed, ambiguous, theirs = [], [], [], []
    for r in rows:
        jid, wd = str(r["slurm_job_id"]).strip(), r.get("work_dir")
        listed = (mine or {}).get(jid)
        named = listed is not None and _same_folder(listed.get("workdir"), wd)
        is_local, live = local_claim(jid, wd)
        if in_use == "none":
            if not is_local:
                theirs.append(r)
            elif named and live:
                confirmed.append(entry(r, listed.get("state")))
            else:
                unconfirmed.append(jid)
            continue
        if named and is_local and live:
            ambiguous.append({"job_id": jid, "queues": [backend.label if backend is not None else "SLURM",
                                                        "MACE's local queue"]})
        elif named:
            confirmed.append(entry(r, listed.get("state")))
        elif is_local and live:
            confirmed.append(entry(r, held[jid].get("state"), "none"))
        else:
            unconfirmed.append(jid)
    unasked = None
    live_here = [c for c in confirmed if not c.get("via")] if in_use == "none" else []
    if theirs or live_here:
        other, why = _non_local_backend()
        other_list = None
        if why is None:
            other_list, why = _listing(other)
        for r in theirs:
            jid, wd = str(r["slurm_job_id"]).strip(), r.get("work_dir")
            if other_list is None:
                unasked = unasked or {"ids": [], "queue": other.label, "why": why}
                unasked["ids"].append(jid)
                unconfirmed.append(jid)
                continue
            q = other_list.get(jid)
            if q is not None and _same_folder(q.get("workdir"), wd):
                confirmed.append(entry(r, q.get("state"), other.name))
            else:
                unconfirmed.append(jid)
        for c in live_here:
            # a job the local queue runs for this folder that the other scheduler also names there
            q = (other_list or {}).get(c["job_id"])
            if q is not None and _same_folder(q.get("workdir"), by_id[c["job_id"]].get("work_dir")):
                ambiguous.append({"job_id": c["job_id"], "queues": [other.label, "MACE's local queue"]})
                confirmed.remove(c)
    out = {"database": str(db) if db else None, "confirmed": confirmed, "unconfirmed": unconfirmed,
           "squeue": mine is not None}
    if unasked:
        out["unasked"] = unasked
    if ambiguous:
        out["ambiguous"] = ambiguous
    return out


# squeue states of a job that scancel stopped (or that ended by itself)
_GONE = ("COMPLETING", "COMPLETED", "CANCELLED", "FAILED", "TIMEOUT", "OUT_OF_MEMORY", "NODE_FAIL",
         "PREEMPTED", "BOOT_FAIL", "DEADLINE")


def _classify_scancel(folder: Path, workflow_id: str, ids: List[str], stderr: str):
    """(canceled, refused, ended) after one ``scancel`` of ``ids`` that
    exited non-zero: it still cancels every id it can, so a fresh squeue
    tells them apart. A job squeue still lists is refused (with scancel's
    line about it); one it no longer lists was canceled, or, when scancel
    named it, had ended by itself. Without squeue every id is refused."""
    import re
    lines = [l.strip() for l in stderr.splitlines() if l.strip()]

    def said(jid: str) -> Optional[str]:
        return next((l for l in lines if re.search(rf"(?<![\w.]){re.escape(jid)}(?![\w.])", l)), None)

    after = workflow_jobs(folder, workflow_id)
    if not after["squeue"]:
        why = (stderr or "scancel failed").strip()[:300]
        return [], [{"job_id": j, "reason": why} for j in ids], []
    listed = {j["job_id"] for j in after["confirmed"]
              if str(j.get("state") or "").upper().rstrip("+") not in _GONE}
    canceled, refused, ended = [], [], []
    for j in ids:
        line = said(j)
        if j in listed:
            refused.append({"job_id": j, "reason": (line or stderr.strip() or "scancel failed")[:300]})
        elif line:
            ended.append(j)
        else:
            canceled.append(j)
    return canceled, refused, ended


def _canceler():
    """(the site's scheduler backend, None), or (the backend or None, why its jobs cannot be canceled here):
    no backend can act on this machine, or the backend's cancel command is not on PATH."""
    import shutil
    from mace.cluster import reader
    backend, why = reader._scheduler()
    if backend is None:
        return None, why or "no job scheduler can act here"
    tool = backend.cancel_argv([])[0]
    if not shutil.which(tool):
        return backend, f"{backend.label}'s {Path(tool).name} not found on PATH"
    return backend, None


def _queue_name(backend) -> str:
    """How the texts name the queue: SLURM (also when no backend can act, as before), MACE's local queue,
    else the backend's label."""
    if backend is None or backend.name == "slurm":
        return "SLURM"
    return "MACE's local queue" if backend.name == "none" else backend.label


def _cancel_word(backend) -> str:
    """The summary's word for the jobs canceled: the backend's cancel command (SLURM's, PBS's qdel), or
    "jobs canceled" for the local queue, whose command is MACE's own."""
    if backend is None or backend.name == "slurm":
        return "scancel"
    from mace.submission.scheduler.local import user_command
    return user_command(backend.cancel_argv([])) or "jobs canceled"


def _cancel_other(backend, ids: List[str], db, folder: Path):
    """safe_scancel_many for a backend other than slurm: the same refusal check per id, then one call of the
    backend's cancel for the ids allowed -> (the finished process or None, [(id, reason), ...])."""
    import subprocess
    from mace.queue.slurm_ids import scancel_refusal
    allowed, refused = [], []
    for jid in ids:
        reason = scancel_refusal(jid, db=db, search_dirs=[str(folder)])
        if reason:
            refused.append((str(jid), reason))
        else:
            allowed.append(str(jid))
    if not allowed:
        return None, refused
    return subprocess.run(backend.cancel_argv(allowed), capture_output=True, text=True, timeout=120), refused


def cmd_cancel(folder: Path, workflow_id: str, as_json: bool, yes: bool) -> int:
    rc = _known(folder, workflow_id, as_json)
    if rc is not None:
        return rc
    jobs = workflow_jobs(folder, workflow_id)
    listing = "\n".join(f"  {j['job_id']:<14} {j['calc_type']:<8} {j['material_id']} ({j['state']})"
                        for j in jobs["confirmed"]) or "  (none queued or running)"
    if not yes:
        if as_json or not sys.stdin.isatty():
            _emit({"ok": False, "confirm": True, "workflow_id": workflow_id, "jobs": jobs["confirmed"],
                   "squeue": jobs["squeue"],
                   "message": "nothing changed; run again with --yes to cancel"}, as_json,
                  f"{workflow_id}: these jobs would be canceled:\n{listing}\n"
                  f"Nothing changed; run again with --yes to cancel.")
            return 1
        from mace.utils import ui
        print(ui.wrap(f"Canceling {workflow_id} stops its progression and cancels these jobs:\n{listing}"))
        if input("Cancel the workflow? [y/N] ").strip().lower() not in ("y", "yes"):
            print("Nothing changed.")
            return 0
    jobs = workflow_jobs(folder, workflow_id)
    backend, cannot = _canceler()
    who = _queue_name(backend)
    if not jobs["squeue"] and jobs["unconfirmed"]:
        # the database lists queued or running jobs and SLURM cannot say
        # which are still there: canceling the progression alone would
        # leave them running under a workflow marked canceled
        state = control.state_of(control.read_control(folder, workflow_id))
        how = ("(squeue failed)", "where squeue works") if who == "SLURM" else \
            ("(its job list could not be read)", "where it can be read")
        return _err(f"{who} could not be asked {how[0]}, so no job was canceled and {workflow_id} "
                    f"was left {state}; its database lists {len(jobs['unconfirmed'])} queued or running "
                    f"job(s): {', '.join(jobs['unconfirmed'])}. Run again {how[1]}.",
                    as_json, workflow_id=workflow_id, state=state, canceled=[], refused=[],
                    unverified=jobs["unconfirmed"], squeue=False)
    if jobs.get("ambiguous"):
        # an id two schedulers name for the same folder: canceling through either could stop an unrelated job
        state = control.state_of(control.read_control(folder, workflow_id))
        amb = jobs["ambiguous"]
        said = "; ".join(f"job {a['job_id']} is listed by {' and by '.join(a['queues'])}" for a in amb)
        return _err(f"{said}, for the same folder, so no job was canceled and {workflow_id} was left {state}; "
                    f"cancel it by hand where it runs.", as_json, workflow_id=workflow_id, state=state, canceled=[],
                    refused=[], ambiguous=[a["job_id"] for a in amb], squeue=jobs["squeue"])
    if jobs.get("unasked"):
        # jobs the local queue holds no record of, so another scheduler's, that it cannot be asked about here:
        # the same rule, refused before the progression stops
        state = control.state_of(control.read_control(folder, workflow_id))
        u = jobs["unasked"]
        return _err(f"{len(u['ids'])} job(s) of {workflow_id} ({', '.join(u['ids'])}): MACE's local queue holds no "
                    f"record of them, so they are taken as {u['queue']}'s, which cannot be asked here ({u['why']}); "
                    f"no job was canceled and {workflow_id} was left {state}. Run again where {u['queue']} works.",
                    as_json, workflow_id=workflow_id, state=state, canceled=[], refused=[], unverified=u["ids"],
                    squeue=jobs["squeue"])
    groups = _by_scheduler(jobs["confirmed"], backend, cannot)
    if any(why for _b, _ids, why in groups):
        # the same rule when the jobs are listed but cannot be canceled from here: refused before the
        # progression stops, never after
        state = control.state_of(control.read_control(folder, workflow_id))
        why = next(w for _b, _ids, w in groups if w)
        ids = [j["job_id"] for j in jobs["confirmed"]]
        return _err(f"The jobs of {workflow_id} cannot be canceled here ({why}), so no job was canceled and "
                    f"{workflow_id} was left {state}; {len(ids)} of its jobs are queued or running: "
                    f"{', '.join(ids)}.", as_json, workflow_id=workflow_id, state=state, canceled=[], refused=[],
                    jobs=ids, squeue=jobs["squeue"])
    # progression stops first, so a job ending now submits nothing
    control.write_control(folder, workflow_id, "canceled")
    if jobs.get("database"):
        # jobs held under the queue budget are never submitted now
        from mace.queue import budget
        budget.cancel_held(jobs["database"], workflow_id)
    jobs = workflow_jobs(folder, workflow_id)
    canceled, refused, said = [], [], []
    db_obj = None
    if jobs["confirmed"] and jobs["database"]:
        try:
            from mace.database.materials import MaterialDatabase
            db_obj = MaterialDatabase(jobs["database"])
        except Exception:
            db_obj = None
    if jobs.get("unasked"):
        # the other scheduler stopped answering after the control write: never a silent "not in queue"
        u = jobs["unasked"]
        refused += [{"job_id": j, "reason": f"{u['queue']} could not be asked about it ({u['why']}): not canceled"}
                    for j in u["ids"]]
        jobs["unconfirmed"] = [j for j in jobs["unconfirmed"] if j not in u["ids"]]
    for a in jobs.get("ambiguous") or []:
        refused.append({"job_id": a["job_id"], "reason": f"listed by {' and by '.join(a['queues'])} for the same "
                                                         "folder: not canceled"})
    for be, ids, why in _by_scheduler(jobs["confirmed"], backend, cannot):
        done = []
        if why:
            refused += [{"job_id": j, "reason": why} for j in ids]
        else:
            from mace.queue.slurm_ids import safe_scancel_many
            if be.name == "slurm":
                proc, refused_pairs = safe_scancel_many(ids, db=db_obj, search_dirs=[str(folder)])
            else:
                proc, refused_pairs = _cancel_other(be, ids, db_obj, folder)
            refused += [{"job_id": j, "reason": w} for j, w in refused_pairs]
            allowed = [j for j in ids if j not in {r["job_id"] for r in refused}]
            if proc is not None and proc.returncode == 0:
                done = allowed
            elif proc is not None:
                done, failed, ended = _classify_scancel(folder, workflow_id, allowed, proc.stderr or "")
                refused += failed
                jobs["unconfirmed"] = list(jobs["unconfirmed"]) + ended
        canceled += done
        said.append(f"{_cancel_word(be)}: {', '.join(done) or 'nothing'}")
    _emit({"ok": not refused, "workflow_id": workflow_id, "state": "canceled", "canceled": canceled,
           "refused": refused, "not_in_queue": jobs["unconfirmed"], "squeue": jobs["squeue"]}, as_json,
          f"{workflow_id} is canceled; {'; '.join(said) or f'{_cancel_word(backend)}: nothing'}"
          + "".join(f"\n  not canceled {r['job_id']}: {r['reason']}" for r in refused)
          + ("" if jobs["squeue"] else f"\n  {who} could not be asked: no job was canceled"))
    return 0 if not refused else 1


def _by_scheduler(confirmed: List[Dict[str, Any]], backend, cannot: Optional[str]):
    """[(the backend that took them, their ids, why it cannot cancel them here or None)], the backend in use
    first (``cannot`` its reason), then each other one a job names (``via``)."""
    import shutil
    from mace.submission import scheduler
    order: List[Any] = []
    for j in confirmed:
        name = j.get("via") or (backend.name if backend is not None else "slurm")
        if name not in order:
            order.append(name)
    out = []
    for name in order:
        ids = [j["job_id"] for j in confirmed if (j.get("via") or (backend.name if backend is not None else "slurm"))
               == name]
        if backend is not None and name == backend.name:
            out.append((backend, ids, cannot))
            continue
        be = scheduler.get(name)
        tool = be.cancel_argv([])[0]
        out.append((be, ids, None if shutil.which(tool) else f"{be.label}'s {Path(tool).name} not found on PATH"))
    return out
