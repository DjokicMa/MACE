"""`mace recover`: fix failed tracked calculations and resubmit them.

The pieces are the ones the queue manager's job callback already uses; this
module only finds the failed rows, shows what would happen and, once
confirmed, hands each calculation to that same path:

1. scan the tracked database(s) for rows with status 'failed' (scoped by
   --calc-id, --dir, --errors);
2. classify each output as the queue manager does
   (EnhancedCrystalQueueManager.analyze_calculation_error, which reads the
   shared table in mace.utils.crystal_errors, plus SLURM's walltime verdict);
   a row of another code keeps the class its callback stored and takes its
   code's own recovery table (mace.recovery.code_recovery); every class has a
   handler or a "no automatic recovery: why";
3. show a table: calculation, error class, proposed fix, retries used of the
   limit (per error type from recovery_config.yaml, and per lineage); a step
   of a paused or canceled workflow is skipped (resume it first), as the job
   callback skips it;
4. --dry-run: run the fix on copies of the deck, job script and output and
   show the diff of every file it would write and the sbatch command;
5. otherwise, after confirmation (or --yes), run one worker per calculation
   the way the job callback runs: a fresh Python in the calculation's folder
   with the job script's workflow exports, which takes the shared OS queue
   lock (QUEUE_STATE_LOCK), checks again that the row is still failed, that
   its workflow is not paused or canceled (``mace workflow --pause/--cancel``)
   and that no job of it is queued or running (squeue and the database), checks
   the max-jobs throttle and then calls the queue manager's
   attempt_error_recovery -> ErrorRecoveryEngine.attempt_recovery ->
   resubmit_fixed_calculation. Tracking, workflow_id/workflow_step, the
   lineage retry limits and the job-script reuse rule all hold as in the
   callback.

A job that ended more than MACE_RECOVER_MAX_AGE_DAYS (default 3) days ago is
never resubmitted by the callbacks. An explicit `mace recover` may resubmit
it, after its own question (or --yes --include-stale).
"""

import argparse
import contextlib
import difflib
import io
import json
import os
import re
import shlex
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULT_PREFIX = "MACE_RECOVER_RESULT "
STALE_DAYS_DEFAULT = 3.0
WORKER_TIMEOUT_S = 3600
# What the job scripts export for the job callback (the workflow context).
_EXPORT_RE = re.compile(r'^export (MACE_WORKFLOW_ID|MACE_CONTEXT_DIR|MACE_ISOLATION_MODE)="([^"]*)"', re.M)
_CONTEXT_VARS = ("MACE_WORKFLOW_ID", "MACE_CONTEXT_DIR", "MACE_ISOLATION_MODE")
ACTIVE_STATUSES = ("submitted", "running")
QUEUE_ACTIVE = ("PENDING", "RUNNING", "CONFIGURING", "COMPLETING", "SUSPENDED", "REQUEUED", "RESIZING")


# ------------------------------------------------------------------ helpers
@contextlib.contextmanager
def _quiet():
    """Swallow the constructors' chatter (lock directory, context database)."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        yield buf


def stale_days() -> float:
    try:
        return float(os.environ.get('MACE_RECOVER_MAX_AGE_DAYS') or STALE_DAYS_DEFAULT)
    except ValueError:
        return STALE_DAYS_DEFAULT


def _class_key(error_type: str) -> str:
    """The shared classifier's class for an error type (memory_error -> oom),
    or the error type itself when it is decided before the table (finalrun_loop)."""
    from mace.utils import crystal_errors
    for c in crystal_errors.ERROR_CLASSES:
        if c.error_type == error_type:
            return c.key
    return error_type


def _no_recovery_reason(error_type: str, message: str) -> str:
    from mace.utils import crystal_errors
    from mace.recovery import screened_hybrid
    why = next((c.no_recovery for c in crystal_errors.ERROR_CLASSES
                if c.error_type == error_type and c.no_recovery), None)
    if why:
        return why
    if error_type == screened_hybrid.ERROR_TYPE:
        return "more memory cannot help; the functional is the user's to change"
    if error_type == 'no_output':
        return "the job wrote no output; read its SLURM log (<job>-<id>.o)"
    if error_type in ('unknown_error', 'crystal_error', 'file_error'):
        return f"MACE has no fix for this ({message})" if message else "MACE has no fix for this"
    return f"no recovery handler for {error_type}"


def _other_code_reason(code: str) -> str:
    """Why a row of another registered code has no automatic recovery (its code has no recovery table)."""
    from mace import codes
    try:
        label = codes.entry(code).label
    except codes.UnknownCode:
        label = code
    return f"no recovery table for {label} runs yet"


def describe_fix(handler: str, cfg: Dict) -> str:
    """What a recovery handler will do, in the words of its configuration."""
    if handler == 'fixk_handler':
        return "new deck with the SHRINK factors fixed (fixk.py)"
    if handler == 'memory_handler':
        return (f"new job script: memory x{cfg.get('memory_factor', 1.5)} "
                f"(at most {cfg.get('max_memory', '200GB')})")
    if handler == 'convergence_handler':
        return (f"new deck: SCF MAXCYCLE +{cfg.get('max_cycles_increase', 1000)}, "
                f"FMIXING -{cfg.get('fmixing_adjustment', 10)} (not below 10)")
    if handler == 'timeout_handler':
        text = (f"new job script: walltime x{cfg.get('walltime_factor', 2.0)} "
                f"(at most {cfg.get('max_walltime', '7-00:00:00')} and the queue's limit)")
        if cfg.get('enable_restart', True):
            text += "; an optimization goes on from where it stopped"
        return text
    if handler == 'opt_fresh_start_handler':
        return "deck rewritten as a fresh optimization from the best geometry reached"
    if handler == 'finalrun_loop_handler':
        return "deck rewritten as a fresh optimization from the best geometry, TOLINTEG one level up"
    if handler == 'cleanup_handler':
        return "large temporary files (over 100 MB) removed from the work folder; deck unchanged"
    return f"{handler}"


def _resolve_script(calc: Dict) -> Optional[Path]:
    from mace.recovery.recovery import _resolve_job_script
    return _resolve_job_script(calc)


def _output_of(calc: Dict) -> Optional[Path]:
    """The calculation's .out: the one on record, else <input stem>.out."""
    if calc.get('output_file') and Path(calc['output_file']).is_file():
        return Path(calc['output_file'])
    if calc.get('input_file'):
        cand = Path(calc['input_file']).with_suffix('.out')
        if cand.is_file():
            return cand
    return None


def script_exports(calc: Dict) -> Dict[str, str]:
    """The workflow-context variables the calculation's job script exports
    (what its job callback runs with)."""
    script = _resolve_script(calc)
    if script is None:
        return {}
    try:
        return dict(_EXPORT_RE.findall(script.read_text(errors='ignore')))
    except OSError:
        return {}


#: ``settings_json.run_mode`` of rows no automatic recovery acts on (the recovery engine's sweep, the queue's
#: drain): a folder build's record of a run that did not complete (``populate_completed_jobs.RECORDED``), a
#: `mace run` (DBV-SPEC §12.1 WO-4 (2)) and a job `mace submit` recorded without --track ("submitted")
NOT_SUBMITTED = ("recorded", "local", "submitted")
#: the rows the hand-run ``mace recover`` takes only with ``--calc-id``: a folder build's record. A `mace run`
#: row ("local") stays the command's, as before: its preview names the job script `mace run` wrote
#: (``.mace_local/<name>.sh``), or says that it is gone
COMMAND_SKIPS = ("recorded",)


def _settings(calc: Dict) -> Dict:
    try:
        return json.loads(calc.get('settings_json') or '{}')
    except (json.JSONDecodeError, TypeError):
        return {}


def scheduler_key(env: Optional[Dict[str, str]] = None) -> str:
    """"slurm", "pbs" or "none": the site's scheduler backend, which recover's queue read and the commands it
    prints follow (F456-47 N2); "slurm" where it cannot be named (today's texts)."""
    from mace.submission import site as site_mod
    e = dict(os.environ if env is None else env)
    try:
        s = site_mod.load(e)
    except site_mod.SiteConfigError:
        s = site_mod.Site()
    return site_mod._backend_name(s, e) or "slurm"


def queue_command(where, script, note: str = "", dry_run: bool = True,
                  env: Optional[Dict[str, str]] = None) -> str:
    """The one line that queues ``script`` in ``where`` on the site's scheduler, for --dry-run and --prepare-only:
    SLURM "cd <where> && sbatch <script>" (v1.1.6's line), PBS "qsub"; MACE's local queue has no command a user
    types to queue a script, so the dry run says that recover would queue it and --prepare-only names the command
    that does (mace recover, which submits a prepared recovery as it is)."""
    q = lambda v: shlex.quote(str(v))
    rules = {"slurm": lambda: f"cd {q(where)} && sbatch {q(script)}{note}",
             "pbs": lambda: f"cd {q(where)} && qsub {q(script)}{note}",
             "none": lambda: (f"mace recover would queue {q(script)} on this machine (MACE's local queue, in "
                              f"{q(where)}){note}" if dry_run else
                              f"cd {q(where)} && mace recover   (queues the prepared {q(script)} on this machine: "
                              f"MACE's local queue)")}
    return rules.get(scheduler_key(env), rules["slurm"])()


def _backend_queue_rows(env: Optional[Dict[str, str]] = None) -> Optional[List[Dict[str, str]]]:
    """The user's queued and running jobs from PBS's or the local queue's own list (the scheduler interface), None
    when it cannot be read."""
    from mace.cluster.reader import SQUEUE_FORMAT
    from mace.queue.budget import LIVE_SLURM_STATES
    from mace.submission import scheduler
    e = dict(os.environ if env is None else env)
    user = e.get('USER') or e.get('LOGNAME') or ''
    try:
        backend = scheduler.for_site(None, e)
        r = subprocess.run(backend.own_jobs_argv(user, SQUEUE_FORMAT), capture_output=True, text=True, timeout=60,
                           env=e, stdin=subprocess.DEVNULL)
    except (scheduler.SchedulerUnavailable, OSError, subprocess.SubprocessError):
        return None
    if r.returncode != 0:
        return None
    return [{'id': str(row.get('id', '')), 'name': str(row.get('name', '')), 'state': str(row.get('state', '')),
             'workdir': str(row.get('workdir', ''))}
            for row in backend.parse_own_jobs(r.stdout) if str(row.get('state', '')) in LIVE_SLURM_STATES]


def queue_rows(env: Optional[Dict[str, str]] = None) -> Optional[List[Dict[str, str]]]:
    """The user's queued jobs ({id, name, state, workdir}), None without squeue (on PBS and the local queue: their
    own list, through the scheduler interface)."""
    from mace.queue.slurm_ids import slurm_env
    from mace.submission import site as site_mod
    if not site_mod.slurm_in_use(env=env):
        return _backend_queue_rows(env)
    user = os.environ.get('USER') or os.environ.get('LOGNAME') or ''
    try:
        r = subprocess.run(['squeue', '-h', '-u', user, '-o', '%i|%j|%T|%Z'], capture_output=True,
                           text=True, timeout=60, env=slurm_env(env))
    except (OSError, subprocess.SubprocessError):
        return None
    if r.returncode != 0:
        return None
    rows = []
    for line in r.stdout.splitlines():
        parts = line.strip().split('|')
        if len(parts) < 4:
            continue
        rows.append({'id': parts[0], 'name': '|'.join(parts[1:-2]), 'state': parts[-2],
                     'workdir': parts[-1]})
    return rows


def _same_dir(a: str, b: str) -> bool:
    try:
        return os.path.realpath(a) == os.path.realpath(b)
    except (OSError, ValueError):
        return False


def queued_twin(calc: Dict, queue: List[Dict[str, str]]) -> Optional[str]:
    """Why this calculation is already in the queue, or None: its own job is
    still there, or a job of its deck (the deck name, or a recovery of it)
    runs or waits in its folder."""
    from mace.queue.slurm_ids import expand_queue_id, Truncated
    own = str(calc.get('slurm_job_id') or '')
    stem = Path(calc['input_file']).stem if calc.get('input_file') else None
    for q in queue:
        if q['state'] and q['state'] not in QUEUE_ACTIVE:
            continue
        ids = expand_queue_id(q['id'])
        ids = [q['id']] if isinstance(ids, Truncated) or not ids else ids
        if own and (own in ids or own == q['id']):
            return f"its job {own} is still in the queue ({q['state']})"
        if stem and (q['name'] == stem or q['name'].startswith(stem + "_recovery_")):
            if not q['workdir'] or not calc.get('work_dir') or _same_dir(q['workdir'], calc['work_dir']):
                return f"job {q['id']} ({q['name']}) of this deck is already in the queue ({q['state']})"
    return None


def workflow_of(calc: Dict) -> Optional[str]:
    """The workflow a calculation belongs to: its settings, else what its job
    script exports (the job callback's own fallback)."""
    return _settings(calc).get('workflow_id') or script_exports(calc).get('MACE_WORKFLOW_ID') or None


def workflow_hold(calc: Dict, extra_dirs=()) -> Optional[Tuple[str, str]]:
    """(workflow id, 'paused'|'canceled') when the calculation's workflow is
    held by its control file (``mace workflow --pause/--cancel``), else None.
    The control file is looked for as the job callback looks for it: from
    the calculation's folder, its deck's folder and ``extra_dirs`` upward."""
    wid = workflow_of(calc)
    if not wid:
        return None
    from mace.workflow.control import held_state
    starts = [calc.get('work_dir'),
              str(Path(calc['input_file']).parent) if calc.get('input_file') else None, *extra_dirs]
    try:
        state = held_state(wid, starts)
    except Exception:
        return None
    return (wid, state) if state else None


def hold_reason(held: Tuple[str, str]) -> str:
    wid, state = held
    return (f"workflow {wid} is {state}: resume it first (mace workflow --resume {wid}); a {state} "
            "workflow submits no recovery job")


def active_successor(db, calc: Dict) -> Optional[str]:
    """Why a newer run of this calculation is already under way, or None: a
    later row of the same material and calculation type that is submitted
    or running."""
    try:
        with db._get_connection() as conn:
            row = conn.execute(
                "SELECT calc_id, slurm_job_id, status FROM calculations"
                " WHERE material_id = ? AND calc_type = ? AND calc_id != ?"
                "   AND status IN ('submitted', 'running') AND created_at >= ?"
                " ORDER BY created_at DESC LIMIT 1",
                (calc['material_id'], calc['calc_type'], calc['calc_id'],
                 calc.get('created_at') or '')).fetchone()
    except Exception:
        return None
    if row:
        return f"a newer run is {row[2]} ({row[0]}, job {row[1] or '?'})"
    return None


# ------------------------------------------------------------------ databases
def discover_dbs(db_arg: Optional[str], dir_arg: Optional[str]) -> List[Path]:
    """--db, else materials.db in --dir (or here) and the workflow context
    databases there (.mace_context_*/materials.db)."""
    if db_arg:
        p = Path(db_arg).expanduser()
        return [p.resolve()] if p.is_file() else []
    base = Path(dir_arg).expanduser() if dir_arg else Path.cwd()
    found = []
    for cand in [base / "materials.db", *sorted(base.glob(".mace_context_*/materials.db"))]:
        if cand.is_file() and cand.resolve() not in found:
            found.append(cand.resolve())
    if dir_arg and not found and (Path.cwd() / "materials.db").is_file():
        found.append((Path.cwd() / "materials.db").resolve())
    return found


def _inside(path: Optional[str], folder: Path) -> bool:
    if not path:
        return False
    try:
        p = os.path.realpath(path)
        f = os.path.realpath(str(folder))
        return p == f or p.startswith(f.rstrip(os.sep) + os.sep)
    except (OSError, ValueError):
        return False


def files_may_open(calc: Dict) -> bool:
    """Whether every file of the run that a recovery reads may be opened (``recorded_files.may_open``): always on the
    command line; from MACE GUI those in the folder it has open, none hidden."""
    from mace.utils.recorded_files import may_open
    files = [Path(calc[k]) for k in ('work_dir', 'input_file', 'output_file', 'job_script') if calc.get(k)]
    if calc.get('input_file'):
        files += [Path(calc['input_file']).with_suffix(s) for s in ('.out', '.sh')]
    return all(may_open(f) for f in files)


#: what a recovery started by MACE GUI says of a run it leaves out
LEFT_OUT = ("Left out: {ids}: a file it records is outside the folder MACE has open, or hidden. "
            "To recover it, run mace recover --calc-id in a terminal.")


def _shown(path) -> str:
    """A path as the user reads it: relative to the working folder when it lies in it (the shell's spelling of
    the folder or the resolved one), else as stored."""
    p = str(path)
    here = os.getcwd()
    bases = [here, os.path.realpath(here)]
    pwd = os.environ.get('PWD')
    if pwd and os.path.realpath(pwd) == os.path.realpath(here):
        bases.insert(0, pwd)
    for base in dict.fromkeys(b.rstrip(os.sep) for b in bases):
        if p == base:
            return "."
        if p.startswith(base + os.sep):
            return p[len(base) + 1:]
    return p


def named_refusals(dbs: List[Path], args) -> List[str]:
    """The sentences for what --calc-id and --errors name and the databases do not hold: an id no database
    has, an id whose row has not failed, a name that is no error class (empty when all is known)."""
    from mace.utils import crystal_errors
    from mace.recovery.failure_text import SENTENCES
    from mace.recovery.recovery import ERROR_TYPE_ALIASES
    want = list(dict.fromkeys(c.strip() for v in args.calc_id for c in v.split(',') if c.strip()))
    errors = [x.strip() for x in (args.errors or '').split(',') if x.strip()]
    rows, stored = {}, set()
    for db in dbs:
        try:
            with contextlib.closing(sqlite3.connect(f"{Path(db).resolve().as_uri()}?mode=ro", uri=True)) as conn:
                if want:
                    marks = ",".join("?" * len(want))
                    for cid, status, out in conn.execute(
                            f"SELECT calc_id, status, output_file FROM calculations WHERE calc_id IN ({marks})",
                            want):
                        rows.setdefault(cid, (status, out))
                stored |= {r[0] for r in conn.execute(
                    "SELECT DISTINCT error_type FROM calculations WHERE error_type IS NOT NULL")}
        except sqlite3.Error:
            continue                       # the planner says what is wrong with this database
    lines = []
    names = ", ".join(_shown(db) for db in dbs)
    for cid in want:
        if cid not in rows:
            lines.append(f"mace recover: no calculation '{cid}' in {names}")
        elif rows[cid][0] != 'failed':
            status, out = rows[cid]
            line = f"mace recover: {cid} is {status}, not failed."
            if status == 'completed' and out:
                line += f" To run it again with other settings: mace next {shlex.quote(_shown(out))}."
            lines.append(line)
    known = set(SENTENCES) | set(ERROR_TYPE_ALIASES) | set(ERROR_TYPE_ALIASES.values()) | stored
    known |= {c.key for c in crystal_errors.ERROR_CLASSES} | {c.error_type for c in crystal_errors.ERROR_CLASSES}
    known |= {_class_key(t) for t in stored}
    for name in errors:
        if name not in known:
            lines.append(f"mace recover: {name} is not an error class (mace recover --help lists them)")
    return lines


# ------------------------------------------------------------------ the plan
class Planner:
    """Classification, fix and retry state of failed rows, read-only."""

    def __init__(self, db_path: Path, args):
        from mace.queue.manager import EnhancedCrystalQueueManager
        self.db_path = Path(db_path)
        self.args = args
        max_jobs, reserve = queue_limits(args.max_jobs, args.reserve)
        with _quiet():
            self.mgr = EnhancedCrystalQueueManager(
                d12_dir=str(self.db_path.parent), db_path=str(self.db_path),
                max_jobs=max_jobs, reserve_slots=reserve,
                max_recovery_attempts=args.max_recovery_attempts, organize_outputs=False)
        self.db = self.mgr.db
        self._engines: Dict[str, object] = {}

    def engine_for(self, calc: Dict):
        """The recovery engine the job callback would use for this calc: its
        --config, else recovery_config.yaml in its folder, else the shipped one."""
        from mace.recovery.recovery import ErrorRecoveryEngine, RECOVERY_CONFIG_NAME, PACKAGED_RECOVERY_CONFIG
        if self.args.config:
            cfg = str(Path(self.args.config).expanduser())
        else:
            local = Path(calc.get('work_dir') or '.') / RECOVERY_CONFIG_NAME
            cfg = str(local) if local.is_file() else str(PACKAGED_RECOVERY_CONFIG)
        if cfg not in self._engines:
            with _quiet():
                self._engines[cfg] = ErrorRecoveryEngine(str(self.db_path), cfg)
        return self._engines[cfg]

    def failed_rows(self) -> List[Dict]:
        rows = self.db.get_calculations_by_status('failed')
        rows.sort(key=lambda r: r.get('created_at') or '')
        want = {c for v in self.args.calc_id for c in v.split(',') if c.strip()}
        if want:
            rows = [r for r in rows if r['calc_id'] in want]
        else:
            # a run a folder build recorded was never a job MACE submitted or ran: only --calc-id (the user's
            # own act, previewed first) takes it; a `mace run` row is the command's (the sweeps skip it)
            rows = [r for r in rows if _settings(r).get('run_mode') not in COMMAND_SKIPS]
        if self.args.dir:
            folder = Path(self.args.dir).expanduser()
            rows = [r for r in rows if _inside(r.get('work_dir') or (
                str(Path(r['input_file']).parent) if r.get('input_file') else None), folder)]
        self.left_out = [r['calc_id'] for r in rows if not files_may_open(r)]
        return [r for r in rows if r['calc_id'] not in self.left_out]

    def classify(self, calc: Dict) -> Tuple[str, str]:
        """The error as the queue manager's handle_failed_calculation decides
        it: the output (and the scratch fort.87) through the shared classifier,
        SLURM's walltime verdict over it, the recorded type when the output
        says nothing more."""
        from mace.recovery.recovery import canonical_error_type
        if self.mgr._other_code(calc):
            # another code's row: the class its own classifier gave (QE.md Q12), as the callback stored it;
            # CRYSTAL's walltime override and error-type names are CRYSTAL's
            if calc.get('error_type'):
                return calc['error_type'], calc.get('error_message') or ''
            with _quiet():
                return self.mgr.analyze_calculation_error(calc)
        view = dict(calc)
        out = _output_of(calc)
        if out is not None:
            view['output_file'] = str(out)
        with _quiet():
            et, msg = self.mgr.analyze_calculation_error(view)
            timed = self.mgr._walltime_kill_evidence(view, calc.get('slurm_state') or '')
        if timed and et != 'finalrun_loop':
            et, msg = 'timeout_error', timed
        stored = calc.get('error_type')
        vague = ('no_output', 'unknown_error', 'file_error', None, '')
        if et in vague and stored not in vague:
            et, msg = stored, calc.get('error_message') or msg
        return canonical_error_type(et), msg

    def ended_at(self, calc: Dict) -> Optional[datetime]:
        """When the job ended: sacct End, else the output's last write, else
        when MACE recorded the failure."""
        jid = calc.get('slurm_job_id')
        if jid:
            with _quiet():
                self.mgr._sacct_job_state(jid)
            end = self.mgr._sacct_end.get(str(jid))
            if end:
                return end
        out = _output_of(calc)
        if out is not None:
            try:
                return datetime.fromtimestamp(out.stat().st_mtime)
            except OSError:
                pass
        try:
            return datetime.fromisoformat(calc['completed_at']) if calc.get('completed_at') else None
        except ValueError:
            return None

    def plan(self, calc: Dict, queue: Optional[List[Dict[str, str]]]) -> Dict:
        error_type, message = self.classify(calc)
        other = self.mgr._other_code(calc)
        code_plan = None
        if other:
            # the code's own table (mace.recovery.code_recovery), never CRYSTAL's config
            from mace.recovery import code_recovery
            code_plan = code_recovery.plan(self.engine_for(calc), dict(calc, error_type=error_type))
            recoverable = code_plan['handler'] is not None and (code_plan['stop'] is None or code_plan['capped'])
            handler = code_plan['handler'] if recoverable else None
            cfg = {'max_retries': code_plan['cap']} if code_plan['handler'] else {}
        else:
            engine = self.engine_for(calc)
            cfg = engine.config.get('error_recovery', {}).get(error_type, {})
            handler = cfg.get('handler')
            recoverable = (error_type in self.mgr.RECOVERABLE_ERRORS and bool(handler)
                           and hasattr(engine, handler))
        lineage = self.mgr.get_recovery_attempt_count(calc['calc_id'])
        spent = code_plan['spent'] if code_plan else self.mgr._error_retry_count(calc['calc_id'], error_type)
        per_max = cfg.get('max_retries')
        entry = {
            'calc_id': calc['calc_id'], 'db': str(self.db_path), 'calc_type': calc.get('calc_type'),
            'material_id': calc.get('material_id'), 'deck': calc.get('input_file'),
            'work_dir': calc.get('work_dir'), 'job_id': calc.get('slurm_job_id'),
            'workflow_id': _settings(calc).get('workflow_id'),
            'error_type': error_type, 'error_class': _class_key(error_type), 'message': message,
            'handler': handler if recoverable else None,
            'fix': ((code_plan['fix'] if code_plan else describe_fix(handler, cfg)) if recoverable
                    else "no automatic recovery: " + ((code_plan['stop'] or _other_code_reason(other)) if other
                                                      else _no_recovery_reason(error_type, message))),
            'retries': {'error': [spent, per_max], 'total': [lineage, self.args.max_recovery_attempts]},
            'ended_at': None, 'stale': False, 'blocked': None, 'held': None,
            # why it is not resubmitted, in words (no_fix, blocked); None for a ready entry
            'why': None,
        }
        entry['error_text'] = error_words(entry)
        if other:
            entry['code'] = other
            entry['_code_preview'] = (code_plan or {}).get('preview')
        held = workflow_hold(calc, [self.db_path.parent])
        if held:
            entry['workflow_id'] = held[0]
            entry['held'] = held[1]
        if not recoverable:
            entry['state'] = 'manual'
            return entry
        if lineage >= self.args.max_recovery_attempts or (per_max is not None and spent >= int(per_max)):
            entry['state'] = 'limit'
            return entry
        blocked = (hold_reason(held) if held else None) or active_successor(self.db, calc) \
            or (queued_twin(calc, queue) if queue else None)
        if blocked:
            entry['state'], entry['blocked'], entry['why'] = 'blocked', blocked, blocked
            return entry
        ended = self.ended_at(calc)
        entry['ended_at'] = ended.isoformat(timespec='minutes') if ended else None
        if ended and datetime.now() - ended > timedelta(days=stale_days()):
            entry['state'], entry['stale'] = 'stale', True
        else:
            entry['state'] = 'ready'
        return entry

    # ---------------------------------------------------------- dry run
    def preview(self, calc: Dict, entry: Dict) -> Dict:
        """The fix applied to copies: the files it would write or change
        (with diffs) and the sbatch command, nothing touched."""
        if entry.get('code'):
            # another code: its handler on copies (mace.recovery.code_recovery.preview); the run directory it
            # would delete is listed and left in place
            got = entry.get('_code_preview') or {}
            if not got.get('ok'):
                return {'ok': False, 'changes': [], 'notes': [got.get('stop') or ''], 'commands': []}
            fixed = Path(calc['input_file'])
            target_dir, target, _template, wf = self._target(calc, fixed)
            # the script the run was started with: mace submit's beside the input, else mace run's
            # (.mace_local/<name>.sh); never a command naming a file that is not there
            name = Path(target).with_suffix('.sh').name
            script = next((s for s in (name, f".mace_local/{name}") if (Path(target_dir) / s).is_file()), None)
            if script is None:
                return {'ok': False, 'changes': [], 'commands': [],
                        'notes': ["no job script beside the input; write it again with mace submit --nosubmit"]}
            return {'ok': True, 'changes': got['changes'], 'notes': [], 'workflow_context': wf,
                    'commands': [queue_command(target_dir, script, "   (the existing job script, reused)")]}
        engine = self.engine_for(calc)
        cfg = engine.config['error_recovery'][entry['error_type']]
        deck = Path(calc['input_file']) if calc.get('input_file') else None
        work = Path(calc.get('work_dir') or (deck.parent if deck else '.'))
        script = _resolve_script(calc)
        out = _output_of(calc)
        changes, notes, commands = [], [], []
        if entry['handler'] == 'cleanup_handler':
            for f in engine.cleanup_candidates(calc):
                changes.append({'path': str(f), 'kind': 'deleted', 'diff': ''})
        with tempfile.TemporaryDirectory(prefix=".mace-recover-preview-", dir=self._preview_parent()) as sb:
            sb = Path(sb)
            originals = {}
            # an EXTERNAL deck's fort.34 source beside it: a new deck takes it along
            from mace.submission.external_geometry import fort34_sources
            geometry = [g for g in fort34_sources(deck) if g.parent == deck.parent] if deck else []
            for src in (deck, script, out, *geometry):
                if src is not None and src.is_file():
                    dst = sb / src.name
                    shutil.copy2(src, dst)
                    originals[src.name] = src
            # the job script's record of the scratch it really ran in
            # (<submit dir>/.<JOB>.scratch): the OPT-timeout fix reads it to
            # decide on RESTART, as the real run does
            try:
                for rec in work.glob(".*.scratch"):
                    if rec.is_file():
                        shutil.copy2(rec, sb / rec.name)
            except OSError:
                pass
            before = {p.name: p.read_bytes() for p in sb.iterdir()}
            view = dict(calc, input_file=str(sb / deck.name) if deck else None,
                        job_script=str(sb / script.name) if script else None,
                        output_file=str(sb / out.name) if out else None, work_dir=str(sb),
                        error_type=entry['error_type'], error_message=entry['message'])
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                try:
                    handler = getattr(engine, entry['handler'])
                    result = handler(view, cfg) if entry['handler'] != 'cleanup_handler' else (
                        Path(view['input_file']), None)
                except Exception as e:          # the run would fail the same way
                    print(f"The fix failed: {e}")
                    result = None
            home = str(deck.parent if deck else work)
            notes = [l.replace(str(sb), home) for l in buf.getvalue().splitlines() if l.strip()]
            if isinstance(result, tuple):
                fixed_input, fixed_script = result
            else:
                fixed_input, fixed_script = result, None
            def real(name):
                name = Path(name).name
                if name in originals:
                    return originals[name]
                if name.endswith('.sh'):
                    return (script.parent if script else work) / name
                return (deck.parent if deck else work) / name
            for p in sorted(sb.iterdir()):
                text_now = p.read_bytes()
                if p.name in before and text_now == before[p.name]:
                    continue
                origin = originals.get(p.name)
                if origin is None and p.suffix == '.ext':
                    src = next((g for g in geometry if g.is_file() and g.read_bytes() == text_now), None)
                    changes.append({'path': str(real(p.name)), 'kind': 'new', 'from': str(src) if src else None,
                                    'diff': f"(a copy of {src.name if src else 'the geometry'}: the new deck's "
                                            "EXTERNAL geometry, staged as fort.34)\n"})
                    continue
                if origin is None:                     # a new file: diff it against its source
                    src = deck if p.suffix in ('.d12', '.d3') else script
                    kind = 'new'
                else:
                    src, kind = origin, 'modified'
                old = src.read_text(errors='ignore').splitlines(keepends=True) if src and src.is_file() else []
                diff = ''.join(difflib.unified_diff(
                    old, p.read_text(errors='ignore').splitlines(keepends=True),
                    fromfile=str(src) if src else '/dev/null', tofile=str(real(p.name))))
                changes.append({'path': str(real(p.name)), 'kind': kind, 'from': str(src) if src else None,
                                'diff': diff})
            if not fixed_input:
                return {'ok': False, 'changes': changes, 'notes': notes, 'commands': []}
            fixed_input = real(Path(fixed_input).name)
            fixed_script = real(Path(fixed_script).name) if fixed_script else None
        target_dir, target, template, wf = self._target(calc, fixed_input)
        if Path(target) != Path(fixed_input).resolve() and Path(target) != Path(fixed_input):
            kind = 'replaced' if Path(target).exists() else 'new'
            changes.append({'path': str(target), 'kind': kind, 'from': str(fixed_input),
                            'diff': f"(a copy of {Path(fixed_input).name}: the workflow folder's deck name)\n"})
        existing = Path(target).with_suffix('.sh')
        if fixed_script:
            commands.append(queue_command(target_dir, fixed_script))
        elif existing.is_file() and not self.args.overwrite_sh:
            commands.append(queue_command(target_dir, existing, "   (the existing job script, reused)"))
        else:
            if existing.is_file():
                changes.append({'path': str(existing), 'kind': 'replaced', 'from': template,
                                'diff': "(written again from the template: --overwrite-sh)\n"})
            commands.append(f"cd {shlex.quote(str(target_dir))} && bash {shlex.quote(str(template))} "
                            f"{shlex.quote(Path(target).stem)}   (writes {Path(target).stem}.sh)")
            commands.append(queue_command(target_dir, existing))
        return {'ok': True, 'changes': changes, 'notes': notes, 'commands': commands,
                'workflow_context': wf}

    def _preview_parent(self) -> Optional[str]:
        """Where the dry run copies the files it fixes: $TMPDIR when it is
        set, else next to the database (the system /tmp may be memory, and
        an output can be large); the system default only when that folder
        cannot be written."""
        if os.environ.get('TMPDIR'):
            return None                    # tempfile's own choice is $TMPDIR
        folder = self.db_path.parent
        return str(folder) if os.access(folder, os.W_OK) else None

    def _target(self, calc: Dict, fixed_input: Path):
        """(folder, submitted deck, template, workflow?) as the worker's queue
        manager would decide them in the calculation's folder."""
        from types import SimpleNamespace
        from mace.queue.manager import EnhancedCrystalQueueManager as M
        work = Path(calc.get('work_dir') or Path(fixed_input).parent)
        if M._other_code(calc):
            # another code's input is resubmitted where it is, with its existing job script
            return work, Path(fixed_input), None, False
        exports = script_exports(calc)
        saved_env = {k: os.environ.get(k) for k in _CONTEXT_VARS}
        cwd = os.getcwd()
        try:
            for k in _CONTEXT_VARS:
                os.environ.pop(k, None)
            os.environ.update(exports)
            os.chdir(work)
            ns = SimpleNamespace(organize_outputs=False, d12_dir=work)
            ns.is_workflow_context = M._detect_workflow_context(ns)
            ns.script_paths = M._setup_script_paths(ns)
            ns.create_calculation_folder = lambda *a, **k: M.create_calculation_folder(ns, *a, **k)
            # a workflow row: its branch and its step's own template, as the queue manager resubmits it
            from mace.queue.manager import _workflow_row_target
            branch, template = _workflow_row_target(ns, calc)
            calc_dir, target = M.submission_target(ns, Path(fixed_input), calc['calc_type'],
                                                   calc['material_id'], work_dir=work, branch=branch)
            template = template or M._get_submit_script_for_calc_type(ns, calc['calc_type'])
            return calc_dir, target, template, bool(ns.is_workflow_context)
        finally:
            os.chdir(cwd)
            for k, v in saved_env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v


# ------------------------------------------------------------------ text
STATE_ACTION = {
    'ready': "resubmit",
    'stale': "ask: ended {ended} (over {days:g} days ago)",
    'limit': "skip: retry limit reached",
    'manual': "skip: needs a person",
    'blocked': "skip: {blocked}",
    # the dry run applied the fix to copies and it changed nothing: there is nothing to resubmit
    'no_fix': "nothing to change: not resubmitted",
}


def no_fix_why(preview: Dict) -> str:
    """Why a fix that produced nothing is not resubmitted, in words (the fix's own last line when it said one)."""
    notes = [n for n in (preview.get('notes') or []) if n.strip()]
    return "the fix produced nothing" + (f": {notes[-1]}" if notes else "")


def _retries(e: Dict) -> str:
    spent, per_max = e['retries']['error']
    lin, lin_max = e['retries']['total']
    per = f"{spent}/{per_max}" if per_max is not None else f"{spent}/-"
    return f"{per}, total {lin}/{lin_max}"


def error_words(e: Dict) -> str:
    """The entry's error in readable words: its class's own (two atoms too close is one geometry_error), else its
    type's (mace.recovery.failure_text)."""
    from mace.recovery.failure_text import SENTENCES, sentence
    return sentence(e['error_class'] if e.get('error_class') in SENTENCES else e.get('error_type'))


def render_table(entries: List[Dict]) -> str:
    """Two lines per run: its number, id and action; then the error in words with its class (what --errors
    takes), the retries and the fix. Each line is wrapped for the terminal (a pipe gets them whole)."""
    from mace.utils import ui
    if not entries:
        return "No failed calculations to recover."
    lines = []
    for i, e in enumerate(entries, 1):
        action = STATE_ACTION[e['state']].format(ended=(e.get('ended_at') or '?').replace('T', ' '),
                                                 days=stale_days(), blocked=e.get('blocked'))
        detail = f"{error_words(e)} ({e['error_class']})"
        detail += f"; retries {_retries(e)}; fix: {e['fix']}" if e['handler'] else f"; {e['fix']}"
        lines += [ui.wrap(f"  {i}  {e['calc_id']}  [{action}]"), ui.wrap(f"     {detail}")]
    db_names = sorted({_shown(e['db']) for e in entries})
    head = ui.wrap("Failed calculations in " + ", ".join(db_names) + ":")
    return head + "\n" + "\n".join(lines)


def render_summary(entries: List[Dict]) -> str:
    count = lambda s: sum(1 for e in entries if e['state'] == s)
    parts = [f"{count('ready')} to resubmit"]
    if count('stale'):
        parts.append(f"{count('stale')} ended over {stale_days():g} days ago (asked separately)")
    if count('limit'):
        parts.append(f"{count('limit')} at the retry limit")
    if count('manual'):
        parts.append(f"{count('manual')} without automatic recovery")
    if count('no_fix'):
        parts.append(f"{count('no_fix')} whose fix changes nothing")
    held = sum(1 for e in entries if e['state'] == 'blocked' and e.get('held'))
    if count('blocked') - held:
        parts.append(f"{count('blocked') - held} already queued or running")
    if held:
        parts.append(f"{held} in a paused or canceled workflow (resume it first)")
    return "; ".join(parts) + "."


def render_preview(i: int, e: Dict) -> str:
    p = e.get('preview') or {}
    lines = [f"[{i}] {e['calc_id']} - {e['fix']}"]
    if e.get('message'):
        lines.append(f"    error: {e['message']}")
    for n in p.get('notes', []):
        lines.append(f"    fix: {n}")
    if not p.get('ok'):
        lines.append("    The fix produced nothing; this calculation would not be resubmitted.")
    for c in p.get('changes', []):
        verb = {'new': 'would write', 'modified': 'would change', 'replaced': 'would replace',
                'deleted': 'would delete'}[c['kind']]
        lines.append(f"    {verb} {_shown(c['path'])}")
        for k, d in enumerate((c.get('diff') or '').splitlines()):
            if k < 2 and d.startswith(("--- ", "+++ ")):  # the diff's file names, as the line above names them
                d = d[:4] + _shown(d[4:])
            lines.append(f"      {d}")
    for cmd in p.get('commands', []):
        lines.append(f"    {cmd}" if cmd.startswith("mace recover would ") else f"    would run: {cmd}")
    if e.get('workflow_id') and e.get('held'):
        lines.append(f"    workflow {e['workflow_id']} is {e['held']}: nothing is resubmitted until it is resumed")
    elif e.get('workflow_id'):
        lines.append(f"    keeps workflow {e['workflow_id']}: the workflow goes on when the new run completes")
    if any('_recovery_' in c['path'] for c in p.get('changes', [])):
        lines.append("    (a _recovery_<date>_<time> name gets the time of the real run)")
    return "\n".join(lines)


# ------------------------------------------------------------------ asking
def ask(question: str, assume: Optional[bool]) -> bool:
    """y/N; the end of the input is No. ``assume`` answers without asking."""
    from mace.utils.piped_answers import stop_if_out_of_step
    if assume is not None:
        print(f"{question} [y/N] {'y' if assume else 'n'} (--yes)")
        return assume
    invalid = 0
    while True:
        try:
            answer = input(f"{question} [y/N] ")
        except EOFError:
            print()
            return False
        a = answer.strip().lower()
        if a in ('y', 'yes'):
            return True
        if a in ('', 'n', 'no'):
            return False
        invalid += 1
        stop_if_out_of_step(invalid, question, "yes or no")


# ------------------------------------------------------------------ the run
def _worker_env(calc: Dict) -> Dict[str, str]:
    env = dict(os.environ)
    for k in _CONTEXT_VARS:
        env.pop(k, None)
    env.update(script_exports(calc))
    env['PYTHONPATH'] = str(REPO_ROOT) + (os.pathsep + env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
    env.setdefault('MACE_NO_BANNER', '1')
    return env


def worker_argv(e: Dict, args) -> List[str]:
    from mace.utils.own_programs import module_argv
    argv = module_argv("mace.recovery.resubmit", "--worker", "--db", e['db'],
                       "--calc-id", e['calc_id'], "--error-type", e['error_type'],
                       "--error-message", e['message'] or '', "--max-recovery-attempts",
                       str(args.max_recovery_attempts))
    if args.max_jobs is not None:            # else the worker reads the queue budget
        argv += ["--max-jobs", str(args.max_jobs), "--reserve", str(args.reserve or 0)]
    if args.config:
        argv += ["--config", str(Path(args.config).expanduser().resolve())]
    if args.overwrite_sh:
        argv.append("--overwrite-sh")
    return argv


def run_worker(e: Dict, calc: Dict, args) -> Dict:
    work = calc.get('work_dir') or (str(Path(calc['input_file']).parent) if calc.get('input_file') else '.')
    try:
        p = subprocess.run(worker_argv(e, args), cwd=work, env=_worker_env(calc), stdin=subprocess.DEVNULL,
                           capture_output=True, text=True, timeout=WORKER_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        return {'status': 'failed', 'why': f"the resubmission did not finish in {WORKER_TIMEOUT_S} s", 'log': ''}
    except OSError as exc:
        return {'status': 'failed', 'why': str(exc), 'log': ''}
    result, log = None, []
    for line in p.stdout.splitlines():
        if line.startswith(RESULT_PREFIX):
            try:
                result = json.loads(line[len(RESULT_PREFIX):])
            except ValueError:
                pass
        else:
            log.append(line)
    if result is None:
        tail = (p.stderr or '').strip().splitlines()[-5:]
        result = {'status': 'failed', 'why': "the resubmission stopped: " + (" | ".join(tail) or f"exit {p.returncode}")}
    result['log'] = "\n".join(log)
    return result


JSON_NEEDS_ANSWER = ("--json asks no questions: add --yes (apply the fixes and resubmit) or --dry-run (show "
                     "the changes only)")


def run_recover(args) -> int:
    from mace.utils import recorded_files
    recorded_files.from_environment()
    json_mode = bool(getattr(args, 'json', False))
    if json_mode and not args.yes and not args.dry_run:
        # the y/N question would vanish into the JSON (the command looks hung)
        print(f"mace recover: {JSON_NEEDS_ANSWER}", file=sys.stderr)
        print(json.dumps({'ok': False, 'error': JSON_NEEDS_ANSWER}, indent=1))
        return 2
    real_stdout = sys.stdout
    buf = io.StringIO()
    if json_mode:
        sys.stdout = buf
    try:
        code, payload = _run(args, json_mode)
    finally:
        sys.stdout = real_stdout
    if json_mode:
        payload['text'] = buf.getvalue()
        print(json.dumps(payload, indent=1, default=str))
    return code


def _run(args, json_mode: bool) -> Tuple[int, Dict]:
    dbs = discover_dbs(args.db, args.dir)
    payload = {'entries': [], 'results': [], 'dry_run': bool(args.dry_run), 'stale_days': stale_days()}
    if not dbs:
        # nothing is created here (a status 0 answer, as in 1.1.6)
        name = os.path.basename(args.db) if args.db else "materials.db"
        where = (os.path.dirname(args.db) if args.db else args.dir) or "this folder"
        print(f"mace recover: no {name} in {where}; nothing to recover.")
        return 0, payload
    refusals = named_refusals(dbs, args)
    if refusals:
        for line in refusals:
            print(line, file=sys.stderr)
        payload['error'] = " ".join(refusals)
        return 2, payload
    # what is resubmitted runs the folder's job scripts: only in a database of the user's own (mace.queue.trust)
    from mace.queue import trust
    if args.dry_run:
        for db in dbs:
            if not trust.trusted(db):
                print(trust.line(db))
    else:
        named, dbs = dbs, [db for db in dbs if trust.consent(db)]
        if not dbs:
            payload['error'] = " ".join(trust.line(db) for db in named)
            return 2, payload
    # the jobs mace submit recorded whose job left the queue without settling its row: ./materials.db or the
    # --db given, never a workflow's database found under --dir
    from mace.database.run_record import settle_left_queue
    settle_left_queue(Path(args.db) if args.db else Path("materials.db"),
                      out=(lambda line: print(line, file=sys.stderr)) if json_mode else print)
    errors = {x.strip() for x in (args.errors or '').split(',') if x.strip()}
    queue = queue_rows()
    if queue is None:
        from mace.submission import site as site_mod
        print(("squeue is not available" if site_mod.slurm_in_use() else "the scheduler's job list cannot be read")
              + ": the queue is checked again (and the database) before each resubmission")
    entries, calcs, left_out = [], {}, []
    unreadable = 0
    for db in dbs:
        try:
            planner = Planner(db, args)
            rows_ = planner.failed_rows()
        except sqlite3.OperationalError as exc:
            # a read-only database or folder: MaterialDatabase writes as it opens
            unreadable += 1
            ro = "readonly" in str(exc) or not os.access(str(db), os.W_OK) or \
                not os.access(str(Path(db).parent), os.W_OK)
            why = "it is read-only" if ro else str(exc)
            print(f"Cannot open {db} for writing ({why}); nothing to recover there.")
            payload.setdefault('unreadable', []).append({'db': str(db), 'why': why})
            continue
        left_out += planner.left_out
        for calc in rows_:
            e = planner.plan(calc, queue)
            if errors and e['error_type'] not in errors and e['error_class'] not in errors:
                continue
            e['_planner'] = planner
            calcs[(e['db'], e['calc_id'])] = calc
            entries.append(e)
    clean = lambda e: {k: v for k, v in e.items() if not k.startswith('_')}
    if unreadable and unreadable == len(dbs):
        return 1, payload
    if args.dry_run:
        # the fix on copies first: one that produces nothing is not counted as ready (state no_fix)
        for e in entries:
            if e['state'] in ('ready', 'stale'):
                e['preview'] = e['_planner'].preview(calcs[(e['db'], e['calc_id'])], e)
                if not e['preview'].get('ok'):
                    e['state'], e['why'] = 'no_fix', no_fix_why(e['preview'])
    print(render_table(entries))
    if left_out:
        print(LEFT_OUT.format(ids=", ".join(left_out)))
    if not entries:
        return (1 if unreadable else 0), payload
    print(render_summary(entries))
    if args.dry_run:
        print()
        print("Dry run: nothing is changed or submitted.")
        for i, e in enumerate(entries, 1):
            if e.get('preview') is not None:
                print(render_preview(i, e))
            elif e.get('code'):
                print(f"[{i}] {e['calc_id']} - {e['fix']}\n    nothing is changed or resubmitted for it, "
                      f"with --yes too")
        payload['entries'] = [clean(e) for e in entries]
        return 0, payload
    payload['entries'] = [clean(e) for e in entries]
    ready = [e for e in entries if e['state'] == 'ready']
    stale = [e for e in entries if e['state'] == 'stale']
    chosen = []
    assume = True if args.yes else None
    if ready and ask(f"Apply the fixes and resubmit {len(ready)} calculation(s)?", assume):
        chosen += ready
    if stale:
        days = stale_days()
        names = ", ".join(e['calc_id'] for e in stale)
        print(f"{len(stale)} calculation(s) ended more than {days:g} days ago ({names}); the queue manager "
              "does not resubmit those by itself.")
        if ask("Resubmit them too?", (True if args.include_stale else False) if args.yes else None):
            chosen += stale
        elif args.yes and not args.include_stale:
            print("  (left alone: add --include-stale to resubmit them with --yes)")
    if not chosen:
        if (ready or stale) and not args.yes:
            print("Nothing submitted. Run again with --yes to apply the fixes and resubmit, or with "
                  "--dry-run to see the changes first.")
        return 0, payload
    if len(chosen) > args.max_recoveries:
        print(f"Resubmitting the first {args.max_recoveries} (--max-recoveries); "
              f"{len(chosen) - args.max_recoveries} left for the next run.")
        chosen = chosen[:args.max_recoveries]
    from mace.utils import ui
    failures = 0
    for i, e in enumerate(chosen, 1):
        calc = calcs[(e['db'], e['calc_id'])]
        print(ui.wrap(f"  [{i}/{len(chosen)}] {e['calc_id']}: {e['fix']}")[2:])   # continued two columns in
        res = run_worker(e, calc, args)
        for line in (res.get('log') or '').splitlines():
            if line.strip():
                print(f"    {line}")
        status = res.get('status')
        if status == 'submitted':
            print(ui.wrap(f"  Resubmitted: job {res.get('job_id')} ({res.get('new_calc_id')}), "
                          f"script {_shown(res.get('job_script'))}"))
        elif status == 'throttled':
            left = len(chosen) - i
            print(ui.wrap(f"  Not submitted: {res.get('why')}; {left} more left for a later run."))
            payload['results'].append(dict(res, calc_id=e['calc_id'], log=None))
            break
        else:
            if status in ('failed', 'busy'):     # busy: the queue lock timed out; run again
                failures += 1
            print(ui.wrap(f"  Not submitted: {res.get('why')}"))
        payload['results'].append(dict(res, calc_id=e['calc_id'], log=None))
    done = sum(1 for r in payload['results'] if r.get('status') == 'submitted')
    print(f"Resubmitted {done} of {len(chosen)} calculation(s).")
    return (1 if failures else 0), payload


def queue_limits(max_jobs: Optional[int], reserve: Optional[int]) -> Tuple[int, int]:
    """(max_jobs, reserve) as mace manager reads them: without --max-jobs the
    user-wide queue budget (budget + reserve, reserve); with it, N and
    --reserve (default 0), the budget capping a larger N."""
    from mace.queue import budget
    if max_jobs is not None:
        budget.set_legacy_cap(max_jobs, reserve or 0)
        return int(max_jobs), int(reserve or 0)
    if reserve is not None:
        print("Warning: --reserve is ignored without --max-jobs: the queue budget applies. Set the reserve "
              "with [queue] reserve in site.toml (mace queue status shows it), or pass --max-jobs N too.",
              file=sys.stderr)
    cfg = budget.resolve(quiet=True)
    return cfg.budget + cfg.reserve, cfg.reserve


# ------------------------------------------------------------------ worker
def _worker(argv: List[str]) -> int:
    p = argparse.ArgumentParser(prog="mace recover (worker)")
    p.add_argument("--worker", action="store_true")
    p.add_argument("--db", required=True)
    p.add_argument("--calc-id", required=True)
    p.add_argument("--error-type", required=True)
    p.add_argument("--error-message", default="")
    p.add_argument("--config", default=None)
    p.add_argument("--overwrite-sh", action="store_true")
    p.add_argument("--max-jobs", type=int, default=None)
    p.add_argument("--reserve", type=int, default=None)
    p.add_argument("--max-recovery-attempts", type=int, default=3)
    a = p.parse_args(argv)
    from mace.queue.manager import EnhancedCrystalQueueManager
    from mace.queue.queue_lock_manager import QUEUE_STATE_LOCK
    max_jobs, reserve = queue_limits(a.max_jobs, a.reserve)
    with _quiet():
        mgr = EnhancedCrystalQueueManager(
            d12_dir=os.getcwd(), max_jobs=max_jobs, reserve_slots=reserve, db_path=a.db,
            enable_tracking=True, enable_error_recovery=True,
            max_recovery_attempts=a.max_recovery_attempts, organize_outputs=False)
        if a.config:
            from mace.recovery.recovery import ErrorRecoveryEngine
            mgr.error_recovery_engine = ErrorRecoveryEngine(mgr.db_path, a.config)
    if mgr.error_recovery_engine is None:
        return _say({'status': 'failed', 'why': "the error recovery engine did not start"})

    def locked():
        return _resubmit_locked(mgr, a)

    try:
        if mgr.lock_manager:
            res = mgr.lock_manager.with_lock(QUEUE_STATE_LOCK, locked, timeout=120)
        else:
            res = locked()
    except TimeoutError:
        res = {'status': 'busy', 'why': "another MACE process held the queue lock for 2 minutes; run "
                                        "mace recover again"}
    return _say(res)


def _say(res: Dict) -> int:
    sys.stdout.flush()
    print(RESULT_PREFIX + json.dumps(res, default=str))
    return 0


def _resubmit_locked(mgr, a) -> Dict:
    calc = mgr.db.get_calculation(a.calc_id)
    if not calc:
        return {'status': 'skipped', 'why': f"{a.calc_id} is not in {a.db}"}
    if calc.get('status') != 'failed':
        return {'status': 'skipped', 'why': f"its status is now '{calc.get('status')}' (handled meanwhile)"}
    # the workflow may have been paused or canceled since the plan was shown
    held = workflow_hold(calc, [Path(a.db).resolve().parent, os.getcwd()])
    if held:
        return {'status': 'skipped', 'why': hold_reason(held)}
    why = active_successor(mgr.db, calc)
    if why:
        return {'status': 'skipped', 'why': why}
    queue = queue_rows()
    if queue is not None:
        why = queued_twin(calc, queue)
        if why:
            return {'status': 'skipped', 'why': why}
    queued = mgr._queued_job_count()
    if queued >= mgr.max_jobs - mgr.reserve_slots:
        return {'status': 'throttled', 'why': f"Queue nearly full ({queued}/{mgr.max_jobs})"}
    out = _output_of(calc)
    if out is not None and not calc.get('output_file'):
        calc['output_file'] = str(out)
    # The class on the row, as handle_failed_calculation records it (the
    # lineage retry count reads it later); its end time stays.
    with mgr.db._get_connection() as conn:
        conn.execute("UPDATE calculations SET error_type = ?, error_message = ? WHERE calc_id = ?",
                     (a.error_type, a.error_message or None, calc['calc_id']))
    before = {r['calc_id'] for r in mgr.db.get_calculations_by_status(material_id=calc['material_id'])}
    # a recovery prepared earlier (--prepare-only) is submitted as it is: no new row, so it is read back
    waiting = mgr.error_recovery_engine.unsubmitted_recovery(calc['calc_id']) if mgr.error_recovery_engine else None
    ok = mgr.attempt_error_recovery(calc, a.error_type, a.error_message,
                                    reuse_job_script=not a.overwrite_sh)
    new = [r for r in mgr.db.get_calculations_by_status(material_id=calc['material_id'])
           if r['calc_id'] not in before]
    if not new and waiting:
        new = [mgr.db.get_calculation(waiting['calc_id']) or {}]
    if not ok:
        # the fix's own stop when it produced nothing, else the submission is what failed
        stop = getattr(mgr.error_recovery_engine, 'last_stop', None)
        return {'status': 'failed', 'why': stop or "the fixed job could not be submitted"}
    new = new[0] if new else {}
    return {'status': 'submitted', 'new_calc_id': new.get('calc_id'), 'job_id': new.get('slurm_job_id'),
            'job_script': new.get('job_script'), 'input_file': new.get('input_file'),
            'workflow_id': _settings(new).get('workflow_id')}


if __name__ == "__main__":
    if "--worker" in sys.argv[1:]:
        sys.exit(_worker(sys.argv[1:]))
    print("mace.recovery.resubmit is run by `mace recover`.", file=sys.stderr)
    sys.exit(2)
