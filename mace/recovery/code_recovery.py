"""Recovery of a run of another registered code (QE.md Q13, LAMMPS.md LK31; CODES §4 ``recovery_handlers``).

One table (the code's ``recovery_handlers()``, ``mace.codes.recovery_table``) and one dispatch, reached from the
job callback (``EnhancedCrystalQueueManager.attempt_error_recovery``), ``mace recover`` (plan, ``--dry-run``,
``--yes``) and ``--prepare-only`` (``ErrorRecoveryEngine.attempt_recovery``):

- ``prepare``: an unsubmitted prepared row is reused; else the handler for the row's stored class runs within its
  caps, the paths it names are removed (only the recorded ``<job>/run-<id>`` directory), the parent's file records
  follow the files renamed ``.prev<N>``, and with ``create_record`` the new input is registered ``pending``;
- ``recover``: the callback's path: caps, the throttle, ``prepare``, then ``resubmit``;
- ``resubmit``: the existing ``<job>.sh`` (the failed job's resources) submitted as ``mace submit`` submits it,
  the new row ``submitted`` and the parent superseded (``resubmitted``) only then;
- ``plan``/``preview``: what ``mace recover`` shows, the handler run on copies in a sandbox.

The standard library, ``mace.core`` and ``mace.codes`` at module level; everything else inside functions.
"""
import contextlib
import io
import json
import os
import shutil
import sqlite3
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from mace import codes
from mace.codes import recovery_table as rt

LINEAGE_KEYS = ('workflow_id', 'workflow_step', 'workflow_calc_type', 'tau_group', 'tau_member', 'tau_axis',
                'tau_strain', 'step_number', 'frame_branch')   # the queue's resubmit keeps a sampled-frame branch too


def table(code: str):
    try:
        return codes.get(code).recovery_handlers()
    except (NotImplementedError, codes.UnknownCode, codes.CodeUnavailable):
        return None


def _label(code: str) -> str:
    try:
        return codes.entry(code).label
    except codes.UnknownCode:
        return code


def _stops(code: str) -> Dict[str, str]:
    backend = codes.get(code)
    mod = type(backend).__module__.rpartition('.')[0] + '.recovery'
    try:
        import importlib
        return getattr(importlib.import_module(mod), 'STOPS', {})
    except ImportError:
        return {}


def read_overrides(raw, source=None) -> Dict[str, Dict[str, Dict[str, Any]]]:
    """The ``codes:`` mapping of a user's recovery_config.yaml (decision 58): ``{code: {class: {key: value}}}``;
    an unknown code, class or key is named in one line and left out, never an exception."""
    where = " in %s" % source if source else ""
    if not isinstance(raw, dict):
        print("Recovery config%s: codes is not a mapping - ignored" % where)
        return {}
    known = {}
    for code, classes in raw.items():
        handlers = table(code) if code in codes.names() else None
        if handlers is None:
            print("Recovery config%s: codes: %s has no recovery table - ignored" % (where, code))
            continue
        if not isinstance(classes, dict):
            print("Recovery config%s: codes: %s is not a mapping - ignored" % (where, code))
            continue
        for cls, values in classes.items():
            h = handlers.get(cls)
            if h is None or not isinstance(values, dict):
                print("Recovery config%s: codes: %s: %s has no automatic recovery to adjust - ignored"
                      % (where, code, cls))
                continue
            keep = {}
            for key, value in values.items():
                if key == 'max_retries' or key in h.options:
                    keep[key] = value
                else:
                    print("Recovery config%s: codes: %s: %s: %s is not a setting of this recovery - ignored"
                          % (where, code, cls, key))
            known.setdefault(code, {})[cls] = keep
    return known


def settings_for(handler: rt.CodeHandler, overrides: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
    """(cap, options) of a handler row with the user's ``codes: <code>: <class>:`` values (the smaller cap of the
    row's classes; ``max_retries: 0`` switches the class off)."""
    caps, options = [], {}
    for cls in handler.classes:
        user = overrides.get(cls) or {}
        if 'max_retries' in user:
            try:
                caps.append(int(user['max_retries']))
            except (TypeError, ValueError):
                pass
        options.update({k: v for k, v in user.items() if k != 'max_retries'})
    cap = min(caps) if caps else handler.cap
    return cap, options


def spent(engine, calc: Dict, handler: rt.CodeHandler) -> int:
    """Recoveries the row's handler already spent on its lineage: the callback's superseded links of its classes,
    or the submitted prepared rows of its classes, whichever is larger."""
    links = 0
    try:
        with engine.db._get_connection() as conn:
            for cls in handler.classes:
                row = conn.execute(
                    "SELECT COUNT(*) FROM calculations c2 JOIN calculations c1"
                    "  ON c2.material_id = c1.material_id AND c2.calc_type = c1.calc_type"
                    " WHERE c1.calc_id = ? AND c2.calc_id != c1.calc_id"
                    "   AND c2.status = 'resubmitted' AND c2.error_type = ?", (calc['calc_id'], cls)).fetchone()
                links += (row[0] or 0) if row else 0
    except sqlite3.Error:
        pass
    prepared = sum(1 for r in engine._recovery_rows(calc['calc_id'])
                   if engine._was_submitted(r) and (r.get('_settings') or {}).get('recovery_class') in handler.classes)
    return max(links, prepared)


def decide(engine, calc: Dict):
    """(handler, cap, options, spent, stop): the table row for the calc's stored class, or a stop reason."""
    code = calc.get('code')
    cls = calc.get('error_type')
    handlers = table(code)
    if handlers is None:
        return None, 0, {}, 0, "no recovery table for %s runs yet" % _label(code)
    h = handlers.get(cls)
    if h is None:
        return None, 0, {}, 0, rt.stop_text(_stops(code), cls)
    cap, options = settings_for(h, (getattr(engine, 'code_overrides', {}) or {}).get(code) or {})
    n = spent(engine, calc, h)
    if n >= cap:
        if cap <= 0:
            return h, cap, options, n, "%s recovery is off (max_retries 0 in recovery_config.yaml)" % cls
        return h, cap, options, n, ("%s was already recovered %d time(s) in this job's lineage (limit %d)"
                                    % (cls, n, cap))
    return h, cap, options, n, None


def _facts(backend, out: Path, inp: Path, cls: str):
    from mace.core.run import Outcome, RunFacts
    if out.is_file():
        try:
            f = backend.facts(out)
            return RunFacts(outcome=f.outcome, calc_kind=f.calc_kind, error_class=cls, energy_ev=f.energy_ev,
                            final_structure=f.final_structure, scf_cycles=f.scf_cycles, raw=f.raw)
        except (ValueError, OSError):
            pass
    kind = backend.calc_kind_of_input(inp, inp.read_text(errors='replace')) if inp.is_file() else None
    return RunFacts(outcome=Outcome.STOPPED, calc_kind=kind, error_class=cls)


def run_handler(engine, calc: Dict, work: Path, inp: Path, handler, attempt: int, options):
    from mace.core.run import RunHandle
    backend = codes.get(calc['code'])
    out = Path(backend.output_for(inp))
    run = RunHandle(material_id=calc.get('material_id') or 'unknown', code=calc['code'], work_dir=str(work),
                    job_name=inp.stem, calc_id=calc.get('calc_id'))
    return handler(run, _facts(backend, out, inp, calc.get('error_type')), attempt, options=options)


def _remove(path: Path, work: Path) -> None:
    """The recorded run directory, then its now-empty ``<scratch>/<job>`` parent (and the ``.mace_scratch``
    fallback folders up to the run folder), each by its exact path."""
    work = work.resolve()
    real = path.resolve()
    if real == work or real in work.parents or not rt._RUN_DIR.match(real.name):
        print("  %s is not a run directory of this job: it is left alone" % path)
        return
    shutil.rmtree(real)
    d = real.parent
    while True:
        try:
            d.rmdir()
        except OSError:
            return
        d = d.parent
        # only the submit folder's .mace_scratch fallback folders go further up, never past the run folder
        if d == work or work not in d.parents or not any(q.name.startswith('.mace_scratch')
                                                          for q in (d, *d.parents) if work in q.parents):
            return


def _move_records(engine, calc: Dict, work: Path, job: str, n: int) -> None:
    """The parent's file records, output_file and input_file follow the files renamed ``.prev<n>``; the scratch
    record is renamed with them."""
    rec = rt.scratch_record(work, job)
    if rec.is_file():
        rec.rename(rec.with_name(rec.name + '.prev%d' % n))
    with engine.db._get_connection() as conn:
        for fid, path in conn.execute("SELECT file_id, file_path FROM files WHERE calc_id = ?",
                                      (calc['calc_id'],)).fetchall():
            moved = Path(path + '.prev%d' % n)
            if moved.is_file():
                conn.execute("UPDATE files SET file_path = ?, file_name = ? WHERE file_id = ?",
                             (str(moved), moved.name, fid))
        for col in ('input_file', 'output_file'):
            value = calc.get(col)
            if value and Path(value + '.prev%d' % n).is_file():
                conn.execute("UPDATE calculations SET %s = ? WHERE calc_id = ?" % col,
                             (value + '.prev%d' % n, calc['calc_id']))


def _manager(engine):
    from mace.queue.manager import EnhancedCrystalQueueManager
    with contextlib.redirect_stdout(io.StringIO()):
        m = EnhancedCrystalQueueManager(d12_dir=str(Path(str(engine.db.db_path)).parent), enable_tracking=True,
                                        organize_outputs=False, enable_error_recovery=False,
                                        db_path=str(engine.db.db_path))
    return m


def _register(mgr, calc: Dict, new_input: Path, handler, change) -> str:
    try:
        parent = json.loads(calc.get('settings_json') or '{}')
    except (TypeError, ValueError):
        parent = {}
    settings = {k: parent[k] for k in LINEAGE_KEYS if k in parent}
    settings.update({'is_recovery_attempt': True, 'parent_calc_id': calc['calc_id'],
                     'recovery_strategy': handler.name, 'recovery_class': calc.get('error_type'),
                     'recovery_timestamp': datetime.now().isoformat()})
    if isinstance(parent, dict) and parent.get('run_mode') == 'submitted':
        settings['run_mode'] = 'submitted'      # a recorded-only job's recovery stays recorded only (C3-819)
    return mgr.register_run(new_input, work_dir=calc.get('work_dir') or new_input.parent, status='pending',
                            settings=settings)


def _change_text(change: Dict[str, Any]) -> str:
    action = change.get('action', '')
    for key in ('mixing_beta', 'diagonalization', 'ibrav'):
        if key in change:
            a, b = change[key]
            return "%s %s -> %s" % (key, a, b)
    if action == 'frame_restart':
        return "restart from the frame of step %s" % change.get('timestep')
    return "a new %s from the last geometry" % (change.get('calculation') or 'run')


def prepare(engine, calc: Dict, create_record: bool = True, mgr=None) -> Optional[Dict]:
    """``ErrorRecoveryEngine.attempt_recovery`` for a code row: the same dict (``fixed_input_file``,
    ``fixed_job_script`` None, ``recovery_calc_id``) or None after one line saying why."""
    waiting = engine.unsubmitted_recovery(calc['calc_id'])
    if waiting is not None:
        print("  %s: already prepared as %s (not submitted yet)" % (calc['calc_id'], waiting['calc_id']))
        return {'fixed_input_file': Path(waiting['input_file']), 'fixed_job_script': None,
                'recovery_calc_id': waiting['calc_id'], 'already_prepared': True, 'change': {}}
    h, cap, options, n, stop = decide(engine, calc)
    if stop is not None:
        print("  %s: no automatic recovery: %s" % (calc['calc_id'], stop))
        return None
    inp = Path(calc['input_file'])
    work = Path(calc.get('work_dir') or inp.parent)
    result = run_handler(engine, calc, work, inp, h, n + 1, options)
    if result.stop is not None:
        print("  %s: no automatic recovery: %s" % (calc['calc_id'], result.stop))
        return None
    for path in result.remove:
        _remove(Path(path), work)
    if result.prev is not None:
        _move_records(engine, calc, work, inp.stem, result.prev)
    new_id = None
    if create_record:
        new_id = _register(mgr or _manager(engine), calc, Path(result.input), h, result.change)
        print("  %s: prepared %s (%s): %s" % (calc['calc_id'], Path(result.input).name, new_id,
                                              _change_text(result.change)))
    return {'fixed_input_file': Path(result.input), 'fixed_job_script': None, 'recovery_calc_id': new_id,
            'already_prepared': False, 'change': dict(result.change), 'handler': h.name}


def recover(mgr, calc: Dict, error_type: str, error_message: str, reuse_job_script: bool = False) -> bool:
    """The callback's recovery of a code row (``attempt_error_recovery``): one line per row."""
    label = _label(calc.get('code'))
    head = "  %s: %s run failed: %s" % (calc['calc_id'], label, error_message or error_type)
    if mgr.get_recovery_attempt_count(calc['calc_id']) >= mgr.max_recovery_attempts:
        print("%s; no automatic recovery: the lineage reached --max-recovery-attempts (%d)"
              % (head, mgr.max_recovery_attempts))
        return False
    queued = mgr._queued_job_count()
    if queued >= mgr.max_jobs - mgr.reserve_slots:
        print("%s; not recovered now: the queue is nearly full (%d/%d); `mace recover --db %s` retries it"
              % (head, queued, mgr.max_jobs, mgr.db_path))
        return False
    calc = dict(calc, error_type=error_type, error_message=error_message)
    engine = mgr.error_recovery_engine
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        got = engine.attempt_recovery(calc, create_record=False)
    if not got:
        lines = buf.getvalue().strip().splitlines()
        why = [l.split('no automatic recovery: ', 1)[1] for l in lines if 'no automatic recovery: ' in l]
        print("%s; no automatic recovery: %s" % (head, why[-1] if why else (lines[-1].strip() if lines else
                                                                           "the fix failed")))
        return False
    if not got.get('already_prepared'):
        mgr.increment_recovery_attempt_count(calc['calc_id'])
    return resubmit(mgr, calc, Path(got['fixed_input_file']), head, _change_text(got.get('change') or {}))


def resubmit(mgr, calc: Dict, new_input: Path, head: str, change: str) -> bool:
    engine = mgr.error_recovery_engine
    waiting = engine.unsubmitted_recovery(calc['calc_id']) if engine is not None else None
    if waiting is not None:
        row_id = waiting['calc_id']
    else:
        handler = (table(calc['code']) or {}).get(calc.get('error_type'))
        row_id = _register(mgr, calc, new_input, handler or rt.CodeHandler('', (), 0, '', None), {})
    said = "%s; recovered: %s" % (head, change) if change else head
    sh = new_input.with_suffix('.sh')
    if not sh.is_file():
        print("%s; no automatic recovery: no job script %s to resubmit" % (said, sh.name))
        return False
    from mace.submission import crystal, site
    try:
        site.load(dict(os.environ))
    except site.SiteConfigError as e:
        print("%s; not submitted: site settings invalid: %s" % (said, e))
        return False
    mgr._export_db_path(sh)
    cwd = os.getcwd()
    os.chdir(sh.parent)
    try:
        from mace.queue import trust
        with trust.acting_for(mgr.db_path):
            outcome = crystal._budget_sbatch(['sbatch', sh.name])   # _note_submission() inside
    finally:
        os.chdir(cwd)
    if getattr(outcome, 'held', False):
        print("%s; not submitted now: the queue budget has no slot for it (%s); `mace recover --db %s` "
              "submits it" % (said, outcome.message, mgr.db_path))
        return False
    if not getattr(outcome, 'submitted', False):
        print("%s; not submitted: %s" % (said, getattr(outcome, 'message', '') or 'sbatch failed'))
        return False
    job_id = outcome.job_id
    mgr.db.update_calculation_status(row_id, 'submitted', slurm_job_id=job_id)
    with mgr.db._get_connection() as conn:
        conn.execute("UPDATE calculations SET job_script = ? WHERE calc_id = ?", (str(sh), row_id))
    row = mgr.db.get_calculation(row_id) or {}
    if job_id and row.get('slurm_job_id') and str(row['slurm_job_id']) != str(job_id):
        with mgr.db._get_connection() as conn:
            conn.execute("UPDATE calculations SET slurm_job_id = ? WHERE calc_id = ?", (job_id, row_id))
    mgr.db.update_calculation_status(calc['calc_id'], 'resubmitted', error_type=None,
                                     error_message="Recovered and resubmitted")
    with mgr.db._get_connection() as conn:
        conn.execute("UPDATE calculations SET completion_type = 'recovery_attempt' WHERE calc_id = ?",
                     (calc['calc_id'],))
    print("%s; resubmitted as job %s (%s)" % (said, job_id, row_id))
    return True


# --- mace recover: the plan and the dry run ---------------------------------------------------------------------------

def plan(engine, calc: Dict) -> Dict[str, Any]:
    """``handler``, ``fix``, ``cap``, ``spent`` and ``stop`` of a code row for ``mace recover``'s table; a stop the
    handler itself gives (a single point out of time) is found by running it on copies (``preview``)."""
    h, cap, options, n, stop = decide(engine, calc)
    entry = {'handler': h.name if h else None, 'cap': cap, 'spent': n, 'stop': stop,
             # a cap reached is the retry limit (mace recover's state "limit"), not a class without recovery
             'capped': h is not None and n >= cap,
             'fix': h.fix.format(**dict(h.options, **options)) if h else None}
    waiting = engine.unsubmitted_recovery(calc['calc_id']) if h is not None and stop is None else None
    if waiting is not None:
        # the handler already ran (a held or failed submission, or --prepare-only): its input is submitted as is
        entry['fix'] = "submit %s, already prepared (%s)" % (Path(waiting['input_file']).name, waiting['calc_id'])
        entry['preview'] = {'ok': True, 'stop': None, 'changes': [], 'prepared': waiting['calc_id']}
    elif h is not None and stop is None:
        got = preview(engine, calc)
        entry['preview'] = got
        if got.get('stop'):
            entry['stop'] = got['stop']
    return entry


def preview(engine, calc: Dict) -> Dict[str, Any]:
    """The handler run on copies of ``<job>.*``, the sidecar and ``.<job>.scratch`` in a sandbox; the files it would
    write (with diffs) and the paths it would delete; nothing is touched."""
    import difflib
    h, cap, options, n, stop = decide(engine, calc)
    if stop is not None:
        return {'ok': False, 'stop': stop, 'changes': []}
    inp = Path(calc['input_file'])
    work = Path(calc.get('work_dir') or inp.parent)
    with tempfile.TemporaryDirectory(prefix='.mace-recover-preview-', dir=os.environ.get('TMPDIR') or None) as sb:
        sb = Path(sb)
        for p in sorted(work.iterdir()):
            if p.is_file() and (p.name.startswith(inp.stem + '.') or p.name == '.%s.scratch' % inp.stem):
                shutil.copy2(p, sb / p.name)
        before = {p.name: p.read_bytes() for p in sb.iterdir()}
        with contextlib.redirect_stdout(io.StringIO()):
            result = run_handler(engine, dict(calc, work_dir=str(sb)), sb, sb / inp.name, h, n + 1, options)
        if result.stop is not None:
            return {'ok': False, 'stop': result.stop, 'changes': []}
        changes = []
        for p in sorted(sb.iterdir()):
            if p.name in before and p.read_bytes() == before[p.name]:
                continue
            src = work / (p.name.rsplit('.prev', 1)[0] if '.prev' in p.name else p.name)
            if p.name not in before and '.prev' in p.name:
                # a file of the run folder is renamed; one only the killed run's directory holds is copied from it
                note = ("(%s renamed: the attempt's file is kept)\n" % src.name if src.name in before
                        else "(the killed run's %s, kept from its run directory)\n" % src.name)
                changes.append({'path': str(work / p.name), 'kind': 'new', 'from': str(src), 'diff': note})
                continue
            if p.name.endswith('.mace.json'):
                # one line of JSON: the change is the recovery record the run carries, not a readable diff
                changes.append({'path': str(work / p.name), 'kind': 'modified', 'from': str(src),
                                'diff': "(this attempt is added to the run's recovery record)\n"})
                continue
            old = src.read_text(errors='ignore').splitlines(keepends=True) if src.is_file() else []
            diff = ''.join(difflib.unified_diff(old, p.read_text(errors='ignore').splitlines(keepends=True),
                                                fromfile=str(src), tofile=str(work / p.name)))
            changes.append({'path': str(work / p.name), 'kind': 'modified' if src.is_file() else 'new',
                            'from': str(src), 'diff': diff})
        for path in result.remove:
            changes.append({'path': str(path), 'kind': 'deleted', 'diff': ''})
        return {'ok': True, 'stop': None, 'changes': changes, 'change': dict(result.change)}
