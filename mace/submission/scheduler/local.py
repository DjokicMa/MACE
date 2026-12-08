"""MACE's local job queue: the ``none`` scheduler backend (decision 52).

With no job manager, jobs run on this machine under a core limit
(``[scheduler.none] cores``; default half the machine's cores, never all of
them), one after another or a few at once, each through its own generated job
script, and the completion step a SLURM job runs at its end (``manager.py
--callback-mode completion``) runs after each one, so ``mace submit`` and
``mace workflow`` advance workflows on a laptop or workstation. ``mace run``
stays the run-now command.

The queue is one JSON file, ``<folder>/queue.json``, read and written under an
``fcntl`` lock (``<folder>/queue.lock``). ``<folder>`` is
``MACE_LOCAL_QUEUE_DIR`` (a test or environment override, not a site key),
else ``local-<host>`` in MACE's per-user queue state folder
(``mace.queue.budget.state_dir``'s rule: ``MACE_QUEUE_STATE_DIR``, else
``$XDG_CACHE_HOME/mace/queue``, else ``~/.cache/mace/queue``; one queue per
host, since a cluster shares the home folder and a process id means something
only on its own host), mode 0700. Each entry is
``{id, name, script, cwd, cores_asked, cores, state, reason, submitted,
started, ended, rc, pid, pid_start, array_job, array_task, throttle, out, err,
note}`` (``pid_start``: the job process's start time, ``proc_start``; a pid
alone may name another program after a reboot):
ids count up from 1 per queue file and ``submit`` prints ``Submitted batch job
<id>``, as sbatch does; the states are SLURM's words (``PENDING``,
``RUNNING``, ``COMPLETED``, ``FAILED``, ``CANCELLED``). A held entry
(``sbatch --hold``) is ``PENDING`` with reason ``JobHeldUser`` until
released. A script whose leading ``#SBATCH`` block (or command line) asks for
``--array=<spec>[%k]`` becomes one entry per task, ``<A>_<T>``, at most ``k``
of them running at once. Ended entries stay at least ``[scheduler.none]
keep_days`` days (default seven: the GUI's recent jobs, the completion step's
state reads) and the next submit prunes older ones, keeping a compact record of
each (``pruned``: id -> folder, the newest 10,000). A submit also writes the
submitter's environment (without SLURM's own variables) beside the run copies,
``<folder>/run/<id>.env`` (mode 0600), so each job runs with its own
submitter's environment, as sbatch's ``--export=ALL``; it is removed when the
job ends or is canceled.

A runner process (``python local.py run``), started by a submit or release
when none is alive, starts the oldest pending jobs while the granted cores
fit, writes each job's run copy (the script's first line, the compatibility
block of ``compat.py`` with this queue's values, then the script's other lines
unchanged: its ``#SBATCH`` lines are comments here) to ``<folder>/run/``,
runs it in the job folder with its output at the script's ``#SBATCH -o``/``-e``
path (else ``<job>-<id>.o``), records the exit code and state, runs the
completion step, and exits when nothing is left to run. It reads the core limit
at every look at the queue, so a changed ``[scheduler.none] cores`` reaches the
next job at once. Cancel signals a running job only while its process is still
that job (``_job_alive``), and a RUNNING entry whose job ended while no runner
watched it is read as FAILED. The user's script is never edited. ``sbatch`` on a
job's ``PATH`` is a shim that queues here.

Command line (the backend's argv lists): ``python local.py
{submit,list,acct,state,cancel,release,run}``. ``MACE_LOCAL_QUEUE_MANAGER``
replaces the completion step's ``manager.py`` (tests). Stdlib only at module
level; ``mace`` imports are function-local.
"""
from __future__ import annotations

import contextlib
import json
import os
import shlex
import signal
import socket
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

if __name__ == "__main__":       # run as a script (the backend's argv): the install's package first, not this folder
    sys.path[0] = str(Path(__file__).resolve().parents[3])

QUEUE_FILE = "queue.json"
LOCK_FILE = "queue.lock"
LIVE = ("PENDING", "RUNNING")
ENDED = ("COMPLETED", "FAILED", "CANCELLED")
HELD = "JobHeldUser"
KEEP_DAYS = 7
TICK_S = 0.5                     # how often the runner looks at its jobs and the queue file
KILL_AFTER_S = 10                # a canceled job still running after this gets SIGKILL
STALE_NOTE = "ended while no runner watched it (exit code unknown)"
COMPLETION_ARGS = ("--max-jobs", "950", "--reserve", "50", "--max-submit", "10", "--callback-mode", "completion",
                   "--max-recovery-attempts", "3")       # prelude.sh's CALLBACK line
# the exports of a job script that tell its completion step which database recorded it (prelude.sh, engine.py)
SCRIPT_EXPORTS = ("MACE_WORKFLOW_ID", "MACE_CONTEXT_DIR", "MACE_ISOLATION_MODE", "MACE_DB_PATH")
# a job's own completion step (its script's CALLBACK line, manager.py --callback-mode completion) creates the file
# this variable names when it starts, so the runner does not run a second one after the job (F456-37)
OWN_COMPLETION_ENV = "MACE_LOCAL_QUEUE_OWN_COMPLETION"
SBATCH_FLAGS = ("--hold", "-H", "--parsable")
SBATCH_VALUES = ("--array", "-a", "--job-name", "-J")


class QueueError(RuntimeError):
    """A request the local queue refuses; the message says why."""


# ------------------------------------------------------------------ the folder
def queue_dir(env: Optional[Dict[str, str]] = None) -> Path:
    """The queue folder for ``env`` (nothing is created)."""
    env = os.environ if env is None else env
    if env.get("MACE_LOCAL_QUEUE_DIR"):
        return Path(env["MACE_LOCAL_QUEUE_DIR"])
    if env.get("MACE_QUEUE_STATE_DIR"):
        base = Path(env["MACE_QUEUE_STATE_DIR"])
    else:
        base = Path(env.get("XDG_CACHE_HOME") or os.path.join(env.get("HOME") or str(Path.home()), ".cache")) \
            / "mace" / "queue"
    return base / f"local-{socket.gethostname()}"


def usable(env: Optional[Dict[str, str]] = None) -> bool:
    """True when the queue folder is a writable folder, or does not exist and
    its nearest existing parent is a writable folder. Creates nothing."""
    try:
        d = queue_dir(env).absolute()
        probe = d
        while not os.path.lexists(probe):
            if probe.parent == probe:
                return False
            probe = probe.parent
        return probe.is_dir() and os.access(probe, os.W_OK | os.X_OK)
    except Exception:  # boundary: an unreadable HOME or folder means the queue is not usable here, never a raise
        return False


def _ensure_dir(d: Path) -> None:
    d.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(d, 0o700)
    except OSError:
        pass


@contextlib.contextmanager
def _locked(d: Path):
    """The queue file under its lock: yields the queue (a dict) and writes it back."""
    import fcntl
    _ensure_dir(d)
    with open(d / LOCK_FILE, "a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            q = _read(d)
            before = json.dumps(q, sort_keys=True)
            yield q
            if json.dumps(q, sort_keys=True) != before or not (d / QUEUE_FILE).is_file():
                _write(d, q)
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def _read(d: Path) -> Dict[str, Any]:
    try:
        q = json.loads((d / QUEUE_FILE).read_text() or "{}")
    except (OSError, ValueError):
        q = {}
    if not isinstance(q, dict):
        q = {}
    q.setdefault("version", 1)
    q.setdefault("next_id", 1)
    q.setdefault("runner", None)
    q.setdefault("jobs", [])
    return q


def _write(d: Path, q: Dict[str, Any]) -> None:
    tmp = d / f".{QUEUE_FILE}.{os.getpid()}.tmp"
    tmp.write_text(json.dumps(q, indent=1) + "\n")
    os.replace(tmp, d / QUEUE_FILE)


def read_queue(env: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
    """The queue as it is now (no lock: a reader's snapshot)."""
    d = queue_dir(env)
    return _read(d) if d.is_dir() else _read(Path(os.devnull))


def _now() -> str:
    return datetime.now().isoformat(timespec="milliseconds")


def _when(text: Optional[str]) -> Optional[datetime]:
    try:
        return datetime.fromisoformat(text) if text else None
    except ValueError:
        return None


# ------------------------------------------------------------------ the core limit
def machine_cores() -> int:
    from mace.submission.local_run import available_cores
    return max(1, int(available_cores()))


def default_cores() -> int:
    """Half this machine's cores, at least 1 (decision 52: never all of them)."""
    return max(1, machine_cores() // 2)


def configured_cores(site=None) -> int:
    """``[scheduler.none] cores`` of ``site`` (a ``mace.submission.site.Site``), else the default."""
    v = getattr(site, "scheduler_none_cores", None)
    return int(v) if v else default_cores()


def core_limit(site=None) -> Tuple[int, str]:
    """(the cores the queue grants at once here, a note when that is below the setting): the
    setting, at most this machine's cores less one, never below 1."""
    want, have = configured_cores(site), machine_cores()
    limit = max(1, min(want, have - 1))
    note = "" if limit == want else \
        f"[scheduler.none] cores = {want}, this machine has {have}: at most {limit} at once here"
    return limit, note


def keep_days(site=None) -> int:
    """``[scheduler.none] keep_days`` of ``site``: the days an ended entry stays in the queue (default 7)."""
    v = getattr(site, "scheduler_none_keep_days", None)
    return int(v) if v else KEEP_DAYS


def in_use(env: Optional[Dict[str, str]] = None) -> bool:
    """The site's scheduler backend here is this queue (``none``)."""
    from mace.submission import scheduler
    try:
        return scheduler.for_site(env=os.environ if env is None else env).name == "none"
    except scheduler.SchedulerUnavailable:
        return False


def queued_line(job_id: Any, env: Optional[Dict[str, str]] = None) -> str:
    """The line after "Submitted successfully (job N)" when the site's backend is this queue: where the job
    runs and at most how many cores at once, and the cores it runs on when its script asks for more; ""
    under any other backend, or for an id the queue does not hold."""
    env = os.environ if env is None else env
    if not in_use(env):
        return ""
    e = next((x for x in read_queue(env)["jobs"] if x["id"] == str(job_id).strip()), None)
    if e is None:
        return ""
    limit, _ = core_limit(_site(env))
    text = f"Queued on this machine (MACE's local queue, at most {limit} core{'' if limit == 1 else 's'} at once)"
    asked = int(e.get("cores_asked") or 1)
    if asked > limit:
        text += f"; it asked for {asked} cores and runs on {limit}"
    return text


def _site(env):
    from mace.submission import site as site_mod
    try:
        return site_mod.load(env)
    except site_mod.SiteConfigError:
        return site_mod.Site()


# ------------------------------------------------------------------ job scripts
def _directives(text: str) -> List[Tuple[str, Optional[str]]]:
    from mace.submission.job_array import parse_directive, sbatch_directives
    out: List[Tuple[str, Optional[str]]] = []
    for line in sbatch_directives(text):
        out += parse_directive(line)
    return out


def _value(pairs, name: str) -> Optional[str]:
    hit = None
    for n, v in pairs:
        if n == name:
            hit = v
    return hit


def _positive(text: Optional[str], default: int = 1) -> int:
    try:
        n = int(str(text).strip())
    except (TypeError, ValueError):
        return default
    return n if n >= 1 else default


def array_tasks(spec: str) -> Tuple[List[int], Optional[int]]:
    """``0-3%2`` -> ([0, 1, 2, 3], 2); also ``1,4-6`` and ``0-10:5``. Raises QueueError."""
    text = (spec or "").strip()
    body, _, throttle = text.partition("%")
    tasks: List[int] = []
    try:
        for part in body.split(","):
            part = part.strip()
            rng, _, step = part.partition(":")
            lo, dash, hi = rng.partition("-")
            a = int(lo)
            b = int(hi) if dash else a
            s = int(step) if step else 1
            if a < 0 or b < a or s < 1:
                raise ValueError
            tasks += list(range(a, b + 1, s))
        k = int(throttle) if throttle else None
        if k is not None and k < 1:
            raise ValueError
    except ValueError:
        raise QueueError(f"--array={spec}: not a task list MACE's local queue reads (e.g. 0-3 or 0-7%2)") from None
    if not tasks:
        raise QueueError(f"--array={spec}: no tasks")
    return sorted(set(tasks)), k


def _output_path(pattern: Optional[str], e: Dict[str, Any], default: str) -> str:
    """An #SBATCH -o/-e path with SLURM's %j %J %A %a %x %u %% filled in, relative to the job folder."""
    if not pattern:
        pattern = default
    rep = {"j": e["id"], "J": e["id"], "A": e.get("array_job") or e["id"], "a": e.get("array_task") or "",
           "x": e["name"], "u": os.environ.get("USER", ""), "%": "%"}
    out, i = [], 0
    while i < len(pattern):
        ch = pattern[i]
        if ch == "%" and i + 1 < len(pattern) and pattern[i + 1] in rep:
            out.append(rep[pattern[i + 1]])
            i += 2
            continue
        out.append(ch)
        i += 1
    p = Path("".join(out))
    return str(p if p.is_absolute() else Path(e["cwd"]) / p)


def _parse_argv(argv: Sequence[str]) -> Tuple[Dict[str, Any], str]:
    """sbatch's command line as the local queue reads it -> (options, script)."""
    args = list(argv)
    if args and Path(args[0]).name == "sbatch":
        args = args[1:]
    opts: Dict[str, Any] = {"hold": False, "parsable": False, "array": None, "name": None}
    script = None
    i = 0
    while i < len(args):
        a = args[i]
        i += 1
        name, eq, val = a.partition("=")
        if a in ("--hold", "-H"):
            opts["hold"] = True
        elif a == "--parsable":
            opts["parsable"] = True
        elif name in SBATCH_VALUES:
            if not eq:
                if i >= len(args):
                    raise QueueError(f"sbatch {a}: no value")
                val = args[i]
                i += 1
            opts["array" if name in ("--array", "-a") else "name"] = val
        elif a.startswith("-"):
            raise QueueError(f"MACE's local queue does not take sbatch's {name} (it takes --hold, --array, "
                             "--job-name and --parsable)")
        else:
            script = a
            if i < len(args):
                raise QueueError("MACE's local queue passes no arguments to a job script")
    if not script:
        raise QueueError("sbatch: no job script given")
    return opts, script


# ------------------------------------------------------------------ submit
def submit(argv: Sequence[str], cwd: str, env: Optional[Dict[str, str]] = None) -> Tuple[int, str, str]:
    """Queue the job script of ``argv`` (sbatch and its arguments) from ``cwd``.
    -> (exit code, stdout, stderr), as sbatch prints them."""
    env = dict(os.environ if env is None else env)
    try:
        opts, script = _parse_argv(argv)
        path = Path(script)
        if not path.is_absolute():
            path = Path(cwd) / path
        path = path.resolve()
        try:
            text = path.read_text(errors="replace")
        except OSError as exc:
            raise QueueError(f"sbatch: cannot read {script}: {exc.strerror or exc}") from None
        pairs = _directives(text)
        spec = opts["array"] or _value(pairs, "--array")
        tasks, throttle = array_tasks(spec) if spec else (None, None)
        name = opts["name"] or _value(pairs, "--job-name") or path.stem
        asked = _positive(_value(pairs, "--ntasks")) * _positive(_value(pairs, "--cpus-per-task"))
        workdir = str(Path(cwd).resolve())
        d = queue_dir(env)
        days = keep_days(_site(env))
        with _locked(d) as q:
            _prune(q, days)
            n = int(q["next_id"])
            q["next_id"] = n + 1
            base = {"name": name, "script": str(path), "cwd": workdir, "cores_asked": asked, "cores": None,
                    "state": "PENDING", "reason": HELD if opts["hold"] else "", "submitted": _now(),
                    "started": None, "ended": None, "rc": None, "pid": None, "array_job": "", "array_task": "",
                    "throttle": throttle, "out": "", "err": "", "note": "", "host": socket.gethostname()}
            new = []
            for t in (tasks if tasks is not None else [None]):
                e = dict(base, id=str(n) if t is None else f"{n}_{t}")
                if t is not None:
                    e["array_job"], e["array_task"] = str(n), str(t)
                stem = f"{name}-%A_%a.o" if t is not None else f"{name}-%j.o"
                e["out"] = _output_path(_value(pairs, "--output"), e, stem)
                errp = _value(pairs, "--error")
                e["err"] = _output_path(errp, e, stem) if errp else ""
                new.append(e)
            for e in new:
                _write_env(d, e["id"], _clean_env(env))
            q["jobs"].extend(new)
            if not opts["hold"]:
                _ensure_runner(d, q, env)
    except QueueError as exc:
        return 1, "", f"sbatch: error: {exc}\n"
    return 0, (f"{n}\n" if opts["parsable"] else f"Submitted batch job {n}\n"), ""


def _env_file(d: Path, jid: str) -> Path:
    return d / "run" / f"{jid}.env"


def _write_env(d: Path, jid: str, env: Dict[str, str]) -> None:
    """The submitter's environment of job ``jid``, readable by this user only (it may hold tokens)."""
    f = _env_file(d, jid)
    f.parent.mkdir(exist_ok=True)
    fd = os.open(str(f), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as fh:
        json.dump(env, fh)
    os.chmod(f, 0o600)


def _read_env(d: Path, jid: str) -> Optional[Dict[str, str]]:
    try:
        env = json.loads(_env_file(d, jid).read_text())
    except (OSError, ValueError):
        return None
    return {str(k): str(v) for k, v in env.items()} if isinstance(env, dict) else None


def _own_completion_file(d: Path, jid: str) -> Path:
    return d / "run" / f"{jid}.completion"


def _drop_own_completion(d: Path, jid: str) -> bool:
    """Remove job ``jid``'s own-completion file: True when its completion step had started (OWN_COMPLETION_ENV)."""
    try:
        _own_completion_file(d, jid).unlink()
        return True
    except OSError:
        return False


def own_completion_started(env: Optional[Dict[str, str]] = None) -> None:
    """Inside a local-queue job, its completion step says it has started (manager.py; OWN_COMPLETION_ENV)."""
    f = (os.environ if env is None else env).get(OWN_COMPLETION_ENV)
    if f:
        try:
            Path(f).touch()
        except OSError:
            pass


def _drop_env(d: Path, jid: str) -> None:
    try:
        _env_file(d, jid).unlink()
    except OSError:
        pass


PRUNED_KEEP = 10000             # the compact records of pruned entries the queue keeps (id -> folder), newest


def _prune(q: Dict[str, Any], days: int = KEEP_DAYS) -> None:
    """Drop the entries ended more than ``days`` ago; each leaves a compact record, ``q["pruned"][id] = cwd``
    (at most PRUNED_KEEP, the newest), so the queue's own record of a job (that id, in that folder) outlives
    ``keep_days``: a workflow cancel still tells the queue's old jobs from another scheduler's."""
    cut = datetime.now() - timedelta(days=days)
    keep = []
    pruned = q.setdefault("pruned", {})
    for e in q["jobs"]:
        ended = _when(e.get("ended"))
        if e.get("state") in ENDED and ended is not None and ended < cut:
            pruned.pop(str(e["id"]), None)
            pruned[str(e["id"])] = e.get("cwd") or ""
            continue
        keep.append(e)
    q["jobs"] = keep
    if len(pruned) > PRUNED_KEEP:
        q["pruned"] = dict(list(pruned.items())[-PRUNED_KEEP:])


def _matches(e: Dict[str, Any], ids: Iterable[str]) -> bool:
    """``A`` names every task of array A (and job A), ``A_T`` one task."""
    want = {str(i).strip() for i in ids}
    return e["id"] in want or (e.get("array_job") and e["array_job"] in want)


# ------------------------------------------------------------------ status, cancel, release
def _elapsed(e: Dict[str, Any]) -> str:
    a, b = _when(e.get("started")), _when(e.get("ended")) or datetime.now()
    if a is None:
        return "0:00"
    s = max(0, int((b - a).total_seconds()))
    h, rest = divmod(s, 3600)
    m, s = divmod(rest, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def _row(e: Dict[str, Any]) -> Dict[str, str]:
    """An entry in mace.cluster.reader's own-jobs row shape (SQUEUE_FIELDS keys)."""
    reason = e.get("reason") or ("None" if e["state"] == "RUNNING" else
                                 ("Resources" if e["state"] == "PENDING" else ""))
    return {"id": e["id"], "state": e["state"], "reason": reason, "start": e.get("started") or "",
            "time_left": "", "time_limit": "", "elapsed": _elapsed(e), "nodes": "1",
            "cpus": str(e.get("cores") or e.get("cores_asked") or 1), "partition": "", "account": "",
            "nodelist": e.get("host") or socket.gethostname(), "workdir": e.get("cwd") or "",
            "array_job": e.get("array_job") or "", "array_task": e.get("array_task") or "",
            "name": e.get("name") or ""}


def _acct(e: Dict[str, Any]) -> Dict[str, str]:
    """An entry in mace.cluster.reader.parse_sacct's record shape (SACCT_FIELDS keys)."""
    rc = e.get("rc")
    return {"JobID": e["id"], "JobName": e.get("name") or "", "State": e["state"], "Elapsed": _elapsed(e),
            "Timelimit": "", "NCPUS": str(e.get("cores") or e.get("cores_asked") or 1), "ReqMem": "",
            "MaxRSS": "", "TotalCPU": "", "AllocTRES": "", "NodeList": e.get("host") or "",
            "ExitCode": "" if rc is None else f"{int(rc) if int(rc) >= 0 else 0}:{-int(rc) if int(rc) < 0 else 0}",
            "Start": e.get("started") or "", "End": e.get("ended") or "", "WorkDir": e.get("cwd") or "",
            "NTasks": "", "AveCPU": "", "NNodes": "1"}


def _viewed(env=None) -> List[Dict[str, Any]]:
    """The entries as the queue reads give them (``_view``)."""
    d, q = queue_dir(env), read_queue(env)
    watched = _runner_alive(q)
    return [_view(e, d, watched) for e in q["jobs"]]


def list_rows(env=None, everything: bool = False, ids: Sequence[str] = ()) -> List[Dict[str, str]]:
    """The own-jobs rows: live entries (every entry with ``everything``), and an entry whose job ended while
    no runner watched it as FAILED, until the next runner records it."""
    d, q = queue_dir(env), read_queue(env)
    watched = _runner_alive(q)
    return [_row(_view(e, d, watched)) for e in q["jobs"]
            if (everything or e["state"] in LIVE) and (not ids or _matches(e, ids))]


def parse_rows(text: str) -> List[Dict[str, Any]]:
    """The rows ``list`` prints (one JSON object per line)."""
    out = []
    for line in (text or "").splitlines():
        line = line.strip()
        if line.startswith("{"):
            try:
                out.append(json.loads(line))
            except ValueError:
                continue
    return out


def parse_acct(text: str) -> Dict[str, Dict[str, Any]]:
    return {r["JobID"]: r for r in parse_rows(text) if "JobID" in r}


def proc_start(pid: Optional[int]) -> Optional[str]:
    """The start time of process ``pid`` (``/proc/<pid>/stat`` field 22, clock ticks since boot), or None where
    /proc does not give it. A pid and its start time name one process: a reused pid has another start time."""
    try:
        return Path(f"/proc/{int(pid)}/stat").read_text().rsplit(")", 1)[1].split()[19]
    except (OSError, IndexError, TypeError, ValueError):
        return None


def _cmdline(pid: int) -> Optional[str]:
    """The command line of process ``pid`` (/proc, else ``ps``), or None when neither tells."""
    try:
        return Path(f"/proc/{int(pid)}/cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
    except OSError:
        pass
    try:
        r = subprocess.run(["ps", "-o", "args=", "-p", str(int(pid))], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout if r.returncode == 0 else None


def _alive(pid: Optional[int], marker: str = "", start: Optional[str] = None) -> bool:
    """A live process with this pid (a zombie, or another program on a reused pid, is not): with ``start``, the
    process must have that start time (``proc_start``); where /proc gives none, or without ``start``, a
    ``marker`` must be in its command line."""
    if not pid:
        return False
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass        # it exists (another user's): whether it is still this job is the start time's or marker's to say
    except (OSError, ValueError):
        return False
    try:
        stat = Path(f"/proc/{int(pid)}/stat").read_text()
        if stat.rsplit(")", 1)[-1].split()[0] == "Z":
            return False
    except (OSError, IndexError):
        pass
    if start:
        now = proc_start(pid)
        if now is not None:
            return now == str(start)
    if marker:
        line = _cmdline(int(pid))
        return line is None or marker in line
    return True


def _run_copy(d: Path, jid: str) -> Path:
    return d / "run" / f"{jid}.sh"


def _job_alive(e: Dict[str, Any], d: Path) -> bool:
    """The process of a RUNNING entry is still this job: its pid with the start time recorded when it was
    launched (it keeps both through an exec), else its run copy's path in the command line."""
    return _alive(e.get("pid"), str(_run_copy(d.resolve(), e["id"])), e.get("pid_start"))


def _runner_alive(q: Dict[str, Any]) -> bool:
    r = q.get("runner") or {}
    return r.get("host") == socket.gethostname() and _alive(r.get("pid"), RUNNER_MARK, r.get("pid_start"))


def _view(e: Dict[str, Any], d: Path, watched: bool) -> Dict[str, Any]:
    """An entry as the queue reads give it: a RUNNING entry whose job is gone while no runner watches it
    (a reboot, a killed runner) is FAILED with the runner's own note, as the next runner records it."""
    if e["state"] == "RUNNING" and not watched and not _job_alive(e, d):
        return dict(e, state="FAILED", reason=STALE_NOTE)
    return e


def _signal_group(pid: Optional[int], sig) -> None:
    if not pid:
        return
    try:
        os.killpg(int(pid), sig)
    except (OSError, ValueError):
        try:
            os.kill(int(pid), sig)
        except (OSError, ValueError):
            pass


def cancel(ids: Sequence[str], env=None) -> Tuple[int, str, str]:
    """Cancel queued or running jobs (``A`` cancels every task of array A)."""
    d = queue_dir(env)
    if not ids:
        return 1, "", "cancel: no job id given\n"
    errs, done = [], []
    with _locked(d) as q:
        for jid in ids:
            hits = [e for e in q["jobs"] if _matches(e, [jid])]
            if not hits:
                errs.append(f"cancel: error: {jid} is not a job of this machine's local queue")
                continue
            for e in hits:
                if e["state"] in ENDED:
                    continue
                if e["state"] == "RUNNING" and _job_alive(e, d):
                    # only this job's own process (its pid and start time): a pid the system gave to
                    # another program since (a reboot, a killed runner) is never signaled
                    _signal_group(e.get("pid"), signal.SIGTERM)
                else:
                    _drop_env(d, e["id"])    # never started, or gone: no runner closes it
                e["state"], e["ended"], e["reason"] = "CANCELLED", _now(), ""
                done.append(e["id"])
    return (1 if errs else 0), "".join(f"Canceled {i}\n" for i in done), "".join(m + "\n" for m in errs)


def release(ids: Sequence[str], env=None) -> Tuple[int, str, str]:
    """Release held jobs (``A`` releases every held task of array A)."""
    d = queue_dir(env)
    if not ids:
        return 1, "", "release: no job id given\n"
    errs, done = [], []
    with _locked(d) as q:
        for jid in ids:
            hits = [e for e in q["jobs"] if _matches(e, [jid]) and e["state"] == "PENDING" and e["reason"] == HELD]
            if not hits:
                errs.append(f"release: error: {jid} is not a held job of this machine's local queue")
                continue
            for e in hits:
                e["reason"] = ""
                done.append(e["id"])
        if done:
            _ensure_runner(d, q, dict(os.environ if env is None else env))
    return (1 if errs else 0), "".join(f"Released {i}\n" for i in done), "".join(m + "\n" for m in errs)


def state(job_id: str, env=None) -> str:
    """``<STATE> <end>`` of a job (``<STATE>`` alone while it has not ended), or "" when unknown."""
    for e in _viewed(env):
        if e["id"] == str(job_id).strip():
            return f"{e['state']} {e['ended']}" if e.get("ended") else e["state"]
    return ""


# ------------------------------------------------------------------ the runner
RUNNER_MARK = "scheduler/local.py"


def _ensure_runner(d: Path, q: Dict[str, Any], env: Dict[str, str]) -> None:
    """Start a runner (under the lock) when none is alive and a job can start."""
    r = q.get("runner") or {}
    if r.get("host") == socket.gethostname() and _alive(r.get("pid"), RUNNER_MARK, r.get("pid_start")):
        return
    if not any(e["state"] == "PENDING" and e["reason"] != HELD for e in q["jobs"]):
        return
    renv = _pinned(_clean_env(env))
    renv["MACE_LOCAL_QUEUE_DIR"] = str(d.resolve())
    log = open(d / "runner.log", "a")
    try:
        p = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "run"], cwd=str(d), env=renv,
                             stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    finally:
        log.close()
    q["runner"] = {"pid": p.pid, "host": socket.gethostname(), "started": _now(), "pid_start": proc_start(p.pid)}


def _clean_env(env: Dict[str, str]) -> Dict[str, str]:
    """The environment of a job: the submitter's without SLURM's own variables (the block sets them) and without
    the submitting job's own-completion file (a job's callback that queues the next step)."""
    return {k: v for k, v in env.items() if not k.startswith("SLURM_") and k != OWN_COMPLETION_ENV}


def _pinned(env: Dict[str, str]) -> Dict[str, str]:
    """``env`` with MACE_HOME and the front of PYTHONPATH at this install (the runner and every job it
    starts run this install's MACE, whatever the submitter's shell had)."""
    try:
        from mace.utils.install_home import pin_install_home
        pin_install_home(env)
    except ImportError:
        pass
    return env


def _shim(d: Path) -> Path:
    """``<folder>/bin/sbatch``: queues here (so a job or generator that runs sbatch itself queues locally).
    The folder holds sbatch only, so SLURM stays unavailable inside a job and ``auto`` stays ``none``."""
    b = d / "bin"
    b.mkdir(exist_ok=True)
    f = b / "sbatch"
    text = (f"#!/bin/sh\nexec {shlex.quote(sys.executable)} {shlex.quote(str(Path(__file__).resolve()))} "
            f"submit \"$@\"\n")
    if not f.is_file() or f.read_text() != text:
        f.write_text(text)
        f.chmod(0o755)
    return b


def _job_env(d: Path, base: Dict[str, str]) -> Dict[str, str]:
    env = _clean_env(base)
    env["MACE_LOCAL_QUEUE_DIR"] = str(d.resolve())
    env["PATH"] = str(_shim(d)) + os.pathsep + env.get("PATH", os.defpath)
    return env


def _k3_values(e: Dict[str, Any]) -> Dict[str, str]:
    """The compatibility block's values for an entry (CODES K3; literals)."""
    v = {"SLURM_SUBMIT_DIR": e["cwd"], "SLURM_JOB_ID": e["id"], "SLURM_NTASKS": str(e["cores"]),
         "SLURM_CPUS_PER_TASK": "1", "SLURM_JOB_NAME": e["name"]}
    if e.get("array_job"):
        v["SLURM_ARRAY_JOB_ID"] = e["array_job"]
        v["SLURM_ARRAY_TASK_ID"] = e["array_task"]
    return v


def run_copy_text(script_text: str, values: Dict[str, str]) -> str:
    """The run copy: the script's first line (its interpreter), the block, then the other lines unchanged."""
    from mace.submission.scheduler import compat
    lines = script_text.splitlines(keepends=True)
    if lines and lines[0].startswith("#!"):
        first, rest = lines[0], lines[1:]
    else:
        first, rest = "#!/bin/bash\n", lines
    if not first.endswith("\n"):
        first += "\n"
    blk = compat.block({k: shlex.quote(str(v)) for k, v in values.items()}, guard=None,
                       cd=shlex.quote(values["SLURM_SUBMIT_DIR"]))
    return first + "".join(line + "\n" for line in blk) + "".join(rest)


def _interpreter(first_line: str, path: Path) -> List[str]:
    """argv for a script as the kernel runs its #! line (works on a noexec folder too)."""
    if first_line.startswith("#!"):
        parts = first_line[2:].strip().split(None, 1)
        if parts:
            return [parts[0]] + ([parts[1]] if len(parts) > 1 else []) + [str(path)]
    return ["/bin/bash", str(path)]


class _Runner:
    def __init__(self, d: Path):
        self.d = d
        self.env = dict(os.environ)
        self.procs: Dict[str, subprocess.Popen] = {}
        self.files: Dict[str, List[Any]] = {}
        self.envs: Dict[str, Dict[str, str]] = {}      # each started job's own submitter's environment
        self.limit, self.limit_note = None, ""
        self._read_limit()

    def _read_limit(self) -> None:
        """``[scheduler.none] cores`` as it is now (one site read per look at the queue, so a mace site set
        reaches the next job at once); a site file that cannot be read keeps the limit in force."""
        from mace.submission import site as site_mod
        try:
            s = site_mod.load(self.env)
        except site_mod.SiteConfigError:
            if self.limit is not None:
                return
            s = site_mod.Site()
        self.limit, self.limit_note = core_limit(s)

    def _start(self, e: Dict[str, Any], grant: int) -> None:
        e["cores"] = grant
        notes = []
        if grant < int(e.get("cores_asked") or 1):
            notes.append(f"asked for {e['cores_asked']} cores, runs on {grant} (the local queue's limit)")
        if self.limit_note:
            notes.append(self.limit_note)
        e["note"] = "; ".join(notes)
        saved = _read_env(self.d, e["id"])
        own = self.envs[e["id"]] = _pinned(saved) if saved is not None else self.env
        try:
            text = Path(e["script"]).read_text(errors="replace")
            run = self.d / "run" / f"{e['id']}.sh"
            run.parent.mkdir(exist_ok=True)
            run.write_text(run_copy_text(text, _k3_values(e)))
            run.chmod(0o700)
            Path(e["out"]).parent.mkdir(parents=True, exist_ok=True)
            out = open(e["out"], "w")
            err = open(e["err"], "w") if e.get("err") and e["err"] != e["out"] else None
            first = text.splitlines()[0] if text else ""
            jenv = _job_env(self.d, own)
            jenv[OWN_COMPLETION_ENV] = str(_own_completion_file(self.d, e["id"]))
            _drop_own_completion(self.d, e["id"])
            p = subprocess.Popen(_interpreter(first, run), cwd=e["cwd"], env=jenv,
                                 stdin=subprocess.DEVNULL, stdout=out, stderr=err or subprocess.STDOUT,
                                 start_new_session=True)
        except OSError as exc:
            e["state"], e["ended"], e["rc"] = "FAILED", _now(), 1
            e["note"] = (e["note"] + "; " if e["note"] else "") + f"could not start: {exc.strerror or exc}"
            _drop_env(self.d, e["id"])
            return
        self.procs[e["id"]] = p
        self.files[e["id"]] = [f for f in (out, err) if f is not None]
        e["state"], e["started"], e["pid"], e["reason"] = "RUNNING", _now(), p.pid, ""
        e["pid_start"] = proc_start(p.pid)

    def _close(self, jid: str) -> None:
        for f in self.files.pop(jid, []):
            f.close()
        try:
            (self.d / "run" / f"{jid}.sh").unlink()
        except OSError:
            pass
        _drop_env(self.d, jid)

    def step(self) -> Tuple[bool, List[Dict[str, Any]]]:
        """One look at the queue: -> (keep running, the entries whose completion step is due)."""
        due = []
        self._read_limit()
        with _locked(self.d) as q:
            r = q.get("runner") or {}
            if r.get("pid") != os.getpid() and _alive(r.get("pid"), RUNNER_MARK, r.get("pid_start")) and \
                    not self.procs:
                return False, []             # another runner has the queue
            q["runner"] = {"pid": os.getpid(), "host": socket.gethostname(), "started": r.get("started") or _now(),
                           "pid_start": proc_start(os.getpid())}
            jobs = {e["id"]: e for e in q["jobs"]}
            for jid, p in list(self.procs.items()):
                e = jobs.get(jid)
                rc = p.poll()
                if rc is None:
                    if e is not None and e["state"] == "CANCELLED" and \
                            (datetime.now() - (_when(e.get("ended")) or datetime.now())).total_seconds() > KILL_AFTER_S:
                        _signal_group(p.pid, signal.SIGKILL)
                    continue
                del self.procs[jid]
                self._close(jid)
                if e is None:
                    continue
                e["rc"] = rc
                if e["state"] != "CANCELLED":
                    e["state"] = "COMPLETED" if rc == 0 else "FAILED"
                    e["ended"] = _now()
                    due.append(dict(e))
                else:
                    _drop_own_completion(self.d, jid)
            for e in q["jobs"]:              # a job left by a runner that stopped
                if e["state"] == "RUNNING" and e["id"] not in self.procs and not _job_alive(e, self.d):
                    e["state"], e["ended"] = "FAILED", _now()
                    e["note"] = (e.get("note") + "; " if e.get("note") else "") + STALE_NOTE
                    _drop_env(self.d, e["id"])
            used = sum(int(e.get("cores") or 1) for e in q["jobs"] if e["state"] == "RUNNING")
            running_of: Dict[str, int] = {}
            for e in q["jobs"]:
                if e["state"] == "RUNNING" and e.get("array_job"):
                    running_of[e["array_job"]] = running_of.get(e["array_job"], 0) + 1
            for e in q["jobs"]:
                if e["state"] != "PENDING" or e["reason"] == HELD:
                    continue
                a = e.get("array_job")
                if a and e.get("throttle") and running_of.get(a, 0) >= int(e["throttle"]):
                    continue
                grant = min(int(e.get("cores_asked") or 1), self.limit)
                if used + grant > self.limit:
                    break                    # first come, first served: nothing starts ahead of it
                self._start(e, grant)
                if e["state"] == "RUNNING":
                    used += grant
                    if a:
                        running_of[a] = running_of.get(a, 0) + 1
                else:
                    due.append(dict(e))
            busy = any(e["state"] == "RUNNING" for e in q["jobs"]) or bool(self.procs)
            startable = any(e["state"] == "PENDING" and e["reason"] != HELD for e in q["jobs"])
            if not busy and not startable and not due:
                q["runner"] = None
                return False, []
        return True, due

    def completion(self, e: Dict[str, Any]) -> None:
        """The completion step a SLURM job script runs at its end (prelude.sh CALLBACK), for an ended job whose
        script did not start its own (a MACE job script runs it as its last step: one per job, F456-37)."""
        own = self.envs.pop(e["id"], None) or self.env     # the job's own submitter's environment
        if _drop_own_completion(self.d, e["id"]):
            return
        manager = own.get("MACE_LOCAL_QUEUE_MANAGER") or self.env.get("MACE_LOCAL_QUEUE_MANAGER") or \
            str(Path(__file__).resolve().parents[2] / "queue" / "manager.py")
        env = _job_env(self.d, own)
        env.update(_k3_values(e))
        env.update(script_exports(e["script"]))
        db = completion_db(env)
        argv = [sys.executable, manager, *COMPLETION_ARGS] + (["--db-path", db] if db else [])
        try:
            with open(e["out"], "a") as log:
                log.write(f"\nmace local queue: the completion step after job {e['id']} ({e['state']})\n")
                log.flush()
                subprocess.run(argv, cwd=e["cwd"], env=env, stdin=subprocess.DEVNULL, stdout=log,
                               stderr=subprocess.STDOUT)
        except OSError as exc:
            print(f"{_now()} job {e['id']}: the completion step could not run: {exc}", flush=True)

    def loop(self) -> None:
        while True:
            more, due = self.step()
            for e in due:
                self.completion(e)
            if not more:
                return
            if not due:
                time.sleep(TICK_S)


def script_exports(script: str) -> Dict[str, str]:
    """The MACE_DB_PATH / MACE_CONTEXT_DIR / ... a job script exports (``export NAME="value"``)."""
    out: Dict[str, str] = {}
    try:
        text = Path(script).read_text(errors="replace")
    except OSError:
        return out
    for line in text.splitlines():
        for name in SCRIPT_EXPORTS:
            pre = f'export {name}="'
            if line.startswith(pre) and line.rstrip().endswith('"'):
                val = line.rstrip()[len(pre):-1]
                if not any(c in val for c in '"$`\\'):
                    out[name] = val
    return out


def completion_db(env: Dict[str, str]) -> Optional[str]:
    """prelude.sh's --db-path choice: $MACE_CONTEXT_DIR/materials.db when it exists, else $MACE_DB_PATH
    when set and present, else none."""
    ctx = env.get("MACE_CONTEXT_DIR")
    if ctx and (Path(ctx) / "materials.db").is_file():
        return str(Path(ctx) / "materials.db")
    if env.get("MACE_DB_PATH") and Path(env["MACE_DB_PATH"]).is_file():
        return env["MACE_DB_PATH"]
    return None


def run(env=None) -> int:
    """The runner: start, watch and finish jobs until nothing is left (one per queue folder)."""
    d = queue_dir(env)
    _ensure_dir(d)
    print(f"{_now()} runner {os.getpid()} on {socket.gethostname()} starts", flush=True)
    _Runner(d).loop()
    print(f"{_now()} runner {os.getpid()} exits", flush=True)
    return 0


# ------------------------------------------------------------------ command line
def argv(sub: str, *args: str) -> List[str]:
    """The argv of one of this module's commands (the backend's *_argv members)."""
    return [sys.executable, str(Path(__file__).resolve()), sub, *[str(a) for a in args]]


def user_command(cmd: Sequence[str]) -> Optional[str]:
    """What a user types for a backend's argv ``cmd`` (its command name and words: ``scancel``,
    ``scontrol release``, ``qdel``), or None for one of this module's own commands, which no text shows
    (the local queue's jobs are canceled and released in the GUI's Jobs panel; ``mace status`` lists them)."""
    cmd = [str(c) for c in cmd]
    if not cmd:
        return None
    if len(cmd) >= 2 and Path(cmd[1]).name == Path(__file__).name and \
            os.path.realpath(cmd[1]) == os.path.realpath(__file__):
        return None
    return shlex.join([Path(cmd[0]).name, *cmd[1:]])


def main(args: Optional[Sequence[str]] = None) -> int:
    args = list(sys.argv[1:] if args is None else args)
    sub = args.pop(0) if args else ""
    if sub == "submit":
        rc, out, err = submit(["sbatch", *args], os.getcwd())
        # (the sbatch shim on a job's PATH, a process of its own: none.submit calls note_submission() in MACE's)
    elif sub == "list":
        everything = "--all" in args
        ids = [a for a in args if not a.startswith("--")]
        rc, out, err = 0, "".join(json.dumps(r, sort_keys=True) + "\n" for r in list_rows(None, everything, ids)), ""
    elif sub == "acct":
        ids = [a for a in args if not a.startswith("--")]
        rows = [_acct(e) for e in _viewed() if not ids or _matches(e, ids)]
        rc, out, err = 0, "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows), ""
    elif sub == "state":
        rc, out, err = 0, "".join(f"{state(a)}\n" for a in args if state(a)), ""
    elif sub == "cancel":
        rc, out, err = cancel(args)
    elif sub == "release":
        rc, out, err = release(args)
    elif sub == "run":
        return run()
    else:
        rc, out, err = 2, "", "usage: local.py {submit,list,acct,state,cancel,release,run} ...\n"
    sys.stdout.write(out)
    sys.stderr.write(err)
    return rc


if __name__ == "__main__":
    sys.exit(main())
