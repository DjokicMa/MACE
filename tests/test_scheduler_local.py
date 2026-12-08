"""MACE's local queue: scheduler backend ``none`` (P5-I; decision 52, decision 55 / CODES §14 K3, Q-I1 (c)).

Without a job manager, jobs run on this machine under a core limit (``[scheduler.none] cores``, default half the
machine's cores, never all) through their own job script with the SLURM compatibility block at its top, then the
completion step a SLURM job runs (``manager.py --callback-mode completion``). ``[scheduler] backend = "auto"``
takes SLURM wherever its tools are on PATH and otherwise the local queue, except on a login or gateway node
(Q-I1 (c), round 73: "sure, go with your recc"), where it stays ``slurm`` and the user gets today's messages.

Every child here opts in to the local queue (``MACE_LOCAL_QUEUE_DIR`` in ``tmp_path``, a workstation host name
through ``MACE_HOSTNAME``, ``MACE_SLURM_CONF_PATHS`` naming a missing file) or keeps the suite default of
``tests/conftest.py`` (the queue folder below ``os.devnull``: the local queue is unavailable). Job scripts take
under five seconds, at most two cores; every runner is waited for (``_stop``), never killed by name.

V2 sources: the K3 variable names (contracts/CODES.md §14 K3); ``budget.SUBMITTED_RE``; the SLURM argv at the
base ``29249609`` (``manager.py:1421``, ``:1459`` squeue; ``:1712``, ``:1724`` sacct; ``slurm_ids.py:482``
scancel; ``job_array.py:614`` sbatch --hold, ``:531`` scontrol release); ``slurm.py:33``'s reason text; the
base's transcripts of the login-node cases (P5-I step 0, ``mace submit graphene_sp.d12`` and ``mace site check``
at ``29249609``, quoted below); core counts by hand arithmetic in comments.
"""
import json
import lzma
import os
import shlex
import shutil
import signal
import sqlite3
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from fake_slurm import FakeSlurm
from helpers import REPO_ROOT

from mace.submission import site

MACE_CLI = REPO_ROOT / "mace_cli"
GRAPHENE = REPO_ROOT / "examples" / "suite" / "3-slab-2d" / "graphene" / "SP" / "graphene_sp.d12"
SUITE_DIAMOND = REPO_ROOT / "examples" / "suite" / "2-dense-3d" / "diamond"
WORKSTATION = "ws1.example.org"
SLURM_MISSING = "SLURM's sbatch, squeue, scontrol not found on PATH"      # slurm.py:33 at the base
# the base's `mace submit graphene_sp.d12` with no SLURM tools (P5-I step 0 capture at 29249609, every login case)
BASE_SUBMIT_LINES = ("  Warning: Failed to submit graphene_sp.sh",
                     "    sbatch could not be run: [Errno 2] No such file or directory: 'sbatch'",
                     "Submission failed: none of the 1 job(s) was submitted (see above).")
# the base's SLURM item of `mace site check` with no SLURM tools (step 0 capture at 29249609: a gateway host,
# and a workstation whose queue folder is the suite default's)
BASE_NO_SLURM_ITEM = {
    "item": "SLURM", "status": "fail",
    "detail": ("no sbatch, squeue, scontrol here. MACE found no SLURM or PBS/Torque commands here; LSF and SGE/UGE "
               "arrive in MACE 1.2.1. mace run runs decks on this node. This system has no scheduler: mace run runs "
               "on this node."),
    "fix": "run MACE on a SLURM cluster's login node, or use mace run"}
STANDIN_F9 = "MACE test stand-in wavefunction\n"
# tests/conftest.py's suite default: the local queue's folder below os.devnull (unusable, also for root)
SUITE_DEFAULT = os.path.join(os.devnull, "mace-local-queue")


def _sched():
    from mace.submission import scheduler
    return scheduler


def _none():
    return _sched().get("none")


def _local():
    from mace.submission.scheduler import local
    return local


def _cores():
    from mace.submission.local_run import available_cores
    return max(1, available_cores())


# ------------------------------------------------------------------ environment and the queue's lifetime
# every job scheduler's tools: none of them is on a local-queue case's PATH (a cluster node may have SLURM's qsub and
# qstat wrappers in /usr/bin, as MSU HPCC's dev nodes do)
SCHEDULER_TOOLS = ("sbatch", "squeue", "scontrol", "scancel", "sacct", "sinfo", "srun", "salloc", "qsub", "qstat",
                   "qdel", "bsub", "bjobs")
_SYS = {}


@pytest.fixture(scope="module", autouse=True)
def _system_bin(tmp_path_factory):
    """/usr/bin and /bin as symlinks, without any job scheduler's tools (the system PATH of every case here)."""
    d = tmp_path_factory.mktemp("sysbin")
    for src in ("/usr/bin", "/bin"):
        try:
            names = sorted(os.listdir(src))
        except OSError:
            continue
        for n in names:
            if n in SCHEDULER_TOOLS or os.path.lexists(d / n):
                continue
            try:
                os.symlink(os.path.join(src, n), d / n)
            except OSError:
                pass
    _SYS["bin"] = str(d)
    yield d


def _base_path(*front):
    py = os.path.dirname(sys.executable)
    found = [t for t in SCHEDULER_TOOLS if shutil.which(t, path=py)]
    assert not found, f"{py} holds {found}: the local-queue cases need an interpreter folder without them"
    return os.pathsep.join([*map(str, front), py, _SYS["bin"]])


def _env(tmp_path, *, host=WORKSTATION, site_text="", front=(), queue="q"):
    """A child env built from scratch that opts in to the local queue (queue=None: the suite default's folder)."""
    for d in ("home", "xdg", "cache", "tmp"):
        (tmp_path / d).mkdir(exist_ok=True)
    (tmp_path / "site.toml").write_text(site_text)
    return {"HOME": str(tmp_path / "home"), "PATH": _base_path(*front), "USER": "tester", "LOGNAME": "tester",
            "LANG": "C.UTF-8", "MACE_SITE_CONFIG": str(tmp_path / "site.toml"), "MACE_SITE_GROUP_CONFIG": "none",
            "MACE_MODULES_NO_PROFILE": "1", "MACE_VERSION_PROBE": "0", "XDG_CONFIG_HOME": str(tmp_path / "xdg"),
            "XDG_CACHE_HOME": str(tmp_path / "cache"), "MACE_HOSTNAME": host,
            "MACE_LOCAL_QUEUE_DIR": str(tmp_path / queue) if queue else SUITE_DEFAULT,
            "MACE_SLURM_CONF_PATHS": str(tmp_path / "no-slurm.conf"), "PYTHONDONTWRITEBYTECODE": "1",
            "MACE_FOLDER_SETTINGS": "none", "MACE_NO_BANNER": "1", "TMPDIR": str(tmp_path / "tmp"),
            "SCRATCH": str(tmp_path / "tmp")}


def _mace(env, *args, cwd, stdin=""):
    return subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", *args], cwd=str(cwd), env=env, input=stdin,
                          capture_output=True, text=True, timeout=600)


def _queue(env):
    p = Path(env["MACE_LOCAL_QUEUE_DIR"]) / "queue.json"
    return json.loads(p.read_text()) if p.is_file() else {"jobs": [], "runner": None}


def _jobs(env):
    return {e["id"]: e for e in _queue(env)["jobs"]}


def _alive(pid):
    if not pid:
        return False
    try:
        if os.waitpid(int(pid), os.WNOHANG)[0]:
            return False                      # our own child (an in-process submit) just reaped
    except ChildProcessError:
        pass
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return False
    try:
        return Path(f"/proc/{int(pid)}/stat").read_text().rsplit(")", 1)[-1].split()[0] != "Z"
    except OSError:
        return True


def _wait(env, done, timeout=90, what="the local queue"):
    """Wait (bounded) until ``done(queue)``; the queue then."""
    end = time.monotonic() + timeout
    while True:
        q = _queue(env)
        if done(q):
            return q
        if time.monotonic() > end:
            raise AssertionError(f"{what} did not get there within {timeout} s: {json.dumps(q, indent=1)[-3000:]}")
        time.sleep(0.2)


def _idle(env, timeout=90):
    """Every job not held has ended and the runner has exited (its pid too)."""
    q = _wait(env, lambda q: not q.get("runner") and not any(
        e["state"] == "RUNNING" or (e["state"] == "PENDING" and e["reason"] != "JobHeldUser") for e in q["jobs"]),
        timeout)
    return q


def _stop(qdir):
    """Teardown: cancel what is left, wait for the runner and the jobs (bounded); none may survive."""
    qdir = Path(qdir)
    if not (qdir / "queue.json").is_file():
        return
    env = {"MACE_LOCAL_QUEUE_DIR": str(qdir), "PATH": os.defpath}
    q = json.loads((qdir / "queue.json").read_text())
    live = [e["id"] for e in q["jobs"] if e["state"] in ("PENDING", "RUNNING")]
    if live:
        _local().cancel(live, env)
    pids = [e.get("pid") for e in q["jobs"]] + [(q.get("runner") or {}).get("pid")]
    end = time.monotonic() + 30
    while time.monotonic() < end:
        q = json.loads((qdir / "queue.json").read_text())
        pids += [(q.get("runner") or {}).get("pid")]
        if not q.get("runner") and not any(_alive(p) for p in pids):
            return
        time.sleep(0.2)
    left = [p for p in pids if _alive(p)]
    for p in left:
        os.kill(int(p), signal.SIGTERM)       # our own runner or job, by exact pid
    raise AssertionError(f"local-queue processes outlived their test: {left}")


@pytest.fixture
def queues():
    """Registers queue folders; teardown stops each (no runner outlives its test)."""
    made = []
    yield made.append
    errors = []
    for d in made:
        try:
            _stop(d)
        except AssertionError as e:
            errors.append(str(e))
    assert not errors, errors


def _script(path, body, directives=("#SBATCH -J {stem}", "#SBATCH -o {stem}-%j.o", "#SBATCH --ntasks=1")):
    path = Path(path)
    stem = path.stem
    lines = ["#!/bin/bash"] + [d.format(stem=stem) for d in directives] + [body]
    path.write_text("\n".join(lines) + "\n")
    return path


def _manager_stub(tmp_path):
    """A stand-in for manager.py (MACE_LOCAL_QUEUE_MANAGER): one line per completion step."""
    log = tmp_path / "completions.log"
    stub = tmp_path / "manager_stub.py"
    stub.write_text("import json, os, sys\n"
                    f"open({str(log)!r}, 'a').write(json.dumps({{'job': os.environ.get('SLURM_JOB_ID'), "
                    "'cwd': os.getcwd(), 'args': sys.argv[1:]}) + '\\n')\n")
    return log, stub


def _completions(log):
    return [json.loads(l) for l in log.read_text().splitlines()] if log.is_file() else []


def _overlap(entries):
    """The most entries running at one time (from the queue file's started/ended times)."""
    ev = []
    for e in entries:
        ev += [(datetime.fromisoformat(e["started"]), 1), (datetime.fromisoformat(e["ended"]), -1)]
    n = top = 0
    for _, d in sorted(ev, key=lambda x: (x[0], x[1])):
        n += d
        top = max(top, n)
    return top


# ------------------------------------------------------------------ (1) auto under Q-I1 (c)
def _stub(folder, name, body="exit 0"):
    folder.mkdir(exist_ok=True)
    p = folder / name
    p.write_text(f"#!/bin/sh\n{body}\n")
    p.chmod(0o755)
    return p


def _deck_dir(tmp_path, tag):
    d = tmp_path / tag
    d.mkdir()
    (d / GRAPHENE.name).write_bytes(GRAPHENE.read_bytes())
    return d


def test_auto_backend_q_i1_c(tmp_path, queues):
    sch = _sched()
    auto = site.Site(scheduler="auto")
    explicit = site.Site(scheduler="none")
    none = _none()
    # (i) SLURM present -> slurm, on a workstation and on a gateway alike
    fake = FakeSlurm(tmp_path / "fs")
    for host in (WORKSTATION, "gateway-01.example.org"):
        (tmp_path / f"i-{host}").mkdir()
        env = _env(tmp_path / f"i-{host}", host=host, front=(fake.bindir,))
        assert shutil.which("sbatch", path=env["PATH"]) == str(fake.bindir / "sbatch")
        assert sch.for_site(auto, env).name == "slurm"
    # (ii) no SLURM on a workstation -> none, and `mace submit` queues the deck
    (tmp_path / "ii").mkdir()
    env = _env(tmp_path / "ii")
    queues(env["MACE_LOCAL_QUEUE_DIR"])
    assert sch.for_site(auto, env).name == "none" and none.available(env) == (True, "")
    d = _deck_dir(tmp_path / "ii", "w")
    p = _mace(env, "submit", GRAPHENE.name, cwd=d)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    assert "  ✓ Submitted successfully (job 1)" in p.stdout.splitlines()
    assert list(_jobs(env)) == ["1"] and _jobs(env)["1"]["cwd"] == str(d.resolve())
    _idle(env)
    # (iii) no SLURM on a login or gateway node -> slurm, today's messages; an explicit none is refused
    from mace.submission.scheduler.none import LOGIN_REASON
    conf = tmp_path / "slurm.conf"
    conf.write_text("ClusterName=example\n")
    cases = [("gateway", {"MACE_HOSTNAME": "gateway-01.example.org"}, "the host is gateway-01.example.org", True),
             ("dmz", {"MACE_HOSTNAME": "login1.dmz"}, "the host is login1.dmz", False),
             ("modulepath", {"MODULEPATH": "/opt/modules/gateway/core"}, "its MODULEPATH is the gateway's", False),
             ("login", {"MACE_HOSTNAME": "login01.cluster.example.edu"}, "the host is login01.cluster.example.edu",
              True),
             ("slurm_conf", {"SLURM_CONF": str(conf)}, "SLURM_CONF is set", False),
             ("conf_paths", {"MACE_SLURM_CONF_PATHS": str(conf)}, f"{conf} exists", True)]
    for tool in ("qsub", "bsub", "qstat", "sinfo"):
        cases.append((tool, {"_stub": tool}, f"{tool} is on PATH", tool == "qsub"))
    for tag, extra, reason, run_cli in cases:
        t = tmp_path / f"iii-{tag}"
        t.mkdir()
        front = (_stub(t / "stubs", extra["_stub"]).parent,) if "_stub" in extra else ()
        env = _env(t, front=front)
        env.update({k: v for k, v in extra.items() if not k.startswith("_")})
        assert sch.for_site(auto, env).name == "slurm", tag
        assert sch.get("slurm").available(env) == (False, SLURM_MISSING), tag
        assert none.available(env) == (False, LOGIN_REASON.format(reason=reason)), tag
        with pytest.raises(sch.SchedulerUnavailable) as exc:
            sch.for_site(explicit, env)
        assert str(exc.value) == LOGIN_REASON.format(reason=reason), tag
        if run_cli:
            # the base's output and exit code for the same env (step 0 capture at 29249609)
            p = _mace(env, "submit", GRAPHENE.name, cwd=_deck_dir(t, "w"))
            assert p.returncode == 1, tag + p.stdout[-2000:]
            lines = p.stdout.splitlines()
            assert all(l in lines for l in BASE_SUBMIT_LINES), tag + p.stdout[-2000:]
            assert not (t / "q").exists(), tag
    from mace.codes.base import lint_reason
    assert lint_reason(LOGIN_REASON.format(reason="the host is login01.cluster.example.edu")) == []
    # (iv) a workstation whose queue folder cannot be written -> none unavailable (REASON), auto -> slurm
    from mace.submission.scheduler.none import REASON
    assert lint_reason(REASON) == []
    (tmp_path / "iv").mkdir()
    env = _env(tmp_path / "iv", queue=None)               # the suite default's folder, below os.devnull
    assert none.available(env) == (False, REASON.format(folder=env["MACE_LOCAL_QUEUE_DIR"])) and sch.for_site(auto, env).name == "slurm"
    if os.geteuid() != 0:                                   # root writes a read-only folder anyway
        ro = tmp_path / "iv" / "ro"
        ro.mkdir()
        ro.chmod(0o500)
        try:
            env["MACE_LOCAL_QUEUE_DIR"] = str(ro / "q")
            assert none.available(env) == (False, REASON.format(folder=str(ro / "q"))) and sch.for_site(auto, env).name == "slurm"
        finally:
            ro.chmod(0o700)
    bare = {"PATH": os.defpath, "HOME": "/nonexistent", "MACE_HOSTNAME": WORKSTATION, "MACE_SLURM_CONF_PATHS": ""}
    from mace.submission.scheduler import local as local_queue
    assert none.available(bare) == (False, REASON.format(folder=local_queue.queue_dir(bare)))
    assert not os.path.exists("/nonexistent")


# ------------------------------------------------------------------ (2) the core limit
def test_core_limit(tmp_path, queues):
    local = _local()
    m = _cores()
    assert local.default_cores() == max(1, m // 2)          # decision 52: half the machine's cores, at least 1
    env = _env(tmp_path)
    assert site.load(env).scheduler_none_cores is None and local.configured_cores(site.load(env)) == max(1, m // 2)
    # cores = 0: refused, naming the key
    (tmp_path / "site.toml").write_text("[scheduler.none]\ncores = 0\n")
    with pytest.raises(site.SiteConfigError) as exc:
        site.load(env)
    assert "[scheduler.none] cores" in str(exc.value)
    (tmp_path / "site.toml").write_text("[scheduler.none]\nextra = 1\n")
    assert any("scheduler.none.extra" in w for w in site.load(env).warnings)
    # cores = this machine's cores: loads; jobs run on at most cores - 1 (never below 1), noted in the entry
    (tmp_path / "site.toml").write_text(f'[scheduler]\nbackend = "none"\n[scheduler.none]\ncores = {m}\n')
    conf = site.load(env)
    assert conf.scheduler_none_cores == m
    limit, note = local.core_limit(conf)
    assert limit == max(1, m - 1) and (note != "") == (m > 1)     # m cores asked, m - 1 granted (1 on 1 core)
    queues(env["MACE_LOCAL_QUEUE_DIR"])
    w = tmp_path / "w"
    w.mkdir()
    _script(w / "big.sh", "echo ntasks=$SLURM_NTASKS", ("#SBATCH -J big", "#SBATCH -o big-%j.o", f"#SBATCH --ntasks={m}"))
    out = _none().submit(["sbatch", "big.sh"], str(w), env=env)
    assert out.submitted and out.job_id == "1"
    q = _idle(env)
    e = q["jobs"][0]
    assert e["state"] == "COMPLETED" and e["cores"] == max(1, m - 1)
    assert (w / "big-1.o").read_text().splitlines()[0] == f"ntasks={max(1, m - 1)}"
    if m > 1:
        assert f"asked for {m} cores, runs on {m - 1}" in e["note"]
    # mace site check warns (the row's "never all"), fix: half the machine's cores
    item = _site_check(env, tmp_path)
    assert item["status"] == "warn" and item["fix"] == f"mace site set scheduler.none.cores {max(1, m // 2)}"
    # three 1-core jobs with cores = 2: at most min(2, m - 1) running at once (2 on a machine of 3 or more cores)
    (tmp_path / "site.toml").write_text('[scheduler]\nbackend = "none"\n[scheduler.none]\ncores = 2\n')
    for i in range(3):
        _script(w / f"one{i}.sh", "sleep 1")
        assert _none().submit(["sbatch", f"one{i}.sh"], str(w), env=env).submitted
    q = _idle(env)
    ones = [e for e in q["jobs"] if e["name"].startswith("one")]
    assert [e["state"] for e in ones] == ["COMPLETED"] * 3
    assert _overlap(ones) == min(2, max(1, m - 1))


# ------------------------------------------------------------------ (3) K3: the CRYSTAL body after the block
def test_compat_block_crystal_body(tmp_path, queues):
    from mace.submission.scheduler import compat
    local = _local()
    stubs = tmp_path / "stubs"
    _stub(stubs, "mpirun", 'echo "$2" >> "$MPIRUN_LOG"; echo stub > fort.9')
    _stub(stubs, "python", 'echo "callback $*" >> "$MPIRUN_LOG.callback"')     # the script's own callback line
    log, mgr = _manager_stub(tmp_path)
    env = _env(tmp_path, site_text='[scheduler]\nbackend = "none"\n[scheduler.none]\ncores = 2\n', front=(stubs,))
    env.update(MPIRUN_LOG=str(tmp_path / "mpirun.log"), EBROOTCRYSTAL=str(tmp_path / "cry"),
               MACE_LOCAL_QUEUE_MANAGER=str(mgr))
    queues(env["MACE_LOCAL_QUEUE_DIR"])
    d = _deck_dir(tmp_path, "w")
    p = _mace(env, "submit", "--nosubmit", GRAPHENE.name, cwd=d)       # the SLURM rendering (get("slurm"))
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
    text = (d / "graphene_sp.sh").read_text()
    assert "mpirun -n \"$SLURM_NTASKS\"" in text and text.startswith("#!/bin/bash --login\n")
    # the run copy: the first line, the block, then the script's other lines byte for byte (K1: never edited)
    vals = {"SLURM_SUBMIT_DIR": str(d), "SLURM_JOB_ID": "7", "SLURM_NTASKS": "2", "SLURM_CPUS_PER_TASK": "1",
            "SLURM_JOB_NAME": "graphene_sp"}
    run = local.run_copy_text(text, vals)
    blk = compat.block({k: shlex.quote(v) for k, v in vals.items()}, cd=shlex.quote(str(d)))
    assert run == text.splitlines(keepends=True)[0] + "".join(l + "\n" for l in blk) + \
        "".join(text.splitlines(keepends=True)[1:])
    assert blk[1] == f"cd {d} || exit 1" and "export SLURM_NTASKS=2" in blk
    # queued and run: mpirun gets -n = the granted cores (32 asked; min(2, m - 1) granted)
    out = _none().submit(["sbatch", "graphene_sp.sh"], str(d), env=env)
    assert out.submitted
    _idle(env)
    want = str(min(2, max(1, _cores() - 1)))
    assert (tmp_path / "mpirun.log").read_text().split() == [want]
    assert (d / "graphene_sp.f9").is_file() and (d / "graphene_sp.sh").read_text() == text
    assert [c["job"] for c in _completions(log)] == [out.job_id]


def test_compat_block_forms():
    from mace.submission.scheduler import compat
    assert compat.MAPPED == ("SLURM_SUBMIT_DIR", "SLURM_JOB_ID", "SLURM_NTASKS", "SLURM_CPUS_PER_TASK",
                             "SLURM_ARRAY_TASK_ID", "SLURM_JOB_NAME", "SLURM_ARRAY_JOB_ID")   # CODES K3 + P5-F :180
    assert compat.block({"SLURM_JOB_ID": "12"})[1:] == ["export SLURM_JOB_ID=12"]
    g = compat.block({"SLURM_SUBMIT_DIR": '"$PBS_O_WORKDIR"'}, guard="PBS_JOBID", cd='"$PBS_O_WORKDIR"')
    assert g[1:] == ['if [ -n "${PBS_JOBID:-}" ]; then', '  cd "$PBS_O_WORKDIR" || exit 1',
                     '  export SLURM_SUBMIT_DIR="$PBS_O_WORKDIR"', "fi"]
    with pytest.raises(ValueError):
        compat.block({"PBS_JOBID": "1"})


# ------------------------------------------------------------------ (4) status, cancel, release, arrays, retention
def _run_argv(argv, env):
    return subprocess.run(argv, env=env, capture_output=True, text=True, timeout=60, cwd=env["HOME"])


def test_status_cancel_release(tmp_path, queues):
    from mace.cluster.reader import SACCT_FIELDS, SQUEUE_FIELDS
    none = _none()
    log, mgr = _manager_stub(tmp_path)
    env = _env(tmp_path, site_text='[scheduler]\nbackend = "none"\n[scheduler.none]\ncores = 2\n')
    env["MACE_LOCAL_QUEUE_MANAGER"] = str(mgr)
    queues(env["MACE_LOCAL_QUEUE_DIR"])
    w = tmp_path / "w"
    w.mkdir()
    _script(w / "quick.sh", "echo quick")
    _script(w / "long.sh", "trap 'echo term > term.txt; exit 143' TERM\nsleep 30 & wait")
    # held: PENDING / JobHeldUser, never started, listed with every own-jobs field
    held = none.submit(["sbatch", "--hold", "quick.sh"], str(w), env=env).job_id
    assert _jobs(env)[held]["state"] == "PENDING" and _jobs(env)[held]["reason"] == "JobHeldUser"
    assert not _queue(env)["runner"]
    r = _run_argv(none.own_jobs_argv("tester", "%i|%T"), env)
    rows = none.parse_own_jobs(r.stdout)
    assert r.returncode == 0 and [x["id"] for x in rows] == [held]
    assert set(rows[0]) == {k for k, _ in SQUEUE_FIELDS} and rows[0]["workdir"] == str(w.resolve())
    # cancel a pending job: CANCELLED, no completion step
    assert _run_argv(none.cancel_argv([held]), env).returncode == 0
    assert _jobs(env)[held]["state"] == "CANCELLED"
    # cancel a running job: its process group gets SIGTERM, then CANCELLED, no completion step
    run_id = none.submit(["sbatch", "long.sh"], str(w), env=env).job_id
    _wait(env, lambda q: any(e["id"] == run_id and e["state"] == "RUNNING" for e in q["jobs"]), 30)
    time.sleep(0.5)                                          # the trap is set
    assert _run_argv(none.cancel_argv([run_id]), env).returncode == 0
    q = _idle(env)
    assert _jobs(env)[run_id]["state"] == "CANCELLED" and (w / "term.txt").read_text() == "term\n"
    assert _completions(log) == []
    # accounting: State and End in parse_sacct's record shape, every entry still in the file
    r = _run_argv(none.accounting_argv("tester", [], SACCT_FIELDS), env)
    acct = none.parse_accounting(r.stdout)
    assert set(acct) == {held, run_id} and set(acct[run_id]) == set(SACCT_FIELDS)
    assert acct[run_id]["State"] == "CANCELLED" and datetime.fromisoformat(acct[run_id]["End"])
    assert _run_argv(none.state_argv(run_id), env).stdout.split()[0] == "CANCELLED"
    # hold, then release: runs only after release_argv
    h2 = none.submit(["sbatch", "--hold", "quick.sh"], str(w), env=env).job_id
    time.sleep(1.0)
    assert _jobs(env)[h2]["state"] == "PENDING" and not _queue(env)["runner"]
    assert _run_argv(none.release_argv([h2]), env).returncode == 0
    _idle(env)
    assert _jobs(env)[h2]["state"] == "COMPLETED" and [c["job"] for c in _completions(log)] == [h2]
    # an array: <A>_0.. <A>_2, at most one running (%1), each with its SLURM_ARRAY_* values and -o path
    _script(w / "arr.sh", 'echo "$SLURM_ARRAY_JOB_ID $SLURM_ARRAY_TASK_ID $SLURM_JOB_ID"; sleep 0.5',
            ("#SBATCH -J arr", "#SBATCH -o logs/arr-%A_%a.o", "#SBATCH --array=0-2%1"))
    (w / "logs").mkdir()
    out = none.submit(["sbatch", "arr.sh"], str(w), env=env)
    a = out.job_id
    assert out.stdout == f"Submitted batch job {a}\n"
    q = _idle(env)
    tasks = [e for e in q["jobs"] if e.get("array_job") == a]
    assert [e["id"] for e in tasks] == [f"{a}_{t}" for t in range(3)]
    assert all(e["state"] == "COMPLETED" for e in tasks) and _overlap(tasks) == 1
    for t in range(3):
        assert (w / "logs" / f"arr-{a}_{t}.o").read_text().splitlines()[0] == f"{a} {t} {a}_{t}"
    # retention: an entry ended 8 days ago is pruned by the next submit, one ended 6 days ago is kept
    qf = Path(env["MACE_LOCAL_QUEUE_DIR"]) / "queue.json"
    data = json.loads(qf.read_text())
    for jid, days in (("901", 8), ("902", 6)):
        data["jobs"].append(dict(data["jobs"][0], id=jid, state="COMPLETED",
                                 ended=(datetime.now() - timedelta(days=days)).isoformat()))
    qf.write_text(json.dumps(data))
    none.submit(["sbatch", "--hold", "quick.sh"], str(w), env=env)
    ids = set(_jobs(env))
    assert "901" not in ids and "902" in ids


# ------------------------------------------------------------------ (5) the row's verify: a two-step workflow
def _crystal_stubs(tmp_path):
    """mpirun stands in for Pcrystal: the suite's committed output of the step type (by $JOB) and a fort.9."""
    outs = tmp_path / "standins"
    outs.mkdir()
    for kind in ("opt", "sp"):
        (outs / f"{kind}.out").write_bytes(lzma.decompress((SUITE_DIAMOND / kind.upper() /
                                                            f"diamond_{kind}.out.xz").read_bytes()))
    stubs = tmp_path / "stubs"
    _stub(stubs, "mpirun", f'echo "$JOB -n $2" >> "$MPIRUN_LOG"\n'
                           f'case "$JOB" in *opt*) cat {outs}/opt.out ;; *) cat {outs}/sp.out ;; esac\n'
                           f'printf "{STANDIN_F9.strip()}\\n" > fort.9')
    return stubs


def _workflow(tmp_path, tag, site_text, decks=("diamond_opt",)):
    t = tmp_path / tag
    t.mkdir()
    fake = FakeSlurm(t / "fs")                               # never on PATH: its log must stay empty
    env = _env(t, site_text=site_text, front=(_crystal_stubs(t),))
    env.update(MPIRUN_LOG=str(t / "mpirun.log"), EBROOTCRYSTAL=str(t / "cry"), FAKE_SLURM_LOG=str(fake.log_file),
               FAKE_SLURM_STATE=str(fake.state_file))
    (t / "in").mkdir()
    deck = SUITE_DIAMOND / "OPT" / "diamond_opt.d12"
    for name in decks:
        (t / "in" / f"{name}.d12").write_bytes(deck.read_bytes())
    (t / "spec.json").write_text(json.dumps({"version": 1, "inputs": {"type": "d12", "files": [
        f"in/{name}.d12" for name in decks]}, "template": "opt_sp"}))
    return t, env, fake


def _rows(db):
    """The calculation rows of a database ([] for a database without the table)."""
    con = sqlite3.connect(str(db))
    try:
        con.row_factory = sqlite3.Row
        if not con.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='calculations'").fetchone():
            return []
        return [dict(r) for r in con.execute("SELECT * FROM calculations ORDER BY created_at")]
    finally:
        con.close()


@pytest.mark.parametrize("how", ["explicit", "auto"])
def test_two_step_workflow_advances_through_the_local_queue(tmp_path, queues, how):
    site_text = ('[scheduler]\nbackend = "none"\n' if how == "explicit" else "") + "[scheduler.none]\ncores = 2\n"
    t, env, fake = _workflow(tmp_path, how, site_text)
    queues(env["MACE_LOCAL_QUEUE_DIR"])
    r1 = _mace(env, "workflow", "--spec", "spec.json", "--write-plan", "--json", cwd=t)
    assert r1.returncode == 0, r1.stdout[-2000:] + r1.stderr[-2000:]
    doc = json.loads(r1.stdout)
    # the user's route: mace workflow --execute (the executor submits the first step)
    r2 = _mace(env, *[str(a) for a in doc["launch"][1:]], cwd=t, stdin="y\n" * 20)
    assert r2.returncode == 0, r2.stdout[-3000:] + r2.stderr[-3000:]
    assert "Submitted batch job" not in r2.stderr
    q = _wait(env, lambda q: sum(e["state"] == "COMPLETED" for e in q["jobs"]) >= 2 and not q.get("runner") and
              not any(e["state"] in ("PENDING", "RUNNING") for e in q["jobs"]), 150, "the OPT and SP jobs")
    assert [e["state"] for e in q["jobs"]] == ["COMPLETED", "COMPLETED"], q["jobs"]
    dbs = sorted(t.rglob("materials.db"))
    rows = [r for db in dbs for r in _rows(db)]
    by_type = {r["calc_type"]: r for r in rows}
    assert set(by_type) >= {"OPT", "SP"}, [(r["calc_type"], r["status"]) for r in rows]
    assert by_type["OPT"]["status"] == "completed" and by_type["SP"]["status"] == "completed"
    assert json.loads(by_type["SP"]["settings_json"] or "{}").get("parent_calc_id") == by_type["OPT"]["calc_id"] \
        or by_type["SP"].get("parent_calc_id") == by_type["OPT"]["calc_id"]
    assert {by_type["OPT"]["slurm_job_id"], by_type["SP"]["slurm_job_id"]} == {e["id"] for e in q["jobs"]}
    assert fake.calls("sbatch") == []
    # each job ran with -n = the granted cores: 32 asked, min(2, m - 1) granted
    want = str(min(2, max(1, _cores() - 1)))
    assert [l.split()[-1] for l in (t / "mpirun.log").read_text().splitlines()] == [want, want]


def test_workflow_array_route_through_the_local_queue(tmp_path, queues):
    """The third submit_prepared route under none (CRT-P5I M6): mace workflow --execute --array with two
    materials whose scripts ask for the same resources: one array <A> (tasks <A>_0, <A>_1), then each SP."""
    t, env, fake = _workflow(tmp_path, "array", "[scheduler.none]\ncores = 2\n", decks=("diamond_opt", "diamond2_opt"))
    queues(env["MACE_LOCAL_QUEUE_DIR"])
    r1 = _mace(env, "workflow", "--spec", "spec.json", "--write-plan", "--json", cwd=t)
    assert r1.returncode == 0, r1.stdout[-2000:] + r1.stderr[-2000:]
    r2 = _mace(env, *[str(a) for a in json.loads(r1.stdout)["launch"][1:]], "--array", cwd=t, stdin="y\n" * 20)
    assert r2.returncode == 0, r2.stdout[-3000:] + r2.stderr[-3000:]
    q = _wait(env, lambda q: sum(e["state"] == "COMPLETED" for e in q["jobs"]) >= 4 and not q.get("runner") and
              not any(e["state"] in ("PENDING", "RUNNING") for e in q["jobs"]), 150, "the OPT tasks and SP jobs")
    tasks = [e for e in q["jobs"] if e.get("array_job")]
    assert len(tasks) == 2 and {e["array_task"] for e in tasks} == {"0", "1"}, q["jobs"]
    rows = [r for db in sorted(t.rglob("materials.db")) for r in _rows(db)]
    assert sorted((r["calc_type"], r["status"]) for r in rows) == [("OPT", "completed")] * 2 + [("SP", "completed")] * 2
    assert sorted(r["slurm_job_id"] for r in rows if r["calc_type"] == "OPT") == sorted(e["id"] for e in tasks)
    assert fake.calls("sbatch") == []


# ------------------------------------------------------------------ (6) SLURM paths unchanged
def _fake_on_path(fake, monkeypatch, tmp_path):
    for k in list(os.environ):
        if k.startswith("SLURM_"):
            monkeypatch.delenv(k, raising=False)
    for k in ("PATH", "FAKE_SLURM_STATE", "FAKE_SLURM_LOG", "FAKE_SLURM_HOOK_LOG"):
        monkeypatch.setenv(k, fake.env[k])
    sp = tmp_path / "site.toml"
    sp.write_text("")
    for k, v in (("USER", "tester"), ("MACE_SITE_CONFIG", str(sp)), ("MACE_QUEUE_STATE_DIR", str(tmp_path / "qs")),
                 ("XDG_CACHE_HOME", str(tmp_path / "cache"))):
        monkeypatch.setenv(k, v)
    # the local queue opted in: SLURM first on PATH still wins (Q-I1 (c) case (i))
    monkeypatch.setenv("MACE_LOCAL_QUEUE_DIR", str(tmp_path / "q"))
    monkeypatch.setenv("MACE_HOSTNAME", WORKSTATION)
    monkeypatch.setenv("MACE_SLURM_CONF_PATHS", str(tmp_path / "no-slurm.conf"))
    assert shutil.which("sbatch") == str(fake.bindir / "sbatch") and _sched().for_site().name == "slurm"


def test_slurm_paths_unchanged(tmp_path, monkeypatch):
    from mace.queue import budget
    from mace.queue.manager import EnhancedCrystalQueueManager
    from mace.workflow.engine import WorkflowEngine
    from mace.workflow.executor import WorkflowExecutor
    fake = FakeSlurm(tmp_path / "fs", {"sacct": {"6001": [["6001", "COMPLETED"]],
                                                 "6002_1": [["6002_1", "FAILED"]]}})
    _fake_on_path(fake, monkeypatch, tmp_path)
    fake.add_record(id="6001", name="a", state="RUNNING", user="tester")
    m = EnhancedCrystalQueueManager.__new__(EnhancedCrystalQueueManager)
    m._sacct_end, m.enable_tracking, m.db = {}, False, None
    w = tmp_path / "w"
    w.mkdir()
    _script(w / "job.sh", "echo x")
    base = len(fake.calls())
    assert m.check_queue() == (1, 0)
    assert m._sacct_job_state("6001") == "COMPLETED" and m._sacct_job_state("6002_1") == "FAILED"
    assert m.cancel_job("6001", "c1") is True
    jid = m._sbatch_generated(w / "job.sh", w)
    ex = WorkflowExecutor.__new__(WorkflowExecutor)
    jid2 = ex._sbatch_in(w, "job.sh")
    en = WorkflowEngine.__new__(WorkflowEngine)
    jid3 = en._submit_calculation_to_slurm_gated(w / "job.sh", w)
    assert jid and jid2 and jid3
    argv = [c["argv"] for c in fake.calls()[base:] if c["tool"] in ("squeue", "sacct", "scancel", "sbatch")
            and "-o" not in c["argv"][:2] and not (c["tool"] == "squeue" and "-h" in c["argv"])]
    # the literals at the base: manager.py:1421 (no -h/-r), :1712 (array task), :1724, slurm_ids.py:482,
    # manager.py:987 / executor.py:1087 / engine.py:1308 (budget.sbatch)
    # check_queue reads the queue budget's snapshot (S-28): every job of the user on every partition, one row per task
    assert fake.calls()[base]["argv"] == ["squeue", "-a", "-u", "tester", "-h", "-r", "-o", "%i|%T|%j"]
    assert argv == [["sacct", "-j", "6001", "--format=State,End", "-n", "-X", "-P"],
                    ["sacct", "-j", "6002_1", "--format=State", "-n", "-X", "-P"],
                    ["scancel", "6001"],
                    ["sbatch", str(w / "job.sh")], ["sbatch", "job.sh"], ["sbatch", str(w / "job.sh")]]
    # a held SLURM submit in the manager writes no note_unsubmitted entry (as at the base)
    noted = []
    monkeypatch.setattr(budget, "note_unsubmitted", lambda *a, **k: noted.append(a))
    monkeypatch.setattr(budget, "sbatch", lambda *a, **k: budget.Outcome(budget.HELD, reason="budget"))
    assert m._sbatch_generated(w / "job.sh", w) is None and noted == []


def test_submit_array_under_slurm_unchanged(tmp_path):
    """`mace submit --array` of two decks under the fake SLURM: the base's sbatch --hold and scontrol release
    (job_array.py:614, :531 at 29249609; the fake's first array id is 4242, fake_slurm.py next_array_id)."""
    fake = FakeSlurm(tmp_path / "fs")
    env = _env(tmp_path, front=(fake.bindir,))
    env.update(FAKE_SLURM_STATE=fake.env["FAKE_SLURM_STATE"], FAKE_SLURM_LOG=fake.env["FAKE_SLURM_LOG"],
               FAKE_SLURM_HOOK_LOG=fake.env["FAKE_SLURM_HOOK_LOG"])
    d = tmp_path / "w"
    d.mkdir()
    for n in ("g1_sp", "g2_sp"):
        (d / f"{n}.d12").write_bytes(GRAPHENE.read_bytes())
    p = _mace(env, "submit", "--array", "w", cwd=tmp_path)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    sb = [c["argv"] for c in fake.calls("sbatch")]
    assert len(sb) == 1 and sb[0][:2] == ["sbatch", "--hold"] and sb[0][2].endswith(".sh")
    assert [c["argv"] for c in fake.calls("scontrol") if c["argv"][1] == "release"] == [["scontrol", "release", "4242"]]
    assert not (tmp_path / "q").exists()


# ------------------------------------------------------------------ (7) the completion step: once per job
def test_completion_step_runs_once_per_job(tmp_path, queues):
    log, mgr = _manager_stub(tmp_path)
    env = _env(tmp_path, site_text='[scheduler]\nbackend = "none"\n[scheduler.none]\ncores = 2\n')
    env["MACE_LOCAL_QUEUE_MANAGER"] = str(mgr)
    queues(env["MACE_LOCAL_QUEUE_DIR"])
    w = tmp_path / "w"
    w.mkdir()
    db = w / "materials.db"
    db.write_bytes(b"")
    _script(w / "ok.sh", f'export MACE_DB_PATH="{db}"\necho ok')
    _script(w / "bad.sh", "exit 3")
    _script(w / "held.sh", "echo never")
    none = _none()
    ok = none.submit(["sbatch", "ok.sh"], str(w), env=env).job_id
    bad = none.submit(["sbatch", "bad.sh"], str(w), env=env).job_id
    held = none.submit(["sbatch", "--hold", "held.sh"], str(w), env=env).job_id
    _idle(env)
    _local().cancel([held], env)
    jobs = _jobs(env)
    assert jobs[ok]["state"] == "COMPLETED" and jobs[bad]["state"] == "FAILED" and jobs[bad]["rc"] == 3
    calls = _completions(log)
    assert sorted(c["job"] for c in calls) == sorted([ok, bad])
    from mace.submission.scheduler.local import COMPLETION_ARGS
    by = {c["job"]: c for c in calls}
    # prelude.sh's CALLBACK line: the same arguments, --db-path when the script exports an existing MACE_DB_PATH
    assert by[ok]["args"] == [*COMPLETION_ARGS, "--db-path", str(db)] and by[bad]["args"] == list(COMPLETION_ARGS)
    assert by[ok]["cwd"] == str(w.resolve())
    # the arguments of prelude.sh's CALLBACK line (its last form, without --db-path), read from the file itself
    pre = (REPO_ROOT / "mace" / "submission" / "prelude.sh").read_text()
    block = pre[pre.index("# BEGIN CALLBACK\n"):pre.index("# END CALLBACK\n")]
    calls = [shlex.split(l.strip())[2:] for l in block.splitlines() if l.strip().startswith('python "$QUEUE_MANAGER" ')]
    assert calls and list(COMPLETION_ARGS) == calls[-1]
    assert all(c[:len(COMPLETION_ARGS)] == list(COMPLETION_ARGS) for c in calls)


# ------------------------------------------------------------------ (8) mace site check's SLURM item
def _site_check(env, tmp_path):
    r = _mace(env, "site", "check", "--json", "--no-sbatch", cwd=tmp_path)
    return {i["item"]: i for i in json.loads(r.stdout)["items"]}["SLURM"]


def test_site_check_slurm_item(tmp_path, queues):
    from mace.submission.scheduler.none import LOGIN_REASON
    m = _cores()
    fake = FakeSlurm(tmp_path / "fs")
    # (i) SLURM found, explicit none: ok when available, warn with LOGIN_REASON on a login node
    for tag, host, status in (("i-ws", WORKSTATION, "ok"), ("i-gw", "gateway-01.example.org", "warn")):
        t = tmp_path / tag
        t.mkdir()
        item = _site_check(_env(t, host=host, front=(fake.bindir,), site_text='[scheduler]\nbackend = "none"\n'), t)
        assert item["status"] == status, item
        if status == "ok":
            assert item["detail"] == 'sbatch, squeue and scontrol found; [scheduler] backend = "none" is used'
        else:
            assert LOGIN_REASON.format(reason="the host is gateway-01.example.org") in item["detail"]
            assert item["fix"] == "mace site unset scheduler.backend (auto submits to SLURM here)"
    # (ii) no SLURM, the local queue in use (auto's pick, then explicit): ok with its numbers
    for tag, text in (("ii-auto", ""), ("ii-none", '[scheduler]\nbackend = "none"\n')):
        t = tmp_path / tag
        t.mkdir()
        item = _site_check(_env(t, site_text=text + "[scheduler.none]\ncores = 1\n"), t)
        value = "none" if "none" in text else "auto"
        # cores = 1 below any machine of 2 or more cores: at most min(1, m - 1) = 1 at once
        if m > 1:
            assert item == {"item": "SLURM", "status": "ok", "fix": "",
                            "detail": f'no sbatch, squeue, scontrol here; MACE\'s local queue runs jobs on this machine '
                                      f'([scheduler] backend = "{value}"; at most 1 core at once)'}, item
    # (iii) no SLURM on a login node: the base's item byte for byte
    t = tmp_path / "iii"
    t.mkdir()
    assert _site_check(_env(t, host="gateway-01.example.org"), t) == BASE_NO_SLURM_ITEM
    # (iv) no SLURM, a workstation whose queue folder cannot be written (the suite default): the base's item
    t = tmp_path / "iv"
    t.mkdir()
    assert _site_check(_env(t, queue=None), t) == BASE_NO_SLURM_ITEM


# ------------------------------------------------------------------ (9) the GUI's Jobs panel under none
def test_gui_jobs_panel_under_none(tmp_path, monkeypatch, queues):
    from mace.cluster import reader
    from mace.gui import childenv, jobs
    root = tmp_path / "root"
    root.mkdir()
    env = _env(tmp_path, site_text='[scheduler]\nbackend = "none"\n[scheduler.none]\ncores = 1\n')
    log, mgr = _manager_stub(tmp_path)
    env["MACE_LOCAL_QUEUE_MANAGER"] = str(mgr)
    for k in list(os.environ):
        if k.startswith("SLURM_"):
            monkeypatch.delenv(k, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(childenv, "LOGIN_ENV", None, raising=False)
    queues(env["MACE_LOCAL_QUEUE_DIR"])
    _script(root / "held.sh", "echo held")
    _script(root / "long.sh", "trap 'exit 143' TERM\nsleep 30 & wait")
    none = _none()
    assert shutil.which("squeue") is None and _sched().for_site().name == "none"
    held = none.submit(["sbatch", "--hold", "held.sh"], str(root), env=dict(os.environ)).job_id
    running = none.submit(["sbatch", "long.sh"], str(root), env=dict(os.environ)).job_id
    _wait(env, lambda q: any(e["id"] == running and e["state"] == "RUNNING" for e in q["jobs"]), 30)
    own = jobs.OwnJobs()
    assert own.available() is True
    rows, _ = own.get(fresh="force")
    listed = {r["id"]: r for r in rows}
    assert set(listed) >= {held, running} and all(Path(listed[i]["workdir"]) == root.resolve() for i in (held, running))
    rel = jobs.release(root, [held])
    assert rel["released"] == [held] and rel["refused"] == [] and rel["argv"] == none.release_argv([held])
    can = jobs.cancel(root, [running])
    assert can["canceled"] == [running] and can["argv"] == none.cancel_argv([running]), can
    _idle(env)
    assert _jobs(env)[running]["state"] == "CANCELLED" and _jobs(env)[held]["state"] == "COMPLETED"
    fin = {r["id"]: r for r in jobs.recent_finished(root)}
    assert fin[running]["state"] == "CANCELLED" and fin[held]["state"] == "COMPLETED"
    res = reader.sacct_batch([running], refresh=True)
    assert res.value["rows"][running]["State"] == "CANCELLED", res
    # m5: an explicit none that cannot act here (the suite default) with the fake SLURM on PATH: today's results
    fake = FakeSlurm(tmp_path / "fs")
    for k in ("PATH", "FAKE_SLURM_STATE", "FAKE_SLURM_LOG", "FAKE_SLURM_HOOK_LOG"):
        monkeypatch.setenv(k, fake.env[k])
    monkeypatch.setenv("MACE_GUI_TEST_HOOKS", "1")             # the fake's variables reach the GUI's children
    monkeypatch.setenv("MACE_LOCAL_QUEUE_DIR", SUITE_DEFAULT)
    assert jobs.OwnJobs().available() is True                 # base: squeue on PATH (step 0 capture)
    assert jobs.recent_finished(root) == []                   # base: the fake's sacct lists nothing here
    assert [c["argv"][:6] for c in fake.calls("sacct")] == [["sacct", "-P", "-n", "-X", "-u", jobs.user()]]


# ------------------------------------------------------------------ (10) mace submit --array under none
def test_submit_array_under_none(tmp_path, queues):
    from mace.submission.scheduler.none import LOGIN_REASON
    stubs = tmp_path / "stubs"
    _stub(stubs, "mpirun", 'echo "$JOB $DIR $SLURM_ARRAY_JOB_ID $SLURM_ARRAY_TASK_ID" >> "$MPIRUN_LOG"; '
                           'echo stub > fort.9')
    _stub(stubs, "python", "exit 0")                            # the scripts' own callback line
    log, mgr = _manager_stub(tmp_path)

    def setup(tag, host=WORKSTATION, text="[scheduler.none]\ncores = 2\n"):
        t = tmp_path / tag
        t.mkdir()
        env = _env(t, host=host, site_text=text, front=(stubs,))
        env.update(MPIRUN_LOG=str(t / "mpirun.log"), EBROOTCRYSTAL=str(t / "cry"), MACE_LOCAL_QUEUE_MANAGER=str(mgr))
        queues(env["MACE_LOCAL_QUEUE_DIR"])
        d = t / "w"
        d.mkdir()
        for n in ("g1_sp", "g2_sp"):
            (d / f"{n}.d12").write_bytes(GRAPHENE.read_bytes())
        return t, env, d

    for tag, extra in (("untracked", ()), ("track", ("--track",))):
        t, env, d = setup(tag)
        p = _mace(env, "submit", "--array", *extra, "w", cwd=t)
        assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
        # every line names the local queue's own way (job_array.summarize's cancel hint too), never SLURM's tools
        text = p.stdout + p.stderr
        assert not any(w in text for w in ("scontrol", "squeue", "scancel")), p.stdout[-3000:]
        assert "local.py" not in text, p.stdout[-3000:]
        q = _idle(env)
        tasks = [e for e in q["jobs"] if e.get("array_job")]
        a = tasks[0]["array_job"]
        assert [e["id"] for e in tasks] == [f"{a}_0", f"{a}_1"] and all(e["state"] == "COMPLETED" for e in tasks)
        seen = sorted(l.split() for l in (t / "mpirun.log").read_text().splitlines())
        assert seen == [["g1_sp", str(d.resolve()), a, "0"], ["g2_sp", str(d.resolve()), a, "1"]] or \
            sorted(x[0] for x in seen) == ["g1_sp", "g2_sp"] and {x[1] for x in seen} == {str(d.resolve())}
        if extra:
            ids = sorted(r["slurm_job_id"] for db in t.rglob("materials.db") for r in _rows(db))
            assert ids == [f"{a}_0", f"{a}_1"]
    # an explicit none on a login node refuses before anything is queued
    t, env, d = setup("login", host="gateway-01.example.org", text='[scheduler]\nbackend = "none"\n')
    p = _mace(env, "submit", "--array", "w", cwd=t)
    assert p.returncode != 0
    assert LOGIN_REASON.format(reason="the host is gateway-01.example.org") in p.stdout + p.stderr
    assert not (Path(env["MACE_LOCAL_QUEUE_DIR"]) / "queue.json").exists()
