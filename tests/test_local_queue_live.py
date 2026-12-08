"""Live checks of MACE's local queue (scheduler backend ``none``) on this machine, with the stub CRYSTAL of the
container test clusters (tests/docker/stub_crystal.py) standing in for Pcrystal.

Opt-in: ``MACE_LOCAL_QUEUE_LIVE=1`` (the cases start real background runs: the queue's runner and its jobs); skipped
when ``CI`` is set. What runs without the opt-in: the skip reasons, and the stub's installer into a folder.

The live cases, each in its own temporary home, site file, queue folder and scratch folder:
* a single job: ``mace submit diamond_sp.d12 --track --yes`` -> the local queue runs it -> the completion step ->
  the ``materials.db`` row (completed, SP, a finished single point);
* a two-step workflow: a spec with the sequence OPT, SP -> ``mace workflow --spec ... --write-plan`` -> the launch
  command the plan names -> the OPT job's completion step writes and queues the SP from the OPT's output -> both
  rows, the SP naming the OPT as its parent;
* with ``MACE_LOCAL_QUEUE_LIVE_SITE`` naming a site.toml fragment that says how this machine runs them (``[modules]
  qe`` or ``[qe] bin_dir`` with ``[qe] pseudo_root``; ``[modules] lammps`` or ``[lammps] bin_dir``): a Quantum
  ESPRESSO and a LAMMPS single point of diamond, written by ``mace convert --code ...`` and run by the real
  programs through the local queue, each to its ``materials.db`` row. They skip with the reason without it.
Every case runs with ``[scheduler] backend = "none"`` and ``[scheduler.none] cores = 2`` in its site file, and with
stand-ins for job scheduler commands first on ``PATH`` (tests/docker/clusters.py ``write_shims``): a call of one
is logged and fails, and each case requires that log to stay empty. Which commands: sbatch, sacct, scancel and
qdel in the job and workflow cases; squeue and scontrol as well in the last case, which is an expected failure
(MACE's SLURM reads do not ask which scheduler the site uses). qsub and qstat cannot have a stand-in: the local
queue refuses a machine with either on ``PATH`` (mace/submission/scheduler/none.py, "This is a login node (qsub is
on PATH)"), so the cases' ``PATH`` is checked to hold neither (nor bsub, nor sinfo). For the same reason the
system folders are on ``PATH`` as links without any scheduler's commands, and ``MACE_SLURM_CONF_PATHS`` names a
missing file: on a cluster's node the cases run as on a machine without a job manager.

V2 sources: the replayed outputs are the example suite's CRYSTAL23 runs (their sha256 is pinned in
tests/test_docker_clusters.py); the classification oracle is mace.codes.crystal.classify; the row's columns are
read by name from the calculations table of mace/database/materials.py; the queue's states are the local queue's
own (``queue.json``).
"""
import contextlib
import importlib.util
import json
import os
import shlex
import shutil
import signal
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import pytest

from helpers import REPO_ROOT

MACE_CLI = REPO_ROOT / "mace_cli"
DOCKER = REPO_ROOT / "tests" / "docker"
DIAMOND = REPO_ROOT / "examples" / "suite" / "2-dense-3d" / "diamond"
SP_DECK = DIAMOND / "SP" / "diamond_sp.d12"
OPT_DECK = DIAMOND / "OPT" / "diamond_opt.d12"
OPT_IN = "MACE_LOCAL_QUEUE_LIVE"
CODES_SITE = "MACE_LOCAL_QUEUE_LIVE_SITE"
DIAMOND_CIF = DIAMOND / "OPT" / "diamond_opt.cif"
# stand-ins first on every case's PATH; with SLURM's two read commands too in the case that checks them
SHIMS = ("sbatch", "sacct", "scancel", "qdel")
SLURM_READS = ("squeue", "scontrol")
# never on a case's PATH: with one of them the local queue takes the machine for a cluster's login node
LOGIN_TOOLS = ("qsub", "qstat", "bsub", "sinfo")
SCHEDULER_TOOLS = SHIMS + SLURM_READS + LOGIN_TOOLS + ("srun", "salloc", "bjobs")
SITE = '[scheduler]\nbackend = "none"\n\n[scheduler.none]\ncores = 2\n'
JOB_TIMEOUT_S = 180
# the columns the cases read (mace/database/materials.py, the calculations table)
COLUMNS = "calc_id, material_id, calc_type, status, slurm_job_id, output_file, settings_json, code"


def _clusters():
    spec = importlib.util.spec_from_file_location("mace_test_clusters", DOCKER / "clusters.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def skip_reason(env=None):
    """Why the live cases cannot run here; None when they can (``CI`` first, then the opt-in)."""
    env = os.environ if env is None else env
    if env.get("CI"):
        return "CI is set: the local queue's live cases never run in CI"
    if env.get(OPT_IN) != "1":
        return f"opt-in: set {OPT_IN}=1 to run jobs through MACE's local queue on this machine"
    return None


def _toml(doc, prefix=""):
    """``doc`` (tables of strings, numbers, booleans, lists of strings and tables) as TOML text."""
    lines, tables = [], []
    for key, value in doc.items():
        if isinstance(value, dict):
            tables.append((key, value))
        else:
            lines.append(f"{key} = {json.dumps(value)}")       # JSON's strings, numbers, booleans and lists are TOML's
    text = "".join(f"{l}\n" for l in lines)
    for key, value in tables:
        name = f"{prefix}{key}"
        text += f"\n[{name}]\n" + _toml(value, f"{name}.")
    return text


def code_site(code, env=None, extra=None):
    """(the site file's text for a case that runs ``code`` for real, None), or (None, why it cannot run here).

    The text is the local queue's settings of every case, the fragment ``MACE_LOCAL_QUEUE_LIVE_SITE`` names and
    then the case's own keys (``extra``)."""
    import tomllib
    env = os.environ if env is None else env
    path = env.get(CODES_SITE)
    if not path:
        return None, (f"set {CODES_SITE} to a site.toml fragment that says how this machine runs {code} "
                      f"([modules] {code}, or [{code}] bin_dir)")
    try:
        doc = tomllib.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None, f"{path} ({CODES_SITE}) cannot be read as TOML"
    if code not in (doc.get("modules") or {}) and "bin_dir" not in (doc.get(code) or {}):
        return None, f"{path} names neither [modules] {code} nor [{code}] bin_dir: the {code} case does not run"
    merged = tomllib.loads(SITE)
    for layer in (doc, extra or {}):
        for table, values in layer.items():
            merged.setdefault(table, {}).update(values)
    return _toml(merged), None


# ------------------------------------------------------------------ what runs everywhere
def test_skip_reasons():
    assert skip_reason({}) == ("opt-in: set MACE_LOCAL_QUEUE_LIVE=1 to run jobs through MACE's local queue on this "
                               "machine")
    assert skip_reason({OPT_IN: "0"}) == skip_reason({})
    assert skip_reason({OPT_IN: "1", "CI": "true"}) == "CI is set: the local queue's live cases never run in CI"
    assert skip_reason({"CI": "1"}) == "CI is set: the local queue's live cases never run in CI"
    assert skip_reason({OPT_IN: "1"}) is None


def test_code_site_fragment(tmp_path):
    """Which fragment lets a code's case run, and the site file a case gets from it."""
    assert code_site("qe", {}) == (None, "set MACE_LOCAL_QUEUE_LIVE_SITE to a site.toml fragment that says how "
                                         "this machine runs qe ([modules] qe, or [qe] bin_dir)")
    frag = tmp_path / "site.toml"
    frag.write_text('[modules]\nlammps = ["LAMMPS/1"]\n')
    env = {CODES_SITE: str(frag)}
    assert code_site("qe", env)[1] == (f"{frag} names neither [modules] qe nor [qe] bin_dir: the qe case does not "
                                       "run")
    text, why = code_site("lammps", env, {"scheduler": {"backend": "pbs"}, "lammps": {"gpus": 0}})
    assert why is None
    import tomllib
    # the case's own keys win over the fragment's, table by table
    assert tomllib.loads(text) == {"scheduler": {"backend": "pbs", "none": {"cores": 2}},
                                   "modules": {"lammps": ["LAMMPS/1"]}, "lammps": {"gpus": 0}}
    frag.write_text('[qe]\nbin_dir = "/opt/qe/bin"\npseudo_root = "/opt/pseudo"\n')
    text, why = code_site("qe", env, {"qe": {"pools": 1}})
    assert why is None and tomllib.loads(text)["qe"] == {"bin_dir": "/opt/qe/bin", "pseudo_root": "/opt/pseudo",
                                                          "pools": 1}
    assert code_site("qe", {CODES_SITE: str(tmp_path / "missing.toml")})[1] == (
        f"{tmp_path / 'missing.toml'} (MACE_LOCAL_QUEUE_LIVE_SITE) cannot be read as TOML")


def _install_stub(root):
    """tests/docker/stub_install.sh into ``root`` (as the images run it into /): $EBROOTCRYSTAL and the folder of
    its mpirun."""
    env = {"PATH": os.environ.get("PATH", os.defpath), "MACE_STUB_PREFIX": str(root),
           "MACE_STUB_SCRIPT": str(DOCKER / "stub_crystal.py"), "MACE_STUB_PYTHON": sys.executable}
    p = subprocess.run(["sh", str(DOCKER / "stub_install.sh")], env=env, capture_output=True, text=True, timeout=60)
    assert p.returncode == 0, p.stderr
    return root / "opt" / "crystal-stub", root / "usr" / "local" / "bin"


def test_stub_installs_into_a_folder_and_replays_through_its_mpirun(tmp_path):
    ebroot, bin_dir = _install_stub(tmp_path / "stub")
    for prog in ("Pcrystal", "Pproperties"):
        assert os.access(ebroot / "bin" / prog, os.X_OK), prog
    work = tmp_path / "work"
    work.mkdir()
    shutil.copyfile(SP_DECK, work / "INPUT")
    env = {"PATH": os.environ.get("PATH", os.defpath), "MACE_STUB_LOG": str(tmp_path / "stub.log")}
    p = subprocess.run([str(bin_dir / "mpirun"), "-n", "2", str(ebroot / "bin" / "Pcrystal")], cwd=str(work), env=env,
                       capture_output=True, timeout=120)
    assert p.returncode == 0, p.stderr
    from mace.codes.crystal import classify
    out = tmp_path / "diamond_sp.out"
    out.write_bytes(p.stdout)
    assert classify.categorize_output_file(out) == ("completesp", "diamond_sp")
    assert "replayed calc=SP " in (tmp_path / "stub.log").read_text()
    # nothing was written outside the folder: the image's own paths are not this machine's
    assert not (tmp_path / "stub" / "shared").exists()


# ------------------------------------------------------------------ the live cases (opt-in)
@pytest.fixture(scope="module")
def system_bin(tmp_path_factory):
    """/usr/bin and /bin as links, without any job scheduler's commands (a cluster's node has them there)."""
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
    return d


class Live:
    """One case's world: homes, site file, queue folder, scratch, the stub CRYSTAL and the scheduler stand-ins."""

    def __init__(self, tmp_path, system_bin, shims=SHIMS, site=SITE, real_code=False):
        self.c = _clusters()
        self.root = tmp_path
        for d in ("home", "xdg", "cache", "data", "tmp", "scratch", "work"):
            (tmp_path / d).mkdir()
        (tmp_path / "site.toml").write_text(site)
        self.forbidden = tmp_path / "forbidden.log"
        shim_dir = self.c.write_shims(tmp_path / "shims", self.forbidden, shims)
        ebroot, stub_bin = _install_stub(tmp_path / "stub")
        self.queue = tmp_path / "q"
        self.work = tmp_path / "work"
        path = os.pathsep.join([str(shim_dir), str(stub_bin), os.path.dirname(sys.executable), str(system_bin)])
        found = {t: shutil.which(t, path=path) for t in SCHEDULER_TOOLS}
        assert {t for t, where in found.items() if where} == set(shims), found
        self.env = {
            "HOME": str(tmp_path / "home"), "PATH": path, "USER": "tester", "LOGNAME": "tester", "LANG": "C.UTF-8",
            "MACE_SITE_CONFIG": str(tmp_path / "site.toml"), "MACE_SITE_GROUP_CONFIG": "none",
            "MACE_MODULES_NO_PROFILE": "1", "MACE_VERSION_PROBE": "0", "MACE_FOLDER_SETTINGS": "none",
            "MACE_NO_BANNER": "1", "XDG_CONFIG_HOME": str(tmp_path / "xdg"), "XDG_CACHE_HOME": str(tmp_path / "cache"),
            "XDG_DATA_HOME": str(tmp_path / "data"), "MACE_LOCAL_QUEUE_DIR": str(self.queue),
            "TMPDIR": str(tmp_path / "tmp"), "SCRATCH": str(tmp_path / "scratch"), "EBROOTCRYSTAL": str(ebroot),
            "MACE_SLURM_CONF_PATHS": str(tmp_path / "no-slurm.conf"), "PYTHONDONTWRITEBYTECODE": "1"}
        if real_code:
            # the site's modules are read and loaded as the user's shell would; a user base outside the case's
            # home (the packages of the Python a job's completion callback loads) is kept when this run names one
            del self.env["MACE_MODULES_NO_PROFILE"]
            if os.environ.get("PYTHONUSERBASE"):
                self.env["PYTHONUSERBASE"] = os.environ["PYTHONUSERBASE"]
        self.transcript = []

    def mace(self, *args, cwd=None, stdin=""):
        argv = [sys.executable, str(MACE_CLI), "--no-banner", *map(str, args)]
        t0 = time.monotonic()
        p = subprocess.run(argv, cwd=str(cwd or self.work), env=self.env, input=stdin, capture_output=True,
                           text=True, timeout=600)
        self.transcript.append(f"$ mace {shlex.join(map(str, args))}   (in {cwd or self.work})\n"
                               f"# rc={p.returncode} {time.monotonic() - t0:.1f} s\n{p.stdout}{p.stderr}")
        return p

    def note(self, text):
        self.transcript.append(f"# {text}\n")

    def jobs(self):
        f = self.queue / "queue.json"
        return json.loads(f.read_text()) if f.is_file() else {"jobs": [], "runner": None}

    def wait(self, n, what):
        """Until ``n`` jobs have ended, none is pending or running and the runner has exited (bounded)."""
        t0 = time.monotonic()
        while True:
            q = self.jobs()
            live = [e for e in q["jobs"] if e["state"] in ("PENDING", "RUNNING")]
            ended = [e for e in q["jobs"] if e["state"] not in ("PENDING", "RUNNING")]
            if len(ended) >= n and not live and not q.get("runner"):
                self.note(f"{what}: {[(e['id'], e['name'], e['state']) for e in q['jobs']]} after "
                          f"{time.monotonic() - t0:.0f} s")
                return q["jobs"]
            assert time.monotonic() - t0 < n * JOB_TIMEOUT_S, f"{what}: not within {n * JOB_TIMEOUT_S} s: {q}"
            time.sleep(0.5)

    def rows(self):
        rows = []
        for db in sorted(self.work.rglob("materials.db")):
            con = sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=30)
            con.row_factory = sqlite3.Row
            try:
                if not con.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='calculations'").fetchone():
                    continue
                materials = [r[0] for r in con.execute("SELECT material_id FROM materials ORDER BY material_id")]
                for r in con.execute(f"SELECT {COLUMNS} FROM calculations ORDER BY created_at"):
                    rows.append({**dict(r), "db": str(db), "materials": materials})
            finally:
                con.close()
        self.note(f"rows: {json.dumps(rows)}")
        return rows

    def stop(self):
        """Teardown: cancel what is left and wait for the runner and the jobs (bounded); none may survive."""
        from mace.submission.scheduler import local
        q = self.jobs()
        live = [e["id"] for e in q["jobs"] if e["state"] in ("PENDING", "RUNNING")]
        if live:
            local.cancel(live, {"MACE_LOCAL_QUEUE_DIR": str(self.queue), "PATH": os.defpath})
        pids = [e.get("pid") for e in q["jobs"]] + [(q.get("runner") or {}).get("pid")]
        end = time.monotonic() + 60
        while time.monotonic() < end:
            q = self.jobs()
            pids.append((q.get("runner") or {}).get("pid"))
            if not q.get("runner") and not any(_alive(p) for p in pids):
                return []
            time.sleep(0.5)
        left = [p for p in pids if _alive(p)]
        for p in left:
            os.kill(int(p), signal.SIGTERM)       # this case's own runner or job, by its exact pid
        return left

    def check_row(self, row, job, calc_type, bucket):
        """One stored calculation: completed, of ``calc_type``, under the local queue's job id (COMPLETED there),
        its output a finished run of that type, and its job's own output holding the completion step for it."""
        from mace.codes.crystal import classify
        assert (row["calc_type"], row["status"]) == (calc_type, "completed"), row
        assert row["material_id"] == "diamond" and row["materials"] == ["diamond"], row
        assert row["slurm_job_id"] == job["id"] and job["state"] == "COMPLETED" and job["rc"] == 0, (row, job)
        assert job["cores"] == 2, job           # 32 asked by the job script, [scheduler.none] cores = 2 granted
        out = Path(row["output_file"])
        assert classify.categorize_output_file(out) == (bucket, out.stem)
        log = Path(job["out"]).read_text(errors="replace")
        self.transcript.append(f"$ cat {job['out']}\n{log}")
        # the completion callback that handled this row (the job script's own, at the end of the job) ...
        callback = log[log.index("=== Queue Manager Callback (completion)"):]
        assert row["calc_id"] in callback, callback[-2000:]
        # ... run to its end, and the only one: the local queue runs no second step after a job that ran its own
        # (F456-37; P5-J saw two per job and pinned them here)
        assert "=== Callback Complete ===" in callback, callback[-2000:]
        assert log.count("=== Queue Manager Callback (completion)") == 1, log[-3000:]
        assert f"mace local queue: the completion step after job {job['id']} " not in log, log[-3000:]
        stub_log = (out.parent / "stub_crystal.log").read_text()
        assert f"replayed calc={calc_type} " in stub_log and f"SLURM_JOB_ID={job['id']}\n" in stub_log, stub_log
        assert "SLURM_NTASKS=2\n" in stub_log, stub_log
        return callback


def _alive(pid):
    if not pid:
        return False
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    try:
        return Path(f"/proc/{int(pid)}/stat").read_text().rsplit(")", 1)[-1].split()[0] != "Z"
    except OSError:
        return True


@contextlib.contextmanager
def _world(tmp_path, system_bin, shims=SHIMS, require_no_calls=True, code=None, extra=None):
    """One live case's world (skipping without the opt-in); ``code``: a case that runs that code for real, with
    the site settings of ``code_site`` (skipping when this run does not say how the machine runs it)."""
    reason = skip_reason()
    if reason:
        pytest.skip(reason)
    site = SITE
    if code:
        site, reason = code_site(code, extra=extra)
        if reason:
            pytest.skip(reason)
    world = Live(tmp_path, system_bin, shims, site, real_code=bool(code))
    failed = True
    try:
        yield world
        failed = False
    finally:
        left = world.stop()
        calls = world.c.forbidden_calls(world.forbidden)
        world.note(f"scheduler commands called during the case: {calls or 'none'}")
        world.note(f"processes left after the case: {left or 'none'}")
        folder = Path(os.environ.get("MACE_CLUSTER_TRANSCRIPTS") or tmp_path)
        folder.mkdir(parents=True, exist_ok=True)
        name = os.environ.get("PYTEST_CURRENT_TEST", "case").split("::")[-1].split(" ")[0]
        (folder / f"local-queue-{name}-{time.strftime('%Y%m%d-%H%M%S')}.log").write_text("".join(world.transcript))
        if not failed:
            assert not left, f"local-queue processes outlived their case: {left}"
            # a scheduler call outside the configured backend
            assert not calls or not require_no_calls, \
                f"a job scheduler's command was called under backend none: {calls}"


@pytest.fixture
def live(tmp_path, system_bin):
    with _world(tmp_path, system_bin) as world:
        yield world


@pytest.fixture
def live_with_slurm_reads(tmp_path, system_bin):
    # the case itself reads the log
    with _world(tmp_path, system_bin, SHIMS + SLURM_READS, require_no_calls=False) as world:
        yield world


def test_live_single_job_is_stored(live):
    shutil.copyfile(SP_DECK, live.work / SP_DECK.name)
    p = live.mace("submit", SP_DECK.name, "--track", "--walltime", "0:10:00", "--yes")
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    assert "Submitted 1/1 tracked calculation(s)" in p.stdout
    jobs = live.wait(1, "the SP job")
    rows = live.rows()
    assert len(jobs) == 1 and len(rows) == 1, (jobs, rows)
    live.check_row(rows[0], jobs[0], "SP", "completesp")
    assert rows[0]["db"] == str(live.work / "materials.db")
    assert f"Job ID(s): {jobs[0]['id']}" in p.stdout
    live.mace("database", "--action", "calculations", "--material-id", "diamond", "--db-path", "materials.db")


def test_live_two_step_workflow_progresses(live):
    (live.work / "in").mkdir()
    shutil.copyfile(OPT_DECK, live.work / "in" / OPT_DECK.name)
    (live.work / "spec.json").write_text(json.dumps(
        {"version": 1, "inputs": {"type": "d12", "files": [f"in/{OPT_DECK.name}"]}, "sequence": ["OPT", "SP"]}))
    p = live.mace("workflow", "--spec", "spec.json", "--write-plan", "--json")
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    doc = json.loads(p.stdout)
    assert doc["ok"] and doc["sequence"] == ["OPT", "SP"], doc
    launch = doc["launch"]
    assert launch[:3] == ["mace", "submit", "--progress-plan"]
    # the launch command the plan names, as the user would run it
    p = live.mace(*launch[1:], stdin="y\n" * 20)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    jobs = live.wait(2, "the OPT and SP jobs")
    rows = live.rows()
    assert [r["calc_type"] for r in rows] == ["OPT", "SP"] and len(jobs) == 2, (jobs, rows)
    by_id = {e["id"]: e for e in jobs}
    opt, sp = rows
    opt_callback = live.check_row(opt, by_id[opt["slurm_job_id"]], "OPT", "complete")
    # the SP was made and queued by the OPT job's own completion callback
    assert sp["calc_id"] in opt_callback, opt_callback[-3000:]
    live.check_row(sp, by_id[sp["slurm_job_id"]], "SP", "completesp")
    assert opt["slurm_job_id"] != sp["slurm_job_id"] and opt["db"] == sp["db"]
    assert json.loads(sp["settings_json"] or "{}").get("parent_calc_id") == opt["calc_id"], sp
    # the SP deck is the one MACE wrote from the OPT's output: a 3D CRYSTAL deck with no optimization block
    sp_deck = Path(sp["output_file"]).with_suffix(".d12").read_text()
    assert sp_deck.splitlines()[1].strip() == "CRYSTAL" and "OPTGEOM" not in sp_deck.split()
    live.mace("workflow", "--status", doc["workflow_id"], cwd=live.work / "in")
    live.mace("database", "--action", "calculations", "--material-id", "diamond", "--tree", "--db-path", opt["db"],
              cwd=live.work / "in")


def test_live_backend_none_runs_no_slurm_read(live_with_slurm_reads):
    live = live_with_slurm_reads
    shutil.copyfile(SP_DECK, live.work / SP_DECK.name)
    p = live.mace("submit", SP_DECK.name, "--track", "--walltime", "0:10:00", "--yes")
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    jobs = live.wait(1, "the SP job")
    assert [e["state"] for e in jobs] == ["COMPLETED"], jobs
    assert live.c.forbidden_calls(live.forbidden) == []


# ------------------------------------------------------------------ the real codes (opt-in, with a site fragment)
QE_FLAGS = ("--calc-type", "SP", "--method-functional", "PBE", "--method-dispersion", "none")


def _convert(live, code, *flags):
    """``mace convert --code <code> --batch`` of the suite's diamond CIF in the case's folder: the input's path."""
    suffix = {"qe": ".pwi", "lammps": ".lmp"}[code]
    shutil.copyfile(DIAMOND_CIF, live.work / "diamond.cif")
    p = live.mace("convert", "--code", code, "--batch", *flags, "diamond.cif")
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    made = sorted(live.work.glob(f"*{suffix}"))
    assert len(made) == 1, [f.name for f in live.work.iterdir()]
    return made[0]


def _run_code_job(live, deck):
    """``mace submit <input> --track --yes`` through the local queue: (the job's queue entry, its row, its own
    output)."""
    p = live.mace("submit", deck.name, "--track", "--walltime", "0:10:00", "--yes")
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    jobs = live.wait(1, f"the {deck.suffix} job")
    rows = live.rows()
    assert len(jobs) == 1 and len(rows) == 1, (jobs, rows)
    log = Path(jobs[0]["out"]).read_text(errors="replace")
    live.transcript.append(f"$ cat {jobs[0]['out']}\n{log}")
    return jobs[0], rows[0], log


def _tail(live, path, lines=25):
    """The program's own output (its last lines go to the transcript)."""
    text = Path(path).read_text(errors="replace")
    live.transcript.append(f"$ tail -n {lines} {Path(path).name}\n" + "".join(
        f"{l}\n" for l in text.splitlines()[-lines:]))
    return text


def _check_code_row(job, row, log, code):
    assert job["cores"] == 2 and job["rc"] == 0 and job["state"] == "COMPLETED", job
    assert (row["calc_type"], row["status"], row["code"]) == ("SP", "completed", code), row
    assert row["slurm_job_id"] == job["id"] and row["material_id"] == "diamond", row
    callback = log[log.index("=== Queue Manager Callback (completion)"):]
    assert row["calc_id"] in callback, callback[-2000:]
    assert "=== Callback Complete ===" in callback, callback[-2000:]
    # one completion step per job (F456-37): the job's own, none from the local queue after it
    assert log.count("=== Queue Manager Callback (completion)") == 1, log[-3000:]
    assert f"mace local queue: the completion step after job {job['id']} " not in log, log[-3000:]


def test_live_qe_single_point_is_stored(tmp_path, system_bin):
    """pw.x through the local queue. ``[qe] pools = 1``: the job runs on the two cores the queue grants."""
    with _world(tmp_path, system_bin, code="qe", extra={"qe": {"pools": 1}}) as live:
        deck = _convert(live, "qe", *QE_FLAGS)
        job, row, log = _run_code_job(live, deck)
        out = _tail(live, deck.with_suffix(".pwo"))
        # pw.x's own words for a converged SCF that ran to its end, on the two granted cores
        assert "convergence has been achieved" in out and "JOB DONE." in out, out[-3000:]
        assert "Number of MPI processes:                 2" in out, out[:3000]
        _check_code_row(job, row, log, "qe")


def test_live_qe_default_pools_fit_the_granted_cores(tmp_path, system_bin):
    """The pools MACE chose for the 32 tasks the job script asks for (MACE_NK=8) are lowered at run time to the 2
    cores the local queue grants, and the job log says so (F456-36; P5-J's strict xfail until FIX-P456h)."""
    with _world(tmp_path, system_bin, code="qe") as live:
        deck = _convert(live, "qe", *QE_FLAGS)
        job, row, log = _run_code_job(live, deck)
        _tail(live, deck.with_suffix(".pwo"))
        _check_code_row(job, row, log, "qe")
        assert "MACE: pw.x runs with 2 pools (-nk), not 8: the job has 2 MPI processes ([qe] pools sets the " \
               "pools)" in log.splitlines(), log[-3000:]


def test_live_lammps_single_point_is_stored(tmp_path, system_bin):
    with _world(tmp_path, system_bin, code="lammps") as live:
        deck = _convert(live, "lammps", "--calc-type", "SP")
        job, row, log = _run_code_job(live, deck)
        out = _tail(live, deck.with_suffix(".log"))
        assert "Total wall time:" in out, out[-3000:]           # LAMMPS's last line of a run that ended
        _check_code_row(job, row, log, "lammps")
