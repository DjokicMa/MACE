"""The submit surfaces and the scheduler texts at parity on every backend (1.1.7 review fixes).

* GUI Submit under an explicit ``[scheduler] backend = "none"`` submits as ``mace submit`` does there (the same
  ``scheduler.for_site`` backend: MACE's local queue, and the same job script); its preview queues nothing, writes
  no queue file and starts no process (the preview runs ``mace submit`` in a staged copy of the folder with the
  recording SLURM shim first on PATH; ``gui/submit.py``'s module rule "Preview == submit").
* The workflow builder's preview follows the same rule; its run submits to the local queue with the scripts the
  preview showed.
* The Submit dialog's local-queue facts are the ones ``mace submit`` prints after a submit (the core limit).
* The texts name the site's own scheduler: the ``--cancel`` help of ``mace workflow --help`` and ``run_mace.py``,
  the executor's "Monitor progress with:" hint (``queue_hint``) and ``WORKFLOW_MONITORING.md`` under the local queue,
  ``mace site check``'s scheduler item on PBS (in ``test_scheduler_pbs.py``). SLURM's texts are byte-equal to the
  base 65094be3's (the literals below were read there: ``workflow/executor.py:890-892`` and ``:2389-2410``).

Every local-queue child opts in as ``tests/test_scheduler_local.py`` does (its ``_env``: a queue folder in
``tmp_path``, a workstation host name, an isolated site file, no scheduler tool on PATH); the teardown of each queue
stops what is left (``queues``).
"""
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent / "gui"))
import guiharness as H  # noqa: E402
import submit_util as SU  # noqa: E402
from fake_slurm import FakeSlurm  # noqa: E402
from submit_util import norm  # noqa: E402
from test_scheduler_local import (SUITE_DIAMOND, _crystal_stubs, _env, _mace, _queue,  # noqa: E402,F401
                                  _system_bin, queues)

REPO = Path(__file__).resolve().parents[1]
NONE_SITE = '[scheduler]\nbackend = "none"\n[scheduler.none]\ncores = 1\n'
DIAMOND_CIF = SUITE_DIAMOND / "OPT" / "diamond_opt.cif"
# the base's SLURM texts (workflow/executor.py:890-892 and the WORKFLOW_MONITORING.md section, at 65094be3)
SLURM_MONITOR_LINES = "Monitor progress with:\n  mace monitor --status\n  squeue -u $USER\n"
SLURM_MD_SECTION = ("### Check SLURM Queue\n```bash\n# View your running jobs\nsqueue -u $USER\n\n"
                    "# View jobs for this workflow\nsqueue -u $USER | grep workflow_\n```\n")
LOCAL_MD_SECTION = ("### Check the Job Queue\n```bash\n# View your queued and running jobs (MACE's local queue)\n"
                    "mace status\n```\n")
CANCEL_WORDS ="cancel its own queued/running jobs with the site's scheduler"


class NoneServed(SU.Served):
    """A real `mace gui` on a machine whose site names MACE's local queue (no SLURM, no fake SLURM)."""

    def __init__(self, tmp, env):
        self.tmp = Path(tmp)
        self.root = self.tmp / "proj"
        self.root.mkdir(parents=True, exist_ok=True)
        self.fake = None
        self.env = dict(env)
        self.proc, self.base, _ = H.start_server(self.root, self.tmp / "xdg", MACE_GUI_TEST_HOOKS="1",
                                                 MACE_GUI_NO_WARMUP="1", **self.env)


@pytest.fixture
def none_srv(tmp_path, queues):
    env = _env(tmp_path, site_text=NONE_SITE)
    queues(env["MACE_LOCAL_QUEUE_DIR"])
    s = NoneServed(tmp_path, env)
    s.decks("decks", ["mat1_sp"])
    yield s
    s.stop()


def _tree(p):
    """Every file and folder below ``p`` with its size and modification time (None: ``p`` does not exist)."""
    p = Path(p)
    if not p.exists():
        return None
    return sorted((x.relative_to(p).as_posix(), x.is_dir(), 0 if x.is_dir() else x.stat().st_size,
                   0 if x.is_dir() else x.stat().st_mtime_ns) for x in p.rglob("*"))


def _procs():
    """pid -> command line of every process this test can see."""
    out = {}
    for d in Path("/proc").iterdir():
        if d.name.isdigit():
            try:
                out[d.name] = (d / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
            except OSError:
                pass
    return out


def _new_queue_processes(before, where, *markers):
    """The processes started since ``before`` that work below ``where`` (their working folder: the queue's runner
    runs in its queue folder, a job in its deck's folder) and whose command line names one of ``markers``; other
    users' and other tests' processes on the machine are not this test's."""
    found = []
    for pid, c in _procs().items():
        if pid in before or not any(m in c for m in markers):
            continue
        try:
            cwd = Path(os.readlink(f"/proc/{pid}/cwd"))
        except OSError:
            continue
        if cwd == Path(where) or Path(where) in cwd.parents:
            found.append(c)
    return found


def _caps(srv):
    st, _, caps = srv.req("api/submit/capabilities")
    assert st == 200, caps
    return caps["scheduler"]


# ------------------------------------------------------------------ 1. GUI Submit under an explicit none
def test_gui_submit_under_explicit_none_previews_the_script_mace_submit_writes(none_srv, tmp_path):
    srv = none_srv
    sch = _caps(srv)
    # base: can_submit False, "the site sets [scheduler] backend = none, and the preview cannot stand in ..."
    assert (sch["name"], sch["can_submit"], sch["reason"]) == ("none", True, ""), sch
    st, prev = srv.preview(["decks"], options={"walltime": "0:30:00"})
    assert st == 200 and prev["code"] == 0, prev.get("cli_log") or prev
    assert prev["scripts"], prev
    twin = tmp_path / "twin"
    shutil.copytree(srv.root / "decks", twin / "decks")
    r = _mace(srv.env, "submit", "--nosubmit", "--walltime", "0:30:00", "decks", cwd=twin)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    for rel, text in prev["scripts"].items():
        assert norm(text, srv.root) == norm((twin / "decks" / Path(rel).name).read_text(), twin), rel
    assert "#SBATCH -t 0:30:00" in prev["scripts"]["decks/mat1_sp.sh"]


def test_a_preview_under_explicit_none_queues_nothing(none_srv, tmp_path):
    srv = none_srv
    qdir = Path(srv.env["MACE_LOCAL_QUEUE_DIR"])
    assert _caps(srv)["can_submit"] is True
    before_q, before_root, before = _tree(qdir), _tree(srv.root), _procs()
    st, prev = srv.preview(["decks"])
    assert st == 200 and prev["code"] == 0, prev.get("cli_log") or prev
    q = _queue(srv.env)
    assert q["jobs"] == [] and not q.get("runner"), q                  # (i) no job queued, no runner record
    assert _tree(qdir) == before_q                                      # (ii) no queue file written
    assert _tree(srv.root) == before_root                               # nothing beside the decks either
    assert not list((tmp_path / "cache" / "mace" / "queue").glob("local-*"))   # nor the default queue folder
    assert _new_queue_processes(before, tmp_path.resolve(), "scheduler/local.py run", "mat1_sp") == []   # (iii) no process


def test_gui_submit_under_explicit_none_lands_in_the_local_queue_as_mace_submit_does(none_srv, tmp_path):
    srv = none_srv
    sch = _caps(srv)
    assert sch["can_submit"] is True
    st, prev = srv.preview(["decks/mat1_sp.d12"])
    assert st == 200 and prev["code"] == 0, prev.get("cli_log") or prev
    st, res = srv.run(prev["preview_id"])
    assert st == 200 and res["code"] == 0, res
    assert res["job_ids"] and res["script_drift"] == [], res
    jobs = _queue(srv.env)["jobs"]
    assert [(j["id"], j["name"]) for j in jobs] == [(res["job_ids"][0], "mat1_sp")], jobs
    assert Path(jobs[0]["cwd"]).resolve() == (srv.root / "decks").resolve(), jobs
    # the facts the dialog's Site row shows under the local queue are the ones mace submit prints after a submit
    twin = tmp_path / "twin"
    shutil.copytree(srv.root / "decks", twin / "decks", ignore=shutil.ignore_patterns("*.sh", "*.out", "*.o"))
    r = _mace(srv.env, "submit", "decks/mat1_sp.d12", cwd=twin)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    n = sch["cores"]
    assert n == 1 and sch.get("cores_source") == "[scheduler.none] cores", sch
    assert f"Queued on this machine (MACE's local queue, at most {n} core at once)" in r.stdout, r.stdout[-3000:]


# ------------------------------------------------------------------ 2. the workflow builder's preview under none
def _wf_draft():
    return {"inputs": {"type": "cif", "files": ["wf/diamond.cif"]}, "label": "e2e", "template": None,
            "sequence": ["OPT", "SP"], "steps": {}, "execution": {}}


def test_the_workflow_builders_preview_under_explicit_none_queues_nothing_and_its_run_does(none_srv, tmp_path):
    pytest.importorskip("ase", reason="the workflow builder reads CIF files with ASE")
    pytest.importorskip("spglib", reason="the workflow builder reads CIF files with spglib")
    srv = none_srv
    (srv.root / "wf").mkdir()
    shutil.copyfile(DIAMOND_CIF, srv.root / "wf" / "diamond.cif")
    qdir = Path(srv.env["MACE_LOCAL_QUEUE_DIR"])
    gen = srv.req("api/info")[2]["root_gen"]
    before_q, before = _tree(qdir), _procs()
    st, prev = srv.task_result(srv.req("api/workflow/preview", {"root_gen": gen, "draft": _wf_draft(), "wait": 60}),
                               timeout=600)
    assert st == 200, prev
    # base: the launch inside the preview's copy queued the first step in the real local queue
    q = _queue(srv.env)
    assert q["jobs"] == [] and not q.get("runner"), q
    assert _tree(qdir) == before_q
    assert _new_queue_processes(before, tmp_path.resolve(), "scheduler/local.py run", "diamond") == []
    assert prev["code"] == 0 and not prev.get("refused"), prev.get("cli_log") or prev
    assert [s["material_id"] for s in prev["first_step"]] == ["diamond"], prev["first_step"]
    # the run: the same launch in the folder, through the local queue, with the scripts the preview showed
    gen = srv.req("api/info")[2]["root_gen"]
    r = srv.req("api/workflow/run", {"root_gen": gen, "preview_id": prev["preview_id"]})
    st, res = (r[0], r[2]) if r[0] in (400, 403, 409) else srv.task_result(r, timeout=600)
    assert st == 200 and res["code"] == 0, res
    assert res["script_drift"] == [], res["script_drift"]
    jobs = _queue(srv.env)["jobs"]
    assert [j["name"] for j in jobs] == ["diamond"] and res["job_ids"] == [j["id"] for j in jobs], (jobs, res)


# ------------------------------------------------------------------ 3. no preview reaches a submit command, on any backend
# Each backend's submit commands are recording fakes on PATH (tests/fake_slurm.py, tests/fake_pbs.py; MACE's local
# queue is a queue folder in tmp_path): one recorded state change during a preview fails the case. The real run then
# submits once, with the job scripts the preview showed (script drift empty).
BACKENDS = ["slurm", "pbs-auto", "pbs-explicit", "none-explicit", "none-auto"]
STATE_CHANGES = {"slurm": ("sbatch", "scancel", "scontrol", "sacctmgr"),
                 "pbs": ("qsub", "qdel", "qrls", "qhold", "qalter", "qsig", "qrerun", "qmove")}


def _backend(tmp_path, where):
    """(env, the recorded state changes of the backend's fake (a callable), the local queue's folder or None)."""
    from fake_pbs import FakePbs
    from test_scheduler_pbs import _env as pbs_env
    if where == "slurm":
        fake = FakeSlurm(tmp_path / "fs")
        env = _env(tmp_path, front=(fake.bindir,))
        env.update({k: fake.env[k] for k in ("FAKE_SLURM_STATE", "FAKE_SLURM_LOG", "FAKE_SLURM_HOOK_LOG")})
        # the reads change nothing: sbatch --test-only, scontrol show, sacctmgr show/list (the preview shim's own rule)
        def changes():
            out = []
            for c in fake.calls():
                words = [a for a in c["argv"][1:] if not a.startswith("-")]
                if c["tool"] in STATE_CHANGES["slurm"] and "--test-only" not in c["argv"] \
                        and words[:1] not in (["show"], ["list"]):
                    out.append(c)
            return out
        return env, changes, None
    if where.startswith("pbs"):
        fake = FakePbs(tmp_path / "fp")
        env = pbs_env(tmp_path, fake, site_text='[scheduler]\nbackend = "pbs"\n' if where == "pbs-explicit" else "")
        return env, lambda: [c for c in fake.calls() if c["tool"] in STATE_CHANGES["pbs"]], None
    env = _env(tmp_path, site_text=NONE_SITE if where == "none-explicit" else "[scheduler.none]\ncores = 1\n")
    return env, lambda: [], env["MACE_LOCAL_QUEUE_DIR"]


@pytest.mark.parametrize("where", BACKENDS)
def test_no_preview_reaches_a_submit_command_and_the_run_submits_what_it_showed(tmp_path, queues, where):
    env, changes, qdir = _backend(tmp_path, where)
    if qdir:
        queues(qdir)
    srv = NoneServed(tmp_path, env)
    try:
        srv.decks("decks", ["mat1_sp"])
        assert _caps(srv)["can_submit"] is True
        before_q, before = _tree(qdir) if qdir else None, _procs()
        st, prev = srv.preview(["decks/mat1_sp.d12"])
        assert st == 200 and prev["code"] == 0, prev.get("cli_log") or prev
        # base, explicit PBS: the preview's mace submit ran the real qsub
        assert changes() == [], changes()
        if qdir:
            assert _queue(env)["jobs"] == [] and _tree(qdir) == before_q
        assert _new_queue_processes(before, tmp_path.resolve(), "scheduler/local.py run", "mat1_sp") == []
        assert "decks/mat1_sp.sh" in prev["scripts"], prev["scripts"]
        st, res = srv.run(prev["preview_id"])
        assert st == 200 and res["code"] == 0 and res["job_ids"], res
        # base, PBS under auto: the preview showed SLURM's header, the run wrote PBS's
        assert res["script_drift"] == [], res["script_drift"]
        if qdir:
            assert [j["name"] for j in _queue(env)["jobs"]] == ["mat1_sp"]
        else:
            assert [c["argv"][0] for c in changes()] == (["sbatch"] if where == "slurm" else ["qsub"]), changes()
    finally:
        srv.stop()


@pytest.mark.parametrize("where", ["slurm", "pbs-auto", "pbs-explicit"])
def test_the_workflow_builders_preview_reaches_no_submit_command(tmp_path, where):
    pytest.importorskip("ase", reason="the workflow builder reads CIF files with ASE")
    pytest.importorskip("spglib", reason="the workflow builder reads CIF files with spglib")
    env, changes, _ = _backend(tmp_path, where)
    srv = NoneServed(tmp_path, env)
    try:
        (srv.root / "wf").mkdir()
        shutil.copyfile(DIAMOND_CIF, srv.root / "wf" / "diamond.cif")
        gen = srv.req("api/info")[2]["root_gen"]
        st, prev = srv.task_result(srv.req("api/workflow/preview", {"root_gen": gen, "draft": _wf_draft(),
                                                                     "wait": 60}), timeout=600)
        assert st == 200 and prev["code"] == 0 and not prev.get("refused"), prev.get("cli_log") or prev
        assert changes() == [], changes()
        shown = [s["material_id"] for s in prev["first_step"]]
        if where == "slurm":
            assert shown == ["diamond"], prev["first_step"]
        # on PBS the workflow's first step is not submitted, in the preview as in the run (the executor's per-material
        # script keeps SLURM's lines: "diamond.sh was written for SLURM ... write it again for this PBS site"); the
        # preview shows what the run does either way
        gen = srv.req("api/info")[2]["root_gen"]
        r = srv.req("api/workflow/run", {"root_gen": gen, "preview_id": prev["preview_id"]})
        st, res = (r[0], r[2]) if r[0] in (400, 403, 409) else srv.task_result(r, timeout=600)
        assert st == 200 and res["code"] == 0, res
        assert res["script_drift"] == [], res["script_drift"]
        assert len([c for c in changes() if c["argv"][0] in ("sbatch", "qsub")]) == len(shown), changes()
    finally:
        srv.stop()


def test_a_preview_where_auto_takes_the_local_queue_gets_the_unwritable_queue_folder_only(tmp_path):
    # the site names no backend ("auto"), and auto takes MACE's local queue here (no SLURM or PBS client, a usable
    # queue folder): the preview keeps the user's own site file (no staged copy; "auto" is not a backend's name) and
    # gets the queue folder no one can write (no account is built in, so none is handed over: PX-ACCT)
    from mace.gui import submit as gsub
    from mace.submission import scheduler, site as site_mod
    env = _env(tmp_path, site_text="[scheduler.none]\ncores = 1\n")
    assert scheduler.for_site(site_mod.load(env), env).name == "none"
    work = tmp_path / "work"
    work.mkdir()
    # a preview reads the site record and never writes it (PX-ACCT session 2.3, class S23-PREVIEW-ENV)
    assert gsub.preview_env(env, work) == {"MACE_LOCAL_QUEUE_DIR": os.path.join(os.devnull, "mace-preview-queue"),
                                           "MACE_SITE_RECORD_READ_ONLY": "1"}
    assert list(work.iterdir()) == []


def test_a_backend_that_declares_no_preview_gets_none(tmp_path, monkeypatch):
    # a registered backend without a way to keep a preview from running its jobs (Scheduler.preview empty) is
    # refused, as before it declared one: the person is sent to mace submit --nosubmit
    from mace.gui import submit as gsub
    from mace.submission import scheduler

    class NoPreview(scheduler.Scheduler):
        name, label = "nopreview", "a scheduler without a preview"

        def available(self, env=None):
            return True, ""

    monkeypatch.setitem(scheduler._REGISTRY, "nopreview", NoPreview())
    env = _env(tmp_path, site_text='[scheduler]\nbackend = "nopreview"\n')
    with pytest.raises(gsub.SubmitError, match="A preview cannot keep a scheduler without a preview from running "
                                               "these jobs yet; use mace submit --nosubmit"):
        gsub.preview_env(env, tmp_path)


# ------------------------------------------------------------------ 4. the --cancel help on every backend
def _pbs_env(tmp_path):
    from fake_pbs import FakePbs
    from test_scheduler_pbs import _env as pbs_env
    return pbs_env(tmp_path, FakePbs(tmp_path / "fp"))


@pytest.mark.parametrize("where", ["pbs", "none"])
def test_the_cancel_help_names_the_sites_scheduler(tmp_path, where):
    env = _pbs_env(tmp_path) if where == "pbs" else _env(tmp_path, site_text=NONE_SITE)
    env["COLUMNS"] = "100"
    outs = {"mace workflow --help": _mace(env, "workflow", "--help", cwd=tmp_path),
            "run_mace.py --help": subprocess.run([sys.executable, str(REPO / "mace" / "run_mace.py"), "--help"],
                                                 cwd=str(tmp_path), env=dict(env, PYTHONPATH=str(REPO)),
                                                 capture_output=True, text=True, timeout=300)}
    for name, r in outs.items():
        assert r.returncode == 0, (name, r.stdout[-2000:], r.stderr[-2000:])
        # the option's own row (the usage line names --cancel ID first)
        m = re.search(r"\n\s+--cancel ID\s(.*?)\n\s+--process", r.stdout, re.S)
        assert m, (name, r.stdout[-3000:])
        line = " ".join(m.group(1).split())
        assert CANCEL_WORDS in line and "scancel" not in line, (name, line)


# ------------------------------------------------------------------ 5. the monitor hint and WORKFLOW_MONITORING.md
def _hint_env(monkeypatch, env):
    for k, v in env.items():
        monkeypatch.setenv(k, v)


def test_queue_hint_under_the_local_queue_is_empty_and_none_under_slurm(tmp_path, monkeypatch):
    from mace.submission.scheduler import queue_hint
    _hint_env(monkeypatch, _env(tmp_path, site_text=NONE_SITE))
    assert queue_hint() == ""                    # base: the local queue's own "python .../local.py list"
    s = tmp_path / "slurm"
    s.mkdir()
    fake = FakeSlurm(s / "fs")
    _hint_env(monkeypatch, _env(s, front=(fake.bindir,)))
    assert queue_hint() is None                  # SLURM: the texts name squeue, as at the base


def _cif_workflow(t, env):
    """A CIF workflow (OPT then SP) launched as a user does: mace workflow --spec --write-plan, then the
    ``mace workflow --execute`` it prints (the executor converts the CIF and submits the first step)."""
    pytest.importorskip("ase", reason="the executor converts CIF files with ASE")
    pytest.importorskip("spglib", reason="the executor converts CIF files with spglib")
    (t / "in").mkdir()
    shutil.copyfile(DIAMOND_CIF, t / "in" / "diamond.cif")
    (t / "spec.json").write_text(json.dumps({"version": 1, "inputs": {"type": "cif", "files": ["in/diamond.cif"]},
                                             "template": "opt_sp"}))
    r1 = _mace(env, "workflow", "--spec", "spec.json", "--write-plan", "--json", cwd=t)
    assert r1.returncode == 0, r1.stdout[-2000:] + r1.stderr[-2000:]
    launch = json.loads(r1.stdout)["launch"]
    assert launch[1:3] == ["workflow", "--execute"], launch
    r2 = _mace(env, *[str(a) for a in launch[1:]], cwd=t, stdin="y\n" * 20)
    assert r2.returncode == 0, r2.stdout[-3000:] + r2.stderr[-3000:]
    mds = sorted(t.rglob("WORKFLOW_MONITORING.md"))
    assert len(mds) == 1, (mds, r2.stdout[-3000:])
    return r2.stdout, mds[0].read_text()


def _monitor_lines(out):
    i = out.index("Monitor progress with:")
    return "\n".join(out[i:].splitlines()[:3]) + "\n"


def test_the_workflow_hints_under_the_local_queue_name_mace_status(tmp_path, queues):
    t = tmp_path / "none"
    t.mkdir()
    env = _env(t, site_text=NONE_SITE, front=(_crystal_stubs(t),))
    env.update(MPIRUN_LOG=str(t / "mpirun.log"), EBROOTCRYSTAL=str(t / "cry"))
    queues(env["MACE_LOCAL_QUEUE_DIR"])
    out, md = _cif_workflow(t, env)
    assert _monitor_lines(out).startswith("Monitor progress with:\n  mace monitor --status\n"), out[-2000:]
    # base: "  /path/to/python /path/to/mace/submission/scheduler/local.py list", MACE's internal command
    assert "local.py" not in out and "squeue" not in _monitor_lines(out), _monitor_lines(out)
    assert "local.py" not in md and "squeue" not in md, md
    assert LOCAL_MD_SECTION in md, md


def test_the_workflow_hints_under_slurm_are_the_bases(tmp_path):
    t = tmp_path / "slurm"
    t.mkdir()
    fake = FakeSlurm(t / "fs")
    env = _env(t, front=(fake.bindir,))
    env.update({k: fake.env[k] for k in ("FAKE_SLURM_STATE", "FAKE_SLURM_LOG", "FAKE_SLURM_HOOK_LOG")})
    out, md = _cif_workflow(t, env)
    assert fake.calls("sbatch"), out[-2000:]
    assert _monitor_lines(out) == SLURM_MONITOR_LINES, out[-2000:]
    assert SLURM_MD_SECTION in md and "Check the Job Queue" not in md, md
