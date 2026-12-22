"""The rule of the paths a database names (``mace.utils.recorded_files``) where the GUI's work belongs to no request or
to another command: a kept connection after Open Folder, a worker process used for two folders, the Jobs panel's
settling of a recorded job, a submission and its preview, a run on this node, and a workflow's next step. Every route is
in ``test_recorded_paths_every_route_api.py``."""
import http.client
import json
import lzma
import shutil
import sqlite3
import threading
from pathlib import Path
from urllib.parse import urlsplit

import pytest

import guiharness as H
import recorded_reads as R
import submit_util as SU
from test_uxr2_TRK2_jobs_api import _seed, _status, _until

DIAMOND = H.REPO_ROOT / "examples" / "suite" / "2-dense-3d" / "diamond"


@pytest.fixture
def srv(tmp_path):
    s = SU.Served(tmp_path, {"sacct": {}}, MACE_SITE_CONFIG="none", MACE_GUI_ROOTS=str(tmp_path))
    yield s
    s.stop()


def test_a_kept_connection_takes_the_rule_of_the_folder_opened_meanwhile(srv, tmp_path):
    """A browser keeps its connections: the first request on one after Open Folder has the new folder's rule."""
    other = tmp_path / "other"
    other.mkdir()
    for d in (srv.root, other):
        (d / "own.txt").write_text(f"text of {d.name}\n")
    at = urlsplit(srv.base)
    kept = http.client.HTTPConnection(at.netloc, timeout=60)

    def read(path):
        kept.request("POST", at.path + "api/test/task", json.dumps({"job": "test.recorded", "path": str(path)}),
                     {"X-MACE-Token": H.TOKEN, "X-Requested-With": "mace-gui", "Content-Type": "application/json"})
        r = kept.getresponse()
        doc = json.loads(r.read())
        assert r.status in (200, 202), doc
        return srv.task_result((r.status, None, doc))[1]
    assert "text of proj" in json.dumps(read(srv.root / "own.txt"))
    st, _, got = srv.req("api/open-folder", {"path": str(other)})       # on another connection
    assert st == 200, got
    # the first request of the kept connection: the folder left is outside now, the new one is not
    assert "text of proj" not in json.dumps(read(srv.root / "own.txt"))
    assert "text of other" in json.dumps(read(other / "own.txt"))


def test_a_worker_process_used_for_two_folders_keeps_neither_rule(tmp_path, monkeypatch):
    from mace.gui import pool
    from mace.utils import recorded_files
    monkeypatch.setenv("MACE_GUI_TEST_HOOKS", "1")
    files = {}
    for name in ("a", "b"):
        (tmp_path / name).mkdir()
        files[name] = tmp_path / name / "own.txt"
        files[name].write_text(name)
    p = pool.Pool(lambda: 1, lambda *a: None)

    def read(name):
        return p.submit("test.recorded", {"path": str(files[name])}, 0).result(60)
    try:
        for folder, other in (("a", "b"), ("b", "a"), ("a", "b")):
            with recorded_files.only(recorded_files.InFolder(tmp_path / folder)):
                assert (read(folder), read(other)) == (folder, None)
        assert (read("a"), read("b")) == ("a", "b")          # no request: no rule
    finally:
        p.shutdown()


def test_settling_a_recorded_job_reads_no_output_outside_the_folder(srv, tmp_path):
    """A poll of the Jobs panel settles a recorded job that left the queue: the error it finds in the output is stored
    and shown. A row that records an output outside the folder is left as it is; one inside is settled."""
    db, out = srv.root / "materials.db", tmp_path / "elsewhere"
    out.mkdir()
    (out / "m.out").write_text(" ERROR **** DUMMYroutine **** DUMMYmessage here\n")
    away = _seed(db, srv.root / "w", "12345")
    here = _seed(db, srv.root / "v", "12346", name="n")
    with sqlite3.connect(db) as c:
        c.execute("UPDATE calculations SET output_file = ? WHERE calc_id = ?", (str(out / "m.out"), away))
    c.close()
    assert srv.req("api/jobs?refresh=1")[0] == 200
    assert _until(lambda: _status(db, here) == "failed")
    assert srv.req("api/jobs?refresh=1")[0] == 200
    assert not _until(lambda: _status(db, away) != "submitted", 5)
    assert "DUMMY" not in json.dumps(srv.req(f"api/db/x/calc?path=materials.db&calc={away}")[2])


def test_submitting_a_deck_again_reads_no_output_outside_the_folder(srv, tmp_path):
    """`mace submit` settles an earlier recorded row of the same input first; the job it submits does not inherit the
    open folder's name."""
    db, out = srv.root / "materials.db", tmp_path / "elsewhere"
    out.mkdir()
    (out / "m.out").write_text(" ERROR **** DUMMYroutine **** DUMMYmessage here\n")
    away = _seed(db, srv.root, "12345")
    with sqlite3.connect(db) as c:
        c.execute("UPDATE calculations SET output_file = ? WHERE calc_id = ?", (str(out / "m.out"), away))
    c.close()
    st, p = srv.preview(["m.d12"])
    assert st == 200, p
    srv.clear_calls()
    srv.fake.update(record_env=True)
    st, r = srv.run(p["preview_id"], confirm_duplicate=True)
    assert st == 200 and r["code"] == 0, r
    with sqlite3.connect(db) as c:
        rows = dict((i, (s, m)) for i, s, m in c.execute("SELECT calc_id, status, error_message FROM calculations"))
    c.close()
    assert len(rows) == 2 and rows[away] == ("submitted", None), rows
    (job,) = srv.calls("sbatch")
    assert job["full_env"]["PATH"] and "MACE_RECORDED_ROOT" not in job["full_env"]


def _task(srv, route, body):
    return srv.task_result(srv.req(f"api/{route}", {"root_gen": srv.req("api/info")[2]["root_gen"], "wait": 60, **body}))


@pytest.mark.parametrize("where", ["inside", "outside"])
def test_a_workflow_starts_no_step_from_a_run_outside_the_folder(srv, tmp_path, where):
    """Process Now generates the next step from the finished run's output and deck: not from one outside the folder,
    and the answer is the same whether or not it is there."""
    (srv.root / "wf").mkdir()
    shutil.copy(DIAMOND / "OPT" / "diamond_opt.d12", srv.root / "wf" / "dia0.d12")
    draft = {"inputs": {"type": "d12", "files": ["wf/dia0.d12"]}, "label": "acts", "template": "opt_sp",
             "sequence": ["OPT", "SP"], "steps": {}, "execution": {"max_jobs": 40}}
    st, prev = _task(srv, "workflow/preview", {"draft": draft, "ui_draft": {}})
    assert st == 200 and prev["code"] == 0, prev
    st, res = _task(srv, "workflow/run", {"preview_id": prev["preview_id"]})
    assert st == 200 and res["code"] == 0, res
    wid = res["workflow_id"]
    db = srv.root / "wf" / f".mace_context_{wid}" / "materials.db"
    with sqlite3.connect(db) as c:
        cid, job, deck = c.execute("SELECT calc_id, slurm_job_id, input_file FROM calculations").fetchone()
    c.close()
    srv.fake.remove_record(job)
    at = Path(deck).parent if where == "inside" else tmp_path / "elsewhere"
    at.mkdir(exist_ok=True)
    run = at / Path(deck).name
    text = Path(deck).read_text()

    def process(there):
        if there:
            run.write_text(text)
            run.with_suffix(".out").write_bytes(lzma.decompress((DIAMOND / "OPT" / "diamond_opt.out.xz").read_bytes()))
        else:
            run.unlink()
            run.with_suffix(".out").unlink()
        with sqlite3.connect(db) as c:
            c.execute("UPDATE calculations SET status = 'completed', completed_at = '2026-10-15T08:00:00', output_file = ?, "
                      "input_file = ? WHERE calc_id = ?", (str(run.with_suffix(".out")), str(run), cid))
        c.close()
        st, r = _task(srv, "workflow/process", {"folder": "wf", "id": wid})
        assert st == 200, r
        return {k: v for k, v in r.items() if k != "task"}
    if where == "inside":
        assert process(True)["steps_started"] == 1
        return
    there = process(True)
    assert there["ok"] is False and "left out: dia0" in there["error"] and str(at) not in json.dumps(there), there
    assert there == process(False)


def test_a_workflow_s_answer_names_what_was_left_out_beside_what_was_started(srv, tmp_path):
    """Two structures, the finished run of one outside the folder: the other's step starts, and the answer says both, as
    JSON fields for the page and in the text a terminal shows."""
    (srv.root / "wf").mkdir()
    deck_text = (DIAMOND / "OPT" / "diamond_opt.d12").read_text()
    for name in ("dia0", "dib0"):
        (srv.root / "wf" / f"{name}.d12").write_text(deck_text)
    draft = {"inputs": {"type": "d12", "files": ["wf/dia0.d12", "wf/dib0.d12"]}, "label": "acts", "template": "opt_sp",
             "sequence": ["OPT", "SP"], "steps": {}, "execution": {"max_jobs": 40}}
    st, prev = _task(srv, "workflow/preview", {"draft": draft, "ui_draft": {}})
    assert st == 200 and prev["code"] == 0, prev
    st, res = _task(srv, "workflow/run", {"preview_id": prev["preview_id"]})
    assert st == 200 and res["code"] == 0, res
    wid = res["workflow_id"]
    db = srv.root / "wf" / f".mace_context_{wid}" / "materials.db"
    with sqlite3.connect(db) as c:
        rows = c.execute("SELECT calc_id, material_id, slurm_job_id, input_file FROM calculations").fetchall()
        assert len(rows) == 2, rows
        for cid, mid, job, deck in rows:
            srv.fake.remove_record(job)
            at = tmp_path / "elsewhere" if mid.startswith("dia") else Path(deck).parent
            at.mkdir(exist_ok=True)
            run = at / Path(deck).name
            if run != Path(deck):
                shutil.copy(deck, run)
            run.with_suffix(".out").write_bytes(lzma.decompress((DIAMOND / "OPT" / "diamond_opt.out.xz").read_bytes()))
            c.execute("UPDATE calculations SET status = 'completed', completed_at = '2026-10-15T08:00:00', output_file = ?, "
                      "input_file = ? WHERE calc_id = ?", (str(run.with_suffix(".out")), str(run), cid))
    c.close()
    st, r = _task(srv, "workflow/process", {"folder": "wf", "id": wid})
    assert st == 200 and r["ok"] is True and r["steps_started"] == 1, r
    assert len(r["left_out"]) == 1 and r["left_out"][0].startswith("dia"), r
    assert r["left_out_text"].startswith(f"Left out: {r['left_out'][0]}: a file of its runs is outside"), r


def test_a_workflow_s_text_names_what_was_left_out(capsys, monkeypatch, tmp_path):
    from mace.workflow import commands
    monkeypatch.setattr(commands, "_known", lambda *a: None)
    monkeypatch.setattr(commands, "_completion_pass", lambda *a: None)
    monkeypatch.setattr(commands, "_process", lambda *a: (1, None, False))
    monkeypatch.setattr(commands.control, "write_control", lambda *a: {"state": "active"})
    monkeypatch.setattr(commands, "LEFT_OUT", ["dia0", "nio"])
    for run in (commands.cmd_process, commands.cmd_resume):
        assert run(tmp_path, "wf_1", False) == 0
        text = capsys.readouterr().out
        assert "1 " in text and "Left out: dia0, nio: a file of its runs is outside" in text, text
    monkeypatch.setattr(commands, "LEFT_OUT", [])
    assert commands.cmd_process(tmp_path, "wf_1", True) == 0
    assert "left_out" not in json.loads(capsys.readouterr().out)


@pytest.mark.parametrize("managed", [False, True])
def test_a_submission_s_preview_reads_no_output_outside_the_folder(srv, tmp_path, managed):
    """The preview runs ``mace submit`` in a copy of the folder, with its database: neither its log nor its files hold a
    line of an outside file, and the row stays as it is."""
    db, out = srv.root / "materials.db", tmp_path / "elsewhere"
    out.mkdir()
    (out / "m.out").write_text(" ERROR **** DUMMYroutine **** DUMMYmessage here\n")
    away = _seed(db, srv.root / "w", "12345")
    with sqlite3.connect(db) as c:
        c.execute("UPDATE calculations SET output_file = ? WHERE calc_id = ?", (str(out / "m.out"), away))
    c.close()
    (srv.root / "z.d12").write_text(SU.SP_D12)
    st, p = srv.preview(["z.d12"], options={"managed": managed})
    assert st == 200 and p["code"] == 0, p
    assert "DUMMY" not in json.dumps(p)
    kept = [f for f in (tmp_path / "xdg").rglob("*") if f.is_file() and b"DUMMYroutine" in f.read_bytes()]
    assert kept == [] and _status(db, away) == "submitted"


def test_a_run_on_this_node_hands_the_folder_to_no_program(tmp_path):
    """``mace run`` takes the open folder for the reference energies it computes, and drops it: CRYSTAL and the job
    script do not see it."""
    from test_local_run_stop import _box, _exe, MR
    if MR._module_in_login_shell():
        pytest.skip("a login shell here has `module`: the real CRYSTAL would load")
    env, ebroot = _box(tmp_path)
    hook, log = R.hook(tmp_path)
    env.update(STUB_SLEEP="", STUB_IGNORE_TERM="", PYTHONPATH=str(hook))
    first, rest = MR.CRYSTAL_STUB.split("\n", 1)
    _exe(ebroot / "bin" / "Pcrystal", f'{first}\nenv > "$STUB_DIR/seen.env"\n{rest}')
    s = SU.Served(tmp_path, **env)
    try:
        s.decks("decks", ["a"], text=MR.DECK)
        st, prev = s.preview(["decks/a.d12"], where="local", options={"cores": 1, "timeout": "10m"})
        assert st == 200 and prev["code"] == 0, prev
        st, res = s.run(prev["preview_id"])
        assert st == 200 and res["runs"][0]["state"] == "completed", res
    finally:
        s.stop()
    ours = [frames for event, line, frames in R.Reads(log).new()
            if event == "start" and "mace_cli run " in line and "--dry-run" not in line]
    assert ours and all(f.endswith(" rule") and not f.endswith("no rule") for f in ours), ours
    seen = (tmp_path / "stubdir" / "seen.env").read_text()
    assert "STUB_DIR=" in seen and "MACE_RECORDED_ROOT" not in seen


def test_a_run_on_this_node_reads_reference_runs_in_the_folder_only(isolated_dir, monkeypatch):
    import os
    from mace.properties import reference
    from mace.submission import local_run
    seen = []
    monkeypatch.setattr(reference, "RULE", None)
    monkeypatch.chdir(isolated_dir)
    for name in ("collect_decks", "plan", "check_node", "check_gpus", "check_slurm_jobs", "prepare_inputs", "summarize"):
        monkeypatch.setattr(local_run, name, lambda *a, **k: [])
    monkeypatch.setattr(local_run, "acquire_locks", lambda *a: [])
    monkeypatch.setattr(local_run, "check_options", lambda *a: [])
    monkeypatch.setattr(local_run, "Tracker", lambda *a: seen.append((reference.RULE, "MACE_RECORDED_ROOT" in os.environ)))
    monkeypatch.setattr(local_run, "run_all", lambda *a: None)
    local_run._main(["x.d12"], [])
    monkeypatch.setenv("MACE_RECORDED_ROOT", str(isolated_dir))
    local_run._main(["x.d12"], [])
    (alone, _), (rule, inherited) = seen
    assert alone is None and inherited is False
    assert rule(isolated_dir / "ref.out") and not rule(isolated_dir.parent / "ref.out") and not rule(isolated_dir / ".ssh" / "config")


def test_the_background_poll_of_the_jobs_has_the_rule(tmp_path):
    """Its hooks read the outputs of a workflow's steps (``status.output_of``): the thread belongs to no request."""
    from mace.gui import jobs
    from mace.utils import recorded_files
    from mace.workflow import status
    root = tmp_path / "root"
    root.mkdir()
    for d in (root, tmp_path):
        (d / "s.out").write_text(" text\n")
    seen, done = [], threading.Event()

    class Own:
        at, ok, rows = 0.0, True, []

        def available(self):
            return True

        def get(self, max_age=0, fresh=False):
            return [], 1.0

    j = jobs.Jobs(root, lambda *a: None)
    j.own, j.visible_until = Own(), float("inf")

    def hook(at, rows):
        seen.append((recorded_files.rule() is not None, status.output_of({"output_file": str(root / "s.out")}),
                     status.output_of({"output_file": str(tmp_path / "s.out")})))
        done.set()
    j.watcher.hooks[:] = [hook]
    j._ensure_thread()
    try:
        assert done.wait(60)
    finally:
        j.stop.set()
    assert seen[0] == (True, root / "s.out", None)
    assert status.output_of({"output_file": str(tmp_path / "s.out")}) == tmp_path / "s.out"        # the command line


def test_the_runtime_estimate_reads_no_run_outside_the_folder(srv, tmp_path):
    """Submit's estimate compares the deck with the folder's finished runs and the database's: not with one outside."""
    from mace.cluster import history
    from mace.utils import recorded_files
    db, out = srv.root / "materials.db", tmp_path / "elsewhere"
    out.mkdir()
    (out / "m.out").write_bytes(lzma.decompress((DIAMOND / "OPT" / "diamond_opt.out.xz").read_bytes()))
    away = _seed(db, srv.root / "w", "12345", status="completed")
    with sqlite3.connect(db) as c:
        c.execute("UPDATE calculations SET output_file = ? WHERE calc_id = ?", (str(out / "m.out"), away))
    c.close()
    with recorded_files.only(recorded_files.InFolder(srv.root)):
        assert history.index(srv.root, use_sacct=False) == []
    assert len(history.index(srv.root, use_sacct=False)) == 1                # the command line reads any path


def test_a_preview_s_copy_of_the_folder_is_inside_and_nothing_else(tmp_path, monkeypatch):
    from mace.gui import clirun
    from mace.utils import recorded_files
    root, copy = tmp_path / "root", tmp_path / "cache" / "mirror"
    for d in (root, copy):
        d.mkdir(parents=True)
    env = clirun.folder_env(root, {"A": "b"}, copy=copy)
    monkeypatch.setenv("MACE_RECORDED_ROOT", env["MACE_RECORDED_ROOT"])
    monkeypatch.chdir(copy)
    rule = recorded_files.of_environment()
    assert [rule(p) for p in (root / "x.out", copy / "x.out", "x.out", tmp_path / "x.out", copy / ".ssh" / "x",
                              copy.parent / "x.out")] == [True, True, True, False, False, False]
    assert recorded_files.of_environment() is None                                              # dropped


@pytest.mark.parametrize("where", ["outside", "above", "hidden", "a linked context", "inside", "a linked folder inside"])
def test_a_workflow_shows_a_database_of_the_open_folder_only(srv, tmp_path, where):
    """A plan names its database (a plan of 1.1.5 or older): one elsewhere is not opened, one in the folder is."""
    from mace.database.materials import MaterialDatabase
    wid = "workflow_20260101_000001"
    wf, away = srv.root / "wf", {"hidden": srv.root / ".private", "inside": srv.root / "dbs",
                                 "a linked folder inside": srv.root / "dbs"}.get(where, tmp_path / "away")
    (wf / "workflow_configs").mkdir(parents=True)
    away.mkdir()
    db = MaterialDatabase(str(away / "materials.db"))
    db.create_material("elsewhere1", "MgO", source_type="d12", source_file="a.d12")
    db.create_calculation("elsewhere1", "OPT", input_file="a.d12", work_dir=str(away), settings={"workflow_id": wid})
    plan = {"workflow_id": wid, "workflow_sequence": ["OPT"], "isolation_mode": "shared", "input_files": {}}
    if where.startswith("a linked"):
        (wf / f".mace_context_{wid}").symlink_to(away)
    else:
        plan["database"] = "../../away/materials.db" if where == "above" else str(away / "materials.db")
    (wf / "workflow_configs" / f"workflow_plan_{wid[9:]}.json").write_text(json.dumps(plan))
    st, _, doc = srv.req(f"api/workflow/status?folder=wf&id={wid}")
    assert st == 200 and ("elsewhere1" in json.dumps(doc)) == ("inside" in where), doc
    from mace.workflow import status                       # the command line opens any
    assert status.database_of(wf, wid, plan) is not None


@pytest.mark.parametrize("mode", ["isolated", "hybrid", "shared"])
@pytest.mark.parametrize("where", ["", "wf", "deep/wf"])
def test_a_workflow_shows_its_own_database(srv, mode, where):
    """A workflow's own database lies in its hidden .mace_context_<id>: it is one of MACE's own entries, from the
    workflow's folder and from any folder above it."""
    from mace.database.materials import MaterialDatabase
    from mace.workflow.context import WorkflowContext
    wid, wf = "workflow_20260101_000001", srv.root / where
    (wf / "workflow_configs").mkdir(parents=True)
    ctx = WorkflowContext(wid, base_dir=wf, isolation_mode=mode)
    ctx.initialize()
    path = ctx.get_database_path() if mode != "shared" else wf / "materials.db"
    assert (path.parent.name == f".mace_context_{wid}") == (mode != "shared")
    path.unlink(missing_ok=True)
    db = MaterialDatabase(str(path))
    db.create_material("itsown1", "MgO", source_type="d12", source_file="a.d12")
    db.create_calculation("itsown1", "OPT", input_file="a.d12", work_dir=str(wf), settings={"workflow_id": wid})
    (wf / "workflow_configs" / f"workflow_plan_{wid[9:]}.json").write_text(json.dumps(
        {"workflow_id": wid, "workflow_sequence": ["OPT"], "isolation_mode": mode, "input_files": {}}))
    st, _, doc = srv.req(f"api/workflow/status?folder={where or '.'}&id={wid}")
    assert st == 200 and "itsown1" in json.dumps(doc), doc


@pytest.mark.parametrize("inside", [True, False])
def test_a_workflow_s_linked_spec_elsewhere_is_not_read(srv, tmp_path, inside):
    """Make a Copy reads the launched spec: one behind a link that leaves the folder counts as gone."""
    from mace.workflow.spec import spec_dir
    wid, wf = "workflow_20260101_000001", srv.root / "wf"
    (wf / "workflow_configs").mkdir(parents=True)
    (wf / "own.d12").write_text("x\n")
    (wf / "workflow_configs" / f"workflow_plan_{wid[9:]}.json").write_text(json.dumps(
        {"workflow_id": wid, "workflow_sequence": ["OPT"], "input_type": "d12", "input_files": {"d12": [str(wf / "own.d12")]}}))
    at = srv.root / "specs" if inside else tmp_path / "away"
    at.mkdir()
    (at / "spec.json").write_text(json.dumps({"inputs": {"type": "d12", "files": [str(wf / "own.d12")]}, "sequence": ["OPT"],
                                              "label": "elsewhere1"}))
    spec_dir(wf, wid).parent.mkdir(parents=True, exist_ok=True)
    spec_dir(wf, wid).symlink_to(at)
    st, _, doc = srv.req(f"api/workflow/clone?folder=wf&id={wid}")
    assert st == 200 and doc["available"] and ("elsewhere1" in json.dumps(doc)) == inside, doc
