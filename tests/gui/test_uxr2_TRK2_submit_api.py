"""Submit and Run on This Node record by default (Marcus, round 227 item 1; round 247 item 7: two boxes): the
server half. The dialog's options ``record`` (Record in materials.db, default true; cleared: --no-track) and, on
Submit, ``managed`` (Let the queue manager resubmit failed jobs, default false; ticked: --track); the old ``track``
is read no more. A recorded submission holds the GUI's one-writer lock for the write it makes and makes no
backup; with the database busy it goes on and says so in mace submit's own sentence. Through the real `mace gui`
with the fake SLURM (tests/fake_slurm.py) and, for Run on This Node, the stub CRYSTAL of the `mace run` suite."""
import json
import sqlite3
import sys
import threading
import types
from pathlib import Path

import pytest

import p4util as U
import submit_util as SU

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import test_mace_run_cli as MR  # noqa: E402
from test_local_run_stop import _box  # noqa: E402

from mace.gui import submit as sub  # noqa: E402
from mace.submission import local_run  # noqa: E402

pytest.importorskip("mace.gui.dbwriters")


@pytest.fixture(scope="module")
def srv(tmp_path_factory):
    s = SU.Served(tmp_path_factory.mktemp("trk2"), {"sacct": {}})
    yield s
    s.stop()


def _rows(db):
    with sqlite3.connect(db) as con:
        return [(Path(i).name, st, json.loads(s or "{}").get("run_mode"))
                for i, st, s in con.execute("SELECT input_file, status, settings_json FROM calculations")]


SLURM = [({}, []), ({"record": True}, []), ({"record": False}, ["--no-track"]), ({"managed": True}, ["--track"]),
         ({"record": False, "managed": True}, ["--track"]), ({"record": True, "managed": False}, []),
         ({"track": True}, []), ({"track": False}, []), ({"record": False, "progress": "opt_sp"}, ["--progress", "opt_sp"])]


@pytest.mark.parametrize("options,flags", SLURM)
def test_the_submit_command_of_each_box_state(tmp_path, options, flags):
    d = tmp_path / "p" / "decks"
    d.mkdir(parents=True)
    (d / "o.d12").write_text(SU.OPT_D12)
    (c,) = sub.build_commands(tmp_path, "slurm", sub.selection(tmp_path, [d / "o.d12"]), options)
    assert c.argv == ["submit", *flags, "o.d12"], c.argv
    assert c.display == "cd p/decks && mace submit " + "".join(f + " " for f in flags) + "o.d12"


@pytest.mark.parametrize("options,flags", [({}, []), ({"record": True}, []), ({"record": False}, ["--no-track"]),
                                           ({"track": True}, []), ({"managed": True}, [])])
def test_the_run_command_of_each_box_state(tmp_path, options, flags):
    d = tmp_path / "p"
    d.mkdir()
    (d / "a.d12").write_text(SU.SP_D12)
    (c,) = sub.build_commands(tmp_path, "local", sub.selection(tmp_path, [d / "a.d12"]), {"cores": 2, **options})
    assert c.argv == ["run", "-n", "2", *flags, "a.d12"], c.argv


def test_the_scratch_choices_are_refused_only_with_the_queue_manager(tmp_path):
    d = tmp_path / "p"
    d.mkdir()
    (d / "a.d12").write_text(SU.SP_D12)
    sel = sub.selection(tmp_path, [d / "a.d12"])
    for options in ({}, {"record": False}):
        (c,) = sub.build_commands(tmp_path, "slurm", sel, {**options, "scratch": ".mace_scratch"})
        assert c.argv[-3:] == ["--scratch", ".mace_scratch", "a.d12"], c.argv
        (c,) = sub.build_commands(tmp_path, "slurm", sel, {**options, "no_scratch": True})
        assert "--no-scratch" in c.argv, c.argv
    with pytest.raises(sub.SubmitError) as e:
        sub.build_commands(tmp_path, "slurm", sel, {"managed": True, "scratch": ".mace_scratch"})
    assert str(e.value) == local_run.SCRATCH_TRACKED_REFUSAL
    with pytest.raises(sub.SubmitError) as e:
        sub.build_commands(tmp_path, "slurm", sel, {"managed": True, "no_scratch": True})
    assert str(e.value) == local_run.NO_SCRATCH_TRACKED_REFUSAL


def test_the_written_list_holds_materials_db(srv):
    srv.decks("wr/decks", ["a"])
    st, prev = srv.preview(["wr/decks/a.d12"])
    assert st == 200 and prev["code"] == 0, prev.get("cli_log")
    # the staged mirror's own run wrote it
    assert "wr/decks/materials.db" in prev["writes"], prev["writes"]
    assert prev["recorded"] is True and prev["tracked"] is False
    st, prev = srv.preview(["wr/decks/a.d12"], options={"record": False})
    assert st == 200 and prev["code"] == 0, prev.get("cli_log")
    assert prev["command"] == "cd wr/decks && mace submit --no-track a.d12"
    assert "wr/decks/materials.db" not in prev["writes"], prev["writes"]
    assert prev["recorded"] is False
    st, prev = srv.preview(["wr/decks/a.d12"], options={"managed": True})
    assert st == 200 and prev["code"] == 0, prev.get("cli_log")
    assert "wr/decks/materials.db" in prev["writes"] and prev["tracked"] is True, prev["writes"]


def _busy(s, db_rel, timeout=60):
    """Until the Database view says another GUI writer has ``db_rel``."""
    tick = threading.Event()
    for _ in range(int(timeout * 10)):
        code, _, body = s.req(f"api/db/x/calcs?path={db_rel}")
        if "Updating" in json.dumps(body):
            return body
        tick.wait(0.1)
    raise AssertionError(f"{db_rel} never busy")


def test_a_recorded_submission_holds_the_lock_and_makes_no_backup(tmp_path):
    s = SU.Served(tmp_path, {"sacct": {}, "sbatch_delay": 6})
    try:
        s.decks("lk/decks", ["a", "b"])
        st, prev = s.preview(["lk/decks/a.d12"])
        st, res = s.run(prev["preview_id"])                  # records a: lk/decks/materials.db now exists
        assert st == 200 and res["code"] == 0, res
        assert [r[0] for r in _rows(s.root / "lk/decks/materials.db")] == ["a.d12"]
        st, prev = s.preview(["lk/decks/b.d12"])
        r = s.req("api/submit/run", {"preview_id": prev["preview_id"]})
        assert r[0] in (200, 202)
        busy = _busy(s, "lk/decks/materials.db")
        assert "submit (mace submit)" in json.dumps(busy), busy
        # a second GUI writer sees the lock (base: a plain submit took none)
        st, _, info = s.req("api/info")
        code, _, body = s.req("api/db/build", {"folder": "lk/decks", "db": "lk/decks/materials.db", "confirm": True,
                                               "root_gen": info.get("root_gen")})
        assert code == 409 and "Submit (mace submit) is writing this database" in body["error"], body
        st, res = s.task_result(r)
        assert st == 200 and res["code"] == 0 and res["backups"] == [] and res["not_recorded"] == [], res
        assert not (s.root / "lk" / "decks" / "backups").exists()
        assert sorted(r[0] for r in _rows(s.root / "lk/decks/materials.db")) == ["a.d12", "b.d12"]
    finally:
        s.stop()


def _until(look, timeout=120):
    tick = threading.Event()
    for _ in range(int(timeout * 10)):
        if look():
            return True
        tick.wait(0.1)
    return False


def test_a_busy_database_the_submission_goes_on_unrecorded(tmp_path):
    """Two submit tasks at once: each holds one slot of the GUI's CPU budget, a quarter of the cores by default,
    one slot on GitHub's 4-core runner (round 400), where the later submit waited for the holder's slot and then
    found the database free: two slots here. The holder's sbatch waits (fake_slurm's sbatch_hold) until the later
    submit has decided: its mace submit writes b.sh before it waits for the queue budget the holder's sbatch holds.
    No race with a sleep."""
    release = tmp_path / "release-a"
    s = SU.Served(tmp_path, {"sacct": {}, "sbatch_hold": {"script": "a.sh", "until": str(release)}},
                  MACE_GUI_MAX_WORKERS="2")
    try:
        s.decks("bz/decks", ["a", "b"])
        st, later = s.preview(["bz/decks/b.d12"])              # the recorded one, previewed first
        assert st == 200 and later["code"] == 0, later.get("cli_log")
        st, prev = s.preview(["bz/decks/a.d12"], options={"managed": True})
        holder = s.req("api/submit/run", {"preview_id": prev["preview_id"]})
        assert holder[0] in (200, 202)
        _busy(s, "bz/decks/materials.db")
        assert not (s.root / "bz" / "decks" / "b.sh").exists()
        r = s.req("api/submit/run", {"preview_id": later["preview_id"]})
        assert r[0] in (200, 202), r                            # never a 409
        assert _until(lambda: (s.root / "bz" / "decks" / "b.sh").exists()), "the later mace submit never started"
        release.touch()
        st, res = s.task_result(r)
        assert st == 200 and res["code"] == 0 and len(res["job_ids"]) == 1, res
        said = ("mace submit: b.d12 is not recorded in materials.db: Submit (mace submit --track) is writing this "
                "database; wait for it to finish.")
        assert res["not_recorded"] == [said] and said in res["log"], res
        st, done = s.task_result(holder)
        assert st == 200 and done["code"] == 0, done
        assert [r[0] for r in _rows(s.root / "bz/decks/materials.db")] == ["a.d12"]   # b went in unrecorded
    finally:
        release.touch()
        s.stop()


def _local_server(tmp):
    env, _ebroot = _box(tmp)
    env.update(STUB_SLEEP="", STUB_IGNORE_TERM="", STUB_FAIL_JOB="m", MACE_VERSION_PROBE="0")
    root = tmp / "proj"
    for folder in ("decks", "plain"):
        (root / folder).mkdir(parents=True, exist_ok=True)
        (root / folder / "m.d12").write_text(MR.DECK)
    proc, base, _ = SU.H.start_server(root, tmp / "xdg", MACE_GUI_NO_WARMUP="1", MACE_GUI_TEST_HOOKS="1", **env)
    return proc, base, root, env


def _local_run(base, target, options):
    st, _, r = U.req(base, "api/submit/preview", {"targets": [target], "where": "local",
                                                 "options": {"cores": 1, "timeout": "10m", **options}, "wait": 60})
    assert st == 200 and r["code"] == 0, r
    run = U.req(base, "api/submit/run", {"preview_id": r["preview_id"]})
    assert run[0] == 202, run
    # submit_util's poll of api/tasks/<id>/result
    st, res = SU.Served.task_result(types.SimpleNamespace(req=lambda path, **kw: U.req(base, path, **kw)), run)
    assert st == 200, res
    return r, res


@pytest.mark.skipif(MR._module_in_login_shell(),
                    reason="a login shell here has `module`: the job script would load the real CRYSTAL")
def test_a_failed_local_run_appears_in_the_database_view_after_a_restart(tmp_path):
    proc, base, root, env = _local_server(tmp_path)
    try:
        prev, res = _local_run(base, "decks/m.d12", {})
        assert prev["command"] == "cd decks && mace run -n 1 --timeout 10m m.d12", prev["command"]
        assert res["runs"] and res["runs"][0]["state"] == "failed", res
        prev, res = _local_run(base, "plain/m.d12", {"record": False})
        assert prev["command"] == "cd plain && mace run -n 1 --timeout 10m --no-track m.d12", prev["command"]
    finally:
        proc.terminate()
        proc.wait(timeout=60)
    assert not (root / "plain" / "materials.db").exists()       # Record cleared: nothing recorded
    proc, base, _ = SU.H.start_server(root, tmp_path / "xdg", MACE_GUI_NO_WARMUP="1", MACE_GUI_TEST_HOOKS="1", **env)
    try:
        st, _, page = U.req(base, "api/db/x/calcs?path=decks/materials.db")
        assert st == 200, page
        assert [r["status"] for r in page["rows"]] == ["failed"], page
    finally:
        proc.terminate()
        proc.wait(timeout=60)

