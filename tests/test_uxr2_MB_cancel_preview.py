"""job_cancel's preview names only the caller's jobs (UXR2-MB row 10; C3-518), through the real ``mace mcp`` over
stdio: a job of the caller's waits in MACE's local queue (one core, held by it); asked without confirm to cancel it,
an id that is no job of the caller's and a malformed id, the server names its own job to cancel and every other id
with the reason ``mace.gui.jobs.owned`` gives for it (read here in process, never copied); with no job of the
caller's it names no job and every id with its reason. Nothing is canceled without confirm.

(``owned`` decides by the scheduler's own list of the user's jobs, not by folder: a job the same user started in
another folder is theirs too, so the foreign id here is one the queue does not list.)"""
import json
import os

from test_mcp_codes import _ok, _queue_env
from test_mcp_jobs_local import _wait_state
from test_mcp_server import Client
from test_scheduler_local import _script, _stop


def _queued(qdir):
    p = os.path.join(qdir, "queue.json")
    return {j["id"]: j["state"] for j in json.load(open(p))["jobs"]} if os.path.isfile(p) else {}


def test_the_preview_names_only_the_callers_jobs(tmp_path, monkeypatch):
    from mace.submission import scheduler
    env = _queue_env(tmp_path)
    (tmp_path / "site.toml").write_text('[scheduler]\nbackend = "none"\n[scheduler.none]\ncores = 1\n')
    qdir = env["MACE_LOCAL_QUEUE_DIR"]
    root = tmp_path / "root"
    root.mkdir()
    _script(root / "block.sh", "trap 'exit 143' TERM\nsleep 60 & wait")
    c = None
    try:
        a = scheduler.get("none").submit(["sbatch", "block.sh"], str(root), env=env).job_id
        _wait_state(qdir, a, "RUNNING")
        other, bad = str(int(a) + 9000), "x; rm"
        for k, v in env.items():
            monkeypatch.setenv(k, v)
        from mace.gui import childenv, jobs
        monkeypatch.setattr(childenv, "LOGIN_ENV", None, raising=False)
        allowed, refused = jobs.owned(root, [a, other, bad])
        assert allowed == [a] and [r["id"] for r in refused] == [other, bad], (allowed, refused)
        c = Client(root, "--transport", "builtin", env=env)
        c.initialize()
        r = c.call("job_cancel", {"job_ids": [a, other, bad]})
        sc = r["structuredContent"]
        assert r["isError"] and sc["action"] == f"cancel job {a} (MACE's local queue)", sc
        assert sc["preview"]["job_ids"] == [a] and sc["preview"]["refused"] == refused, sc
        none = c.call("job_cancel", {"job_ids": [other, bad]})
        nsc = none["structuredContent"]
        assert none["isError"] and nsc["action"] == "cancel no job (MACE's local queue)", nsc
        assert nsc["preview"]["job_ids"] == [] and nsc["preview"]["refused"] == refused, nsc
        assert _queued(qdir)[a] == "RUNNING"
        done = _ok(c.call("job_cancel", {"job_ids": [a, other, bad], "confirm": True}))
        assert done["canceled"] == [a] and [x["id"] for x in done["refused"]] == [other, bad], done
    finally:
        if c is not None:
            assert c.close() == 0
        _stop(qdir)
