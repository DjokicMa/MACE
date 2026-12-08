"""MCP's job tools on every scheduler backend (1.1.7 review fixes; GUI ↔ MCP parity).

``job_status`` lists the jobs ``job_submit`` sends to MACE's local queue (the GUI Jobs panel's own-jobs reader,
``mace.gui.jobs.OwnJobs``) and looks one up from those rows or from the local queue's record of it (an ended job
stays there); ``job_cancel``'s description and its confirmation name the site's own cancel command (``qdel`` on
PBS). Under SLURM every answer and text is the base's (65094be3): the literals below were read there
(``mace/mcp_server/tools/jobs.py:52-59``, ``:245``), and the SLURM cases pass there unchanged.

Every call goes through the real server (``mace_cli mcp`` over stdio, ``test_mcp_server.Client``). The local-queue
case opts in as ``tests/test_mcp_codes.py``'s ``_queue_env`` does (a queue folder in ``tmp_path``, no scheduler tool
on PATH, ``[scheduler] backend = "none"``) with one core, so a long job keeps the submitted deck pending.
"""
import time
from pathlib import Path

import pytest

from fake_pbs import FakePbs
from fake_slurm import FakeSlurm
from test_mcp_codes import _ok, _queue_env
from test_mcp_server import Client
from test_scheduler_local import _script, _stop
from test_scheduler_pbs import _env as pbs_env

DECK = "mat\nCRYSTAL\n0 0 0\n225\n5.64\n2\n11 0 0 0\n17 .5 .5 .5\nEND\n"
# the SLURM texts (mace/mcp_server/tools/jobs.py: each description a short contract, its safety sentence kept)
SLURM_STATUS_DESC = ("List your SLURM jobs as squeue shows them (id, name, state, elapsed, limit, nodes, cpus, reason, "
                     "folder), or with job_id one job in detail (state, progress, ETA, walltime risk). It changes "
                     "nothing.")
SLURM_CANCEL_DESC = ("Cancel your queued or running SLURM jobs by id (scancel). Nothing is done without confirm: true; "
                     "ask the user first. Without it the tool names the jobs it would cancel and every other id with "
                     "its reason: an id must be yours and queued or running, and a job array is canceled task by "
                     "task, never whole.")                         # U-406: "queued or running"
ROW_KEYS = {"id", "name", "state", "elapsed", "limit", "nodes", "cpus", "reason", "workdir"}


def _tools(c):
    return {t["name"]: t for t in c.request("tools/list")["result"]["tools"]}


def _wait_state(qdir, jid, state, timeout=60):
    import json
    end = time.monotonic() + timeout
    while True:
        p = Path(qdir) / "queue.json"
        q = json.loads(p.read_text()) if p.is_file() else {"jobs": []}
        if any(j["id"] == jid and j["state"] == state for j in q["jobs"]):
            return
        if time.monotonic() > end:
            raise AssertionError(f"job {jid} not {state}: {q}")
        time.sleep(0.2)


def test_job_status_lists_and_looks_up_a_job_submitted_to_the_local_queue(tmp_path):
    from mace.submission import scheduler
    root = tmp_path / "root"
    root.mkdir()
    env = _queue_env(tmp_path)
    (tmp_path / "site.toml").write_text('[scheduler]\nbackend = "none"\n[scheduler.none]\ncores = 1\n')
    qdir = env["MACE_LOCAL_QUEUE_DIR"]
    c = None
    try:
        # a long job holds the one core: the deck submitted below stays pending behind it
        _script(root / "block.sh", "trap 'exit 143' TERM\nsleep 60 & wait")
        block = scheduler.get("none").submit(["sbatch", "block.sh"], str(root), env=env).job_id
        _wait_state(qdir, block, "RUNNING")
        (root / "mat.d12").write_text(DECK)
        c = Client(root, "--transport", "builtin", env=env)
        c.initialize()
        tools = _tools(c)
        assert "scancel" not in tools["job_cancel"]["description"] and "SLURM" not in tools["job_status"]["description"]
        done = _ok(c.call("job_submit", {"paths": ["mat.d12"], "confirm": True}))
        assert done["submitted"] is True and done["scheduler"] == "none", done
        jid = done["results"][0]["job_ids"][0]
        # base: {"slurm": False, "jobs": [], "note": "no SLURM on this machine (squeue not found)"}
        st = _ok(c.call("job_status", {}))
        assert (st["slurm"], st["scheduler"], st["count"]) == (False, "none", len(st["jobs"])), st
        rows = {j["id"]: j for j in st["jobs"]}
        assert {block, jid} <= set(rows) and rows[jid]["state"] == "PENDING" and rows[block]["state"] == "RUNNING", st
        assert set(rows[jid]) == ROW_KEYS and rows[jid]["name"] == "mat" and rows[jid]["workdir"] == ".", rows[jid]
        assert st["states"] == {"RUNNING": 1, "PENDING": 1}, st
        # one job: its row (base: `mace cluster job`, SLURM only)
        one = _ok(c.call("job_status", {"job_id": jid}))
        assert (one["slurm"], one["scheduler"], one["job"]["id"], one["job"]["state"]) == (False, "none", jid,
                                                                                          "PENDING"), one
        # canceled, the job leaves the list and is answered from the local queue's record
        r = c.call("job_cancel", {"job_ids": [jid]})
        assert r["structuredContent"]["action"] == f"cancel job {jid} (MACE's local queue)", r["structuredContent"]
        can = _ok(c.call("job_cancel", {"job_ids": [jid], "confirm": True}))
        assert can["canceled"] == [jid], can
        assert jid not in [j["id"] for j in _ok(c.call("job_status", {}))["jobs"]]
        one = _ok(c.call("job_status", {"job_id": jid}))
        assert (one["job"]["id"], one["job"]["state"]) == (jid, "CANCELLED"), one
        r = c.call("job_status", {"job_id": "9999"})
        assert r["isError"] and "9999" in r["content"][0]["text"], r
    finally:
        if c is not None:
            assert c.close() == 0
        _stop(qdir)


def test_job_tools_on_pbs_name_qdel_and_list_its_jobs(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    fake = FakePbs(tmp_path / "fp")
    fake.set_job(4103, Job_Name="arr", Job_Owner="tester@h", job_state="H", Hold_Types="u", array=True, indices=[5],
                 subjobs={"5": {"job_state": "H", "Hold_Types": "u"}}, Variable_List={"PBS_O_WORKDIR": str(root)})
    fake.set_job(950, Job_Name="a", Job_Owner="tester@h", job_state="R", Variable_List={"PBS_O_WORKDIR": str(root)})
    c = Client(root, "--transport", "builtin", env=pbs_env(tmp_path, fake))
    c.initialize()
    try:
        tools = _tools(c)
        assert tools["job_cancel"]["description"] == SLURM_CANCEL_DESC.replace("SLURM", "PBS").replace("scancel",
                                                                                                         "qdel")
        r = c.call("job_cancel", {"job_ids": ["4103_5"]})
        assert r["structuredContent"]["action"] == "cancel job 4103_5 (qdel)", r["structuredContent"]
        # job_submit's preview (no confirm) runs no command: PBS records no qsub
        (root / "mat.d12").write_text(DECK)
        r = c.call("job_submit", {"paths": ["mat.d12"]})
        sc = r["structuredContent"]
        assert sc["confirmation_required"] is True and sc["preview"]["scheduler"] == "pbs", sc
        assert fake.calls("qsub") == [] and fake.calls("qdel") == []
        st = _ok(c.call("job_status", {}))
        assert (st["slurm"], st["scheduler"]) == (False, "pbs"), st
        assert {j["id"]: j["state"] for j in st["jobs"]} == {"4103_5": "PENDING", "950": "RUNNING"}, st
        one = _ok(c.call("job_status", {"job_id": "950"}))
        assert (one["job"]["id"], one["job"]["state"], one["job"]["name"]) == ("950", "RUNNING", "a"), one
    finally:
        assert c.close() == 0


def test_job_tools_under_slurm_are_the_bases(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    fake = FakeSlurm(tmp_path / "fs")
    fake.add_record(id="7600", name="mat1_sp", state="RUNNING", user="tester", workdir=str(root))
    env = pbs_env(tmp_path)
    env.update({k: fake.env[k] for k in ("FAKE_SLURM_STATE", "FAKE_SLURM_LOG", "FAKE_SLURM_HOOK_LOG")})
    env["PATH"] = f"{fake.bindir}:{env['PATH']}"
    env["MACE_GUI_TEST_HOOKS"] = "1"         # the submit environment keeps the fake SLURM's variables (gui/submit.py)
    c = Client(root, "--transport", "builtin", env=env)
    c.initialize()
    try:
        tools = _tools(c)
        assert tools["job_status"]["description"] == SLURM_STATUS_DESC
        assert tools["job_cancel"]["description"] == SLURM_CANCEL_DESC
        r = c.call("job_cancel", {"job_ids": ["7600"]})
        assert r["structuredContent"]["action"] == "cancel job 7600 (scancel)", r["structuredContent"]
        st = _ok(c.call("job_status", {}))
        assert set(st) == {"slurm", "user", "count", "states", "jobs"}, st
        assert (st["slurm"], st["user"], st["count"], st["states"]) == (True, "tester", 1, {"RUNNING": 1}), st
        assert st["jobs"][0]["id"] == "7600" and set(st["jobs"][0]) == ROW_KEYS and st["jobs"][0]["workdir"] == ".", st
    finally:
        assert c.close() == 0


@pytest.mark.parametrize("ids, action", [(["1"], "cancel job 1 (scancel)"), (["1", "2_3"], "cancel jobs 1, 2_3 (scancel)")])
def test_the_slurm_cancel_confirmation_is_the_bases(tmp_path, ids, action):
    root = tmp_path / "root"
    root.mkdir()
    fake = FakeSlurm(tmp_path / "fs")
    # the preview names only the caller's queued jobs (mace.gui.jobs.owned): the ids are the caller's here
    fake.add_record(id="1", name="a", state="PENDING", user="tester", workdir=str(root))
    fake.add_record(id="2_3", array="2", task=3, name="t", state="PENDING", user="tester", workdir=str(root))
    env = pbs_env(tmp_path)
    env.update({k: fake.env[k] for k in ("FAKE_SLURM_STATE", "FAKE_SLURM_LOG", "FAKE_SLURM_HOOK_LOG")})
    env["PATH"] = f"{fake.bindir}:{env['PATH']}"
    env["MACE_GUI_TEST_HOOKS"] = "1"         # the submit environment keeps the fake SLURM's variables (gui/submit.py)
    c = Client(root, "--transport", "builtin", env=env)
    c.initialize()
    try:
        assert c.call("job_cancel", {"job_ids": ids})["structuredContent"]["action"] == action
    finally:
        assert c.close() == 0
