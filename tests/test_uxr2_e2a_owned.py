"""UXR2-e2a row 4 (C3-518): the Jobs panel's owner check as one function, ``mace.gui.jobs.owned(root, ids) ->
(allowed, refused)``, which ``jobs.cancel`` calls (and MCP's ``job_cancel`` preview can). No behavior change: the
verdicts and their words are today's (the cancel cases of tests/gui/test_jobs_api.py and the PBS and local-queue
cases stay green unchanged). It cancels nothing itself.

In process, with the fake SLURM (tests/fake_slurm.py) or the fake PBS (tests/fake_pbs.py) first on PATH."""
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent / "gui"))
import submit_util as SU  # noqa: E402
from fake_slurm import FakeSlurm  # noqa: E402

FOREIGN = "{0} is not one of your queued jobs"
MALFORMED = "{0} is not a job id (digits, or <array>_<task>)"
ARRAY = "{0} is a job array; cancel its tasks one by one (MACE never cancels a whole array)"


def _slurm(tmp, monkeypatch):
    from mace.gui import childenv
    fake = FakeSlurm(tmp / "fs")
    for k in list(os.environ):
        if k.startswith(("SLURM_", "PBS_", "FAKE_SLURM")):
            monkeypatch.delenv(k, raising=False)
    env = SU.fake_env(fake, tmp)
    env.update(MACE_GUI_TEST_HOOKS="1", MACE_SITE_CONFIG="none", MACE_LOCAL_QUEUE_DIR=str(tmp / "no-queue"))
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(childenv, "LOGIN_ENV", None, raising=False)
    return fake


def _verdicts(root, ids):
    from mace.gui import jobs
    allowed, refused = jobs.owned(root, ids)
    return allowed, {r["id"]: r["reason"] for r in refused}


def test_owned_gives_todays_verdicts_under_slurm(tmp_path, monkeypatch):
    fake = _slurm(tmp_path, monkeypatch)
    root = tmp_path / "root"
    root.mkdir()
    fake.add_record(id="7300", name="plain", state="PENDING", user=SU.USER, workdir=str(root))
    fake.add_record(id="7100", name="other", state="PENDING", user="someone_else", workdir=str(root))
    fake.add_record(id="7200_0", array="7200", task=0, name="t", state="PENDING", user=SU.USER, workdir=str(root))
    fake.add_record(id="7200_1", array="7200", task=1, name="t", state="PENDING", user=SU.USER, workdir=str(root))
    ids = ["7300", "7100", "x; rm", "7200", "7200_1"]
    allowed, why = _verdicts(root, ids)
    assert allowed == ["7300", "7200_1"], (allowed, why)
    assert why == {"7100": FOREIGN.format("7100"), "x; rm": MALFORMED.format("x; rm"), "7200": ARRAY.format("7200")}
    assert not fake.calls("scancel")                     # a check only
    # cancel asks the same function: the same refusals, then scancel for the rest
    from mace.gui import jobs
    r = jobs.cancel(root, ids)
    assert r["canceled"] == ["7300", "7200_1"] and {x["id"]: x["reason"] for x in r["refused"]} == why, r
    assert [c["argv"] for c in fake.calls("scancel")] == [["scancel", "7300", "7200_1"]]


def test_owned_refuses_the_job_mace_gui_runs_in(tmp_path, monkeypatch):
    fake = _slurm(tmp_path, monkeypatch)
    monkeypatch.setenv("SLURM_JOB_ID", "7777")
    root = tmp_path / "root"
    root.mkdir()
    fake.add_record(id="7777", name="mace-gui", state="RUNNING", user=SU.USER, workdir=str(root))
    assert _verdicts(root, ["7777"]) == ([], {"7777": "This is the job MACE GUI runs in"})


def test_owned_gives_todays_verdicts_under_pbs(tmp_path, monkeypatch):
    from test_scheduler_pbs import _inproc
    fake = _inproc(tmp_path, monkeypatch)
    root = tmp_path / "root"
    root.mkdir()
    w = str(root.resolve())
    fake.set_job(701, Job_Name="run", Job_Owner="tester@h", job_state="R", Variable_List={"PBS_O_WORKDIR": w})
    fake.set_job(702, Job_Name="theirs", Job_Owner="someone_else@h", job_state="R", Variable_List={"PBS_O_WORKDIR": w})
    allowed, why = _verdicts(root, ["701", "702", "7x"])
    assert allowed == ["701"], (allowed, why)
    assert why == {"702": FOREIGN.format("702"), "7x": MALFORMED.format("7x")}
    assert not fake.calls("qdel")


def test_owned_without_a_scheduler_refuses_every_id(tmp_path, monkeypatch):
    from mace.gui import childenv
    for k in list(os.environ):
        if k.startswith(("SLURM_", "PBS_", "FAKE_SLURM")):
            monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    monkeypatch.setenv("MACE_SITE_CONFIG", "none")
    monkeypatch.setenv("MACE_LOCAL_QUEUE_DIR", "/dev/null/mace-local-queue")
    monkeypatch.setattr(childenv, "LOGIN_ENV", None, raising=False)
    from mace.gui import jobs
    allowed, refused = jobs.owned(tmp_path, ["5"])
    assert allowed == [] and refused == jobs.cancel(tmp_path, ["5"])["refused"] and len(refused) == 1, refused
