"""Settings > Install and set up's routes through the real ``mace gui`` (server only: no browser): the status rows,
the Python packages plan and its install as a task, the closed allow-list, one install at a time, the stale plan, the
withdrawal of an acknowledgment, and the route security every other POST route has.

The server's pip is the fake of tests/test_uxr2_SETUP_pyextras.py (MACE_TEST_HOOKS=1, MACE_TEST_SETUP_PIP; nothing is
installed or downloaded), and the server sees the Python it runs as that file's ``sitecustomize`` sets it (a writable
purelib in the test's folder, no conda, the fake's packages only). The expected rows and plan are the command line's
own (``mace setup list --json``, ``pyextras.make_plan`` in a child with the server's environment).
"""
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

import guiharness as H
import p4util as U

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from test_uxr2_SETUP_pyextras import BAD_NAMES, NOT_LISTED, Fake  # noqa: E402

#: the pause between two looks at a task or the fake's log (never set: its wait is a bounded pause)
PAUSE = threading.Event()


@pytest.fixture(scope="module")
def served(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("setupapi")
    fake = Fake(tmp)
    root, xdg = H.examples_copy(tmp), tmp / "xdg"
    keep = ("PYTHONPATH", "MACE_TEST_HOOKS", "MACE_TEST_SETUP_PIP", "FAKE_SITE", "FAKE_ONLY", "FAKE_PURELIB",
            "FAKE_CONDA", "PYTHONNOUSERSITE", "HOME", "XDG_DATA_HOME")
    extra = {k: fake.env[k] for k in keep}
    proc, url, _ = H.start_server(root, xdg, MACE_GUI_NO_WARMUP="1", MACE_GUI_MAX_WORKERS="2", **extra)
    env = H.env(xdg, **extra)
    yield {"base": url, "fake": fake, "xdg": xdg, "env": env, "tmp": tmp}
    proc.terminate()
    proc.wait(timeout=20)


def cli_json(served, *args):
    r = subprocess.run([sys.executable, str(H.MACE_CLI), "--no-banner", *args], env=served["env"], text=True,
                       capture_output=True, stdin=subprocess.DEVNULL, timeout=600, cwd=str(served["tmp"]))
    assert r.returncode == 0, r.stderr[-3000:]
    return json.loads(r.stdout)


def child_plan(served, items):
    code = "import json, sys; from mace.setup import pyextras; print(json.dumps(pyextras.make_plan(sys.argv[1:])))"
    r = subprocess.run([sys.executable, "-c", code, *items], env=served["env"], text=True, capture_output=True,
                       stdin=subprocess.DEVNULL, timeout=600, cwd=str(H.MACE_CLI.parent))
    assert r.returncode == 0, r.stderr[-3000:]
    return json.loads(r.stdout)


def result_of(base, st, r, timeout=120):
    if st != 202:
        return st, r
    tid = r["task"]["id"]
    end = time.time() + timeout
    while time.time() < end:
        st2, _, r2 = U.req(base, f"api/tasks/{tid}/result")
        if st2 == 409 and r2.get("task", {}).get("state") in ("queued", "running"):
            PAUSE.wait(0.1)
            continue
        return st2, r2
    raise AssertionError("the task did not finish")


def pip_calls(served):
    return [c for c in served["fake"].calls() if c[1:4] == ["-m", "pip", "install"] and "--dry-run" not in c]


def test_the_status_route_is_the_command_lines_rows(served):
    for page in ("python", "builder", "access"):
        st, _, r = U.req(served["base"], f"api/install/status?page={page}")
        assert st == 200 and r["loopback"] is True and r["host_writable"] is True, r
        assert r["rows"] == cli_json(served, "setup", "list", "--page", page, "--json")["rows"], page
    st, _, r = U.req(served["base"], "api/install/status?page=nopage")
    assert st == 400 and "no page 'nopage'" in r["error"]
    st, _, r = U.post(served["base"], "api/install/recheck", {"page": "python"})
    assert st == 200 and [x["id"] for x in r["rows"]] == [x["id"] for x in
                                                          cli_json(served, "setup", "list", "--page", "python",
                                                                   "--json")["rows"]]


def test_the_plan_route_is_make_plan(served):
    st, _, plan = U.post(served["base"], "api/install/python/plan", {"items": ["bsym"]})
    assert st == 200, plan
    want = child_plan(served, ["bsym"])
    for k in ("free_bytes", "free", "quota"):                 # the disk's free space moves between the two
        plan.pop(k)
        want.pop(k)
    assert plan == want
    assert plan["lines"] == [f"MACE runs: {plan['argv'][0][0]} -m pip install 'bsym<3'"] and plan["problems"] == []


@pytest.mark.parametrize("route", ["install/python/plan", "install/python/run"])
@pytest.mark.parametrize("name", BAD_NAMES)
def test_a_name_off_the_list_is_refused_by_name_on_both_routes(served, route, name):
    before = len(served["fake"].calls())
    st, _, r = U.post(served["base"], f"api/{route}", {"items": [name], "digest": "x", "accept": True})
    assert st == 400 and r["error"] == f"{name} {NOT_LISTED}", r
    assert len(served["fake"].calls()) == before


def test_the_run_route_needs_the_accept_a_current_plan_and_no_problem(served):
    base, fake = served["base"], served["fake"]
    ran = len(pip_calls(served))
    st, _, plan = U.post(base, "api/install/python/plan", {"items": ["bsym"]})
    st, _, r = U.post(base, "api/install/python/run", {"items": ["bsym"], "digest": plan["digest"]})
    assert st == 400 and "accept" in r["error"]
    st, _, r = U.post(base, "api/install/python/run", {"items": ["bsym"], "digest": "0" * 16, "accept": True})
    assert st == 409 and r["error"].startswith("The plan changed since it was shown ("), r
    fake.conf = fake.load()
    fake.conf.update(no_index=True)
    fake.save()
    try:
        st, _, r = U.post(base, "api/install/python/run", {"items": ["bsym"], "digest": plan["digest"], "accept": True})
        assert st in (400, 409) and "No package index answers from this machine" in json.dumps(r), r
    finally:
        fake.conf = fake.load()
        fake.conf.pop("no_index")
        fake.save()
    assert len(pip_calls(served)) == ran


def test_one_install_at_a_time_and_a_cancel_removes_what_it_added(served):
    base, fake = served["base"], served["fake"]
    fake.conf = fake.load()
    fake.conf.update(sleep=60)
    fake.save()
    ran = len(pip_calls(served))
    st, _, plan = U.post(base, "api/install/python/plan", {"items": ["bsym"]})
    st, _, r = U.post(base, "api/install/python/run", {"items": ["bsym"], "digest": plan["digest"], "accept": True})
    assert st == 202, r
    tid = r["task"]["id"]
    end = time.time() + 60
    while time.time() < end and len(pip_calls(served)) == ran:
        PAUSE.wait(0.2)
    st2, _, r2 = U.post(base, "api/install/python/run", {"items": ["bsym"], "digest": plan["digest"], "accept": True})
    assert st2 == 409 and r2["task"] == tid, r2
    st3, _, s = U.req(base, "api/install/status?page=python")
    row = next(x for x in s["rows"] if x["id"] == "bsym")
    assert row["state"] == "installing" and row["action"]["label"] == "Cancel", row
    U.post(base, f"api/tasks/{tid}/cancel", {})
    st, r = result_of(base, 202, {"task": {"id": tid}})
    assert st == 409 and r["task"]["state"] == "canceled", r
    log = next(t for t in U.req(base, "api/tasks")[2]["tasks"] if t["id"] == tid)["log"]
    assert "Removing what this run added: bsym, depdist" in log, log
    assert log.rstrip().endswith("Canceled. MACE removed what this run had added: bsym, depdist."), log
    assert [c[1:] for c in fake.calls() if c[1:4] == ["-m", "pip", "uninstall"]] == [
        ["-m", "pip", "uninstall", "-y", "bsym", "depdist"]]
    assert fake.load()["installed"] == {"seedpkg": "1.0"}
    fake.conf = fake.load()
    fake.conf.pop("sleep")
    fake.save()


def test_posts_need_the_token_the_header_and_a_loopback_host(served):
    base = served["base"]
    for route in ("install/recheck", "install/python/plan", "install/python/run", "install/withdraw"):
        body = {"items": ["bsym"], "page": "python", "id": "epinet"}
        assert U.req(base, f"api/{route}", data=body, token=False)[0] == 403, route
        assert U.req(base, f"api/{route}", data=body, headers={"X-Requested-With": ""})[0] == 403, route
        assert U.req(base, f"api/{route}", data=body, headers={"Host": "evil.example"})[0] in (403, 421), route
        assert U.req(base, f"api/{route}")[0] == 405, route
    st, _, r = U.post(base, "api/install/python/plan", {"items": ["bsym"]}, headers={"X-Mace-Root-Gen": "999999"})
    assert st == 200, r                        # not the folder's route: a page of an older folder may ask it


def _ack(served):
    code = "from mace.builder import licenses; licenses.acknowledge('epinet', 'gui')"
    r = subprocess.run([sys.executable, "-c", code], env=served["env"], text=True, capture_output=True,
                       stdin=subprocess.DEVNULL, timeout=120, cwd=str(H.MACE_CLI.parent))
    assert r.returncode == 0, r.stderr
    return served["xdg"] / "mace" / "licenses" / "epinet.json"


def test_withdraw_needs_the_accept_and_answers_with_the_status_read_again(served):
    base = served["base"]
    rec = _ack(served)
    assert rec.is_file()
    st, _, s = U.req(base, "api/install/status?page=access")
    assert next(x for x in s["rows"] if x["id"] == "epinet")["state"] == "found"
    st, _, r = U.post(base, "api/install/withdraw", {"id": "epinet"})
    assert st == 409 and r["withdraw"]["text"].startswith("Withdraw your acknowledgment of EPINET"), r
    assert rec.is_file()
    st, _, r = U.post(base, "api/install/withdraw", {"id": "epinet", "accept": True})
    assert st == 200 and not rec.is_file(), r
    row = next((x for x in r["rows"] if x["id"] == "epinet"), None)
    assert row is None or row["state"] != "found", row        # read again, not the status from before
    st, _, r = U.post(base, "api/install/withdraw", {"id": "epinet", "accept": True})
    assert st == 400 and "epinet" in r["error"], r
