"""A refusal that a run route answers through its task (202) carries the reasons the same request answers at once
(400): the failed task's record holds the refusals, so the page places them where it places an at-once refusal.
Checked on the Screen panel's Rank run of an index that holds two methods (BK68), through the real `mace gui`
child process; no browser.

Sources of the expected values (V2): the fake MLIP pre-screen runs are tests/test_bld_funnel.py's; the expected
refusals are the server's own 400 for the same request with a long wait."""
import threading
import time

import pytest

import guiharness as H
import p4util as U

pytest.importorskip("ase")

import test_bld_funnel as F  # noqa: E402  (tests/ is on sys.path)

MIXED = "energies from different methods are never compared: rank one method at a time"
ROUTE = "api/builder/run/screen.rank"


@pytest.fixture(scope="module")
def served(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("taskref")
    root, xdg = H.examples_copy(tmp), tmp / "xdg"
    two = F.make_job(root, 3, "two")
    mixed = F.fake_mlip(two, fingerprints={1: "another-model", 4: "another-model"})
    proc, base, _ = H.start_server(root, xdg, MACE_GUI_TEST_HOOKS="1", MACE_GUI_NO_WARMUP="1",
                                   MACE_GUI_MAX_WORKERS="2")
    yield {"base": base, "mixed": mixed.relative_to(root).as_posix()}
    proc.terminate()
    proc.wait(timeout=15)


def _ended(base, tid, timeout=90):
    """The task's record from the tasks list once it has ended."""
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        st, _, r = U.req(base, "api/tasks")
        assert st == 200, r
        rec = next((t for t in r["tasks"] if t["id"] == tid), None)
        if rec is not None and rec["state"] in ("done", "failed", "canceled", "lost"):
            return rec
        threading.Event().wait(0.1)                  # the next look at the list
    raise AssertionError(f"task {tid} did not end in {timeout} s")


def test_a_refusal_through_the_task_carries_the_reasons_of_the_answer_at_once(served):
    base, body = served["base"], {"params": {"rank.screen": served["mixed"]}}
    st, _, now = U.post(base, ROUTE, {**body, "wait": 60})
    assert st == 400, now
    assert MIXED in [r["reason"] for r in now["refusals"]], now
    st, _, det = U.post(base, ROUTE, {**body, "wait": 0})
    assert st == 202 and det.get("detached") is True, (st, det)
    rec = _ended(base, det["task"]["id"])
    assert rec["state"] == "failed", rec
    assert rec["error"] == now["error"]
    assert rec.get("refusals") == now["refusals"], rec


def test_a_task_that_was_not_refused_carries_no_refusals(served):
    base = served["base"]
    st, _, det = U.post(base, "api/test/task", {"seconds": 0.2, "steps": 2, "wait": 0})
    assert st == 202, det
    rec = _ended(base, det["task"]["id"])
    assert rec["state"] == "done", rec
    assert "refusals" in rec and rec["refusals"] is None, rec
