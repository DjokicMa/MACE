"""UXR2-e1: the Submit routes' new answer fields, through the real `mace gui` server (no browser).

* U-039: a local run answers ``runs``, one row per input it ran (the stub CRYSTAL of tests/test_mace_run_cli.py; the
  failed run's class is its output's, read by the code's own ``classify``).
* U-043: the workflow templates are offered for decks only.
* U-049: ``scheduler.site_rows`` and ``site_note`` under MACE's local queue and SLURM.
"""
import sys
from pathlib import Path

import pytest

import submit_util as SU

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import test_mace_run_cli as MR  # noqa: E402
from test_local_run_stop import _box  # noqa: E402
from test_scheduler_local import _env as local_env, _stop, _system_bin  # noqa: E402,F401  (its autouse fixture)


@pytest.mark.skipif(MR._module_in_login_shell(), reason="a login shell here has `module`: the real CRYSTAL would load")
def test_a_local_run_answers_one_row_per_input(tmp_path):
    from mace import codes
    from mace.recovery import failure_text
    env, _ebroot = _box(tmp_path)
    env.update(STUB_SLEEP="", STUB_IGNORE_TERM="", STUB_FAIL_JOB="b")
    s = SU.Served(tmp_path, **env)
    try:
        s.decks("decks", ["a", "b"], text=MR.DECK)
        st, prev = s.preview(["decks/a.d12", "decks/b.d12"], where="local", options={"cores": 1, "timeout": "10m"})
        assert st == 200 and prev["code"] == 0, prev
        st, res = s.run(prev["preview_id"])
        assert st == 200, res
        status, cls = codes.get().classify(s.root / "decks" / "b.out")
        # base: no "runs" (one exit status and the log's last 8,000 characters for the whole call)
        runs = res.get("runs")
        assert [(r["input"], r["output_rel"], r["state"]) for r in runs or []] == [
            ("decks/a.d12", "decks/a.out", "completed"), ("decks/b.d12", "decks/b.out", "failed")], res
        # an output that names no cause is "unknown_error" ("the cause is not known")
        assert runs[1]["error_type"] == (cls or "unknown_error") and             runs[1]["error_text"] == failure_text.sentence(cls or "unknown_error"), runs
        assert runs[0]["error_type"] is None and all(r["seconds"] >= 0 for r in runs), runs
    finally:
        s.stop()


@pytest.fixture(scope="module")
def srv(tmp_path_factory):
    s = SU.Served(tmp_path_factory.mktemp("e1api"))
    s.decks("decks", ["a"])
    from test_codes_lammps_read import assemble
    assemble("h4-diamond-rattled-maxiter3", s.root / "lmp")
    yield s
    s.stop()


def test_workflow_templates_are_offered_for_decks_only(srv):
    st, deck = srv.preview(["decks/a.d12"])
    assert st == 200 and deck["templates"], deck
    st, lmp = srv.preview(["lmp/job.lmp"])
    # base: CRYSTAL's chains ("basic_opt", "charge_analysis", ...) for a LAMMPS input
    assert st == 200 and lmp["templates"] == [], lmp["templates"]
    assert lmp["codes"] == ["lammps"] and deck["codes"] == ["crystal"], (lmp["codes"], deck["codes"])


def test_slurm_answers_every_site_row(srv):
    st, _, caps = srv.req("api/submit/capabilities")
    q = caps["scheduler"]
    # base: no site_rows
    assert st == 200 and q["name"] == "slurm" and {"qos", "constraint", "node-types", "walltime"} <= set(q.get("site_rows", [])), q
    assert "site_note" not in q, q


def test_the_local_queue_says_what_it_leaves_out(tmp_path):
    env = local_env(tmp_path, site_text='[scheduler]\nbackend = "none"\n[scheduler.none]\ncores = 2\n')
    from guiharness import start_server
    import p4util as U
    root = tmp_path / "proj"
    root.mkdir()
    proc, base, _ = start_server(root, tmp_path / "xdg", MACE_GUI_NO_WARMUP="1", **env)
    try:
        st, _, caps = U.req(base, "api/submit/capabilities")
        q = caps["scheduler"]
        assert st == 200 and q["name"] == "none", q
        assert not {"qos", "constraint", "node-types", "walltime", "extra"} & set(q.get("site_rows", ["qos"])), q
        assert q.get("site_note") == ("No scheduler on this machine: jobs run in MACE's local queue, at most 2 cores at "
                                      "once. No account applies."), q
    finally:
        proc.terminate()
        proc.wait(timeout=60)
        _stop(env["MACE_LOCAL_QUEUE_DIR"])
