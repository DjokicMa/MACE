"""GUI Submit for a LAMMPS input through the real `mace gui` (FIX-P1: F1-20, F1-22): the preview names the code's
own output as finished and needs the overwrite tick, the run keeps that output in File History first, and the
dialog says "Inputs", the code's output name and the queue `mace submit` uses: MACE's local queue on a machine
without SLURM (the submit lands in it) and SLURM (sbatch) with the fake SLURM first on PATH.

Sources of the expected values (V2): the run is the committed HPCC LAMMPS minimization
``tests/data/lammps/h4-diamond-rattled-maxiter3`` (its ``job.log``: ``submitlammps.sh`` writes ``-log "$JOB.log"``);
the queue entry is ``mace.submission.scheduler.local``'s ``queue.json`` (its ``jobs`` list); the texts are the dialog's
(FIX-P1 provisional strings: "Inputs (n)", "This machine's queue (MACE's local queue)", "SLURM (sbatch)").
"""
import json
import shutil
import time

import pytest

import guiharness as H
import p4util as U
import submit_util as SU

pytestmark = pytest.mark.gui


def _lammps_root(tmp):
    from test_codes_lammps_read import assemble
    root = tmp / "proj"
    root.mkdir(parents=True)
    assemble("h4-diamond-rattled-maxiter3", root / "lmp")
    return root


# ---------------------------------------------------------------- the routes (fake SLURM, no browser)
@pytest.fixture(scope="module")
def srv(tmp_path_factory):
    s = SU.Served(tmp_path_factory.mktemp("subcodes"))
    from test_codes_lammps_read import assemble
    assemble("h4-diamond-rattled-maxiter3", s.root / "lmp")
    yield s
    s.stop()


def test_a_finished_lammps_log_needs_the_tick_and_is_kept_before_the_run(srv):
    log = srv.root / "lmp" / "job.log"
    before = log.read_bytes()
    st, prev = srv.preview(["lmp/job.lmp"])
    assert st == 200 and prev.get("code") == 0, prev
    assert "lmp/job.log" in [f["out_rel"] for f in prev["conflicts"]["finished"]], prev["conflicts"]
    assert prev["needs"]["overwrite"] is True
    assert "lmp/job.log" in prev["job_writes"] and not any(w.endswith((".out", ".f9")) for w in prev["job_writes"])
    st, res = srv.run(prev["preview_id"])
    assert st == 409 and res.get("need") == "overwrite", res
    st, prev = srv.preview(["lmp/job.lmp"])
    st, res = srv.run(prev["preview_id"], confirm_overwrite=True)
    assert st == 200 and res["code"] == 0, res
    assert "lmp/job.log" in res["history"], res              # File History kept the finished log first
    assert srv.calls("sbatch")
    assert before


# ---------------------------------------------------------------- the dialog (Firefox)
def _dialog(drv, target, timeout=90):
    drv.execute_script("document.getElementById('submit-dialog')?.remove()")
    drv.execute_script("window.__mace.run('calc.submit', {paths: [arguments[0]]})", target)
    H.wait(drv, "return !!document.querySelector('#submit-dialog[open]')", 30)
    H.wait(drv, "const d = document.querySelector('#submit-dialog'); return d && d.querySelector('[data-part=command]')"
                " && !d.querySelector('[data-part=previewing]')", timeout)


def _texts(drv):
    return drv.execute_script("""const d = document.querySelector('#submit-dialog');
        const k = d.querySelector('[data-part=decks]').closest('.sub-row').querySelector('.sub-k').textContent;
        const r = d.querySelector('input[name=sub-where][value=slurm]');
        return {title: d.querySelector('#submit-title').textContent, inputs: k,
                slurm: r ? r.closest('label').textContent.trim() : null, slurmDisabled: r ? r.disabled : null,
                slurmChecked: r ? r.checked : null, body: d.querySelector('.dlg-body').innerText,
                button: d.querySelector('[data-act=submit]').textContent}""")


@pytest.fixture
def none_app(tmp_path):
    pytest.importorskip("selenium.webdriver")
    root = _lammps_root(tmp_path)
    (tmp_path / "home").mkdir()
    env = {"PATH": "/usr/bin:/bin", "MACE_LOCAL_QUEUE_DIR": str(tmp_path / "queue"), "MACE_HOSTNAME": "ws1.example.org",
           "MACE_SLURM_CONF_PATHS": "", "MACE_SITE_CONFIG": str(tmp_path / "site.toml"), "HOME": str(tmp_path / "home"),
           "MACE_VERSION_PROBE": "0"}
    if any(shutil.which(t, path="/usr/bin:/bin") for t in ("sbatch", "qsub", "bsub", "sinfo")):
        pytest.skip("this machine has a job scheduler's tools in /usr/bin")
    a = U.start_app(tmp_path, root=root, **env)
    try:
        yield a, tmp_path
    finally:
        U.stop_app(a)


def test_the_dialog_offers_the_local_queue_without_slurm_and_submits_to_it(none_app):
    (drv, base, root, *_), tmp = none_app
    _dialog(drv, "lmp/job.lmp")
    t = _texts(drv)
    assert t["inputs"] == "Inputs (1)", t
    assert t["slurm"] == "This machine's queue (MACE's local queue)" and t["slurmDisabled"] is False, t
    # it opens on Run on This Node, as without SLURM before; the local queue is the other choice
    assert t["slurmChecked"] is False and t["title"] == "Run on This Node", t
    drv.execute_script("document.querySelector('#submit-dialog input[name=sub-where][value=slurm]').click()")
    H.wait(drv, "return document.querySelector('#submit-title').textContent === \"Submit to MACE's local queue\"", 30)
    H.wait(drv, "const d = document.querySelector('#submit-dialog'); return d.querySelector('[data-part=job-writes]')"
                " && !d.querySelector('[data-part=previewing]')", 90)
    t = _texts(drv)
    assert "lmp/job.log" in t["body"] and "job.out" not in t["body"], t["body"]
    assert "$SCRATCH/crys23" not in drv.execute_script(
        "return document.querySelector('#submit-dialog [data-o=scratch]').placeholder")
    # the finished log needs the tick, then the submit lands in the local queue
    drv.execute_script("document.querySelector('#submit-dialog [data-tick=overwrite]').click()")
    H.wait(drv, "return !document.querySelector('#submit-dialog [data-act=submit]').disabled", 30)
    drv.execute_script("document.querySelector('#submit-dialog [data-act=submit]').click()")
    H.wait(drv, "return !document.querySelector('#submit-dialog[open]')", 120)
    q = tmp / "queue" / "queue.json"
    H._poll(lambda: q.is_file(), 30)
    jobs = json.loads(q.read_text())["jobs"]
    assert [j["name"] for j in jobs] == ["job"] and jobs[0]["cwd"].endswith("/lmp"), jobs
    U.no_errors(drv)


def test_the_dialog_keeps_slurm_with_slurm_on_path(tmp_path):
    pytest.importorskip("selenium.webdriver")
    root = _lammps_root(tmp_path)
    fake = SU.FakeSlurm(tmp_path / "fs", {"sacct": {}})
    env = SU.fake_env(fake, tmp_path)
    env.pop("XDG_CACHE_HOME")
    env.update(MACE_SITE_CONFIG=str(tmp_path / "site.toml"), MACE_VERSION_PROBE="0")
    a = U.start_app(tmp_path, root=root, **env)
    try:
        drv = a[0]
        _dialog(drv, "lmp/job.lmp")
        t = _texts(drv)
        assert t["slurm"] == "SLURM (sbatch)" and t["slurmChecked"] is True and t["title"] == "Submit to SLURM", t
        assert t["inputs"] == "Inputs (1)" and "lmp/job.log" in t["body"], t
        U.no_errors(drv)
    finally:
        U.stop_app(a)
