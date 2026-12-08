"""FIX2-P456c row 12, F2-RECOVER-CELLS: ``mace recover`` run for real on PBS and on MACE's local queue.

``docs/schedulers.md``'s "What works where" table said "not tested (4)" for ``mace recover`` on PBS and the local
queue. These cases run it through ``mace_cli`` (``--dry-run``, then ``--yes``) on tests/test_codes_qe_recovery.py's
failed QE SCF (PQ-B's golden diamond_sp input, recovery off when the job ended), its job script reused: on the fake
OpenPBS of ``tests/fake_pbs.py`` (the job script written again for the PBS site first, as recover asks of a SLURM
one) the fixed input goes to ``qsub``; on the local queue (a PATH without any scheduler's tools) it is queued on this
machine (``queue.json``); no SLURM command runs on either. The table's cells now say "yes (4)".
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from conftest import REPO_ROOT
from test_scheduler_local import _system_bin, queues  # noqa: F401  (fixtures)


def _recover(tmp_path, work, env, *args):
    db = tmp_path / "materials.db"
    p = subprocess.run([sys.executable, str(REPO_ROOT / "mace_cli"), "--no-banner", "recover", *args, "--db", str(db)],
                       cwd=str(work), env=env, capture_output=True, text=True, timeout=600)
    assert p.returncode == 0, p.stdout[-4000:] + p.stderr[-2000:]
    return p.stdout


@pytest.mark.parametrize("backend", ["pbs", "none"])
def test_mace_recover_resubmits_on_the_sites_scheduler(tmp_path, backend, queues):
    import test_codes_qe_recovery as Q
    from fake_pbs import FakePbs
    from test_fix_p456h_scheduler import _calls, _stand_ins
    renders = tmp_path / "render"
    job_sh = {"diamond_sp": Q.render_job_sh(renders, sorted((Q.GOLDEN / "diamond_sp").iterdir()), "job.pwi")[0]}
    work, db, calc_id = Q._failed_scf(tmp_path, job_sh)
    site_file = tmp_path / "site.toml"
    # a PBS site starts MPI with mpirun (site_check's rule; tests/test_fix_p456h_engine.py's _pbs)
    site_file.write_text(site_file.read_text().replace('launcher = "srun"', 'launcher = "mpirun"')
                         + f'\n[scheduler]\nbackend = "{backend}"\n'
                         + ("[scheduler.none]\ncores = 1\n" if backend == "none" else ""))
    import test_scheduler_local as L
    fake = FakePbs(tmp_path / "fp", "openpbs")
    env = Q.child_env(tmp_path, fake)
    log = tmp_path / "slurm-calls.log"
    if backend == "none":                     # no scheduler's tools on PATH: the local queue runs here
        env["PATH"] = L._base_path()
        env["MACE_SLURM_CONF_PATHS"] = str(tmp_path / "no-slurm.conf")      # the node's slurm.conf is not read
        qdir = tmp_path / "queue"
        env["MACE_LOCAL_QUEUE_DIR"] = str(qdir)
        queues(str(qdir))
    env["PATH"] = f"{_stand_ins(tmp_path / 'slurm', log)}{os.pathsep}{env['PATH']}"     # any SLURM tool logged
    if backend == "pbs":                      # recover refuses a SLURM job script on PBS: written again for PBS
        r = subprocess.run([sys.executable, str(REPO_ROOT / "mace_cli"), "--no-banner", "submit", "--nosubmit",
                            "--overwrite-sh", "job.pwi"], cwd=str(work), env=env, input="y\n", capture_output=True,
                           text=True, timeout=600)
        assert r.returncode == 0 and "#PBS" in (work / "job.sh").read_text(), r.stdout[-3000:] + r.stderr[-2000:]
    dry = _recover(tmp_path, work, env, "--dry-run")
    want = {"pbs": f"cd {work} && qsub job.sh", "none": "mace recover would queue job.sh on this machine"}[backend]
    assert want in dry, dry[-3000:]
    _recover(tmp_path, work, env, "--yes")
    rows = Q.db_rows(db)
    assert rows[calc_id]["status"] == "resubmitted", rows[calc_id]
    (new,) = [r for r in rows.values() if r["calc_id"] != calc_id]
    assert new["status"] == "submitted" and new["slurm_job_id"], new
    if backend == "pbs":
        (q,) = fake.calls("qsub")
        assert q["argv"][-1] == "job.sh" and Path(q["cwd"]).resolve() == work.resolve(), q
    else:
        jobs = json.loads((qdir / "queue.json").read_text())["jobs"]
        assert [j["id"] for j in jobs] == [new["slurm_job_id"]] and Path(jobs[0]["cwd"]).resolve() == work.resolve()
        assert fake.calls("qsub") == []
    assert _calls(log) == []


def test_the_table_says_what_ran():
    """docs/schedulers.md's "What works where": the mace recover row says yes on all three, with note 4."""
    text = (REPO_ROOT / "docs" / "schedulers.md").read_text()
    (row,) = [l for l in text.splitlines() if l.startswith("| `mace recover` |")]
    assert [c.strip() for c in row.strip("|").split("|")][1:] == ["yes", "yes (4)", "yes (4)"], row
