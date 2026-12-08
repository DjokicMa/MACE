"""U-279: every command that counts your queued jobs counts the ones SLURM counts against your submit limit.

A plain ``squeue -u <user>`` hides jobs in partitions it does not show by default; ``mace queue status`` reads
``squeue -a -u <user> -h -r`` (mace/queue/budget.py ``squeue_snapshot``). Here a fake ``squeue`` lists 6 jobs
(3 running, 3 pending) plainly and 343 (21 running, 322 pending) with ``-a``, as a real cluster did with an
array on a hidden partition. ``mace manager --status``, the manager's own throttle, ``mace cluster``,
``mace cluster limits`` and ``mace monitor --action stats`` must all count 343, and two ``limits_view`` reads
within the cache time ask SLURM once (the GUI's Cluster view polls it).
"""
import json
import os
import sqlite3
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent / "cluster"))
from cluster_fixtures import ASSOC_TEXT, NODES_TEXT, PARTITIONS_TEXT, QOS_TEXT, RES_NONE, SSHARE_TEXT, assoc_mgr  # noqa: E402
from conftest import REPO_ROOT  # noqa: E402
from fake_slurm import HERE  # noqa: E402
from queue_budget_helpers import OPT_D12, _mace, setup  # noqa: E402

VISIBLE = (3, 3)              # running, pending in a plain squeue
HIDDEN = (18, 319)            # more of the user's jobs, listed only with -a


def _fake(tmp_path):
    state = {"nodes_text": NODES_TEXT, "partitions_text": PARTITIONS_TEXT, "res_text": RES_NONE,
             "assoc_text": ASSOC_TEXT, "qos_text": QOS_TEXT, "sshare_text": SSHARE_TEXT,
             "assoc_mgr": assoc_mgr(user="tester", used=343), "cluster_name": "cpu-cluster",
             "sinfo_text": "general-short|up|4:00:00|10|5/3/2/10\ngeneral-long*|up|7-00:00:00|6|3/2/1/6"}
    fake, env = setup(tmp_path, state=state)
    recs, visible = [], []
    n = 7000
    for hidden, (run, pend) in ((False, VISIBLE), (True, HIDDEN)):
        for state_name, count in (("RUNNING", run), ("PENDING", pend)):
            for _ in range(count):
                r = {"id": str(n), "state": state_name, "reason": "Priority" if state_name == "PENDING" else "None",
                     "name": f"job{n}", "command": "", "start": "N/A", "timeleft": "1:00:00", "user": "tester",
                     "account": "acct1", "cpus": 4, "partition": "hidden-part" if hidden else "general-long"}
                recs.append(r)
                if not hidden:
                    visible.append(r)
                n += 1
    st = fake.load()
    st["records"] = recs
    fake.save(st)
    Path(str(fake.state_file) + ".visible").write_text(json.dumps(dict(st, records=visible), indent=1))
    # squeue without -a lists only the visible partitions' jobs; every call is logged as before
    (fake.bindir / "squeue").write_text(
        "#!/bin/bash\n"
        'case " $* " in *" -a "*) ;; *) export FAKE_SLURM_STATE="$FAKE_SLURM_STATE.visible";; esac\n'
        f'exec "{sys.executable}" "{HERE / "fake_slurm.py"}" squeue "$@"\n')
    (fake.bindir / "squeue").chmod(0o755)
    return fake, env


@pytest.fixture
def fs(tmp_path):
    return _fake(tmp_path)


def _ok(p):
    assert p.returncode == 0, p.stdout + p.stderr
    return p.stdout + p.stderr


def test_the_fake_lists_6_plainly_and_343_with_a(fs, tmp_path):
    import subprocess
    fake, env = fs
    plain = subprocess.run(["squeue", "-u", "tester", "-h"], env=env, capture_output=True, text=True)
    every = subprocess.run(["squeue", "-a", "-u", "tester", "-h", "-r"], env=env, capture_output=True, text=True)
    assert len(plain.stdout.splitlines()) == 6 and len(every.stdout.splitlines()) == 343


def test_manager_status_counts_343(fs, tmp_path):
    from mace.database.materials import MaterialDatabase
    fake, env = fs
    MaterialDatabase(str(tmp_path / "materials.db"))     # S-21 (UXR2-s row 13): --status reads an existing database
    out = _ok(_mace(tmp_path, env, "manager", "--status"))
    assert "Running Jobs: 21" in out and "Pending Jobs: 322" in out, out


def test_the_managers_throttle_counts_343(fs, tmp_path):
    """--max-jobs 345: 343 of the user's jobs are queued, so 2 of the 3 decks fit."""
    fake, env = fs
    work = tmp_path / "work"
    work.mkdir()
    for name in ("MgO", "CaO", "SrO"):
        (work / f"{name}_opt.d12").write_text(OPT_D12)
    out = _ok(_mace(tmp_path, env, "manager", "--d12-dir", ".", "--max-jobs", "345", "--reserve", "0", cwd=work))
    assert "Queue nearly full (345/345), skipping new submissions" in out, out
    with sqlite3.connect(work / "materials.db") as conn:
        rows = conn.execute("SELECT status FROM calculations").fetchall()
    assert sorted(r[0] for r in rows) == ["submitted", "submitted"], (rows, out)


def test_monitor_stats_counts_343(fs, tmp_path):
    fake, env = fs
    out = _ok(_mace(tmp_path, env, "monitor", "--action", "stats"))
    assert "Queue jobs: 343" in out, out


def test_cluster_overview_and_limits_count_343(fs, tmp_path):
    fake, env = fs
    out = _ok(_mace(tmp_path, env, "cluster"))
    assert "Your jobs: 21 running · 322 pending" in out, out
    data = json.loads(_ok(_mace(tmp_path, env, "cluster", "limits", "--json")))
    assert (data["usage"]["running"], data["usage"]["pending"], data["usage"]["submitted"]) == (21, 322, 343)
    acct1 = [a for a in data["associations"] if a["account"] == "acct1"][0]
    assert (acct1["running"], acct1["submitted"]) == (21, 343)


def test_two_limits_reads_within_the_cache_time_ask_squeue_once(fs, tmp_path, monkeypatch):
    """The GUI's Cluster view polls limits_view: the -a read is cached as the reader's other reads are."""
    fake, env = fs
    for k in ("PATH", "FAKE_SLURM_STATE", "FAKE_SLURM_LOG", "FAKE_SLURM_HOOK_LOG", "USER", "XDG_CACHE_HOME",
              "MACE_SITE_CONFIG"):
        monkeypatch.setenv(k, env[k])
    monkeypatch.setenv("LOGNAME", "tester")
    from mace.cluster import query, views
    query._which_cache.clear()
    query._name_cache.clear()
    a = views.limits_view()
    b = views.limits_view()
    assert a["usage"]["submitted"] == b["usage"]["submitted"] == 343
    every = [c for c in fake.calls("squeue") if "-a" in c["argv"]]
    assert len(every) == 1, fake.calls("squeue")
