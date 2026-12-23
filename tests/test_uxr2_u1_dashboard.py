"""U-285: ``mace monitor``'s dashboard in a user's words. A database whose three runs failed shows
"Runs  3 failed · 0 running · 0 queued", "Queue  0 of 900 in use" and "Last 24 h  3 failed (mace recover)"
(1.1.6's rows: "DATABASE ... {'failed': 3}", "ERRORS OK 0 in 24h"), no Python dictionary, no "org 0.0%",
the time as HH:MM:SS, the title "MACE: materials and jobs", and nothing wider than 80 columns.

Through ``mace_cli monitor --action status`` (the dashboard printed once) on the fake SLURM with an empty queue.
"""
import re

import pytest

from conftest import REPO_ROOT
from queue_budget_helpers import _mace, own, setup


@pytest.fixture
def three_failed(tmp_path):
    fake, env = setup(tmp_path)
    work = tmp_path / "work"
    work.mkdir()
    import sys
    sys.path.insert(0, str(REPO_ROOT))
    from mace.database.materials import MaterialDatabase
    db = MaterialDatabase(str(work / "materials.db"))
    for name in ("a", "b", "c"):
        db.create_material(material_id=name, formula="C2")
        calc = db.create_calculation(material_id=name, calc_type="OPT", input_file=str(work / f"{name}.d12"),
                                     work_dir=str(work))
        db.update_calculation_status(calc, "failed", error_type="scf_convergence")
    env = dict(env, COLUMNS="80")
    own(env, work)
    return env, work


def test_dashboard_rows_in_a_users_words(three_failed, tmp_path):
    env, work = three_failed
    p = _mace(tmp_path, env, "monitor", "--action", "status", cwd=work)
    out = p.stdout + p.stderr
    assert p.returncode == 0, out
    assert "MACE: materials and jobs" in out, out
    # the name, its state (a badge), the detail
    assert re.search(r"Runs\W+(\S+\s+)?3 failed · 0 running · 0 queued", out), out
    assert re.search(r"Queue\W+(\S+\s+)?0 of 900 in use", out), out
    assert re.search(r"Last 24 h\W+(WARN\s+)?3 failed \(mace recover\)", out), out
    assert "{" not in out and "org " not in out, out
    assert "CRYSTAL" not in out, out
    assert re.search(r"Updated \d\d:\d\d:\d\d(?![.\d])", out), out
    assert not re.search(r"\d\d:\d\d:\d\d\.\d", out), out
    assert max(len(line) for line in out.splitlines()) <= 80, out
