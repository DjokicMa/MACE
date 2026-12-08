"""U-293: ``mace queue status`` and ``mace queue drain`` say how many jobs another MACE install holds and in which
database: "Held: 0 here; 2 in 1 database of another MACE install (not drained from here):" with the database's
path on the next line (the base printed "Held: 0" and "1 database(s) registered by another MACE install or before
MACE 1.1.7 are not drained from here; ..." without the path or the count). ``--json`` keeps ``other_installs``
(an int) and ``databases``, and adds ``other_databases`` (the paths). A registered database that no longer exists
counts 0 and is not printed.

Two installs (copies of this tree's ``mace/`` and ``mace_cli``) share one queue state folder, as in
tests/test_bug1_drain_install.py.
"""
import json

from queue_budget_helpers import setup
from test_bug1_drain_install import held_db, installs, register_from, run  # noqa: F401  (installs: fixture)


def test_status_and_drain_name_the_other_installs_database(tmp_path, installs):
    fake, env = setup(tmp_path, site_text="[queue]\nbudget = 50\n")
    a, b = installs["a"], installs["b"]
    other = held_db(tmp_path, "other")
    gone = held_db(tmp_path, "gone")
    register_from(b, env, other, tmp_path)
    register_from(b, env, gone, tmp_path)
    gone.unlink()
    line = "Held: 0 here; 2 in 1 database of another MACE install (not drained from here):"
    for args in (("queue", "status"), ("queue", "drain", "--dry-run")):
        p = run(a, env, *args, cwd=tmp_path)
        assert p.returncode == 0, p.stdout + p.stderr
        lines = p.stdout.splitlines()
        assert line in lines, (args, p.stdout)
        assert lines[lines.index(line) + 1].strip() == str(other.resolve()), (args, p.stdout)
        assert str(gone.resolve()) not in p.stdout and "before MACE 1.1.7" not in p.stdout, (args, p.stdout)
    st = json.loads(run(a, env, "queue", "status", "--json", cwd=tmp_path).stdout)
    assert st["other_installs"] == 2 and st["databases"] == []
    assert sorted(st["other_databases"]) == sorted([str(other.resolve()), str(gone.resolve())])
