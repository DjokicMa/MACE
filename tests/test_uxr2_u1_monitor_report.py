"""U-278: ``mace monitor --action report`` prints its summary as text (no Python dictionary), gives a
recommendation only together with its cause, and writes a file only when ``--output FILE`` is given (1.1.6
always wrote ``system_report_<time>.json`` into the current folder); ``--action stats`` prints the database
size to one decimal ("Database size: 0.1 MB", not "0.140625 MB").

Run through ``mace_cli`` with an empty queue on the fake SLURM, in a folder with a fresh database.
"""
import json
import re

import pytest

from queue_budget_helpers import _mace, setup


@pytest.fixture
def fs(tmp_path):
    fake, env = setup(tmp_path)
    work = tmp_path / "work"
    work.mkdir()
    return env, work


def _ok(p):
    assert p.returncode == 0, p.stdout + p.stderr
    return p.stdout + p.stderr


def test_report_is_text_and_writes_no_file_unasked(fs, tmp_path):
    env, work = fs
    out = _ok(_mace(tmp_path, env, "monitor", "--action", "report", cwd=work))
    assert sorted(p.name for p in work.iterdir() if p.name.startswith("system_report")) == [], out
    assert "{'" not in out and "{}" not in out, out
    assert "Overall Status: {" not in out, out
    # the generic advice of a healthy system is not printed; any recommendation names its cause
    assert "continue regular monitoring" not in out and "automated backups" not in out, out
    for line in out.splitlines():
        if line.lstrip().startswith("- "):
            assert line.rstrip().endswith(")"), out


def test_report_writes_the_file_named_by_output(fs, tmp_path):
    env, work = fs
    out = _ok(_mace(tmp_path, env, "monitor", "--action", "report", "--output", "r.json", cwd=work))
    data = json.loads((work / "r.json").read_text())
    assert "system_status" in data and "recommendations" in data
    assert "r.json" in out
    assert sorted(p.name for p in work.iterdir() if p.name.startswith("system_report")) == []


def test_stats_database_size_has_one_decimal(fs, tmp_path):
    env, work = fs
    out = _ok(_mace(tmp_path, env, "monitor", "--action", "stats", cwd=work))
    m = re.search(r"Database size: (\S+) MB", out)
    assert m and re.fullmatch(r"\d+\.\d", m.group(1)), out
