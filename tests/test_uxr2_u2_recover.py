"""`mace recover`'s texts: where no database is, an unknown calculation or error class, a calculation that has
not failed, a failed row with no class yet, and the plan's two-line table. Real `mace_cli` subprocesses,
tests/fake_slurm.py on PATH, the real failed outputs of the test/ corpus (as test_recover_resubmits.py)."""
import json
import re
import shlex
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from fake_slurm import FakeSlurm
from test_recover_resubmits import MACE_CLI, _env, _seed
from test_recover_resubmits import _recover as _recover_as_is
from test_uxr2_u2_engine import _without_ase_line


def _recover(*args, **kw):
    return _without_ase_line(_recover_as_is(*args, **kw))


def _files(folder):
    return sorted(p.name for p in folder.iterdir())


def test_stats_without_a_database_says_so_and_creates_nothing(tmp_path):
    """S-21: 1.1.6 created an empty materials.db and printed its zero counts with status 0."""
    env = _env(tmp_path, FakeSlurm(tmp_path / "fs"))
    w = tmp_path / "empty"
    w.mkdir()
    r = _recover(env, w, "--action", "stats")
    assert (r.returncode, r.stderr.strip()) == (2, "mace recover: no materials.db in this folder"), (
        r.returncode, r.stdout, r.stderr)
    assert _files(w) == [], _files(w)
    r = _recover(env, w, "--action", "stats", "--db", "sub/materials.db")
    assert (r.returncode, r.stderr.strip()) == (2, "mace recover: no materials.db in sub"), r.stderr
    assert _files(w) == [], _files(w)


def test_recover_without_a_tracked_database_keeps_status_0(tmp_path):
    """The resubmitting command creates nothing here in 1.1.6 either: the sentence's form only, status 0."""
    env = _env(tmp_path, FakeSlurm(tmp_path / "fs"))
    w = tmp_path / "empty"
    w.mkdir()
    for args, where in (([], "this folder"), (["--dry-run"], "this folder"),
                        (["--db", "/nonexistent/materials.db"], "/nonexistent"), (["--dir", "sub"], "sub")):
        r = _recover(env, w, *args)
        assert (r.returncode, r.stdout) == (0, f"mace recover: no materials.db in {where}; nothing to recover.\n"), (
            args, r.returncode, r.stdout, r.stderr)
        assert _files(w) == [], (args, _files(w))


# the exit status of a calculation or class recover does not know, or one that has not failed (S-20b; 0 in
# 1.1.6: S20-TABLE rows 20, 21)
UNKNOWN_STATUS = 2


def test_an_unknown_calculation_class_or_a_row_that_has_not_failed_is_said(tmp_path):
    fake = FakeSlurm(tmp_path / "fs")
    env = _env(tmp_path, fake)
    w = tmp_path / "w"
    cid = _seed(w, "oom_opt")
    done = _seed(w, "oom_sp", name="sp", material="sp", status="completed", job_id="12346")
    again = _seed(w, "scf", name="scf", material="scf", status="resubmitted", job_id="12347")
    cases = {
        ("--calc-id", "nope"): "mace recover: no calculation 'nope' in materials.db",
        ("--errors", "bogus"): "mace recover: bogus is not an error class (mace recover --help lists them)",
        ("--calc-id", done): f"mace recover: {done} is completed, not failed. To run it again with other "
                             f"settings: mace next sp.out.",
        ("--calc-id", again): f"mace recover: {again} is resubmitted, not failed.",
    }
    for args, line in cases.items():
        r = _recover(env, w, *args, "--dry-run")
        assert r.stderr.splitlines() == [line], (args, r.stderr)
        assert "No failed calculations to recover." not in r.stdout, (args, r.stdout)
        assert r.returncode == UNKNOWN_STATUS, (args, r.returncode)
    assert not fake.calls("sbatch")
    # what is known still plans: a class, a type, the failed id
    for args in (("--errors", "oom"), ("--errors", "memory_error"), ("--calc-id", cid)):
        r = _recover(env, w, *args, "--dry-run")
        assert r.returncode == 0 and cid in r.stdout and not r.stderr.strip(), (args, r.stdout, r.stderr)
    # a database with no failed row keeps its sentence and status 0
    v = tmp_path / "v"
    _seed(v, "oom_sp", name="sp", status="completed")
    r = _recover(env, v, "--dry-run")
    assert (r.returncode, r.stdout.strip()) == (0, "No failed calculations to recover."), (r.stdout, r.stderr)


def test_stats_lists_a_failed_row_with_no_class_yet(tmp_path):
    env = _env(tmp_path, FakeSlurm(tmp_path / "fs"))
    w = tmp_path / "w"
    _seed(w, "oom_opt")
    nul = _seed(w, "scf", name="scf", material="scf", job_id="12346")
    with sqlite3.connect(w / "materials.db") as con:
        con.execute("UPDATE calculations SET error_type = NULL WHERE calc_id = ?", (nul,))
        con.execute("UPDATE calculations SET error_type = 'memory_error' WHERE calc_id != ?", (nul,))
    r = _recover(env, w, "--action", "stats")
    assert r.returncode == 0 and "Traceback" not in r.stderr, r.stdout + r.stderr
    lines = r.stdout.splitlines()
    assert "  Not classified yet: 1" in lines and "  Out of memory: 1" in lines, r.stdout


def _pty(env, cwd, cols, *args):
    if shutil.which("script") is None:
        pytest.skip("no script(1) for a terminal")
    cmd = "stty cols %d rows 40; %s %s --no-banner recover %s" % (
        cols, shlex.quote(sys.executable), shlex.quote(str(MACE_CLI)), " ".join(map(shlex.quote, args)))
    r = subprocess.run(["script", "-q", "-e", "-c", cmd, "/dev/null"], cwd=str(cwd), env=dict(env, TERM="dumb"),
                       stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=600)
    return r.returncode, re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", r.stdout.replace("\r\n", "\n"))


def test_the_dry_run_table_has_two_lines_per_run_within_80_columns_and_relative_paths(tmp_path):
    env = _env(tmp_path, FakeSlurm(tmp_path / "fs"))
    w = tmp_path / "w"
    cid = _seed(w, "oom_opt")
    close = _seed(w, "close", name="close", material="close", job_id="12346")
    r = _recover(env, w, "--dry-run")
    assert r.returncode == 0, r.stdout + r.stderr
    out = r.stdout
    assert out.startswith("Failed calculations in materials.db:\n"), out
    assert re.search(rf"^  1  {cid}  \[resubmit\]\n     out of memory \(oom\); retries 0/2, total 0/3; fix: "
                     r"new job script: memory x1\.5 \(at most 200GB\)$", out, re.M), out
    assert re.search(rf"^  2  {close}  \[skip: needs a person\]\n     two atoms are too close \(atoms_too_close\); "
                     r"no automatic recovery: the geometry has to be fixed \(or SMALLDIST set\) by a person$",
                     out, re.M), out
    # one spelling: what the preview names is relative to the folder (the commands keep the stored folder)
    assert re.search(r"^    would write 3_dia3_opt_rev1_recovery_\d{8}_\d{6}\.sh$", out, re.M), out
    assert re.search(r"^      --- 3_dia3_opt_rev1\.sh$", out, re.M), out
    for line in out.splitlines():
        if str(w) in line or str(w.resolve()) in line:
            assert line.startswith("    would run: "), line
    # at 80 columns every line of the table fits
    rc, text = _pty(env, w, 80, "--dry-run")
    table = text[text.index("Failed calculations in"):text.index("to resubmit")].splitlines()[:-1]
    assert rc == 0 and len(table) >= 5, text
    assert all(len(line) <= 80 for line in table), [line for line in table if len(line) > 80]
    assert any(line.startswith("     ") and "fix: new job script" not in line for line in table[2:]), table


ENTRY_FIELDS = ("calc_id", "error_type", "error_class", "error_text", "fix", "state", "why", "retries", "ended_at")


def test_a_fix_that_produces_nothing_is_not_counted_as_ready(tmp_path):
    """An out-of-memory run whose job script is gone: the memory fix has nothing to change. The plan says so
    (state no_fix, a why in words, 0 to resubmit) instead of offering a resubmission that fails."""
    fake = FakeSlurm(tmp_path / "fs")
    env = _env(tmp_path, fake)
    w = tmp_path / "w"
    cid = _seed(w, "oom_opt")
    (w / "3_dia3_opt_rev1.sh").unlink()
    r = _recover(env, w, "--dry-run")
    assert r.returncode == 0, r.stdout + r.stderr
    assert f"  1  {cid}  [nothing to change: not resubmitted]" in r.stdout.splitlines(), r.stdout
    assert "0 to resubmit; 1 whose fix changes nothing." in r.stdout, r.stdout
    doc = json.loads(_recover(env, w, "--dry-run", "--json").stdout)
    (e,) = doc["entries"]
    assert all(k in e for k in ENTRY_FIELDS), sorted(e)
    assert (e["calc_id"], e["state"], e["error_type"], e["error_class"], e["error_text"]) == (
        cid, "no_fix", "memory_error", "oom", "out of memory"), e
    assert e["why"] and "see above" not in e["why"] and e["why"].startswith("the fix produced nothing"), e["why"]
    assert "0 to resubmit" in doc["text"]
    # a ready entry carries the same fields, its why empty
    v = tmp_path / "v"
    _seed(v, "oom_opt")
    (e,) = json.loads(_recover(env, v, "--dry-run", "--json").stdout)["entries"]
    assert all(k in e for k in ENTRY_FIELDS) and e["state"] == "ready" and e["why"] is None, e
    # resubmitting it anyway names the cause, not "(see above)"
    r = _recover(env, w, "--yes")
    assert "see above" not in r.stdout and "Not submitted: the fix produced nothing" in r.stdout, r.stdout
    assert not fake.calls("sbatch")
