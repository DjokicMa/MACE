"""A folder build records a hand-written Quantum ESPRESSO run whose pseudopotential files are not there (U-300).

Update from Folder (`mace analyze --extract-properties .`) records such a run: its run record lists the files
as not found and carries the note "pseudopotential files not found: not verified" (stored in the row's
settings, `pseudo.note`). `mace run` and `mace submit` keep the refusal of contract QC13 (exit status 2, the
same sentence), also after a build has written the record. Real runs: tests/data/qe F04 (diamond relax), F05
(vc-relax), F13c (stopped at max_seconds) and F13d (pw.x stopped by a missing UPF; its input, which the fixture
does not keep, is F04's with that file named), each without its UPF files."""
import json
import os
import shutil
import sqlite3
import subprocess
import sys

import pytest

from conftest import REPO_ROOT

MACE_CLI = REPO_ROOT / "mace_cli"
QE = REPO_ROOT / "tests" / "data" / "qe"
NOTE = "pseudopotential files not found: not verified"


def _env(tmp_path):
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    (tmp_path / "home").mkdir(exist_ok=True)
    env.update(HOME=str(tmp_path / "home"), MACE_NO_BANNER="1", MACE_SITE_CONFIG="none", OMP_NUM_THREADS="1",
               PYTHONNOUSERSITE="1", MPLBACKEND="Agg")
    return env


def _cli(args, cwd, tmp_path):
    return subprocess.run([sys.executable, str(MACE_CLI), *args], cwd=str(cwd), env=_env(tmp_path),
                          capture_output=True, text=True, timeout=600, stdin=subprocess.DEVNULL)


def _case(tmp_path, name):
    where = tmp_path / name
    where.mkdir()
    if name == "F13d_missing_upf":
        text = (QE / "F04_diamond_relax" / "F04_diamond_relax.pwi").read_text()
        (where / "F13d_missing_upf.pwi").write_text(text.replace("C_std.upf", "C_absent.upf"))
        shutil.copyfile(QE / name / f"{name}.pwo", where / f"{name}.pwo")
    else:
        for p in (QE / name).iterdir():
            if p.suffix in (".pwi", ".pwo"):
                shutil.copyfile(p, where / p.name)
    os.utime(where / f"{name}.pwo", (1e9, 1e9))
    assert not (where / "pseudo").exists()
    return where


@pytest.mark.parametrize("name", ["F04_diamond_relax", "F05_diamond_vcrelax", "F13c_max_seconds", "F13d_missing_upf"])
def test_a_build_records_the_run_without_its_upf(tmp_path, name):
    where = _case(tmp_path, name)
    r = _cli(["analyze", "--extract-properties", ".", "--db-path", "materials.db"], where, tmp_path)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    with sqlite3.connect(f"file:{where / 'materials.db'}?mode=ro", uri=True) as conn:
        rows = conn.execute("SELECT input_file, settings_json FROM calculations").fetchall()
    assert len(rows) == 1, (rows, r.stdout[-2000:])
    assert rows[0][0].endswith(f"{name}.pwi")
    assert json.loads(rows[0][1] or "{}").get("pseudo", {}).get("note") == NOTE


def test_mace_run_and_submit_still_refuse_without_the_upf(tmp_path):
    where = _case(tmp_path, "F04_diamond_relax")
    for when in ("before a build", "after a build"):
        r = _cli(["run", "--dry-run", "F04_diamond_relax.pwi"], where, tmp_path)
        assert r.returncode == 2, (when, r.stdout + r.stderr)
        assert "C_std.upf named in ATOMIC_SPECIES is not in" in r.stderr, (when, r.stderr)
        r = _cli(["submit", "--nosubmit", "F04_diamond_relax.pwi"], where, tmp_path)
        assert r.returncode == 2, (when, r.stdout + r.stderr)
        assert "C_std.upf named in ATOMIC_SPECIES is not in" in r.stdout + r.stderr, (when, r.stdout + r.stderr)
        if when == "before a build":
            b = _cli(["analyze", "--extract-properties", ".", "--db-path", "materials.db"], where, tmp_path)
            assert b.returncode == 0, b.stdout[-2000:] + b.stderr[-2000:]
            assert (where / "F04_diamond_relax.mace.json").is_file()
