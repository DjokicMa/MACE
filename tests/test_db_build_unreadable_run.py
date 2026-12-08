"""The folder build goes on past a run it cannot read (DBV-SPEC §12.1 WO-3; FIX-P456c).

A LAMMPS run whose ``.data`` file is not beside its log (the recorded HPCC run ``opt-diamond`` as shipped, its
``.data.gz`` not unpacked) stopped ``mace analyze --extract-properties DIR --register`` with a
``FileNotFoundError`` traceback (rc 1), and every run after it was left unread. Now that run is skipped with the
reason and the build stores the good run beside it (``sp-diamond``, unpacked) exactly as a build of it alone does.
Real recorded runs (``tests/data/lammps/hpcc``), the real CLI as a subprocess, on the tree that holds the input
viewer's D6 (its check reads the ``.data`` too: the same ``OSError``)."""
import gzip
import os
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

from conftest import REPO_ROOT

HPCC = REPO_ROOT / "tests" / "data" / "lammps" / "hpcc"
MACE_CLI = REPO_ROOT / "mace_cli"


def _env(tmp_path):
    e = {k: v for k, v in os.environ.items()
         if k not in ("COLORTERM", "TERM", "NO_COLOR", "MACE_HOME", "PYTHONPATH", "MACE_DB_JOURNAL", "MACE_DB_LOCKING")}
    home = tmp_path / "home"
    home.mkdir(exist_ok=True)
    e.update(HOME=str(home), XDG_CONFIG_HOME=str(home / ".config"), MACE_CONFIG_DIR=str(home / ".config" / "mace"),
             OMP_NUM_THREADS="1", MACE_NO_BANNER="1")
    return e


def _copy(run: str, dest: Path, unpack: bool):
    dest.mkdir(parents=True)
    for f in (HPCC / run).iterdir():
        if f.suffix == ".gz" and unpack:
            (dest / f.stem).write_bytes(gzip.decompress(f.read_bytes()))
        else:
            shutil.copyfile(f, dest / f.name)


def _build(tmp_path, folder: Path):
    db = folder / "materials.db"
    return subprocess.run([sys.executable, str(MACE_CLI), "analyze", "--extract-properties", str(folder),
                           "--db-path", str(db), "--register"], cwd=str(folder), env=_env(tmp_path),
                          capture_output=True, text=True, timeout=600, stdin=subprocess.DEVNULL), db


def _counts(db: Path):
    with sqlite3.connect(db) as c:
        return (c.execute("SELECT COUNT(*) FROM calculations").fetchone()[0],
                c.execute("SELECT COUNT(*) FROM properties").fetchone()[0],
                sorted(r[0] for r in c.execute("SELECT property_name FROM properties")))


def test_a_lammps_run_without_its_data_file_is_skipped_and_the_build_goes_on(tmp_path):
    both = tmp_path / "both"
    _copy("opt-diamond", both / "opt", unpack=False)      # as shipped: diamond_ff_lmp_opt_UFF4MOF.data.gz only
    _copy("sp-diamond", both / "sp", unpack=True)
    alone = tmp_path / "alone"
    _copy("sp-diamond", alone / "sp", unpack=True)

    r, db = _build(tmp_path, both)
    text = r.stdout + r.stderr
    assert r.returncode == 0, text[-3000:]
    assert "Traceback" not in text and "FileNotFoundError" not in text, text[-3000:]
    # one line naming the skipped run and its reason (the file the run's input reads: its read_data line)
    assert "read_data       diamond_ff_lmp_opt_UFF4MOF.data" in \
        (HPCC / "opt-diamond" / "diamond_ff_lmp_opt_UFF4MOF.lmp").read_text()
    lines = [ln for ln in text.splitlines() if "diamond_ff_lmp_opt_UFF4MOF.data is not beside the run" in ln]
    assert lines == ["   ⏭️  Skipping: its data file diamond_ff_lmp_opt_UFF4MOF.data is not beside the run"], text

    r1, db1 = _build(tmp_path, alone)
    assert r1.returncode == 0, (r1.stdout + r1.stderr)[-3000:]
    # the good run is stored as a build of it alone stores it: its row and its property rows
    n, n_props, names = _counts(db)
    assert (n, n_props, names) == _counts(db1)
    assert n == 1 and n_props > 0
