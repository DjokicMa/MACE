"""The run record of a child stored before its parent (the queue callback stores one run at a time): the child's
method (a properties run takes its parent's) and its lineage edge must be what they are when the parent is stored
first. Each run is stored by its own `mace analyze --extract-properties --register` (one build per run, as the
callback's one ``run_record.finish_build`` per run), on the example suite's diamond SP and its BAND run."""
import lzma
import os
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DIAMOND = ROOT / "examples" / "suite" / "2-dense-3d" / "diamond"


def _stage(dest: Path) -> Path:
    for sub in ("SP", "BAND"):
        (dest / sub).mkdir(parents=True)
        for f in (DIAMOND / sub).iterdir():
            if f.name.endswith(".xz"):
                with lzma.open(f) as zin, open(dest / sub / f.name[:-3], "wb") as out:
                    shutil.copyfileobj(zin, out)
            else:
                shutil.copyfile(f, dest / sub / f.name)
    return dest


def _store(root: Path, folder: Path):
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "COLORTERM", "TERM")}
    env.update(MACE_SITE_CONFIG=str(root / "site.toml"), MACE_FOLDER_SETTINGS="none", NO_COLOR="1", TMPDIR=str(root))
    r = subprocess.run([sys.executable, str(ROOT / "mace_cli"), "--no-banner", "analyze", "--extract-properties",
                        str(folder), "--db-path", str(root / "materials.db"), "--register"], cwd=str(root), env=env,
                       capture_output=True, text=True, timeout=900, stdin=subprocess.DEVNULL)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]


def _band_row(root: Path):
    with sqlite3.connect(str(root / "materials.db")) as conn:
        conn.row_factory = sqlite3.Row
        r = conn.execute("SELECT method_json, method_fingerprint, prerequisite_calc_id, flags_json FROM calculations "
                         "WHERE output_file LIKE '%diamond_band.out'").fetchone()
        sp = conn.execute("SELECT calc_id FROM calculations WHERE output_file LIKE '%diamond_sp.out'").fetchone()[0]
    return dict(r), sp


def test_parent_first_fills_the_child(tmp_path):
    root = _stage(tmp_path / "first")
    _store(root, root / "SP")
    _store(root, root / "BAND")
    band, sp = _band_row(root)
    assert band["prerequisite_calc_id"] == sp and band["method_json"]
    # a re-store of the parent changes nothing of the child
    _store(root, root / "SP")
    assert _band_row(root)[0] == band


def test_child_first_gets_the_same_record(tmp_path):
    first = _stage(tmp_path / "first")
    _store(first, first / "SP")
    _store(first, first / "BAND")
    want, _ = _band_row(first)
    root = _stage(tmp_path / "child")
    _store(root, root / "BAND")
    _store(root, root / "SP")
    band, sp = _band_row(root)
    assert band["prerequisite_calc_id"] == sp
    assert band["method_json"] == want["method_json"] and band["flags_json"] == want["flags_json"]
    # a third order, the parent stored again: nothing of the child changes
    _store(root, root / "SP")
    assert _band_row(root)[0] == band
