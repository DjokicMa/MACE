"""A material's ``source_file`` when its first registered run is a properties run (FIX-P456c: F456-95, SXS D1).

The folder build registers a folder's outputs in sorted path order, so diamond's BAND/ run (its input a ``.d3``)
made the material, and ``materials.source_file`` stayed NULL although FREQ/ holds the deck ``diamond_freq.d12``.
Rule (``MaterialDatabase.create_calculation``): a material with no source file takes the input of its first
calculation, in creation order, that is a ``.d12`` or ``.cif``; a set one never moves. The example suite's own runs,
the real CLI as a subprocess; the expected path is read from the folder listing."""
import lzma
import shutil
import sqlite3
import subprocess
import sys

from helpers import REPO_ROOT, mace_env

DIAMOND = REPO_ROOT / "examples" / "suite" / "2-dense-3d" / "diamond"


def _copy(dirs, dest):
    for d in dirs:
        (dest / d).mkdir(parents=True)
        for f in (DIAMOND / d).iterdir():
            if f.suffix == ".xz":
                (dest / d / f.stem).write_bytes(lzma.decompress(f.read_bytes()))
            else:
                shutil.copyfile(f, dest / d / f.name)


def _build(tmp_path, folder):
    env = mace_env(tmp_path, USER="tester", OMP_NUM_THREADS="1")
    env.pop("PYTHONPATH", None)
    r = subprocess.run([sys.executable, str(REPO_ROOT / "mace_cli"), "--no-banner", "analyze", "--extract-properties",
                        str(folder), "--db-path", str(folder / "materials.db"), "--register"], cwd=str(folder),
                       env=env, capture_output=True, text=True, timeout=900, stdin=subprocess.DEVNULL)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    with sqlite3.connect(folder / "materials.db") as c:
        return dict(c.execute("SELECT material_id, source_file FROM materials").fetchall())


def test_a_band_run_before_the_freq_deck_gives_the_material_the_freq_deck(tmp_path):
    folder = tmp_path / "diamond"
    _copy(["BAND", "FREQ"], folder)
    first = sorted(p for p in folder.rglob("*") if p.suffix in (".d12", ".cif", ".d3"))
    assert [p.relative_to(folder).as_posix() for p in first] == ["BAND/diamond_band.d3", "FREQ/diamond_freq.d12"]
    got = _build(tmp_path, folder)
    assert got == {"diamond": str((folder / "FREQ" / "diamond_freq.d12").resolve())}, got


def test_a_set_source_file_does_not_move(tmp_path):
    folder = tmp_path / "diamond"
    _copy(["FREQ", "OPT"], folder)           # FREQ/ sorts first: its deck is the material's, OPT's never replaces it
    got = _build(tmp_path, folder)
    assert got == {"diamond": str((folder / "FREQ" / "diamond_freq.d12").resolve())}, got
