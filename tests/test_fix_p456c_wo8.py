"""DBV-SPEC §12.1 WO-8's checks, the two confirmed ones (FIX-P456c: D9, D11; D10 and the per-atom value are written
findings in the hand-off).

D9: a CRYSTAL run that stopped before CRYSTAL's banner (the stub output of tests/test_mace_run_cli.py, "ERROR ****
SCF **** TOO MANY CYCLES") with its deck beside it was classed "not a CRYSTAL output" and a registering build still
extracted it: a materials row and five property rows whose calc_id is NULL, and no calculation. Now it is one failed
row with no values (a second build: the same row), and such a file with no deck is skipped.
D11: a build that read a QE run before its ``.xml`` was copied back never read it again with --skip-unchanged (the
change test saw only the ``.pwo``): the band gaps the XML gives were missing. The real pw.x run tests/data/qe/hpcc/
d_sp; the expected property names are a fresh build's of the same files."""
import gzip
import shutil
import sqlite3
import subprocess
import sys

from helpers import REPO_ROOT, mace_env

STUB_OUT = " EEEEEEEEEE STARTING  stub Pcrystal for t\n ERROR **** SCF **** TOO MANY CYCLES\n"
DECK = REPO_ROOT / "examples" / "suite" / "2-dense-3d" / "diamond" / "OPT" / "diamond_opt.d12"
D_SP = REPO_ROOT / "tests" / "data" / "qe" / "hpcc" / "d_sp"


def _build(tmp_path, folder, *extra):
    env = mace_env(tmp_path, USER="tester", OMP_NUM_THREADS="1")
    env.pop("PYTHONPATH", None)
    r = subprocess.run([sys.executable, str(REPO_ROOT / "mace_cli"), "--no-banner", "analyze", "--extract-properties",
                        str(folder), "--db-path", str(folder / "materials.db"), "--register", *extra], cwd=str(folder),
                       env=env, capture_output=True, text=True, timeout=600, stdin=subprocess.DEVNULL)
    assert r.returncode == 0 and "Traceback" not in r.stdout + r.stderr, r.stdout[-3000:] + r.stderr[-3000:]
    return r.stdout


def _db(folder, q):
    with sqlite3.connect(folder / "materials.db") as c:
        return c.execute(q).fetchall()


def test_d9_a_run_that_stopped_before_the_banner_is_one_failed_row(tmp_path):
    folder = tmp_path / "d9"
    folder.mkdir()
    (folder / "t.out").write_text(STUB_OUT)
    shutil.copyfile(DECK, folder / "t.d12")
    for _ in range(2):
        out = _build(tmp_path, folder)
        assert "📝 CRYSTAL run recorded as failed (convergence_error): Detected: TOO MANY CYCLES" in out, out
        assert _db(folder, "SELECT material_id, status, error_type FROM calculations") == \
            [("t", "failed", "convergence_error")]
        assert _db(folder, "SELECT COUNT(*) FROM properties") == [(0,)]


def test_d9_such_a_file_without_a_deck_is_skipped(tmp_path):
    folder = tmp_path / "d9"
    folder.mkdir()
    (folder / "t.out").write_text(STUB_OUT)
    out = _build(tmp_path, folder)
    assert "Skipping" in out and "t.out: not a CRYSTAL output" in out, out
    assert _db(folder, "SELECT COUNT(*) FROM properties") == [(0,)]
    assert _db(folder, "SELECT COUNT(*) FROM materials") == [(0,)]


def _d_sp(dest, xml):
    dest.mkdir(parents=True)
    for f in D_SP.iterdir():
        if f.suffix == ".gz":
            if xml:
                (dest / f.stem).write_bytes(gzip.decompress(f.read_bytes()))
        else:
            shutil.copyfile(f, dest / f.name)


def test_d11_the_xml_copied_back_later_is_read_by_the_next_build(tmp_path):
    late, fresh = tmp_path / "late", tmp_path / "fresh"
    _d_sp(late, xml=False)
    _d_sp(fresh, xml=True)
    _build(tmp_path, late)
    names = "SELECT DISTINCT property_name FROM properties WHERE property_name NOT LIKE 'extraction%'"
    before = {r[0] for r in _db(late, names)}
    _build(tmp_path, fresh)
    want = {r[0] for r in _db(fresh, names)}
    assert "band_gap" in want and "band_gap" not in before          # the XML's values
    xml = next(D_SP.glob("*.xml.gz"))
    (late / xml.stem).write_bytes(gzip.decompress(xml.read_bytes()))
    _build(tmp_path, late, "--skip-unchanged")
    assert {r[0] for r in _db(late, names)} == want
    assert len(_db(late, "SELECT calc_id FROM calculations")) == 1
