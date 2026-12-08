"""``mace database --action validate`` lists the materials an earlier Batch Setup filed other materials under.

MACE 1.1.6's Batch Setup wrote the decks of CIFs of one name from several folders as ``<folder>_<name>_...``
(``slab_NiO_...``, ``pbe_MgO_...``), and their runs were filed under the folder's word (``slab``, ``pbe``). validate
names each such material, the input stems it holds and the merge-materials command that moves each material out,
as warnings on stderr: the report, its errors and the exit status are as before, and nothing is changed. A
material whose own name holds such a word (``Cd3As2``: "D3") is not listed.
"""
import json
import lzma
import os
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

from conftest import REPO_ROOT

MACE_CLI = REPO_ROOT / "mace_cli"
FIXTURE = REPO_ROOT / "tests" / "data" / "names" / "db_116_batch" / "materials.db.xz"
SUITE_DB = REPO_ROOT / "examples" / "gui" / "materials.db"
HEAD = ("Warning: 3 materials hold runs that an earlier Batch Setup filed under a folder's name; nothing was "
        "changed. The commands below move them out:")
LISTED = [
    "  bulk: bulk_NiO_CRYSTAL_OPT_symm_HSE06-D3_POB-TZVP-REV2",
    "    mace database --action merge-materials --from bulk --into NiO-bulk",
    "  pbe: pbe_MgO_CRYSTAL_OPT_symm_HSE06-D3_POB-TZVP-REV2, pbe_NiO_CRYSTAL_OPT_symm_HSE06-D3_POB-TZVP-REV2",
    "    mace database --action merge-materials --from pbe --into MgO-pbe --calc-ids {mgo}",
    "    mace database --action merge-materials --from pbe --into NiO-pbe",
    "  slab: slab_NiO_CRYSTAL_OPT_symm_HSE06-D3_POB-TZVP-REV2",
    "    mace database --action merge-materials --from slab --into NiO-slab",
]


def validate(cwd, *args):
    env = {k: v for k, v in os.environ.items() if k not in ("COLORTERM", "TERM", "NO_COLOR", "PYTHONPATH")}
    env.update(MPLBACKEND="Agg", PYTHONNOUSERSITE="1")
    return subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "database", "--action", "validate",
                           "--db", "materials.db", *args], cwd=str(cwd), env=env, stdin=subprocess.DEVNULL,
                          capture_output=True, text=True, timeout=300)


def status_of(report):
    """validate's exit status as before: 1 when the report counts a material with errors."""
    return 0 if "Materials with errors: 0" in report else 1


def listing(stderr):
    lines = stderr.splitlines()
    if HEAD not in lines:
        return None
    k = lines.index(HEAD)
    return lines[k + 1:k + 1 + len(LISTED)]


def expected(folder):
    """LISTED with the calc id of the MgO run Batch Setup filed under "pbe"."""
    with sqlite3.connect(str(folder / "materials.db")) as conn:
        mgo = conn.execute("SELECT calc_id FROM calculations WHERE input_file LIKE '%pbe_MgO_%'").fetchone()[0]
    return [line.format(mgo=mgo) for line in LISTED]


def test_the_batch_fixture_lists_slab_bulk_and_pbe(tmp_path):
    (tmp_path / "materials.db").write_bytes(lzma.decompress(FIXTURE.read_bytes()))
    r = validate(tmp_path)
    assert r.returncode == status_of(r.stdout), r.stdout + r.stderr
    assert listing(r.stderr) == expected(tmp_path), r.stderr
    assert "hse_NiO" not in r.stderr and "hse_MgO" not in r.stderr
    with sqlite3.connect(str(tmp_path / "materials.db")) as conn:     # nothing is changed
        assert sorted(x[0] for x in conn.execute("SELECT material_id FROM materials")) == [
            "bulk", "hse_MgO", "hse_NiO", "pbe", "slab"]


def test_one_material_is_named_in_the_singular(tmp_path):
    (tmp_path / "materials.db").write_bytes(lzma.decompress(FIXTURE.read_bytes()))
    r = validate(tmp_path, "--material-ids", "slab")
    assert r.returncode == status_of(r.stdout), r.stdout + r.stderr
    head = HEAD.replace("3 materials hold", "1 material holds")
    lines = r.stderr.splitlines()
    assert head in lines, r.stderr
    k = lines.index(head)
    assert lines[k + 1:k + 3] == LISTED[-2:], r.stderr


def test_the_json_report_stays_one_document(tmp_path):
    (tmp_path / "materials.db").write_bytes(lzma.decompress(FIXTURE.read_bytes()))
    r = validate(tmp_path, "--output-format", "json")
    assert json.loads(r.stdout)["total_materials"] == 5
    assert listing(r.stderr) == expected(tmp_path)


def test_a_material_named_with_such_a_word_is_not_listed(tmp_path):
    from mace.database.materials import MaterialDatabase
    db = MaterialDatabase(str(tmp_path / "materials.db"))
    db.create_material("Cd3As2", "Cd3As2", source_file="Cd3As2_opt.d12")
    db.create_calculation("Cd3As2", "OPT", input_file=str(tmp_path / "Cd3As2_opt.d12"))
    del db
    r = validate(tmp_path)
    assert r.returncode == status_of(r.stdout), r.stdout + r.stderr
    assert "earlier Batch Setup" not in r.stderr, r.stderr


def test_the_suite_database_lists_nothing(tmp_path):
    shutil.copyfile(SUITE_DB, tmp_path / "materials.db")
    r = validate(tmp_path)
    assert r.returncode == status_of(r.stdout), r.stdout + r.stderr
    assert "earlier Batch Setup" not in r.stderr, r.stderr
