"""The Database explorer's server side for the Materials list and the Calculations view (UXR2-h, sitting 1), on the
example suite's database built as a user gets it (``mace examples copy`` + ``mace examples hydrate``, with the
replayed QE and LAMMPS runs), no browser:

row 3   a property filter of the plain grammar that cannot be read, or whose name no row stores, is refused with a
        sentence (the page's 400), and the view's own names are not refused;
row 9   a code is named once: a run that recorded no version adds no second label beside the version a run of the
        same code recorded (the list, the Material page's header, the Inspector's summary, ``mace database``);
row 8   the material's source in words (``source_label``);
row 13  a molecule's list entry holds its HOMO-LUMO gap, and a gap no band path gives carries "SCF mesh": the values
        of ``mace database --action calculations --summary`` (one path);
row 16  the Calculations list's rows carry ``error_text`` and ``calc_type_label``.
"""
import os
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

import guiharness as H

TESTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TESTS))

COULD_NOT = ('Could not read "{}". A filter is a property name, a comparison (<, <=, =, !=, >=, >) and a value, '
             'for example gap > 3.')


def _cli(cwd, *args):
    e = {k: v for k, v in os.environ.items() if k not in ("COLORTERM", "TERM", "NO_COLOR", "MACE_HOME", "PYTHONPATH")}
    e.update(MACE_SITE_CONFIG=str(cwd / "site.toml"), MACE_FOLDER_SETTINGS="none", XDG_DATA_HOME=str(cwd / "xdg-data"))
    p = subprocess.run([sys.executable, str(H.REPO_ROOT / "mace_cli"), "--no-banner", *args], capture_output=True,
                       text=True, env=e, cwd=str(cwd), timeout=1200)
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
    return p


def with_failed_run(src: Path, dst: Path) -> str:
    """A copy of the suite's database in which diamond has a newer CRYSTAL single point that failed out of memory
    and recorded no code version (as a run killed before its banner does); its calc_id."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)
    with sqlite3.connect(str(dst)) as c:
        cols = [r[1] for r in c.execute("PRAGMA table_info(calculations)")]
        got = c.execute("SELECT * FROM calculations WHERE material_id = 'diamond' AND calc_type = 'SP' AND "
                        "code = 'crystal' ORDER BY completed_at DESC LIMIT 1").fetchone()
        row = dict(zip(cols, got))
        cid = "diamond_SP_failed_uxr2h"
        row.update(calc_id=cid, status="failed", code_version=None, error_type="memory_error",
                   error_message="KILLED BY SIGNAL: 9", completed_at="2026-11-27T12:00:00",
                   output_file=str(row.get("output_file") or "diamond_sp.out") + ".failed")
        c.execute(f"INSERT INTO calculations ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})",
                  [row[k] for k in cols])
    return cid


@pytest.fixture(scope="module")
def suite(tmp_path_factory):
    import test_db_record as T
    root = tmp_path_factory.mktemp("uxr2_h1_api") / "root"
    root.mkdir()
    _cli(root, "examples", "copy", "suite")
    T._code_folder(root / "suite")
    _cli(root, "examples", "hydrate", "suite")
    db = root / "suite" / "materials.db"
    failed = root / "fail" / "materials.db"
    cid = with_failed_run(db, failed)
    return {"root": root, "db": db, "failed": failed, "failed_id": cid}


def _page(db):
    from mace.gui import db as gdb
    return {r["material_id"]: r for r in gdb.page(db, limit=200, with_total=True)["rows"]}


# --- row 3 -----------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("expr", ["gap >> x", "gap", "band_gap <> 2", "> 3"])
def test_a_filter_it_cannot_read_is_said(suite, expr):
    from mace.gui import db as gdb
    with pytest.raises(ValueError) as e:
        gdb.page(suite["db"], filters=gdb.Filters(exprs=[expr]), with_total=True)
    assert str(e.value) == COULD_NOT.format(expr)


def test_a_name_no_row_stores_is_said(suite):
    from mace.gui import db as gdb
    with pytest.raises(ValueError) as e:
        gdb.count(suite["db"], gdb.Filters(exprs=["gapp > 1"]))
    assert str(e.value) == 'No stored property is called "gapp".'


@pytest.mark.parametrize("expr", ["gap > 3", "band_gap > 3", "homo_lumo_gap > 1", "direct_band_gap > 1",
                                  "space_group > 100", "formula == C2", "gap > 3 AND space_group > 100"])
def test_the_view_s_own_names_and_the_advanced_grammar_are_read(suite, expr):
    from mace.gui import db as gdb
    conn = gdb.connect(suite["db"])
    try:
        assert gdb.expr_problem(conn, expr) is None
    finally:
        conn.close()
    gdb.count(suite["db"], gdb.Filters(exprs=[expr]))           # no refusal


# --- row 9 -----------------------------------------------------------------------------------------------------------

def test_a_run_without_a_version_adds_no_second_code_label(suite):
    from mace.gui import db as gdb
    from mace.gui import db_routes
    from mace.properties import rows as R
    with sqlite3.connect(str(suite["failed"])) as c:
        vers = sorted({v for (v,) in c.execute("SELECT DISTINCT ifnull(code_version, '') FROM calculations WHERE "
                                               "material_id = 'diamond' AND code = 'crystal'")})
    assert vers[0] == "" and len(vers) > 1, vers          # the defect's precondition: a run with none, one with one
    codes = _page(suite["failed"])["diamond"]["codes"]
    assert "CRYSTAL23 v1.0.1" in codes and "CRYSTAL23" not in codes, codes
    header = gdb.read(suite["failed"], lambda conn: db_routes._header(conn, "diamond", R.calculations(conn, "diamond")))
    assert header["codes"] == codes, header["codes"]
    assert len(set(codes)) == len(codes)


def test_the_cli_names_each_code_once(suite):
    out = _cli(suite["failed"].parent, "database", "--action", "query", "--material-id", "diamond",
               "--db-path", "materials.db").stdout
    line = next(x for x in out.splitlines() if x.startswith("Codes:"))
    assert "CRYSTAL23 v1.0.1" in line and "CRYSTAL23," not in line and not line.rstrip().endswith("CRYSTAL23"), line


# --- row 8 -----------------------------------------------------------------------------------------------------------

def test_the_source_is_said_in_words(suite):
    from mace.gui import db as gdb
    page = _page(suite["db"])
    with sqlite3.connect(str(suite["db"])) as c:
        stored = dict(c.execute("SELECT material_id, source_type FROM materials"))
    words = {"d12": "Input deck", "pwi": "Input file", "lmp": "Input file", "cif": "From a CIF",
             "manual": "Entered by hand", "builder": "Builder"}
    for mid, st in stored.items():
        assert page[mid]["source_label"] == words[st], (mid, st, page[mid]["source_label"])
    assert gdb.material(suite["db"], "EC")["material"]["source_label"] == "Input deck"
    assert [gdb.source_label(x) for x in ("cif", "manual", "builder", None, "other")] == \
        ["From a CIF", "Entered by hand", "Builder", None, "other"]


# --- row 13 ----------------------------------------------------------------------------------------------------------

def _summary_line(suite, mid, label):
    out = _cli(suite["db"].parent, "database", "--action", "calculations", "--summary", "--material-id", mid,
               "--db-path", "materials.db").stdout
    head = next(i for i, x in enumerate(out.splitlines()) if x.startswith("Key results ("))
    for x in out.splitlines()[head:]:
        if x.startswith("Other method"):
            break
        if x.strip().startswith(label):
            return x
    raise AssertionError(out)


def test_a_molecule_s_list_entry_holds_its_homo_lumo_gap(suite):
    page = _page(suite["db"])
    ec = page["EC"]["band_gap"]
    assert ec and ec["family"] == "homo_lumo_gap" and ec["label"] == "HOMO–LUMO gap", ec
    line = _summary_line(suite, "EC", "HOMO–LUMO gap")
    assert f" {ec['display']} eV" in line and line.rstrip().endswith(ec["calc_id"]), (line, ec)


def test_a_gap_no_band_path_gives_carries_scf_mesh(suite):
    nio = _page(suite["db"])["NiO_afm_R-3m"]["band_gap"]
    assert nio["note"] == "SCF mesh", nio
    line = _summary_line(suite, "NiO_afm_R-3m", "Band gap")
    assert f" {nio['display']} eV (SCF mesh)" in line, line


# --- row 16 ----------------------------------------------------------------------------------------------------------

def test_the_calculations_list_carries_the_failure_and_the_type_in_words(suite):
    from mace.gui import db as gdb
    from mace.properties import rows as R
    rows = {r["calc_id"]: r for r in gdb.calculations_page(suite["failed"], limit=200)["rows"]}
    f = rows[suite["failed_id"]]
    assert f["error_text"] == "out of memory" and f["calc_type_label"] == R.calc_type_label("SP") ==         "Single point energy (SP)", f
    ok = [r for r in rows.values() if r["status"] == "completed"]
    assert ok and all(r["error_text"] is None for r in ok)
    # the Inspector's list of a material's calculations (``db/material``) carries it too
    assert any(c["error_text"] == "out of memory" for c in gdb.material(suite["failed"], "diamond")["calculations"])
