"""The example database (Marcus, 2026-11-06, round 60: "Q-DB1 A"): `mace examples hydrate` builds the example
suite's materials.db with MACE's own folder build, records its paths relative to the suite, and builds it again only
when the suite or the installed MACE version changes.

1. `mace examples copy DEST` then `mace examples hydrate DEST` builds DEST/materials.db: 18 materials, 102
   calculations, the counts per type below (counted here from the suite's own folders, never by MACE); a second
   hydrate leaves it as it is; a different recorded MACE version builds it again;
2. every path the example database records is relative to its folder and names a file or folder of the copy; a copy
   of the copy (`cp -r DEST DEST2`) served by `mace gui` finds every output from the explorer's Calculation page;
3. a folder build without `--relative-paths` records absolute paths, as before; with it, relative ones.

Every route is a `mace_cli` subprocess (cwd and site file of the test's own folder), and the GUI a real server.
"""
import contextlib
import gc
import json
import os
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path
from urllib.parse import quote

import pytest

REPO = Path(__file__).resolve().parents[1]
CLI = REPO / "mace_cli"
TIMEOUT = 1200
sys.path.insert(0, str(Path(__file__).resolve().parent / "gui"))

#: the calculations per stored type the README's table gives (examples/suite/README.md: "output" cells per column;
#: FREQ holds the FREQ, PHONON_BAND and PHONON_DOS columns, 5 + 3 + 4); test 1 counts them again from the folders
#: CRY-PROP-a (V1 class CPa-count): COOP 3 (diamond, hBN, polyacetylene; EC's cell is n/a) and CHARGE+POTENTIAL
#: 6 -> 10, the four PATO runs. A PATO run is a charge-density run: PATO only replaces the density matrix
#: (CRYSTAL23 manual p. 348: "The PATO option is used for calculating crystal properties, such as charge density
#: (ECHG), structure factors (XFAC) with a periodic density matrix obtained as a superposition of atomic
#: solutions"; ECHG note 6: "atomic superposition (keyword PATO) density matrices can be used to compute the
#: charge density. The sequence of keywords must be: ... (PATO-ECHG)"), and its ECH3 run is filed as every ECH3
#: run is. So the CRYSTAL calculations are 63 + 3 + 4 = 70. CRY-PROP-b (V1 class CPb-count): XFAC 3 (diamond, hBN,
#: polyacetylene; EC's cell is n/a) and CHARGE+POTENTIAL 10 -> 14, the four POTM runs (a potential run, as POT3's): 77; CRY-PROP-b: SPOLBP
#: 25, its five cells by folder (each two SCFs and three properties runs): 102.
COUNTS = {"OPT": 7, "SP": 6, "FREQ": 12, "BAND": 5, "DOSS": 6, "TRANSPORT": 6, "CHARGE+POTENTIAL": 14, "ORBITALS": 4,
          "COOP": 3, "XFAC": 3, "SPOLBP": 25, "ELASTIC": 3, "EOS": 1, "QHA": 3, "CPHF": 4}
SUBTYPES = {"PHONON_BAND": 3, "PHONON_DOS": 4}
#: the archetype folders of the suite (examples/suite/README.md: "<archetype>/<system>/<calculation type>/")
ARCHETYPES = ("1-porous", "2-dense-3d", "3-slab-2d", "4-polymer-1d", "5-molecule-0d")


def _env(root: Path, **extra) -> dict:
    e = {k: v for k, v in os.environ.items()
         if k not in ("COLORTERM", "TERM", "NO_COLOR", "MACE_HOME", "PYTHONPATH", "MACE_DOS_TEMPERATURE_K")}
    e.update(MACE_SITE_CONFIG=str(root / "site.toml"), MACE_FOLDER_SETTINGS="none", MPLBACKEND="Agg",
             XDG_DATA_HOME=str(root / "xdg-data"))
    e.update(extra)
    return e


def cli(root: Path, *args, check: bool = True) -> subprocess.CompletedProcess:
    p = subprocess.run([sys.executable, str(CLI), "--no-banner", *args], cwd=str(root), env=_env(root),
                       capture_output=True, text=True, timeout=TIMEOUT)
    if check:
        assert p.returncode == 0, p.stdout[-4000:] + p.stderr[-4000:]
    return p


def rows(db: Path, sql: str, args=()) -> list:
    # closed here: an open connection keeps a WAL database's -wal file, which a copy of the folder lists (F456-111)
    with contextlib.closing(sqlite3.connect(str(db))) as conn:
        conn.row_factory = sqlite3.Row
        return [dict(r) for r in conn.execute(sql, args)]


def _folder_counts(suite: Path) -> dict:
    """Outputs per calculation type, from the suite's folders: <archetype>/<system>/<TYPE>/*.out, the phonon folders
    under FREQ (their runs are FREQ calculations, examples/suite/README.md)."""
    out = {}
    for arch in ARCHETYPES:
        for f in (suite / arch).glob("*/*/*.out"):
            kind = f.parent.name
            out[{"PHONON_BAND": "FREQ", "PHONON_DOS": "FREQ"}.get(kind, kind)] = \
                out.get({"PHONON_BAND": "FREQ", "PHONON_DOS": "FREQ"}.get(kind, kind), 0) + 1
    return out


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    root = tmp_path_factory.mktemp("example_db")
    cli(root, "examples", "copy", "dest")
    p = cli(root, "examples", "hydrate", "dest")
    return root, root / "dest", root / "dest" / "materials.db", p.stdout


# --- 1 ---------------------------------------------------------------------------------------------------------------

def test_hydrate_builds_the_example_database(built):
    root, dest, db, out = built
    assert db.is_file(), out
    assert "built" in out, out
    assert _folder_counts(dest) == COUNTS
    # the eight archetype materials, NiO_afm_R-3m (QE only), the magnetic studies' NiO and CrI3; SPOLBP's ten
    # structures (<m>_ref, <m>_disp, KNbO3_l0, KNbO3_l1)
    assert len(rows(db, "SELECT material_id FROM materials")) == 21
    calcs = rows(db, "SELECT calc_type, calc_subtype FROM calculations WHERE code = 'crystal'")
    per_code = {r["code"]: r["n"] for r in rows(db, "SELECT code, count(*) AS n FROM calculations GROUP BY code")}
    # the CRYSTAL archetype cells, and one calculation per real QE and LAMMPS cell (README's section tables)
    assert len(calcs) == 107 == sum(COUNTS.values()) + 5 and per_code == {"crystal": 107, "qe": 16, "lammps": 15}
    got = {}
    for c in calcs:
        got[c["calc_type"]] = got.get(c["calc_type"], 0) + 1
    # a SPOLBP cell's two SCFs are SP runs in the database (5 cells: 10 of SPOLBP's 25 by folder)
    assert got == {**COUNTS, "SP": COUNTS["SP"] + 10 + 5, "SPOLBP": COUNTS["SPOLBP"] - 10}
    # a COOP run and a PATO run are runs of their material, not materials of their own
    own = rows(db, "SELECT material_id, output_file FROM calculations WHERE calc_type = 'COOP' "
                   "OR output_file LIKE '%\\_charge\\_pato.out' ESCAPE '\\'")
    assert sorted((r["material_id"], r["output_file"].rsplit("/", 1)[-1]) for r in own) == sorted(
        [(m, f"{m}_coop.out") for m in ("diamond", "hBN", "polyacetylene")]
        + [(m, f"{m}_charge_pato.out") for m in ("EC", "diamond", "hBN", "polyacetylene")])
    subs = {}
    for c in calcs:
        if c["calc_subtype"]:
            subs[c["calc_subtype"]] = subs.get(c["calc_subtype"], 0) + 1
    assert subs == SUBTYPES
    # the one build row: this suite's manifest and this MACE
    from mace import __version__
    from mace import examples_suite as ES
    (rec,) = rows(db, f"SELECT * FROM {ES.BUILD_TABLE}")
    assert rec["mace_version"] == __version__ and rec["manifest_sha256"] == ES.manifest_sha256(dest)


def test_a_second_hydrate_keeps_the_database(built):
    root, dest, db, _ = built
    before = db.stat().st_mtime_ns
    p = cli(root, "examples", "hydrate", "dest")
    assert "up to date" in p.stdout, p.stdout
    assert db.stat().st_mtime_ns == before


# --- 2 ---------------------------------------------------------------------------------------------------------------

def test_paths_are_relative_and_inside_the_copy(built):
    root, dest, db, _ = built
    for c in rows(db, "SELECT calc_id, input_file, output_file, work_dir, settings_json FROM calculations"):
        for key in ("output_file", "work_dir"):
            assert c[key] and not Path(c[key]).is_absolute(), c
            assert (dest / c[key]).exists(), c
        if c["input_file"]:
            assert not Path(c["input_file"]).is_absolute() and (dest / c["input_file"]).is_file(), c
        s = json.loads(c["settings_json"] or "{}") or {}
        if s.get("output_file"):
            assert not Path(s["output_file"]).is_absolute(), c
    for f in rows(db, "SELECT file_path FROM files"):
        assert not Path(f["file_path"]).is_absolute() and (dest / f["file_path"]).is_file(), f
    for m in rows(db, "SELECT material_id, source_file FROM materials"):
        if m["source_file"] and m["source_file"] != "unknown":
            assert not Path(m["source_file"]).is_absolute(), m


def test_a_copied_copy_finds_every_output(built, tmp_path):
    import guiharness as H
    import p4util as U
    root, dest, db, _ = built
    served = tmp_path / "served"
    served.mkdir()
    shutil.copytree(dest, served / "dest2")
    calcs = rows(served / "dest2" / "materials.db", "SELECT calc_id, output_file FROM calculations")
    proc, base, _ = H.start_server(served, tmp_path / "xdg", MACE_GUI_NO_WARMUP="1")
    try:
        for c in calcs:
            st, _, doc = U.req(base, f"api/db/x/calc?path=dest2/materials.db&calc={quote(c['calc_id'])}")
            assert st == 200, doc
            assert doc["output_rel"] == f"dest2/{c['output_file']}", (c, doc["output_rel"])
    finally:
        proc.terminate()
        proc.wait(timeout=15)


# --- 1 (again): a different recorded version builds it again ----------------------------------------------------------

def test_a_different_version_builds_it_again(built):
    root, dest, db, _ = built
    from mace import __version__
    from mace import examples_suite as ES
    with contextlib.closing(sqlite3.connect(str(db))) as conn, conn:
        conn.execute(f"UPDATE {ES.BUILD_TABLE} SET mace_version = ?", ("1.0.0",))
    before = db.stat().st_mtime_ns
    p = cli(root, "examples", "hydrate", "dest")
    assert "built by MACE 1.0.0" in p.stdout and "built" in p.stdout, p.stdout
    assert db.stat().st_mtime_ns != before
    (rec,) = rows(db, f"SELECT * FROM {ES.BUILD_TABLE}")
    assert rec["mace_version"] == __version__
    again = {r["code"]: r["n"] for r in rows(db, "SELECT code, count(*) AS n FROM calculations GROUP BY code")}
    assert again == {"crystal": 107, "qe": 16, "lammps": 15}     # the archetype cells and the real QE and LAMMPS cells


# --- 3 ---------------------------------------------------------------------------------------------------------------

def test_relative_paths_only_with_the_flag(tmp_path):
    from mace import examples_suite as ES
    ES.copy_suite(tmp_path / "s")
    folder = "s/2-dense-3d/diamond/SP"
    cli(tmp_path, "analyze", "--extract-properties", folder, "--db-path", "abs.db", "--register")
    (c,) = rows(tmp_path / "abs.db", "SELECT output_file, work_dir FROM calculations")
    assert Path(c["output_file"]).is_absolute() and Path(c["work_dir"]).is_absolute(), c
    cli(tmp_path, "analyze", "--extract-properties", folder, "--db-path", f"{folder}/rel.db", "--register",
        "--relative-paths")
    (c,) = rows(tmp_path / folder / "rel.db", "SELECT output_file, work_dir FROM calculations")
    assert c["output_file"] == "diamond_sp.out" and c["work_dir"] == ".", c


# --- F456-111: test_a_copied_copy_finds_every_output's copy race ------------------------------------------------------

def test_rows_closes_its_connection(tmp_path):
    """The cause of "shutil.Error: … materials.db-wal … [Errno 2] No such file or directory" in the copy above
    (once in INT-FIX-P3's chrom run): rows() left its connection open (a with-block only commits; the connection
    is in a reference cycle, so only the cyclic GC closed it), and an open connection keeps a WAL database's -wal
    file. copytree listed materials.db-wal, the GC closed the connection before the copy reached it, and SQLite
    removed the file. The GC is held off here, so the open connection is seen every time."""
    db = tmp_path / "wal.db"
    conn = sqlite3.connect(str(db))
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("CREATE TABLE t (x)")
    conn.commit()
    conn.close()
    assert not (tmp_path / "wal.db-wal").exists()
    gc.disable()
    try:
        assert rows(db, "SELECT count(*) AS n FROM t") == [{"n": 0}]
        assert not (tmp_path / "wal.db-wal").exists(), "rows() left its connection open"
    finally:
        gc.enable()
