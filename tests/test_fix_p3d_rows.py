"""The stored rows the Database explorer, ``mace database`` and the GUI routes show (FIX-P3d): a material's primary
method and its pre-screen rows, the cell rows of a code that stores the cell it ran, the academic tag of a
pre-screen's model, the ``gap`` filter name, the code and version label, the explorer's columns in a folder file,
the flags a completion keeps, a run's node and CPU model.

Independent sources (V2):
- the example suite built into a materials.db through mace_cli (``test_bld_screen.suite_db``): its runs' outputs
  (diamond's B3LYP-D3BJ runs, the CRYSTAL23 banner "public : 1.0.1");
- the recorded HPCC LAMMPS run ``tests/data/lammps/hpcc/opt-diamond`` (diamond, UFF4MOF OPT, LAMMPS
  2Aug2023_update2; its README), stored through ``mace.codes.lammps.extract.store``, the completion's store path;
  its ``stored.json`` holds the values the GUI showed for it;
- the QE fixture ``F03_diamond_pbe_scf`` (``tests/data/qe``) stored through ``mace.codes.qe.extract.store``;
- the CRYSTAL17 outputs ``tests/data/crystal17/2-dense-3d/diamond`` (banner "CRYSTAL17", "public : 1.0.2");
- the codes' capability records (``method_classes``): CRYSTAL and QE "dft", LAMMPS "forcefield";
- the engine's frame flag as ``mace/workflow/engine.py`` writes it (``{"rule", "index"}``) and the
  hand-off line ``mace workflow --status`` prints for it (``mace.workflow.status.handoff_lines``);
- pre-screen rows as ``mace.builder.screen.on_finish`` writes them (``test_screen_rows.add_screens``), with the
  license pair FIX-P3e's ``on_finish`` adds (``settings_json.license_tag``, ``settings_json.acknowledged``);
- a run's node and CPU model as the completion stores them (``settings_json.host``, ``settings_json.cpu_model``),
  staged here.
"""
import gzip
import json
import lzma
import os
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from test_bld_screen import suite_db  # noqa: F401  (the module fixture of the example suite)
import test_screen_rows as T

REPO_ROOT = Path(__file__).resolve().parents[1]
CLI = REPO_ROOT / "mace_cli"
LMP_RUN = REPO_ROOT / "tests" / "data" / "lammps" / "hpcc" / "opt-diamond"
LMP_OUT = "diamond_ff_lmp_opt_UFF4MOF.log"
C17 = REPO_ROOT / "tests" / "data" / "crystal17" / "2-dense-3d" / "diamond"
#: the tag text FIX-P3e's on_finish stores (mace/utils/license_ack.py)
TAG = "(academic license)"
NODE = {"host": "dev-amd24", "cpu_model": "AMD EPYC 7H12 64-Core Processor"}
#: the frame flag the engine writes on a sampled-frame step's row (engine.py: {"rule": ..., "index": ...})
FRAME = {"from_trajectory_frame": {"rule": "sample:3", "index": 26}}


def cli(root, *args, ok=True):
    e = {k: v for k, v in os.environ.items()
         if k not in ("COLORTERM", "TERM", "NO_COLOR", "MACE_HOME", "PYTHONPATH", "MACE_DOS_TEMPERATURE_K")}
    e.update(MACE_SITE_CONFIG=str(Path(root) / "site.toml"), MACE_FOLDER_SETTINGS="none", MPLBACKEND="Agg")
    p = subprocess.run([sys.executable, str(CLI), "--no-banner", *map(str, args)], cwd=str(root), env=e,
                       capture_output=True, text=True, timeout=900)
    if ok:
        assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    return p


def rows(db, sql, args=()):
    with sqlite3.connect(str(db)) as conn:
        conn.row_factory = sqlite3.Row
        return [dict(r) for r in conn.execute(sql, args)]


def _mdb(db):
    from mace.database.materials import MaterialDatabase
    return MaterialDatabase(str(db), ase_db_path=str(Path(db).parent / "structures.db"))


# --- staging (also read by tests/gui/test_fix_p3d_db_e2e.py) -------------------------------------------------------

def stage_lammps(db, material_id="diamond", dest=None, after=None):
    """The recorded LAMMPS OPT of diamond stored on a new OPT row of ``material_id`` through the completion's store
    path (``extract.store``, then the row completed), finished after ``after`` (an ISO time) when given. Returns
    the calc id."""
    from mace.codes.lammps import extract
    dest = Path(dest or Path(db).parent / "lammps-opt")
    dest.mkdir(parents=True, exist_ok=True)
    for f in LMP_RUN.iterdir():
        if f.name.endswith(".gz"):
            with gzip.open(f, "rb") as fin, open(dest / f.name[:-3], "wb") as fout:
                shutil.copyfileobj(fin, fout)
        elif f.name not in ("README.md", "stored.json"):
            shutil.copyfile(f, dest / f.name)
    out = (dest / LMP_OUT).resolve()
    side = out.with_suffix(".mace.json")
    rec = json.loads(side.read_text())
    if rec["material_id"] != material_id:          # the same run as another material's (its record names it)
        rec["material_id"] = material_id
        side.write_text(json.dumps(rec))
    mdb = _mdb(db)
    cid = mdb.create_calculation(material_id, "OPT", input_file=str(out.with_suffix(".lmp")), work_dir=str(dest))
    extract.store(mdb, out, calc_id=cid)
    mdb.update_calculation_status(cid, "completed", output_file=str(out))
    if after:
        with sqlite3.connect(str(db)) as conn:
            conn.execute("UPDATE calculations SET completed_at = ? WHERE calc_id = ?", (after, cid))
    return cid


def newest(db, material_id):
    return max(r["completed_at"] for r in rows(db, "SELECT completed_at FROM calculations WHERE material_id = ? AND "
                                                   "completed_at IS NOT NULL", (material_id,)))


def later(t):
    """An ISO time one day after ``t``."""
    from datetime import datetime, timedelta
    return (datetime.fromisoformat(str(t)[:19]) + timedelta(days=1)).isoformat()


def tag_screen(db, calc_id, model=T.MODEL):
    """The license pair FIX-P3e's on_finish stores on an academic model's pre-screen row."""
    with sqlite3.connect(str(db)) as conn:
        s = json.loads(conn.execute("SELECT settings_json FROM calculations WHERE calc_id = ?",
                                    (calc_id,)).fetchone()[0] or "{}")
        s.update(license_tag=TAG, acknowledged={"model": model, "date": "2026-11-16"})
        conn.execute("UPDATE calculations SET settings_json = ? WHERE calc_id = ?", (json.dumps(s), calc_id))


def stage_node(db, calc_id, node=NODE):
    """A completion's node and CPU model on the row (settings_json.host, settings_json.cpu_model)."""
    with sqlite3.connect(str(db)) as conn:
        s = json.loads(conn.execute("SELECT settings_json FROM calculations WHERE calc_id = ?",
                                    (calc_id,)).fetchone()[0] or "{}")
        s.update(node)
        conn.execute("UPDATE calculations SET settings_json = ? WHERE calc_id = ?", (json.dumps(s), calc_id))


def crystal17_db(root):
    """``root/c17``: the CRYSTAL17 diamond SP and OPT (.xz unpacked) and their materials.db through mace_cli."""
    folder = Path(root) / "c17"
    for step in ("OPT", "SP"):
        d = folder / "diamond" / step
        d.mkdir(parents=True, exist_ok=True)
        for f in (C17 / step).iterdir():
            if f.name.endswith(".xz"):
                (d / f.name[:-3]).write_bytes(lzma.decompress(f.read_bytes()))
            else:
                shutil.copyfile(f, d / f.name)
    cli(root, "analyze", "--extract-properties", "c17", "--db-path", "c17/materials.db", "--register",
        "--relative-paths")
    return folder / "materials.db"


def calc_by_type(db, material_id, calc_type, code="crystal"):
    got = rows(db, "SELECT calc_id FROM calculations WHERE material_id = ? AND calc_type = ? AND "
                   "ifnull(code, 'crystal') = ? ORDER BY completed_at DESC, calc_id DESC", (material_id, calc_type, code))
    return got[0]["calc_id"]


@pytest.fixture
def suite(suite_db, tmp_path):  # noqa: F811
    """A copy of the example suite's folder: (folder, its materials.db)."""
    root = tmp_path / "s"
    T.copy_folder(suite_db.parent, root)
    return root, root / "materials.db"


def _st(root):
    """The GUI server's folder state as the explorer's routes read it (its root, served paths)."""
    from types import SimpleNamespace
    top = Path(root).resolve()
    return SimpleNamespace(root=top, rel=lambda p: Path(p).resolve().relative_to(top).as_posix())


def _key(conn, mid):
    from mace.properties import rows as R
    return R.key_results(conn, mid)


# --- F3-22: the primary method -------------------------------------------------------------------------------------

def test_a_later_force_field_opt_never_becomes_the_primary_method(suite):
    root, db = suite
    with sqlite3.connect(str(db)) as conn:
        before = _key(conn, "diamond")
    assert before["method"] == "B3LYP-D3BJ"         # diamond_opt.d12 of the suite: B3LYP with D3(BJ)
    lmp = stage_lammps(db, after=later(newest(db, "diamond")))
    with sqlite3.connect(str(db)) as conn:
        after = _key(conn, "diamond")
    assert after["method"] == "B3LYP-D3BJ", after["method"]
    assert [r for r in after["rows"] if r["primary"]] == [r for r in before["rows"] if r["primary"]]
    # the other methods: UFF4MOF from the staged LAMMPS run (newer than the suite's), the rest (the QE HSE06-D3BJ
    # cell, merged after this test) as before
    other = [r for r in after["rows"] if not r["primary"]]
    ff = [r for r in other if r["method"] == "UFF4MOF"]
    was = [r for r in before["rows"] if not r["primary"] and r["method"] != "UFF4MOF"]
    assert ff and {r["calc_id"] for r in ff} == {lmp} and [r for r in other if r["method"] != "UFF4MOF"] == was
    text = cli(root, "database", "--action", "calculations", "--material-id", "diamond", "--summary",
               "--db-path", db).stdout
    assert "Key results (B3LYP-D3BJ)" in text and "Other method: UFF4MOF" in text, text


def test_a_material_with_only_force_field_runs_has_them_as_primary(suite):
    root, db = suite
    _mdb(db).create_material("diamond_ff", "C2", 227, dimensionality="CRYSTAL", source_type="test")
    lmp = stage_lammps(db, "diamond_ff", dest=root / "lmp-ff")
    with sqlite3.connect(str(db)) as conn:
        got = _key(conn, "diamond_ff")
    assert got["method"] == "UFF4MOF" and got["rows"] and all(r["primary"] and r["calc_id"] == lmp for r in got["rows"])


# --- F3-22: the cell label by the capability record ------------------------------------------------------------------

CELL = {"primitive_a": "a", "primitive_b": "b", "primitive_c": "c", "primitive_cell_volume": "V_cell"}


def test_a_lammps_and_a_qe_cell_is_labeled_as_the_cell_it_ran(suite, tmp_path):
    root, db = suite
    lmp = stage_lammps(db, after=later(newest(db, "diamond")))
    want = json.loads((LMP_RUN / "stored.json").read_text())["values"]
    stored = {r["property_name"]: r["property_value"]
              for r in rows(db, "SELECT property_name, property_value FROM properties WHERE calc_id = ?", (lmp,))}
    for key in CELL:                                 # the stored keys and values do not move (README: CRT M3)
        assert stored[key] == pytest.approx(want[key], rel=1e-12), key
    doc = json.loads(cli(root, "database", "--action", "properties", "--calc-id", lmp, "--json", "--db-path",
                         db).stdout)
    by = {r["name"]: r for r in doc["rows"]}
    for key, sym in CELL.items():
        assert by[key]["label_plain"] == f"{sym} (cell as run)", by[key]["label_plain"]
        assert by[key]["value"] == pytest.approx(want[key], rel=1e-12)
    assert by["initial_primitive_a"]["label_plain"] == "a (cell as run, input)"
    text = cli(root, "database", "--action", "properties", "--calc-id", lmp, "--db-path", db).stdout
    assert "a (cell as run)" in text and "(primitive" not in text, text
    # the Key results' rows of the LAMMPS run (another method) and of the CRYSTAL runs (primary)
    with sqlite3.connect(str(db)) as conn:
        keys = _key(conn, "diamond")["rows"]
    fam = {(r["family"], r["method"]): r for r in keys}     # one row per method (the suite's QE cell is another)
    assert not fam[("a", "UFF4MOF")]["primary"] and fam[("a", "UFF4MOF")]["calc_id"] == lmp
    assert fam[("a", "UFF4MOF")]["label_plain"] == "a (cell as run)"
    assert fam[("a", "B3LYP-D3BJ")]["primary"] and fam[("a", "B3LYP-D3BJ")]["label_plain"] == "a (primitive)"
    assert fam[("volume", "UFF4MOF")]["label_plain"] == "V_cell (cell as run)"
    assert fam[("a", "HSE06-D3BJ")]["label_plain"] == "a (cell as run)"     # pw.x's cell as run
    # a CRYSTAL run keeps "(primitive)": CRYSTAL prints the primitive cell
    opt = calc_by_type(db, "diamond", "OPT")
    doc = json.loads(cli(root, "database", "--action", "properties", "--calc-id", opt, "--json", "--db-path",
                         db).stdout)
    assert {r["name"]: r for r in doc["rows"]}["primitive_a"]["label_plain"] == "a (primitive)"
    # QE: pw.x's cell as run (mace/codes/qe/read.py stores it under primitive_*)
    from test_codes_qe_extract import sidecar, stage
    from mace.codes.qe import extract
    qroot = tmp_path / "qe"
    out = stage("F03_diamond_pbe_scf", qroot)
    sidecar(out, "F03_diamond_pbe_scf")
    mdb = _mdb(qroot / "materials.db")
    mdb.create_material("F03_diamond_pbe_scf", "C2", dimensionality="CRYSTAL")
    cid = mdb.create_calculation("F03_diamond_pbe_scf", "SP")
    extract.store(mdb, out, calc_id=cid)
    doc = json.loads(cli(qroot, "database", "--action", "properties", "--calc-id", cid, "--json", "--db-path",
                         qroot / "materials.db").stdout)
    assert {r["name"]: r for r in doc["rows"]}["primitive_a"]["label_plain"] == "a (cell as run)"


# --- F3-31: the academic tag on every reader -----------------------------------------------------------------------

@pytest.fixture
def tagged(suite):
    root, db = suite
    made = T.add_screens(root)
    cid, mid = made[0][0], made[0][1]
    tag_screen(db, cid)
    return root, db, cid, mid, made


def test_the_academic_tag_on_the_cli_readers(tagged):
    root, db, cid, mid, made = tagged
    want = f"{T.MODEL} {TAG}"
    text = cli(root, "database", "--action", "calculations", "--material-id", mid, "--db-path", db).stdout
    line = next(ln for ln in text.splitlines() if cid in ln)
    assert want in line, line
    # the pre-screens are listed, not counted (round 99 item 3, Q-SCR (a))
    n = rows(db, "SELECT COUNT(*) AS n FROM calculations WHERE material_id = ? AND ifnull(code, '') != 'mlip'", (mid,))[0]["n"]
    shown = sum(1 for _c, m, _s, _f in made if m == mid)
    assert f"{mid}: {n} calculation{'' if n == 1 else 's'}" in text and f"MLIP pre-screens (not counted above): {shown}" in text, text
    others = [ln for ln in text.splitlines() if any(c in ln for c, m, _s, _f in made[1:] if m == mid)]
    assert others and all(TAG not in ln for ln in others), others
    doc = json.loads(cli(root, "database", "--action", "calculations", "--material-id", mid, "--json",
                         "--db-path", db).stdout)
    c = next(x for x in doc["calculations"] if x["calc_id"] == cid)
    assert c["method"] == want and c["license_tag"] == TAG and c["acknowledged"]["model"] == T.MODEL, c
    plain = [x for x in doc["calculations"] if x["calc_id"] != cid]
    assert all("license_tag" not in x for x in plain)
    text = cli(root, "database", "--action", "properties", "--calc-id", cid, "--db-path", db).stdout
    assert want in text, text
    doc = json.loads(cli(root, "database", "--action", "properties", "--calc-id", cid, "--json", "--db-path",
                         db).stdout)
    assert doc["calc"]["license_tag"] == TAG and doc["calc"]["acknowledged"]["date"] == "2026-11-16", doc["calc"]
    # Compare: the tagged row beside an untagged pre-screen of the same model (one method fingerprint, no reason),
    # then beside a CRYSTAL run (two methods: the reason names each method)
    other = next(c for c, m, _s, _f in made[1:] if m == mid)
    doc = json.loads(cli(root, "database", "--action", "compare", "--calcs", f"{cid},{other}", "--json",
                         "--db-path", db).stdout)
    assert [c["method"] for c in doc["calcs"]] == [want, T.MODEL], doc["calcs"]
    text = cli(root, "database", "--action", "compare", "--calcs", f"{cid},{other}", "--db-path", db).stdout
    head = " ".join(text.splitlines()[:2])           # the legend: each column's id, code, type and method
    assert want in head and head.count(T.MODEL) == 2 and head.count(TAG) == 1, text
    crystal = calc_by_type(db, mid, "OPT")
    doc = json.loads(cli(root, "database", "--action", "compare", "--calcs", f"{cid},{crystal}", "--json",
                         "--db-path", db).stdout)
    run = doc["calcs"][0]["head"].split(" / ")[0]           # the run named as its column head names it, not by id
    assert doc["calcs"][0]["method"] == want and f"{run} is {want}" in doc["reason"], doc["reason"]
    text = cli(root, "database", "--action", "compare", "--calcs", f"{cid},{crystal}", "--db-path", db).stdout
    assert want in text.splitlines()[-1] and want in text.splitlines()[0], text


def test_the_academic_tag_on_the_gui_routes(tagged):
    root, db, cid, mid, made = tagged
    from mace.gui import db as gui_db
    from mace.gui import db_routes
    want = f"{T.MODEL} {TAG}"
    page = gui_db.calculations_page(db, gui_db.Filters(q=mid), limit=500)
    got = {r["calc_id"]: r["method"] for r in page["rows"]}
    assert got[cid] == want and all(got[c] == T.MODEL for c, m, _s, _f in made[1:] if m == mid), got
    st = _st(root)
    doc = db_routes.material_doc(st, db, mid)
    assert next(c for c in doc["calculations"] if c["calc_id"] == cid)["method"] == want
    assert db_routes.calc_doc(st, db, cid)["calc"]["method"] == want
    other = next(c for c, m, _s, _f in made[1:] if m == mid)
    doc = db_routes.compare_doc(st, db, [cid, other])          # the Compare dialog's column head and plot legend
    assert [c["method"] for c in doc["calcs"]] == [want, T.MODEL], doc["calcs"]


def test_the_method_filter_labels_a_tagged_method(tagged):
    """The method filter's option: the key stays the stored name (the filter's value), the label carries the tag
    when any row of that name has one (the fixture: one tagged and several untagged rows of the model); a filter by
    the key returns the materials with a row of that method, as before; the export's filter line names it tagged."""
    root, db, cid, mid, made = tagged
    from mace.gui import db as gui_db
    want = f"{T.MODEL} {TAG}"
    s = gui_db.stats(db)
    assert T.MODEL in s["methods"] and want not in s["methods"], s["methods"]
    assert s["method_labels"] == {T.MODEL: want}, s["method_labels"]
    have = {r["material_id"] for r in rows(db, "SELECT DISTINCT c.material_id FROM calculations c JOIN materials m ON "
                                              "m.material_id = c.material_id WHERE c.method_json LIKE ?",
                                           (f'%"{T.MODEL}"%',))}
    got = {r["material_id"] for r in gui_db.page(db, filters=gui_db.Filters(method=T.MODEL))["rows"]}
    assert got == have and mid in got, (got, have)
    text = gui_db.export(db, "json", filters=gui_db.Filters(method=T.MODEL)).decode("utf-8")
    assert f"method: {want}" in text, text[:2000]


# --- F3-22: Compare's cell rows ----------------------------------------------------------------------------------

def _cmp_labels(root, db, ids):
    doc = json.loads(cli(root, "database", "--action", "compare", "--calcs", ",".join(ids), "--json", "--db-path",
                         db).stdout)
    text = cli(root, "database", "--action", "compare", "--calcs", ",".join(ids), "--db-path", db).stdout
    return {r["name"]: r["label_plain"] for r in doc["rows"]}, text


def test_compare_labels_the_cell_rows_by_the_codes_compared(suite, tmp_path):
    """Two LAMMPS runs: the cell as run, as the Properties tab labels it; a CRYSTAL run beside a LAMMPS run: "a
    (cell)" (CRYSTAL's primitive cell beside LAMMPS's cell as run), never "(primitive)"; two CRYSTAL runs:
    "(primitive)" as before (guard). The stored keys are the codes' records (``primitive_*``, CELL)."""
    root, db = suite
    lmp = stage_lammps(db, after=later(newest(db, "diamond")))
    lmp2 = stage_lammps(db, dest=tmp_path / "lammps-opt-2", after=later(later(newest(db, "diamond"))))
    opt, sp = calc_by_type(db, "diamond", "OPT"), calc_by_type(db, "diamond", "SP")
    got, text = _cmp_labels(root, db, [lmp, lmp2])
    for key, sym in CELL.items():
        assert got[key] == f"{sym} (cell as run)", got[key]
    assert "(primitive" not in text and "a (cell as run) Å" in text, text
    got, text = _cmp_labels(root, db, [opt, lmp])
    for key, sym in CELL.items():
        assert got[key] == f"{sym} (cell)", got[key]
    assert got["initial_primitive_a"] == "a (cell, input)", got["initial_primitive_a"]
    assert not [v for v in got.values() if "(primitive" in v or "cell as run" in v], got
    assert "(primitive" not in text and "cell as run" not in text and "a (cell) Å" in text, text
    got, text = _cmp_labels(root, db, [opt, sp])                    # guard: CRYSTAL alone keeps its words
    assert got["primitive_a"] == "a (primitive)" and "a (primitive) Å" in text, got["primitive_a"]
    from mace.gui import db_routes
    doc = db_routes.compare_doc(_st(root), db, [opt, lmp])          # the GUI's Values and Structures tabs
    assert {r["name"]: r["label_plain"] for r in doc["rows"]}["primitive_a"] == "a (cell)"


# --- F3-06: the filter name "gap" ------------------------------------------------------------------------------------

def _query(root, db, *filters):
    args = []
    for f in filters:
        args += ["--filter", f]
    text = cli(root, "database", "--action", "query", *args, "--db-path", db).stdout
    lines = text.splitlines()
    start = next(i for i, ln in enumerate(lines) if set(ln.strip()) == {"-"})
    return {ln.split()[0] for ln in lines[start + 1:] if ln.strip() and not ln.startswith(("...", "Use"))}


def test_the_gap_filter_is_the_band_gap_column(suite):
    root, db = suite
    from mace.gui import db as gui_db
    # the Band gap column's value: the gap of each material's primary method (key_results' "gap" family), from
    # its BAND run's band_fundamental_gap_ev where it has one
    col = {}
    with sqlite3.connect(str(db)) as conn:
        for (mid,) in conn.execute("SELECT material_id FROM materials"):
            gap = next((r for r in _key(conn, mid)["rows"] if r["family"] == "gap" and r["primary"]), None)
            if gap is not None:
                col[mid] = gap["value"]
    band = rows(db, "SELECT p.property_value FROM properties p JOIN calculations c ON c.calc_id = p.calc_id WHERE "
                    "c.material_id = 'diamond' AND c.calc_type = 'BAND' AND p.property_name = "
                    "'band_fundamental_gap_ev'")
    assert band and col["diamond"] == band[0]["property_value"] > 5
    assert "EC" not in col                       # a molecule has no band gap (Key results: 3D, 2D, 1D)
    want = {m for m, v in col.items() if v > 5}
    got = _query(root, db, "gap > 5")
    assert got == want and "diamond" in got and "EC" not in got, got
    # band_gap keeps meaning the stored key (EC's SP stores one)
    stored = _query(root, db, "band_gap > 5")
    assert "EC" in stored
    # the advanced grammar takes the name too
    sg = {r["material_id"]: r["space_group"] for r in rows(db, "SELECT material_id, space_group FROM materials")}
    assert _query(root, db, "gap > 5 AND space_group = 227") == {m for m in want if sg.get(m) == 227} == {"diamond"}
    with sqlite3.connect(str(db)) as conn:
        conn.row_factory = sqlite3.Row
        assert gui_db.filter_ids(conn, ["gap > 5"]) == got
        assert gui_db.filter_ids(conn, ["band_gap > 5"]) == stored


# --- F3-07: the code and its stored version ------------------------------------------------------------------------

def test_a_crystal17_run_reads_crystal17(suite):
    root, db = suite
    from mace.gui import db as gui_db
    from mace.gui import db_routes
    c17 = crystal17_db(root)
    banner = lzma.decompress((C17 / "SP" / "diamond_sp.out.xz").read_bytes()).decode(errors="replace")
    assert "CRYSTAL17" in banner and "public : 1.0.2" in banner
    st = _st(root)
    for path, want in ((c17, "CRYSTAL17 v1.0.2"), (db, "CRYSTAL23 v1.0.1")):
        page = gui_db.page(path, filters=gui_db.Filters(q="diamond"), limit=50)
        row = next(r for r in page["rows"] if r["material_id"] == "diamond")
        # the suite's diamond also has QE and LAMMPS runs: after CRYSTAL, each other code's label as its own run's
        # page shows it (calc_doc), in the codes' name order
        others = rows(path, "SELECT calc_id FROM calculations WHERE material_id = 'diamond' AND "
                            "ifnull(code, 'crystal') != 'crystal' ORDER BY code, code_version, calc_id")
        labels = [db_routes.calc_doc(st, path, r["calc_id"])["calc"]["code_label"] for r in others]
        assert row["codes"] == [want] + list(dict.fromkeys(labels)), row["codes"]
        assert path != c17 or not others                     # the CRYSTAL17 database: CRYSTAL17 alone
        sp = calc_by_type(path, "diamond", "SP")
        head = db_routes.calc_doc(st, path, sp)["calc"]
        assert head["code_label"] == want, head
        text = cli(root, "database", "--action", "properties", "--calc-id", sp, "--db-path", path).stdout
        assert want in text and "CRYSTAL23 23" not in text and "CRYSTAL23 17" not in text, text


def test_the_code_label_formatter():
    from mace import codes
    assert codes.version_label("crystal", "17 v1.0.2") == "CRYSTAL17 v1.0.2"
    assert codes.version_label("crystal", "23 v1.0.1") == "CRYSTAL23 v1.0.1"
    assert codes.version_label("crystal", None) == codes.entry("crystal").display_name
    assert codes.version_label("qe", "7.4.1") == "Quantum ESPRESSO 7.4.1"
    assert codes.version_label("lammps", "2Aug2023_update2") == "LAMMPS 2Aug2023_update2"
    assert codes.version_label("crystal", "17 v1.0.2", short=True) == "CRYSTAL17"
    assert codes.version_label("lammps", "2Aug2023_update2", short=True) == "LAMMPS"
    assert codes.version_label("nocode", "1.0") == "nocode 1.0"


# --- F3-08: the explorer's columns in a folder file ---------------------------------------------------------------

def test_a_folder_file_names_the_explorer_columns(tmp_path):
    from mace.utils import folder_settings as F
    from mace.gui import settings as gui_settings
    cols = ["formula", "codes", "band_gap", "finished_at"]
    (tmp_path / F.FILENAME).write_text('[database]\ncolumns = ["formula", "codes", "band_gap", "finished_at"]\n')
    got = F.read(tmp_path / F.FILENAME)
    assert got.get("database.columns") == cols and not got.warnings, (got.values, got.warnings)
    assert gui_settings.check("database.columns", cols) is None
    why = gui_settings.check("database.columns", ["formula", "nope"])
    assert why and all(c in why for c in ("codes", "band_gap", "finished_at", "updated_at")), why
    # the default set is unchanged (the shipped setting: the explorer's own default columns)
    assert F.DB_COLUMNS[:8] == ("material_id", "formula", "space_group", "dimensionality", "n_calcs", "n_completed",
                                "status", "updated_at")


# --- F3-129: a completion keeps the engine's frame flag ------------------------------------------------------------

def _with_frame(db, cid):
    with sqlite3.connect(str(db)) as conn:
        conn.execute("UPDATE calculations SET flags_json = ? WHERE calc_id = ?", (json.dumps(FRAME), cid))


def _frame_kept(db, cid, own):
    from mace.workflow.status import handoff_lines
    (row,) = rows(db, "SELECT flags_json, settings_json FROM calculations WHERE calc_id = ?", (cid,))
    flags = json.loads(row["flags_json"])
    assert flags["from_trajectory_frame"] == FRAME["from_trajectory_frame"], flags
    for k, v in own.items():                     # the completion's own flags are added (as JSON stores them)
        assert flags[k] == json.loads(json.dumps(v)), k
    lines = handoff_lines(json.loads(row["settings_json"] or "{}"), flags)
    assert "Frame 26 of the parent's trajectory (frame rule sample:3)" in lines, lines


def test_a_sampled_frame_lammps_completion_keeps_the_engines_flag(tmp_path):
    from test_codes_lammps_read import assemble
    from test_codes_lammps_extract import new_db, side
    from mace.codes.lammps import extract, read
    out = assemble("h2-diamond-sp", tmp_path / "sp")
    db, cid = new_db(tmp_path, side(out)["material_id"], read.Run(out).kind, out)
    _with_frame(tmp_path / "materials.db", cid)
    extract.store(db, out, calc_id=cid)
    own = dict(json.loads(side(out)["run"]["flags_json"]), **read.facts(out).raw["flags"])
    _frame_kept(tmp_path / "materials.db", cid, own)


def test_a_sampled_frame_qe_completion_keeps_the_engines_flag(tmp_path):
    from test_codes_qe_extract import new_db, sidecar, stage
    from mace.codes.qe import extract
    out = stage("F03_diamond_pbe_scf", tmp_path)
    sidecar(out, "F03_diamond_pbe_scf", flags={"hand_written": True})
    db, cid = new_db(tmp_path, "F03_diamond_pbe_scf")
    _with_frame(tmp_path / "materials.db", cid)
    extract.store(db, out, calc_id=cid)
    _frame_kept(tmp_path / "materials.db", cid, {"hand_written": True})


# --- F3-109: the by-id record of a failed run ----------------------------------------------------------------------

def test_calc_dict_of_a_failed_run_names_its_error(suite):
    root, db = suite
    from mace.properties import rows as R
    cid = calc_by_type(db, "diamond", "SP")
    with sqlite3.connect(str(db)) as conn:
        conn.execute("UPDATE calculations SET status = 'failed', error_type = 'SCF_FAILED', error_message = ? WHERE "
                     "calc_id = ?", ("SCF did not converge in 100 cycles", cid))
        got = R.calc_dict(conn, cid)
        ok = R.calc_dict(conn, calc_by_type(db, "diamond", "OPT"))
    assert got["error_type"] == "SCF_FAILED" and got["error_message"] == "SCF did not converge in 100 cycles", got
    assert "error_type" not in ok


# --- F3-92, F3-135: a run's node and CPU model ----------------------------------------------------------------------

def test_a_runs_node_and_cpu_model_on_the_cli_and_the_calculation_page(suite):
    root, db = suite
    from mace.gui import db_routes
    cid = calc_by_type(db, "diamond", "SP")
    stage_node(db, cid)
    text = cli(root, "database", "--action", "calculations", "--material-id", "diamond", "--db-path", db).stdout
    lines = text.splitlines()
    i = next(j for j, ln in enumerate(lines) if cid in ln and not ln.startswith(" "))
    line = lines[i + 1]                         # the run's node on the line under its row (UXR2-h2)
    assert NODE["host"] in line and NODE["cpu_model"] in line, line
    assert sum(NODE["host"] in ln for ln in text.splitlines()) == 1, text      # the other rows store none
    doc = json.loads(cli(root, "database", "--action", "calculations", "--material-id", "diamond", "--json",
                         "--db-path", db).stdout)
    c = next(x for x in doc["calculations"] if x["calc_id"] == cid)
    assert (c["host"], c["cpu_model"]) == (NODE["host"], NODE["cpu_model"]), c
    assert all("host" not in x for x in doc["calculations"] if x["calc_id"] != cid)
    text = cli(root, "database", "--action", "properties", "--calc-id", cid, "--db-path", db).stdout
    assert f"Node: {NODE['host']}" in text and f"CPU model: {NODE['cpu_model']}" in text, text
    doc = json.loads(cli(root, "database", "--action", "properties", "--calc-id", cid, "--json", "--db-path",
                         db).stdout)
    assert (doc["calc"]["host"], doc["calc"]["cpu_model"]) == (NODE["host"], NODE["cpu_model"])
    st = _st(root)
    assert db_routes.calc_doc(st, db, cid)["node"] == NODE
    assert db_routes.calc_doc(st, db, calc_by_type(db, "diamond", "OPT"))["node"] == {}


# --- round 140 "6B": a carbon compound's reduced formula reads carbon-first ---------------------------------------

#: stored cell formula -> the list's reduced formula. Hill order (C, then H, then the other elements alphabetically;
#: E. A. Hill, J. Am. Chem. Soc. 22, 478 (1900)), written by hand, applies only to a formula with both C and H and no
#: alkali or alkaline-earth metal (Marcus, round 149: "follow the standard naming scheme, like SiC").
HILL = {"C3H4O3": ("C3H4O3", 1), "C2H2": ("CH", 2), "C4H8N2Zn1": ("C4H8N2Zn", 1)}
#: every other formula keeps 1.1.6's text: each string below is what ``v1.1.6:mace/utils/formula.py``
#: ``reduced_formula`` (Pauling electronegativity order) gives for it, read by running the v1.1.6 code
AS_116 = {"C8": ("C", 8), "C1Si1": ("SiC", 1), "C1Ca1O3": ("CaCO3", 1), "C1O2": ("CO2", 1), "C1Cl4": ("CCl4", 1),
          "C1H1Na1O3": ("NaHCO3", 1), "C2H3Li1O2": ("LiH3C2O2", 1), "F4Li4": ("LiF", 4), "O2Si": ("SiO2", 1),
          "Ni1O1": ("NiO", 1), "B1N1": ("BN", 1)}


def test_a_carbon_compound_reads_carbon_first():
    from mace.gui import db as gui_db
    for stored, want in {**HILL, **AS_116}.items():
        row = {"formula": stored}
        gui_db._add_reduced(row)
        assert (row["reduced_formula"], row["z"]) == want and row["formula"] == stored, (stored, row)


def test_the_list_s_formulas_of_the_example_suite(suite):
    """The example suite's own materials through the page route (the Materials table, the Material page and the
    shell's section read the same ``_add_reduced``); ``mace database`` prints the stored cell formula, unchanged."""
    root, db = suite
    from mace.gui import db as gui_db
    got = {r["material_id"]: r.get("reduced_formula") for r in gui_db.page(db)["rows"]}
    want = {"EC": "C3H4O3", "polyacetylene": "CH", "diamond": "C", "graphene": "C", "4LG_AA": "C", "SOD": "SiO2",
            "hBN": "BN"}
    assert {k: got.get(k) for k in want} == want, got
    stored = {r["material_id"]: r["formula"] for r in rows(db, "SELECT material_id, formula FROM materials")}
    text = cli(root, "database", "--action", "query", "--db-path", db).stdout
    line = next(ln for ln in text.splitlines() if ln.startswith("EC "))
    assert stored["EC"] in line.split(), (stored["EC"], line)
