"""QE results in the bottom tab (PQ-I; QE.md :544 and :761, the DB <-> GUI law; PQ-CHG §8): a QE run's output, its
input and its extracted final structure open the same run (properties_routes.run_of), its stored property rows
are the tab's rows with the same value, unit and category, its views are the record's property kinds, and the
run strip shows the code, version, method, net charge and notes read from its calculations row.

Sources (V2): PQ-H0's F03 (``tests/data/qe/F03_diamond_pbe_scf/``, ``.pwo:2`` "Program PWSCF v.7.4.1 starts")
and F04 (an OPT, whose extraction writes ``<name>.final.cif``); PQ-CHG's charged golden ``diamond_sp_charge_p2``
(its sidecar's ``run.options["qe.tot_charge"]`` and ``run.qe.notes``, read in the test, never typed); PQ-B's
neutral golden ``diamond_sp``; PL-HP1's LAMMPS ``h2-EC-sp`` run (its ``job.screen`` starts with the LAMMPS banner)."""
import contextlib
import gzip
import io
import json
import shutil
import sqlite3
from pathlib import Path

import pytest

import guiharness as H

REPO = H.REPO_ROOT
QE = REPO / "tests" / "data" / "qe"
GOLD = QE / "golden_inputs"
LMP_RUN = REPO / "tests" / "data" / "lammps" / "h2-EC-sp"


class St:
    def __init__(self, root):
        self.root = Path(root).resolve()

    def resolve(self, rel, must_exist=True):
        return (self.root / rel).resolve()

    def rel(self, p):
        return Path(p).resolve().relative_to(self.root).as_posix()


#: a minimal NC pseudopotential for the hand-written fixtures' ATOMIC_SPECIES "C_std.upf" (pseudo_dir './pseudo';
#: tests/test_submit_code_inputs.py writes the same form for Si): register_run makes their sidecar from it (QC13)
UPF = '<UPF version="2.0.1">\n<PP_HEADER element="C" pseudo_type="NC" z_valence="4.0"/>\n</UPF>\n'


def stage(fid, dest):
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "pseudo").mkdir(exist_ok=True)
    (dest / "pseudo" / "C_std.upf").write_text(UPF)
    for f in (QE / fid).iterdir():
        target = dest / (f.name[:-3] if f.name.endswith(".gz") else f.name)
        if f.name.endswith(".gz"):
            with gzip.open(f, "rb") as fin, open(target, "wb") as fout:
                shutil.copyfileobj(fin, fout)
        else:
            shutil.copyfile(f, target)
    return dest / (fid + ".pwi"), dest / (fid + ".pwo")


def register(db, inp):
    """``register_run`` as ``mace run --track`` does (tests/test_queue_callback_codes.py manager())."""
    from mace.queue.manager import EnhancedCrystalQueueManager
    with contextlib.redirect_stdout(io.StringIO()):
        m = EnhancedCrystalQueueManager(d12_dir=str(inp.parent), enable_tracking=True, organize_outputs=False,
                                        enable_error_recovery=False, db_path=str(db))
    m.auto_submit_followups = False
    return m.register_run(inp, work_dir=inp.parent, status="completed")


def store(db, out, calc_id):
    from mace.codes.qe import extract
    from mace.database.materials import MaterialDatabase
    return extract.store(MaterialDatabase(str(db), str(db.parent / "structures.db")), out, calc_id=calc_id)


def view(root, path):
    from mace.gui import properties_routes as P
    return P.run_view(St(root), path)


def row_of(db, calc_id):
    with sqlite3.connect(str(db)) as conn:
        conn.row_factory = sqlite3.Row
        return dict(conn.execute("SELECT * FROM calculations WHERE calc_id = ?", (calc_id,)).fetchone())


@pytest.fixture
def f03(tmp_path):
    root = tmp_path / "proj"
    inp, out = stage("F03_diamond_pbe_scf", root / "f03")
    db = root / "f03" / "materials.db"
    calc = register(db, inp)
    store(db, out, calc)
    return root, inp, out, db, calc


# ------------------------------------------------------------------ (1) DB <-> GUI parity for F03
def test_f03_rows_equal_the_stored_rows(f03):
    root, inp, out, db, calc = f03
    v = view(root, out)
    assert v["state"] == "db" and v["code"] == "qe" and v["views"] == ["properties"], v
    with sqlite3.connect(str(db)) as conn:
        stored = {r[0]: (r[1], r[2], r[3]) for r in conn.execute(
            "SELECT property_name, property_value, property_unit, property_category FROM properties WHERE calc_id = ?",
            (calc,))}
    shown = {r["name"]: r for r in v["rows"] if r.get("calc_id") == calc}
    assert stored and set(stored) <= set(shown)
    for name, (value, unit, category) in stored.items():
        if value is not None:
            assert shown[name]["value"] == value, name
        assert shown[name]["category"] == category, name
    strip = v["run_info"]
    row = row_of(db, calc)
    from mace import codes
    assert strip["label"] == codes.entry("qe").label
    assert strip["version"] == row["code_version"] == "7.4.1"      # F03_diamond_pbe_scf.pwo:2
    # a hand-written input records no method (QC13): the strip shows what the row holds
    assert strip["method"] == (json.loads(row["method_json"])["name"] if row["method_json"] else None)


# ------------------------------------------------------------------ (2) the net charge and N5, read from the row
def _charged(tmp_path):
    """A named construction (CRT-W19 m6): PQ-CHG's charged golden input registered, F03's output beside it as
    job.pwo. A neutral output under a charged input: the DB read only, no physics."""
    root = tmp_path / "proj"
    work = root / "charged"
    work.mkdir(parents=True)
    for f in (GOLD / "diamond_sp_charge_p2").iterdir():
        shutil.copyfile(f, work / f.name)
    shutil.copyfile(QE / "F03_diamond_pbe_scf" / "F03_diamond_pbe_scf.pwo", work / "job.pwo")
    db = work / "materials.db"
    return root, work, db, register(db, work / "job.pwi")


def test_a_charged_run_shows_its_net_charge_and_notes(tmp_path):
    root, work, db, calc = _charged(tmp_path)
    settings = json.loads(row_of(db, calc)["settings_json"])
    v = view(root, work / "job.pwo")
    assert v["state"] == "db", v
    strip = v["run_info"]
    assert strip["charge"] == settings["options"]["qe.tot_charge"]["value"] and strip["charge"]
    assert strip["notes"] == settings["qe"]["notes"] and strip["notes"]
    # a fractional charge kept in the row is shown as that float
    settings["options"]["qe.tot_charge"]["value"] = 0.5
    with sqlite3.connect(str(db)) as conn:
        conn.execute("UPDATE calculations SET settings_json = ? WHERE calc_id = ?", (json.dumps(settings), calc))
    assert view(root, work / "job.pwo")["run_info"]["charge"] == 0.5


def test_a_neutral_run_stores_zero_and_shows_neutral(tmp_path):
    """REV-W18's condition for UNSET_UNRECORDED: the row stores a number for the run's charge (0), never NULL."""
    root = tmp_path / "proj"
    work = root / "neutral"
    work.mkdir(parents=True)
    for f in (GOLD / "diamond_sp").iterdir():
        shutil.copyfile(f, work / f.name)
    shutil.copyfile(QE / "F03_diamond_pbe_scf" / "F03_diamond_pbe_scf.pwo", work / "job.pwo")
    db = work / "materials.db"
    calc = register(db, work / "job.pwi")
    settings = json.loads(row_of(db, calc)["settings_json"])
    assert "qe.tot_charge" not in settings.get("options", {})
    assert isinstance(settings.get("charge"), (int, float)) and settings["charge"] == 0, settings.get("charge")
    assert view(root, work / "job.pwo")["run_info"]["charge"] in (0, None)


# ------------------------------------------------------------------ (3) Open final structure
def test_final_structure_opens_after_extraction(tmp_path):
    pytest.importorskip("ase", reason="the final-structure files are written with ASE")
    root = tmp_path / "proj"
    inp, out = stage("F04_diamond_relax", root / "f04")
    db = root / "f04" / "materials.db"
    calc = register(db, inp)
    final = out.with_suffix(".final.cif")
    assert not final.exists()
    assert view(root, out)["run_info"]["final"] is None
    store(db, out, calc)
    assert final.is_file()
    assert view(root, out)["run_info"]["final"] == St(root).rel(final)


def _both_finals(out):
    """Both final-structure files beside ``out`` (their names map them; their content is not read)."""
    for tail in (".final.cif", ".final.extxyz"):
        out.with_suffix(tail).write_text("x\n")


def test_the_strip_opens_the_extxyz_final_of_a_2d_run(tmp_path, f03):
    """REV-W19 finding 20: a 2D/1D/0D run's strip opens its .final.extxyz (it keeps the vacuum axis), a 3D run's its
    .final.cif. The 2D run is PQ-B's hbn_relax golden input (its sidecar's qe.periodicity, read below) with F08a's
    hBN output beside it as job.pwo; the 3D run is F03."""
    root = tmp_path / "proj2d"
    work = root / "hbn"
    work.mkdir(parents=True)
    for f in (GOLD / "hbn_relax").iterdir():
        shutil.copyfile(f, work / f.name)
    shutil.copyfile(QE / "F08a_hbn_relax_2d" / "F08a_hbn_relax_2d.pwo", work / "job.pwo")
    db = work / "materials.db"
    calc = register(db, work / "job.pwi")
    per = json.loads(row_of(db, calc)["settings_json"])["options"]["qe.periodicity"]["value"]
    assert per == 2
    _both_finals(work / "job.pwo")
    assert view(root, work / "job.pwo")["run_info"]["final"] == St(root).rel(work / "job.final.extxyz")
    root3, _, out3, _, _ = f03
    _both_finals(out3)
    assert view(root3, out3)["run_info"]["final"] == St(root3).rel(out3.with_suffix(".final.cif"))


def test_the_strip_s_charge_lookup_lets_a_bug_through(f03, monkeypatch):
    """REV-W19 finding 9: the strip's charge-spec lookup takes only the schema's and the registry's refusals of a
    row's kind (the strip without a charge key); any other error is a bug and is raised, never swallowed."""
    from mace.codes import schema
    root, inp, out, db, calc = f03
    shown = view(root, out)["run_info"]

    def refused(sel, **kw):
        raise ValueError("a calculation type the code no longer takes")
    monkeypatch.setattr(schema, "specs_for", refused)
    assert view(root, out)["run_info"] == shown           # F03 is neutral: the same strip without a charge key

    def bug(sel, **kw):
        raise TypeError("a bug in the schema")
    monkeypatch.setattr(schema, "specs_for", bug)
    with pytest.raises(TypeError, match="a bug in the schema"):
        view(root, out)


# ------------------------------------------------------------------ (4) QE's property kinds
def test_qe_property_kinds():
    from mace.codes.qe.backend import QEBackend
    from mace.properties import registry
    kinds = QEBackend().capabilities.property_kinds
    # QE.md :544: energy, structure, electronic summary, magnetization, forces/stress
    assert kinds == {"energy", "structure", "forces", "stress", "electronic_summary", "magnetization"}
    assert kinds <= registry.PROPERTY_KINDS
    assert registry.views_for(kinds) == ["properties"]


# ------------------------------------------------------------------ (5) an older materials.db
def test_an_older_db_without_the_code_columns_still_reads(tmp_path):
    from mace.gui import properties_routes as P
    db = tmp_path / "materials.db"
    shutil.copyfile(REPO / "examples" / "gui" / "materials.db", db)
    with sqlite3.connect(str(db)) as conn:
        cols = {r[1] for r in conn.execute("PRAGMA table_info(calculations)")}
        assert "code" not in cols                                   # a 1.1.6 database (CRT-W19 n7)
        out = conn.execute("SELECT output_file FROM calculations WHERE output_file IS NOT NULL LIMIT 1").fetchone()[0]
        plain = P._calc_of(conn, Path(out), db)
        more = P._calc_of(conn, Path(out), db, settings=True)
    assert plain and {k: v for k, v in more.items() if k != "_run"} == plain
    assert "code" not in more.get("_run", {})


# ------------------------------------------------------------------ (6) one case per entry path
def test_every_entry_path_opens_the_same_run(f03, tmp_path):
    from mace.gui import properties_routes as P
    root, inp, out, db, calc = f03
    assert P.run_of(out, root) == out
    assert P.run_of(inp, root) == out
    final = out.with_suffix(".final.cif")
    final.write_text("data_x\n")                    # its name maps it; its content is not read
    assert P.run_of(final, root) == out
    assert view(root, inp)["run"] == view(root, final)["run"] == St(root).rel(out)
    # an input whose output is missing: no run
    lone = root / "lone"
    lone.mkdir()
    shutil.copyfile(inp, lone / "x.pwi")
    assert P.run_of(lone / "x.pwi", root) is None and view(root, lone / "x.pwi")["state"] == "no-run"


def test_a_lammps_screen_is_not_its_own_run(tmp_path):
    from mace.gui import properties_routes as P
    if not (LMP_RUN / "job.screen").is_file():
        pytest.skip("PL-HP1's run folder is not in this tree")
    run = tmp_path / "run"
    shutil.copytree(LMP_RUN, run)
    for f in (REPO / "tests" / "data" / "lammps" / "golden_inputs" / "EC-sp").iterdir():   # its .lmp, .data, sidecar
        shutil.copyfile(f, run / f.name)
    got = P.run_of(run / "job.screen", tmp_path)
    assert got != run / "job.screen"
    assert got in (None, run / "job.log")
    assert P.run_of(run / "job.log", tmp_path) == run / "job.log"


# ------------------------------------------------------------------ the bottom tab in the browser (one case)
@pytest.mark.gui
def test_the_tab_shows_the_run_strip_and_opens_the_final_structure(tmp_path):
    """The charged run's strip (code, version, net charge, notes: the row's values) and Open Final Structure,
    grayed with the extract command before F04's extraction and opening its .final.cif as a structure after."""
    pytest.importorskip("selenium.webdriver")
    pytest.importorskip("ase", reason="the final-structure files are written with ASE")
    import p4util as U
    from mace import codes
    root, work, db, calc = _charged(tmp_path)
    row = row_of(db, calc)
    settings = json.loads(row["settings_json"])
    f4_in, f4_out = stage("F04_diamond_relax", root / "f04")
    f4_db = root / "f04" / "materials.db"
    f4_calc = register(f4_db, f4_in)
    pane = ".bottom-pane.properties"
    strip = f"{pane} .prp-run"
    label = codes.entry("qe").label

    def as_text(rel):                   # the entry point named for the tab: an output or input opened as text
        drv.execute_async_script("const done = arguments[1]; window.__mace.openAsText(arguments[0]).then(() => done(1))", rel)

    def strip_text():
        return drv.execute_script(f"return [...document.querySelectorAll('{strip} .prp-run-item')].map((x) => x.textContent)")
    a = U.start_app(tmp_path / "app", width=1400, height=900, root=root)
    try:
        drv = a[0]
        drv.execute_script("document.querySelector('.shell').style.setProperty('--h-bottom', '420px')")
        as_text("charged/job.pwo")
        drv.execute_script("document.querySelector('.bottom-tab[data-bottom=properties]').click()")
        H.wait(drv, f"return !!document.querySelector('{strip}')", 60)
        text = strip_text()
        charge = settings["options"]["qe.tot_charge"]["value"]
        # registered, not extracted: the row has no code version yet, and the strip shows none
        assert text[0] == f"Code {codes.version_label('qe', row['code_version'])}", text
        assert f"Net charge {'+' if charge > 0 else ''}{charge:g} e" in text, text
        notes = drv.execute_script(f"return [...document.querySelectorAll('{strip} .prp-run-notes li')].map((x) => x.textContent)")
        assert notes == settings["qe"]["notes"] and notes
        # F04 before its extraction: grayed with the extract command the tab shows
        as_text("f04/F04_diamond_relax.pwo")
        btn = f"{strip} button"
        H.wait(drv, f"const b = document.querySelector('{btn}'); return b && b.disabled && b.title.includes('F04_diamond_relax')", 60)   # F04's strip, not the last one
        title = drv.execute_script(f"return document.querySelector('{btn}').title")
        assert title.startswith("Extract the run first: ") and "F04_diamond_relax" in title, title
        store(f4_db, f4_out, f4_calc)
        final = f4_out.with_suffix(".final.cif")
        assert final.is_file()
        # the folder's change reaches the page by itself (files-changed)
        H.wait(drv, "return !!window.MACE.fileByPath('f04/F04_diamond_relax.final.cif')", 30)
        as_text("f04/F04_diamond_relax.pwi")          # the input opens the same run, read again after the extraction
        H.wait(drv, f"const b = document.querySelector('{btn}[data-final]'); return b && !b.disabled", 60)
        version = row_of(f4_db, f4_calc)["code_version"]
        assert version and strip_text()[0] == f"Code {codes.version_label('qe', version)}"        # F04_diamond_relax.pwo's banner
        drv.execute_script(f"document.querySelector('{btn}[data-final]').click()")
        H.wait(drv, "const d = window.__mace.doc(); return !!d && d.kind === 'structure' && /\\.final\\.cif$/.test(d.path || '')", 60)
        # the final structure is the same run's subject in the tab
        H.wait(drv, f"const w = document.querySelector('{pane} .prp-where'); return !!w && w.textContent.startsWith('F04_diamond_relax.pwo')"
               f" && !!document.querySelector('{strip}')", 60)
        U.no_errors(drv)
    finally:
        U.stop_app(a)
