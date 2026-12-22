"""A path that a materials database names is opened by the GUI only where a path the page asks for would be: a calculation's
output, the file of a stored array, a listed file and the links beside them (``roots.recorded``). A refused file
counts as gone: its plot is drawn from the stored arrays, and ``db/x/calc`` neither names it nor says whether it is
there. A reader's error never quotes the file.

The example suite's diamond and hBN runs, built through ``mace_cli`` and asked of the real ``mace_cli gui`` server. The
"secrets" are dummy files under ``tmp_path``."""
import hashlib
import json
import lzma
import os
import re
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path
from urllib.parse import quote

import pytest

from helpers import copy_database, mace_env, REPO_ROOT

sys.path.insert(0, str(REPO_ROOT / "tests" / "gui"))

SUITE = REPO_ROOT / "examples" / "suite"
#: plot name: (the run's folder in the suite, its output's stem, the kind asked for, the array naming the plot's file)
RUNS = {
    "band": ("2-dense-3d/diamond/BAND", "diamond_band", "band", "band_energies"),
    "dos": ("2-dense-3d/diamond/DOSS", "diamond_doss", "dos", "dos_values"),
    "coop": ("2-dense-3d/diamond/COOP", "diamond_coop", "dos", "coop_energy"),
    "transport": ("2-dense-3d/diamond/TRANSPORT", "diamond_transport", "transport", "transport_seebeck"),
    "modes": ("2-dense-3d/diamond/FREQ", "diamond_freq", "modes", "modes_table"),
    "map": ("2-dense-3d/diamond/CHARGE+POTENTIAL", "diamond_potential", "map", "map_values"),
    "xfac-3d": ("2-dense-3d/diamond/XFAC", "diamond_xfac", "xfac", "xfac_factors"),
    "xfac-slab": ("3-slab-2d/hBN/XFAC", "hBN_xfac", "xfac", "xfac_factors"),
    "phonon-band": ("2-dense-3d/diamond/PHONON_BAND", "diamond_phonon_band", "band", "phonon_band_energies"),
    "phonon-dos": ("2-dense-3d/diamond/PHONON_DOS", "diamond_phonon_dos", "dos", "phonon_dos_values"),
}
#: a plot whose ``source`` is another word: a fort.25's reader, the powder pattern's radiation
SOURCES = {"phonon-band": "f25", "phonon-dos": "f25", "xfac-3d": "CuKa"}
#: dummy files that are not plot files; the band reader's error once quoted a word of each
SECRETS = {"conf.ini": "api_key = DUMMYvalueOfKey7\nmore\n",
           "env.sh": "export NAME DUMMYthirdword\n",
           "counts.txt": "# NKPT 1 NBND 1 NSPIN 1\nDUMMYb 1\nDUMMYc 2\nDUMMYd 3\nDUMMYe 4\n"}
KEY = "-----BEGIN DUMMYkind PRIVATE KEY-----\nDUMMYb3BlbnNzaC1rZXktdjEAAAAA\n-----END DUMMYkind PRIVATE KEY-----\n"


def _put(src: Path, dest: Path):
    dest.mkdir(parents=True)
    for f in src.iterdir():
        if f.is_file():
            (dest / (f.stem if f.suffix == ".xz" else f.name)).write_bytes(
                lzma.decompress(f.read_bytes()) if f.suffix == ".xz" else f.read_bytes())


def _start(root, tmp):
    import guiharness as H
    proc, base, _ = H.start_server(root, tmp, MACE_GUI_NO_WARMUP="1")
    return proc, base


def _get(base, route, **params):
    import p4util as U
    st, _, doc = U.req(base, f"api/{route}?" + "&".join(f"{k}={quote(str(v))}" for k, v in params.items()))
    return st, doc


@pytest.fixture(scope="module")
def here(tmp_path_factory):
    """The runs inside the served folder, with their database, and a server on it."""
    tmp = tmp_path_factory.mktemp("recorded")
    root = tmp / "root"
    for name, (folder, stem, _k, _a) in RUNS.items():
        _put(SUITE / folder, root / "runs" / name)
        for f in (root / "runs" / name).glob("*.out"):      # CHARGE+POTENTIAL's folder holds three runs
            if f.name != f"{stem}.out":
                f.unlink()
    env = mace_env(tmp, USER="tester", OMP_NUM_THREADS="1")
    env.pop("PYTHONPATH", None)
    r = subprocess.run([sys.executable, str(REPO_ROOT / "mace_cli"), "--no-banner", "analyze", "--extract-properties",
                        str(root / "runs"), "--db-path", str(root / "materials.db"), "--register"], cwd=str(root),
                       env=env, capture_output=True, text=True, timeout=900, stdin=subprocess.DEVNULL)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    with sqlite3.connect(root / "materials.db") as c:
        by_name = {Path(o).stem: i for i, o in c.execute("SELECT calc_id, output_file FROM calculations")}
    ids = {name: by_name[stem] for name, (_f, stem, _k, _a) in RUNS.items()}
    proc, base = _start(root, tmp / "xdg")
    yield {"root": root, "ids": ids, "base": base}
    proc.terminate()
    proc.wait(timeout=15)


@pytest.fixture(scope="module")
def away(here, tmp_path_factory):
    """A served folder that holds only a copy of the database; every run is in a folder outside it (scratch), whose
    files hold no data here: a plot that read one would fail."""
    tmp = tmp_path_factory.mktemp("away")
    root, outside = tmp / "root", tmp / "outside"
    root.mkdir()
    for f in (here["root"] / "runs").glob("*/*"):
        (outside / "runs" / f.parent.name).mkdir(parents=True, exist_ok=True)
        (outside / "runs" / f.parent.name / f.name).write_text("DUMMY\n")
    copy_database(here["root"] / "materials.db", root / "materials.db")
    for name, cid in here["ids"].items():
        _row(root, cid, outside / "runs" / name / f"{RUNS[name][1]}.out")
    proc, base = _start(root, tmp / "xdg")
    yield {"root": root, "outside": outside, "real": here["root"] / "runs" / "band", "ids": here["ids"], "base": base}
    proc.terminate()
    proc.wait(timeout=15)


def _row(root, cid, output, name=None, array="band_energies"):
    """Point a calculation at ``output`` and, with ``name``, its stored ``array`` at a file of that name."""
    from mace.database import arrays as A
    with sqlite3.connect(root / "materials.db") as c:
        c.execute("UPDATE calculations SET output_file = ?, input_file = NULL, work_dir = ? WHERE calc_id = ?",
                  (str(output), str(Path(output).parent), cid))
        if name is not None:
            got = A.load(c, cid, array)
            mid = c.execute("SELECT material_id FROM calculations WHERE calc_id = ?", (cid,)).fetchone()[0]
            A.store(c, mid, cid, array, got.values, {**got.attrs, "file": name})
    c.close()


@pytest.fixture
def band(away):
    """The BAND run's row, put back after the test, and the files the test made in the served folder removed."""
    root, cid = away["root"], away["ids"]["band"]
    yield root, away["outside"], cid, away["base"]
    _row(root, cid, away["outside"] / "runs" / "band" / "diamond_band.out", "diamond_band.BAND.DAT")
    for p in (root / "run", root / ".hidden", root / ".ssh"):
        shutil.rmtree(p, ignore_errors=True)


def _plot(base, cid, kind="band", **more):
    return _get(base, "db/x/plot", path="materials.db", calc=cid, kind=kind, **more)


def _needs_ase(name):
    if name == "xfac-3d":
        pytest.importorskip("ase", reason="the powder pattern names its formula from ASE's element table")


def _numbers(doc, drop):
    return json.loads(json.dumps({k: v for k, v in doc.items() if k not in drop}))


@pytest.mark.parametrize("name", RUNS)
def test_a_run_in_the_folder_is_drawn_from_its_file_as_before(here, name):
    """The data of the plot's own reader, called here on the run's file."""
    _needs_ase(name)
    _f, stem, kind, array = RUNS[name]
    st, doc = _plot(here["base"], here["ids"][name], kind)
    assert st == 200 and doc["source"] == SOURCES.get(name, "file"), doc
    path = here["root"] / "runs" / name / doc["file"]
    assert path.is_file()
    from mace.gui import freq, maps, results
    if name == "xfac-3d":
        from mace.analysis import pxrd
        from mace.codes.crystal.properties.xfac import structure_and_factors
        s, factors = structure_and_factors(path)
        assert doc["peaks"] == json.loads(json.dumps(pxrd.simulate(s, "CuKa", (5.0, 90.0), factors=factors)["peaks"]))
        return
    if name == "xfac-slab":
        from mace.codes.crystal.properties.xfac import read_xfac
        assert doc["table"] == [[*r["hkl"], r["F"]] for r in read_xfac(path)["factors"]]
        return
    if name == "modes":
        assert doc["modes"] == json.loads(json.dumps(freq.read_modes(path)["modes"]))
        return
    own = {"band": results.band_data, "dos": results.dos_data, "transport": results.transport_data,
           "map": maps.map_payload}[kind](path, db="none")
    own = json.loads(json.dumps(own))
    shared = set(own) & set(doc) - {"source", "domain", "file"}
    assert shared and {k: doc[k] for k in shared} == {k: own[k] for k in shared}


@pytest.mark.parametrize("name", RUNS)
def test_a_run_outside_the_folder_keeps_its_plot_from_the_database(here, away, name):
    _needs_ase(name)
    kind = RUNS[name][2]
    st, doc = _plot(away["base"], away["ids"][name], kind)
    assert st == 200 and doc["source"] == ("CuKa" if name == "xfac-3d" else "database"), doc
    st, own = _plot(here["base"], here["ids"][name], kind)
    # what the stored arrays do not hold: the file's header line
    drop = {"source", "header"}
    if kind == "transport":
        drop |= TRANSPORT_FROM_OUTPUT
        for d in (doc, own):
            for b in d["blocks"]:
                b.pop("volume_cm3")
    assert _numbers(doc, drop) == _numbers(own, drop)
    if kind == "transport":
        assert doc["traces"] and doc["traces"] == own["traces"]     # the curves the page draws


#: read from the run's .out or .d3 beside the data, never stored: the relaxation time and what needs it (and each
#: block's cell volume)
TRANSPORT_FROM_OUTPUT = {"tau_run_fs", "tau_source", "available"}


@pytest.mark.parametrize("secret", SECRETS)
def test_a_file_that_is_no_plot_is_not_read_outside_the_folder(band, secret):
    root, outside, cid, base = band
    d = outside / ".ssh"
    d.mkdir(exist_ok=True)
    (d / secret).write_text(SECRETS[secret])
    _row(root, cid, d / "x.out", secret)
    st, doc = _plot(base, cid)
    assert "DUMMY" not in json.dumps(doc) and st == 200 and doc["source"] == "database", (st, doc)


@pytest.mark.parametrize("secret", SECRETS)
def test_an_unreadable_file_of_the_folder_is_not_quoted(band, secret):
    root, _outside, cid, base = band
    (root / "run").mkdir()
    (root / "run" / secret).write_text(SECRETS[secret])
    _row(root, cid, root / "run" / "x.out", secret)
    st, doc = _plot(base, cid)
    assert (st, doc["error"]) == (400, "The band structure of this calculation cannot be drawn: MACE could not read "
                                       "its data."), (st, doc)


def _case(root, outside, name, run):
    """(output, stored file name, the file on disk) of each refused place; the file is the band file of the real run
    ``run``, so without the check it is drawn (``source`` "file")."""
    real = (run / "diamond_band.BAND.DAT").read_bytes()
    dat = "x.BAND.DAT"

    def put(p):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(real)
        return p
    if name == "outside":
        return outside / "o" / "x.out", dat, put(outside / "o" / dat)
    if name == "hidden":
        return root / ".hidden" / "x.out", dat, put(root / ".hidden" / dat)
    if name == "credential folder":
        return root / ".ssh" / "x.out", dat, put(root / ".ssh" / dat)
    if name == "credential file":
        return root / "run" / "x.out", "id_rsa", put(root / "run" / "id_rsa")
    if name == "link out":
        p = put(outside / "o" / dat)
        (root / "run").mkdir()
        os.symlink(p, root / "run" / dat)
        return root / "run" / "x.out", dat, p
    if name == "linked folder":
        p = put(outside / "o" / dat)
        os.symlink(outside / "o", root / "run")
        return root / "run" / "x.out", dat, p
    if name == "link beside it":                     # the band reader takes the k labels from <stem>.d3
        p = put(root / "run" / dat)
        (outside / "o").mkdir(exist_ok=True)
        (outside / "o" / "x.d3").write_text((run / "diamond_band.d3").read_text())
        os.symlink(outside / "o" / "x.d3", root / "run" / "x.d3")
        return root / "run" / "x.out", dat, p
    if name == "../ name":
        (root / "run").mkdir()
        return root / "run" / "x.out", f"../../outside/o/{dat}", put(outside / "o" / dat)
    if name == "../ name in the folder":
        (root / "run").mkdir()
        return root / "run" / "x.out", f"../.hidden/{dat}", put(root / ".hidden" / dat)
    assert name == "absolute name"
    (root / "run").mkdir()
    return root / "run" / "x.out", str(outside / "o" / dat), put(outside / "o" / dat)


CASES = ["outside", "hidden", "credential folder", "credential file", "link out", "linked folder", "link beside it",
         "../ name", "../ name in the folder", "absolute name"]


@pytest.mark.parametrize("name", CASES)
def test_a_refused_file_is_drawn_from_the_database(band, away, name):
    root, outside, cid, base = band
    output, fname, disk = _case(root, outside, name, away["real"])
    assert disk.is_file()
    try:
        _row(root, cid, output, fname)
        st, doc = _plot(base, cid)
        assert st == 200 and doc["source"] == "database", (st, doc if st != 200 else doc["source"])
        assert str(outside) not in json.dumps(doc)
    finally:
        if (root / "run").is_symlink():
            (root / "run").unlink()


@pytest.mark.parametrize("name", [c for c in CASES if c != "link beside it"])
def test_the_calculation_page_says_nothing_of_a_refused_file(band, away, name):
    """The same answer whether the file is there or not, without its path."""
    root, outside, cid, base = band
    output, fname, disk = _case(root, outside, name, away["real"])
    try:
        output.parent.mkdir(parents=True, exist_ok=True)
        if name not in ("credential file", "../ name", "../ name in the folder", "absolute name", "link out"):
            output.write_text("DUMMY output\n")
        _row(root, cid, output, fname)
        answers = []
        for _ in range(2):
            st, doc = _get(base, "db/x/calc", path="materials.db", calc=cid)
            assert st == 200
            files = doc["files"]
            answers.append((files, doc["output_rel"], doc["calc"].get("output_path")))
            data = next(f for f in files if f["name"] == fname)
            assert (data["present"], data["rel"]) == (False, None), files
            assert doc["output_rel"] is None
            assert not str(doc["calc"].get("output_path") or "").startswith((str(outside), ".hidden", ".ssh"))
            for p in (disk, output):
                if p.is_file():
                    p.unlink()
        assert answers[0] == answers[1]
    finally:
        if (root / "run").is_symlink():
            (root / "run").unlink()


def _links_out(run, outside):
    """What a run's folder on a cluster holds: links to its scratch folder and to its wavefunction there."""
    (outside / "scratch").mkdir(exist_ok=True)
    os.symlink(outside / "scratch", run / "scratch")
    os.symlink(outside / "scratch" / "x.f9", run / "x.f9")


def test_a_link_no_reader_opens_leaves_the_plot_to_the_file(band, away):
    root, outside, cid, base = band
    _put(away["real"], root / "run")
    _links_out(root / "run", outside)
    _row(root, cid, root / "run" / "diamond_band.out", "diamond_band.BAND.DAT")
    st, doc = _plot(base, cid)
    assert st == 200 and doc["source"] == "file" and doc["n_occupied"] == [4], doc


def test_every_file_a_reader_opens_beside_the_plot_has_a_checked_ending(here):
    """``READ_ENDINGS`` is what the readers open: each run is drawn in a process that records the files it opens."""
    code = '''if 1:
        import json, os, sys
        from pathlib import Path
        root, runs = Path(sys.argv[1]), json.loads(sys.argv[2])
        opened = set()
        sys.addaudithook(lambda ev, a: opened.add(str(a[0])) if ev == "open" and str(a[0]).startswith(str(root / "runs")) else None)
        from mace.gui import db_routes as D
        for folder, cid, kind, array in runs:
            row, name = D.gui_db.read(root / "materials.db", lambda c: (
                {"dimensionality": "SLAB" if "slab" in folder else "CRYSTAL"}, D_file(c, cid, array)))
            before = len(opened)
            D._drawn(root / "materials.db", cid, row, root / "runs" / folder / name, kind, array, None)
            assert len(opened) > before, folder
        left = sorted(p for p in opened if not p.lower().endswith(D.READ_ENDINGS))
        assert not left, left
    '''.replace("D_file(c, cid, array)", '__import__("mace.database.arrays", fromlist=["load"]).load(c, cid, array).attrs["file"]')
    runs = [(n, here["ids"][n], k, a) for n, (_f, _s, k, a) in RUNS.items() if n != "xfac-3d"]
    r = subprocess.run([sys.executable, "-c", code, str(here["root"]), json.dumps(runs)], cwd=str(REPO_ROOT),
                       capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]


def test_a_pipe_is_not_opened(band):
    """A pipe in the run's folder would never answer."""
    root, _outside, cid, base = band
    (root / "run").mkdir()
    os.mkfifo(root / "run" / "x.BAND.DAT")
    _row(root, cid, root / "run" / "x.out", "x.BAND.DAT")
    st, doc = _plot(base, cid)
    assert st == 200 and doc["source"] == "database", doc


def test_the_reference_picker_reads_no_refused_output(band, away):
    """A candidate's functional and basis set come from its row; its output and deck are read only where a path the
    page asks for could be."""
    root, outside, cid, base = band
    _put(away["real"], root / "run")
    _row(root, cid, root / "run" / "diamond_band.out", "diamond_band.BAND.DAT")
    text = "DUMMYfirst\nBASISSET\nDUMMYbasis\nENERGY EXPRESSION=DUMMYexpression\n"
    with sqlite3.connect(root / "materials.db") as c:
        freq = away["ids"]["modes"]
        was = c.execute("SELECT output_file FROM calculations WHERE calc_id = ?", (freq,)).fetchone()[0]
        kept = c.execute("SELECT rowid, property_name FROM properties WHERE calc_id = ? AND property_name IN "
                         "('dft_functional', 'basis_set', 'crystal_version')", (freq,)).fetchall()
        assert kept
        c.executemany("UPDATE properties SET property_name = 'x_' || property_name WHERE rowid = ?",
                      [(r,) for r, _n in kept])
    try:
        for folder in (outside / "o", root / ".hidden", root / ".ssh"):
            answers = []
            for there in (True, False):
                folder.mkdir(parents=True, exist_ok=True)
                for name in ("y.out", "y.d12"):
                    (folder / name).write_text(text) if there else (folder / name).unlink()
                with sqlite3.connect(root / "materials.db") as c:
                    c.execute("UPDATE calculations SET output_file = ? WHERE calc_id = ?", (str(folder / "y.out"), freq))
                st, doc = _get(base, "properties/references", path="run/diamond_band.out", db="materials.db")
                assert st == 200 and freq in [x["calc_id"] for x in doc["candidates"]], doc
                answers.append(doc)
            assert "DUMMY" not in json.dumps(answers) and answers[0] == answers[1]
    finally:
        with sqlite3.connect(root / "materials.db") as c:
            c.execute("UPDATE calculations SET output_file = ? WHERE calc_id = ?", (was, freq))
            c.executemany("UPDATE properties SET property_name = ? WHERE rowid = ?", [(n, r) for r, n in kept])
        c.close()


def test_the_readers_outside_the_gui_ask_the_rule(tmp_path):
    """The readers of a recorded path behind the Material page (``recorded_files.may_open``): a file is read without a
    rule (the command line) and counts as gone under one that refuses it."""
    from mace.codes.parent_run import record_path
    from mace.magnetic import choice, study
    from mace.properties import molecule_box, rows
    from mace.utils import recorded_files
    from mace.workflow import status
    out = tmp_path / "x.out"
    out.write_text(" DIRECT LATTICE VECTORS CARTESIAN COMPONENTS (ANGSTROM)\n" + "".join(
        "  " + "  ".join("20.0" if i == j else "0.0" for j in range(3)) + "\n" for i in range(3))
        + " CARTESIAN COORDINATES - PRIMITIVE CELL\n ****\n *  ATOM  X Y Z\n ****\n   1   2 HE  10.0 10.0 10.0\n")
    record_path(out).parent.mkdir(parents=True)
    record_path(out).write_text(json.dumps({"flags": {"nonstationary": True}}))
    s, d = tmp_path / study.STUDY_FILE, choice.path(tmp_path)
    s.write_text(json.dumps({"schema": study.SCHEMA}))
    d.write_text(json.dumps({"schema": choice.SCHEMA}))

    def read():
        return [rows._on_disk(str(out), None), status.plot_note(out, "none"), study._read_json(s, study.SCHEMA),
                choice.load(tmp_path)]
    assert all(read())
    with recorded_files.only(lambda p: False):
        assert read() == [None] * 4
        pytest.importorskip("ase")
        assert molecule_box.molecule_in_output(out) is None
    assert molecule_box.molecule_in_output(out) is True


@pytest.mark.parametrize("linked", [False, True], ids=["the pointer names it", "a link one folder up"])
def test_a_study_elsewhere_is_read_for_no_run_of_the_folder(tmp_path, linked):
    """The study file of a run's ordering, which the run's own pointer file names or a link one folder up leads to."""
    from mace.magnetic import select, study
    from mace.utils.recorded_files import InFolder, only
    root, away = tmp_path / "proj", tmp_path / "away" / "NiO"
    (root / "runs" / "x").mkdir(parents=True)
    away.mkdir(parents=True)
    shutil.copy(REPO_ROOT / "examples/suite/2-dense-3d/NiO/MAGNETIC/NiO" / study.STUDY_FILE, away)
    doc = json.loads((away / study.STUDY_FILE).read_text())
    afm = next(o for o in doc["orderings"] if o["id"] == "AFM-1")
    inp = root / "runs" / "x" / "a.d12"
    inp.write_text("x\n")
    entry = {"id": "AFM-1", "class": afm["class"], "study": doc["study"], "parent_space_group": "Fm-3m"}
    if linked:
        (root / "runs" / study.STUDY_FILE).symlink_to(away / study.STUDY_FILE)
    else:
        entry["study_file"] = "../../../away/NiO/" + study.STUDY_FILE
    (inp.parent / study.POINTER_FILE).write_text(json.dumps({"schema": study.POINTER_SCHEMA, "inputs": {"a.d12": entry}}))
    assert select._study_file(inp).resolve() == away / study.STUDY_FILE          # the command line reads it
    with only(InFolder(root)):
        assert study.find(inp)[0]["study"] == doc["study"]                        # the run keeps what its pointer says
        assert select._study_file(inp) is None


def test_the_queue_manager_reads_no_output_elsewhere(tmp_path, monkeypatch):
    """Under the page's rule the queue manager finds no output of a run elsewhere, settles no failure from it and compares
    no organized copy with a source there; the command line does all three."""
    from mace.database.materials import MaterialDatabase
    from mace.queue import manager
    from mace.utils.recorded_files import InFolder, only
    root, away = tmp_path / "proj", tmp_path / "away"
    root.mkdir()
    away.mkdir()
    (away / "a.d12").write_text("x\n")
    (away / "a.out").write_text(" ERROR **** DUMMY **** DUMMY message\n")
    monkeypatch.chdir(root)
    db = MaterialDatabase(str(root / "materials.db"))
    db.create_material("m", "MgO", source_type="d12", source_file=str(away / "a.d12"))
    cid = db.create_calculation("m", "SP", input_file=str(root / "copy.d12"), work_dir=str(away))
    with sqlite3.connect(root / "materials.db") as c:
        c.execute("UPDATE calculations SET status = 'running', output_file = ? WHERE calc_id = ?", (str(away / "a.out"), cid))
    c.close()
    m = manager.EnhancedCrystalQueueManager(d12_dir=str(root), db_path=str(root / "materials.db"), enable_tracking=True,
                                            enable_error_recovery=False, organize_outputs=False)
    digest = hashlib.sha256(b"x\n").hexdigest()

    def seen():
        m.handle_failed_calculation(cid, "FAILED")
        return (m._live_output_file(db.get_calculation(cid)), db.get_calculation(cid)["status"],
                manager._copy_source(db, root / "copy.d12", digest))
    with only(InFolder(root)):
        assert seen() == (None, "running", None)
    assert seen() == (str(away / "a.out"), "failed", str(away / "a.d12"))


def test_a_run_elsewhere_with_the_same_job_id_is_not_compared(tmp_path):
    """Two equal outputs of one job are one run, recorded once. The page does not read the first where it lies elsewhere:
    the second is recorded without the job id."""
    from mace.database.materials import MaterialDatabase
    from mace.database.populate_completed_jobs import _check_job_id
    from mace.utils.recorded_files import InFolder, only
    root, away = tmp_path / "proj", tmp_path / "away"
    for d in (root / "here", away):
        d.mkdir(parents=True)
        (d / "a.out").write_text("x\n")
    db = MaterialDatabase(str(root / "materials.db"))
    db.create_material("m", "MgO", source_type="d12", source_file="a.d12")
    cid = db.create_calculation("m", "SP", input_file=str(away / "a.d12"), work_dir=str(away))
    with sqlite3.connect(root / "materials.db") as c:
        c.execute("UPDATE calculations SET slurm_job_id = '77', output_file = ? WHERE calc_id = ?", (str(away / "a.out"), cid))
    c.close()
    info = {"slurm_job_id": "77", "output_file": str(root / "here" / "a.out"), "work_dir": str(root / "here")}
    assert _check_job_id(db, info) == "copy"
    with only(InFolder(root)):
        assert _check_job_id(db, info) == "drop"


def test_a_studys_ferromagnetic_run_elsewhere_is_no_reference_of_an_extraction(tmp_path, monkeypatch):
    """E - E(FM): an extraction that the page starts reads neither the input nor the study file of an FM run elsewhere."""
    from types import SimpleNamespace
    from mace.database.materials import MaterialDatabase
    from mace.magnetic import study
    from mace.properties import reference
    from mace.properties.defs.magnetic_order import _fm_from_database
    from mace.utils.recorded_files import InFolder
    suite, root = REPO_ROOT / "examples/suite/2-dense-3d/NiO/MAGNETIC/NiO", tmp_path / "proj"
    st = json.loads((suite / study.STUDY_FILE).read_text())
    db = MaterialDatabase(str(_mkdir(root) / "materials.db"))
    db.create_material("NiO", "NiO", source_type="d12", source_file="a.d12")
    for name, there in (("away", tmp_path / "away"), ("here", root)):
        fm = _mkdir(there / "FM")
        shutil.copy(suite / study.STUDY_FILE, there)
        deck = shutil.copy(next((suite / "FM").glob("*.d12")), fm)
        out = Path(deck).with_suffix(".out")
        out.write_text("x\n")
        with sqlite3.connect(root / "materials.db") as c:
            c.execute("DELETE FROM calculations")
        c.close()
        cid = db.create_calculation("NiO", "SP", input_file=str(deck), work_dir=str(fm))
        with sqlite3.connect(root / "materials.db") as c:
            c.execute("UPDATE calculations SET status = 'completed', output_file = ? WHERE calc_id = ?", (str(out), cid))
            c.commit()
            for rule, found in ((None, True), (InFolder(root), name == "here")):
                monkeypatch.setattr(reference, "RULE", rule)
                got = _fm_from_database(SimpleNamespace(material_id="NiO", calc_id="x", calc_type="SP"), c, st, {})
                assert [Path(r.output_file) for r in got] == ([out] if found else []), (name, rule)
        c.close()


def _mkdir(d: Path) -> Path:
    d.mkdir(parents=True, exist_ok=True)
    return d


def test_a_parent_elsewhere_is_not_hashed(tmp_path, monkeypatch):
    """A parent record names its output and digest: from the page a file elsewhere is not read to compare them."""
    from mace.codes import parent_run
    from mace.core import trajectory
    from mace.database.materials import MaterialDatabase
    from mace.utils.recorded_files import InFolder, only
    (tmp_path / "proj").mkdir()
    away, here = tmp_path / "away.out", tmp_path / "proj" / "here.out"
    db = MaterialDatabase(str(tmp_path / "proj" / "materials.db"))
    db.create_material("m", "MgO", source_type="d12", source_file="a.d12")
    read, plain = [], trajectory.sha256_file
    monkeypatch.setattr(trajectory, "sha256_file", lambda p: read.append(Path(p)) or plain(p))
    with sqlite3.connect(tmp_path / "proj" / "materials.db") as c:
        for out in (away, here):
            out.write_text("x\n")
            cid = db.create_calculation("m", "SP", input_file=str(out.with_suffix(".d12")), work_dir=str(out.parent))
            c.execute("UPDATE calculations SET output_file = ? WHERE calc_id = ?", (str(out), cid))
            c.commit()
            rec = {"parent": {"path": str(out), "calc_id": cid, "sha256": hashlib.sha256(b"x\n").hexdigest()}}
            assert parent_run.resolve(rec, tmp_path / "proj", conn=c).calc_id == cid
            assert read.pop() == out and not read
            with only(InFolder(tmp_path / "proj")):
                assert parent_run.resolve(rec, tmp_path / "proj", conn=c).calc_id == cid      # the row stays its parent
            assert read == ([here] if out == here else [])
    c.close()


def test_the_files_table_says_why_a_file_is_not_opened(band):
    root, outside, cid, base = band
    for folder, why in ((outside / "o", "outside the folder MACE has open"), (root / ".hidden", "a hidden folder or file")):
        _row(root, cid, folder / "x.out", "x.BAND.DAT")
        doc = _get(base, "db/x/calc", path="materials.db", calc=cid)[1]
        assert {f["name"]: f["why"] for f in doc["files"] if f["name"].startswith("x.")} == \
            {"x.out": why, "x.BAND.DAT": why}, doc["files"]
    _row(root, cid, root / "gone" / "x.out", "x.BAND.DAT")
    doc = _get(base, "db/x/calc", path="materials.db", calc=cid)[1]
    assert {(f["present"], f["why"]) for f in doc["files"] if f["name"].startswith("x.")} == {(False, "")}, doc["files"]


def test_the_other_views_name_no_hidden_output(band):
    """The Inspector's calculations (``db/material``), the Material page and the Properties of a calculation."""
    root, _outside, cid, base = band
    (root / ".hidden").mkdir()
    (root / ".hidden" / "x.out").write_text(KEY)
    _row(root, cid, root / ".hidden" / "x.out")
    with sqlite3.connect(root / "materials.db") as c:
        mid = c.execute("SELECT material_id FROM calculations WHERE calc_id = ?", (cid,)).fetchone()[0]
    c.close()
    for route in ("db/material", "db/x/material"):
        st, doc = _get(base, route, path="materials.db", id=mid)
        row = next(r for r in doc["calculations"] if r["calc_id"] == cid)
        assert st == 200 and row["output_rel"] is None, row
    st, doc = _get(base, "properties/run", db="materials.db", calc=cid)
    assert st == 200 and (doc["path"], doc["run"]) == ("", "") and "DUMMY" not in json.dumps(doc), doc


def test_a_job_log_is_not_linked_to_a_hidden_output(tmp_path):
    from mace.gui import joblink
    root = tmp_path.resolve() / "root"
    (root / ".hidden").mkdir(parents=True)
    (root / "run").mkdir()
    log = root / "job-4711.o"
    log.write_text("nothing\n")
    with sqlite3.connect(root / "materials.db") as c:
        c.execute("CREATE TABLE calculations (calc_id, calc_type, output_file, work_dir, input_file, slurm_job_id)")
        for job, folder in (("4711", ".hidden"), ("4712", "run")):
            (root / folder / "x.out").write_text("x\n")
            c.execute("INSERT INTO calculations VALUES (?, 'SP', ?, NULL, NULL, ?)",
                      (job, str(root / folder / "x.out"), job))
    c.close()
    assert joblink.link(root, log)["calc"] is None
    other = root / "job-4712.o"
    other.write_text("nothing\n")
    assert joblink.link(root, other)["calc"] == "run/x.out"


# ------------------------------------------------------------------ the occupied bands of a plot from the database
def test_the_bands_of_a_run_that_is_gone_keep_their_gap(tmp_path):
    """hBN's valence top at K lies 75 meV above E_F and graphene's bands meet at K: without the electron count hBN was
    drawn as a metal and graphene as an insulator. The count is the database's own (``band_structure``)."""
    from mace.gui import results
    from mace.plotting import presets
    runs = tmp_path / "runs"
    for name in ("hBN", "graphene"):
        _put(SUITE / "3-slab-2d" / name / "BAND", runs / name)
    env = mace_env(tmp_path, USER="tester", OMP_NUM_THREADS="1")
    env.pop("PYTHONPATH", None)
    db = tmp_path / "materials.db"
    r = subprocess.run([sys.executable, str(REPO_ROOT / "mace_cli"), "--no-banner", "analyze", "--extract-properties",
                        str(runs), "--db-path", str(db), "--register"], cwd=str(tmp_path), env=env,
                       capture_output=True, text=True, timeout=600, stdin=subprocess.DEVNULL)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    files = {n: runs / n / f"{n}_band.BAND.DAT" for n in ("hBN", "graphene")}
    own = {n: results.band_data(f, db="none") for n, f in files.items()}
    shutil.rmtree(runs)
    stored = {}
    for name, metal in (("hBN", False), ("graphene", True)):
        got = stored[name] = results.band_data(files[name], db=str(db))
        assert got["source"] == "database" and got["n_occupied"] == own[name]["n_occupied"] == [4]
        assert presets.is_metallic(got) is presets.is_metallic(own[name]) is metal, name
    # a run without the stored count (an odd number of electrons, an older database): drawn as before, by the old rule
    with sqlite3.connect(db) as c:
        c.execute("DELETE FROM properties WHERE property_name = 'band_structure'")
    c.close()
    os.utime(db)
    for name in files:
        got = results.band_data(files[name], db=str(db))
        assert got["source"] == "database" and got.get("n_occupied") is None, name
        assert {k: v for k, v in got.items() if k != "n_occupied"} == {k: v for k, v in stored[name].items() if k != "n_occupied"}


def test_the_stored_count_is_split_between_the_spins():
    import numpy as np
    from mace.transport import mass
    k = np.linspace(0, 1, 5)[:, None]
    up, down = k * 0.1 + [-3.0, -2.0, -1.0, 4.0], k * 0.1 + [-3.0, 2.0, 3.0, 4.0]
    assert mass.counts_of_bands([up, down], 2) == (3, 1) and mass.counts_of_bands([down, up], 2) == (1, 3)
    assert mass.counts_of_bands([up], 3) == (3,) and mass.counts_of_bands([up, up], 3) == (3, 3)
    metal = np.hstack([k * 5 - 3, k * 5 - 2.5, k * 5 - 2, k * 5 - 1.5])
    assert mass.counts_of_bands([metal, metal + 0.3], 2) is None and mass.counts_of_bands([metal], 2) is None
    assert mass.counts_of_bands([up], 9) is None and mass.counts_of_bands([up], 0) is None


# ------------------------------------------------------------------ recovering a run whose files lie elsewhere
def test_a_recovery_from_the_page_reads_no_file_outside_the_folder(away, monkeypatch):
    """``mace recover`` with the folder MACE GUI has open (the Jobs panel's Recover): a failed run that records a job
    script outside it is left out and said so, its text in no answer; the command itself, without that folder, reads
    the script as before."""
    from mace.gui import recover
    root, outside, cid = away["root"], away["outside"], away["ids"]["dos"]
    d = root / "failed"
    d.mkdir()
    (d / "x.d12").write_text("title\nCRYSTAL\nEND\n")
    (d / "x.out").write_text(" nothing\n")
    (outside / "x.sh").write_text("#!/bin/bash\n#SBATCH --mem=5G\nDUMMYscript\n")
    with sqlite3.connect(root / "materials.db") as c:
        was = c.execute("SELECT status, error_type, output_file, input_file, job_script, work_dir FROM calculations "
                        "WHERE calc_id = ?", (cid,)).fetchone()
        new = ("failed", "memory_error", str(d / "x.out"), str(d / "x.d12"), str(outside / "x.sh"), str(d))
        sql = ("UPDATE calculations SET status = ?, error_type = ?, output_file = ?, input_file = ?, job_script = ?, "
               "work_dir = ? WHERE calc_id = ?")
        c.execute(sql, (*new, cid))

    def ask(env):
        r = subprocess.run([sys.executable, str(REPO_ROOT / "mace_cli"), "recover", "--dir", ".", "--dry-run", "--json"],
                           cwd=str(root), env=env, capture_output=True, text=True, timeout=300, stdin=subprocess.DEVNULL)
        assert r.returncode == 0, r.stderr[-2000:]
        return recover.json_tail(r.stdout)
    try:
        monkeypatch.setattr("mace.gui.submit.login_env", lambda: mace_env(root.parent, USER="tester"))
        env = recover.recover_env(root)
        got = ask(env)
        assert got["entries"] == [] and f"Left out: {cid}:" in got["text"] and "DUMMY" not in json.dumps(got)
        env.pop("MACE_RECORDED_ROOT")
        assert "DUMMYscript" in json.dumps(ask(env))
    finally:
        with sqlite3.connect(root / "materials.db") as c:
            c.execute(sql, (*was, cid))
        c.close()
        shutil.rmtree(d)


# ------------------------------------------------------------------ the rule where a request's work runs elsewhere
def _opened(path):
    """The text of a recorded path when the rule lets it be read."""
    from mace.utils.recorded_files import may_open
    return Path(path).read_text() if may_open(path) else None


def test_a_request_s_task_keeps_the_rule_in_its_thread_its_answer_and_its_worker_process(tmp_path, monkeypatch):
    """A task's thread and a worker process do not take a request's context by themselves (Python 3.12)."""
    from mace.gui import pool, tasks
    from mace.utils import recorded_files
    root = tmp_path / "root"
    root.mkdir()
    (tmp_path / "secret.txt").write_text("DUMMYsecret\n")
    (root / "own.txt").write_text("own\n")
    # a worker process knows the job "test.recorded"
    monkeypatch.setenv("MACE_GUI_TEST_HOOKS", "1")
    p = pool.Pool(lambda: 1, lambda *a: None)
    tm = tasks.TaskManager(lambda m: p)
    try:
        def answers(path):
            inline = tm.submit("x", "inline", "", {}, inline=lambda ctx: _opened(path))
            finish = tm.submit("x", "finish", "", {}, inline=lambda ctx: None, finish=lambda raw: _opened(path))
            worker = tm.submit("x", "worker", "test.recorded", {"path": str(path)})
            for t in (inline, finish, worker):
                assert t.done.wait(60) and t.state == "done", t.log
            again = tm.retry(worker.id)
            assert again.done.wait(60) and again.state == "done", again.log
            return [t.result for t in (inline, finish, worker, again)]
        with recorded_files.only(recorded_files.InFolder(root)):
            assert answers(tmp_path / "secret.txt") == [None] * 4
            assert answers(root / "own.txt") == ["own\n"] * 4
        assert answers(tmp_path / "secret.txt") == ["DUMMYsecret\n"] * 4        # no request: no rule
    finally:
        p.shutdown()


@pytest.fixture
def carbon(away):
    """The served folder with diamond's SP run and, in its database, a "graphite" (diamond's FREQ run as another
    material, lower in energy) that says neither its functional nor its basis set: they are read from its output."""
    root, freq = away["root"], away["ids"]["modes"]
    kept = root.parent / "kept.db"
    copy_database(root / "materials.db", kept)
    _put(SUITE / "2-dense-3d" / "diamond" / "SP", root / "run")
    with sqlite3.connect(root / "materials.db") as c:
        cols = [r[1] for r in c.execute("PRAGMA table_info(materials)") if r[1] != "material_id"]
        c.execute(f"INSERT INTO materials (material_id, {', '.join(cols)}) SELECT 'graphite', {', '.join(cols)} FROM materials "
                  "WHERE material_id = (SELECT material_id FROM calculations WHERE calc_id = ?)", (freq,))
        c.execute("UPDATE calculations SET material_id = 'graphite' WHERE calc_id = ?", (freq,))
        c.execute("DELETE FROM properties WHERE calc_id = ? AND property_name IN "
                  "('dft_functional', 'basis_set', 'primitive_volume', 'primitive_cell_volume')", (freq,))
        c.execute("UPDATE properties SET property_value = property_value - 1 WHERE calc_id = ? AND property_name LIKE "
                  "'%energy%' AND property_unit = 'Hartree'", (freq,))
        # the only reference: the phonon runs of diamond are one too where the run is a material of its own (the page's
        # extraction does not read diamond's files outside the folder, and so does not join the run to it)
        c.execute("DELETE FROM properties WHERE property_name LIKE '%energy%' AND calc_id IN (?, ?)",
                  (away["ids"]["phonon-band"], away["ids"]["phonon-dos"]))
    c.close()
    yield {**away, "freq": freq, "run": root / "run" / "diamond_sp.out"}
    shutil.rmtree(root / "run")
    copy_database(kept, root / "materials.db")


REFERENCE = "DUMMYfirst\nBASISSET\nDUMMYbasis\nENERGY EXPRESSION=DUMMYexpression\n"


def _refer(carbon, folder):
    folder.mkdir(parents=True, exist_ok=True)
    for name in ("y.out", "y.d12"):
        (folder / name).write_text(REFERENCE)
    _row(carbon["root"], carbon["freq"], folder / "y.out")
    with sqlite3.connect(carbon["root"] / "materials.db") as c:
        c.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    c.close()
    os.utime(carbon["root"] / "materials.db")           # the server keeps computed values by the database file's time


def _formation(carbon, folder, files):
    _refer(carbon, folder)
    if not files:
        for name in ("y.out", "y.d12"):
            (folder / name).unlink()
    base = carbon["base"]
    ask = dict(path="run/diamond_sp.out", db="materials.db", wait=60)
    st, doc = _get(base, "properties/compute", **ask)
    while st == 202:                        # still running: asked again, it answers from the finished job's result
        st, doc = _get(base, "properties/compute", **ask)
    assert st == 200, doc
    shutil.rmtree(folder)
    assert "DUMMY" not in json.dumps(doc)
    return next(x for x in doc["derived"] if x["name"] == "formation_energy")


def test_the_values_computed_for_the_page_read_no_refused_reference(carbon):
    """``properties/compute`` runs in a worker process. The reference's output names another functional, so a formation
    energy that read it takes no reference; one that did not is the same whether or not the file is there."""
    root = carbon["root"]
    own = _formation(carbon, root / "ref", True)
    gone = _formation(carbon, root / "ref", False)
    assert own["status"] != gone["status"] == "stored", (own, gone)
    for folder in (carbon["outside"] / "ref", root / ".hidden"):
        there = _formation(carbon, folder, True)
        assert there["status"] == "stored" and there == _formation(carbon, folder, False), there


def test_a_saved_reference_file_of_a_refused_folder_gives_no_energy(carbon):
    """A run's saved reference may be a file (``reference_runs``, an earlier ``--reference``): its energy is taken from
    the open folder only."""
    root, base = carbon["root"], carbon["base"]
    got = {}
    for folder in (root / "ref", carbon["outside"] / "ref", root / ".hidden"):
        _put(SUITE / "2-dense-3d" / "diamond" / "SP", folder)
        out = folder / "diamond_sp.out"
        with sqlite3.connect(root / "materials.db") as c:
            mat = c.execute("SELECT min(material_id) FROM materials WHERE material_id != 'graphite'").fetchone()[0]
            cid = "saved"
            c.execute("INSERT OR REPLACE INTO calculations (calc_id, material_id, calc_type, status, output_file, "
                      "created_at) VALUES (?, ?, 'SP', 'completed', ?, '2026-01-01')", (cid, mat, str(carbon["run"])))
            c.execute("DELETE FROM properties WHERE calc_id = ? AND property_name = 'reference_runs'", (cid,))
            c.execute("INSERT INTO properties (material_id, calc_id, property_category, property_name, "
                      "property_value_text, extracted_at) VALUES (?, ?, 'x', 'reference_runs', ?, '2026-01-01')",
                      (mat, cid, json.dumps({"formation_energy": {"elements": [{"file": str(out)}]}})))
            c.commit()
            c.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        c.close()
        os.utime(root / "materials.db")
        ask = dict(path="run/diamond_sp.out", db="materials.db", wait=60)
        st, doc = _get(base, "properties/compute", **ask)
        while st == 202:
            st, doc = _get(base, "properties/compute", **ask)
        assert st == 200, doc
        shutil.rmtree(folder)
        got[folder.name if folder.parent == root else "outside"] = next(
            x["status"] for x in doc["derived"] if x["name"] == "formation_energy")
    assert got["ref"] == "stored" and "stored" not in (got["outside"], got[".hidden"]), got


def test_an_extraction_from_the_page_reads_no_refused_reference(carbon):
    """The Extract button and a database build run ``mace analyze`` with the open folder (``clirun.folder_env``)."""
    pytest.importorskip("ase", reason="the note on a second structure names its formula with ASE")
    from mace.gui import clirun
    root = carbon["root"]

    def stored(folder, files, env):
        _refer(carbon, folder)
        if not files:
            for name in ("y.out", "y.d12"):
                (folder / name).unlink()
        r = subprocess.run([sys.executable, str(REPO_ROOT / "mace_cli"), "--no-banner", "analyze", "--extract-properties",
                            "--output-file", "run/diamond_sp.out", "--db-path", "materials.db", "--register",
                            "--register-output-only"], cwd=str(root), env=env, capture_output=True, text=True, timeout=300,
                           stdin=subprocess.DEVNULL)
        assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
        shutil.rmtree(folder)
        with sqlite3.connect(root / "materials.db") as c:
            got = c.execute("SELECT p.property_value_text FROM properties p JOIN calculations c USING (calc_id) WHERE "
                            "c.output_file LIKE '%diamond_sp.out' AND p.property_name = 'extraction_provenance'").fetchone()
        c.close()
        return json.loads(got[0])["derived"]["formation_energy"]["status"]
    env = mace_env(root.parent, USER="tester")
    env.pop("PYTHONPATH", None)
    page = clirun.folder_env(root, env)
    assert stored(root / "ref", True, page) != stored(root / "ref", False, page) == "stored"
    assert stored(carbon["outside"] / "ref", True, page) == stored(root / ".hidden", True, page) == "stored"
    assert stored(carbon["outside"] / "ref", True, env) != "stored"         # the command line reads any path


@pytest.mark.parametrize("spelled", ["resolved", "through the link", "relative"])
def test_an_ordinary_recovery_from_the_page_leaves_no_run_out(away, tmp_path, spelled):
    """The open folder is reached through a link (/home/x to /mnt/home/x), its failed run recorded by either spelling
    or relative to it: the page's recovery plans it, word for word as the command does."""
    from mace.gui import clirun, recover
    real, link = tmp_path / "mnt" / "root", tmp_path / "home"
    d = real / "failed"
    d.mkdir(parents=True)
    link.symlink_to(tmp_path / "mnt")
    copy_database(away["root"] / "materials.db", real / "materials.db")
    for name, text in (("x.d12", "title\nCRYSTAL\nEND\n"), ("x.out", " nothing\n"), ("x.sh", "#!/bin/bash\n#SBATCH --mem=5G\n")):
        (d / name).write_text(text)
    at = {"resolved": d, "through the link": link / "root" / "failed", "relative": Path("failed")}[spelled]
    cid = away["ids"]["dos"]
    with sqlite3.connect(real / "materials.db") as c:
        c.execute("UPDATE calculations SET status = 'failed', error_type = 'memory_error', output_file = ?, input_file = ?, "
                  "job_script = ?, work_dir = ? WHERE calc_id = ?", (*(str(at / f"x{e}") for e in (".out", ".d12", ".sh")),
                                                                     str(at), cid))
    c.close()
    env = mace_env(tmp_path, USER="tester")
    env.pop("PYTHONPATH", None)

    def ask(env, cwd):
        r = subprocess.run([sys.executable, str(REPO_ROOT / "mace_cli"), "recover", "--dir", ".", "--dry-run", "--json"],
                           cwd=str(cwd), env=env, capture_output=True, text=True, timeout=300, stdin=subprocess.DEVNULL)
        assert r.returncode == 0, r.stderr[-2000:]
        return recover.json_tail(r.stdout)
    for cwd in (real, link / "root"):                       # the server's folder, and a workflow step's as given
        got = ask(clirun.folder_env(real, env), cwd)
        assert [e["calc_id"] for e in got["entries"]] == [cid] and "Left out" not in got["text"], got["text"]
        plain = ask(env, cwd)
        assert re.sub(r"_recovery_\d+_\d+", "", got["text"]) == re.sub(r"_recovery_\d+_\d+", "", plain["text"])
