"""Machine-learned pre-screen rows and the readers that mean a calculation run (BUILDER §7 option R, its row filter):
``mace.core.screen_rows`` and every reader that counts, groups, limits or decides from the calculations of a
materials.db (the status report, the database statistics, the next workflow step, the reference energies, the
queue manager's automatic submission, the workflow engine, the cluster totals and history, the database build).

Independent sources (V2):
- database A: the example suite built into a materials.db through mace_cli, as Update from Folder builds it
  (``test_bld_screen.suite_db``), plus two materials without runs; it never held a pre-screen row, so it is the
  oracle: every reader gives on B what it gives on A, whatever the filter is;
- database B: a byte copy of A plus pre-screen rows written through the calls ``mace.builder.screen.on_finish``
  makes (``create_calculation``, ``store_run_columns(code="mlip", method)``, ``update_calculation_status`` with the
  run's index.jsonl, the screening keys, one ``transaction()``), on one material of each periodicity (3D, 2D, 1D,
  0D: the suite's dimensionality column) for the steps OPT and SP, each run in its own screen folder;
- the SQL form of the test against ``mace.core.run.code_of`` row by row (T1), the reader the contract names;
- the 1.1.6 crash of the OPT2 deck lookup: a stored OPT run without an input deck (an output-only registration),
  read as ``Path(None)``.

Readers that list every run (the Database explorer's Calculations view, a material's page) keep the pre-screens and
show their code; they are not here.
"""
import contextlib
import io
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from test_bld_screen import CLI, _env, suite_db  # noqa: F401  (suite_db: the module fixture of the example suite)

REPO_ROOT = Path(__file__).resolve().parents[1]
DIMS = ("CRYSTAL", "SLAB", "POLYMER", "MOLECULE")          # 3D, 2D, 1D, 0D (materials.dimensionality)
NO_RUNS, SCREEN_ONLY = "norunmat", "screenonlymat"        # materials of A without a run
JOB_ID = "4242001"                                         # a SLURM job id given to one CRYSTAL run of A
MODEL = "stub-lj"
SCREEN_KEYS = ("mlip_energy_per_atom", "mlip_rank", "mlip_volume_change", "mlip_max_force", "screen_deduped_as")
#: the line a total that leaves the pre-screens out shows
SCREEN_LINE = "MLIP pre-screens (not counted above): {n}"


def without_screen_line(text):
    return re.sub(r"(?m)^.*" + re.escape(SCREEN_LINE.split(":")[0]) + r": \d+\n", "", text)


# --- databases A and B -------------------------------------------------------------------------------------------

def _mdb(db):
    from mace.database.materials import MaterialDatabase
    return MaterialDatabase(str(db), ase_db_path=str(Path(db).parent / "structures.db"))


def _rows(db, sql, args=()):
    with sqlite3.connect(str(db)) as conn:
        return conn.execute(sql, args).fetchall()


def copy_folder(src, dst):
    """A byte copy of the folder ``src`` and its materials.db (its write-ahead log checkpointed into the file)."""
    with sqlite3.connect(str(src / "materials.db")) as conn:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    shutil.copytree(src, dst, symlinks=True, ignore=shutil.ignore_patterns("*.db-wal", "*.db-shm"))
    return dst


def make_oracle(suite, root):
    """``root``: a copy of the example suite's folder ``suite`` with database A: the suite's runs, one of them given
    a SLURM job id, and two materials without runs."""
    copy_folder(suite, root)
    db = root / "materials.db"
    mdb = _mdb(db)
    for mid in (NO_RUNS, SCREEN_ONLY):
        mdb.create_material(mid, "C2", 227, dimensionality="CRYSTAL", source_type="test")
    by_dim = picks(db)
    first = _rows(db, "SELECT calc_id FROM calculations WHERE material_id = ? ORDER BY created_at, calc_id LIMIT 1",
                  (by_dim["CRYSTAL"],))[0][0]
    with sqlite3.connect(str(db)) as conn:
        conn.execute("UPDATE calculations SET slurm_job_id = ? WHERE calc_id = ?", (JOB_ID, first))
    return root


@pytest.fixture(scope="module")
def oracle(suite_db, tmp_path_factory):  # noqa: F811
    return make_oracle(suite_db.parent, tmp_path_factory.mktemp("screen_rows_a") / "A")


def picks(db):
    """{dimensionality: the suite material of that periodicity with the most runs (the full entry)}."""
    out = {}
    for dim in DIMS:
        got = _rows(db, "SELECT m.material_id, COUNT(c.calc_id) AS n FROM materials m JOIN calculations c "
                        "ON c.material_id = m.material_id WHERE m.dimensionality = ? GROUP BY m.material_id "
                        "ORDER BY n DESC, m.material_id LIMIT 1", (dim,))
        assert got, f"the example suite has no {dim} material with runs"
        out[dim] = got[0][0]
    return out


def add_screens(root):
    """Pre-screen rows as ``screen.on_finish`` writes them: OPT and SP on one material of each periodicity, and an
    OPT on the material without runs; each run in its own screen folder with its index.jsonl. Returns
    [(calc_id, material_id, step, folder)]."""
    from mace.core.identity import canonical_json
    db = root / "materials.db"
    mdb = _mdb(db)
    method = {"model": MODEL, "label": "Stub LJ (tests)", "tier": 1, "reference": "StubSet (made up for the tests)",
              "descriptor": {"name": MODEL, "family": "mlip"}, "fingerprint": "f" * 16}
    targets = [(mid, step) for mid in picks(db).values() for step in ("OPT", "SP")] + [(SCREEN_ONLY, "OPT")]
    made = []
    with mdb.transaction():
        for k, (mid, step) in enumerate(targets):
            folder = root / f"screen-{k:02d}{step.lower()}"
            folder.mkdir()
            index = folder / "index.jsonl"
            index.write_text(json.dumps({"token": mid, "status": "screened", "survived": True}) + "\n")
            settings = {"screen_run": folder.name, "rank": 1, "tier": method["tier"],
                        "reference": method["reference"], "screen_token": mid}
            cid = mdb.create_calculation(mid, calc_type=step, work_dir=str(folder), settings=settings)
            mdb.store_run_columns(cid, code="mlip", method_json=canonical_json(method["descriptor"]),
                                  method_fingerprint=method["fingerprint"])
            mdb.update_calculation_status(cid, "completed", output_file=str(index))
            for n, name in enumerate(SCREEN_KEYS):
                value = "kept" if name == "screen_deduped_as" else -1.5 - n
                mdb.store_material_property(mid, name, value, property_category="computational", calc_id=cid,
                                            extractor_script="mace.builder.screen")
            made.append((cid, mid, step, folder))
    return made


@pytest.fixture
def pair(oracle, tmp_path):
    """(A, B, the screen rows of B): two copies of A's folder, B with the pre-screen rows."""
    a, b = tmp_path / "A", tmp_path / "B"
    copy_folder(oracle, a)
    copy_folder(oracle, b)
    return a, b, add_screens(b)


def norm(value, *roots):
    """JSON text of ``value`` with each folder written as <ROOT> (A and B are two folders)."""
    text = json.dumps(value, sort_keys=True, default=str)
    for r in roots:
        for form in sorted({str(r), os.path.realpath(str(r))}, key=len, reverse=True):
            text = text.replace(form, "<ROOT>")
    return text


def _out(fn, *args, **kw):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        fn(*args, **kw)
    return buf.getvalue()


def materials_of(root):
    return [r[0] for r in _rows(root / "materials.db", "SELECT material_id FROM materials ORDER BY material_id")]


# --- the readers, each called on one folder (database A or B) ------------------------------------------------------

def r_status_report(root):
    from mace.database.utils import database_status_report as R
    return without_screen_line(_out(R.analyze_database, str(root / "materials.db")))


def r_create_fresh_summary(root):
    """The calculation lines of the fresh-database summary (the pre-screens' properties are stored values)."""
    from mace.database.utils.create_fresh_database import WorkflowDatabaseCreator
    me = object.__new__(WorkflowDatabaseCreator)
    me.db = _mdb(root / "materials.db")
    me.stats = {k: 0 for k in ("materials_created", "calculations_created", "properties_extracted",
                               "input_settings_extracted", "files_processed")}
    text = _out(me._print_final_statistics)
    types = text[text.index("Calculation Types:"):].split("\n\n")[0]
    return [x for x in text.splitlines() if "Calculations in database" in x] + [types]


def r_reference_candidates(root):
    from mace.properties import reference
    out = {}
    with sqlite3.connect(str(root / "materials.db")) as conn:
        asks = [("default", {}), ("limit=1", {"limit": 1})]
        asks += [(f"material {m}", {"material_id": m}) for m in materials_of(root)]
        asks += [(f"material {m}, limit=1", {"material_id": m, "limit": 1}) for m in materials_of(root)]
        asks += [(f"dims {d}", {"dims": [d]}) for d in DIMS]
        for name, kw in asks:
            out[name] = [(p.calc_id, p.material_id, p.calc_type) for p in reference.candidates(conn, **kw)]
    return out


def r_registry_db_runs(root):
    from mace.properties import registry
    out = {}
    with sqlite3.connect(str(root / "materials.db")) as conn:
        out["default"] = [(r.calc_id, r.material_id, r.calc_type) for r in registry.db_runs(conn)]
        out["any status"] = [r.calc_id for r in registry.db_runs(conn, status=None, limit=5000)]
        for m in materials_of(root):
            out[m] = [r.calc_id for r in registry.db_runs(conn, material_id=m, status=None, limit=1)]
    return out


def r_totals_db_rows(root):
    from mace.cluster import totals
    got = totals._db_rows(root / "materials.db", JOB_ID)
    assert got is not None
    return {"me": {k: got["me"][k] for k in ("calc_id", "material_id", "calc_type", "status")}, "rows": got["rows"]}


def r_history_records(root):
    from mace.cluster import history
    return sorted(history._db_records(root / "materials.db"), key=lambda r: r["calc_id"])


def r_gallery_run_index(root):
    from mace.plotting import gallery
    with sqlite3.connect(str(root / "materials.db")) as conn:
        return sorted((list(k), v) for k, v in gallery._run_index(conn, root / "materials.db").items())


def r_molecule_box_outputs(root):
    from mace.properties import molecule_box
    out = {}
    with sqlite3.connect(str(root / "materials.db")) as conn:
        for m in materials_of(root):
            first = conn.execute("SELECT calc_id FROM calculations WHERE material_id = ? AND ifnull(work_dir, '') NOT "
                                 "LIKE '%screen-%' ORDER BY created_at, calc_id LIMIT 1", (m,)).fetchone()   # A's
            out[m] = [molecule_box.outputs_of(conn, None, m),
                      molecule_box.outputs_of(conn, first[0], m) if first else None]
    return out


def r_populate_structure_key(root):
    from mace.database import populate_completed_jobs as P
    mdb = _mdb(root / "materials.db")
    return {m: P._material_structure(mdb, m, {}) for m in materials_of(root)}


def r_db_build_calc_for_output(root):
    """An output file placed in each pre-screen folder (made in A too): no calculation is its run."""
    from mace.utils import db_build
    out = {}
    with sqlite3.connect(str(root / "materials.db")) as conn:
        for k in range(9):
            for step in ("opt", "sp"):
                folder = root / f"screen-{k:02d}{step}"
                folder.mkdir(exist_ok=True)
                probe = folder / "probe.out"
                probe.write_text("x\n")
                out[folder.name] = db_build.calc_for_output(conn, probe, base=root)
    return out


def r_database_stats(root):
    stats = _mdb(root / "materials.db").get_database_stats()
    stats.pop("db_size_mb")
    stats.pop("screen_runs", None)          # its own line where a total leaves the pre-screens out
    return stats


def r_missing_data(root):
    from mace.database.analysis.missing_data import MissingDataAnalyzer
    got = MissingDataAnalyzer(_mdb(root / "materials.db")).analyze_missing_data()
    # what is expected, missing and suggested per material (a pre-screen's stored values are its own rows)
    return {m: {k: v for k, v in a.items() if k != "existing_properties"} for m, a in got["missing_by_material"].items()}


def r_workflow_progress(root):
    from mace.database.analysis.workflow_progress import WorkflowProgress
    wp = WorkflowProgress(_mdb(root / "materials.db"))
    return {m: wp._track_material_progress(m, ["OPT", "SP", "BAND", "DOSS", "FREQ"]) for m in materials_of(root)}


def r_monitor_details(root):
    from mace.queue.monitor import MaterialMonitor
    mon = object.__new__(MaterialMonitor)
    mon.db = _mdb(root / "materials.db")
    mon.error_detector = None
    mon.get_system_status = lambda: {}
    mon._generate_recommendations = lambda report: []
    with contextlib.redirect_stdout(io.StringIO()):
        return mon.generate_detailed_report()["material_details"]


def r_recovery_statistics(root):
    from mace.recovery.recovery import ErrorRecoveryEngine
    me = object.__new__(ErrorRecoveryEngine)
    me.db = _mdb(root / "materials.db")
    return me.get_recovery_statistics()


def r_populate_summary(root):
    """``python -m mace.database.populate_completed_jobs``'s "Database now contains" lines (its scan finds one
    output of the suite, which is recorded already)."""
    from mace.database import populate_completed_jobs as P
    scan = next(p for p in sorted(root.rglob("*.out")) if "screen-" not in str(p)).parent
    argv = sys.argv
    sys.argv = ["populate_completed_jobs", str(scan), "--db", str(root / "materials.db")]
    try:
        text = _out(P.main)
    finally:
        sys.argv = argv
    return text[text.index("Database now contains"):] if "Database now contains" in text else text


def r_file_manager_record(root):
    """The file record of an OPT output the file manager organizes for each screened material: it goes to the
    material's newest CRYSTAL OPT run."""
    from mace.utils.file_manager import CrystalFileManager
    fm = CrystalFileManager(base_dir=str(root / "organized"), db_path=str(root / "materials.db"))
    out = {}
    for dim, m in sorted(picks(root / "materials.db").items()):
        src = root / f"probe_{dim.lower()}.out"
        src.write_text("x\n")
        with contextlib.redirect_stdout(io.StringIO()):
            fm.organize_calculation_files(m, "OPT", [src])
        out[m] = _rows(root / "materials.db", "SELECT calc_id FROM files WHERE file_name = ?",
                       (f"{m}_opt.out",))
    return out


def r_calculation_summary(root):
    mdb = _mdb(root / "materials.db")
    return {"all": mdb.get_material_calculation_summary(),
            **{m: mdb.get_material_calculation_summary(m) for m in materials_of(root)}}


def r_next_step(root):
    mdb = _mdb(root / "materials.db")
    return {m: mdb.get_next_calculation_in_workflow(m) for m in materials_of(root)}


def r_auto_submit(root):
    """``process_new_d12_files``: a deck for each material (one without runs, one with pre-screens only, the
    suite's); the ones it submits."""
    from mace.queue.manager import EnhancedCrystalQueueManager
    decks = root / "decks"
    decks.mkdir(exist_ok=True)
    for m in materials_of(root):
        (decks / f"{m}.d12").write_text("x\n")
    sent = []
    me = SimpleNamespace(d12_dir=decks, max_submit_per_callback=1000, enable_tracking=True,
                         db=_mdb(root / "materials.db"), max_jobs=1000, reserve_slots=0, _queued_job_count=lambda: 0,
                         submit_calculation=lambda f: sent.append(Path(f).name) or "c1")
    with contextlib.redirect_stdout(io.StringIO()):
        EnhancedCrystalQueueManager.process_new_d12_files(me)
    return sorted(sent)


def _engine(root):
    from mace.workflow.engine import WorkflowEngine
    with contextlib.redirect_stdout(io.StringIO()):
        return WorkflowEngine(str(root / "materials.db"), str(root), auto_submit=False)


def r_engine_status(root):
    eng = _engine(root)
    return {m: eng.get_workflow_status(m) for m in materials_of(root)}


def r_engine_process(root):
    """``process_completed_calculations`` with the step it starts recorded: (material, calc_id) per call."""
    eng = _engine(root)
    calls = []
    eng.execute_workflow_step = lambda mid, cid: calls.append((mid, cid)) or []
    eng._sweep_tau_groups = lambda only=None: 0
    with contextlib.redirect_stdout(io.StringIO()):
        n = eng.process_completed_calculations()
    return {"calls": calls, "new_steps": n}


READERS = {k[2:]: v for k, v in sorted(globals().items()) if k.startswith("r_")}


@pytest.fixture
def clean_env(monkeypatch, tmp_path):
    for k in ("MACE_WORKFLOW_ID", "MACE_CONTEXT_DIR", "MACE_ISOLATION_MODE", "SLURM_JOB_ID"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setenv("MACE_FOLDER_SETTINGS", "none")
    monkeypatch.chdir(tmp_path)


# --- T1: the one test of a pre-screen row ----------------------------------------------------------------------------

CODES = (None, "", "crystal", "qe", "lammps", "mlip", "MLIP")


def test_t1_row_and_sql_forms_agree():
    from mace.core import screen_rows as S
    from mace.core.run import code_of
    assert S.SCREEN_CODE == "mlip"
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.execute("CREATE TABLE calculations (calc_id TEXT, code TEXT)")
    conn.executemany("INSERT INTO calculations VALUES (?, ?)", [(f"c{k}", c) for k, c in enumerate(CODES)])
    rows = conn.execute("SELECT * FROM calculations ORDER BY calc_id").fetchall()
    by_rows = [r["calc_id"] for r in rows if code_of(r) != "mlip"]           # the contract's reader, row by row
    assert [r["calc_id"] for r in rows if not S.is_screen(r)] == by_rows
    assert [r["calc_id"] for r in S.runs(rows)] == by_rows
    assert [r["calc_id"] for r in S.runs([dict(r) for r in rows])] == by_rows
    assert by_rows == ["c0", "c1", "c2", "c3", "c4", "c6"]
    assert S.screen_count(conn) == 1
    sql = S.runs_sql(conn)
    assert S.SCREEN_CODE in sql
    got = [r[0] for r in conn.execute(f"SELECT calc_id FROM calculations WHERE {sql} ORDER BY calc_id")]
    assert got == by_rows
    alias = S.runs_sql(conn, "c.")
    got = [r[0] for r in conn.execute(f"SELECT c.calc_id FROM calculations c WHERE {alias} ORDER BY c.calc_id")]
    assert got == by_rows
    old = sqlite3.connect(":memory:")
    old.execute("CREATE TABLE calculations (calc_id TEXT, status TEXT)")
    assert S.runs_sql(old) == S.runs_sql(old, "c.") == "1"
    assert S.screen_count(old) == 0
    assert S.is_screen({"code": "mlip"}) and not S.is_screen({}) and not S.is_screen(None)


def test_t1_runs_keeps_the_order():
    from mace.core import screen_rows as S
    rows = [{"calc_id": str(k), "code": c} for k, c in enumerate(("mlip", "crystal", None, "mlip", "qe", ""))]
    assert [r["calc_id"] for r in S.runs(rows)] == ["1", "2", "4", "5"]
    assert S.runs(reversed(rows)) == [rows[5], rows[4], rows[2], rows[1]]


# --- T2: every reader gives on B (A plus pre-screens) what it gives on A ------------------------------------------

@pytest.mark.parametrize("reader", sorted(READERS))
def test_t2_reader_leaves_out_the_screen_rows(pair, clean_env, reader):
    a, b, made = pair
    assert len(made) == 9 and {m for _, m, _, _ in made} >= set(picks(b / "materials.db").values())
    assert norm(READERS[reader](b), b) == norm(READERS[reader](a), a)


def test_t2_engine_never_stamps_a_screen_row(pair, clean_env):
    a, b, made = pair
    before = {cid: _rows(b / "materials.db", "SELECT settings_json FROM calculations WHERE calc_id = ?", (cid,))
              for cid, _, _, _ in made}
    got = r_engine_process(b)
    assert not {cid for _, cid in got["calls"]} & {cid for cid, _, _, _ in made}
    for cid, _, _, _ in made:
        now = _rows(b / "materials.db", "SELECT settings_json FROM calculations WHERE calc_id = ?", (cid,))
        assert now == before[cid] and "workflow_processed" not in now[0][0]


def test_t2_material_id_from_a_deck_name(pair, clean_env):
    """``get_material_id_from_any_file`` reads every row's deck; a pre-screen (no deck) is neither a TypeError nor
    a match."""
    a, b, made = pair
    for name in ("newmaterial_opt.d12", f"{made[0][1]}.d12"):
        assert _engine(b).get_material_id_from_any_file(b / "x" / name) == \
            _engine(a).get_material_id_from_any_file(a / "x" / name)


def test_t2_on_finish_survivors_are_new_materials(oracle, clean_env, tmp_path, stub):
    """A real ``screen.on_finish`` (the stub model): its survivors are new materials. The material counts grow by
    exactly them; every calculation reader gives what it gives on A."""
    from test_bld_screen import _file, _job, _mlip, _reg
    from mace.builder import screen as S
    pytest.importorskip("ase")
    a, b = tmp_path / "A", tmp_path / "B"
    copy_folder(oracle, a)
    copy_folder(oracle, b)
    job = _job(tmp_path, 3)
    reg = _reg()
    dd = reg.run(reg.get("screen.dedupe"), values={"dedupe.job": _file(job / "job.json")})
    built = _mlip(reg, dd.report["index"])
    out = S.on_finish({"report": built.report}, built.info["record"], db=str(b / "materials.db"), lock=None)
    new = sorted({s["material_id"] for s in out["saved"]})
    assert len(new) == len(out["saved"]) == 3 and not set(new) & set(materials_of(a))
    # the material counts: the new materials and nothing else
    stats_a, stats_b = r_database_stats(a), r_database_stats(b)
    assert stats_b.pop("total_materials") == stats_a.pop("total_materials") + len(new)
    assert stats_b == stats_a
    assert f"Total materials: {len(materials_of(a)) + len(new)}" in r_status_report(b)
    # the calculation readers: what they give on A
    for reader in ("totals_db_rows", "history_records", "gallery_run_index", "recovery_statistics",
                   "engine_process", "file_manager_record"):
        assert norm(READERS[reader](b), b) == norm(READERS[reader](a), a), reader
    for reader, keys in (("registry_db_runs", ("default", "any status")), ("reference_candidates", ("default",)),
                         ("calculation_summary", ("all",))):
        got, want = READERS[reader](b), READERS[reader](a)
        assert [norm(got[k], b) for k in keys] == [norm(want[k], a) for k in keys], reader
    # the per-material readers: A's materials as on A; the new materials have no run
    for reader in ("next_step", "engine_status", "workflow_progress"):
        got, want = READERS[reader](b), READERS[reader](a)
        assert norm({k: v for k, v in got.items() if k not in new}, b) == norm(want, a), reader
    assert {m: v for m, v in r_next_step(b).items() if m in new} == {m: "OPT" for m in new}
    assert sorted(set(r_auto_submit(b)) - set(r_auto_submit(a))) == sorted(f"{m}.d12" for m in new)


# --- T3: the CLI, through mace_cli ------------------------------------------------------------------------------------

def _mace(root, *args):
    p = subprocess.run([sys.executable, str(CLI), "--no-banner", *args], cwd=str(root), env=_env(root),
                       capture_output=True, text=True, timeout=900)
    return p.returncode, without_screen_line(re.sub(r"\d+(\.\d+)? ?MB", "<size>", json.loads(norm(p.stdout, root))))


def _split_recent(text):
    """(the status text without its Recent Activity section, that section: the indented lines after its title)."""
    if "Recent Activity:" not in text:
        return text, ""
    head, _, tail = text.partition("Recent Activity:")
    lines = tail.split("\n")
    recent = []
    for k, line in enumerate(lines[1:], 1):
        if not re.match(r"(\[i\])?  ", line):
            return head + "\n".join(lines[k:]), "\n".join(recent)
        recent.append(line)
    return head, "\n".join(recent)


CLI_CASES = {
    "database stats": ("database", "--action", "stats"),
    "database missing": ("database", "--action", "missing"),
    "status": ("status",),
    "status detailed": ("status", "--detailed"),
}


@pytest.mark.parametrize("case", sorted(CLI_CASES))
def test_t3_cli(pair, case):
    a, b, _ = pair
    ra, ta = _mace(a, *CLI_CASES[case])
    rb, tb = _mace(b, *CLI_CASES[case])
    assert ra == rb == 0, ta + tb
    if case.startswith("status"):
        ta, tb = _split_recent(ta)[0], _split_recent(tb)[0]
    assert tb == ta


@pytest.mark.parametrize("case", ["status", "status detailed"])
def test_t3_cli_status_recent_activity(pair, case):
    a, b, _ = pair
    ta, tb = _mace(a, *CLI_CASES[case])[1], _mace(b, *CLI_CASES[case])[1]
    assert _split_recent(ta)[1]
    assert _split_recent(tb)[1] == _split_recent(ta)[1]


def test_t3_status_report_script(pair):
    a, b, _ = pair
    script = REPO_ROOT / "mace" / "database" / "utils" / "database_status_report.py"

    def run(root):
        p = subprocess.run([sys.executable, str(script), "--db-path", str(root / "materials.db")], cwd=str(root),
                           env=_env(root, PYTHONPATH=str(REPO_ROOT)), capture_output=True, text=True, timeout=600)
        assert p.returncode == 0, p.stdout + p.stderr
        return norm(without_screen_line(p.stdout), root)
    assert run(b) == run(a)


def test_t3_cluster_estimate_history(pair):
    a, b, _ = pair
    deck = next(p for p in sorted(a.rglob("*.d12")))
    rel = deck.relative_to(a)

    def run(root):
        shutil.copyfile(root / rel, root / "probe.d12")
        p = subprocess.run([sys.executable, str(CLI), "--no-banner", "cluster", "estimate", str(root / "probe.d12"),
                            "--history", str(root), "--json"], cwd=str(root), env=_env(root), capture_output=True,
                           text=True, timeout=600)
        return p.returncode, norm(p.stdout, root)
    got, want = run(b), run(a)
    assert got == want
    assert want[0] == 0 and json.loads(json.loads(want[1]))["history"]["records"] > 0, want


def test_t3_totals_name_the_screens_they_leave_out(pair):
    """Where a total leaves the pre-screens out, one line names them, only when there are any."""
    a, b, made = pair
    line = SCREEN_LINE.format(n=len(made))
    assert _mdb(b / "materials.db").get_database_stats()["screen_runs"] == len(made)
    assert "screen_runs" not in _mdb(a / "materials.db").get_database_stats()
    for args in (("database", "--action", "stats"), ("status",), ("status", "--detailed")):
        pa = subprocess.run([sys.executable, str(CLI), "--no-banner", *args], cwd=str(a), env=_env(a),
                            capture_output=True, text=True, timeout=900)
        pb = subprocess.run([sys.executable, str(CLI), "--no-banner", *args], cwd=str(b), env=_env(b),
                            capture_output=True, text=True, timeout=900)
        assert line in pb.stdout and SCREEN_LINE.split(":")[0] not in pa.stdout, args
        total = "Total Calculations:" if args[0] == "database" else "Calculations:"
        lines = pb.stdout.splitlines()
        k = next(i for i, x in enumerate(lines) if total in x)
        assert line in lines[k + 1], lines[k:k + 2]                    # right after the total it is not part of
    from mace.database.utils import database_status_report as R
    text = _out(R.analyze_database, str(b / "materials.db"))
    assert f"   {line}\n" in text and "Total calculations:" in text.split("   " + line)[0].splitlines()[-1]
    assert SCREEN_LINE.split(":")[0] not in _out(R.analyze_database, str(a / "materials.db"))


# --- T4: MCP, in process ----------------------------------------------------------------------------------------------

def _mcp(root, name, args):
    from mace.mcp_server.tools import results
    ctx = SimpleNamespace(root=root, path=lambda p, kind=None: root / p, show=lambda p: str(Path(p).relative_to(root)))
    return getattr(results, name)(ctx, args)


def test_t4_mcp_db_tools(pair):
    a, b, made = pair
    sa, sb = _mcp(a, "db_summary", {"db": "materials.db"}), _mcp(b, "db_summary", {"db": "materials.db"})
    # the Calculations view's type and status lists name the pre-screens' own (only when there are any)
    assert sb.pop("screen_calc_types") == {"OPT": 5, "SP": 4} and sb.pop("screen_calc_status") == {"completed": 9}
    # the MLIP pre-screens the totals leave out, named
    assert sb.pop("screen_runs") == len(made) and "screen_runs" not in sa
    assert "screen_calc_types" not in sa and "screen_calc_status" not in sa
    # the pre-screens' stored values are property values: five screening keys per pre-screen row
    for k in ("n_properties", "n_values"):
        assert sb.pop(k) == sa.pop(k) + len(SCREEN_KEYS) * len(made), k
    assert set(sb.pop("property_names")) == set(sa.pop("property_names")) | set(SCREEN_KEYS)
    # the code and method lists name every run's (the filters find the pre-screens by them)
    # in the product's order (mace/gui/db.py stats: the default code first, then by name)
    from mace import codes
    want = sa.pop("codes") + [{"name": "mlip", "label": codes.entry("mlip").display_name}]
    default = codes.code_or_default(None)
    assert sb.pop("codes") == sorted(want, key=lambda c: (c["name"] != default, c["name"]))
    assert sorted(sb.pop("methods")) == sorted(sa.pop("methods") + [MODEL])
    assert norm(sb, b) == norm(sa, a)
    for args in ({"calc_type": "OPT"}, {"calc_status": "completed"}, {"calc_type": "SP", "calc_status": "completed"}):
        pa, pb = _mcp(a, "db_search", {"db": "materials.db", **args}), _mcp(b, "db_search", {"db": "materials.db", **args})
        # each material's runs (a screened material's record and codes change with its pre-screens' rows)
        counts = lambda p: [(r["material_id"], r["n_calcs"], r["n_completed"], r["runs"], r["finished_at"])  # noqa: E731
                            for r in p["rows"]]
        assert pb["total"] == pa["total"] and counts(pb) == counts(pa) and counts(pa), args
    m = _mcp(b, "db_material", {"db": "materials.db", "material_id": made[0][1]})
    assert {c["calc_id"] for c in m["calculations"]} >= {cid for cid, mid, _, _ in made if mid == made[0][1]}


# --- T13: a material's Key results and primary method (the Material page, the Band gap column, --summary) ---------

def test_t13_key_results_on_b_are_a(pair):
    """A pre-screen never becomes the primary method and never demotes a DFT value: every material's Key results
    on B are A's (A: B3LYP-D3BJ for diamond, its suite deck; HSESOL3C for the others)."""
    from mace.properties import rows as R
    a, b, made = pair
    with sqlite3.connect(str(a / "materials.db")) as ca, sqlite3.connect(str(b / "materials.db")) as cb:
        for mid in materials_of(a):
            ka, kb = R.key_results(ca, mid), R.key_results(cb, mid)
            assert kb == ka, (mid, kb["method"], ka["method"])
            assert R.primary_method(R.calculations(cb, mid)) == R.primary_method(R.calculations(ca, mid)), mid
        assert R.key_results(ca, "diamond")["method"] == "B3LYP-D3BJ"
        assert R.key_results(cb, SCREEN_ONLY) == {"material_id": SCREEN_ONLY, "method": None, "rows": []}


def test_t13_cli_summary_on_b_is_a(pair):
    a, b, made = pair
    for mid in sorted({m for _c, m, _s, _f in made} - {SCREEN_ONLY}):
        args = ("database", "--action", "calculations", "--material-id", mid, "--summary")
        (ra, ta), (rb, tb) = _mace(a, *args), _mace(b, *args)
        assert ra == rb == 0 and tb == ta, (mid, ta, tb)
        assert ("Key results (B3LYP-D3BJ)" in ta) == (mid == "diamond"), ta
        assert json.loads(_mace(b, *args, "--json")[1]) == json.loads(_mace(a, *args, "--json")[1]), mid


# --- T6: a database written before 1.1.7 (no code column), read-only -------------------------------------------------

OLD_READERS = ("reference_candidates", "registry_db_runs", "totals_db_rows", "history_records", "gallery_run_index",
               "molecule_box_outputs", "db_build_calc_for_output")


def _old(root):
    """``root``'s database without the 1.1.7 code column, read-only."""
    db = root / "materials.db"
    with sqlite3.connect(str(db)) as conn:
        for (name,) in conn.execute("SELECT name FROM sqlite_master WHERE type = 'index' AND tbl_name = "
                                    "'calculations' AND sql LIKE '%code%'").fetchall():
            conn.execute(f"DROP INDEX {name}")
        conn.execute("ALTER TABLE calculations DROP COLUMN code")
    assert "code" not in {r[1] for r in _rows(db, "PRAGMA table_info(calculations)")}
    db.chmod(0o444)


@pytest.mark.parametrize("reader", OLD_READERS)
def test_t6_old_database_counts_every_row(pair, clean_env, reader):
    a, _, _ = pair
    want = norm(READERS[reader](a), a)
    _old(a)
    try:
        assert norm(READERS[reader](a), a) == want
    finally:
        (a / "materials.db").chmod(0o644)


# --- T7: the OPT2 step's original deck -------------------------------------------------------------------------------

def test_t7_opt2_deck_lookup(tmp_path, clean_env):
    root = tmp_path / "wf"
    root.mkdir()
    mdb = _mdb(root / "materials.db")
    mdb.create_material("dia", "C2", 227, dimensionality="CRYSTAL", source_type="test")

    def run(name, deck=True, code=None):
        folder = root / name
        folder.mkdir()
        (folder / f"{name}.out").write_text("x\n")
        inp = None
        if deck:
            inp = folder / f"{name}.d12"
            inp.write_text("x\n")
        cid = mdb.create_calculation("dia", "OPT", input_file=str(inp) if inp else None, work_dir=str(folder))
        if code:
            mdb.store_run_columns(cid, code=code)
        mdb.update_calculation_status(cid, "completed", output_file=str(folder / f"{name}.out"))
        return cid, inp
    _, first = run("dia_opt_first")                   # the first OPT: its deck has the symmetry
    run("dia_opt_registered", deck=False)             # a CRYSTAL OPT recorded from its output alone
    run("dia_screen", deck=False, code="mlip")        # a machine-learned pre-screen
    source, _ = run("dia_opt_second")                 # the OPT the OPT2 starts from
    eng = _engine(root)
    copied = []

    def isolated(material_id, name, files):
        copied.append(list(files))
        d = tmp_path / "isolated"
        d.mkdir(exist_ok=True)
        return d
    eng.create_isolated_calculation_directory = isolated
    with contextlib.redirect_stdout(io.StringIO()):
        eng.generate_numbered_calculation(source, "OPT2")
    assert copied and copied[0][2:] == [first]


# --- T8: one code path ------------------------------------------------------------------------------------------------

def test_t8_one_definition_of_a_screen_row_in_sql():
    from mace.core import screen_rows as S
    pattern = re.compile(r"code\s*(!=|=|<>)\s*['\"]mlip", re.I)
    files = sorted((REPO_ROOT / "mace").rglob("*.py")) + [REPO_ROOT / "mace_cli"]
    hits = sorted(str(p.relative_to(REPO_ROOT)) for p in files if pattern.search(p.read_text(errors="replace")))
    assert hits == ["mace/builder/screen.py", "mace/core/screen_rows.py"], hits      # the writer, the reader
    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE calculations (calc_id TEXT, code TEXT)")
    assert f"'{S.SCREEN_CODE}'" in S.runs_sql(conn)


# --- T12: the engine never waits on a screen row ----------------------------------------------------------------------

WID = "workflow_20991231_000020"


def _context(tmp_path, screen):
    from mace.core.identity import canonical_json
    root = tmp_path / "wf"
    (root / "workflow_configs").mkdir(parents=True)
    (root / "workflow_configs" / f"workflow_plan_{WID[len('workflow_'):]}.json").write_text(
        json.dumps({"workflow_id": WID, "isolation_mode": "isolated", "post_completion_action": "archive",
                    "workflow_sequence": ["OPT", "SP"]}))
    context = root / f".mace_context_{WID}"
    context.mkdir()
    db = _mdb(context / "materials.db")
    db.create_material("m1", "C2")
    cid = db.create_calculation("m1", "OPT", settings={"workflow_id": WID, "workflow_processed": True})
    db.update_calculation_status(cid, "completed")
    sid = None
    if screen:
        folder = root / "screen-x"
        folder.mkdir()
        (folder / "index.jsonl").write_text("")
        sid = db.create_calculation("m1", "OPT", work_dir=str(folder), settings={"screen_run": folder.name})
        db.store_run_columns(sid, code="mlip", method_json=canonical_json({"model": MODEL}), method_fingerprint="f")
        db.update_calculation_status(sid, "completed", output_file=str(folder / "index.jsonl"))
    return root, context, sid


@pytest.mark.parametrize("screen", [False, True])
def test_t12_archive_completes_with_screen_rows(tmp_path, clean_env, monkeypatch, screen):
    from mace.workflow.engine import WorkflowEngine
    root, context, _ = _context(tmp_path, screen)
    monkeypatch.chdir(root)
    eng = WorkflowEngine(str(context / "materials.db"), str(root))
    with contextlib.redirect_stdout(io.StringIO()):
        target = eng.finish_workflow_if_done(context / "materials.db")
    assert target is not None and not context.exists()
    assert sorted(r[0] for r in _rows(Path(target) / "materials.db", "SELECT calc_type FROM calculations")) == \
        (["OPT", "OPT"] if screen else ["OPT"])


def test_t12_full_cycle_leaves_the_screen_row_as_it_is(tmp_path, clean_env, monkeypatch):
    from mace.workflow.engine import WorkflowEngine
    root, context, sid = _context(tmp_path, True)
    before = _rows(context / "materials.db", "SELECT settings_json FROM calculations WHERE calc_id = ?", (sid,))
    monkeypatch.chdir(root)
    eng = WorkflowEngine(str(context / "materials.db"), str(root))
    calls = []
    eng.execute_workflow_step = lambda mid, cid: calls.append(cid) or []
    with contextlib.redirect_stdout(io.StringIO()):
        eng.process_completed_calculations(WID)
        assert _rows(context / "materials.db", "SELECT settings_json FROM calculations WHERE calc_id = ?",
                     (sid,)) == before
        target = eng.finish_workflow_if_done(context / "materials.db")
    assert sid not in calls
    assert target is not None and not context.exists()
    assert _rows(Path(target) / "materials.db", "SELECT settings_json FROM calculations WHERE calc_id = ?",
                 (sid,)) == before


from test_bld_screen import stub  # noqa: E402,F401  (the stub model fixture of the on_finish case)
