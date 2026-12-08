"""The record a folder build of materials.db writes (`mace analyze --extract-properties DIR --register`), and the
`mace database` actions that read it.

1. one material per system: the example suite's 8 systems give 8 materials, and the calculation counts per type are
   the suite README's table;
2. `mace database --action merge-materials`: on a database built with the old id rule (a committed fixture of its
   materials and calculations), `--dry-run --json` lists the 18 fragment merges; applying them keeps the old ids as
   aliases;
3. each run's start and end dates are its output's (read here with a regex of this file);
4. lineage: a properties run's parent is the SP of its material at the same geometry, marked inferred; a
   recorded edge is never changed;
5. QE and LAMMPS runs enter a folder build and `--output-file` as calculation rows (material id from the run
   record, the code's keys, the stored dimensionality, dates);
6. paths stay as the build records them today (relative paths are left to the explorer's work package: several
   readers outside the database use the recorded paths as given);
7. the run columns (code version, method, fingerprint) of CRYSTAL and QE rows;
8. `calc_subtype` of the suite's phonon runs;
9. `materials.metadata_json.symmetry`;
10. `mace database --action properties --calc-id`, `--action calculations --tree`, `--action compare --calcs`;
11. the corpus spot check: no material id of test/ splits further;
12. the LaTeX export's final and plain total energies;
13. a hand-written QE row: charge 0, the method from the pseudopotentials;
14. `mace convert --help`'s Other codes block;
15. the alias look-up opens no connection on a database without aliases;
16. the DOS carrier temperature: `[properties] dos_temperature_k` and `mace analyze --dos-temperature`.

Every route here is a `mace_cli` subprocess (cwd and site file of the test's own folder) except the library cases
(2's setup, 13, 15).
"""
import gzip
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
CLI = REPO / "mace_cli"
DATA = Path(__file__).resolve().parent / "data"
TIMEOUT = 900

#: the suite's systems (examples/suite/README.md table, "System" column) by the material id their files give:
#: C1-RCSR-bcu-f's only run is bcu-f_transport.out
SYSTEMS = {"SOD", "diamond", "bcu-f", "hBN", "graphene", "4LG_AA", "polyacetylene", "EC"}
#: CRY-PROP-b (CPb-count): the SPOLBP cells' structures, each its own material: a reference and a displaced copy of
#: the four full-coverage systems, and KNbO3's two decks (the manual's lambda = 0 and lambda = 1 structures)
SPOLBP_SYSTEMS = {f"{m}_{s}" for m in ("diamond", "hBN", "polyacetylene", "EC") for s in ("ref", "disp")} | {
    "KNbO3_l0", "KNbO3_l1"}
#: the suite's Quantum ESPRESSO-only system (the material id its magnetic CIF's name gives)
QE_ONLY = {"NiO_afm_R-3m"}
MAGNETIC = {"NiO", "CrI3"}      # the magnetic studies (CRYSTAL and QE)
#: calculations per code: the CRYSTAL archetype cells (COUNTS) and the real QE and LAMMPS cells (README's sections)
PER_CODE = {"crystal": 107, "qe": 16, "lammps": 15}
#: calculations per stored type, counted by hand from examples/suite/README.md's table ("output" cells per column);
#: FREQ holds the FREQ, PHONON_BAND and PHONON_DOS columns (5 + 3 + 4), told apart by calc_subtype (case 8)
#: CRY-PROP-a (V1 class CPa-count): COOP's three cells, and CHARGE+POTENTIAL = its 6 cells + PATO_RUNS, the second
#: run of the four full-coverage entries' cells (<system>_charge_pato.out: the same ECH3 grid from the superposition
#: of atomic densities; CRYSTAL23 manual p. 348 and ECHG note 6, "(PATO-ECHG)": a charge-density run)
PATO_RUNS = 4
#: CRY-PROP-b (CPb-count): XFAC's three cells, and the four POTM runs of the CHARGE+POTENTIAL cells (one cell, a third run)
POTM_RUNS = 4
#: SPOLBP's five cells: each two SCFs (SP) and three properties runs (two POLARI, one SPOLBP)
SPOLBP_SCFS, SPOLBP_RUNS = 10, 15
COUNTS = {"OPT": 7, "SP": 6 + SPOLBP_SCFS, "FREQ": 12, "BAND": 5, "DOSS": 6, "TRANSPORT": 6,
          "CHARGE+POTENTIAL": 6 + PATO_RUNS + POTM_RUNS, "ORBITALS": 4, "COOP": 3, "XFAC": 3, "SPOLBP": SPOLBP_RUNS,
          "ELASTIC": 3, "EOS": 1, "QHA": 3, "CPHF": 4}
SUBTYPES = {"PHONON_BAND": 3, "PHONON_DOS": 4, None: 5}
#: the 18 fragments of the old rule (26 materials for 8 systems) and the material each belongs to
FRAGMENTS = {**{f"diamond_{s}": "diamond" for s in ("cphf", "elastic", "eos", "phonon", "phonon_dos", "qha")},
             **{f"hBN_{s}": "hBN" for s in ("cphf", "elastic", "phonon", "phonon_dos", "qha")},
             **{f"polyacetylene_{s}": "polyacetylene" for s in ("cphf", "elastic", "phonon", "phonon_dos", "qha")},
             "EC_cphf": "EC", "EC_phonon_dos": "EC"}

# CRYSTAL's date lines (examples/suite/2-dense-3d/diamond/SP/diamond_sp.out:61 " EEEEEEEEEE STARTING  DATE 22 10
# 2026 TIME 18:52:41.1", :662 " EEEEEEEEEE TERMINATION  DATE 22 10 2026 TIME 18:53:09.2"): day, month, year
CRY_START = re.compile(r"^ EEEEEEEEEE STARTING\s+DATE\s+(\d+) (\d+) (\d+) TIME (\d+):(\d+):(\d+(?:\.\d+)?)", re.M)
CRY_END = re.compile(r"^ EEEEEEEEEE TERMINATION\s+DATE\s+(\d+) (\d+) (\d+) TIME (\d+):(\d+):(\d+(?:\.\d+)?)", re.M)
# pw.x's (tests/data/qe/F03_diamond_pbe_scf/F03_diamond_pbe_scf.pwo:2 "Program PWSCF v.7.4.1 starts on 30Oct2026 at
# 14:43:10", :336 "This run was terminated on:  14:43:14  30Oct2026")
QE_START = re.compile(r"starts on\s+(\d+)([A-Za-z]{3})(\d{4}) at\s+(\d+):\s*(\d+):\s*(\d+)")
QE_END = re.compile(r"This run was terminated on:\s+(\d+):\s*(\d+):\s*(\d+)\s+(\d+)([A-Za-z]{3})(\d{4})")
MONTHS = {m: i for i, m in enumerate(("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov",
                                      "Dec"), start=1)}


def _env(root: Path, **extra) -> dict:
    e = {k: v for k, v in os.environ.items()
         if k not in ("COLORTERM", "TERM", "NO_COLOR", "MACE_HOME", "PYTHONPATH", "MACE_DOS_TEMPERATURE_K")}
    e.update(MACE_SITE_CONFIG=str(root / "site.toml"), MACE_FOLDER_SETTINGS="none", MPLBACKEND="Agg")
    e.update(extra)
    return e


def cli(root: Path, *args, check: bool = True, **extra) -> subprocess.CompletedProcess:
    p = subprocess.run([sys.executable, str(CLI), "--no-banner", *args], cwd=str(root), env=_env(root, **extra),
                       capture_output=True, text=True, timeout=TIMEOUT)
    if check:
        assert p.returncode == 0, p.stdout[-4000:] + p.stderr[-4000:]
    return p


def build(root: Path, folder: str, db: str, *more) -> subprocess.CompletedProcess:
    return cli(root, "analyze", "--extract-properties", folder, "--db-path", db, "--register", "--skip-unchanged",
               *more)


def rows(db: Path, sql: str, args=()) -> list:
    with sqlite3.connect(str(db)) as conn:
        conn.row_factory = sqlite3.Row
        return [dict(r) for r in conn.execute(sql, args)]


def calc_of(db: Path, name: str) -> dict:
    """The calculation whose output file is ``name``."""
    got = [r for r in rows(db, "SELECT * FROM calculations") if Path(r["output_file"] or "").name == name]
    assert len(got) == 1, (name, got)
    return got[0]


def _date(d, mo, y, h, mi, s) -> datetime:
    return datetime(int(y), int(mo), int(d), int(h), int(mi)) + timedelta(seconds=float(s))


@pytest.fixture(scope="module")
def suite(tmp_path_factory):
    """The example suite copied and built the way Update from Folder builds it: (root, db)."""
    root = tmp_path_factory.mktemp("db_record")
    cli(root, "examples", "copy", "suite")
    build(root, "suite", "suite/materials.db")
    return root, root / "suite" / "materials.db"


# --- 1 ---------------------------------------------------------------------------------------------------------------

def _readme_counts():
    """The "output" cells per calculation type of examples/suite/README.md's table (the independent count): its first
    table, the CRYSTAL archetype cells (the QE and LAMMPS sections' tables come after it)."""
    text = (REPO / "examples" / "suite" / "README.md").read_text().splitlines()
    first = next(i for i, ln in enumerate(text) if ln.startswith("|"))
    lines = []
    for ln in text[first:]:
        if not ln.startswith("|"):
            break
        lines.append(ln)
    head = [c.strip() for c in lines[0].strip("|").split("|")]
    out = {}
    for ln in lines[2:]:
        cells = [c.strip() for c in ln.strip("|").split("|")]
        for name, cell in zip(head[2:], cells[2:]):
            out[name] = out.get(name, 0) + (cell == "output")
    return out


def test_suite_build_one_material_per_system(suite):
    _root, db = suite
    readme = _readme_counts()
    assert readme["FREQ"] + readme["PHONON_BAND"] + readme["PHONON_DOS"] == COUNTS["FREQ"]
    readme["CHARGE+POTENTIAL"] += PATO_RUNS + POTM_RUNS     # one cell, three runs (the note names the PATO and POTM runs)
    # a SPOLBP cell: two SCFs (SP runs) and three properties runs
    readme["SP"] += 2 * readme["SPOLBP"]
    readme["SPOLBP"] *= 3
    assert {k: v for k, v in readme.items() if k not in ("PHONON_BAND", "PHONON_DOS", "FREQ")} == \
        {k: v for k, v in COUNTS.items() if k != "FREQ"}
    assert {r["material_id"] for r in rows(db, "SELECT material_id FROM materials")} == SYSTEMS | SPOLBP_SYSTEMS | QE_ONLY | MAGNETIC
    got = {}
    for r in rows(db, "SELECT calc_type FROM calculations WHERE code = 'crystal'"):
        got[r["calc_type"]] = got.get(r["calc_type"], 0) + 1
    assert got == {**COUNTS, "SP": COUNTS["SP"] + 5}
    assert sum(COUNTS.values()) + 5 == 107 == PER_CODE["crystal"]
    assert {r["code"]: r["n"] for r in rows(db, "SELECT code, count(*) AS n FROM calculations GROUP BY code")} == PER_CODE


# --- 2 ---------------------------------------------------------------------------------------------------------------

def _old_rule_db(tmp_path: Path) -> Path:
    """The fixture's 26 materials and 63 calculations, written with MaterialDatabase (no file is read)."""
    from mace.database.materials import MaterialDatabase
    doc = json.loads((DATA / "db_record" / "ids_m_p1.json").read_text())
    db_path = tmp_path / "materials.db"
    db = MaterialDatabase(str(db_path), ase_db_path=str(tmp_path / "structures.db"))
    suite = tmp_path / "suite"
    for mid, m in doc["materials"].items():
        db.create_material(mid, m["formula"], space_group=m["space_group"], dimensionality=m["dimensionality"])
        for c in m["calculations"]:
            out = suite / c["output_file"]
            cid = db.create_calculation(mid, c["calc_type"], input_file=str(suite / c["input_file"])
                                        if c["input_file"] else None, work_dir=str(out.parent))
            db.update_calculation_status(cid, "completed", output_file=str(out))
            db.store_material_property(mid, "total_energy_au", -1.0, "energy", calc_id=cid)
    return db_path


def test_merge_materials_dry_run_and_apply(tmp_path):
    db = _old_rule_db(tmp_path)
    before = {r["material_id"] for r in rows(db, "SELECT material_id FROM materials")}
    assert len(before) == 26 and set(FRAGMENTS) <= before
    p = cli(tmp_path, "database", "--action", "merge-materials", "--dry-run", "--json", "--db-path", str(db))
    doc = json.loads(p.stdout)
    assert {m["from"]: m["to"] for m in doc["merges"]} == FRAGMENTS
    assert doc["skipped"] == [] and doc["applied"] is False
    assert {r["material_id"] for r in rows(db, "SELECT material_id FROM materials")} == before   # nothing written
    p = cli(tmp_path, "database", "--action", "merge-materials", "--db-path", str(db))
    assert "18 materials merged" in p.stdout, p.stdout
    assert {r["material_id"] for r in rows(db, "SELECT material_id FROM materials")} == SYSTEMS
    assert len(rows(db, "SELECT * FROM calculations")) == 63
    assert {r["material_id"] for r in rows(db, "SELECT material_id FROM calculations")} == SYSTEMS
    assert {r["material_id"] for r in rows(db, "SELECT DISTINCT material_id FROM properties")} == SYSTEMS
    from mace.database.materials import MaterialDatabase
    m = MaterialDatabase(str(db), ase_db_path=str(tmp_path / "structures.db"))
    for old, new in FRAGMENTS.items():
        assert m.resolve_material_id(old) == new
        assert m.get_material(old)["material_id"] == new
    aliases = rows(db, "SELECT alias, material_id, reason FROM material_aliases")
    assert {a["alias"]: a["material_id"] for a in aliases} == FRAGMENTS
    assert {a["reason"] for a in aliases} == {"merge-materials"}
    again = json.loads(cli(tmp_path, "database", "--action", "merge-materials", "--dry-run", "--json",
                           "--db-path", str(db)).stdout)
    assert again["merges"] == []


# --- 3 ---------------------------------------------------------------------------------------------------------------

def test_dates_are_the_outputs(suite):
    _root, db = suite
    calcs = rows(db, "SELECT output_file, started_at, completed_at, created_at FROM calculations WHERE code = 'crystal'")
    assert len(calcs) == 107 == PER_CODE["crystal"]                 # CRYSTAL's date lines (the other codes: their tests)
    for c in calcs:
        text = Path(c["output_file"]).read_text(errors="replace")
        start, end = CRY_START.findall(text), CRY_END.findall(text)
        assert start and end, c["output_file"]
        assert datetime.fromisoformat(c["started_at"]) == _date(*start[0]), c
        assert datetime.fromisoformat(c["completed_at"]) == _date(*end[-1]), c
        assert c["created_at"] and datetime.fromisoformat(c["created_at"]) > _date(*end[-1])   # "recorded at"


# --- 4 ---------------------------------------------------------------------------------------------------------------

def test_properties_runs_have_their_sp_as_parent(suite):
    _root, db = suite
    sp = calc_of(db, "diamond_sp.out")
    opt = calc_of(db, "diamond_opt.out")
    for name in ("diamond_band.out", "diamond_doss.out", "diamond_transport.out", "diamond_orbitals.out",
                 "diamond_charge+potential.out"):
        c = calc_of(db, name)
        assert c["prerequisite_calc_id"] == sp["calc_id"], (name, c["prerequisite_calc_id"])
        assert json.loads(c["flags_json"])["lineage"] == "inferred"
    # a .d12 run's geometry source: the OPT whose final geometry is its starting one
    for name in ("diamond_sp.out", "diamond_freq.out", "diamond_cphf.out", "diamond_elastic.out"):
        c = calc_of(db, name)
        assert c["geometry_source_calc_id"] == opt["calc_id"], (name, c["geometry_source_calc_id"])
        assert json.loads(c["flags_json"])["lineage"] == "inferred"
    assert opt["prerequisite_calc_id"] is None and opt["geometry_source_calc_id"] is None
    ec = calc_of(db, "EC_orbitals.out")
    assert ec["prerequisite_calc_id"] == calc_of(db, "EC_sp.out")["calc_id"]


def test_a_recorded_edge_is_kept(tmp_path):
    cli(tmp_path, "examples", "copy", "suite")
    keep = tmp_path / "one"
    shutil.copytree(tmp_path / "suite" / "2-dense-3d" / "diamond", keep / "diamond")
    build(tmp_path, "one", "one/materials.db")
    db = keep / "materials.db"
    band, opt = calc_of(db, "diamond_band.out"), calc_of(db, "diamond_opt.out")
    with sqlite3.connect(str(db)) as conn:       # a workflow's record: BAND read the OPT's wavefunction
        conn.execute("UPDATE calculations SET prerequisite_calc_id = ?, flags_json = '{}' WHERE calc_id = ?",
                     (opt["calc_id"], band["calc_id"]))
    build(tmp_path, "one", "one/materials.db")
    cli(tmp_path, "analyze", "--extract-properties", "one", "--db-path", "one/materials.db", "--register")
    again = calc_of(db, "diamond_band.out")
    assert again["prerequisite_calc_id"] == opt["calc_id"]
    assert "lineage" not in json.loads(again["flags_json"] or "{}")


# --- 5 ---------------------------------------------------------------------------------------------------------------

def _qe_run(dest: Path, golden: str, fixture: str) -> Path:
    """A QE run folder: golden input ``golden`` (job.pwi and its sidecar) with pw.x's run ``fixture``."""
    dest.mkdir(parents=True)
    for p in (DATA / "qe" / "golden_inputs" / golden).iterdir():
        shutil.copyfile(p, dest / p.name)
    src = DATA / "qe" / fixture
    shutil.copyfile(src / (fixture + ".pwo"), dest / "job.pwo")
    if (src / (fixture + ".xml.gz")).is_file():
        (dest / "job.xml").write_bytes(gzip.decompress((src / (fixture + ".xml.gz")).read_bytes()))
    return dest / "job.pwo"


def _lammps_run(dest: Path, golden: str, rid: str, mtime: float) -> Path:
    """A LAMMPS run folder: golden inputs ``golden`` with the replayed run ``rid`` (its log's time ``mtime``)."""
    from test_codes_lammps_read import ROWS, assemble
    dest.mkdir(parents=True)
    staged = assemble(rid, dest.parent / ("staged-" + dest.name)).parent
    for f in ROWS[rid]["files"]:
        name = f["name"][:-3] if f["name"].endswith(".gz") else f["name"]
        if name not in ("job.lmp", "job.data", "job.mace.json"):
            shutil.copyfile(staged / name, dest / name)
    shutil.rmtree(staged)
    for p in (DATA / "lammps" / "golden_inputs" / golden).iterdir():
        target = dest / (p.name[:-3] if p.name.endswith(".gz") else p.name)
        target.write_bytes(gzip.decompress(p.read_bytes()) if p.name.endswith(".gz") else p.read_bytes())
    os.utime(dest / "job.log", (mtime, mtime))
    return dest / "job.log"


def _sidecar_material(out: Path) -> str:
    return json.loads(out.with_name("job.mace.json").read_text())["material_id"]


MTIME = datetime(2026, 11, 1, 12, 0, 0).timestamp()


def _code_folder(root: Path) -> dict:
    return {"qe": _qe_run(root / "mixed" / "qe-diamond", "diamond_vcrelax", "F05_diamond_vcrelax"),
            "ec": _lammps_run(root / "mixed" / "lmp-ec-md", "EC-md", "h5-EC-md", MTIME),
            "pa": _lammps_run(root / "mixed" / "lmp-pa-md", "polyacetylene-md", "h5-polyacetylene-md", MTIME)}


def _check_code_rows(db: Path, runs: dict):
    from mace.codes import outputs
    by_out = {Path(r["output_file"]).resolve(): r for r in rows(db, "SELECT * FROM calculations")}
    qe = by_out[runs["qe"].resolve()]
    assert qe["code"] == "qe" and qe["material_id"] == _sidecar_material(runs["qe"])
    assert qe["status"] == "completed" and qe["calc_type"] == "OPT"
    text = runs["qe"].read_text()
    assert datetime.fromisoformat(qe["started_at"]) == datetime(
        *[int(x) for x in (lambda m: (m[2], MONTHS[m[1]], m[0], m[3], m[4], m[5]))(QE_START.search(text).groups())])
    e = QE_END.search(text).groups()
    assert datetime.fromisoformat(qe["completed_at"]) == datetime(int(e[5]), MONTHS[e[4]], int(e[3]), int(e[0]),
                                                                   int(e[1]), int(e[2]))
    names = {r["property_name"] for r in rows(db, "SELECT property_name FROM properties WHERE calc_id = ?",
                                               (qe["calc_id"],))}
    assert "total_energy_plus_d3_au" in names or "total_energy_au" in names, names
    for key, dim in (("ec", "MOLECULE"), ("pa", "POLYMER")):        # h5-EC-md 0D, h5-polyacetylene-md 1D
        r = by_out[runs[key].resolve()]
        assert r["code"] == "lammps" and r["calc_type"] == "MD", r
        assert r["material_id"] == _sidecar_material(runs[key]) and r["material_id"] != "job"
        mat = rows(db, "SELECT dimensionality FROM materials WHERE material_id = ?", (r["material_id"],))[0]
        assert mat["dimensionality"] == dim
        assert json.loads(r["flags_json"])["dates"] == "file time"
        assert datetime.fromisoformat(r["completed_at"]) == datetime.fromtimestamp(MTIME)
        # job.log "Total wall time: 0:00:00" (tests/data/lammps/h5-EC-md/job.log.gz:189)
        assert datetime.fromisoformat(r["started_at"]) <= datetime.fromisoformat(r["completed_at"])
        names = {x["property_name"] for x in rows(db, "SELECT property_name FROM properties WHERE calc_id = ?",
                                                   (r["calc_id"],))}
        assert any(n.startswith("md_") for n in names), names
    assert outputs.scan(runs["qe"].parent.parent, recursive=True)


def test_qe_and_lammps_runs_in_a_folder_build(tmp_path):
    runs = _code_folder(tmp_path)
    dry = json.loads(cli(tmp_path, "analyze", "--extract-properties", "mixed", "--db-path", "mixed/materials.db",
                         "--register", "--dry-run", "--json").stdout)
    listed = {Path(r["file"]).name + "@" + Path(r["file"]).parent.name: r for r in dry["files"]}
    assert listed["job.pwo@qe-diamond"]["code"] == "qe" and listed["job.pwo@qe-diamond"]["class"] == "new"
    assert listed["job.log@lmp-ec-md"]["code"] == "lammps"
    assert not (tmp_path / "mixed" / "materials.db").exists()
    p = build(tmp_path, "mixed", "mixed/materials.db")
    db = tmp_path / "mixed" / "materials.db"
    _check_code_rows(db, runs)
    assert len(rows(db, "SELECT * FROM calculations")) == 3
    again = build(tmp_path, "mixed", "mixed/materials.db")       # unchanged: nothing new
    assert len(rows(db, "SELECT * FROM calculations")) == 3, again.stdout
    assert "Found 0 output files" not in p.stdout


def test_qe_and_lammps_runs_by_output_file(tmp_path):
    runs = _code_folder(tmp_path)
    for out in runs.values():
        cli(tmp_path, "analyze", "--extract-properties", "--output-file", str(out), "--db-path", "single.db",
            "--register", "--register-output-only")
    _check_code_rows(tmp_path / "single.db", runs)


# --- 6 ---------------------------------------------------------------------------------------------------------------

def test_paths_stay_as_recorded_today(suite):
    """Recording paths relative to the database is not built here: the queue, recovery and workflow readers use
    calculations.work_dir and output_file as given (from any working folder), so the paths stay absolute."""
    _root, db = suite
    for c in rows(db, "SELECT output_file, work_dir FROM calculations"):
        assert Path(c["output_file"]).is_absolute() and Path(c["work_dir"]).is_absolute(), c


# --- 7 ---------------------------------------------------------------------------------------------------------------

def test_run_columns(suite):
    from mace.core.methods import MethodDescriptor
    _root, db = suite
    sp = calc_of(db, "diamond_sp.out")
    # diamond_sp.out's banner "CRYSTAL23 public : 1.0.1 - October 2022"; its dft_functional row "B3LYP-D3"
    assert "23" in sp["code_version"] and "1.0.1" in sp["code_version"]
    m = json.loads(sp["method_json"])
    assert (m["name"], m["dispersion"]) == ("B3LYP", "D3BJ")
    assert sp["method_fingerprint"] == MethodDescriptor.from_dict(m).fingerprint()
    hbn = json.loads(calc_of(db, "hBN_sp.out")["method_json"])       # HSEsol-3c: its basis and gCP
    assert (hbn["name"], hbn["basis"], hbn["corrections"]) == ("HSESOL3C", "SOLDEF2MSVP", ["gCP"])
    band = calc_of(db, "diamond_band.out")       # a properties run: its wavefunction's method, from its parent
    assert band["method_fingerprint"] == sp["method_fingerprint"]
    assert json.loads(band["flags_json"])["method_source"] == "parent"
    assert all(r["code_version"] for r in rows(db, "SELECT code_version FROM calculations"))


def test_run_columns_of_a_qe_row(tmp_path):
    runs = _code_folder(tmp_path)
    build(tmp_path, "mixed", "mixed/materials.db")
    qe = [r for r in rows(tmp_path / "mixed" / "materials.db", "SELECT * FROM calculations") if r["code"] == "qe"][0]
    side = json.loads(runs["qe"].with_name("job.mace.json").read_text())["run"]
    assert qe["method_json"] == side["method_json"] and qe["method_fingerprint"] == side["method_fingerprint"]
    assert qe["code_version"] == "7.4.1"       # F05_diamond_vcrelax.pwo:2 "Program PWSCF v.7.4.1 starts on"


# --- 8 ---------------------------------------------------------------------------------------------------------------

def test_phonon_subtypes(suite):
    _root, db = suite
    got = {}
    for r in rows(db, "SELECT calc_subtype, output_file FROM calculations WHERE calc_type = 'FREQ'"):
        got[r["calc_subtype"]] = got.get(r["calc_subtype"], 0) + 1
        want = ("PHONON_BAND" if "PHONON_BAND" in r["output_file"] else
                "PHONON_DOS" if "PHONON_DOS" in r["output_file"] else None)
        assert r["calc_subtype"] == want, r
    assert got == SUBTYPES


# --- 9 ---------------------------------------------------------------------------------------------------------------

def test_symmetry_record(suite):
    _root, db = suite
    meta = {r["material_id"]: json.loads(r["metadata_json"] or "{}").get("symmetry")
            for r in rows(db, "SELECT material_id, metadata_json, space_group FROM materials")}
    # hBN_sp.out:66 "TWO-SIDED PLANE GROUP N. 78 :  P -6 M 2"; graphene_sp.out "TWO-SIDED PLANE GROUP N. 80";
    # diamond_sp.out:69 "SPACE GROUP (CENTROSYMMETRIC) : F D 3 M" (Fd-3m, No. 227)
    assert (meta["hBN"]["kind"], meta["hBN"]["number"]) == ("layer", 78)
    assert meta["hBN"]["symbol"] == "P -6 M 2" and meta["hBN"]["source"] == "layer_group_number"
    assert (meta["graphene"]["kind"], meta["graphene"]["number"]) == ("layer", 80)
    assert (meta["diamond"]["kind"], meta["diamond"]["number"]) == ("space", 227)
    # polyacetylene_sp.out:65 "POLYMER GROUP N. 1 : P 1": the rod group is extracted (rod_group_number, rod_group_symbol)
    assert (meta["polyacetylene"]["kind"], meta["polyacetylene"]["number"], meta["polyacetylene"]["symbol"]) == ("rod", 1, "P 1") and meta["polyacetylene"]["source"] == "rod_group_number"
    # EC_sp.out:65 "POINT  GROUP  N.  1": the point group is extracted (point_group_number, point_group_symbol)
    assert (meta["EC"]["kind"], meta["EC"]["number"], meta["EC"]["symbol"]) == ("point", 1, "C_1")
    assert meta["EC"]["source"] == "point_group_number"
    sg = {r["material_id"]: r["space_group"] for r in rows(db, "SELECT material_id, space_group FROM materials")}
    assert sg["diamond"] == 227


# --- 10 --------------------------------------------------------------------------------------------------------------

#: a printed property row: two spaces, the label, a dot leader of at least two dots, the value and unit
ROW_LINE = re.compile(r"^  (\S.*?) ?\.{2,} (.*)$")


def _printed_rows(text: str) -> list:
    return [m.groups() for m in map(ROW_LINE.match, text.splitlines()) if m]

def test_properties_of_one_calculation(suite):
    from mace.gui import properties_routes as PR
    from mace.properties import rows as R
    from mace.properties import units
    root, db = suite
    sp = calc_of(db, "diamond_sp.out")
    text = cli(root, "database", "--action", "properties", "--calc-id", sp["calc_id"], "--db-path", str(db)).stdout
    assert sp["calc_id"] in text
    doc = json.loads(cli(root, "database", "--action", "properties", "--calc-id", sp["calc_id"], "--json",
                         "--db-path", str(db)).stdout)
    with sqlite3.connect(str(db)) as conn:
        calc = dict(zip(("calc_id", "material_id", "calc_type", "status", "output_file", "completed_at"), conn.execute(
            "SELECT calc_id, material_id, calc_type, status, output_file, completed_at FROM calculations "
            "WHERE calc_id = ?", (sp["calc_id"],)).fetchone()))
        gui, _prov, basis = PR._rows_of(conn, calc)
    units.annotate(gui, basis)
    assert doc["rows"] == json.loads(json.dumps(gui))
    shown = [r for r in doc["rows"] if not r.get("merged_into")]
    printed = _printed_rows(text)
    assert sorted(label for label, _v in printed) == sorted(r["label_plain"] for r in shown)
    for _label, rest in printed:
        assert not re.search(r" (boolean|dimensionless|category)$", rest), rest
        assert "0.000000e+00" not in rest
    assert R.rows([], dimensionality=None) == []
    ec = calc_of(db, "EC_sp.out")
    ec_text = cli(root, "database", "--action", "properties", "--calc-id", ec["calc_id"], "--db-path", str(db)).stdout
    assert re.search(r"^\s+HOMO\b", ec_text, re.M), ec_text[:3000]


def test_material_properties_use_the_registry_labels(suite):
    root, db = suite
    text = cli(root, "database", "--action", "properties", "--material-id", "diamond", "--db-path", str(db)).stdout
    assert "Band Dat Cbm Ev" not in text and "0.000000e+00 boolean" not in text
    assert " boolean" not in text and " dimensionless" not in text
    stats = cli(root, "database", "--action", "properties", "--db-path", str(db)).stdout
    assert "Band Dat Cbm Ev" not in stats


def test_calculation_tree_and_compare(suite):
    root, db = suite
    tree = cli(root, "database", "--action", "calculations", "--material-id", "diamond", "--tree",
               "--db-path", str(db)).stdout
    assert "(inferred)" in tree and "OPT" in tree and "BAND" in tree, tree
    assert re.search(r"^\s*[├└]─", tree, re.M), tree
    doc = json.loads(cli(root, "database", "--action", "calculations", "--material-id", "diamond", "--json",
                         "--db-path", str(db)).stdout)
    by_code = {r["code"]: r["n"] for r in rows(db, "SELECT code, count(*) AS n FROM calculations WHERE material_id = "
                                                "'diamond' GROUP BY code")}
    # diamond's 14 CRYSTAL cells, CRY-PROP-a's COOP and PATO runs (CPa-count) and CRY-PROP-b's XFAC and POTM runs
    assert by_code == {"crystal": 18, "qe": 2, "lammps": 3} and len(doc["calculations"]) == 23
    edges = {c["calc_id"]: (c["parent"], c["edge"]) for c in doc["calculations"]}
    for name in ("diamond_band.out", "diamond_coop.out", "diamond_charge_pato.out"):
        assert edges[calc_of(db, name)["calc_id"]] == (calc_of(db, "diamond_sp.out")["calc_id"], "inferred"), name
    a, b, c = (calc_of(db, n)["calc_id"] for n in ("diamond_sp.out", "diamond_freq.out", "hBN_sp.out"))
    same = json.loads(cli(root, "database", "--action", "compare", "--calcs", f"{a},{b}", "--json",
                          "--db-path", str(db)).stdout)
    assert same["energies_comparable"] is True
    other = json.loads(cli(root, "database", "--action", "compare", "--calcs", f"{a},{c}", "--json",
                           "--db-path", str(db)).stdout)
    assert other["energies_comparable"] is False and other["reason"]
    assert not [r for r in other["rows"] if r["energy"]] and other["energy_note"], other["rows"]
    text = cli(root, "database", "--action", "compare", "--calcs", f"{a},{c}", "--db-path", str(db)).stdout
    assert "—" in text and other["energy_note"] in text


# --- 11 --------------------------------------------------------------------------------------------------------------

def test_corpus_ids_do_not_split(monkeypatch):
    corpus = REPO / "test"
    outs = sorted(corpus.rglob("*.out")) if corpus.is_dir() else []
    if not outs:
        pytest.skip("no test/ corpus (CI clones without it)")
    from mace.database import materials
    new = {p: materials.create_material_id_from_file(p.name) for p in outs}
    monkeypatch.setattr(materials, "_MODULE_ID_SUFFIXES", ())
    monkeypatch.setattr(materials, "_PHONON_ID_TAILS", ())
    old = {p: materials.create_material_id_from_file(p.name) for p in outs}
    to_new = {}
    for p in outs:
        to_new.setdefault(old[p], set()).add(new[p])
    assert all(len(v) == 1 for v in to_new.values()), {k: v for k, v in to_new.items() if len(v) > 1}
    merged = sorted((o, next(iter(n))) for o, n in to_new.items() if o not in n)
    print(f"[corpus] {len(outs)} outputs: {len(set(old.values()))} ids before, {len(set(new.values()))} after; "
          f"merges: {merged}")


# --- 12 --------------------------------------------------------------------------------------------------------------

def test_latex_reports_the_corrected_total():
    from mace.utils.db_export_formats import ExportFormatter
    data = [{"material_id": "diamond", "formula": "C", "space_group": 227, "band_gap": 5.43,
             "total_energy_corrected_au": -75.80, "total_energy_au": -75.78, "d3_dispersion_energy_au": -0.02,
             "optimization_converged": True},
            {"material_id": "hBN", "formula": "BN", "space_group": 1, "band_gap": 6.1, "total_energy_au": -79.1}]
    text = ExportFormatter().render(data, "latex").decode()
    head = [ln for ln in text.splitlines() if "Formula" in ln][0]
    assert "Final energy" in head and "without D3/gCP/SRB" in head, head
    body = [ln for ln in text.splitlines() if ln.startswith("diamond")][0]
    assert "-75.8000" in body and "-75.7800" in body, body
    hbn = [ln for ln in text.splitlines() if ln.startswith("hBN")][0]
    assert "-79.1000" in hbn, hbn


# --- 13 --------------------------------------------------------------------------------------------------------------

def _upf(element: str, functional: str) -> str:
    return (f'<UPF version="2.0.1">\n<PP_HEADER element="{element}" pseudo_type="NC" functional="{functional}" '
            f'z_valence="4.0"/>\n</UPF>\n')


def test_hand_written_qe_method_from_the_pseudopotentials(tmp_path):
    from mace import codes
    fixture = "F27_handwritten_default_outdir"
    work = tmp_path / "hw"
    work.mkdir()
    inp = work / (fixture + ".pwi")
    shutil.copyfile(DATA / "qe" / fixture / inp.name, inp)
    (work / "pseudo").mkdir()
    (work / "pseudo" / "Si_std.upf").write_text(_upf("Si", "PBE"))
    qe = codes.get("qe")
    intent = qe.intent_from_input(inp)
    assert intent.method is not None and intent.method.name == "PBE"
    # PBE as a UPF written by ld1.x spells it: QE XClib/qe_dft_list.f90, dft_full(7) "PBE" ! sla+pw+pbx+pbc
    (work / "pseudo" / "Si_std.upf").write_text(_upf("Si", "SLA  PW   PBX  PBC"))
    assert qe.intent_from_input(inp).method.name == "PBE"
    (work / "pseudo" / "Si_std.upf").write_text(_upf("Si", "XYZ-UNKNOWN"))
    method, reason = qe.method_from_pseudopotentials(inp)
    assert method is None and "XYZ-UNKNOWN" in reason
    (work / "pseudo" / "Si_std.upf").unlink()
    method, reason = qe.method_from_pseudopotentials(inp)
    assert method is None and reason


def test_hand_written_qe_row_stores_charge_0(tmp_path):
    fixture = "F27_handwritten_default_outdir"
    work = tmp_path / "hw" / "run"
    work.mkdir(parents=True)
    shutil.copyfile(DATA / "qe" / fixture / (fixture + ".pwi"), work / "job.pwi")
    shutil.copyfile(DATA / "qe" / fixture / (fixture + ".pwo"), work / "job.pwo")
    (work / "pseudo").mkdir()
    (work / "pseudo" / "Si_std.upf").write_text(_upf("Si", "PBE"))
    build(tmp_path, "hw", "hw/materials.db")
    row = [r for r in rows(tmp_path / "hw" / "materials.db", "SELECT * FROM calculations")]
    assert len(row) == 1 and row[0]["code"] == "qe"
    settings = json.loads(row[0]["settings_json"])
    assert settings["charge"] == 0 and isinstance(settings["charge"], int)   # pw.x's tot_charge default (neutral)


# --- 14 --------------------------------------------------------------------------------------------------------------

def test_convert_help_other_codes_block(tmp_path):
    p = cli(tmp_path, "convert", "--help", COLUMNS="80")
    lines = p.stdout.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("  --code {"))
    block = lines[start:lines.index("", start)]
    # the UX contract's words, since UXR2-s the --code option's own help: each code under its category with its
    # scope, then where its flags are (argparse wraps the text in the help column)
    assert block[0].startswith("  --code {qe,lammps}        another code's inputs: "), block
    assert all(line.startswith(" " * 28) for line in block[1:]), block
    assert " ".join(" ".join(block).split()[2:]) == (
        "another code's inputs: Plane waves (DFT): qe = Quantum ESPRESSO; Classical force fields (MD): lammps = "
        "LAMMPS; their flags and questions: mace convert --code NAME --help"), block
    assert max(len(line) for line in block) <= 78


# --- 15 --------------------------------------------------------------------------------------------------------------

def test_alias_lookup_opens_no_connection_without_aliases(tmp_path, monkeypatch):
    from mace.database.materials import MaterialDatabase
    db = MaterialDatabase(str(tmp_path / "materials.db"), ase_db_path=str(tmp_path / "structures.db"))
    db.create_material("m1", "C")
    assert db.resolve_material_id("m1") == "m1"
    opened = []
    real = MaterialDatabase._get_connection
    monkeypatch.setattr(MaterialDatabase, "_get_connection", lambda self: opened.append(1) or real(self))
    for _ in range(50):
        assert db.resolve_material_id("m1") == "m1"
    assert opened == []
    db.add_material_alias("old", "m1", "test")
    assert db.resolve_material_id("old") == "m1"


# --- 16 --------------------------------------------------------------------------------------------------------------

def _site_knows_properties() -> bool:
    from mace.submission import site
    return "dos_temperature_k" in site.KNOWN.get("properties", set())


def test_dos_temperature_site_key(tmp_path):
    from mace.submission import site
    if not _site_knows_properties():
        pytest.skip("the [properties] table is registered in site.KNOWN by the arrays work package (merged first)")
    f = tmp_path / "site.toml"           # the file MACE_SITE_CONFIG names (_env)
    env = _env(tmp_path)
    f.write_text("[properties]\ndos_temperature_k = 350\n")
    assert site.load(env).dos_temperature_k == 350.0
    for bad in ("0", "-1", '"warm"'):
        f.write_text(f"[properties]\ndos_temperature_k = {bad}\n")
        with pytest.raises(site.SiteConfigError) as e:
            site.load(env)
        assert "[properties] dos_temperature_k must be a positive number of kelvin, not" in str(e.value)
    f.unlink()
    cli(tmp_path, "site", "set", "properties.dos_temperature_k", "350")
    assert site.load(env).dos_temperature_k == 350.0
    assert "[properties]\n# dos_temperature_k = 298.15" in site.INIT_TEXT


def test_dos_temperature_in_site_show(tmp_path):
    if not _site_knows_properties():
        pytest.fail("the [properties] table is not registered in site.KNOWN yet")
    (tmp_path / "site.toml").write_text("[properties]\ndos_temperature_k = 350\n")
    assert "dos_temperature_k" in cli(tmp_path, "site", "show").stdout


def test_dos_temperature_flag(tmp_path):
    (tmp_path / "runs").mkdir()
    probe = ("import os, runpy, sys\n"
             "from mace.codes.crystal.properties import extractor as E\n"
             "E._run = lambda *a: print('PROBE', os.environ.get('MACE_DOS_TEMPERATURE_K'))\n"
             f"sys.argv = ['mace', '--no-banner', 'analyze', '--extract-properties', 'runs', '--dry-run',"
             f" '--dos-temperature', '350']\n"
             f"runpy.run_path({str(CLI)!r}, run_name='__main__')\n")
    p = subprocess.run([sys.executable, "-c", probe], cwd=str(tmp_path), env=_env(tmp_path, PYTHONPATH=str(REPO)),
                       capture_output=True, text=True, timeout=TIMEOUT)
    assert "PROBE 350" in p.stdout, p.stdout[-2000:] + p.stderr[-2000:]
    bad = cli(tmp_path, "analyze", "--extract-properties", "runs", "--dry-run", "--dos-temperature", "0",
              check=False)
    assert bad.returncode == 2
    assert "dos_temperature_k must be a positive number of kelvin, not 0" in bad.stderr + bad.stdout
    help_text = cli(tmp_path, "analyze", "--help").stdout
    assert "--dos-temperature K" in help_text
