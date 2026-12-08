"""Quantum ESPRESSO end to end (PQ-E2E; contracts/QE.md test row :763, Q18, QC12, QC13; PQ-H2's callback pattern).

Each chain runs as a user runs it, every step a child process with ``cwd=`` set, an isolated site file and the fake
SLURM of ``tests/fake_slurm.py`` first on ``PATH``: a CIF → ``mace_cli convert --code qe --batch`` → ``mace_cli submit
--track`` (the row in ``./materials.db``) → PQ-H0's pw.x output of the same system replayed into the run folder (the
job's run of pw.x: ``<name>.pwo``, and the gunzipped ``<name>.xml`` where the fixture has one, written with an mtime
after the submission, so the stale-end guard accepts it) → the job script's last line, ``manager.py --callback-mode
completion``, with the fake's ``sacct`` saying COMPLETED → the ``calculations`` row (``code='qe'``), its properties and
files → the GUI's ``properties/run`` payload (``run_view``, in process) equal to the database.

Cases: a 3D vc-relax (diamond, F05) and its SP child (F03) written through the finished-run route ``mace next`` will
call (``cli._source`` → ``cli._resolve_run`` → ``QEBackend.write_input``) and through ``mace convert … <run>.pwo``; QE's
default hybrid OPT (atoms only); a 2D vc-relax (hBN, F08b) and a 2D SP with QE's default HSE06-D3 (F09); a 1D SP
(polyacetylene, F24_v20); a 1D OPT that stops at its step limit (F24_vc_x, ``OPT_MAXSTEP``) through QL-J's recovery; a
hand-written input (F27, QC13); PQ-B's golden ``diamond_vcrelax`` without ASE (F05). 0D is n/a: QE refuses 0D before
gate Q0 (R2, ``mace/codes/qe/capabilities.py``; ruling C5 "a"), asserted through ``mace_cli`` by
``tests/test_cli_code_qe.py``'s molecule case.

How each converted input differs from the PQ-H0 input whose output is replayed (``nat``, the species and
``calculation`` are equal, checked in every chain): F05 starts at a = 3.6 Å, the CIF at PQ-B's a = 3.5668 Å; MACE writes
``electron_maxstep = 300`` (round 52 Q3), PQ-H0 ran 1600; F08b starts strained (a = 2.53 Å), the CIF is F08a's
2.504 Å; F24's two runs ran ``nspin = 1`` by script, MACE is spin-polarized by default (QE.md D6); the k mesh is
MACE's own where the case does not type it (as PQ-B's ``DECISIONS`` list them, ``tests/test_codes_qe_write.py``).
The method of every vc-relax is typed (PBE as a user value, decision 58): QE's default HSE06 + D3BJ OPT is written
as an atoms-only ``relax`` (X-M3, ``NOTE_HYBRID_ATOMS_ONLY``), and PQ-H0 has no completed hybrid cell relaxation.

V2: every number is a PQ-H0 fixture line (file and line beside it; Ry → Ha by hand, ÷ 2, in the comment) or the
banner ``Program PWSCF v.7.4.1`` (``.pwo:2``); every text MACE prints is read from the code at run time; the stored
names are ``read.extract``'s non-None keys (``tests/test_queue_callback_codes.py``), the GUI is compared with the
database.

Cases 2a and 10 were strict xfails of their own items until FIX-P1's one parent-values builder in
``mace/codes/cli.py`` (``follow_up_values``; ``reviews/TRIAGE-CODE.md`` "Round two", FABLE-CODE-3 5.2 #1, #2, #18;
PS-ROUTE D-2, D-4) fixed them, and both are plain tests now: a QE child takes its parent's functional and dispersion
and carries only the values the parent was given, not the ones the parent's writer computed (case 2a); a failed
parent (F05c, INPUT_ERROR) is refused as a source with ``PARENT_NOT_COMPLETED`` (case 10).
"""
import dataclasses
import gzip
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import pytest

import qe_cells as cells
from array_helpers import callback, rows
from conftest import REPO_ROOT
from fake_slurm import FakeSlurm
from helpers import mace_env

# the output names of the two derived definitions of mace/properties/defs/magnetic_order.py (UXR2 wave 4,
# MAG-g): a spin-polarized run stores some of them beside the code's own keys (test_mag_g_extract.py)
MAG_DERIVED = {"magnetic_total_moment_mub", "magnetic_absolute_moment_mub", "magnetic_site_moments",
                "magnetic_max_site_moment_mub", "magnetic_state_reached", "magnetic_order_intended",
                "magnetic_ordering_id", "magnetic_order_kept", "magnetic_order_details",
                "magnetic_space_group_without_moments", "magnetic_energy_vs_fm_mev"}

MACE_CLI = REPO_ROOT / "mace_cli"
QE_DATA = REPO_ROOT / "tests" / "data" / "qe"
MANIFEST = json.loads((QE_DATA / "MANIFEST.json").read_text())["fixtures"]
GOLDEN = QE_DATA / "golden_inputs"
TIMEOUT = 300
#: tests/test_submit_code_inputs.py's minimal NC pseudopotential for F27's ``Si 28.085000 Si_std.upf`` (pseudo_dir
#: './pseudo'): submission makes the hand-written input's sidecar from it (QC13)
SI_UPF = '<UPF version="2.0.1">\n<PP_HEADER element="Si" pseudo_type="NC" z_valence="4.0"/>\n</UPF>\n'
#: the stored anchor of every replayed run: the total energy with its D3 term (``read.extract``), Ha; the fixtures
#: print it in Ry to 8 decimals, so 1e-8 Ry / 2 = 5e-9 Ha is the printed precision
ANCHOR = "total_energy_plus_d3_au"
ANCHOR_TOL = 5e-9


def _ase():
    return pytest.importorskip("ase", reason="mace convert reads CIF files with ASE")


def classes(fixture):
    """The classes PQ-H0 recorded for ``fixture`` (tests/data/qe/MANIFEST.json, V2)."""
    return MANIFEST[fixture]["classes"]


# --- the cases -------------------------------------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class Case:
    material: str                   # the CIF's name, so the material id
    factory: object                 # PQ-B's golden structure (tests/qe_cells.py)
    kind: str                       # SP or OPT
    d: int                          # --dimensionality
    method: tuple                   # (functional, dispersion) typed, or () for QE's default
    values: dict                    # the user values, as their generated flags
    fixture: str                    # the PQ-H0 run replayed
    anchor_ha: float = None         # the fixture's final total energy in Ha (None: no properties stored)


CASES = {
    # F05 (OPT_CONVERGED): PBE, no dispersion, 90 Ry (F05_diamond_vcrelax.pwi:15, no vdw_corr, no input_dft);
    # .pwo:828 "!    total energy              =     -24.07583790 Ry" → -24.07583790 / 2 = -12.03791895 Ha
    "vcrelax_3d": Case("diamond", cells.diamond_primitive, "OPT", 3, ("PBE", "none"), {"qe.ecutwfc": 90.0},
                       "F05_diamond_vcrelax", -12.03791895),
    # F08b (OPT_CONVERGED): PBE-D3 (F08b_hbn_vcrelax_2dxy.pwi:19 vdw_corr = 'dft-d3'), PQ-B's hbn_vcrelax_2dxy 96 Ry;
    # .pwo:1181 "!    total energy              =     -26.82807291 Ry" → -26.82807291 / 2 = -13.414036455 Ha
    "vcrelax_2d": Case("hBN", cells.hbn_monolayer, "OPT", 2, ("PBE", "D3BJ"), {"qe.ecutwfc": 96.0},
                       "F08b_hbn_vcrelax_2dxy", -13.414036455),
    # F09 (COMPLETED): HSE06-D3 (F09_hbn_hse06_2d.pwi:16-17), PQ-B's hbn_hse06_sp 84 Ry, k 6 6 1; no XML;
    # .pwo:460 "!!   total energy              =     -26.54271249 Ry" → -26.54271249 / 2 = -13.271356245 Ha
    "sp_2d": Case("hBN", cells.hbn_monolayer, "SP", 2, (), {"qe.ecutwfc": 84.0, "kmesh.grid": (6, 6, 1)},
                  "F09_hbn_hse06_2d", -13.271356245),
    # F24_v20 (COMPLETED): PBE-D3 (F24_polyacetylene_v20.pwi:17), PQ-B's pa_sp 82 Ry; no XML;
    # .pwo:304 "!    total energy              =     -26.43204770 Ry" → -26.43204770 / 2 = -13.21602385 Ha
    "sp_1d": Case("polyacetylene", cells.polyacetylene, "SP", 1, ("PBE", "D3BJ"), {"qe.ecutwfc": 82.0},
                  "F24_polyacetylene_v20", -13.21602385),
    # F24_vc_x (OPT_MAXSTEP): PBE-D3 (F24_polyacetylene_vc_x.pwi:19-21 vdw_corr = 'dft-d3', dftd3_version = 4),
    # 90 Ry (:15) and nstep = 2 (:11; MACE's own default 400 is a user value here, decision 58); no properties
    "opt_1d": Case("polyacetylene", cells.polyacetylene, "OPT", 1, ("PBE", "D3BJ"),
                   {"qe.ecutwfc": 90.0, "opt.max_steps": 2}, "F24_polyacetylene_vc_x"),
}


# --- the children ----------------------------------------------------------------------------------------------------

def site_text(root):
    """One site file for convert, submit and the callback: the job-script fixture site (srun, no module purge,
    tests/test_submitqe_template.py) and the goldens' user pseudopotential folder (synthetic UPFs,
    tests/test_cli_code_qe.py ``user_site``)."""
    from test_cli_code_qe import user_site
    from test_submitqe_template import FIXTURE_SITE
    return FIXTURE_SITE + user_site(root)


def chain_env(root, fake):
    """Every child's environment: the fake SLURM's (its tools first on PATH, no SLURM_* variable), HOME and the XDG
    folders under ``root``, the machine's site, module and SLURM settings dropped, an isolated site file and the
    suite's pseudopotential root (tests/conftest.py); no dev fakes, no color variables."""
    env = mace_env(root, USER="tester")
    env.update({k: v for k, v in fake.env.items() if k.startswith("FAKE_SLURM_")})
    env["PATH"] = fake.env["PATH"]
    for k in ("PYTHONPATH", "MACE_HOME", "MACE_DEV_FAKE_CODES", "COLORTERM", "TERM", "NO_COLOR", "MACE_DB_PATH",
              "MACE_WORKFLOW_ID", "MACE_PLANLESS_PROGRESSION", "MACE_CONTEXT_DIR", "MACE_ISOLATION_MODE",
              "MACE_RECOVER_MAX_AGE_DAYS"):
        env.pop(k, None)
    assert not [k for k in env if k.startswith("SLURM_")]
    site = root / "site.toml"
    if not site.is_file():
        site.write_text(site_text(root), encoding="utf-8")
    env["MACE_SITE_CONFIG"] = str(site)
    env["MACE_QE_PSEUDO_ROOT"] = os.environ["MACE_QE_PSEUDO_ROOT"]
    return env


def mace(env, *args, cwd):
    proc = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", *args], cwd=str(cwd), env=env,
                          capture_output=True, text=True, timeout=TIMEOUT)
    return proc, proc.stdout + proc.stderr


@dataclasses.dataclass
class Chain:
    root: Path
    work: Path
    fake: FakeSlurm
    env: dict
    name: str = ""
    texts: list = dataclasses.field(default_factory=list)
    job_id: str = ""
    callback_text: str = ""

    @property
    def inp(self):
        return self.work / (self.name + ".pwi")

    @property
    def out(self):
        return self.work / (self.name + ".pwo")

    @property
    def db(self):
        return self.work / "materials.db"          # the tracked route's database: ./materials.db

    def sidecar(self):
        return json.loads((self.work / (self.name + ".mace.json")).read_text(encoding="utf-8"))

    def run(self, *args):
        proc, text = mace(self.env, *args, cwd=self.work)
        self.texts.append(text)
        return proc, text


def new_chain(root, folder="run"):
    root.mkdir(parents=True, exist_ok=True)
    fake = FakeSlurm(root / "fs")
    work = root / folder
    work.mkdir(parents=True, exist_ok=True)
    return Chain(root, work, fake, chain_env(root, fake))


def convert(c, source, kind, d, method, values):
    """``mace convert --code qe --batch`` of ``source`` in ``c.work``; the run name from the one new sidecar."""
    from test_cli_code_qe import flags_for
    before = set(c.work.glob("*.mace.json"))
    args = ["convert", "--code", "qe", "--batch", "--calc-type", kind]
    if d is not None:
        args += ["--dimensionality", str(d)]
    if method:
        args += ["--method-functional", method[0], "--method-dispersion", method[1]]
    proc, text = c.run(*args, str(source), *flags_for("qe", kind, values))
    assert proc.returncode == 0, text[-4000:]
    (side,) = set(c.work.glob("*.mace.json")) - before
    c.name = side.name[:-len(".mace.json")]
    return proc


def keys_of(pwi):
    """``nat``, the species labels and ``calculation`` of a pw.x input (its own text, read here)."""
    text = Path(pwi).read_text()
    nat = int(re.search(r"(?mi)^\s*nat\s*=\s*(\d+)", text).group(1))
    calc = re.search(r"(?mi)^\s*calculation\s*=\s*'([^']+)'", text)
    block = text.split("ATOMIC_SPECIES", 1)[1].splitlines()[1:]
    species = []
    for line in block:
        words = line.split()
        if len(words) < 3 or not re.match(r"^[A-Z][a-z]?\d*$", words[0]):
            break
        species.append(words[0])
    return nat, sorted(species), calc.group(1) if calc else "scf"       # INPUT_PW: calculation's default 'scf'


def assert_pairs_with(c, fixture):
    """§1.2: the converted input keeps its fixture's ``nat``, species and ``calculation`` (else a §6 stop)."""
    assert keys_of(c.inp) == keys_of(QE_DATA / fixture / (fixture + ".pwi")), (c.inp.read_text(), fixture)


def assert_fake_sbatch(c):
    """§M: the fake's ``sbatch`` is the one a child finds first (a real job is never submitted)."""
    assert shutil.which("sbatch", path=c.env["PATH"]) == str(c.fake.bindir / "sbatch")


def submit(c):
    """``mace submit --track <name>.pwi``: one row, submitted, the fake's job id."""
    assert_fake_sbatch(c)
    proc, text = c.run("submit", "--track", c.inp.name)
    assert proc.returncode == 0, text[-4000:]
    (record,) = c.fake.records()
    c.job_id = str(record["id"])
    (row,) = rows(c.db).values()
    assert (row["status"], row["code"], str(row["slurm_job_id"])) == ("submitted", "qe", c.job_id), row
    return row["calc_id"]


def fresh(path, data):
    """``path`` written with an mtime after the row's submission (the stale-end guard, manager.py)."""
    path.write_bytes(data)
    t = time.time() + 2
    os.utime(path, (t, t))


def replay(c, fixture):
    """The job's run of pw.x: the fixture's output as ``<name>.pwo``, its XML (gunzipped) as ``<name>.xml``."""
    folder = QE_DATA / fixture
    fresh(c.out, (folder / (fixture + ".pwo")).read_bytes())
    xml = folder / (fixture + ".xml.gz")
    if xml.is_file():
        fresh(c.work / (c.name + ".xml"), gzip.decompress(xml.read_bytes()))


def complete(c, state="COMPLETED"):
    """The job script's last line: ``manager.py --callback-mode completion`` in the run folder, the fake's sacct
    giving the job's state and an End a few minutes ago (never a fixed date: STALE_END_DAYS, manager.py)."""
    end = (datetime.now() - timedelta(minutes=5)).replace(microsecond=0).isoformat()
    c.fake.remove_record(c.job_id)                  # the job has left the queue
    c.fake.update(sacct={c.job_id: [[c.job_id, state, end]]})
    env = {k: v for k, v in c.env.items()}
    cb = callback(env, c.work, c.db, mode="completion", extra_env={"MACE_DB_PATH": str(c.db)}, timeout=TIMEOUT)
    text = cb.stdout + cb.stderr
    c.texts.append(text)
    c.callback_text = text
    assert cb.returncode == 0, text[-6000:]
    return text


def chain(root, case):
    """CIF → convert → submit --track → replay → callback, for ``CASES[case]``; (chain, calc id)."""
    from test_cli_code_qe import p1_cif
    k = CASES[case]
    c = new_chain(root)
    cif = p1_cif(k.factory(), c.work / (k.material + ".cif"))
    convert(c, cif.name, k.kind, k.d, k.method, k.values)
    assert_pairs_with(c, k.fixture)
    calc_id = submit(c)
    replay(c, k.fixture)
    complete(c)
    return c, calc_id


# --- assertions A-E --------------------------------------------------------------------------------------------------

def stored(db, calc_id):
    """{name: (value, text, unit, category, blob)} of the run's ``properties`` and ``property_blobs`` rows."""
    with sqlite3.connect(str(db)) as conn:
        got = {r[0]: (r[1], r[2], r[3], r[4], False) for r in conn.execute(
            "SELECT property_name, property_value, property_value_text, property_unit, property_category "
            "FROM properties WHERE calc_id = ?", (calc_id,))}
        got.update({r[0]: (None, r[1], r[2], r[3], True) for r in conn.execute(
            "SELECT property_name, property_value_text, property_unit, property_category FROM property_blobs "
            "WHERE calc_id = ?", (calc_id,))})
    return got


def file_names(db, calc_id):
    with sqlite3.connect(str(db)) as conn:
        return sorted(r[0] for r in conn.execute("SELECT file_name FROM files WHERE calc_id = ?", (calc_id,)))


def extracted_names(out, material_id, calc_id):
    """The keys PQ-C's reader gives ``out`` a value for (the store keeps exactly these)."""
    from mace.codes.qe import read
    return sorted(k for k, v in read.extract(Path(out), material_id, calc_id).items() if v is not None)


def same_path(c, recorded, path):
    return (c.db.parent / str(recorded)).resolve() == Path(path).resolve()


def has_ase():
    try:
        import ase  # noqa: F401
    except ImportError:
        return False
    return True


def assert_row(c, calc_id, status="completed", error_type=None):
    """A: the run's row as the callback leaves it."""
    row = rows(c.db)[calc_id]
    side = c.sidecar()
    assert row["status"] == status, c.callback_text[-4000:]
    assert row["code"] == "qe"
    # V2: every replayed .pwo's line 2, "     Program PWSCF v.7.4.1 starts on ..."
    assert row["code_version"] == "7.4.1"
    assert row["material_id"] == side["material_id"]
    assert str(row["slurm_job_id"]) == c.job_id
    assert row["method_json"] == side["run"]["method_json"]
    assert row["error_type"] == error_type
    return row


def assert_properties(c, calc_id, anchor_ha):
    """B: the stored names are the reader's non-None keys; the anchor energy is the fixture's line."""
    row = rows(c.db)[calc_id]
    assert same_path(c, row["output_file"], c.out) and Path(str(row["output_file"])).name == c.out.name
    got = stored(c.db, calc_id)
    want = extracted_names(c.out, row["material_id"], calc_id)
    derived = set(got) & MAG_DERIVED
    assert want and sorted(set(got) - derived) == want
    assert derived <= {"magnetic_total_moment_mub", "magnetic_absolute_moment_mub", "magnetic_site_moments",
                       "magnetic_max_site_moment_mub", "magnetic_state_reached"}, sorted(derived)
    print("anchor %s: stored %r Ha, fixture %r Ha" % (c.name, got[ANCHOR][0], anchor_ha))
    assert got[ANCHOR][0] == pytest.approx(anchor_ha, abs=ANCHOR_TOL)


def assert_files(c, calc_id):
    """C: the ``files`` rows are the run folder's ``<name>.*``, with the final structure files where ASE is."""
    if has_ase():
        assert (c.work / (c.name + ".final.cif")).is_file() and (c.work / (c.name + ".final.extxyz")).is_file()
    else:
        assert "ASE is not installed" in c.callback_text, c.callback_text[-3000:]
    assert file_names(c.db, calc_id) == sorted(p.name for p in c.work.glob(c.name + ".*"))


def view(c, path):
    from mace.gui import properties_routes as P
    from test_property_parity import St
    return P.run_view(St(c.root), path)


def assert_gui(c, calc_id, rows_too=True, mace_written=True):
    """D: ``GET properties/run?path=<name>.pwo`` (``run_view``) is the database's run: its rows with the same
    name, value, unit and category and no other row; the views of QE's property kinds; the run strip from the row."""
    from mace import codes
    from mace.properties import registry
    v = view(c, c.out)
    assert v["state"] == "db", v
    assert v["code"] == "qe" and v["calc"]["calc_id"] == calc_id
    assert v["views"] == registry.views_for(codes.get("qe").capabilities.property_kinds)
    row = rows(c.db)[calc_id]
    strip = v["run_info"]
    assert strip["label"] == codes.entry("qe").label and strip["version"] == row["code_version"] == "7.4.1"
    method = json.loads(row["method_json"])["name"] if row["method_json"] else None
    assert strip["method"] == method
    settings = json.loads(row["settings_json"])
    if mace_written:
        # §1.6 (REV-W18's condition): a neutral run MACE wrote stores the number 0 for its charge, never NULL
        assert isinstance(settings.get("charge"), (int, float)) and settings["charge"] == 0, settings.get("charge")
    assert strip["charge"] in (0, None)
    assert strip["notes"] == list((settings.get("qe") or {}).get("notes") or [])
    if not rows_too:
        return v
    got = stored(c.db, calc_id)
    shown = {}
    for r in v["rows"]:
        assert r["calc_id"] == calc_id, r
        assert r["name"] not in shown, r["name"]
        shown[r["name"]] = r
    assert sorted(shown) == sorted(got)
    for name, (value, text, unit, category, blob) in got.items():
        r = shown[name]
        if value is not None:
            assert r["value"] == value, name
        elif r["value"] is not None:                    # a JSON value inline, or a text value as stored
            assert r["value"] == (json.loads(text) if r["json"] else text), name
        if unit:
            assert r["unit"] == unit, name
        if category:
            assert r["category"] == category, name
        assert r["blob"] == blob, name
    return v


def assert_nothing_else(c, sbatch=1):
    """E: ``sbatch`` called once per submission, CRYSTAL's handler never ran, no traceback in any child."""
    assert len(c.fake.calls("sbatch")) == sbatch
    assert "Handling completed calculation" not in c.callback_text
    for text in c.texts:
        assert "Traceback" not in text, text[-6000:]


def assert_chain(c, calc_id, anchor_ha):
    assert_row(c, calc_id)
    assert_properties(c, calc_id, anchor_ha)
    assert_files(c, calc_id)
    assert_gui(c, calc_id)
    assert_nothing_else(c)


# --- 1: the 3D vc-relax, and its finished run shared by cases 2 and 2a --------------------------------------------

_DONE = {}


@pytest.fixture
def finished_vcrelax(tmp_path_factory):
    """Case 1's chain, run once per test process (cases 1, 2 and 2a read it; nothing writes to it after)."""
    if "vcrelax_3d" not in _DONE:
        _ase()
        _DONE["vcrelax_3d"] = chain(tmp_path_factory.mktemp("vcrelax_3d"), "vcrelax_3d")
    return _DONE["vcrelax_3d"]


#: the child that asks which scheduler backend ``auto`` picks (mace/submission/scheduler/__init__.py ``for_site``)
SCHEDULER_PROBE = ("import sys; sys.path.insert(0, sys.argv[1]); from mace.submission import scheduler; "
                   "print(scheduler.for_site().name, scheduler.get('none').available()[0])")


def assert_auto_is_the_fake_slurm(c):
    """§4 step 0 (P5-I, Q-I1 (c)): with the local queue opted in (a writable queue folder, a host name that is no
    login node: P1-B README §3; no SLURM config file, as tests/test_scheduler_local.py names a missing one, so a
    cluster node's /etc/slurm/slurm.conf does not count; PATH the fake's tools and this Python's folder only, so
    another scheduler's tools on the machine, such as a qsub, do not count either), so that ``none`` is available,
    the fake ``sbatch`` first on PATH keeps ``slurm`` the backend ``auto`` chooses; the chains themselves run under
    the suite's default."""
    env = dict(c.env, MACE_LOCAL_QUEUE_DIR=str(c.root / "q"), MACE_HOSTNAME="ws1.example.org",
               MACE_SLURM_CONF_PATHS=str(c.root / "no-slurm.conf"),
               PATH=os.pathsep.join((str(c.fake.bindir), str(Path(sys.executable).parent))))
    env.pop("SLURM_CONF", None)
    proc = subprocess.run([sys.executable, "-c", SCHEDULER_PROBE, str(REPO_ROOT)], cwd=str(c.root), env=env,
                          capture_output=True, text=True, timeout=TIMEOUT)
    assert proc.returncode == 0 and proc.stdout.split() == ["slurm", "True"], proc.stdout + proc.stderr[-3000:]


def test_vcrelax_chain_3d(finished_vcrelax):
    _ase()
    c, calc_id = finished_vcrelax
    assert re.search(r"(?m)^\s*calculation = 'vc-relax'$", c.inp.read_text())
    assert_chain(c, calc_id, CASES["vcrelax_3d"].anchor_ha)
    assert_auto_is_the_fake_slurm(c)


# --- 2, 2a: the SP child of the finished vc-relax ----------------------------------------------------------------

#: F03 (COMPLETED): PBE, no dispersion (F03_diamond_pbe_scf.pwi &SYSTEM :10-21, no input_dft, no vdw_corr; the
#: functional is C_std.upf's, :27); .pwo:260 "!    total energy              =     -24.07574822 Ry"
#: → -24.07574822 / 2 = -12.03787411 Ha
F03_ANCHOR_HA = -12.03787411
#: the origins a same-code child carries from its parent (contracts/MIXED.md §2.5a, QE: "the parent's
#: settings["options"] entries with origin parent/parent-mapped/user")
GIVEN = ("user", "parent", "parent-mapped")


def child_chain(parent, folder):
    """A chain in ``folder`` beside the parent's run folder, its own fake SLURM and ./materials.db."""
    fake = FakeSlurm(parent.root / ("fs-" + folder))
    work = parent.root / folder
    work.mkdir()
    return Chain(parent.root, work, fake, chain_env(parent.root, fake))


def source_of(parent, child):
    return os.path.relpath(parent.out, child.work)            # ../run/<name>.pwo


def child_in_process(parent, folder, typed, monkeypatch):
    """The SP child through the library calls ``mace next`` will make (§1.4): the finished-run source
    (``cli._source``: the final structure, the material id and the parent's ``run.options``), the parent values and
    the method (``cli._resolve_run``; QE has no ``child_parent_values``, so its generic route), the calculation
    (``cli._calc``), the run name (``cli.run_name``) and ``QEBackend.write_input``, in ``folder``."""
    from mace import codes
    from mace.codes import cli
    monkeypatch.setenv("MACE_SITE_CONFIG", parent.env["MACE_SITE_CONFIG"])
    backend = codes.get("qe")
    source, detected, material, options = cli._source(parent.out, "qe", backend)
    n = source.periodicity
    sel, specs_, vals, resolved, refusals, method = cli._resolve_run(backend, "qe", "SP", cli._method_class(backend),
                                                                     n, typed, None, options)
    assert not refusals, refusals
    calc = cli._calc(backend, "qe", "SP", method, specs_, resolved, material)
    structure = cli._structure(source, cli._pbc(detected, n))
    name = cli.run_name(backend, calc, {k: r.value for k, r in resolved.items()}, structure)
    folder.mkdir()
    from mace.codes import parent_run                  # the parent the CLI passes (its sidecar records it)
    return backend.write_input(calc, folder, structure=structure, parent=parent_run.handle(parent.out, material, "qe"),
                               job_name=name)


def assert_same_up_to_translation(got, want, lattice, tol=1e-8):
    """Each ``got[i] - want[i]`` is one translation plus a lattice vector (Å, within ``tol``)."""
    import numpy as np
    cell = np.array(lattice, dtype=float)
    d = np.array(got, dtype=float) - np.array(want, dtype=float)
    d = d - d[0]
    frac = d @ np.linalg.inv(cell)
    rest = (frac - np.round(frac)) @ cell
    assert len(got) == len(want) and np.abs(rest).max() < tol, rest


def test_sp_child_follows_the_parent(finished_vcrelax, tmp_path, monkeypatch):
    _ase()
    from mace import codes
    from mace.codes.qe import read
    from test_cli_code_qe import compare
    parent, parent_id = finished_vcrelax
    assert rows(parent.db)[parent_id]["status"] == "completed"
    c = child_chain(parent, "child")
    # §1.4a (ii): the parent's method typed (PBE, no dispersion); the untyped child is case 2a
    convert(c, source_of(parent, c), "SP", None, ("PBE", "none"), {})
    # beside the CLI's child, so the parent's path relative to each child is the same text
    child_in_process(parent, c.work.parent / "own", {"method.functional": "PBE", "method.dispersion": "none"},
                     monkeypatch)
    compare(c.work, c.work.parent / "own")
    assert_pairs_with(c, "F03_diamond_pbe_scf")
    # §1.5: the parent's given values (MIXED §2.5a) with origin "parent", nothing typed on the child
    mine, theirs = c.sidecar()["run"], parent.sidecar()["run"]
    given = {k: e for k, e in theirs["options"].items() if e.get("origin") in GIVEN and k in mine["options"]}
    assert "qe.ecutwfc" in given
    for key, entry in given.items():
        assert mine["options"][key]["origin"] == "parent" and mine["options"][key]["value"] == entry["value"], key
    assert json.loads(mine["method_json"]) == json.loads(theirs["method_json"])
    # the child's structure is the parent's final structure (the XML's final cell and positions) within 1e-8 Å, up to
    # one rigid translation: the writer places the cell's origin (case 1's input moved the CIF's C 0 0 0 to 0.5 0.5 0.5)
    final = codes.get("qe").final_structure(parent.out)
    written = read.parse_input(c.inp)
    assert written.labels == final.labels
    for got, want in zip(written.cell_A, final.lattice):
        assert got == pytest.approx(want, abs=1e-8)
    assert_same_up_to_translation(written.positions_A, final.positions, final.lattice)
    # the k mesh: the parent's grid (case 1's sidecar run.kmesh), on the child's K_POINTS card
    grid = " ".join(str(n) for n in theirs["kmesh"]["grid"])
    assert re.search(r"(?m)^\s*%s 0 0 0$" % grid, c.inp.read_text())
    assert mine["kmesh"]["grid"] == theirs["kmesh"]["grid"]
    submit(c)
    replay(c, "F03_diamond_pbe_scf")
    complete(c)
    (calc_id,) = rows(c.db)
    assert_chain(c, calc_id, F03_ANCHOR_HA)


def test_sp_child_takes_the_parents_method(finished_vcrelax):
    _ase()
    parent, parent_id = finished_vcrelax
    c = child_chain(parent, "child-untyped")
    convert(c, source_of(parent, c), "SP", None, (), {})
    mine, theirs = c.sidecar()["run"], parent.sidecar()["run"]
    # decision 43 (SPEC_1_1_7.md:62) and contracts/QE.md:619: a follow-up's method is its parent's
    assert json.loads(mine["method_json"]) == json.loads(theirs["method_json"])
    # MIXED §2.5a: only the parent's given entries are carried; a value its writer computed is the child's own
    for key, entry in theirs["options"].items():
        if key in mine["options"] and entry.get("origin") not in GIVEN:
            assert mine["options"][key]["origin"] != "parent", (key, entry, mine["options"][key])


# --- 3: QE's default OPT is atoms only ---------------------------------------------------------------------------

def test_default_hybrid_opt_is_atoms_only(tmp_path):
    _ase()
    from mace.codes.qe import write
    from test_cli_code_qe import p1_cif
    c = new_chain(tmp_path)
    cif = p1_cif(cells.diamond_primitive(), c.work / "diamond.cif")
    proc = convert(c, cif.name, "OPT", 3, (), {"qe.ecutwfc": 90.0})
    text = c.inp.read_text()
    assert re.search(r"(?m)^\s*calculation = 'relax'$", text) and "&CELL" not in text
    assert re.search(r"(?m)^\s*input_dft = 'HSE'$", text)             # QE's default HSE06 (+ D3BJ)
    run = c.sidecar()["run"]
    notes = (run.get("qe") or {}).get("notes") or []
    assert write.NOTE_HYBRID_ATOMS_ONLY in notes or write.NOTE_HYBRID_ATOMS_ONLY in proc.stdout
    assert run["options"]["opt.cell_relax"] == {"origin": "policy", "value": False,
                                                "note": write.NOTE_HYBRID_ATOMS_ONLY}
    # QE's maximum SCF cycles 300 (UX-2 §2; MARCUS_RULINGS round 52 Q3 (b)); MACE's former 16 x 100 before it
    assert re.search(r"(?m)^\s*electron_maxstep = 300$", text)
    # §1.6: the converted route records a neutral run's charge as the number 0 (REV-W18's condition, FIX-W18d)
    assert isinstance(run.get("charge"), (int, float)) and run["charge"] == 0, run.get("charge")
    assert c.fake.calls("sbatch") == []
    for t in c.texts:
        assert "Traceback" not in t


# --- 4-6: 2D and 1D --------------------------------------------------------------------------------------------

def test_vcrelax_chain_2d(tmp_path):
    _ase()
    c, calc_id = chain(tmp_path, "vcrelax_2d")
    text = c.inp.read_text()
    assert re.search(r"(?m)^\s*cell_dofree = '2Dxy'$", text) and re.search(r"(?m)^\s*assume_isolated = '2D'$", text)
    assert_chain(c, calc_id, CASES["vcrelax_2d"].anchor_ha)
    # QE.md :370: a 2D cell stores only its in-plane stress components (no out-of-plane row)
    stress = json.loads(stored(c.db, calc_id)["qe_final_stress_gpa"][1])
    assert len(stress) == 2 and all(len(r) == 2 for r in stress), stress


def test_sp_chain_2d_with_qes_default_functional(tmp_path):
    _ase()
    c, calc_id = chain(tmp_path, "sp_2d")
    text = c.inp.read_text()
    assert re.search(r"(?m)^\s*input_dft = 'HSE'$", text) and re.search(r"(?m)^\s*vdw_corr = ", text)
    assert re.search(r"(?m)^\s*6 6 1 0 0 0$", text)
    assert json.loads(c.sidecar()["run"]["method_json"])["name"] == "HSE06"
    assert_chain(c, calc_id, CASES["sp_2d"].anchor_ha)


def n2_pattern():
    from mace.codes.qe import capabilities as caps
    return re.compile(re.escape(caps.N2).replace(re.escape("{v}"), r"[0-9.]+"))


def test_sp_chain_1d(tmp_path):
    _ase()
    c, calc_id = chain(tmp_path, "sp_1d")
    text = c.inp.read_text()
    assert "assume_isolated" not in text                                  # QE.md :201, QC12
    assert re.search(r"(?m)^\s*\d+ 1 1 0 0 0$", text)                     # K_POINTS n1 1 1 (QC12)
    assert_chain(c, calc_id, CASES["sp_1d"].anchor_ha)
    # N2 on the run: the sidecar's notes, the row's settings and the run strip
    notes = c.sidecar()["run"]["qe"]["notes"]
    assert any(n2_pattern().fullmatch(n) for n in notes), notes
    strip = view(c, c.out)["run_info"]
    assert any(n2_pattern().fullmatch(n) for n in strip["notes"]), strip


# --- 7: the 1D OPT at its step limit, through QL-J's recovery --------------------------------------------------

#: F24_polyacetylene_vc_x.pwo:474-477, the last stdout cell (QL-J's V2 source for the new input):
#: "CELL_PARAMETERS (angstrom)" then the three rows below
F24_LAST_CELL = ((2.459887406, 0.0, 0.0), (0.0, 22.840590000, 0.0), (0.0, 0.0, 20.000073000))


def test_opt_chain_1d_maxstep_reaches_recovery(tmp_path):
    _ase()
    from mace.codes.qe import read
    c, calc_id = chain(tmp_path, "opt_1d")
    first = c.inp.with_name(c.inp.name + ".prev1").read_text()
    assert re.search(r"(?m)^\s*calculation = 'vc-relax'$", first) and re.search(r"(?m)^\s*cell_dofree = 'x'$", first)
    assert re.search(r"(?m)^\s*nstep = 2$", first)
    all_rows = rows(c.db)
    assert len(all_rows) == 2, all_rows
    parent = assert_row(c, calc_id, status="resubmitted", error_type=classes("F24_polyacetylene_vc_x")[0])
    assert parent["error_type"] == "OPT_MAXSTEP"
    assert stored(c.db, calc_id) == {}
    (new,) = [r for r in all_rows.values() if r["calc_id"] != calc_id]
    settings = json.loads(new["settings_json"])
    assert new["status"] == "submitted" and new["code"] == "qe" and settings["parent_calc_id"] == calc_id
    assert settings["qe"]["recovery"][-1]["class"] == "OPT_MAXSTEP"
    # QL-J: one resubmission of the run folder's job script through the fake sbatch; the attempt kept as .prev1
    submission, again = c.fake.calls("sbatch")
    assert again["argv"][-1] == c.name + ".sh" and Path(again["cwd"]).resolve() == c.work.resolve()
    assert str(new["slurm_job_id"]) == str(c.fake.records()[-1]["id"]) != c.job_id
    assert parent["output_file"].endswith(c.out.name + ".prev1") and (c.work / (c.out.name + ".prev1")).is_file()
    # the new input: the last geometry (F24_LAST_CELL), cell_dofree and nstep kept
    new_text = c.inp.read_text()
    assert re.search(r"(?m)^\s*cell_dofree = 'x'$", new_text) and re.search(r"(?m)^\s*nstep = 2$", new_text)
    got = read.parse_input(c.inp).cell_A
    for g, w in zip(got, F24_LAST_CELL):
        assert g == pytest.approx(w, abs=1e-8)
    # C: the parent's records follow its files renamed .prev1, each one there
    names = file_names(c.db, calc_id)
    assert c.out.name + ".prev1" in names and c.inp.name + ".prev1" in names
    assert all((c.work / n).is_file() for n in names), names
    # D is not asserted here: the recovered attempt's files are <name>.{pwi,pwo}.prev1 (QE.md :128 "earlier
    # attempts"), which no route maps to a run (run_view gives "no-run"), and the contract does not say it should
    assert_nothing_else(c, sbatch=2)


# --- 8: a hand-written input (QC13) -----------------------------------------------------------------------------

#: F27 (COMPLETED, no XML): .pwo:221 "!    total energy              =     -16.91099711 Ry"
#: → -16.91099711 / 2 = -8.455498555 Ha
F27_ANCHOR_HA = -8.455498555


def test_hand_written_input_chain(tmp_path):
    from mace.codes.qe import foreign
    from mace.core.identity import material_id_from_file
    fixture = "F27_handwritten_default_outdir"
    c = new_chain(tmp_path)
    c.name = fixture
    shutil.copyfile(QE_DATA / fixture / (fixture + ".pwi"), c.inp)
    (c.work / "pseudo").mkdir()
    (c.work / "pseudo" / "Si_std.upf").write_text(SI_UPF)          # F27: pseudo_dir = './pseudo'
    calc_id = submit(c)
    side = c.sidecar()
    assert side["run"]["qe"]["foreign_input"] is True and c.inp.with_suffix(".pseudo.sha256").is_file()
    assert side["material_id"] == material_id_from_file(str(c.inp))
    assert side["material_id_note"] == foreign.MATERIAL_ID_NOTE
    replay(c, fixture)
    complete(c)
    row = assert_row(c, calc_id)
    assert json.loads(row["flags_json"]).get("hand_written") is True
    assert_properties(c, calc_id, F27_ANCHOR_HA)
    assert_files(c, calc_id)
    assert_gui(c, calc_id, mace_written=False)
    assert_nothing_else(c)


# --- 9: PQ-B's golden input without ASE ------------------------------------------------------------------------

def test_golden_input_chain_without_ase(tmp_path):
    """PQ-B's golden ``diamond_vcrelax`` (job.* renamed), F05 replayed: the CI-exact lane (no ASE) runs submit →
    callback → DB → GUI too. The golden is PBE-D3BJ (PQ-B's default dispersion, DECISIONS) and F05 ran plain PBE:
    the stored rows are the reader's, the anchor the printed total."""
    c = new_chain(tmp_path)
    c.name = "diamond_golden"
    for p in (GOLDEN / "diamond_vcrelax").iterdir():
        shutil.copyfile(p, c.work / p.name.replace("job", c.name, 1))
    assert_pairs_with(c, "F05_diamond_vcrelax")
    calc_id = submit(c)
    replay(c, "F05_diamond_vcrelax")
    complete(c)
    assert_chain(c, calc_id, CASES["vcrelax_3d"].anchor_ha)


# --- 10: a failed parent is not a source -----------------------------------------------------------------------

def test_a_failed_parent_is_refused(tmp_path):
    _ase()
    from mace import codes
    from mace.codes import handoff
    from test_cli_code_qe import p1_cif
    k = CASES["vcrelax_3d"]
    c = new_chain(tmp_path)
    cif = p1_cif(k.factory(), c.work / (k.material + ".cif"))
    convert(c, cif.name, k.kind, k.d, k.method, k.values)
    calc_id = submit(c)
    # F05c (INPUT_ERROR, MANIFEST "F05 without &CELL"): the same vc-relax stopped by pw.x at its input
    replay(c, "F05c_vcrelax_no_cell")
    complete(c)
    assert_row(c, calc_id, status="failed", error_type=classes("F05c_vcrelax_no_cell")[0])
    child = child_chain(c, "child")
    proc, text = child.run("convert", "--code", "qe", "--batch", "--calc-type", "SP", "--method-functional", "PBE",
                           "--method-dispersion", "none", source_of(c, child))
    want = handoff.PARENT_NOT_COMPLETED.format(parent=codes.get("qe").label, job=c.name, status="failed")
    assert proc.returncode == 2 and want in proc.stderr, text[-3000:]
    assert not list(child.work.glob("*.pwi"))
