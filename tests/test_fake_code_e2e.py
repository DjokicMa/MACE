"""A CRYSTAL OPT hands its structure to a development fake code, end to end (P8-J1; CODES §6 G5-G6, §13).

Two legs, because no ``mace_cli`` route reaches a non-CRYSTAL step in 1.1.7 (P8-E's workflow spec
refuses one):

* leg A, the CRYSTAL OPT: the example suite's deck through ``mace_cli submit --track`` with the fake
  SLURM of ``tests/fake_slurm.py`` (which records ``sbatch``), the suite's own OPT output put in the job
  folder, ``sacct`` saying COMPLETED, and the real job callback (``mace/queue/manager.py``) completing
  the row in the temporary database the job script names (``MACE_DB_PATH``);
* leg B, the fake child: ``tests/fake_chain.py`` in its own interpreter (``python -I``), with the fakes
  registered submittable in that process only (Q9): ``check_handoff``, the fake's ``write_input``, the
  test job fragment ``tests/data/fake_code/fake_job.sh`` recorded by the fake ``sbatch`` and run, the
  output read back by ``classify``/``facts``/``extract`` and stored under the parent's material.

Refusal texts are never copied here: each is compared with what ``offer()`` (or the module's own
constant) gives in this process at run time. ``MACE_DEV_FAKE_CODES`` is set only in a child's env.
"""
import json
import lzma
import os
import re
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from array_helpers import callback, rows
from conftest import REPO_ROOT
from fake_code import dev_fakes  # noqa: F401 (a fixture)
from fake_slurm import FakeSlurm
from mace import codes
from mace.codes import base, devfakes, listing
from mace.codes import handoff as codes_handoff
from mace.core.calculation import CalculationSpec, intent_of
from mace.core.run import RunHandle
from mace.core.structure import Structure
from mace.methods import descriptor

pytestmark = pytest.mark.xdist_group("fake_e2e")

MACE_CLI = REPO_ROOT / "mace_cli"
DRIVER = REPO_ROOT / "tests" / "fake_chain.py"
SUITE = REPO_ROOT / "examples" / "suite"
DIAMOND_OPT = SUITE / "2-dense-3d" / "diamond" / "OPT"
DIAMOND_SP = SUITE / "2-dense-3d" / "diamond" / "SP"
GRAPHENE_OPT = SUITE / "3-slab-2d" / "graphene" / "OPT"
# leg B's fake SLURM numbers its jobs from here, away from leg A's (calculations.slurm_job_id is UNIQUE)
LEG_B_FIRST_ID = 7000
TIMEOUT = 600


# --- the environment and the two legs --------------------------------------------------------------

def _env(root, fake):
    """The fake SLURM's environment with a private HOME and XDG folders under ``root``; no PYTHONPATH,
    no dev switch, no color variables."""
    env = dict(fake.env)
    for name in ("home", "xdg", "cache", "state"):
        (root / name).mkdir(parents=True, exist_ok=True)
    env.update(HOME=str(root / "home"), XDG_CONFIG_HOME=str(root / "xdg"), XDG_CACHE_HOME=str(root / "cache"),
               XDG_STATE_HOME=str(root / "state"), USER="tester", MACE_HOSTNAME="dev-amd20.hpcc.msu.edu")
    for k in ("PYTHONPATH", "MACE_HOME", "COLORTERM", "TERM", "NO_COLOR", "MACE_DEV_FAKE_CODES"):
        env.pop(k, None)
    return env


def _ok(p):
    assert p.returncode == 0, p.stdout[-6000:] + p.stderr[-4000:]
    return p


def _suite_id(deck):
    """The example suite's material id of ``deck`` (examples/suite/MANIFEST.json)."""
    rel = deck.relative_to(SUITE).as_posix()
    manifest = json.loads((SUITE / "MANIFEST.json").read_text())
    for arch in manifest["archetypes"]:
        for entry in arch["entries"]:
            if rel in json.dumps(entry):
                return entry["id"]
    raise AssertionError("%s is not in the suite manifest" % rel)


def leg_a(root, src, stem):
    """The CRYSTAL OPT: ``mace_cli submit --track`` with fake SLURM, the suite output placed, sacct
    COMPLETED, the real completion callback. Returns the fake SLURM, the env, the database and the row."""
    fake = FakeSlurm(root / "fs_a")
    env = _env(root, fake)
    work = root / "opt"
    work.mkdir()
    shutil.copy(src / (stem + ".d12"), work / (stem + ".d12"))
    _ok(subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "submit", "--track", stem + ".d12"],
                       cwd=str(work), env=env, capture_output=True, text=True, timeout=TIMEOUT))
    (sb,) = fake.calls("sbatch")
    m = re.search(r'^export MACE_DB_PATH="([^"]+)"$', sb["script_text"], re.M)
    assert m, sb["script_text"][-3000:]
    db = Path(m.group(1))
    (row,) = rows(db).values()
    assert row["status"] == "submitted" and row["calc_type"] == "OPT", row
    out = Path(row["input_file"]).with_suffix(".out")
    out.write_bytes(lzma.decompress((src / (stem + ".out.xz")).read_bytes()))
    job = row["slurm_job_id"]
    fake.remove_record(job)
    fake.update(sacct={job: [[job, "COMPLETED", "2026-11-02T12:00:00"]]})
    cb = callback(env, out.parent, db, mode="completion", extra_env={"MACE_DB_PATH": str(db)})
    assert cb.returncode == 0, cb.stdout[-4000:] + cb.stderr[-2000:]
    row = rows(db)[row["calc_id"]]
    assert row["status"] == "completed", cb.stdout[-4000:]
    return {"root": root, "fake": fake, "env": env, "db": db, "row": row, "sbatch": sb, "out": out}


def parent_of(row, code="crystal"):
    """The ``RunHandle`` dict of a stored row."""
    deck = Path(row["input_file"])
    return RunHandle(row["material_id"], code=code, work_dir=row["work_dir"] or str(deck.parent),
                     job_name=deck.stem, calc_id=row["calc_id"]).to_dict()


def copy_db(src, dst):
    """A consistent copy of a SQLite database (the backup API, so nothing waits in a WAL file)."""
    a, b = sqlite3.connect(str(src)), sqlite3.connect(str(dst))
    try:
        a.backup(b)
    finally:
        a.close()
        b.close()
    return dst


def leg_b_env(tmp_path):
    fake = FakeSlurm(tmp_path / "fs_b", state={"next_id": LEG_B_FIRST_ID})
    return fake, _env(tmp_path, fake)


def drive(tmp_path, env, request, tag="req"):
    """Run the driver on ``request``; its one JSON summary line."""
    path = tmp_path / (tag + ".json")
    path.write_text(json.dumps(request))
    p = _ok(subprocess.run([sys.executable, "-I", str(DRIVER), str(path)], cwd=str(tmp_path), env=env,
                           capture_output=True, text=True, timeout=TIMEOUT))
    lines = p.stdout.strip().splitlines()
    assert len(lines) == 1, p.stdout[-3000:]
    return json.loads(lines[0])


def child(code, kind, method, **settings):
    return {"code": code, "calc_type": kind, "method": method, "settings": settings}


def chain_request(parent, kid, work_dir, job_name, **extra):
    req = {"action": "chain", "parent": parent, "child": kid, "work_dir": str(work_dir), "job_name": job_name}
    req.update(extra)
    return req


def schema_of(db):
    with sqlite3.connect(str(db)) as conn:
        tables = sorted(r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'"))
        return tables, conn.execute("PRAGMA user_version").fetchone()[0]


def properties_of(db, calc_id):
    with sqlite3.connect(str(db)) as conn:
        conn.row_factory = sqlite3.Row
        return {r["property_name"]: dict(r) for r in conn.execute(
            "SELECT * FROM properties WHERE calc_id = ?", (calc_id,))}


def deck_pbc(deck):
    """pbc as the written fake deck holds it (a lattice vector or None per axis)."""
    doc = json.loads(Path(deck).read_text())
    return [v is not None for v in doc["structure"]["lattice"]]


def _same_geometry(a, b):
    return all(a[k] == b[k] for k in ("numbers", "positions", "lattice"))


@pytest.fixture(scope="module")
def diamond(tmp_path_factory):
    """Leg A on the suite's diamond OPT, once for the module (each test copies its database)."""
    return leg_a(tmp_path_factory.mktemp("diamond_a"), DIAMOND_OPT, "diamond_opt")


def _fake_sp(diamond, tmp_path, env, db=None, job_name="dia_fake_sp", **extra):
    req = chain_request(parent_of(diamond["row"]), child("fake", "SP", "PBE"), tmp_path / "fake_sp", job_name,
                        db=None if db is None else str(db), **extra)
    return drive(tmp_path, env, req, tag=job_name)


def _children():
    """Pids of this process's live children."""
    me, out = os.getpid(), set()
    for d in Path("/proc").iterdir():
        if d.name.isdigit():
            try:
                if int((d / "stat").read_text().rsplit(")", 1)[1].split()[1]) == me:
                    out.add(int(d.name))
            except (OSError, IndexError, ValueError):
                continue
    return out


_BEFORE = {"pids": set()}


@pytest.fixture(autouse=True, scope="module")
def _children_before():
    """Children this process already had before the module: under xdist an earlier test file on the same
    worker may leave a long-lived helper (plotly's kaleido server), which is not this module's. Module
    scope and autouse: it is set up before the module's other fixtures, so a child left by leg A (the
    module fixture ``diamond``) is still caught (tests/test_fake_code_e2e_leftover.py)."""
    _BEFORE["pids"] = _children()
    yield


def _assert_clean(tmp_path, *summaries):
    """No process of this test is left (a child of this process that the test started, or one that names
    ``tmp_path`` or runs in it, as a job's background process would) and every path the driver wrote is
    under ``tmp_path``."""
    me, mine, named = os.getpid(), [], []
    for d in Path("/proc").iterdir():
        if not d.name.isdigit() or int(d.name) == me or int(d.name) in _BEFORE["pids"]:
            continue
        try:
            ppid = int((d / "stat").read_text().rsplit(")", 1)[1].split()[1])
            cmd = (d / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
        except (OSError, IndexError, ValueError):
            continue                       # gone meanwhile
        try:
            cwd = os.readlink(str(d / "cwd"))
        except OSError:
            cwd = ""                       # another user's process
        if ppid == me:
            mine.append(cmd)
        if str(tmp_path) in cmd or (cwd + os.sep).startswith(str(tmp_path) + os.sep):
            named.append(cmd)
    assert mine == [] and named == [], (mine, named)
    root = str(tmp_path) + os.sep
    for s in summaries:
        for key in ("deck", "script", "out"):
            if s.get(key):
                assert s[key].startswith(root), (key, s[key])
        for p in s.get("written", []):
            assert p.startswith(root), p


# --- 1. CRYSTAL OPT -> fake SP (3D) ----------------------------------------------------------------

def test_opt_to_fake_sp_3d(diamond, tmp_path):
    opt = diamond["row"]
    assert opt["material_id"] == _suite_id(DIAMOND_OPT / "diamond_opt.d12")
    assert len(diamond["fake"].calls("sbatch")) == 1                     # leg A: one sbatch
    db = copy_db(diamond["db"], tmp_path / "materials.db")
    before = schema_of(db)
    fake_b, env = leg_b_env(tmp_path)
    s = _fake_sp(diamond, tmp_path, env, db=db)
    assert s["verdict"]["status"] == "ok", s["verdict"]
    deck = json.loads(Path(s["deck"]).read_text())
    assert _same_geometry(deck["structure"], s["parent_structure"])
    (sb,) = fake_b.calls("sbatch")                                       # leg B: one sbatch
    assert sb["script"] == s["script"] and sb["script_text"] == Path(s["script"]).read_text()
    assert s["job_id"] == str(LEG_B_FIRST_ID) and s["job_rc"] == 0, s.get("job_stderr")
    assert s["classify"] == ["completed", None]
    got = rows(db)
    assert set(got) == {opt["calc_id"], s["calc_id"]}
    sp = got[s["calc_id"]]
    assert (sp["calc_type"], sp["status"], sp["material_id"], sp["prerequisite_calc_id"]) == (
        "SP", "completed", opt["material_id"], opt["calc_id"])
    assert sp["slurm_job_id"] == s["job_id"] and sp["output_file"] == s["out"]
    assert json.loads(sp["settings_json"])["code"] == "fake"
    # the energy fake_job.sh writes: -1 eV per atom of the structure it ran (the notional rule of
    # tests/fake_code.py's SCRIPT and of the devfakes' run_fake), stored as extract() read it
    energy = -1.0 * len(deck["structure"]["numbers"])
    assert s["output"]["energy_ev"] == energy and s["stored"] == {"energy_ev": energy}
    prop = properties_of(db, s["calc_id"])["energy_ev"]
    assert (prop["material_id"], prop["property_value"], prop["property_unit"]) == (opt["material_id"], energy, "eV")
    assert schema_of(db) == before
    _assert_clean(tmp_path, s)


# --- 2. a slab keeps its pbc -----------------------------------------------------------------------

def test_2d_keeps_pbc(tmp_path):
    a = leg_a(tmp_path / "a", GRAPHENE_OPT, "graphene_opt")
    assert a["row"]["material_id"] == _suite_id(GRAPHENE_OPT / "graphene_opt.d12")
    fake_b, env = leg_b_env(tmp_path)
    req = chain_request(parent_of(a["row"]), child("fake", "SP", "PBE"), tmp_path / "fake_sp", "gr_fake_sp",
                        patches=["vacuum_axes", "dimensionality_hint"])
    s = drive(tmp_path, env, req)
    assert s["verdict"]["status"] == "ok", s["verdict"]
    assert s["patched_calls"] == {"vacuum_axes": 0, "dimensionality_hint": 0}
    assert deck_pbc(s["deck"]) == [True, True, False]
    assert Structure.from_dict(json.loads(Path(s["deck"]).read_text())["structure"]).pbc == (True, True, False)
    assert s["classify"] == ["completed", None] and len(fake_b.calls("sbatch")) == 1
    _assert_clean(tmp_path, s)


# --- 3. refusals: nothing written, submitted or stored ---------------------------------------------

def _seed_sp(diamond, db, tmp_path):
    """The suite's diamond SP run as a finished CRYSTAL SP after leg A's OPT (a test-fixture row, Q9)."""
    from mace.database.materials import MaterialDatabase
    work = tmp_path / "crystal_sp"
    work.mkdir()
    shutil.copy(DIAMOND_SP / "diamond_sp.d12", work / "diamond_sp.d12")
    (work / "diamond_sp.out").write_bytes(lzma.decompress((DIAMOND_SP / "diamond_sp.out.xz").read_bytes()))
    opt = diamond["row"]
    mdb = MaterialDatabase(str(db))
    cid = mdb.create_calculation(material_id=opt["material_id"], calc_type="SP",
                                 input_file=str(work / "diamond_sp.d12"), work_dir=str(work),
                                 prerequisite_calc_id=opt["calc_id"])
    mdb.update_calculation_status(cid, "completed", output_file=str(work / "diamond_sp.out"))
    return rows(db)[cid]


@pytest.mark.parametrize("kind, method", [("BAND", "PBE"), ("SP", "HSESOL3C")], ids=["band", "3c"])
def test_refusals(diamond, tmp_path, dev_fakes, kind, method):
    db = copy_db(diamond["db"], tmp_path / "materials.db")
    sp = _seed_sp(diamond, db, tmp_path)
    before = rows(db)
    fake_b, env = leg_b_env(tmp_path)
    work = tmp_path / "fake_child"
    kid = child("fake", kind, method)
    s = drive(tmp_path, env, chain_request(parent_of(sp), kid, work, "dia_fake_refused", db=str(db)))
    v = s["verdict"]
    assert v["status"] == "refused", v
    # the verdict's text is offer()'s for the child's own intent, here and now (CODES R-1..R-3)
    parent = RunHandle.from_dict(parent_of(sp))
    spec = CalculationSpec(method=descriptor(method), calc_type=kind, code="fake")
    want = base.offer("fake", kind, codes_handoff.parent_structure(parent)[0], intent_of(spec))
    assert isinstance(want, base.Refusal), want
    assert [r["reason"] for r in v["refusals"]] == [want.reason]
    assert v["refusals"][0]["axis"] == want.axis
    print("refusal %s %s: %s" % (kind, method, want.reason))
    assert not work.exists()
    assert fake_b.calls("sbatch") == [] and fake_b.calls() == []
    assert rows(db) == before
    _assert_clean(tmp_path, s)


# --- 4. a fake SP parent of a CRYSTAL FREQ asks for the geometry -----------------------------------

def test_freq_asks(diamond, tmp_path, dev_fakes):
    fake_b, env = leg_b_env(tmp_path)
    s = _fake_sp(diamond, tmp_path, env)
    assert s["classify"] == ["completed", None]
    deck = Path(s["deck"])
    fake_parent = RunHandle(diamond["row"]["material_id"], code="fake", work_dir=str(deck.parent),
                            job_name=deck.stem).to_dict()
    freq = child("crystal", "FREQ", "B3LYP-D3")
    crystal, fake = codes.get("crystal").label, dev_fakes["fake"].label
    got = {}
    for answer in (None, "direct", "reoptimize"):
        got[answer] = drive(tmp_path, env, {"action": "handoff", "parent": fake_parent, "child": freq,
                                            "freq_geometry": answer}, tag="freq_%s" % answer)["verdict"]
    question = codes_handoff.FREQ_QUESTION.format(child=crystal, source="a %s run" % fake)
    ask = got[None]
    assert ask["status"] == "ask", ask
    assert [(a["id"], a["question"], a["answered"]) for a in ask["asks"]] == [("freq_geometry", question, None)]
    direct = got["direct"]
    assert direct["status"] == "ok" and codes_handoff.FREQ_DIRECT in direct["notes"], direct
    reopt = got["reoptimize"]
    assert reopt["status"] == "ok", reopt
    assert reopt["inserts"] == ["OPT@crystal"] and codes_handoff.FREQ_REOPTIMIZE.format(child=crystal) in reopt["notes"]
    assert len(fake_b.calls("sbatch")) == 1                              # the fake SP only
    _assert_clean(tmp_path, s)


# --- 5. fake_py runs its generated script ----------------------------------------------------------

def test_fake_py_runs_a_script(diamond, tmp_path):
    fake_b, env = leg_b_env(tmp_path)
    kid = child("fake_py", "SP", {"method_class": "mlip", "name": "fake-py-model"})
    s = drive(tmp_path, env, chain_request(parent_of(diamond["row"]), kid, tmp_path / "fake_py", "dia_fake_py"))
    assert s["verdict"]["status"] != "refused", s["verdict"]
    assert s["deck"].endswith("/dia_fake_py.py") and s["job_rc"] == 0, s.get("job_stderr")
    # the interpreter FakePyCode.environment() names (sys.executable in the driver), in the rendered script
    assert s["python"] == s["driver_executable"]
    assert 'PYTHON="%s"' % s["python"] in Path(s["script"]).read_text()
    structure = json.loads((tmp_path / "fake_py" / "dia_fake_py.structure.json").read_text())
    # tests/fake_code.py's SCRIPT: -1 notional eV per atom of the structure it read
    assert s["output"] == {"mace_fake_output": "fake_py", "status": "completed",
                           "energy_ev": -1.0 * len(structure["numbers"])}
    assert s["script_module_loaded"] is False                           # MACE's process never imports it
    (sb,) = fake_b.calls("sbatch")
    assert sb["script"] == s["script"]
    _assert_clean(tmp_path, s)


# --- 6. the dev switch lists the fakes and never makes them submittable ----------------------------

def test_dev_switch_is_not_submission(tmp_path, dev_fakes):
    assert "MACE_DEV_FAKE_CODES" not in os.environ
    fake = FakeSlurm(tmp_path / "fs")
    env = _env(tmp_path, fake)

    def mace(*args, switch):
        e = dict(env, MACE_DEV_FAKE_CODES="1") if switch else env
        return _ok(subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", *args], cwd=str(tmp_path), env=e,
                                  capture_output=True, text=True, timeout=TIMEOUT)).stdout
    on = mace("codes", "--list", switch=True)
    for name in devfakes.DEV_NAMES:
        line = "%s (%s): %s" % (codes.entry(name).label, name, listing.DEV_STATUS)
        assert line in on, (line, on[-3000:])
    off = mace("codes", "--list", switch=False)
    assert not any("(%s):" % name in off for name in devfakes.DEV_NAMES), off[-3000:]
    # the switch registers the fakes, never submittable: G6 as this process's (non-submittable) fixture gives it
    probe = ("import json, sys\nsys.path.insert(0, %r)\nfrom mace import codes\n"
             "print(json.dumps({n: [codes.entry(n).submittable, codes.submission_refusal(n).to_dict()] "
             "for n in %r}))\n" % (str(REPO_ROOT), list(devfakes.DEV_NAMES)))
    p = _ok(subprocess.run([sys.executable, "-I", "-c", probe], cwd=str(tmp_path),
                           env=dict(env, MACE_DEV_FAKE_CODES="1"), capture_output=True, text=True, timeout=TIMEOUT))
    got = json.loads(p.stdout.strip().splitlines()[-1])
    assert got == {n: [False, codes.submission_refusal(n).to_dict()] for n in devfakes.DEV_NAMES}
    assert fake.calls("sbatch") == []
    _assert_clean(tmp_path)


# --- 7. nothing is left behind ---------------------------------------------------------------------

def test_cleanup(diamond, tmp_path):
    fake_b, env = leg_b_env(tmp_path)
    s = _fake_sp(diamond, tmp_path, env, job_name="dia_fake_clean")
    assert s["job_rc"] == 0
    for call in fake_b.calls():
        assert call["cwd"].startswith(str(tmp_path) + os.sep), call
    (sb,) = fake_b.calls("sbatch")
    assert sb["script"].startswith(str(tmp_path) + os.sep)
    # leg A's files all sit in its own folder
    a_root = str(diamond["root"]) + os.sep
    assert str(diamond["db"]).startswith(a_root) and diamond["sbatch"]["script"].startswith(a_root)
    assert all(c["cwd"].startswith(a_root) for c in diamond["fake"].calls())
    _assert_clean(tmp_path, s)
