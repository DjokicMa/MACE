"""A QE or LAMMPS input edited after MACE wrote it (LIV-SPEC work order D6; round 168 "4a"; FIX-P456g).

The writers record the sha256 of every input file they write (``run.inputs``). ``mace run``, ``mace submit`` and
ingest compare it with the file (``qe.foreign.input_state``): an edited pw.x input gets the record its text gives
(method, k-mesh, periodicity), an edited LAMMPS input keeps its force field and gets the run settings MACE reads
back from the script; both are flagged ``hand_edited`` and print one line. A record without ``run.inputs`` (every
record written before the hashes) makes no claim. MACE's own recovery rewrites an input and re-hashes it.

Expected values are the ones each test writes into the text (V2), or the files' own bytes (``hashlib`` over the
file, as ``sha256sum``). CLI routes run ``mace_cli`` as a subprocess; MCP is the real tool call; GUI Setup's
Write Input goes through a served ``mace gui`` (HTTP, no browser).
"""
import gzip
import hashlib
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from helpers import REPO_ROOT, mace_env
from test_engine_codes import env  # noqa: F401  (the workflow route's isolated engine folder)

MACE_CLI = REPO_ROOT / "mace_cli"
DIAMOND_CIF = REPO_ROOT / "examples" / "suite" / "2-dense-3d" / "diamond" / "OPT" / "diamond_opt.cif"
QE_HPCC = REPO_ROOT / "tests" / "data" / "qe" / "hpcc"
LMP_HPCC = REPO_ROOT / "tests" / "data" / "lammps" / "hpcc"
QE_LINE = "{}: hand-edited (changed after MACE wrote it); stored with the settings its text gives"
LMP_LINE = ("{}: hand-edited (changed after MACE wrote it); stored as UFF4MOF · hand-edited, with the run settings "
            "its text gives")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _ase():
    pytest.importorskip("ase", reason="mace convert reads CIF files with ASE")


def child_env(tmp_path):
    env = mace_env(tmp_path, USER="tester")
    env.pop("PYTHONPATH", None)
    env.pop("MACE_DEV_FAKE_CODES", None)
    site = tmp_path / "site.toml"
    site.write_text("", encoding="utf-8")
    env.update(MACE_SITE_CONFIG=str(site), MACE_QE_PSEUDO_ROOT=os.environ["MACE_QE_PSEUDO_ROOT"])
    return env


def convert(tmp_path, code, kind):
    """``mace convert --code <code> --batch --calc-type <kind> diamond.cif`` in ``tmp_path/<code>``; the input."""
    work = tmp_path / code
    work.mkdir()
    shutil.copyfile(DIAMOND_CIF, work / "diamond.cif")
    proc = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "convert", "--code", code, "--batch",
                           "--calc-type", kind, "diamond.cif"], cwd=str(work), env=child_env(tmp_path),
                          capture_output=True, text=True, timeout=600)
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-3000:]
    return next(work.glob("*.pwi" if code == "qe" else "*.lmp"))


def edit_qe(pwi, functional="PBE", ecut="40", grid="2 2 2"):
    """D6's three edits: the functional, the cutoff and the k-mesh (``input_dft`` added when the input names none)."""
    text = pwi.read_text()
    if "input_dft" in text:
        text = re.sub(r"input_dft\s*=\s*'[^']*'", "input_dft = '%s'" % functional, text)
    else:
        text = re.sub(r"(\n\s*ecutwfc\s*=)", "\n  input_dft = '%s'\\1" % functional, text, count=1)
    text = re.sub(r"ecutwfc\s*=\s*\S+", "ecutwfc = " + ecut, text)
    text = re.sub(r"(K_POINTS automatic\n\s*)\d+ \d+ \d+ 0 0 0", r"\g<1>%s 0 0 0" % grid, text)
    pwi.write_text(text)
    return text


def edit_lmp(lmp, ftol="0.05"):
    """``minimize 0 0.02 500 5000`` -> ``minimize 0 <ftol> 500 5000`` and the epsilon of the first ``pair_coeff``."""
    text = lmp.read_text()
    text, n = re.subn(r"(?m)^(minimize\s+\S+\s+)\S+", r"\g<1>" + ftol, text, count=1)
    text, m = re.subn(r"(?m)^(pair_coeff\s+\S+\s+\S+\s+)\S+", r"\g<1>0.123", text, count=1)
    assert n == m == 1
    lmp.write_text(text)


def method_name(run):
    return json.loads(run["method_json"])["name"]


def with_hashes(side, files):
    """A preview record (``tests/data``, written before the hashes) given ``run.inputs`` as this tree's writers
    write it (test 6 pins that rule on every route): ``files`` = ``{name: role}`` beside ``side``."""
    data = json.loads(side.read_text())
    data["run"]["inputs"] = [{"file": n, "role": r, "sha256": sha(side.parent / n)} for n, r in files.items()]
    side.write_text(json.dumps(data, sort_keys=True, separators=(",", ":")) + "\n")


def unpack(src, dest):
    dest.mkdir(parents=True, exist_ok=True)
    for p in sorted(Path(src).iterdir()):
        if p.name.endswith(".gz"):
            (dest / p.name[:-3]).write_bytes(gzip.decompress(p.read_bytes()))
        elif p.is_file():
            shutil.copyfile(p, dest / p.name)
    return dest


class _Facts:
    raw = {}
    error_class = None


# --- 1. the D6 reproduction: pw.x ------------------------------------------------------------------------------------

def test_an_edited_pw_input_gets_the_record_its_text_gives(tmp_path):
    _ase()
    from mace.codes.qe import extract, foreign, runtime
    pwi = convert(tmp_path, "qe", "SP")
    side = pwi.with_suffix(".mace.json")
    old = json.loads(side.read_text())["run"]
    assert old["inputs"] == [{"file": pwi.name, "role": "main", "sha256": sha(pwi)}]
    assert method_name(old) != "PBE" and old["kmesh"]["grid"] != [2, 2, 2]
    edit_qe(pwi)
    data, _ = foreign.ensure_sidecar(pwi, write=False)
    run = data["run"]
    assert method_name(run) == "PBE" and run["kmesh"]["grid"] == [2, 2, 2]
    assert run["input_edit"] == {"state": "hand_edited", "files": [pwi.name]}
    assert run["inputs"] == [{"file": pwi.name, "role": "main", "sha256": sha(pwi)}]
    assert run["options"] == {} and "foreign_input" not in run["qe"]          # MACE's input, edited: not hand-written
    assert run["pseudo"]["files"] == old["pseudo"]["files"] and data["material_id"] == json.loads(
        side.read_text())["material_id"]
    columns = extract.run_columns(extract.record_from_sidecar(data, "SP", pwi.with_suffix(".pwo")), _Facts(), 3)
    assert json.loads(columns["flags_json"]) == {"hand_edited": True}
    assert json.loads(columns["method_json"])["name"] == "PBE"
    # mace run and mace submit's check: the record is written and the line returned
    assert runtime.foreign_inputs(pwi) == QE_LINE.format(pwi.name)
    assert json.loads(side.read_text())["run"] == run
    assert foreign.input_state(pwi, json.loads(side.read_text())) == "unchanged"
    assert runtime.foreign_inputs(pwi) == QE_LINE.format(pwi.name)              # the record still says so


def test_mace_submit_prints_the_line(tmp_path):
    """``mace submit --nosubmit`` of an edited input: the line under "Processing:" and the record rewritten."""
    _ase()
    from fake_slurm import FakeSlurm
    from test_submit_code_inputs import env_for
    pwi = convert(tmp_path, "qe", "SP")
    edit_qe(pwi)
    fake = FakeSlurm(tmp_path / "fs")
    proc = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "submit", "--nosubmit", pwi.name],
                          cwd=str(pwi.parent), env=env_for(tmp_path, fake), capture_output=True, text=True,
                          timeout=600)
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-3000:]
    lines = proc.stdout.splitlines()
    at = next(i for i, ln in enumerate(lines) if ln.startswith("Processing: " + pwi.name))
    assert lines[at + 1] == "  " + QE_LINE.format(pwi.name)
    run = json.loads(pwi.with_suffix(".mace.json").read_text())["run"]
    assert run["input_edit"]["state"] == "hand_edited" and method_name(run) == "PBE"


# --- 2. pw.x at ingest: the record exists, the input was edited after it -------------------------------------------

def _store_qe(tmp_path, folder):
    from mace.codes.qe import extract
    from mace.database.materials import MaterialDatabase
    out = next(folder.glob("*.pwo"))
    mid = json.loads(out.with_suffix(".mace.json").read_text())["material_id"]
    db = MaterialDatabase(str(tmp_path / "materials.db"), str(tmp_path / "structures.db"))
    db.create_material(mid, "C2", dimensionality="CRYSTAL")
    cid = db.create_calculation(mid, "SP")
    return db, cid, extract.store(db, out, calc_id=cid)


def test_ingest_reads_the_edited_text(tmp_path):
    """``extract.store`` on a real pw.x run (tests/data/qe/hpcc/d_sp) whose input was edited after its record:
    the row's method and k-mesh are the text's, ``flags_json`` has ``hand_edited``; the record file is not
    written by ingest."""
    folder = unpack(QE_HPCC / "d_sp", tmp_path / "d_sp")
    pwi = next(folder.glob("*.pwi"))
    side = pwi.with_suffix(".mace.json")
    with_hashes(side, {pwi.name: "main"})
    edit_qe(pwi, functional="PBESOL")
    before = sha(side)
    db, cid, result = _store_qe(tmp_path, folder)
    row = db.get_calculation(cid)
    assert json.loads(row["method_json"])["name"] == "PBESOL"
    assert json.loads(row["flags_json"])["hand_edited"] is True
    settings = json.loads(row["settings_json"])
    assert settings["kmesh"]["grid"] == [2, 2, 2] and settings["input_edit"]["state"] == "hand_edited"
    assert settings["inputs"] == [{"file": pwi.name, "role": "main", "sha256": sha(pwi)}]
    assert result["input_edit"] == QE_LINE.format(pwi.name)
    assert sha(side) == before


# --- 3. LAMMPS -------------------------------------------------------------------------------------------------------

def test_an_edited_lammps_input_keeps_its_force_field(tmp_path):
    _ase()
    from mace.codes.lammps import runtime
    lmp = convert(tmp_path, "lammps", "OPT")
    side = lmp.with_suffix(".mace.json")
    old = json.loads(side.read_text())["run"]
    assert old["inputs"] == [{"file": lmp.name, "role": "main", "sha256": sha(lmp)},
                             {"file": lmp.with_suffix(".data").name, "role": "data",
                              "sha256": sha(lmp.with_suffix(".data"))}]
    assert old["options"]["min.force_tol"]["value"] == 0.02
    edit_lmp(lmp)
    assert runtime.foreign_inputs(lmp) == LMP_LINE.format(lmp.name)
    run = json.loads(side.read_text())["run"]
    assert run["options"]["min.force_tol"]["value"] == 0.05 and run["options"]["min.force_tol"]["origin"] == "user"
    assert method_name(run) == method_name(old) == "UFF4MOF"
    assert json.loads(run["flags_json"])["hand_edited"] is True
    assert run["input_edit"] == {"state": "hand_edited", "files": [lmp.name]}
    assert run["inputs"][0]["sha256"] == sha(lmp) and run["inputs"][1] == old["inputs"][1]
    untouched = {k: v for k, v in old["options"].items() if k != "min.force_tol"}
    assert {k: v for k, v in run["options"].items() if k != "min.force_tol"} == untouched


def test_lammps_ingest_reads_the_edited_script(tmp_path):
    """``extract.store`` on a real LAMMPS run (h3-diamond-opt, golden diamond-opt input) edited while queued."""
    from test_codes_lammps_extract import new_db
    from test_codes_lammps_read import assemble
    from mace.codes.lammps import extract
    out = assemble("h3-diamond-opt", tmp_path / "run")
    lmp, side = out.with_suffix(".lmp"), out.with_suffix(".mace.json")
    with_hashes(side, {"job.lmp": "main", "job.data": "data"})
    edit_lmp(lmp)
    db, cid = new_db(tmp_path, json.loads(side.read_text())["material_id"], "OPT", out)
    result = extract.store(db, out, calc_id=cid)
    row = db.get_calculation(cid)
    assert json.loads(row["flags_json"])["hand_edited"] is True and json.loads(row["method_json"])["name"] == "UFF4MOF"
    settings = json.loads(row["settings_json"])
    assert settings["options"]["min.force_tol"]["value"] == 0.05 and settings["input_edit"]["state"] == "hand_edited"
    assert result["input_edit"] == LMP_LINE.format("job.lmp")


# --- 4. an unchanged input -------------------------------------------------------------------------------------------

@pytest.mark.parametrize("code,kind", [("qe", "SP"), ("lammps", "OPT")])
def test_an_unchanged_input_changes_nothing(tmp_path, code, kind):
    _ase()
    from mace.codes.lammps import runtime as lrt
    from mace.codes.qe import runtime as qrt
    inp = convert(tmp_path, code, kind)
    side = inp.with_suffix(".mace.json")
    before = sha(side)
    rt = qrt if code == "qe" else lrt
    assert rt.foreign_inputs(inp) is None
    assert sha(side) == before
    assert "hand_edited" not in json.loads(json.loads(side.read_text())["run"]["flags_json"])


@pytest.mark.parametrize("code,kind", [("qe", "SP"), ("lammps", "OPT")])
def test_a_copied_input_is_read_under_its_own_name(tmp_path, code, kind):
    """An input copied with its record under another name (``a.pwi`` + ``a.mace.json``, as GUI Run on a folder of
    copies does): unchanged reads as unchanged, an edit as hand-edited, under the copy's name."""
    _ase()
    from mace.codes.lammps import runtime as lrt
    from mace.codes.qe import runtime as qrt
    inp = convert(tmp_path, code, kind)
    d = tmp_path / "copies"
    d.mkdir()
    suffixes = (".pwi", ".mace.json", ".pseudo.sha256") if code == "qe" else (".lmp", ".data", ".mace.json")
    for suffix in suffixes:
        shutil.copyfile(inp.with_suffix(suffix), d / ("a" + suffix))
    copy = d / ("a" + inp.suffix)
    rt = qrt if code == "qe" else lrt
    assert rt.foreign_inputs(copy, write=False) is None
    if code == "qe":
        edit_qe(copy)
    else:
        edit_lmp(copy)
    assert rt.foreign_inputs(copy) == (QE_LINE if code == "qe" else LMP_LINE).format(copy.name)
    run = json.loads(copy.with_suffix(".mace.json").read_text())["run"]
    assert run["input_edit"]["files"] == [copy.name] and run["inputs"][0] == {"file": copy.name, "role": "main",
                                                                               "sha256": sha(copy)}


# --- 5. a record without run.inputs makes no claim -------------------------------------------------------------------

def test_a_record_without_hashes_makes_no_claim(tmp_path):
    """The preview's writer (tests/data/qe/hpcc/d_sp, tests/data/lammps/hpcc/opt-hBN: no ``run.inputs``), the
    input edited: no flag, no line, the record's bytes unchanged; an input written by an earlier MACE is
    "unknown", never "hand-edited"."""
    from mace.codes.lammps import extract as lx, runtime as lrt
    from mace.codes.qe import extract as qx, foreign, runtime as qrt
    q = unpack(QE_HPCC / "d_sp", tmp_path / "q")
    pwi = next(q.glob("*.pwi"))
    assert "inputs" not in json.loads(pwi.with_suffix(".mace.json").read_text())["run"]
    edit_qe(pwi)
    before = sha(pwi.with_suffix(".mace.json"))
    assert foreign.input_state(pwi, json.loads(pwi.with_suffix(".mace.json").read_text())) is None
    assert qrt.foreign_inputs(pwi) is None
    assert sha(pwi.with_suffix(".mace.json")) == before
    db, cid, result = _store_qe(tmp_path, q)
    assert "hand_edited" not in json.loads(db.get_calculation(cid)["flags_json"]) and result["input_edit"] is None
    m = unpack(LMP_HPCC / "opt-hBN", tmp_path / "m")
    lmp = next(m.glob("*.lmp"))
    assert "inputs" not in json.loads(lmp.with_suffix(".mace.json").read_text())["run"]
    edit_lmp(lmp)
    before = sha(lmp.with_suffix(".mace.json"))
    assert lrt.foreign_inputs(lmp) is None and sha(lmp.with_suffix(".mace.json")) == before
    assert lx._sidecar(lmp.with_suffix(".log")) == json.loads(lmp.with_suffix(".mace.json").read_text())


# --- 6. every writer route stores the hashes -------------------------------------------------------------------------

def assert_hashed(inp):
    """``run.inputs`` of the record beside ``inp`` names each input file beside it with its own sha256."""
    run = json.loads(Path(inp).with_suffix(".mace.json").read_text())["run"]
    files = [(Path(inp).name, "main")]
    if Path(inp).suffix == ".lmp":
        files.append((Path(inp).with_suffix(".data").name, "data"))
    assert run["inputs"] == [{"file": n, "role": r, "sha256": sha(Path(inp).parent / n)} for n, r in files]


@pytest.mark.parametrize("code,kind", [("qe", "SP"), ("lammps", "OPT")])
def test_mace_convert_stores_the_hashes(tmp_path, code, kind):
    _ase()
    assert_hashed(convert(tmp_path, code, kind))


def test_mcp_setup_code_write_stores_the_hashes(tmp_path):
    _ase()
    from test_mcp_codes import _base_env
    from test_mcp_server import Client
    root = tmp_path / "root"
    root.mkdir()
    shutil.copyfile(DIAMOND_CIF, root / "diamond_opt.cif")
    c = Client(root, "--transport", "builtin", env=_base_env(tmp_path))
    c.initialize()
    try:
        for code in ("qe", "lammps"):
            r = c.call("setup_code_write", {"code": code, "structure": "diamond_opt.cif", "calc_type": "OPT",
                                            "output_dir": code})
            assert not r["isError"], r["content"][0]["text"]
            assert_hashed(root / r["structuredContent"]["input"])
    finally:
        assert c.close() == 0


def test_a_workflow_step_stores_the_hashes(env):
    """A same-code QE child of a workflow (the engine's ``backend.write_input`` in the step folder; the setup of
    ``test_engine_codes.test_a_same_code_qe_child_writes_the_builders_method``)."""
    _ase()
    import test_engine_codes as E
    root, _ = env
    E.plan(root, ["OPT", "SP"], {"OPT": {"code": "qe", "calculation_type": "OPT"},
                                 "SP": {"code": "qe", "calculation_type": "SP"}})
    eng = E.engine(root)
    f04 = E.DATA / "qe" / "F04_diamond_relax" / "F04_diamond_relax"
    side = E.DATA / "qe" / "golden_inputs" / "diamond_relax" / "job.mace.json"
    material = json.loads(side.read_text())["material_id"]
    parent_id = E._put(eng, root, "step_001_OPT", "dia_qe", {".pwi": f04.with_suffix(".pwi"),
                                                             ".pwo": f04.with_suffix(".pwo"),
                                                             ".xml": f04.with_suffix(".xml.gz"), ".mace.json": side},
                       "OPT", material, code="qe", workflow_step=1)
    eng.execute_workflow_step(material, parent_id)
    (child,) = E.children(root, parent_id)
    assert_hashed(child["input_file"])


@pytest.mark.gui
def test_gui_setup_write_input_stores_the_hashes(tmp_path):
    """GUI Setup's Write Input (``setup/code/write``: a real ``mace convert`` child and the staged move), through a
    served ``mace gui``; no browser."""
    _ase()
    sys.path.insert(0, str(REPO_ROOT / "tests" / "gui"))
    import submit_util as SU
    site = tmp_path / "site.toml"
    site.write_text("")
    pseudo = tmp_path / "pseudo"
    pseudo.mkdir()
    s = SU.Served(tmp_path, MACE_SITE_CONFIG=str(site), MACE_QE_PSEUDO_ROOT=str(pseudo))
    try:
        shutil.copyfile(DIAMOND_CIF, s.root / "diamond_opt.cif")
        for code, kind in (("qe", "SP"), ("lammps", "OPT")):
            body = {"selection": {"code": code, "calc_type": kind}, "values": {}, "path": "diamond_opt.cif",
                    "wait": 120}
            st, r = s.task_result(s.req("api/setup/code/write", body), timeout=300)
            assert st == 200 and r["code"] == 0, r
            assert_hashed(Path(r["input"]) if Path(r["input"]).is_absolute() else s.root / r["input"])
    finally:
        s.stop()
        for d, _, names in os.walk(pseudo):        # the unpacked families are read-only (tests/conftest.py)
            os.chmod(d, 0o755)
            for n in names:
                os.chmod(os.path.join(d, n), 0o644)


# --- 7. no schema change ---------------------------------------------------------------------------------------------

def test_no_schema_change(tmp_path):
    """``SIDECAR_SCHEMA`` stays 1 in both extractors; storing an edited run changes no table definition."""
    from mace.codes.lammps import extract as lx
    from mace.codes.qe import extract as qx
    assert qx.SIDECAR_SCHEMA == 1 and lx.SIDECAR_SCHEMA == 1
    folder = unpack(QE_HPCC / "d_sp", tmp_path / "d_sp")
    pwi = next(folder.glob("*.pwi"))
    with_hashes(pwi.with_suffix(".mace.json"), {pwi.name: "main"})
    edit_qe(pwi)

    def tables():
        with sqlite3.connect(str(tmp_path / "materials.db")) as conn:
            return sorted(conn.execute("SELECT type, name, sql FROM sqlite_master").fetchall(), key=str)
    from mace.database.materials import MaterialDatabase
    MaterialDatabase(str(tmp_path / "materials.db"), str(tmp_path / "structures.db"))
    before = tables()
    _store_qe(tmp_path, folder)
    assert tables() == before


# --- 8. MACE's own recovery is not a hand edit ------------------------------------------------------------------------

def _qe_recovery_folder(tmp_path):
    """F13b_relax_nstep2 (an OPT_MAXSTEP run) with the golden diamond_relax input and record, hashed."""
    from test_codes_qe_recovery import assemble
    work = assemble("F13b_relax_nstep2", tmp_path / "w")
    with_hashes(work / "job.mace.json", {"job.pwi": "main"})
    return work


def _qe_recover(work, attempt=1):
    from test_codes_qe_recovery import run
    return run(work, "OPT_MAXSTEP", attempt)


def _qe_state(work):
    from mace.codes.qe import foreign
    data = json.loads((work / "job.mace.json").read_text())
    return foreign.input_state(work / "job.pwi", data), foreign.hand_edited(data)


def test_a_recovered_qe_run_stays_unflagged(tmp_path):
    from mace.codes.qe import foreign
    work = _qe_recovery_folder(tmp_path)
    options = json.loads((work / "job.mace.json").read_text())["run"]["options"]
    pwo = (work / "job.pwo").read_bytes()
    assert _qe_recover(work, 1).prev == 1
    assert _qe_state(work) == ("unchanged", False)
    (work / "job.pwo").write_bytes(pwo)
    assert _qe_recover(work, 2).prev == 2                       # two in a row: .prev1, .prev2
    assert _qe_state(work) == ("unchanged", False)
    data, _ = foreign.ensure_sidecar(work / "job.pwi", write=False)
    assert data["run"]["options"] == options and options


def test_qe_edits_around_a_recovery(tmp_path):
    from mace.codes.qe import runtime
    # an edit MACE saw before the failure (mace submit rewrote the record): still flagged after the recovery
    work = _qe_recovery_folder(tmp_path / "a")
    edit_qe(work / "job.pwi", grid="3 3 3")
    assert runtime.foreign_inputs(work / "job.pwi") is not None
    _qe_recover(work)
    assert _qe_state(work) == ("unchanged", True)
    # an edit made while queued (MACE did not see it): the recovery keeps the old hash, still flagged
    work = _qe_recovery_folder(tmp_path / "b")
    edit_qe(work / "job.pwi", grid="3 3 3")
    _qe_recover(work)
    assert _qe_state(work)[0] == "hand_edited"
    # an edit after the recovery
    work = _qe_recovery_folder(tmp_path / "c")
    _qe_recover(work)
    edit_qe(work / "job.pwi", grid="3 3 3")
    assert _qe_state(work)[0] == "hand_edited"


def test_a_missing_prev_file_ends_flagged(tmp_path):
    """``record`` with no ``.prev<N>`` beside the record (deleted by the user): the hash is kept, the changed input
    is read as hand-edited, never silently unflagged."""
    from mace.codes import recovery_table as rt
    work = _qe_recovery_folder(tmp_path)
    edit_qe(work / "job.pwi", grid="3 3 3")
    assert not (work / "job.pwi.prev1").exists()
    assert rt.record(work / "job.mace.json", "qe", {"attempt": 1, "prev": 1, "class": "OPT_MAXSTEP"})
    assert _qe_state(work)[0] == "hand_edited"


def test_a_recovered_lammps_run_stays_unflagged(tmp_path):
    from test_codes_lammps_recovery import run, staged
    from mace.codes.lammps import runtime
    work, _ = staged(tmp_path, "h3-hBN-opt", "hBN-opt")
    with_hashes(work / "job.mace.json", {"job.lmp": "main", "job.data": "data"})
    options = json.loads((work / "job.mace.json").read_text())["run"]["options"]
    data_before = (work / "job.data").read_bytes()
    got = run(work)
    assert got.stop is None and (work / "job.data").read_bytes() != data_before      # the restart's new data file
    assert runtime.foreign_inputs(work / "job.lmp") is None
    run_ = json.loads((work / "job.mace.json").read_text())["run"]
    assert run_["options"] == options and "hand_edited" not in json.loads(run_["flags_json"])
    assert run_["inputs"][1]["sha256"] == sha(work / "job.data")
