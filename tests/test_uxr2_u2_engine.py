"""`mace engine` (the status side): without --material-id it prints the per-material summary of --action
workflow; an unknown material is one sentence, not a traceback; a status call creates nothing (no
materials.db, no workflow_staging/). Real `mace_cli` subprocesses."""
import json
import os
import subprocess
import sys
from pathlib import Path

from conftest import REPO_ROOT

MACE_CLI = REPO_ROOT / "mace_cli"
#: an interpreter without ASE says so first on stderr (the database module's import); not this test's line
NO_ASE = "Warning: ASE not available"


def _without_ase_line(p):
    p.stderr = "".join(x for x in p.stderr.splitlines(True) if not x.startswith(NO_ASE))
    return p


def _env(tmp_path):
    env = {k: v for k, v in os.environ.items()
           if k not in ("PYTHONPATH", "MACE_HOME", "COLORTERM", "TERM", "NO_COLOR", "MACE_WORKFLOW_ID",
                        "MACE_CONTEXT_DIR", "MACE_ISOLATION_MODE")}
    home = tmp_path / "home"
    home.mkdir(exist_ok=True)
    env.update(HOME=str(home), MACE_SITE_CONFIG="none", XDG_CACHE_HOME=str(tmp_path / "cache"))
    return env


def _engine(tmp_path, cwd, *args):
    return _without_ase_line(subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "engine", *args],
                                            cwd=str(cwd), env=_env(tmp_path), stdin=subprocess.DEVNULL,
                                            capture_output=True, text=True, timeout=600))


def _db(folder, materials):
    """materials.db in ``folder``: {material: [(calc_type, status, workflow_id or None), ...]}."""
    sys.path.insert(0, str(REPO_ROOT))
    from mace.database.materials import MaterialDatabase
    folder.mkdir(parents=True, exist_ok=True)
    db = MaterialDatabase(str(folder / "materials.db"), str(folder / "structures.db"))
    for material, calcs in materials.items():
        db.create_material(material, "C")
        for calc_type, status, wid in calcs:
            cid = db.create_calculation(material_id=material, calc_type=calc_type,
                                        input_file=str(folder / f"{material}_{calc_type}.d12"),
                                        work_dir=str(folder), settings={"workflow_id": wid} if wid else None)
            db.update_calculation_status(cid, status)
    return folder / "materials.db"


def _plan(folder, wid, sequence):
    cfg = folder / "workflow_configs"
    cfg.mkdir(exist_ok=True)
    (cfg / f"workflow_plan_{wid.replace('workflow_', '')}.json").write_text(json.dumps(
        {"workflow_sequence": sequence}))


def _files(folder):
    return sorted(p.name for p in folder.iterdir())


def test_without_a_material_it_prints_the_summary_and_creates_no_folder(tmp_path):
    w = tmp_path / "w"
    _db(w, {"dia": [("OPT", "completed", None)]})
    before = _files(w)
    r = _engine(tmp_path, w)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "Please specify" not in r.stdout
    assert "Workflow Status Summary (1 material" in r.stdout and "dia: " in r.stdout, r.stdout
    assert _files(w) == before, _files(w)
    r = _engine(tmp_path, w, "--action", "workflow")
    assert r.returncode == 0 and "dia: " in r.stdout and _files(w) == before, (r.stdout, _files(w))


def test_an_unknown_material_is_one_sentence(tmp_path):
    w = tmp_path / "w"
    _db(w, {"dia": [("OPT", "completed", None)]})
    before = _files(w)
    r = _engine(tmp_path, w, "--action", "status", "--material-id", "diamond")
    assert "Traceback" not in r.stderr and "KeyError" not in r.stderr, r.stderr
    assert r.stderr.strip() == "mace engine: no material 'diamond' in materials.db", r.stderr
    assert r.returncode == 2      # S-20b (1.1.6: 1, a traceback)
    assert _files(w) == before, _files(w)
    # a known one still prints its status
    r = _engine(tmp_path, w, "--action", "status", "--material-id", "dia")
    assert r.returncode == 0 and "Workflow Status for dia" in r.stdout, r.stdout + r.stderr


def test_the_summary_counts_against_each_materials_own_workflow(tmp_path):
    """S-27: 1.1.6 counted the finished types of a fixed list of ten against a constant 4 ("9/4 steps")."""
    w = tmp_path / "w"
    wid, short = "workflow_20260101_000000_abcd", "workflow_20260101_000000_ef01"
    _db(w, {"A": [("OPT", "completed", wid), ("SP", "completed", wid), ("BAND", "failed", wid)],
            "B": [("OPT", "completed", None), ("SP", "completed", None), ("FREQ", "completed", None)],
            "C": [("OPT", "completed", short)],
            "D": [("OPT", "completed", "workflow_20260101_000000_dead")]})
    _plan(w, wid, ["OPT", "SP", "BAND", "DOSS"])
    _plan(w, short, ["OPT"])
    for args in ([], ["--action", "workflow"]):
        r = _engine(tmp_path, w, *args)
        assert r.returncode == 0, r.stdout + r.stderr
        lines = r.stdout.splitlines()
        assert "A: 2 of 4 calculation types of its workflow finished" in lines, r.stdout
        assert "B: 3 calculation types finished (no workflow plan)" in lines, r.stdout
        assert "C: 1 of 1 calculation type of its workflow finished" in lines, r.stdout
        assert "D: 1 calculation type finished (no workflow plan)" in lines, r.stdout
        assert "steps completed" not in r.stdout and "Could not find" not in r.stdout, r.stdout


def test_without_a_database_it_says_so_and_creates_nothing(tmp_path):
    """S-21: 1.1.6 created an empty materials.db (and workflow_staging/) and ended with 0."""
    w = tmp_path / "empty"
    w.mkdir()
    for args in ([], ["--action", "workflow"], ["--action", "status", "--material-id", "dia"],
                 ["--action", "process"]):
        r = _engine(tmp_path, w, *args)
        assert (r.returncode, r.stderr.strip()) == (2, "mace engine: no materials.db in this folder"), (
            args, r.returncode, r.stdout, r.stderr)
        assert _files(w) == [], (args, _files(w))
    r = _engine(tmp_path, w, "--db", "sub/materials.db")
    assert (r.returncode, r.stderr.strip()) == (2, "mace engine: no materials.db in sub"), r.stderr
    assert _files(w) == [], _files(w)
