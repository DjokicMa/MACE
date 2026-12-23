"""A workflow file's structure files of one name all run, under names shown first (NAMES-b1; round 242 item 3,
round 246 answers 1, 2 and 4).

1. Two structure files of one name in a workflow file (``rocksalt/NiO.cif``, ``highP/NiO.cif``) both run, each
   under its name with its folder added, and ``mace workflow --spec`` shows the names before anything is written
   (S-54). 1.1.6 staged both as ``NiO.cif``: the second replaced the first, so the rocksalt structure never ran and
   nothing was said. The same file from two folders runs twice ("identical to"); a ``name`` in the workflow file
   is used as it is; names that differ only in case are one name (S-56).
2. A CIF and an MCIF of one name both run; a listed ``NiO.CIF`` is read; an MCIF beside the listed CIFs that the
   workflow file does not list is not converted (it used to replace the listed ``NiO.cif``'s deck).
3. Another code's first step names its folders and materials by the run names; a listed structure that does not
   start is named in one closing line and ``mace workflow --execute`` and ``--quick-start`` end with exit status 1
   (S-57).
4. The workflow's converter calls write no ``.mace_names.json`` into its step folders (they are folders MACE writes
   for itself).

Through ``mace_cli`` with the logging fake SLURM (tests/fake_slurm.py) first on PATH. The structures are the
repository's MgO.cif and the NiO AFM MCIF; the two NiO rock-salt CIFs are MgO.cif with nickel and a cell of their own.
"""
import importlib.util
import json
import re
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from array_helpers import callback, rows
from conftest import REPO_ROOT, find_data
from fake_slurm import FakeSlurm
from helpers import MACE_CLI

MGO = REPO_ROOT / "examples" / "gui" / "structures" / "MgO.cif"
MCIF = REPO_ROOT / "tests" / "data" / "mcif" / "NiO_afm_R-3m.mcif"
ROCKSALT, HIGHP = "4.1770", "3.9500"
pytestmark = pytest.mark.skipif(importlib.util.find_spec("ase") is None,
                                reason="the CIF conversion reads CIF files with ASE")


def _env(tmp, fake):
    env = dict(fake.env, HOME=str(tmp / "home"), MACE_SITE_CONFIG="none", MACE_FOLDER_SETTINGS="none",
               USER="tester", XDG_CONFIG_HOME=str(tmp / "xdg"), XDG_CACHE_HOME=str(tmp / "cache"),
               XDG_DATA_HOME=str(tmp / "data"))
    for k in list(env):
        if k.startswith("MACE_SLURM_") or k in ("PYTHONPATH", "MACE_HOME", "MACE_DEV_FAKE_CODES", "MACE_WORKFLOW_ID",
                                                "COLORTERM", "TERM", "NO_COLOR"):
            env.pop(k)
    (tmp / "home").mkdir(parents=True, exist_ok=True)
    return env


def _mace(cwd, env, *args):
    return subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", *args], cwd=str(cwd), env=env,
                          stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=900)


def _ok(p):
    assert p.returncode == 0, p.stdout[-4000:] + p.stderr[-4000:]
    return p


def _said(p):
    return (p.stdout[-4000:] + p.stderr[-4000:]).replace("\r", "")


def _root(tmp_path):
    fake = FakeSlurm(tmp_path / "fs")
    root = tmp_path / "wf"
    root.mkdir()
    return fake, _env(tmp_path, fake), root


def _nio(path, a):
    """A rock-salt NiO CIF with the cubic cell ``a`` (A): the repository's MgO.cif with nickel in it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = MGO.read_text()
    for old, new in (("data_MgO", "data_NiO"), ("'MgO'", "'NiO'"), ("Mg1 Mg", "Ni1 Ni"), ("4.2120", a)):
        assert old in text, old
        text = text.replace(old, new)
    path.write_text(text)
    return path


def _mgo(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(MGO, path)
    return path


def _spec(root, files, version=1, sequence=None, steps=None):
    body = {"version": version, "inputs": {"type": "cif", "files": files}}
    if sequence:
        body["sequence"] = sequence
    else:
        body["template"] = "basic_opt"
    if steps:
        body["steps"] = steps
    (root / "spec.json").write_text(json.dumps(body))


def _plan(root, env):
    """``mace workflow --spec spec.json --write-plan --json``: its JSON document."""
    p = _ok(_mace(root, env, "workflow", "--spec", "spec.json", "--write-plan", "--json"))
    return json.loads(p.stdout)


def _launch(root, env):
    w = _plan(root, env)
    return w, _mace(root, env, "workflow", "--execute", w["plan_file"])


def _step(root, wid):
    (step,) = (root / "workflow_outputs" / wid).glob("step_001_*")
    return step


def _decks(root, wid):
    """{material folder: its deck's text} of the first step."""
    return {d.name: (d / f"{d.name}.d12").read_text() for d in _step(root, wid).iterdir() if d.is_dir()}


def _db(root, wid):
    return root / f".mace_context_{wid}" / "materials.db"


def _materials(root, wid):
    return sorted(r["material_id"] for r in rows(_db(root, wid)).values())


def _three(root):
    _nio(root / "rocksalt" / "NiO.cif", ROCKSALT)
    _nio(root / "highP" / "NiO.cif", HIGHP)
    _mgo(root / "MgO.cif")
    _spec(root, ["rocksalt/NiO.cif", "highP/NiO.cif", "MgO.cif"])


TABLE = ["Inputs: 3 files.",
         "  File               Runs as        Why",
         "  MgO.cif            MgO",
         "  highP/NiO.cif      NiO_highP      2 files are named NiO: each gets its folder",
         "  rocksalt/NiO.cif   NiO_rocksalt   2 files are named NiO: each gets its folder"]


# --- 1. two structure files of one name -------------------------------------------------------------------------------

def test_two_structure_files_of_one_name_both_run_under_the_names_shown_first(tmp_path):
    fake, env, root = _root(tmp_path)
    _three(root)
    check = _ok(_mace(root, env, "workflow", "--spec", "spec.json"))
    assert check.stdout.splitlines()[:5] == TABLE, check.stdout
    names = json.loads(_ok(_mace(root, env, "workflow", "--spec", "spec.json", "--json")).stdout)["names"]
    assert [(r["file"], r["runs_as"]) for r in names] == [
        (str((root / "MgO.cif").resolve()), "MgO"), (str((root / "highP" / "NiO.cif").resolve()), "NiO_highP"),
        (str((root / "rocksalt" / "NiO.cif").resolve()), "NiO_rocksalt")], names
    written = _ok(_mace(root, env, "workflow", "--spec", "spec.json", "--write-plan"))
    assert written.stdout.splitlines()[:5] == TABLE, written.stdout
    plan_file = re.search(r"^Workflow plan written: (\S+)$", written.stdout, re.M).group(1)
    wid = json.loads(Path(plan_file).read_text())["workflow_id"]
    run = _ok(_mace(root, env, "workflow", "--execute", plan_file))
    decks = _decks(root, wid)
    assert sorted(decks) == ["MgO", "NiO_highP", "NiO_rocksalt"], (sorted(decks), _said(run))
    # each deck holds its own structure (1.1.6: one NiO deck, the highP cell)
    assert "4.177" in decks["NiO_rocksalt"] and "3.95" not in decks["NiO_rocksalt"], decks["NiO_rocksalt"][:400]
    assert "3.95" in decks["NiO_highP"] and "4.177" not in decks["NiO_highP"], decks["NiO_highP"][:400]
    assert len(fake.calls("sbatch")) == 3
    assert _materials(root, wid) == ["MgO", "NiO_highP", "NiO_rocksalt"]


def test_the_same_file_from_two_folders_runs_twice_and_is_noted(tmp_path):
    fake, env, root = _root(tmp_path)
    _nio(root / "rocksalt" / "NiO.cif", ROCKSALT)
    (root / "copy").mkdir()
    shutil.copyfile(root / "rocksalt" / "NiO.cif", root / "copy" / "NiO.cif")
    _spec(root, ["rocksalt/NiO.cif", "copy/NiO.cif"])
    check = _ok(_mace(root, env, "workflow", "--spec", "spec.json"))
    lines = check.stdout.splitlines()
    assert lines[:2] == ["Inputs: 2 files.", "  File               Runs as        Why"], check.stdout
    assert sorted(lines[2:4]) == [
        "  copy/NiO.cif       NiO_copy       2 files are named NiO: each gets its folder",
        "  rocksalt/NiO.cif   NiO_rocksalt   2 files are named NiO: each gets its folder; identical to copy/NiO.cif"], \
        check.stdout
    w, run = _launch(root, env)
    _ok(run)
    assert sorted(_decks(root, w["workflow_id"])) == ["NiO_copy", "NiO_rocksalt"], _said(run)
    assert len(fake.calls("sbatch")) == 2


def test_a_name_given_in_the_workflow_file_is_used(tmp_path):
    fake, env, root = _root(tmp_path)
    _nio(root / "rocksalt" / "NiO.cif", ROCKSALT)
    _nio(root / "highP" / "NiO.cif", HIGHP)
    _spec(root, ["rocksalt/NiO.cif", {"file": "highP/NiO.cif", "name": "NiO_hp"}])
    check = _ok(_mace(root, env, "workflow", "--spec", "spec.json"))
    assert check.stdout.splitlines()[:4] == [
        "Inputs: 2 files.",
        "  File               Runs as   Why",
        "  rocksalt/NiO.cif   NiO",
        "  highP/NiO.cif      NiO_hp    named in the workflow file"], check.stdout
    w, run = _launch(root, env)
    _ok(run)
    decks = _decks(root, w["workflow_id"])
    assert sorted(decks) == ["NiO", "NiO_hp"], _said(run)
    assert "3.95" in decks["NiO_hp"] and "4.177" in decks["NiO"]
    assert len(fake.calls("sbatch")) == 2


def test_a_given_name_read_as_another_material_is_refused_before_anything_is_written(tmp_path):
    fake, env, root = _root(tmp_path)
    _nio(root / "rocksalt" / "NiO.cif", ROCKSALT)
    _nio(root / "highP" / "NiO.cif", HIGHP)
    _spec(root, ["rocksalt/NiO.cif", {"file": "highP/NiO.cif", "name": "NiO_opt"}])
    p = _mace(root, env, "workflow", "--spec", "spec.json", "--write-plan")
    assert p.returncode == 2, _said(p)
    assert p.stderr.strip() == ('Error: inputs.files: the name "NiO_opt" would be read as the material "NiO"; '
                                'choose another'), p.stderr
    assert not (root / "workflow_configs").exists() or not list((root / "workflow_configs").iterdir())


def test_names_that_differ_only_in_case_are_one_name(tmp_path):
    fake, env, root = _root(tmp_path)
    _nio(root / "a" / "nio.cif", ROCKSALT)
    _nio(root / "b" / "NiO.cif", HIGHP)
    _spec(root, ["a/nio.cif", "b/NiO.cif"])
    names = json.loads(_ok(_mace(root, env, "workflow", "--spec", "spec.json", "--json")).stdout)["names"]
    assert sorted(r["runs_as"] for r in names) == ["NiO_b", "nio_a"], names
    w, run = _launch(root, env)
    _ok(run)
    assert sorted(_decks(root, w["workflow_id"])) == ["NiO_b", "nio_a"], _said(run)
    assert len(fake.calls("sbatch")) == 2


def test_a_workflow_file_without_repeated_names_shows_no_table_and_writes_no_names(tmp_path):
    """A name only one file has: the check prints what it printed before (its lines are pinned:
    tests/test_uxr2_z_spec_check.py), no ``names`` in the JSON, no ``input_names`` in the plan, and ``--write-plan``
    prints what it printed before."""
    fake, env, root = _root(tmp_path)
    _nio(root / "rocksalt" / "NiO.cif", ROCKSALT)
    _mgo(root / "MgO.cif")
    _spec(root, ["rocksalt/NiO.cif", "MgO.cif"])
    check = _ok(_mace(root, env, "workflow", "--spec", "spec.json"))
    lines = check.stdout.splitlines()
    assert lines[0].startswith("OPT_1: ") and "Inputs:" not in check.stdout, check.stdout
    assert "names" not in json.loads(_ok(_mace(root, env, "workflow", "--spec", "spec.json", "--json")).stdout)
    written = _ok(_mace(root, env, "workflow", "--spec", "spec.json", "--write-plan"))
    assert "Inputs:" not in written.stdout and "Runs as" not in written.stdout, written.stdout
    w = _plan(root, env)
    assert "names" not in w
    assert "input_names" not in json.loads(Path(w["plan_file"]).read_text())


# --- 2. one stem, two suffixes; a suffix in capitals; an unlisted MCIF --------------------------------------------------

def test_a_cif_and_an_mcif_of_one_name_both_run(tmp_path):
    fake, env, root = _root(tmp_path)
    _nio(root / "in" / "NiO.cif", ROCKSALT)
    shutil.copyfile(MCIF, root / "in" / "NiO.mcif")
    _spec(root, ["in/NiO.cif", "in/NiO.mcif"])
    w, run = _launch(root, env)
    _ok(run)
    decks = _decks(root, w["workflow_id"])
    assert sorted(decks) == ["NiO_cif", "NiO_mcif"], _said(run)
    assert "4.177" in decks["NiO_cif"] and "2.948" in decks["NiO_mcif"], decks
    assert len(fake.calls("sbatch")) == 2
    assert _materials(root, w["workflow_id"]) == ["NiO_cif", "NiO_mcif"]


def test_a_listed_cif_with_its_suffix_in_capitals_is_read(tmp_path):
    fake, env, root = _root(tmp_path)
    _nio(root / "in" / "NiO.CIF", ROCKSALT)
    _mgo(root / "in" / "MgO.cif")
    _spec(root, ["in/NiO.CIF", "in/MgO.cif"])
    w, run = _launch(root, env)
    _ok(run)
    assert sorted(_decks(root, w["workflow_id"])) == ["MgO", "NiO"], _said(run)
    assert len(fake.calls("sbatch")) == 2


def test_a_listed_cif_with_its_suffix_in_capitals_alone_is_read(tmp_path):
    fake, env, root = _root(tmp_path)
    _nio(root / "in" / "NiO.CIF", ROCKSALT)
    _spec(root, ["in/NiO.CIF"])
    w, run = _launch(root, env)
    _ok(run)
    assert sorted(_decks(root, w["workflow_id"])) == ["NiO"], _said(run)
    assert len(fake.calls("sbatch")) == 1


def test_an_unlisted_mcif_beside_the_listed_cifs_is_not_converted(tmp_path):
    fake, env, root = _root(tmp_path)
    _nio(root / "in" / "NiO.cif", ROCKSALT)
    _mgo(root / "in" / "MgO.cif")
    shutil.copyfile(MCIF, root / "in" / "NiO.mcif")
    _spec(root, ["in/NiO.cif", "in/MgO.cif"])
    w, run = _launch(root, env)
    _ok(run)
    decks = _decks(root, w["workflow_id"])
    assert sorted(decks) == ["MgO", "NiO"], _said(run)
    # the listed NiO.cif's own structure, never the MCIF's R-3m cell
    assert "4.177" in decks["NiO"] and "2.948" not in decks["NiO"], decks["NiO"][:400]
    step = _step(root, w["workflow_id"])
    assert not [p.name for p in step.rglob("*.d12") if "2.948" in p.read_text()]
    assert len(fake.calls("sbatch")) == 2


# --- 3. another code's first step; a structure that does not start -------------------------------------------------

def test_another_codes_first_step_names_its_folders_by_the_run_names(tmp_path):
    fake, env, root = _root(tmp_path)
    _nio(root / "rocksalt" / "NiO.cif", ROCKSALT)
    _nio(root / "highP" / "NiO.cif", HIGHP)
    _spec(root, ["rocksalt/NiO.cif", "highP/NiO.cif"], version=2, sequence=["OPT"], steps={"OPT_1": {"code": "qe"}})
    w, run = _launch(root, env)
    _ok(run)
    step = _step(root, w["workflow_id"])
    inputs = {d.name: sorted(p.name for p in d.glob("*.pwi")) for d in step.iterdir() if d.is_dir()}
    assert sorted(inputs) == ["NiO_highP", "NiO_rocksalt"] and all(len(v) == 1 for v in inputs.values()), \
        (inputs, _said(run))
    assert len(fake.calls("sbatch")) == 2
    assert _materials(root, w["workflow_id"]) == ["NiO_highP", "NiO_rocksalt"]


def _bad(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("data_bad\n_cell_length_a 4.0\n# no cell angles, no atoms: no structure can be read\n")
    return path


def test_a_structure_that_does_not_start_is_named_and_the_status_is_1(tmp_path):
    fake, env, root = _root(tmp_path)
    _nio(root / "NiO.cif", ROCKSALT)
    _mgo(root / "MgO.cif")
    _bad(root / "bad.cif")
    _spec(root, ["MgO.cif", "NiO.cif", "bad.cif"])
    w, run = _launch(root, env)
    assert run.returncode == 1, _said(run)
    assert len(fake.calls("sbatch")) == 2, _said(run)
    assert "mace workflow: 1 of 3 structures did not start: bad.cif: no CRYSTAL input was written" in \
        run.stderr.splitlines(), _said(run)


def test_quick_start_with_a_structure_that_does_not_start_ends_with_1(tmp_path):
    fake, env, root = _root(tmp_path)
    _nio(root / "cifs" / "NiO.cif", ROCKSALT)
    _mgo(root / "cifs" / "MgO.cif")
    _bad(root / "cifs" / "bad.cif")
    run = _mace(root, env, "workflow", "--quick-start", "--cif-dir", "./cifs", "--workflow", "basic_opt")
    assert run.returncode == 1, _said(run)
    assert len(fake.calls("sbatch")) == 2, _said(run)
    assert "mace workflow: 1 of 3 structures did not start: cifs/bad.cif: no CRYSTAL input was written" in \
        run.stderr.splitlines(), _said(run)


# --- 4. no name record in a folder the workflow writes for itself -------------------------------------------------------

def _records(root):
    return sorted(str(p.relative_to(root)) for p in (root / "workflow_outputs").rglob(".mace_names.json*"))


# Python reads this at every start: it notes a converter's file and the variable that makes its folder a stage.
NOTE = """import os
import sys
prog = next((a for a in sys.orig_argv[1:] if os.path.basename(a) == {name!r}), None)
if prog:
    with open({seen!r}, "a") as fh:
        fh.write(os.path.realpath(prog) + " " + repr(os.environ.get("MACE_NAMES_STAGE")) + "\\n")
"""


def _watch(tmp, folder, converter):
    """(PYTHONPATH that notes the calls of ``converter``, the notes, the file that a copy of its name in the project
    folder ``folder`` would write)."""
    real, site = REPO_ROOT / converter, tmp / "site"
    site.mkdir()
    seen, copy_ran = tmp / "seen.txt", tmp / "copy_ran"
    (site / "sitecustomize.py").write_text(NOTE.format(name=real.name, seen=str(seen)))
    (folder / real.name).write_text(f"open({str(copy_ran)!r}, 'w').close()\n")
    return str(site), seen, copy_ran


def test_the_cif_conversion_writes_no_name_record_in_the_step_folders(tmp_path):
    fake, env, root = _root(tmp_path)
    _three(root)
    site, seen, copy_ran = _watch(tmp_path, root, "Crystal_d12/NewCifToD12.py")
    w, run = _launch(root, dict(env, PYTHONPATH=site))
    _ok(run)
    assert len(fake.calls("sbatch")) == 3
    # MACE's own converter, once, in a stage of its own; the file of its name in the project folder never ran
    assert seen.read_text().splitlines() == [f"{REPO_ROOT / 'Crystal_d12/NewCifToD12.py'} '1'"], _said(run)
    assert not copy_ran.exists()
    assert _records(root) == []


def test_the_properties_step_writes_no_name_record_in_its_folder(tmp_path):
    """OPT then BAND from a deck: the OPT completes through the job callback, which writes the BAND deck with
    ``mace opt2d3``'s converter in the step's folder."""
    out = find_data("OPT/1_dia_opt_rev1.out")
    deck = find_data("OPT/1_dia_opt_rev1.d12")
    fake, env, root = _root(tmp_path)
    shutil.copy(deck, root / deck.name)
    (root / "spec.json").write_text(json.dumps({"version": 1, "inputs": {"type": "d12", "files": [deck.name]},
                                                "sequence": ["OPT", "BAND"]}))
    w = _plan(root, env)
    _ok(_mace(root, env, *w["launch"][1:]))
    db = _db(root, w["workflow_id"])
    (row,) = rows(db).values()
    work = Path(row["input_file"]).parent
    stem = Path(row["input_file"]).stem
    shutil.copy(out, work / f"{stem}.out")
    (work / f"{stem}.f9").write_bytes(b"not a real density matrix: the workflow copies it, never reads it\n")
    exports = dict(re.findall(r'^export (MACE_WORKFLOW_ID|MACE_CONTEXT_DIR|MACE_ISOLATION_MODE)="([^"]*)"',
                              (work / f"{stem}.sh").read_text(), re.M))
    site, seen, copy_ran = _watch(tmp_path, work, "Crystal_d3/CRYSTALOptToD3.py")
    fake.set_record(row["slurm_job_id"], state="COMPLETED")
    cb = _ok(callback(env, work, db, mode="completion", extra_env=dict(exports, SLURM_JOB_ID=row["slurm_job_id"],
                                                                                   PYTHONPATH=f"{site}:{REPO_ROOT}")))
    band = [r for r in rows(db).values() if r["calc_type"] == "BAND"]
    assert len(band) == 1 and band[0]["slurm_job_id"], cb.stdout[-3000:] + cb.stderr[-3000:]
    assert seen.read_text().splitlines() == [f"{REPO_ROOT / 'Crystal_d3/CRYSTALOptToD3.py'} '1'"], cb.stdout[-3000:]
    assert not copy_ran.exists()
    assert _records(root) == []
