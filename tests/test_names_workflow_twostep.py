"""An OPT deck and an SP deck of one material run as one material in two steps (NAMES-b3; round 252 B; S-70).

Marcus (round 252 B): "mace should be smart enough to see if the material was the same material but diff calc types,
whether its 1 word calc type difference, or if its the name with a long string as a manual made followup".

1. A workflow file listing ``NiO_opt.d12`` and ``NiO_sp.d12`` (one structure) with a sequence that holds both types
   shows one material in two steps before anything is written (``Inputs: 2 files, 1 material to run.``, the Why of
   each row its step) and keeps them in the plan as ``input_steps``. A sequence without an SP step refuses the pair
   with a sentence that names the SP step. 1.1.6 refused every such pair ("give the same material name NiO; rename
   one"); 1.2.0 before this refused it with a sentence naming both as steps of one material.
2. The OPT deck runs first, alone, in ``step_001_OPT/NiO/``; when it completes, the SP step is made from its result
   with the SP deck as the settings source: the SP deck's functional and k-point mesh, the optimized geometry. One
   material, two calculations; the status says where the SP step's settings came from.
3. An OPT deck whose own output finished, beside the SP deck ``mace opt2d12`` wrote from that output: the OPT is not
   run again, and the SP deck itself runs as the SP step (its bytes in ``step_002_SP/dia/``).
4. ``mace submit --progress`` takes the same route.
5. The interactive planner and the quick start still start a material once: they refuse the pair and say which
   commands run both.

Through ``mace_cli`` with the logging fake SLURM (tests/fake_slurm.py) and the job callback (manager.py), as
tests/test_workflow_first_step_folder.py drives them. The decks are the real CRYSTAL23 diamond OPT deck of
tests/data/existing_calcs (``fresh_opt.d12``) and its finished run ``dia_opt.out``; an SP deck is that deck without
its OPTGEOM block, its functional and SHRINK changed so that they differ from the OPT's.
"""
import importlib.util
import json
import re
import shutil
from pathlib import Path

import pytest

from array_helpers import callback, rows
from fake_slurm import FakeSlurm
from test_array_default_path_golden import _env, _mace

DATA = Path(__file__).resolve().parent / "data" / "existing_calcs"
OPT = (DATA / "fresh_opt.d12").read_text()
needs_ase = pytest.mark.skipif(importlib.util.find_spec("ase") is None,
                               reason="two decks are compared by the structures ASE reads")
pytestmark = needs_ase


def _sp(text=OPT):
    """The deck as a single point (its OPTGEOM ... ENDOPT block taken out), with a functional and a k-point mesh of
    its own."""
    lines = text.splitlines(keepends=True)
    start, end = lines.index("OPTGEOM\n"), lines.index("ENDOPT\n")
    sp = "".join(lines[:start] + lines[end + 1:])
    return sp.replace("B3LYP-D3", "PBE0-D3").replace("SHRINK\n12 24\n", "SHRINK\n8 16\n")


SP = _sp()
PAIR = {"NiO_opt.d12": OPT, "NiO_sp.d12": SP}


def _folder(tmp_path, decks):
    fake = FakeSlurm(tmp_path)
    env = _env(tmp_path, fake)
    env["XDG_CACHE_HOME"] = str(tmp_path / "cache")
    env["MACE_SITE_CONFIG"] = "none"
    root = tmp_path / "decks"
    root.mkdir()
    for name, text in decks.items():
        (root / name).write_text(text)
    return fake, env, root


def _said(p):
    return " ".join((p.stdout + " " + p.stderr).split())


def _ok(p):
    assert p.returncode == 0, p.stdout[-4000:] + p.stderr[-4000:]
    return p


def _spec(root, files, sequence=("OPT", "SP", "BAND")):
    (root / "spec.json").write_text(json.dumps({"version": 1, "sequence": list(sequence),
                                                "inputs": {"type": "d12", "files": files}}))


def _wid(p):
    m = re.search(r"Workflow ID:\s*(workflow_\S+)", p.stdout + p.stderr)
    return m.group(1) if m else None


def _db(root, wid):
    return root / f".mace_context_{wid}" / "materials.db"


def _complete(fake, env, db, row):
    """The first step's job finishes with the real diamond OPT output; its completion callback runs."""
    deck = Path(row["input_file"])
    shutil.copy(DATA / "dia_opt.out", deck.with_suffix(".out"))
    exports = dict(re.findall(r'^export (MACE_WORKFLOW_ID|MACE_CONTEXT_DIR|MACE_ISOLATION_MODE)="([^"]*)"',
                              deck.with_suffix(".sh").read_text(), re.M))
    fake.set_record(row["slurm_job_id"], state="COMPLETED")
    cb = _ok(callback(env, deck.parent, db, mode="completion", extra_env=dict(exports, SLURM_JOB_ID=row["slurm_job_id"])))
    assert rows(db)[row["calc_id"]]["status"] == "completed", cb.stdout[-3000:]
    return cb


def _settings(row):
    return json.loads(row.get("settings_json") or "{}")


def _records(deck_text, keyword):
    lines = deck_text.splitlines()
    return lines[lines.index(keyword) + 1]


def _the_sp_step_has_the_sp_decks_settings_on_the_optimized_structure(root, wid, db):
    by_type = {r["calc_type"]: r for r in rows(db).values()}
    assert sorted(by_type) == ["OPT", "SP"], sorted(by_type)
    assert {r["material_id"] for r in rows(db).values()} == {"NiO"}
    assert _settings(by_type["OPT"]).get("workflow_step") == 1
    assert _settings(by_type["SP"]).get("step_number") == 2
    sp_deck = Path(by_type["SP"]["input_file"])
    assert sp_deck.parent.parent == root / "workflow_outputs" / wid / "step_002_SP"
    text = sp_deck.read_text()
    assert "PBE0-D3" in text and "B3LYP-D3" not in text, text
    assert _records(text, "SHRINK") == "8 16", text
    assert "OPTGEOM" not in text
    # the OPT's final cell (dia_opt.out), not the SP deck's own
    assert "3.54481120" in text and "3.55677029" not in text, text
    return by_type


# --- 1. the table and the plan key ---------------------------------------------------------------------------------

TABLE = ["Inputs: 2 files, 1 material to run.",
         "NiO_opt.d12 NiO OPT: the first step",
         "NiO_sp.d12 NiO SP: the settings of the SP step; it runs on the optimized structure"]


def test_an_opt_and_an_sp_deck_of_one_material_are_shown_as_its_two_steps(tmp_path):
    fake, env, root = _folder(tmp_path, PAIR)
    _spec(root, ["NiO_opt.d12", "NiO_sp.d12"])
    check = _ok(_mace(root, env, "workflow", "--spec", "spec.json"))
    said = _said(check)
    for line in TABLE:
        assert line in said, said[-3000:]
    assert "SP_2: settings deck NiO_sp.d12 (NiO)" in said, said[-3000:]
    w = json.loads(_ok(_mace(root, env, "workflow", "--spec", "spec.json", "--write-plan", "--json")).stdout)
    assert [r["runs_as"] for r in w["names"]] == ["NiO", "NiO"], w.get("names")
    plan = json.loads(Path(w["plan_file"]).read_text())
    assert plan["input_steps"] == {"NiO": {"OPT": str(root / "NiO_opt.d12"), "SP": str(root / "NiO_sp.d12")}}
    assert not fake.calls("sbatch")


def test_a_sequence_without_the_sp_step_refuses_the_pair_naming_the_step(tmp_path):
    fake, env, root = _folder(tmp_path, PAIR)
    _spec(root, ["NiO_opt.d12", "NiO_sp.d12"], sequence=("OPT", "BAND"))
    p = _mace(root, env, "workflow", "--spec", "spec.json", "--write-plan")
    assert p.returncode == 2, _said(p)[-2000:]
    assert ("NiO_opt.d12 (OPT) and NiO_sp.d12 (SP) are two steps of the material NiO, but the workflow (OPT, BAND) "
            "has no SP step: neither is started. Add an SP step to the sequence, or list one of them.") in _said(p)
    assert not list(root.glob("workflow_configs/workflow_plan_*.json")) and not fake.calls("sbatch")


# --- 2. the OPT deck first; the SP step with the SP deck's settings ------------------------------------------------

def test_the_opt_deck_runs_first_and_the_sp_step_takes_the_sp_decks_settings(tmp_path):
    fake, env, root = _folder(tmp_path, PAIR)
    _spec(root, ["NiO_opt.d12", "NiO_sp.d12"])
    w = json.loads(_ok(_mace(root, env, "workflow", "--spec", "spec.json", "--write-plan", "--json")).stdout)
    wid = w["workflow_id"]
    p = _ok(_mace(root, env, *w["launch"][1:]))
    db = _db(root, wid)
    (row,) = rows(db).values()
    assert row["calc_type"] == "OPT" and row["material_id"] == "NiO", _said(p)[-2000:]
    assert Path(row["input_file"]) == root / "workflow_outputs" / wid / "step_001_OPT" / "NiO" / "NiO_opt.d12"
    assert Path(row["input_file"]).read_text() == OPT
    assert len(fake.calls("sbatch")) == 1
    _complete(fake, env, db, row)
    _the_sp_step_has_the_sp_decks_settings_on_the_optimized_structure(root, wid, db)
    assert len(fake.calls("sbatch")) == 2
    st = json.loads(_ok(_mace(root, env, "workflow", "--status", wid, "--json")).stdout)
    assert [m["material_id"] for m in st["materials"]] == ["NiO"]
    assert {n["calc_type"]: n.get("settings_from") for n in st["materials"][0]["nodes"]} == \
        {"OPT": None, "SP": "NiO_sp.d12", "BAND": None}
    text = _ok(_mace(root, env, "workflow", "--status", wid)).stdout
    assert "NiO SP: settings from NiO_sp.d12" in text, text


# --- 3. a finished OPT and the SP deck written from it --------------------------------------------------------------

def test_a_finished_opt_and_the_sp_deck_written_from_it_run_the_sp_deck_itself(tmp_path):
    fake, env, root = _folder(tmp_path, {})
    for name in ("dia_opt.d12", "dia_opt.out"):
        shutil.copy(DATA / name, root / name)
    gen = root / "gen"
    gen.mkdir()
    _ok(_mace(root, env, "opt2d12", "--out-file", "dia_opt.out", "--d12-file", "dia_opt.d12", "--calc-type", "SP",
              "--non-interactive", "--output-dir", str(gen)))
    (made,) = gen.glob("*.d12")
    sp = root / made.name
    shutil.move(str(made), str(sp))
    shutil.rmtree(gen)
    assert sorted(f.name for f in root.glob("*.d12")) == sorted(["dia_opt.d12", sp.name])
    p = _ok(_mace(root, env, "submit", "--progress", "opt_sp", "."))
    said = _said(p)
    assert "Inputs: 2 files, 1 material to run." in said, said[-3000:]
    assert f"{sp.name} dia SP: continues dia_opt.d12's finished run as the SP step" in said, said[-3000:]
    wid = _wid(p)
    db = _db(root, wid)
    by_type = {r["calc_type"]: r for r in rows(db).values()}
    assert sorted(by_type) == ["OPT", "SP"], said[-3000:]
    assert by_type["OPT"]["status"] == "completed" and not by_type["OPT"]["slurm_job_id"]
    staged = Path(by_type["SP"]["input_file"])
    assert staged == root / "workflow_outputs" / wid / "step_002_SP" / "dia" / "dia_sp.d12"
    assert staged.read_bytes() == sp.read_bytes()
    assert by_type["SP"]["slurm_job_id"] and _settings(by_type["SP"]).get("workflow_step") == 2
    assert len(fake.calls("sbatch")) == 1


# --- 4. mace submit --progress --------------------------------------------------------------------------------------

def test_submit_progress_runs_the_pair_as_two_steps(tmp_path):
    fake, env, root = _folder(tmp_path, PAIR)
    p = _ok(_mace(root, env, "submit", "--progress", "opt_sp", "."))
    said = _said(p)
    for line in TABLE:
        assert line in said, said[-3000:]
    wid = _wid(p)
    db = _db(root, wid)
    (row,) = rows(db).values()
    assert row["calc_type"] == "OPT" and Path(row["input_file"]).parent.name == "NiO"
    plan = json.loads(next((root / "workflow_configs").glob("workflow_plan_*.json")).read_text())
    assert plan["input_steps"] == {"NiO": {"OPT": str(root / "NiO_opt.d12"), "SP": str(root / "NiO_sp.d12")}}
    assert len(fake.calls("sbatch")) == 1
    _complete(fake, env, db, row)
    _the_sp_step_has_the_sp_decks_settings_on_the_optimized_structure(root, wid, db)
    assert len(fake.calls("sbatch")) == 2


# --- 5. the quick start starts a material once ----------------------------------------------------------------------

def test_the_quick_start_still_refuses_two_steps_of_one_material(tmp_path):
    fake, env, root = _folder(tmp_path, PAIR)
    p = _mace(root, env, "workflow", "--quick-start", "--d12-dir", ".", "--workflow", "opt_sp")
    assert p.returncode == 1, _said(p)[-2000:]
    assert ("NiO_opt.d12 (OPT) and NiO_sp.d12 (SP) are two steps of the material NiO: this way of starting a "
            "workflow starts a material once. List NiO_opt.d12, or give both in a workflow file (mace workflow "
            "--spec) or to mace submit --progress, which run NiO_sp.d12 as the SP step.") in _said(p), _said(p)[-2000:]
    assert not fake.calls("sbatch")
