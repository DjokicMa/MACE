"""Decks of one name in a workflow (NAMES-b2 row 1; round 246 answer 1, round 252 B).

1. Two decks of one material name and one calculation type (``NiO_PBE.d12``, ``NiO_HSE06.d12``, both OPT) in a
   workflow file or in ``mace submit --progress`` run under names of their own (``NiO-PBE``, ``NiO-HSE06``), shown
   first, whatever the order of the list (S-55). 1.1.6 and 1.2.0 before this refused them: "... give the same
   material name NiO; rename one". ``mace submit --progress-plan PLAN NiO_PBE.d12`` alone runs as the plan's
   ``NiO-PBE``.
2. Two decks of one name and different calculation types (an OPT deck and an SP deck) are recognized as two steps
   of one material when MACE can show they hold one structure, and run as its two steps (S-70; NAMES-b3). The
   type is read from what the deck holds, never from its name: an SP deck under a long generated name with ``opt``
   in it is still the SP step. When MACE cannot show it (an SP deck relaxed elsewhere beside an OPT deck that never
   ran), both are refused with the other sentence.
3. A byte copy of an OPT deck under an SP name is a second OPT deck: two runs of one type, named apart.
4. A plan an older MACE wrote (no ``input_names``) keeps its names: ``NiO``, ``NiO_2``.

Through ``mace_cli`` with the logging fake SLURM (tests/fake_slurm.py). The decks are the real CRYSTAL23 diamond
OPT deck of tests/data/existing_calcs (``fresh_opt.d12``); an SP deck is that deck without its OPTGEOM block.
"""
import importlib.util
import json
import shutil
from pathlib import Path

import pytest

from array_helpers import rows
from fake_slurm import FakeSlurm
from test_array_default_path_golden import _env, _mace

DATA = Path(__file__).resolve().parent / "data"
OPT = (DATA / "existing_calcs" / "fresh_opt.d12").read_text()
OLD_PLAN = DATA / "names" / "planner_plan_base.json"
MGO = Path(__file__).resolve().parents[1] / "examples" / "gui" / "structures" / "MgO.cif"


def _sp(text=OPT):
    """The deck as a single point: its OPTGEOM ... ENDOPT block taken out."""
    lines = text.splitlines(keepends=True)
    start, end = lines.index("OPTGEOM\n"), lines.index("ENDOPT\n")
    return "".join(lines[:start] + lines[end + 1:])


def _folder(tmp_path, decks):
    """A folder holding ``decks`` ({name: text}), the fake SLURM first on PATH: (fake, env, folder)."""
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
    """What the command printed, its lines joined (a long line may wrap)."""
    return " ".join((p.stdout + " " + p.stderr).split())


def _ok(p):
    assert p.returncode == 0, p.stdout[-4000:] + p.stderr[-4000:]
    return p


def _spec(root, files):
    (root / "spec.json").write_text(json.dumps({"version": 1, "template": "opt_sp",
                                                "inputs": {"type": "d12", "files": files}}))


def _materials(root, wid):
    db = root / f".mace_context_{wid}" / "materials.db"
    return sorted({r["material_id"] for r in rows(db).values()})


def _first_folders(root, wid):
    return sorted(p.name for p in (root / "workflow_outputs" / wid / "step_001_OPT").iterdir() if p.is_dir())


def _wid(p):
    import re
    m = re.search(r"Workflow ID:\s*(workflow_\S+)", p.stdout + p.stderr)
    return m.group(1) if m else None


TWO = {"NiO_PBE.d12": OPT, "NiO_HSE06.d12": OPT.replace("B3LYP-D3", "HSE06")}


# --- 1. one type: named apart (S-55) -----------------------------------------------------------------------------

@pytest.mark.parametrize("order", [["NiO_PBE.d12", "NiO_HSE06.d12"], ["NiO_HSE06.d12", "NiO_PBE.d12"]])
def test_two_decks_of_one_type_in_a_workflow_file_run_under_names_of_their_own(tmp_path, order):
    fake, env, root = _folder(tmp_path, TWO)
    _spec(root, order)
    check = _ok(_mace(root, env, "workflow", "--spec", "spec.json"))
    said = _said(check)
    assert "Inputs: 2 files." in said, said[-2000:]
    assert "NiO_HSE06.d12 NiO-HSE06 2 files are named NiO: each gets the rest of its file name" in said, said[-2000:]
    assert "NiO_PBE.d12 NiO-PBE 2 files are named NiO: each gets the rest of its file name" in said, said[-2000:]
    w = json.loads(_ok(_mace(root, env, "workflow", "--spec", "spec.json", "--write-plan", "--json")).stdout)
    assert sorted(r["runs_as"] for r in w["names"]) == ["NiO-HSE06", "NiO-PBE"], w.get("names")
    plan = json.loads(Path(w["plan_file"]).read_text())
    assert plan["input_names"] == {str(root / "NiO_HSE06.d12"): "NiO-HSE06", str(root / "NiO_PBE.d12"): "NiO-PBE"}
    p = _ok(_mace(root, env, *w["launch"][1:]))
    wid = w["workflow_id"]
    assert _first_folders(root, wid) == ["NiO-HSE06", "NiO-PBE"], _said(p)[-2000:]
    assert _materials(root, wid) == ["NiO-HSE06", "NiO-PBE"]
    assert len(fake.calls("sbatch")) == 2


def test_two_decks_of_one_type_in_submit_progress_run_under_names_of_their_own(tmp_path):
    fake, env, root = _folder(tmp_path, TWO)
    p = _ok(_mace(root, env, "submit", "--progress", "opt_sp", "."))
    wid = _wid(p)
    said = _said(p)
    assert "NiO_PBE.d12 NiO-PBE 2 files are named NiO: each gets the rest of its file name" in said, said[-2000:]
    assert _first_folders(root, wid) == ["NiO-HSE06", "NiO-PBE"]
    assert _materials(root, wid) == ["NiO-HSE06", "NiO-PBE"]
    plan = json.loads(next((root / "workflow_configs").glob("workflow_plan_*.json")).read_text())
    assert sorted(plan["input_names"].values()) == ["NiO-HSE06", "NiO-PBE"]
    assert len(fake.calls("sbatch")) == 2


def test_one_deck_of_a_plan_launched_alone_runs_under_the_plans_name(tmp_path):
    fake, env, root = _folder(tmp_path, TWO)
    _spec(root, ["NiO_PBE.d12", "NiO_HSE06.d12"])
    w = json.loads(_ok(_mace(root, env, "workflow", "--spec", "spec.json", "--write-plan", "--json")).stdout)
    p = _ok(_mace(root, env, "submit", "--progress-plan", w["plan_file"], "NiO_PBE.d12"))
    assert _first_folders(root, w["workflow_id"]) == ["NiO-PBE"], _said(p)[-2000:]
    assert _materials(root, w["workflow_id"]) == ["NiO-PBE"]
    assert len(fake.calls("sbatch")) == 1


def test_a_byte_copy_of_an_opt_deck_under_an_sp_name_is_a_second_opt_run(tmp_path):
    fake, env, root = _folder(tmp_path, {"NiO_opt.d12": OPT, "NiO_sp.d12": OPT})
    p = _ok(_mace(root, env, "submit", "--progress", "opt_sp", "."))
    said = _said(p)
    assert "NiO_sp.d12 NiO-sp 2 files are named NiO: each gets the rest of its file name; identical to NiO_opt.d12" \
        in said, said[-2000:]
    assert _first_folders(root, _wid(p)) == ["NiO-opt", "NiO-sp"]


# --- 2. different types: two steps of one material (S-70) --------------------------------------------------------

STEPS = ["Inputs: 2 files, 1 material to run.", "NiO_opt.d12 NiO OPT: the first step",
         "{sp} NiO SP: the settings of the SP step; it runs on the optimized structure"]
NOT_SHOWN = ('NiO_opt.d12 (OPT) and NiO_sp.d12 (SP) are two steps of the material NiO, but MACE cannot show they '
             'hold one structure: neither is started. List one of them (in the workflow file, or to mace submit '
             '--progress).')
# a generated follow-up name with two words edited by hand (PBE-D3 to HSE06-D3, sp to SCF): its words read OPT
LONG = "NiO_opt_BULK_OPTGEOM_symm_CRYSTAL_OPT_symm_HSE06-D3_POB-TZVP-REV2_optimized_SCF_HSE06-D3_optimized.d12"
needs_ase = pytest.mark.skipif(importlib.util.find_spec("ase") is None,
                               reason="two decks are compared by the structures ASE reads")


@needs_ase
def test_an_opt_and_an_sp_deck_of_one_structure_are_named_as_steps_of_one_material(tmp_path):
    fake, env, root = _folder(tmp_path, {"NiO_opt.d12": OPT, "NiO_sp.d12": _sp()})
    p = _ok(_mace(root, env, "submit", "--progress", "opt_sp", "."))
    for line in STEPS:
        assert line.format(sp="NiO_sp.d12") in _said(p), _said(p)[-2000:]
    assert len(fake.calls("sbatch")) == 1 and _first_folders(root, _wid(p)) == ["NiO"]
    _spec(root, ["NiO_opt.d12", "NiO_sp.d12"])
    p = _ok(_mace(root, env, "workflow", "--spec", "spec.json"))
    assert STEPS[0] in _said(p), _said(p)[-2000:]


@needs_ase
def test_an_sp_deck_under_a_long_generated_name_is_still_the_sp_step(tmp_path):
    fake, env, root = _folder(tmp_path, {"NiO_opt.d12": OPT, LONG: _sp()})
    p = _ok(_mace(root, env, "submit", "--progress", "opt_sp", "."))
    assert STEPS[2].format(sp=LONG) in _said(p), _said(p)[-2000:]
    assert len(fake.calls("sbatch")) == 1


def test_an_sp_deck_relaxed_elsewhere_beside_an_opt_deck_that_never_ran_is_refused(tmp_path):
    fake, env, root = _folder(tmp_path, {"NiO_opt.d12": OPT, "NiO_sp.d12": _sp().replace("3.55677029", "3.57120000")})
    p = _mace(root, env, "submit", "--progress", "opt_sp", ".")
    assert p.returncode == 1, _said(p)[-2000:]
    assert NOT_SHOWN in _said(p), _said(p)[-2000:]
    assert not fake.calls("sbatch")


# --- 4. a plan an older MACE wrote ---------------------------------------------------------------------------------

def _nio(path, a):
    text = MGO.read_text()
    for old, new in (("data_MgO", "data_NiO"), ("'MgO'", "'NiO'"), ("Mg1 Mg", "Ni1 Ni"), ("4.2120", a)):
        text = text.replace(old, new)
    path.write_text(text)


@pytest.mark.skipif(importlib.util.find_spec("ase") is None, reason="the CIF conversion reads CIF files with ASE")
def test_a_plan_an_older_mace_wrote_keeps_its_names(tmp_path):
    fake, env, root = _folder(tmp_path, {})
    _nio(root / "NiO_bulk.cif", "4.1770")
    _nio(root / "NiO_slab.cif", "3.9500")
    plan = json.loads(OLD_PLAN.read_text().replace("@ROOT@", str(root)))
    assert "input_names" not in plan
    (root / "workflow_configs").mkdir()
    pf = root / "workflow_configs" / f"workflow_plan_{plan['workflow_id'][len('workflow_'):]}.json"
    pf.write_text(json.dumps(plan, indent=2))
    p = _mace(root, env, "workflow", "--execute", str(pf))      # no list says who wrote it: the user allows the folder
    assert p.returncode == 1 and "To allow it: mace queue trust " in _said(p), _said(p)[-2000:]
    _ok(_mace(root, env, "queue", "trust", str(root)))
    p = _ok(_mace(root, env, "workflow", "--execute", str(pf)))
    assert _first_folders(root, plan["workflow_id"]) == ["NiO", "NiO_2"], _said(p)[-2000:]


def test_the_name_of_a_numbered_material_reads_back():
    from mace.database.materials import create_material_id_from_file
    assert create_material_id_from_file("NiO_2_opt.out") == "NiO_2"
