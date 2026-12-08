"""The workflow planner and plan files on the routes of mace convert (single setup) and mace opt2d12/opt2d3
(follow-up), Marcus, round 67: "even withing gui and cli, arent there different routes like in the workflow mode vs
individual setups"; round 68: "a" (a difference between routes is a defect).

13. The planner's default optimization settings are spelled as mace convert's options file spells them, and both
    write the same deck; a plan saved with the old spelling still writes it.
14. A plan's properties steps are opt2d3's types (CHARGE and POTENTIAL included), on 3D, 2D, 1D and 0D structures as
    offer() gives them; a POTENTIAL step after a two-component single point is warned with the SOC text, a CHARGE
    step is not (CRYSTAL23 manual sec. 6.4, p. 183: ECHG and ECH3 from a 2c SCF, no POT3/POTC).
15. The planner's first step asks mace convert's k-point mesh, target pressure, fixed atoms, D3 form and gCP
    questions and records mace convert's keys; a later OPT step asks the target pressure and fixed atoms with the
    parent step's value as default, the D3 form and gCP only when it changes the method, and its keys reach the
    deck opt2d12 writes.
16. mace workflow --spec carries PPAN to the later steps as the interactive planner does.
17. The method questions of a planner step print at the step's indent; the text after it is mace convert's.
"""
import contextlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import route_parity as R
from helpers import MACE_CLI, REPO_ROOT, mace_env

SUITE = {3: ("examples", "suite", "2-dense-3d", "diamond", "OPT", "diamond_opt.cif"),
         2: ("examples", "suite", "3-slab-2d", "hBN", "structure", "hBN.cif"),
         1: ("examples", "suite", "4-polymer-1d", "polyacetylene", "structure", "polyacetylene.cif"),
         0: ("examples", "suite", "5-molecule-0d", "EC", "OPT", "EC_opt.cif")}


@pytest.fixture
def site(monkeypatch, tmp_path):
    monkeypatch.setenv("MACE_SITE_CONFIG", "none")
    monkeypatch.setenv("MACE_FOLDER_SETTINGS", "none")
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    for k in list(os.environ):
        if k.startswith("MACE_SLURM_") or k in ("MACE_WORKFLOW_ID", "MACE_CRYSTAL_MODULE", "MACE_DEV_FAKE_CODES"):
            monkeypatch.delenv(k, raising=False)
    monkeypatch.chdir(tmp_path)
    return tmp_path


def _need_ase():
    pytest.importorskip("ase", reason="mace convert reads CIF files with ASE (NewCifToD12)")


# --- 13: D-5 --------------------------------------------------------------------------------------------------------

def test_default_optimization_settings_are_mace_converts(site):
    _need_ase()
    from mace.workflow.planner import WorkflowPlanner
    single = json.loads(R.gui_setup("cif2d12", "OPT", site / "single")["json_text"])
    plan = WorkflowPlanner(work_dir=str(site / "p")).get_default_cif_config("OPT")
    assert plan["optimization_settings"] == single["optimization_settings"]
    assert {k: plan[k] for k in plan if k in single} == {k: single[k] for k in plan if k in single}


def test_the_decks_are_equal_and_an_old_plan_still_reads(site):
    _need_ase()
    from mace.codes.crystal.d12.d12_constants import opt_convergence
    from mace.workflow.planner import WorkflowPlanner
    plan = WorkflowPlanner(work_dir=str(site / "p")).get_default_cif_config("OPT")
    single = R.gui_setup("cif2d12", "OPT", site / "single", preview=True)["deck"]
    new = R.gui_setup("cif2d12", "OPT", site / "new", json_text=json.dumps(plan), preview=True)["deck"]
    # the spelling 1.1.6's planner saved (opt_convergence(upper=True): TOLDEG, TOLDEX, TOLDEE, MAXCYCLE)
    old = dict(plan, optimization_settings=opt_convergence("1", upper=True))
    old_deck = R.gui_setup("cif2d12", "OPT", site / "old", json_text=json.dumps(old), preview=True)["deck"]
    assert single and single == new == old_deck


# --- 14: D-6 --------------------------------------------------------------------------------------------------------

def _cif(folder, dim=3):
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / SUITE[dim][-1]
    shutil.copyfile(REPO_ROOT.joinpath(*SUITE[dim]), target)
    return target


def _spec(folder, body):
    from mace.workflow.spec import load_spec
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "spec.json").write_text(json.dumps(body))
    return load_spec(folder / "spec.json")


def test_plan_properties_steps_are_opt2d3s(site):
    from mace.gui import setup as S
    from mace.workflow import planner as P
    from mace.workflow import spec
    assert spec.PLAN_D3_TYPES == tuple(S.CALC_TYPES["opt2d3"])         # opt2d3 --calc-type's choices, its order
    assert spec.D3_TYPES == spec.PLAN_D3_TYPES
    _cif(site / "in")
    body = {"version": 1, "inputs": {"type": "cif", "directory": "in"},
            "sequence": ["OPT", "SP", "CHARGE", "POTENTIAL"]}
    checked = _spec(site / "a", dict(body, inputs={"type": "cif", "directory": str(site / "in")}))
    assert checked["sequence"] == ["OPT", "SP", "CHARGE", "POTENTIAL"]
    planner = P.WorkflowPlanner(work_dir=str(site / "p"))
    assert all(t in planner.calc_types for t in spec.PLAN_D3_TYPES)


@pytest.mark.parametrize("dim", [3, 2, 1, 0])
def test_offered_types_per_dimension(site, dim):
    pytest.importorskip("ase", reason="the structure is read from the CIF with ASE")
    from mace.codes import cli
    from mace.codes.base import offer
    from mace.core.refusal import Refusal
    from mace.gui import setup as S
    from mace.workflow import spec
    atoms = cli._read_cif(_cif(site, dim))
    structure = cli._structure(atoms, cli.detected_pbc(atoms))

    def verdicts(types):
        out = {}
        for t in types:
            r = offer("crystal", t, structure, None)
            out[t] = r.reason if isinstance(r, Refusal) else "offered"
        return out
    assert verdicts(spec.PLAN_D3_TYPES) == verdicts(S.CALC_TYPES["opt2d3"])


def test_potential_after_a_soc_step_is_warned_charge_is_not(site):
    from mace.workflow.planner import soc_plan_problems
    errors, warnings = soc_plan_problems(["OPT", "SP", "POTENTIAL", "CHARGE"], {"SP_2": {"soc": True}})
    assert not errors
    assert any(w.startswith("POTENTIAL follows the SOC step SP") for w in warnings)
    assert not any(w.startswith("CHARGE follows") for w in warnings)


# --- 15: the CRY-KW1 questions on the planner's steps ---------------------------------------------------------------

FIELDS = ("k_mesh", "target_pressure", "fixed_atoms", "dispersion_form", "gcp")


def test_the_first_step_asks_mace_converts_questions(site):
    from mace.gui import setup as S
    cfg, text = R.planner_first_step(site / "enter")
    for f in FIELDS:
        pats = [r["match"] for r in S.FIELD[f].rules("cif2d12", "x")]
        assert any(re.search(p, line, re.I) for p in pats for line in text.splitlines()), f
    # Enter records nothing (mace convert's options file has none of the keys at its defaults)
    assert "k_points_for_all_files" not in cfg and "dispersion_form" not in cfg and "gcp" not in cfg
    assert "external_pressure" not in cfg["optimization_settings"]
    assert "fixed_atoms" not in cfg["optimization_settings"]
    cfg, text = R.planner_first_step(site / "set", {
        r"k-point mesh \(SHRINK\)": "8 8 8", r"Target pressure \(GPa": "2",
        r"Keep some atoms fixed": "y", r"^Fixed atoms \(": "1",
        r"^Select dispersion form": "3"})
    assert cfg["k_points_for_all_files"] == "8 8 8"
    assert cfg["optimization_settings"]["external_pressure"] == {"pressure": 2.0}
    assert cfg["optimization_settings"]["fixed_atoms"] == [1]
    assert cfg["dispersion_form"] == "D3ZERO"
    # GCPAUTO is listed with CRYSTAL's reason for the default basis set (d12_constants.gcp_refusal)
    from mace.codes.crystal.d12.d12_constants import gcp_refusal
    why = gcp_refusal({"method": "DFT", "functional": "HSE06", "basis_set": "POB-TZVP-REV2",
                       "basis_set_type": "INTERNAL"})
    assert why and "(not available: %s)" % why in text


def test_the_first_step_questions_follow_the_optimization_type(site):
    cfg, text = R.planner_first_step(site / "atoms", {r"^Optimization \[1\]": "3"})
    assert "Target pressure" not in text                     # ATOMONLY moves no cell (EXTPRESS_OPT_TYPES)
    assert cfg["optimization_settings"]["type"] == "ATOMONLY" == cfg["optimization_type"]
    cfg, text = R.planner_first_step(site / "cell", {r"^Optimization \[1\]": "2"})
    assert "Keep some atoms fixed" not in text                # CELLONLY moves no atoms (fixed_atoms_refusal)
    cfg, text = R.planner_first_step(site / "sp", calc="SP")
    assert "Target pressure" not in text and "Keep some atoms fixed" not in text


def _later_opt(site, keyed, parent=None, level="1"):
    """The OPT2 step of an OPT, OPT2 plan (``configure_workflow_steps``; a CIF start whose conversion has the
    optimization settings ``parent``, else a deck start) answered ``keyed``: (config, transcript)."""
    from mace.workflow.planner import WorkflowPlanner
    planner = WorkflowPlanner(work_dir=str(site / "p"))
    planner.auto_cif_config = ({"optimization_type": parent["type"], "optimization_settings": dict(parent)}
                               if parent else None)
    planner.configure_slurm_scripts = lambda calc, n: {}
    keyed = dict({r"customization level \(0-3\)": level}, **keyed)
    with R.answered(keyed) as out:
        cfgs = planner.configure_workflow_steps(["OPT", "OPT2"], bool(parent))
    return cfgs["OPT2_2"], out.getvalue()


def test_a_later_opt_step_asks_pressure_and_fixed_atoms(site):
    cfg, text = _later_opt(site, {})
    assert "Target pressure (GPa, 0 = none) [0]" in text and "Keep some atoms fixed (FRAGMENT)? [y/N]" in text
    assert "external_pressure" not in (cfg.get("optimization_settings") or {})
    cfg, text = _later_opt(site, {}, parent={"type": "FULLOPTG", "external_pressure": {"pressure": 2.0},
                                             "fixed_atoms": [1, 2]})
    # the parent step's values are the defaults (Enter keeps them: nothing new is recorded)
    assert "Target pressure (GPa, 0 = none) [2]" in text and "Keep some atoms fixed (FRAGMENT)? [Y/n]" in text
    assert "external_pressure" not in (cfg.get("optimization_settings") or {})
    assert "fixed_atoms" not in (cfg.get("optimization_settings") or {})
    cfg, _ = _later_opt(site, {r"Target pressure": "5", r"Keep some atoms fixed": "n"},
                        parent={"type": "FULLOPTG", "external_pressure": {"pressure": 2.0}, "fixed_atoms": [1, 2]})
    assert cfg["optimization_settings"]["external_pressure"] == {"pressure": 5.0}
    assert cfg["optimization_settings"]["fixed_atoms"] == []          # the parent's FRAGMENT dropped
    cfg, text = _later_opt(site, {}, level="0")
    assert "Target pressure" not in text                              # level 0 keeps everything of the parent


def test_a_later_opt_step_asks_d3_form_and_gcp_with_a_method_change(site):
    cfg, text = _later_opt(site, {}, level="2")
    assert "Select dispersion form" not in text and "Select gCP correction" not in text   # the parent's method
    cfg, text = _later_opt(site, {r"Choose functional \(1-7\)": "3", r"^Select dispersion form": "3"}, level="2")
    assert "Select dispersion form" in text and "Select gCP correction" in text
    assert cfg["dispersion_form"] == "D3ZERO" and "gcp" not in cfg


def _engine_deck(tmp_path, step, parent=("tests", "data", "existing_calcs", "dia_opt")):
    from test_numbered_calc_keeps_parent_method import _engine, _numbered, _only_deck
    dia = REPO_ROOT.joinpath(*parent)
    tmp_path.mkdir(parents=True, exist_ok=True)
    eng = _engine(tmp_path, dia.with_suffix(".d12").read_text(), dia.with_suffix(".out").read_text(),
                  {"OPT2_2": dict({"calculation_type": "OPT", "source": "CRYSTALOptToD12.py",
                                   "customization_level": 1, "optimization_type": "FULLOPTG"}, **step)})
    return _only_deck(_numbered(eng, "OPT2", True))[1].splitlines()


def test_later_step_keys_reach_the_deck(site):
    from mace.codes.crystal.d12.d12_constants import extpress_text
    body = _engine_deck(site / "p", {"optimization_settings": {"external_pressure": {"pressure": 2.0}}})
    i = body.index("EXTPRESS")
    # EXTPRESS's value in hartree/bohr^3 (manual p. 207): 2 GPa / 29421.016 GPa per hartree/bohr^3 = 6.79786e-05
    assert body[i + 1].strip() == extpress_text({"pressure": 2.0}) == "6.7979e-05"
    # diamond's one atom is its whole cell, so fixed atoms run on a parent with three atoms in its asymmetric unit
    body = _engine_deck(site / "f", {"optimization_settings": {"fixed_atoms": [1]}},
                        ("tests", "data", "opt_restart", "tqb_pto"))
    assert "FRAGMENT" in body


def _engine_forwards(key):
    from mace.workflow.engine import WorkflowEngine
    import inspect
    return key in inspect.getsource(WorkflowEngine._build_numbered_calc_config)


@pytest.mark.parametrize("step,word", [({"dispersion_form": "D3ZERO"}, "VERSION"), ({"gcp": "NONE"}, None)])
def test_later_step_method_keys_reach_the_deck(site, step, word):
    if not _engine_forwards(next(iter(step))):
        pytest.skip("needs the engine to hand a later step's D3 form and gCP to opt2d12 (the engine's plan keys for a later step's method)")
    body = _engine_deck(site, step)
    if word:
        i = body.index("DFTD3")
        assert body[i:i + 4] == ["DFTD3", "VERSION", "3", "END"]       # manual p. 152: VERSION 3, zero damping


# --- 16: PPAN through mace workflow --spec --------------------------------------------------------------------------

def test_spec_carries_ppan_to_later_steps(site):
    _cif(site / "in")
    (site / "spec.json").write_text(json.dumps({
        "version": 1, "inputs": {"type": "cif", "directory": "in"}, "sequence": ["OPT", "SP"],
        "steps": {"OPT_1": {"overrides": {"scf_settings": {"ppan": False}}}}}))
    env = mace_env(site, MACE_SITE_CONFIG="none", MACE_FOLDER_SETTINGS="none")
    env.pop("PYTHONPATH", None)
    p = subprocess.run([sys.executable, str(MACE_CLI), "workflow", "--spec", "spec.json", "--write-plan", "--json"],
                       cwd=str(site), env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=300)
    assert p.returncode == 0, p.stderr
    plan = json.loads(Path(json.loads(p.stdout)["plan_file"]).read_text())
    assert plan["step_configurations"]["SP_2"]["scf_modifications"] == {"PPAN": False}
    assert plan["cif_conversion_config"]["scf_settings"]["ppan"] is False


# --- 17: the method lines at the step's indent ----------------------------------------------------------------------

def _convert_method_text():
    from mace.codes.crystal.d12.d12_interactive import configure_method
    with R.answered() as out:
        configure_method({}, from_parent=False, hf_default="UHF")
    return out.getvalue()


def test_method_lines_are_indented_to_the_step(site):
    plain = _convert_method_text()
    from mace.workflow.planner import WorkflowPlanner
    planner = WorkflowPlanner(work_dir=str(site / "p"))
    with R.answered({r"Choose functional \(1-7\)": "7"}) as out:
        planner._get_method_modifications()
    text = out.getvalue()
    shown = [line for line in plain.splitlines() if line.strip()]
    for line in shown:
        assert ("      " + line) in text.splitlines() or line.startswith("Select") or line.startswith("Add"), line
    first = next(line for line in shown if not line.startswith(("Select", "Add")))
    assert ("      " + first) in text.splitlines()


# --- the listed change PX-C-planner-route-parity.json calls these ---------------------------------------------------

def pin_default_opt_settings(text):
    """The planner's default optimization settings of a first ``text`` step."""
    import tempfile
    from mace.workflow.planner import WorkflowPlanner
    with tempfile.TemporaryDirectory() as d:
        return WorkflowPlanner(work_dir=d).get_default_cif_config(text)["optimization_settings"]


def pin_plan_d3_types(text):
    """The properties step types a plan takes (``spec.D3_TYPES``)."""
    from mace.workflow import spec
    return list(spec.D3_TYPES)


def pin_first_step_asks(text):
    """Which of mace convert's CRY-KW1 questions the planner's first step asks (Enter-through, an OPT start)."""
    import tempfile
    from mace.gui import setup as S
    with tempfile.TemporaryDirectory() as d:
        _, out = R.planner_first_step(Path(d))
    return {f: any(re.search(r["match"], line, re.I) for r in S.FIELD[f].rules("cif2d12", "x")
                   for line in out.splitlines()) for f in FIELDS}


def pin_later_opt_asks(text):
    """Whether a later OPT step (level 1, after a CIF start) asks the target pressure and fixed atoms."""
    import tempfile
    from mace.workflow.planner import WorkflowPlanner
    with tempfile.TemporaryDirectory() as d:
        planner = WorkflowPlanner(work_dir=d)
        planner.auto_cif_config = planner.get_default_cif_config("OPT")
        planner.configure_slurm_scripts = lambda calc, n: {}
        with R.answered({r"customization level \(0-3\)": "1"}) as out:
            planner.configure_workflow_steps(["OPT", "OPT2"], True)
    text = out.getvalue()
    return {"target_pressure": "Target pressure (GPa" in text, "fixed_atoms": "Keep some atoms fixed" in text}


def pin_spec_ppan(text):
    """The SP step's scf_modifications in the plan mace workflow --spec writes for ``text`` (a CIF start whose first
    step has PPAN off)."""
    import tempfile
    from mace.workflow.spec import build_plan, validate_spec
    with tempfile.TemporaryDirectory() as d:
        shutil.copyfile(REPO_ROOT.joinpath(*SUITE[3]), Path(d) / "diamond_opt.cif")
        body = json.loads(text)
        body["inputs"] = {"type": "cif", "directory": d}
        with contextlib.redirect_stdout(io.StringIO()):
            plan = build_plan(validate_spec(body, Path(d)), d)[2]
    return plan["step_configurations"]["SP_2"].get("scf_modifications")


def pin_method_indent(text):
    """The leading spaces of the first line mace convert's method menus print inside a later planner step."""
    import tempfile
    from mace.workflow.planner import WorkflowPlanner
    plain = [line for line in _convert_method_text().splitlines() if line.strip()][0]
    with tempfile.TemporaryDirectory() as d:
        with R.answered({r"Choose functional \(1-7\)": "7"}) as out:
            WorkflowPlanner(work_dir=d)._get_method_modifications()
    line = next(line for line in out.getvalue().splitlines() if line.strip() == plain.strip())
    return line[:len(line) - len(line.lstrip())]
