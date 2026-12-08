"""Several magnetic orderings in one workflow file: the declaration (MAG-SPEC §12.2), through ``mace_cli workflow
--spec`` in check mode and with ``--write-plan``.

``inputs.magnetic`` is a rule (form 1, the batch rule of §11.2) or studies MACE wrote (form 2); the files of one MACE
study listed as files are that study's orderings. Each structure runs under its run name; the plan keeps
``plan["magnetic"]`` and the first step's ``magnetic_choice``; the count line comes before anything is submitted.
The rule "lowest" is refused until the choice is built in (its counts are checked with ``choice_available``
patched true, in the same subprocess). A workflow file without orderings writes the plan it wrote before.
"""
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from conftest import REPO_ROOT
from helpers import MACE_CLI
from test_mag_b_study import NIO_CIF

pytest.importorskip("ase", reason="the CIF conversion reads CIF files with ASE")
pytest.importorskip("spglib", reason="the orderings are searched with spglib")

GOLDEN = REPO_ROOT / "tests" / "data" / "mag_golden" / "workflow"
MNO_CIF = NIO_CIF.replace("data_NiO", "data_MnO").replace("Ni1 Ni", "Mn1 Mn").replace("4.17", "4.445")
SAMPLE = {"version": 2, "label": "NiO-orderings",
          "inputs": {"type": "cif", "files": ["NiO.cif"],
                     "magnetic": {"order": "antiferromagnetic", "cell": "2x", "pick": "first:3",
                                  "with_fm": True, "with_nm": False, "moments": {"Ni": 2.0}}},
          "sequence": ["SP", "OPT", "SP2", "BAND", "DOSS"],
          "steps": {"SP_1": {"magnetic_choice": {"rule": "all"}}}}
RULE = {"order": "antiferromagnetic", "cell": "2x", "pick": "first:3", "with_fm": True}
JOBS_ALL = "Jobs: 15 (1 structure: 3 orderings × 5 steps; not counting resubmitted jobs)"
JOBS_LOWEST = ("Jobs: 7 if one ordering continues, at most 15 (1 structure: 3 first-step runs, then 4 steps for each "
               "ordering that continues; not counting resubmitted jobs)")
JOBS_LOWEST_NM = ("Jobs: 8 if one ordering continues, at most 20 (1 structure: 4 first-step runs (3 orderings and the "
                  "nonmagnetic calculation), then 4 steps for each one that continues; not counting resubmitted jobs)")
LOWEST_REFUSED = ('steps.SP_1.magnetic_choice: the rule "lowest" is not built into this version; use {"rule": "all"}, '
                  'or continue by hand (mace database --action orderings --select lowest --copy-to DIR)')
SEVERAL = ('inputs.magnetic gives several orderings: add "magnetic_choice" to the first step ({"rule": "lowest"} '
           'continues with the lowest, {"rule": "all"} carries every ordering through)')
TAU = ("a fitted relaxation time (a TAU step) cannot be part of a workflow with several orderings; give TRANSPORT a "
       "relaxation time, or run it from the chosen ordering")
NO_NM_MNO = "MnO: no nonmagnetic calculation: its cell holds an odd number of electrons"
CHOICE_ON = "import mace.magnetic.workflow as w; w.choice_available = lambda: True"


def _env(tmp):
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "MACE_HOME", "COLORTERM", "TERM",
                                                            "NO_COLOR", "MACE_WORKFLOW_ID")}
    env.update(HOME=str(tmp / "home"), MACE_SITE_CONFIG="none", MACE_FOLDER_SETTINGS="none", MACE_NO_BANNER="1",
               XDG_CONFIG_HOME=str(tmp / "xdg"), XDG_CACHE_HOME=str(tmp / "cache"), XDG_DATA_HOME=str(tmp / "data"))
    (tmp / "home").mkdir(exist_ok=True)
    return env


def _run(tmp, cwd, spec, *extra, patch=None):
    """``mace_cli --no-banner workflow --spec SPEC`` in ``cwd``; ``patch``: Python run first in the same process
    (``CHOICE_ON``, or ``states.ALL_ORDERINGS_LOSE`` changed), then ``mace_cli`` as its own ``__main__``."""
    path = cwd / "spec.json"
    path.write_text(json.dumps(spec) if isinstance(spec, dict) else spec)
    args = ["--no-banner", "workflow", "--spec", str(path), *extra]
    if patch is None:
        cmd = [sys.executable, str(MACE_CLI), *args]
    else:
        code = ("import runpy, sys; sys.path.insert(0, %r); %s; sys.argv = [%r] + %r; "
                "runpy.run_path(%r, run_name='__main__')" % (str(REPO_ROOT), patch, str(MACE_CLI), args,
                                                            str(MACE_CLI)))
        cmd = [sys.executable, "-c", code]
    return subprocess.run(cmd, cwd=str(cwd), env=_env(tmp), stdin=subprocess.DEVNULL, capture_output=True,
                          text=True, timeout=900)


def _ok(p):
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    return p.stdout


def _refused(p, sentence):
    assert p.returncode == 2, p.stdout[-3000:] + p.stderr[-3000:]
    assert sentence in p.stderr, p.stderr[-3000:]


def _plan(folder):
    plans = sorted((folder / "workflow_configs").glob("workflow_plan_*.json"))
    assert len(plans) == 1, plans
    return json.loads(plans[0].read_text())


@pytest.fixture
def root(tmp_path):
    r = tmp_path / "wf"
    r.mkdir()
    (r / "NiO.cif").write_text(NIO_CIF, encoding="utf-8")
    return r


def _spec(**kw):
    s = json.loads(json.dumps(SAMPLE))
    for k, v in kw.items():
        if v is None:
            s.pop(k, None)
        else:
            s[k] = v
    return s


def _with_rule(rule, choice=None, **kw):
    s = _spec(**kw)
    s["inputs"]["magnetic"] = rule
    if choice is None:
        s["steps"] = {}
    else:
        s["steps"] = {"SP_1": {"magnetic_choice": choice}}
    return s


def _study(folder, name="NiO", pick="all", with_fm=False):
    """NiO's antiferromagnetic orderings up to 2x written as a study in ``folder`` (``mace.magnetic.study``)."""
    from mace.magnetic import cli, study
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "NiO.cif").write_text(NIO_CIF, encoding="utf-8")
    req = study.Request(order="antiferromagnetic", cell="2x", pick=pick, with_fm=with_fm)
    st = study.plan(cli.read_structure(folder / "NiO.cif"), req, code="crystal", source=folder / "NiO.cif")
    study.write(st, study.pick(st), folder, name=name)
    return folder / name / study.STUDY_FILE


# --- the rule "all": the sample of SPEC §12.2 ------------------------------------------------------------------------

def test_the_sample_with_the_rule_all_checks_and_counts(tmp_path, root):
    out = _ok(_run(tmp_path, root, SAMPLE))
    row = next(line for line in out.splitlines() if line.strip().startswith("NiO.cif"))
    assert re.search(r"\bFM, AFM-1, AFM-2\b", row), out
    assert JOBS_ALL in out.splitlines(), out
    assert "Nothing written" in out


def test_the_written_plan_holds_the_keys_of_the_spec(tmp_path, root):
    out = _ok(_run(tmp_path, root, SAMPLE, "--write-plan", "--work-dir", str(root)))
    assert JOBS_ALL in out.splitlines(), out
    plan = _plan(root)
    assert plan["magnetic"] == {"request": SAMPLE["inputs"]["magnetic"],
                                "structures": {"NiO": {"source": str((root / "NiO.cif").resolve()),
                                                       "study_file": "step_001_SP/NiO/magnetic_orderings.json",
                                                       "branches": {"1": "FM", "2": "AFM-1", "3": "AFM-2"},
                                                       "gated": False}}}
    assert plan["step_configurations"]["SP_1"]["magnetic_choice"] == {"rule": "all", "within_mev": None,
                                                                      "if_lowest_changed": "continue"}
    # an all-CRYSTAL workflow with orderings keeps plan_version; no step is a sampled-frame branch
    assert plan["plan_version"] == 2
    assert not any(c.get("frame_branches") for c in plan["step_configurations"].values())
    # the copy beside the plan is a spec that checks again
    copy = next((root / "workflow_configs").glob("spec_*/spec.json"))
    assert json.loads(copy.read_text())["inputs"]["magnetic"] == SAMPLE["inputs"]["magnetic"]
    again = _run(tmp_path, root, copy.read_text())
    assert JOBS_ALL in _ok(again).splitlines()


# --- the rule "lowest" -----------------------------------------------------------------------------------------------

def test_the_rule_lowest_is_accepted_now_that_the_choice_is_built(tmp_path, root):
    for choice in ({"rule": "lowest"}, {}):
        out = _ok(_run(tmp_path, root, _with_rule(dict(RULE, with_nm=False), choice)))
        assert JOBS_LOWEST in out.splitlines() and LOWEST_REFUSED not in out, out


def test_the_rule_lowest_counts_when_the_choice_is_built(tmp_path, root):
    out = _ok(_run(tmp_path, root, _with_rule(dict(RULE, with_nm=False), {"rule": "lowest"}), patch=CHOICE_ON))
    assert JOBS_LOWEST in out.splitlines(), out
    # without with_nm the nonmagnetic calculation is a fourth first-step run (states.ALL_ORDERINGS_LOSE "nm_first")
    out = _ok(_run(tmp_path, root, _with_rule(RULE, {"rule": "lowest"}), "--write-plan", "--work-dir",
                   str(root / "a"), patch=CHOICE_ON))
    assert JOBS_LOWEST_NM in out.splitlines(), out
    assert _plan(root / "a")["magnetic"]["structures"]["NiO"]["branches"] == {"1": "FM", "2": "AFM-1",
                                                                              "3": "AFM-2", "4": "NM"}
    assert _plan(root / "a")["magnetic"]["structures"]["NiO"]["gated"] is True
    # the line follows the switch: a run that ends nonmagnetic counted ("count") writes no default NM run
    switch = CHOICE_ON + "; import mace.magnetic.states as s; s.ALL_ORDERINGS_LOSE = 'count'"
    out = _ok(_run(tmp_path, root, _with_rule(RULE, {"rule": "lowest"}), patch=switch))
    assert JOBS_LOWEST in out.splitlines(), out


def test_a_cell_of_odd_electrons_gets_no_nonmagnetic_run(tmp_path, root):
    (root / "MnO.cif").write_text(MNO_CIF, encoding="utf-8")
    spec = _with_rule(RULE, {"rule": "lowest"})
    spec["inputs"]["files"] = ["MnO.cif"]
    lines = _ok(_run(tmp_path, root, spec, patch=CHOICE_ON)).splitlines()
    assert NO_NM_MNO in lines and JOBS_LOWEST in lines, lines
    assert lines.index(NO_NM_MNO) < lines.index(JOBS_LOWEST)
    spec["inputs"]["magnetic"] = dict(RULE, with_nm=True)
    _refused(_run(tmp_path, root, spec, patch=CHOICE_ON),
             "inputs.magnetic.with_nm: MnO.cif: 33 electrons per cell is odd; without spin this is a half-filled "
             "band. Choose Ferromagnetic or Not set for an open-shell state.")


# --- refusals --------------------------------------------------------------------------------------------------------

def test_the_declaration_refusals(tmp_path, root):
    _refused(_run(tmp_path, root, _with_rule(RULE)), SEVERAL)
    _refused(_run(tmp_path, root, _spec(version=1, steps={})), 'inputs.magnetic needs a version 2 spec ("version": 2)')
    both = _with_rule(dict(RULE, studies=["x.json"]), {"rule": "all"})
    _refused(_run(tmp_path, root, both), "inputs.magnetic: give a rule (order, …) or studies, not both")
    _refused(_run(tmp_path, root, _with_rule(dict(RULE, color="red"), {"rule": "all"})),
             "inputs.magnetic: unknown key(s) color (allowed: ")
    _refused(_run(tmp_path, root, _with_rule({"cell": "2x"}, {"rule": "all"})), "inputs.magnetic.order: give the order")
    d12 = _spec()
    d12["inputs"]["type"] = "d12"
    _refused(_run(tmp_path, root, d12), 'inputs.magnetic: orderings start from structure files ("type": "cif")')
    arrays = _spec(execution={"job_arrays": {"first_step": True}})
    _refused(_run(tmp_path, root, arrays), "execution.job_arrays: the first step of a workflow with several orderings")
    _refused(_run(tmp_path, root, _with_rule(dict(RULE, pick=None), {"rule": "all"})),
             'inputs.magnetic: NiO.cif: 2 orderings fit: none chosen; give "pick": "all" or "first:N"')
    _refused(_run(tmp_path, root, _with_rule(dict(RULE, order="ferrimagnetic", with_fm=False), {"rule": "all"})),
             "inputs.magnetic: NiO.cif: nothing: no ferrimagnetic ordering fits cells up to 2x")
    sampled = _spec(sequence=["SP", "MD", "OPT"],
                    steps={"SP_1": {"magnetic_choice": {"rule": "all"}}, "MD_2": {"code": "lammps"},
                           "OPT_3": {"handoff": {"frame": "sample:3", "md_supercell": "use"}}})
    _refused(_run(tmp_path, root, sampled), "steps.OPT_3.handoff.frame: sampled frames cannot be part of a workflow "
                                            "with several orderings (each ordering is already a branch)")
    _refused(_run(tmp_path, root, _with_rule(dict(RULE, order="custom"), {"rule": "all"})),
             "inputs.magnetic: Custom names atoms of one structure")


def test_the_choice_key_refusals(tmp_path, root):
    later = _spec(steps={"OPT_2": {"magnetic_choice": {"rule": "all"}}})
    _refused(_run(tmp_path, root, later),
             "steps.OPT_2.magnetic_choice: only the first step chooses among the orderings")
    _refused(_run(tmp_path, root, _spec(steps={"SP_1": {"magnetic_choice": {"rule": "all", "depth": 1}}})),
             "steps.SP_1.magnetic_choice: unknown key(s) depth (allowed: rule, within_mev, if_lowest_changed)")
    _refused(_run(tmp_path, root, _spec(steps={"SP_1": {"magnetic_choice": {"rule": "all", "within_mev": 5}}})),
             'steps.SP_1.magnetic_choice.within_mev: only with the rule "lowest"')
    _refused(_run(tmp_path, root, _spec(steps={"SP_1": {"magnetic_choice": {"rule": "lowest", "within_mev": -1}}}),
                  patch=CHOICE_ON), "steps.SP_1.magnetic_choice.within_mev must be a number of 0 or more")
    _refused(_run(tmp_path, root, _spec(steps={"SP_1": {"magnetic_choice": {"rule": "best"}}})),
             'steps.SP_1.magnetic_choice.rule must be "lowest" or "all"')
    plain = {"version": 2, "inputs": {"type": "cif", "files": ["NiO.cif"]}, "sequence": ["SP"],
             "steps": {"SP_1": {"magnetic_choice": {"rule": "all"}}}}
    _refused(_run(tmp_path, root, plain), "steps.SP_1.magnetic_choice: no input gives several orderings")


def test_a_fitted_relaxation_time_is_refused_and_a_given_one_is_not(tmp_path, root):
    seq = ["SP", "DOSS", "TRANSPORT"]
    given = _spec(sequence=seq, steps={"SP_1": {"magnetic_choice": {"rule": "all"}},
                                       "TRANSPORT_3": {"overrides": {"relaxation_time": 10}}})
    assert "Jobs: 9 (1 structure: 3 orderings × 3 steps;" in _ok(_run(tmp_path, root, given))
    auto = _spec(sequence=seq, steps={"SP_1": {"magnetic_choice": {"rule": "all"}},
                                      "TRANSPORT_3": {"overrides": {"relaxation_time": "auto"}}})
    _refused(_run(tmp_path, root, auto), TAU)


# --- names: every structure under its run name -----------------------------------------------------------------------

def test_two_structure_files_of_one_name_are_two_structures(tmp_path, root):
    for sub in ("rocksalt", "highP"):
        (root / sub).mkdir()
        (root / sub / "NiO.cif").write_text(NIO_CIF, encoding="utf-8")
    spec = _spec()
    spec["inputs"]["files"] = ["rocksalt/NiO.cif", "highP/NiO.cif"]
    out = _ok(_run(tmp_path, root, spec, "--write-plan", "--work-dir", str(root)))
    lines = out.splitlines()
    assert lines[0] == "Inputs: 2 files.", out
    assert sorted(x.split()[:2] for x in lines[2:4]) == [["highP/NiO.cif", "NiO_highP"],
                                                         ["rocksalt/NiO.cif", "NiO_rocksalt"]], out
    s = _plan(root)["magnetic"]["structures"]
    assert sorted(s) == ["NiO_highP", "NiO_rocksalt"]
    assert {k: v["study_file"] for k, v in s.items()} == {k: "step_001_SP/%s/magnetic_orderings.json" % k for k in s}
    assert [len(v["branches"]) for v in s.values()] == [3, 3]
    assert "Jobs: 30 (2 structures: 6 orderings × 5 steps;" in out


def test_two_studies_of_one_material_are_two_structures(tmp_path, root):
    a = _study(root / "A", pick="first:1", with_fm=True)
    b = _study(root / "B", pick="first:1", with_fm=True)
    spec = _spec()
    spec["inputs"] = {"type": "cif", "magnetic": {"studies": [str(a.relative_to(root)), str(b.relative_to(root))]}}
    out = _ok(_run(tmp_path, root, spec, "--write-plan", "--work-dir", str(root / "out")))
    s = _plan(root / "out")["magnetic"]
    assert s["request"] is None
    assert sorted(s["structures"]) == ["NiO_A", "NiO_B"], out
    assert [v["branches"] for v in s["structures"].values()] == [{"1": "FM", "2": "AFM-1"}] * 2
    assert {v["source"] for v in s["structures"].values()} == {str(a.resolve()), str(b.resolve())}
    assert "Jobs: 20 (2 structures: 4 orderings × 5 steps;" in out
    assert re.search(r"A/NiO/magnetic_orderings\.json\s+NiO_A", out), out


def test_the_same_structure_twice_is_two_structures_with_a_note(tmp_path, root):
    for sub in ("a", "b"):
        (root / sub).mkdir()
        shutil.copyfile(root / "NiO.cif", root / sub / "NiO.cif")
    spec = _spec()
    spec["inputs"]["files"] = ["a/NiO.cif", "b/NiO.cif"]
    out = _ok(_run(tmp_path, root, spec))
    assert "identical to a/NiO.cif" in out, out
    assert "Jobs: 30 (2 structures: 6 orderings × 5 steps;" in out


def test_one_studys_files_listed_are_its_orderings(tmp_path, root):
    _study(root)
    spec = {"version": 2, "inputs": {"type": "cif", "files": ["NiO/AFM-2/NiO.mcif", "NiO/AFM-1/NiO.mcif"]},
            "sequence": ["SP", "BAND"]}
    out = _ok(_run(tmp_path, root, spec, "--write-plan", "--work-dir", str(root / "out")))
    assert ("NiO: 2 orderings of one study listed as files: each runs through every step (give the study, "
            "inputs.magnetic.studies, to continue with the lowest)") in out.splitlines(), out
    plan = _plan(root / "out")
    assert plan["magnetic"]["request"] is None
    s = plan["magnetic"]["structures"]
    assert list(s) == ["NiO"] and s["NiO"]["branches"] == {"1": "AFM-1", "2": "AFM-2"}
    assert s["NiO"]["gated"] is False
    assert s["NiO"]["source"] == str((root / "NiO" / "magnetic_orderings.json").resolve())
    assert "magnetic_choice" not in plan["step_configurations"]["SP_1"]
    assert plan["plan_version"] == 2
    assert "Jobs: 4 (1 structure: 2 orderings × 2 steps;" in out


def test_magnetic_cifs_no_study_lists_are_plain_inputs(tmp_path, root):
    st = _study(root / "made")
    for sub in ("u1", "u2"):
        (root / sub).mkdir()
    shutil.copyfile(st.parent / "AFM-1" / "NiO.mcif", root / "u1" / "NiO.mcif")
    shutil.copyfile(st.parent / "AFM-2" / "NiO.mcif", root / "u2" / "NiO.mcif")
    spec = {"version": 2, "inputs": {"type": "cif", "files": ["u1/NiO.mcif", "u2/NiO.mcif"]}, "sequence": ["SP"]}
    out = _ok(_run(tmp_path, root, spec, "--write-plan", "--work-dir", str(root / "out")))
    plan = _plan(root / "out")
    assert "magnetic" not in plan and "Jobs:" not in out
    assert sorted(plan["input_names"].values()) == ["NiO_u1", "NiO_u2"]


def test_an_explicit_mesh_with_cells_of_two_sizes_is_noted(tmp_path, root):
    spec = _spec(steps={"SP_1": {"magnetic_choice": {"rule": "all"},
                                 "overrides": {"kpoint_modifications": {"new_k_points": "8 8"}}}})
    p = _run(tmp_path, root, spec)
    _ok(p)
    assert ("Note: SP_1 sets an explicit k mesh and the orderings do not share one cell (1x, 2x): each is sampled "
            "with that mesh, so their energies are compared at different k densities") in p.stderr, p.stderr[-2000:]
    assert "explicit k mesh" not in _run(tmp_path, root, SAMPLE).stderr


@pytest.mark.skipif("lock_cycles" not in __import__("mace.magnetic.study", fromlist=["_FIELDS"])._FIELDS,
                    reason="waits on the magnetic lock option (magnetic.lock_cycles) of the CRYSTAL converter")
def test_the_lock_option_is_a_key_of_the_rule(tmp_path, root):
    spec = _spec()
    spec["inputs"]["magnetic"]["lock_cycles"] = 10
    assert JOBS_ALL in _ok(_run(tmp_path, root, spec)).splitlines()


# --- a workflow file without orderings writes what it wrote ----------------------------------------------------------

def _normalized(folder, wid, tmp):
    """The plan file and the spec copy of ``wid`` (written in ``folder``) with the test's folder ``tmp``, the
    repository and the id named, the creation time left out (``tests/data/mag_golden/workflow/plans/*.json`` were
    written so at the base)."""
    plan = json.loads(next((folder / "workflow_configs").glob(f"workflow_plan_{wid[len('workflow_'):]}.json"))
                      .read_text())
    plan.pop("created", None)
    copy = json.loads(next((folder / "workflow_configs").glob(f"spec_{wid[len('workflow_'):]}/spec.json")).read_text())
    text = json.dumps({"plan": plan, "spec": copy}, sort_keys=True, indent=1)
    for old, new in ((wid, "WID"), (wid[len("workflow_"):], "WID"), (str(Path(tmp).resolve()), "TMP"),
                     (str(REPO_ROOT.resolve()), "REPO")):
        text = text.replace(old, new)
    return json.loads(text)


PLAIN_SPECS = {
    "shipped_mixed": None,                      # examples/workflows/mixed_lammps_qe_crystal.json, in its folder
    "v1_template": {"version": 1, "inputs": {"type": "cif", "files": ["NiO.cif"]}, "template": "basic_opt"},
    "v2_crystal": {"version": 2, "inputs": {"type": "cif", "files": ["NiO.cif"]}, "sequence": ["OPT", "SP", "BAND"],
                   "steps": {"SP_2": {"overrides": {"scf_modifications": {"FMIXING": 40}}}}},
}


@pytest.mark.parametrize("name", sorted(PLAIN_SPECS))
def test_a_workflow_file_without_orderings_writes_the_plan_it_wrote(tmp_path, root, name):
    spec = PLAIN_SPECS[name]
    if spec is None:
        src = REPO_ROOT / "examples" / "workflows" / "mixed_lammps_qe_crystal.json"
        shutil.copytree(REPO_ROOT / "examples" / "suite" / "2-dense-3d" / "diamond" / "OPT",
                        root.parent / "suite" / "2-dense-3d" / "diamond" / "OPT")
        spec = src.read_text()
    out = root / "out"
    p = _run(tmp_path, root, spec, "--write-plan", "--work-dir", str(out), "--json")
    doc = json.loads(_ok(p))
    assert "magnetic" not in doc and "jobs" not in doc
    got = _normalized(out, doc["workflow_id"], tmp_path)
    assert "magnetic" not in got["plan"]
    want = json.loads((GOLDEN / "plans" / f"{name}.json").read_text())
    assert got == want
