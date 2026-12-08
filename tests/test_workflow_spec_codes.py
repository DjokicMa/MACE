"""Workflow specs and plans with a step in another code (plan schema version 2; the mixed-code contract, §4 and §7).

1. The refusal texts S1-S9 and S11 (S7 with its five reasons), the hidden-code text in both versions, version 1's
   unknown-key text unchanged, version 2's.
2. Round trips: validate, write the plan, validate the spec copy: the same steps; after an inserted OPT the copy
   names the sequence and keeps no freq_geometry, the plan's FREQ records the inserted OPT.
3. A version 2 spec whose steps are all CRYSTAL writes the version 1 plan, copy and job scripts, byte for byte.
4. The plan-time asks: md_supercell refused unanswered after a LAMMPS MD step, recorded when answered, accepted
   (not required) after a LAMMPS OPT and after a dynamics fake under the dev switch; lammps_supercell's default.
5. MD is a step type of version 2 only.
6. The check's JSON: code and handoff per step for version 2 only, never the structure.
7. Every edge refusal is check_edge's own text, on the 3D, 2D, 1D and 0D suite structures.
8. The verdict intent of one edge is the parent intent of the next.
9. A development fake: checked, never written.
10. configured_codes: a site table names a code, PATH never does.
11. The interactive planner asks "Code for this step" only when a second code is configured.
12. A 1.1.6 checkout given a version 2 spec and version 2 plans (the dev node's tree only).
"""
import contextlib
import dataclasses
import io
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from fake_code import dev_fakes  # noqa: F401 (a fixture)
from helpers import MACE_CLI, REPO_ROOT, mace_env

SUITE = {3: ("examples", "suite", "2-dense-3d", "diamond", "OPT", "diamond_opt.cif"),
         2: ("examples", "suite", "3-slab-2d", "hBN", "structure", "hBN.cif"),
         1: ("examples", "suite", "4-polymer-1d", "polyacetylene", "structure", "polyacetylene.cif"),
         0: ("examples", "suite", "5-molecule-0d", "EC", "OPT", "EC_opt.cif")}
DECK = REPO_ROOT / "tests" / "data" / "existing_calcs" / "dia_opt.d12"
V2 = 'needs a version 2 spec ("version": 2)'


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


def _cif(folder, dim=3):
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / SUITE[dim][-1]
    shutil.copyfile(REPO_ROOT.joinpath(*SUITE[dim]), target)
    return target


def _write(folder, body, name="spec.json"):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    path.write_text(json.dumps(body))
    return path


def _cif_spec(sequence, steps, version=2, files=None):
    return {"version": version, "inputs": {"type": "cif", "files": files or ["in/diamond_opt.cif"]},
            "sequence": sequence, "steps": steps}


def _load(folder, body):
    from mace.workflow.spec import load_spec
    if body["inputs"]["type"] == "cif" and not (folder / "in").exists():
        _cif(folder / "in")
    return load_spec(_write(folder, body))


def _refused(folder, body):
    from mace.workflow.spec import SpecError
    with pytest.raises(SpecError) as info:
        _load(folder, body)
    return str(info.value)


def _build(folder, body, quiet=True):
    """(plan file, workflow id, plan) of ``body`` written in ``folder``."""
    from mace.workflow.spec import build_plan
    spec = _load(folder, body)
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        result = build_plan(spec, folder)
    return result + (out.getvalue(),)


def _build_refused(folder, body):
    from mace.workflow.spec import SpecError
    with pytest.raises(SpecError) as info:
        _build(folder, body)
    return str(info.value)


def _offer_reason(code, kind):
    from mace.codes.base import offer
    from mace.core.refusal import Refusal
    r = offer(code, kind, None, None)
    assert isinstance(r, Refusal), (code, kind)
    return r.reason


# --- 1: the texts ---------------------------------------------------------------------------------------------------

def test_version_texts(site):
    from mace.workflow import spec as S
    assert S.SPEC_VERSION == 1 and S.SPEC_VERSIONS == (1, 2)
    body = _cif_spec(["OPT"], {}, version=3)
    # the 1.1.6 sentence, with the versions this MACE reads (v1.1.6:mace/workflow/spec.py:166 "reads version 1")
    assert _refused(site, body) == "spec version 3 is not supported (this MACE reads version 1 or 2)"


def test_s1_s2_and_the_v1_texts(site):
    v1 = _cif_spec(["OPT", "SP"], {"SP_2": {"code": "qe"}}, version=1)
    assert _refused(site, v1) == "steps.SP_2: code qe " + V2                                  # S1
    for key in ("options", "handoff"):
        body = _cif_spec(["OPT", "SP"], {"SP_2": {key: {}}}, version=1)
        assert _refused(site, body) == "steps.SP_2.%s %s" % (key, V2)                        # S2
    bogus = _cif_spec(["OPT", "SP"], {"SP_2": {"bogus": 1}}, version=1)
    assert _refused(site, bogus) == ("steps.SP_2: unknown key(s) bogus (allowed: settings_file, overrides, "
                                     "resources, note, code)")
    bogus["version"] = 2
    assert _refused(site, bogus) == ("steps.SP_2: unknown key(s) bogus (allowed: settings_file, overrides, "
                                     "resources, note, code, options, handoff)")


def test_hidden_codes_get_the_registry_text_in_both_versions(site):
    for version in (1, 2):
        body = _cif_spec(["OPT", "SP"], {"SP_2": {"code": "xtb"}}, version=version)
        # offer()'s code.registered refusal for a hidden code (mace/codes/base.py _resolve)
        assert _refused(site, body) == "steps.SP_2: " + _offer_reason("xtb", "SP")
        assert _refused(site, body).startswith("steps.SP_2: unknown code 'xtb' (known: crystal")


def test_s3_s4_s5_s8_s9(site):
    from mace import codes
    deck = {"version": 2, "inputs": {"type": "d12", "files": ["d/dia_opt.d12"]}, "sequence": ["OPT", "SP"],
            "steps": {"OPT_1": {"code": "qe"}}}
    (site / "d").mkdir()
    shutil.copyfile(DECK, site / "d" / "dia_opt.d12")
    assert _refused(site, deck) == ("steps.OPT_1: a d12 start runs its decks in CRYSTAL, so its first step's "
                                    "code is crystal")                                         # S3
    body = _cif_spec(["SP", "BAND"], {"BAND_2": {"code": "qe"}})
    assert _refused(site, body) == "steps.BAND_2: " + _offer_reason("qe", "BAND")             # S4
    first = _cif_spec(["FREQ"], {"FREQ_1": {"code": "qe"}})
    assert _refused(site, first) == "a CIF start begins with a step its code runs from a structure (OPT, SP)"  # S5
    v1_first = _cif_spec(["BAND"], {}, version=1)
    assert _refused(site, v1_first) == "a CIF start begins with OPT or SP (the CIFs are converted to that deck)"
    crystal = _cif_spec(["OPT", "SP"], {"SP_2": {"options": {}}})
    assert _refused(site, crystal) == "steps.SP_2.options: CRYSTAL steps take settings_file or overrides"  # S8
    for key in ("settings_file", "overrides"):
        other = _cif_spec(["OPT", "SP"], {"SP_2": {"code": "qe", key: {}}})
        assert _refused(site, other) == "steps.SP_2.%s: a %s step takes its settings in options" % (
            key, codes.entry("qe").label)                                                     # S9


def test_s7_and_the_handoff_texts(site):
    why = {"frame": "the step before is not an MD run",
           "md_supercell": "the step before is not a LAMMPS run",
           "freq_geometry": "this step is not a FREQ after another code or an MD run",
           "dispersion_drop": "this edge stays in one code",
           "lammps_supercell": "this edge is not LAMMPS to LAMMPS"}
    answer = {"frame": "last", "md_supercell": "use", "freq_geometry": "direct", "dispersion_drop": "drop",
              "lammps_supercell": "rule"}
    for k, text in why.items():
        if k == "dispersion_drop":        # a same-code edge
            body = _cif_spec(["OPT", "OPT2"], {"OPT_1": {"code": "lammps"},
                                               "OPT2_2": {"code": "lammps", "handoff": {k: answer[k]}}})
            key = "OPT2_2"
        else:
            body = _cif_spec(["OPT", "SP"], {"SP_2": {"code": "qe", "handoff": {k: answer[k]}}})
            key = "SP_2"
        assert _refused(site / k, body) == "steps.%s.handoff.%s does not apply here: %s" % (key, k, text)
    unknown = _cif_spec(["OPT", "SP"], {"SP_2": {"code": "qe", "handoff": {"frames": "last"}}})
    assert _refused(site / "u", unknown) == ("steps.SP_2.handoff: unknown key(s) frames (allowed: frame, "
                                             "freq_geometry, md_supercell, dispersion_drop, lammps_supercell)")
    bad = _cif_spec(["MD", "SP"], {"MD_1": {"code": "lammps"},
                                   "SP_2": {"code": "qe", "handoff": {"md_supercell": "maybe"}}})
    assert _refused(site / "b", bad) == "steps.SP_2.handoff.md_supercell must be one of use, stop"
    from mace.core.trajectory import parse_frame_rule
    with pytest.raises(ValueError) as frame_error:
        parse_frame_rule("first")
    bad["steps"]["SP_2"]["handoff"] = {"frame": "first", "md_supercell": "use"}
    assert _refused(site / "f", bad) == "steps.SP_2.handoff.frame: " + str(frame_error.value)


def test_options_are_checked_by_the_codes_own_resolver(site):
    from mace.codes import cli
    body = _cif_spec(["OPT", "SP"], {"SP_2": {"code": "qe", "options": {"ecutwfc": 30}}})
    _, refusals = cli.resolve("qe", "SP", {"ecutwfc": 30})
    assert refusals
    assert _refused(site, body) == "steps.SP_2.options: " + refusals[0].reason
    ok = _cif_spec(["OPT", "SP"], {"SP_2": {"code": "qe", "options": {"method.functional": "PBE",
                                                                      "scf.max_cycles": 120}}})
    spec = _load(site / "ok", ok)
    # the method mirrors stay in the step's options as given (the run turns them into the step's method)
    assert spec["steps"]["SP_2"] == {"code": "qe", "options": {"method.functional": "PBE", "scf.max_cycles": 120}}
    assert spec["version"] == 2


# --- 5: MD is a version 2 step type ---------------------------------------------------------------------------------

def test_md_is_a_step_type_of_version_2_only(site):
    from mace.workflow.common.constants import CALC_TYPES
    body = _cif_spec(["MD", "SP"], {"MD_1": {"code": "lammps"}, "SP_2": {"code": "qe",
                                                                         "handoff": {"md_supercell": "use"}}})
    spec = _load(site / "v2", body)
    assert spec["sequence"] == ["MD", "SP"] and spec["steps"]["MD_1"] == {"code": "lammps"}
    v1 = dict(body, version=1, steps={})
    assert _refused(site / "v1", v1) == ("unknown calculation type(s) in sequence: MD (types: %s, or OPT2/SP2/...)"
                                         % ", ".join(CALC_TYPES))
    crystal_md = _cif_spec(["OPT", "MD"], {})
    assert _refused(site / "c", crystal_md) == (
        "unknown calculation type(s) in sequence: MD (types: %s, or OPT2/SP2/..., or a kind the step's code runs)"
        % ", ".join(CALC_TYPES))


# --- 2: round trips --------------------------------------------------------------------------------------------------

def _copy_of(folder, wid):
    from mace.workflow.spec import spec_dir
    return json.loads((spec_dir(folder, wid) / "spec.json").read_text())


def _round_trip(folder, body):
    from mace.workflow.spec import load_spec
    first = _load(folder, body)
    plan_file, wid, plan, out = _build(folder, body)
    copy = _copy_of(folder, wid)
    again = load_spec(_write(folder, copy, "copy.json"))
    for spec in (again, first):
        spec.pop("_source", None)
    # the copy names the sequence with the inserted OPT, so validating it inserts nothing more
    first.pop("_inserted", None)
    return plan, copy, again, first, out


def test_round_trip_crystal_then_qe(site):
    body = _cif_spec(["OPT", "SP"], {"SP_2": {"code": "qe", "options": {"scf.max_cycles": 120}}})
    plan, copy, again, first, _ = _round_trip(site, body)
    assert again == first and copy["version"] == 2
    assert plan["plan_version"] == 2 and plan["spec"]["spec_version"] == 2
    assert plan["step_configurations"]["SP_2"] == {"code": "qe", "calculation_type": "SP",
                                                   "options": {"scf.max_cycles": 120}}
    assert "code" not in plan["step_configurations"]["OPT_1"]


def test_round_trip_md_into_qe(site):
    body = _cif_spec(["MD", "SP"], {"MD_1": {"code": "lammps"},
                                    "SP_2": {"code": "qe", "handoff": {"md_supercell": "use"}}})
    plan, copy, again, first, _ = _round_trip(site, body)
    assert again == first
    assert plan["step_configurations"]["MD_1"] == {"code": "lammps", "calculation_type": "MD"}
    assert plan["step_configurations"]["SP_2"] == {"code": "qe", "calculation_type": "SP",
                                                   "handoff": {"md_supercell": "use"}}
    assert plan["workflow_sequence"] == ["MD", "SP"]


def test_round_trip_after_an_inserted_opt(site):
    from mace.codes import handoff as H
    body = _cif_spec(["OPT", "FREQ"], {"OPT_1": {"code": "qe"}})
    plan, copy, again, first, out = _round_trip(site, body)
    # the FREQ's parent ran in QE: an OPT in CRYSTAL is put before it, the FREQ moves up one key (2 -> 3)
    assert first["sequence"] == ["OPT", "OPT2", "FREQ"] and copy["sequence"] == ["OPT", "OPT2", "FREQ"]
    assert "template" not in copy and "freq_geometry" not in json.dumps(copy)
    assert again == first
    assert plan["step_configurations"]["FREQ_3"]["handoff"] == {"freq_geometry": "reoptimize",
                                                                 "inserted": "OPT2_2"}
    assert "code" not in plan["step_configurations"]["OPT2_2"]
    assert H.FREQ_REOPTIMIZE.format(child="CRYSTAL") in out
    direct = _cif_spec(["OPT", "FREQ"], {"OPT_1": {"code": "qe"}, "FREQ_2": {"handoff": {"freq_geometry": "direct"}}})
    assert _load(site / "d", direct)["sequence"] == ["OPT", "FREQ"]


# --- 3: byte identity -----------------------------------------------------------------------------------------------

def _plan_and_scripts(folder, body):
    plan_file, wid, plan, _ = _build(folder, body)
    plan.pop("created", None)
    from mace.workflow.spec import spec_dir

    def clean(text):
        text = text.replace(wid, "WID").replace(wid[len("workflow_"):], "WID")
        return text.replace(str(folder.resolve()), "DIR").replace(str(folder), "DIR")
    scripts = folder / f".mace_context_{wid}" / "workflow_scripts"
    own = {p.name: clean(p.read_text()) for p in sorted(scripts.glob("*.sh"))}
    copy = clean((spec_dir(folder, wid) / "spec.json").read_text())
    return clean(json.dumps(plan, sort_keys=True)), own, copy


def test_v2_all_crystal_normalizes_to_v1_bytes(site):
    for start in ("cif", "d12"):
        if start == "cif":
            v1 = _cif_spec(["OPT", "SP", "BAND"], {"SP_2": {"resources": {"ntasks": 4}}}, version=1)
        else:
            v1 = {"version": 1, "inputs": {"type": "d12", "files": ["dia_opt.d12"]}, "template": "opt_sp",
                  "steps": {"SP_2": {"resources": {"ntasks": 4}}}}
        v2 = json.loads(json.dumps(v1))
        v2["version"] = 2
        for key in ("OPT_1", "SP_2"):
            v2["steps"].setdefault(key, {})["code"] = "crystal"
        got = []
        for name, body in (("a", v1), ("b", v2)):
            folder = site / start / name
            folder.mkdir(parents=True)
            if start == "d12":
                shutil.copyfile(DECK, folder / "dia_opt.d12")
            got.append(_plan_and_scripts(folder, body))
        assert got[0] == got[1] and (got[0][1] or start == "cif")      # a deck start writes its job scripts
        assert '"version": 1' in got[1][2]


# --- 4: the asks ----------------------------------------------------------------------------------------------------

def test_md_supercell_asks(site, dev_fakes):
    from mace.codes import handoff as H
    md = _cif_spec(["MD", "SP"], {"MD_1": {"code": "lammps"}, "SP_2": {"code": "qe"}})
    text = _build_refused(site / "a", md)
    question = H.MD_SUPERCELL_QUESTION_PLAN.format(parent="LAMMPS", child="QE")
    assert text == ("steps.SP_2: %s; set steps.SP_2.handoff.md_supercell to use or stop (mace workflow "
                    "--md-supercell)" % question)                                              # S11
    assert not list((site / "a").glob("workflow_plan_*.json"))
    md["steps"]["SP_2"]["handoff"] = {"md_supercell": "stop"}
    plan = _build(site / "b", md)[2]                      # the run decides; the answer is recorded (X-m1)
    assert plan["step_configurations"]["SP_2"]["handoff"] == {"md_supercell": "stop"}
    opt = _cif_spec(["OPT", "SP"], {"OPT_1": {"code": "lammps"}, "SP_2": {"code": "qe"}})
    _build(site / "c", opt)                               # after a LAMMPS OPT: not required (run time only)
    opt["steps"]["SP_2"]["handoff"] = {"md_supercell": "use"}
    assert _load(site / "d", opt)["steps"]["SP_2"]["handoff"] == {"md_supercell": "use"}
    fake = _cif_spec(["MD", "SP"], {"MD_1": {"code": "fake_md"}, "SP_2": {"handoff": {"md_supercell": "use"}}})
    assert _load(site / "e", fake)["steps"]["SP_2"]["handoff"] == {"md_supercell": "use"}


def test_lammps_supercell_default_is_recorded(site):
    from mace.codes import handoff as H
    body = _cif_spec(["MD", "MD2"], {"MD_1": {"code": "lammps", "options": {"lammps.supercell": [3, 3, 3]}},
                                     "MD2_2": {"code": "lammps"}})
    plan, out = _build(site, body)[2:]
    assert plan["step_configurations"]["MD2_2"]["handoff"] == {"lammps_supercell": "rule"}
    assert H.LAMMPS_SUPERCELL_RULE.format(child="LAMMPS") in out


# --- 6: the check's JSON --------------------------------------------------------------------------------------------

def _check_json(folder, body):
    from mace.workflow.commands import cmd_spec
    path = _write(folder, body)
    if body["inputs"]["type"] == "cif":
        _cif(folder / "in")
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = cmd_spec(str(path), folder, "materials.db", False, True)
    return rc, json.loads(out.getvalue() or "{}"), err.getvalue()


def test_check_json_keys(site):
    rc, v1, _ = _check_json(site / "v1", _cif_spec(["OPT", "SP"], {}, version=1))
    assert rc == 0 and set(v1["steps"]["SP_2"]) == {"calc_type", "settings", "settings_origin", "resources",
                                                    "origins", "warnings"}
    rc, v2, _ = _check_json(site / "v2", _cif_spec(["OPT", "SP"], {"SP_2": {"code": "qe"}}))
    assert rc == 0
    assert v2["steps"]["SP_2"]["code"] == "qe" and v2["steps"]["OPT_1"]["code"] == "crystal"
    edge = v2["steps"]["SP_2"]["handoff"]
    assert edge["status"] in ("ok", "geometry_only") and "structure" not in edge
    assert v2["steps"]["OPT_1"]["handoff"] is None
    rc, refused, _ = _check_json(site / "md", _cif_spec(["MD", "SP"], {"MD_1": {"code": "lammps"},
                                                                       "SP_2": {"code": "qe"}}))
    assert rc == 2 and refused["error"].startswith("steps.SP_2: the MD frames of LAMMPS are supercells")


# --- 7, 8: the edges are check_edge's -------------------------------------------------------------------------------

def _structure(path):
    from mace.codes import cli
    atoms = cli._read_cif(path)
    return cli._structure(atoms, cli.detected_pbc(atoms))


def _child(code, kind, method):
    from mace.core.calculation import CalculationSpec
    from mace.methods import descriptor
    return CalculationSpec(method=descriptor(method), calc_type=kind, code=code,
                           settings={"handoff": {}, "method_set": False, "dispersion_set": False})


@pytest.mark.parametrize("dim", [3, 2, 1, 0])
def test_edge_refusals_equal_check_edge(site, dim):
    pytest.importorskip("ase", reason="the plan check reads the CIF's structure with ASE")
    from mace.codes import handoff as H
    from mace.codes import cli
    from mace.core.intent import Intent
    from mace.methods import descriptor
    for code in ("qe", "lammps"):
        folder = site / code
        cif = _cif(folder / "in", dim)
        body = _cif_spec(["OPT", "SP"], {"SP_2": {"code": code}}, files=["in/" + cif.name])
        values, _ = cli.resolve(code, "SP", {})
        backend = __import__("mace.codes", fromlist=["get"]).get(code)
        child_method = cli._method(backend, cli._method_class(backend), values, None)
        child = dataclasses.replace(_child(code, "SP", "PBE"), method=child_method)
        # the CIF start's default method: HSE06 with D3 (mace/run_mace.py create_quick_workflow_plan)
        v = H.check_edge("crystal", "OPT", child, structure=_structure(cif),
                         parent_intent=Intent(method=descriptor("HSE06-D3")))
        if v.status == "refused":
            r = v.refusals[0]
            want = "steps.SP_2: " + r.reason + (". Fix: add %s before SP_2" % r.fix if r.fix else "")
            assert _build_refused(folder, body) == want
        else:
            assert _build(folder, body)[2]["plan_version"] == 2
    folder = site / "back"
    cif = _cif(folder / "in", 0)
    back = _cif_spec(["OPT", "SP"], {"OPT_1": {"code": "lammps"}}, files=["in/" + cif.name])
    if dim == 0:
        _build(folder, back)


def test_intent_propagates_along_the_sequence(site):
    from mace.codes import handoff as H
    from mace.workflow import spec as S
    body = _cif_spec(["OPT", "OPT2", "SP"], {"OPT2_2": {"code": "qe", "options": {"method.functional": "PBE",
                                                                                  "method.dispersion": "none"}}})
    spec = _load(site, body)
    edges = S.edge_verdicts(spec)
    assert set(edges) == {"OPT2_2", "SP_3"}
    second, third = edges["OPT2_2"]["verdict"], edges["SP_3"]
    assert third["parent_intent"] == second.intent
    assert second.intent.method.name == "PBE"
    again = H.check_edge("qe", "OPT", third["child"], structure=third["structure"],
                         parent_intent=second.intent, answers={})
    assert again == third["verdict"]


# --- 9: development fakes -------------------------------------------------------------------------------------------

def _mace(tmp, *args, dev=True):
    env = mace_env(tmp, MACE_SITE_CONFIG="none", MACE_FOLDER_SETTINGS="none")
    if dev:
        env["MACE_DEV_FAKE_CODES"] = "1"
    env.pop("PYTHONPATH", None)
    p = subprocess.run([sys.executable, str(MACE_CLI), *args], cwd=str(tmp), env=env, stdin=subprocess.DEVNULL,
                       capture_output=True, text=True, timeout=300)
    return p.returncode, p.stdout, p.stderr


def test_dev_fakes_are_checked_and_never_written(site, dev_fakes):
    _cif(site / "in")
    refused = _write(site, _cif_spec(["OPT", "BAND"], {"BAND_2": {"code": "fake"}}), "refused.json")
    rc, out, err = _mace(site, "workflow", "--spec", str(refused), "--json")
    assert rc == 2 and json.loads(out)["error"] == "steps.BAND_2: " + _offer_reason("fake", "BAND")
    ok = _write(site, _cif_spec(["OPT", "SP"], {"SP_2": {"code": "fake"}}), "ok.json")
    rc, out, err = _mace(site, "workflow", "--spec", str(ok), "--json")
    assert rc == 0, err
    rc, out, err = _mace(site, "workflow", "--spec", str(ok), "--write-plan", "--json")
    assert rc == 2 and json.loads(out)["error"] == ("steps.SP_2: fake codes run only under the dev switch: they "
                                                    "are never submitted or stored")
    assert not list(site.glob("workflow_plan_*.json")) and not (site / "workflow_configs").exists()


# --- 10, 11: the planner --------------------------------------------------------------------------------------------

def _site_file(tmp, text):
    path = tmp / "site.toml"
    path.write_text(text)
    return path


def test_configured_codes(site, monkeypatch):
    from mace.submission import site as site_mod
    from mace.workflow.planner import configured_codes
    monkeypatch.setenv("MACE_SITE_CONFIG", "none")
    assert configured_codes(site_mod.safe_load(), None) == ()
    monkeypatch.setenv("MACE_SITE_CONFIG", str(_site_file(site, '[qe]\npw = "pw.x"\n')))
    assert configured_codes(site_mod.safe_load(), None) == ("qe",)
    monkeypatch.setenv("MACE_SITE_CONFIG", "none")
    assert configured_codes(site_mod.safe_load(), {"code": "qe"}) == ("qe",)
    assert configured_codes(site_mod.safe_load(), {"code": "xtb"}) == ()         # a hidden code never counts
    # PATH never counts: a pw.x on PATH and no table
    bin_dir = site / "bin"
    bin_dir.mkdir()
    (bin_dir / "pw.x").write_text("#!/bin/sh\n")
    (bin_dir / "pw.x").chmod(0o755)
    monkeypatch.setenv("PATH", str(bin_dir) + os.pathsep + os.environ.get("PATH", ""))
    assert configured_codes(site_mod.safe_load(), None) == ()


def _steps(site, monkeypatch, sequence, answers, site_text=None):
    """configure_workflow_steps over ``sequence`` answered from ``answers`` (in order, then Enter): (configs,
    transcript)."""
    from mace.workflow import planner as P
    if site_text is not None:
        monkeypatch.setenv("MACE_SITE_CONFIG", str(_site_file(site, site_text)))
    feed = iter(answers)
    out = io.StringIO()

    def answer(prompt=""):
        a = next(feed, "")
        out.write("%s%s\n" % (prompt, a))
        return a
    monkeypatch.setattr("builtins.input", answer)
    from mace.utils import piped_answers
    monkeypatch.setattr(piped_answers, "read_answer", answer)
    monkeypatch.setattr(P, "read_answer", answer, raising=False)
    planner = P.WorkflowPlanner(work_dir=str(site / "p"))
    monkeypatch.setattr(planner, "configure_slurm_scripts", lambda calc, n: {})
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        cfgs = planner.configure_workflow_steps(sequence, True)
    return cfgs, out.getvalue()


def test_planner_asks_the_code_only_when_a_second_code_is_configured(site, monkeypatch):
    # Enter at the one resources question (UXR2-z row 12), then the code menu's answer
    cfgs, text = _steps(site, monkeypatch, ["OPT", "SP"], ["", "1"])
    assert "Code for this step" not in text and "code" not in cfgs["SP_2"]
    cfgs, text = _steps(site, monkeypatch, ["OPT", "SP"], ["", "2"], site_text='[qe]\npw = "pw.x"\n')
    assert "Code for this step" in text
    assert cfgs["SP_2"]["code"] == "qe" and cfgs["SP_2"]["calculation_type"] == "SP"
    assert set(cfgs["SP_2"]) <= {"code", "calculation_type", "options", "handoff", "slurm_config"}


def test_planner_lists_md_with_a_dynamics_code(site, monkeypatch):
    from mace.workflow import planner as P
    monkeypatch.setenv("MACE_SITE_CONFIG", str(_site_file(site, '[lammps]\nlmp = "lmp"\n')))
    feed = iter(["MD", "SP", "done"])
    monkeypatch.setattr(P, "read_answer", lambda prompt="": next(feed, "done"), raising=False)
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        seq = P.WorkflowPlanner(work_dir=str(site / "p")).design_custom_workflow()
    assert seq == ["MD", "SP"] and "MD: " in out.getvalue() and "(LAMMPS)" in out.getvalue()


# --- 12: a 1.1.6 checkout -------------------------------------------------------------------------------------------

V116 = os.environ.get("MACE_V116_TREE")


@pytest.mark.skipif(not V116, reason="needs the v1.1.6 tree (MACE_V116_TREE, the dev node's archive of b2eb67b9e)")
def test_a_1_1_6_checkout_and_version_2(site):
    """What PX-spec-v2.json records of MACE 1.1.6: a version 2 spec refused, a version 2 plan with an MD step stopped
    at validation, a version 2 plan whose QE step is an SP started (its CRYSTAL first step submitted)."""
    from fake_slurm import FakeSlurm
    pin = json.loads((REPO_ROOT / "tests" / "data" / "added_cases" / "PX-spec-v2.json").read_text())
    before = {c["id"]: c["before"] for c in pin["cases"]}
    fs = FakeSlurm(site / "fs")
    (site / "site.toml").write_text("")
    env = dict(fs.env, MACE_SITE_CONFIG=str(site / "site.toml"), MACE_FOLDER_SETTINGS="none",
               HOME=str(site / "home"), PYTHONPATH=V116)
    env.pop("MACE_DEV_FAKE_CODES", None)

    def old(folder, *args):
        p = subprocess.run([sys.executable, str(Path(V116) / "mace_cli"), *args], cwd=str(folder), env=env,
                           stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=600)
        return p.returncode, p.stdout + p.stderr
    qe = _cif_spec(["OPT", "SP"], {"SP_2": {"code": "qe"}})
    md = _cif_spec(["MD", "SP"], {"MD_1": {"code": "lammps"}, "SP_2": {"code": "qe",
                                                                       "handoff": {"md_supercell": "use"}}})
    _cif(site / "s" / "in")
    rc, out = old(site / "s", "workflow", "--spec", str(_write(site / "s", qe)), "--json")
    assert rc == 2 and json.loads(out[out.index("{"):out.rindex("}") + 1]) == dict(before["v2-spec-read"], ok=False)
    rc, out = old(site / "md", "workflow", "--execute", str(_build(site / "md", md)[0]))
    assert rc == 0 and "Invalid calculation type: MD" in out and not fs.calls("sbatch")
    rc, out = old(site / "qe", "workflow", "--execute", str(_build(site / "qe", qe)[0]))
    assert rc == 0 and len(fs.calls("sbatch")) == 1


# --- the listed change PX-spec-v2.json calls these (a spec in its text, read from the repository) ---------------------

def pin_spec_check(text):
    """A spec (``text``, its inputs repository-relative) through validate_spec: its version, sequence and the codes of
    its steps, or the error text."""
    from mace.workflow.spec import SpecError, validate_spec
    try:
        spec = validate_spec(json.loads(text), REPO_ROOT)
    except SpecError as e:
        return {"error": str(e)}
    return {"version": spec["version"], "sequence": spec["sequence"],
            "codes": {k: v["code"] for k, v in spec["steps"].items() if v.get("code")}}
