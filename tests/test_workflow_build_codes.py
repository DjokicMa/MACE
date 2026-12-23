"""The GUI workflow builder's later SCF steps and codes (mace/gui/workflow_build.py), in process.

Round 67: "even withing gui and cli, arent there different routes like in the workflow mode vs individual setups";
round 68: "a" (a route-parity test; a difference is a defect). Round 74 H1: "H1 a" (UHF when spin is on, every route).

A later SCF step's form lists Calculation Setup's follow-up rows on the same parent (Method type with Hartree-Fock and
DFT, the D3 form, gCP, GUESSP restart, direct SCF) and writes what the interactive planner writes for the same answers:
a Hartree-Fock method by its name (the deck writer takes the method from the name, CRYSTALOptToD12), the D3 form and
gCP as the step's keys, direct SCF as scf_modifications SCFDIR, and GUESSP as the workflow's one
execution.guessp_restart. A CRYSTAL-only draft writes the bytes it wrote before (tests/data/workflow_build_codes/).

Decision 30 ("1 yes 1.1.7"): a step may run in another code. The builder lists the codes with the kinds each runs,
writes a version 2 spec only when a step is not CRYSTAL (or answers an edge), shows another code's step in that code's
form with the values its edge carries (origin parent-mapped), returns every edge's verdict from the function the CLI
calls (spec.edge_verdicts), and a clone keeps each step's code, options and edge answers.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import route_parity as RP
from helpers import REPO_ROOT
from mace.gui import workflow_build as wb

DATA = Path(__file__).parent / "data" / "workflow_build_codes"
MACE_CLI = REPO_ROOT / "mace_cli"
# the CLI's own menus (mace convert / opt2d12 / the planner print these lines: d12_interactive's method type list,
# its gCP list, opt2d12's "Restart from parent density (GUESSP)?" yes/no, the D3 forms' labels)
METHOD_TYPES = ["Hartree-Fock (HF)", "Density Functional Theory (DFT)", "Post-HF"]
GCP = ["None", "gCP (automatic, GCPAUTO)"]
D3_FORMS = ["D3(BJ)", "D3(BJ) + three-body", "D3(zero)", "D3(zero) + three-body", "D2"]
HF_METHODS = ["RHF", "UHF", "HF3C", "HFSOL3C"]


def _ase():
    pytest.importorskip("ase", reason="the builder converts the CIF with ASE (NewCifToD12) to make the parent deck")


def _rows(res):
    return {r["id"]: r for r in res.get("form") or []}


def _heads(row):
    return [o.get("head") for o in row.get("options") or []]


def _env(tmp_path):
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env.update(MACE_SITE_CONFIG="none", HOME=str(tmp_path / "home"), XDG_CONFIG_HOME=str(tmp_path / "xdg"))
    return env


# --- (1) the later SP form lists GUI Setup's follow-up rows -----------------------------------------------------------
def test_later_sp_form_lists_the_follow_up_method_rows(tmp_path):
    _ase()
    builder = RP.builder_form(tmp_path / "b", 1)
    follow = RP.gui_setup("opt2d12", "SP", tmp_path / "f", source=RP.builder_parent_run(tmp_path / "p"))
    b, f = _rows(builder), _rows(follow)
    for fid in ("method", "dispersion_form", "gcp", "guessp_restart"):
        assert fid in b, sorted(b)
        assert _heads(b[fid]) == _heads(f[fid]), fid
    assert _heads(b["method"]) == METHOD_TYPES and _heads(b["gcp"]) == GCP and _heads(b["dispersion_form"]) == D3_FORMS
    assert _heads(b["guessp_restart"]) == ["Yes", "No"]
    assert {"method", "dispersion_form", "gcp", "guessp_restart", "scf_direct"} <= set(builder["editable"])
    # GUESSP is the workflow's one value: the row says so and is bound to execution.guessp_restart
    assert b["guessp_restart"]["ex"] == "guessp_restart" and b["guessp_restart"]["value"] == "No"
    assert "every SCF step of this workflow" in b["guessp_restart"]["hint"]


def test_hartree_fock_on_a_later_step_lists_the_hf_group_with_uhf_by_default(tmp_path):
    _ase()
    st, inp, draft = RP.builder(tmp_path / "c")
    res = wb.step_form(st, inp, draft, ["OPT", "SP"], 1, {"answers": {"method": METHOD_TYPES[0]}}, tmp_path / "c" / "f",
                       None, *RP._NO_CACHE)
    rows = _rows(res)
    assert _heads(rows["functional"]) == HF_METHODS
    groups = [o.get("group") for o in rows["functional"]["options"]]
    assert groups[:2] == [groups[0]] * 2 and groups[2:] == [groups[2]] * 2 and groups[0] != groups[2]
    # H1: UHF; no Spin polarized row under UHF (SF1 row 6: both answers write this deck)
    assert rows["functional"]["value"] == "UHF" and "spin" not in rows
    assert "UHF" in [ln.strip() for ln in res["deck"].splitlines()]


# --- (2) a Hartree-Fock SP writes what the planner writes, and the deck is UHF ------------------------------------------
def _planner_hf_sp(tmp_path):
    from mace.workflow.planner import WorkflowPlanner
    keyed = {r"customization level \(0-4\)": "1", r"Choose functional \(1-7\)": "7", r"Select method type": "1"}
    with RP.answered(keyed):
        return WorkflowPlanner(work_dir=str(tmp_path)).configure_single_point_step("SP", 2)


def test_a_hartree_fock_later_step_writes_the_planners_method(tmp_path):
    planned = _planner_hf_sp(tmp_path / "planner")["method_modifications"]
    inp = wb.Inputs("cif", tmp_path, [tmp_path / "A.cif"], ["A"])
    spec = json.loads(wb.spec_files(inp, {"sequence": ["OPT", "SP"],
                                          "steps": {"SP_2": {"method": {"functional": "UHF", "dispersion": False}}}})
                      ["spec.json"])
    mods = spec["steps"]["SP_2"]["overrides"]["method_modifications"]
    # the planner names the method custom_functional, the spec new_functional (its own key): the same name
    assert planned == {"custom_functional": "UHF"} and mods == {"new_functional": "UHF"}


def test_new_functional_uhf_and_custom_functional_uhf_write_the_same_deck(tmp_path):
    import test_numbered_calc_keeps_parent_method as base
    base._need(base.DIA)
    d12, out = base.DIA.with_suffix(".d12").read_text(), base.DIA.with_suffix(".out").read_text()
    decks = []
    for n, mm in enumerate(({"custom_functional": "UHF"}, {"new_functional": "UHF"})):
        d = tmp_path / str(n)
        d.mkdir()
        eng = base._engine(d, d12, out, {"SP_2": {"calculation_type": "SP", "method_modifications": mm}})
        decks.append(base._only_deck(base._numbered(eng, "SP", True)))
    assert decks[0] == decks[1]
    body = [ln.strip() for ln in decks[0][1].splitlines()]
    assert "UHF" in body and "DFT" not in body


def test_the_builders_hf_spec_runs_to_a_uhf_deck(tmp_path):
    """mace workflow --spec SPEC --write-plan, then the engine's opt2d12 on a stand-in parent (the corpus diamond)."""
    import test_numbered_calc_keeps_parent_method as base
    base._need(base.DIA)
    cif = REPO_ROOT / "test" / "CIFs" / "1_dia_opt_rev1.cif"
    if not cif.exists():
        pytest.skip("test/ corpus not present")
    work = tmp_path / "proj"
    work.mkdir()
    (work / "A.cif").write_bytes(cif.read_bytes())
    inp = wb.Inputs("cif", work, [work / "A.cif"], ["A"])
    files = wb.spec_files(inp, {"sequence": ["OPT", "SP"], "execution": {"guessp_restart": True},
                                "steps": {"SP_2": {"method": {"functional": "UHF", "dispersion": False}}}}, work / "s")
    wb.write_files(work / "s", files)
    r = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "workflow", "--spec", str(work / "s" / "spec.json"),
                        "--write-plan", "--json"], cwd=work, env=_env(tmp_path), capture_output=True, text=True,
                       timeout=600)
    res = wb.parse_json(r.stdout)
    assert isinstance(res, dict) and res.get("ok"), (r.stdout[-3000:], r.stderr[-3000:])
    plan = json.loads(Path(res["plan_file"]).read_text())
    assert plan["execution_settings"]["guessp_restart"] is True                                     # (3)
    step = plan["step_configurations"]["SP_2"]
    d12, out = base.DIA.with_suffix(".d12").read_text(), base.DIA.with_suffix(".out").read_text()
    (tmp_path / "e").mkdir()
    eng = base._engine(tmp_path / "e", d12, out, {"SP_2": step})
    body = [ln.strip() for ln in base._only_deck(base._numbered(eng, "SP", True))[1].splitlines()]
    assert "UHF" in body and "DFT" not in body


def test_the_method_type_alone_writes_the_clis_hartree_fock_method(tmp_path):
    _ase()
    ov = _later_overrides(tmp_path, {"method": METHOD_TYPES[0]})
    assert ov["method_modifications"] == {"new_functional": "UHF"}                     # H1: spin on, UHF


# --- (3) GUESSP: one workflow value ----------------------------------------------------------------------------------
def test_guessp_restart_is_one_execution_value(tmp_path):
    (tmp_path / "A.cif").write_text("data_x\n")
    inp = wb.Inputs("cif", tmp_path, [tmp_path / "A.cif"], ["A"])
    on = json.loads(wb.spec_files(inp, {"sequence": ["OPT", "SP", "FREQ"], "execution": {"guessp_restart": True}})
                    ["spec.json"])
    assert on["execution"] == {"guessp_restart": True} and "steps" not in on
    off = json.loads(wb.spec_files(inp, {"sequence": ["OPT", "SP"], "execution": {"guessp_restart": False}})
                     ["spec.json"])
    assert "execution" not in off
    from mace.workflow import spec
    assert spec.validate_spec(on, tmp_path)["execution"]["guessp_restart"] is True
    with pytest.raises(spec.SpecError, match="execution.guessp_restart must be true or false"):
        spec.validate_spec({**on, "execution": {"guessp_restart": "yes"}}, tmp_path)


def test_every_later_step_shows_the_workflows_guessp_value(tmp_path):
    _ase()
    st, inp, draft = RP.builder(tmp_path / "g", ("OPT", "SP", "FREQ"))
    draft["execution"] = {"guessp_restart": True}
    for i in (1, 2):
        res = wb.step_form(st, inp, draft, ["OPT", "SP", "FREQ"], i, {"preview": False}, tmp_path / "g" / str(i), None,
                           *RP._NO_CACHE)
        row = _rows(res)["guessp_restart"]
        assert (row["value"], row["ex"]) == ("Yes", "guessp_restart"), i


# --- (4) direct SCF and the D3 form / gCP on a later step --------------------------------------------------------------
def _later_overrides(tmp_path, answers):
    st, inp, draft = RP.builder(tmp_path)
    draft["steps"] = {"SP_2": {"answers": answers}}
    return wb.Builder(st, inp, draft, tmp_path / "w", None, *RP._NO_CACHE).later_overrides().get("SP_2") or {}


def test_scfdir_on_a_later_step_writes_the_planners_key(tmp_path):
    _ase()
    assert _later_overrides(tmp_path / "a", {"scf_direct": "No"})["scf_modifications"] == {"SCFDIR": False}
    assert _later_overrides(tmp_path / "b", {"maxcycle": "300"})["scf_modifications"] == {"MAXCYCLE": 300}


def test_d3_form_and_gcp_are_the_steps_keys(tmp_path):
    _ase()
    ov = _later_overrides(tmp_path / "a", {"dispersion_form": "D3(zero)"})
    assert ov["dispersion_form"] == "D3ZERO" and "gcp" not in ov
    assert "dispersion_form" not in _later_overrides(tmp_path / "b", {"maxcycle": "300"})


# --- the spec keys through the CLI, and the same D3 form through MCP ----------------------------------------------------
def _cli_spec(tmp_path, overrides):
    cif = REPO_ROOT / "test" / "CIFs" / "1_dia_opt_rev1.cif"
    if not cif.exists():
        pytest.skip("test/ corpus not present")
    work = tmp_path / "proj"
    work.mkdir(parents=True)
    (work / "A.cif").write_bytes(cif.read_bytes())
    spec = {"version": 1, "inputs": {"type": "cif", "files": ["A.cif"]}, "sequence": ["OPT", "SP"],
            "steps": {"SP_2": {"overrides": overrides}}}
    (work / "spec.json").write_text(json.dumps(spec))
    r = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "workflow", "--spec", "spec.json", "--write-plan",
                        "--json"], cwd=work, env=_env(tmp_path), capture_output=True, text=True, timeout=600)
    return r, wb.parse_json(r.stdout)


def test_mace_workflow_spec_takes_the_d3_form_and_gcp(tmp_path):
    r, res = _cli_spec(tmp_path, {"dispersion_form": "D3ZERO", "gcp": "NONE"})
    assert isinstance(res, dict) and res.get("ok"), (r.stdout[-3000:], r.stderr[-3000:])
    step = json.loads(Path(res["plan_file"]).read_text())["step_configurations"]["SP_2"]
    assert (step["dispersion_form"], step["gcp"]) == ("D3ZERO", "NONE")


@pytest.mark.parametrize("key,value", [("dispersion_form", "D4"), ("gcp", "GCP")])
def test_mace_workflow_spec_refuses_an_unknown_d3_form_or_gcp(tmp_path, key, value):
    r, res = _cli_spec(tmp_path, {key: value})
    assert r.returncode == 2 and isinstance(res, dict) and not res.get("ok"), (r.stdout[-2000:], r.stderr[-2000:])
    assert res["error"].startswith(f"steps.SP_2.overrides.{key}: {value!r} is not one of ")


def test_the_plans_d3_form_and_mcps_follow_up_write_the_same_dft_block(tmp_path):
    """The CLI's plan key (the engine's opt2d12 config) and MCP's setup_d12_preview with the same option, on the
    corpus diamond (B3LYP-D3): the same DFT block, DFTD3 VERSION 3 in both."""
    import test_numbered_calc_keeps_parent_method as base
    from test_mcp_server import Client, TRANSPORT
    base._need(base.DIA)
    pytest.importorskip("ase")
    d12, out = base.DIA.with_suffix(".d12").read_text(), base.DIA.with_suffix(".out").read_text()
    (tmp_path / "e").mkdir()
    eng = base._engine(tmp_path / "e", d12, out, {"SP_2": {"calculation_type": "SP", "dispersion_form": "D3ZERO"}})
    plan_deck = base._only_deck(base._numbered(eng, "SP", True))[1]
    root = tmp_path / "root"
    root.mkdir()
    for suf in (".out", ".d12", ".f9"):
        if base.DIA.with_suffix(suf).exists():
            (root / ("dia" + suf)).write_bytes(base.DIA.with_suffix(suf).read_bytes())
    c = Client(root, "--transport", TRANSPORT)
    c.initialize()
    try:
        r = c.call("setup_d12_preview", {"structure": "dia.out", "options": {"calculation_type": "SP",
                                                                              "dispersion_form": "D3ZERO"}})
    finally:
        assert c.close() == 0
    assert not r["isError"], r["content"][0]["text"]
    mcp_deck = r["structuredContent"]["decks"][0]["text"]

    def dft(deck):
        lines = [ln.strip() for ln in deck.splitlines()]
        return lines[lines.index("DFT"):lines.index("ENDDFT") + 1]
    assert dft(plan_deck) == dft(mcp_deck)
    lines = [ln.strip() for ln in plan_deck.splitlines()]
    i = lines.index("DFTD3")
    assert lines[i:i + 4] == ["DFTD3", "VERSION", "3", "END"]


# --- the SCF history and integral buffers on a later step (decision 58: "Yes they should be adjustable like
# everything else. Ideally nothing with multiple options should be hard coded, just set as default and there should be
# some way to edit it") --------------------------------------------------------------------------------------------------
SCF_EXTRA = {"HISTDIIS": 60, "BIPOSIZE": 220000000, "EXCHSIZE": 330000000}


def _record(deck, word):
    lines = [ln.strip() for ln in deck.splitlines()]
    return lines[lines.index(word) + 1] if word in lines else None


def test_the_scf_history_and_buffer_rows_write_scf_modifications(tmp_path):
    _ase()
    ov = _later_overrides(tmp_path / "a", {"histdiis_size": "60"})
    assert ov["scf_modifications"] == {"HISTDIIS": 60}
    assert _later_overrides(tmp_path / "b", {"histdiis": "No"})["scf_modifications"] == {"HISTDIIS": None}
    ov = _later_overrides(tmp_path / "c", {"memory_sizes": "Yes", "biposize": "220000000", "exchsize": "330000000"})
    assert ov["scf_modifications"] == {"BIPOSIZE": 220000000, "EXCHSIZE": 330000000}
    assert "scf_modifications" not in _later_overrides(tmp_path / "d", {"dft_grid": "XXLGRID"})


def test_mace_workflow_spec_carries_the_scf_history_and_buffers_to_the_deck(tmp_path):
    import test_numbered_calc_keeps_parent_method as base
    base._need(base.DIA)
    r, res = _cli_spec(tmp_path / "s", {"scf_modifications": SCF_EXTRA})
    assert isinstance(res, dict) and res.get("ok"), (r.stdout[-3000:], r.stderr[-3000:])
    step = json.loads(Path(res["plan_file"]).read_text())["step_configurations"]["SP_2"]
    assert step["scf_modifications"] == SCF_EXTRA
    (tmp_path / "e").mkdir()
    eng = base._engine(tmp_path / "e", base.DIA.with_suffix(".d12").read_text(), base.DIA.with_suffix(".out").read_text(),
                       {"SP_2": step})
    deck = base._only_deck(base._numbered(eng, "SP", True))[1]
    assert (_record(deck, "HISTDIIS"), _record(deck, "BIPOSIZE"), _record(deck, "EXCHSIZE")) == \
        ("60", "220000000", "330000000")


@pytest.mark.parametrize("mods,words", [({"HISTDIIS": 0}, "HISTDIIS is a whole number of SCF cycles of 1 or more"),
                                        ({"BIPOSIZE": "big"}, "BIPOSIZE is a buffer size")])
def test_mace_workflow_spec_refuses_a_bad_scf_history_or_buffer(tmp_path, mods, words):
    r, res = _cli_spec(tmp_path, {"scf_modifications": mods})
    assert r.returncode == 2 and isinstance(res, dict) and words in res["error"], (r.stdout[-2000:], r.stderr[-2000:])


def test_opt2d12_and_mcp_write_the_scf_history_and_buffers(tmp_path):
    """mace opt2d12 --config-file and MCP's setup_d12_preview with the same scf_modifications on the corpus diamond."""
    import test_numbered_calc_keeps_parent_method as base
    from test_mcp_server import Client, TRANSPORT
    base._need(base.DIA)
    pytest.importorskip("ase")
    root = tmp_path / "root"
    root.mkdir()
    for suf in (".out", ".d12", ".f9"):
        if base.DIA.with_suffix(suf).exists():
            (root / ("dia" + suf)).write_bytes(base.DIA.with_suffix(suf).read_bytes())
    cfg = {"calculation_type": "SP", "scf_modifications": {**SCF_EXTRA, "HISTDIIS": None}}
    (tmp_path / "cfg.json").write_text(json.dumps(cfg))
    r = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "opt2d12", "--out-file", str(root / "dia.out"),
                        "--d12-file", str(root / "dia.d12"), "--output-dir", str(tmp_path / "o"), "--config-file",
                        str(tmp_path / "cfg.json")], input="y\n", cwd=tmp_path, env=_env(tmp_path),
                       capture_output=True, text=True, timeout=600)
    decks = sorted((tmp_path / "o").glob("*.d12"))
    assert r.returncode == 0 and len(decks) == 1, (r.stdout[-3000:], r.stderr[-2000:])
    deck = decks[0].read_text()
    assert _record(deck, "HISTDIIS") is None and _record(deck, "BIPOSIZE") == "220000000"
    assert _record(deck, "EXCHSIZE") == "330000000"
    c = Client(root, "--transport", TRANSPORT)
    c.initialize()
    try:
        m = c.call("setup_d12_preview", {"structure": "dia.out", "options": {"calculation_type": "SP",
                                                                              "scf_modifications": SCF_EXTRA}})
    finally:
        assert c.close() == 0
    assert not m["isError"], m["content"][0]["text"]
    mdeck = m["structuredContent"]["decks"][0]["text"]
    assert (_record(mdeck, "HISTDIIS"), _record(mdeck, "BIPOSIZE"), _record(mdeck, "EXCHSIZE")) == \
        ("60", "220000000", "330000000")


# --- (12) the planner's sequence display and first-step summary ---------------------------------------------------------
def test_the_planners_sequence_names_md_as_its_step_menu_does(tmp_path, monkeypatch, capsys):
    from mace.workflow import planner as P
    monkeypatch.setattr(P, "_codes_here", lambda work_dir: ("lammps",))      # a site with LAMMPS configured
    pl = P.WorkflowPlanner(work_dir=str(tmp_path))
    assert pl._other_kinds()["MD"]["name"] == "Molecular Dynamics (LAMMPS)"   # the step menu's line
    capsys.readouterr()
    pl._display_workflow_sequence(["OPT", "MD", "SP", "TRANSPORT"])
    text = capsys.readouterr().out
    assert "Step 2: MD       - Molecular Dynamics (LAMMPS)" in text, text
    assert "Step 4: TRANSPORT - Transport Properties" in text, text


def test_the_first_steps_summary_lists_its_five_answers(tmp_path):
    keyed = {r"Target pressure": "2", r"Keep some atoms fixed": "y", r"^Fixed atoms": "1 2",
             r"Select dispersion form": "3"}
    cfg, text = RP.planner_first_step(tmp_path / "p", keyed)
    summary = text[text.index("Advanced configuration:"):]
    for line in ("K-point mesh: auto (from the structure)", "Target pressure: 2 GPa", "Fixed atoms: 1 2",
                 "D3 form: D3(zero)", "gCP: None"):
        assert line in summary, summary
    assert cfg["dispersion_form"] == "D3ZERO" and cfg["optimization_settings"]["fixed_atoms"] == [1, 2]


# --- (7)-(10) codes per node, edge verdicts, clones ---------------------------------------------------------------------
def test_the_templates_list_the_codes_with_their_kinds():
    codes = {c["name"]: c for c in wb.templates_info()["codes"]}
    # the registry's visible codes (mace.codes: crystal, qe, lammps), CRYSTAL first and the default
    assert list(codes)[0] == "crystal" and codes["crystal"]["default"] is True
    assert (codes["qe"]["label"], codes["qe"]["category_label"]) == ("Quantum ESPRESSO", "Plane waves (DFT)")
    assert (codes["lammps"]["label"], codes["lammps"]["category_label"]) == ("LAMMPS", "Classical force fields (MD)")
    assert "MD" in codes["lammps"]["kinds"] and "MD" not in codes["crystal"]["kinds"]
    assert codes["crystal"]["kinds"][:2] == ["OPT", "SP"] and "BAND" not in codes["qe"]["kinds"]


def test_a_steps_code_decides_its_kinds():
    assert wb.draft_sequence({"sequence": ["OPT", "MD"], "steps": {"MD_2": {"code": "lammps"}}})[0] == ["OPT", "MD"]
    with pytest.raises(wb.BuildError, match="not a workflow step type: MD"):
        wb.draft_sequence({"sequence": ["OPT", "MD"]})
    with pytest.raises(wb.BuildError, match="BAND_2: Quantum ESPRESSO does not run BAND"):
        wb.draft_sequence({"sequence": ["OPT", "BAND"], "steps": {"BAND_2": {"code": "qe"}}})
    with pytest.raises(wb.BuildError, match="nope is not a code"):
        wb.draft_sequence({"sequence": ["OPT", "SP"], "steps": {"SP_2": {"code": "nope"}}})


def test_a_qe_step_writes_a_version_2_spec_and_shows_qes_form_with_the_parents_method(tmp_path):
    _ase()
    st, inp, draft = RP.builder(tmp_path / "a")
    draft["steps"] = {"SP_2": {"code": "qe", "options": {"method.dispersion": "D3BJ"}}}
    spec = json.loads(wb.spec_files(inp, draft)["spec.json"])
    assert spec["version"] == 2 and spec["steps"]["SP_2"] == {"code": "qe", "options": {"method.dispersion": "D3BJ"}}
    res = wb.step_form(st, inp, draft, ["OPT", "SP"], 1, {}, tmp_path / "f", None, *RP._NO_CACHE)
    assert (res["mode"], res["code"], res["code_label"]) == ("code", "qe", "Quantum ESPRESSO")
    fields = {f["key"]: f for f in res["form"]["fields"]}
    # the parent's HSE06-D3 (the builder's OPT deck), carried as the QE step's method: origin parent-mapped
    assert fields["method.functional"]["default"]["origin"] == "parent-mapped"
    assert fields["method.functional"]["default"]["value"] == "HSE06"
    assert res["verdict"]["status"] == "ok"
    with pytest.raises(wb.BuildError, match="takes its settings in its code's form"):
        wb.spec_files(inp, {**draft, "steps": {"SP_2": {"code": "qe", "method": {"functional": "PBE0"}}}})


def test_a_refused_edge_returns_every_steps_verdict_from_the_clis_check(tmp_path):
    _ase()
    from mace.codes import handoff
    st, inp, draft = RP.builder(tmp_path / "a", ("OPT", "SP", "BAND"))
    draft["steps"] = {"SP_2": {"code": "qe"}}
    res = wb.check_spec(st.root, inp, draft, tmp_path / "w", None)
    reason = handoff.RESTART_NEEDS_SAME_CODE.format(kind="BAND", child="CRYSTAL", parent="QE")
    assert res["ok"] is False and res["error"] == f"steps.BAND_3: {reason}. Fix: add SP@crystal before BAND_3"
    band = res["verdicts"]["BAND_3"]
    assert (band["status"], band["refusals"][0]["reason"], band["refusals"][0]["fix"], band["inserts"]) == \
        ("refused", reason, "SP@crystal", ["SP@crystal"])
    assert res["verdicts"]["SP_2"]["status"] == "ok" and res["verdicts"]["SP_2"]["parent_code"] == "crystal"


def _clone(tmp_path, spec):
    from mace.gui import workflow_actions as wa
    return wa._draft_of_spec(tmp_path, spec, list(spec["sequence"]), tmp_path, "wf", "x")


def test_a_clone_keeps_each_steps_code_options_and_answers(tmp_path):
    spec = {"version": 2, "inputs": {"type": "cif", "files": ["A.cif"]}, "sequence": ["OPT", "MD", "SP"],
            "steps": {"MD_2": {"code": "lammps", "options": {"md.temperature": 500},
                               "handoff": {"lammps_supercell": "rule"}},
                      "SP_3": {"code": "qe", "handoff": {"frame": "last"}}},
            "execution": {"guessp_restart": True}}
    draft, notes = _clone(tmp_path, spec)
    assert draft["steps"]["MD_2"] == {"code": "lammps", "options": {"md.temperature": 500},
                                      "handoff": {"lammps_supercell": "rule"}}
    assert draft["steps"]["SP_3"] == {"code": "qe", "handoff": {"frame": "last"}}
    assert draft["execution"] == {"guessp_restart": True} and not notes
    crystal = {"version": 1, "inputs": {"type": "cif", "files": ["A.cif"]}, "sequence": ["OPT", "SP"],
               "steps": {"SP_2": {"overrides": {"method_modifications": {"new_functional": "PBE0",
                                                                         "use_dispersion": True}}}}}
    draft, notes = _clone(tmp_path, crystal)
    kept = draft["steps"]["SP_2"].pop("kept")           # the spec's own entry, written back while nothing is changed
    assert kept["entry"] == crystal["steps"]["SP_2"]
    assert draft["steps"] == {"SP_2": {"method": {"functional": "PBE0", "dispersion": True},
                                       "answers": {"functional": "PBE0", "dispersion": "Yes"}}} and not notes
    hf = {**crystal, "steps": {"SP_2": {"overrides": {"method_modifications": {"new_functional": "UHF"}}}}}
    assert _clone(tmp_path, hf)[0]["steps"]["SP_2"]["answers"] == {"method": "Hartree-Fock (HF)", "functional": "UHF"}


# --- (6) CRYSTAL-only drafts: the bytes the base wrote ------------------------------------------------------------------
def crystal_drafts():
    """{name: (input kind, draft)}: every template from CIFs, a deck start, and a draft with every step setting a
    CRYSTAL-only draft had before (a later method, resources, a properties settings file, the execution block)."""
    from mace.workflow.common.constants import WORKFLOW_TEMPLATES
    out = {f"template:{n}": ("cif", {"template": n, "sequence": list(seq), "steps": {}})
           for n, seq in sorted(WORKFLOW_TEMPLATES.items()) if n not in wb.NO_TEMPLATES}
    out["deck:opt_sp"] = ("d12", {"sequence": ["OPT", "SP"], "steps": {"OPT_1": {"resources": {"ntasks": "8"}}}})
    band = json.dumps({"calculation_type": "BAND", "path_method": "auto", "n_points": 1000, "bands": "all"})
    out["rich"] = ("cif", {
        "label": "perov", "template": "full_electronic", "sequence": ["OPT", "SP", "BAND", "DOSS"],
        "steps": {"SP_2": {"method": {"functional": "HSE06", "dispersion": True}, "resources": {"walltime": "2:00:00"}},
                  "BAND_3": {"settings_text": band, "resources": {"memory": "48G", "ntasks": "16"}}},
        "execution": {"job_arrays": {"max_running": "5"}, "max_jobs": "50", "auto_progression": False}})
    out["later_pbe0"] = ("cif", {"sequence": ["OPT", "SP", "FREQ"],
                                 "steps": {"FREQ_3": {"method": {"functional": "PBE0-D3"}}}})
    return out


def spec_bytes(tmp_path):
    """{draft name: {file name: text}} that spec_files writes for crystal_drafts() (input paths relative)."""
    out = {}
    for name, (kind, draft) in crystal_drafts().items():
        d = tmp_path / name.replace(":", "_")
        d.mkdir(parents=True)
        files = []
        for n in ("A", "B"):
            f = d / f"{n}.{kind}"
            f.write_text("data_x\n" if kind == "cif" else "x\nCRYSTAL\n0 0 0\n1\n1.0\n1\n1 0 0 0\nEND\n")
            files.append(f)
        inp = wb.Inputs(kind, d, files, ["A", "B"])
        out[name] = wb.spec_files(inp, draft, d / wb.SPEC_DIR / "x")
    return out


def test_crystal_only_drafts_write_the_bytes_they_wrote_before(tmp_path):
    recorded = json.loads((DATA / "base_specs.json").read_text(encoding="utf-8"))
    assert spec_bytes(tmp_path) == recorded
