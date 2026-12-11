"""New Workflow… with a code per step (decision 30, "1 yes 1.1.7"; MIXED §7) on a real `mace gui` with the logging fake
SLURM, server and page (Firefox and Chromium):

1. each chain node has a Code select with workflow/templates' codes in its order, CRYSTAL the default; a code that
   does not run the step's kind is grayed with that reason as its text (round 58), never hidden;
2. QE on SP_2 after a CRYSTAL OPT: the draft sends steps.SP_2.code "qe" and no CRYSTAL answers; the step's form is
   QE's own, drawn by schema_form.js with the sections and labels of GUI Setup's QE pane for the same structure
   (round 67/68 route parity, field by field);
3. a QE value changed on the step reaches steps.SP_2.options and the spec the server writes, and
   `mace workflow --spec <spec> --write-plan` accepts that spec;
4. back to CRYSTAL: the options go, and the draft (so the CRYSTAL form) is the CRYSTAL-only builder's;
5. each edge as the server's check gives it (workflow/defaults, the function `mace workflow --spec` calls): ok,
   geometry only, a question, refused, with its reason and fix as text on the page;
6. magnetic CIFs (.mcif): the folder scan gives the start type "cif"; a QE first step is offered; a CRYSTAL first
   step is offered too (round 100 "q5 yes"), its deck the CRYSTAL route writes (ATOMSPIN, the R-3m group);
6b. the Explorer's New Workflow… is on for an .mcif, which the dialog counts as a CIF; with an .mcif as the active
   document the builder starts from it (shell.js openWorkflowBuilder);
6c. `mace workflow --spec` takes an .mcif in inputs.files and in an inputs.directory; an .xyz is still refused with
   validate_spec's words; a d12 start is unchanged.

Every expected text is read at test time (V2): the codes and kinds from workflow/templates, the edge texts from
mace.codes.handoff, the form's sections and labels from GUI Setup's own pane, the deck's ATOMSPIN block and group
from tests/test_crystal_mag.py's oracle (NiO AFM-II: Ni1 +1.9 μB, Ni2 -1.9 μB along c; tests/test_mcif.py's
docstring derives both by hand)."""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import guiharness as H
import submit_util as SU

pytestmark = pytest.mark.gui

MGO = H.REPO_ROOT / "examples" / "gui" / "structures" / "MgO.cif"
R3M = H.REPO_ROOT / "tests" / "data" / "mcif" / "NiO_afm_R-3m.mcif"
# tests/test_crystal_mag.py:175: the R-3m' file's deck, ATOMSPIN "2" / "1 1 2 -1" and space group 166
ATOMSPIN = ["2", "1 1 2 -1"]
GROUP = 166
BROWSERS = ["firefox", "chromium"]


def _ase():
    pytest.importorskip("ase", reason="the builder converts the CIF with ASE (NewCifToD12)")


@pytest.fixture(scope="module")
def srv(tmp_path_factory):
    s = SU.Served(tmp_path_factory.mktemp("wfcodes"), MACE_SITE_CONFIG="none")
    for folder, files in (("wf", [MGO]), ("mag", [R3M]), ("mix", [R3M, MGO])):
        (s.root / folder).mkdir()
        for f in files:
            shutil.copyfile(f, s.root / folder / f.name)
    yield s
    s.stop()
    _writable(s.tmp)


def _writable(root):
    """The pseudopotential families a QE step unpacks under the server's HOME are read-only (as installed): made
    writable again so the test's folder can be removed (as test_setup_code_switch leaves its pseudo root)."""
    for d, _, names in os.walk(root):
        os.chmod(d, 0o755)
        for n in names:
            p = os.path.join(d, n)
            if not os.path.islink(p):
                os.chmod(p, 0o644)


def _task(srv, route, body, timeout=600):
    return srv.task_result(srv.req(f"api/{route}", {**body, "wait": 60}), timeout=timeout)


def _draft(folder, names, sequence, steps=None, **extra):
    return {"inputs": {"type": "cif", "files": [f"{folder}/{n}" for n in names]}, "label": "codes", "template": None,
            "sequence": list(sequence), "steps": steps or {}, "execution": {}, **extra}


def _defaults(srv, draft):
    st, r = _task(srv, "workflow/defaults", {"draft": draft})
    assert st == 200, r
    return r


# ---------------------------------------------------------------- server side
def test_the_edges_carry_the_checks_status_reason_fix_and_inserts(srv):
    """(5) server: every status the edge check gives, in its own words (mace.codes.handoff)."""
    _ase()
    from mace.codes import handoff
    ok = _defaults(srv, _draft("wf", ["MgO.cif"], ["OPT", "SP"], {"SP_2": {"code": "qe"}}))
    assert ok["ok"] and ok["verdicts"]["SP_2"]["status"] == "ok" and ok["verdicts"]["SP_2"]["parent_code"] == "crystal"
    geo = _defaults(srv, _draft("wf", ["MgO.cif"], ["OPT", "SP"], {"OPT_1": {"code": "lammps"}}))
    assert geo["verdicts"]["SP_2"]["status"] == "geometry_only" and "method" in geo["verdicts"]["SP_2"]["not_carried"]
    ask = _defaults(srv, _draft("wf", ["MgO.cif"], ["MD", "SP"], {"MD_1": {"code": "lammps"}, "SP_2": {"code": "qe"}}))
    a = ask["verdicts"]["SP_2"]["asks"][0]
    q = handoff.MD_SUPERCELL_QUESTION_PLAN.format(parent="LAMMPS", child="QE")
    assert ask["ok"] is False and (a["id"], a["question"], a["choices"]) == ("md_supercell", q, list(handoff.MD_SUPERCELL_CHOICES))
    ans = _defaults(srv, _draft("wf", ["MgO.cif"], ["MD", "SP"], {"MD_1": {"code": "lammps"},
                                                                  "SP_2": {"code": "qe", "handoff": {"md_supercell": "use"}}}))
    assert ans["ok"] is True and ans["verdicts"]["SP_2"]["asks"][0]["answered"] == "use"
    bad = _defaults(srv, _draft("wf", ["MgO.cif"], ["OPT", "BAND"], {"OPT_1": {"code": "qe"}}))
    reason = handoff.RESTART_NEEDS_SAME_CODE.format(kind="BAND", child="CRYSTAL", parent="QE")
    v = bad["verdicts"]["BAND_2"]
    assert bad["ok"] is False and v["status"] == "refused" and v["refusals"][0]["reason"] == reason
    assert v["refusals"][0]["fix"] == "SP@crystal" and v["inserts"] == ["SP@crystal"]
    # a FREQ after a QE OPT: the CLI puts a CRYSTAL OPT before it unless the FREQ runs on the geometry as it is
    freq = _defaults(srv, _draft("wf", ["MgO.cif"], ["OPT", "FREQ"], {"OPT_1": {"code": "qe"}}))
    f = freq["verdicts"]["FREQ_2"]
    assert f["status"] == "ask" and f["inserts"] == ["OPT@crystal"]
    assert f["asks"][0]["question"] == handoff.FREQ_QUESTION.format(child="CRYSTAL", source="a QE run")
    assert f["asks"][0]["default"] == "reoptimize" and f["asks"][0]["answered"] is None
    direct = _defaults(srv, _draft("wf", ["MgO.cif"], ["OPT", "FREQ"],
                                   {"OPT_1": {"code": "qe"}, "FREQ_2": {"handoff": {"freq_geometry": "direct"}}}))
    assert direct["verdicts"]["FREQ_2"]["inserts"] == [] and handoff.FREQ_DIRECT in direct["verdicts"]["FREQ_2"]["notes"]


def _preview(srv, draft):
    gen = srv.req("api/info")[2]["root_gen"]
    st, p = _task(srv, "workflow/preview", {"root_gen": gen, "draft": draft})
    assert st == 200, p
    return p


def test_a_number_typed_in_its_fields_unit_reaches_the_spec_in_the_codes_unit(srv):
    """A QE or LAMMPS field with a unit posts a typed number as {value, unit} (schema_form.js), as GUI Setup's does;
    the builder keeps that post in the step's options, and the preview's spec holds the number in the code's own
    unit, so the CLI writes the plan (it refused the dict: 'must be a number', 0 jobs). Expected numbers:
    1 Ry = 13.605693122994 eV (CODATA 2018); a Langevin damping time of 50 fs is the friction 1/50 fs = 0.02 fs⁻¹
    (mace/codes/lammps/defaults.py's DISPLAY_UNITS: the damping time is 1/γ). A number posted in the code's own unit is
    taken as it is, as GUI Setup takes it (code_setup._from_unit); a text is still refused by the CLI."""
    _ase()
    qe = _preview(srv, _draft("wf", ["MgO.cif"], ["SP"], {"SP_1": {"code": "qe", "options": {
        "qe.ecutrho": {"value": 400, "unit": "Ry"}, "scf.smearing_width": {"value": 0.01, "unit": "Ry"}}}}))
    assert not qe.get("code") and not qe.get("refused") and qe["n_jobs"] == 1, (qe.get("refused"), qe.get("cli_log"))
    opts = json.loads(qe["spec"]["text"])["steps"]["SP_1"]["options"]
    assert opts["qe.ecutrho"] == 400 and opts["scf.smearing_width"] == pytest.approx(0.01 * 13.605693122994), opts
    md = _preview(srv, _draft("wf", ["MgO.cif"], ["MD"], {"MD_1": {"code": "lammps", "options": {
        "md.timestep": {"value": 0.5, "unit": "fs"}, "md.temperature": {"value": 350, "unit": "K"},
        "md.friction": {"value": 50, "unit": "fs"}}}}))
    assert not md.get("code") and not md.get("refused") and md["n_jobs"] == 1, (md.get("refused"), md.get("cli_log"))
    opts = json.loads(md["spec"]["text"])["steps"]["MD_1"]["options"]
    assert opts == {"md.timestep": 0.5, "md.temperature": 350, "md.friction": pytest.approx(0.02)}, opts
    own = _preview(srv, _draft("wf", ["MgO.cif"], ["SP"], {"SP_1": {"code": "qe", "options": {
        "scf.smearing_width": {"value": 0.01, "unit": "eV"}}}}))
    assert own["n_jobs"] == 1 and json.loads(own["spec"]["text"])["steps"]["SP_1"]["options"] == {"scf.smearing_width": 0.01}
    text = _preview(srv, _draft("wf", ["MgO.cif"], ["SP"], {"SP_1": {"code": "qe", "options": {
        "scf.smearing_width": {"value": "wide", "unit": "Ry"}}}}))
    assert text["n_jobs"] == 0 and "'scf.smearing_width' must be a number" in str(text.get("refused")), text.get("refused")


def test_a_magnetic_cif_is_a_cif_start(srv):
    """(6) server: the folder's .mcif is a structure of the start type "cif", alone and beside a .cif."""
    st, _, r = srv.req("api/workflow/inputs", {"targets": ["mag"]})
    assert st == 200 and r["type"] == "cif" and r["files"] == ["mag/NiO_afm_R-3m.mcif"], r
    st, _, r = srv.req("api/workflow/inputs", {"targets": ["mix"]})
    assert st == 200 and r["type"] == "cif" and r["files"] == ["mix/MgO.cif", "mix/NiO_afm_R-3m.mcif"], r
    st, _, r = srv.req("api/workflow/inputs", {"targets": ["mag/NiO_afm_R-3m.mcif"], "type": "d12"})
    assert st == 400, r


def _atomspin(text):
    lines = text.splitlines()
    return lines[lines.index("ATOMSPIN") + 1:lines.index("ATOMSPIN") + 3] if "ATOMSPIN" in lines else None


def test_a_crystal_first_step_on_a_magnetic_cif_is_the_crystal_routes_deck(srv):
    """(6) round 100 "q5 yes": the workflow's CIF start converts the .mcif with its moments (the preview's first
    deck has ATOMSPIN and the group that keeps them), and a QE first step is written from it too."""
    _ase()
    gen = srv.req("api/info")[2]["root_gen"]
    st, p = _task(srv, "workflow/preview", {"root_gen": gen, "draft": _draft("mag", ["NiO_afm_R-3m.mcif"], ["SP"])})
    assert st == 200 and not p.get("code"), p
    (first,) = p["first_step"]
    deck = first["deck_text"]
    assert _atomspin(deck) == ATOMSPIN and int(deck.splitlines()[3].split()[0]) == GROUP, deck
    st, q = _task(srv, "workflow/defaults", {"draft": _draft("mag", ["NiO_afm_R-3m.mcif"], ["SP"], {"SP_1": {"code": "qe"}})})
    assert st == 200 and q["ok"] is True, q


# ---------------------------------------------------------------- (6c) the CLI
def _cli(cwd, *args):
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env.update(MACE_SITE_CONFIG="none", HOME=str(cwd / "home"), XDG_CONFIG_HOME=str(cwd / "xdg"))
    return subprocess.run([sys.executable, str(SU.MACE_CLI), "--no-banner", *args], cwd=str(cwd), env=env,
                          capture_output=True, text=True, timeout=600)


def test_mace_workflow_spec_takes_a_magnetic_cif(tmp_path):
    """(6c) inputs.files and inputs.directory with an .mcif: accepted and written to the plan; an .xyz in inputs.files
    still gets validate_spec's refusal word for word; a d12 start is as it was."""
    from mace.workflow import spec as S
    d = tmp_path / "in"
    d.mkdir()
    shutil.copyfile(R3M, d / R3M.name)
    shutil.copyfile(MGO, d / MGO.name)
    (d / "x.xyz").write_text("1\n\nH 0 0 0\n")
    cases = {"files": {"type": "cif", "files": [f"in/{R3M.name}"]}, "dir": {"type": "cif", "directory": "in"}}
    for name, inputs in cases.items():
        spec = tmp_path / f"{name}.json"
        spec.write_text(json.dumps({"version": 1, "inputs": inputs, "sequence": ["SP"]}))
        p = _cli(tmp_path, "workflow", "--spec", spec.name, "--write-plan", "--json", "--work-dir", str(tmp_path / name))
        assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
        plan = json.loads(Path(json.loads(p.stdout[p.stdout.index("{"):])["plan_file"]).read_text())
        want = [R3M.name] if name == "files" else sorted([MGO.name, R3M.name])
        assert sorted(Path(f).name for f in plan["input_files"]["cif"]) == want, plan["input_files"]
    bad = {"version": 1, "inputs": {"type": "cif", "files": ["in/x.xyz"]}, "sequence": ["SP"]}
    with pytest.raises(S.SpecError) as e:
        S.validate_spec(bad, tmp_path)
    assert str(e.value) == "inputs.type is cif, but these are not .cif files: x.xyz"
    deck = tmp_path / "decks"
    deck.mkdir()
    (deck / "a.d12").write_text(SU.SP_D12)
    (deck / "b.mcif").write_text(R3M.read_text())
    got = S.validate_spec({"version": 1, "inputs": {"type": "d12", "directory": "decks"}, "sequence": ["SP"]}, tmp_path)
    assert [Path(f).name for f in got["inputs"]["files"]] == ["a.d12"]


# ---------------------------------------------------------------- the page
@pytest.fixture(scope="module", params=BROWSERS)
def page(request, srv):
    pytest.importorskip("selenium.webdriver")
    drv = H.firefox(1440, 900) if request.param == "firefox" else H.chromium(1440, 900)
    try:
        H.load(drv, srv.base)
        yield drv
    finally:
        drv.quit()


def _open(drv, args):
    # the builder before (its dialog and its handle go with its close event) is gone before the next one opens
    drv.execute_script("const d = document.getElementById('wfb-dialog'); if (d) d.close();")
    H.wait(drv, "return !document.getElementById('wfb-dialog') && !window.__maceWfBuilder", 30)
    drv.execute_script("window.__mace.run('explorer.workflow', arguments[0])", args)
    H.wait(drv, "return window.__maceWfBuilder && window.__maceWfBuilder.state().inputs", 120)


def _go(drv, i):
    drv.execute_script("window.__maceWfBuilder.go(arguments[0])", i)


def _pick(drv, css, value):
    drv.execute_script("""const s = document.querySelector(arguments[0]); s.value = arguments[1];
        s.dispatchEvent(new Event('change', {bubbles: true}));""", css, value)


def _template(drv, name):
    drv.execute_script("document.querySelector(`[data-template='${arguments[0]}']`).click()", name)


def _codes(srv):
    return srv.req("api/workflow/templates")[2]["codes"]


NODES = """return [...document.querySelectorAll('#wfb-dialog .wfb-node')].map((n) => ({key: n.dataset.node,
  options: [...n.querySelectorAll('select.wfb-code option')].map((o) => ({value: o.value, text: o.textContent, disabled: o.disabled, selected: o.selected})),
  label: (n.querySelector('select.wfb-code') || {}).ariaLabel || n.querySelector('select.wfb-code').getAttribute('aria-label')}))"""


def test_each_node_has_a_code_select(page, srv):
    """(1) every code in the templates' order, CRYSTAL selected; a code that does not run the kind grayed, its reason
    the option's text."""
    drv = page
    _open(drv, {"dir": "wf"})
    _go(drv, 1)
    H.wait(drv, "return document.querySelectorAll('#wfb-dialog select.wfb-code').length >= 2", 30)
    codes = _codes(srv)
    for n in drv.execute_script(NODES):
        kind = n["key"].rsplit("_", 1)[0].rstrip("0123456789")
        assert [o["value"] for o in n["options"]] == [c["name"] for c in codes], n
        assert [o["value"] for o in n["options"] if o["selected"]] == ["crystal"]
        for o, c in zip(n["options"], codes):
            assert o["disabled"] == (kind not in c["kinds"]), (n["key"], o)
            if o["disabled"]:
                assert o["text"] == f"{c['label']} (does not run {kind})"
        assert n["label"] and n["key"] in n["label"].replace(" (step ", "_").rstrip(")")


SF_DOM = """const root = document.querySelector(arguments[0]); if (!root) return null; const out = [];
  for (const s of root.querySelectorAll('section.sf-sec[data-sec]')) {
    out.push({id: s.dataset.sec, heading: ((s.querySelector(':scope > .sf-sec-h h4') || {}).textContent || '').trim(),
      rows: [...s.querySelectorAll('.sf-field[data-key], .sf-field[data-axis]')].map((x) => [x.dataset.key || `axis:${x.dataset.axis}`,
        ((x.querySelector('label') || {}).textContent || '').trim()])});
  }
  return out"""


def test_a_qe_step_draws_qes_own_form_as_setup_does(page, srv):
    """(2), (3), (4) QE on SP_2: the draft's code and no CRYSTAL answers; QE's form with GUI Setup's sections and
    labels; a value reaches the options and a spec the CLI writes a plan from; back to CRYSTAL, the CRYSTAL draft."""
    _ase()
    from test_setup_code_switch import code_pane
    drv = page
    _open(drv, {"dir": "wf"})
    _go(drv, 1)
    _template(drv, "opt_sp")
    H.wait(drv, "return document.querySelectorAll('#wfb-dialog select.wfb-code').length === 2", 30)
    plain = drv.execute_script("return window.__maceWfBuilder.draft()")
    _pick(drv, "#wfb-dialog select[data-code-step='SP_2']", "qe")
    d = drv.execute_script("return window.__maceWfBuilder.draft()")
    assert d["steps"]["SP_2"] == {"code": "qe"} and "answers" not in json.dumps(d["steps"]), d["steps"]
    _go(drv, 2)
    drv.execute_script("document.querySelector(\"#wfb-dialog [data-form='SP_2']\").click()")
    H.wait(drv, "return document.querySelector('#wfb-dialog .wfb-codeform .sf-field[data-key]')", 240)
    mine = drv.execute_script(SF_DOM, "#wfb-dialog .wfb-codeform")
    # (3) a QE value: the step's options, the spec the server writes, a plan the CLI writes from it
    key = drv.execute_script("""const f = window.__maceWfBuilder.state().forms.SP_2.form.fields;
        const x = f.find((y) => y.type === 'int' && document.querySelector(`#wfb-dialog .wfb-codeform .sf-field[data-key="${y.key}"] input`));
        return x ? x.key : null""")
    assert key, "no integer QE field on the form"
    drv.execute_script("""const i = document.querySelector(`#wfb-dialog .wfb-codeform .sf-field[data-key="${arguments[0]}"] input`);
        i.value = '77'; i.dispatchEvent(new Event('input', {bubbles: true})); i.dispatchEvent(new Event('change', {bubbles: true}));""", key)
    H.wait(drv, "const s = window.__maceWfBuilder.state().draft.steps.SP_2; return s.options && Object.keys(s.options).length", 60)
    d = drv.execute_script("return window.__maceWfBuilder.draft()")
    assert d["steps"]["SP_2"]["code"] == "qe" and d["steps"]["SP_2"]["options"].get(key) in (77, "77"), d["steps"]
    from mace.gui import workflow_build as wb
    files = [srv.root / f for f in d["inputs"]["files"]]
    inp = wb.Inputs("cif", files[0].parent, files, [f.stem for f in files])
    spec_dir = srv.root / "wf" / "specs"
    spec_dir.mkdir(exist_ok=True)
    out = wb.spec_files(inp, d, spec_dir)
    assert json.loads(out["spec.json"])["steps"]["SP_2"]["options"][key] in (77, "77")
    (spec_dir / "spec.json").write_text(out["spec.json"])
    p = _cli(spec_dir, "workflow", "--spec", "spec.json", "--write-plan", "--json", "--work-dir", str(spec_dir / "w"))
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
    # (4) back to CRYSTAL: the CRYSTAL-only builder's draft (its form is asked with the same draft)
    _go(drv, 1)
    _pick(drv, "#wfb-dialog select[data-code-step='SP_2']", "crystal")
    back = drv.execute_script("return window.__maceWfBuilder.draft()")
    assert back == plain, (back, plain)
    # (2) GUI Setup's QE pane for the same structure: the same sections, rows and labels
    drv.execute_script("document.getElementById('wfb-dialog').close()")
    code_pane(drv, "wf/MgO.cif", "qe", "SP")
    setup = drv.execute_script(SF_DOM, "#inspector")
    assert mine and setup, (mine, setup)
    assert [s["id"] for s in mine] == [s["id"] for s in setup]
    for a, b in zip(mine, setup):
        assert (a["heading"], a["rows"]) == (b["heading"], b["rows"]), a["id"]


def test_the_edges_are_drawn_with_the_servers_words(page, srv):
    """(5) page: a refused link's chip and line (reason and fix as text), its Insert button, and Submit off."""
    _ase()
    from mace.codes import handoff
    drv = page
    _open(drv, {"dir": "wf"})
    _go(drv, 1)
    _template(drv, "opt_sp")
    H.wait(drv, "return document.querySelectorAll('#wfb-dialog select.wfb-code').length === 2", 30)
    _pick(drv, "#wfb-dialog select[data-code-step='SP_2']", "qe")
    drv.execute_script("const s = document.getElementById('wfb-add'); s.value = 'BAND'; s.dispatchEvent(new Event('change', {bubbles: true}))")
    H.wait(drv, "return document.querySelector(\"#wfb-dialog .wfb-edge-row[data-edge-row='BAND_3']\")", 240)
    reason = handoff.RESTART_NEEDS_SAME_CODE.format(kind="BAND", child="CRYSTAL", parent="QE")
    row = drv.execute_script("return document.querySelector(\"#wfb-dialog .wfb-edge-row[data-edge-row='BAND_3']\").innerText")
    assert "Refused" in row and reason in row and "Fix: add SP (CRYSTAL) before BAND (step 3)." in row, row
    chip = drv.execute_script("return document.querySelector(\"#wfb-dialog .wfb-edge[data-edge='BAND_3'] button\").textContent")
    assert chip == "Refused"
    assert drv.execute_script("return document.querySelector(\"#wfb-dialog [data-insert='BAND_3']\").textContent.trim()") \
        == "Insert SP (CRYSTAL) before BAND (step 3)"
    assert drv.execute_script("return document.querySelector('#wfb-dialog [data-act=submit]').disabled")


def test_the_explorer_and_the_active_document_start_from_an_mcif(page, srv):
    """(6b) New Workflow… is on for an .mcif in the Explorer; the dialog lists it under Structures as a CIF (not a
    .d12); with the .mcif as the active document the builder starts from it."""
    drv = page
    assert drv.execute_script("return window.__mace.menuReason('explorer.workflow', {path: 'mag/NiO_afm_R-3m.mcif'})") == ""
    assert drv.execute_script("return window.__mace.menuReason('explorer.workflow', {path: 'mag/x.xyz'})") \
        == "Right-click a CIF (or .mcif), a .d12 deck or a folder of them"
    _open(drv, {"path": "mag/NiO_afm_R-3m.mcif"})           # the Explorer's right-click on the file
    H.wait(drv, "return JSON.stringify(window.__maceWfBuilder.state().inputs.files) === '[\"mag/NiO_afm_R-3m.mcif\"]'", 60)
    text = drv.execute_script("return document.querySelector('#wfb-dialog .wfb-sec').innerText")
    assert "1 CIF file picked" in text and "All 1 CIF" in text and "deck" not in text.split("picked")[0].split("Folder")[-1], text
    badge = drv.execute_script("return [...document.querySelectorAll('#wfb-dialog .wfb-files .kb')].map((b) => [b.className, b.textContent])")
    assert badge == [["kb cif", "MCIF"]], drv.execute_script("return document.querySelector('#wfb-dialog .wfb-files').outerHTML")
    drv.execute_script("document.getElementById('wfb-dialog').close()")
    import p4util as U
    U.open_doc(drv, "mag/NiO_afm_R-3m.mcif", wait_atoms=False)
    drv.execute_script("window.__mace.newWorkflow()")
    H.wait(drv, "return window.__maceWfBuilder && window.__maceWfBuilder.state().inputs", 120)
    assert drv.execute_script("return window.__maceWfBuilder.state().inputs.files") == ["mag/NiO_afm_R-3m.mcif"]
    drv.execute_script("document.getElementById('wfb-dialog').close()")
