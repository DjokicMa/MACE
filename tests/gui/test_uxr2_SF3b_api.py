"""UXR2-SF3b on a real `mace gui` (no browser):

row 7 (round 224 item 1, the builder half; DIM1, DIM2): the workflow builder's CIF start writes a first-step deck of
the kind detected from the structure for the suite's hBN (SLAB), polyacetylene (POLYMER) and EC (MOLECULE), the same
deck `mace workflow --spec` writes from the same CIF (route parity, rounds 67 and 68), and its plan's CIF conversion
settings name no dimensionality;

row 3 (U-022, PX-F2), the server half: a CRYSTAL step's form is Setup's mace.optionform/1 document adapted per step
for the builder (the chain's defaults, read-only rows with their reason, the chain's SOC rules, the builder's own
GUESSP row), a module step's is Setup's module form;

common section 5: the lines SF3b adds to the builder's JavaScript and CSS name no color literal."""
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import guiharness as H
import submit_util as SU

SUITE = H.REPO_ROOT / "examples" / "suite"
CIFS = {"hBN": (SUITE / "3-slab-2d" / "hBN" / "structure" / "hBN.cif", "SLAB"),
        "polyacetylene": (SUITE / "4-polymer-1d" / "polyacetylene" / "structure" / "polyacetylene.cif", "POLYMER"),
        "EC": (SUITE / "5-molecule-0d" / "EC" / "OPT" / "EC_opt.cif", "MOLECULE")}


@pytest.fixture(scope="module")
def srv(tmp_path_factory):
    pytest.importorskip("ase", reason="mace convert reads CIF files with ASE")
    pytest.importorskip("spglib", reason="the CRYSTAL deck writer checks symmetry with spglib")
    s = SU.Served(tmp_path_factory.mktemp("sf3b_api"), MACE_SITE_CONFIG="none")
    yield s
    s.stop()


def _env(tmp_path):
    (tmp_path / "home").mkdir(exist_ok=True)
    env = {k: v for k, v in os.environ.items() if k not in ("COLORTERM", "TERM", "NO_COLOR", "MACE_HOME", "PYTHONPATH")}
    env.update(MACE_NO_BANNER="1", MACE_SITE_CONFIG="none", MACE_FOLDER_SETTINGS="none", HOME=str(tmp_path / "home"))
    return env


def _spec_route_deck(tmp_path, cif):
    """The deck `mace workflow --spec` (basic_opt) and its launch's conversion command write for ``cif``."""
    folder = tmp_path / "in"
    folder.mkdir()
    shutil.copyfile(cif, folder / cif.name)
    (tmp_path / "spec.json").write_text(json.dumps({"version": 1, "inputs": {"type": "cif", "directory": "in"},
                                                    "template": "basic_opt"}))
    p = subprocess.run([sys.executable, str(H.REPO_ROOT / "mace_cli"), "workflow", "--spec", "spec.json", "--write-plan",
                        "--json"], cwd=str(tmp_path), capture_output=True, text=True, timeout=600, env=_env(tmp_path))
    assert p.returncode == 0, (p.stdout + p.stderr)[-3000:]
    plan = json.loads(Path(json.loads(p.stdout)["plan_file"]).read_text())
    (tmp_path / "cfg.json").write_text(json.dumps(plan["cif_conversion_config"]))
    out = tmp_path / "step_001_OPT"
    q = subprocess.run([sys.executable, str(H.REPO_ROOT / "Crystal_d12" / "NewCifToD12.py"), "--batch", "--options_file",
                        str(tmp_path / "cfg.json"), "--cif_dir", str(folder), "--output_dir", str(out)],
                       capture_output=True, text=True, timeout=600, env=_env(tmp_path))
    assert q.returncode == 0, (q.stdout + q.stderr)[-3000:]
    decks = sorted(out.glob("*.d12"))
    assert len(decks) == 1, decks
    return decks[0].name, decks[0].read_text()


@pytest.mark.parametrize("name", sorted(CIFS))
def test_the_builders_cif_start_writes_the_detected_kind_as_the_spec_route(srv, tmp_path, name):
    cif, kind = CIFS[name]
    d = srv.root / f"dim_{name}"
    d.mkdir()
    shutil.copyfile(cif, d / cif.name)
    rel = f"dim_{name}/{cif.name}"
    st, _, inputs = srv.req("api/workflow/inputs", {"targets": [rel]})
    assert st == 200 and inputs["type"] == "cif", inputs
    draft = {"inputs": {"type": "cif", "files": [rel]}, "label": f"dim-{name}", "template": "basic_opt",
             "sequence": ["OPT"], "steps": {}, "execution": {}}
    gen = srv.req("api/info")[2]["root_gen"]
    st, p = srv.task_result(srv.req("api/workflow/preview", {"root_gen": gen, "draft": draft, "wait": 60}), timeout=600)
    assert st == 200 and not p.get("code"), (st, p.get("refused"), (p.get("cli_log") or "")[-2000:])
    first = p["first_step"]
    assert len(first) == 1 and first[0]["deck_text"], first
    deck = first[0]["deck_text"]
    assert deck.splitlines()[1].strip() == kind, deck[:300]
    plan = json.loads(p["plan"]["text"])
    assert "dimensionality" not in plan["cif_conversion_config"], plan["cif_conversion_config"]
    # the launch names the deck after its material in the step's folder; its text is the converter's
    cli_name, cli_deck = _spec_route_deck(tmp_path, cif)
    assert f"_{kind}_" in cli_name, cli_name
    assert deck == cli_deck


# ---------------------------------------------------------------- row 3, the server half: a step's one form
DIAMOND = H.REPO_ROOT / "test" / "CIFs" / "1_dia_opt_rev1.cif"


def _step(srv, draft, step, **body):
    st, r = srv.task_result(srv.req("api/workflow/step-form", {"draft": draft, "step": step, "wait": 60, **body}),
                            timeout=600)
    assert st == 200, r
    return r


def _diamond(srv):
    if not DIAMOND.exists():
        pytest.skip("test/ data corpus not present")
    d = srv.root / "dia"
    d.mkdir(exist_ok=True)
    shutil.copyfile(DIAMOND, d / "A.cif")
    return {"inputs": {"type": "cif", "files": ["dia/A.cif"]}, "label": "sf3b", "template": "full_electronic",
            "sequence": ["OPT", "SP", "BAND", "DOSS"], "steps": {}, "execution": {}}


def test_the_first_steps_form_is_the_chains(srv):
    """Row 3 (U-022): OPT (step 1) of a CIF start draws Setup's document for the builder (host "workflow"): each
    field's default is the value the chain converts with (base_values), its line "<value> · workflow default", never
    "Default X · MACE"; the rows the chain and the structures set are read-only with that reason."""
    r = _step(srv, _diamond(srv), "OPT_1")
    doc, rows = r["optionform"], {f["id"]: f for f in r["form"]}
    assert doc["host"] == "workflow", doc["host"]
    fields = {f["key"]: f for f in doc["fields"]}
    for k, row in rows.items():
        f = fields.get(k)
        if f is None:
            continue
        line = f["default"].get("line") or ""
        assert line.endswith(" · workflow default") and not line.startswith("Default "), (k, line)
        if k in r["base_values"] and r["base_values"][k] not in (None, ""):
            want = r["base_values"][k]
            assert f["default"]["value"] == (want in (True, "Yes", "y", "yes") if row.get("kind") == "yesno" else str(want)), k
        if k not in r["editable"]:
            assert f.get("grayed"), k
    for k in ("calc_type", "dimensionality"):
        if k in fields:
            assert fields[k]["grayed"] == "set by the chain and the structures", fields[k]
    assert fields["functional"]["default"]["line"].startswith(str(r["base_values"]["functional"])), fields["functional"]


def test_a_later_steps_form_is_inherited_and_its_soc_rules_are_the_servers(srv):
    """Row 3: SP (step 2) after OPT: an unchanged field's line names OPT (step 1); a field the step cannot change is
    read-only ("inherited from OPT (step 1) (each structure's own)"); with spin-orbit coupling on, the functionals
    without a two-component form and the internal basis sets are not offered, each with its reason."""
    draft = _diamond(srv)
    r = _step(srv, draft, "SP_2")
    doc = r["optionform"]
    assert doc["host"] == "workflow" and r["mode"] == "opt2d12", doc["host"]
    fields = {f["key"]: f for f in doc["fields"]}
    rows = {f["id"]: f for f in r["form"]}
    for k, row in rows.items():
        f = fields.get(k)
        if f is None:
            continue
        if k not in r["editable"]:
            assert f.get("grayed") == "inherited from OPT (step 1) (each structure's own)", (k, f.get("grayed"))
        elif not row.get("changed") and not row.get("answered") and not row.get("ex"):     # GUESSP: the workflow's
            assert f["default"]["line"].endswith("inherited from OPT (step 1)"), (k, f["default"]["line"])
            # the box holds the inherited value, as the builder's own row did: the document's default says it
            if row.get("default") not in (None, "") and not f.get("grayed"):
                assert f["default"].get("value") is not None, (k, f["default"], row.get("default"))
    km = fields["k_points_for_all_files"]
    assert km["default"]["value"] == rows["k_points_for_all_files"]["default"], km["default"]
    # a row's note (the builder's: a spin change starts from a fresh guess) is the field's note under its box
    off = _step(srv, draft, "SP_2", answers={"spin": "No"})
    spin = {f["key"]: f for f in off["optionform"]["fields"]}["spin"]
    assert spin.get("note") == "starts from a fresh guess: the parent's wavefunction is spin-polarized", spin
    g = r["soc_group"] or {}
    if not g.get("applies"):
        pytest.skip("spin-orbit coupling does not apply to this SP")
    r = _step(srv, draft, "SP_2", patches={"soc": True})
    fields = {f["key"]: f for f in r["optionform"]["fields"]}
    rows = {f["id"]: f for f in r["form"]}
    take = set(r["soc_group"]["functionals"])
    fn = rows["functional"]
    for c, o in zip(fields["functional"]["choices"], fn["options"]):
        if o["head"] != fn["value"] and o["head"] not in take:
            assert c["offered"] is False and c["reason"] == "no two-component form in CRYSTAL23 (manual ch. 6)", c
    internal = [c for c, o in zip(fields["basis_set"]["choices"], rows["basis_set"]["options"])
                if str(o.get("group") or "").startswith("Internal") and o["head"] != rows["basis_set"]["value"]]
    assert internal and all(c["offered"] is False and c["reason"] == "a spin-orbit (SOC) deck needs an external basis set"
                            for c in internal), internal


def test_each_steps_rows_hold_the_value_the_step_has(srv):
    """Row 3: a properties step's rows hold the step's MACE defaults (its menu the entry it uses), and the Spin-orbit
    coupling switch is off (the scalar deck) in the builder's words, as the builder's own rows showed them."""
    draft = _diamond(srv)
    band = {f["key"]: f for f in _step(srv, draft, "BAND_3")["optionform"]["fields"]}
    assert band["n_points"]["default"]["value"] == "1000", band["n_points"]["default"]
    assert band["band_path"]["default"]["value"] is not None, band["band_path"]["default"]
    doss = {f["key"]: f for f in _step(srv, draft, "DOSS_4")["optionform"]["fields"]}
    assert (doss["doss_window_lo"]["default"]["value"], doss["doss_window_hi"]["default"]["value"]) == ("-20", "15"), \
        (doss["doss_window_lo"]["default"], doss["doss_window_hi"]["default"])
    sp = _step(srv, draft, "SP_2")
    if not (sp["soc_group"] or {}).get("applies"):
        pytest.skip("spin-orbit coupling does not apply to this SP")
    soc = {f["key"]: f for f in sp["optionform"]["fields"]}["soc"]
    assert soc["default"]["value"] is False and soc["default"]["line"] == "off (scalar deck)", soc["default"]
    assert soc.get("switch_words") == ["On", "Off"], soc.get("switch_words")


def test_a_read_only_later_row_and_a_preset_entry_show_what_the_builders_rows_showed(srv):
    """Row 3: a later step's read-only row holds its inherited value, as the builder's own row did (OPT2 (step 2) of
    double_opt: Target pressure 0), and a preset menu's entry reads its values ("Standard (TOLINTEG: 7 7 7 7 14,
    TOLDEE: 7)"), as the builder's own menus listed them."""
    draft = {**_diamond(srv), "template": "double_opt", "sequence": ["OPT", "OPT2", "SP"]}
    for key in ("OPT_1", "OPT2_2", "SP_3"):
        r = _step(srv, draft, key)
        fields = {f["key"]: f for f in r["optionform"]["fields"]}
        rows = {f["id"]: f for f in r["form"]}
        for k, row in rows.items():
            f = fields.get(k)
            if f is None:
                continue
            if key != "OPT_1" and f.get("grayed") and row.get("value") not in (None, "") and row["kind"] == "value":
                assert f["default"].get("value") == str(row["value"]), (key, k, f["default"], row["value"])
            for c, o in zip(f.get("choices") or [], row.get("options") or []):
                if k in ("tolerance", "opt_convergence") and o.get("values"):
                    assert c["label"].endswith(f" ({o['values']})") and "title" not in c, (key, k, c, o)
    tp = {f["key"]: f for f in _step(srv, draft, "OPT2_2")["optionform"]["fields"]}["target_pressure"]
    assert tp.get("grayed") and tp["default"].get("value") == "0", tp


def test_a_soc_menu_shows_the_choice_the_deck_is_written_with(srv):
    """Row 3, row 5 (e): with SOC off and on, the Spin-orbit ECP menu holds its INPSOC entry and the Starting guess
    "From scratch" (Setup's "Not set: <choice>" as the entry it is), never "Not set"; the guess row is not read-only,
    each restart entry is not offered, with the chain's reason."""
    draft = _diamond(srv)
    for patches in ({}, {"soc": True}):
        r = _step(srv, draft, "SP_2", patches=patches)
        g = r["soc_group"] or {}
        if not g.get("applies"):
            pytest.skip("spin-orbit coupling does not apply to this SP")
        f = {x["key"]: x for x in r["optionform"]["fields"]}
        if f["soc_basis"]["default"].get("value") in (None, ""):
            assert (f["soc_ecp"]["default"]["value"], f["soc_ecp"]["default"]["display"]) == ("inpsoc", "INPSOC"), f["soc_ecp"]
        guess = f["soc_guess"]
        assert not guess.get("grayed") and (guess["default"]["value"], guess["default"]["display"]) == ("", "From scratch"), guess
        assert guess["choices"][0] == {"value": "", "label": "From scratch", "offered": True}, guess["choices"]
        assert all(c["offered"] is False and c["reason"] == g["restart_reason"] for c in guess["choices"][1:]), guess["choices"]


def test_the_builders_rows_are_setups_rows_by_key(srv, tmp_path):
    """Row 3, row 5 (e): every row the builder's step shares with Calculation Setup's document of the same kind of
    run (a CIF's OPT, a follow-up SP) has Setup's label, type, unit, tier (Advanced) and section: the k-point mesh
    box, "Smearing for metals" and the SOC rows are the shared form's, not the builder's own words."""
    import test_uxr2_SF1_optionform_api as SF1
    draft = _diamond(srv)
    for key, (mode, calc, src), must in (("OPT_1", ("cif2d12", "OPT", "structures/MgO.cif"), {"k_mesh"}),
                                         ("SP_2", ("opt2d12", "SP", "outputs/Si_sp.out"),
                                          {"smear", "soc_ecp", "soc_basis", "soc_guess", "k_points_for_all_files"})):
        b = {f["key"]: f for f in _step(srv, draft, key)["optionform"]["fields"]}
        (tmp_path / key).mkdir()
        s = {f["key"]: f for f in SF1._run(tmp_path / key, mode, calc, src)["optionform"]["fields"]}
        common = set(b) & set(s)
        assert must <= common, (key, must - common)
        diff = [(k, a, b[k].get(a), s[k].get(a)) for k in sorted(common)
                for a in ("label", "type", "units", "advanced", "section") if b[k].get(a) != s[k].get(a)]
        assert not diff, (key, diff)


def test_the_builders_own_rows_and_the_soc_section_are_in_the_form(srv):
    """Row 3 and row 5 (e): the GUESSP restart is a row of the document holding the workflow's one value; the
    Spin-orbit coupling section has rows only where the chain lets SOC be set (elsewhere its note is the chain's
    reason), a restart's starting guess is not offered there; a module step draws Setup's module form."""
    draft = _diamond(srv)
    sp = _step(srv, draft, "SP_2")
    g = {f["key"]: f for f in sp["optionform"]["fields"]}["guessp_restart"]
    assert g["default"]["value"] is False and g["default"]["line"] == "No on every later SCF step of this workflow", g
    on = _step(srv, {**draft, "execution": {"guessp_restart": True}}, "SP_2")
    g = {f["key"]: f for f in on["optionform"]["fields"]}["guessp_restart"]
    assert g["default"]["value"] is True and g["default"]["line"].startswith("Yes on every later SCF step"), g
    for key, r in (("OPT_1", _step(srv, draft, "OPT_1")), ("SP_2", sp)):
        grp = r.get("soc_group") or {}
        soc = [f for f in r["optionform"]["fields"] if f["section"] == "soc"]
        sec = {s["id"]: s for s in r["optionform"]["sections"]}.get("soc")
        if grp.get("applies"):
            restarts = [c for c in {f["key"]: f for f in soc}["soc_guess"]["choices"] if c.get("value")]
            assert soc and restarts and all(c["offered"] is False for c in restarts), (key, soc)
        else:
            assert not soc and sec and sec.get("note") == grp.get("reason"), (key, sec, grp)
    m = _step(srv, {**draft, "sequence": ["OPT", "ELASTIC"], "template": None}, "ELASTIC_2")
    doc = m["optionform"]
    keys = [f["key"] for f in doc["fields"]]
    assert doc["host"] == "workflow" and "numderiv" in keys and "mode" in keys, keys
    assert not {"restart", "output_dir"} & set(keys), keys


# ---------------------------------------------------------------- no color literal in SF3b's lines
S = H.REPO_ROOT / "mace" / "gui" / "static"
COLOR = re.compile(r"#[0-9a-fA-F]{3,8}\b|\brgba?\(|\bhsla?\(|(?<![-\w])(red|green|blue|white|black|gray|orange|yellow|purple)(?![-\w])")
# (file, a line that starts a region of SF3b's, how many lines)
REGIONS = [
    (S / "css" / "workflow_builder.css", "dialog.wfb-dlg { width:", 1),
    (S / "css" / "workflow_builder.css", "/* a step and the link into it wrap as one", 3),
    (S / "js" / "lazy" / "workflow_dialog.js", "  function edgeChip(k, prev) {", 8),
    (S / "js" / "lazy" / "workflow_dialog.js", "    // one element per step's Code row", 3),
    (S / "js" / "lazy" / "workflow_dialog.js", "  function mountCryForm() {", 36),
    (S / "js" / "lazy" / "workflow_dialog.js", "  function cryChange(k, next) {", 30),
    (S / "js" / "lazy" / "workflow_dialog.js", "  function modValues(r, s) {", 30),
    (S / "js" / "lazy" / "workflow_dialog.js", "        // an empty box says what SLURM does, once", 3),
    (S / "js" / "lazy" / "workflow_dialog.js", "    // no origin: the empty box's placeholder says it", 2),
]


def test_no_color_literal_in_sf3bs_lines():
    bad = []
    for path, mark, n in REGIONS:
        lines = path.read_text(encoding="utf-8").splitlines()
        at = next(i for i, ln in enumerate(lines) if mark in ln)
        for k, ln in enumerate(lines[at:at + n]):
            code = ln.split("//")[0]
            if COLOR.search(code):
                bad.append(f"{path.name}:{at + k + 1}: {ln.strip()[:120]}")
    assert not bad, bad
