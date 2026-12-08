"""CRYSTAL follow-ups and settings on every route: Setup's Target pressure row under a kept CVOLOPT and its source
labels, opt2d12's summary naming a parent's PPAN, Direct SCF's default origin and its "No" under spin-orbit
coupling, your own basis folder never hidden or a credential folder, the DOS carrier temperature refused when the site
file's value is bad, the workflow planner's later optimization questions as mace opt2d12 asks them (dimensionality,
gCP on an inherited basis, the step's indent), and --dos-temperature reaching the variable whole.

The CLI runs as a subprocess through mace_cli (an explicit cwd and an isolated site file), answered by
mace/gui/answer_driver.py, as test_fix_p1d_crystal.py does; GUI Setup runs in process (setup.run_setup, as POST
/api/setup/run asks it).
"""
import json
import re
import shutil
import sys

import pytest

import route_parity as R
from conftest import REPO_ROOT
from test_fix_p1d_crystal import CUSTOM, _drive, _parent, _with_cvolopt, _without

# the reason Direct SCF's No is grayed while spin-orbit coupling is on: CRYSTAL23's two-component SCF keyword list
# (manual ch. 6, p. 166) has SCFDIR and no NODIRECT
SOC_SCFDIR_ONLY = "a two-component (SOC) SCF takes SCFDIR only (CRYSTAL23 manual ch. 6, p. 166)"
PRESSURE_Q = r"Target pressure \(GPa, 0 = none\)"


def _store():
    store = {}
    return (store, lambda k: store.get(json.dumps(k, default=str)),
            lambda k, v, n: store.__setitem__(json.dumps(k, default=str), v))


def _setup(tmp_path, d, mode, calc, src, answers=None, patches=None):
    """One GUI Setup run (the preview's deck) on ``d / src``: (result, form by row id, the run's cache)."""
    from mace.gui import setup as S
    store, get, put = _store()
    body = {"answers": answers or {}, "patches": patches or {}, "preview": True, "json_text": None, "host": "setup"}
    work = tmp_path / f"w-{mode}-{calc}-{len(list(tmp_path.iterdir()))}"
    r = S.run_setup(S.Request(body), mode, calc, work, d / src, src, S.source_key(mode, d / src), get, put, None,
                    schema_info=S.schema())
    return r, {f["id"]: f for f in r["form"]}, store


# ------------------------------------------------------------------ F2-15, F2-14: a kept CVOLOPT's follow-up in Setup
def _survey_with_pressure(tmp_path):
    """The survey questions of a FULLOPTG parent's OPT follow-up (dia_opt, no CVOLOPT): the CLI asks its pressure."""
    d = tmp_path / "plain"
    d.mkdir()
    _parent(d)
    _, form, store = _setup(tmp_path, d, "opt2d12", "OPT", "dia_opt.out")
    assert "target_pressure" in form
    runs = [v.get("questions") or [] for v in store.values() if isinstance(v, dict)]
    asked = [qs for qs in runs if any(re.search(PRESSURE_Q, json.dumps(q)) for q in qs)]
    assert asked
    return asked[0]


def _cvolopt_json(tmp_path):
    d = tmp_path / "cv"
    d.mkdir()
    _parent(d, _with_cvolopt)
    r, form, _ = _setup(tmp_path, d, "opt2d12", "OPT", "dia_opt.out")
    obj = json.loads(r["json_text"])
    assert obj["optimization_settings"]["cvolopt_type"] == obj["optimization_settings"]["type"] == "FULLOPTG"
    return obj, form


def test_the_fallback_gate_has_no_target_pressure_under_a_kept_cvolopt(tmp_path):
    """Without a live walk of its own (the survey's question only), the row follows the CLI's rule for a kept CVOLOPT
    (d12_calc_basic.ask_target_pressure: not asked while the CVOLOPT keeps its type), as the live walk does."""
    from mace.gui import setup as S
    survey = _survey_with_pressure(tmp_path)
    obj, live = _cvolopt_json(tmp_path)
    assert "target_pressure" not in live                       # the live walk: the CLI does not ask it
    ids = lambda o: {f["id"] for f in S.build_form("opt2d12", "OPT", survey, None, o, o, {}, {}, S.schema())}  # noqa: E731
    assert "target_pressure" not in ids(obj)
    # the CVOLOPT goes with its type: another type is asked the pressure again, and a parent without one is asked it
    other = json.loads(json.dumps(obj))
    other["optimization_settings"]["type"] = "CELLONLY"
    assert "target_pressure" in ids(other)
    plain = json.loads(json.dumps(obj))
    del plain["optimization_settings"]["cvolopt_type"]
    assert "target_pressure" in ids(plain)


def test_a_kept_cvolopt_follow_up_names_the_parent_deck(tmp_path):
    """The repository's follow-up rule (follow-up decks default to the parent's values): each row the parent deck
    fills says so ("parent deck", the deck beside the .out), the Optimization rows of an OPT parent included."""
    _, form = _cvolopt_json(tmp_path)
    for rid in ("opt_type", "opt_convergence", "fixed_atoms", "method", "functional", "basis_set", "dft_grid",
                "tolerance", "ppan", "scf_direct"):
        assert form[rid]["source"] == "parent deck", (rid, form[rid]["source"])


# ------------------------------------------------------------------ F2-16: opt2d12's summary names a parent's PPAN
SUMMARY_RULES = [CUSTOM, {"match": r"Use these current advanced settings", "answer": "n"},
                 {"match": r"Change advanced electronic", "answer": "y"}]


def _summary(log):
    return log[log.index("CURRENT ADVANCED ELECTRONIC AND CONVERGENCE SETTINGS"):].split("=" * 60)[1]


def test_the_summary_names_the_parents_ppan(tmp_path):
    """A PPAN-less parent's follow-up defaults PPAN to No, the parent's (pin FIX-P1-ppan-follows-parent); the summary
    says where the No comes from, as R4's default lines do, instead of calling it the default."""
    _parent(tmp_path, _without("PPAN"))
    _, log = _drive(tmp_path, ["opt2d12", "--out-file", "dia_opt.out", "--d12-file", "dia_opt.d12", "--calc-type",
                               "SP"], SUMMARY_RULES)
    lines = _summary(log).splitlines()
    assert "PPAN: No (Mulliken population analysis) · from the parent" in lines, lines
    assert not [ln for ln in lines if ln.startswith("PPAN") and "(Default)" in ln]
    with_ppan = tmp_path / "ppan"
    with_ppan.mkdir()
    _parent(with_ppan)
    _, log = _drive(with_ppan, ["opt2d12", "--out-file", "dia_opt.out", "--d12-file", "dia_opt.d12", "--calc-type",
                                "SP"], SUMMARY_RULES)
    assert "PPAN: Yes (Mulliken population analysis) · from the parent" in _summary(log).splitlines()


# ------------------------------------------------------------------ B6, B3: Direct SCF's default origin and SOC rule
@pytest.fixture
def diamond(tmp_path):
    pytest.importorskip("ase", reason="mace convert reads CIF files with ASE")
    d = tmp_path / "src"
    d.mkdir()
    shutil.copy(REPO_ROOT / "examples" / "gui" / "structures" / "diamond.cif", d)
    return d


def test_direct_scf_default_is_crystals(tmp_path, diamond):
    """Direct SCF "is activated by default from Crystal14" (CRYSTAL23 manual p. 123): the CLI writes SCFDIR as
    CRYSTAL would run anyway, so the row's default line names CRYSTAL's default, as the DFT grid's and gCP's do."""
    _, form, _ = _setup(tmp_path, diamond, "cif2d12", "SP", "diamond.cif")
    assert (form["scf_direct"]["default"], form["scf_direct"]["source"]) == ("Yes", "CRYSTAL default")


def test_direct_scf_no_is_grayed_with_soc(tmp_path, diamond):
    """While spin-orbit coupling is on, No is listed and grayed with its reason (the grayed-option convention)."""
    _, form, _ = _setup(tmp_path, diamond, "cif2d12", "SP", "diamond.cif", patches={"soc": True})
    row = form["scf_direct"]
    assert [(o["head"], bool(o.get("disabled"))) for o in row["options"]] == [("Yes", False), ("No", True)]
    assert [o["text"] for o in row["options"] if o.get("disabled")] == [SOC_SCFDIR_ONLY]
    assert row["value"] == "Yes"
    # without SOC the row is the Yes/No switch it was
    _, form, _ = _setup(tmp_path, diamond, "cif2d12", "SP", "diamond.cif")
    assert form["scf_direct"]["kind"] == "yesno"
    assert [(o["head"], bool(o.get("disabled"))) for o in form["scf_direct"]["options"]] == [("Yes", False), ("No", False)]


SOC = REPO_ROOT / "tests" / "data" / "hpcc_116" / "soc"


def test_opt2d12_of_a_soc_parent_keeps_direct_scf_with_the_reason(tmp_path):
    """The CLI's side of the grayed No: a two-component parent's follow-up (Bi, a 2c-SCF run on HPCC) answered No at
    "Direct SCF (SCFDIR)?" is told why No is not available there and asked again, as a menu's grayed choice is."""
    for ext in (".out", ".d12"):
        shutil.copy(SOC / f"Bi_soc{ext}", tmp_path)
    rules = SUMMARY_RULES + [{"match": r"Direct SCF \(SCFDIR\)\?", "answer": "n", "once": True}]
    questions, log = _drive(tmp_path, ["opt2d12", "--out-file", "Bi_soc.out", "--d12-file", "Bi_soc.d12",
                                       "--calc-type", "SP"], rules, ok=False)
    direct = [q for q in questions if re.search(r"Direct SCF \(SCFDIR\)\?", q.get("question", ""))]
    assert len(direct) == 2, [q.get("question", "")[-200:] for q in direct]
    assert f"No is not available: {SOC_SCFDIR_ONLY}" in log
    assert "NODIRECT" not in log


# ------------------------------------------------------------------ B11: your own basis folder
@pytest.mark.parametrize("name", [".hidden/", "inner/.hidden/", ".ssh/", "id_rsa_keys/"])
def test_your_own_basis_folder_is_never_hidden_or_a_credential_folder(tmp_path, name):
    """The GUI's rule for every file it reads (file_routes.source): no hidden folder or file, no credential folder."""
    from mace.gui import setup as S
    (tmp_path / name).mkdir(parents=True)
    with pytest.raises(S.SetupError):
        S.custom_basis_answers({"basis_set": name}, tmp_path / "x.cif", "x.cif")
    (tmp_path / "mine").mkdir()
    got = S.custom_basis_answers({"basis_set": "mine/"}, tmp_path / "x.cif", "x.cif")
    assert got["basis_set"] == (tmp_path / "mine").resolve().as_posix() + "/"


# ------------------------------------------------------------------ F2-29: a bad [properties] dos_temperature_k
def test_a_bad_site_dos_temperature_is_refused_not_defaulted(tmp_path, monkeypatch):
    from mace.properties.defs import dos_analysis as DA
    site = tmp_path / "site.toml"
    monkeypatch.setenv("MACE_SITE_CONFIG", str(site))
    monkeypatch.delenv(DA.TEMPERATURE_VAR, raising=False)
    site.write_text("[properties]\ndos_temperature_k = 0\n")
    with pytest.raises(ValueError, match=r"\[properties\] dos_temperature_k must be a positive number of kelvin, "
                                         r"not 0$"):
        DA.dos_temperature_k()
    site.write_text("[properties]\ndos_temperature_k = 310\n")
    assert DA.dos_temperature_k() == 310.0
    site.unlink()                                           # no site file: B1's 298.15 K
    assert DA.dos_temperature_k() == 298.15


# ------------------------------------------------------------------ A9, A10, A20: the planner's later OPT step
@pytest.fixture
def site(monkeypatch, tmp_path):
    monkeypatch.setenv("MACE_SITE_CONFIG", "none")
    monkeypatch.setenv("MACE_FOLDER_SETTINGS", "none")
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    return tmp_path


def _cif_config(dim, basis="POB-TZVP"):
    return {"dimensionality": dim, "optimization_type": "FULLOPTG", "optimization_settings": {"type": "FULLOPTG"},
            "method": "DFT", "dft_functional": "PBE0", "use_dispersion": False, "basis_set_type": "INTERNAL",
            "basis_set": basis}


def _later_opt(site, cif, keyed, level="1"):
    """The OPT2 step of an OPT, OPT2 plan from a CIF conversion with settings ``cif`` answered ``keyed``:
    (config, transcript)."""
    from mace.workflow.planner import WorkflowPlanner
    planner = WorkflowPlanner(work_dir=str(site / f"p{len(list(site.iterdir()))}"))
    planner.auto_cif_config = cif
    planner.configure_slurm_scripts = lambda calc, n: {}
    with R.answered(dict({r"customization level \(0-3\)": level}, **keyed)) as out:
        cfgs = planner.configure_workflow_steps(["OPT", "OPT2"], True)
    return cfgs["OPT2_2"], out.getvalue()


@pytest.mark.parametrize("dim", ["SLAB", "POLYMER"])
def test_a_slab_or_polymer_plans_later_opt_is_not_asked_a_pressure(site, dim):
    """CRYSTAL23 runs EXTPRESS only in 3D ("EXTPRESS **** ONLY POSSIBLE IN 3 DIMENSIONS"): mace opt2d12 and the
    planner's first step ask the pressure for 3D structures only (d12_calc_basic.ask_target_pressure)."""
    cfg, text = _later_opt(site, _cif_config(dim), {PRESSURE_Q: "5"})
    assert "Target pressure" not in text
    assert "external_pressure" not in (cfg.get("optimization_settings") or {})
    cfg, text = _later_opt(site, _cif_config("CRYSTAL"), {PRESSURE_Q: "5"})
    assert "Target pressure (GPa, 0 = none) [0]" in text
    assert cfg["optimization_settings"]["external_pressure"] == {"pressure": 5.0}


def test_an_inherited_basis_later_opt_offers_gcp_as_opt2d12_does(site):
    """The later step keeps the plan's POB-TZVP (Keep current basis set) and moves to PBE0: CRYSTAL23 has gCP
    parameters for POB-TZVP with hybrid functionals (manual p. 155), so GCPAUTO is offered, as mace opt2d12 offers it
    on the same parent (d12_constants.gcp_refusal)."""
    from mace.codes.crystal.d12 import d12_constants as C
    assert C.gcp_refusal({"method_type": "DFT", "functional": "PBE0", "basis_set": "POB-TZVP",
                          "basis_set_type": "INTERNAL"}) is None
    _, text = _later_opt(site, _cif_config("CRYSTAL"), {r"Choose functional \(1-7\)": "5"}, level="2")
    menu = text[text.index("=== gCP CORRECTION ==="):]
    assert "2. gCP (automatic, GCPAUTO)\n" in menu and "not available" not in menu.split("Select gCP correction")[0]
    # a basis set without gCP parameters (POB-TZVP-REV2, "gCP BASIS NOT KNOWN") stays grayed with its reason
    _, text = _later_opt(site, _cif_config("CRYSTAL", "POB-TZVP-REV2"), {r"Choose functional \(1-7\)": "5"},
                         level="2")
    assert "(not available: CRYSTAL23 has no gCP parameters for POB-TZVP-REV2" in text


def test_the_later_opt_prompts_print_at_the_steps_indent(site):
    """The later step's questions print at its indent, their menus and their prompts alike."""
    _, text = _later_opt(site, _cif_config("CRYSTAL"), {r"Choose functional \(1-7\)": "5"}, level="2")
    asked = re.compile(r"\s*(Target pressure \(GPa|Keep some atoms fixed|Select dispersion form \(|"
                       r"Select gCP correction \()")
    prompts = [ln for ln in text.splitlines() if asked.match(ln)]
    assert {asked.match(ln).group(1) for ln in prompts} == {"Target pressure (GPa", "Keep some atoms fixed",
                                                            "Select dispersion form (", "Select gCP correction ("}
    assert all(ln.startswith("    ") for ln in prompts), prompts


# ------------------------------------------------------------------ nit 27: --dos-temperature reaches the variable whole
def test_dos_temperature_flag_reaches_the_variable_whole(tmp_path, monkeypatch):
    from mace.codes.crystal.properties import extractor
    # set, then removed: monkeypatch records the variable's absence and takes back the value main() writes (F456-109)
    monkeypatch.setenv("MACE_DOS_TEMPERATURE_K", "298.15")
    monkeypatch.delenv("MACE_DOS_TEMPERATURE_K")
    # --register-output-only without --register stops right after the flag is read (exit 2)
    monkeypatch.setattr(sys, "argv", ["extractor", "--output-file", str(tmp_path / "x.out"), "--dos-temperature",
                                      "1000.125", "--register-output-only"])
    with pytest.raises(SystemExit):
        extractor.main()
    import os
    assert os.environ["MACE_DOS_TEMPERATURE_K"] == "1000.125"
