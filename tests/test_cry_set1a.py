"""CRY-SET1a: decision 58's remaining CRYSTAL gaps (D58-S1, S4, F1, P1), the GUI rows for the CLI's
remaining questions, the 298.15 K property versions and the basis-library license records.

The CLI runs as a subprocess through mace_cli, answered by mace/gui/answer_driver.py (each question by a
regular expression, Enter for the rest), with an isolated site file. Enter-through decks are compared byte
for byte with the decks the same walks wrote at 50ac057f4 (tests/data/cry_set1/base/, recorded with these
walks; round 69: "default behavior in crystal23 should be identifical to their current behavior").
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

MACE_CLI = REPO_ROOT / "mace_cli"
DRIVER = REPO_ROOT / "mace" / "gui" / "answer_driver.py"
DATA = Path(__file__).parent / "data" / "cry_set1"
BASE = DATA / "base"
PARENT = Path(__file__).parent / "data" / "existing_calcs"
STRUCTURES = {
    "dia": ("tests/data/1_dia_opt_BULK_OPTGEOM_symm.cif", "1"),
    "ec": ("examples/suite/5-molecule-0d/EC/OPT/EC_opt.cif", "4"),
}
ADV_GATE = {"match": r"use these default advanced settings\?", "answer": "n"}


def _env(tmp_path, extra=None):
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "COLORTERM", "TERM")}
    env.update(MACE_SITE_CONFIG=str(tmp_path / "site.toml"), MACE_FOLDER_SETTINGS="none", NO_COLOR="1",
               MPLBACKEND="Agg", **(extra or {}))
    return env


def _drive(tmp_path, args, rules):
    """mace_cli ARGS answered by RULES (the first match wins), Enter for any other question."""
    spec = tmp_path / "rules.json"
    spec.write_text(json.dumps({"rules": rules, "known": [r"[\s\S]"]}))
    transcript = tmp_path / "transcript.json"
    run = subprocess.run([sys.executable, str(DRIVER), str(spec), str(transcript), str(MACE_CLI), *args],
                         cwd=tmp_path, env=_env(tmp_path), capture_output=True, text=True, timeout=300)
    record = json.loads(transcript.read_text()) if transcript.exists() else {}
    assert run.returncode == 0 and not record.get("error"), (record.get("error"), (run.stdout + run.stderr)[-3000:])
    return record.get("questions") or [], run.stdout + run.stderr


def _convert_advanced(tmp_path, name, rules=()):
    """mace convert's custom route with its advanced gate answered No; RULES answer the advanced questions."""
    pytest.importorskip("ase", reason="CIF parsing needs ase (absent in CI)")
    cif, dim = STRUCTURES[name]
    (tmp_path / "cif").mkdir()
    shutil.copy(REPO_ROOT / cif, tmp_path / "cif")
    gate = [{"match": r"use these default settings\?", "answer": "n", "once": True},
            {"match": r"Select system dimensionality", "answer": dim}, ADV_GATE]
    questions, log = _drive(tmp_path, ["convert", "--no-banner", "--cif_dir", "cif", "--output_dir", "out"],
                            gate + list(rules))
    decks = sorted((tmp_path / "out").glob("*.d12"))
    assert len(decks) == 1, log[-3000:]
    return decks[0].read_text(), questions, log


def _convert_batch(tmp_path, scf_settings=None):
    """mace convert --batch with an options file: options_sp.json (DEFAULT_SETTINGS at 50ac057f4, an SP)."""
    pytest.importorskip("ase", reason="CIF parsing needs ase (absent in CI)")
    opts = json.loads((DATA / "options_sp.json").read_text())
    if scf_settings is not None:
        opts["scf_settings"] = scf_settings
    (tmp_path / "cif").mkdir()
    shutil.copy(REPO_ROOT / STRUCTURES["dia"][0], tmp_path / "cif")
    (tmp_path / "opts.json").write_text(json.dumps(opts))
    run = subprocess.run([sys.executable, str(MACE_CLI), "convert", "--no-banner", "--batch", "--options-file",
                          "opts.json", "--cif_dir", "cif", "--output_dir", "out"], cwd=tmp_path, env=_env(tmp_path),
                         capture_output=True, text=True, timeout=300, stdin=subprocess.DEVNULL)
    decks = sorted((tmp_path / "out").glob("*.d12"))
    assert run.returncode == 0 and len(decks) == 1, (run.stdout + run.stderr)[-3000:]
    return decks[0].read_text()


def _opt2d12(tmp_path, rules=(), calc="SP", extra=(), modify=True, config=None):
    """mace opt2d12 on the committed B3LYP-D3 diamond OPT (tests/data/existing_calcs/dia_opt)."""
    for ext in (".out", ".d12"):
        shutil.copy(PARENT / f"dia_opt{ext}", tmp_path)
    args = ["opt2d12", "--out-file", "dia_opt.out", "--d12-file", "dia_opt.d12", "--calc-type", calc, *extra]
    if config is not None:
        (tmp_path / "cfg.json").write_text(json.dumps(config))
        args += ["--config-file", "cfg.json", "--non-interactive"]
        run = subprocess.run([sys.executable, str(MACE_CLI), *args], cwd=tmp_path, env=_env(tmp_path),
                             capture_output=True, text=True, timeout=300, stdin=subprocess.DEVNULL)
        log = run.stdout + run.stderr
        assert run.returncode == 0, log[-3000:]
    else:
        gate = [{"match": r"use these exact settings for the new calculation", "answer": "n" if modify else "y"}]
        _, log = _drive(tmp_path, args, gate + list(rules))
    new = [p for p in tmp_path.rglob("*.d12") if p.name != "dia_opt.d12"]
    assert len(new) == 1, log[-3000:]
    return new[0].read_text(), log


def _after(deck, keyword, n=1):
    lines = deck.splitlines()
    i = lines.index(keyword)
    return lines[i + 1:i + 1 + n]


def _asked(questions, pattern):
    return [q for q in questions if re.search(pattern, q.get("text", "") + q.get("prompt", ""), re.I | re.S)]


# ---------------------------------------------------------------- D58-S1: cif2d12's advanced SCF answers

# the D58 probe's answers (decision 58 coverage map, its probe: LEVSHIFT [5, 1], HISTDIIS 30, BIPOSIZE/EXCHSIZE
# 12345); before this change the deck had no LEVSHIFT/BIPOSIZE/EXCHSIZE and HISTDIIS 100
PROBE = {"method": "DIIS", "maxcycle": 800, "fmixing": 30, "ppan": True, "levshift": [5, 1], "histdiis": 30,
         "biposize": 12345, "exchsize": 12345}


def test_cif2d12_scf_answers_reach_the_deck_from_an_options_file(tmp_path):
    deck = _convert_batch(tmp_path, PROBE)
    # LEVSHIFT ISHIFT ILOCK (manual p. 118), HISTDIIS after DIIS, BIPOSIZE/EXCHSIZE (p. 100, p. 106)
    assert _after(deck, "LEVSHIFT") == ["5 1"] and _after(deck, "HISTDIIS") == ["30"]
    assert _after(deck, "BIPOSIZE") == ["12345"] and _after(deck, "EXCHSIZE") == ["12345"]


def test_cif2d12_options_file_without_scf_answers_writes_the_base_deck(tmp_path):
    assert _convert_batch(tmp_path) == (BASE / "batch_dia.d12").read_text()


def test_the_default_memory_sizes_of_a_saved_file_keep_the_small_cell_deck(tmp_path):
    """The default advanced answers (and every saved options file) hold BIPOSIZE/EXCHSIZE 110000000: a 2-atom
    cell keeps the deck with no BIPOSIZE/EXCHSIZE (the writer's rule writes them above 5 atoms only)."""
    deck = _convert_batch(tmp_path, {"method": "DIIS", "maxcycle": 800, "fmixing": 30, "ppan": True,
                                     "biposize": 110000000, "exchsize": 110000000})
    assert deck == (BASE / "batch_dia.d12").read_text()


def test_cif2d12_scf_answers_reach_the_deck_from_the_questions(tmp_path):
    deck, questions, _ = _convert_advanced(tmp_path, "dia", [
        {"match": r"Use level shifting", "answer": "y"}, {"match": r"LEVSHIFT ISHIFT ILOCK \[", "answer": "5 1"},
        {"match": r"Modify memory settings", "answer": "y"}, {"match": r"(^|\n)BIPOSIZE \[", "answer": "12345"},
        {"match": r"(^|\n)EXCHSIZE \[", "answer": "12345"}, {"match": r"Use HISTDIIS", "answer": "y"},
        {"match": r"HISTDIIS size", "answer": "30"}])
    assert _after(deck, "LEVSHIFT") == ["5 1"] and _after(deck, "HISTDIIS") == ["30"]
    assert _after(deck, "BIPOSIZE") == ["12345"] and _after(deck, "EXCHSIZE") == ["12345"]


def test_cif2d12_histdiis_no_writes_no_record(tmp_path):
    deck, _, _ = _convert_advanced(tmp_path, "dia", [{"match": r"Use HISTDIIS", "answer": "n"}])
    base = (BASE / "convert_adv_dia.d12").read_text().splitlines()
    i = base.index("HISTDIIS")
    assert deck.splitlines() == base[:i] + base[i + 2:]


@pytest.mark.parametrize("name", sorted(STRUCTURES))
def test_cif2d12_advanced_enter_through_writes_the_base_deck(tmp_path, name):
    deck, questions, _ = _convert_advanced(tmp_path, name)
    assert deck == (BASE / f"convert_adv_{name}.d12").read_text()
    assert _asked(questions, r"Direct SCF \(SCFDIR\)\? \[Y/n\]")


# ---------------------------------------------------------------- D58-S4: direct SCF off

def _without_scfdir(deck):
    """``deck`` with SCFDIR as NODIRECT: CRYSTAL23 runs direct SCF by default ("This option is activated by
    default from Crystal14. It can be deactivated by inserting the NODIRECT keyword", manual p. 123)."""
    return "\n".join("NODIRECT" if ln == "SCFDIR" else ln for ln in deck.splitlines()) + "\n"


def test_scf_direct_off_from_an_options_file(tmp_path):
    deck = _convert_batch(tmp_path, {"method": "DIIS", "maxcycle": 800, "fmixing": 30, "ppan": True,
                                     "scf_direct": False})
    assert deck == _without_scfdir((BASE / "batch_dia.d12").read_text())


def test_scf_direct_off_from_the_question(tmp_path):
    deck, _, _ = _convert_advanced(tmp_path, "dia", [{"match": r"Direct SCF \(SCFDIR\)", "answer": "n"}])
    assert deck == _without_scfdir((BASE / "convert_adv_dia.d12").read_text())


def test_scf_direct_off_on_opt2d12_from_the_question(tmp_path):
    deck, _ = _opt2d12(tmp_path, [{"match": r"Direct SCF \(SCFDIR\)", "answer": "n"}])
    assert deck == _without_scfdir((BASE / "opt2d12_modify_dia.d12").read_text())


def test_opt2d12_modify_enter_through_writes_the_base_deck(tmp_path):
    deck, _ = _opt2d12(tmp_path)
    assert deck == (BASE / "opt2d12_modify_dia.d12").read_text()


def test_scf_direct_plan_key(tmp_path):
    from mace.codes.crystal.d12 import d12_constants as C
    assert "SCFDIR" in C.SCF_MODIFICATION_KEYS
    assert C.check_scf_modifications({"SCFDIR": False}) == {"SCFDIR": False}
    with pytest.raises(ValueError, match="SCFDIR is true or false"):
        C.check_scf_modifications({"SCFDIR": "no"})
    assert C.describe_scf_modifications({"SCFDIR": False}) == "no direct SCF (NODIRECT)"
    opts = {}
    C.apply_scf_modifications(opts, {"SCFDIR": False})
    assert opts["scf_settings"] == {"scf_direct": False}
    deck, _ = _opt2d12(tmp_path, config={"scf_modifications": {"SCFDIR": False}})
    assert "NODIRECT" in deck.splitlines() and "SCFDIR" not in deck.splitlines()


def test_scf_direct_default_writes_scfdir():
    import io
    from mace.codes.crystal.d12.d12_writer import write_scf_section
    out = []
    for direct in (None, True, False):
        f = io.StringIO()
        kw = {} if direct is None else {"scf_direct": direct}
        write_scf_section(f, {"TOLINTEG": "7 7 7 7 14", "TOLDEE": 7}, (4, 4, 4), "CRYSTAL", False, 0.0, "DIIS",
                          800, 30, 2, 227, **kw)
        out.append(f.getvalue().splitlines())
    assert out[0] == out[1] and "SCFDIR" in out[0]
    assert out[2] == ["NODIRECT" if ln == "SCFDIR" else ln for ln in out[0]]


# ---------------------------------------------------------------- D58-F1: explicit values below the floors

@pytest.mark.parametrize("calc,floor,article", [("ELASTIC", 8, "an"), ("QHA", 10, "a")])
def test_explicit_toldee_below_the_module_floor_is_written(calc, floor, article):
    from mace.codes.crystal.d12 import d12_calc_elastic as E
    said = []
    # the floor (manual p. 291: "SCF energy convergence threshold is set to 10^-8"; QHA at FREQCALC's 10, p. 127)
    assert E.scf_tolerances_for({"TOLDEE": 6}, said.append, floor=floor)["TOLDEE"] == floor
    said.clear()
    got = E.scf_tolerances_for({"TOLDEE": 6}, said.append, floor=floor, explicit=True, calc_type=calc)
    assert got["TOLDEE"] == 6
    assert said and said[0].startswith(f"  Warning: SCF TOLDEE 6 as set, below the {floor} {article} {calc} deck otherwise gets")
    # an explicit value at or above the floor: as given, no warning
    said.clear()
    assert E.scf_tolerances_for({"TOLDEE": floor + 1}, said.append, floor=floor, explicit=True)["TOLDEE"] == floor + 1
    assert not said


def test_explicit_toldee_below_the_phonopy_floor_is_written():
    from mace.codes.crystal.d12 import d12_calc_phonopy as P
    said = []
    assert P.toldee_floor({"TOLDEE": 7}, said.append)["TOLDEE"] == 10
    said.clear()
    assert P.toldee_floor({"TOLDEE": 7}, said.append, explicit=True)["TOLDEE"] == 7
    assert said[0].startswith("  Warning: SCF TOLDEE 7 as set, below the 10 a PHONOPY deck otherwise gets")


def test_plan_toldee_on_a_module_step_is_written_as_given(tmp_path):
    """A step's tolerance_modifications TOLDEE below the ELASTIC floor of 8 is written, with the warning."""
    deck, log = _opt2d12(tmp_path, calc="ELASTIC", config={"tolerance_modifications": {"custom_tolerances":
                                                                                      {"TOLDEE": 7}}})
    assert _after(deck, "TOLDEE") == ["7"]
    assert "Warning: SCF TOLDEE 7 as set, below the 8 an ELASTIC deck otherwise gets" in log


def test_module_step_without_toldee_keeps_the_floor(tmp_path):
    deck, log = _opt2d12(tmp_path, calc="ELASTIC", config={})
    assert _after(deck, "TOLDEE") == ["8"] and "Warning: SCF TOLDEE" not in log


def test_typed_maxcycle_below_the_freq_floor_is_written(tmp_path):
    """opt2d12 FREQ: the parent's SCF MAXCYCLE is raised to at least 200 (TIGHT_SCF_MIN_MAXCYCLE); a typed
    MAXCYCLE is written as given, with the warning a plan's MAXCYCLE gets."""
    deck, log = _opt2d12(tmp_path, [{"match": r"(^|\n)MAXCYCLE \[", "answer": "150"}], calc="FREQ")
    lines = deck.splitlines()
    i = max(k for k, ln in enumerate(lines) if ln == "MAXCYCLE")      # the SCF block's (FREQCALC has none)
    assert lines[i + 1] == "150"
    assert "Warning: SCF MAXCYCLE 150 as set, below the 200 a FREQ deck otherwise gets" in log


def test_typed_tolerance_flags(monkeypatch):
    """The TUI answer that differs from the one offered is explicit; Enter is not."""
    from mace.codes.crystal.d12 import d12_interactive as I
    from mace.codes.crystal.d12 import menu_nav

    def run(answers):
        def fake(prompt=""):
            for k, v in answers.items():
                if k in prompt:
                    return v
            return ""
        monkeypatch.setattr("builtins.input", fake)
        monkeypatch.setattr(menu_nav, "_REAL_INPUT", fake)
        return I.configure_advanced_electronic_settings(
            {"spin_polarized": False, "dimensionality": "CRYSTAL",
             "scf_settings": {"method": "DIIS", "maxcycle": 100, "fmixing": 30}}, force_configure=True)
    assert "scf_maxcycle_explicit" not in run({})
    assert run({"MAXCYCLE [": "150"})["scf_maxcycle_explicit"] is True
    assert "scf_direct" not in run({})["scf_settings"]
    assert run({"Direct SCF": "n"})["scf_settings"]["scf_direct"] is False


# ---------------------------------------------------------------- the GUI rows for the CLI's own questions (D58-UI1)
# GUI Setup in process (mace/gui/setup.py run_setup, as POST /api/setup/run), on the demo set (examples/gui), the
# committed diamond OPT (tests/data/existing_calcs) and the example suite's hBN, polyacetylene and EC.

def _stage(d):
    for sub in ("structures", "outputs"):
        shutil.copytree(REPO_ROOT / "examples" / "gui" / sub, d / sub)
    for f in ("dia_opt.out", "dia_opt.d12"):
        shutil.copy(PARENT / f, d / "outputs")
    (d / "outputs" / "Si_sp.f9").write_text("placeholder\n")         # opt2d3 needs a wavefunction beside the output
    (d / "suite").mkdir()
    for cif in ("examples/suite/3-slab-2d/hBN/structure/hBN.cif",
                "examples/suite/4-polymer-1d/polyacetylene/structure/polyacetylene.cif",
                "examples/suite/5-molecule-0d/EC/OPT/EC_opt.cif"):
        shutil.copy(REPO_ROOT / cif, d / "suite")


def _setup(tmp_path, mode, calc, src, answers=None):
    from mace.gui import setup as S
    d = tmp_path / "src"
    if not d.exists():
        _stage(d)
    store = {}
    get = lambda k: store.get(json.dumps(k, default=str))                     # noqa: E731
    put = lambda k, v, n: store.__setitem__(json.dumps(k, default=str), v)    # noqa: E731
    body = {"answers": answers or {}, "patches": {}, "preview": True, "json_text": None}
    r = S.run_setup(S.Request(body), mode, calc, tmp_path / f"w-{mode}-{calc}", d / src, src,
                    S.source_key(mode, d / src), get, put, None, schema_info=S.schema())
    return r, {f["id"]: f for f in r["form"]}


# Enter-through: the decks GUI Setup wrote at 50ac057f4 with the same answers (3D, 2D, 1D and 0D; cif2d12, opt2d12, opt2d3)
GUI_ENTER = {
    "gui_cif2d12_dia_opt": ("cif2d12", "OPT", "structures/diamond.cif", {}),
    "gui_cif2d12_dia_freq": ("cif2d12", "FREQ", "structures/diamond.cif", {}),
    "gui_cif2d12_hbn_opt": ("cif2d12", "OPT", "suite/hBN.cif", {"dimensionality": "SLAB", "symmetry": "P1"}),
    "gui_cif2d12_pa_opt": ("cif2d12", "OPT", "suite/polyacetylene.cif", {"dimensionality": "POLYMER"}),
    "gui_cif2d12_ec_opt": ("cif2d12", "OPT", "suite/EC_opt.cif", {"dimensionality": "MOLECULE"}),
    "gui_opt2d12_dia_sp": ("opt2d12", "SP", "outputs/dia_opt.out", {}),
    "gui_opt2d12_dia_freq": ("opt2d12", "FREQ", "outputs/dia_opt.out", {}),
    "gui_opt2d12_si_sp": ("opt2d12", "SP", "outputs/Si_sp.out", {}),
    # Si_sp has no trustworthy E_F: TRANSPORT asks for absolute energies (setup.AbsoluteMuField)
    "gui_opt2d3_si_transport": ("opt2d3", "TRANSPORT", "outputs/Si_sp.out", {"transport_mu_min": "-6",
                                                                             "transport_mu_max": "-4"}),
    "gui_opt2d3_si_charge": ("opt2d3", "CHARGE", "outputs/Si_sp.out", {}),
    "gui_opt2d3_si_potential": ("opt2d3", "POTENTIAL", "outputs/Si_sp.out", {}),
}


# the follow-ups of a parent deck without PPAN (examples/gui/outputs/Si_sp.d12)
PPAN_FROM_PARENT = ("gui_opt2d12_si_sp",)


@pytest.mark.parametrize("name", sorted(GUI_ENTER))
def test_gui_enter_through_writes_the_base_deck(tmp_path, name):
    mode, calc, src, answers = GUI_ENTER[name]
    if mode == "cif2d12":
        pytest.importorskip("ase")
    r, _ = _setup(tmp_path, mode, calc, src, answers)
    want = (BASE / f"{name}.txt").read_text()
    if name in PPAN_FROM_PARENT:
        # the base's deck without its PPAN line: the parent has no PPAN, and a follow-up now keeps the parent's (pin
        # FIX-P1-ppan-follows-parent); with PPAN put back before the final END it is the base's byte for byte
        deck = r["deck"]
        assert "PPAN" not in deck.split() and "PPAN" in want.split()
        end = deck.rstrip("\n").rfind("\nEND") + 1
        assert deck[:end] + "PPAN\n" + deck[end:] == want
        return
    assert r["deck"] == want


# (mode, calc, source, answers, the row, its value after the run, the deck lines that change: (keyword, lines after))
ROW_CASES = {
    "histdiis": ("cif2d12", "SP", "structures/diamond.cif", {"histdiis": False}, "histdiis", "No", ("HISTDIIS", None)),
    "histdiis_size": ("cif2d12", "SP", "structures/diamond.cif", {"histdiis_size": "30"}, "histdiis_size", "30",
                      ("HISTDIIS", ["30"])),
    "biposize": ("cif2d12", "SP", "structures/diamond.cif", {"memory_sizes": True, "biposize": "12345",
                                                             "exchsize": "23456"}, "biposize", "12345",
                 ("BIPOSIZE", ["12345", "EXCHSIZE", "23456"])),
    "scf_direct": ("cif2d12", "SP", "structures/diamond.cif", {"scf_direct": False}, "scf_direct", "No",
                   ("NODIRECT", [])),
    "toldee_custom": ("cif2d12", "SP", "structures/diamond.cif", {"tolerance": "Custom", "toldee_custom": "9"},
                      "toldee_custom", "9", ("TOLDEE", ["9"])),
    "opt_maxcycle": ("cif2d12", "OPT", "structures/diamond.cif", {"opt_convergence": "Custom", "opt_maxcycle": "150"},
                     "opt_maxcycle", "150", ("MAXCYCLE", ["150"])),
    "maxtradius": ("cif2d12", "OPT", "structures/diamond.cif", {"maxtradius_set": True, "maxtradius": "0.3"},
                   "maxtradius", "0.3", ("MAXTRADIUS", ["0.3"])),
    "o2_scf_direct": ("opt2d12", "SP", "outputs/dia_opt.out", {"scf_direct": False}, "scf_direct", "No",
                      ("NODIRECT", [])),
    "o2_histdiis_size": ("opt2d12", "SP", "outputs/dia_opt.out", {"histdiis_size": "40"}, "histdiis_size", "40",
                         ("HISTDIIS", ["40"])),
    # RELAXTIM in fs (manual: TRANSPORT's RELAXTIM); written only when it is not the CLI's 10 fs
    "transport_tau": ("opt2d3", "TRANSPORT", "outputs/Si_sp.out", {"transport_mu_min": "-6", "transport_mu_max": "-4",
                                                                  "transport_tau": "20"}, "transport_tau", "20",
                      ("RELAXTIM", ["20.0"])),
    "grid_points": ("opt2d3", "CHARGE", "outputs/Si_sp.out", {"grid_points": "50"}, "grid_points", "50", ("ECH3", ["50"])),
    "bipolar_tolerance": ("opt2d3", "POTENTIAL", "outputs/Si_sp.out", {"bipolar_tolerance": "6"}, "bipolar_tolerance",
                          "6", ("POT3", ["100", "6"])),
}


@pytest.mark.parametrize("case", sorted(ROW_CASES))
def test_new_rows_answer_their_cli_question(tmp_path, case):
    mode, calc, src, answers, rid, shown, (keyword, after) = ROW_CASES[case]
    if mode == "cif2d12":
        pytest.importorskip("ase")
    r, form = _setup(tmp_path, mode, calc, src, answers)
    row = form[rid]
    assert row["value"] == shown and row["changed"] and row["how"] == "cli"
    lines = r["deck"].splitlines()
    if after is None:
        assert keyword not in lines
    else:
        assert _after(r["deck"], keyword, len(after)) == after


def test_cli_rows_are_fields_with_their_tier():
    from mace.gui import setup as S
    panel = (REPO_ROOT / "mace" / "gui" / "static" / "js" / "setup" / "panel.js").read_text()
    block = panel[panel.index("const CRYSTAL_ADVANCED"):panel.index("]);", panel.index("const CRYSTAL_ADVANCED"))]
    advanced = set(re.findall(r'"([a-z0-9_]+)"', block))
    for rid, label, sec, kind, match, modes, calcs, gates, tier, source, hint in S.CLI_ROWS:
        f = S.FIELD[rid]
        assert (f.label, f.section, f.kind, f.modes, f.match) == (label, sec, kind, modes, match)
        assert (rid in advanced) == (tier == "adv"), rid
        assert kind in ("menu", "yesno", "value") and tier in ("adv", "basic")
        # the CLI's own question, its pattern known (answered with Enter unless the row is set)
        for m in modes:
            assert match in S.known_questions(m)
    assert "scf_direct" in advanced and S.FIELD["scf_direct"].keys == ("scf_settings.scf_direct",)


def test_the_survey_shows_the_new_rows_with_their_defaults(tmp_path):
    pytest.importorskip("ase")
    _, form = _setup(tmp_path, "cif2d12", "SP", "structures/diamond.cif")
    # the defaults the CLI's questions offer (d12_interactive: HISTDIIS 100, memory settings No, direct SCF Yes)
    assert (form["histdiis"]["default"], form["histdiis_size"]["default"], form["memory_sizes"]["default"],
            form["scf_direct"]["default"]) == ("Yes", "100", "No", "Yes")
    assert form["atom_writing"]["section"] == "Structure" and "biposize" not in form   # asked after a Yes only
    assert not [f for f in form.values() if f["section"] == "Other questions"]


def test_charge_plus_potential_keeps_its_per_block_rows(tmp_path):
    """CHARGE+POTENTIAL asks the grid and the tolerances once per block: those stay its per-block rows."""
    _, form = _setup(tmp_path, "opt2d3", "CHARGE+POTENTIAL", "outputs/Si_sp.out")
    assert "grid_points" not in form
    assert any(k.startswith("q:") and "#" in k for k in form)


# ---------------------------------------------------------------- 298.15 K versions (round 20 pattern, B1) and D58-P1
DOSS_RUN = "examples/suite/2-dense-3d/diamond/DOSS/diamond_doss.out.xz"
QHA_OUT = Path(__file__).parent / "data" / "hpcc_116" / "mechanics" / "dia_qha_full.out"
K_B = 8.617333262e-5                       # eV/K, CODATA 2018


def test_the_carrier_and_edge_versions_are_2_and_offer_re_extraction():
    from mace.gui.properties_routes import _derived_summary
    from mace.properties import registry as R
    R.load()
    by = {p.name: p for p in R.properties()}
    assert by["carrier_concentration"].version == "2" and by["band_edge_character"].version == "2"
    assert by["mean_square_displacement"].version == "2" and by["mechanics_derived"].version == "2"
    # a run extracted by 1.1.6 stored version 1: it is offered for re-extraction (and so gets the _298k keys)
    rows, missing = _derived_summary({"derived": {"carrier_concentration": {"status": "stored", "version": "1"}}},
                                     "DOSS")
    row = next(r for r in rows if r["name"] == "carrier_concentration")
    assert row["status"] == "stored (older version)" and "carrier_concentration" in missing


def test_qha_298k_by_linear_interpolation():
    """The committed diamond QHA (4 volumes) has its thermodynamics at 250 K and 300 K: the 298.15 K values are
    y(250) + (298.15 - 250) / (300 - 250) (y(300) - y(250)), w = 0.963. CRYSTAL's mode Gruneisen table prints
    0.919 at 290 K and 300 K (dia_qha_full.out, THERMAL PROPERTIES FROM GRUNEISEN PARAMETERS), so 0.919."""
    from mace.elastic import analysis as A, properties as P
    data = A.analyze(QHA_OUT.read_text())
    th = data["qha"]["thermo"]
    i250, i300 = th["temperature_k"].index(250.0), th["temperature_k"].index(300.0)
    w = (298.15 - 250.0) / (300.0 - 250.0)
    props = P.all_properties(data)
    # (this run's thermodynamic Gruneisen parameter is not defined at either temperature: no _300k, no _298k key)
    assert "qha_gamma_thermodynamic_300k" not in props and "qha_gamma_thermodynamic_298k" not in props
    for key, arr in (("qha_entropy", "entropy_j_mol_k"), ("qha_cv", "cv_j_mol_k"), ("qha_cp", "cp_j_mol_k")):
        y0, y1 = th[arr][i250], th[arr][i300]
        assert props[f"{key}_298k"]["value"] == pytest.approx(y0 + w * (y1 - y0), rel=1e-12), key
        assert props[f"{key}_300k"]["value"] == y1                     # the 300 K keys keep the 300 K row
    assert props["qha_gamma_mode_298k"]["value"] == pytest.approx(0.919) and props["qha_gamma_mode_300k"]["value"] == 0.919
    assert props["qha_298k_interpolation"]["value"] == ("thermo: linear between 250 K and 300 K; mode Grueneisen: "
                                                        "linear between 290 K and 300 K")
    # the default TEMPERAT grid (50 points over 10-300 K): 294.08 K and 300 K bracket 298.15 K
    grid = [10 + k * 290 / 49 for k in range(50)]
    (a, b, wt), why = P.bracket_298k(grid)
    assert (round(grid[a], 2), grid[b], why) == (294.08, 300.0, None) and wt == pytest.approx((298.15 - grid[a]) / (300 - grid[a]))
    assert P.bracket_298k([10.0, 100.0])[1] == "the temperatures (10-100 K) do not bracket 298.15 K"


def test_qha_298k_keys_are_registered_before_their_300k_twins():
    from mace.properties.defs import mechanics as M
    names = [s[0] for s in M.SPEC]
    for k in ("qha_entropy", "qha_cv", "qha_cp", "qha_gamma_thermodynamic", "qha_gamma_mode"):
        assert names.index(f"{k}_298k") < names.index(f"{k}_300k")
    got, _ = M.values(QHA_OUT.read_text())
    assert {k for k in got if k.endswith("_298k")} == {"qha_entropy_298k", "qha_cv_298k", "qha_cp_298k",
                                                     "qha_gamma_mode_298k"}


def test_msd_at_298k_by_hand():
    """One mode, one atom: <u²> = (1/2) coth(h c ν / 2 k_B T) |x|² with m |x|² ω = ħ (atomic units), so the
    298.15 K and 300 K values follow from the coth factor alone. ν = 100 cm⁻¹: h c ν / k_B = 143.877 K (c2 =
    1.438777 cm K, CODATA 2018), coth(143.877/596.3) = 4.1945 and coth(143.877/600) = 4.2195."""
    from mace.properties.defs import vibrations as V
    m = 1.0
    w = 100.0 * V.HARTREE_PER_CM
    x = math_sqrt(1.0 / (m * V.AMU_ME * w))
    r = V.msd([{"mode": 1, "freq": 100.0}], {1: [x, 0.0, 0.0]}, [m], temperatures=(0.0, 298.15, 300.0))
    u0 = r["u2_A2"][0.0][0]
    c2 = 1.438776877                                   # second radiation constant, cm K
    for T in (298.15, 300.0):
        coth = 1.0 / __import__("math").tanh(c2 * 100.0 / (2 * T))
        assert r["u2_A2"][T][0] == pytest.approx(u0 * coth, rel=1e-6)
    assert r["u2_A2"][0.0][0] < r["u2_A2"][298.15][0] < r["u2_A2"][300.0][0]


def math_sqrt(v):
    import math
    return math.sqrt(v)


def test_msd_298k_outputs_come_first():
    from mace.properties import registry as R
    R.load()
    outs = [o.name for p in R.properties() if p.name == "mean_square_displacement" for o in p.outputs]
    assert outs[:4] == ["msd_mean_298k_ang2", "msd_max_298k_ang2", "msd_mean_300k_ang2", "msd_max_300k_ang2"]


# D58-P1: the DOS carrier temperature, a setting (decision 58), default 298.15 K (B1)
def test_dos_temperature_resolver(monkeypatch):
    from mace.properties.defs import dos_analysis as D
    from mace.submission import site
    monkeypatch.delenv(D.TEMPERATURE_VAR, raising=False)
    monkeypatch.setattr(site, "load", lambda *a, **k: type("S", (), {})())
    assert D.dos_temperature_k() == 298.15 and D.custom_temperature() is None
    # the site file's [properties] dos_temperature_k, below the variable (built with the site file's table)
    monkeypatch.setattr(site, "load", lambda *a, **k: type("S", (), {"dos_temperature_k": 320.0})())
    assert D.dos_temperature_k() == 320.0
    monkeypatch.setenv(D.TEMPERATURE_VAR, "350")
    assert D.dos_temperature_k() == 350.0 and D.custom_temperature() == 350.0
    for t in ("298.15", "300"):
        monkeypatch.setenv(D.TEMPERATURE_VAR, t)
        assert D.custom_temperature() is None
    for bad in ("-5", "warm", "0", "nan"):
        monkeypatch.setenv(D.TEMPERATURE_VAR, bad)
        with pytest.raises(ValueError, match=f"MACE_DOS_TEMPERATURE_K must be a positive number of kelvin, not {bad}"):
            D.dos_temperature_k()


def test_dos_temperature_from_a_site_file(tmp_path, monkeypatch):
    from mace.properties.defs import dos_analysis as D
    site_file = tmp_path / "site.toml"
    site_file.write_text("[properties]\ndos_temperature_k = 320\n")
    monkeypatch.delenv(D.TEMPERATURE_VAR, raising=False)
    monkeypatch.setenv("MACE_SITE_CONFIG", str(site_file))
    assert D.dos_temperature_k() == 320.0


def _carriers(tmp_path, monkeypatch, value):
    import listed_fix_w12_dos as A
    from mace.properties.defs import dos_analysis as D
    if value is None:
        monkeypatch.delenv(D.TEMPERATURE_VAR, raising=False)
    else:
        monkeypatch.setenv(D.TEMPERATURE_VAR, value)
    monkeypatch.setenv("MACE_SITE_CONFIG", str(tmp_path / "site.toml"))
    d = tmp_path / f"run-{value}"
    d.mkdir()
    return A.extract(DOSS_RUN, d), d


def test_dos_temperature_setting_default_writes_nothing_new(tmp_path, monkeypatch):
    base, _ = _carriers(tmp_path, monkeypatch, None)
    assert not [k for k in base if k.endswith("_custom") or "_custom_" in k or k == "carrier_temperature_k"]
    for t in ("298.15", "300"):
        got, _ = _carriers(tmp_path, monkeypatch, t)
        assert {k: v for k, v in got.items() if "carrier" in k} == {k: v for k, v in base.items() if "carrier" in k}


def test_dos_temperature_setting_350k_by_hand(tmp_path, monkeypatch):
    """MACE_DOS_TEMPERATURE_K=350: carrier_*_custom at 350 K beside the unchanged _298k/_300k keys. By hand, on the
    DOSS.DAT grid with the gap emptied: n = ∫_CB g f and p = ∫_VB g (1 - f) at the stored intrinsic level are equal
    (the trapezoid rule, as for the 298.15 K keys in tests/test_fix_w12_dos.py)."""
    import listed_fix_w12_dos as A
    import numpy as np
    from test_fix_w12_dos import _doss_by_hand
    base, _ = _carriers(tmp_path, monkeypatch, None)
    got, d = _carriers(tmp_path, monkeypatch, "350")
    assert got["carrier_temperature_k"] == 350.0
    c = got["carrier_concentration_custom"]
    assert c["temperature_k"] == 350.0
    for k in ("carrier_concentration_298k", "carrier_concentration_300k", "intrinsic_fermi_level_298k_ev"):
        assert got[k] == base[k]
    E, g = _doss_by_hand(A.stage(A.REPO_ROOT / DOSS_RUN.replace(".out.xz", ".DOSS.DAT.xz"), tmp_path))
    vbm, cbm, size = c["vbm_ev"], c["cbm_ev"], c["cell_size"]
    g[(E > vbm) & (E < cbm)] = 0.0
    kT, mu = K_B * 350.0, got["intrinsic_fermi_level_custom_ev"]
    cb, vb = E >= cbm, E <= vbm
    trapz = getattr(np, "trapezoid", None) or np.trapz
    with np.errstate(over="ignore"):
        n = trapz(g[cb] / (1 + np.exp((E[cb] - mu) / kT)), E[cb]) / size
        p = trapz(g[vb] / (1 + np.exp((mu - E[vb]) / kT)), E[vb]) / size
    assert n == pytest.approx(p, rel=1e-4)
    assert got["intrinsic_carrier_concentration_custom_cm3"] == pytest.approx(math_sqrt(n * p), rel=1e-3)
    # wider than at 298.15 K: n_i rises with T (E_g / 2kT > 30)
    assert got["intrinsic_carrier_concentration_custom_cm3"] > base["intrinsic_carrier_concentration_300k_cm3"]


def test_dos_temperature_bad_value_is_refused(tmp_path, monkeypatch):
    got, _ = _carriers(tmp_path, monkeypatch, "warm")
    assert "carrier_concentration_custom" not in got and "carrier_concentration_298k" in got


def test_dos_temperature_through_mace_analyze(tmp_path):
    """mace analyze --extract-properties (a subprocess) reads the same variable: the database rows."""
    import sqlite3
    import listed_fix_w12_dos as A
    out = A.stage(A.REPO_ROOT / DOSS_RUN, tmp_path)
    db = tmp_path / "materials.db"
    run = subprocess.run([sys.executable, str(MACE_CLI), "analyze", "--extract-properties", "--output-file", out.name,
                          "--db-path", str(db), "--register", "--register-output-only"], cwd=tmp_path,
                         env=_env(tmp_path, {"MACE_DOS_TEMPERATURE_K": "350"}), capture_output=True, text=True,
                         timeout=600, stdin=subprocess.DEVNULL)
    assert run.returncode == 0, (run.stdout + run.stderr)[-3000:]
    with sqlite3.connect(db) as con:
        rows = dict(con.execute("SELECT property_name, property_value FROM properties WHERE property_name IN "
                                "('carrier_temperature_k', 'intrinsic_fermi_level_custom_ev', "
                                "'intrinsic_fermi_level_298k_ev')").fetchall())
    assert rows["carrier_temperature_k"] == 350.0 and "intrinsic_fermi_level_custom_ev" in rows
    assert "intrinsic_fermi_level_298k_ev" in rows


# ---------------------------------------------------------------- the basis libraries' license records (round 80)
# Crossref's license URLs for the version of record (api.crossref.org/works/<doi>, read 2026-11-11)
ARTICLE_LICENSES = {"pob-rev2-6th-2021": ("10.1002/jcc.26521", "http://creativecommons.org/licenses/by/4.0/"),
                    "pob-rev2-5th-2022": ("10.1002/jcc.26839", "http://creativecommons.org/licenses/by-nc-nd/4.0/"),
                    "pob-rev2-soc": ("10.1002/jcc.26839", "http://creativecommons.org/licenses/by-nc-nd/4.0/"),
                    "pob-rev2-ln-2023": ("10.1002/jcc.27097", "http://creativecommons.org/licenses/by-nc/4.0/")}
COMPONENTS = ["crystal-basis:pob-rev2-2019", "crystal-basis:pob-2018", "crystal-basis:pob-rev2-6th-2021",
              "crystal-basis:pob-rev2-5th-2022", "crystal-basis:pob-rev2-soc", "crystal-basis:pob-rev2-ln-2023",
              "crystal-basis:erd-2017", "crystal-basis:stuttgart-legacy", "crystal-ecp:stuttgart-cologne"]


def test_basis_licenses():
    import mace.codes
    from mace.codes import base
    from mace.codes.crystal.d12 import basis_library as B
    recs = mace.codes.get("crystal").model.licenses()
    assert [r.component for r in recs] == COMPONENTS
    lib_dois = {d for fam in tuple(B.FAMILIES) + tuple(B.DATA_ONLY_FAMILIES) for k in B.load_family(fam).keys()
                for f, d in B.load_family(fam).provenance(k) if f == "doi"}
    for r in recs:
        assert isinstance(r, base.LicenseRecord) and r.commercial is True and r.source in base.LICENSE_SOURCES
        assert r.license == "no terms stated" and r.statement.startswith("no terms stated; citation shown")
        assert r.citation and r.source == "bundled"
        part = r.component.split(":", 1)[1]
        if part in ARTICLE_LICENSES:
            doi, url = ARTICLE_LICENSES[part]
            assert f"the article (doi:{doi}) is published under {url}" in r.statement
            assert "no source states that it covers the basis-set data" in r.statement
        else:
            assert "creativecommons" not in r.statement
        # every citation's DOI is one of the libraries' own (one code path: the .lib metadata)
        for c in r.citation:
            for d in re.findall(r"doi:(\S+)", c):
                assert d in lib_dois


def test_model_choice_default_stays_commercial_safe():
    import mace.codes
    m = mace.codes.get("crystal").model
    assert all(r.commercial is True for r in m.licenses())
    assert m.choices(None, None)                       # the internal sets, unchanged


def test_legacy_records_dropped_and_labeled():
    """Tl (281) and 231.SDF are gone (Marcus, 2026-11-11, "Q3 recc"); every other record's bytes equal the pins
    (sha256, tests/data/basis_library_pins.json, taken before the libraries were built); each record names its
    source (the 2026-11-11 audit) and doublezeta Si its Basis Set Exchange match."""
    import hashlib
    from mace.codes.crystal.d12 import basis_library as B
    pins = json.loads((Path(__file__).parent / "data" / "basis_library_pins.json").read_text())["files"]
    lib = B.load_family("stuttgart")
    assert len(lib.keys()) == 117 and "281" not in lib and "231.SDF" not in lib
    assert {k: hashlib.sha256(lib.record_bytes(k)).hexdigest() for k in lib.keys()} == pins["stuttgart"]
    assert not [k for k in lib.keys() if "unverified" in json.dumps(lib.provenance(k))]
    assert dict(lib.provenance("16"))["source"] == "S_86-3111G**_bredow_2004"
    assert dict(lib.provenance("289"))["source"] == "Stuttgart/Cologne ECP60MWB"
    dz = B.load_family("full.basis.doublezeta")
    assert dict(dz.provenance("14"))["source"] == "pob-DZVP-rev2"
    prov = (REPO_ROOT / "mace" / "codes" / "crystal" / "d12" / "basis_sets" / "PROVENANCE.md").read_text()
    sop = prov[prov.index("## sopseud"):]
    assert sop.count("| Stuttgart/Cologne ECP") == 81
