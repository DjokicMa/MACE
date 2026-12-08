"""P6-E: CRYSTAL defaults per Marcus's rulings.

1. Meta-GGA decks write no grid keyword unless the user chose one (third round B15, "change it to
   the preferred default in crystal"): CRYSTAL23 then raises the grid itself (XXXLGRID, HUGEGRID for
   SCAN-based functionals; manual pp. 96, 146). Before, every new meta-GGA deck carried MACE's XLGRID,
   which keeps CRYSTAL at the smaller grid. A follow-up deck keeps its parent's grid; a functional
   changed to a meta-GGA without a grid of its own gets CRYSTAL's grid for it.
2. Every CRYSTAL optimization prompt, menu line and summary names what is optimized (ruling 9).
3. A Loose convergence level (fourth round B2 "b"; values: fifteenth round Q2).

The decks are written by the real writers (cif2d12's create_d12_file, opt2d12 through ``mace_cli``).
"""
import builtins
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

from mace.codes.crystal.d12 import d12_constants as C
from conftest import REPO_ROOT

MACE_CLI = REPO_ROOT / "mace_cli"
DATA = Path(__file__).parent / "data"
SI = REPO_ROOT / "tests" / "fixtures" / "phonopy_crystal" / "Si"
MGGA = list(C.FUNCTIONAL_CATEGORIES["MGGA"]["functionals"])
GRIDS = ("OLDGRID", "LGRID", "XLGRID", "XXLGRID", "XXXLGRID", "HUGEGRID")


def _env():
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "COLORTERM", "TERM", "NO_COLOR")}
    env["MPLBACKEND"] = "Agg"
    return env


def grid_lines(deck):
    """The grid keywords inside the deck's DFT block."""
    lines = [x.strip() for x in deck.splitlines()]
    if "DFT" not in lines:
        return []
    out = []
    for line in lines[lines.index("DFT") + 1:]:
        if line in ("END", "ENDDFT"):
            break
        if line in GRIDS:
            out.append(line)
    return out


def _quiet_input(monkeypatch, replies=()):
    replies = iter(replies)
    prompts = []

    def fake(prompt=""):
        prompts.append(prompt)
        return next(replies, "")

    monkeypatch.setattr(builtins, "input", fake)
    from mace.codes.crystal.d12 import menu_nav
    monkeypatch.setattr(menu_nav, "_REAL_INPUT", fake)
    return prompts


# ------------------------------------------------------------------ 1. the meta-GGA grid

@pytest.mark.parametrize("name", MGGA + [f + "-D3" for f in MGGA if f in C.D3_FUNCTIONALS])
def test_meta_gga_default_grid_is_crystals_own(name):
    assert C.is_meta_gga(name) and C.is_meta_gga(name.lower())
    assert C.default_grid_for(name) == "DEFAULT"


@pytest.mark.parametrize("name", ["HSE06", "HSE06-D3", "B3LYP", "PBE", "PBE0", "HSESOL3C", "PBEH3C", ""])
def test_other_functionals_keep_xlgrid(name):
    assert not C.is_meta_gga(name)
    assert C.default_grid_for(name) == "XLGRID"


def test_cif2d12_grid_menu_defaults_to_crystals_grid_for_a_meta_gga(monkeypatch, capsys):
    _quiet_input(monkeypatch)
    assert C.configure_dft_grid("SCAN") == "DEFAULT"
    out = capsys.readouterr().out
    labeled = [l for l in out.splitlines() if "(default)" in l]
    assert len(labeled) == 1 and labeled[0].startswith("2: DEFAULT - CRYSTAL23's own grid"), labeled
    assert C.configure_dft_grid("PBE0") == "XLGRID"
    # HSEsol-3c: XLGRID by default, a grid the user picks is written as chosen (D58-G1, P6-D2)
    assert C.configure_dft_grid("HSESOL3C") == "XLGRID"
    assert C.configure_dft_grid("HSE3C") is None


def _cif2d12():
    pytest.importorskip("ase", reason="NewCifToD12 reads CIFs with ase")
    from mace.codes.crystal.d12 import NewCifToD12
    return NewCifToD12


def cif2d12_deck(tmp_path, functional, dispersion=False, grid="default", **extra):
    """A cif2d12 deck of diamond for ``functional``; grid "default" is what nobody chose."""
    writer = _cif2d12()
    cif = writer.parse_cif(str(DATA / "1_dia_opt_BULK_OPTGEOM_symm.cif"))
    opts = dict(dimensionality="CRYSTAL", calculation_type="SP", basis_set_type="INTERNAL",
                basis_set="POB-TZVP-REV2", method="DFT", dft_functional=functional,
                use_dispersion=dispersion, is_spin_polarized=True,
                tolerances=dict(C.DEFAULT_TOLERANCES), scf_method="DIIS", symmetry_handling="CIF",
                write_only_unique=True,
                dft_grid=C.default_grid_for(functional) if grid == "default" else grid)
    opts.update(extra)
    tmp_path.mkdir(parents=True, exist_ok=True)
    deck = tmp_path / f"{functional}{'-D3' if dispersion else ''}.d12"
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        assert writer.create_d12_file(dict(cif), str(deck), opts, interactive=False)
    return deck.read_text()


@pytest.mark.parametrize("functional,d3", [("SCAN", False), ("r2SCAN", False), ("M06L", False),
                                           ("MN15", False), ("M06", True), ("SCAN0", False)])
def test_a_new_meta_gga_deck_has_no_grid_line(tmp_path, functional, d3):
    assert grid_lines(cif2d12_deck(tmp_path, functional, d3)) == []
    # a grid the user chose is still written
    assert grid_lines(cif2d12_deck(tmp_path, functional, d3, grid="XLGRID")) == ["XLGRID"]


@pytest.mark.parametrize("functional,d3", [("HSE06", True), ("B3LYP", True), ("PBE", False)])
def test_other_decks_keep_xlgrid(tmp_path, functional, d3):
    default = cif2d12_deck(tmp_path / "a", functional, d3)
    assert grid_lines(default) == ["XLGRID"]
    assert default == cif2d12_deck(tmp_path / "b", functional, d3, grid="XLGRID")


PLANNER_FIRST_STEP = r"""
import json, sys, tempfile
sys.path.insert(0, sys.argv[1])
from mace.workflow.planner import WorkflowPlanner
cfg = WorkflowPlanner(work_dir=tempfile.mkdtemp()).get_advanced_customization("OPT")
print("RESULT=" + json.dumps(cfg))
"""


def planner_first_step(stdin):
    r = subprocess.run([sys.executable, "-c", PLANNER_FIRST_STEP, str(REPO_ROOT)], input=stdin,
                       capture_output=True, text=True, timeout=120, env=_env())
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    return json.loads(r.stdout.split("RESULT=")[-1].splitlines()[0]), r.stdout


def test_planner_first_step_with_scan_writes_no_grid(tmp_path):
    # DFT, meta-GGA, SCAN, POB-TZVP-REV2, spin yes, FULLOPTG (mace convert's method menus, WF-METHOD)
    cfg, out = planner_first_step("2\n3\n1\n1\nyes\n1\n" + "\n" * 5)
    assert cfg["dft_functional"] == "SCAN" and cfg["dft_grid"] == "DEFAULT"
    from mace.codes.crystal.d12.d12_config import config_to_cif_options
    opts = config_to_cif_options(dict(cfg))
    assert opts["dft_grid"] == "DEFAULT"
    deck = cif2d12_deck(tmp_path, "SCAN", grid="DEFAULT")
    assert grid_lines(deck) == []
    # the first step's summary names what is optimized (ruling 9)
    assert "Optimization: FULLOPTG - cell and atoms" in out


def test_planner_first_step_with_hse06_keeps_xlgrid():
    # DFT, Hybrid, HSE06, D3 yes, POB-TZVP-REV2, spin yes, ATOMONLY (mace convert's method menus, WF-METHOD)
    cfg, _ = planner_first_step("2\n4\n7\nyes\n1\nyes\n3\n" + "\n" * 5)
    assert cfg["dft_functional"] == "HSE06" and cfg["dft_grid"] == "XLGRID"
    assert cfg["optimization_type"] == "ATOMONLY"


def _si_parent(folder, functional, grid=None):
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copy(SI / "parent.out", folder / "parent.out")
    text = (SI / "parent.d12").read_text()
    block = "DFT\n" + functional + "\n" + (grid + "\n" if grid else "") + "END\n"
    assert "DFT\nPBE0\nEND\n" in text
    (folder / "parent.d12").write_text(text.replace("DFT\nPBE0\nEND\n", block))
    return folder


def opt2d12_deck(folder, *args, config=None):
    """The one deck ``mace opt2d12 --non-interactive`` (or ``--config-file``) writes from parent.out."""
    cmd = [sys.executable, str(MACE_CLI), "opt2d12", "--out-file", "parent.out", "--output-dir", "out"]
    if config is not None:
        (folder / "c.json").write_text(json.dumps(config))
        cmd += ["--config-file", "c.json", "--yes"]
    else:
        cmd += ["--non-interactive"]
    r = subprocess.run(cmd + list(args), cwd=folder, capture_output=True, text=True, timeout=300, env=_env())
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    decks = list((folder / "out").glob("*.d12"))
    assert len(decks) == 1, decks
    return decks[0].read_text(), r.stdout + r.stderr


def test_opt2d12_keeps_a_meta_gga_parents_explicit_grid(tmp_path):
    deck, _ = opt2d12_deck(_si_parent(tmp_path, "SCAN", "XLGRID"), "--calc-type", "SP")
    assert grid_lines(deck) == ["XLGRID"]


def test_opt2d12_meta_gga_parent_without_a_grid_writes_none(tmp_path):
    deck, log = opt2d12_deck(_si_parent(tmp_path, "SCAN"), "--calc-type", "OPT")
    assert grid_lines(deck) == []
    assert "Optimization type: FULLOPTG - cell and atoms" in log


def test_opt2d12_functional_changed_to_a_meta_gga_takes_crystals_grid(tmp_path):
    deck, _ = opt2d12_deck(_si_parent(tmp_path, "HSE06", "XLGRID"),
                           config={"calculation_type": "SP", "method_modifications": {"new_functional": "SCAN"}})
    assert "SCAN" in deck and grid_lines(deck) == []


def test_opt2d12_functional_changed_with_a_grid_of_its_own_keeps_it(tmp_path):
    deck, _ = opt2d12_deck(_si_parent(tmp_path, "HSE06", "XXLGRID"),
                           config={"calculation_type": "SP", "dft_grid": "XLGRID",
                                   "method_modifications": {"new_functional": "SCAN"}})
    assert "SCAN" in deck and grid_lines(deck) == ["XLGRID"]


def test_opt2d12_functional_changed_to_a_gga_keeps_the_parents_grid(tmp_path):
    deck, _ = opt2d12_deck(_si_parent(tmp_path, "HSE06", "XXLGRID"),
                           config={"calculation_type": "SP", "method_modifications": {"new_functional": "PBE0"}})
    assert grid_lines(deck) == ["XXLGRID"]


# ------------------------------------------------------------------ 2. what is optimized

def test_opt_target_names_what_each_type_optimizes():
    assert C.opt_target("FULLOPTG") == "cell and atoms"
    assert C.opt_target("ATOMONLY") == "atoms only"
    assert C.opt_target("CELLONLY") == "cell only"
    assert C.opt_target("cellonly") == "cell only"
    assert set(C.OPT_TARGET) == set(C.OPT_TYPES.values())
    # a bare OPTGEOM: CRYSTAL's default, a full optimization (manual pp. 188, 191)
    assert C.opt_target(None) == "cell and atoms (CRYSTAL's default)"
    assert C.describe_opt_type("ATOMONLY") == "ATOMONLY - atoms only"


def test_opt2d12_type_menu_names_what_is_optimized(monkeypatch, capsys):
    from mace.codes.crystal.d12 import d12_calc_basic
    _quiet_input(monkeypatch)
    d12_calc_basic.configure_optimization()
    out = capsys.readouterr().out
    for key, kw in C.OPT_TYPES.items():
        line = next(l for l in out.splitlines() if l.startswith(f"{key}. {kw} "))
        assert C.opt_target(kw) in line, line


def test_planner_opt_menus_name_what_is_optimized(tmp_path, monkeypatch, capsys):
    from mace.workflow.planner import WorkflowPlanner
    p = WorkflowPlanner(work_dir=tmp_path)
    monkeypatch.setattr(builtins, "input", lambda prompt="": next(answers, ""))
    answers = iter(["1", "3", ""])          # level 1 (basic), CELLONLY, keep the convergence
    cfg = p.configure_optimization_step("OPT", 2)
    out = capsys.readouterr().out
    assert cfg["optimization_type"] == "CELLONLY"
    for line in ("1: FULLOPTG - cell and atoms", "2: ATOMONLY - atoms only", "3: CELLONLY - cell only"):
        assert line in out, out[-3000:]
    assert "- Type: CELLONLY - cell only" in out
    assert "what is optimized" in out


# ------------------------------------------------------------------ 3. the Loose level

BASE_SCF = {"1": ("7 7 7 7 14", 7), "2": ("8 8 8 9 24", 9), "3": ("9 9 9 11 38", 11)}


def test_loose_presets_have_the_approved_values():
    assert C.OPT_CONVERGENCE_PRESETS["0"] == {"name": "Loose", "toldeg": 0.0009, "toldex": 0.0036,
                                              "toldee": 6, "maxcycle": 800}
    assert C.SCF_TOLERANCE_PRESETS["0"] == {"name": "Loose", "TOLINTEG": "6 6 6 6 12", "TOLDEE": 6,
                                            "TOLDEE_OPT": 7}
    assert [k for k, p in C.SCF_TOLERANCE_PRESETS.items() if "TOLDEE_OPT" in p] == ["0"]
    assert C.scf_tolerances("0", "SP") == {"TOLINTEG": "6 6 6 6 12", "TOLDEE": 6}
    assert C.scf_tolerances("0", "OPT") == {"TOLINTEG": "6 6 6 6 12", "TOLDEE": 7}
    assert C.scf_tolerances("0") == C.scf_tolerances("0", "FREQ") == C.scf_tolerances("0", "SP")
    for level, (tolinteg, toldee) in BASE_SCF.items():
        for calc in ("SP", "OPT", "FREQ", None):
            assert C.scf_tolerances(level, calc) == {"TOLINTEG": tolinteg, "TOLDEE": toldee}
    for level in C.SCF_TOLERANCE_PRESETS:
        for calc in ("SP", "OPT", "FREQ"):
            assert isinstance(C.scf_tolerances(level, calc)["TOLDEE"], int)
    assert C.describe_scf_preset("0", "OPT") == "TOLINTEG: 6 6 6 6 12, TOLDEE: 7"
    assert C.scf_levels("FREQ") == ["1", "2", "3"] and C.scf_levels("SP") == ["0", "1", "2", "3"]


def test_no_preset_toldee_is_read_past_the_resolver():
    """Every TOLDEE of a preset is read through scf_tolerances (a type-dependent value never reaches a deck)."""
    pattern = re.compile(r"(PRESETS\[[^\]]+\]|\bpreset|\bp)\[[\"']TOLDEE[\"']\]")
    files = sorted((REPO_ROOT / "mace" / "codes" / "crystal" / "d12").glob("*.py")) + [
        REPO_ROOT / "mace" / "workflow" / "planner.py", REPO_ROOT / "mace" / "gui" / "setup.py",
        REPO_ROOT / "mace" / "recovery" / "opt_restart.py"]
    hits = [f"{f.name}:{n}" for f in files if f.name != "d12_constants.py"
            for n, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1) if pattern.search(line)]
    assert hits == []


def _records(deck):
    lines = [x.strip() for x in deck.splitlines()]
    out, in_opt = {}, False
    for i, line in enumerate(lines[:-1]):
        if line == "OPTGEOM":
            in_opt = True
        elif line == "ENDOPT":
            in_opt = False
        elif line in ("TOLINTEG", "TOLDEE", "TOLDEG", "TOLDEX", "MAXCYCLE"):
            out[("OPT " if in_opt else "") + line] = " ".join(lines[i + 1].split())
    return out


def test_cif2d12_loose_decks(tmp_path):
    sp = _records(cif2d12_deck(tmp_path / "sp", "HSE06", True, tolerances=C.scf_tolerances("0", "SP")))
    assert (sp["TOLINTEG"], sp["TOLDEE"]) == ("6 6 6 6 12", "6")
    opt = _records(cif2d12_deck(tmp_path / "opt", "HSE06", True, calculation_type="OPT",
                                optimization_type="FULLOPTG", optimization_settings=C.opt_convergence("0"),
                                tolerances=C.scf_tolerances("0", "OPT")))
    assert (opt["TOLINTEG"], opt["TOLDEE"]) == ("6 6 6 6 12", "7")
    assert (opt["OPT TOLDEG"], opt["OPT TOLDEX"], opt["OPT TOLDEE"]) == ("0.0009", "0.0036", "6")


# Runs mace_cli with the first argv[2] convergence-level menus answered argv[1] (the rest from stdin).
MENU_ANSWER = r"""
import builtins, runpy, sys
real, asked = builtins.input, []
reply, times = sys.argv[1], int(sys.argv[2])
def answer(prompt=""):
    if "convergence level" in prompt and len(asked) < times:
        asked.append(prompt)
        print(prompt + reply)
        return reply
    return real(prompt)
builtins.input = answer
cli = sys.argv[3]
sys.path.insert(0, cli.rsplit("/", 1)[0])
sys.argv = [cli] + sys.argv[4:]
runpy.run_path(cli, run_name="__main__")
"""


def opt2d12_menu(folder, answer, times, *args, status=0):
    """mace opt2d12 on the Si parent with the first ``times`` convergence-level menus answered ``answer``
    and every other question left at its default; it ends with exit status ``status`` (2: an answer was refused,
    UXR2-Q1 Rule B, and nothing is written: then (None, the log))."""
    folder.mkdir(parents=True, exist_ok=True)
    for name in ("parent.out", "parent.d12"):
        shutil.copy(SI / name, folder / name)
    r = subprocess.run([sys.executable, "-c", MENU_ANSWER, answer, str(times), str(MACE_CLI), "opt2d12",
                        "--out-file", "parent.out", "--output-dir", "out", *args],
                       cwd=folder, input="n\n" + "\n" * 200, capture_output=True, text=True, timeout=300,
                       env=_env())
    assert r.returncode == status, r.stdout[-3000:] + r.stderr[-3000:]
    decks = list((folder / "out").glob("*.d12"))
    if status:
        assert not decks, decks
        return None, r.stdout + r.stderr
    assert len(decks) == 1, decks
    return _records(decks[0].read_text()), r.stdout


def test_opt2d12_loose_sp_writes_crystals_sp_defaults(tmp_path):
    rec, out = opt2d12_menu(tmp_path, "0", 9, "--calc-type", "SP")
    assert "0. Loose - TOLINTEG: 6 6 6 6 12, TOLDEE: 6" in out
    assert "Select SCF convergence level [0-5, default=5]" in out
    assert (rec["TOLINTEG"], rec["TOLDEE"]) == ("6 6 6 6 12", "6")


def test_opt2d12_loose_opt_writes_scf_7_and_optgeom_6(tmp_path):
    rec, out = opt2d12_menu(tmp_path, "0", 9, "--calc-type", "OPT")
    assert "0. Loose - TOLINTEG: 6 6 6 6 12, TOLDEE: 7" in out
    assert "0. Loose - TOLDEG=0.0009, TOLDEX=0.0036, TOLDEE=6, MAXCYCLE=800" in out
    assert (rec["TOLINTEG"], rec["TOLDEE"]) == ("6 6 6 6 12", "7")
    assert (rec["OPT TOLDEG"], rec["OPT TOLDEX"], rec["OPT TOLDEE"]) == ("0.0009", "0.0036", "6")


def test_opt2d12_freq_refuses_loose(tmp_path):
    # asked again at a terminal; piped, the refused 0 stops the run (UXR2-Q1 Rule B: exit status 2, no deck)
    _, out = opt2d12_menu(tmp_path / "loose", "0", 1, "--calc-type", "FREQ", status=2)
    assert "Loose (0) is not offered for frequency calculations" in out
    assert "0. Loose" not in out
    assert '"0" was refused at "Select SCF convergence level' in out, out[-3000:]
    rec, _ = opt2d12_menu(tmp_path / "enter", "", 0, "--calc-type", "FREQ")
    assert int(rec["TOLDEE"]) >= 11


def test_raise_tolinteg_answers_as_before():
    from mace.recovery.opt_restart import raise_tolinteg
    deck = "t\nCRYSTAL\nEND\nDFT\nPBE0\nEND\n{}END\n"
    cases = {None: "7 7 7 7 14", "6 6 6 6 12": "7 7 7 7 14", "7 7 7 7 14": "8 8 8 9 24",
             "7 7 7 7 30": "8 8 8 9 30", "8 8 8 9 24": "9 9 9 11 38", "9 9 9 11 38": None}
    for old, new in cases.items():
        text = deck.format(f"TOLINTEG\n{old}\n" if old else "")
        assert raise_tolinteg(text)[1:] == (old, new), old


def test_the_opt2d12_menus_offer_loose_as_level_0(monkeypatch, capsys):
    from mace.codes.crystal.d12 import d12_calc_basic
    from mace.codes.crystal.d12 import menu_nav

    def fake(prompt=""):
        return "0" if "convergence level" in prompt else ""

    monkeypatch.setattr(builtins, "input", fake)
    monkeypatch.setattr(menu_nav, "_REAL_INPUT", fake)
    got = d12_calc_basic.configure_optimization()
    out = capsys.readouterr().out
    assert "0. Loose - TOLDEG=0.0009, TOLDEX=0.0036, TOLDEE=6, MAXCYCLE=800" in out
    assert {k: got[k] for k in ("toldeg", "toldex", "toldee", "maxcycle")} == C.opt_convergence("0")
    # the parent's own level is found again
    assert d12_calc_basic._opt_preset_for(C.opt_convergence("0")) == "0"
    assert d12_calc_basic._opt_preset_for(C.opt_convergence("1")) == "1"
    assert d12_calc_basic._opt_preset_for({}) == "1"


@pytest.mark.parametrize("calc,toldee", [("SP", 6), ("OPT", 7)])
def test_the_scf_menu_offers_loose_at_the_steps_type(monkeypatch, capsys, calc, toldee):
    prompts = _quiet_input(monkeypatch, ["0"])
    assert C.configure_tolerances(calculation_type=calc) == {"TOLINTEG": "6 6 6 6 12", "TOLDEE": toldee}
    assert f"0: Loose - TOLINTEG: 6 6 6 6 12, TOLDEE: {toldee}" in capsys.readouterr().out
    assert "Select tolerance level (0-4) [1]: " in prompts


def test_the_freq_scf_menu_asks_again_for_0(monkeypatch, capsys):
    prompts = _quiet_input(monkeypatch, ["0", ""])
    assert C.configure_tolerances(calculation_type="FREQ") == C.scf_tolerances("3")
    assert "0: Loose" not in capsys.readouterr().out
    assert len(prompts) == 2


def test_follow_ups_default_to_the_parents_numbers():
    opt_parent = {"TOLINTEG": "6 6 6 6 12", "TOLDEE": 7}
    sp_parent = {"TOLINTEG": "6  6 6 6 12", "TOLDEE": 6}
    assert C.scf_preset_for(opt_parent, "SP") == "keep"       # an SP child keeps TOLDEE 7
    assert C.scf_preset_for(opt_parent, "OPT") == "0"
    assert C.scf_preset_for(sp_parent, "SP") == "0"
    assert C.scf_preset_for(sp_parent, "OPT") == "keep"       # an OPT child keeps TOLDEE 6
    assert C.scf_preset_for(sp_parent, "FREQ") == C.FREQ_SCF_LEVEL
    for level, (tolinteg, toldee) in BASE_SCF.items():
        for calc in ("SP", "OPT", "FREQ"):
            assert C.scf_preset_for({"TOLINTEG": tolinteg, "TOLDEE": toldee}, calc) == level
    assert C.scf_preset_for({"TOLINTEG": "8 8 8 8 16", "TOLDEE": 9}, "OPT") == "keep"
    assert C.scf_preset_for(None, "OPT") == "1"


PLANNER_STEP = r"""
import json, sys, tempfile
sys.path.insert(0, sys.argv[1])
from mace.workflow.planner import WorkflowPlanner
p = WorkflowPlanner(work_dir=tempfile.mkdtemp())
if sys.argv[2] == "sp":
    p._get_method_modifications = lambda: {"inherit_functional": True}
    p._get_basis_modifications = lambda: {"inherit_basis": True}
    cfg = p._get_basic_sp_config()
else:
    cfg = p._get_basic_opt_config()
print("RESULT=" + json.dumps(cfg))
"""


def planner_step(kind, stdin):
    r = subprocess.run([sys.executable, "-c", PLANNER_STEP, str(REPO_ROOT), kind], input=stdin,
                       capture_output=True, text=True, timeout=120, env=_env())
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    return json.loads(r.stdout.split("RESULT=")[-1].splitlines()[0]), r.stdout


@pytest.mark.parametrize("answer", ["4", "loose", "LOOSE"])
def test_the_planner_offers_loose_as_its_level_4(answer):
    cfg, out = planner_step("sp", f"{answer}\n")
    assert cfg["tolerance_modifications"] == {"custom_tolerances": C.scf_tolerances("0", "SP")}
    assert "4: Loose (opt2d12's level 0) - TOLINTEG: 6 6 6 6 12, TOLDEE: 6" in out
    cfg, out = planner_step("opt", f"\n{answer}\n")
    assert cfg["optimization_settings"] == C.opt_convergence("0", upper=True)
    assert "4: Loose (opt2d12's level 0) - TOLDEG=0.0009" in out


@pytest.mark.parametrize("answer", ["", "0"])
def test_the_planners_0_still_keeps_the_previous_step(answer):
    cfg, _ = planner_step("sp", f"{answer}\n")
    assert "tolerance_modifications" not in cfg
    cfg, _ = planner_step("opt", f"\n{answer}\n")
    assert "optimization_settings" not in cfg


def test_planner_custom_hints_show_loose_per_type(tmp_path, monkeypatch, capsys):
    from mace.workflow.planner import WorkflowPlanner
    monkeypatch.setattr(builtins, "input", lambda prompt="": "")
    assert WorkflowPlanner(work_dir=tmp_path)._get_custom_tolerances() == {}
    out = capsys.readouterr().out
    assert "Loose 6 (SP) / 7 (OPT)" in out and "Loose: 6 6 6 6 12" in out


def test_setup_reads_the_loose_level():
    from mace.gui import setup as S
    assert S.question_default("", "Select convergence level [0-4, default=1]: ") == "1"
    assert S.question_default("", "Select SCF convergence level [1-4, default=3]: ") == "3"
    assert S.preset_values("opt_convergence", "Loose") == C.describe_opt_preset("0")
    assert S.preset_values("tolerance", "Loose") == "TOLINTEG: 6 6 6 6 12, TOLDEE: 6"
    assert S.preset_values("tolerance", "Loose", "OPT") == "TOLINTEG: 6 6 6 6 12, TOLDEE: 7"
    assert S.preset_named({"TOLINTEG": "6 6 6 6 12", "TOLDEE": 7}, "OPT") == "Loose"
    assert S.preset_named({"TOLINTEG": "6 6 6 6 12", "TOLDEE": 7}, "SP") is None
    menu = "\n".join(["Choose convergence level:", f"0. Loose - {C.describe_opt_preset('0')}",
                      f"1. Standard - {C.describe_opt_preset('1')}", "4. Custom - Set your own criteria"])
    assert [o["head"] for o in S.question_options(menu)][:2] == ["Loose", "Standard"]


# ------------------------------------------------------------------ the deviation rows

LOOSE_ROWS = [("scf.energy_tol", k) for k in ("SP", "OPT", "ELASTIC", "EOS", "CPHF", "QHA", "PHONOPY")] + [
    ("scf.integral_tol", "*"), ("opt.grad_rms_tol", "OPT"), ("opt.disp_rms_tol", "OPT"), ("opt.energy_tol", "OPT")]


def test_the_loose_rows():
    from mace.calculations.deviations import DEVIATIONS, deviation_for
    # 126 + PL-A's two X19 rows + PL-B's box-relax tolerance + FIX-W17b's US/PAW ecutrho dual + CRY-PROP-a's
    # coop.interactions (3b39438d0) + FIX-P456l's nine XFAC, SPOLBP, POTM and COOP rows (R456-B-10)
    assert len(DEVIATIONS) == 140
    for setting, kind in LOOSE_ROWS:
        row = deviation_for(setting, "SP" if kind == "*" else kind, "Loose")
        assert (row.setting, row.calc_kind, row.tier) == (setting, kind, "Loose"), (setting, kind)
    assert deviation_for("scf.integral_tol", "FREQ", "Loose").calc_kind == "FREQ"      # FREQ: Very tight
    std = deviation_for("scf.integral_tol", "SP", "Standard")
    assert (std.kind, tuple(std.value)) == ("switch", (7, 7, 7, 7, 14))
    assert tuple(std.value) == tuple(int(x) for x in C.SCF_TOLERANCE_PRESETS["1"]["TOLINTEG"].split())
    loose = deviation_for("scf.integral_tol", "OPT", "Loose")
    assert tuple(loose.value) == tuple(int(x) for x in C.SCF_TOLERANCE_PRESETS["0"]["TOLINTEG"].split())


def test_the_rows_round_to_the_tables():
    """The schema path (the manual's exponent times the row's factor) gives the tables' TOLDEE."""
    import math
    from mace.calculations.deviations import deviation_for
    manual = {("scf.energy_tol", "SP"): 6, ("scf.energy_tol", "OPT"): 7, ("opt.energy_tol", "OPT"): 7}
    table = {("scf.energy_tol", "SP"): C.scf_tolerances("0", "SP")["TOLDEE"],
             ("scf.energy_tol", "OPT"): C.scf_tolerances("0", "OPT")["TOLDEE"],
             ("opt.energy_tol", "OPT"): C.OPT_CONVERGENCE_PRESETS["0"]["toldee"]}
    for (setting, kind), exponent in manual.items():
        row = deviation_for(setting, kind, "Loose")
        value = 10.0 ** -exponent * (row.factor if row.kind == "factor" else 1.0)
        assert -math.floor(math.log10(value) + 1e-9) == table[(setting, kind)], (setting, kind)
    for setting, key in (("opt.grad_rms_tol", "toldeg"), ("opt.disp_rms_tol", "toldex")):
        row = deviation_for(setting, "OPT", "Loose")
        std = C.OPT_CONVERGENCE_PRESETS["1"][key]
        assert math.isclose(std * row.factor, C.OPT_CONVERGENCE_PRESETS["0"][key])


from fake_code import dev_fakes  # noqa: E402,F401


def test_loose_resolves_on_another_code(dev_fakes):
    from mace.calculations import sp
    from mace.codes import schema
    from mace.core.selection import PartialSelection
    from mace.core.units import RY_TO_EV
    spec = next(s for s in sp.SCF_FIELDS if s.key == "scf.energy_tol")
    sel = PartialSelection(code="fake", calc_type="SP", extra={"method_class": "dft"})
    r = schema.resolve_default(spec, code="fake", selection=sel, tier="Loose")
    assert (r.origin, r.value) == ("manual", pytest.approx(1e-6 * RY_TO_EV))      # the code's own default
    r = schema.resolve_default(spec, code="fake", selection=sel, tier="Standard")
    assert (r.origin, r.value) == ("deviation", pytest.approx(1e-7 * RY_TO_EV))
    tier = next(s for s in sp.SCF_FIELDS if s.key == "scf.tier")
    assert "Loose" in tier.choices
