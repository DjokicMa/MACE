"""FIX-W11c (1.1.7): a spin-orbit step after a CIF start, opt2d12's temperature smearing default, one
meta-GGA follow-up grid rule, the submit help on the default node exclusion, the site check's Completion
Python probe, and cleanups.

- A CIF start's steps use HSE06-D3 (C8), which CRYSTAL23's two-component SCF cannot run. Which
  functional a spin-orbit step takes is one rule (soc_ecp.two_component_functional) on the command line
  (opt2d12's SOC deck, which the workflow engine writes too) and in the GUI's workflow builder; without
  a substitute such a step is refused, and every refusal names the same list of functionals.
- opt2d12's temperature-based smearing defaults to 298.15 K (B1), as every MACE temperature default.
- A follow-up whose functional changes to a meta-GGA other than the parent's, with no grid of its own,
  gets CRYSTAL's own grid for it, on the config path as interactively (B15; d12_constants.followup_grid).
- The Completion Python probe runs as the job script's completion step does: the submitting install
  before the PYTHONPATH it inherits; it names the mace and numpy it found.
- The FREQ SCF-level menus stop piped answers that end after a 0 with a message, not a traceback;
  opt2d12 --non-interactive --calc-type FREQ keeps the extracted settings there, as at every menu (FIX-W11d).
"""
import builtins
import json
import os
import re
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest

import listed_fix_w11c as A
import listed_p6e as P
from conftest import REPO_ROOT

MACE_CLI = REPO_ROOT / "mace_cli"
SI = REPO_ROOT / "tests" / "fixtures" / "phonopy_crystal" / "Si"


def _env():
    return {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "COLORTERM", "TERM", "NO_COLOR")}


# ------------------------------------------------------------------ spin-orbit after a CIF start

def test_the_one_rule_keeps_every_two_component_functional():
    from mace.codes.crystal.d12 import soc_ecp as E
    from mace.gui.workflow_build import soc_functionals
    for f in soc_functionals() + [f[:-3] + "-D3" for f in E.TWOC_D3_FUNCTIONALS]:
        assert E.two_component_functional(f) == (f, None), f


NOTE = ("HSE06 has no two-component form in CRYSTAL23, so this spin-orbit step uses PBE0-D3, the closest "
        "global hybrid; the steps before it keep HSE06-D3.")


def test_hse06_takes_pbe0_in_a_spin_orbit_step():
    from mace.codes.crystal.d12 import soc_ecp as E
    assert E.two_component_functional("HSE06-D3") == ("PBE0-D3", NOTE)
    assert E.two_component_functional("hse06")[0] == "PBE0"


def test_every_soc_refusal_names_one_list():
    from mace.codes.crystal.d12 import soc_ecp as E
    choices = E.two_component_choices()
    assert choices in E.FUNCTIONAL_REMEDY
    m = re.search(r"the -D3 forms of (.*) and (\w+) \(", choices)
    assert {*m.group(1).split(", "), m.group(2)} == {f[:-3] for f in E.TWOC_D3_FUNCTIONALS}
    assert choices.startswith(", ".join(sorted(E.TWOC_FUNCTIONALS)) + ";")


@pytest.mark.parametrize("route", ["spec", "quick start"])
def test_a_spin_orbit_step_after_a_cif_start_uses_pbe0_d3(route):
    """C8's HSE06-D3 has no two-component form: the SOC step (the spec's SP_2, which the engine writes
    through opt2d12; or opt2d12 with a SOC template on the quick start's deck) is written with PBE0-D3,
    and says why; the CIF start's own step keeps HSE06-D3."""
    pytest.importorskip("ase", reason="the workflow starts from a CIF, which mace convert reads with ase")
    got = A.soc_step_functional(route, log=True)
    assert got["parent"] == "HSE06-D3", got["parent"]
    assert (got["functional"], got["refused"]) == ("PBE0-D3", False), got["log"][-3000:]
    # opt2d12 prints the note; the workflow engine does not pass on a generator's output when it succeeds
    assert got["note"] == (NOTE if route == "quick start" else None), got["log"][-3000:]


# ------------------------------------------------------------------ submit help

def test_submit_help_says_no_route_adds_a_node_exclusion():
    # FIX-W12-AMD20 replaced FIX-W11c 2a's per-route sentence: no route excludes nodes by default
    r = subprocess.run([sys.executable, str(MACE_CLI), "submit", "--help"], capture_output=True, text=True,
                       timeout=120, env=_env())
    flat = " ".join(r.stdout.split())
    assert "No route excludes nodes by default." in flat, r.stdout[-2000:]
    assert "writes MACE's default AMD20 node exclusion" not in flat


@pytest.mark.parametrize("route,expect", [
    # no default exclusion since FIX-W12-AMD20 (1.1.6 wrote amr-[000-001],nvf-000 with --walltime)
    ("", None), ("--walltime 1:00:00", None), ("--exclude-nodes nvf-001", "nvf-001"),
    ("--track --walltime 1:00:00", None), ("--array --walltime 1:00:00", None),
])
def test_the_help_says_what_the_routes_write(route, expect):
    """The routes the sentence names, measured through the real CLI with the fake SLURM (d12)."""
    assert A.submit_exclude(route) == expect


# ------------------------------------------------------------------ the Completion Python probe

def _decoy(tmp_path):
    q = tmp_path / "decoy" / "mace" / "queue"
    q.mkdir(parents=True)
    (q.parent / "__init__.py").write_text("DECOY = 1\n")
    (q / "__init__.py").write_text("")
    (q / "manager.py").write_text("DECOY = 1\n")
    return tmp_path / "decoy"


def test_the_probe_names_the_submitting_install_and_numpy(tmp_path, monkeypatch):
    """A PYTHONPATH naming another mace: the probe imports this install (measured on a dev node at the
    base too: P5-HPCC D2's premise does not hold) and now says so, with the numpy it found."""
    from mace.submission import site_check as S
    decoy = _decoy(tmp_path)
    seen = {}
    real = S._run

    def spy(argv, env, **kw):
        seen.update(argv=argv, pythonpath=env.get("PYTHONPATH"))
        return real(argv, env, **kw)

    monkeypatch.setattr(S, "_run", spy)
    conf = SimpleNamespace(python_executable=None, python=[], module_purge=False)
    item = S._python_item(conf, dict(os.environ, PYTHONPATH=str(decoy)))
    home = str(REPO_ROOT.resolve())
    assert seen["pythonpath"] == home
    assert item["status"] == "ok", item
    assert f"imports MACE from {os.path.join(home, 'mace', '__init__.py')} and numpy from " in item["detail"], item
    import numpy
    assert numpy.__file__ in item["detail"], item


def test_the_module_probe_names_what_it_found(monkeypatch):
    from mace.submission import site_check as S
    seen = {}
    monkeypatch.setattr(S, "_run", lambda argv, env, **kw: seen.update(argv=argv) or
                        subprocess.CompletedProcess(argv, 0, "Lmod noise\nx/mace/__init__.py\n\n", ""))
    monkeypatch.setattr(S, "envmodules_here", lambda env: True)
    conf = SimpleNamespace(python_executable=None, python=["Python/3.11.3-GCCcore-12.3.0"], module_purge=True)
    item = S._python_item(conf, dict(os.environ))
    assert seen["argv"][:2] == ["bash", "-lc"] and "print(mace.__file__)" in seen["argv"][2]
    assert item["detail"] == ("Python/3.11.3-GCCcore-12.3.0 imports MACE from x/mace/__init__.py and finds no "
                              "numpy, and reads TOML"), item


# ------------------------------------------------------------------ text and dead code

def test_the_extractor_keeps_no_unread_patterns():
    from mace.codes.crystal.properties import extractor
    text = (REPO_ROOT / "mace" / "codes" / "crystal" / "properties" / "extractor.py").read_text(encoding="utf-8")
    assert "_SPIN_MARK" not in text and "_EDGE_LINE" not in text
    assert extractor is not None


def test_the_fermi_note_row_names_the_one_reader_and_every_run_that_stores_it():
    from mace.properties import inventory
    row = next(r for r in inventory.everything() if r["name"] == "fermi_energy_note")
    assert tuple(row["calc_types"]) == ("BAND", "DOSS", "TRANSPORT", "CHARGE+POTENTIAL")
    assert row["source"].startswith("mace.codes.crystal.properties.fermi_level,")
    read = (REPO_ROOT / "mace" / "codes" / "crystal" / "read.py").read_text(encoding="utf-8")
    assert "_FERMI_RE" not in read.split('"""', 2)[1]


# ------------------------------------------------------------------ opt2d12's smearing default (B1)

def test_opt2d12_temperature_smearing_defaults_to_298_15_k(monkeypatch, capsys):
    from mace.codes.crystal.d12 import d12_interactive as D
    answers = iter(["2", ""])
    prompts = []
    monkeypatch.setattr(builtins, "input", lambda prompt="": prompts.append(prompt) or next(answers, ""))
    monkeypatch.setattr(D, "yes_no_prompt", lambda *a, **k: True)
    cfg = D.configure_smearing_with_defaults({"smearing": False, "smearing_width": 0.01})
    assert cfg["smearing_width"] == pytest.approx(298.15 / 315775.0, abs=0, rel=1e-15)
    assert "Enter temperature in Kelvin [298.15]: " in prompts
    assert A.smearing_default("") == {"width": 0.00094418, "kelvin": 298.15}


# ------------------------------------------------------------------ one meta-GGA follow-up grid rule (B15)

def test_followup_grid_is_one_rule():
    from mace.codes.crystal.d12 import d12_constants as C
    assert C.followup_grid("SCAN", "r2SCAN", False) == "DEFAULT"
    assert C.followup_grid("SCAN", "SCAN", False) is None
    assert C.followup_grid("SCAN", "scan-D3", False) is None
    assert C.followup_grid("PBE", "r2SCAN", False) == "DEFAULT"
    assert C.followup_grid("SCAN", "r2SCAN", True) is None
    assert C.followup_grid("SCAN", "PBE0", False) is None
    assert C.followup_grid("SCAN", None, False) is None


@pytest.mark.parametrize("parent,grid,new,expect", [
    ("SCAN", "HUGEGRID", "r2SCAN", []),
    ("SCAN", "HUGEGRID", "SCAN", ["HUGEGRID"]),
    ("PBE", "XLGRID", "r2SCAN", []),
])
def test_the_config_path_follows_the_rule(parent, grid, new, expect):
    cfg = {"calculation_type": "SP", "method_modifications": {"new_functional": new}}
    assert P.opt2d12_grid("", functional=parent, grid=grid, config=cfg) == expect


# ------------------------------------------------------------------ FREQ menus and piped answers

def _zero_then_eof(monkeypatch):
    replies = iter(["0"])

    def fake(prompt=""):
        try:
            return next(replies)
        except StopIteration:
            raise EOFError from None

    monkeypatch.setattr(builtins, "input", fake)


def test_cif2d12_freq_menu_stops_when_the_answers_end_after_a_zero(monkeypatch):
    from mace.codes.crystal.d12 import d12_constants as C
    _zero_then_eof(monkeypatch)
    # an end of input (EOFError) that carries the menus' message
    with pytest.raises(C.FreqAnswersEnded, match=r"answers on stdin ended after 1 answer\(s\) in a row to "
                                         r"'Select tolerance level \(1-4\)"):
        C.configure_tolerances(calculation_type="FREQ")


def test_opt2d12_freq_tolerance_menu_stops_when_the_answers_end_after_a_zero(monkeypatch):
    from mace.codes.crystal.d12 import d12_constants as C
    from mace.codes.crystal.d12 import d12_interactive as D
    _zero_then_eof(monkeypatch)
    assert issubclass(C.FreqAnswersEnded, EOFError)
    with pytest.raises(C.FreqAnswersEnded, match="answers on stdin ended after 1 answer"):
        D.configure_tolerances_with_defaults({}, calculation_type="FREQ")


def test_three_zeros_stop_as_every_menu_does(monkeypatch):
    from mace.codes.crystal.d12 import d12_constants as C
    monkeypatch.setattr(builtins, "input", lambda prompt="": "0")
    with pytest.raises(SystemExit, match='3 answers in a row to "Select tolerance level'):
        C.configure_tolerances(calculation_type="FREQ")


def test_a_zero_then_a_level_is_still_asked_again(monkeypatch, capsys):
    from mace.codes.crystal.d12 import d12_constants as C
    replies = iter(["0", "3"])
    monkeypatch.setattr(builtins, "input", lambda prompt="": next(replies, ""))
    C.configure_tolerances(calculation_type="FREQ")
    assert "Loose (0) is not offered for frequency calculations; choose 1-4." in capsys.readouterr().out


ZERO_THEN_EOF = r"""
import builtins, runpy, sys
asked = []
def answer(prompt=""):
    if "convergence level" in prompt:
        if asked:
            raise EOFError
        asked.append(prompt)
        return "0"
    return ""
builtins.input = answer
cli = sys.argv[1]
sys.path.insert(0, cli.rsplit("/", 1)[0])
sys.argv = [cli] + sys.argv[2:]
runpy.run_path(cli, run_name="__main__")
"""


def test_opt2d12_freq_level_menu_stops_with_the_message_not_a_traceback(tmp_path):
    for name in ("parent.out", "parent.d12"):
        shutil.copy(SI / name, tmp_path / name)
    r = subprocess.run([sys.executable, "-c", ZERO_THEN_EOF, str(MACE_CLI), "opt2d12", "--out-file", "parent.out",
                        "--output-dir", "out", "--calc-type", "FREQ"], cwd=tmp_path, input="", capture_output=True,
                       text=True, timeout=300, env=dict(_env(), MPLBACKEND="Agg"))
    both = r.stdout + r.stderr
    assert r.returncode != 0 and "Traceback" not in both, both[-3000:]
    assert 'mace opt2d12: the input ended at "Select SCF convergence level [1-' in both, \
        both[-3000:]
    assert not list((tmp_path / "out").glob("*.d12"))


def test_opt2d12_non_interactive_freq_keeps_the_extracted_settings_when_the_answers_end_after_a_zero(tmp_path):
    """--non-interactive --calc-type: when the answers run out, the extracted settings are kept, at a FREQ
    SCF-level menu after a 0 as at every other menu (as at 680ef743 and in 1.1.6): a Very tight FREQ deck."""
    for name in ("parent.out", "parent.d12"):
        shutil.copy(SI / name, tmp_path / name)
    r = subprocess.run([sys.executable, "-c", ZERO_THEN_EOF, str(MACE_CLI), "opt2d12", "--out-file", "parent.out",
                        "--output-dir", "out", "--calc-type", "FREQ", "--non-interactive"], cwd=tmp_path,
                       input="\n" * 40, capture_output=True, text=True, timeout=300,
                       env=dict(_env(), MPLBACKEND="Agg"))
    both = r.stdout + r.stderr
    assert r.returncode == 0 and "Traceback" not in both, both[-3000:]
    assert "keeping the settings extracted from the source calculation" in both, both[-3000:]
    (deck,) = (tmp_path / "out").glob("*.d12")
    lines = deck.read_text().splitlines()
    assert "FREQCALC" in lines
    assert lines[lines.index("TOLINTEG") + 1] == "9 9 9 11 38"


def test_listed_pin_json_is_valid():
    for name in ("B1-temperature", "P6-E-metagga-grid", "monitor-workflow"):
        json.loads((REPO_ROOT / "tests" / "data" / "listed_changes" / f"{name}.json").read_text(encoding="utf-8"))
