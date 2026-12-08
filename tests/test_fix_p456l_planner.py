"""The workflow planner's Basic and Advanced property steps ask what 1.1.6 asked (R456-B-14).

SPOLBP's reference question was added between the Advanced branch and the
Expert ``else:`` of ``configure_analysis_step``, so the ``else:`` became the
SPOLBP question's: every Basic or Advanced property step but SPOLBP ran its
own branch and then the Expert one ("Expert mode: Full interactive
configuration", "Choose configuration mode (1/2) [1]:"), one question more
than 1.1.6 asked, and a piped plan fell out of step.

Each case runs ``mace_cli workflow --interactive`` with piped answers: a
custom sequence OPT, <type>; the level; then one blank answer per expected
question, so the input ends at the step's last SLURM question exactly when
the questions are the expected ones (an extra question ends it earlier).

The expected questions of the 1.1.6 types were read by running v1.1.6
(``b2eb67b9e``) with these answers, one run per answer count. The 1.1.7 types
(CHARGE and POTENTIAL alone, COOP, XFAC, SPOLBP) and level 3 of every type
were read the same way at INT-P456's ``14ff45264`` (level 3 is unchanged:
the Expert branch, whose opt2d3 session asks SPOLBP's reference itself).
"""
import os
import re
import shutil
import subprocess
import sys

import pytest

from conftest import REPO_ROOT

MACE_CLI = REPO_ROOT / "mace_cli"
CIF = REPO_ROOT / "tests" / "data" / "1_dia_opt_BULK_OPTGEOM_symm.cif"

LEVEL_PROMPT = "Select customization level (1-3) [1]: "


def _slurm(t):
    return [f"Customize resources for {t} step 2? [y/N]:",
            f"Exclude specific nodes for {t} jobs? [y/N]:",
            f"Add custom SLURM directives for {t}? [y/N]:"]


REFERENCE = "Reference structure's output (λ = 0):"

# Levels 1 and 2 of the 1.1.6 types: v1.1.6's questions after the level.
V116 = {
    ("BAND", "1"): _slurm("BAND"),
    ("BAND", "2"): ["Select path option [1]:", "Select format [4]:", "Use all bands? [Y/n]:",
                    "Total k-points along the whole path (NSUB) [1000]:"] + _slurm("BAND"),
    ("DOSS", "1"): _slurm("DOSS"),
    ("DOSS", "2"): ["Select projection type [4]:", "Auto-generate projections from basis set? [Y/n]:",
                    "Energy minimum (eV) [-20]:", "Energy maximum (eV) [20]:",
                    "Select energy resolution [2]:",
                    "Use a window around E_F (-20 to +15 eV; a 1D structure: its bands by index) instead? [Y/n]:",
                    "Window below E_F (eV) [-20]:", "Window above E_F (eV) [15]:",
                    "1D: conduction bands above the highest occupied band [auto]:"] + _slurm("DOSS"),
    ("TRANSPORT", "1"): _slurm("TRANSPORT"),
    ("TRANSPORT", "2"): ["Select reference [1]:", "Min μ relative to Fermi (eV) [-2]:",
                         "Max μ relative to Fermi (eV) [2]:", "Min temperature (K) [100]:",
                         "Max temperature (K) [800]:", "Temperature step (K) [50]:",
                         "Relaxation time (fs) [10]:", "Select k-point mesh [2]:"] + _slurm("TRANSPORT"),
    ("CHARGE+POTENTIAL", "1"): _slurm("CHARGE+POTENTIAL"),
    ("CHARGE+POTENTIAL", "2"): ["Select output type [1]:", "Grid points in x [100]:", "Grid points in y [100]:",
                                "Grid points in z [100]:", "Select format [1]:"] + _slurm("CHARGE+POTENTIAL"),
    ("ORBITALS", "1"): _slurm("ORBITALS"),
    ("ORBITALS", "2"): ["Select k points [1]:"] + _slurm("ORBITALS"),
}

# Levels 1 and 2 of the 1.1.7 types: their own questions at 14ff45264, without the Expert one.
NEW = {
    ("CHARGE", "1"): _slurm("CHARGE"),
    ("CHARGE", "2"): _slurm("CHARGE"),
    ("POTENTIAL", "1"): _slurm("POTENTIAL"),
    ("POTENTIAL", "2"): _slurm("POTENTIAL"),
    ("COOP", "1"): _slurm("COOP"),
    ("COOP", "2"): ["Select quantity [1]:", "Select interactions [1]:", "Select energy range [1]:",
                    "Number of energy points (auto: one per 0.02 eV, as DOSS) [auto]:",
                    "Number of Legendre polynomials (NPOL, 1-25) [14]:"] + _slurm("COOP"),
    ("XFAC", "1"): _slurm("XFAC"),
    ("XFAC", "2"): ["Wavelength (CuKa, MoKa, CoKa, CrKa, FeKa, AgKa, or Angstrom) [CuKa]:",
                    "Select cell [1]:", "Select density [1]:",
                    "Also write CRYSTAL's own XRD table (XRDSPEC; its intensities are 0 for a spin-polarized "
                    "parent)? [y/N]:"] + _slurm("XFAC"),
    ("SPOLBP", "1"): [REFERENCE] + _slurm("SPOLBP"),
    ("SPOLBP", "2"): ["NEWK IS ISP of both POLARI runs (IS at least 4; Enter: the parents' mesh):",
                      REFERENCE] + _slurm("SPOLBP"),
}

TYPES = ["BAND", "DOSS", "TRANSPORT", "CHARGE+POTENTIAL", "ORBITALS",
         "CHARGE", "POTENTIAL", "COOP", "XFAC", "SPOLBP"]
# Level 3 of every type at 14ff45264: the Expert branch's strategy question, then the step's SLURM questions.
EXPERT = {(t, "3"): ["Choose configuration mode (1/2) [1]:"] + _slurm(t) for t in TYPES}


def _env():
    return {k: v for k, v in os.environ.items()
            if k not in ("COLORTERM", "TERM", "NO_COLOR", "MACE_HOME")}


def _run(tmp_path, calc_type, level, n_answers):
    """Input type, CIF folder, custom template, the sequence OPT <type>, the CIF defaults, "y" to the
    resources question (each step's SLURM questions as before), OPT's three SLURM questions, the level, then
    n_answers blank answers and the end of the input."""
    shutil.copy(CIF, tmp_path / CIF.name)
    answers = ["", "", "9", "OPT", calc_type, "done", "", "y", "", "", "", level] + [""] * n_answers
    r = subprocess.run([sys.executable, str(MACE_CLI), "workflow", "--interactive"],
                       cwd=tmp_path, input="\n".join(answers) + "\n", capture_output=True, text=True,
                       timeout=240, env=_env())
    return r.stdout + r.stderr


def _check(log, expected):
    start = log.find(LEVEL_PROMPT)
    assert start >= 0, log[-3000:]
    tail = log[start + len(LEVEL_PROMPT):]
    # The planner's own stop line (a child it runs, such as opt2d3, prints its own stop line first)
    stops = re.findall(r'mace workflow: the input ended at "(.*?)" before', tail)
    assert len(stops) == 1, tail[-3000:]
    # One blank answer per expected question: the input ends at the last one only if no question was added
    assert stops[0] == expected[-1], tail[:4000]
    pos = 0
    for q in expected:
        at = tail.find(q, pos)
        assert at >= 0, (q, tail[pos:pos + 3000])
        pos = at + len(q)
    return tail


@pytest.mark.parametrize("calc_type,level", sorted(V116) + sorted(NEW))
def test_basic_and_advanced_property_steps_ask_their_own_questions(tmp_path, calc_type, level):
    expected = {**V116, **NEW}[(calc_type, level)]
    log = _run(tmp_path, calc_type, level, len(expected) - 1)
    tail = _check(log, expected)
    assert "Expert mode" not in tail, tail[:4000]
    assert "Choose configuration mode" not in tail, tail[:4000]
    assert "Traceback" not in log, log[-3000:]
    if calc_type == "SPOLBP":
        assert "No reference given: the SPOLBP step is refused when it is written" in tail, tail[:4000]
    else:
        assert REFERENCE not in tail, tail[:4000]


@pytest.mark.parametrize("calc_type,level", sorted(EXPERT))
def test_expert_property_steps_are_unchanged(tmp_path, calc_type, level):
    expected = EXPERT[(calc_type, level)]
    log = _run(tmp_path, calc_type, level, len(expected) - 1)
    tail = log[log.find(LEVEL_PROMPT) + len(LEVEL_PROMPT):]
    assert "Expert mode: Full interactive configuration" in tail, tail[:4000]
    assert expected[0] in tail, tail[:4000]
    # opt2d3's session runs out of answers and stops (status 2): the plan stops with it, no question after it
    assert "mace workflow: mace opt2d3 stopped on the piped answers, so the plan stops here" in tail, tail[-3000:]
    assert expected[-1] not in tail, tail[-3000:]
    assert "Traceback" not in log, log[-3000:]


@pytest.mark.parametrize("calc_type", TYPES)
def test_basic_level_config_is_basic(monkeypatch, calc_type):
    """In process, as 1.1.6: level 1 gives d3_config_mode "basic" and no expert keys."""
    import builtins
    from mace.workflow.planner import WorkflowPlanner
    replies = iter(["1"] + [""] * 5)
    monkeypatch.setattr(builtins, "input", lambda prompt="": next(replies))
    p = WorkflowPlanner.__new__(WorkflowPlanner)
    config = p.configure_analysis_step(calc_type, 2)
    assert config["d3_config_mode"] == "basic"
    assert "expert_mode" not in config and "interactive_setup" not in config
    assert ("reference" in config["d3_config"]) == (calc_type == "SPOLBP")
