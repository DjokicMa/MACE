"""`mace workflow --spec`'s command-line form of a version 2 spec's step keys (the mixed-code contract §2.5a: the
five handoff answers adjustable on every surface; decision 58 / round 28, Marcus 2026-11-03: "we should always be
able to adjust everything").

--step-code STEP=CODE fills steps.<STEP>.code; --frame, --freq-geometry, --md-supercell, --handoff-dispersion-drop
and --lammps-supercell-from fill steps.<K>.handoff.<key> on every edge where a hand-written key is accepted, and
only where the step sets none. Every case runs `mace workflow` through mace_cli in a subprocess.

1. Each flag fills its key (the check's --json, the written plan); an answered ask shows the flag's value.
2. A step's own handoff value wins over the flag.
3. --frame fills the edges after an MD step only.
4. A flag that applies to no step: one Note line on stderr, exit 0, nothing filled.
5. --step-code on a version 1 spec: S1, exit 2 (the flag never upgrades the version).
6. --step-code with a step the spec does not have: exit 2.
7. Each flag without --spec: argparse's "goes with --spec", exit 2.
8. --md-supercell answers S11.
9. `mace workflow --help` lists the six flags (docs/cli.md: tests/test_cli_reference_docs.py).
"""
import json
import shutil
import subprocess
import sys

import pytest

from helpers import MACE_CLI, REPO_ROOT, mace_env

DIAMOND = REPO_ROOT / "examples" / "suite" / "2-dense-3d" / "diamond" / "OPT" / "diamond_opt.cif"
FLAGS = ("--step-code", "--frame", "--freq-geometry", "--md-supercell", "--handoff-dispersion-drop",
         "--lammps-supercell-from")


def _mace(folder, *args):
    env = mace_env(folder, MACE_SITE_CONFIG="none", MACE_FOLDER_SETTINGS="none")
    for k in ("PYTHONPATH", "MACE_DEV_FAKE_CODES", "MACE_WORKFLOW_ID"):
        env.pop(k, None)
    p = subprocess.run([sys.executable, str(MACE_CLI), *args], cwd=str(folder), env=env, stdin=subprocess.DEVNULL,
                       capture_output=True, text=True, timeout=300)
    return p.returncode, p.stdout, p.stderr


def _spec(folder, sequence, steps, version=2):
    """A CIF-start spec in ``folder`` (the diamond of the example suite); its path."""
    (folder / "in").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(DIAMOND, folder / "in" / DIAMOND.name)
    path = folder / "spec.json"
    path.write_text(json.dumps({"version": version, "inputs": {"type": "cif", "files": ["in/" + DIAMOND.name]},
                                "sequence": sequence, "steps": steps}))
    return path


def _plan(folder, spec, *flags):
    """The plan `--write-plan --json` writes with ``flags``: (plan, stderr)."""
    rc, out, err = _mace(folder, "workflow", "--spec", str(spec), *flags, "--write-plan", "--json")
    assert rc == 0, (out, err)
    return json.loads(open(json.loads(out)["plan_file"]).read()), err


def _check(folder, spec, *flags):
    """The check's JSON (no --write-plan) with ``flags``: (rc, document, stderr)."""
    rc, out, err = _mace(folder, "workflow", "--spec", str(spec), *flags, "--json")
    return rc, json.loads(out or "{}"), err


def _error_line(err):
    """The one Error line on stderr (a python without ASE prints its own warning line before it)."""
    (line,) = [x for x in err.splitlines() if x.startswith("Error: ")]
    return line


# --- 1 ---------------------------------------------------------------------------------------------------------------

def test_step_code_fills_the_steps_code(tmp_path):
    spec = _spec(tmp_path, ["OPT", "SP"], {})
    rc, doc, err = _check(tmp_path, spec, "--step-code", "SP_2=qe")
    assert rc == 0, err
    assert doc["steps"]["SP_2"]["code"] == "qe" and doc["steps"]["OPT_1"]["code"] == "crystal"
    plan, _ = _plan(tmp_path / "w", _spec(tmp_path / "w", ["OPT", "SP"], {}), "--step-code", "SP_2=qe")
    assert plan["plan_version"] == 2
    assert plan["step_configurations"]["SP_2"] == {"code": "qe", "calculation_type": "SP"}
    # the spec copy written with the plan holds the filled key, so the plan can be made again from it
    copy = json.loads(next((tmp_path / "w").glob("workflow_configs/spec_*/spec.json")).read_text())
    assert copy["steps"]["SP_2"]["code"] == "qe"


@pytest.mark.parametrize("sequence, steps, flag, value, key, step", [
    (["OPT", "FREQ"], {"OPT_1": {"code": "qe"}}, "--freq-geometry", "direct", "freq_geometry", "FREQ_2"),
    # reoptimize puts the CRYSTAL OPT before the FREQ, which moves up one key (the plan records the answer there)
    (["OPT", "FREQ"], {"OPT_1": {"code": "qe"}}, "--freq-geometry", "reoptimize", "freq_geometry", "FREQ_3"),
    (["MD", "SP"], {"MD_1": {"code": "lammps"}, "SP_2": {"code": "qe"}}, "--md-supercell", "stop", "md_supercell",
     "SP_2"),
    (["OPT", "SP"], {"SP_2": {"code": "qe"}}, "--handoff-dispersion-drop", "drop", "dispersion_drop", "SP_2"),
    (["MD", "MD2"], {"MD_1": {"code": "lammps", "options": {"lammps.supercell": [3, 3, 3]}},
                     "MD2_2": {"code": "lammps"}}, "--lammps-supercell-from", "parent", "lammps_supercell", "MD2_2"),
])
def test_each_handoff_flag_fills_its_key(tmp_path, sequence, steps, flag, value, key, step):
    plan, _ = _plan(tmp_path, _spec(tmp_path, sequence, steps), flag, value)
    assert plan["step_configurations"][step]["handoff"][key] == value


def test_frame_fills_its_key(tmp_path):
    spec = _spec(tmp_path, ["MD", "SP"], {"MD_1": {"code": "lammps"}, "SP_2": {"code": "qe"}})
    plan, _ = _plan(tmp_path, spec, "--frame", "last", "--md-supercell", "use")
    assert plan["step_configurations"]["SP_2"]["handoff"] == {"frame": "last", "md_supercell": "use"}


def test_an_answered_ask_shows_the_flags_value(tmp_path):
    spec = _spec(tmp_path, ["MD", "SP"], {"MD_1": {"code": "lammps"}, "SP_2": {"code": "qe"}})
    rc, doc, err = _check(tmp_path, spec, "--md-supercell", "stop")
    assert rc == 0, err
    asks = {a["id"]: a for a in doc["steps"]["SP_2"]["handoff"]["asks"]}
    assert asks["md_supercell"]["answered"] == "stop"


# --- 2 ---------------------------------------------------------------------------------------------------------------

def test_the_steps_own_value_wins(tmp_path):
    spec = _spec(tmp_path, ["OPT", "FREQ"], {"OPT_1": {"code": "qe"},
                                             "FREQ_2": {"handoff": {"freq_geometry": "direct"}}})
    plan, _ = _plan(tmp_path, spec, "--freq-geometry", "reoptimize")
    assert plan["workflow_sequence"] == ["OPT", "FREQ"]
    assert plan["step_configurations"]["FREQ_2"]["handoff"] == {"freq_geometry": "direct"}
    own = _spec(tmp_path / "c", ["OPT", "SP"], {"SP_2": {"code": "lammps"}})
    rc, doc, err = _check(tmp_path / "c", own, "--step-code", "SP_2=qe")
    assert rc == 0, err
    assert doc["steps"]["SP_2"]["code"] == "lammps"


# --- 3 ---------------------------------------------------------------------------------------------------------------

def test_frame_fills_the_edges_after_an_md_step_only(tmp_path):
    spec = _spec(tmp_path, ["MD", "OPT", "SP"], {"MD_1": {"code": "lammps"}, "OPT_2": {"code": "qe"},
                                                 "SP_3": {"code": "qe"}})
    plan, err = _plan(tmp_path, spec, "--frame", "last", "--md-supercell", "use")
    cfgs = plan["step_configurations"]
    assert cfgs["OPT_2"]["handoff"] == {"frame": "last", "md_supercell": "use"}
    assert "handoff" not in cfgs["SP_3"] and "handoff" not in cfgs["MD_1"]
    assert "Note: --frame" not in err


# --- 4 ---------------------------------------------------------------------------------------------------------------

def test_a_flag_that_applies_nowhere_says_so(tmp_path):
    from mace.workflow import spec as S
    spec = _spec(tmp_path, ["OPT", "SP"], {"SP_2": {"code": "qe"}})
    rc, out, err = _mace(tmp_path, "workflow", "--spec", str(spec), "--md-supercell", "use")
    assert rc == 0, err
    note = "Note: " + S.FLAG_FILLS_NOTHING.format(flag="--md-supercell", why=S.HANDOFF_WHY["md_supercell"])
    assert note == ("Note: --md-supercell applies to no step of this spec (at each step: the step before is not a "
                    "LAMMPS run)")
    assert err.splitlines().count(note) == 1 and note not in out
    plan, err = _plan(tmp_path / "w", _spec(tmp_path / "w", ["OPT", "SP"], {"SP_2": {"code": "qe"}}),
                      "--md-supercell", "use")
    assert "handoff" not in plan["step_configurations"]["SP_2"] and note in err


# --- 5, 6 ------------------------------------------------------------------------------------------------------------

def test_step_code_on_a_version_1_spec_is_s1(tmp_path):
    from mace.workflow import spec as S
    spec = _spec(tmp_path, ["OPT", "SP"], {}, version=1)
    rc, out, err = _mace(tmp_path, "workflow", "--spec", str(spec), "--step-code", "SP_2=qe")
    assert rc == 2
    assert _error_line(err) == "Error: " + S.NEEDS_V2.format(key="SP_2", name="qe")
    assert _error_line(err) == 'Error: steps.SP_2: code qe needs a version 2 spec ("version": 2)'


def test_step_code_of_an_unknown_step(tmp_path):
    spec = _spec(tmp_path, ["OPT", "SP"], {})
    rc, out, err = _mace(tmp_path, "workflow", "--spec", str(spec), "--step-code", "NOPE_9=qe")
    assert rc == 2
    assert _error_line(err) == "Error: steps.NOPE_9: no such step in this spec (steps: OPT_1, SP_2)"
    rc, doc, _ = _check(tmp_path, spec, "--step-code", "NOPE_9=qe")
    assert rc == 2 and doc == {"ok": False, "error": "steps.NOPE_9: no such step in this spec (steps: OPT_1, SP_2)"}


def test_a_template_specs_steps_are_the_templates(tmp_path):
    (tmp_path / "in").mkdir()
    shutil.copyfile(DIAMOND, tmp_path / "in" / DIAMOND.name)
    path = tmp_path / "spec.json"
    path.write_text(json.dumps({"version": 2, "inputs": {"type": "cif", "files": ["in/" + DIAMOND.name]},
                                "template": "opt_sp"}))
    rc, doc, err = _check(tmp_path, path, "--step-code", "SP_2=qe")
    assert rc == 0, err
    assert doc["steps"]["SP_2"]["code"] == "qe"


# --- 7 ---------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("flag, value", [("--step-code", "SP_2=qe"), ("--frame", "last"),
                                         ("--freq-geometry", "direct"), ("--md-supercell", "use"),
                                         ("--handoff-dispersion-drop", "drop"),
                                         ("--lammps-supercell-from", "rule")])
def test_each_flag_goes_with_spec(tmp_path, flag, value):
    rc, out, err = _mace(tmp_path, "workflow", "--list", flag, value)
    assert rc == 2
    assert err.strip().splitlines()[-1].endswith("error: %s goes with --spec" % flag)


def test_bad_flag_values_are_argparse_errors(tmp_path):
    spec = _spec(tmp_path, ["OPT", "SP"], {})
    rc, _, err = _mace(tmp_path, "workflow", "--spec", str(spec), "--step-code", "SP_2")
    assert rc == 2 and "argument --step-code: 'SP_2' is not STEP=CODE (e.g. SP_2=qe)" in err
    rc, _, err = _mace(tmp_path, "workflow", "--spec", str(spec), "--frame", "first")
    assert rc == 2 and "argument --frame: frame rule 'first' is not valid" in err
    rc, _, err = _mace(tmp_path, "workflow", "--spec", str(spec), "--md-supercell", "maybe")
    assert rc == 2 and "argument --md-supercell: invalid choice: 'maybe'" in err
    rc, _, err = _mace(tmp_path, "workflow", "--spec", str(spec), "--step-code", "SP_2=qe", "--step-code", "SP_2=lammps")
    assert rc == 2 and "--step-code names SP_2 twice" in err


# --- 8 ---------------------------------------------------------------------------------------------------------------

def test_md_supercell_answers_s11(tmp_path):
    from mace.codes import handoff as H
    from mace.workflow import spec as S
    body = (["MD", "SP"], {"MD_1": {"code": "lammps"}, "SP_2": {"code": "qe"}})
    spec = _spec(tmp_path, *body)
    rc, out, err = _mace(tmp_path, "workflow", "--spec", str(spec), "--write-plan")
    question = H.MD_SUPERCELL_QUESTION_PLAN.format(parent="LAMMPS", child="QE")
    assert rc == 2 and _error_line(err) == "Error: " + S.SUPERCELL_UNANSWERED.format(key="SP_2", question=question)
    assert not (tmp_path / "workflow_configs").exists()
    plan, _ = _plan(tmp_path, spec, "--md-supercell", "stop")
    assert plan["step_configurations"]["SP_2"]["handoff"] == {"md_supercell": "stop"}


# --- 9 ---------------------------------------------------------------------------------------------------------------

def test_help_lists_the_six_flags(tmp_path):
    rc, out, err = _mace(tmp_path, "workflow", "--help")
    assert rc == 0, err
    for flag in FLAGS:
        assert "\n  %s " % flag in out, flag
    lines = out.splitlines()
    order = [next(i for i, line in enumerate(lines) if line.startswith("  %s " % f)) for f in ("--write-plan",) + FLAGS]
    assert order == sorted(order) and order[1] == order[0] + 2
