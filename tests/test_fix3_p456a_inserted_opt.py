"""FIX3-P456a, row F-PXH-2: the OPT the plan puts before a FREQ takes the FREQ's resources.

The OPT the plan puts before a FREQ whose geometry comes from another code (the mixed-code contract
§4.5) runs the FREQ's method (decision 4), so it takes the FREQ's resources: in the check's summary (origins
"spec (FREQ_n)", the form TAU's resources from its SP have), in the plan and in the job script the
``--execute`` writes for it. A FREQ without resources leaves the inserted OPT at the defaults. The spec copy's
round trip gives the same resources. A spec that names the inserted step itself (its key in the check's
output, e.g. OPT2_4) gives that step its own entries (decision 58), whatever else the insert carries; a key
that names no step of the sequence and no inserted step is refused, and the refusal names the inserted steps.

Through ``mace_cli`` with the logging fake SLURM first on PATH (helpers of test_fix3_p456a_first_step.py).
"""
import json
import shutil

import pytest

from test_fix3_p456a_first_step import _check, _cif_spec, _execute, _folder, _json, _mace, _plan

FREQ_RES = {"exclude": "node-[003-004]", "walltime": "5:00:00"}


# --- 2. F-PXH-2: the OPT put before a FREQ --------------------------------------------------------------------------

def _chain(freq=None, extra=None):
    steps = {"MD_1": {"code": "lammps"}, "OPT_2": {"code": "qe", "handoff": {"md_supercell": "use"}}}
    if freq:
        steps["FREQ_4"] = freq
    steps.update(extra or {})
    return _cif_spec(["MD", "OPT", "SP", "FREQ"], steps)


def _exclusions(cfg):
    return {n: (s or {}).get("node_exclusion") for n, s in ((cfg.get("slurm_config") or {}).get("scripts")
                                                             or {}).items()}


def _generator_lines(d, wid, step):
    text = (d / f".mace_context_{wid}" / "workflow_scripts" / f"submitcrystal23_{step}.sh").read_text()
    return [l for l in text.splitlines() if l.startswith(("echo '#SBATCH --exclude=", "time=", "wall="))]


def test_the_inserted_opt_takes_its_freq_s_resources(tmp_path):
    d, fake, env = _folder(tmp_path, "freq", _chain({"resources": FREQ_RES}))
    steps = _check(d, env)
    opt, freq = steps["OPT2_4"], steps["FREQ_5"]
    assert opt["inserted_for"] == "FREQ_5"
    assert opt["resources"]["walltime"] == freq["resources"]["walltime"] == "5:00:00"
    assert opt["origins"]["walltime"] == "spec (FREQ_5)"
    plan_file, wid = _plan(d, env)
    cfgs = json.loads(plan_file.read_text())["step_configurations"]
    assert set(_exclusions(cfgs["OPT2_4"]).values()) == {"node-[003-004]"}
    assert set(_exclusions(cfgs["FREQ_5"]).values()) == {"node-[003-004]"}
    assert cfgs["OPT2_4"]["slurm_config"]["resources"]["walltime"] == "5:00:00"
    pytest.importorskip("ase", reason="mace workflow reads the CIF with ASE (mace convert --code lammps)")
    _execute(d, env, plan_file)
    # the job script the inserted OPT is generated from carries the FREQ's exclusion and walltime lines
    assert "echo '#SBATCH --exclude=node-[003-004]' >> $1.sh" in _generator_lines(d, wid, "opt2_4")
    assert _generator_lines(d, wid, "opt2_4") == _generator_lines(d, wid, "freq_5")


def test_a_freq_without_resources_leaves_the_inserted_opt_at_the_defaults(tmp_path):
    d, fake, env = _folder(tmp_path, "plain", _chain())
    opt = _check(d, env)["OPT2_4"]
    assert opt["inserted_for"] == "FREQ_5"
    assert not [k for k, v in opt["origins"].items() if str(v).startswith("spec")]
    plan_file, wid = _plan(d, env)
    cfgs = json.loads(plan_file.read_text())["step_configurations"]
    assert set(_exclusions(cfgs["OPT2_4"]).values()) == {None}
    assert cfgs["OPT2_4"]["slurm_config"]["resources"]["walltime"] == "7-00:00:00"     # CRYSTAL's OPT default
    copy = json.loads((d / "workflow_configs" / f"spec_{wid[len('workflow_'):]}" / "spec.json").read_text())
    assert "OPT2_4" not in copy["steps"]          # the spec copy keeps its steps as without this row


def test_the_spec_copy_round_trip_gives_the_same_resources(tmp_path):
    d, fake, env = _folder(tmp_path, "rt", _chain({"resources": FREQ_RES}))
    plan_file, wid = _plan(d, env)
    first = json.loads(plan_file.read_text())["step_configurations"]
    copy = d / "workflow_configs" / f"spec_{wid[len('workflow_'):]}" / "spec.json"
    shutil.copyfile(copy, d / "copy.json")
    again_file, _ = _plan(d, env, "copy.json")
    again = json.loads(again_file.read_text())["step_configurations"]
    assert list(again) == list(first)
    for key in first:
        assert again[key].get("slurm_config") == first[key].get("slurm_config"), key
        assert again[key].get("resources") == first[key].get("resources"), key


def test_a_spec_that_names_the_inserted_opt_sets_it(tmp_path):
    # the FREQ carries an SCF key, so the insert gives the OPT entries of its own (decision 4): the user's own
    # entry for OPT2_4 is still the one that sets the OPT's resources
    own = {"exclude": "node-[009]", "walltime": "9:00:00"}
    freq = {"resources": FREQ_RES, "overrides": {"tolerance_modifications": {"custom_tolerances": {"TOLDEE": 9}}}}
    d, fake, env = _folder(tmp_path, "own", _chain(freq, {"OPT2_4": {"resources": own}}))
    opt = _check(d, env)["OPT2_4"]
    assert opt["resources"]["walltime"] == "9:00:00" and opt["origins"]["walltime"] == "spec"
    plan_file, wid = _plan(d, env)
    cfgs = json.loads(plan_file.read_text())["step_configurations"]
    assert set(_exclusions(cfgs["OPT2_4"]).values()) == {"node-[009]"}
    assert set(_exclusions(cfgs["FREQ_5"]).values()) == {"node-[003-004]"}


@pytest.mark.parametrize("key", ["OPT2_3", "FREQ_5"])
def test_a_key_of_no_step_names_the_inserted_steps(tmp_path, key):
    stray = {key: {"resources": {"walltime": "1:00:00"}}}
    d, fake, env = _folder(tmp_path, "bad", _chain({"resources": FREQ_RES}, stray))
    p = _mace(d, env, "workflow", "--spec", "spec.json", "--json")
    assert p.returncode == 2, p.stdout[-3000:] + p.stderr[-3000:]
    assert _json(p)["error"] == (f"steps {key} are not in the sequence (its steps: MD_1, OPT_2, SP_3, FREQ_4; and "
                                 f"OPT2_4, the OPT MACE puts before FREQ)")



def test_a_named_inserted_opt_with_part_of_the_resources_keeps_the_freq_s_others(tmp_path):
    # the user's own fields win, every field the entry does not name stays the FREQ's (D3 with decision 58)
    freq = {"resources": dict(FREQ_RES, ntasks=48)}
    d, fake, env = _folder(tmp_path, "part", _chain(freq, {"OPT2_4": {"resources": {"walltime": "9:00:00"}}}))
    opt = _check(d, env)["OPT2_4"]
    assert (opt["resources"]["walltime"], opt["resources"]["ntasks"]) == ("9:00:00", 48)
    assert (opt["origins"]["walltime"], opt["origins"]["ntasks"]) == ("spec", "spec (FREQ_5)")
    plan_file, wid = _plan(d, env)
    cfgs = json.loads(plan_file.read_text())["step_configurations"]
    assert set(_exclusions(cfgs["OPT2_4"]).values()) == {"node-[003-004]"}
    assert cfgs["OPT2_4"]["slurm_config"]["resources"]["ntasks"] == 48
    assert cfgs["OPT2_4"]["slurm_config"]["resources"]["walltime"] == "9:00:00"
    pytest.importorskip("ase", reason="mace workflow reads the CIF with ASE (mace convert --code lammps)")
    _execute(d, env, plan_file)
    script = (d / f".mace_context_{wid}" / "workflow_scripts" / "submitcrystal23_opt2_4.sh").read_text().splitlines()
    assert "echo '#SBATCH --exclude=node-[003-004]' >> $1.sh" in script
    assert "echo '#SBATCH --ntasks=48' >> $1.sh" in script
