"""F456-210's rest: the Expert session of a CRYSTAL step after another code's step starts from the deck the hand-off
writes (``handoff_in.write_deck``) from the plan's input structure with CRYSTAL's own default method, not from a
template. At planning time the step before it has not run, so that run's geometry replaces the input structure's
later; the planner says so in one line. Before: "No real D12 found, using minimal template" (a 5 A cube of one carbon
atom), so the session showed a structure and a method that were not the plan's. The piped plan is
``tests/test_int_fix_p456_planner.py``'s: water.cif, OPT, OPT2 in Quantum ESPRESSO, SP in CRYSTAL at Expert level."""
from test_int_fix_p456_planner import EXPERT_AFTER_QE, _plan


def test_the_expert_session_after_another_codes_step_starts_from_the_input_structure(tmp_path):
    p, _ = _plan(tmp_path, EXPERT_AFTER_QE)
    out = " ".join((p.stdout + p.stderr).split())
    assert "Traceback" not in out, out[-3000:]
    assert "No real D12 found, using minimal template" not in out, out[-3000:]
    from mace.codes.crystal.handoff_in import PLAN_SAMPLE
    assert PLAN_SAMPLE.format(cif="water.cif", method="HSE06-D3") in out, out[-3000:]
    sample = sorted(tmp_path.glob("workflow_temp/expert_config_sp/sample.d12"))
    assert len(sample) == 1, sorted(str(x) for x in tmp_path.rglob("sample*.d12"))
    lines = [x.strip() for x in sample[0].read_text().splitlines()]
    assert lines[1] == "MOLECULE", lines[:6]                  # water: a molecule, as the hand-off detects it
    assert sorted(int(x.split()[0]) % 100 for x in lines[4:4 + int(lines[3])]) == [1, 8]   # H and O, unique atoms
    assert "HSE06-D3" in lines and "SPIN" in lines, lines    # CRYSTAL's default method (cif2d12's preset), not lower


#: CIF input; template 9 OPT, SP (CRYSTAL only); the CIF conversion customized at level 1 (Basic): functional 2
#: (PBE0), the default basis set, D3 yes; the one resources question; SP's code 1 (CRYSTAL) at level 3 (Expert),
#: whose child's answers run out
PBE0_EXPERT = ["", "", "9", "OPT", "SP", "done", "no", "1", "2", "", "", "", "1", "3"]


def test_the_expert_sample_takes_the_method_the_plan_converts_the_cif_with(tmp_path):
    """F456-V2F-2: a plan whose CIF conversion names a method other than CRYSTAL's default (PBE0 with D3) gives its
    Expert sample at that method, as a follow-up defaults to its parent's values; before, the sample was always at
    HSE06-D3 whatever the plan converted with."""
    p, _ = _plan(tmp_path, PBE0_EXPERT)
    out = " ".join((p.stdout + p.stderr).split())
    assert "Traceback" not in out, out[-3000:]
    assert "Method: DFT/PBE0" in out and "Dispersion: Yes" in out, out[-3000:]      # the plan's conversion
    assert "Expert sample: the deck written from water.cif with PBE0-D3 (the plan's CIF conversion method)" in out, \
        out[-3000:]
    sample = sorted(tmp_path.glob("workflow_temp/expert_config_sp/sample.d12"))
    assert len(sample) == 1, sorted(str(x) for x in tmp_path.rglob("sample*.d12"))
    lines = [x.strip() for x in sample[0].read_text().splitlines()]
    assert lines[1] == "MOLECULE" and "SPIN" in lines, lines
    assert "PBE0-D3" in lines and "HSE06-D3" not in lines, lines
