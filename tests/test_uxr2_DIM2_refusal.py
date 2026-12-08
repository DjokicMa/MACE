"""A refused piped answer before a CRYSTAL step's Expert sample (U4-V1-1; Rule B, S-71).

After another code's step the planner writes the Expert sample in its own process (``handoff_in.plan_sample``, which
runs ``mace convert``'s conversion with its output captured). Before: an answer the planner refused (here "x" at the
SP step's customization level) stopped that conversion inside the capture, so ``mace workflow`` ended with exit
status 2 and no line saying why, after writing the sample's options file and CIF. Now the planner says the refused
answer and stops before the sample, and nothing is written after the refusal; a stop inside the captured conversion
says its lines.
"""
import contextlib
import io
from pathlib import Path

import pytest

from test_int_fix_p456_planner import WATER, _plan

#: water.cif; template 9 OPT, OPT (OPT2), SP; the default CIF conversion and the one resources question; OPT2's code
#: 2 (Quantum ESPRESSO) with its defaults and its edge's dispersion question; SP's code 1 (CRYSTAL); "x" refused at
#: SP's customization level, then 3 (Expert)
REFUSED_LEVEL = ["", "", "9", "OPT", "OPT", "SP", "done", "", "", "2", "", "", "", "x", "3"]


def test_a_refused_answer_before_the_expert_sample_is_said_and_nothing_is_written_after_it(tmp_path):
    p, steps = _plan(tmp_path, REFUSED_LEVEL)
    assert p.returncode == 2, (p.stdout + p.stderr)[-3000:]
    assert "Traceback" not in p.stdout + p.stderr
    refused = [x for x in p.stderr.splitlines() if x.startswith('mace workflow: answer 14 "x" was refused at "')]
    assert len(refused) == 1 and "customization level" in refused[0], p.stderr
    assert "mace workflow: 1 piped answer was refused, so the answers after it are out of step with the questions" \
        in p.stderr, p.stderr
    assert steps is None
    expert = tmp_path / "workflow_temp" / "expert_config_sp"
    assert not expert.exists() or not [x for x in expert.rglob("*") if x.is_file()], sorted(expert.rglob("*"))


def test_a_stop_inside_the_captured_conversion_says_its_lines(tmp_path, monkeypatch):
    pytest.importorskip("ase")
    import builtins
    from mace.codes.crystal import handoff_in
    from mace.codes.crystal.d12 import menu_nav
    # the run's state is this test's own (put back at its end): no other test sees its command or its refusal
    monkeypatch.setattr(builtins, "input", builtins.input)
    for name, value in (("COMMAND", menu_nav.COMMAND), ("REFUSED", []), ("_RUN", [False]), ("_ANSWERS", [0]),
                        ("_LAST_READ", [None]), ("WROTE", [])):
        monkeypatch.setattr(menu_nav, name, value)
    monkeypatch.setattr(menu_nav, "stdin_is_terminal", lambda: False)
    menu_nav.set_command("mace workflow")
    menu_nav.stop_if_out_of_step(1, "Pick one", "1 or 2")          # a refused answer of the caller's run
    err = io.StringIO()
    with contextlib.redirect_stderr(err), pytest.raises(SystemExit) as stop:
        handoff_in.plan_sample(Path(WATER), "SP", tmp_path / "s")
    assert stop.value.code == 2
    said = err.getvalue()
    assert 'was refused at "Pick one"' in said and "mace workflow: 1 piped answer was refused" in said, said
