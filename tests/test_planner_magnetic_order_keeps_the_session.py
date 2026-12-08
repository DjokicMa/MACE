"""The workflow planner's Magnetic order question takes every choice of the folder form: an answer is the plan's
rule (``plan["magnetic"]``, MAG-SPEC §12.2) and the planner's earlier answers are kept. ``mace workflow --interactive``
as a subprocess with piped answers, in the plan-only form ``tests/test_mag_f_planner.py`` uses.

The GUI's workflow builder offers no Magnetic order (its step form has none), and no MCP tool plans a workflow (the
setup tools write orderings with ``mace convert``)."""
import json

import pytest

from test_mag_f_planner import HEAD, PROMPT, TAIL, _plan, _plans

pytest.importorskip("ase", reason="mace convert reads CIF files with ASE")
pytest.importorskip("spglib", reason="the question reads the structure's elements with the converter's reader")


@pytest.mark.parametrize("choice,answers,ids", [("2", [], ["NM"]), ("3", ["n"], ["FM"]),
                                                ("4", ["2", "all", "n", "n"], ["AFM-1", "AFM-2"])])
def test_a_choice_is_the_plans_rule(tmp_path, choice, answers, ids):
    p, work = _plan(tmp_path, ["NiO.cif"], HEAD + [choice] + answers + (TAIL[:2] + ["3"] + TAIL[2:] if len(ids) > 1 else TAIL))
    out = p.stdout + p.stderr
    assert p.returncode == 0, out[-3000:]
    assert len(_plans(work)) == 1, out[-3000:]
    plan = json.loads(_plans(work)[0].read_text())
    assert "magnetic" not in json.dumps(plan["cif_conversion_config"])
    assert list(plan["magnetic"]["structures"]["NiO"]["branches"].values()) == ids
    assert p.stdout.count(PROMPT) == 1, p.stdout[-3000:]


def test_the_question_lists_every_choice(tmp_path):
    p, _work = _plan(tmp_path, ["NiO.cif"], HEAD + [""] + TAIL)
    assert p.returncode == 0, (p.stdout + p.stderr)[-3000:]
    lines = p.stdout.splitlines()
    start = next(k for k, x in enumerate(lines) if "can carry a magnetic moment" in x)
    assert lines[start + 1:start + 7] == ["  1: Not set (spin-polarized, no starting pattern)",
                                          "  2: Nonmagnetic (no spin)", "  3: Ferromagnetic",
                                          "  4: Antiferromagnetic", "  5: Ferrimagnetic",
                                          "  6: Custom (not available: one structure at a time)"], lines[start:start + 9]
    assert "(not available in a workflow yet)" not in p.stdout


def test_no_gui_or_mcp_route_plans_a_workflow_with_a_magnetic_order():
    """The one rule on the other routes: no workflow or job tool of the MCP server takes a magnetic value (the tools
    that do write decks through mace convert, as magnetic_orderings says), and the GUI's workflow builder has no
    Magnetic order of its own."""
    from mace.gui import workflow_build
    from mace.mcp_server.registry import Registry
    from mace.mcp_server.tools import register_all
    reg = Registry()
    register_all(reg)
    assert "magnetic_orderings" in reg.names()
    takes = sorted(t.name for t in reg.tools() if any("magnetic" in k for k in t.schema.get("properties", {})))
    assert takes and all(n.startswith("setup_") for n in takes), takes
    text = open(workflow_build.__file__, encoding="utf-8").read()
    assert "magnetic_order" not in text and "ask_magnetic_order" not in text
