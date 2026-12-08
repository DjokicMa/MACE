"""MCP's ``setup_code_*`` take the hand-off answers ``mace next`` and GUI Setup take (F456-124, QL-NEXT-c's third
leftover; FIX-P456g3): ``frame``, ``freq_geometry`` and ``md_supercell`` beside g2's ``dispersion_drop``, from one
vocabulary (``mace.codes.handoff.HANDOFF_ANSWERS``, the flags of ``mace.codes.next.HANDOFF_FLAGS``).

The real tool call on a LAMMPS MD run (the recorded ``h5-hBN-md``, a supercell frame) into QE: without an answer the
MD supercell question stops with ``mace next``'s own text (``tests/test_cli_next.py::test_md_frame_and_supercell``
runs the CLI side); ``md_supercell`` = ``use`` writes it, the command naming the flag."""
import pytest

from mace.codes.handoff import HANDOFF_ANSWERS, MD_SUPERCELL_STOP

from test_rejoin_routes import _ase, _ok, mcp  # noqa: F401  (the fixture)


def test_the_tools_take_the_hand_off_answers(mcp):
    c, _ = mcp
    tools = {t["name"]: t for t in c.request("tools/list")["result"]["tools"]}
    for name in ("setup_code_options", "setup_code_preview", "setup_code_write"):
        props = tools[name]["inputSchema"]["properties"]
        for key in ("freq_geometry", "md_supercell", "dispersion_drop"):
            assert props[key]["enum"] == list(HANDOFF_ANSWERS[key]), (name, key)
        assert props["frame"]["type"] == "string", name


def test_an_md_supercell_frame_into_qe(mcp):
    _ase()
    from mace.codes import parent_run
    from mace.codes.handoff import _supercell_copies, parent_structure
    from mace.core.trajectory import FrameRule
    from test_codes_lammps_read import assemble
    c, root = mcp
    out = assemble("h5-hBN-md", root / "md")
    s, _, _ = parent_structure(parent_run.handle(out, "x", "lammps"), frame=FrameRule("last"))
    m = _supercell_copies(s)
    assert m > 1
    run = str(out.relative_to(root))
    args = {"code": "qe", "structure": run, "calc_type": "SP", "frame": "last"}
    stop = c.call("setup_code_preview", args)
    assert stop["isError"] and MD_SUPERCELL_STOP.format(m=m, child="QE") in stop["content"][0]["text"], stop
    use = _ok(c.call("setup_code_preview", dict(args, md_supercell="use")))
    assert "--md-supercell use" in use["command"] and "--frame last" in use["command"], use["command"]
