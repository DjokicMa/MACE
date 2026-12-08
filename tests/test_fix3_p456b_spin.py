"""F3-V1-1 (= F-PVH-SPIN-CTX, V1-FIX3-P456) and F3-V1-3 (FIX3-P456b): the version notes of Setup, ``mace convert
--code`` and MCP for the spin mode and a functional's own spelling.

F3-V1-1: QE's table has a ``spin_mode:closed`` row (untested before 7.4.1), but Setup (``code_setup.resolve``) and
``mace convert`` (``cli.version_context``) built their offer context with no spin mode, so a closed-spin setup
(``spin.polarized`` false, the generic setting "collinear spin-polarized calculation") showed no note there. The spin
mode now comes from the resolved ``spin.polarized`` value through the one shared function
(``versions.selection_notes``): closed when it is false, collinear when true (no row, so no note).

F3-V1-3: Setup's line and MCP's note capitalized the first letter of each note, so a note that starts with a
functional's own name read "VdW-DF2 on QE 7.2 …" (also "R2SCAN", "OptB88-vdW"); the name keeps its spelling, and a
note that starts with an ordinary word still starts with a capital ("The closed spin mode …").

The CLI runs ``mace_cli`` as a subprocess; the form is the in-process ``setup/form`` route; MCP is the real tool
call (``setup_code_preview``, whose ``notes`` are the CLI's ``Note:`` lines, and ``setup_code_options``)."""
import pytest

from test_fix3_p456b_notes import R72, R741, _cli, _form, _mcp

CLOSED = "the closed spin mode on QE 7.2 is untested (MACE validates it on QE 7.4.1)"


def _closed_sentence():
    return CLOSED[:1].upper() + CLOSED[1:] + "."


def test_mace_convert_prints_the_closed_spin_note(tmp_path, monkeypatch):
    _, notes = _cli(tmp_path / "off", monkeypatch, R72, "--no-spin-polarized")
    assert CLOSED in notes, notes
    _, notes = _cli(tmp_path / "on", monkeypatch, R72, "--spin-polarized")
    assert not [n for n in notes if "spin mode" in n], notes
    _, notes = _cli(tmp_path / "ref", monkeypatch, R741, "--no-spin-polarized")
    assert notes == [], notes


def test_setup_shows_the_closed_spin_note_and_mcp_says_it(tmp_path, monkeypatch):
    from mace.mcp_server.context import ServerConfig, ToolContext
    from mace.mcp_server.tools import codes as mcp_codes
    tmp = tmp_path / "r72"
    _cli(tmp, monkeypatch, R72)                 # the record, also this process's
    root, subj = _form(tmp, values={"spin.polarized": False})
    assert _closed_sentence() in subj["code_note"], subj
    assert subj["code_note"].index("SP on QE 7.2") < subj["code_note"].index("The closed spin mode"), subj
    (tmp / "on").mkdir()
    root2, subj2 = _form(tmp / "on", values={"spin.polarized": True})
    assert "spin mode" not in subj2["code_note"], subj2
    preview = mcp_codes.setup_code_preview(ToolContext(ServerConfig(root=root)), {
        "code": "qe", "calc_type": "SP", "structure": "diamond.cif", "values": {"spin_polarized": False,
                                                                                "qe_ecutwfc": 60}})   # MCP's names
    assert CLOSED in preview["notes"], preview["notes"]
    assert "spin mode" not in (_mcp(root2)["note"] or "")


@pytest.mark.parametrize("name", ["vdW-DF2", "r2SCAN", "optB88-vdW"])
def test_a_functional_keeps_its_own_spelling(tmp_path, monkeypatch, name):
    tmp = tmp_path / "r72"
    _cli(tmp, monkeypatch, R72)
    root, subj = _form(tmp, method=name)
    assert subj["code_note"].startswith("SP on QE 7.2 is checked"), subj
    assert " %s on QE 7.2 is untested (MACE validates it on QE 7.4.1)." % name in subj["code_note"], subj
    assert _mcp(root, name)["note"].endswith(subj["code_note"])
