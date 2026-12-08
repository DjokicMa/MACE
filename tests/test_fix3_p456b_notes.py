"""F-PVH-CAP-1 (FIX3-P456b row 3; ORCH-DECISIONS D7): the version notes of the selection being set up reach the
surfaces that already show version notes, with one text (round 67: GUI, CLI and MCP in parity).

``offer()`` gave the notes (PV-HQE §7: "SP on QE 7.2 is checked (MACE validates it on QE 7.4.1)" on the form's
``calc_type`` axis), but Setup drew only the code's own note under the Code row (``versions.code_notes``: the
selection's code alone, so the unknown-version note only), and ``mace convert --code`` printed none. Now one
function (``versions.selection_notes``) gives the notes of the code, calculation type, method, dimensionality,
ensemble and spin mode the form or the command sets up: Setup shows them under the Code row (``subject.code_note``,
one sentence each, in the checks' order), ``mace convert --code`` prints them as ``Note:`` lines after its
"Wrote" lines, and MCP's ``setup_code_options`` carries them in its ``note``. With no version known only Q6's note
is shown, as before (Setup and MCP; the CLI prints it in a plan check and a follow-up's banner only).

The CLI runs ``mace_cli`` as a subprocess (``tests/test_cli_code_qe.py``'s child); the form is the in-process
``setup/form`` route on the same CIF (``tests/test_code_opts.py``'s handler); the record is a ``site_detected.json``
beside the child's site file (``tests/test_version_tables.py``'s ``_site``)."""
import json
import shutil

import pytest

from test_cli_code_qe import DIAMOND_CIF, mace
from test_code_opts import _ase, _route
from test_version_tables import _site

#: QE 7.2 with libxc in its build (SCAN is offered, untested there), 7.4.1 (the reference), none
R72 = {"codes": {"qe": {"version": "7.2", "source": "module", "features": ["libxc"]}}}
R741 = {"codes": {"qe": {"version": "7.4.1", "source": "module", "features": ["libxc"]}}}
HEAD = "Note: "


def _sentence(note):
    """A note as Setup's line shows it (``code_setup.add_version_note``): capitalized, one period."""
    return note[:1].upper() + note[1:].rstrip(".") + "."


def _cli(tmp, monkeypatch, record, *extra):
    """(the child's stdout lines, its version note texts) for ``mace convert --code qe --batch --calc-type SP``, the
    site file and record in the new folder ``tmp`` (also this process's record, for the form and MCP)."""
    _ase()                                    # mace convert reads the CIF with ASE (as every CIF case of the suite)
    tmp.mkdir()
    env = _site(tmp, monkeypatch, record)
    work = tmp / "w"
    work.mkdir()
    shutil.copyfile(DIAMOND_CIF, work / "diamond.cif")
    r = mace(env, "convert", "--code", "qe", "--batch", "--calc-type", "SP", "--qe-ecutwfc", "60", *extra,
             "diamond.cif", cwd=work)             # the test's pseudopotentials carry no cutoff hint
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    lines = r.stdout.splitlines()
    return lines, [ln[len(HEAD):] for ln in lines if ln.startswith(HEAD) and "MACE validates it on" in ln]


def _form(tmp, values=None, method=None):
    root = tmp / "gui"
    root.mkdir()
    shutil.copyfile(DIAMOND_CIF, root / "diamond.cif")
    sel = {"code": "qe", "calc_type": "SP", **({"method": method} if method else {})}
    st, form = _route(root, "form", {"selection": sel, "values": values or {}, "path": "diamond.cif",
                                     "host": "setup"})
    assert st == 200, form
    return root, form["subject"]


def _mcp(root, method=None):
    from mace.mcp_server.context import ServerConfig, ToolContext
    from mace.mcp_server.tools import codes as mcp_codes
    args = {"code": "qe", "calc_type": "SP", "structure": "diamond.cif", **({"method": method} if method else {})}
    return mcp_codes.setup_code_options(ToolContext(ServerConfig(root=root)), args)


def test_qe_72_sp_prints_and_shows_the_checked_note(tmp_path, monkeypatch):
    from mace.codes.base import NOTE_UNVALIDATED
    want = NOTE_UNVALIDATED.format(what="SP", code="QE", installed="7.2", status="checked", reference="7.4.1")
    tmp = tmp_path / "r72"
    lines, notes = _cli(tmp, monkeypatch, R72)
    assert notes == [want], lines
    wrote = max(i for i, ln in enumerate(lines) if ln.startswith("Wrote "))
    assert lines.index(HEAD + want) > wrote, lines              # after the Wrote lines, as the record's notes
    root, subj = _form(tmp)
    assert subj["code_note"] == _sentence(want), subj
    answer = _mcp(root)
    assert answer["note"].endswith(subj["code_note"]) and answer["note"].count(subj["code_note"]) == 1, answer


@pytest.mark.parametrize("how", ["flag", "axis"])
def test_a_method_no_check_ran_adds_its_untested_note_in_axis_order(tmp_path, monkeypatch, how):
    from mace.codes.base import NOTE_UNVALIDATED
    sp = NOTE_UNVALIDATED.format(what="SP", code="QE", installed="7.2", status="checked", reference="7.4.1")
    scan = NOTE_UNVALIDATED.format(what="SCAN", code="QE", installed="7.2", status="untested", reference="7.4.1")
    tmp = tmp_path / "r72"
    _, notes = _cli(tmp, monkeypatch, R72, "--method-functional", "SCAN")
    assert notes == [sp, scan]
    if how == "flag":                         # the form's functional value, as the pane posts its field
        root, subj = _form(tmp, values={"method.functional": "SCAN"})
    else:                                     # the method axis, as MCP and a plan post it
        root, subj = _form(tmp, method="SCAN")
        assert _mcp(root, "SCAN")["note"].endswith(subj["code_note"])
    assert subj["code_note"] == " ".join(_sentence(n) for n in (sp, scan)), subj


def test_the_reference_and_no_record_show_no_version_note(tmp_path, monkeypatch):
    """7.4.1: no note on any surface. No record: Q6's sentence alone in Setup and MCP (as before), and no version
    note on the CLI (it prints the unknown-version note only in a plan check and a follow-up's banner)."""
    from mace import codes
    from mace.gui.code_setup import VERSION_SENTENCE
    lines, notes = _cli(tmp_path / "r741", monkeypatch, R741, "--method-functional", "SCAN")
    assert notes == [] and not [ln for ln in lines if "MACE validates it on" in ln], lines
    root, subj = _form(tmp_path / "r741", values={"method.functional": "SCAN"})
    assert "code_note" not in subj, subj
    assert not (_mcp(root, "SCAN")["note"] or "").count("MACE validates it on")
    lines, notes = _cli(tmp_path / "none", monkeypatch, None, "--method-functional", "SCAN")
    assert notes == [] and not [ln for ln in lines if "version is unknown" in ln], lines
    root, subj = _form(tmp_path / "none", values={"method.functional": "SCAN"})
    assert subj["code_note"] == VERSION_SENTENCE.format(code=codes.entry("qe").display_name, reference="7.4.1"), subj


def test_one_function_gives_every_surface_its_notes():
    """``versions.selection_notes``: the version notes of a selection in ``base.CHECKS`` order, the unknown-version
    note left out on request."""
    from mace.codes import versions
    from mace.core.selection import OfferContext, PartialSelection
    sel = PartialSelection(code="qe", calc_type="SP", method="SCAN", dimensionality=3)
    got = versions.selection_notes(sel, OfferContext(versions={"qe": "7.2"}, spin_mode="collinear"))
    assert [n.split(" on QE")[0] for n in got] == ["SP", "SCAN"], got
    assert versions.selection_notes(sel, OfferContext(), unknown=False) == ()
    assert len(versions.selection_notes(sel, OfferContext())) == 1
