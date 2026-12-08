"""F-PVH-CAP-1 (FIX3-P456b row 3; ORCH-DECISIONS D7) in Firefox and Chromium: QE Setup's line under the Code row
(``#su-code-version``, R456-F-8's placement) holds the version notes of the selection being set up.

With a site record naming QE 7.2 (libxc in its build), the SP pane on the suite's diamond says "SP on QE 7.2 is
checked (MACE validates it on QE 7.4.1)."; with the functional set to SCAN (a libxc functional no check ran on 7.2)
the line adds "SCAN on QE 7.2 is untested (MACE validates it on QE 7.4.1)." after it; with a record naming QE 7.4.1
(the reference) the pane has no line. Before, the line held the unknown-version note only, so these notes reached
no surface (PV-HQE §7's DOM probe). Expected sentences are formed from ``base.NOTE_UNVALIDATED`` and the version
table's reference, the record is rewritten between the steps (``versions.stored`` reads it on each request)."""
import json
import shutil

import pytest

import guiharness as H
import p4util as U
import submit_util as SU
from test_setup_code_switch import DIAMOND, changed, code_pane

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")

REPO = H.REPO_ROOT
BROWSERS = ["firefox", "chromium"]
LINE = """const e = document.getElementById('su-code-version'), s = document.getElementById('su-s1');
    return e && s ? [e.textContent, !!(e.compareDocumentPosition(s) & Node.DOCUMENT_POSITION_FOLLOWING)] : null"""
GONE = """const s = window.__mace.setup.state(), c = s && s.code;
    return c && c.form && document.getElementById('su-s1') && !document.getElementById('su-code-version')"""


def _record(cfg, version):
    (cfg / "site_detected.json").write_text(json.dumps({"schema": "mace.site_detected/1", "codes": {
        "qe": {"version": version, "source": "module", "features": ["libxc"]}}, "pinned": {}}) + "\n",
        encoding="utf-8")


@pytest.fixture(scope="module", params=BROWSERS)
def app(request, tmp_path_factory):
    tmp = tmp_path_factory.mktemp(f"vline_{request.param}")
    pseudo = tmp / "pseudo"
    pseudo.mkdir()
    cfg = tmp / "cfg"
    cfg.mkdir()
    (cfg / "site.toml").write_text("", encoding="utf-8")
    _record(cfg, "7.2")
    s = SU.Served(tmp, MACE_SITE_CONFIG=str(cfg / "site.toml"), MACE_QE_PSEUDO_ROOT=str(pseudo))
    shutil.copyfile(DIAMOND, s.root / DIAMOND.name)
    drv = None
    try:
        drv = H.firefox(1280, 800) if request.param == "firefox" else H.chromium(1280, 800)
        H.load(drv, s.base)
        H.wait(drv, "return !!window.MACE.fileByPath(arguments[0])", 30, DIAMOND.name)
        yield drv, s, cfg, request.param
    finally:
        if drv is not None:
            drv.quit()
        s.stop()
        import os
        for d, _, names in os.walk(pseudo):        # the unpacked families are read-only (tests/conftest.py)
            os.chmod(d, 0o755)
            for n in names:
                os.chmod(os.path.join(d, n), 0o644)


def _sentence(what, installed, status):
    from mace.codes.base import NOTE_UNVALIDATED
    ref = json.loads((REPO / "mace" / "codes" / "qe" / "versions.json").read_text(encoding="utf-8"))["reference"]
    note = NOTE_UNVALIDATED.format(what=what, code="QE", installed=installed, status=status, reference=ref)
    return note[:1].upper() + note[1:] + "."


def test_the_line_under_the_code_row_holds_the_selection_s_version_notes(app):
    drv, srv, cfg, browser = app
    U.reset(drv)
    _record(cfg, "7.2")
    f = code_pane(drv, DIAMOND.name, calc_type="SP")
    sp = _sentence("SP", "7.2", "checked")
    got = H.wait(drv, LINE, 60)
    assert got == [sp, True], got                     # under the Code row, above 1 Structure
    U.shot(drv, f"vline_qe72_sp_{browser}")
    fn = next(x for x in f["fields"] if x["key"] == "method.functional")   # the list's options are its indices
    f = changed(drv, "method.functional", str([ch["value"] for ch in fn["choices"]].index("SCAN")))
    assert f["values"]["method.functional"] == "SCAN", f["values"]
    want = sp + " " + _sentence("SCAN", "7.2", "untested")
    got = H.wait(drv, "const e = document.getElementById('su-code-version'); return e && e.textContent === arguments[0] "
                      "? e.textContent : null", 60, want)
    assert got == want, got
    assert H.wait(drv, LINE, 10) == [want, True]
    U.shot(drv, f"vline_qe72_scan_{browser}")
    _record(cfg, "7.4.1")
    U.reset(drv)
    code_pane(drv, DIAMOND.name, calc_type="SP")
    assert H.wait(drv, GONE, 60), "no version line on the reference build"
    U.no_errors(drv)


def test_spin_polarization_off_adds_the_closed_spin_note(app):
    """F3-V1-1 (V1-FIX3-P456): with spin polarization off (QE's closed spin mode, untested before 7.4.1) the line adds
    "The closed spin mode on QE 7.2 is untested (MACE validates it on QE 7.4.1)." after the SP sentence; on again, it
    goes."""
    drv, srv, cfg, browser = app
    U.reset(drv)
    _record(cfg, "7.2")
    code_pane(drv, DIAMOND.name, calc_type="SP")
    sp = _sentence("SP", "7.2", "checked")
    assert H.wait(drv, LINE, 60) == [sp, True]
    f = changed(drv, "spin.polarized", False)
    assert f["values"]["spin.polarized"] is False, f["values"]
    want = sp + " " + _sentence("the closed spin mode", "7.2", "untested")
    got = H.wait(drv, "const e = document.getElementById('su-code-version'); return e && e.textContent === arguments[0] "
                      "? e.textContent : null", 60, want)
    assert got == want, got
    U.shot(drv, f"vline_qe72_closed_{browser}")
    changed(drv, "spin.polarized", True)
    assert H.wait(drv, "const e = document.getElementById('su-code-version'); return e && e.textContent === arguments[0] "
                       "? e.textContent : null", 60, sp) == sp
    U.no_errors(drv)
