"""The rejoin setting's rows in GUI Setup and Settings, and the dispersion choice on the workflow builder's link, in
Firefox and Chromium (FIX-P456g: F456-68 routes (4) and (6), R456-E-4 = F456-159; decision 58).

1. QE Setup on ``water_neg.cif`` (a molecule): the Structure section shows "Atoms across a cell boundary" with its
   default line "Default 1 - touching · MACE"; picking off puts ``--rejoin off`` in the command the pane shows. Its
   label fits its column under DejaVu Sans and under Noto Sans (the F456-13 font class: scrollWidth <= clientWidth).
2. Settings › Calculation defaults' "Atoms across a cell boundary" is the row's default, named so.
3. CRYSTAL Setup on the same CIF as a MOLECULE deck: the same row; off writes ``"rejoin": "off"`` into the settings
   file and changes the deck.
4. The builder's link from the suite's CRYSTAL HSEsol-3c SP (``SOD_sp.d12``) to a QE OPT drops the D3 correction (the
   CLI's banner line): the link shows the Dispersion choice; refuse refuses the link with mace convert's reason.

Expected texts are the server's (the form's default lines, ``mace.codes.handoff``'s verdict), read at test time."""
import shutil

import pytest

import guiharness as H
import p4util as U
import submit_util as SU
from test_setup_code_switch import changed, code_pane, form

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")

REPO = H.REPO_ROOT
WATER = REPO / "tests" / "data" / "whole" / "water_neg.cif"
SOD = REPO / "examples" / "suite" / "1-porous" / "SOD" / "SP" / "SOD_sp.d12"
BROWSERS = ["firefox", "chromium"]
FONTS = ["DejaVu Sans", "Noto Sans"]


@pytest.fixture(scope="module", params=BROWSERS)
def app(request, tmp_path_factory):
    tmp = tmp_path_factory.mktemp(f"rejoin_{request.param}")
    pseudo = tmp / "pseudo"
    pseudo.mkdir()
    s = SU.Served(tmp, MACE_SITE_CONFIG="none", MACE_QE_PSEUDO_ROOT=str(pseudo))
    shutil.copyfile(WATER, s.root / WATER.name)
    (s.root / "d").mkdir()
    shutil.copyfile(SOD, s.root / "d" / SOD.name)
    drv = None
    try:
        drv = H.firefox(1440, 900) if request.param == "firefox" else H.chromium(1440, 900)
        H.load(drv, s.base)
        H.wait(drv, "return !!window.MACE.fileByPath(arguments[0])", 30, WATER.name)
        yield drv, s, request.param
    finally:
        if drv is not None:
            drv.quit()
        s.stop()
        import os
        for d, _, names in os.walk(pseudo):        # the unpacked families are read-only (tests/conftest.py)
            os.chmod(d, 0o755)
            for n in names:
                os.chmod(os.path.join(d, n), 0o644)


def _fits(drv, css):
    """{font: (scrollWidth, clientWidth)} of the element ``css`` with the page's font set to each of FONTS."""
    out = {}
    for font in FONTS:
        out[font] = drv.execute_script("""let st = document.getElementById('rejoin-font');
            if (!st) { st = document.createElement('style'); st.id = 'rejoin-font'; document.head.appendChild(st); }
            st.textContent = `* { font-family: "${arguments[1]}" !important; }`;
            const e = document.querySelector(arguments[0]); return e ? [e.scrollWidth, e.clientWidth] : null""",
                                       css, font)
    drv.execute_script("const st = document.getElementById('rejoin-font'); if (st) st.remove();")
    return out


def _command(drv):
    return H.wait(drv, """const s = window.__mace.setup.state(), c = s && s.code;
        return c && c.cmd && c.cmd.form === c.form && c.cmd.command ? c.cmd.command : null""", 60)


def test_qe_setup_s_rejoin_rows(app):
    drv, srv, browser = app
    U.reset(drv)
    f = code_pane(drv, WATER.name, calc_type="SP")
    row = next(x for x in f["fields"] if x["key"] == "rejoin")
    css = '#inspector .sf-field[data-key="rejoin"]'
    text = H.wait(drv, f"const e = document.querySelector({css!r}); return e && e.offsetParent ? e.innerText : null", 60)
    assert row["label"] in text and row["default"]["line"] in text, text
    assert row["default"]["line"] == "Default 1 - touching · MACE"
    for font, (sw, cw) in _fits(drv, css + " > label").items():
        assert sw <= cw, (font, sw, cw)
    U.shot(drv, f"rejoin_qe_setup_{browser}")
    choices = [c["value"] for c in row["choices"]]
    changed(drv, "rejoin", str(choices.index("off")))
    assert _command(drv).endswith("--rejoin off"), _command(drv)


def test_settings_value_is_the_row_s_default(app):
    drv, srv, browser = app
    U.reset(drv)
    drv.execute_script("window.__mace.settings.set('rejoin', 'nearest')")
    try:
        f = code_pane(drv, WATER.name, calc_type="SP")
        row = next(x for x in f["fields"] if x["key"] == "rejoin")
        assert row["default"]["line"] == ("Default 2 - nearest · from your settings (Settings › Calculation "
                                          "defaults)"), row["default"]
        assert _command(drv).endswith("--rejoin nearest"), _command(drv)
    finally:
        drv.execute_script("window.__mace.settings.set('rejoin', '')")


def _crystal_setup(drv, path):
    from test_setup_e2e import open_setup, wait_ready
    U.reset(drv)
    drv.execute_script("""try { Object.keys(localStorage).filter((k) => k.startsWith('mace.gui.setup.')).forEach((k) => localStorage.removeItem(k)); } catch (e) {}""")
    open_setup(drv, path, keys=False)
    return wait_ready


def test_crystal_setup_s_rejoin_row(app):
    from test_setup_e2e import set_field, state
    drv, srv, browser = app
    wait_ready = _crystal_setup(drv, WATER.name)
    set_field(drv, "dimensionality", "MOLECULE")
    H.wait(drv, "const s = window.__mace.setup.state(); return s && s.result && !s.busy && "
                "s.result.form.some((f) => f.id === 'rejoin')", 180)
    wait_ready(drv)
    before = state(drv)["deck"]
    row = '#inspector .sf-field[data-key="rejoin"]'
    assert H.wait(drv, f"const e = document.querySelector({row!r}); return e && e.offsetParent ? e.innerText : null", 60)
    for font, (sw, cw) in _fits(drv, row + " > label").items():
        assert sw <= cw, (font, sw, cw)
    U.shot(drv, f"rejoin_crystal_setup_{browser}")
    set_field(drv, "rejoin", "off")
    # the preview of the settings file with "rejoin": "off": the H stay where the file puts them (the deck's atoms are
    # compared with the CLI's in tests/gui/test_rejoin_setup_api.py)
    H.wait(drv, """const s = window.__mace.setup.state(); return s && s.result && !s.busy &&
        (s.result.json_text || '').includes('"rejoin": "off"') && s.result.deck && s.result.deck !== arguments[0]""",
           180, before)
    wait_ready(drv)


def _open_builder(drv, folder):
    from test_workflow_builder_codes_e2e import _click
    drv.execute_script("const d = document.getElementById('wfb-dialog'); if (d) d.close();")
    H.wait(drv, "return !document.getElementById('wfb-dialog') && !window.__maceWfBuilder", 30)
    drv.execute_script("window.__mace.run('explorer.workflow', {dir: arguments[0]})", folder)
    H.wait(drv, "return window.__maceWfBuilder && window.__maceWfBuilder.state().inputs", 120)
    _click(drv, "#wfb-dialog .wfb-tab[data-sec='1']")
    H.wait(drv, "return document.querySelector('#wfb-dialog .wfb-chain')", 30)


def test_the_builder_s_link_offers_the_dispersion_choice(app):
    from test_workflow_builder_codes_e2e import NODE_CODE, _chain, _edge, _select
    drv, srv, browser = app
    U.reset(drv)
    _open_builder(drv, "d")
    _chain(drv, ["SP", "OPT"])
    _select(drv, NODE_CODE.format("OPT_2"), "qe")
    text = _edge(drv, "OPT_2")
    assert "QE has no D3 parameters for HSEsol: the D3 correction is dropped" in text, text
    sel = "#wfb-dialog select[data-handoff='dispersion_drop'][data-step='OPT_2']"
    H.wait(drv, f"return document.querySelector({sel!r})", 120)
    assert drv.execute_script(f"return [...document.querySelector({sel!r}).options].map((o) => o.value)") == \
        ["", "refuse"]
    U.shot(drv, f"rejoin_builder_edge_{browser}")
    _select(drv, sel, "refuse")
    H.wait(drv, "const h = window.__maceWfBuilder.state().draft.steps.OPT_2.handoff; "
                "return h && h.dispersion_drop === 'refuse'", 30)
    text = H.wait(drv, """const r = document.querySelector("#wfb-dialog .wfb-edge-row[data-edge-row='OPT_2']");
        return r && !window.__maceWfBuilder.state().defaultsBusy && r.innerText.includes('QE has no D3 parameters for HSEsol')
          && !r.innerText.includes('is dropped') ? r.innerText : null""", 300)
    assert H.wait(drv, f"return document.querySelector({sel!r})", 60), "the choice stays, so it can be set back"
    _select(drv, sel, "")
    H.wait(drv, "const s = window.__maceWfBuilder.state().draft.steps.OPT_2; return !(s.handoff && s.handoff.dispersion_drop)",
           30)
    H.wait(drv, """const r = document.querySelector("#wfb-dialog .wfb-edge-row[data-edge-row='OPT_2']");
        return r && !window.__maceWfBuilder.state().defaultsBusy && r.innerText.includes('the D3 correction is dropped')""",
           300)
    U.no_errors(drv)


def test_the_unknown_version_note_is_a_sentence_under_the_code_row(app):
    """R456-F-8 (REVIEW-P456-F): with no QE version recorded (this server's site file is none), the reference note is
    one sentence under the Code row, above Structure, not a lowercase fragment under the Dimensionality hint; the
    reference is QE's own table's (``mace/codes/qe/versions.json``)."""
    import json
    drv, srv, browser = app
    U.reset(drv)
    code_pane(drv, WATER.name, calc_type="SP")
    ref = json.loads((REPO / "mace" / "codes" / "qe" / "versions.json").read_text(encoding="utf-8"))["reference"]
    want = "The installed Quantum ESPRESSO version is unknown; MACE assumes Quantum ESPRESSO %s, the reference." % ref
    got = H.wait(drv, """const e = document.getElementById('su-code-version'), s = document.getElementById('su-s1');
        return e && s ? [e.textContent, !!(e.compareDocumentPosition(s) & Node.DOCUMENT_POSITION_FOLLOWING)] : null""", 60)
    assert got == [want, True], got
    under = drv.execute_script("const e = document.getElementById('su-code-note'); return e ? e.textContent : ''")
    assert "version is unknown" not in under, under
    U.shot(drv, f"version_note_qe_setup_{browser}")
