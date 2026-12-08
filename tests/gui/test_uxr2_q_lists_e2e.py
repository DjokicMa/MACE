"""U-205 (UXR-G3 G3-16): Settings › Calculation defaults numbers every list the one way Setup does, in Firefox and
Chromium: "1 - <default> (default)" first, then the other choices from 2, the default never listed twice; no second
"CLI default: X" line. Atoms across a cell boundary reads "1 - Touching (default)", "2 - Nearest", "3 - Off". A saved
value equal to the default (the functional by its name, rejoin "touching", Quantum ESPRESSO's default functional) stays
as stored and is one more entry with its plain name, never "(not offered)"."""
import re

import pytest

import guiharness as H
import test_uxr2_q_guard_e2e as G

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")

OPTIONS = "const s = document.querySelector(arguments[0]); return s ? [...s.options].map((o) => [o.value, o.textContent, o.selected]) : null"


@pytest.fixture(scope="module", params=G.BROWSERS)
def app(request, tmp_path_factory):
    a = G.start(tmp_path_factory.mktemp(f"uxr2q_lists_{request.param}"), request.param)
    try:
        yield a
    finally:
        G.stop(a)


def options(drv, key):
    return drv.execute_script(OPTIONS, f"#settings select[data-key='{key}']")


def test_crystal_lists_are_numbered_with_the_default_first(app):
    drv = app.drv
    G.open_settings(drv, "mace")
    for key in ("functional", "basisSet"):
        opts = options(drv, key)
        assert opts and opts[0][0] == "", (key, opts)
        m = re.fullmatch(r"1 - (.+) \(default\)", opts[0][1])
        assert m, (key, opts[0])
        d = m.group(1)
        assert [o[0] for o in opts[1:]].count(d) == 0, (key, d, opts)
        assert all(t == f"{i + 2} - {v}" for i, (v, t, _) in enumerate(opts[1:])), (key, opts)
    pane = drv.execute_script("return document.querySelector('#settings .set-pane').textContent")
    assert "CLI default" not in pane, pane
    drv.execute_script("document.querySelectorAll('dialog[open]').forEach((d) => d.close())")


def test_rejoin_reads_as_one_numbered_list(app):
    drv = app.drv
    G.open_settings(drv, "mace")
    assert [o[1] for o in options(drv, "rejoin")] == ["1 - Touching (default)", "2 - Nearest", "3 - Off"]
    assert [o[0] for o in options(drv, "rejoin")] == ["", "nearest", "off"]
    drv.execute_script("document.querySelectorAll('dialog[open]').forEach((d) => d.close())")


def test_a_saved_default_stays_as_stored_by_its_name(app):
    from mace.gui import code_setup
    drv = app.drv
    G.open_settings(drv, "mace")
    d = re.fullmatch(r"1 - (.+) \(default\)", options(drv, "functional")[0][1]).group(1)
    qe = code_setup.method_list("qe")
    label = next(c["label"] for c in qe["choices"] if c["value"] == qe["default"])
    try:
        drv.execute_script("const s = window.__mace.settings; s.set('functional', arguments[0]); s.set('rejoin', 'touching');"
                           "s.set('qeFunctional', arguments[1])", d, qe["default"])
        G.open_settings(drv, "mace")
        H.wait(drv, "const s = document.querySelector(\"#settings select[data-key='qeFunctional']\"); return !!s && s.options.length > 2", 60)
        for key, value, text in (("functional", d, d), ("rejoin", "touching", "Touching"), ("qeFunctional", qe["default"], label)):
            opts = options(drv, key)
            on = [o for o in opts if o[2]]
            assert on == [[value, text, True]], (key, opts)
            assert sum(o[0] == value for o in opts) == 1, (key, opts)
        pane = drv.execute_script("return document.querySelector('#settings .set-pane').textContent")
        assert "not offered" not in pane, pane
        assert drv.execute_script("const s = window.__mace.settings; return [s.get('functional'), s.get('rejoin'), s.get('qeFunctional')]") == \
            [d, "touching", qe["default"]]
    finally:
        drv.execute_script("const s = window.__mace.settings; ['functional', 'rejoin', 'qeFunctional'].forEach((k) => s.reset(k));"
                           "document.querySelectorAll('dialog[open]').forEach((d) => d.close())")
    assert not H.errors(drv), H.errors(drv)
