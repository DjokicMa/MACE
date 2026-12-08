"""U-196, p2's row 2 left over: the Timeline's Step controls on one row at 1280x800 with the Inspector open.

The five transport buttons (First, Previous, Play/Pause, Next, Last) are icon buttons: each is named by its text for a
screen reader and shows its name (and the command's key) as its tooltip. The Step readout says "Step k of M"; the
step's energy is in the slider's value text and the readout's tooltip ("Step k of M · E = … Ha"). The transport
buttons, the Step slider and Edit This Step then share one row, and the toolbar has two rows (was three). The run:
examples/gui's Ag2Br3 optimization. The real `mace gui`; MACE_GUI_BROWSER's browser."""
import re

import pytest

import guiharness as H
import p4util as U

pytest.importorskip("selenium.webdriver")

RUN = "outputs/Ag2Br3_opt_unfinished.out"
NAMES = ["First", "Previous", "Play", "Next", "Last"]


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("p3_transport")
    a = U.start_app(tmp)
    try:
        yield a
    finally:
        U.stop_app(a)


def _open_run(drv):
    U.reset(drv)
    assert U.open_doc(drv, RUN, wait_atoms=False) == "trajectory"
    H.wait(drv, "const t = window.MACE.state.traj, c = window.MACE.state.trajConv;"
                " return !!(t && t.path === arguments[0] && c && c.path === arguments[0] && window.MACE.state.cmp)", 60, RUN)


def _buttons(drv):
    return drv.execute_script("""return [...document.querySelectorAll('#o-transport button')].map((b) => {
      const r = b.getBoundingClientRect(), vis = [...b.childNodes].filter((n) => n.nodeType === 3 && n.textContent.trim());
      return {name: b.textContent.trim(), tip: b.dataset.tip || '', cmd: b.dataset.tipCmd || '', w: r.width,
              svg: !!b.querySelector('svg'), text: vis.length}; })""")


def test_the_transport_buttons_are_named_icon_buttons(app):
    drv = app[0]
    _open_run(drv)
    got = _buttons(drv)
    assert [b["name"] for b in got] == NAMES, got
    for b in got:
        assert b["svg"] and not b["text"] and b["w"] <= 32, b          # an icon, no visible text
        assert b["tip"] == b["name"] and b["cmd"].startswith("traj."), b
    drv.execute_script("document.getElementById('o-first').click()")
    H.wait(drv, "return window.MACE.state.frame === 0", 10)
    drv.execute_script("document.getElementById('o-play').click()")
    H.wait(drv, "const b = document.getElementById('o-play'); return b.textContent.trim() === 'Pause' && b.dataset.tip === 'Pause'", 10)
    H.wait(drv, "const b = document.getElementById('o-play'); return window.MACE.state.frame === 5 && b.textContent.trim() === 'Play'"
                " && b.dataset.tip === 'Play'", 30)
    U.no_errors(drv)


def test_the_readout_is_short_and_the_energy_is_in_its_value_text(app):
    drv = app[0]
    _open_run(drv)
    drv.execute_script("const f = document.getElementById('o-frame'); f.value = 4; f.dispatchEvent(new Event('input'))")
    H.wait(drv, "return window.MACE.state.frame === 4", 10)
    out, value, tip = drv.execute_script("const f = document.getElementById('o-frame'), o = document.getElementById('o-frame-out');"
                                         " return [o.textContent, f.getAttribute('aria-valuetext'), o.dataset.tip || '']")
    assert re.fullmatch(r"Step 5 of 6", out), out
    assert re.fullmatch(r"Step 5 of 6 · E = −16032\.\d{6} Ha", value) and tip == value, (value, tip)
    U.no_errors(drv)


def test_the_step_controls_share_one_row_at_1280x800(app):
    drv = app[0]
    _open_run(drv)
    H.set_viewport(drv, 1280, 800)
    drv.execute_script("const f = document.getElementById('o-frame'); f.value = 4; f.dispatchEvent(new Event('input'))")
    H.wait(drv, "return window.MACE.state.frame === 4 && !!window.MACE.state.cmp", 20)
    H.wait(drv, "const i = document.getElementById('inspector'); return !!i && i.offsetWidth > 200", 10)
    m = drv.execute_script("""const tb = document.querySelector('#tab-opt .viewer-toolbar');
      const shown = [...tb.children].filter((c) => c.offsetParent !== null && getComputedStyle(c).display !== 'none');
      const mid = (e) => { const r = e.getBoundingClientRect(); return Math.round((r.top + r.bottom) / 2); };
      const mids = shown.map(mid).sort((a, b) => a - b);
      return {rows: mids.filter((y, k) => !k || y - mids[k - 1] > 8).length, mids,
              tops: ['#o-transport', '#o-frame-wrap', '#o-edit-step'].map((s) => mid(document.querySelector(s)))}""")
    assert m["rows"] <= 2, m
    assert max(m["tops"]) - min(m["tops"]) <= 4, m
    U.no_errors(drv)
