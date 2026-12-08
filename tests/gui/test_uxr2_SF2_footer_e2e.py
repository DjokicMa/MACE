"""A.3 of UXR2-SF2 (U-022, ruled (a)): one footer for the three codes. CRYSTAL's two-row footer (the launch row
Preview, Write Input, Run on This Node…, Submit…; under it the state line with Batch Prepare + Submit… and Live at its
end) is the footer of the Quantum ESPRESSO and LAMMPS panes too: the same buttons in the same order, with the same
classes (icons, Preview the primary one) and the same boxes at 1280x800, each pane keeping its own names (CRYSTAL's
``.su-foot``, ``#su-state``, ``data-act``; another code's ``.su-code-foot``, ``#su-code-status``, ``data-cs``). Live
stays CRYSTAL's (the other panes preview on Preview only). A pane without an action leaves its button out. The state
line's words are one set: "Deck matches these settings" / "Input matches these settings", the busy line with its bar.
Run in Firefox and Chromium (``MACE_GUI_BROWSER``)."""
import pytest

import guiharness as H
import p4util as U
from test_setup_code_switch import CMD, code_pane, open_setup

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")

MGO = "structures/MgO.cif"
LABELS = ["Preview", "Write Input", "Run on This Node…", "Submit…", "Batch Prepare + Submit…"]
# the footer's buttons (label without its key cap, classes, icon, group, box inside the footer) and its state line
FOOT = """const f = document.querySelector(arguments[0]); if (!f) return null; const F = f.getBoundingClientRect();
  const box = (e) => { const b = e.getBoundingClientRect(); return [Math.round(b.x - F.x), Math.round(b.y - F.y), Math.round(b.width), Math.round(b.height)]; };
  const s = f.querySelector('.su-foot-state');
  return {buttons: [...f.querySelectorAll('button')].filter((b) => b.offsetParent !== null).map((b) => ({
      label: (b.querySelector(':scope > span') || b).textContent.trim(), cls: [...b.classList].sort().join(' '),
      icon: !!b.querySelector(':scope > .i, :scope > svg'), group: b.parentElement.getAttribute('aria-label'), box: box(b)})),
    state: s ? {box: box(s), id: s.id} : null, live: !!f.querySelector('.su-live'), width: Math.round(F.width)}"""


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("sf2_footer")
    site = tmp / "site.toml"
    site.write_text("")
    (tmp / "pseudo").mkdir()
    a = U.start_app(tmp, width=1280, height=800, MACE_SITE_CONFIG=str(site), MACE_QE_PSEUDO_ROOT=str(tmp / "pseudo"))
    try:
        yield a
    finally:
        U.stop_app(a)


def _crystal(drv):
    U.reset(drv, 1280, 800)
    open_setup(drv, MGO)
    # back to the default code (the first in the Code list) when another code was picked before
    drv.execute_script("""const s = document.querySelector('#su-code-name');
        if (s && s.value !== s.options[0].value) { s.value = s.options[0].value; s.dispatchEvent(new Event('change', {bubbles: true})); }""")
    H.wait(drv, "return !!document.querySelector('#inspector .su-foot')", 120)
    H.wait(drv, "const s = document.getElementById('su-state'); return !!s && s.textContent.trim().length > 0", 120)
    return drv.execute_script(FOOT, "#inspector .su-foot")


def _code(drv, code):
    U.reset(drv, 1280, 800)
    code_pane(drv, MGO, code=code, calc_type="SP")
    H.wait(drv, CMD, 120)
    return drv.execute_script(FOOT, "#inspector .su-code-foot")


def test_the_three_codes_have_one_footer(app):
    drv = app[0]
    got = {"crystal": _crystal(drv), "qe": _code(drv, "qe"), "lammps": _code(drv, "lammps")}
    cry = got["crystal"]
    assert [b["label"] for b in cry["buttons"]] == LABELS, cry
    for code, f in got.items():
        assert f is not None, code
        assert [b["label"] for b in f["buttons"]] == LABELS, (code, f)
        # the same classes and icons: tb-btn-text, Preview the primary one
        assert [(b["cls"], b["icon"]) for b in f["buttons"]] == [(b["cls"], b["icon"]) for b in cry["buttons"]], (code, f, cry)
        assert [b["cls"] for b in f["buttons"]][0] == "primary tb-btn-text", f
        assert all(b["icon"] for b in f["buttons"]), f
        # two rows: the launch row, then the state line with Batch Prepare + Submit… at its end
        assert [b["group"] for b in f["buttons"]] == ["Launch"] * 4 + ["Then"], (code, f)
        assert f["width"] == cry["width"], (code, f["width"], cry["width"])
        for b, c in zip(f["buttons"][:4], cry["buttons"][:4]):
            assert all(abs(x - y) <= 1 for x, y in zip(b["box"], c["box"])), (code, b, c)
        batch, cbatch = f["buttons"][4], cry["buttons"][4]
        assert all(abs(x - y) <= 1 for x, y in zip(batch["box"][1:], cbatch["box"][1:])), (code, batch, cbatch)
        launch_bottom = max(b["box"][1] + b["box"][3] for b in f["buttons"][:4])
        assert f["state"] and f["state"]["box"][1] >= launch_bottom - 1, (code, f["state"], launch_bottom)
        assert abs(f["state"]["box"][1] - cry["state"]["box"][1]) <= 1, (code, f["state"], cry["state"])
    # each pane keeps its own names; Live is CRYSTAL's (the other panes preview on Preview)
    assert cry["state"]["id"] == "su-state" and cry["live"], cry
    assert got["qe"]["state"]["id"] == got["lammps"]["state"]["id"] == "su-code-status", got
    assert not got["qe"]["live"] and not got["lammps"]["live"], got
    U.no_errors(drv)


def test_a_pane_without_an_action_leaves_its_button_out(app):
    """The "next" pane (CRYSTAL after another code's run) has Preview and Write Input only: the one footer function
    draws them with the same classes and no "Then" group."""
    drv = app[0]
    got = drv.execute_async_script("""const done = arguments[arguments.length - 1];
        import(document.querySelector('script[src*="/js/shell.js"]').src.replace('shell.js', 'setup/schema_form.js')).then((SF) => {
          const t = document.createElement('template');
          t.innerHTML = SF.launchFooter({ hooks: { ...SF.FOOT_CODE, attr: 'data-nx' }, state: '', acts: [
            { id: 'preview', label: 'Preview', icon: 'file-text', primary: true }, { id: 'write', label: 'Write Input', icon: 'save' }] },
            (n) => `<svg class="i" data-icon="${n}"></svg>`);
          const f = t.content.firstElementChild;
          done({tag: f.tagName, cls: f.className, buttons: [...f.querySelectorAll('button')].map((b) => [b.dataset.nx, b.className, b.textContent]),
            then: !!f.querySelector('.su-foot-next'), state: !!f.querySelector('#su-code-status.su-foot-state')});
        }, (e) => done({error: String(e)}));""")
    assert got == {"tag": "FOOTER", "cls": "su-code-foot", "then": False, "state": True,
                   "buttons": [["preview", "tb-btn-text primary", "Preview"], ["write", "tb-btn-text", "Write Input"]]}, got


def test_the_state_line_s_words_are_one_set(app):
    drv = app[0]
    _crystal(drv)
    H.wait(drv, "return document.getElementById('su-state').textContent.includes('Deck matches these settings')", 120)
    _code(drv, "lammps")
    H.wait(drv, "const s = document.getElementById('su-code-status'); return !!s && s.textContent.trim() === 'Input matches these settings'", 60)
    assert drv.execute_script("return !!document.querySelector('#su-code-status .ok .i, #su-code-status .ok svg')")
    # Preview: the busy line (a spinner, the command, its bar) while mace convert runs, then what it did
    busy = drv.execute_script("""document.querySelector('#inspector [data-cs=preview]').click();
        const s = document.getElementById('su-code-status');
        return {spinner: !!s.querySelector('.spinner'), bar: !!s.querySelector('.st-task-bar[role=progressbar]'), text: s.textContent}""")
    assert busy["spinner"] and busy["bar"] and busy["text"].startswith("Running mace convert"), busy
    status = H.wait(drv, "const s = document.getElementById('su-code-status'); return s && !s.textContent.startsWith('Running ') && s.textContent", 300)
    assert status.startswith("Preview of "), status
    assert not drv.execute_script("return !!document.querySelector('#su-code-status .spinner')")
    U.no_errors(drv)
