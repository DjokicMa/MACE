"""In Firefox and Chromium: the Setup pane's magnetic order on the 3D view, Flip and Custom's rows from the file
(MAG-SPEC §4.4, §4.5, §4.8; round 235 parts 1, 2 and 4). The scene's own state is asserted (``scene.spins(doc)``,
``spinDimmed``, ``spinGhostAtoms``), the Setup form's through ``window.__mace.setup.state()``.

NiO.cif (Fm-3m, the conventional cell: four Ni): Ferromagnetic draws four up arrows on the Ni atoms; AFM-2 of the
cells up to 2x does not repeat onto the cubic cell, so its two arrows sit on ghost atoms and the structure is dimmed;
AFM-1 sits on the cell's atoms; Not set gives a file's own arrows back and closing the pane clears the pattern.
Custom with Ni at 2: Flip on two Ni warns first (T-2) and then sets the four Ni one by one (2, 2, -2, -2), one entry
of the form's history that Undo takes back; on all four it asks nothing; on O alone the button is off with its
sentence; Shift+F does what the button does. The magnetic CIF opens Custom with its own moments as the rows. Flip
works again on a pattern whose first Ni is down (the server shows such a pattern turned over as a whole), and the
view shows the signs as set. A case presses Flip once it is offered: after each change the pane asks for Custom's
answer again, and the button is off until it comes."""
import pytest

import guiharness as H
import test_uxr2_q_guard_e2e as G
from test_uxr2_r2_cells_link_e2e import frames
from test_mag_e_setup_e2e import NIO_CIF, READY, ROW, _choose, _entries
from test_mag_k_arrows_e2e import MCIF, legend, open_doc, spins

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")

NO_MAGNETIC = "Select atoms that have a starting moment."
T2 = ("In Fm-3m the 4 Ni sites are equivalent, so they cannot take different moments. Set them separately? "
      "MACE then writes the input in the highest symmetry that keeps your moments.")


@pytest.fixture(scope="module", params=G.BROWSERS)
def app(request, tmp_path_factory):
    import shutil
    tmp = tmp_path_factory.mktemp(f"magk_flip_{request.param}")
    a = G.start(tmp, request.param, width=1400, height=900)
    (a.root / "NiO.cif").write_text(NIO_CIF)
    shutil.copyfile(MCIF, a.root / MCIF.name)
    a.drv.execute_async_script("const done = arguments[0]; window.MACE.loadFiles().then(() => done(1), () => done(0))")
    H.wait(a.drv, "return arguments[0].every((p) => !!window.MACE.fileByPath(p))", 30, ["NiO.cif", MCIF.name])
    try:
        yield a
    finally:
        G.stop(a)


def setup(drv, path):
    drv.execute_script("try { Object.keys(localStorage).filter((k) => k.startsWith('mace.gui.setup.')).forEach((k) => localStorage.removeItem(k)); } catch (e) {}")
    open_doc(drv, path)
    drv.execute_script("if (!document.querySelector('#inspector .setup')) window.__mace.run('calc.setup', {open: true})")
    H.wait(drv, "return !!document.querySelector('#inspector .setup')", 60)
    H.wait(drv, READY, 300)
    H.wait(drv, "return !!document.querySelector(arguments[0])", 60, ROW.format("magnetic.order"))


def pattern_arrows(drv, n, timeout=60):
    """Wait until the scene draws ``n`` arrows of the Setup pane's pattern (legend: "<id> · starting pattern")."""
    H.wait(drv, """const sc = window.__mace.viewport.scene(); return sc.spinLegendText().includes('starting pattern')
      && sc.spins(sc.doc).filter((a) => !a.image).length === arguments[0]""", timeout, n)
    return [a for a in spins(drv) if not a["image"]]


def ni(drv):
    return drv.execute_script("return window.__maceEd.active().structure.symbols.map((s, i) => [s, i]).filter(([s]) => s === 'Ni').map(([, i]) => i)")


def select(drv, atoms):
    drv.execute_script("window.__mace.editor.select(arguments[0], 'replace')", atoms)
    frames(drv, 2)


def flip_on(drv):
    """Wait until Flip selected is offered: the pane draws its form again after a change and asks for Custom's
    answer again; until it comes the button is off, as a user sees it."""
    try:
        H.wait(drv, "const b = document.querySelector('#inspector .setup [data-mag-flip]'); return !!b && b.getAttribute('aria-disabled') === 'false'", 60)
    except AssertionError as e:
        raise AssertionError(f"{e}; Flip selected stayed off: {flip_state(drv)}") from None


def press_flip(drv):
    flip_on(drv)
    drv.execute_script("document.querySelector('#inspector .setup [data-mag-flip]').click()")


def moments_without_element(drv):
    """Custom's moments set one atom at a time ({atom number: value}), without the element's own row."""
    m = drv.execute_script("return window.__mace.setup.state().answers['magnetic.moments'] || {}")
    return {k: v for k, v in m.items() if k != "Ni"}


def wait_arrow_signs(drv, down):
    """Wait until the view draws the four Ni arrows with exactly the atoms ``down`` pointing down."""
    H.wait(drv, """const sc = window.__mace.viewport.scene(); const s = sc.spins(sc.doc).filter((a) => !a.image);
      return s.length === 4 && JSON.stringify(s.filter((a) => a.sign < 0).map((a) => a.atom).sort((x, y) => x - y)) === JSON.stringify(arguments[0])""",
           60, sorted(down))


def form(drv):
    H.wait(drv, READY, 300)
    return drv.execute_script("const s = window.__mace.setup.state(); return {answers: s.answers, labels: s.history.map((h) => h.label), pos: s.pos}")


def custom(drv, value=None):
    _choose(drv, "magnetic.order", "Custom")
    H.wait(drv, READY, 300)
    if value is not None:
        drv.execute_script("""const row = document.querySelector(arguments[0]); const i = row.querySelector('input[data-el="Ni"]');
            i.value = arguments[1]; i.dispatchEvent(new Event('input', {bubbles: true})); i.dispatchEvent(new Event('change', {bubbles: true}))""",
                           ROW.format("magnetic.moments"), str(value))
        H.wait(drv, READY, 300)
    H.wait(drv, "return !!document.querySelector('#inspector .setup [data-mag-flip]')", 60)


def test_ferromagnetic_draws_up_arrows_on_the_four_ni_and_keeps_them(app):
    drv = app.drv
    setup(drv, "NiO.cif")
    _choose(drv, "magnetic.order", "Ferromagnetic")
    got = pattern_arrows(drv, 4)
    assert sorted(a["atom"] for a in got) == sorted(ni(drv)) and {a["sign"] for a in got} == {1}
    assert "FM · starting pattern" in legend(drv)
    drv.execute_script("window.__mace.viewport.scene().redrawStructure()")
    frames(drv, 4)
    assert len([a for a in spins(drv) if not a["image"]]) == 4
    assert not drv.execute_script("return window.__mace.viewport.scene().spinDimmed()")


def test_afm_2_of_the_2x_cells_is_drawn_on_ghost_atoms_and_afm_1_on_the_cell(app):
    drv = app.drv
    setup(drv, "NiO.cif")
    _choose(drv, "magnetic.order", "Antiferromagnetic")
    H.wait(drv, READY, 300)
    _choose(drv, "magnetic.cell", "Cells up to 2× the primitive cell")
    assert [e[0] for e in _entries(drv)] == ["AFM-1", "AFM-2"]
    drv.execute_script("const l = document.querySelector('#inspector .sf-mag-list'); l.focus(); l.dispatchEvent(new KeyboardEvent('keydown', {key: 'End', bubbles: true}))")
    H.wait(drv, "return window.__mace.viewport.scene().spinLegendText().includes('AFM-2')", 60)
    got = spins(drv)
    assert len(got) == 2 and all(a["ghost"] for a in got) and sorted(a["sign"] for a in got) == [-1, 1]
    sc = drv.execute_script("const sc = window.__mace.viewport.scene(); return [sc.spinDimmed(), sc.spinGhostAtoms()]")
    assert sc[0] is True and sc[1] == 4
    drv.execute_script("document.querySelector('#inspector .sf-mag-list [role=option]').click(); document.activeElement.blur()")
    H.wait(drv, "return window.__mace.viewport.scene().spinLegendText().includes('AFM-1')", 60)
    got = pattern_arrows(drv, 4)
    assert sorted(a["sign"] for a in got) == [-1, -1, 1, 1] and not any(a["ghost"] for a in got)
    assert not drv.execute_script("return window.__mace.viewport.scene().spinDimmed()")


#: holds back the first request for the orderings of cells up to 2x until ``window.__magHold.end(...)``: its own answer, or
#: an error; every other request passes. ``sent``: the requests of that kind so far
HOLD = """const real = window.fetch.bind(window), hold = window.__magHold = {sent: 0, done: false, stop: () => { window.fetch = real; }};
  const gate = new Promise((r) => { hold.end = r; });
  window.fetch = async (url, init) => {
    let cell = null;
    try { cell = JSON.parse(init.body).cell; } catch (e) { /* no JSON body */ }
    if (cell !== '2x' || hold.sent++ > 0) return real(url, init);
    const got = await real(url, init), how = await gate;
    setTimeout(() => { hold.done = true; }, 0);
    return how === 'answer' ? got : new Response('{"error": "stopped"}', {status: 500, headers: {'Content-Type': 'application/json'}});
  };"""


@pytest.mark.parametrize("how", ["answer", "error"])
def test_an_answer_for_a_replaced_form_does_not_undo_the_picked_ordering(app, how):
    """The pane draws its form into a new element after a change, and the new one asks for the orderings again. The
    answer of the first request, held back until AFM-2 is picked in the list the second one filled, changes neither
    the list nor the arrows."""
    drv = app.drv
    setup(drv, "NiO.cif")
    _choose(drv, "magnetic.order", "Antiferromagnetic")
    H.wait(drv, READY, 300)
    drv.execute_script(HOLD)
    try:
        _choose(drv, "magnetic.cell", "Cells up to 2× the primitive cell")
        H.wait(drv, "return window.__magHold.sent >= 2", 120)
        H.wait(drv, READY, 300)
        assert [e[0] for e in _entries(drv)] == ["AFM-1", "AFM-2"]
        drv.execute_script("const l = document.querySelector('#inspector .sf-mag-list'); l.focus(); l.dispatchEvent(new KeyboardEvent('keydown', {key: 'End', bubbles: true}))")
        H.wait(drv, "return window.__mace.viewport.scene().spinLegendText().includes('AFM-2')", 60)
        listed, arrows = _entries(drv), spins(drv)
        assert drv.execute_script("return window.__magHold.done") is False, "the first answer was not held back"
        drv.execute_script("window.__magHold.end(arguments[0])", how)
        H.wait(drv, "return window.__magHold.done", 30)
        frames(drv, 10)
        assert "AFM-2" in legend(drv) and spins(drv) == arrows and len(arrows) == 2, legend(drv)
        assert _entries(drv) == listed
    finally:
        drv.execute_script("window.__magHold.end('answer'); window.__magHold.stop()")


def test_not_set_gives_the_file_s_own_arrows_back_and_closing_the_pane_clears(app):
    drv = app.drv
    setup(drv, MCIF.name)
    H.wait(drv, "return window.__mace.viewport.scene().spinLegendText().includes('starting moments')", 60)
    own = sorted((a["atom"], a["sign"]) for a in spins(drv) if not a["image"])
    _choose(drv, "magnetic.order", "Ferromagnetic")
    got = pattern_arrows(drv, 6)
    assert {a["sign"] for a in got} == {1}
    drv.execute_script("window.__mace.setup.undo()")            # back to Not set
    H.wait(drv, "return window.__mace.viewport.scene().spinLegendText().includes('starting moments')", 60)
    assert sorted((a["atom"], a["sign"]) for a in spins(drv) if not a["image"]) == own
    _choose(drv, "magnetic.order", "Ferromagnetic")
    pattern_arrows(drv, 6)
    drv.execute_script("window.__mace.run('calc.setup')")
    H.wait(drv, "return !document.querySelector('#inspector .setup') && !window.__mace.viewport.scene().spinLegendText().includes('starting pattern')", 60)


def test_custom_opens_with_the_magnetic_cif_s_moments_and_the_same_arrows(app):
    drv = app.drv
    setup(drv, MCIF.name)
    H.wait(drv, "return window.__mace.viewport.scene().spinLegendText().includes('starting moments')", 60)
    own = sorted((a["atom"], a["sign"]) for a in spins(drv) if not a["image"])
    custom(drv)
    rows = drv.execute_script("return [...document.querySelector(arguments[0]).querySelectorAll('input[data-el]')].map((i) => [i.dataset.el, i.value])",
                              ROW.format("magnetic.moments"))
    assert ["Ni1", "1.9"] in rows and ["Ni2", "-1.9"] in rows, rows
    got = pattern_arrows(drv, len(own))
    assert sorted((a["atom"], a["sign"]) for a in got) == own


def test_custom_names_the_magnetic_cif_s_two_sites_as_the_file_does(app):
    """The six Ni of the magnetic CIF are one set of the parent's symmetry (Fm-3m) with two values: Custom's rows are
    the file's two sites, Ni1 and Ni2, each with its three atoms in its title (never one row per atom named Ni1 to
    Ni6, which gave the name Ni2 to an atom of the site Ni1), and Make equivalent again gives one row at the first
    value."""
    drv = app.drv
    setup(drv, MCIF.name)
    custom(drv)
    rows = H.wait(drv, """const g = document.querySelector(arguments[0] + ' .sf-mag-group'); if (!g) return null;
      return [...g.querySelectorAll('.sf-mag-crow')].map((r) => { const i = r.querySelector('input[data-el]');
        return [r.querySelector('.sf-mag-cname').textContent, i.dataset.el, i.value, r.title]; })""", 60, ROW.format("magnetic.moments"))
    assert rows == [["Ni1", "Ni1", "1.9", "Atoms 1, 2, 3"], ["Ni2", "Ni2", "-1.9", "Atoms 4, 5, 6"]], rows
    drv.execute_script("document.querySelector(arguments[0] + ' [data-mag-merge]').click()", ROW.format("magnetic.moments"))
    H.wait(drv, "const m = window.__mace.setup.state().answers['magnetic.moments'] || {}; return Number(m.Ni) === 1.9 && !('Ni1' in m) && !('Ni2' in m)", 60)
    H.wait(drv, "return !document.querySelector(arguments[0] + ' .sf-mag-group')", 60, ROW.format("magnetic.moments"))


def test_flip_on_two_ni_warns_then_sets_them_one_by_one_and_undo_takes_it_back(app):
    drv = app.drv
    setup(drv, "NiO.cif")
    custom(drv, 2)
    pattern_arrows(drv, 4)
    n = ni(drv)
    select(drv, n[2:])
    press_flip(drv)
    body = H.wait(drv, "const d = document.querySelector('dialog[open]'); return d ? d.textContent : null", 30)
    assert T2 in body
    drv.execute_script("document.querySelector('dialog[open] [data-r=\"yes\"]').click()")
    H.wait(drv, "return Object.keys(window.__mace.setup.state().answers['magnetic.moments'] || {}).length >= 4", 30)
    f = form(drv)
    want = {str(i + 1): (-2 if i in n[2:] else 2) for i in n}
    assert {k: v for k, v in f["answers"]["magnetic.moments"].items() if k != "Ni"} == want
    assert f["labels"][f["pos"]] == "Flip spin: " + ", ".join(f"Ni{i + 1}" for i in n[2:])
    got = pattern_arrows(drv, 4)
    assert sorted(a["atom"] for a in got if a["sign"] < 0) == n[2:]
    drv.execute_script("window.__mace.setup.undo()")
    H.wait(drv, "return JSON.stringify(window.__mace.setup.state().answers['magnetic.moments']) === JSON.stringify({Ni: 2})", 30)
    H.wait(drv, """const sc = window.__mace.viewport.scene(); const s = sc.spins(sc.doc).filter((a) => !a.image);
      return s.length === 4 && s.every((a) => a.sign > 0)""", 60)


def test_flip_on_every_ni_asks_nothing_and_on_o_alone_is_off(app):
    drv = app.drv
    setup(drv, "NiO.cif")
    custom(drv, 2)
    pattern_arrows(drv, 4)
    o = drv.execute_script("return window.__maceEd.active().structure.symbols.map((s, i) => [s, i]).filter(([s]) => s === 'O').map(([, i]) => i)")
    select(drv, o)
    b = H.wait(drv, "const b = document.querySelector('#inspector .setup [data-mag-flip]'); return b && b.getAttribute('aria-disabled') === 'true' ? b.title : null", 30)
    assert b == NO_MAGNETIC
    select(drv, ni(drv))
    H.wait(drv, "return document.querySelector('#inspector .setup [data-mag-flip]').getAttribute('aria-disabled') === 'false'", 30)
    drv.execute_script("document.querySelector('#inspector .setup [data-mag-flip]').click()")
    H.wait(drv, "return JSON.stringify(window.__mace.setup.state().answers['magnetic.moments']) === JSON.stringify({Ni: -2})", 30)
    assert not drv.execute_script("return !!document.querySelector('dialog[open]')")


def test_shift_f_does_what_the_button_does(app):
    drv = app.drv
    setup(drv, "NiO.cif")
    custom(drv, 2)
    pattern_arrows(drv, 4)
    select(drv, ni(drv))
    flip_on(drv)
    drv.execute_script("document.getElementById('viewer-main').focus()")
    # what the key meets: the button's state and the focused element before, the keys the page heard after
    seen = drv.execute_script("""window.__keysSeen = []; if (!window.__keysHeard) { window.__keysHeard = true;
        document.addEventListener('keydown', (e) => (window.__keysSeen || []).push(`${e.key}@${e.target.id || e.target.className || e.target.tagName}`), true); }
      const b = document.querySelector('#inspector .setup [data-mag-flip]'), a = document.activeElement;
      return {button: b && b.getAttribute('aria-disabled'), active: a && (a.id || a.className || a.tagName)}""")
    from selenium.webdriver.common.action_chains import ActionChains
    from selenium.webdriver.common.keys import Keys
    ActionChains(drv).key_down(Keys.SHIFT).send_keys("F").key_up(Keys.SHIFT).perform()
    try:
        H.wait(drv, "return JSON.stringify(window.__mace.setup.state().answers['magnetic.moments']) === JSON.stringify({Ni: -2})", 30)
    except AssertionError as e:
        now = drv.execute_script("""const a = document.activeElement; return {moments: window.__mace.setup.state().answers['magnetic.moments'],
          keys: window.__keysSeen, active: a && (a.id || a.className || a.tagName), dialog: !!document.querySelector('dialog[open]')}""")
        raise AssertionError(f"{e}; before the key: {seen}; after: {now}") from None
    assert drv.execute_script("return window.__mace.shortcut('magnetic.flipSelected')")


def test_flip_works_at_once_after_the_pane_draws_its_form_again(app):
    """The Setup pane draws its form into a new element after each change: right after such a redraw Flip selected is
    offered and flips."""
    drv = app.drv
    setup(drv, "NiO.cif")
    custom(drv, 2)
    pattern_arrows(drv, 4)
    select(drv, ni(drv))
    flip_on(drv)
    state = drv.execute_async_script("""const done = arguments[0]; window.__mace.setup.refresh();
      Promise.resolve().then(() => Promise.resolve()).then(() => {
        const b = document.querySelector('#inspector .setup [data-mag-flip]'); const off = b ? b.getAttribute('aria-disabled') : 'none';
        if (b) b.click(); done(off); })""")
    assert state == "false"
    H.wait(drv, "return JSON.stringify(window.__mace.setup.state().answers['magnetic.moments']) === JSON.stringify({Ni: -2})", 30)


def flip_state(drv):
    """What decides Flip selected now (setup/magnetic.js actionState), read through the copy the page runs."""
    return drv.execute_script("return window.__maceMagnetic ? window.__maceMagnetic.actionState() : {missing: true}")


def flip_again(drv, want):
    """Select every Ni again and press Flip selected: it must be on, and the moments become ``want``."""
    select(drv, [])
    select(drv, ni(drv))
    frames(drv, 4)
    flip_on(drv)
    before = flip_state(drv)
    drv.execute_script("document.querySelector('#inspector .setup [data-mag-flip]').click()")
    try:
        H.wait(drv, "return JSON.stringify(window.__mace.setup.state().answers['magnetic.moments']) === JSON.stringify(arguments[0])", 30, want)
    except AssertionError as e:
        raise AssertionError(f"{e}; before the press: {before}; after: {flip_state(drv)}") from None


def flipped_once(drv):
    """NiO.cif, Custom with Ni at 2, every Ni selected, flipped once: Ni at -2."""
    setup(drv, "NiO.cif")
    custom(drv, 2)
    pattern_arrows(drv, 4)
    select(drv, ni(drv))
    flip_on(drv)
    before = flip_state(drv)
    drv.execute_script("document.querySelector('#inspector .setup [data-mag-flip]').click()")
    try:
        H.wait(drv, "return JSON.stringify(window.__mace.setup.state().answers['magnetic.moments']) === JSON.stringify({Ni: -2})", 30)
    except AssertionError as e:
        raise AssertionError(f"{e}; before the first press: {before}; after: {flip_state(drv)}") from None
    H.wait(drv, READY, 300)


def test_flip_twice_on_one_document(app):
    """Every Ni flipped to -2: the view shows four down arrows, and a second Flip gives Ni at 2 and four up arrows."""
    drv = app.drv
    flipped_once(drv)
    n = ni(drv)
    wait_arrow_signs(drv, n)
    flip_again(drv, {"Ni": 2})
    wait_arrow_signs(drv, [])


def test_flip_one_ni_when_the_first_ni_is_down(app):
    """The first two Ni set to -2 one by one, then Flip on the third: only the third changes, and the view shows the
    first three down."""
    drv = app.drv
    setup(drv, "NiO.cif")
    custom(drv, 2)
    pattern_arrows(drv, 4)
    n = ni(drv)
    select(drv, n[:2])
    press_flip(drv)
    H.wait(drv, "return !!document.querySelector('dialog[open]')", 30)
    drv.execute_script("document.querySelector('dialog[open] [data-r=\"yes\"]').click()")
    first = {str(i + 1): (-2 if i in n[:2] else 2) for i in n}
    H.wait(drv, "const m = window.__mace.setup.state().answers['magnetic.moments'] || {}; return arguments[0].every(([k, v]) => m[k] === v)",
           30, sorted(first.items()))
    H.wait(drv, READY, 300)
    select(drv, n[2:3])
    flip_on(drv)
    before = flip_state(drv)
    drv.execute_script("document.querySelector('#inspector .setup [data-mag-flip]').click()")
    want = {str(i + 1): (-2 if i in n[:3] else 2) for i in n}
    try:
        H.wait(drv, "const m = window.__mace.setup.state().answers['magnetic.moments'] || {}; return arguments[0].every(([k, v]) => m[k] === v)",
               30, sorted(want.items()))
    except AssertionError as e:
        raise AssertionError(f"{e}; want {want}; got {moments_without_element(drv)}; before the press: {before}") from None
    wait_arrow_signs(drv, n[:3])


def test_flip_again_after_the_setup_pane_is_opened_again(app):
    drv = app.drv
    flipped_once(drv)
    drv.execute_script("window.__mace.run('calc.setup')")
    H.wait(drv, "return !document.querySelector('#inspector .setup')", 30)
    drv.execute_script("window.__mace.run('calc.setup', {open: true})")
    H.wait(drv, "return !!document.querySelector('#inspector .setup [data-mag-flip]')", 60)
    H.wait(drv, READY, 300)
    flip_again(drv, {"Ni": 2})


def test_flip_again_after_another_document_and_back(app):
    drv = app.drv
    flipped_once(drv)
    drv.execute_async_script("const d = arguments[1]; window.__mace.open(arguments[0]).then(() => d(1), () => d(0))", MCIF.name)
    H.wait(drv, "return window.__maceEd.active() && window.__maceEd.active().path === arguments[0]", 30, MCIF.name)
    drv.execute_async_script("const d = arguments[1]; window.__mace.open(arguments[0]).then(() => d(1), () => d(0))", "NiO.cif")
    H.wait(drv, "return window.__maceEd.active() && window.__maceEd.active().path === 'NiO.cif'", 30)
    H.wait(drv, "return !!document.querySelector('#inspector .setup [data-mag-flip]')", 60)
    H.wait(drv, READY, 300)
    flip_again(drv, {"Ni": 2})


def test_flip_again_after_ferromagnetic_and_back_to_custom(app):
    drv = app.drv
    flipped_once(drv)
    _choose(drv, "magnetic.order", "Ferromagnetic")
    pattern_arrows(drv, 4)
    _choose(drv, "magnetic.order", "Custom")
    H.wait(drv, READY, 300)
    H.wait(drv, "return !!document.querySelector('#inspector .setup [data-mag-flip]')", 60)
    flip_again(drv, {"Ni": 2})


@pytest.mark.parametrize("style", ["ballstick", "spacefill"])
def test_each_arrow_shows_its_head_and_tail_outside_its_atom(app, style):
    """An arrow is at least 1.8 A long and reaches 0.3 A past the drawn atom at both ends, in each atom style; the
    legend says the same sentence."""
    drv = app.drv
    setup(drv, "NiO.cif")
    custom(drv, 2)
    pattern_arrows(drv, 4)
    n = ni(drv)
    select(drv, n[2:])
    press_flip(drv)
    H.wait(drv, "return !!document.querySelector('dialog[open]')", 30)
    drv.execute_script("document.querySelector('dialog[open] [data-r=\"yes\"]').click()")
    H.wait(drv, "return Object.keys(window.__mace.setup.state().answers['magnetic.moments'] || {}).length >= 4", 30)
    drv.execute_script("window.__mace.run(arguments[0])", "view.style." + style)
    H.wait(drv, """const sc = window.__mace.viewport.scene(), s = sc.spins(sc.doc).filter((a) => !a.image);
      return s.length === 4 && s.some((a) => a.sign < 0) && s.every((a) => a.radius > 0)""", 60)
    for a in spins(drv):
        c, r = a["center"], a["radius"]
        for p in (a["start"], a["end"]):
            d = sum((p[i] - c[i]) ** 2 for i in range(3)) ** 0.5
            assert d >= r + 0.3 - 1e-6, (style, a)
        length = sum((a["end"][i] - a["start"][i]) ** 2 for i in range(3)) ** 0.5
        assert length >= 1.8 - 1e-6, (style, a)
    assert "Arrows show the sign only: MACE sets no spin direction." in legend(drv)
    drv.execute_script("window.__mace.run('view.style.ballstick')")


def test_the_page_runs_one_copy_of_the_magnetic_module(app):
    """Opening Setup, flipping, opening the pane again and another document and back load setup/magnetic.js once: a
    second copy would hold forms the other copy's Flip cannot see."""
    drv = app.drv
    flipped_once(drv)
    drv.execute_script("window.__mace.run('calc.setup')")
    H.wait(drv, "return !document.querySelector('#inspector .setup')", 30)
    drv.execute_script("window.__mace.run('calc.setup', {open: true})")
    H.wait(drv, "return !!document.querySelector('#inspector .setup [data-mag-flip]')", 60)
    drv.execute_async_script("const d = arguments[1]; window.__mace.open(arguments[0]).then(() => d(1), () => d(0))", MCIF.name)
    drv.execute_async_script("const d = arguments[1]; window.__mace.open(arguments[0]).then(() => d(1), () => d(0))", "NiO.cif")
    H.wait(drv, "return !!document.querySelector('#inspector .setup [data-mag-flip]')", 60)
    assert drv.execute_script("return window.__maceMagneticCopies") == 1, flip_state(drv)
