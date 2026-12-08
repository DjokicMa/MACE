"""The list of orderings by keyboard and screen reader (MAG-SPEC §4.3), in a browser: one focus stop with
aria-activedescendant, options without tab stops or check boxes, Up, Down, Home, End, Space, Ctrl+A; Enter writes
nothing; each option's accessible name is the SPEC's sentence; one polite live region says the count and the entry
shown on the 3D view.
"""
import pytest

import guiharness as H
import p4util as U
from test_mag_e_setup_e2e import LIST, _choose, _entries, _setup, app  # noqa: F401  (the module's app fixture)

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")

AFM2 = ("AFM-2, antiferromagnetic, ferromagnetic 1 1 1 planes alternating, type 2, net moment 0 by symmetry, "
        "space group R-3m number 166, 2 nickel sites, twice the primitive cell.")
STATE = """const l = document.querySelector(arguments[0]); return {active: l.getAttribute('aria-activedescendant'),
  sel: [...l.querySelectorAll('[role=option]')].map((o) => o.getAttribute('aria-selected')),
  ids: [...l.querySelectorAll('[role=option]')].map((o) => o.id), focus: document.activeElement === l,
  live: (document.querySelector('#inspector .sf-mag-live') || {}).textContent || ''}"""


def _two(drv):
    _setup(drv, "NiO.cif")
    _choose(drv, "magnetic.order", "Antiferromagnetic")
    _entries(drv)
    _choose(drv, "magnetic.cell", "Cells up to 2× the primitive cell")
    H.wait(drv, "return document.querySelectorAll(arguments[0] + ' [role=option]').length === 2 || null", 120, LIST)


def _key(drv, *keys):
    from selenium.webdriver.common.action_chains import ActionChains
    ActionChains(drv).send_keys(*keys).perform()


def test_one_focus_stop_and_the_keys(app):
    from selenium.webdriver.common.keys import Keys
    drv = app[0]
    U.reset(drv)
    _two(drv)
    roles = drv.execute_script("""const l = document.querySelector(arguments[0]); return [l.getAttribute('role'),
        l.getAttribute('aria-multiselectable'), l.tabIndex, l.querySelectorAll('input').length,
        [...l.querySelectorAll('[role=option]')].map((o) => o.hasAttribute('tabindex')),
        [...l.querySelectorAll('.sf-mag-tick, .sf-mag-arrows')].every((x) => x.getAttribute('aria-hidden') === 'true')]""", LIST)
    assert roles == ["listbox", "true", 0, 0, [False, False], True]
    drv.execute_script("document.querySelector(arguments[0]).focus()", LIST)
    s = drv.execute_script(STATE, LIST)
    assert s["focus"] and s["active"] == s["ids"][0]
    _key(drv, Keys.ARROW_DOWN)
    s = drv.execute_script(STATE, LIST)
    assert s["active"] == s["ids"][1] and s["live"] == "Showing AFM-2 on the 3D view"
    _key(drv, " ")
    s = H.wait(drv, "const s = (() => { " + STATE.replace("arguments[0]", "'" + LIST + "'") + " })(); return s.sel[1] === 'true' ? s : null", 60)
    assert s["sel"] == ["false", "true"]
    _key(drv, Keys.HOME)
    assert drv.execute_script(STATE, LIST)["active"] == s["ids"][0]
    _key(drv, Keys.END)
    assert drv.execute_script(STATE, LIST)["active"] == s["ids"][1]
    drv.execute_script("document.querySelector(arguments[0]).focus()", LIST)
    U.keys(drv, Keys.CONTROL, "a")          # Ctrl held while "a" is typed (send_keys would release it first)
    s = H.wait(drv, "const s = (() => { " + STATE.replace("arguments[0]", "'" + LIST + "'") + " })(); return s.sel.every((x) => x === 'true') ? s : null", 60)
    written = drv.execute_script("const s = window.__mace.setup.state(); return s.saved ? 1 : 0")
    drv.execute_script("document.querySelector(arguments[0]).focus()", LIST)
    _key(drv, Keys.ENTER)
    assert drv.execute_script("const s = window.__mace.setup.state(); return s.saved ? 1 : 0") == written


def test_each_option_says_the_specs_sentence_and_the_count_is_announced(app):
    drv = app[0]
    U.reset(drv)
    _two(drv)
    names = drv.execute_script("return [...document.querySelectorAll(arguments[0] + ' [role=option]')].map((o) => o.getAttribute('aria-label'))", LIST)
    assert names[1] == AFM2
    live = H.wait(drv, "const l = document.querySelector('#inspector .sf-mag-live'); return l && /found/.test(l.textContent) ? [l.textContent, l.getAttribute('aria-live')] : null", 60)
    assert live == ["2 antiferromagnetic orderings found", "polite"]
