"""UXR2-o3 row 2 (U-186): the Inspector no longer carries the 1.1.x editor card "More editing (classic)"; every
control of it has a newer home, and the three the card alone seemed to hold do their job there, in the browser
MACE_GUI_BROWSER names (Firefox, then Chromium), at 1280x800:
"Move by" a vector is the Move tool's Move by panel (Cartesian Δx Δy Δz, Apply); the per-pair bond limit is
Calculate Bonds' Element pairs (Max); "Save CIF: symmetrized / P1" is File > Export Structure > CIF (P1) and
CIF (Symmetrized).
"""
import time

import pytest

import guiharness as H
import p4util as U

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    a = U.start_app(tmp_path_factory.mktemp("o3classic"))
    try:
        yield a
    finally:
        U.stop_app(a)


@pytest.fixture
def fresh(app):
    drv = app[0]
    U.reset(drv)
    drv.execute_script("window.__mace.closeAll(true)")
    H.wait(drv, "return !document.querySelector('.doc-tab')", 10)
    for n in ("explorer", "inspector", "bottom"):
        if drv.execute_script("return document.getElementById('shell').classList.contains('no-' + arguments[0])", n):
            drv.execute_script("window.__mace.run('view.' + arguments[0])", n)
    return app


def edit_mgo(drv):
    U.open_doc(drv, "structures/MgO.cif")
    drv.execute_script("window.__mace.run('build.editStructure')")
    H.wait(drv, "const e = window.__mace.editor && window.__mace.editor.doc(); return e && e.srv.session", 30)
    U.wait_idle(drv)


def menu_item(drv, top, cmd, timeout=15):
    """The visible entry ``cmd`` of the menu ``top``, the menu opened by a click on its title as often as it takes."""
    find = "const e = document.querySelector(`.menu-item[data-cmd-id='${arguments[0]}']`); return e && e.offsetParent ? e : null"
    is_open = ("const b = [...document.querySelectorAll('.menu-top')].find(x => x.textContent === arguments[0]); "
               "return !!b && b.getAttribute('aria-expanded') === 'true'")
    end = time.time() + timeout
    while time.time() < end:
        e = drv.execute_script(find, cmd)
        if e:
            return e
        if not drv.execute_script(is_open, top):
            [b for b in drv.find_elements("css selector", ".menu-top") if b.text == top][0].click()
        drv.execute_async_script("const d = arguments[0]; requestAnimationFrame(() => requestAnimationFrame(d))")
    raise AssertionError(f"menu item {cmd} of {top} not shown within {timeout} s")


def test_the_advanced_inspector_has_no_classic_card(fresh):
    drv = fresh[0]
    edit_mgo(drv)
    drv.execute_script("const b = document.querySelector(`#inspector .insp-tier [data-tier-pick='advanced']`); if (b) b.click()")
    H.wait(drv, "return !!document.querySelector('#inspector .insp-section[data-key=symmetry]')", 10)
    keys = drv.execute_script("return [...document.querySelectorAll('#inspector .insp-section')].map((s) => s.dataset.key)")
    assert "classic" not in keys, keys
    assert "more editing (classic)" not in drv.find_element("id", "inspector").text.lower()
    assert drv.execute_script("return !document.querySelector('#inspector #e-add, #inspector #e-counts')")
    U.no_errors(drv)


def test_the_move_tool_moves_the_selection_by_a_typed_vector(fresh):
    drv = fresh[0]
    edit_mgo(drv)
    drv.execute_script("window.__mace.run('build.symModeP1')")
    U.wait_idle(drv)
    f0 = U.ed_state(drv)["frac"]
    c0 = drv.execute_script("return window.__mace.editor.doc().structure.cart.map((p) => p.slice())")
    drv.execute_script("const e = window.__mace.editor.doc(); e.selection = new Set([0, 1]); "
                       "document.dispatchEvent(new CustomEvent('mace-selection'))")
    menu_item(drv, "Tools", "tool.move").click()
    H.wait(drv, "return [...document.querySelectorAll('.gz-d')].filter((i) => i.offsetParent).length === 3", 10)
    drv.execute_script("const b = [...document.querySelectorAll('.gz-frame button')].find((x) => x.dataset.f === 'cart'); if (b) b.click()")
    fields = [i for i in drv.find_elements("css selector", ".gz-d") if i.is_displayed()]
    fields[0].send_keys("0.5")
    fields[1].send_keys("0.3")          # inside the cell: no wrap
    drv.find_element("css selector", ".gz-btn[data-act=apply]").click()
    U.wait_idle(drv)
    st = U.ed_state(drv)
    c1 = drv.execute_script("return window.__mace.editor.doc().structure.cart")
    for i in (0, 1):
        d = [c1[i][k] - c0[i][k] for k in range(3)]
        assert abs(d[0] - 0.5) < 1e-6 and abs(d[1] - 0.3) < 1e-6 and abs(d[2]) < 1e-6, (i, d)
    assert [st["frac"][i] for i in range(2, len(f0))] == f0[2:]                 # nothing else moved
    assert st["rows"][-1] == "Move 2 Atoms", st["rows"]                          # one undo step
    drv.execute_script("window.__mace.run('tool.select')")
    U.no_errors(drv)


def test_calculate_bonds_limits_a_pair_to_a_length(fresh):
    drv = fresh[0]
    U.open_doc(drv, "structures/MgO.cif")
    menu_item(drv, "Build", "build.calculateBonds").click()
    H.wait(drv, "return !!document.querySelector('#bonds-dialog #bd-found tr')", 20)
    found = drv.execute_script("return [...document.querySelectorAll('#bd-found tr')].map((t) => t.cells[0].textContent)")
    assert "Mg–O" in found, found
    drv.find_element("css selector", "#bonds-dialog [data-v=add]").click()
    row = drv.find_elements("css selector", "#bd-rules tr")[-1]
    row.find_element("css selector", "[data-r=a]").send_keys("Mg")
    row.find_element("css selector", "[data-r=b]").send_keys("O")
    row.find_element("css selector", "[data-r=max]").send_keys("1.5")
    H.wait(drv, "return ![...document.querySelectorAll('#bd-found tr')].some((t) => t.cells[0].textContent === 'Mg–O')", 15)
    drv.find_element("css selector", "#bonds-dialog [data-v=apply]").click()
    H.wait(drv, "const v = window.__mace.display.of(window.__mace.activeDoc()).bondPairs; return !!v && !!v['Mg-O']", 10)
    assert drv.execute_script("return window.__mace.display.of(window.__mace.activeDoc()).bondPairs") == {"Mg-O": {"max": 1.5}}
    U.no_errors(drv)


@pytest.mark.parametrize("cmd, name", [("file.export.CIF", "MgO_P1.cif"), ("file.export.CIFSym", "MgO_Fm-3m_225.cif")])
def test_export_structure_saves_a_p1_or_symmetrized_cif(fresh, cmd, name):
    drv, downloads = fresh[0], fresh[5]
    target = downloads / name
    if target.exists():
        target.unlink()
    U.open_doc(drv, "structures/MgO.cif")
    menu_item(drv, "File", "file.saveAs")              # the File menu open: Export Structure is its submenu
    sub = [e for e in drv.find_elements("css selector", ".menu-item") if e.is_displayed() and e.text.startswith("Export Structure")]
    assert sub, "no Export Structure entry"
    sub[0].click()
    H.wait(drv, "const e = document.querySelector(`.menu-item[data-cmd-id='${arguments[0]}']`); return !!e && !!e.offsetParent", 10, cmd)
    drv.execute_script("document.querySelector(`.menu-item[data-cmd-id='${arguments[0]}']`).click()", cmd)
    end = time.time() + 20
    while time.time() < end and not (target.exists() and target.stat().st_size > 0):
        drv.execute_async_script("const d = arguments[0]; setTimeout(d, 200)")
    text = target.read_text()
    if cmd == "file.export.CIF":
        assert "P 1" in text and text.count(" Mg") + text.count("\nMg") >= 4, text[:400]
    else:
        assert "Fm-3m" in text and "225" in text, text[:400]
    U.no_errors(drv)
