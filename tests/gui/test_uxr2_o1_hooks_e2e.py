"""U-165, U-166, U-171, U-198 (UXR-G3, the shell's hooks): what the later GUI packages build on, in Firefox and Chromium.

- The toolbar: every button and group carries ``data-tb`` (its command id or the group's name); "mace-toolbar" goes
  out with the toolbar when its size changes; the toolbar is one Tab stop and the arrow keys move inside it.
- The bottom tabs: "mace-bottom-tabs" goes out with the strip and the active tab when a tab is chosen;
  ``showBottomTab`` is the shell's ``showBottom``.
- The status bar names the focused group's document: MgO.cif left, NaCl.cif right with the focus, the bar shows
  NaCl's cell. Every item carries ``data-st-priority`` (0 never given up, 5 first).
- ``openResults(path, view)``, ``openPlot(path, kind)`` and ``setInspectorHeading(text)`` on the shell API and on the
  Database view's host; ``calcOf``, ``opensAsResults`` and ``openResults`` on the FREQ view's host."""
import lzma
import shutil

import pytest

import guiharness as H
import p4util as U

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")

SUITE = H.REPO_ROOT / "examples" / "suite" / "2-dense-3d" / "diamond"
FILES = {"diamond_opt.out": SUITE / "OPT" / "diamond_opt.out.xz", "diamond_freq.out": SUITE / "FREQ" / "diamond_freq.out.xz",
         "diamond_qha.out": SUITE / "QHA" / "diamond_qha.out.xz", "diamond_band.BAND.DAT": SUITE / "BAND" / "diamond_band.BAND.DAT.xz"}
PRIORITY = {"st-conn": 0, "st-doc": 0, "st-task": 0, "st-panels": 1, "st-bell": 1, "st-jobs": 1, "st-storage": 1, "st-slurm": 1,
            "st-cpu": 1, "st-no3d": 1, "st-group": 1, "st-update": 1, "st-sel": 2, "st-sg": 3, "st-cell": 4, "st-cursor": 5}
REGION = """const e = document.activeElement; return e.closest('#toolbar') ? 'toolbar' : e.closest('#menubar') ? 'menubar'
  : e.closest('#activity') ? 'activity' : e.closest('#explorer') ? 'explorer' : e.closest('#doc-tabs') ? 'doctabs' : 'other';"""


@pytest.fixture(scope="module", params=["firefox", "chromium"])
def app(request, tmp_path_factory):
    tmp = tmp_path_factory.mktemp("o1hooks")
    root = H.examples_copy(tmp)
    (root / "suite").mkdir()
    for n, src in FILES.items():
        (root / "suite" / n).write_bytes(lzma.decompress(src.read_bytes()))
    for n in ("FREQ/diamond_freq.d12", "QHA/diamond_qha.d12"):
        shutil.copyfile(SUITE / n, root / "suite" / n.split("/")[1])
    proc, base, _ = H.start_server(root, tmp / "xdg", MACE_GUI_TEST_HOOKS="1")
    drv = None
    try:
        drv = H.browser(request.param, width=1280, height=800)
        drv.set_script_timeout(180)
        H.load(drv, base)
        yield drv, request.param
    finally:
        if drv is not None:
            drv.quit()
        proc.terminate()
        proc.wait(timeout=15)


@pytest.fixture
def fresh(app):
    drv = app[0]
    drv.execute_script("window.__mace.closeAll(); if (window.__maceGroups.isOpen()) window.__maceGroups.closeGroup();"
                       "document.querySelectorAll('#toasts > *').forEach((t) => t.remove()); window.__maceErrors.length = 0;")
    H.set_viewport(drv, 1280, 800)
    return app


def opened(drv, js):
    """Run a shell call that may open a document; the active document's kind and title once it settles."""
    return drv.execute_async_script(
        "const done = arguments[arguments.length - 1]; const r = (" + js + ");"
        "Promise.resolve(r).then((v) => done({ret: v === false ? false : !!v, doc: window.__mace.doc() && {kind: window.__mace.doc().kind,"
        " title: window.__mace.doc().title}}), (e) => done({err: String(e)}))")


def test_toolbar_items_event_and_one_tab_stop(fresh):
    drv, name = fresh
    bad = drv.execute_script("return [...document.querySelectorAll('#toolbar button, #toolbar .tb-group, #toolbar .segment')]"
                             ".filter((e) => !e.dataset.tb).map((e) => e.outerHTML.slice(0, 80))")
    assert not bad, bad
    tbs = drv.execute_script("return [...document.querySelectorAll('#toolbar [data-tb]')].map((e) => e.dataset.tb)")
    assert {"file", "edit", "tool", "view", "file.open", "file.save", "tool.select", "calc.setup", "build.clean"} <= set(tbs), tbs
    assert len(tbs) == len(set(tbs)), tbs
    # the event comes with the toolbar when its size changes
    drv.execute_script("window.__o1tb = []; document.addEventListener('mace-toolbar', (e) => window.__o1tb.push(e.detail.el && e.detail.el.id))")
    H.set_viewport(drv, 1100, 800)
    H.wait(drv, "return window.__o1tb.length > 0", 10)
    assert set(drv.execute_script("return window.__o1tb")) == {"toolbar"}
    H.set_viewport(drv, 1280, 800)
    # Tab from the menu bar: the toolbar is one stop, and the next region comes within 6 stops
    drv.execute_script("document.querySelector('.menu-top').focus()")
    from selenium.webdriver.common.keys import Keys
    seq = []
    for _ in range(8):
        drv.switch_to.active_element.send_keys(Keys.TAB)
        seq.append(drv.execute_script(REGION))
        if seq[-1] not in ("menubar", "toolbar"):
            break
    assert seq.count("toolbar") == 1 and seq[-1] == "activity" and len(seq) <= 6, seq
    # inside it, the arrow keys move from button to button and keep one stop
    drv.execute_script("document.querySelector('#toolbar button[tabindex=\"0\"]').focus()")
    first = drv.execute_script("return document.activeElement.dataset.tb")
    drv.switch_to.active_element.send_keys(Keys.ARROW_RIGHT)
    second = drv.execute_script("return document.activeElement.dataset.tb")
    assert first == "file.open" and second == "file.save", (first, second)
    drv.switch_to.active_element.send_keys(Keys.END)
    assert drv.execute_script("return document.activeElement.dataset.tb") == "calc.setup"
    assert drv.execute_script("return document.querySelectorAll('#toolbar button[tabindex=\"0\"]').length") == 1
    U.no_errors(drv)


def test_bottom_tabs_event_and_alias(fresh):
    drv, name = fresh
    drv.execute_script("window.__o1bt = []; document.addEventListener('mace-bottom-tabs', (e) => window.__o1bt.push([e.detail.el && e.detail.el.id, e.detail.active]))")
    drv.execute_script("window.__mace.shellApi().showBottomTab('timeline')")
    H.wait(drv, "return window.__o1bt.some((x) => x[1] === 'timeline')", 10)
    assert all(x[0] == "bottom-tabs" for x in drv.execute_script("return window.__o1bt"))
    assert drv.execute_script("return document.querySelector('.bottom-tab.active').dataset.bottom") == "timeline"
    drv.execute_script("window.__mace.shellApi().showBottom('atoms')")
    H.wait(drv, "return window.__o1bt.some((x) => x[1] === 'atoms')", 10)
    U.no_errors(drv)


def test_status_bar_names_the_focused_groups_document(fresh):
    drv, name = fresh
    U.open_doc(drv, "structures/MgO.cif")
    drv.execute_async_script("const done = arguments[0]; window.__maceGroups.openToSide('structures/NaCl.cif').then(() => done(1), () => done(0))")
    H.wait(drv, "const o = window.__maceGroups.other(); return o && o.active() && o.active().title === 'NaCl.cif'", 60)
    H.wait(drv, "return window.__maceGroups.state().focused === 'side' && /a 5\\.640/.test(document.querySelector('#statusbar').innerText)", 30)
    bar = drv.execute_script("return document.querySelector('#statusbar').innerText")
    assert "4.212" not in bar and "Right group" in bar, bar
    items = drv.execute_script("return [...document.querySelectorAll('#statusbar > *')].filter((e) => e.id).map((e) => [e.id, e.dataset.stPriority])")
    assert items and all(i in PRIORITY and p == str(PRIORITY[i]) for i, p in items), items
    drv.execute_script("window.__maceGroups.focusLeft()")
    H.wait(drv, "return /a 4\\.212/.test(document.querySelector('#statusbar').innerText)", 30)
    drv.execute_script("window.__maceGroups.closeGroup()")
    U.no_errors(drv)


def test_open_results_on_each_view(fresh):
    drv, name = fresh
    drv.execute_async_script("const done = arguments[0]; window.MACE.loadFiles().then(() => done(1), () => done(0))")
    want = {"results": "mech", "run": "runplot", "modes": "freq", "structure": None, "thermo": None}
    for view, kind in want.items():
        drv.execute_script("window.__mace.closeAll()")
        r = opened(drv, f"window.__mace.shellApi().openResults('suite/diamond_opt.out', '{view}')")
        assert r.get("ret") is True and r["doc"], (view, r)
        assert r["doc"]["kind"] == kind if kind else r["doc"]["kind"] in ("structure", "trajectory"), (view, r)
        if view == "thermo":        # an MD run's Thermo view is in the Properties tab
            assert drv.execute_script("return document.querySelector('.bottom-tab.active').dataset.bottom") == "properties"
    drv.execute_script("window.__mace.closeAll()")
    U.open_doc(drv, "materials.db", wait_atoms=False)
    H.wait(drv, "return !!window.__mace.viewHosts().db", 60)
    assert drv.execute_script("return window.__mace.viewHosts().db.openResults('suite/nowhere.out', 'run')") is False
    assert drv.execute_script("return window.__mace.shellApi().openResults('suite/nowhere.out', 'results')") is False
    r = opened(drv, "window.__mace.viewHosts().db.openResults('suite/diamond_opt.out', 'run')")
    assert r["ret"] is True and r["doc"]["kind"] == "runplot", r
    U.no_errors(drv)


def test_freq_host_members(fresh):
    drv, name = fresh
    drv.execute_async_script("const done = arguments[0]; window.MACE.loadFiles().then(() => done(1), () => done(0))")
    for p in ("suite/diamond_freq.out", "suite/diamond_qha.out"):
        H.wait(drv, "const d = window.MACE.state.details && window.MACE.state.details[arguments[0]]; return !!(d && d.refined)", 120, p)
    U.open_doc(drv, "suite/diamond_freq.out", wait_atoms=False)
    H.wait(drv, "return !!window.__mace.viewHosts().freq", 60)
    got = drv.execute_script("const h = window.__mace.viewHosts().freq; return ['suite/diamond_freq.out', 'suite/diamond_qha.out']"
                             ".map((p) => [h.calcOf(p), h.opensAsResults(p)])")
    assert got == [["FREQ", False], ["QHA", True]], got
    r = opened(drv, "window.__mace.viewHosts().freq.openResults('suite/diamond_qha.out')")
    assert r["doc"]["kind"] == "mech", r
    assert drv.execute_script("return typeof window.__mace.viewHosts().freq.openMech") == "function"
    U.no_errors(drv)


def test_open_plot(fresh):
    drv, name = fresh
    drv.execute_async_script("const done = arguments[0]; window.MACE.loadFiles().then(() => done(1), () => done(0))")
    r = opened(drv, "window.__mace.shellApi().openPlot('suite/diamond_band.BAND.DAT', 'band')")
    assert r["ret"] is True and r["doc"]["kind"] == "plot", r
    assert drv.execute_script("return window.__mace.shellApi().openPlot('structures/MgO.cif', 'band')") is False
    assert drv.execute_script("return window.__mace.shellApi().openPlot('suite/diamond_band.BAND.DAT', 'ir')") is False
    U.no_errors(drv)


def test_inspector_heading(fresh):
    drv, name = fresh
    U.open_doc(drv, "materials.db", wait_atoms=False)
    head = "return (document.querySelector('#inspector .insp-section[data-key=\"material\"] .insp-head > span') || {}).textContent"
    H.wait(drv, head.replace("return ", "return !!"), 60)
    assert drv.execute_script(head) == "Selected material"
    drv.execute_script("window.__mace.shellApi().setInspectorHeading('SELECTED CALCULATION')")
    assert drv.execute_script(head) == "SELECTED CALCULATION"
    drv.execute_script("window.__mace.viewHosts().db.setInspectorHeading('SELECTED MATERIAL')")
    assert drv.execute_script(head) == "SELECTED MATERIAL"
    drv.execute_script("window.__mace.shellApi().setInspectorHeading(null)")
    assert drv.execute_script(head) == "Selected material"
    U.no_errors(drv)
