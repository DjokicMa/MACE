"""The Build menu's Builder rows say why they are grayed, and the menu follows the builders' arrival.

- Under Build > Builder every row that cannot run shows its reason as a visible second line, whole (not cut), which
  is also its description for a screen reader: a row grayed by the open document says which document it needs; a
  "(needs setup)" row says what it needs. Rows of other menus are drawn as before (their reason only in the tooltip).
- A Build menu opened while the builders load is drawn again when they arrive (its last row becomes Builder) without
  being opened again, with the keyboard focus kept in it; it asks for the manifest once per open, also after a failure.
- When the builders cannot be listed, the failure row fits the menu at 1280x800; its tooltip and its description hold
  the whole text.

Through the real ``mace gui`` child process in Firefox and Chromium (when a chromedriver is found), at 1280x800 and
1920x1200, with no document and on ``structures/MgO.cif``.
"""
import os
import shutil
import time
from pathlib import Path

import pytest

import guiharness as H
import p4util as U

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")

GUI_DIR = Path(__file__).resolve().parent
MGO = "structures/MgO.cif"
FAILED = "The builders could not be listed"


def _extra(kinds=None):
    return dict(MACE_GUI_TEST_HOOKS="1", MACE_GUI_NO_WARMUP="1", MACE_GUI_MAX_WORKERS="2", PYTHONPATH=str(GUI_DIR),
                **({"MACE_GUI_TEST_BUILDER_KINDS": kinds} if kinds else {}))


def _driver(name):
    if name == "firefox":
        return H.firefox()
    driver = os.environ.get("MACE_GUI_CHROMEDRIVER") or shutil.which("chromedriver")
    binary = os.environ.get("MACE_GUI_CHROME") or next((shutil.which(n) for n in H.CHROME_NAMES if shutil.which(n)), None)
    if not (driver and binary):
        pytest.skip("[needs Chromium] no chromedriver or no Chromium-family browser found")
    return H.chromium()


@pytest.fixture(scope="module")
def served(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("bldwhy")
    root, xdg = H.examples_copy(tmp), tmp / "xdg"
    proc, base, _ = H.start_server(root, xdg, **_extra(), XDG_DATA_HOME=str(tmp / "data"))
    st, _, manifest = U.req(base, "api/builder/manifest")
    assert st == 200, manifest
    yield {"base": base, "manifest": manifest}
    proc.terminate()
    proc.wait(timeout=15)


@pytest.fixture(scope="module", params=["firefox", "chromium"])
def browser(request):
    drv = _driver(request.param)
    try:
        yield drv
    finally:
        drv.quit()


def _wait_kinds(drv, timeout=90):
    H.wait(drv, "return window.__mace.commands.some((c) => c.id === 'build.nano.tube')", timeout)


def _open_build(drv):
    drv.execute_script("""const b = [...document.querySelectorAll('.menu-top')].find((x) => x.textContent.trim() === 'Build');
        b.focus(); b.dispatchEvent(new KeyboardEvent('keydown', {key: 'ArrowDown', bubbles: true, cancelable: true}))""")
    H.wait(drv, "return !!document.querySelector('.menu[aria-label=\"Build\"]')", 10)


def _close(drv):
    for _ in range(4):
        drv.execute_script("const a = document.activeElement || document.body; a.dispatchEvent(new KeyboardEvent('keydown', {key: 'Escape', bubbles: true, cancelable: true}))")
    H.wait(drv, "return !document.querySelector('.menu')", 10)


def _open_sub(drv, menu, label):
    drv.execute_script("[...document.querySelectorAll('.menu[aria-label=\"' + arguments[1] + '\"] .menu-item')].find((b) => b.querySelector('.lbl') && b.querySelector('.lbl').textContent.trim() === arguments[0]).click()", label, menu)
    H.wait(drv, "return !!document.querySelector('.menu[aria-label=\"' + arguments[0] + '\"]')", 10, label)


#: every row of a menu: its command, whether grayed, its label, and its visible second line (shown, whole, the
#: description it is) or none
ROWS = """return [...document.querySelectorAll('.menu[aria-label="' + arguments[0] + '"] .menu-item')].map((b) => {
  const w = b.querySelector('.menu-why'), d = b.getAttribute('aria-describedby');
  return {id: b.dataset.cmdId || null, sub: b.dataset.sub !== undefined, off: b.getAttribute('aria-disabled') === 'true',
    label: (b.querySelector('.lbl') || b).textContent, title: b.title,
    why: w ? {text: w.textContent, shown: w.getClientRects().length > 0, cut: w.scrollWidth > w.clientWidth + 1,
              described: d === w.id} : null}; })"""


def _builder_rows(drv):
    """Build > Builder and each of its submenus, opened in turn: every kind row."""
    _open_build(drv)
    _open_sub(drv, "Build", "Builder")
    top = drv.execute_script(ROWS, "Builder")
    rows = [r for r in top if r["id"]]
    for cat in [r["label"] for r in top if r["sub"]]:
        _open_sub(drv, "Builder", cat)
        rows += drv.execute_script(ROWS, cat)
        drv.execute_script("document.querySelector('.menu[aria-label=\"Builder\"]').focus()")
    _close(drv)
    return rows


@pytest.mark.parametrize("size", [(1280, 800), (1920, 1200)], ids=["1280x800", "1920x1200"])
@pytest.mark.parametrize("doc", [None, MGO], ids=["no-document", "MgO"])
def test_every_builder_row_that_cannot_run_shows_why(browser, served, doc, size):
    drv = browser
    H.load(drv, served["base"])
    H.set_viewport(drv, *size)
    _wait_kinds(drv)
    if doc:
        U.open_doc(drv, doc)
    rows = _builder_rows(drv)
    off = [r for r in rows if r["off"]]
    setup = [r for r in rows if r["label"].endswith(" (needs setup)")]
    assert off, "no grayed Builder row"            # a document-only kind is grayed in both states
    for r in off + setup:
        assert r["why"] and r["why"]["shown"] and not r["why"]["cut"] and r["why"]["described"], r
        assert r["why"]["text"].strip(), r
    for r in setup:
        assert not r["off"] and r["why"]["text"].startswith("Needs "), r
    print(f"{drv.name} {size} {doc}: {len(rows)} rows, {len(off)} grayed, {len(setup)} needs setup")
    # every other menu draws a grayed row as before: its reason only in the tooltip and a hidden description
    _open_build(drv)
    plain = drv.execute_script("return [...document.querySelectorAll('.menu[aria-label=\"Build\"] .menu-why')].length")
    _close(drv)
    assert plain == 0
    U.no_errors(drv)


def test_an_open_build_menu_follows_the_builders_arrival(browser, tmp_path):
    drv = browser
    root, xdg = H.examples_copy(tmp_path), tmp_path / "xdg"
    proc, base, _ = H.start_server(root, xdg, **_extra("bld_slow_manifest_kinds"), XDG_DATA_HOME=str(tmp_path / "data"))
    try:
        H.load(drv, base)
        _open_build(drv)
        assert drv.execute_script("return [...document.querySelectorAll('.menu[aria-label=\"Build\"] .lbl')].pop().textContent").startswith("Loading the builders")
        drv.execute_script("""const r = [...document.querySelectorAll('.menu[aria-label="Build"] .menu-item')], b = r.filter((x) => x.dataset.cmdId)[1];
            r.forEach((x) => x.classList.toggle('active', x === b)); b.focus();""")
        want = drv.execute_script("return document.activeElement.dataset.cmdId")
        H.wait(drv, "return window.__mace.commands.some((c) => c.id === 'build.nano.tube')", 90)
        t0 = time.monotonic()
        H.wait(drv, "const m = document.querySelector('.menu[aria-label=\"Build\"]');"
               " return !!m && [...m.querySelectorAll('.lbl')].pop().textContent === 'Builder'", 1)
        assert time.monotonic() - t0 <= 1.0
        got = drv.execute_script("const a = document.activeElement; return [!!a.closest('.menu[aria-label=\"Build\"]'), a.dataset.cmdId]")
        assert got == [True, want], got
        _close(drv)
        U.no_errors(drv)
    finally:
        proc.terminate()
        proc.wait(timeout=15)


def test_a_failed_listing_fits_its_row_and_is_asked_once_per_open(browser, tmp_path):
    drv = browser
    root, xdg = H.examples_copy(tmp_path), tmp_path / "xdg"
    proc, base, _ = H.start_server(root, xdg, **_extra("bld_dialog_no_such_module"))
    try:
        H.load(drv, base)
        H.set_viewport(drv, 1280, 800)
        H.wait(drv, "return [...document.querySelectorAll('#toasts > *')].some((t) => t.textContent.includes(arguments[0]))", 60, FAILED)
        items = drv.execute_script("return window.__mace.menus().find((m) => m.label === 'Build').items")
        assert items[-1]["label"].startswith(FAILED + ": "), items
        t = H.now_ms(drv)
        _open_build(drv)
        H.wait(drv, "const m = document.querySelector('.menu[aria-label=\"Build\"]'); return !!m", 5)
        H.wait(drv, "return performance.now() - arguments[0] > 3000", 10, t)     # the menu stays open 3 s
        asked = H.requests_since(drv, t, "api/builder/manifest")
        row = drv.execute_script("""const b = [...document.querySelectorAll('.menu[aria-label="Build"] .menu-item')].pop(), l = b.querySelector('.lbl'),
            d = document.getElementById(b.getAttribute('aria-describedby') || '-');
            return {label: l.textContent, cut: l.scrollWidth > l.clientWidth + 1, title: b.title, off: b.getAttribute('aria-disabled'),
                    described: d ? d.textContent : null}""")
        _close(drv)
        assert len(asked) <= 1, asked
        assert not row["cut"], row
        assert row["off"] == "true" and row["title"].startswith(FAILED + ": ") and len(row["title"]) > len(row["label"]), row
        assert row["described"] == row["title"], row
    finally:
        proc.terminate()
        proc.wait(timeout=15)


def test_a_failure_under_an_open_build_menu_asks_nothing_more(browser, tmp_path):
    """The menu is open while the listing fails: it is drawn again with the failure row and asks for nothing more
    while it stays open (the open itself shares the request already in flight)."""
    drv = browser
    root, xdg = H.examples_copy(tmp_path), tmp_path / "xdg"
    proc, base, _ = H.start_server(root, xdg, **_extra("bld_slow_manifest_kinds"), MACE_TEST_MANIFEST_FAILS="1",
                                   XDG_DATA_HOME=str(tmp_path / "data"))
    try:
        H.load(drv, base)
        drv.execute_script("""const mf = window.__mf = {starts: [], settled: null}, f0 = window.fetch;
            window.fetch = (u, o) => { const p = f0(u, o); if (String(u).includes('builder/manifest')) { mf.starts.push(performance.now());
              p.then(() => {}, () => {}).finally(() => { if (mf.settled === null) mf.settled = performance.now(); }); } return p; };""")
        _open_build(drv)
        H.wait(drv, "const m = document.querySelector('.menu[aria-label=\"Build\"]');"
               " return !!m && [...m.querySelectorAll('.lbl')].pop().textContent.startsWith(arguments[0])", 90, FAILED)
        t = H.now_ms(drv)
        H.wait(drv, "return performance.now() - arguments[0] > 3000", 10, t)
        assert drv.execute_script("return !!document.querySelector('.menu[aria-label=\"Build\"]')")
        later = drv.execute_script("const m = window.__mf; return m.settled === null ? m.starts.length : m.starts.filter((x) => x > m.settled).length")
        _close(drv)
        assert later == 0, later
    finally:
        proc.terminate()
        proc.wait(timeout=15)
