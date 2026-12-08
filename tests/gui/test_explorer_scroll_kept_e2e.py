"""The Explorer's file list stays where the user scrolled it when an action redraws it (Marcus, round 299: "files list
moves to the top of the list whenever you select a file"; 1.1.6 kept the offset in both browsers).

A folder of 2,000 small .xyz files and a subfolder beside a copy of examples/suite, served by the real `mace gui`, in
Firefox and, when a chromedriver is found, in Chromium, 1280 x 800. For each action (a click, a second file,
Ctrl-click, Shift-click, ArrowDown three times then Enter, a file written into the folder above the shown rows, the
filter then a click) the list is scrolled so that a row near 60 % of the files sits in the middle, and for 3 s after
the action (until the new file is listed, for the watcher) every frame reads the list's offset and the acted-on row:
the offset stays within one row's height, the row's top within 2 px, the row is the same element and never lost the
focus it held. The details pass (formula and atom count, which give long names a second
line) keeps the focused row at its place too.

Sources of the bounds: measured in both browsers before this fix: Chromium reset the offset to 0 on every action
(34363 -> 0 for a click), Firefox moved the picked row 616 px on the details pass; one row is 28 px high at 1280 x 800.
"""
import os
import re
import shutil

import pytest

import guiharness as H
import p4util as U

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
from selenium.webdriver.common.action_chains import ActionChains  # noqa: E402
from selenium.webdriver.common.by import By  # noqa: E402
from selenium.webdriver.common.keys import Keys  # noqa: E402

STATIC = H.REPO_ROOT / "mace" / "gui" / "static"
SUITE = H.REPO_ROOT / "examples" / "suite"
N_BIG = 2000

# the row at `frac` of the chosen part of the list (the big folder, or the suite's files), scrolled to the list's middle
CENTER = """const s = document.getElementById('file-list'), big = arguments[0], frac = arguments[1], avoid = arguments[2];
const rows = [...s.querySelectorAll('.file[data-path]')].filter((r) => r.dataset.path.startsWith('big/') === big
  && !avoid.includes(r.dataset.path) && !r.classList.contains('active'));
const r = rows[Math.floor(rows.length * frac)], b = s.getBoundingClientRect();
s.scrollTop += r.getBoundingClientRect().top - (b.top + b.height / 2);
return r.dataset.path"""
# the acted-on row and the list's offset, kept for SAMPLE; the row's blurs from now on are counted (a row taken out of
# the page while it holds the focus loses it, even when it is put back)
MARK = """const s = document.getElementById('file-list'), a = document.activeElement;
const path = arguments[0] || (a && a.dataset ? a.dataset.path : null);
const el = s.querySelector(`.file[data-path="${CSS.escape(path)}"]`), b = el.getBoundingClientRect();
const lost = window.__lostFocus = { n: 0 };
el.addEventListener('blur', () => { lost.n++; });
window.__keep = { el, path, top: s.scrollTop, y: b.top - s.getBoundingClientRect().top, h: b.height };
return path"""
# every frame for arguments[0] ms (and 1 s past the moment a row arguments[1] is listed, when one is asked):
# the largest change of the offset and of the row's top, then whether it is the same element and holds the focus
SAMPLE = """const ms = arguments[0], want = arguments[1], done = arguments[arguments.length - 1];
const k = window.__keep, s = document.getElementById('file-list'), t0 = performance.now();
let dTop = 0, dY = 0, lost = 0, listed = null;
const look = () => {
  const r = s.querySelector(`.file[data-path="${CSS.escape(k.path)}"]`), now = performance.now();
  dTop = Math.max(dTop, Math.abs(s.scrollTop - k.top));
  if (r) dY = Math.max(dY, Math.abs(r.getBoundingClientRect().top - s.getBoundingClientRect().top - k.y)); else lost++;
  if (want && listed === null && s.querySelector(`.file[data-path="${CSS.escape(want)}"]`)) listed = now;
  const end = want ? (listed !== null ? listed + 1000 : t0 + 20000) : t0 + ms;
  if (now < end) { requestAnimationFrame(look); return; }
  done({ path: k.path, dTop: Math.round(dTop), dY: Math.round(dY), lost, h: Math.round(k.h), same: r === k.el,
         focused: !!r && document.activeElement === r, blurred: window.__lostFocus.n, listed: want ? listed !== null : null,
         top0: Math.round(k.top), top1: Math.round(s.scrollTop) });
};
requestAnimationFrame(look)"""
# the details pass (formula and atom count) drawn again while a suite row near 60 % holds the focus
DETAILS = """const done = arguments[arguments.length - 1], M = window.MACE, st = M.state, s = document.getElementById('file-list');
const frame = () => new Promise((ok) => requestAnimationFrame(() => requestAnimationFrame(ok)));
(async () => {
  const kept = st.details; st.details = {}; M.renderFiles(); await frame();
  const rows = [...s.querySelectorAll('.file[data-path]')].filter((r) => !r.dataset.path.startsWith('big/'));
  const r = rows[Math.floor(rows.length * 0.6)], b = s.getBoundingClientRect();
  s.scrollTop += r.getBoundingClientRect().top - (b.top + b.height / 2); await frame();
  r.focus({ preventScroll: true });
  const y0 = r.getBoundingClientRect().top - s.getBoundingClientRect().top, top0 = s.scrollTop;
  st.details = kept; M.renderFiles(); await frame();
  const r2 = s.querySelector(`.file[data-path="${CSS.escape(r.dataset.path)}"]`);
  const above = [...s.querySelectorAll('.file.det-wrap[data-path]')].filter((x) => x.compareDocumentPosition(r2) & 4).length;
  done({ path: r.dataset.path, dy: Math.round(r2.getBoundingClientRect().top - s.getBoundingClientRect().top - y0),
         same: r2 === r, focused: document.activeElement === r2, above, top0: Math.round(top0), top1: Math.round(s.scrollTop) });
})()"""


def _chromium_or_skip():
    driver = os.environ.get("MACE_GUI_CHROMEDRIVER") or shutil.which("chromedriver")
    binary = os.environ.get("MACE_GUI_CHROME") or next((shutil.which(n) for n in H.CHROME_NAMES if shutil.which(n)),
                                                      None)
    if not (driver and binary):
        pytest.skip("[needs Chromium] no chromedriver or no Chromium-family browser found "
                    "(set MACE_GUI_CHROMEDRIVER and MACE_GUI_CHROME)")
    return H.chromium()


@pytest.fixture(scope="module")
def served(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("scroll_kept")
    root = tmp / "root"
    shutil.copytree(SUITE, root / "suite")
    big = root / "big"
    (big / "sub").mkdir(parents=True)
    for k in range(N_BIG):
        (big / f"h2_{k:04d}.xyz").write_text(f"2\nframe {k}\nH 0 0 0\nH 0 0 {0.70 + (k % 50) * 0.001:.3f}\n")
    for k in range(40):
        (big / "sub" / f"h2_sub_{k:03d}.xyz").write_text("2\n\nH 0 0 0\nH 0 0 0.74\n")
    proc, base, _ = H.start_server(root, tmp / "xdg", MACE_GUI_TEST_HOOKS="1")
    yield {"base": base, "root": root}
    proc.terminate()
    proc.wait(timeout=15)


@pytest.fixture(scope="module", params=["firefox", "chromium"])
def browser(request, served):
    drv = H.firefox() if request.param == "firefox" else _chromium_or_skip()
    try:
        H.load(drv, served["base"])
        drv.set_script_timeout(60)
        yield drv, request.param
    finally:
        drv.quit()


@pytest.fixture
def page(browser):
    drv = browser[0]
    U.reset(drv)
    drv.execute_script("const f = document.getElementById('file-filter'); if (f.value) { f.value = '';"
                       " f.dispatchEvent(new Event('input', {bubbles: true})); }")
    H.wait(drv, f"""const st = window.MACE.state; return st.text === '' && st.detailsReady
        && document.querySelectorAll('#file-list .file[data-path^="big/"]').length >= {N_BIG}""", 180)
    yield drv
    U.no_errors(drv)


def _pick(drv, used, big=True, frac=0.6):
    path = drv.execute_script(CENTER, big, frac, used)
    used.append(path)
    drv.execute_script(MARK, path)
    return drv.find_element(By.CSS_SELECTOR, f'#file-list .file[data-path="{path}"]')


def _kept(m, arrows=False):
    """The list did not move under the user: the offset within one row's height (the arrow keys may move it by one
    row to keep the focus shown), the row within 2 px, the same element, and the focus it held never lost."""
    assert m["lost"] == 0 and m["same"], m
    assert m["dTop"] <= m["h"] + 1, m
    assert m["dY"] <= (m["h"] + 2 if arrows else 2), m
    if not arrows:                                 # the arrow keys move the focus on, by design
        assert m["blurred"] == 0, m


def test_a_click_keeps_the_list_where_it_was(page):
    drv, used = page, []
    for big, frac in ((True, 0.6), (True, 0.75), (False, 0.6)):        # a file, a second file, a file of the suite
        el = _pick(drv, used, big, frac)
        ActionChains(drv).move_to_element(el).click().perform()
        m = drv.execute_async_script(SAMPLE, 3000, None)
        _kept(m)
        assert m["focused"], m


def test_ctrl_and_shift_click_keep_the_list_where_it_was(page):
    drv, used = page, []
    for key, big in ((Keys.CONTROL, True), (Keys.SHIFT, True), (Keys.CONTROL, False)):
        el = _pick(drv, used, big, 0.6)
        ActionChains(drv).key_down(key).move_to_element(el).click().key_up(key).perform()
        _kept(drv.execute_async_script(SAMPLE, 3000, None))


def test_the_arrow_keys_then_enter_keep_the_list_where_it_was(page):
    drv, used = page, []
    el = _pick(drv, used)
    drv.execute_script("arguments[0].focus({preventScroll: true})", el)
    ActionChains(drv).send_keys(Keys.ARROW_DOWN).send_keys(Keys.ARROW_DOWN).send_keys(Keys.ARROW_DOWN).perform()
    _kept(drv.execute_async_script(SAMPLE, 800, None), arrows=True)
    drv.execute_script(MARK, None)                                     # the row the arrows reached
    ActionChains(drv).send_keys(Keys.ENTER).perform()
    m = drv.execute_async_script(SAMPLE, 3000, None)
    _kept(m)
    assert m["focused"], m


def test_a_file_written_into_the_folder_keeps_the_focused_row(page, served, browser):
    drv, used = page, []
    el = _pick(drv, used)
    ActionChains(drv).move_to_element(el).click().perform()
    _kept(drv.execute_async_script(SAMPLE, 2500, None))
    drv.execute_script(MARK, None)                                     # the clicked row holds the focus
    name = f"h2_0000_{browser[1]}.xyz"                                 # listed above the shown rows
    (served["root"] / "big" / name).write_text("2\n\nH 0 0 0\nH 0 0 0.74\n")
    m = drv.execute_async_script(SAMPLE, 0, f"big/{name}")
    assert m["listed"], m
    _kept(m)
    assert m["focused"], m


def test_the_filter_then_a_click_keeps_the_list_where_it_was(page):
    drv, used = page, []
    f = drv.find_element(By.CSS_SELECTOR, "#file-filter")
    f.send_keys("h2_1")
    H.wait(drv, "return window.MACE.state.text === 'h2_1' && document.querySelectorAll('#file-list .file').length < 1200", 20)
    el = _pick(drv, used)
    ActionChains(drv).move_to_element(el).click().perform()
    m = drv.execute_async_script(SAMPLE, 3000, None)
    _kept(m)
    assert m["focused"], m


def test_the_details_keep_the_focused_row_at_its_place(page):
    m = page.execute_async_script(DETAILS)
    assert m["above"] > 0, m                       # rows above it took a second line: without a hold it would move
    assert abs(m["dy"]) <= 2 and m["same"] and m["focused"], m


def test_no_color_literal_in_the_list_code():
    """The lines that draw and hold the list (renderFiles to fitDetails in app.js) use no color literal."""
    src = (STATIC / "app.js").read_text()
    part = src[src.index("function renderFiles()"):src.index("function fitDetails()")]
    assert not re.search(r"#[0-9a-fA-F]{3,8}\b|rgba?\(|hsla?\(", part)
