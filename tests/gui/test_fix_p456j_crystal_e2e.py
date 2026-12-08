"""FIX-P456j (R456-D-4) in Build Crystal's panel: the Overlap limit row in Advanced (its label, help and default the
spec's: ``crystal.overlap``, the words of the CLI option and the MCP field), a site near a special position refused
with the two atoms, their sites and the distance, the limit at 0 building the crystal as before (Na 0.01 0 0 in
Fm-3m: 24 Na around each 4a point, 28 atoms), rock salt unchanged (8 atoms), and the row inside the 1024 × 640 panel.
Through the real ``mace gui`` child process in Firefox and, when a chromedriver is found, in Chromium.

Sources (V2): 28 = 24 (the general orbit of Na 0.01 0 0 in Fm-3m: 4 lattice points × 6, by hand) + 4 Cl (4b); the
refusal text from ``mace.builder.crystal.R_CRY_OVERLAP``; the label, help and default from the kind's spec.
"""
import os
import re
import shutil

import pytest

import guiharness as H
import p4util as U

pytestmark = pytest.mark.gui

DLG = "document.getElementById('builder-crystal.build')"
CLEAR = "Object.keys(localStorage).filter((k) => k.startsWith('mace.gui.builder.')).forEach((k) => localStorage.removeItem(k))"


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
    pytest.importorskip("selenium.webdriver")
    pytest.importorskip("ase")
    pytest.importorskip("spglib")
    tmp = tmp_path_factory.mktemp("fixj")
    root, xdg = H.examples_copy(tmp), tmp / "xdg"
    proc, base, _ = H.start_server(root, xdg, MACE_GUI_NO_WARMUP="1", MACE_GUI_MAX_WORKERS="2",
                                   MACE_SITE_CONFIG=str(tmp / "site.toml"))
    yield {"base": base}
    proc.terminate()
    proc.wait(timeout=15)


@pytest.fixture(scope="module", params=["firefox", "chromium"])
def browser(request, served):
    drv = H.firefox() if request.param == "firefox" else _chromium_or_skip()
    try:
        H.load(drv, served["base"])
        yield drv
    finally:
        drv.quit()


@pytest.fixture
def page(browser):
    drv = browser
    drv.execute_script("window.__mace.closeAll && window.__mace.closeAll()")
    drv.execute_script(CLEAR)
    U.reset(drv)
    H.wait(drv, "return window.__mace.commands.some((c) => c.id === 'build.crystal.build')", 60)
    yield drv
    drv.execute_script(f"const d = {DLG}; if (d && d.open) d.querySelector('[data-act=cancel]').click()")


def js(drv, src, *a):
    return drv.execute_script(src, *a)


def open_panel(drv):
    H.wait(drv, "return window.__mace.menuReason('build.crystal.build') === ''", 15)
    js(drv, "window.__mace.run('build.crystal.build')")
    H.wait(drv, f"const d = {DLG}; return d && d.open && d.dataset.panel === 'builder_crystal' && !!d.querySelector('.bc-sg option')", 40)


def setup(drv, na):
    open_panel(drv)
    js(drv, f"const s = {DLG}.querySelector('.bc-sg'); s.value = '225'; s.dispatchEvent(new Event('change'))")
    H.wait(drv, f"const d = {DLG}; return d.__builder.state.rep && d.__builder.state.group === 225", 30)
    js(drv, f"""const i = {DLG}.querySelector('.bc-lat input[data-k="crystal.a"]'); i.value = '5.64';
        i.dispatchEvent(new Event('input', {{bubbles: true}}))""")
    for symbol, xyz in (("Na", na), ("Cl", (0.5, 0.5, 0.5))):
        js(drv, f"{DLG}.querySelector('.bc-add').click()")
        H.wait(drv, "return !!document.querySelector('.ptable .pt-search')", 15)
        js(drv, """const s = document.querySelector('.ptable .pt-search'); s.value = arguments[0]; s.dispatchEvent(new Event('input'));
            s.dispatchEvent(new KeyboardEvent('keydown', {key: 'Enter', bubbles: true}))""", symbol)
        H.wait(drv, "return !document.querySelector('.ptable')", 10)
        i = js(drv, f"return {DLG}.__builder.state.rows.length - 1")
        for c, x in enumerate(xyz):
            js(drv, f"""const inp = {DLG}.querySelector('tr[data-i="' + arguments[0] + '"] input[data-c="' + arguments[1] + '"]');
                inp.value = arguments[2]; inp.dispatchEvent(new Event('input', {{bubbles: true}}))""", i, c, str(x))


def wait_fresh(drv, timeout=120):
    H.wait(drv, f"""const d = {DLG}, v = d && d.querySelector('.bp-view');
        return v && v.dataset.state === 'fresh' && !d.querySelector('.bld-go').disabled""", timeout)


def top(drv):
    return js(drv, f"const t = {DLG}.querySelector('.bc-top'); return t.hidden ? '' : t.textContent")


def under_sites(drv):
    """The refusals shown under the atom table (the typed sites), where a crystal.overlap refusal goes."""
    return js(drv, f"return [...{DLG}.querySelectorAll('[data-sec=\"atoms\"] .bld-field-refusal')].map((p) => p.textContent).join(' / ')")


def test_the_overlap_row_is_the_specs(page):
    from mace import builder
    spec = {s.key: s for s in builder.get("crystal.build").params}["crystal.overlap"]
    open_panel(page)
    row = js(page, f"""const i = {DLG}.querySelector('.bc-overlap'), l = i.closest('label');
        return [l.querySelector('span').textContent, l.title, i.placeholder, i.min, i.max, i.closest('details').className]""")
    assert row == ["Overlap limit", spec.help, f"{spec.default:g}", "0", "1", "bc-adv"]


def test_a_site_near_a_special_position_is_refused_and_the_limit_at_0_builds_it(page):
    setup(page, (0.01, 0, 0))
    H.wait(page, f"return !!{DLG}.querySelector('[data-sec=\"atoms\"] .bld-field-refusal')", 120)
    assert top(page) == ""                              # under the typed sites, not in the list below the fieldset
    m = re.search(r"Atoms (\d+) \(Na, site 1\) and (\d+) \(Na, site 1\) are 0\.08 Å apart, under the overlap limit 0\.5 × "
                  r"the sum of their bond radii \(\d\.\d\d Å\); use a special position, a larger merge distance or a "
                  r"lower limit", under_sites(page))
    assert m, under_sites(page)
    js(page, f"const i = {DLG}.querySelector('.bc-overlap'); i.value = '0'; i.dispatchEvent(new Event('input', {{bubbles: true}}))")
    wait_fresh(page)
    assert js(page, f"return {DLG}.dataset.previewN") == "28" and top(page) == "" and under_sites(page) == ""
    U.no_errors(page)


@pytest.mark.parametrize("size", [(1280, 800), (1024, 700)])
def test_the_refusal_is_in_view_with_create_grayed(page, size):
    U.reset(page, *size)
    setup(page, (0.01, 0, 0))
    H.wait(page, f"return !!{DLG}.querySelector('[data-sec=\"atoms\"] .bld-field-refusal')", 120)
    seen = js(page, f"""const p = {DLG}.querySelector('[data-sec="atoms"] .bld-field-refusal').getBoundingClientRect();
        let s = p.parentElement; while (s && !(s.scrollHeight > s.clientHeight && getComputedStyle(s).overflowY !== 'visible')) s = s.parentElement;
        const v = s ? s.getBoundingClientRect() : {{top: 0, bottom: window.innerHeight}};
        return [p.top >= v.top && p.bottom <= v.bottom, {DLG}.querySelector('.bld-go').disabled]""")
    assert seen == [True, True], seen


def test_rock_salt_still_builds(page):
    setup(page, (0, 0, 0))
    wait_fresh(page)
    assert js(page, f"return {DLG}.dataset.previewN") == "8" and top(page) == ""


def test_the_row_fits_1024_by_640(page):
    U.reset(page, 1024, 640)
    open_panel(page)
    js(page, f"{DLG}.querySelector('.bc-adv').open = true")
    box = js(page, f"""const d = {DLG}.getBoundingClientRect(), r = {DLG}.querySelector('.bc-overlap').closest('label').getBoundingClientRect();
        return [d.left, d.right, r.left, r.right, r.width]""")
    assert box[0] <= box[2] and box[3] <= box[1] + 0.5 and box[4] > 0, box
