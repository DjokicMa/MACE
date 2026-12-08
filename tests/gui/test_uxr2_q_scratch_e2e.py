"""U-206 (UXR-G3 G3-31): Settings › Files and data has the Scratch folder and Fallback scratch folder rows, in Firefox
and Chromium. The search "scratch" lists both; each is a plain text box (no number keyboard, no unit); a folder typed
there runs `mace site set paths.scratch DIR` and `mace site show` (run with the same site file, HOME and XDG folders as
the server: nothing of the real home is read or written) prints it."""
import os
import subprocess
import sys

import pytest

import guiharness as H
import test_uxr2_q_guard_e2e as G

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")

ROWS = ("site:paths.scratch", "site:paths.scratch_fallback")


@pytest.fixture(scope="module", params=G.BROWSERS)
def app(request, tmp_path_factory):
    a = G.start(tmp_path_factory.mktemp(f"uxr2q_scratch_{request.param}"), request.param)
    try:
        yield a
    finally:
        G.stop(a)


def site_show(a):
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "COLORTERM", "TERM")}
    env.update(MACE_SITE_CONFIG=str(a.site), NO_COLOR="1", HOME=str(a.home), XDG_CONFIG_HOME=str(a.xdg),
               XDG_CACHE_HOME=str(a.xdg / "cache"), XDG_STATE_HOME=str(a.xdg / "state"))
    r = subprocess.run([sys.executable, str(H.REPO_ROOT / "mace_cli"), "--no-banner", "site", "show"],
                       cwd=str(a.site.parent), env=env, capture_output=True, text=True, timeout=300)
    return r.stdout


def test_the_search_finds_both_scratch_rows(app):
    drv = app.drv
    G.open_settings(drv)
    drv.find_element("id", "set-search").send_keys("scratch")
    H.wait(drv, "return arguments[0].every((k) => !!document.querySelector(`#settings [data-row='${k}'] input`))", 30, list(ROWS))
    got = drv.execute_script("""return arguments[0].map((k) => { const r = document.querySelector(`#settings [data-row='${k}']`);
        const i = r.querySelector('input'); return [r.querySelector('label').textContent, i.type, i.getAttribute('inputmode'), !!r.querySelector('.unit')]; })""",
                             list(ROWS))
    assert got == [["Scratch folder", "text", None, False], ["Fallback scratch folder", "text", None, False]], got
    # the section count says so
    n = drv.execute_script("return document.querySelector('#settings .set-nav-item[data-sec=files] .n').textContent")
    assert int(n) >= 2, n
    drv.execute_script("document.querySelectorAll('dialog[open]').forEach((d) => d.close())")


def test_a_folder_typed_is_what_mace_site_show_prints(app):
    from selenium.webdriver.common.keys import Keys
    drv, work = app.drv, app.tmp / "work"
    work.mkdir(exist_ok=True)
    G.open_settings(drv, "files")
    sel = "#settings [data-row='site:paths.scratch'] input"
    H.wait(drv, f"const i = document.querySelector(\"{sel}\"); return !!i && !i.disabled", 60)
    from selenium.common.exceptions import ElementNotInteractableException, StaleElementReferenceException
    for _ in range(5):           # the rows are drawn again when a second site/settings answer arrives (two opens)
        try:
            el = drv.find_element("css selector", sel)
            el.clear()
            el.send_keys(str(work), Keys.ENTER)
            break
        except (StaleElementReferenceException, ElementNotInteractableException):
            H.wait(drv, f"const i = document.querySelector(\"{sel}\"); return !!i && !i.disabled", 60)
    H.wait(drv, "const r = document.querySelector(\"#settings [data-row='site:paths.scratch']\"); "
                "return !!r && r.querySelector('.set-help').textContent.startsWith(arguments[0])", 120, f"{work} · site.toml")
    assert f'scratch = "{work}"' in app.site.read_text()
    out = site_show(app)
    line = next((ln for ln in out.splitlines() if ln.strip().startswith("Scratch:")), "")
    assert str(work) in line and "site.toml" in line, out
    drv.execute_script("document.querySelectorAll('dialog[open]').forEach((d) => d.close())")
    assert not H.errors(drv), H.errors(drv)
