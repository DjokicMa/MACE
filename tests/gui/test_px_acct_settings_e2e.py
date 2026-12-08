"""Settings › Advanced (cluster defaults) in the browser (MACE_GUI_BROWSER=firefox or chromium): the account and
node-exclusion site settings are set with real clicks, through `mace site set` as every key is, and the
"No Account Line" button writes `[slurm] account = ""`.

With MACE_PX_ACCT_SHOTS=<folder>, the pane is also saved as PNG at 1280 x 800, 1920 x 1080 and 860 x 700, light
and dark, once with the default settings and once after the three changes (the before/after record of a change to
this pane; nothing is compared)."""
import os
import tomllib
from pathlib import Path

import pytest

import guiharness as H

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")

SIZES = ((1280, 800), (1920, 1080), (860, 700))


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("pxacct")
    root = H.examples_copy(tmp)
    site = tmp / "cfg" / "site.toml"
    proc, base, _ = H.start_server(root, tmp / "xdg", MACE_GUI_NO_WARMUP="1", MACE_SITE_CONFIG=str(site),
                                   MACE_SITE_GROUP_CONFIG="none")
    drv = None
    try:
        drv = H.browser(width=1280, height=800)
        H.load(drv, base)
        H.set_viewport(drv, 1280, 800)
        yield drv, site
    finally:
        if drv is not None:
            drv.quit()
        proc.terminate()
        proc.wait(timeout=30)


def _click(drv, css):
    el = drv.find_element("css selector", css)
    drv.execute_script("arguments[0].scrollIntoView({block: 'center'})", el)
    _settle(drv)
    el.click()
    return el


def _settle(drv):
    """Two animation frames: the layout and the paint after a scroll or a resize."""
    drv.execute_async_script("const done = arguments[arguments.length - 1];"
                             "requestAnimationFrame(() => requestAnimationFrame(() => done(true)))")


def _type(drv, css, text):
    el = drv.find_element("css selector", css)
    el.clear()
    el.send_keys(text)


def _result(drv):
    return drv.execute_script("return document.querySelector('#settings .cd-result').textContent")


def _shots(drv, label):
    out = os.environ.get("MACE_PX_ACCT_SHOTS")
    if not out:
        return
    folder = Path(out)
    folder.mkdir(parents=True, exist_ok=True)
    browser = os.environ.get("MACE_GUI_BROWSER", "firefox")
    for theme in ("light", "dark"):
        drv.execute_script(f"window.__mace.settings.set('theme', '{theme}')")
        for w, h in SIZES:
            H.set_viewport(drv, w, h)
            H.wait(drv, "return innerWidth === arguments[0] && innerHeight === arguments[1]", 10, w, h)
            drv.execute_script("const p = document.querySelector('#settings .cd-acts');"
                               "p && p.scrollIntoView({block: 'center'})")
            _settle(drv)
            drv.save_screenshot(str(folder / f"{label}_{browser}_{theme}_{w}x{h}.png"))
    drv.execute_script("window.__mace.settings.set('theme', 'light')")
    H.set_viewport(drv, 1280, 800)


def test_account_and_exclusion_settings_in_settings_advanced(app):
    drv, site = app
    drv.execute_script("window.__mace.run('file.settings')")
    H.wait(drv, "return !!document.querySelector('#settings[open]')", 20)
    _click(drv, '#settings .set-nav-item[data-sec="cluster"]')
    H.wait(drv, "return !!document.querySelector('#settings .cd-text')", 60)
    keys = drv.execute_script("return [...document.querySelectorAll('#cd-keys option')].map((o) => o.value)")
    for key in ("slurm.exclude_group", "slurm.exclude_group_partition", "slurm.general_accounts",
                "slurm.detect_account", "scheduler.pbs_account_directive", "scheduler.pbs_account_default"):
        assert key in keys, key
    button = drv.find_element("css selector", '#settings [data-cd="no_account"]')
    assert button.text.strip() == "No Account Line"
    _shots(drv, "defaults")
    _type(drv, "#cd-key", "slurm.exclude_group")
    _type(drv, "#cd-value", "node-001,node-002")
    _click(drv, '#settings [data-cd="set"]')
    H.wait(drv, "return /mace site set slurm.exclude_group node-001,node-002: done/.test("
                "document.querySelector('#settings .cd-result').textContent)", 60)
    _type(drv, "#cd-key", "scheduler.pbs_account_directive")
    _type(drv, "#cd-value", "project")
    _click(drv, '#settings [data-cd="set"]')
    H.wait(drv, "return /mace site set scheduler.pbs_account_directive project: done/.test("
                "document.querySelector('#settings .cd-result').textContent)", 60)
    _click(drv, '#settings [data-cd="no_account"]')
    H.wait(drv, "return /mace site set slurm.account '': done/.test("
                "document.querySelector('#settings .cd-result').textContent)", 60)
    assert "Now: no account line (SLURM charges your default account)" in _result(drv)
    data = tomllib.loads(site.read_text())
    assert data["slurm"]["account"] == "" and data["slurm"]["exclude_group"] == ["node-001", "node-002"]
    assert data["scheduler"]["pbs_account_directive"] == "project"
    text = drv.execute_script("return document.querySelector('#settings .cd-text').textContent")
    assert "Account:     (no account line: SLURM charges your default account)" in text, text
    assert 'exclude_group = ["node-001", "node-002"]' in text and 'pbs_account_directive = "project"' in text
    pane = drv.find_element("css selector", "#settings .set-pane")
    assert drv.execute_script("return arguments[0].scrollWidth <= arguments[0].clientWidth + 1", pane)
    _shots(drv, "changed")
