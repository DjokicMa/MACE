"""PX-ACCT stage 2, session 2.3 in the browser (MACE_GUI_BROWSER=firefox or chromium): with several SLURM accounts
and none chosen, Settings › Advanced and the Submit dialog's Site line offer the same list in the words of
``mace submit``'s question (the SLURM default first, "no account line" last). Settings' Use runs
``mace site set slurm.account NAME``; the dialog's Submit saves the choice the same way before the job is written,
Cancel saves nothing (brief section 9). The cluster is tests/fake_slurm.py with the recorded shape
tests/data/slurm/assoc_open_one_buyin.json (open_q the default, lab_q, site_q; placeholder names).

With MACE_PX_ACCT_SHOTS=<folder>, each view is also saved as PNG at 1280 x 800, 1920 x 1080 and 860 x 700, light
and dark (the before/after record of these rows; nothing is compared)."""
import json
import os
import re
import tomllib
from pathlib import Path

import pytest

import guiharness as H
import p4util as U
import submit_util as SU
from test_site_generic_cluster import OTHER_HOST
from test_submit_codes_e2e import _dialog

pytestmark = [pytest.mark.gui, pytest.mark.account_detect]

SIZES = ((1280, 800), (1920, 1080), (860, 700))
SHAPE = json.loads((Path(__file__).resolve().parent.parent / "data" / "slurm" / "assoc_open_one_buyin.json")
                   .read_text())
OPTIONS = ["open_q (your SLURM default)", "lab_q", "site_q", "no account line (SLURM charges your default account)"]


def _app(tmp_path):
    pytest.importorskip("selenium.webdriver")
    root = tmp_path / "proj"
    (root / "decks").mkdir(parents=True)
    (root / "decks" / "mat1_sp.d12").write_text(SU.SP_D12)
    fake = SU.FakeSlurm(tmp_path / "fs", {"sacct": {}, "assoc": SHAPE["assoc"],
                                         "default_account": SHAPE["default_account"], "cluster_name": "testcluster"})
    env = SU.fake_env(fake, tmp_path)
    env.pop("XDG_CACHE_HOME")
    env.update(MACE_HOSTNAME=OTHER_HOST, MACE_VERSION_PROBE="0", MACE_SITE_GROUP_CONFIG="none")
    return U.start_app(tmp_path, root=root, **env), fake, tmp_path / "xdg" / "mace" / "site.toml"


def _stored(site):
    return tomllib.loads(site.read_text()).get("slurm", {}).get("account") if site.is_file() else None


def _shots(drv, label, css):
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
            drv.execute_script("const p = document.querySelector(arguments[0]); p && p.scrollIntoView({block: 'center'})",
                               css)
            drv.execute_async_script("const done = arguments[arguments.length - 1];"
                                     "requestAnimationFrame(() => requestAnimationFrame(() => done(true)))")
            drv.save_screenshot(str(folder / f"{label}_{browser}_{theme}_{w}x{h}.png"))
    drv.execute_script("window.__mace.settings.set('theme', 'light')")
    H.set_viewport(drv, 1280, 800)


def _options(drv, css):
    return drv.execute_script("const s = document.querySelector(arguments[0]);"
                              "return s ? [[...s.options].map((o) => o.textContent.trim()), s.value] : null", css)


def _choose(drv, css, value):
    drv.execute_script("const s = document.querySelector(arguments[0]); s.value = arguments[1];"
                       "s.dispatchEvent(new Event('change', {bubbles: true}))", css, value)


def test_settings_offers_the_accounts_and_use_saves_one(tmp_path):
    a, _fake, site = _app(tmp_path)
    try:
        drv = a[0]
        drv.execute_script("window.__mace.run('file.settings')")
        H.wait(drv, "return !!document.querySelector('#settings[open]')", 20)
        drv.execute_script("document.querySelector('#settings .set-nav-item[data-sec=\"cluster\"]').click()")
        H.wait(drv, "return !!document.querySelector('#settings .cd-text')", 60)
        _shots(drv, "settings", "#settings [data-cd=no_account]")          # the pane as it opens (base: no chooser)
        H.wait(drv, "return !!document.querySelector('#settings #cd-acct')", 20)
        assert _options(drv, "#settings #cd-acct") == [OPTIONS, "open_q"]
        row = drv.execute_script("return document.querySelector('#settings [data-part=account-choice]').innerText")
        assert "You have more than one SLURM account here. Which should your job scripts name?" in row, row
        assert "mace site set slurm.account NAME" in row
        _choose(drv, "#settings #cd-acct", "lab_q")
        el = drv.find_element("css selector", '#settings [data-cd="account"]')
        drv.execute_script("arguments[0].scrollIntoView({block: 'center'})", el)
        el.click()
        H.wait(drv, "return /mace site set slurm.account lab_q: done/.test("
                    "document.querySelector('#settings .cd-result').textContent)", 60)
        assert _stored(site) == "lab_q"
        text = drv.execute_script("return document.querySelector('#settings .cd-text').textContent")
        assert re.search(r"Account:\s+lab_q\s", text), text
        # the chooser stays (the list is known) with the saved value selected, and the question is gone
        assert _options(drv, "#settings #cd-acct") == [OPTIONS, "lab_q"]
        row = drv.execute_script("return document.querySelector('#settings [data-part=account-choice]').innerText")
        assert "Which should your job scripts name?" not in row
        pane = drv.find_element("css selector", "#settings .set-pane")
        assert drv.execute_script("return arguments[0].scrollWidth <= arguments[0].clientWidth + 1", pane)
        _shots(drv, "settings_saved", "#settings [data-part=account-choice]")
        U.no_errors(drv)
    finally:
        U.stop_app(a)


def _open_dialog(drv, label=None):
    _dialog(drv, "decks/mat1_sp.d12")
    H.wait(drv, "return !!document.querySelector('#submit-dialog [data-part=site]')", 120)
    if label:
        _shots(drv, label, "#submit-dialog [data-part=site]")              # the dialog as it opens (base: no chooser)
    H.wait(drv, "return !!document.querySelector('#submit-dialog [data-part=account-choice]')", 20)


def test_the_submit_dialog_offers_the_accounts_and_submit_saves_the_choice(tmp_path):
    a, fake, site = _app(tmp_path)
    try:
        drv = a[0]
        _open_dialog(drv, "submit")
        assert _options(drv, "#submit-dialog #sub-acct") == [OPTIONS, "open_q"]
        line = drv.execute_script("return document.querySelector('#submit-dialog [data-part=site]').innerText")
        assert "You have more than one SLURM account here. Which should your job scripts name?" in line, line
        assert "Remember for this cluster: Submit saves your choice in" in line and "Cancel saves nothing" in line
        _choose(drv, "#submit-dialog #sub-acct", "site_q")
        H.wait(drv, "return !document.querySelector('#submit-dialog [data-act=submit]').disabled", 60)
        drv.execute_script("document.querySelector('#submit-dialog [data-act=submit]').click()")
        H.wait(drv, "return !document.querySelector('#submit-dialog[open]')", 180)
        assert _stored(site) == "site_q"
        scripts = [c["script_text"] for c in fake.calls("sbatch") if c.get("script_text")]
        assert len(scripts) == 1 and "#SBATCH -A site_q" in scripts[0].splitlines(), scripts
        # the next dialog asks nothing: the Site line names the saved account
        _dialog(drv, "decks/mat1_sp.d12")
        H.wait(drv, "return !!document.querySelector('#submit-dialog [data-part=site]')", 120)
        assert not drv.execute_script("return !!document.querySelector('#submit-dialog [data-part=account-choice]')")
        line = drv.execute_script("return document.querySelector('#submit-dialog [data-part=site]').innerText")
        assert "Account: site_q" in line, line
        _shots(drv, "submit_saved", "#submit-dialog [data-part=site]")
        U.no_errors(drv)
    finally:
        U.stop_app(a)


def test_cancel_saves_nothing(tmp_path):
    a, fake, site = _app(tmp_path)
    try:
        drv = a[0]
        _open_dialog(drv)
        _choose(drv, "#submit-dialog #sub-acct", "lab_q")
        drv.execute_script("document.querySelector('#submit-dialog [data-act=cancel]').click()")
        H.wait(drv, "return !document.querySelector('#submit-dialog[open]')", 30)
        assert _stored(site) is None and fake.calls("sbatch") == []
        U.no_errors(drv)
    finally:
        U.stop_app(a)
