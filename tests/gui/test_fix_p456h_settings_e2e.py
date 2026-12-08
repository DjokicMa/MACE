"""Settings › Advanced (cluster defaults) in the browser (MACE_GUI_BROWSER=firefox or chromium), FIX-P456h part 1:
the pane shows `mace site`'s text, which names the scheduler off SLURM ("  Scheduler:   ..." under MACE's local
queue and PBS: F456-47 N4), and the queue's two numbers, [queue] accounting_max_age_days (F456-64) and
followup_share, are typed, saved through `mace site set` (the GUI runs the CLI) and shown again as numbers after
the pane is opened anew.

With MACE_FIX_P456H_SHOTS=<folder>, the pane is also saved as PNG at 1280 x 800 and 1920 x 1080, light and dark,
under the local queue, after the two numbers, and under PBS; and once at 1024 x 700 under DejaVu Sans alone (the
widest font the GUI's stack resolves to on a supported Linux), where nothing in the pane may be cut."""
import os
import subprocess
import tomllib
from pathlib import Path

import pytest

import guiharness as H

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")

SIZES = ((1280, 800), (1920, 1080))
NONE_LINE = "  Scheduler:   MACE's local queue: the jobs run on this machine  ([scheduler] backend = \"none\")"
PBS_LINE = "  Scheduler:   PBS  ([scheduler] backend = \"pbs\")"


def _server(tmp, **extra):
    root = H.examples_copy(tmp)
    site = tmp / "cfg" / "site.toml"
    site.parent.mkdir(parents=True, exist_ok=True)
    site.write_text('[scheduler]\nbackend = "none"\n')
    proc, base, _ = H.start_server(root, tmp / "xdg", MACE_GUI_NO_WARMUP="1", MACE_SITE_CONFIG=str(site),
                                   MACE_SITE_GROUP_CONFIG="none", MACE_LOCAL_QUEUE_DIR=str(tmp / "q"),
                                   MACE_HOSTNAME="ws1.example.org", MACE_SLURM_CONF_PATHS=str(tmp / "no-slurm.conf"),
                                   **extra)
    return proc, base, site


def _settle(drv):
    drv.execute_async_script("const done = arguments[arguments.length - 1];"
                             "requestAnimationFrame(() => requestAnimationFrame(() => done(true)))")


def _open_cluster(drv):
    drv.execute_script("window.__mace.run('file.settings')")
    H.wait(drv, "return !!document.querySelector('#settings[open]')", 20)
    el = drv.find_element("css selector", '#settings .set-nav-item[data-sec="cluster"]')
    drv.execute_script("arguments[0].scrollIntoView({block: 'center'})", el)
    el.click()
    H.wait(drv, "return !!document.querySelector('#settings .cd-text')", 60)


def _close(drv):
    drv.execute_script("const d = document.querySelector('#settings'); d && d.open && d.close()")


def _text(drv):
    return drv.execute_script("return document.querySelector('#settings .cd-text').textContent")


def _set(drv, key, value):
    for css, text in (("#cd-key", key), ("#cd-value", value)):
        el = drv.find_element("css selector", css)
        el.clear()
        el.send_keys(text)
    el = drv.find_element("css selector", '#settings [data-cd="set"]')
    drv.execute_script("arguments[0].scrollIntoView({block: 'center'})", el)
    el.click()
    H.wait(drv, "return new RegExp(arguments[0]).test(document.querySelector('#settings .cd-result').textContent)",
           60, f"mace site set {key} {value}: done")


def _fits(drv):
    pane = drv.find_element("css selector", "#settings .set-pane")
    return drv.execute_script("return arguments[0].scrollWidth <= arguments[0].clientWidth + 1", pane)


def _shots(drv, label, sizes=SIZES, themes=("light", "dark")):
    out = os.environ.get("MACE_FIX_P456H_SHOTS")
    if not out:
        return
    folder = Path(out)
    folder.mkdir(parents=True, exist_ok=True)
    browser = os.environ.get("MACE_GUI_BROWSER", "firefox")
    for theme in themes:
        drv.execute_script(f"window.__mace.settings.set('theme', '{theme}')")
        for w, h in sizes:
            H.set_viewport(drv, w, h)
            H.wait(drv, "return innerWidth === arguments[0] && innerHeight === arguments[1]", 10, w, h)
            drv.execute_script("const p = document.querySelector('#settings .cd-text');"
                               "p && p.scrollIntoView({block: 'start'})")
            _settle(drv)
            drv.save_screenshot(str(folder / f"{label}_{browser}_{theme}_{w}x{h}.png"))
    drv.execute_script("window.__mace.settings.set('theme', 'light')")
    H.set_viewport(drv, 1280, 800)


def test_the_scheduler_line_and_the_queue_numbers_in_settings_advanced(tmp_path):
    proc, base, site = _server(tmp_path)
    drv = None
    try:
        drv = H.browser(width=1280, height=800)
        H.load(drv, base)
        H.set_viewport(drv, 1280, 800)
        _open_cluster(drv)
        assert NONE_LINE in _text(drv).splitlines(), _text(drv)
        keys = drv.execute_script("return [...document.querySelectorAll('#cd-keys option')].map((o) => o.value)")
        assert "queue.accounting_max_age_days" in keys and "queue.followup_share" in keys, keys
        _shots(drv, "none")
        _set(drv, "queue.accounting_max_age_days", "10")
        _set(drv, "queue.followup_share", "0.5")
        data = tomllib.loads(site.read_text())["queue"]
        assert data == {"accounting_max_age_days": 10, "followup_share": 0.5}, data
        _close(drv)
        H.load(drv, base)                                 # the pane anew: what the file now holds
        _open_cluster(drv)
        lines = [" ".join(l.split()) for l in _text(drv).splitlines()]
        assert any("accounting_max_age_days = 10" in l for l in lines), lines
        assert any("followup_share = 0.5" in l for l in lines), lines
        assert _fits(drv)
        _shots(drv, "numbers")
        _set(drv, "scheduler.backend", "pbs")
        assert PBS_LINE in _text(drv).splitlines(), _text(drv)
        assert _fits(drv)
        _shots(drv, "pbs")
    finally:
        if drv is not None:
            drv.quit()
        proc.terminate()
        proc.wait(timeout=30)


def _dejavu_only(tmp):
    """A fontconfig whose only fonts are DejaVu Sans (fc-list's files of that family), as on a Linux without Noto or
    Liberation (the HPCC dev nodes); None when this machine has no DejaVu Sans. (FIX-P456a2's stand-in.)"""
    try:
        listed = subprocess.run(["fc-list", ":family=DejaVu Sans", "file"], capture_output=True, text=True,
                                timeout=60).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    files = [f.strip().rstrip(":") for f in listed.splitlines() if f.strip().rstrip(":").endswith((".ttf", ".otf"))]
    if not files:
        return None
    fonts = tmp / "fonts"
    fonts.mkdir()
    for f in dict.fromkeys(files):
        if not (fonts / Path(f).name).exists():
            (fonts / Path(f).name).symlink_to(f)
    conf = tmp / "fonts.conf"
    conf.write_text('<?xml version="1.0"?>\n<!DOCTYPE fontconfig SYSTEM "urn:fontconfig:fonts.dtd">\n<fontconfig>\n'
                    f'  <dir>{fonts}</dir>\n  <cachedir>{tmp / "fccache"}</cachedir>\n'
                    '  <include ignore_missing="yes">/etc/fonts/conf.d</include>\n</fontconfig>\n')
    return conf


def test_the_scheduler_line_is_not_cut_at_1024_px_in_dejavu_sans(tmp_path, monkeypatch):
    conf = _dejavu_only(tmp_path)
    if conf is None:
        H._unavailable("DejaVu Sans is not installed here (fc-list)")
    monkeypatch.setenv("FONTCONFIG_FILE", str(conf))
    proc, base, site = _server(tmp_path)
    drv = None
    try:
        drv = H.browser(width=1024, height=700)
        H.load(drv, base)
        H.set_viewport(drv, 1024, 700)
        _open_cluster(drv)
        assert NONE_LINE in _text(drv).splitlines()
        assert _fits(drv)
        _shots(drv, "dejavu", sizes=((1024, 700),), themes=("light",))
    finally:
        if drv is not None:
            drv.quit()
        proc.terminate()
        proc.wait(timeout=30)
