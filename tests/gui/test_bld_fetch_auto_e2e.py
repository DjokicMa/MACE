"""The Builder's fetch kinds preview only when asked (Marcus, 2026-11-12, round 86: "Q-B4 a", the option "the fetch
kinds start with Auto-update off, the switch kept, 'Fetch' as the update button; every other kind stays
automatic"), in headless Firefox and, when a chromedriver is found, Chromium, through the real `mace gui`.

A fetch kind's preview is a request to an outside server (COD, OQMD, the Materials Project, AlphaFold DB, the
PDB): its dialog opens with Auto-update off and a Fetch button, so typing an id asks nobody; the switch is kept and
remembered for the fetch kinds apart from the others, which stay automatic. Nothing here reaches the network: no
preview runs (the route is never asked, ``performance`` lists its requests).

Sources (V2): the fetch kinds are the manifest's ``group == "fetch"`` kinds (``mace.builder.kinds.fetch``); COD id
1000053 is the recorded MgO entry of ``tests/data/builder_fetch/cod/1000053.cif``.
"""
import os
import shutil

import pytest

import guiharness as H
import p4util as U

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")

DLG = "document.getElementById(arguments[0])"
BP = f"{DLG}.__bp"
SWITCH = f"{BP}.el.querySelector('.bp-auto input')"
ASKED = ("return performance.getEntriesByType('resource').filter((e) => e.name.includes('builder/run/fetch.')).length")


@pytest.fixture(scope="module")
def served(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("bldfetchauto")
    root, xdg = H.examples_copy(tmp), tmp / "xdg"
    proc, base, _ = H.start_server(root, xdg, MACE_GUI_TEST_HOOKS="1", MACE_GUI_NO_WARMUP="1")
    st, _, manifest = U.req(base, "api/builder/manifest")
    assert st == 200, manifest
    yield {"base": base, "manifest": manifest}
    proc.terminate()
    proc.wait(timeout=15)


def _chromium_or_skip():
    driver = os.environ.get("MACE_GUI_CHROMEDRIVER") or shutil.which("chromedriver")
    binary = os.environ.get("MACE_GUI_CHROME") or next((shutil.which(n) for n in H.CHROME_NAMES if shutil.which(n)), None)
    if not (driver and binary):
        pytest.skip("[needs Chromium] no chromedriver or no Chromium-family browser found "
                    "(set MACE_GUI_CHROMEDRIVER and MACE_GUI_CHROME)")
    return H.chromium()


@pytest.fixture(scope="module", params=["firefox", "chromium"])
def page(request, served):
    drv = H.firefox() if request.param == "firefox" else _chromium_or_skip()
    try:
        H.load(drv, served["base"])
        H.wait(drv, "return window.__mace.commands.some((c) => c.id === 'build.fetch.cod')", 60)
        yield drv
    finally:
        drv.quit()


def _open(drv, kid):
    drv.execute_script("document.querySelectorAll('dialog.builder-dialog[open]').forEach((d) => d.querySelector('[data-close]').click())")
    drv.execute_script("window.__mace.run(arguments[0])", f"build.{kid}")
    H.wait(drv, f"const d = {DLG}; return d && d.open && !!d.__bp", 30, f"builder-{kid}")


def _bp(drv, kid, expr):
    return drv.execute_script(f"const b = {BP}; return {expr}", f"builder-{kid}")


def test_fetch_kinds_start_with_auto_update_off_and_a_fetch_button(page, served):
    drv = page
    drv.execute_script("window.__mace.profile.setUi('builderAutoPreview', undefined);"
                       "window.__mace.profile.setUi('builderAutoPreviewFetch', undefined)")
    fetch = [k["id"] for k in served["manifest"]["kinds"] if k["group"] == "fetch" and k["available"]]
    assert "fetch.cod" in fetch and "fetch.search" in fetch, fetch
    drv.execute_script("performance.clearResourceTimings()")
    for kid in fetch:
        _open(drv, kid)
        assert drv.execute_script(f"return {SWITCH}.checked", f"builder-{kid}") is False, kid
        assert _bp(drv, kid, "b.auto") is False, kid
        assert _bp(drv, kid, "b.el.querySelector('.bp-update').textContent") == "Fetch", kid
    # an id typed asks nobody until Fetch
    _open(drv, "fetch.cod")
    drv.execute_script(f"""const i = {DLG}.querySelector('#sf-cod_id'); i.value = '1000053';
        i.dispatchEvent(new Event('input', {{bubbles: true}})); i.dispatchEvent(new Event('change', {{bubbles: true}}))""",
                       "builder-fetch.cod")
    H.wait(drv, f"return !{BP}.el.querySelector('.bp-update').hidden", 10, "builder-fetch.cod")
    assert _bp(drv, "fetch.cod", "[b.timer, b.runs, b.inflight]") == [0, 0, False]
    assert drv.execute_script(ASKED) == 0
    # every other kind stays automatic
    _open(drv, "nano.tube")
    assert drv.execute_script(f"return {SWITCH}.checked", "builder-nano.tube") is True
    assert _bp(drv, "nano.tube", "b.el.querySelector('.bp-update').textContent") == "Update preview"
    U.no_errors(drv)


def test_the_fetch_kinds_switch_is_kept_apart_from_the_others(page):
    drv = page
    try:
        _open(drv, "fetch.cod")
        drv.execute_script(f"{SWITCH}.click()", "builder-fetch.cod")
        assert _bp(drv, "fetch.cod", "b.auto") is True
        _open(drv, "fetch.oqmd")
        assert drv.execute_script(f"return {SWITCH}.checked", "builder-fetch.oqmd") is True     # one switch for them
        drv.execute_script(f"{SWITCH}.click()", "builder-fetch.oqmd")                           # off again
        _open(drv, "nano.tube")
        assert drv.execute_script(f"return {SWITCH}.checked", "builder-nano.tube") is True      # the others' own
        drv.execute_script(f"{SWITCH}.click()", "builder-nano.tube")
        _open(drv, "fetch.cod")
        assert drv.execute_script(f"return {SWITCH}.checked", "builder-fetch.cod") is False
        _open(drv, "nano.tube")
        assert drv.execute_script(f"return {SWITCH}.checked", "builder-nano.tube") is False
        U.no_errors(drv)
    finally:
        drv.execute_script("window.__mace.profile.setUi('builderAutoPreview', undefined);"
                           "window.__mace.profile.setUi('builderAutoPreviewFetch', undefined)")
