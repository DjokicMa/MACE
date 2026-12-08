"""F456-126 (rest), the Topologies picker end to end (FIX2-P456f; the real ``mace gui`` child; Firefox, and Chromium
when a chromedriver is found), in the PORMAKE environment ``mace build setup pormake`` made (the caller's data
folder; skipped where it is not set up, as the recipe tests do): Build › Frameworks › Enumerate Frameworks…, its
Topologies "Choose…" list filtered and ticked (the field's text follows the ticks), the node set of HKUST-1, one job
through the panel to its results gallery, and the job folder's index naming the net and the nodes.

A grayed net has no subject here: ``frameworks.topology_choices`` offers every net PORMAKE lists (none is grayed),
so the picker's grayed row (``sf-grayed``, its reason) is never drawn for this field; the run says so by reading the
list it was given.

Sources (V2): the net and the node names are the HKUST-1 recipe's (``examples/suite/MANIFEST.json``,
``frameworks/hkust-1``: tbo with N10 and N409, PORMAKE's self-check builds the same pair); the list from the server's
own ``builder/form/framework.build`` answer; the gallery's cards from the job's ``index.jsonl``.
"""
import json
import os
import shutil
from pathlib import Path

import pytest

import guiharness as H
import p4util as U

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")

KIND = "framework.enumerate"
DLG = f"document.getElementById('builder-{KIND}')"
GAL = "document.getElementById('bld-gallery')"
NET, NODES = "tbo", "N10, N409"


def _pormake_ready():
    from mace.builder import envs
    return envs.ready("pormake")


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
    if not _pormake_ready():
        pytest.skip("the PORMAKE environment is not set up here (mace build setup pormake)")
    tmp = tmp_path_factory.mktemp("fix2f_topo")
    root, xdg = H.examples_copy(tmp), tmp / "xdg"
    data = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    proc, base, _ = H.start_server(root, xdg, MACE_GUI_NO_WARMUP="1", MACE_GUI_MAX_WORKERS="2",
                                   MACE_SITE_CONFIG=str(tmp / "site.toml"), MACE_CONFIG_DIR=str(tmp / "cfg"),
                                   XDG_DATA_HOME=data)
    st, _, form = U.post(base, "api/builder/form/framework.build", {"values": {}, "show_academic": False})
    assert st == 200, form
    nets = next(f for f in form["fields"] if f["key"] == "framework.topology")["choices"]
    yield {"base": base, "root": root, "nets": nets}
    proc.terminate()
    proc.wait(timeout=15)


@pytest.fixture(scope="module", params=["firefox", "chromium"])
def browser(request, served):
    drv = H.firefox() if request.param == "firefox" else _chromium_or_skip()
    try:
        H.load(drv, served["base"])
        drv.browser_name_for_shots = request.param
        yield drv
    finally:
        drv.quit()


def js(drv, src, *a):
    return drv.execute_script(src, *a)


def test_no_net_is_grayed(served):
    nets = served["nets"]
    assert len(nets) > 100 and any(c["value"] == NET for c in nets)
    assert not [c for c in nets if c.get("offered") is False], "a grayed net: draw it and check its reason"


def test_a_job_from_the_topologies_picker_to_its_gallery(browser, served):
    drv = browser
    U.reset(drv)
    H.wait(drv, "return window.__mace.menuReason(arguments[0]) === ''", 60, f"build.{KIND}")
    js(drv, "window.__mace.run(arguments[0])", f"build.{KIND}")
    H.wait(drv, f"const d = {DLG}; return d && d.open && d.dataset.panel === 'builder_enumerate' && !!d.querySelector('.bld-pick-btn')", 60)
    js(drv, f"{DLG}.querySelector('.sf-field[data-key=\"framework.topologies\"] .bld-pick-btn').click()")
    H.wait(drv, f"return !!{DLG}.querySelector('.bld-pick input[type=search]')", 10)
    shown = js(drv, f"return {DLG}.querySelectorAll('.bld-pick-row').length")
    note = js(drv, f"return {DLG}.querySelector('.bld-pick .bld-note').textContent")
    assert shown > 0 and note.endswith("more: type to narrow"), (shown, note)
    js(drv, f"""const q = {DLG}.querySelector('.bld-pick input[type=search]'); q.value = arguments[0];
        q.dispatchEvent(new Event('input', {{bubbles: true}}))""", NET)
    H.wait(drv, f"return [...{DLG}.querySelectorAll('.bld-pick-row input')].some((i) => i.value === arguments[0])", 10, NET)
    js(drv, f"[...{DLG}.querySelectorAll('.bld-pick-row input')].find((i) => i.value === arguments[0]).click()", NET)
    H.wait(drv, f"return {DLG}.querySelector('#sf-framework_topologies').value === arguments[0]", 10, NET)
    U.shot(drv, f"fix2f_topologies_picker_1280x800_light_{drv.browser_name_for_shots}")
    js(drv, f"""const i = {DLG}.querySelector('#sf-framework_node_set'); i.value = arguments[0];
        i.dispatchEvent(new Event('input', {{bubbles: true}})); i.dispatchEvent(new Event('change', {{bubbles: true}}))""", NODES)
    out = f"jobs/fix2f_topo_{drv.browser_name_for_shots}"
    js(drv, f"""const i = {DLG}.querySelector('.bld-job .bld-folder input'); i.value = arguments[0];
        i.dispatchEvent(new Event('input', {{bubbles: true}}))""", out)
    H.wait(drv, f"return !{DLG}.querySelector('.bld-go').disabled", 600)
    js(drv, f"{DLG}.querySelector('.bld-go').click()")
    H.wait(drv, f"const g = {GAL}; return g && g.open && g.querySelectorAll('.bg-card').length > 0", 900)
    H.wait(drv, f"const g = {GAL}; return g.querySelectorAll('.bg-pic svg circle').length > 0", 120)   # its picture
    U.shot(drv, f"fix2f_topologies_gallery_1280x800_light_{drv.browser_name_for_shots}")
    lines = [json.loads(x) for x in (Path(served["root"]) / out / "index.jsonl").read_text().splitlines()]
    cards = js(drv, f"return {GAL}.querySelectorAll('.bg-card').length")
    assert lines and cards == len(lines), (cards, len(lines))
    assert all(NET in json.dumps(x["variant"]) for x in lines), lines[0]
    U.no_errors(drv)
