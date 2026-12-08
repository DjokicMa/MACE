"""FIX-P456e (e2), F456-53: 3Dmol's removal of a not-yet-painted object takes the right one out of the pending list.

3Dmol 2.5.5's ``Scene.__removeObject`` splices the pending list (``__objectsAdded``) at the object's index in the
scene's list (``__objects``): FIX-P3f's repro (A painted, B and C added, B removed) leaves B pending and drops C
(its printed result: ``{'cInScene': True, 'keptCStillPending': False, 'removedBStillPending': True}``). MACE does not
edit the vendored file: ``lazy/builder_swap.js`` replaces the method once on the viewer's Scene class
(``fixSceneRemoval``, called whenever the swap panel draws its cut marks). Checked in the real `mace gui` child
process (MgO open), Firefox and Chromium: the repro, then the internals the fix and ``drawCuts`` rely on (so a 3Dmol
upgrade that renames them fails here, not silently).

Sources (V2): the repro and its expected result are FIX-P3f's (``shots-p3/FIX-P3f/repro_3dmol.py``).
"""
import os
import shutil

import pytest

import guiharness as H
import p4util as U

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")

SWAP = "const SW = await import(document.querySelector('script[src*=\"/js/shell.js\"]').src.replace('shell.js', 'lazy/builder_swap.js'));"
REPRO = """
const v = window.MACE.viewer('viewer-main');
const fixed = typeof SW.fixSceneRemoval === 'function' ? SW.fixSceneRemoval(v) : null;
const Scene = v.scene.constructor, Object3D = Object.getPrototypeOf(Scene);
const S = new Scene(), A = new Object3D(), B = new Object3D(), C = new Object3D();
S.add(A); S.__objectsAdded.length = 0;   // A was painted: the renderer emptied the pending list
S.add(B); S.add(C);                      // __objects [A, B, C], __objectsAdded [B, C]
S.remove(B);
return {fixed, removedBStillPending: S.__objectsAdded.includes(B), keptCStillPending: S.__objectsAdded.includes(C),
        cInScene: S.__objects.includes(C), bRemoved: S.__objectsRemoved.includes(B),
        internals: ['__objects', '__objectsAdded', '__objectsRemoved', '__lights'].every((k) => Array.isArray(v.scene[k]))
                   && Array.isArray(v.shapes) && Array.isArray(v.labels)};
"""


@pytest.fixture(scope="module")
def served(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("fixp456e_3dmol")
    root = H.examples_copy(tmp)
    proc, base, _ = H.start_server(root, tmp / "xdg", MACE_GUI_NO_WARMUP="1", MACE_GUI_MAX_WORKERS="2",
                                   XDG_DATA_HOME=str(tmp / "xdgdata"), MACE_CONFIG_DIR=str(tmp / "cfg"),
                                   MACE_SITE_CONFIG=str(tmp / "site.toml"))
    yield {"base": base}
    proc.terminate()
    proc.wait(timeout=15)


def _chromium_or_skip():
    driver = os.environ.get("MACE_GUI_CHROMEDRIVER") or shutil.which("chromedriver")
    binary = os.environ.get("MACE_GUI_CHROME") or next((shutil.which(n) for n in H.CHROME_NAMES if shutil.which(n)),
                                                      None)
    if not (driver and binary):
        pytest.skip("[needs Chromium] no chromedriver or no Chromium-family browser found "
                    "(set MACE_GUI_CHROMEDRIVER and MACE_GUI_CHROME)")
    return H.chromium()


@pytest.fixture(scope="module", params=["firefox", "chromium"])
def browser(request, served):
    drv = H.firefox() if request.param == "firefox" else _chromium_or_skip()
    try:
        H.load(drv, served["base"])
        U.open_doc(drv, "structures/MgO.cif")
        yield drv
    finally:
        drv.quit()


def test_removing_a_pending_object_keeps_the_other_pending_one(browser):
    got = browser.execute_async_script("const done = arguments[arguments.length - 1]; (async () => { " + SWAP + REPRO
                                       + " })().then(done, (e) => done({error: String(e && e.stack || e)}));")
    assert "error" not in got, got
    assert got["internals"], got                                   # the fields the fix and drawCuts read
    assert (got["removedBStillPending"], got["keptCStillPending"], got["cInScene"], got["bRemoved"]) == (
        False, True, True, True), got
    assert got["fixed"] is True, got
    U.no_errors(browser)
