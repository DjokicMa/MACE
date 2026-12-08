"""FIX-P456e (e2), F456-30: the GUI's acknowledgment of a license-refused Builder kind (``licenses.ACK_HOW``).

A kind refused only by its licenses (category "license", axis "component") keeps its Build menu entry, marked
" (needs acknowledgment)" in its title. Opening it shows the component's license, its statement and where the
record is kept. "Acknowledge" is never the default button: Cancel has the focus, Escape cancels, closing records
nothing. Once acknowledged (``POST builder/acknowledge/<component>``, ``licenses.acknowledge(c, "gui")``) the kind
opens and runs, and its results carry the tag and the dated acknowledgment in the document's record, the saved
file's sidecar and the materials.db row. A rebuild with the acknowledgment gone is refused with the sentence, never
prompted. The route is a mutating GUI POST: no token or no X-Requested-With is 403 (the guards of every such
route; API POSTs have no separate Origin check). Only a component that takes an acknowledgment is accepted.

The fake kind (this module is the server's test kinds module) declares the real data component
``materials-project-nc`` (an acknowledgment and nothing else); ``MACE_CONFIG_DIR`` is the test's own folder, so
nothing is acknowledged for the user. Never a real setup.

Sources (V2): the license, statement and tag are ``mace.builder.licenses``' (``COMPONENTS``, ``texts_for``); the
sentence is ``mace.core.refusal.NEEDS_ACK`` with ``ACK_HOW``; the record pairs are ``licenses.result_pairs``'s form.
"""
import json
import os
import shutil
import sys
from pathlib import Path

GUI_DIR = Path(__file__).resolve().parent
if str(GUI_DIR) not in sys.path:
    sys.path.insert(0, str(GUI_DIR))

from mace.builder.base import BuilderKind, Placement  # noqa: E402

COMPONENT = "materials-project-nc"
KINDS = (BuilderKind(id="test.fakeack", title="Fake licensed data", group="molecule", fn="bld_fake_kinds:molecule",
                     estimate="bld_fake_kinds:size_two", produces=(0,), components=(COMPONENT,), pool=True,
                     placement=Placement(category="Build", order=987, when="always")),)

import pytest  # noqa: E402

import guiharness as H  # noqa: E402
import p4util as U  # noqa: E402

pytestmark = pytest.mark.gui
MODULE = Path(__file__).stem
CMD = "build.test.fakeack"
MARK = " (needs acknowledgment)"


@pytest.fixture(scope="module")
def served(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("fixp456e_ack")
    root = H.examples_copy(tmp)
    cfg = tmp / "cfg"
    proc, base, _ = H.start_server(root, tmp / "xdg", MACE_GUI_TEST_HOOKS="1", MACE_GUI_NO_WARMUP="1",
                                   MACE_GUI_MAX_WORKERS="2", MACE_GUI_TEST_BUILDER_KINDS=MODULE,
                                   PYTHONPATH=str(GUI_DIR), XDG_DATA_HOME=str(tmp / "xdgdata"),
                                   MACE_CONFIG_DIR=str(cfg), MACE_SITE_CONFIG=str(tmp / "site.toml"))
    yield {"base": base, "root": root, "ack": cfg / "licenses" / f"{COMPONENT}.json"}
    proc.terminate()
    proc.wait(timeout=15)


def _post(base, route, body, **kw):
    return U.post(base, "api/" + route, body, **kw)


def test_the_route_shows_the_license_first_and_takes_only_acknowledgments(served):
    from mace.builder import licenses
    base = served["base"]
    st, _, r = _post(base, f"builder/acknowledge/{COMPONENT}", {})
    c = licenses.COMPONENTS[COMPONENT]
    assert st == 409 and r["license"]["license"] == c.license and r["license"]["ack_required"] is True, r
    assert r["license"]["statement"] == licenses.texts_for(COMPONENT)["statement"].format(license=c.license)
    assert Path(r["license"]["where"]) == served["ack"].parent
    assert not served["ack"].exists()                                   # asking records nothing
    st, _, r = _post(base, "builder/acknowledge/rdkit", {"accept": True})
    assert st == 400 and "needs no acknowledgment" in r["error"], r
    st, _, _ = _post(base, f"builder/acknowledge/{COMPONENT}", {"accept": True}, token=False)
    assert st == 403
    st, _, _ = _post(base, f"builder/acknowledge/{COMPONENT}", {"accept": True}, headers={"X-Requested-With": "x"})
    assert st == 403                                                    # a cross-site form cannot set the header
    st, _, _ = _post(base, f"builder/acknowledge/{COMPONENT}", {"accept": True}, headers={"Host": "evil.example"})
    assert st in (403, 421)                                             # another host's page (DNS rebinding)
    assert not served["ack"].exists()                                   # no refused variant wrote anything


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
    pytest.importorskip("selenium.webdriver")
    drv = H.firefox() if request.param == "firefox" else _chromium_or_skip()
    try:
        H.load(drv, served["base"])
        drv.browser_name_for_shots = request.param
        yield drv
    finally:
        drv.quit()


def _command(drv):
    return drv.execute_script("const c = window.__mace.commands.find((x) => x.id === arguments[0]);"
                              " return c ? {title: c.title, enabled: window.__mace.menuReason(arguments[0]) === ''} : null", CMD)


def test_acknowledge_in_the_gui_then_the_kind_runs_and_its_results_are_tagged(browser, served):
    from mace.builder import licenses
    from mace.core.refusal import NEEDS_ACK
    drv, base, ack = browser, served["base"], served["ack"]
    if ack.exists():
        ack.unlink()                                                  # each browser starts unacknowledged
    H.load(drv, base)
    H.wait(drv, "return window.__mace.commands.some((c) => c.id === arguments[0])", 60, CMD)
    c = _command(drv)
    assert c and c["title"].endswith("…" + MARK) and c["enabled"], c
    # every other Builder entry keeps its title (the manifest's menu title, or the kind's title and "…")
    st, _, man = U.req(base, "api/builder/manifest")
    titles = drv.execute_script("return Object.fromEntries(window.__mace.commands.filter((x) => x.id.startsWith('build.'))"
                                ".map((x) => [x.id, x.title]))")
    for k in man["kinds"]:
        if k.get("placement") and f"build.{k['id']}" in titles and k["id"] != "test.fakeack":
            want = k["placement"].get("menu_title") or f"{k['title']}…"
            assert titles[f"build.{k['id']}"] == want + (" (needs setup)" if not k["available"] and k["refusals"] and all(r["category"] in ("build", "license") for r in k["refusals"]) and not all(r.get("fix") == "acknowledge" for r in k["refusals"]) else ""), k["id"]
    shots = []
    for w, h in ((1024, 768),):
        U.reset(drv, w, h)
        # the Build menu's entry says so in text before the click
        drv.execute_script("const b = [...document.querySelectorAll('.menu-top')].find((x) => x.textContent === 'Build');"
                           "b.dispatchEvent(new PointerEvent('pointerdown', {bubbles: true, button: 0}))")
        H.wait(drv, "return !!document.querySelector('.menu[aria-label=\"Build\"]')", 10)
        drv.execute_script("[...document.querySelectorAll('.menu[aria-label=\"Build\"] .menu-item')].find((b) => b.textContent.trim() === 'Builder').click()")
        item = H.wait(drv, "const i = document.querySelector(`.menu .menu-item[data-cmd-id='${arguments[0]}']`);"
                           " return i && i.textContent", 10, CMD)
        assert MARK.strip() in item, item
        U.shot(drv, f"fix_p456e_ack_menu_{w}x{h}_light_{drv.browser_name_for_shots}")
        from selenium.webdriver.common.keys import Keys
        drv.switch_to.active_element.send_keys(Keys.ESCAPE)
        drv.switch_to.active_element.send_keys(Keys.ESCAPE)
        # Escape cancels and records nothing; Cancel has the focus
        drv.execute_script("window.__mace.run(arguments[0])", CMD)
        H.wait(drv, "const d = document.getElementById('builder-acknowledge'); return d && d.open", 30)
        info = drv.execute_script("""const d = document.getElementById('builder-acknowledge');
            return {focus: document.activeElement && document.activeElement.dataset.r, text: d.innerText}""")
        cc = licenses.COMPONENTS[COMPONENT]
        assert info["focus"] == "no", info
        for part in (COMPONENT, cc.license, licenses.texts_for(COMPONENT)["statement"].format(license=cc.license),
                     str(ack.parent)):
            assert part in info["text"], (part, info["text"][:1500])
        U.shot(drv, f"fix_p456e_ack_dialog_{w}x{h}_light_{drv.browser_name_for_shots}")
        shots.append(1)
        from selenium.webdriver.common.keys import Keys
        drv.switch_to.active_element.send_keys(Keys.ESCAPE)
        H.wait(drv, "const d = document.getElementById('builder-acknowledge'); return !d || !d.open", 10)
        assert not ack.exists()
        # Enter on the focused Cancel cancels too
        drv.execute_script("window.__mace.run(arguments[0])", CMD)
        H.wait(drv, "const d = document.getElementById('builder-acknowledge'); return d && d.open", 30)
        drv.switch_to.active_element.send_keys(Keys.ENTER)
        H.wait(drv, "const d = document.getElementById('builder-acknowledge'); return !d || !d.open", 10)
        assert not ack.exists()
    # the user's own click on Acknowledge: recorded with the date and "gui", then the kind's dialog opens
    drv.execute_script("window.__mace.run(arguments[0])", CMD)
    H.wait(drv, "const d = document.getElementById('builder-acknowledge'); return d && d.open", 30)
    drv.execute_script("document.querySelector('#builder-acknowledge [data-r=\"yes\"]').click()")
    H.wait(drv, "const d = document.getElementById('builder-test.fakeack'); return d && d.open", 60)
    rec = json.loads(ack.read_text(encoding="utf-8"))
    assert rec.get("how") == "gui" and rec.get("acknowledged_utc"), rec
    H.wait(drv, "const c = window.__mace.commands.find((x) => x.id === arguments[0]); return c && !c.title.endsWith(arguments[1])",
           30, CMD, MARK)                                              # the mark goes with the reload
    drv.execute_script("document.getElementById('builder-test.fakeack').close()")
    U.no_errors(drv)
    # the results carry the tag and the dated acknowledgment: the document's record, the sidecar and the database
    st, _, r = _post(base, "builder/run/test.fakeack", {"params": {}})
    assert st in (200, 202), r
    if st == 202:
        tid = r["task"]["id"]
        r = H._poll(lambda: (lambda a: a[2] if a[0] == 200 else None)(U.req(base, f"api/tasks/{tid}/result")), 120)
    prov = [tuple(p) for p in r["session"]["doc_meta"]["provenance"]["build"]["provenance"]]
    tag = ("license_tag", licenses.COMPONENTS[COMPONENT].tag)
    acked = [p for p in prov if p[0] == "acknowledged"]
    assert tag in prov and acked and acked[0][1].startswith(COMPONENT + " " + rec["acknowledged_utc"][:10]), prov
    src = {"session": r["session"]["session"], "rev": r["session"]["rev"]}
    st, _, s = _post(base, "builder/save", {"source": src, "db": "materials.db", "folder": "structures",
                                            "name": f"acked-{drv.browser_name_for_shots}"})
    assert st == 200, s
    side = json.loads((served["root"] / s["sidecar"]).read_text(encoding="utf-8"))
    assert tag in [tuple(p) for p in side["record"]["provenance"]]
    from mace.database.materials import MaterialDatabase
    root = served["root"]
    db_rec = MaterialDatabase(str(root / "materials.db"), ase_db_path=str(root / "structures.db")).get_build_record(
        s["material_id"])
    assert tag in [tuple(p) for p in db_rec.provenance]
    # a rebuild with the acknowledgment gone is refused with the sentence (never a prompt mid-run)
    ack.unlink()
    st, _, rb = _post(base, "builder/rebuild", {"db": "materials.db", "material_id": s["material_id"], "wait": 30})
    text = json.dumps(rb)
    want = NEEDS_ACK.format(what="Fake licensed data", how=licenses.ACK_HOW.format(tool=COMPONENT))
    assert want in text, text[:2000]
