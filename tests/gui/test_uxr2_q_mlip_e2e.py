"""U-453 (UXR-G3b, the ML potentials cross-note): Settings › ML potentials says what a model without an environment
needs, in Firefox and Chromium, through a stubbed mlip/status. Where this host can install: "Set up an ML environment
first: use Set Up ML Environment… above."; where it cannot: "Set up an ML environment first: mace mlip setup" with a
Copy button that copies the command."""
import json

import pytest

import guiharness as H
import test_uxr2_q_guard_e2e as G

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")

MODEL = {"id": "mace-mp-0", "label": "MACE-MP-0", "default": True, "academic": False, "gated": None, "code_license": "MIT",
         "weights_license": "MIT", "size_mb": 0, "scopes": ["clean", "calc"], "env": "default", "status": "needs_setup",
         "reason": "no ML environment", "fetchable": False}
STATUS = {"python": None, "source": "", "default_dir": "~/.local/share/mace-tool/mlip", "models": [MODEL],
          "host_ok": True, "host_note": "", "env_pythons": {}, "loopback": True}
STUB = """const stub = arguments[0], real = window.__uxr2qFetch || window.fetch;
window.__uxr2qFetch = real;
window.fetch = (u, o) => (String(u).includes('mlip/status')
  ? Promise.resolve(new Response(JSON.stringify(stub), {status: 200, headers: {'Content-Type': 'application/json'}})) : real(u, o));"""
NEXT = "#settings tr[data-model='mace-mp-0'] .mlip-next"


@pytest.fixture(scope="module", params=G.BROWSERS)
def app(request, tmp_path_factory):
    a = G.start(tmp_path_factory.mktemp(f"uxr2q_mlip_{request.param}"), request.param)
    try:
        yield a
    finally:
        G.stop(a)


def show(drv, status):
    drv.execute_script(STUB, json.loads(json.dumps(status)))
    G.open_settings(drv, "mlip")
    H.wait(drv, "return !!document.querySelector(\"#settings tr[data-model='mace-mp-0']\")", 30)


def test_a_host_that_can_install_points_at_the_button(app):
    drv = app.drv
    show(drv, STATUS)
    H.wait(drv, f"return !!document.querySelector(\"{NEXT}\")", 10)
    text = drv.execute_script(f"return document.querySelector(\"{NEXT}\").textContent.trim()")
    assert text == "Set up an ML environment first: use Set Up ML Environment… above.", text
    assert drv.execute_script(f"return !document.querySelector(\"{NEXT} [data-copy]\")")
    assert not drv.execute_script("return document.querySelector('#mlip-setup').disabled")
    drv.execute_script("document.querySelectorAll('dialog[open]').forEach((d) => d.close())")


def test_a_host_that_cannot_gives_the_command_to_copy(app):
    drv = app.drv
    show(drv, {**STATUS, "host_ok": False, "host_note": "This host cannot install the ML environment."})
    H.wait(drv, f"return !!document.querySelector(\"{NEXT}\")", 10)
    text = drv.execute_script(f"return document.querySelector(\"{NEXT}\").textContent.replace(/\\s+/g, ' ').trim()")
    assert text == "Set up an ML environment first: mace mlip setup Copy", text
    drv.execute_script("window.__maceLastCopy = null")
    drv.find_element("css selector", f"{NEXT} button[data-copy]").click()
    H.wait(drv, "return window.__maceLastCopy === 'mace mlip setup'", 10)
    drv.execute_script("document.querySelectorAll('dialog[open]').forEach((d) => d.close()); window.fetch = window.__uxr2qFetch")
    assert not H.errors(drv), H.errors(drv)
