"""Settings › ML potentials stays as it was, byte for byte, in Firefox and Chromium: its page, the Use an Existing
Python dialog after a record task that fails (an interpreter that does not exist: nothing is recorded or installed)
and the Download Weights dialog of two models (opened, not started).

The page's status comes from a fixed stand-in for ``mlip/status`` (the page's markup then depends on nothing of this
machine); the record task is the real server's. Each string is pinned by its length and SHA-256, recorded on a fresh
page of the code before Install and set up existed; ``MACE_UX_PIN_SHOW=1`` prints the strings and their pins.
"""
import hashlib
import json
import os

import pytest

import guiharness as H
import test_uxr2_q_guard_e2e as G

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")

MODELS = [
    {"id": "pin-ready", "label": "Pin Ready", "default": True, "academic": False, "gated": None, "code_license": "MIT",
     "weights_license": "MIT", "size_mb": 0, "scopes": ["clean", "calc"], "env": "default", "status": "ready",
     "reason": "", "fetchable": False},
    {"id": "pin-weights", "label": "Pin Weights", "default": False, "academic": False, "gated": None,
     "code_license": "MIT", "weights_license": "MIT", "weights_license_url": "https://example.org/license",
     "size_mb": 90.4, "scopes": ["calc"], "env": "default", "status": "needs_fetch", "reason": "weights not here",
     "fetchable": True, "package": "pin-torch", "role": "a fast universal potential",
     "citation": ["A. Author, J. Pin. 1, 1 (2026)"], "training_data": ["Pin set (CC-BY-4.0)"]},
    {"id": "pin-academic", "label": "Pin Academic", "default": False, "academic": True, "gated": None,
     "code_license": "MIT", "weights_license": "ASL", "size_mb": 40, "scopes": ["clean", "calc"], "env": "default",
     "status": "needs_ack", "reason": "academic use not acknowledged", "fetchable": True, "package": "pin-torch",
     "unrelated_note": "unrelated to this MACE tool"},
    {"id": "pin-gated", "label": "Pin Gated", "default": False, "academic": False, "code_license": "Apache-2.0",
     "weights_license": "Pin License", "size_mb": 300, "scopes": ["calc"], "env": "default", "status": "needs_fetch",
     "reason": "weights not here", "fetchable": True, "package": "pin-gated",
     "gated": {"terms": "Pin terms", "aup_url": "https://example.org/aup", "page": "https://example.org/pin"}},
    {"id": "pin-own-env", "label": "Pin Own", "default": False, "academic": False, "gated": None,
     "code_license": "MIT", "weights_license": "MIT", "size_mb": 10, "scopes": ["clean", "calc"], "env": "pinenv",
     "status": "needs_setup", "reason": "no environment", "fetchable": False},
]
STATUS = {"python": "/opt/pin/env/bin/python", "source": "recorded", "default_dir": "~/.local/share/mace-tool/mlip",
          "models": MODELS, "host_ok": True, "host_note": "", "loopback": True,
          "env_pythons": {"default": "/opt/pin/env/bin/python", "pinenv": None}}
STUB = """const stub = arguments[0], real = window.__setupPinFetch || window.fetch;
window.__setupPinFetch = real;
window.fetch = (u, o) => (String(u).includes('mlip/status')
  ? Promise.resolve(new Response(JSON.stringify(stub), {status: 200, headers: {'Content-Type': 'application/json'}})) : real(u, o));"""
MISSING = "/nonexistent-setup-pin/bin/python"

#: name -> (length, sha256) of each string, recorded at the base in both browsers (the same in both)
PINS = {
    "page": (2869, "f853e1fccd51546112a0304915e7f4d54bf15716f04b6f740aa9950c667d650b"),
    "use-after-record": (963, "cc2f8269a18ae330591313dd1839b7f75dfbeda84388c1398966b9faea9984c9"),
    "fetch-pin-weights": (1231, "f0b7545ec8ac9054bef799b7df3db8941f2c0fc4db2c095966e53dc71480f8a3"),
    "fetch-pin-academic": (1393, "1f475deeafd4b02ffa144fdb3a8829d9dc9abb1e7643a4f24f9cc3ab68dd1e0d"),
}


@pytest.fixture(scope="module", params=G.BROWSERS)
def app(request, tmp_path_factory):
    a = G.start(tmp_path_factory.mktemp(f"setup_mlpin_{request.param}"), request.param)
    try:
        yield a
    finally:
        G.stop(a)


def outer(drv, sel):
    return drv.execute_script("const e = document.querySelector(arguments[0]); return e ? e.outerHTML : null", sel)


def dialog_of(drv, sel):
    """A dialog's own attributes, title, body and foot (its Close icon is the shared dialog's: its address carries
    the static files' version, which any change of a static file moves)."""
    return drv.execute_script("""const d = document.querySelector(arguments[0]);
        if (!d) return null;
        const o = (s) => { const e = d.querySelector(s); return e ? e.outerHTML : null; };
        return JSON.stringify([[...d.attributes].map((a) => [a.name, a.value]), o('.dlg-head h2'), o('.dlg-body'), o('.dlg-foot')]);""", sel)


def capture(drv):
    """The four strings, on a fresh page."""
    drv.refresh()
    H.wait(drv, "return document.documentElement.dataset.appReady === '1'", 60)
    drv.execute_script(STUB, json.loads(json.dumps(STATUS)))
    G.open_settings(drv, "mlip")
    H.wait(drv, "return !!document.querySelector('#settings #mlip-models tr[data-model=\"pin-own-env\"]')", 30)
    got = {"page": outer(drv, "#settings #mlip-host")}
    drv.execute_script("document.querySelector('#mlip-use').click()")
    H.wait(drv, "return !!document.querySelector('#mlip-use-dlg[open]')", 10)
    drv.execute_script("const e = document.querySelector('#mlip-use-python'); e.value = arguments[0];"
                       "e.dispatchEvent(new Event('input', {bubbles: true}));", MISSING)
    drv.execute_script("document.querySelector('#mlip-use-go').click()")
    H.wait(drv, "const d = document.querySelector('#mlip-use-dlg'), r = d && d.querySelector('#mlip-use-result');"
                " return !!r && !r.hidden && !d.dataset.task && !d.querySelector('#mlip-use-go').disabled", 120)
    # the failed task asks for the status again (the stand-in): its page is drawn again, the same
    H.wait(drv, "return !!document.querySelector('#settings #mlip-models tr[data-model=\"pin-own-env\"]')", 30)
    got["use-after-record"] = dialog_of(drv, "#mlip-use-dlg")
    drv.execute_script("document.querySelector('#mlip-use-dlg').close()")
    for mid in ("pin-weights", "pin-academic"):
        drv.execute_script("document.querySelector(`#settings [data-fetch='${arguments[0]}']`).click()", mid)
        H.wait(drv, "return !!document.querySelector('#mlip-fetch-dlg[open]')", 10)
        got[f"fetch-{mid}"] = dialog_of(drv, "#mlip-fetch-dlg")
        drv.execute_script("document.querySelector('#mlip-fetch-dlg').close()")
    drv.execute_script("document.querySelectorAll('dialog[open]').forEach((d) => d.close()); window.fetch = window.__setupPinFetch")
    return got


def pin(text):
    return len(text), hashlib.sha256(text.encode("utf-8")).hexdigest()


def test_the_ml_potentials_page_and_its_dialogs_are_byte_equal(app):
    drv = app.drv
    got = capture(drv)
    assert all(got.values()), {k: bool(v) for k, v in got.items()}
    assert "Not recorded" in got["use-after-record"], got["use-after-record"]
    if os.environ.get("MACE_UX_PIN_SHOW") == "1":
        print(json.dumps({"browser": app.browser, "strings": got, "pins": {k: pin(v) for k, v in got.items()}}, indent=1))
    assert {k: pin(v) for k, v in got.items()} == PINS, {k: v for k, v in got.items() if pin(v) != PINS[k]}
    assert not H.errors(drv), H.errors(drv)
