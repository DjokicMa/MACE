"""U-199 (G3-33): the sign-in page looks like MACE.

The page a browser gets without a session is served under the same policy as before (DENY_CSP, and the pre-auth
allow-list unchanged): `<html lang="en">`, one inline style whose custom properties are the app's own tokens
(css/tokens.css's Light block and its Dark block under prefers-color-scheme, read when the page is served), MACE's
icon inline; one sentence, the token box, the button and the error line under the box; the terminal instructions
under "Where is my link?". The 404 page (no form) keeps its text. In the browser (MACE_GUI_BROWSER's), in the light
and the dark scheme: axe finds nothing, the contrast sweep finds nothing, and a wrong token's sentence shows under
the box. The real `mace gui` through `mace_cli`."""
import hashlib
import http.client
import inspect
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

import guiharness as H

REPO = Path(__file__).resolve().parents[2]
TOKENS = REPO / "mace" / "gui" / "static" / "css" / "tokens.css"
SENTENCE = "Paste the token from the terminal where MACE started."
DENY_CSP_TEXT = ("default-src 'none'; script-src 'self'; connect-src 'self'; style-src 'unsafe-inline'; "
                 "form-action 'none'; base-uri 'none'; frame-ancestors 'none'")
# GuiHandler._pre_auth's source at the base of this change: the allow-list does not change by a character
PRE_AUTH_SHA256 = "5eeb2a915ea543375a6b996f950c8114abcc72f9219d8c51d9c871da786ae13e"
CONTRAST = """const out = []; const c = document.createElement('canvas'); c.width = c.height = 1; const g = c.getContext('2d', {willReadFrequently: true});
 const rgba = (css) => { g.clearRect(0, 0, 1, 1); g.fillStyle = '#000'; g.fillStyle = css; g.fillRect(0, 0, 1, 1); return [...g.getImageData(0, 0, 1, 1).data]; };
 const lum = (p) => { const f = (x) => { x /= 255; return x <= 0.03928 ? x / 12.92 : ((x + 0.055) / 1.055) ** 2.4; }; return 0.2126 * f(p[0]) + 0.7152 * f(p[1]) + 0.0722 * f(p[2]); };
 for (const e of document.querySelectorAll('body *')) {
   if (e.offsetParent === null || e.closest('svg')) continue;
   const own = [...e.childNodes].some((n) => n.nodeType === 3 && n.textContent.trim().length > 1); if (!own) continue;
   const cs = getComputedStyle(e);
   let b = e, bg = null;
   while (b) { const px = rgba(getComputedStyle(b).backgroundColor); if (px[3] === 255) { bg = px; break; } b = b.parentElement; }
   bg = bg || rgba(getComputedStyle(document.documentElement).backgroundColor);
   const fg = rgba(cs.color), a = lum(fg), z = lum(bg), ratio = (Math.max(a, z) + 0.05) / (Math.min(a, z) + 0.05);
   const size = parseFloat(cs.fontSize), bold = Number(cs.fontWeight) >= 700;
   if (ratio < ((size >= 24 || (size >= 18.66 && bold)) ? 3 : 4.5)) out.push([Math.round(ratio * 100) / 100, e.tagName, e.textContent.trim().slice(0, 40)]);
 }
 return out;"""


def _server(tmp):
    root = tmp / "served"
    root.mkdir(exist_ok=True)
    e = H.env(tmp / "xdg", MACE_GUI_NO_WARMUP="1")
    p = H.ServerProcess([sys.executable, str(H.MACE_CLI), "--no-banner", "gui", "--dir", str(root), "--port", "0",
                         "--token", H.TOKEN], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT, text=True, env=e, start_new_session=True,
                        preexec_fn=H.die_with_pytest)
    for _ in range(40):
        m = re.search(r"http://127\.0\.0\.1:(\d+)(/s/[^/]+/)\?login=", p.stdout.readline())
        if m:
            return p, int(m.group(1)), m.group(2)
    p.terminate()
    raise AssertionError("no URL")


def _get(port, path):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
    c.request("GET", path)
    r = c.getresponse()
    body = r.read().decode()
    hdrs = {k.lower(): v for k, v in r.getheaders()}
    c.close()
    return r.status, hdrs, body


def _token_values(block_head):
    css = TOKENS.read_text(encoding="utf-8")
    block = css[css.index(block_head):]
    return dict(re.findall(r"(--bg|--surface|--text|--accent):\s*([^;]+);", block[:block.index("}")]))


def test_the_page_is_served_with_the_apps_tokens_and_the_same_policy(tmp_path):
    from mace.gui import server
    assert server.DENY_CSP == DENY_CSP_TEXT
    assert hashlib.sha256(inspect.getsource(server.GuiHandler._pre_auth).encode()).hexdigest() == PRE_AUTH_SHA256
    src = inspect.getsource(server.GuiHandler._deny_page)
    assert not re.search(r"#[0-9a-fA-F]{3,8}\b|\brgba?\(|\bhsla?\(", src), "a color typed in _deny_page"
    p, port, prefix = _server(tmp_path)
    try:
        st, h, body = _get(port, prefix)
        assert st == 403 and h["content-security-policy"] == DENY_CSP_TEXT
        assert "<html lang=en>" in body and "name=color-scheme content='light dark'" in body
        style = body[body.index("<style>"):body.index("</style>")]
        light, dark = _token_values(":root {"), _token_values(":root:not([data-theme]) {")
        for k, v in light.items():
            assert f"{k}: {v};" in style, k
        assert "@media (prefers-color-scheme: dark)" in style and all(f"{k}: {v};" in style for k, v in dark.items())
        assert "<svg" in body and "<script src='login.js'></script>" in body
        # the order: the sentence, the box, the button, the error line; the instructions folded below
        at = [body.index(x) for x in (SENTENCE, 'id=token', 'type=submit', 'id=err', '<summary>Where is my link?</summary>')]
        assert at == sorted(at), at
        assert body.index("mace gui login-url") > body.index("<details>")
        # outside the session path: the 404 page, no form, its text as before
        st, h, body = _get(port, "/")
        assert st == 404 and h["content-security-policy"] == DENY_CSP_TEXT
        assert "id=signin" not in body and "<details>" not in body
        assert ("Open the sign-in link that <code>mace gui</code> printed in your terminal (it ends in "
                "<code>?login=...</code> and works once).") in body
        assert "See Troubleshooting in docs/gui.md." in body
    finally:
        p.terminate()
        p.wait(15)


def _browser(dark):
    if os.environ.get("MACE_GUI_BROWSER", "firefox").startswith("chrom"):
        drv = H.chromium()
        drv.execute_cdp_cmd("Emulation.setEmulatedMedia",
                            {"features": [{"name": "prefers-color-scheme", "value": "dark" if dark else "light"}]})
        return drv
    return H.firefox(prefs={"layout.css.prefers-color-scheme.content-override": 0 if dark else 1})


def _axe(drv):
    axe_mod = pytest.importorskip("axe_selenium_python")
    axe = axe_mod.Axe(drv)
    axe.inject()
    res = drv.execute_async_script(
        "const done = arguments[arguments.length - 1];"
        "axe.run(document, {runOnly: {type: 'tag', values: ['wcag2a', 'wcag2aa', 'best-practice']}})"
        ".then((r) => done(r), (e) => done({error: String(e)}))")
    assert "error" not in res, res
    return [(v["id"], v["impact"], [n["target"] for n in v["nodes"]][:3]) for v in res["violations"]]


@pytest.mark.gui
@pytest.mark.parametrize("scheme", ["light", "dark"])
def test_the_page_in_the_browser(tmp_path, scheme):
    p, port, prefix = _server(tmp_path)
    drv = _browser(scheme == "dark")
    try:
        drv.get(f"http://127.0.0.1:{port}{prefix}")
        H.wait(drv, "return document.getElementById('token') && document.readyState === 'complete'", 30)
        bg = drv.execute_script("return getComputedStyle(document.body).backgroundColor")
        want = drv.execute_script("const d = document.createElement('div'); d.style.color = arguments[0];"
                                  " document.body.append(d); const c = getComputedStyle(d).color; d.remove(); return c;",
                                  (_token_values(":root:not([data-theme]) {") if scheme == "dark" else _token_values(":root {"))["--bg"])
        assert bg == want, (bg, want)
        assert drv.execute_script("return document.querySelector('details').open") is False
        assert _axe(drv) == []
        assert drv.execute_script(CONTRAST) == []
        # a wrong token: the sentence under the box
        drv.find_element("id", "token").send_keys("not-the-token")
        drv.find_element("css selector", "button[type=submit]").click()
        H.wait(drv, "return document.getElementById('err').textContent === 'That token is not right.'", 20)
        box = drv.execute_script("const r = (s) => document.querySelector(s).getBoundingClientRect();"
                                 " return {input: r('#token').bottom, err: r('#err').top, left: r('#err').left, inl: r('#token').left}")
        assert box["err"] >= box["input"] and abs(box["left"] - box["inl"]) < 2, box
        assert _axe(drv) == []
        assert drv.execute_script(CONTRAST) == []
        assert drv.execute_script("return document.documentElement.dataset.appReady") != "1"
    finally:
        drv.quit()
        p.terminate()
        p.wait(15)
