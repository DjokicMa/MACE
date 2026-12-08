"""U-182 (UXR-G3 G3-04, UXR-G3b G3b-02): the MACE server not reachable, in Firefox and Chromium.

The page is served through a TCP forwarder that stands for an ssh tunnel: closing it is a tunnel that closed (a retry
can succeed), opening it again on the same port is the tunnel back. While it is closed, Settings, Save As, the
Database view and Setup each fail to load their module: one sentence, "The MACE server is not reachable. Nothing was
changed.", as one toast (never the browser's "error loading dynamically imported module …" or "Failed to fetch …"),
the banner at once, "Reconnecting…" in the status bar, and the document pane keeps MgO.cif. Once the tunnel is back
the status bar says "Connected", the banner goes, and the Database view opens on the next click: both browsers keep a
failed module failed under its URL, so the shell asks for it under a new one.

A server that restarts (its exact pid stopped, a new one on the same port) knows no session of the old page: with a
new token or with the same one, the page says "Disconnected" and "Reopen the URL the server printed" within one
retry of its event stream, without a click. With no login host known the banner names no ssh command."""
import socket
import threading

import pytest

import guiharness as H

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")

SENTENCE = "The MACE server is not reachable. Nothing was changed."
STATE = """return {conn: (document.querySelector('#st-conn') || {}).textContent,
  banner: document.querySelector('#conn-banner').classList.contains('hidden') ? null : document.querySelector('#conn-banner').textContent,
  toasts: [...document.querySelectorAll('#toasts .msg')].map((t) => t.textContent),
  doc: (window.__mace.doc() || {}).title || null, panel: [...document.querySelectorAll('#views > .panel.active')].map((p) => p.id).join(',')}"""


class Tunnel:
    """127.0.0.1:port -> 127.0.0.1:target. stop() refuses new connections and cuts the open ones; start() listens again
    on the same port."""

    def __init__(self, target):
        self.target, self.port, self.srv, self.conns, self.on = target, 0, None, [], False

    def start(self):
        s = socket.socket()
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind(("127.0.0.1", self.port))
        s.listen(64)
        self.port, self.srv, self.on = s.getsockname()[1], s, True
        threading.Thread(target=self._accept, args=(s,), daemon=True).start()

    def _accept(self, s):
        while self.on:
            try:
                c, _ = s.accept()
            except OSError:
                return
            try:
                u = socket.create_connection(("127.0.0.1", self.target))
            except OSError:
                c.close()
                continue
            self.conns += [c, u]
            for a, b in ((c, u), (u, c)):
                threading.Thread(target=self._pump, args=(a, b), daemon=True).start()

    @staticmethod
    def _pump(a, b):
        try:
            while True:
                d = a.recv(65536)
                if not d:
                    break
                b.sendall(d)
        except OSError:
            pass
        for x in (a, b):
            try:
                x.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

    def stop(self):
        self.on = False
        for x in [self.srv] + self.conns:
            try:
                x.shutdown(socket.SHUT_RDWR)      # wakes the accept() blocked in its thread
            except OSError:
                pass
            try:
                x.close()
            except OSError:
                pass
        self.conns = []


@pytest.fixture(params=["firefox", "chromium"])
def name(request):
    return request.param


def port_of(base):
    return int(base.split(":")[2].split("/")[0])


@H.needs_ase
def test_tunnel_down_one_sentence_the_pane_kept_and_back(name, tmp_path):
    root = H.examples_copy(tmp_path)
    proc, base, _ = H.start_server(root, tmp_path / "xdg", MACE_GUI_TEST_HOOKS="1")
    t = Tunnel(port_of(base))
    t.start()
    drv = None
    try:
        drv = H.browser(name, width=1280, height=800)
        drv.set_script_timeout(120)
        H.load(drv, base.replace(f":{port_of(base)}/", f":{t.port}/"))
        drv.execute_async_script("const done = arguments[1]; window.__mace.open(arguments[0]).then(() => done(1), () => done(0))", "structures/MgO.cif")
        H.wait(drv, "return window.__mace.viewport && window.__mace.viewport.displayed() > 0", 60)
        t.stop()
        drv.execute_script("window.__o1t0 = performance.now(); window.__mace.run('file.settings')")
        H.wait(drv, "return !document.querySelector('#conn-banner').classList.contains('hidden')", 10)
        assert drv.execute_script("return performance.now() - window.__o1t0") < 10000
        for js in ("window.__mace.run('file.saveAs')", "window.__mace.open('materials.db')", "window.__mace.run('calc.setup')"):
            drv.execute_script(js)
            H.wait(drv, "return [...document.querySelectorAll('#toasts .msg')].length > 0", 10)
            drv.execute_async_script("const done = arguments[0]; setTimeout(() => done(1), 1500)")
        st = drv.execute_script(STATE)
        # the module loads: the one sentence, never the browser's text or a caller's prefix (a request of the page's
        # own, such as the layout saved in the profile, words its failure itself: the request side, not these loads)
        assert 1 <= st["toasts"].count(SENTENCE) <= 2, st
        assert not [x for x in st["toasts"] if "dynamically imported module" in x or SENTENCE in x and x != SENTENCE], st
        assert st["conn"] == "Reconnecting…" and st["banner"].startswith("Lost the connection to the MACE server. Reconnecting"), st
        assert st["doc"] == "MgO.cif" and st["panel"] == "tab-structure", st
        t.start()
        H.wait(drv, "return (document.querySelector('#st-conn') || {}).textContent === 'Connected'", 40)
        H.wait(drv, "return document.querySelector('#conn-banner').classList.contains('hidden')", 10)
        drv.execute_script("document.querySelectorAll('#toasts > *').forEach((x) => x.remove())")
        kind = drv.execute_async_script("const done = arguments[1]; window.__mace.open(arguments[0]).then((d) => done(d && d.kind), (e) => done('ERR ' + e))", "materials.db")
        assert kind == "db", kind
        H.wait(drv, "return !!window.__mace.dbView && !document.querySelector('#db-host').hidden", 60)
        assert not drv.execute_script("return [...document.querySelectorAll('#toasts .msg')].map((t) => t.textContent)")
        assert not H.errors(drv), H.errors(drv)
    finally:
        t.stop()
        if drv is not None:
            drv.quit()
        proc.terminate()
        proc.wait(timeout=15)


@pytest.mark.parametrize("token", ["new", "same"])
def test_restarted_server_says_disconnected_without_a_click(name, token, tmp_path):
    root, xdg = H.examples_copy(tmp_path), tmp_path / "xdg"
    port = H.free_port()
    proc, base, _ = H.start_server(root, xdg, port=port)
    drv = None
    try:
        drv = H.browser(name, width=1280, height=800)
        H.load(drv, base)
        H.wait(drv, "return (document.querySelector('#st-conn') || {}).textContent === 'Connected'", 30)
        proc.terminate()
        proc.wait(timeout=15)
        proc, _, _ = H.start_server(root, xdg, port=port, **({"token": "second-token-00002"} if token == "new" else {}))
        H.wait(drv, "return (document.querySelector('#st-conn') || {}).textContent === 'Disconnected'", 30)
        text = drv.execute_script("return document.querySelector('#conn-banner').textContent")
        assert "Reopen the URL the server printed; the draft will be offered there." in text, text
        assert drv.execute_script("return document.querySelector('#conn-banner').dataset.lost") == "1"
    finally:
        if drv is not None:
            drv.quit()
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=15)


def test_no_login_host_no_command(name, tmp_path):
    root = H.examples_copy(tmp_path)
    proc, base, _ = H.start_server(root, tmp_path / "xdg", MACE_GUI_TEST_HOOKS="1")
    t = Tunnel(port_of(base))
    t.start()
    drv = None
    try:
        drv = H.browser(name, width=1280, height=800)
        drv.set_script_timeout(60)
        H.load(drv, base.replace(f":{port_of(base)}/", f":{t.port}/"))
        t.stop()
        drv.execute_script("window.__mace.run('file.settings')")
        H.wait(drv, "return !document.querySelector('#conn-banner').classList.contains('hidden')", 10)
        text = drv.execute_script("return document.querySelector('#conn-banner').textContent")
        assert text == "Lost the connection to the MACE server. Reconnecting… If the ssh tunnel closed, rerun it.", text
        assert not drv.execute_script("return document.querySelector('#conn-banner code')")
    finally:
        t.stop()
        if drv is not None:
            drv.quit()
        proc.terminate()
        proc.wait(timeout=15)
