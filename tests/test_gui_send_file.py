"""F456-72: the GUI server sends a file response without reading the file into memory (FT-SPEC FT-0's
``_send_file``: the headers ``_send`` sends, Content-Length from the open file's fstat, 1 MiB blocks,
HEAD sends the headers only, a file that got shorter while it was sent ends the connection).

The sites: ``api/raw`` (images and HTML plots), ``api/plot-image``, ``api/history/file`` and
``api/anim/result``. Each case serves a file through the real request handler over a real socket and
traces the server's memory: ``tracemalloc``'s peak for the in-process server (every thread of this
process), the server process's VmHWM for ``mace_cli gui`` (Linux). Numbers: the file sizes are the
test's own (sparse files: they take no disk); the bounds are 1 MiB blocks plus the client's own 1 MiB
reads, with headroom (16 MiB against a 64 MiB file; 64 MB of RSS against a 512 MiB file; the reproduction
at the base: a 2 GiB file took the server from 89 MB to 2136 MB)."""
import http.client
import os
import re
import subprocess
import sys
import threading
import time
import tracemalloc
from pathlib import Path

import pytest

from conftest import REPO_ROOT

TOKEN = "send-file-test-token-0001"
MIB = 1 << 20


def _sparse(path: Path, size: int, head: bytes = b"") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(head)
        fh.truncate(size)
    return path


@pytest.fixture
def served(tmp_path, monkeypatch):
    """The real GuiHandler on a real loopback socket, in this process (so tracemalloc sees its reads);
    XDG folders and the history store in tmp_path."""
    for k in ("MACE_GUI_HISTORY_DIR", "MACE_GUI_TEST_HOOKS"):
        monkeypatch.delenv(k, raising=False)
    for k, sub in (("XDG_CONFIG_HOME", "xdg"), ("XDG_STATE_HOME", "state"), ("XDG_CACHE_HOME", "cache")):
        monkeypatch.setenv(k, str(tmp_path / sub))
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    from mace.gui import server
    root = tmp_path / "root"
    root.mkdir()
    st = server.GuiState(root, TOKEN)
    handler = type("SendFileHandler", (server.GuiHandler,), {"state": st, "verbose": False})
    httpd = server.GuiHTTPServer(("127.0.0.1", 0), handler)
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    try:
        yield st, httpd.server_address[1]
    finally:
        httpd.shutdown()
        httpd.server_close()
        st.close()


def _conn(port):
    return http.client.HTTPConnection("127.0.0.1", port, timeout=60)


def _get(conn, st, route, method="GET"):
    conn.request(method, st.prefix + "api/" + route, headers={"X-Mace-Token": TOKEN, "X-Requested-With": "mace-gui"})
    return conn.getresponse()


def _drain(resp):
    n = 0
    while True:
        b = resp.read(MIB)
        if not b:
            return n
        n += len(b)


def _traced(fn):
    """(fn()'s value, the peak of traced memory above the start while fn ran, in bytes)."""
    tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        base = tracemalloc.get_traced_memory()[0]
        out = fn()
        return out, tracemalloc.get_traced_memory()[1] - base
    finally:
        tracemalloc.stop()


def test_api_raw_streams_an_html_plot_without_holding_it(served):
    st, port = served
    size = 64 * MIB
    _sparse(st.root / "big.html", size, b"<html><body>plot")
    c = _conn(port)

    def fetch():
        r = _get(c, st, "raw?path=big.html")
        return r.status, r.getheader("Content-Length"), r.getheader("Content-Security-Policy"), _drain(r)
    (status, length, csp, got), peak = _traced(fetch)
    assert (status, length, csp, got) == (200, str(size), "sandbox allow-scripts", size)
    assert peak < 16 * MIB, f"the server held {peak / MIB:.0f} MiB while sending a {size // MIB} MiB file"


def test_plot_image_streams_the_cached_file(served):
    st, port = served
    size = 64 * MIB
    _sparse(st.disk.root / "k1" / "bands.png", size, b"\x89PNG\r\n\x1a\n")
    c = _conn(port)

    def fetch():
        r = _get(c, st, "plot-image?key=k1&name=bands.png")
        return r.status, r.getheader("Content-Type"), r.getheader("Content-Length"), r.getheader("Cache-Control"), _drain(r)
    (status, ctype, length, cache, got), peak = _traced(fetch)
    assert (status, ctype, length, cache, got) == (200, "image/png", str(size), "private, max-age=600", size)
    assert peak < 16 * MIB, f"the server held {peak / MIB:.0f} MiB while sending a {size // MIB} MiB file"


def test_history_file_streams_the_stored_copy(served):
    from mace.gui import history as gui_history
    st, port = served
    size = 40 * MIB                     # under the store's 50 MB per-file cap (history.MAX_FILE)
    target = _sparse(st.root / "big.d12", size, b"TITLE\n")
    gui_history.configure(st.root)
    entry = gui_history.keep(target, "test")
    assert entry is not None and entry.id, entry
    c = _conn(port)

    def fetch():
        r = _get(c, st, f"history/file?id={entry.id}")
        return r.status, r.getheader("Content-Length"), r.getheader("X-Mace-Rel-Path"), _drain(r)
    (status, length, rel, got), peak = _traced(fetch)
    assert (status, length, rel, got) == (200, str(size), "big.d12", size)
    assert peak < 16 * MIB, f"the server held {peak / MIB:.0f} MiB while sending a {size // MIB} MiB file"


def test_anim_result_streams_then_lets_the_capture_go(served):
    from mace.gui import animexport
    st, port = served
    size = 64 * MIB
    d = st.cache / "anim-test"
    out = _sparse(d / "movie.gif", size, b"GIF89a")
    tok = "animtesttoken01"
    with animexport._LOCK:
        animexport._SESSIONS[tok] = {"token": tok, "dir": str(d), "t": time.time(), "frames": {}, "fmt": "gif",
                                     "out": str(out), "name": "movie.gif"}
    c = _conn(port)

    def fetch():
        r = _get(c, st, f"anim/result?key={tok}")
        return r.status, r.getheader("Content-Type"), r.getheader("Content-Disposition"), _drain(r)
    (status, ctype, disp, got), peak = _traced(fetch)
    assert (status, ctype, disp, got) == (200, "image/gif", 'attachment; filename="movie.gif"', size)
    assert peak < 16 * MIB, f"the server held {peak / MIB:.0f} MiB while sending a {size // MIB} MiB file"
    # the capture is let go of (keep=1 not given), as before; its folder goes once the last block is sent
    end = time.monotonic() + 10
    while d.exists() and time.monotonic() < end:
        time.sleep(0.05)
    assert tok not in animexport._SESSIONS and not d.exists()


def test_head_sends_the_headers_only_and_the_connection_goes_on(served):
    """Guard (green at the base too): HEAD answers with the file's length and no body, and the next
    request on the same keep-alive connection is answered whole."""
    st, port = served
    svg = b'<svg xmlns="http://www.w3.org/2000/svg" width="4" height="4"></svg>\n'
    (st.root / "dot.svg").write_bytes(svg)
    c = _conn(port)
    r = _get(c, st, "raw?path=dot.svg", method="HEAD")
    assert (r.status, r.getheader("Content-Length"), r.read()) == (200, str(len(svg)), b"")
    r = _get(c, st, "raw?path=dot.svg")
    assert (r.status, r.getheader("Content-Type"), r.read()) == (200, "image/svg+xml", svg)


def test_a_file_cut_short_while_sent_ends_the_connection(served, monkeypatch):
    """The length is the open file's fstat; a file that got shorter after the headers went out ends the
    connection (the client sees a short body at once, never a wait for bytes that do not come)."""
    from mace.gui import server
    st, port = served
    size = 8 * MIB
    big = _sparse(st.root / "cut.html", size, b"<html>")
    real = server.GuiHandler._send_head

    def head_then_cut(self, *a, **kw):
        real(self, *a, **kw)
        os.truncate(big, 3 * MIB)
    monkeypatch.setattr(server.GuiHandler, "_send_head", head_then_cut)
    c = _conn(port)
    t0 = time.monotonic()
    r = _get(c, st, "raw?path=cut.html")
    assert r.getheader("Content-Length") == str(size)
    with pytest.raises(http.client.IncompleteRead) as exc:
        r.read()
    assert len(exc.value.partial) == 3 * MIB and time.monotonic() - t0 < 20


@pytest.mark.skipif(not Path("/proc/self/status").is_file(), reason="reads the server's VmHWM from /proc")
def test_the_real_server_sends_a_large_plot_with_bounded_memory(tmp_path):
    """Through `mace_cli gui` (the real entry point): a 512 MiB HTML plot through api/raw raises the
    server's peak resident set by less than 64 MB."""
    root = tmp_path / "srv"
    size = 512 * MIB
    _sparse(root / "big.html", size, b"<html><body>plot")
    (root / "small.html").write_text("<html><body>plot</body></html>\n")
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "MACE_GUI_TOKEN", "MACE_GUI_PORT")}
    env.update(XDG_CONFIG_HOME=str(tmp_path / "xdg"), XDG_STATE_HOME=str(tmp_path / "state"),
               XDG_CACHE_HOME=str(tmp_path / "cache"), TMPDIR=str(tmp_path), MACE_GUI_NO_WARMUP="1",
               MACE_GUI_PRINT_TOKEN="1", PYTHONDONTWRITEBYTECODE="1")
    proc = subprocess.Popen([sys.executable, str(REPO_ROOT / "mace_cli"), "--no-banner", "gui", "--dir", str(root),
                             "--port", "0", "--token", TOKEN], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, env=env, start_new_session=True)
    try:
        m, lines = None, []
        for _ in range(40):
            line = proc.stdout.readline()
            lines.append(line)
            m = re.search(r"http://127\.0\.0\.1:(\d+)(/s/[A-Za-z0-9_-]+/)", line)
            if m or not line:
                break
        assert m, "".join(lines)
        threading.Thread(target=lambda: [None for _ in proc.stdout], daemon=True).start()
        port, prefix = int(m.group(1)), m.group(2)

        def hwm():
            with open(f"/proc/{proc.pid}/status") as fh:
                return next(int(x.split()[1]) * 1024 for x in fh if x.startswith("VmHWM:"))
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=300)
        c.request("GET", prefix + "api/raw?path=small.html", headers={"X-Mace-Token": TOKEN})   # loads the route
        assert c.getresponse().read().startswith(b"<html>")
        before = hwm()
        c.close()
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=300)
        c.request("GET", prefix + "api/raw?path=big.html", headers={"X-Mace-Token": TOKEN})
        r = c.getresponse()
        got = _drain(r)
        grew = hwm() - before
        assert (r.status, got) == (200, size)
        assert grew < 64 * MIB, f"the server's peak grew by {grew / MIB:.0f} MiB for a {size // MIB} MiB file"
    finally:
        proc.terminate()
        try:
            proc.wait(15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(5)
