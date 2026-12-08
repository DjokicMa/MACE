"""The page's one request helper (``api`` in mace/gui/static/app.js) never hands a 2xx answer it could not
read to its caller as data (FIX-P456f part f2; e1's finding, ``FIX-P456e.handoff.md``: an aborted preview's
cut-off body became ``{error: "OK"}`` with status 200, and the Builder drew it). In a browser (Firefox;
Chromium with MACE_GUI_BROWSER=chromium), on the real server:

- a 200 whose body is not JSON (``api/raw`` of an SVG, read without ``blob``): the call fails with the
  status, never resolves to ``{error: "OK"}``;
- a 200 whose body ends with a network error (a connection cut while the body came): the same;
- a 200 whose body read was aborted (the caller's AbortController): the call fails as an AbortError, so the
  callers that drop aborted answers (``builder_util.js``, ``builder_preview.js``) drop it."""
import pytest

import guiharness as H
import p4util as U

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")

SVG = '<svg xmlns="http://www.w3.org/2000/svg" width="4" height="4"></svg>\n'
# calls window.MACE.api(path) and returns what the caller gets: the data, or the error's name, status and
# message; with arguments[1], the answer's body is replaced by a stream that fails that way (the headers are real)
CALL = """const [path, failWith, done] = [arguments[0], arguments[1], arguments[arguments.length - 1]];
const real = window.fetch, ctl = new AbortController();
if (failWith) window.fetch = async (...a) => {
  const r = await real(...a);
  // 'network': the body fails at once; 'abort': the body waits until the caller aborts (as fetch's own body does)
  const body = new ReadableStream({ start(c) {
    if (failWith === 'network') c.error(new TypeError('NetworkError when attempting to fetch resource.'));
    else ctl.signal.addEventListener('abort', () => c.error(new DOMException('The operation was aborted.', 'AbortError')));
  } });
  if (failWith === 'abort') setTimeout(() => ctl.abort(), 50);
  return new Response(body, { status: r.status, statusText: r.statusText, headers: r.headers });
};
window.MACE.api(path, failWith === 'abort' ? { signal: ctl.signal } : {})
  .then((data) => done({ data }), (e) => done({ name: e.name, status: e.status === undefined ? null : e.status,
                                                 message: String(e.message) }))
  .finally(() => { window.fetch = real; });"""


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("api_body")
    root = tmp / "root"
    root.mkdir()
    (root / "dot.svg").write_text(SVG)
    a = U.start_app(tmp, root=root)
    try:
        H.wait(a[0], "return !!window.MACE.fileByPath('dot.svg')", 30)
        yield a
    finally:
        U.stop_app(a)


def _call(drv, path, fail=None):
    drv.set_script_timeout(30)
    return drv.execute_async_script(CALL, path, fail)


def test_a_200_that_is_not_json_is_an_error_not_data(app):
    drv = app[0]
    got = _call(drv, "raw?path=dot.svg")
    assert "data" not in got, got
    assert got["status"] == 200 and got["name"] == "Error" and got["message"], got
    # a readable answer is unchanged
    ok = _call(drv, "fileinfo?path=dot.svg")
    assert isinstance(ok.get("data"), dict) and "error" not in ok["data"], ok


def test_a_200_body_cut_off_is_an_error_not_data(app):
    got = _call(app[0], "fileinfo?path=dot.svg", "network")
    assert "data" not in got and got["status"] == 200 and got["name"] == "Error", got


def test_a_200_body_read_that_was_aborted_is_an_abort(app):
    got = _call(app[0], "fileinfo?path=dot.svg", "abort")
    assert "data" not in got and got["name"] == "AbortError", got
    assert not H.errors(app[0])
