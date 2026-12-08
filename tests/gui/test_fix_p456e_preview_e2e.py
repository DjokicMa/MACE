"""F456-65 (FIX-P456e): the Builder preview pane drew a preview answer whose request had been aborted while its body
was read, and threw "TypeError: Cannot read properties of null (reading 'map')" (``lazy/builder_preview.js`` ``draw``,
``pts.map``: no preview and no cell). The page's ``api`` (``app.js``) answers such a cut-off 200 with
``{error: res.statusText}`` ("OK"); the pane took it for an answer. Found with an error-stack hook on
``test_bld_swap_e2e::test_the_panel_keeps_the_periodicity_3d_2d_1d_0d[chromium]`` (dev-amd24, 2026-11-20; the
draw's argument was ``{"error": "OK"}``): a newer change aborts the request in flight, and on Chromium the abort can
land after the response's headers.

Here the race is made certain: the first preview answer's body stalls until its request is aborted, then a change
of the form sends a newer preview. Before the fix the stalled answer is drawn and the page logs the TypeError; after
it the answer is dropped as an aborted one, and the newer preview is drawn."""
import pytest

import guiharness as H
import p4util as U
from test_bld_swap_e2e import (ASP, DLG, browser, open_kind, page, pane, select, segment, served,  # noqa: F401
                               wait_fresh)

pytestmark = pytest.mark.gui

#: the first preview answer of the dialog stalls until its request is aborted (its headers have come)
STALL = r"""
window.__e1 = {stalled: false, aborted: false};
const of = window.fetch;
window.fetch = async function (u, init) {
  const res = await of.call(window, u, init);
  const body = init && typeof init.body === 'string' ? init.body : '';
  if (/builder\/run\/fragment\.remove/.test(String(u)) && body.includes('"preview":true') && !window.__e1.stalled) {
    window.__e1.stalled = true;
    const stream = new ReadableStream({ start(ctl) {
      init.signal.addEventListener('abort', () => { window.__e1.aborted = true; ctl.error(new DOMException('aborted', 'AbortError')); });
    } });
    return new Response(stream, { status: 200, statusText: 'OK', headers: res.headers });
  }
  return res;
};
"""


def test_an_answer_aborted_while_its_body_is_read_is_not_drawn(page, served):
    drv = page
    assert U.open_doc(drv, ASP) == "structure"
    drv.execute_script(STALL)
    select(drv, [13])
    open_kind(drv, "fragment.remove")
    H.wait(drv, "return window.__e1.stalled", 60)
    segment(drv, "fragment.remove", "remove.cap", 1)                  # a change: a newer preview aborts the first
    H.wait(drv, "return window.__e1.aborted", 30)
    wait_fresh(drv, "fragment.remove")
    assert "20 atoms" in drv.execute_script(f"return {DLG}.querySelector('.bld-readout').textContent",
                                            "builder-fragment.remove")       # aspirin's 21 less the H removed
    assert pane(drv, "fragment.remove")["drawn"] in ("atoms", "svg")
    U.no_errors(drv)
