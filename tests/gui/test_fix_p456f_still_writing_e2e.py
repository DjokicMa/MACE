"""FIX-P456f part f2, row 3 in a browser (Firefox; Chromium with MACE_GUI_BROWSER=chromium): a DOSS.DAT cut at its
first spin's block beside a live run (tests/test_fix_p456f_still_writing.py has the measured source: a hand-run
properties paused 12.14 s after exactly half of DOSS.DAT) shows "The run is still writing this file … the view
refreshes …" with Retry, and the page reads it again on the live interval (runplot's 15 s, scaled here by
``window.__maceLiveScale``) until it reads whole; the reads stop when it opens, when another document is shown, and
when the run beside it ends (the file is then an error). Never two reads of it at once."""
import os
import time

import pytest

import guiharness as H
import p4util as U

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")

FE = H.REPO_ROOT / "tests" / "data" / "spin_fe" / "fe_doss.DOSS.DAT"
OUT_HEAD = (" *******************************************************************************\n"
            " *                               CRYSTAL23                                     *\n"
            " DOSS - DENSITY OF STATES\n")
END = " EEEEEEEEEE TERMINATION  DATE 20 11 2026 TIME 10:00:00.0\n"   # CRYSTAL's banner (livefile.TERMINAL_MARKERS)
SCALE = 0.02          # 15 s x 0.02 = 0.3 s between reads
NOTE = "return (document.querySelector('#plot-host .pv-note') || {textContent: ''}).textContent"
READS = """return performance.getEntriesByType('resource').filter((r) => r.name.includes('/api/dos?')
  && r.name.includes(encodeURIComponent(arguments[0]))).map((r) => [r.startTime, r.responseEnd])"""


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("still_writing")
    root = H.examples_copy(tmp)
    a = U.start_app(tmp, root=root)
    try:
        yield a
    finally:
        U.stop_app(a)


def _half(source):
    data = source.read_bytes()
    return data[:data.index(b"\n&") + 1]          # the first spin's block, up to (not with) its "&" line


def _write(root, name, data, out=None):
    now = time.time()
    (root / name).write_bytes(data)
    os.utime(root / name, (now - 60, now - 60))              # past the 10/30 s window: only the live run counts
    if out is not None:
        (root / (name.split(".")[0] + ".out")).write_text(out)


def _open(drv, rel):
    drv.execute_async_script("const d = arguments[0]; window.MACE.loadFiles().then(() => d(true))")
    H.wait(drv, "return !!window.MACE.fileByPath(arguments[0])", 15, rel)
    drv.execute_script(f"window.__maceLiveScale = {SCALE}; performance.clearResourceTimings(); performance.setResourceTimingBufferSize(100000)")
    U.open_doc(drv, rel, wait_atoms=False)


def _reads(drv, rel):
    return drv.execute_script(READS, rel)


def _more(drv, rel, seconds=3.0):
    """Whether another read of rel ends within `seconds` (a refresh is 15 s x SCALE plus the server's 2 s retry)."""
    n = len(_reads(drv, rel))
    return bool(H._poll(lambda: len(_reads(drv, rel)) > n, seconds))


def test_a_live_runs_half_file_is_read_again_until_it_opens(app):
    drv, root = app[0], app[2]
    U.reset(drv)
    _write(root, "sw1.DOSS.DAT", _half(FE), OUT_HEAD)
    _open(drv, "sw1.DOSS.DAT")
    H.wait(drv, NOTE + ".startsWith('The run is still writing this file')", 30)
    note = drv.execute_script(NOTE)
    assert "the view refreshes when the run has written it" in note and "Retry" in note, note
    # the first and at least two refreshes (each read waits the server's 2 s retry)
    reads = H._poll(lambda: (lambda r: r if len(r) >= 3 else None)(_reads(drv, "sw1.DOSS.DAT")), 20)
    assert reads and len(reads) >= 3, _reads(drv, "sw1.DOSS.DAT")
    assert all(b[0] >= a[1] - 1 for a, b in zip(reads, reads[1:])), reads   # one read at a time
    # the run writes the second half: the next read draws it, and the reads stop
    _write(root, "sw1.DOSS.DAT", FE.read_bytes())
    H.wait(drv, "const v = window.__mace.plotView, s = v && v.state(); return s && s.drawn && v.el().dataset.drawn === 'sw1.DOSS.DAT'", 30)
    assert not _more(drv, "sw1.DOSS.DAT")
    U.no_errors(drv)


def test_the_reads_stop_when_another_document_is_shown_or_the_run_ends(app):
    drv, root = app[0], app[2]
    U.reset(drv)
    _write(root, "sw2.DOSS.DAT", _half(FE), OUT_HEAD)
    _open(drv, "sw2.DOSS.DAT")
    H.wait(drv, NOTE + ".startsWith('The run is still writing this file')", 30)
    U.open_doc(drv, "structures/MgO.cif")
    _more(drv, "sw2.DOSS.DAT")              # a read already on its way (the server's 2 s retry) ends
    assert not _more(drv, "sw2.DOSS.DAT"), "a document no longer shown is still read"
    # back to it, then the run ends without the second half: the file is an error, and nothing reads it again
    _open(drv, "sw2.DOSS.DAT")
    H.wait(drv, NOTE + ".startsWith('The run is still writing this file')", 30)
    (root / "sw2.out").write_text(OUT_HEAD + END)
    H.wait(drv, NOTE + ".includes('is truncated')", 30)
    assert not _more(drv, "sw2.DOSS.DAT")
    reads = _reads(drv, "sw2.DOSS.DAT")
    assert all(b[0] >= a[1] - 1 for a, b in zip(reads, reads[1:])), reads
    U.no_errors(drv)
