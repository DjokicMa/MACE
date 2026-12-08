"""FIX-P456f part f2, row 3 (ruled 2026-11-20: "a fixed number is passed by a bigger system, and a hand-run
``properties`` is a real user route"): a BAND.DAT or DOSS.DAT that cannot be read
while the run beside it is live (the same folder's .out has no end marker and changed within files.liveMinutes:
the GUI's own ``_out_live`` rule) is "still being written", also after the 10 s (30 s on a network file system)
window; beside a finished or failed run, or with no .out beside it, it is an error at once, as before.

Source of the case (a real run, measured): CRYSTAL 23 ``properties`` run by hand in its folder on an HPCC
dev node (dev-intel18), write calls timed with strace, for the corpus case
``test/DOSS/1LiFSI-1DEC-conf1_…_doss`` and its BAND twin (spin-polarized, 290 bands): DOSS.DAT was written in
two halves with a 12.14 s pause after exactly half the bytes (326,813 of 653,497: the first spin's block, up
to its ``&`` line), BAND.DAT with a 2.35 s pause after exactly half (3,800,951 of 7,601,532). So a file cut at
its first spin's ``&`` is what a GUI read sees during that pause. The committed case is
``tests/data/spin_fe/fe_doss.DOSS.DAT`` cut the same way (before its first ``&`` line, read from the file);
the corpus file itself, when present, is copied and cut at 326,813 bytes.

Through the server's real request handler on a loopback socket (``/api/dos``)."""
import http.client
import json
import os
import threading
import time
from pathlib import Path

import pytest

from conftest import REPO_ROOT

TOKEN = "still-writing-test-token-01"
FE = REPO_ROOT / "tests" / "data" / "spin_fe" / "fe_doss.DOSS.DAT"
CORPUS = (REPO_ROOT / "test" / "DOSS" / "1LiFSI-1DEC-conf1_MOLECULE_OPT_symm_HSESOL3C_SOLDEF2MSVP_opt_HSESOL3C_optimized_"
          "CRYSTAL_SP_symm_HSESOL3C_SOLDEF2MSVP_doss.DOSS.DAT")
OUT_HEAD = (" *******************************************************************************\n"
            " *                               CRYSTAL23                                     *\n"
            " DOSS - DENSITY OF STATES\n")
END = " EEEEEEEEEE TERMINATION  DATE 20 11 2026 TIME 10:00:00.0\n"   # CRYSTAL's banner (livefile.TERMINAL_MARKERS)


@pytest.fixture
def served(tmp_path, monkeypatch):
    for k in ("MACE_GUI_HISTORY_DIR", "MACE_GUI_TEST_HOOKS"):
        monkeypatch.delenv(k, raising=False)
    for k, sub in (("XDG_CONFIG_HOME", "xdg"), ("XDG_STATE_HOME", "state"), ("XDG_CACHE_HOME", "cache")):
        monkeypatch.setenv(k, str(tmp_path / sub))
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    from mace.gui import server
    root = tmp_path / "root"
    root.mkdir()
    st = server.GuiState(root, TOKEN)
    handler = type("StillWritingHandler", (server.GuiHandler,), {"state": st, "verbose": False})
    httpd = server.GuiHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        yield st, httpd.server_address[1]
    finally:
        httpd.shutdown()
        httpd.server_close()
        st.close()


def _half(source: Path, cut: int = None) -> bytes:
    data = source.read_bytes()
    if cut is None:
        cut = data.index(b"\n&") + 1          # the first spin's block, up to (not with) its "&" line
    return data[:cut]


def _case(st, half: bytes, out: str = None, out_age_s: float = 0.0, dat_age_s: float = 60.0) -> str:
    """job.DOSS.DAT (the half), older than the 10/30 s window; job.out beside it with the given text and age."""
    now = time.time()
    dat = st.root / "job.DOSS.DAT"
    dat.write_bytes(half)
    os.utime(dat, (now - dat_age_s, now - dat_age_s))
    if out is not None:
        o = st.root / "job.out"
        o.write_text(out)
        os.utime(o, (now - out_age_s, now - out_age_s))
    return "job.DOSS.DAT"


def _dos(port, st, rel):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
    t0 = time.monotonic()
    c.request("GET", st.prefix + "api/dos?path=" + rel, headers={"X-Mace-Token": TOKEN})
    r = c.getresponse()
    return r.status, json.loads(r.read()), time.monotonic() - t0


def _sources():
    out = [pytest.param(FE, None, id="fe")]
    out.append(pytest.param(CORPUS, 326813, id="corpus", marks=pytest.mark.skipif(
        not CORPUS.is_file(), reason="test/ corpus not present (gitignored)")))
    return out


@pytest.mark.parametrize("source,cut", _sources())
def test_a_half_written_dos_beside_a_live_run_is_still_being_written(served, source, cut):
    st, port = served
    rel = _case(st, _half(source, cut), out=OUT_HEAD)
    s, body, _ = _dos(port, st, rel)
    assert s == 409 and body.get("still_writing") and body.get("run_live") is True, (s, body)
    assert body["error"].startswith("The run is still writing this file") and "the view refreshes" in body["error"], body


@pytest.mark.parametrize("out,out_age_s", [(OUT_HEAD + END, 0.0), (OUT_HEAD, 3600.0), (None, 0.0)],
                         ids=["finished-run", "run-older-than-live-minutes", "no-out"])
def test_beside_a_finished_or_old_run_or_alone_it_is_an_error_at_once(served, out, out_age_s):
    """Guards: a broken file is never shown as "still being written" for ever (as before this change)."""
    st, port = served
    rel = _case(st, _half(FE), out=out, out_age_s=out_age_s)
    s, body, took = _dos(port, st, rel)
    assert s == 400 and not body.get("still_writing"), (s, body)
    assert took < 1.5, f"waited {took:.1f} s (the retry is for a file that is still changing)"


def test_the_whole_file_beside_a_live_run_opens(served):
    """Guard: a live run's file that reads whole is shown at once."""
    st, port = served
    rel = _case(st, FE.read_bytes(), out=OUT_HEAD)
    s, body, _ = _dos(port, st, rel)
    assert s == 200, (s, body)


def test_crystals_own_name_reads_any_live_run_of_the_folder_and_a_jobs_file_only_its_own(served):
    """A properties run by hand writes DOSS.DAT (CRYSTAL's name) beside an output of any name; a job's
    <job>.DOSS.DAT belongs to <job>.out only: another job's live run in the folder does not count."""
    st, port = served
    now = time.time()
    half = _half(FE)
    (st.root / "DOSS.DAT").write_bytes(half)
    os.utime(st.root / "DOSS.DAT", (now - 60, now - 60))
    (st.root / "props_by_hand.out").write_text(OUT_HEAD)
    s, body, _ = _dos(port, st, "DOSS.DAT")
    assert s == 409 and body.get("run_live") is True, (s, body)
    (st.root / "other.DOSS.DAT").write_bytes(half)
    os.utime(st.root / "other.DOSS.DAT", (now - 60, now - 60))
    s, body, took = _dos(port, st, "other.DOSS.DAT")
    assert s == 400 and took < 1.5, (s, body, took)
