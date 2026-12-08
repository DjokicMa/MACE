"""FIX-P456e3 (PB-T1's D4): a job candidate opened in the GUI shows its build record in the Build tab.

A candidate has no sidecar (BK66: its record is the job's, ``mace.builder.jobs.candidate_record``). The Build tab
appears only for a document whose meta holds a build record (``shell.js`` ``buildSubject``), and the document meta
of a file is ``server._file_meta``'s, which read the sidecar only: the route ``builder/record`` found the record, the
browser never asked for it. Served: the recipe folder of a hydrated copy of the example suite
(``examples/suite/builder/enumerate/toluene-groups``, PB-T1's committed job; the Explorer lists four folder levels,
``server.MAX_DEPTH``, so from the suite's root a candidate five levels down is not listed).

Sources (V2): the rows from ``mace.builder.record.display_rows`` on ``jobs.candidate_record`` read in this process;
the record from the job's own ``job.json`` and ``index.jsonl``.
"""
import pytest

import guiharness as H
import p4util as U

pytestmark = pytest.mark.gui
pytest.importorskip("ase")

RECIPE = "builder/enumerate/toluene-groups"
CANDIDATE = "groups/candidates/v7ad94c.extxyz"
TAB = ".bottom-pane.build"


@pytest.fixture(scope="module")
def served(tmp_path_factory):
    from mace import examples_suite as ES
    tmp = tmp_path_factory.mktemp("e3cand")
    root = ES.copy_suite(tmp / "suite", hydrated=True) / RECIPE
    proc, base, _ = H.start_server(root, tmp / "xdg", MACE_GUI_NO_WARMUP="1", MACE_GUI_MAX_WORKERS="2",
                                   MACE_CONFIG_DIR=str(tmp / "cfg"), MACE_SITE_CONFIG=str(tmp / "site.toml"))
    yield {"base": base, "root": root}
    proc.terminate()
    proc.wait(timeout=15)


def _want(served):
    from mace.builder import jobs, record
    rec = jobs.candidate_record(served["root"] / CANDIDATE)
    assert rec is not None
    return rec, [list(x) for x in record.display_rows(rec)]


def test_a_candidates_payload_carries_its_record(served):
    rec, _ = _want(served)
    st, _, data = U.req(served["base"], f"api/structure?path={CANDIDATE}")
    assert st == 200, (st, data)
    build = ((data.get("doc_meta") or {}).get("provenance") or {}).get("build")
    assert build == rec.to_dict(), (data.get("doc_meta"), rec.to_dict())


@pytest.fixture(params=["firefox", "chromium"])
def browser(request, served):
    pytest.importorskip("selenium.webdriver")
    if request.param == "chromium":
        import os
        import shutil
        if not ((os.environ.get("MACE_GUI_CHROMEDRIVER") or shutil.which("chromedriver"))
                and (os.environ.get("MACE_GUI_CHROME") or any(shutil.which(n) for n in H.CHROME_NAMES))):
            pytest.skip("[needs Chromium] no chromedriver or no Chromium-family browser found")
    drv = H.firefox() if request.param == "firefox" else H.chromium()
    try:
        H.load(drv, served["base"])
        yield drv
    finally:
        drv.quit()


def test_a_candidate_opens_with_its_rows_in_the_build_tab(served, browser):
    _, rows = _want(served)
    drv = browser
    U.open_doc(drv, CANDIDATE)
    drv.execute_script(f"if (!document.querySelector('{TAB}').classList.contains('active')) "
                       "document.querySelector('.bottom-tab[data-bottom=\"build\"]').click()")
    H.wait(drv, f"return document.querySelector('{TAB}').classList.contains('active')", 10)
    H.wait(drv, f"return document.querySelectorAll('{TAB} .bt-rows tr').length > 0 || "
                f"!!document.querySelector('{TAB} .bt-msg.err') || document.querySelector('{TAB}').classList.contains('pc-empty')",
           60)
    empty = drv.execute_script(f"const p = document.querySelector('{TAB}'); return p.classList.contains('pc-empty') && p.innerText")
    assert not empty, empty
    got = drv.execute_script(f"""return [...document.querySelectorAll('{TAB} .bt-rows tr')].map((tr) =>
        [tr.querySelector('th').textContent, tr.querySelector('td').textContent])""")
    short = [[k, f"{v[:12]}…" if k == "Parent" and len(v) > 13 else v] for k, v in rows]
    assert got == short, got                                     # Parent by its first 12 characters (U-063)
    whole = [v for k, v in rows if k == "Parent"]
    if whole:
        title = drv.execute_script(f"""const tr = [...document.querySelectorAll('{TAB} .bt-rows tr')].find((r) =>
            r.querySelector('th').textContent === 'Parent'); return tr.querySelector('td').firstChild.title""")
        assert title.startswith(whole[0] + ": "), title          # the whole fingerprint in its tooltip
    U.no_errors(drv)
