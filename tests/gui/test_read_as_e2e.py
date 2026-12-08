"""Read this file as... (PB-SYM b2, case 21) through the real ``mace gui`` child process: first the routes
without a browser (GET /api/read-as, /api/structure with ``cif_setting``, an edit session opened in a
reading and the editor op ``read_as``, GUI Setup's deck from such a document and from the Setup row), then
the open error's Read as... button, the dialog's group and the Inspector in Firefox and, when a chromedriver
is found, in Chromium.

Sources of the expected values (V2): S1 (No. 62: 4 + 4 + 4 + 8 = 20 atoms of the four P b n m records);
the probe deck R-B of PB-SYM step 0 (5.4405 7.6436 5.3812, the records as (y, z, x); CRYSTAL23 built the
CIF's 20 atoms from it); the texts from their modules (mace.gui.structures READ_AS_*, mace.utils.read_as)."""
import os
import shutil

import pytest

import guiharness as H
import p4util as U

np = pytest.importorskip("numpy")
pytest.importorskip("ase")
pytest.importorskip("spglib")

pytestmark = pytest.mark.gui

DATA = H.REPO_ROOT / "tests" / "data" / "sym_settings"
PBNM_CELL = [5.3812, 5.4405, 7.6436]          # the file's own cell (a CIF's lengths, read as given)
RB_CELL = "5.44050000 7.64360000 5.38120000"     # R-B's deck line
DLG = "document.querySelector('dialog.builder-dialog[data-builder=\"transform\"][open]')"
NOSYM = "structures/pbnm_nosymbol.cif"


@pytest.fixture(scope="module")
def served(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("readas")
    root, xdg = H.examples_copy(tmp), tmp / "xdg"
    for name in ("pbnm_nosymbol.cif", "pbnm_ops.cif"):
        shutil.copy(DATA / name, root / "structures" / name)
    proc, base, _ = H.start_server(root, xdg, MACE_GUI_NO_WARMUP="1", MACE_GUI_MAX_WORKERS="2",
                                   MACE_SITE_CONFIG=str(tmp / "site.toml"))
    yield {"base": base, "root": root, "tmp": tmp}
    proc.terminate()
    proc.wait(timeout=15)


def fingerprint(d):
    return sorted((int(z), tuple(np.round(np.mod(f, 1.0), 4) % 1.0)) for z, f in zip(d["numbers"], d["frac"]))


# ---------------------------------------------------------------- the routes (no browser)
def test_the_rows_the_reading_and_the_op(served):
    from mace.gui import structures as S
    base = served["base"]
    st, _, rows = U.req(base, "api/read-as?path=" + NOSYM)
    assert st == 200 and rows["reason"] is None, rows
    assert [r["value"] for r in rows["rows"] if r["fits"]] == ["cab", "a-cb"], rows
    st, _, ops = U.req(base, "api/read-as?path=structures/pbnm_ops.cif")
    assert st == 200 and ops["reason"] == S.READ_AS_OPERATORS and ops["rows"] == []
    st, _, cab = U.req(base, "api/structure?path=" + NOSYM + "&cif_setting=cab")
    assert st == 200 and len(cab["numbers"]) == 20 and cab["source"]["read_as"]["value"] == "cab"
    st, _, s = U.post(base, "api/edit/open", {"path": NOSYM, "cif_setting": "cab"})
    assert st == 200 and len(s["numbers"]) == 20 and s["read_as"]["name"] == "P b n m", s.get("read_as")
    assert fingerprint(s) == fingerprint(cab)
    st, _, r = U.req(base, f"api/read-as?path={NOSYM}&session={s['session']}")
    assert [x["value"] for x in r["rows"] if x["now"]] == ["cab"], r
    st, _, e = U.post(base, "api/edit/op", {"session": s["session"], "base_rev": s["rev"], "op": "read_as",
                                            "args": {"setting": "a-cb"}, "label": "Read as P n a m"})
    assert st == 200 and e["history"][-1]["label"] == "Read as P n a m" and len(e["history"]) == 2, e.get("history")
    assert len(e["numbers"]) == 20 and fingerprint(e) != fingerprint(cab) and e["read_as"]["value"] == "a-cb"
    st, _, u = U.post(base, "api/edit/op", {"session": s["session"], "base_rev": e["rev"], "op": "undo", "args": {}})
    assert st == 200 and fingerprint(u) == fingerprint(cab) and u["read_as"]["value"] == "cab"
    st, _, d = U.post(base, "api/edit/op", {"session": s["session"], "base_rev": u["rev"], "op": "delete",
                                            "args": {"indices": [0]}})
    assert st == 200
    st, _, r = U.req(base, f"api/read-as?path={NOSYM}&session={s['session']}")
    assert r["reason"] == S.READ_AS_EDITED and r["rows"] == []
    st, _, bad = U.post(base, "api/edit/op", {"session": s["session"], "base_rev": d["rev"], "op": "read_as",
                                              "args": {"setting": "cab"}})
    assert st >= 400 and S.READ_AS_EDITED in str(bad)


def setup_deck(base, source, answers=None):
    st, _, r = U.post(base, "api/setup/run", {"source": source, "calc_type": "SP", "preview": True, "wait": 300,
                                              **({"answers": answers} if answers else {})}, timeout=400)
    assert st == 200, r
    assert r.get("deck"), r.get("refused") or r.get("error") or (r.get("log") or "")[-2000:]
    return r


def test_setup_writes_the_r_b_deck_from_the_document_and_from_its_row(served):
    """GUI Setup: from a document read as P b n m (its session) and from the file with the row "Setting the
    CIF's coordinates are in" = cab: decks in No. 62 with R-B's cell line, 20 atoms in the cell."""
    base = served["base"]
    st, _, s = U.post(base, "api/edit/open", {"path": NOSYM, "cif_setting": "cab"})
    assert st == 200
    for source, answers in (({"session": s["session"], "rev": s["rev"]}, None), ({"path": NOSYM}, {"cif_setting": "cab"})):
        r = setup_deck(base, source, answers)
        lines = r["deck"].splitlines()
        assert lines[3].strip() == "62" and lines[4].strip() == RB_CELL, (source, lines[:8])


# ---------------------------------------------------------------- the browser
def _chromium_or_skip():
    driver = os.environ.get("MACE_GUI_CHROMEDRIVER") or shutil.which("chromedriver")
    binary = os.environ.get("MACE_GUI_CHROME") or next((shutil.which(n) for n in H.CHROME_NAMES if shutil.which(n)),
                                                      None)
    if not (driver and binary):
        pytest.skip("[needs Chromium] no chromedriver or no Chromium-family browser found "
                    "(set MACE_GUI_CHROMEDRIVER and MACE_GUI_CHROME)")
    return H.chromium()


@pytest.fixture(scope="module", params=["firefox", "chromium"])
def browser(request, served):
    pytest.importorskip("selenium.webdriver")
    drv = H.firefox() if request.param == "firefox" else _chromium_or_skip()
    try:
        H.load(drv, served["base"])
        yield drv
    finally:
        drv.quit()


@pytest.fixture
def page(browser):
    drv = browser
    drv.execute_script("window.__mace.closeAll && window.__mace.closeAll()")
    drv.execute_script("document.querySelectorAll('#toasts .toast2').forEach((t) => t.remove())")
    U.reset(drv)
    yield drv
    drv.execute_script(f"const d = {DLG}; if (d) d.querySelector('[data-act=cancel]').click()")
    drv.execute_script("document.querySelectorAll('dialog.readas-dialog').forEach((d) => d.close())")


def js(drv, src, *a):
    return drv.execute_script(src, *a)


def inspector_sym(drv, has=None):
    """The Inspector's symmetry text; with ``has``, once it holds that text: the section is drawn from the file's
    reading first and again when the edit session answers (with the read-as row), a few hundred ms apart."""
    H.wait(drv, "const e = document.querySelector('#inspector .ins-sym'); return !!e && (!arguments[0] || e.textContent.includes(arguments[0]))", 20, has)
    return js(drv, "return document.querySelector('#inspector .ins-sym').textContent")


def shot(drv, name):
    U.shot(drv, f"{name}_{drv.name}")


def open_from_the_refusal(drv, value="cab"):
    js(drv, "window.__mace.open(arguments[0])", NOSYM)
    H.wait(drv, "return [...document.querySelectorAll('#toasts .toast2 .acts button')]"
                ".some((b) => b.textContent === 'Read as…')", 30)
    shot(drv, "readas_refused_open")
    js(drv, "[...document.querySelectorAll('#toasts .toast2 .acts button')].find((b) => b.textContent === 'Read as…').click()")
    H.wait(drv, "return !!document.querySelector('dialog.readas-dialog[open] select')", 30)
    opts = js(drv, "return [...document.querySelectorAll('dialog.readas-dialog option')].map((o) => o.textContent)")
    shot(drv, "readas_chooser")
    js(drv, "const d = document.querySelector('dialog.readas-dialog'); d.querySelector('select').value = arguments[0];"
            "d.querySelector('[data-act=read]').click()", value)
    H.wait(drv, "const e = window.__mace.editor && window.__mace.editor.doc(); return !!e && e.structure.numbers.length === 20", 30)
    return opts


def test_a_refused_open_offers_read_as_and_opens_the_choice(page):
    opts = open_from_the_refusal(page)
    assert opts[:2] == ["P b n m (cab)", "P n a m (a-cb)"], opts
    text = inspector_sym(page, "(read as, chosen)")
    assert "P b n m (read as, chosen)" in text, text
    shot(page, "readas_inspector")
    U.no_errors(page)


def test_the_dialog_group_reads_another_setting_in_one_undo_step(page):
    open_from_the_refusal(page)
    js(page, "window.__mace.run('build.transform')")
    H.wait(page, f"return !!{DLG} && !{DLG}.querySelector('select.tr-readas-setting').disabled", 30)
    rows = js(page, f"return [...{DLG}.querySelectorAll('select.tr-readas-setting option')].map((o) => o.textContent)")
    assert "P b n m (cab) (as read now)" in rows, rows
    note = js(page, f"return {DLG}.querySelector('.tr-readas-note').textContent")
    assert note.startswith("Use this when the file does not say which setting"), note
    shot(page, "readas_dialog_enabled")
    first = js(page, "return window.__mace.editor.doc().structure.frac.map((f) => f.map((v) => v.toFixed(4)).join(' ')).sort()")
    js(page, f"const s = {DLG}.querySelector('select.tr-readas-setting'); s.value = 'a-cb'; {DLG}.querySelector('.tr-readas-go').click()")
    U.wait_idle(page, 60)
    st = U.ed_state(page)
    assert st["n"] == 20 and st["rows"][-1] == "Read as P n a m", st
    other = js(page, "return window.__mace.editor.doc().structure.frac.map((f) => f.map((v) => v.toFixed(4)).join(' ')).sort()")
    assert other != first
    js(page, "document.activeElement.blur(); window.__mace.run('edit.undo')")
    U.wait_idle(page, 30)
    again = js(page, "return window.__mace.editor.doc().structure.frac.map((f) => f.map((v) => v.toFixed(4)).join(' ')).sort()")
    assert again == first
    U.no_errors(page)


def test_the_group_is_disabled_with_its_reason(page):
    from mace.gui import structures as S
    U.open_doc(page, "structures/pbnm_ops.cif")
    H.wait(page, "const e = window.__mace.editor && window.__mace.editor.doc(); return !!e", 20)
    js(page, "window.__mace.run('build.transform')")
    H.wait(page, f"return !!{DLG} && {DLG}.querySelector('.tr-readas-note').textContent.length > 0 "
                 f"&& !{DLG}.querySelector('.tr-readas-note').textContent.startsWith('Use this')", 30)
    assert js(page, f"return {DLG}.querySelector('.tr-readas-note').textContent") == S.READ_AS_OPERATORS
    assert js(page, f"return {DLG}.querySelector('select.tr-readas-setting').disabled")
    shot(page, "readas_dialog_disabled")
    U.no_errors(page)
