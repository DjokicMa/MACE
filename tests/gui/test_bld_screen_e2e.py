"""The Screen panel (js/lazy/builder_screen.js; BUILDER BK109 "group:screen", §15.10, BK67-BK73): every kind of
Build › Screen opens it, loaded when it is first opened (not at boot, BK87); a screen run's table with the model
line and the key registry's units, sorted within the run; Rank… on the shown index; a run of two methods refused
with BK68's text; Send to Workflow writing the funnel folder (byte-equal to the kind run in-process) and opening
New Workflow on its CIFs; ``open(H, kind, {job})`` prefilling the input; the narrow layout; the BK88 budgets.
Checked through the real `mace gui` child process in Firefox and Chromium.

Sources of the expected values (V2):
- the fake MLIP pre-screen run and its numbers are tests/test_bld_funnel.py's (``ENERGY``, ``DV``, ``FMAX``; the
  candidates through the real job protocol); the expected orders are the test's own sorts of those numbers;
- a number as the Properties tab shows it: six significant digits (``mace.properties.display.format_value``);
- the column labels: ``mace.properties.display``'s labels and ``mace.utils.property_keys``' units;
- the folder: ``mace.builder.funnel.to_workflow`` run in this process on a copy of the same files;
- the budget constant (20 × 1024 bytes gzip -9) is read from tests/gui/test_builder_entry_e2e.py.
"""
import gzip
import json
import os
import shutil
from pathlib import Path

import pytest

import guiharness as H
import p4util as U

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")

import test_bld_funnel as F  # noqa: E402  (tests/ is on sys.path: the fake screen run and the test's numbers)

GUI_DIR = Path(__file__).resolve().parent
STATIC = H.REPO_ROOT / "mace" / "gui" / "static"
DLG = "document.getElementById(arguments[0])"
MIXED = "energies from different methods are never compared: rank one method at a time"
# the page's run requests wait until RELEASE_RUN (other requests go on): the order in which the full suite met the
# two-methods case under load (F2-ONCE, fu1 at 225fe9bc5): the input view's own two-methods line drew before the refusal
HOLD_RUN = ("window.__runHeld = []; const f0 = window.__runFetch0 = window.fetch;"
            "window.fetch = (...a) => String(a[0]).includes('builder/run/')"
            " ? new Promise((ok, no) => window.__runHeld.push(() => f0(...a).then(ok, no))) : f0(...a)")
RELEASE_RUN = ("if (window.__runFetch0) { window.fetch = window.__runFetch0; delete window.__runFetch0;"
               " (window.__runHeld || []).splice(0).forEach((go) => go()); }")
CLEAR = "Object.keys(localStorage).filter((k) => k.startsWith('mace.gui.builder.')).forEach((k) => localStorage.removeItem(k))"


def _extra():
    return dict(MACE_GUI_TEST_HOOKS="1", MACE_GUI_NO_WARMUP="1", MACE_GUI_MAX_WORKERS="2")


@pytest.fixture(scope="module")
def served(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("bldscr")
    root, xdg = H.examples_copy(tmp), tmp / "xdg"
    job = F.make_job(root, 3, "job3")
    mlip = F.fake_mlip(job)
    two = F.make_job(root, 3, "two")
    mixed = F.fake_mlip(two, fingerprints={1: "another-model", 4: "another-model"})
    ref = tmp / "ref"                           # the same files, for the kind run in this process
    shutil.copytree(job, ref / "job3")
    proc, base, _ = H.start_server(root, xdg, **_extra())
    st, _, manifest = U.req(base, "api/builder/manifest")
    assert st == 200, manifest
    rel = lambda p: p.relative_to(root).as_posix()   # noqa: E731
    yield {"base": base, "root": root, "manifest": manifest, "job": job, "mlip": rel(mlip), "mixed": rel(mixed),
           "ref": ref, "mlip_path": mlip}
    proc.terminate()
    proc.wait(timeout=15)


def _chromium_or_skip():
    driver = os.environ.get("MACE_GUI_CHROMEDRIVER") or shutil.which("chromedriver")
    binary = os.environ.get("MACE_GUI_CHROME") or next((shutil.which(n) for n in H.CHROME_NAMES if shutil.which(n)), None)
    if not (driver and binary):
        pytest.skip("[needs Chromium] no chromedriver or no Chromium-family browser found "
                    "(set MACE_GUI_CHROMEDRIVER and MACE_GUI_CHROME)")
    return H.chromium()


@pytest.fixture(scope="module", params=["firefox", "chromium"])
def browser(request, served):
    drv = H.firefox() if request.param == "firefox" else _chromium_or_skip()
    drv.__name = request.param
    try:
        H.load(drv, served["base"])
        yield drv
    finally:
        drv.quit()


@pytest.fixture
def page(browser, served):
    drv = browser
    drv.execute_script(CLEAR)
    drv.execute_script("document.querySelectorAll('dialog[open]').forEach((d) => d.close())")
    U.reset(drv)
    H.wait(drv, "return window.__mace.commands.some((c) => c.id === 'build.screen.mlip')", 60)
    return drv


def entry(served, kid):
    return next(k for k in served["manifest"]["kinds"] if k["id"] == kid)


def opened(drv, kid, timeout=30):
    return H.wait(drv, f"const d = {DLG}; return !!(d && d.open && d.dataset.panel === 'builder_screen' && d.querySelector('.sf-field'))", timeout,
                  f"builder-{kid}")


def js(drv, kid, body, *args):
    return drv.execute_script(f"const d = {DLG}; {body}", f"builder-{kid}", *args)


def set_field(drv, kid, key, value):
    js(drv, kid, """const i = d.querySelector(`.sf-field[data-key="${arguments[1]}"] input`);
        i.value = arguments[2]; i.dispatchEvent(new Event('input', {bubbles: true})); i.dispatchEvent(new Event('change', {bubbles: true}));""",
       key, str(value))


def view_rows(drv, kid):
    return js(drv, kid, "return [...d.querySelectorAll('.bsc-table tbody tr')].map((r) => [...r.cells].map((c) => c.textContent.trim()))")


def wait_view(drv, kid, rel, timeout=60):
    H.wait(drv, f"const d = {DLG}; return d && d.dataset.view === arguments[1] && d.querySelectorAll('.bsc-table tbody tr').length > 0",
           timeout, f"builder-{kid}", rel)


def fmt(v):
    return "–" if v is None else f"{v:.6g}"


def tokens_by(served, key):
    lines = {x["i"]: x for x in F._lines(served["job"] / "index.jsonl")}
    return [lines[k]["token"] for k in F.expected_order(3, key)]


def test_screen_kinds_open_the_panel_loaded_on_first_use(page, served):
    drv = page
    names = drv.execute_script("return performance.getEntriesByType('resource').map((r) => r.name)")
    assert not any("builder_screen" in n for n in names), "loaded at boot"
    t = H.now_ms(drv)
    drv.execute_script("window.__mace.run('build.screen.mlip')")
    opened(drv, "screen.mlip")
    assert H.requests_since(drv, t, "lazy/builder_screen.js") and H.requests_since(drv, t, "css/builder_screen.css")
    keys = js(drv, "screen.mlip", "return [...d.querySelectorAll('.sf-field[data-key]')].map((r) => r.dataset.key)")
    assert keys[:3] == ["screen.job", "screen.model", "screen.step"], keys
    assert js(drv, "screen.mlip", "return d.querySelector('[data-act=run]').disabled") is True    # the job is required
    U.shot(drv, f"screen_mlip_empty_{drv.__name}")
    for kid in ("screen.dedupe", "screen.rank", "funnel.to_workflow"):
        drv.execute_script("window.__mace.run(arguments[0])", f"build.{kid}")
        opened(drv, kid)
        U.shot(drv, f"{kid.replace('.', '_')}_empty_{drv.__name}")
    assert js(drv, "funnel.to_workflow", "return d.querySelector('.bld-go-label').textContent") == "Send to Workflow"
    U.no_errors(drv)


def test_the_table_rank_and_sort_within_the_run(page, served):
    from mace.properties import display
    from mace.utils import property_keys
    drv = page
    drv.execute_script("window.__mace.run('build.screen.mlip')")
    opened(drv, "screen.mlip")
    set_field(drv, "screen.mlip", "screen.job", served["mlip"])
    wait_view(drv, "screen.mlip", served["mlip"])
    model = js(drv, "screen.mlip", "return d.querySelector('.bsc-model').textContent")
    assert model == f"Model: {F.STUB_LABEL} · tier 1 · {F.STUB_REF}"
    heads = js(drv, "screen.mlip", "return [...d.querySelectorAll('.bsc-table thead th')].map((t) => t.innerHTML.replace(/<\\/?button[^>]*>/g, ''))")
    for key in ("mlip_energy_per_atom", "mlip_volume_change", "mlip_max_force"):
        d, unit = display.describe(key), property_keys.key(key).unit
        assert d["unit"] == unit
        want = d["label"] if d["label"].endswith(f"({unit})") else f"{d['label']} ({unit})"
        assert want in heads, (want, heads)
    # the input's rows by rank, with the Properties tab's numbers
    rows = view_rows(drv, "screen.mlip")
    lines = {x["token"]: x for x in F._lines(served["mlip_path"])}
    assert [r[1] for r in rows] == tokens_by(served, "mlip_energy_per_atom")
    for r in rows:
        x = lines[r[1]]
        assert r[3:6] == [fmt(x["mlip_energy_per_atom"]), fmt(x["mlip_volume_change"]), fmt(x["mlip_max_force"])], r
    U.shot(drv, f"screen_mlip_table_{drv.__name}")
    # Rank… opens Rank Screened Candidates on the shown index
    js(drv, "screen.mlip", "d.querySelector('[data-view=rank]').click()")
    opened(drv, "screen.rank")
    assert js(drv, "screen.rank", "return d.querySelector('.sf-field[data-key=\"rank.screen\"] input').value") == served["mlip"]
    set_field(drv, "screen.rank", "rank.top_k", 3)
    js(drv, "screen.rank", "d.querySelector('[data-act=run]').click()")
    H.wait(drv, f"const d = {DLG}; return d && /^Result/.test((d.querySelector('.bsc-h') || {{}}).textContent || '')", 90,
           "builder-screen.rank")
    rows = view_rows(drv, "screen.rank")
    order = tokens_by(served, "mlip_energy_per_atom")
    assert [r[1] for r in rows] == order and [r[-1] for r in rows] == ["ranked"] * 3 + ["cut"] * 2
    # sorted by the volume change (its size) within this run, then back
    js(drv, "screen.rank", "d.querySelector('[data-sort=mlip_volume_change]').click()")
    assert [r[1] for r in view_rows(drv, "screen.rank")] == tokens_by(served, "mlip_volume_change")
    js(drv, "screen.rank", "d.querySelector('[data-sort=mlip_volume_change]').click()")
    assert [r[1] for r in view_rows(drv, "screen.rank")] == tokens_by(served, "mlip_volume_change")[::-1]
    js(drv, "screen.rank", "d.querySelector('[data-sort=mlip_rank]').click()")
    assert [r[1] for r in view_rows(drv, "screen.rank")] == order
    U.shot(drv, f"screen_rank_table_{drv.__name}")
    U.no_errors(drv)


def test_a_run_of_two_methods_is_refused(page, served):
    drv = page
    drv.execute_script("window.__mace.run('build.screen.rank')")
    opened(drv, "screen.rank")
    set_field(drv, "screen.rank", "rank.screen", served["mixed"])
    drv.execute_script(HOLD_RUN)
    try:
        js(drv, "screen.rank", "d.querySelector('[data-act=run]').click()")
        # the run is asked for; the input view of that index (drawn on the field's change) shows its two-methods line
        H.wait(drv, f"const d = {DLG}; const m = d && d.querySelector('.bsc-view .bsc-model');"
               " return !!m && m.textContent.includes(arguments[1]) && window.__runHeld.length > 0", 60,
               "builder-screen.rank", MIXED[1:])
    finally:
        drv.execute_script(RELEASE_RUN)
    # BK68's text, verbatim but for the capital a refusal under its field starts with (B9, as the generic dialog);
    # the wait is for that refusal itself: the input view above holds the same sentence before the run answers
    H.wait(drv, f"const d = {DLG}; const r = d && d.querySelector('.sf-field[data-key=\"rank.screen\"] .bld-field-refusal');"
           " return !!r && r.textContent.includes(arguments[1])", 60, "builder-screen.rank", MIXED[1:])
    assert js(drv, "screen.rank", "return d.querySelector('.sf-field[data-key=\"rank.screen\"] .bld-field-refusal').textContent") == \
        MIXED[0].upper() + MIXED[1:]
    # the input view of that index shows no numbers: the run is never shown as one method's
    assert js(drv, "screen.rank", "return d.querySelector('.bsc-model').textContent").startswith(MIXED[0].upper() + MIXED[1:])
    heads = js(drv, "screen.rank", "return [...d.querySelectorAll('.bsc-table thead th')].map((t) => t.textContent.trim())")
    assert heads == ["#", "Candidate", "Formula", "Status"], heads
    assert [r[0] for r in view_rows(drv, "screen.rank")] == ["1", "2", "3", "4", "5"]      # the job's order, not a ranking
    assert js(drv, "screen.rank", "return d.querySelectorAll('[data-view]').length") == 0
    U.shot(drv, f"screen_rank_refused_{drv.__name}")


def test_send_to_workflow_opens_new_workflow_on_the_cifs(page, served):
    drv = page
    drv.execute_script("window.__mace.run('build.screen.rank')")
    opened(drv, "screen.rank")
    set_field(drv, "screen.rank", "rank.screen", served["mlip"])
    set_field(drv, "screen.rank", "rank.top_k", 3)
    js(drv, "screen.rank", "d.querySelector('[data-act=run]').click()")
    H.wait(drv, f"const d = {DLG}; return d && /^Result/.test((d.querySelector('.bsc-h') || {{}}).textContent || '')", 90,
           "builder-screen.rank")
    js(drv, "screen.rank", "d.querySelector('[data-view=send]').click()")
    sent = H.wait(drv, f"const d = {DLG}; return d && d.dataset.sent", 90, "builder-screen.rank")
    folder = served["root"] / sent
    # the kind run in this process on a copy of the same files writes the same folder (route parity)
    ref = F.funnel(F.ranked(served["ref"] / served["mlip"], top_k=3), **{"funnel.top_k": 3}).report
    assert Path(ref["folder"]).name == folder.name
    tree = lambda f: {p.relative_to(f).as_posix(): p.read_bytes() for p in sorted(f.rglob("*"))   # noqa: E731
                      if p.is_file() and p.name != "README.txt"}
    assert tree(folder) == tree(Path(ref["folder"])) and len(tree(folder)) == 4
    want = sorted(f"{sent}/{r['file']}" for r in ref["inputs"])
    H.wait(drv, "const d = document.getElementById('wfb-dialog'); return !!(d && d.open)", 60)
    H.wait(drv, "return document.querySelectorAll('#wfb-dialog input[data-file]:checked').length === 3", 60)
    got = drv.execute_script("return [...document.querySelectorAll('#wfb-dialog input[data-file]:checked')].map((i) => i.dataset.file)")
    assert sorted(got) == want
    U.shot(drv, f"screen_new_workflow_{drv.__name}")
    drv.execute_script("document.getElementById('wfb-dialog').querySelector('[data-close]').click()")
    U.no_errors(drv)


def test_open_with_a_job_prefills_the_input(page, served):
    drv = page
    drv.execute_script("window.__mace.run('build.screen.mlip')")
    opened(drv, "screen.mlip")
    js(drv, "screen.mlip", "d.__screen.open(arguments[1], {job: arguments[2]})", entry(served, "screen.dedupe"), "job3/job.json")
    opened(drv, "screen.dedupe")
    assert js(drv, "screen.dedupe", "return d.querySelector('.sf-field[data-key=\"dedupe.job\"] input').value") == "job3/job.json"
    assert js(drv, "screen.dedupe", "return d.querySelector('[data-act=run]').disabled") is False


def test_narrow_layout(page, served):
    drv = page
    H.set_viewport(drv, 860, 700)
    drv.execute_script("window.__mace.run('build.screen.mlip')")
    opened(drv, "screen.mlip")
    set_field(drv, "screen.mlip", "screen.job", served["mlip"])
    wait_view(drv, "screen.mlip", served["mlip"])
    r = js(drv, "screen.mlip", """const b = d.getBoundingClientRect(), s = d.querySelector('.bsc-scroll');
        return [b.left >= 0, b.right <= innerWidth, b.bottom <= innerHeight + 1, document.documentElement.scrollWidth <= innerWidth,
                s.getBoundingClientRect().right <= b.right + 0.5]""")
    assert r == [True] * 5, r
    U.shot(drv, f"screen_narrow_{drv.__name}")


def test_bk88_the_panel_within_its_own_budget():
    src = (GUI_DIR / "test_builder_entry_e2e.py").read_text()
    assert "20 * 1024" in src
    size = lambda p: len(gzip.compress((STATIC / p).read_bytes(), 9))  # noqa: E731
    assert size("js/lazy/builder_screen.js") <= 20 * 1024
    assert size("css/builder_screen.css") <= 20 * 1024


def test_the_panels_texts_are_the_servers():
    from mace.builder import screen as S
    src = (STATIC / "js" / "lazy" / "builder_screen.js").read_text()
    assert f'export const MIXED = "{S.MIXED_METHODS}";' in src


def test_no_sleep_and_no_color_literal():
    """The guard set's GUI rules for this panel: no fixed sleep in this file; colors only from css/tokens.css."""
    import re
    me = Path(__file__).read_text()
    assert "time." + "sleep" not in me
    for p in ("js/lazy/builder_screen.js", "css/builder_screen.css"):
        assert not re.search(r"#[0-9a-fA-F]{3,8}\b|rgba?\(|hsla?\(", (STATIC / p).read_text()), p
