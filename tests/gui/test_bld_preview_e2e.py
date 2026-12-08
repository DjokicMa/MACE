"""The Builder dialog's live preview pane (UX-BLD2; BUILDER_UX_AUDIT.md §3, round 54 and round 59's Builder Q1):
the result drawn beside the form in every generic dialog, previewed automatically after the adaptive delay, one
running pool preview per dialog, "Updating…" over the dimmed last drawing, the Auto-update switch, the size
guards, the readout from the server's texts, Create equal to the preview, the name prefill, the report kinds'
live output with Copy and Save as…, the SVG fallback without WebGL, and the BK88 budgets. Checked through the
real `mace gui` child process in Firefox (and Chromium when a chromedriver is found).

Sources of the expected values (V2):
- `nano.tube`'s atoms per cell by hand, N = 4(n² + nm + m²)/d_R with d_R = gcd(2n + m, 2m + n): (6, 6) gives
  4·108/18 = 24, (5, 5) gives 4·75/15 = 20. The armchair period T = a = √3 · 1.42 Å = 2.4595 Å → "2.46 Å" at
  0.01 Å; the (6, 6) diameter d = a·√(n² + nm + m²)/π = 2.4595 · √108 / π = 8.136 Å → "8.14 Å" (bond 1.42 Å,
  the kind's default, read from the manifest).
- The delay rule (round 59, Builder Q1; UX-BLD2 §1.3): clamp(the last preview's time, 150 ms inline or 400 ms
  pool, 2,000 ms). The slow fakes sleep their `<kind>.ms` value (tests/gui/bld_preview_fake_kinds.py).
- The size guards' thresholds are the route's (`server.PREVIEW_MAX` 2,000, `editor.MAX_ATOMS` 5,000), read
  from the modules, never retyped; the texts are UX-BLD2 §1.4's.
- The budget constant (20 × 1024 bytes gzip -9) is read from tests/gui/test_builder_entry_e2e.py.
"""
import gzip
import math
import os
import shutil
from pathlib import Path

import pytest

import guiharness as H
import p4util as U

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")

GUI_DIR = Path(__file__).resolve().parent
STATIC = H.REPO_ROOT / "mace" / "gui" / "static"
FAKE = "bld_preview_fake_kinds"
DLG = "document.getElementById(arguments[0])"
BP = DLG + ".__bp"
METHANOL = """6
methanol
C -0.0467 0.6629 0.0
O -0.0467 -0.7590 0.0
H -1.0869 0.9751 0.0
H 0.4377 1.0700 0.8892
H 0.4377 1.0700 -0.8892
H 0.8694 -1.0628 0.0
"""
CLEAR = "Object.keys(localStorage).filter((k) => k.startsWith('mace.gui.builder.')).forEach((k) => localStorage.removeItem(k))"


def _extra():
    return dict(MACE_GUI_TEST_HOOKS="1", MACE_GUI_NO_WARMUP="1", MACE_GUI_MAX_WORKERS="2",
                MACE_GUI_TEST_BUILDER_KINDS=FAKE, PYTHONPATH=str(GUI_DIR))


@pytest.fixture(scope="module")
def served(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("bldprev")
    root, xdg = H.examples_copy(tmp), tmp / "xdg"
    (root / "structures" / "methanol.xyz").write_text(METHANOL)
    proc, base, _ = H.start_server(root, xdg, **_extra())
    st, _, manifest = U.req(base, "api/builder/manifest")
    assert st == 200, manifest
    yield {"base": base, "root": root, "manifest": manifest, "tmp": tmp}
    proc.terminate()
    proc.wait(timeout=15)


def _chromium_or_skip(download_dir=None):
    driver = os.environ.get("MACE_GUI_CHROMEDRIVER") or shutil.which("chromedriver")
    binary = os.environ.get("MACE_GUI_CHROME") or next((shutil.which(n) for n in H.CHROME_NAMES if shutil.which(n)), None)
    if not (driver and binary):
        pytest.skip("[needs Chromium] no chromedriver or no Chromium-family browser found "
                    "(set MACE_GUI_CHROMEDRIVER and MACE_GUI_CHROME)")
    return H.chromium(download_dir=download_dir)


@pytest.fixture(scope="module", params=["firefox", "chromium"])
def browser(request, served, tmp_path_factory):
    dl = tmp_path_factory.mktemp("bldprev-dl")
    drv = H.firefox(download_dir=dl) if request.param == "firefox" else _chromium_or_skip(download_dir=dl)
    drv.__dl = dl
    try:
        H.load(drv, served["base"])
        yield drv
    finally:
        drv.quit()


@pytest.fixture
def page(browser, served):
    drv = browser
    drv.execute_script(CLEAR)
    U.reset(drv)
    # every test starts with Auto-update at its default (on), whatever an earlier test left
    drv.execute_script("window.__mace.profile.setUi('builderAutoPreview', undefined)")
    H.wait(drv, "return window.__mace.commands.some((c) => c.id === 'build.nano.tube')", 60)
    return drv


def kinds(served):
    return {k["id"]: k for k in served["manifest"]["kinds"]}


def run(drv, cid):
    drv.execute_script("window.__mace.run(arguments[0])", cid)


def did(kid):
    return f"builder-{kid}"


def opened(drv, kid, timeout=30):
    H.wait(drv, f"const d = {DLG}; return d && d.open && !!d.__bp", timeout, did(kid))


def bp(drv, kid, expr):
    return drv.execute_script(f"const b = {BP}, d = {DLG}; return {expr}", did(kid))


def fresh(drv, kid, timeout=60):
    """The pane shows the drawing of the current values and nothing is waiting."""
    try:
        H.wait(drv, f"const b = {BP}; return b && b.el.querySelector('.bp-view').dataset.state === 'fresh'", timeout, did(kid))
    except AssertionError as e:
        seen = bp(drv, kid, """b && {state: b.el.querySelector('.bp-view').dataset.state, hint: b.el.querySelector('.bp-hint').textContent,
            runs: b.runs, running: !!b.running, queued: !!b.queued, inflight: b.inflight, failed: b.failKey !== null, auto: b.auto,
            refusals: [...d.querySelectorAll('.bld-field-refusal, .bld-err, .sf-err')].map((x) => x.textContent).filter(Boolean)}""")
        raise AssertionError(f"{e}; the pane: {seen}") from None


def set_field(drv, kid, key, value):
    drv.execute_script(f"""const d = {DLG}, i = d.querySelector('#sf-' + arguments[1].replace(/[^A-Za-z0-9_-]/g, '_'));
      i.value = arguments[2]; i.dispatchEvent(new Event('input', {{bubbles: true}})); i.dispatchEvent(new Event('change', {{bubbles: true}}))""",
                       did(kid), key, value)


def go(drv, kid):
    return drv.execute_script(f"const b = {DLG}.querySelector('.bld-go'); return b ? [b.disabled, b.textContent.trim(), b.title] : null", did(kid))


def close(drv, kid):
    drv.execute_script(f"const d = {DLG}; if (d) d.querySelector('[data-close]').click()", did(kid))
    H.wait(drv, f"const d = {DLG}; return !d || !d.open", 10, did(kid))


def tasks(drv, kind):
    return drv.execute_script("return window.__mace.tasks().filter((t) => t.kind === arguments[0]).map((t) => [t.id, t.state])", kind)


def n_docs(drv):
    return drv.execute_script("return window.__mace.docs().length")


def tube_atoms(n, m):
    d_r = math.gcd(2 * n + m, 2 * m + n)
    return 4 * (n * n + n * m + m * m) // d_r


# ---------------------------------------------------------------- the tube: draw, redraw, readout, name, Create

@pytest.mark.guismoke
def test_the_tube_draws_redraws_and_creates_what_it_shows(page, served):
    drv = page
    bond = {f["key"]: f["default"]["value"] for f in kinds(served)["nano.tube"]["form"]["fields"]}["tube.bond"]
    assert bond == 1.42
    a = math.sqrt(3) * bond                                         # armchair period T = a = √3·bond = 2.4595 Å
    d66 = a * math.sqrt(36 + 36 + 36) / math.pi                     # (6, 6): d = a·√(n²+nm+m²)/π = 8.136 Å
    assert f"{a:.2f}" == "2.46" and f"{d66:.2f}" == "8.14"
    run(drv, "build.nano.tube")
    opened(drv, "nano.tube")
    fresh(drv, "nano.tube")
    assert bp(drv, "nano.tube", "b.atoms") == tube_atoms(6, 6) == 24
    assert bp(drv, "nano.tube", "b.el.dataset.drawn") == "atoms"
    # §1.5: the readout prints the server's texts once (no second "period" from the summary)
    st, _, ans = U.post(served["base"], "api/builder/run/nano.tube", {"params": {}, "preview": True})
    assert st == 200 and ans["readout"]["dimensionality"] == "1D, period 2.46 Å" and ans["readout"]["diameter"] == "diameter 8.14 Å", ans
    text = bp(drv, "nano.tube", "d.querySelector('.bp-pane .bld-readout').textContent")
    assert "C₂₄" in text and "24 atoms" in text and "1D, period 2.46 Å" in text and "diameter 8.14 Å" in text, text
    assert text.count("period") == 1, text
    # §1.8: the pane's text alternative and the name prefill
    assert bp(drv, "nano.tube", "d.querySelector('.bp-view').getAttribute('aria-label')") == "Preview: C₂₄ nanotube, 24 atoms, diameter 8.14 Å"
    assert bp(drv, "nano.tube", "d.querySelector('.bld-name input').value") == "C24_tube_6-6"
    assert bp(drv, "nano.tube", "d.querySelector('.bld-result')") is None
    assert bp(drv, "nano.tube", "d.querySelector('.bp-new').textContent") == "Opens in a new tab"
    assert go(drv, "nano.tube")[:2] == [False, "Create"]
    # n 6 -> 5: redrawn with 20 atoms within the delay (the first run's time, clamped) and a round trip
    first = bp(drv, "nano.tube", "b.lastMs")
    delay = bp(drv, "nano.tube", "b.delay()")
    assert delay == min(max(first, 150), 2000), (first, delay)
    t0 = bp(drv, "nano.tube", "performance.now()")
    set_field(drv, "nano.tube", "tube.n", "5")
    fresh(drv, "nano.tube")
    assert bp(drv, "nano.tube", "b.atoms") == tube_atoms(5, 5) == 20
    took = bp(drv, "nano.tube", "b.drawnAt") - t0
    assert took <= delay + 3 * bp(drv, "nano.tube", "b.lastMs") + 1000, (took, delay)
    assert bp(drv, "nano.tube", "d.querySelector('.bld-name input').value") == "C20_tube_5-5"
    # §1.7: Create gives exactly the drawing (exact replay)
    shown = bp(drv, "nano.tube", "{n: b.structure.numbers.length, frac: b.structure.frac, cell: b.structure.cell}")
    before = n_docs(drv)
    drv.execute_script(f"{DLG}.querySelector('.bld-go').click()", did("nano.tube"))
    H.wait(drv, "return window.__mace.docs().length === arguments[0] && window.__mace.doc().structure", 60, before + 1)
    doc = drv.execute_script("const d = window.__mace.doc(); return {n: d.structure.numbers.length, frac: d.structure.frac, cell: d.structure.cell, title: d.title}")
    assert doc["n"] == shown["n"] == 20
    assert max(abs(x - y) for r, s in zip(doc["cell"], shown["cell"]) for x, y in zip(r, s)) < 1e-9
    assert max(abs(x - y) for r, s in zip(doc["frac"], shown["frac"]) for x, y in zip(r, s)) < 1e-9
    U.no_errors(drv)


# ---------------------------------------------------------------- the update rule

def test_the_delay_after_a_slow_preview_is_its_time_capped_at_two_seconds(page):
    drv = page
    run(drv, "build.test.slowinline")
    opened(drv, "test.slowinline")
    fresh(drv, "test.slowinline")
    ms = bp(drv, "test.slowinline", "b.lastMs")
    assert ms >= 1500                                               # the fake sleeps its default 1,500 ms
    assert bp(drv, "test.slowinline", "b.delay()") == min(max(ms, 150), 2000)
    # the next change is sent no sooner than that delay; "Updating…" over the dimmed drawing meanwhile
    t0 = bp(drv, "test.slowinline", "performance.now()")
    set_field(drv, "test.slowinline", "slowinline.ms", "2500")
    st = bp(drv, "test.slowinline", "[b.el.querySelector('.bp-badge').hidden, b.el.querySelector('.bp-view').classList.contains('bp-dim')]")
    assert st == [False, True], st
    assert go(drv, "test.slowinline")[:2] == [True, "Updating preview…"]
    fresh(drv, "test.slowinline")
    assert bp(drv, "test.slowinline", "b.sentAt") - t0 >= ms - 50
    assert bp(drv, "test.slowinline", "b.lastMs") >= 2500
    assert bp(drv, "test.slowinline", "b.delay()") == 2000
    close(drv, "test.slowinline")


def test_three_edits_during_one_pool_run_make_two_runs_and_closing_sends_nothing_more(page):
    drv = page
    k0 = len(tasks(drv, "builder.run.test.slowpool"))
    run(drv, "build.test.slowpool")
    opened(drv, "test.slowpool")
    H.wait(drv, f"return !!{BP}.running", 20, did("test.slowpool"))
    for v in ("0.1", "0.2", "0.3"):
        set_field(drv, "test.slowpool", "slowpool.stretch", v)
        # past the 400 ms pool delay: each one is asked, and waits as the queued request
        H.wait(drv, f"const b = {BP}; return !b.timer && !!b.queued", 20, did("test.slowpool"))
    assert bp(drv, "test.slowpool", "b.runs") == 1                 # nothing sent while the first one runs
    assert bp(drv, "test.slowpool", "!!b.queued") is True
    fresh(drv, "test.slowpool")
    assert bp(drv, "test.slowpool", "b.runs") == 2
    assert len(tasks(drv, "builder.run.test.slowpool")) - k0 == 2
    dist = bp(drv, "test.slowpool", "Math.hypot(...[0, 1, 2].map((k) => b.structure.cart[0][k] - b.structure.cart[1][k]))")
    assert abs(dist - (0.74 + 0.3)) < 1e-6                          # the last values (H2 0.74 Å + 0.3 Å)
    # one pool preview from the moment its request is sent: two previews asked at once send one request
    # (the second waits as the queued one until the first task ends)
    drv.execute_script(f"const b = {BP}; b.fire(); b.fire()", did("test.slowpool"))
    H.wait(drv, f"return !!{BP}.queued", 20, did("test.slowpool"))
    assert bp(drv, "test.slowpool", "[b.runs, !!b.queued]") == [3, True]
    fresh(drv, "test.slowpool")
    assert bp(drv, "test.slowpool", "b.runs") == 4
    assert len(tasks(drv, "builder.run.test.slowpool")) - k0 == 4
    close(drv, "test.slowpool")
    # closing during a run: the task is canceled, nothing more is sent, nothing is drawn
    k1 = len(tasks(drv, "builder.run.test.slowpool"))
    run(drv, "build.test.slowpool")
    opened(drv, "test.slowpool")
    H.wait(drv, f"return !!{BP}.running", 20, did("test.slowpool"))
    set_field(drv, "test.slowpool", "slowpool.stretch", "0.5")
    H.wait(drv, f"const b = {BP}; return !b.timer && !!b.queued", 20, did("test.slowpool"))
    t_close = drv.execute_script("return performance.now()")
    close(drv, "test.slowpool")
    # watch past the running task's 4,000 ms: nothing more is sent and nothing is drawn
    H.wait(drv, "return performance.now() - arguments[0] >= 4500", 15, t_close)
    mine = tasks(drv, "builder.run.test.slowpool")[k1:]
    assert len(mine) == 1 and mine[0][1] == "canceled", mine
    assert drv.execute_script("return !!document.querySelector('.bp-holder > #bld-preview-gl')")
    U.no_errors(drv)


def test_auto_update_off_waits_for_update_preview_and_is_kept(page):
    drv = page
    switch = f"{BP}.el.querySelector('.bp-auto input')"
    run(drv, "build.nano.tube")
    opened(drv, "nano.tube")
    fresh(drv, "nano.tube")
    try:
        drv.execute_script(f"{switch}.click()", did("nano.tube"))
        runs = bp(drv, "nano.tube", "b.runs")
        set_field(drv, "nano.tube", "tube.n", "7")
        assert bp(drv, "nano.tube", "[b.timer, b.inflight, b.runs]") == [0, False, runs]   # nothing scheduled
        assert bp(drv, "nano.tube", "b.atoms") == 24               # not previewed
        assert bp(drv, "nano.tube", "!b.el.querySelector('.bp-update').hidden") is True
        assert bp(drv, "nano.tube", "b.el.querySelector('.bp-update').textContent") == "Update preview"
        assert go(drv, "nano.tube")[:2] == [False, "Create (not previewed)"]
        close(drv, "nano.tube")
        # the switch survives a reopen; the values do not (they are kept only on Create): n is back at 6
        run(drv, "build.nano.tube")
        opened(drv, "nano.tube")
        assert bp(drv, "nano.tube", "b.el.querySelector('.bp-auto input').checked") is False
        set_field(drv, "nano.tube", "tube.n", "7")
        assert bp(drv, "nano.tube", "[b.timer, b.inflight, b.runs]") == [0, False, 0]   # still not previewed
        drv.execute_script(f"{BP}.el.querySelector('.bp-update').click()", did("nano.tube"))
        fresh(drv, "nano.tube")
        assert bp(drv, "nano.tube", "b.atoms") == tube_atoms(7, 7) == 28   # 4·147/21 = 28
        drv.execute_script(f"{switch}.click()", did("nano.tube"))
        assert bp(drv, "nano.tube", "b.el.querySelector('.bp-auto input').checked") is True
        close(drv, "nano.tube")
    finally:
        drv.execute_script("window.__mace.profile.setUi('builderAutoPreview', undefined)")


# ---------------------------------------------------------------- hints, refusals, size guards

def test_a_hint_then_a_refusal_keeps_the_last_drawing_dimmed(page):
    drv = page
    run(drv, "build.nano.wulff")
    opened(drv, "nano.wulff")
    H.wait(drv, f"return !{BP}.el.querySelector('.bp-hint').hidden", 20, did("nano.wulff"))
    assert bp(drv, "nano.wulff", "b.el.querySelector('.bp-hint').textContent") == "Choose an element to see the particle"
    g = go(drv, "nano.wulff")
    assert g[0] is True and g[2] == "Element needs a value", g
    close(drv, "nano.wulff")
    run(drv, "build.nano.tube")
    opened(drv, "nano.tube")
    fresh(drv, "nano.tube")
    set_field(drv, "nano.tube", "tube.n", "0")
    H.wait(drv, f"return {DLG}.querySelectorAll('.bld-field-refusal').length > 0", 30, did("nano.tube"))
    assert bp(drv, "nano.tube", "[b.el.dataset.drawn, b.el.querySelector('.bp-view').classList.contains('bp-dim'), b.atoms]") == ["atoms", True, 24]
    g = go(drv, "nano.tube")
    reason = bp(drv, "nano.tube", "d.querySelector('.bld-field-refusal').textContent")
    assert g[0] is True and g[2] and g[2].endswith(reason[1:]), (g, reason)
    close(drv, "nano.tube")


def test_wulff_8000_draws_the_outline_and_warns_view_only(page, served):
    from mace.gui import editor, server as S
    drv = page
    run(drv, "build.nano.wulff")
    opened(drv, "nano.wulff")
    drv.execute_script(f"{DLG}.querySelector('[data-sf-pick]').click()", did("nano.wulff"))
    H.wait(drv, "return !!document.querySelector('.ptable')", 10)
    drv.execute_script("document.querySelector('.ptable .pt-grid [data-sym=\"Au\"]').click()")
    # the facet energies have no default (R-nano-3 asks for one): two inputs, not expectations
    set_field(drv, "nano.wulff", "wulff.e100", "1.0")
    set_field(drv, "nano.wulff", "wulff.e111", "0.8")
    fresh(drv, "nano.wulff", 90)
    set_field(drv, "nano.wulff", "wulff.size", "8000")
    fresh(drv, "nano.wulff", 120)
    n = bp(drv, "nano.wulff", "b.last.n")
    assert n > S.PREVIEW_MAX and n > editor.MAX_ATOMS, n
    assert bp(drv, "nano.wulff", "b.el.dataset.drawn") == "outline"
    # the name follows the outline answer (one element: Au<N>), not the last full drawing's formula
    assert bp(drv, "nano.wulff", "d.querySelector('.bld-name input').value") == f"Au{n}_wulff"
    text = bp(drv, "nano.wulff", "d.querySelector('.bp-pane .bld-readout').textContent")
    assert "Preview shows the outline only above 2,000 atoms" in text, text
    assert "Opens view-only: more than 5,000 atoms (the editor's limit)" in text, text
    close(drv, "nano.wulff")


# ---------------------------------------------------------------- pool SMILES, report kinds

def test_two_smiles_in_a_row_both_draw(page):
    pytest.importorskip("rdkit")
    drv = page
    for smi, n in (("CCO", 9), ("c1ccccc1", 12)):                   # ethanol C2H6O 9 atoms; benzene C6H6 12 atoms
        run(drv, "build.molecule.from_smiles")
        opened(drv, "molecule.from_smiles")
        set_field(drv, "molecule.from_smiles", "smiles.text", smi)
        fresh(drv, "molecule.from_smiles", 90)
        assert bp(drv, "molecule.from_smiles", "b.atoms") == n
        before = n_docs(drv)
        drv.execute_script(f"{DLG}.querySelector('.bld-go').click()", did("molecule.from_smiles"))
        H.wait(drv, "return window.__mace.docs().length === arguments[0]", 90, before + 1)
        assert drv.execute_script("return window.__mace.doc().structure.numbers.length") == n
    U.no_errors(drv)


def test_a_report_kind_shows_its_svg_live_with_copy_and_save_as(page):
    drv = page
    U.open_doc(drv, "structures/MgO.cif")
    run(drv, "build.test.dlgreport")
    opened(drv, "test.dlgreport")
    sel = drv.execute_script(f"""const s = [...{DLG}.querySelectorAll('#sf-dlgreport_format [data-seg-i]')];
        const i = s.findIndex((o) => o.textContent.startsWith('SVG')); if (i >= 0) s[i].click(); return i""", did("test.dlgreport"))
    assert sel > 0
    H.wait(drv, f"return !!{DLG}.querySelector('.bp-report img')", 30, did("test.dlgreport"))
    foot = bp(drv, "test.dlgreport", "[...d.querySelectorAll('.bld-foot button')].map((x) => x.textContent.trim())")
    assert foot == ["Copy", "Save as…", "Close"], foot
    assert bp(drv, "test.dlgreport", "d.querySelector('.bld-go')") is None
    svg = bp(drv, "test.dlgreport", "b.text")
    assert svg.startswith("<svg")
    name = bp(drv, "test.dlgreport", "b.saveName()")
    assert name == "MgO_depiction.svg" or name.endswith("_depiction.svg"), name
    drv.execute_script(f"{DLG}.querySelector('[data-act=\"save\"]').click()", did("test.dlgreport"))
    target = Path(drv.__dl) / name
    # Firefox writes a .part file, then renames it
    H._poll(lambda: target.is_file() and target.stat().st_size and not target.with_name(name + ".part").exists(), 20)
    assert target.read_text() == svg
    # the frame wires its own footer before the report footer replaces it: no error toast
    assert not [t for t in U.toasts(drv) if "addEventListener" in t or "null" in t], U.toasts(drv)
    close(drv, "test.dlgreport")
    U.no_errors(drv)


# ---------------------------------------------------------------- no WebGL, the narrow layout, budgets

def test_no_webgl_draws_the_svg_projection(served):
    drv = H.firefox(1280, 800, prefs={"webgl.disabled": True})
    try:
        H.load(drv, served["base"])
        H.wait(drv, "return window.__mace.commands.some((c) => c.id === 'build.nano.tube')", 60)
        run(drv, "build.nano.tube")
        opened(drv, "nano.tube")
        fresh(drv, "nano.tube")
        assert bp(drv, "nano.tube", "b.el.dataset.drawn") == "svg"
        assert bp(drv, "nano.tube", "b.el.querySelectorAll('.bp-svg circle').length") == 24
    finally:
        drv.quit()


def test_below_900_px_the_pane_sits_above_the_form(page):
    drv = page
    H.set_viewport(drv, 860, 700)
    run(drv, "build.nano.tube")
    opened(drv, "nano.tube")
    fresh(drv, "nano.tube")
    r = bp(drv, "nano.tube", """[b.el.getBoundingClientRect().bottom <= d.querySelector('.bld-params').getBoundingClientRect().top + 1,
        Math.round(b.el.querySelector('.bp-view').getBoundingClientRect().height)]""")
    assert r == [True, 200], r
    close(drv, "nano.tube")
    H.set_viewport(drv, 1280, 800)
    run(drv, "build.nano.tube")
    opened(drv, "nano.tube")
    r = bp(drv, "nano.tube", """[b.el.getBoundingClientRect().left >= d.querySelector('.bld-params').getBoundingClientRect().right,
        b.el.querySelector('.bp-view').getBoundingClientRect().width >= 320, b.el.querySelector('.bp-view').getBoundingClientRect().height >= 280,
        d.querySelector('.bld-params').getBoundingClientRect().width >= 340]""")
    assert r == [True, True, True, True], r
    close(drv, "nano.tube")


def test_bk88_unchanged_and_the_pane_module_within_its_own_budget():
    src = (GUI_DIR / "test_builder_entry_e2e.py").read_text()
    assert "20 * 1024" in src
    size = lambda p: len(gzip.compress((STATIC / p).read_bytes(), 9))  # noqa: E731
    frame = size("js/lazy/builder_dialog.js") + size("js/lazy/builder_util.js") + size("css/builders.css")
    assert frame <= 20 * 1024, frame
    assert size("js/lazy/builder_preview.js") <= 20 * 1024
    assert size("css/builder_preview.css") <= 20 * 1024
