"""The 1.1.7 COOP/COHP, map and frame figures in a browser (FIX-P456l part l1):

R456-F-1  a COOP fort.25 opened as a document is drawn on one signed axis, as ``mace plotting --coop`` draws it
          (±1.08 × the largest value in the window; no mirrored tick labels, no "down ↓ / ↑ up" words; β dashed with
          its own sign beside α);
R456-F-2  the document and the Calculation page offer COOP and −COHP (``--coop-quantity``): the document opens on
          COOP and switches, naming the quantity in its title, its axis and its exported file
          (``<stem>.COHP.png``, the CLI's name), and remembers the choice; the Calculation page draws both (one
          figure each, as the CLI writes one file each) with a Both / COOP / −COHP choice; the curves are the
          routes' (tests/test_fix_p456l_props.py checks the routes against mace plotting and the database);
R456-F-3  the Calculation page's COOP and map figures follow a theme switch, and the COOP legend is clear of
          Plotly's mode bar at 1280×800;
R456-F-10 the MD Frames hook makes no sideways scroll at 1280×800 with the Inspector open (the file name wraps; its
          path is its title).

The example suite as a user gets it (`mace examples copy` + `mace examples hydrate`), served by `mace gui`.
Firefox and Chromium (MACE_GUI_CHROMEDRIVER, MACE_GUI_CHROME). With MACE_GUI_SHOTS set, the captures of each figure
at 1280×800 and 1920×1080, light and dark, are written there.
"""
import lzma
import os
import shutil
import sqlite3
import subprocess
import sys

import pytest

import guiharness as H
import p4util as U

pytestmark = [pytest.mark.gui]
pytest.importorskip("selenium.webdriver")

DB = "suite/materials.db"
COOP_DOC = "suite/2-dense-3d/diamond/COOP/diamond_coop.f25"
# the CRYSTAL23 COOP run of tests/data/cry_prop (two interactions, both spins; the deck names them) in a folder of
# its own opens alone; the suite's COOP run opens beside its BAND step (results.partners: the runs of one parent in
# materials.db), the COOP axis then the DOS panel's x axis 2
ALONE_DOC = "alone/diamond_coop.f25"
NOTE = {"COOP": "COOP > 0: bonding, COOP < 0: antibonding",
        "COHP": "−COHP > 0: bonding, −COHP < 0: antibonding (COHP drawn with its sign reversed)"}


def _cli(cwd, *args):
    e = {k: v for k, v in os.environ.items() if k not in ("COLORTERM", "TERM", "NO_COLOR", "MACE_HOME", "PYTHONPATH")}
    e.update(MPLBACKEND="Agg")
    p = subprocess.run([sys.executable, str(H.REPO_ROOT / "mace_cli"), "--no-banner", *map(str, args)],
                       capture_output=True, text=True, env=e, cwd=str(cwd), timeout=1200)
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
    return p.stdout


def _one(db, sql):
    with sqlite3.connect(str(db)) as conn:
        row = conn.execute(sql).fetchone()
    assert row, sql
    return row


@pytest.fixture(scope="module")
def served(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("fix_p456l_gui")
    root = tmp / "root"
    root.mkdir()
    _cli(root, "examples", "copy", "suite")
    _cli(root, "examples", "hydrate", "suite")
    db = root / DB
    data = H.REPO_ROOT / "tests" / "data" / "cry_prop"
    (root / "alone").mkdir()
    (root / ALONE_DOC).write_bytes(lzma.decompress((data / "diamond_coop.f25.xz").read_bytes()))
    for name in ("diamond_coop.out", "diamond_coop.d3"):
        shutil.copyfile(data / name, root / "alone" / name)
    coop = _one(db, "SELECT calc_id FROM calculations WHERE output_file LIKE '%diamond_coop.out'")[0]
    maps = _one(db, "SELECT c.calc_id FROM calculations c JOIN property_arrays a ON a.calc_id = c.calc_id "
                    "WHERE a.bound = 'map' AND c.output_file LIKE '%hBN%' ORDER BY c.calc_id LIMIT 1")[0]
    md = _one(db, "SELECT calc_id FROM calculations WHERE output_file LIKE '%SOD_md%' ORDER BY calc_id LIMIT 1")[0]
    proc, base, _ = H.start_server(root, tmp / "xdg", MACE_GUI_TEST_HOOKS="1", MACE_GUI_NO_WARMUP="1")
    yield {"base": base, "root": root, "coop": coop, "map": maps, "md": md, "downloads": tmp / "downloads"}
    proc.terminate()
    proc.wait(timeout=15)


def _chromium_or_skip(dl):
    driver = os.environ.get("MACE_GUI_CHROMEDRIVER") or shutil.which("chromedriver")
    binary = os.environ.get("MACE_GUI_CHROME") or next((shutil.which(n) for n in H.CHROME_NAMES if shutil.which(n)),
                                                      None)
    if not (driver and binary):
        pytest.skip("[needs Chromium] no chromedriver or no Chromium-family browser found "
                    "(set MACE_GUI_CHROMEDRIVER and MACE_GUI_CHROME)")
    return H.chromium(download_dir=dl)


@pytest.fixture(scope="module", params=["firefox", "chromium"])
def browser(request, served):
    dl = served["downloads"] / request.param
    dl.mkdir(parents=True, exist_ok=True)
    drv = H.firefox(download_dir=dl) if request.param == "firefox" else _chromium_or_skip(dl)
    drv._mace_name, drv._mace_dl = request.param, dl
    try:
        H.load(drv, served["base"])
        yield drv
    finally:
        drv.quit()


@pytest.fixture
def page(browser):
    U.reset(browser)
    browser.execute_script("window.__mace.settings.set('theme', 'light')")
    return browser


def _shot(drv, name):
    U.shot(drv, f"{name}_{drv._mace_name}")


# --- the document ---------------------------------------------------------------------------------------------------

PLOT = "#plot-host .js-plotly-plot"
# the COOP axis's title (the figure's x axis, or the DOS panel's x axis 2 beside a band structure)
COOP_TITLE = "const ax = g.layout.xaxis2 || g.layout.xaxis; return !!(ax && ax.title && ax.title.text === arguments[0])"


def _open_coop_doc(drv, path=COOP_DOC, titled=True):
    drv.execute_script("try { Object.keys(localStorage).filter((k) => /plot/i.test(k)).forEach((k) => "
                       "localStorage.removeItem(k)); } catch (e) {}")
    U.open_doc(drv, path, wait_atoms=False)
    _drawn(drv, path, titled)


def _drawn(drv, path, titled=True):
    """This document's figure drawn (plot.js: the plot element's data-drawn is the path once drawn) and its title set
    (titled: naming the quantity; the captures of the base tree, whose title does not, wait for the figure only)."""
    H.wait(drv, "const g = document.querySelector('#plot-host .pv-plot'); return !!g && g.dataset.drawn === arguments[0] "
                "&& (!arguments[1] || / · (COOP|−COHP)$/.test(document.querySelector('.pv-title').textContent))", 90, path, titled)


def _doc_figure(drv, path=COOP_DOC, coop=None):
    got = drv.execute_script(f"""const g = document.querySelector('{PLOT}');
        const dos = g.data.filter((t) => t.meta === 'dos' && t.visible !== false);
        // the COOP axis: the figure's own, or the DOS panel's beside the run's band structure (results.partners)
        const ax = g.layout[(dos[0].xaxis || 'x').replace('x', 'xaxis')];
        return {{names: dos.map((t) => t.name), x: dos.map((t) => Array.from(t.x)), y: dos.map((t) => Array.from(t.y)),
            dash: dos.map((t) => (t.line && t.line.dash) || 'solid'), paired: g.data.some((t) => t.meta === 'up'),
            range: ax.range, tickvals: ax.tickvals || null, ticktext: ax.ticktext || null,
            title: ax.title.text, words: (g.layout.annotations || []).map((a) => a.name || ''),
            doctitle: document.querySelector('.pv-title').textContent, note: document.querySelector('.pv-note').textContent}};""")
    got["payload"] = _api(drv, "dos?path=" + path.replace("/", "%2F") + ("&coop=" + coop if coop else ""))
    got["payload"]["spin"] = got["payload"]["spin_polarized"]
    got["payload"]["axis"] = got["payload"]["axis_title"]
    return got


def _check_signed(got, kind, hidden=(), shift=0.0):
    pay = got["payload"]
    assert pay["coop"] == kind and pay["spin"], pay["coop"]          # the suite's diamond COOP run is spin-polarized
    shown = [p for p in pay["projections"] if p["label"] not in hidden]
    assert all(p["down"] == p["up"] for p in shown)                  # diamond's COOP: α = β (non-magnetic)
    assert got["names"] == [p["label"] for p in shown]  # α = β: one set (U-130)
    assert got["x"] == [p["up"] for p in shown]
    assert all(d == "solid" for d in got["dash"])
    # the window drawn: E_F + shift ± 6 eV
    top = max(abs(v) for p in shown for s in ("up", "down") for v, e in zip(p[s], pay["energy"]) if -6 <= e - shift <= 6)
    assert got["range"] == [pytest.approx(-1.08 * top, rel=1e-9), pytest.approx(1.08 * top, rel=1e-9)]
    if got["ticktext"] is not None:                                  # signed labels, never a mirrored DOS's magnitudes
        assert [float(t.replace("−", "-")) for t in got["ticktext"]] == pytest.approx(got["tickvals"]), got["ticktext"]
        assert any(v < 0 for v in got["tickvals"]), got["tickvals"]
    assert "spin-up-label" not in got["words"] and "spin-down-label" not in got["words"], got["words"]
    assert got["title"] == pay["axis"] == ("COOP (1/eV)" if kind == "COOP" else "−COHP")
    assert got["doctitle"] == pay["name"] == f"diamond_coop.f25 · {'COOP' if kind == 'COOP' else '−COHP'}"
    assert NOTE[kind] in got["note"] and NOTE["COHP" if kind == "COOP" else "COOP"] not in got["note"], got["note"]


DOCS = {"paired": COOP_DOC, "alone": ALONE_DOC}


@pytest.mark.parametrize("which", ["alone", "paired"])
def test_the_coop_document_is_drawn_on_one_signed_axis(page, which):
    drv = page
    _open_coop_doc(drv, DOCS[which])
    got = _doc_figure(drv, DOCS[which])
    _shot(drv, f"doc_coop_{which}_1280x800_light")
    assert got["paired"] == (which == "paired")
    _check_signed(got, "COOP")
    U.no_errors(drv)


def _ref_pop(drv):
    if not drv.execute_script("return !!document.querySelector('#pr-coop')"):
        drv.execute_script("document.querySelector('.pv-acts .pk-catpop[data-cat=ref]').click()")
    H.wait(drv, "return !!document.querySelector('#pr-coop')", 10)


def _pick_quantity(drv, value):
    _ref_pop(drv)
    drv.execute_script("const s = document.querySelector('#pr-coop'); s.value = arguments[0]; "
                       "s.dispatchEvent(new Event('change', {bubbles: true}))", value)
    H.wait(drv, f"const g = document.querySelector('{PLOT}'); if (!g || !g.layout) return false; {COOP_TITLE}",
           60, "−COHP" if value == "COHP" else "COOP (1/eV)")
    H.wait(drv, "return document.querySelector('.pv-title').textContent.endsWith(arguments[0])", 30,
           "−COHP" if value == "COHP" else "COOP")
    from selenium.webdriver.common.keys import Keys
    drv.find_element("css selector", "body").send_keys(Keys.ESCAPE)      # the Reference popover closes


def _export_png(drv):
    """Export ▾ PNG: the names of the files the browser saved (the menu opened again if an options popover took
    the first click)."""
    for f in drv._mace_dl.glob("*"):
        f.unlink()
    H.wait(drv, """const items = [...document.querySelectorAll('[role=menuitem], .pk-menu button')].filter((b) => /^PNG/.test(b.textContent.trim()));
        if (items.length) return true;
        if (Date.now() - (window.__l1Export || 0) > 1000) { window.__l1Export = Date.now(); document.querySelector('.pv-acts .pk-export').click(); }
        return false""", 15)
    drv.execute_script("[...document.querySelectorAll('[role=menuitem], .pk-menu button')].find((b) => /^PNG/.test(b.textContent.trim())).click()")
    return H._poll(lambda: sorted(f.name for f in drv._mace_dl.glob("*.png")) or None, 30) or []


def _stored_opts(drv, path):
    return drv.execute_script("""const k = Object.keys(localStorage).find((k) => k.startsWith('mace.gui.plot.') && k.endsWith('.' + arguments[0]));
        return k ? JSON.parse(localStorage.getItem(k)).opts : null""", path)


@pytest.mark.parametrize("which", ["alone", "paired"])
def test_the_coop_document_switches_to_cohp_names_it_and_keeps_it(page, served, which):
    drv, path = page, DOCS[which]
    drv.execute_script("window.__mace.run('view.inspectorTab')")
    _open_coop_doc(drv, path)
    assert _export_png(drv) == ["diamond_coop.COOP.png"]          # mace plotting --coop's file names
    # what the user set in the document: a Fermi shift (Reference) and, with two interactions, one hidden (Inspector)
    hidden = ["C1(s)-C2(p)"] if which == "alone" else []
    for label in hidden:
        H.wait(drv, "return !!document.querySelector(`#inspector [data-proj=\"${arguments[0]}\"]`)", 30, label)
        drv.execute_script("const c = document.querySelector(`#inspector [data-proj=\"${arguments[0]}\"]`); c.checked = false; "
                           "c.dispatchEvent(new Event('change', {bubbles: true}))", label)
    _ref_pop(drv)
    drv.execute_script("const s = document.querySelector('#pr-shift'); s.value = '0.25'; s.dispatchEvent(new Event('change', {bubbles: true}))")
    H.wait(drv, """const k = Object.keys(localStorage).find((k) => k.startsWith('mace.gui.plot.') && k.endsWith('.' + arguments[0]));
        return !!k && JSON.parse(localStorage.getItem(k)).opts.shift === 0.25""", 10, path)
    before = _stored_opts(drv, path)
    assert (before.get("hidden") or []) == hidden and before["shift"] == 0.25, before
    _pick_quantity(drv, "COHP")
    got = _doc_figure(drv, path, "COHP")
    _shot(drv, f"doc_cohp_{which}_1280x800_light")
    assert got["paired"] == (which == "paired")
    _check_signed(got, "COHP", hidden=hidden, shift=0.25)
    # every other option survives the switch, and the curves are still drawn at E − (E_F + 0.25 eV)
    after = _stored_opts(drv, path)
    assert {k: v for k, v in after.items() if k != "coop"} == {k: v for k, v in before.items() if k != "coop"}
    assert after["coop"] == "COHP"
    assert all(y == pytest.approx([e - 0.25 for e in got["payload"]["energy"]], abs=1e-9) for y in got["y"])
    assert _export_png(drv) == ["diamond_coop.COHP.png"]
    # the choice is the document's view state: the page reloaded, the document opens on −COHP again
    H.load(drv, served["base"])
    U.open_doc(drv, path, wait_atoms=False)
    _drawn(drv, path)
    H.wait(drv, f"const g = document.querySelector('{PLOT}'); if (!g || !g.layout) return false; {COOP_TITLE}", 90, "−COHP")
    assert drv.execute_script("return document.querySelector('.pv-title').textContent") == "diamond_coop.f25 · −COHP"
    _pick_quantity(drv, "COOP")
    U.no_errors(drv)


# --- the Calculation page -------------------------------------------------------------------------------------------

def _open_db(drv):
    if drv.execute_script("const d = window.__mace.activeDoc(); return !!d && d.path === arguments[0]", DB):
        return                                    # already open: its explorer is drawn (openCalc opens a page in it)
    drv.execute_script("document.querySelectorAll('#tab-db .dbv-tr[data-id]').forEach((r) => r.remove())")
    U.open_doc(drv, DB, wait_atoms=False)
    H.wait(drv, "return window.__mace.activeDoc() && window.__mace.activeDoc().path === arguments[0]", 30, DB)
    H.wait(drv, "return document.querySelectorAll('#tab-db .dbv-tr[data-id]').length > 0", 60)


def _calc_plots(drv, cid, hook):
    _open_db(drv)
    drv.execute_script("window.__mace.dbView.openCalc(arguments[0])", cid)
    H.wait(drv, "const v = document.querySelector('#tab-db .dbx-view[data-view=calc]:not([hidden])'); "
                "return v && !!v.querySelector('.dbc-tabs')", 30)
    drv.execute_script("document.querySelector('#tab-db .dbc-tabs [data-tab=Plots]').click()")
    H.wait(drv, f"const f = document.querySelector('#tab-db .dbc-plot[data-hook={hook}] .dbc-fig'); "
                "return f && f.querySelectorAll('.js-plotly-plot').length > 0 && (f.dataset.traces || f.dataset.maps)", 90)


COOP_FIGS = """const f = document.querySelector('#tab-db .dbc-plot[data-hook=coop] .dbc-fig');
    return {figures: f.dataset.figures || null, traces: f.dataset.traces || null,
            figs: [...f.querySelectorAll('.dbc-coop')].map((g) => ({coop: g.dataset.coop, ytitle: g.layout.yaxis.title.text,
                    names: g.data.map((t) => t.name), y: g.data.map((t) => Array.from(t.y)), dash: g.data.map((t) => t.line.dash || 'solid')})),
            caps: [...f.querySelectorAll('.dbc-cap')].map((c) => c.textContent),
            select: f.querySelector('select') ? [...f.querySelector('select').options].map((o) => [o.value, o.textContent]) : null}"""


def _api(drv, path):
    got = drv.execute_async_script("""const cb = arguments[arguments.length - 1];
        window.MACE.api(arguments[0]).then(cb, (e) => cb({error: e.message}))""", path)
    assert "error" not in got, got
    return got


def test_the_calculation_page_draws_coop_and_cohp_and_offers_the_choice(page, served):
    drv = page
    _calc_plots(drv, served["coop"], "coop")
    got = drv.execute_script(COOP_FIGS)
    _shot(drv, "calc_coop_both_1280x800_light")
    assert got["select"] == [["both", "Both"], ["COOP", "COOP"], ["COHP", "−COHP"]], got["select"]
    assert got["figures"] == "COOP,COHP" and [g["coop"] for g in got["figs"]] == ["COOP", "COHP"], got["figures"]
    assert [g["ytitle"] for g in got["figs"]] == ["COOP (1/eV)", "−COHP"]
    assert NOTE["COOP"] in got["caps"][0] and NOTE["COHP"] in got["caps"][1], got["caps"]
    for g in got["figs"]:
        d = _api(drv, f"db/x/plot?path={DB}&calc={served['coop']}&kind=dos&coop={g['coop']}")
        # β is drawn only where it differs from α (the plot document's rule; diamond's are the same)
        two = any(p["down"] and p["down"] != p["up"] for p in d["projections"])
        assert g["y"] == [c for p in d["projections"] for c in ([p["up"], p["down"]] if p["down"] and two else [p["up"]])]
        assert all(x == "dash" for x, n in zip(g["dash"], g["names"]) if n.endswith("(β)"))
    for value, want in (("COHP", ["COHP"]), ("COOP", ["COOP"]), ("both", ["COOP", "COHP"])):
        drv.execute_script("const s = document.querySelector('#tab-db .dbc-plot[data-hook=coop] select'); s.value = arguments[0]; "
                           "s.dispatchEvent(new Event('change', {bubbles: true}))", value)
        H.wait(drv, "return document.querySelector('#tab-db .dbc-plot[data-hook=coop] .dbc-fig').dataset.figures === arguments[0]",
               30, ",".join(want))
    U.no_errors(drv)


def _boxes(drv, sel):
    return drv.execute_script("""return [...document.querySelectorAll(arguments[0])].map((e) => {
        const r = e.getBoundingClientRect(); return [r.left, r.top, r.right, r.bottom]; })""", sel)


def _overlap(a, b):
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def test_the_coop_legend_is_clear_of_the_mode_bar(page, served):
    drv = page
    U.reset(drv, 1280, 800)
    _calc_plots(drv, served["coop"], "coop")
    for k in range(2):
        fig = f"#tab-db .dbc-plot[data-hook=coop] .dbc-coop:nth-of-type({k + 1})"
        drv.execute_script("const g = document.querySelectorAll('#tab-db .dbc-plot[data-hook=coop] .dbc-coop')[arguments[0]]; "
                           "g.querySelector('.modebar-container, .modebar') && g.dispatchEvent(new MouseEvent('mouseover', {bubbles: true}))", k)
        legend = drv.execute_script("""const g = document.querySelectorAll('#tab-db .dbc-plot[data-hook=coop] .dbc-coop')[arguments[0]];
            const r = (e) => { const b = e.getBoundingClientRect(); return [b.left, b.top, b.right, b.bottom]; };
            return {legend: r(g.querySelector('.legend')), modebar: g.querySelector('.modebar') && r(g.querySelector('.modebar')), xtitle: r(g.querySelector('.g-xtitle')),
                    entries: g.querySelectorAll('.legend .traces').length, traces: g.data.length, fig: r(g)}""", k)
        assert legend["entries"] == legend["traces"] > 0, legend
        assert legend["modebar"] is None, legend                              # the page's figures have no mode bar
        assert legend["legend"][1] >= legend["xtitle"][3] - 1, legend            # under the axis title
        assert legend["legend"][3] <= legend["fig"][3] + 1, legend               # inside the figure
    _shot(drv, "calc_coop_legend_1280x800_light")
    U.no_errors(drv)


def test_the_map_color_bar_title_is_clear_of_the_mode_bar(page, served):
    drv = page
    U.reset(drv, 1280, 800)
    _calc_plots(drv, served["map"], "map")
    got = drv.execute_script("""const r = (e) => { const b = e.getBoundingClientRect(); return [b.left, b.top, b.right, b.bottom]; };
        return [...document.querySelectorAll('#tab-db .dbc-plot[data-hook=map] .js-plotly-plot')].map((g) => ({
            title: r(g.querySelector('.colorbar .cbtitle, .cbtitle')), modebar: g.querySelector('.modebar') && r(g.querySelector('.modebar'))}))""")
    assert got, got
    for g in got:
        assert g["modebar"] is None and g["title"], g                       # no mode bar over the color bar's title
    _shot(drv, "calc_map_bar_1280x800_light")
    U.no_errors(drv)


def _tick_fill(drv, hook):
    return drv.execute_script(f"return [...document.querySelectorAll('#tab-db .dbc-plot[data-hook={hook}] .js-plotly-plot')].map((g) => "
                              "{ const t = g.querySelector('.ytick text'); return t && getComputedStyle(t).fill; })")


@pytest.mark.parametrize("hook", ["coop", "map"])
def test_the_coop_and_map_figures_follow_a_theme_switch(page, served, hook):
    drv = page
    _calc_plots(drv, served[hook], hook)
    light = drv.execute_script("return getComputedStyle(document.body).color")
    assert set(_tick_fill(drv, hook)) == {light}
    drv.execute_script("window.__mace.settings.set('theme', 'dark')")
    dark = drv.execute_script("return getComputedStyle(document.body).color")
    assert dark != light
    try:
        H.wait(drv, f"return [...document.querySelectorAll('#tab-db .dbc-plot[data-hook={hook}] .js-plotly-plot')].every((g) => "
                    "{ const t = g.querySelector('.ytick text'); return t && getComputedStyle(t).fill === arguments[0]; })", 10, dark)
    finally:
        _shot(drv, f"calc_{hook}_light_then_dark_1280x800")      # (also at the base tree, where the wait fails)
    assert set(_tick_fill(drv, hook)) == {dark}
    drv.execute_script("window.__mace.settings.set('theme', 'light')")
    H.wait(drv, f"return [...document.querySelectorAll('#tab-db .dbc-plot[data-hook={hook}] .js-plotly-plot')].every((g) => "
                "{ const t = g.querySelector('.ytick text'); return t && getComputedStyle(t).fill === arguments[0]; })", 10, light)
    U.no_errors(drv)


def test_the_frames_hook_makes_no_sideways_scroll(page, served):
    drv = page
    U.reset(drv, 1280, 800)
    drv.execute_script("window.__mace.run('view.inspectorTab')")
    _open_db(drv)
    drv.execute_script("window.__mace.dbView.openCalc(arguments[0])", served["md"])
    H.wait(drv, "const v = document.querySelector('#tab-db .dbx-view[data-view=calc]:not([hidden])'); "
                "return v && !!v.querySelector('.dbc-tabs')", 30)
    drv.execute_script("document.querySelector('#tab-db .dbc-tabs [data-tab=Plots]').click()")
    H.wait(drv, "return !!document.querySelector('#tab-db .dbc-plot[data-hook=trajectory] .thm-h .insp-hint')", 90)
    got = drv.execute_script("""const v = document.querySelector('#tab-db .dbx-view[data-view=calc]:not([hidden])');
        const n = v.querySelector('.dbc-plot[data-hook=trajectory] .thm-h .insp-hint'), pane = v.getBoundingClientRect();
        return {sw: v.scrollWidth, cw: v.clientWidth, right: n.getBoundingClientRect().right, pane: pane.right,
                name: n.textContent, title: n.getAttribute('title'), inspector: !!document.querySelector('#inspector:not([hidden])')}""")
    _shot(drv, "calc_md_frames_insp_1280x800_light")
    assert got["inspector"], got
    assert got["name"] == "SOD_md_lmp_nvt298p15K_UFF4MOF_traj.extxyz", got
    assert got["sw"] <= got["cw"] and got["right"] <= got["pane"] + 0.5, got
    assert got["title"] and got["title"].endswith("/" + got["name"]), got
    U.no_errors(drv)


# --- captures (MACE_GUI_SHOTS): every changed figure at both sizes and both themes ---------------------------------

@pytest.mark.skipif(not os.environ.get("MACE_GUI_SHOTS"), reason="captures only (MACE_GUI_SHOTS)")
@pytest.mark.parametrize("size", [(1280, 800), (1920, 1080)])
@pytest.mark.parametrize("theme", ["light", "dark"])
def test_captures(page, served, size, theme):
    drv = page
    U.reset(drv, *size)
    drv.execute_script("window.__mace.settings.set('theme', arguments[0])", theme)
    tag = f"{size[0]}x{size[1]}_{theme}"
    for which, path in DOCS.items():
        _open_coop_doc(drv, path, titled=False)
        _shot(drv, f"cap_doc_coop_{which}_{tag}")
    for hook, cid in (("coop", served["coop"]), ("map", served["map"])):
        _calc_plots(drv, cid, hook)
        drv.execute_script(f"document.querySelector('#tab-db .dbc-plot[data-hook={hook}]').scrollIntoView()")
        _shot(drv, f"cap_calc_{hook}_{tag}")
    drv.execute_script("window.__mace.run('view.inspectorTab')")
    _open_db(drv)
    drv.execute_script("window.__mace.dbView.openCalc(arguments[0])", served["md"])
    H.wait(drv, "return !!document.querySelector('#tab-db .dbc-tabs')", 30)
    drv.execute_script("document.querySelector('#tab-db .dbc-tabs [data-tab=Plots]').click()")
    H.wait(drv, "return !!document.querySelector('#tab-db .dbc-plot[data-hook=trajectory] .thm-h')", 90)
    _shot(drv, f"cap_calc_md_frames_insp_{tag}")
    drv.execute_script("window.__mace.settings.set('theme', 'light')")
