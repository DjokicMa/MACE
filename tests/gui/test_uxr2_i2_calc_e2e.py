"""The Database's Calculation page draws its band and DOS sections with the plot document's figure builder, in Firefox
and Chromium, through the real `mace gui` child process: the E_F line, the axis titles, the window and the trace count
of the plot document of the same file; the phonon forms in cm⁻¹; "Open as Plot" (grayed for a figure drawn from the
database); the inks after Light to Dark with the contrast sweep and axe; one sentence for a run with no plot; the
buttons of a type with its own results document and of a FREQ run's stored spectra; no mode bar on the page's figures;
the figures follow their box's width; an image document fits its pane.

Independent sources (V2): the example suite built through mace_cli (its diamond runs' outputs); what a figure must
show is the plot document's own figure of the same file in the same browser (window.__mace.plotView), and the
1.1.6 numbers (the -6 to 6 eV window, cm⁻¹ for phonons) are bandfig.js FIGURE_DEFAULTS' and mace plotting's.
"""
import json
import os
import shutil
import sqlite3
import struct
import subprocess
import sys
import zlib
from pathlib import Path

import pytest

import guiharness as H
import p4util as U

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import test_screen_rows as T  # noqa: E402

NO_PLOT = "This calculation has no plot. Its values are in the Results tab."
NOT_STORED = "Not stored in this database. Extract the output again to store the arrays and draw them here."
GONE = "The output file is not in this folder."
FROM_DB = "The run's files are not in this folder; this figure is drawn from the database."
DIAMOND = "2-dense-3d/diamond"
GDB = "G/suite/materials.db"


def _cli(cwd, *args):
    e = {k: v for k, v in os.environ.items() if k not in ("COLORTERM", "TERM", "NO_COLOR", "MACE_HOME", "PYTHONPATH")}
    e.update(MACE_SITE_CONFIG=str(cwd / "site.toml"), MACE_FOLDER_SETTINGS="none", MPLBACKEND="Agg")
    p = subprocess.run([sys.executable, str(H.REPO_ROOT / "mace_cli"), "--no-banner", *map(str, args)],
                       capture_output=True, text=True, env=e, cwd=str(cwd), timeout=1200)
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
    return p.stdout


def _png(path, w, h):
    """A plain RGB PNG of w x h pixels (zlib and struct: no imaging package)."""
    row = b"\x00" + bytes([120, 160, 200]) * w
    raw = zlib.compress(row * h, 9)

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
                     + chunk(b"IDAT", raw) + chunk(b"IEND", b""))


def _calc(db, out_name):
    with sqlite3.connect(str(db)) as conn:
        got = conn.execute("SELECT calc_id FROM calculations WHERE output_file LIKE ? ORDER BY calc_id",
                           ("%" + out_name,)).fetchall()
    assert got, out_name
    return got[0][0]


@pytest.fixture(scope="module")
def served(tmp_path_factory):
    """A (the suite's database); G (a second suite and its database, diamond's BAND, ELASTIC and IR spectrum files then
    deleted: drawn from the database, the buttons grayed); N (A with diamond's BAND arrays deleted, its DOSS failed with its arrays deleted); two
    pictures for the image document."""
    tmp = tmp_path_factory.mktemp("uxr2_i2_gui")
    root = tmp / "root"
    root.mkdir()
    _cli(root, "examples", "copy", "suite")
    _cli(root, "analyze", "--extract-properties", "suite", "--db-path", "suite/materials.db", "--register",
         "--skip-unchanged")
    a, n = root / "A", root / "N"
    T.copy_folder(root / "suite", a)
    T.copy_folder(a, n)
    # G: a suite of its own (a copied database still reads the first suite's files), its files then deleted
    gd = root / "G"
    gd.mkdir()
    _cli(gd, "examples", "copy", "suite")
    _cli(gd, "analyze", "--extract-properties", "suite", "--db-path", "suite/materials.db", "--register",
         "--skip-unchanged")
    g = gd / "suite"
    for sub in ("BAND", "ELASTIC"):
        for f in (g / DIAMOND / sub).iterdir():
            if f.is_file() and not f.name.endswith((".d3", ".d12")):
                f.unlink()
    for f in (g / DIAMOND / "FREQ").iterdir():
        if "IRSPEC" in f.name:
            f.unlink()
    ids = {k: _calc(a / "materials.db", f"/{name}") for k, name in (
        ("band", "diamond_band.out"), ("doss", "diamond_doss.out"), ("pband", "diamond_phonon_band.out"),
        ("pdos", "diamond_phonon_dos.out"), ("coop", "diamond_coop.out"), ("transport", "diamond_transport.out"),
        ("freq", "diamond_freq.out"), ("elastic", "diamond_elastic.out"), ("eos", "diamond_eos.out"),
        ("qha", "diamond_qha.out"), ("cphf", "diamond_cphf.out"), ("sp", "diamond_sp.out"), ("opt", "diamond_opt.out"),
        ("orbitals", "diamond_orbitals.out"))}
    with sqlite3.connect(str(a / "materials.db")) as conn:          # a SPOLBP chain's first run
        ids["spolbp"] = conn.execute("SELECT calc_id FROM calculations WHERE calc_type = 'SPOLBP' ORDER BY calc_id "
                                     "LIMIT 1").fetchone()[0]
    with sqlite3.connect(str(n / "materials.db")) as conn:
        conn.execute("DELETE FROM property_arrays WHERE calc_id IN (?, ?)", (ids["band"], ids["doss"]))
        conn.execute("UPDATE calculations SET status = 'failed', error_type = 'SCF_FAILED' WHERE calc_id = ?",
                     (ids["doss"],))
    gids = {k: _calc(g / "materials.db", f"/{name}") for k, name in (
        ("band", "diamond_band.out"), ("elastic", "diamond_elastic.out"), ("freq", "diamond_freq.out"))}
    _png(root / "big.png", 2400, 1600)
    _png(root / "small.png", 200, 100)
    proc, base, _ = H.start_server(root, tmp / "xdg", MACE_GUI_TEST_HOOKS="1")
    yield {"base": base, "root": root, "ids": ids, "gids": gids}
    proc.terminate()
    proc.wait(timeout=15)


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
    drv = H.firefox() if request.param == "firefox" else _chromium_or_skip()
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


def _plots(drv, db, cid, wait=True):
    """The Plots tab of ``cid`` in ``db`` (its sections drawn, or its sentence written)."""
    drv.execute_script("document.querySelectorAll('#tab-db .dbv-tr[data-id]').forEach((r) => r.remove())")
    U.open_doc(drv, db, wait_atoms=False)
    H.wait(drv, "return window.__mace.activeDoc() && window.__mace.activeDoc().path === arguments[0]", 30, db)
    H.wait(drv, "return document.querySelectorAll('#tab-db .dbv-tr[data-id]').length > 0", 60)
    drv.execute_script("window.__mace.dbView.openCalc(arguments[0])", cid)
    H.wait(drv, "const v = document.querySelector('#tab-db .dbx-view[data-view=calc]:not([hidden])'); "
                "return v && !!v.querySelector('.dbc-tabs') && !v.querySelector('.dbc .insp-hint .spinner')", 30)
    drv.execute_script("document.querySelector('#tab-db .dbc-tabs [data-tab=Plots]').click()")
    H.wait(drv, "return document.querySelector('#tab-db .dbc-body').getAttribute('aria-label') === 'Plots'", 10)
    if wait:
        H.wait(drv, "const s = [...document.querySelectorAll('#tab-db .dbc-plot[data-kind]')];"
                    "return s.length > 0 && s.every((x) => Number(x.dataset.traces || 0) > 0 || x.querySelector('.dbc-fig .muted'))", 90)


BAND_FIG = """const s = document.querySelector('#tab-db .dbc-plot[data-kind=band], #tab-db .dbc-plot[data-kind=dos]');
    const g = s.querySelector('.js-plotly-plot'), L = g._fullLayout;
    const axes = Object.keys(g.layout).filter((k) => /^[xy]axis/.test(k)).sort();
    const b = s.querySelector('.dbc-open-plot');
    return {kind: s.dataset.kind, kinds: s.dataset.kinds || null, traces: Number(s.dataset.traces), n: g.data.length,
      head: (s.querySelector('.dbc-head') || s.querySelector('h4')).textContent, source: s.dataset.source,
      fermi: (g.layout.shapes || []).filter((x) => x.line && x.line.dash === 'dot' && /^fermi/.test(x.name || '')).length,
      ytitle: ((g.layout.yaxis || {}).title || {}).text || '', yrange: L.yaxis.range,
      titles: axes.map((a) => ((g.layout[a] || {}).title || {}).text || ''),
      ticks: [...g.querySelectorAll('.ytick text, .y2tick text')].map((t) => t.textContent),
      modebar: !!s.querySelector('.modebar'),
      button: b ? {plot: b.dataset.plot, kind: b.dataset.plotKind, disabled: b.disabled, title: b.title,
                   note: b.getAttribute('aria-describedby') && (document.getElementById(b.getAttribute('aria-describedby')) || {}).textContent,
                   text: b.textContent} : null}"""

#: diamond's band and DOS runs: the section's kind, its heading, the builder's energy or frequency axis
ELECTRONIC = {"band": ("band", "Band structure"), "doss": ("dos", "Density of states")}
PHONON = {"pband": ("band", "Phonon bands"), "pdos": ("dos", "Phonon DOS")}


def _plot_doc_traces(drv, rel):
    """The plot document "Open as Plot" opened: its title and its figure's trace count with Band structure + DOS off
    (the other run's half is not this calculation's)."""
    H.wait(drv, "const d = window.__mace.activeDoc(); return d && d.kind === 'plot' && d.path === arguments[0]", 30, rel)
    H.wait(drv, "const v = window.__mace.plotView; return v && v.state() && v.state().drawn", 90)
    title = drv.execute_script("return document.querySelector('#plot-host .pv-title').textContent")
    drv.execute_script("window.__mace.plotView.setOpt({auto_pair: false}, 'one run')")
    # drawn again with the opened half alone: one panel (no second x axis of a band + DOS figure)
    H.wait(drv, "const v = window.__mace.plotView, s = v.state(), f = v.figure(); return s.drawn && s.opts.auto_pair === false "
                "&& !!f && !Object.keys(f.layout).some((k) => /^xaxis[2-9]/.test(k))", 90)
    return title, drv.execute_script("return window.__mace.plotView.figure().traces.map((t) => t.name || t.meta || '')")


@pytest.mark.parametrize("which", ["band", "doss"])
def test_the_band_and_dos_pages_draw_the_plot_documents_figure(page, served, which):
    drv = page
    kind, head = ELECTRONIC[which]
    _plots(drv, "A/materials.db", served["ids"][which])
    got = drv.execute_script(BAND_FIG)
    assert got["kind"] == kind and got["kinds"] == kind and got["head"] == head, got
    assert got["fermi"] >= 1, got                                     # the dotted E_F line
    assert got["ytitle"] == "E − E<sub>F</sub> (eV)", got
    assert got["yrange"] == pytest.approx([-6, 6], abs=1e-6), got
    assert not got["modebar"], got
    assert got["button"] and got["button"]["text"] == "Open as Plot" and not got["button"]["disabled"], got
    assert got["button"]["kind"] == kind and got["button"]["plot"], got
    U.shot(drv, f"i2_{which}_plots")
    names = drv.execute_script("return [...document.querySelectorAll('#tab-db .dbc-plot[data-kinds] .js-plotly-plot')].flatMap((g) => g.data.map((t) => t.name || t.meta || ''))")
    drv.execute_script("document.querySelector('#tab-db .dbc-open-plot').click()")
    title, doc_names = _plot_doc_traces(drv, got["button"]["plot"])
    assert got["button"]["plot"].split("/")[-1] in title, (title, got)
    assert len(doc_names) == got["traces"] == got["n"], (doc_names, names, got)
    U.no_errors(drv)


@pytest.mark.parametrize("which", ["pband", "pdos"])
def test_the_phonon_pages_draw_frequencies_in_cm1(page, served, which):
    drv = page
    kind, head = PHONON[which]
    _plots(drv, "A/materials.db", served["ids"][which])
    got = drv.execute_script(BAND_FIG)
    assert got["kind"] == kind and got["head"] == head, got
    assert got["fermi"] == 0 and not any("E<sub>F</sub>" in t for t in got["titles"]), got
    assert "Frequency (cm<sup>−1</sup>)" in got["titles"], got        # real superscripts, as markup
    if kind == "dos":
        assert "DOS (states/cm<sup>−1</sup>)" in got["titles"], got
    # diamond's optical branches end near 1,330 cm⁻¹ (the eV readers' values times PK.PHONON_UNITS["cm-1"])
    assert 1200 < got["yrange"][1] < 1600, got
    assert max(float(t.replace("−", "-").replace(",", "")) for t in got["ticks"] if t.strip()) >= 1000, got
    drv.execute_script("document.querySelector('#tab-db .dbc-open-plot').click()")
    _title, doc_names = _plot_doc_traces(drv, got["button"]["plot"])
    assert len(doc_names) == got["traces"], (doc_names, got)
    U.no_errors(drv)


def test_open_as_plot_is_grayed_for_a_figure_from_the_database(page, served):
    drv = page
    _plots(drv, GDB, served["gids"]["band"])
    got = drv.execute_script(BAND_FIG)
    assert got["source"] == "database", got
    b = got["button"]
    assert b and b["disabled"] and b["title"] == FROM_DB and b["note"] == FROM_DB and b["plot"] == "", got
    U.no_errors(drv)


CONTRAST = """const root = document.querySelector(arguments[0]); if (!root) return ['no ' + arguments[0]];
 const out = []; const c = document.createElement('canvas'); c.width = c.height = 1; const g = c.getContext('2d', {willReadFrequently: true});
 const rgba = (css) => { g.clearRect(0, 0, 1, 1); g.fillStyle = '#000'; g.fillStyle = css; g.fillRect(0, 0, 1, 1); return [...g.getImageData(0, 0, 1, 1).data]; };
 const lum = (p) => { const f = (x) => { x /= 255; return x <= 0.03928 ? x / 12.92 : ((x + 0.055) / 1.055) ** 2.4; }; return 0.2126 * f(p[0]) + 0.7152 * f(p[1]) + 0.0722 * f(p[2]); };
 for (const e of root.querySelectorAll('*')) {
   if (e.offsetParent === null || e.closest('svg') || e.closest(':disabled')) continue;
   const own = [...e.childNodes].some((n) => n.nodeType === 3 && n.textContent.trim().length > 1); if (!own) continue;
   const cs = getComputedStyle(e);
   let b = e, bg = null;
   while (b) { const px = rgba(getComputedStyle(b).backgroundColor); if (px[3] === 255) { bg = px; break; } b = b.parentElement; }
   bg = bg || rgba(getComputedStyle(document.documentElement).backgroundColor);
   const fg = rgba(cs.color), a = lum(fg), z = lum(bg), ratio = (Math.max(a, z) + 0.05) / (Math.min(a, z) + 0.05);
   const size = parseFloat(cs.fontSize), bold = Number(cs.fontWeight) >= 700;
   if (ratio < ((size >= 24 || (size >= 18.66 && bold)) ? 3 : 4.5)) out.push([Math.round(ratio * 100) / 100, e.tagName, e.className, e.textContent.trim().slice(0, 40)]);
 }
 return out;"""

INKS = """const g = document.querySelector('#tab-db .dbc-plot[data-kind=band] .js-plotly-plot');
    const c = document.createElement('canvas').getContext('2d');
    const rgb = (x) => { c.fillStyle = '#000'; c.fillStyle = x; return c.fillStyle; };
    const tick = g.querySelector('.ytick text'), line = g.querySelector('.shapelayer path');
    return {tick: rgb(getComputedStyle(tick).fill), text: rgb(window.MACE.plotVar('--text', 'band')),
            line: line ? rgb(getComputedStyle(line).stroke) : null, text2: rgb(window.MACE.plotVar('--text-2', 'band'))}"""


def _axe(drv, include):
    axe_mod = pytest.importorskip("axe_selenium_python")
    axe = axe_mod.Axe(drv)
    axe.inject()
    opts = '{"runOnly": {"type": "tag", "values": ["wcag2a", "wcag2aa", "best-practice"]}}'
    drv.set_script_timeout(120)
    res = drv.execute_async_script("const done = arguments[arguments.length - 1];"
                                   f"axe.run({json.dumps({'include': [[include]]})}, {opts})"
                                   ".then((r) => done(r), (e) => done({error: String(e)}))")
    assert "error" not in res, res
    return [(v["id"], v["impact"], [n["target"] for n in v["nodes"]][:5]) for v in res["violations"]]


def _theme(drv, t):
    drv.execute_script("window.__mace.settings.set('theme', arguments[0])", t)
    H.wait(drv, "return document.documentElement.dataset.theme === arguments[0]", 10, t)


def test_the_band_figure_follows_light_to_dark_and_reads_in_both(page, served):
    drv = page
    _plots(drv, "A/materials.db", served["ids"]["band"])
    light = drv.execute_script(INKS)
    assert light["tick"] == light["text"] and light["line"] == light["text2"], light
    region = "#tab-db .dbx-view[data-view=calc]"
    found = {}
    for t in ("dark", "light"):
        _theme(drv, t)
        H.wait(drv, "const g = document.querySelector('#tab-db .dbc-plot[data-kind=band] .js-plotly-plot'); "
                    "const c = document.createElement('canvas').getContext('2d'); const rgb = (x) => { c.fillStyle = '#000'; c.fillStyle = x; return c.fillStyle; };"
                    "const k = g && g.querySelector('.ytick text'); return !!k && rgb(getComputedStyle(k).fill) === rgb(window.MACE.plotVar('--text', 'band'))", 30)
        now = drv.execute_script(INKS)
        assert now["tick"] == now["text"] and now["line"] == now["text2"], (t, now)
        if t == "dark":
            assert now["tick"] != light["tick"], (light, now)
        assert drv.execute_script(CONTRAST, region) == [], t
        found[t] = [f for f in _axe(drv, region) if f[1] in ("serious", "critical")]
        U.shot(drv, f"i2_band_plots_{t}")
    assert found == {"dark": [], "light": []}, found
    U.no_errors(drv)


@pytest.mark.parametrize("db, which, text", [
    ("A/materials.db", "orbitals", NO_PLOT), ("A/materials.db", "spolbp", NO_PLOT), ("N/materials.db", "doss", NO_PLOT),
    ("N/materials.db", "band", NOT_STORED)], ids=["orbitals", "spolbp", "failed", "not-stored"])
def test_one_sentence_for_a_run_with_no_plot(page, served, db, which, text):
    drv = page
    _plots(drv, db, served["ids"][which], wait=False)
    body = drv.execute_script("return document.querySelector('#tab-db .dbc-body').innerText")
    assert body.strip() == text, body
    U.no_errors(drv)


#: the results document of a type whose output has one (the shell's openResults views): the button and the kind
RESULTS = {"elastic": ("Open Results", "mech"), "eos": ("Open Results", "mech"), "qha": ("Open Results", "mech"),
           "cphf": ("Open Results", "mech"), "sp": ("Open Run Analysis", "runplot"), "opt": ("Open Run Analysis", "runplot")}


@pytest.mark.parametrize("which", sorted(RESULTS))
def test_a_type_with_its_own_results_document_offers_it(page, served, which):
    drv = page
    label, kind = RESULTS[which]
    _plots(drv, "A/materials.db", served["ids"][which], wait=False)
    H.wait(drv, "return !!document.querySelector('#tab-db .dbc-body [data-results]')", 60)
    got = drv.execute_script("""const b = document.querySelector('#tab-db .dbc-body [data-results]');
        return {text: document.querySelector('#tab-db .dbc-body').innerText, label: b && b.textContent, disabled: b && b.disabled}""")
    assert got["label"] == label and not got["disabled"], got
    if which != "qha":            # QHA draws its mode table above the button
        assert got["text"].strip().startswith(NO_PLOT), got
    drv.execute_script("document.querySelector('#tab-db .dbc-body [data-results]').click()")
    H.wait(drv, "const d = window.__mace.activeDoc(); return d && d.kind === arguments[0]", 60, kind)
    d = drv.execute_script("const d = window.__mace.activeDoc(); return d.runPath || d.srcPath || d.path")
    assert d.endswith(f"diamond_{which}.out"), d
    U.no_errors(drv)


def test_the_results_button_is_grayed_when_the_output_is_gone(page, served):
    drv = page
    _plots(drv, GDB, served["gids"]["elastic"], wait=False)
    H.wait(drv, "return !!document.querySelector('#tab-db .dbc-body [data-results]')", 60)
    got = drv.execute_script("""const b = document.querySelector('#tab-db .dbc-body [data-results]');
        const n = b && document.getElementById(b.getAttribute('aria-describedby'));
        return b && {disabled: b.disabled, title: b.title, note: n && n.textContent}""")
    assert got == {"disabled": True, "title": GONE, "note": GONE}, got
    U.no_errors(drv)


def test_a_freq_page_opens_its_stored_spectra(page, served):
    drv = page
    _plots(drv, "A/materials.db", served["ids"]["freq"])
    got = drv.execute_script("""const p = [...document.querySelectorAll('#tab-db .dbc-body .dbc-more')].find((x) => /Also stored/.test(x.textContent));
        return p && {text: p.textContent, buttons: [...p.querySelectorAll('button')].map((b) => [b.textContent, b.dataset.plotKind, b.disabled]),
                     figures: document.querySelectorAll('#tab-db .dbc-body .js-plotly-plot').length}""")
    assert got and got["text"].startswith("Also stored: IR and Raman spectra"), got
    assert got["buttons"] == [["Open IR Spectrum", "ir", False], ["Open Raman Spectrum", "raman", False]], got
    assert got["figures"] == 0, got                     # no third spectrum renderer
    drv.execute_script("document.querySelector('#tab-db .dbc-body [data-plot-kind=ir]').click()")
    H.wait(drv, "const d = window.__mace.activeDoc(); return d && d.kind === 'plot' && /IRSPEC\\.DAT$/.test(d.path)", 60)
    U.reset(drv)
    _plots(drv, GDB, served["gids"]["freq"])
    gone = drv.execute_script("""const b = document.querySelector('#tab-db .dbc-body [data-plot-kind=ir]');
        const n = b && document.getElementById(b.getAttribute('aria-describedby'));
        return b && [b.disabled, b.title, n && n.textContent]""")
    assert gone == [True, GONE, GONE], gone
    U.no_errors(drv)


def test_the_pages_figures_have_no_mode_bar_and_open_as_plots(page, served):
    drv = page
    for which, hook in (("coop", "coop"), ("transport", None)):
        U.reset(drv)
        _plots(drv, "A/materials.db", served["ids"][which], wait=hook is None)
        sel = "#tab-db .dbc-plot[data-hook=coop]" if hook else "#tab-db .dbc-plot[data-kind=transport]"
        H.wait(drv, f"const s = document.querySelector('{sel}'); return s && s.querySelectorAll('.js-plotly-plot').length > 0 "
                    "&& !!s.querySelector('.dbc-open-plot') && (s.dataset.traces || (s.querySelector('.dbc-fig') || {dataset: {}}).dataset.traces)", 90)
        got = drv.execute_script(f"""const s = document.querySelector('{sel}'), b = s.querySelector('.dbc-open-plot');
            const g = [...document.querySelectorAll('#tab-db .dbc-body .js-plotly-plot')];
            return {{modebars: document.querySelectorAll('#tab-db .dbc-body .modebar').length, figs: g.length,
                    names: g.flatMap((x) => x.data.map((t) => t.name)), plot: b.dataset.plot, kind: b.dataset.plotKind, disabled: b.disabled}}""")
        assert got["figs"] > 0 and got["modebars"] == 0, got
        assert got["plot"] and not got["disabled"], got
        if which == "coop":
            # diamond's α and β curves are the same: drawn once, no β key (the plot document's rule)
            assert got["kind"] == "coop" and not any("(β)" in n for n in got["names"]), got
        drv.execute_script(f"document.querySelector('{sel} .dbc-open-plot').click()")
        H.wait(drv, "const d = window.__mace.activeDoc(); return d && d.kind === 'plot' && d.path === arguments[0]", 60, got["plot"])
    U.no_errors(drv)


WIDTHS = """return [...document.querySelectorAll('#tab-db .dbc-body .js-plotly-plot')].map((g) => [g._fullLayout.width, g.clientWidth])
    .concat([[document.querySelector('#tab-db .dbx-view[data-view=calc]').scrollWidth, document.querySelector('#tab-db .dbx-view[data-view=calc]').clientWidth]])"""


def _fits(got):
    return all(abs(a - b) <= 2 for a, b in got[:-1]) and got[-1][0] <= got[-1][1]


@pytest.mark.parametrize("which", ["band", "coop"])
def test_the_figures_take_their_boxs_width_after_layout(page, served, which):
    drv = page
    _plots(drv, "A/materials.db", served["ids"][which], wait=which == "band")
    H.wait(drv, "return document.querySelectorAll('#tab-db .dbc-body .js-plotly-plot').length > 0 && "
                "[...document.querySelectorAll('#tab-db .dbc-body .js-plotly-plot')].every((g) => !!g._fullLayout)", 90)
    H.wait(drv, "const g = [...document.querySelectorAll('#tab-db .dbc-body .js-plotly-plot')]; "
                "return g.every((x) => Math.abs(x._fullLayout.width - x.clientWidth) <= 2)", 30)
    assert _fits(drv.execute_script(WIDTHS)), drv.execute_script(WIDTHS)
    # the box narrows with no window resize (a pane opened beside it): the figures follow it
    drv.execute_script("document.querySelector('#tab-db .dbc').style.paddingRight = '240px'")
    try:
        H.wait(drv, "const g = [...document.querySelectorAll('#tab-db .dbc-body .js-plotly-plot')]; "
                    "return g.every((x) => Math.abs(x._fullLayout.width - x.clientWidth) <= 2)", 30)
        assert _fits(drv.execute_script(WIDTHS)), drv.execute_script(WIDTHS)
    finally:
        drv.execute_script("document.querySelector('#tab-db .dbc').style.paddingRight = ''")
    U.no_errors(drv)


IMG = """const i = document.querySelector('#plot-host .pv-img'), p = document.querySelector('#plot-host').getBoundingClientRect();
    const r = i.getBoundingClientRect(), s = Math.min(r.width / i.naturalWidth, r.height / i.naturalHeight);
    return {img: [r.left, r.top, r.right, r.bottom], pane: [p.left, p.top, p.right, p.bottom], scale: s,
            natural: [i.naturalWidth, i.naturalHeight], size: [r.width, r.height], fit: getComputedStyle(i).objectFit}"""


@pytest.mark.parametrize("name, w, h", [("big.png", 2400, 1600), ("small.png", 200, 100)])
def test_an_image_document_fits_its_pane(page, served, name, w, h):
    drv = page
    U.open_doc(drv, name, wait_atoms=False)
    H.wait(drv, "const i = document.querySelector('#plot-host .pv-img'); return i && !i.hidden && i.complete && i.naturalWidth > 0 "
                "&& i.getAttribute('src').includes(arguments[0])", 30, name)
    got = drv.execute_script(IMG)
    img, pane = got["img"], got["pane"]
    assert got["natural"] == [w, h], got
    assert img[0] >= pane[0] - 1 and img[1] >= pane[1] - 1 and img[2] <= pane[2] + 1 and img[3] <= pane[3] + 1, got
    if w > 1000:
        assert got["scale"] < 1 and got["fit"] == "contain", got             # drawn smaller, in its own aspect
    else:
        assert got["size"] == pytest.approx([w, h], abs=1), got               # at its own size, never larger
    U.shot(drv, f"i2_image_{name.split('.')[0]}")
    U.no_errors(drv)
