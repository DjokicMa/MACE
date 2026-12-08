"""The Database's Compare and the Calculation page's words, in Firefox and Chromium, through the real `mace gui` child
process: Compare's Plots read only the kinds each run stores ("Reading…" beside the figure meanwhile), draw each run in
one ink with its name once in the legend, give each panel its own axes, stack the panels in a narrow pane, show phonons
in cm⁻¹ and keep Plotly's mode bar on hover without its camera; Compare's column heads name the run, its code, its
method and its kind of cell, the energies of runs of different methods are one line, an academic model carries its
chip; the Calculation page names the type in words, a failure class in words, the derived values by count, the
lineage once, the normal modes' units, a slab's structure factors as a table, and prints no markup and no
empty list as text; its header's buttons keep one row on every tab at 1280 x 800; the Properties tab's run strip names the code
as the Database does.

Independent sources (V2): the example suite built through mace_cli; Compare's fields are `mace database --action
compare --json`'s (the terminal's own reading of the same rows); the plot kinds a run stores are read from its
property_arrays rows here; the words of a type and of a failure class are mace.properties.rows.calc_type_label and
mace.recovery.failure_text (the shared paths the CLI prints through).
"""
import json
import os
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

import guiharness as H
import p4util as U

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import test_screen_rows as T  # noqa: E402

TAG = "(academic license)"
ACK = "stub-model 2026-11-30T12:00:00Z"
#: the stored arrays of each plot kind Compare draws (the names mace.database.arrays stores for a band or DOS run)
KIND_ARRAYS = {"band": {"band_energies", "f25_band_energies", "phonon_band_energies"},
               "dos": {"dos_values", "f25_dos_values", "phonon_dos_values", "coop_energy"}}


def _env(cwd):
    e = {k: v for k, v in os.environ.items() if k not in ("COLORTERM", "TERM", "NO_COLOR", "MACE_HOME", "PYTHONPATH")}
    e.update(MACE_SITE_CONFIG=str(cwd / "site.toml"), MACE_FOLDER_SETTINGS="none", MPLBACKEND="Agg")
    return e


def _cli(cwd, *args):
    p = subprocess.run([sys.executable, str(H.REPO_ROOT / "mace_cli"), "--no-banner", *map(str, args)],
                       capture_output=True, text=True, env=_env(cwd), cwd=str(cwd), timeout=1200)
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
    return p.stdout


def _one(db, sql, *args):
    with sqlite3.connect(str(db)) as conn:
        got = conn.execute(sql, args).fetchone()
    assert got, (sql, args)
    return got[0]


def _by_out(db, name):
    return _one(db, "SELECT calc_id FROM calculations WHERE output_file LIKE ? ORDER BY calc_id", "%/" + name)


@pytest.fixture(scope="module")
def served(tmp_path_factory):
    """A (the suite's database) and Q (a copy of A: diamond's CRYSTAL SP run of an academic-license model, its DOSS run
    failed out of memory)."""
    tmp = tmp_path_factory.mktemp("db_compare_gui")
    root = tmp / "root"
    root.mkdir()
    _cli(root, "examples", "copy", "suite")
    _cli(root, "analyze", "--extract-properties", "suite", "--db-path", "suite/materials.db", "--register",
         "--skip-unchanged")
    a, qd = root / "A", root / "Q"
    T.copy_folder(root / "suite", a)
    T.copy_folder(a, qd)
    adb, qdb = a / "materials.db", qd / "materials.db"
    ids = {k: _by_out(adb, name) for k, name in (
        ("band", "diamond_band.out"), ("doss", "diamond_doss.out"), ("pband", "diamond_phonon_band.out"),
        ("pdos", "diamond_phonon_dos.out"), ("freq", "diamond_freq.out"), ("sp", "diamond_sp.out"))}
    ids["qe_sp"] = _one(adb, "SELECT calc_id FROM calculations WHERE material_id = 'diamond' AND calc_type = 'SP' "
                             "AND code = 'qe' ORDER BY calc_id")
    ids["md"] = _one(adb, "SELECT calc_id FROM calculations WHERE code = 'lammps' AND calc_type = 'MD' ORDER BY calc_id")
    ids["xfac2d"] = _one(adb, "SELECT c.calc_id FROM calculations c JOIN materials m ON m.material_id = c.material_id "
                              "WHERE c.calc_type = 'XFAC' AND upper(m.dimensionality) IN ('SLAB', 'POLYMER') "
                              "ORDER BY c.calc_id")
    ids["inferred"] = _one(adb, "SELECT calc_id FROM calculations WHERE flags_json LIKE '%\"lineage\": \"inferred\"%' "
                                "OR flags_json LIKE '%\"lineage\":\"inferred\"%' ORDER BY calc_id")
    # a second material's band and DOS runs (the overlay of two runs of each kind)
    ids["band2"] = _one(adb, "SELECT calc_id FROM calculations WHERE calc_type = 'BAND' AND material_id != 'diamond' "
                             "AND calc_id IN (SELECT calc_id FROM property_arrays WHERE property_name = 'band_energies') "
                             "ORDER BY material_id, calc_id")
    ids["doss2"] = _one(adb, "SELECT calc_id FROM calculations WHERE calc_type = 'DOSS' AND material_id != 'diamond' "
                             "AND calc_id IN (SELECT calc_id FROM property_arrays WHERE property_name = 'dos_values') "
                             "ORDER BY material_id, calc_id")
    with sqlite3.connect(str(qdb)) as conn:
        s = json.loads(conn.execute("SELECT settings_json FROM calculations WHERE calc_id = ?", (ids["sp"],)).fetchone()[0]
                       or "{}")
        s.update(license_tag=TAG, acknowledged=ACK)
        conn.execute("UPDATE calculations SET settings_json = ? WHERE calc_id = ?", (json.dumps(s), ids["sp"]))
        conn.execute("UPDATE calculations SET status = 'failed', error_type = 'memory_error', "
                     "error_message = 'KILLED BY SIGNAL: 9' WHERE calc_id = ?", (ids["doss"],))
    out = Path(_one(adb, "SELECT output_file FROM calculations WHERE calc_id = ?", ids["qe_sp"]))
    md = Path(_one(adb, "SELECT output_file FROM calculations WHERE calc_id = ?", ids["md"]))
    rel = lambda p: str((p if p.is_absolute() else a / p).resolve().relative_to(root.resolve()))  # noqa: E731
    proc, base, _ = H.start_server(root, tmp / "xdg", MACE_GUI_TEST_HOOKS="1")
    yield {"base": base, "root": root, "ids": ids, "adb": adb, "qdb": qdb, "qe_out": rel(out), "md_out": rel(md)}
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


def _db(drv, db):
    """``db`` open in the Database view (its rows listed); already the open document: left as it is."""
    if drv.execute_script("const d = window.__mace.activeDoc(); return !!d && d.path === arguments[0]", db):
        return
    drv.execute_script("document.querySelectorAll('#tab-db .dbv-tr[data-id]').forEach((r) => r.remove())")
    U.open_doc(drv, db, wait_atoms=False)
    H.wait(drv, "return window.__mace.activeDoc() && window.__mace.activeDoc().path === arguments[0]", 30, db)
    H.wait(drv, "return document.querySelectorAll('#tab-db .dbv-tr[data-id]').length > 0", 60)


def _calc(drv, db, cid, tab=None):
    """The Calculation page of ``cid`` in ``db`` (its values read), on ``tab``."""
    _db(drv, db)
    drv.execute_script("window.__mace.dbView.openCalc(arguments[0])", cid)
    H.wait(drv, "const v = document.querySelector('#tab-db .dbx-view[data-view=calc]:not([hidden])'); "
                "return v && !!v.querySelector('.dbc-tabs') && !v.querySelector('.dbc .insp-hint .spinner')", 30)
    H.wait(drv, "const c = document.querySelector('#tab-db .dbc-count'); return !!c || "
                "document.querySelector('#tab-db .dbc-body').getAttribute('aria-label') !== 'Results'", 60)
    if tab:
        drv.execute_script("document.querySelector(`#tab-db .dbc-tabs [data-tab=${arguments[0]}]`).click()", tab)
        H.wait(drv, "return document.querySelector('#tab-db .dbc-body').getAttribute('aria-label') === arguments[0]", 10, tab)


def _compare(drv, db, ids, tab="Values"):
    _db(drv, db)
    drv.execute_script("window.__mace.dbView.compare(arguments[0])", ids)
    H.wait(drv, "const t = document.querySelector('#tab-db .dbcmp [data-tab=Values]'); "
                "if (t && t.getAttribute('aria-selected') !== 'true') t.click(); "
                "return [...document.querySelectorAll('#tab-db .dbcmp-table thead [data-calc]')].map((b) => "
                "b.dataset.calc).join() === arguments[0]", 30, ",".join(ids))
    if tab != "Values":
        drv.execute_script("document.querySelector(`#tab-db .dbcmp [data-tab=${arguments[0]}]`).click()", tab)


def _cli_compare(served, db, ids):
    return json.loads(_cli(served["root"], "database", "--action", "compare", "--calcs", ",".join(ids), "--json",
                           "--db-path", db))


def _drawn(drv):
    H.wait(drv, "const f = document.querySelector('#tab-db .dbcmp-fig'); return f && Number(f.dataset.traces || 0) > 0",
           90)


FIG = """const g = document.querySelector('#tab-db .dbcmp-fig'), L = g._fullLayout;
    const axes = Object.keys(g.layout).filter((k) => /^[xy]axis\\d*$/.test(k)).sort();
    const box = (sel) => [...g.querySelectorAll(sel)].map((t) => { const r = t.getBoundingClientRect(); return [r.left, r.top, r.right, r.bottom]; });
    return {grid: g.layout.grid, height: L.height, width: g.clientWidth, panels: g.dataset.panels, stacked: g.dataset.stacked,
      axes: Object.fromEntries(axes.map((a) => [a, {domain: L[a].domain, title: ((g.layout[a] || {}).title || {}).text || '', range: L[a].range}])),
      traces: g.data.map((t) => ({name: t.name, color: (t.line || {}).color, legend: t.showlegend !== false, group: t.legendgroup, y: t.yaxis})),
      legend: [...g.querySelectorAll('.legendtext')].map((t) => t.textContent),
      y1: box('.yaxislayer-above .ytick text'), y2: box('.yaxislayer-above .y2tick text'),
      config: {bar: g._context.displayModeBar, remove: g._context.modeBarButtonsToRemove || []},
      modebar: box('.modebar'), legendbox: box('.legend .traces')}"""


def _overlap(a, b):
    return any(p[0] < q[2] and q[0] < p[2] and p[1] < q[3] and q[1] < p[3] for p in a for q in b)


# --- Compare's Plots -------------------------------------------------------------------------------------------------

def test_compare_plots_read_only_the_kinds_each_run_stores_and_say_reading(page, served):
    """A BAND run and a DOSS run: one ask each (the band of the one, the DOS of the other), every answer found, and
    "Reading…" beside the figure (never inside it) while the asks are held."""
    drv = page
    ids = [served["ids"]["band"], served["ids"]["doss"]]
    _compare(drv, "A/materials.db", ids)
    drv.execute_script("""window.__asks = []; window.__answers = []; let go; window.__hold = new Promise((r) => { go = r; });
        const f0 = window.fetch; window.__go = () => { go(); window.fetch = f0; };
        window.fetch = async (...a) => { const u = String(a[0]); if (!u.includes('db/x/plot')) return f0(...a);
          window.__asks.push(u); await window.__hold; const r = await f0(...a); window.__answers.push(r.status); return r; };""")
    try:
        drv.execute_script("document.querySelector('#tab-db .dbcmp [data-tab=Plots]').click()")
        # every ask is made before the first answer (the asks of one figure go out together)
        H.wait(drv, "return window.__asks.length >= 2", 30)
        held = drv.execute_script("""const f = document.querySelector('#tab-db .dbcmp-fig');
            const r = [...document.querySelectorAll('#tab-db .dbcmp-body > *')].find((x) => x !== f && /Reading/.test(x.textContent));
            return {reading: r ? r.textContent.trim() : null, inside: f.textContent.trim(), sibling: !!r && r.parentElement === f.parentElement}""")
        U.shot(drv, "dbcmp_compare_reading")
    finally:                                # the held answers go on and the page's own fetch is back
        drv.execute_script("window.__go()")
    _drawn(drv)
    asks = drv.execute_script("return window.__asks.map((u) => Object.fromEntries(new URLSearchParams(u.split('?')[1])))")
    answers = drv.execute_script("return window.__answers")
    gone = drv.execute_script("return !![...document.querySelectorAll('#tab-db .dbcmp-body > *')].find((x) => /Reading/.test(x.textContent))")
    assert held == {"reading": "Reading…", "inside": "", "sibling": True}, held
    with sqlite3.connect(str(served["adb"])) as conn:
        stored = {c: {r[0] for r in conn.execute("SELECT property_name FROM property_arrays WHERE calc_id = ?", (c,))}
                  for c in ids}
    want = sorted((c, k) for c in ids for k, names in KIND_ARRAYS.items() if stored[c] & names)
    assert sorted((x["calc"], x["kind"]) for x in asks) == want, (asks, want)
    assert answers and all(s == 200 for s in answers), answers
    assert not gone
    U.no_errors(drv)


def test_compare_s_payload_names_each_run_s_plot_kinds(served):
    """db/x/compare: each calculation's `plots` is the kinds its stored arrays draw (read here from property_arrays)."""
    ids = [served["ids"]["band"], served["ids"]["doss"], served["ids"]["sp"]]
    st, _, doc = U.req(served["base"], "api/db/x/compare?path=A/materials.db&calcs=" + ",".join(ids))
    assert st == 200, doc
    with sqlite3.connect(str(served["adb"])) as conn:
        for c in doc["calcs"]:
            names = {r[0] for r in conn.execute("SELECT property_name FROM property_arrays WHERE calc_id = ?",
                                                (c["calc_id"],))}
            assert set(k for k in c["plots"] if k in KIND_ARRAYS) == {k for k, n in KIND_ARRAYS.items() if names & n}, c
    assert "band" in doc["calcs"][0]["plots"] and "dos" in doc["calcs"][1]["plots"], doc["calcs"]


def test_compare_plots_one_ink_per_run_own_axes_and_stacked_when_narrow(page, served):
    drv = page
    U.reset(drv, 1920, 1200)
    i = served["ids"]
    ids = [i["band"], i["band2"], i["doss"], i["doss2"]]
    cli = _cli_compare(served, "A/materials.db", ids)
    _compare(drv, "A/materials.db", ids, "Plots")
    _drawn(drv)
    got = drv.execute_script(FIG)
    U.shot(drv, "dbcmp_compare_plots_1920")
    assert got["grid"]["pattern"] == "independent" and got["panels"] == "band:electronic dos:electronic", got["grid"]
    assert got["height"] >= 420 and got["stacked"] == "false", got
    x1, x2 = got["axes"]["xaxis"]["domain"], got["axes"]["xaxis2"]["domain"]
    assert x1[1] < x2[0], (x1, x2)                                       # side by side
    assert not _overlap(got["y1"], got["y2"]) and got["y1"] and got["y2"], got
    assert got["axes"]["yaxis"]["title"] == "E − E<sub>VBM</sub> (eV)" and got["axes"]["xaxis2"]["title"] == "E − E<sub>F</sub> (eV)"
    assert got["axes"]["yaxis2"]["title"], got["axes"]                   # the DOS panel's y axis says what it is
    heads = [c["head"] for c in cli["calcs"]]
    by = {}
    for t in got["traces"]:
        by.setdefault(t["name"], set()).add(t["color"])
    assert sorted(by) == sorted(heads) and all(len(v) == 1 for v in by.values()), by     # one ink per run
    assert len({next(iter(v)) for v in by.values()}) == len(heads), by                  # inks differ
    assert sorted(got["legend"]) == sorted(heads), got["legend"]                         # each run once
    # the mode bar on hover (a browser without a hover pointer shows it always: plotly's own rule), no camera, and
    # never over the legend (the legend is under the axes)
    assert got["config"]["bar"] in ("hover", True) and "toImage" in got["config"]["remove"], got["config"]
    assert not _overlap(got["modebar"], got["legendbox"]), (got["modebar"], got["legendbox"])
    # a narrow pane: the panels stack, bands over DOS, each across the figure
    drv.execute_script("document.querySelector('#tab-db .dbcmp-fig').style.width = '700px'")
    H.wait(drv, "return document.querySelector('#tab-db .dbcmp-fig').dataset.stacked === 'true'", 30)
    H.wait(drv, "const g = document.querySelector('#tab-db .dbcmp-fig'); return !!g._fullLayout && g._fullLayout.width <= 702", 30)
    narrow = drv.execute_script(FIG)
    U.shot(drv, "dbcmp_compare_plots_stacked")
    y1, y2 = narrow["axes"]["yaxis"]["domain"], narrow["axes"]["yaxis2"]["domain"]
    assert y2[1] < y1[0], (y1, y2)                                       # bands above the DOS
    assert narrow["axes"]["xaxis"]["domain"] == narrow["axes"]["xaxis2"]["domain"], narrow["axes"]
    assert narrow["height"] >= 420, narrow
    U.no_errors(drv)


def test_compare_draws_phonons_in_cm1(page, served):
    drv = page
    _compare(drv, "A/materials.db", [served["ids"]["pband"], served["ids"]["pdos"]], "Plots")
    _drawn(drv)
    got = drv.execute_script(FIG)
    assert got["panels"] == "band:phonon dos:phonon", got
    assert got["axes"]["yaxis"]["title"] == "Frequency (cm<sup>−1</sup>)", got["axes"]
    assert got["axes"]["xaxis2"]["title"] == "Frequency (cm<sup>−1</sup>)", got["axes"]
    # diamond's optical branches end near 1,330 cm⁻¹ (the eV readers' values times plotkit's PHONON_UNITS["cm-1"])
    assert 1200 < got["axes"]["yaxis"]["range"][1] < 1600, got["axes"]["yaxis"]
    U.no_errors(drv)


# --- Compare's Values: heads, energies, the academic chip ------------------------------------------------------------

def test_compare_heads_the_energy_line_and_the_academic_chip(page, served):
    from mace.properties import rows
    drv = page
    ids = [served["ids"]["sp"], served["ids"]["qe_sp"]]
    cli = _cli_compare(served, "Q/materials.db", ids)
    _compare(drv, "Q/materials.db", ids)
    heads = drv.execute_script("""return [...document.querySelectorAll('#tab-db .dbcmp-table thead th[scope=col]')].slice(1).map((th) => ({
        run: th.querySelector('[data-calc]').textContent, method: th.querySelector('.dbcmp-method').innerText.trim(),
        cell: (th.querySelector('.dbcmp-cell') || {}).textContent || null,
        chip: [...th.querySelectorAll('.chip.db-acad')].map((c) => [c.textContent, c.title])}))""")
    body = drv.execute_script("""return [...document.querySelectorAll('#tab-db .dbcmp-table tbody tr')].slice(0, 2).map((tr) => tr.innerText.trim())
        .concat([[...document.querySelectorAll('#tab-db .dbcmp-table td')].filter((t) => /not comparable/.test(t.textContent)).length])""")
    U.shot(drv, "dbcmp_compare_heads_methods")
    want = []
    for c in cli["calcs"]:
        acad = c.get("academic")
        want.append({"run": f"{c['material_id']} · {rows.calc_type_label(c['calc_type'])} · {c['code_name']}",
                     "method": c["method_name"] + (" Academic" if acad else ""), "cell": c["cell_kind"],
                     "chip": [["Academic", f"Academic-license model; acknowledged {acad['date']}."]] if acad else []})
    assert cli["calcs"][0]["academic"] == {"date": "2026-11-30"} and not cli["calcs"][1].get("academic"), cli["calcs"]
    assert heads == want, (heads, want)
    assert cli["energy_note"] and body == ["Energy", cli["energy_note"], 0], (body, cli["energy_note"])
    # the Calculation page: the chip after the method; "Compare…" says what it does
    _calc(drv, "Q/materials.db", ids[0])
    line = drv.execute_script("const l = document.querySelector('#tab-db .dbc .dbc-line'); return [l.innerText, "
                              "[...l.querySelectorAll('.chip.db-acad')].map((c) => c.textContent)]")
    title = drv.execute_script("return document.querySelector('#tab-db .dbc [data-act=compare]').title")
    assert f"{cli['calcs'][0]['method_name']} Academic" in line[0] and TAG not in line[0] and line[1] == ["Academic"], line
    assert title == "Compare with other runs of this material…", title
    U.no_errors(drv)


# --- the Calculation page's words -------------------------------------------------------------------------------------

def test_the_page_names_the_type_in_words(page, served):
    from mace.properties import rows
    drv = page
    _calc(drv, "A/materials.db", served["ids"]["band"])
    title = drv.execute_script("return document.querySelector('#tab-db .dbc .dbm-title').textContent")
    assert title == f"{rows.calc_type_label('BAND')} · diamond_band.out", title
    U.no_errors(drv)


def test_a_failure_class_in_words(page, served):
    from mace.recovery import failure_text
    drv = page
    _calc(drv, "Q/materials.db", served["ids"]["doss"])
    st, _, doc = U.req(served["base"], f"api/db/x/calc?path=Q/materials.db&calc={served['ids']['doss']}")
    rec = " Recorded by Update from Folder…; MACE did not track this run." if doc["calc"]["recorded"] else ""
    line = drv.execute_script("return document.querySelector('#tab-db .dbc .dbc-status').innerText")
    assert line == f"Failed: {failure_text.sentence('memory_error')}. KILLED BY SIGNAL: 9.{rec}", line
    assert "memory_error" not in line
    U.no_errors(drv)


def test_the_derived_values_by_count_and_the_lineage_once(page, served):
    drv = page
    cid = served["ids"]["inferred"]
    st, _, doc = U.req(served["base"], f"api/db/x/calc?path=A/materials.db&calc={cid}")
    assert st == 200 and doc["lineage_note"], doc.get("lineage_note")
    _calc(drv, "A/materials.db", cid)
    H.wait(drv, "return /values/.test(document.querySelector('#tab-db .dbc-count').textContent)", 60)
    # the line's words but the run's file name (its source, said once)
    count = drv.execute_script("const c = document.querySelector('#tab-db .dbc-count'), d = c.querySelector('.dbc-derived'), "
                               "s = c.querySelector('.dbc-src'); "
                               "return [c.textContent.replace(s ? s.textContent : '', ''), d ? d.textContent : null, d ? d.title : null]")
    n = doc["derived_count"]
    if n:
        assert count[1] == f"{n} derived {'value' if n == 1 else 'values'}", count
        assert count[2] == ", ".join(doc["derived_names"]), count
        assert not any(("_" in w) for w in count[0].split()), count     # no stored key in the line
    else:
        assert count[1] is None and "derived" not in count[0], count
    head = drv.execute_script("return [...document.querySelectorAll('#tab-db .dbc .dbc-line')].map((l) => l.innerText).join(' | ')")
    assert "Lineage: inferred (from file names and times)" in head and head.count("inferred") == 1, head
    U.shot(drv, "dbcmp_calc_lineage_header")
    drv.execute_script("document.querySelector('#tab-db .dbc-tabs [data-tab=Provenance]').click()")
    H.wait(drv, "return document.querySelector('#tab-db .dbc-body').getAttribute('aria-label') === 'Provenance'", 10)
    prov = drv.execute_script("return document.querySelector('#tab-db .dbc-body').innerText")
    assert prov.count("inferred") == 1, prov
    U.no_errors(drv)


def test_the_normal_modes_table_heads_and_its_zero_modes(page, served):
    drv = page
    cid = served["ids"]["freq"]
    st, _, d = U.req(served["base"], f"api/db/x/plot?path=A/materials.db&calc={cid}&kind=modes")
    assert st == 200 and d["modes"], d
    _calc(drv, "A/materials.db", cid, "Plots")
    H.wait(drv, "return document.querySelectorAll('#tab-db .dbc-modes tbody tr').length > 0", 60)
    got = drv.execute_script("const t = document.querySelector('#tab-db .dbc-plot[data-kind=modes] .dbc-modes'); return ["
                             "[...t.querySelectorAll('thead th')].map((x) => x.textContent), "
                             "[...t.querySelectorAll('tbody tr')].map((tr) => [...tr.children].map((x) => x.textContent))]")
    assert got[0] == ["#", "cm⁻¹", "Irrep", "IR (km/mol)", "Raman (arb. units)", "Active"], got[0]
    zero = [k for k, m in enumerate(d["modes"]) if abs(float(m["freq"] or 0)) < 1]
    assert zero, d["modes"]
    for k, m in enumerate(d["modes"]):
        act = "—" if k in zero else (" · ".join(w for w, on in (("IR", m["ir_active"]), ("Raman", m["raman_active"])) if on) or "silent")
        assert got[1][k][5] == act, (k, got[1][k], m)
    U.no_errors(drv)


def test_a_slab_s_structure_factors_are_a_table(page, served):
    drv = page
    cid = served["ids"]["xfac2d"]
    st, _, d = U.req(served["base"], f"api/db/x/plot?path=A/materials.db&calc={cid}&kind=xfac")
    assert st == 200 and d["powder"] is False and d["table"], d
    _calc(drv, "A/materials.db", cid, "Plots")
    H.wait(drv, "return !!document.querySelector('#tab-db .dbc-plot[data-hook=xfac] table')", 60)
    got = drv.execute_script("const s = document.querySelector('#tab-db .dbc-plot[data-hook=xfac]'); return ["
                             "[...s.querySelectorAll('thead th')].map((x) => x.textContent), s.querySelectorAll('tbody tr').length, "
                             "s.querySelector('.dbc-cap').textContent]")
    assert got == [["h", "k", "l", "|F|"], len(d["table"]), d["note"]], got
    U.no_errors(drv)


#: a text node that prints plot markup as text, an empty list as "[]", or "list of 0 items"
RAW = """const out = []; const w = document.createTreeWalker(document.querySelector(arguments[0]), NodeFilter.SHOW_TEXT);
    for (let n = w.nextNode(); n; n = w.nextNode()) { const t = n.textContent.trim();
      if (/<\\/?(sub|sup)>|&lt;|&gt;/.test(t) || t === '[]' || t === '{}' || /list of 0 items/.test(t)) out.push(t.slice(0, 80)); }
    return out"""


def test_no_markup_or_empty_list_as_text(page, served):
    drv = page
    i = served["ids"]
    seen = {}
    for which in ("sp", "qe_sp", "md", "freq", "band", "inferred"):
        for tab in ("Results", "Settings", "Provenance"):
            _calc(drv, "A/materials.db", i[which], tab)
            if tab == "Results":
                H.wait(drv, "return /values/.test((document.querySelector('#tab-db .dbc-count') || {}).textContent || '')", 60)
            bad = drv.execute_script(RAW, "#tab-db .dbc")
            if bad:
                seen[f"{which}/{tab}"] = bad
    _compare(drv, "A/materials.db", [i["sp"], i["qe_sp"]])
    bad = drv.execute_script(RAW, "#tab-db .dbcmp")
    if bad:
        seen["compare"] = bad
    assert seen == {}, seen
    U.no_errors(drv)


ACTS = """return [...document.querySelectorAll('#tab-db .dbc .dbm-acts > button')].map((b) => {
    const r = b.getBoundingClientRect(); return [Math.round(r.top), Math.round(r.left)]; })"""


def test_the_header_buttons_keep_one_row_on_every_tab(page, served):
    drv = page
    U.reset(drv, 1280, 800)
    _calc(drv, "A/materials.db", served["ids"]["sp"])
    got = {}
    for tab in ("Results", "Plots", "Settings", "Provenance", "Files"):
        drv.execute_script("document.querySelector(`#tab-db .dbc-tabs [data-tab=${arguments[0]}]`).click()", tab)
        H.wait(drv, "return document.querySelector('#tab-db .dbc-body').getAttribute('aria-label') === arguments[0]", 10, tab)
        if tab == "Results":
            H.wait(drv, "return /values/.test((document.querySelector('#tab-db .dbc-count') || {}).textContent || '')", 60)
        got[tab] = drv.execute_script(ACTS)
        U.shot(drv, f"dbcmp_calc_header_{tab.lower()}_1280")
    assert all(len(v) == 4 for v in got.values()), got
    assert all(len({t for t, _l in v}) == 1 for v in got.values()), got          # one row on each tab
    assert len({tuple(map(tuple, v)) for v in got.values()}) == 1, got                      # the same place on every tab
    U.no_errors(drv)


# --- the Properties tab ------------------------------------------------------------------------------------------------

PANE = ".bottom-pane.properties"


def _properties(drv, rel, what):
    """``rel`` opened as text (the Properties tab's entry point for an output) and the tab shown, until ``what``."""
    drv.execute_script("document.querySelector('.shell').style.setProperty('--h-bottom', '420px')")
    drv.execute_async_script("const done = arguments[1]; window.__mace.openAsText(arguments[0]).then(() => done(1), () => done(0))", rel)
    drv.execute_script("document.querySelector('.bottom-tab[data-bottom=properties]').click()")
    H.wait(drv, f"return document.querySelector('{PANE}').classList.contains('active')", 10)
    try:
        H.wait(drv, what, 60)
    except AssertionError:
        raise AssertionError(f"{rel}: " + str(drv.execute_script(f"const p = document.querySelector('{PANE}'); "
                                                                 "return [window.__mace.activeDoc() && window.__mace.activeDoc().path, p.innerText.slice(0, 400)]")))


def test_the_run_strip_names_the_code_as_the_database_does(page, served):
    drv = page
    cid = served["ids"]["qe_sp"]
    st, _, doc = U.req(served["base"], f"api/db/x/calc?path=A/materials.db&calc={cid}")
    _properties(drv, served["qe_out"], f"return /Code/.test((document.querySelector('{PANE} .prp-run-item') || {{}}).textContent || '')")
    H.wait(drv, f"return !/^Code QE/.test(document.querySelector('{PANE} .prp-run-item').textContent)", 30)
    item = drv.execute_script(f"return document.querySelector('{PANE} .prp-run-item').textContent")
    U.shot(drv, "dbcmp_properties_run_strip")
    assert item == f"Code {doc['calc']['code_label']}", (item, doc["calc"]["code_label"])
    assert item.startswith("Code Quantum ESPRESSO"), item
    U.no_errors(drv)
