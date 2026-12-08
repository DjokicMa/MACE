"""The Inspector's header and the transport Quantity control at the default
Inspector width (1.1.6 review), in Firefox and Chromium at 100 % and 110 %
browser zoom:

* every Inspector has a header bar (its title and the hide ×), one section or
  many; the × sits in that bar, never over a section head or a control,
  scrolled or not (it used to float, sticky, over "Plot options", "Selected
  material" and the rows below them);
* Expand All / Collapse All are shown only with two or more sections, and
  View › Inspector Sections says why they are disabled with one;
* a BOLTZTRA run's Quantity buttons (Seebeck, σ, σS, κ₀, TDF and ZT) are all
  inside the Inspector, clickable where they are drawn, with no sideways
  scrolling (ZT and TDF lay past its right edge);
* the κ_L CSV of the ZT view is found beside the run first (the run in a
  subfolder), then in the served folder.
Browser zoom: Firefox's layout.css.devPixelsPerPx, set at start (one browser
per zoom); Chromium's device scale factor. The transport cases use the
corpus (test/, read only, copied; skipped without it)."""
import shutil
import time

import pytest

import guiharness as H

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")

W, HT = 1366, 820
TRANSPORT = H.REPO_ROOT / "test" / "TRANSPORT"
STEM = "C1-RCSR-afi_optimized_TRANSPORT"
BAND = H.REPO_ROOT / "test" / "BAND"
CASES = [(b, z) for b in ("firefox", "chromium") for z in (1.0, 1.1)]


@pytest.fixture(scope="module", params=CASES, ids=[f"{b}-{round(z * 100)}pct" for b, z in CASES])
def app(request, tmp_path_factory):
    name, zoom = request.param
    tmp = tmp_path_factory.mktemp(f"inspfit_{name}_{round(zoom * 100)}")
    root = H.examples_copy(tmp)
    has_transport = TRANSPORT.is_dir()
    if has_transport:
        (root / "c").mkdir()
        for q in (".out", ".SEEBECK.dat", ".SIGMA.dat", ".SIGMAS.dat", ".KAPPA.dat", ".TDF.dat"):
            shutil.copyfile(TRANSPORT / (STEM + q), root / "c" / ("run" + q))
        (root / "c" / "kappa.csv").write_text("T,kappa_L\n100,3.0\n2000,1.0\n")
    band = sorted(BAND.glob("*.BAND.DAT"))[:1] if BAND.is_dir() else []
    if band:
        shutil.copyfile(band[0], root / "run.BAND.DAT")
    proc, base, _ = H.start_server(root, tmp / "xdg", MACE_GUI_TEST_HOOKS="1")
    drv = None
    try:
        if name == "chromium":
            drv = H.browser(name, width=W, height=HT)
        else:
            drv = H.browser(name, width=W, height=HT, prefs={"layout.css.devPixelsPerPx": str(zoom)} if zoom != 1.0 else None)
        drv.set_script_timeout(120)
        w, h = round(W / zoom), round(HT / zoom)
        if name == "chromium":
            drv.execute_cdp_cmd("Emulation.setDeviceMetricsOverride", {"width": w, "height": h, "deviceScaleFactor": zoom, "mobile": False})
        else:
            H.set_viewport(drv, w, h)
        H.load(drv, base)
        H.wait(drv, "return Math.abs(innerWidth - arguments[0]) <= 1", 10, w)
        yield drv, root, has_transport, bool(band)
    finally:
        if drv is not None:
            drv.quit()
        proc.terminate()
        proc.wait(timeout=15)


def open_path(drv, path):
    drv.execute_script("window.__mace.closeAll()")
    kind = drv.execute_async_script("const d = arguments[1]; window.__mace.open(arguments[0]).then((x) => d(x && x.kind), () => d(null))", path)
    time.sleep(0.8)
    return kind


# the × and what is drawn under it: every point of its box must hit the × itself
X_PROBE = """
const insp = document.getElementById('inspector'), x = insp.querySelector('.panel-hide[data-panel=inspector]');
if (!x) return {missing: true};
const bar = x.closest('.insp-bar, .su-head');
const r = x.getBoundingClientRect(), bad = [];
for (const fx of [0.15, 0.5, 0.85]) for (const fy of [0.15, 0.5, 0.85]) {
  const e = document.elementFromPoint(r.left + fx * r.width, r.top + fy * r.height);
  if (!e || !x.contains(e)) bad.push(e ? (e.className || e.tagName) + '' : 'nothing');
}
// no section head or control shares its box
const hits = [...insp.querySelectorAll('.insp-head, .insp-body input, .insp-body select, .insp-body button, .insp-body label, .su-head-acts button')]
  .filter((el) => { const q = el.getBoundingClientRect(); return q.width && q.height && q.left < r.right && q.right > r.left && q.top < r.bottom && q.bottom > r.top; })
  .map((el) => el.className || el.tagName);
const br = bar && bar.getBoundingClientRect();
return {bar: bar ? bar.className : null, title: bar ? (bar.querySelector('.insp-bar-title, .su-title') || {}).textContent : null,
        inBar: !!br && r.left >= br.left - 0.5 && r.right <= br.right + 0.5 && r.top >= br.top - 0.5 && r.bottom <= br.bottom + 0.5,
        bad, hits, sideways: insp.scrollWidth > insp.clientWidth + 1};
"""


def probe(drv):
    return drv.execute_script(X_PROBE)


def check_x(drv, what):
    # unscrolled first: nothing shares the ×'s box (scrolled, a section head passes under the opaque
    # bar, which the loop below checks; a caller may have scrolled to its control, and the
    # panel-context sections, Structure and Cell from the run's .out, make a plot's Inspector taller)
    drv.execute_script("document.getElementById('inspector').scrollTop = 0")
    time.sleep(0.15)
    p = probe(drv)
    assert not p.get("missing"), what
    assert p["bar"] and p["inBar"], (what, p)
    assert not p["bad"] and not p["hits"], (what, p)
    # scrolled half way and to the end: the bar stays on top (what scrolls goes under the whole opaque
    # bar, not under a floating ×), and every point of the × is still the ×
    for frac in (0.5, 1.0):
        drv.execute_script("const i = document.getElementById('inspector'); i.scrollTop = (i.scrollHeight - i.clientHeight) * arguments[0]", frac)
        time.sleep(0.15)
        p = probe(drv)
        assert p["inBar"] and not p["bad"], (what, frac, p)
        # 1.1.6: Calculation Setup's header sits under the Inspector | Setup tabs (they scroll away in the Inspector)
        assert drv.execute_script("const i = document.getElementById('inspector'), b = i.querySelector('.panel-hide').closest('.insp-bar, .su-head');"
                                  " const t = i.querySelector(':scope > .insp-tabs'), top = i.getBoundingClientRect().top;"
                                  " const under = t && Math.abs(t.getBoundingClientRect().top - top) <= 1.5 ? t.getBoundingClientRect().bottom : top;"
                                  " return Math.abs(b.getBoundingClientRect().top - top) <= 1.5 || Math.abs(b.getBoundingClientRect().top - under) <= 1.5"), (what, frac)
    drv.execute_script("document.getElementById('inspector').scrollTop = 0")
    return p


def test_every_inspector_has_a_header_bar_and_the_x_covers_nothing(app):
    drv, root, has_transport, has_band = app
    assert open_path(drv, "structures/MgO.cif") == "structure"
    H.wait(drv, "return document.querySelectorAll('#inspector .insp-section').length >= 4", 10)
    p = check_x(drv, "structure")
    assert p["title"] == "Inspector"
    assert drv.execute_script("return document.querySelectorAll('#inspector .insp-bar [data-all]').length") == 2
    # one section: the database's Selected material
    drv.execute_script("window.__mace.closeAll(); window.__mace.run('view.database')")
    H.wait(drv, "const d = window.__mace.activeDoc(); return d && d.kind === 'db'", 20)
    time.sleep(0.4)
    assert drv.execute_script("return document.querySelectorAll('#inspector .insp-section').length") == 1
    check_x(drv, "database")
    assert drv.execute_script("return document.querySelectorAll('#inspector .insp-bar [data-all]').length") == 0
    why = drv.execute_script("return window.__mace.menuReason('view.expandSections')")
    assert why and "one section" in why, why
    assert drv.execute_script("return window.__mace.menuReason('view.collapseSections')") == why
    # nothing open
    drv.execute_script("window.__mace.closeAll()")
    time.sleep(0.4)
    check_x(drv, "empty")
    # Calculation Setup: the × in its own header
    assert open_path(drv, "structures/Si.cif") == "structure"
    drv.execute_script("window.__mace.run('calc.setup')")
    H.wait(drv, "return !!document.querySelector('#inspector .su-head .panel-hide')", 30)
    H.wait(drv, "return document.querySelectorAll('#inspector .su-sec, #inspector .sf-sec').length >= 3", 30)
    check_x(drv, "setup")
    assert drv.execute_script("return window.__mace.menuReason('view.expandSections')") == ""
    drv.execute_script("window.__mace.run('calc.setup')")
    time.sleep(0.4)
    if has_band:
        assert open_path(drv, "run.BAND.DAT") == "plot"
        H.wait(drv, "const s = window.__mace.plotView && window.__mace.plotView.state(); return s && s.drawn", 60)
        check_x(drv, "band plot options")
    # hiding still works from the bar's ×, and the edge tab brings the Inspector back
    drv.execute_script("document.querySelector('#inspector .panel-hide').click()")
    H.wait(drv, "return document.getElementById('shell').classList.contains('no-inspector')", 5)
    drv.execute_script("document.querySelector('.edge-tab[data-panel=inspector]').click()")
    H.wait(drv, "return !document.getElementById('shell').classList.contains('no-inspector')", 5)
    assert not H.errors(drv), H.errors(drv)


QUANTITY = """
const insp = document.getElementById('inspector'), ir = insp.getBoundingClientRect();
return [...insp.querySelectorAll('.po-tq button')].map((b) => { const r = b.getBoundingClientRect();
  const e = document.elementFromPoint(r.left + r.width / 2, r.top + r.height / 2);
  return {label: b.textContent, html: b.innerHTML, inside: r.left >= ir.left - 0.5 && r.right <= ir.right + 0.5 && r.width > 0, hit: !!e && b.contains(e)}; });
"""


def test_transport_quantities_fit_and_the_csv_beside_the_run(app):
    drv, root, has_transport, _ = app
    if not has_transport:
        pytest.skip("test/ data corpus not present (gitignored)")
    assert open_path(drv, "c/run.SEEBECK.dat") == "plot"
    H.wait(drv, "const s = window.__mace.plotView && window.__mace.plotView.state(); return s && s.kind === 'transport' && s.drawn", 60)
    drv.execute_script("const r = document.querySelector('#inspector .po-tq'); const i = document.getElementById('inspector');"
                       " i.scrollTop += r.getBoundingClientRect().top - i.getBoundingClientRect().top - 60")
    time.sleep(0.2)
    rows = drv.execute_script(QUANTITY)
    # κ₀ and κₑ are typeset with real subscripts (labels.js SYMBOLS: κ<sub>0</sub>), as the plot's labels
    assert [r["label"] for r in rows] == ["S", "σ", "σS", "κ0", "TDF", "PF", "κe", "ZT", "L", "σ/τ", "PF/τ"]
    assert rows[3]["html"] == "κ<sub>0</sub>" and rows[6]["html"] == "κ<sub>e</sub>"
    assert all(r["inside"] and r["hit"] for r in rows), rows
    assert not drv.execute_script("const i = document.getElementById('inspector'); return i.scrollWidth > i.clientWidth + 1")
    check_x(drv, "transport plot options")
    # ZT with a κ_L CSV named as it sits beside the run (c/kappa.csv)
    drv.execute_script("document.querySelector(\"#inspector .po-tq [data-tquantity='zt']\").click()")
    H.wait(drv, "const s = window.__mace.plotView.state(); return s.drawn && s.zt && s.zt.zt_e_max", 60)
    drv.execute_script("window.__mace.plotView.setOpt({kl: 'kappa.csv'}, 'κ_L')")
    H.wait(drv, "const s = window.__mace.plotView.state(); return s.drawn && s.zt && (s.zt.zt_total_max || s.zt.error)", 60)
    z = drv.execute_script("return window.__mace.plotView.state().zt")
    assert not z["error"] and z["zt_total_max"], z
    assert "kappa.csv" in (z["kappa_l_source"] or ""), z
    hint = drv.execute_script("return document.querySelector('#po-kl').getAttribute('placeholder') + ' ' + document.querySelector('#po-kl').title")
    assert "beside the run" in hint, hint
    assert not H.errors(drv), H.errors(drv)


# ---------------------------------------------------------------- U-006 (UXR-116b 116b-03): the run card's table
SUITE = H.REPO_ROOT / "examples" / "suite"
RUN_CARDS = {"hBN_sp.out": SUITE / "3-slab-2d" / "hBN" / "SP" / "hBN_sp.out.xz",
             "SOD_opt.out": SUITE / "1-porous" / "SOD" / "OPT" / "SOD_opt.out.xz",
             "diamond_cphf.out": SUITE / "2-dense-3d" / "diamond" / "CPHF" / "diamond_cphf.out.xz"}
# a table no wider than its box, and no first cell (a label) cut
TABLE_FITS = """const t = document.querySelector(arguments[0]); if (!t) return null;
const box = t.parentElement.getBoundingClientRect(), r = t.getBoundingClientRect();
return {wide: r.width - box.width, cut: [...t.querySelectorAll('tr > td:first-child')].filter((c) => c.scrollWidth > c.clientWidth + 1)
          .map((c) => c.textContent), text: t.innerText};"""


def _size(drv, name, w, h):
    if name == "chromium":
        drv.execute_cdp_cmd("Emulation.setDeviceMetricsOverride", {"width": w, "height": h, "deviceScaleFactor": 1, "mobile": False})
    else:
        H.set_viewport(drv, w, h)
    H.wait(drv, "return Math.abs(innerWidth - arguments[0]) <= 1", 10, w)
    # the layout after the resize: two animation frames
    drv.execute_async_script("const done = arguments[0]; requestAnimationFrame(() => requestAnimationFrame(() => done(1)))")


def test_the_run_card_and_the_settings_table_fit_the_inspector(app, request):
    """hBN_sp.out and SOD_opt.out (an energy with D3/gCP and the energy without them): the Inspector never scrolls
    sideways and "without D3/gCP/SRB" is said once; the CPHF results document's Calculation settings table (the
    other user of the run card's table rule) is no wider than its box and cuts no label. 1280x800 and 1920x1080."""
    import lzma
    drv, root, _, _ = app
    name = request.node.callspec.params["app"][0]
    if request.node.callspec.params["app"][1] != 1.0:
        pytest.skip("the default zoom only: the sizes are this row's")
    (root / "suite").mkdir(exist_ok=True)
    for n, src in RUN_CARDS.items():
        if not (root / "suite" / n).exists():
            (root / "suite" / n).write_bytes(lzma.decompress(src.read_bytes()))
    # the Explorer's listing, read again: a file opens only when the listing knows it (app.js openFile)
    drv.execute_async_script("const done = arguments[0]; window.MACE.loadFiles().then(() => done(1), () => done(0))")
    try:
        for w, h in ((1280, 800), (1920, 1080)):
            _size(drv, name, w, h)
            for n in ("hBN_sp.out", "SOD_opt.out"):
                open_path(drv, f"suite/{n}")
                H.wait(drv, "return /Calculation/.test((document.querySelector('#inspector .rc-kv') || {}).textContent || '')", 60)
                card = drv.execute_script(TABLE_FITS, "#inspector .rc-kv")
                assert card["text"].lower().count("without d3/gcp/srb") == 1, (n, w, card["text"])
                assert card["wide"] <= 0.5 and not card["cut"], (n, w, card)
                assert not drv.execute_script("const i = document.getElementById('inspector'); return i.scrollWidth > i.clientWidth"), (n, w)
            open_path(drv, "suite/diamond_cphf.out")
            sel = "#inspector table.rc-kv[aria-label='Calculation settings']"
            H.wait(drv, f"return !!document.querySelector(\"{sel}\")", 180)
            t = drv.execute_script(TABLE_FITS, sel)
            assert t["wide"] <= 0.5 and not t["cut"], (w, t)
            assert not drv.execute_script("const i = document.getElementById('inspector'); return i.scrollWidth > i.clientWidth"), w
    finally:
        _size(drv, name, round(W), round(HT))
    assert not H.errors(drv), H.errors(drv)
