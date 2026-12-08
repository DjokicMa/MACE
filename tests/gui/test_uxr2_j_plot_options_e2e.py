"""The plot documents' menus and options (UXR-G2b G2b-11, G2b-12, G2b-18, G2b-20, G2b-21, G2b-33), on the real
``mace gui`` with ``tests/data/spin_fe`` (a spin-polarized band structure and its DOS, no run output beside them) and
the example suite's diamond COOP run, in Firefox and Chromium:

U-121  Traces ▾ of a COOP offers no DOS item; on a spin-polarized band plot Band style is grayed with the tooltip (its
       accessible description) "Spin-polarized: one line per spin.";
U-122  with Units ▾ at Ha, the Inspector's Energy from / to and Fermi shift show and take Ha (the options stay eV);
U-123  ⋯ Plot Options: the zoom's boxes sit under a heading "Zoom" with the rows "x" and "Energy"; Reference ▾'s
       "Auto (vacuum with the POTC files, else the Fermi level)" is whole;
U-124  Style ▾ › Background › Custom… and Color pair › Custom… open the color picker, and the color picked is the
       plot's (one change);
U-125  Export ▾ › "Publication Figure" (no "…"), its tooltip "The figure mace plotting writes for this plot (SVG), in
       this plot's style";
U-126  the Brillouin zone block reads "No Brillouin zone: no CRYSTAL output beside fe_band.BAND.DAT to read the cell
       from." (no "not found:")."""
import lzma
import os
import shutil
import time

import pytest

import guiharness as H
import p4util as U

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("plotly")

BROWSERS = ("firefox", "chromium")
FE = H.REPO_ROOT / "tests" / "data" / "spin_fe"
COOP = H.REPO_ROOT / "examples" / "suite" / "2-dense-3d" / "diamond" / "COOP"
SPIN = "Spin-polarized: one line per spin."


@pytest.fixture(scope="module", params=BROWSERS)
def app(request, tmp_path_factory):
    tmp = tmp_path_factory.mktemp(f"uxr2j_opts_{request.param}")
    root = tmp / "root"
    (root / "fe").mkdir(parents=True)
    (root / "COOP").mkdir()
    for f in ("fe_band.BAND.DAT", "fe_band.d3", "fe_doss.DOSS.DAT", "fe_doss.d3"):
        shutil.copyfile(FE / f, root / "fe" / f)
    for f in ("diamond_coop.f25", "diamond_coop.d3", "diamond_coop.out"):
        if (COOP / f).exists():
            shutil.copyfile(COOP / f, root / "COOP" / f)
        else:
            (root / "COOP" / f).write_bytes(lzma.decompress((COOP / (f + ".xz")).read_bytes()))
    # written an hour ago: a file changed in the last 10 s whose parse fails reads as still being written
    old = time.time() - 3600
    for p in root.rglob("*"):
        if p.is_file():
            os.utime(p, (old, old))
    proc, base, _ = H.start_server(root, tmp / "xdg", MACE_GUI_TEST_HOOKS="1")
    drv = None
    try:
        drv = H.browser(request.param, width=1280, height=800)
        drv.set_script_timeout(120)
        H.load(drv, base)
        H.set_viewport(drv, 1280, 800)
        yield drv
    finally:
        if drv is not None:
            drv.quit()
        proc.terminate()
        proc.wait(timeout=15)


def show(drv, path):
    close(drv)
    drv.execute_script("window.__mace.closeAll(); Object.keys(localStorage).filter((k) => k.startsWith('mace.gui.plot.')).forEach((k) => localStorage.removeItem(k))")
    r = drv.execute_async_script("const done = arguments[arguments.length - 1];"
                                 "window.__mace.open(arguments[0]).then((d) => done(d && d.kind), (e) => done('ERR ' + e))", path)
    assert not str(r).startswith("ERR"), r
    H.wait(drv, "const v = window.__mace.plotView, s = v && v.state(); return !!(s && s.drawn) && v.el().dataset.drawn === arguments[0] && !v.el().__fitting", 60, path)


def open_menu(drv, sel):
    close(drv)
    drv.execute_script("document.querySelector(arguments[0]).click()", f"#plot-host {sel}")
    H.wait(drv, "return !!document.querySelector('.pk-menu, .pk-pop')", 10, sel)
    return drv.execute_script("return [...document.querySelectorAll('.pk-menu button')].map((b) => ({v: b.dataset.v, text: b.textContent.trim(), "
                              "disabled: b.disabled, title: b.getAttribute('title'), desc: b.getAttribute('aria-description'), color: getComputedStyle(b).color}))")


def close(drv):
    """A press outside the open menu or popover closes it (plotkit's own way: its state follows)."""
    drv.execute_script("if (document.querySelector('.pk-menu, .pk-pop')) document.body.dispatchEvent(new PointerEvent('pointerdown', {bubbles: true}))")


def test_traces_of_a_coop_offer_no_dos_item(app):
    drv = app
    show(drv, "COOP/diamond_coop.f25")
    has = drv.execute_script("return !!document.querySelector('#plot-host .pk-cat[data-cat=traces]')")
    items = open_menu(drv, ".pk-cat[data-cat=traces]") if has else []
    close(drv)
    dos = [i["v"] for i in items if i["v"].split(":")[0] in ("dos", "dspin", "dtotal", "dsmooth", "dsigma")]
    assert not dos, dos
    U.no_errors(drv)


def test_band_style_is_grayed_on_a_spin_polarized_band_plot(app):
    drv = app
    show(drv, "fe/fe_band.BAND.DAT")
    items = open_menu(drv, ".pk-cat[data-cat=traces]")
    close(drv)
    bs = [i for i in items if i["v"].startswith("bstyle:")]
    # the title is the tooltip and, the name being the item's text, its accessible description (HTML-AAM); no
    # aria-description (not in ARIA 1.2: axe's aria-valid-attr)
    assert bs and all(i["disabled"] and i["title"] == SPIN and i["desc"] is None for i in bs), bs
    on = [i for i in items if i["v"] == "bdash" and not i["disabled"]]
    # grayed: drawn dimmer than the live items
    assert on and all(i["color"] != on[0]["color"] for i in bs), (on, bs)
    U.no_errors(drv)


def test_energy_rows_follow_the_unit_shown(app):
    drv = app
    show(drv, "fe/fe_band.BAND.DAT")
    open_menu(drv, ".pk-units")
    drv.execute_script("document.querySelector(\".pk-menu [data-v='Ha']\").click()")
    H.wait(drv, "return window.__mace.plotView.state().opts.unit === 'Ha' && !!document.getElementById('po-emin')", 20, "Ha")
    H.wait(drv, "const u = document.getElementById('po-emin').closest('.po-row').querySelector('.po-u'); return u && u.textContent === 'Ha'", 20, "Ha rows")
    rows = drv.execute_script("const r = (id) => { const i = document.getElementById(id); return [Number(i.value), i.closest('.po-row').querySelector('.po-u').textContent]; };"
                              "return [r('po-emin'), r('po-emax'), r('po-shift')]")
    assert rows[0][0] == pytest.approx(-6 / 27.211386, abs=1e-5) and rows[1][0] == pytest.approx(6 / 27.211386, abs=1e-5), rows
    assert [u for _, u in rows] == ["Ha", "Ha", "Ha"], rows
    drv.execute_script("const i = document.getElementById('po-emin'); i.value = '-0.1'; i.dispatchEvent(new Event('change', {bubbles: true}))")
    H.wait(drv, "return Math.abs(window.__mace.plotView.state().opts.emin + 2.7211386) < 1e-4", 20, "emin in eV")
    assert drv.execute_script("return Number(document.getElementById('po-emin').value)") == pytest.approx(-0.1, abs=1e-9)
    open_menu(drv, ".pk-units")
    drv.execute_script("document.querySelector(\".pk-menu [data-v='eV']\").click()")
    H.wait(drv, "return window.__mace.plotView.state().opts.unit === 'eV'", 20, "eV")
    U.no_errors(drv)


def test_zoom_heading_and_a_whole_reference_choice(app):
    drv = app
    show(drv, "fe/fe_band.BAND.DAT")
    open_menu(drv, ".pk-more")
    pop = drv.execute_script("const p = document.querySelector('.pk-pop'); const heads = [...p.querySelectorAll('.pk-head')].map((h) => h.textContent.trim());"
                             "const rows = [...p.querySelectorAll('.pk-range')].map((r) => r.querySelector('span').textContent.trim());"
                             "const z = [...p.querySelectorAll('.pk-head')].find((h) => h.textContent.trim() === 'Zoom');"
                             "const first = p.querySelector('.pk-range');"
                             "return {heads, rows, before: !!(z && first && (z.compareDocumentPosition(first) & Node.DOCUMENT_POSITION_FOLLOWING))}")
    close(drv)
    assert pop["heads"] == ["Axes & Ranges", "Zoom"] and pop["rows"] == ["x", "Energy"] and pop["before"], pop
    open_menu(drv, ".pk-cat[data-cat=ref]")
    fit = drv.execute_script("const s = document.getElementById('pr-ref'), o = s.options[s.selectedIndex], cs = getComputedStyle(s);"
                             "const m = document.createElement('span'); m.style.font = cs.font; m.style.whiteSpace = 'pre'; m.style.position = 'fixed'; m.textContent = o.textContent;"
                             "document.body.appendChild(m); const w = m.getBoundingClientRect().width; m.remove();"
                             "return {text: o.textContent, need: w, has: s.getBoundingClientRect().width - parseFloat(cs.paddingLeft) - parseFloat(cs.paddingRight)}")
    close(drv)
    # the select's text box holds the choice and its arrow (about 16 px)
    assert fit["text"].startswith("Auto (vacuum with the POTC files") and fit["has"] >= fit["need"] + 14, fit
    U.no_errors(drv)


def test_custom_opens_the_color_picker(app):
    drv = app
    show(drv, "fe/fe_band.BAND.DAT")
    items = open_menu(drv, ".pk-cat[data-cat=style]")
    labels = {i["v"]: i["text"] for i in items}
    assert labels.get("bg:custom") == "Custom…" and labels.get("spin:custom") == "Custom…", {k: v for k, v in labels.items() if "custom" in k}
    hist = drv.execute_script("return window.__mace.plotView.state().hist")
    drv.execute_script("document.querySelector('.pk-menu [data-v=\"bg:custom\"]').click()")
    H.wait(drv, "const i = document.getElementById('pk-colorpick'); return !!i && i.type === 'color'", 10, "color picker")
    drv.execute_script("const i = document.getElementById('pk-colorpick'); i.value = '#336699'; i.dispatchEvent(new Event('change'))")
    H.wait(drv, "const o = window.__mace.plotView.state().opts; return o.background === 'custom' && o.background_color === '#336699'", 20, "custom background")
    assert drv.execute_script("return window.__mace.plotView.state().hist") == hist + 1
    open_menu(drv, ".pk-cat[data-cat=style]")
    drv.execute_script("document.querySelector('.pk-menu [data-v=\"spin:custom\"]').click()")
    H.wait(drv, "const i = document.getElementById('pk-colorpick'); return !!i && i.type === 'color'", 10, "color picker")
    drv.execute_script("const i = document.getElementById('pk-colorpick'); i.value = '#aa3300'; i.dispatchEvent(new Event('change'))")
    H.wait(drv, "const o = window.__mace.plotView.state().opts; return o.spin_colors === 'custom' && o.spin_up_color === '#aa3300' && /^#[0-9a-f]{6}$/i.test(o.spin_down_color || '')", 20, "custom pair")
    U.no_errors(drv)


def test_publication_figure_entry(app):
    drv = app
    show(drv, "fe/fe_band.BAND.DAT")
    items = open_menu(drv, ".pk-export")
    close(drv)
    pub = [i for i in items if i["v"] == "pub"]
    assert pub and pub[0]["text"] == "Publication Figure" and pub[0]["title"] == "The figure mace plotting writes for this plot (SVG), in this plot's style", pub
    U.no_errors(drv)


def test_no_brillouin_zone_sentence(app):
    drv = app
    show(drv, "fe/fe_band.BAND.DAT")
    drv.execute_script("const d = document.querySelector('details.po-cat[data-cat=bz]'); if (d) d.open = true")
    note = H.wait(drv, "const n = document.querySelector('.po-bz .kp-bz-note'); return n && n.textContent.trim()", 30, "zone note")
    assert note == "No Brillouin zone: no CRYSTAL output beside fe_band.BAND.DAT to read the cell from.", note
    U.no_errors(drv)
