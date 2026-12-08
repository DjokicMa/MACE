"""The words of the plot documents (UXR-G2 G2-09, G2-10, G2-41, G2-28d), on the real ``mace gui`` with the example
suite's runs, in Firefox and Chromium:

U-110  a 2D map's value line in Plot options is a line of text, not an upper-cased heading:
       "Electrostatic potential: min 0.02492 · max 65.35 Ha e⁻¹";
U-111  the band plot's Fermi note (CRYSTAL wrote no Fermi level: a spin-locked SCF) is drawn with a real E_F
       subscript in two short sentences, the server's whole sentence in its tooltip, and it wraps inside the subtitle
       instead of being cut;
U-115  the select boxes of Plot options are no wider than their rows, and no option's text has brackets inside
       brackets ("Settings: Auto (the plot style's)", "Average of xx, yy, zz");
U-116  a subtitle says what is plotted: "Seebeck coefficient S, 15 temperatures (BOLTZTRA)",
       "IR spectrum, 4,001 points (CRYSTAL IRSPEC.DAT)" (the counts from the plotted data)."""
import lzma
import re
import shutil

import pytest

import guiharness as H
import p4util as U

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("plotly")

BROWSERS = ("firefox", "chromium")
SUITE = H.REPO_ROOT / "examples" / "suite"
FILES = ("2-dense-3d/diamond/BAND/diamond_band.BAND.DAT", "2-dense-3d/diamond/BAND/diamond_band.d3", "2-dense-3d/diamond/BAND/diamond_band.out",
         "2-dense-3d/diamond/DOSS/diamond_doss.DOSS.DAT", "2-dense-3d/diamond/DOSS/diamond_doss.d3", "2-dense-3d/diamond/DOSS/diamond_doss.out",
         "2-dense-3d/diamond/TRANSPORT/diamond_transport.SEEBECK.DAT", "2-dense-3d/diamond/TRANSPORT/diamond_transport.d3",
         "2-dense-3d/diamond/TRANSPORT/diamond_transport.out",
         "2-dense-3d/diamond/CHARGE+POTENTIAL/diamond_potential.f25", "2-dense-3d/diamond/CHARGE+POTENTIAL/diamond_potential.d3",
         "2-dense-3d/diamond/CHARGE+POTENTIAL/diamond_potential.out",
         "5-molecule-0d/EC/FREQ/EC_freq_IRSPEC.DAT", "5-molecule-0d/EC/FREQ/EC_freq.out")


def copy_suite(root):
    for rel in FILES:
        dst = root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if (SUITE / rel).exists():
            shutil.copyfile(SUITE / rel, dst)
        else:
            dst.write_bytes(lzma.decompress((SUITE / (rel + ".xz")).read_bytes()))


@pytest.fixture(scope="module", params=BROWSERS)
def app(request, tmp_path_factory):
    tmp = tmp_path_factory.mktemp(f"uxr2j_texts_{request.param}")
    root = tmp / "root"
    copy_suite(root)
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
    r = drv.execute_async_script("const done = arguments[arguments.length - 1];"
                                 "window.__mace.open(arguments[0]).then((d) => done(d && d.kind), (e) => done('ERR ' + e))", path)
    assert not str(r).startswith("ERR"), r
    H.wait(drv, "const v = window.__mace.plotView; const s = v && v.state(); return !!(s && s.drawn && document.querySelector('#plot-host .pv-title').textContent.includes(arguments[0]))",
           60, path.split("/")[-1])


def subtitle(drv):
    return drv.execute_script("return document.querySelector('#plot-host .pv-note-line').textContent")


def test_map_value_line_is_text_not_a_heading(app):
    drv = app
    show(drv, "2-dense-3d/diamond/CHARGE+POTENTIAL/diamond_potential.f25")
    lines = drv.execute_script("""return [...document.querySelectorAll('p')].filter((p) => p.offsetParent && / · max /.test(p.textContent))
      .map((p) => [p.innerText, p.className, getComputedStyle(p).textTransform, p.innerHTML])""")
    assert len(lines) == 1, lines
    text, cls, tt, html = lines[0]
    # the unit as markup: e with a superscript −1 (labels.js)
    assert text == "Electrostatic potential: min 0.02492 · max 65.35 Ha e−1", lines
    assert html.endswith("Ha e<sup>−1</sup>"), html
    assert "po-h" not in cls.split() and tt == "none", lines
    U.no_errors(drv)


def test_fermi_note_is_markup_in_two_sentences_and_wraps(app):
    drv = app
    show(drv, "2-dense-3d/diamond/BAND/diamond_band.BAND.DAT")
    H.wait(drv, "const e = document.querySelector('#plot-host .pv-note .pv-fermi'); return !!(e && e.textContent)", 30, "fermi note")
    f = drv.execute_script("""const e = document.querySelector('#plot-host .pv-note .pv-fermi'), n = e.closest('.pv-note');
      const r = e.getBoundingClientRect(), b = n.getBoundingClientRect();
      return {html: e.innerHTML, title: e.title, sw: e.scrollWidth, cw: e.clientWidth, right: r.right, nright: b.right, h: r.height,
              lh: parseFloat(getComputedStyle(e).lineHeight) || 16, ws: getComputedStyle(e).whiteSpace}""")
    assert f["html"] == "E<sub>F</sub> is derived: CRYSTAL wrote none. It is set to the top of the occupied bands.", f
    assert "SPINLOCK" in f["title"] and "E_F derived" in f["title"], f
    assert f["ws"] == "normal" and f["sw"] <= f["cw"] + 1 and f["right"] <= f["nright"] + 1, f
    # in a narrow subtitle it takes more lines rather than an ellipsis
    drv.execute_script("document.querySelector('#plot-host .pv-note').style.maxWidth = '240px'")
    try:
        H.wait(drv, "const e = document.querySelector('#plot-host .pv-note .pv-fermi'); return e.getBoundingClientRect().height > 1.5 * (parseFloat(getComputedStyle(e).lineHeight) || 16)", 10, "wrapped")
        n = drv.execute_script("const e = document.querySelector('#plot-host .pv-note .pv-fermi'); return [e.scrollWidth, e.clientWidth, e.getBoundingClientRect().right, e.closest('.pv-note').getBoundingClientRect().right]")
        assert n[0] <= n[1] + 1 and n[2] <= n[3] + 1, n
    finally:
        drv.execute_script("document.querySelector('#plot-host .pv-note').style.maxWidth = ''")
    U.no_errors(drv)


SELECTS = """return [...document.querySelectorAll('.po-row select')].filter((s) => s.offsetParent).map((s) => ({id: s.id,
  w: s.getBoundingClientRect().width, row: s.closest('.po-row').getBoundingClientRect().width, opts: [...s.options].map((o) => o.text)}))"""


@pytest.mark.parametrize("path", ["2-dense-3d/diamond/BAND/diamond_band.BAND.DAT", "2-dense-3d/diamond/TRANSPORT/diamond_transport.SEEBECK.DAT"],
                         ids=["band", "transport"])
def test_option_selects_fit_their_rows_and_say_one_thing(app, path):
    drv = app
    show(drv, path)
    drv.execute_script("document.querySelectorAll('details.po-cat').forEach((d) => { d.open = true; })")
    sel = drv.execute_script(SELECTS)
    assert len(sel) >= 3, sel
    for s in sel:
        assert s["w"] <= s["row"] + 0.5, s
        nested = [t for t in s["opts"] if re.search(r"\(.*\(", t)]
        assert not nested, (s["id"], nested)
    if "TRANSPORT" in path:
        comp = [s for s in sel if s["id"] == "po-tcomp"][0]
        assert comp["opts"][0] == "Average of xx, yy, zz", comp
    U.no_errors(drv)


def test_subtitles_say_what_is_plotted(app):
    drv = app
    show(drv, "2-dense-3d/diamond/TRANSPORT/diamond_transport.SEEBECK.DAT")
    assert subtitle(drv) == "Seebeck coefficient S, 15 temperatures (BOLTZTRA)"
    show(drv, "5-molecule-0d/EC/FREQ/EC_freq_IRSPEC.DAT")
    s = subtitle(drv)
    n = drv.execute_script("return window.__mace.plotView.figure().traces[0].n")
    assert s.startswith(f"IR spectrum, {n:,} points (CRYSTAL IRSPEC.DAT)"), (s, n)
    assert s.startswith("IR spectrum, 4,001 points (CRYSTAL IRSPEC.DAT)"), s
    U.no_errors(drv)
