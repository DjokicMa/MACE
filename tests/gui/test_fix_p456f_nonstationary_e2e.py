"""F456-158 (FIX-P456f part f3; contracts/MIXED.md §2.5: a FREQ run on its parent's geometry as it is is "flagged
in plots and the GUI"), in a browser (Firefox; Chromium with MACE_GUI_BROWSER=chromium), on the real server: the
modes document says ``mace.workflow.status.NONSTATIONARY_NOTE`` over the view (a role="note" line with a mark and
the words), and the IR and Raman figures (broadened from the modes, and CRYSTAL's IRSPEC.DAT) carry it in the
plotly figure itself (so a PNG or SVG export holds it), under the axis, clear of the title, the legend and the
peaks' top axis, in the theme's text color. The same run without the record shows none of it (guard).

The record is the product's own (``mace next --freq-geometry direct`` on a finished QE run, as
``tests/test_fix_p456f_nonstationary_note.py`` makes it), set beside the example suite's real CRYSTAL23 diamond
FREQ run (``examples/suite/2-dense-3d/diamond/FREQ``)."""
import html
import json
import lzma
import shutil
import sys

import pytest

import guiharness as H
import p4util as U

sys.path.insert(0, str(H.REPO_ROOT / "tests"))
from mace.workflow import status  # noqa: E402

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")

NOTE = status.NONSTATIONARY_NOTE
SUITE = H.REPO_ROOT / "examples" / "suite" / "2-dense-3d" / "diamond" / "FREQ"
FILES = ("diamond_freq.out", "diamond_freq_IRSPEC.DAT", "diamond_freq_RAMSPEC.DAT")
# the spectrum figure's note annotation and the boxes it must stay clear of (the drawn SVG's own rectangles)
FIGURE = """const g = document.querySelector('#plot-host .js-plotly-plot'); if (!g || !g.layout) return null;
  const ann = (g.layout.annotations || []).filter((a) => String(a.text || '').startsWith('Note: '));
  const box = (el) => { if (!el) return null; const r = el.getBoundingClientRect(); return r.width ? [r.left, r.top, r.right, r.bottom] : null; };
  const drawn = [...g.querySelectorAll('.annotation')].find((a) => a.textContent.startsWith('Note: '));
  return {texts: ann.map((a) => a.text), colors: ann.map((a) => a.font && a.font.color), note: box(drawn),
    plot: box(g.querySelector('.cartesianlayer .bg') || g.querySelector('.bglayer rect')),
    others: [...g.querySelectorAll('.infolayer .legend, .gtitle, .xtitle, .x2tick text, .xtick text')].map(box).filter(Boolean),
    page: box(g.querySelector('.main-svg'))}"""


def _run_folder(folder):
    folder.mkdir(parents=True)
    shutil.copyfile(SUITE / "diamond_freq.d12", folder / "diamond_freq.d12")
    for name in FILES:
        (folder / name).write_bytes(lzma.decompress((SUITE / f"{name}.xz").read_bytes()))


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    from test_cli_code_qe import child_env
    from test_cli_next import _qe_parent, _run
    tmp = tmp_path_factory.mktemp("f3_nonstat")
    out = _qe_parent(tmp / "qe")
    direct = _run(child_env(tmp / "qe"), tmp / "qe" / "direct", "next", "--batch", "--code", "crystal",
                  "--calc-type", "FREQ", "--freq-geometry", "direct", str(out))
    assert direct.returncode == 0, direct.stderr[-3000:]
    (record,) = (tmp / "qe" / "direct").glob("*.handoff/handoff.json")
    assert json.loads(record.read_text())["flags"] == {"nonstationary": True}
    root = tmp / "root"
    _run_folder(root / "flagged")
    (root / "flagged" / "diamond_freq.handoff").mkdir()
    shutil.copyfile(record, root / "flagged" / "diamond_freq.handoff" / "handoff.json")
    _run_folder(root / "plain")
    a = U.start_app(tmp, root=root)
    try:
        for d in ("flagged", "plain"):
            H.wait(a[0], "return !!window.MACE.fileByPath(arguments[0])", 30, f"{d}/diamond_freq.out")
        yield a
    finally:
        U.stop_app(a)


def _modes(drv, rel):
    drv.execute_script("window.__mace.closeAll(); window.__mace.settings.set('files.openFreqAs', 'modes')")
    drv.execute_async_script("const done = arguments[1]; window.__mace.open(arguments[0]).then(() => done(), () => done())", rel)
    H.wait(drv, "const d = window.__mace.activeDoc(); return !!d && d.kind === 'freq' && !!d.modes", 120)
    return drv.execute_script("""const f = document.querySelector('.fv-flag');
      return f && {hidden: f.hidden, role: f.getAttribute('role'), text: f.textContent.trim(), mark: !!f.querySelector('svg'),
                   shown: f.offsetParent !== null}""")


@pytest.mark.parametrize("which", ["flagged", "plain"])
def test_the_modes_document_says_it(app, which):
    drv = app[0]
    flag = _modes(drv, f"{which}/diamond_freq.out")
    if which == "flagged":
        assert flag == {"hidden": False, "role": "note", "text": NOTE, "mark": True, "shown": True}, flag
    else:
        assert flag["hidden"] and not flag["text"], flag
    U.no_errors(drv)


def _spectrum(drv, rel, how):
    drv.execute_script("window.__mace.closeAll()")
    if how == "modes":
        _modes(drv, rel)
        drv.execute_script("document.querySelector('.fv-ir').click()")
    else:
        drv.execute_async_script("const done = arguments[1]; window.__mace.open(arguments[0]).then(() => done(), () => done())", rel)
    spec = rel if rel.endswith(".DAT") else rel.replace(".out", "_IRSPEC.DAT")     # IR opens the run's IRSPEC.DAT
    H.wait(drv, """const d = window.__mace.activeDoc();
      return !!d && d.kind === 'plot' && (d.path || d.srcPath) === arguments[0] && !!d.plot && !!d.plot.data && !!d.plot.data.spectra""", 120, spec)
    # the figure drawn for this document: its note annotation present exactly when the answer has a note
    H.wait(drv, f"""const r = (() => {{ {FIGURE} }})(), d = window.__mace.activeDoc();
      return !!r && !!d && !!d.plot && !!d.plot.data && r.texts.length === (d.plot.data.spectra[0].note ? 1 : 0)
        && (!r.texts.length || !!r.note)""", 30)
    return H.wait(drv, f"return (() => {{ {FIGURE} }})()", 30)


@pytest.mark.parametrize("size", [(1280, 800), (1024, 700)])
@pytest.mark.parametrize("how", ["modes", "file"])
def test_the_spectrum_figure_carries_it_clear_of_the_rest(app, how, size):
    drv = app[0]
    U.reset(drv, *size)
    rel = "flagged/diamond_freq.out" if how == "modes" else "flagged/diamond_freq_IRSPEC.DAT"
    got = _spectrum(drv, rel, how)
    # the layout's text is HTML (plotly's): the sentence escaped, broken into lines at its words
    assert [html.unescape(t.replace("<br>", " ")) for t in got["texts"]] == [f"Note: {NOTE}"], got["texts"]
    assert drv.execute_script("return window.__mace.activeDoc().plot.data.spectra[0].note") == NOTE
    n = got["note"]
    assert n and n[0] >= got["page"][0] - 0.5 and n[2] <= got["page"][2] + 0.5 and n[3] <= got["page"][3] + 0.5, got
    assert n[1] >= got["plot"][3], got                                   # under the plot area
    for o in got["others"]:                                              # and over nothing else drawn
        assert o[2] <= n[0] or o[0] >= n[2] or o[3] <= n[1] or o[1] >= n[3], (o, n)
    U.no_errors(drv)


def test_the_note_follows_the_theme_and_the_plain_run_has_none(app):
    drv = app[0]
    U.reset(drv, 1280, 800)
    colors = {}
    for theme in ("light", "dark"):
        drv.execute_script("window.__mace.settings.set('theme', arguments[0])", theme)
        got = _spectrum(drv, "flagged/diamond_freq.out", "modes")
        text = drv.execute_script("return getComputedStyle(document.body).getPropertyValue('--text').trim()")
        colors[theme] = (got["colors"][0], text)
    drv.execute_script("window.__mace.settings.set('theme', 'light')")
    assert colors["light"][0] == colors["light"][1] and colors["dark"][0] == colors["dark"][1], colors
    assert colors["light"][0] != colors["dark"][0], colors
    for how, rel in (("modes", "plain/diamond_freq.out"), ("file", "plain/diamond_freq_IRSPEC.DAT")):
        assert _spectrum(drv, rel, how)["texts"] == [], rel
        assert drv.execute_script("return window.__mace.activeDoc().plot.data.spectra[0].note") is None, rel
    U.no_errors(drv)
