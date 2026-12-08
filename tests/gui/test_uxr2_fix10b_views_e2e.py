"""UXR2-FIX10b rows b2 and b9, in the browser MACE_GUI_BROWSER names (Firefox, then Chromium), at 1280x800.

Row b2: Export Animation's "Rendered by MACE from the file" sends the document's bond criteria from the shell's own
helper, not from the page's test object: with window.__mace taken away the request still carries them, equal to
what the viewer draws.
Row b9: a log axis of the Timeline's energy card whose data lie inside one decade has at least three distinct
labels, and they bracket the data (the demo's Ag2Br3_opt_unfinished.out: three |dE| values in one decade, relative to
the first point and to the final point); labeled 2 and 5 of each decade in n2a's form (raised exponent, true minus).
Data over several decades keep decade labels only (the SCF card of the example suite's diamond SP).
"""
import json
import lzma
import re

import pytest

import guiharness as H
import p4util as U

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")

OPT = "outputs/Ag2Br3_opt_unfinished.out"
SP = H.REPO_ROOT / "examples" / "suite" / "2-dense-3d" / "diamond" / "SP" / "diamond_sp.out.xz"
SCF = '#inspector .insp-section[data-key="scf"] .scf-card'
DECADE = r"^(1|10|10−?\d+)$"
# a decade, or 2 or 5 times one, in n2a's form: 2, 5, 20, 50 and 2×10⁻⁵ (text "2×10−5"); never 3, 1e0 or 2e-5
LABEL = r"^(1|10|10−?\d+|[25]|[25]0|[25]×10−?\d+)$"


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("fix10b_views")
    root = H.examples_copy(tmp)
    (root / "sp").mkdir()
    (root / "sp" / "diamond_sp.out").write_bytes(lzma.decompress(SP.read_bytes()))   # listed from the first page
    a = U.start_app(tmp, root=root, MACE_GUI_MAX_WORKERS="2")
    try:
        yield a
    finally:
        U.stop_app(a)


@pytest.fixture
def fresh(app):
    drv = app[0]
    U.reset(drv)
    drv.execute_script("window.__mace.settings.set('uiScale', 100); window.__mace.closeAll(true)")
    H.wait(drv, "return !document.querySelector('.doc-tab')", 10)
    return app


# ---------------------------------------------------------------- b2

CAPTURE = """window.__fix10bBodies = []; if (!window.__fix10bFetch) { window.__fix10bFetch = window.fetch;
  window.fetch = function (u, o) { try { const b = o && o.body; if (typeof b === 'string' && b.includes('anim/render') || String(u).includes('anim/render'))
    window.__fix10bBodies.push(String(b)); } catch (e) { /* keep the request */ } return window.__fix10bFetch.apply(this, arguments); }; }"""


def _find(obj, key):
    if isinstance(obj, dict):
        if key in obj:
            return obj[key]
        for v in obj.values():
            r = _find(v, key)
            if r is not None:
                return r
    if isinstance(obj, list):
        for v in obj:
            r = _find(v, key)
            if r is not None:
                return r
    return None


@H.needs_ase
def test_an_animation_from_the_file_sends_the_bonds_without_the_test_object(fresh):
    drv = fresh[0]
    U.open_doc(drv, OPT, wait_atoms=False)
    H.wait(drv, "return window.__mace.viewport && window.__mace.viewport.displayed() > 0", 60)
    want = drv.execute_script("return window.__mace.bondValues()")
    assert want, want
    drv.execute_script(CAPTURE)
    drv.execute_script("window.__animDone = null; window.__maceAnimHook = (r) => { window.__animDone = r; }; window.__mace.run('file.exportAnimation')")
    d = H.wait(drv, "const d = document.getElementById('export-animation'); return d && d.open && d", 20)
    drv.execute_script("""const q = (k) => arguments[0].querySelector('[data-k=' + k + ']');
      q('source').value = 'file'; q('source').dispatchEvent(new Event('change', {bubbles: true}));
      q('format').value = 'gif'; q('size').value = 'custom'; q('w').value = '160'; q('h').value = '120';
      q('format').dispatchEvent(new Event('change', {bubbles: true})); q('size').dispatchEvent(new Event('change', {bubbles: true}));
      window.__fix10bMace = window.__mace; delete window.__mace;
      arguments[0].querySelector('[data-v=export]').click()""", d)
    try:
        H.wait(drv, "return window.__fix10bBodies.length > 0", 30)
    finally:
        drv.execute_script("if (window.__fix10bMace) { window.__mace = window.__fix10bMace; delete window.__fix10bMace; }")
    H.wait(drv, "return window.__animDone || (document.querySelector('#export-animation .err') || {}).textContent || null", 180)
    sent = [json.loads(b) for b in drv.execute_script("return window.__fix10bBodies")]
    got = _find(sent, "bonds")
    assert got == want, (got, want)
    drv.execute_script("const d = document.getElementById('export-animation'); if (d && d.open) d.close();"
                       " window.fetch = window.__fix10bFetch; delete window.__fix10bFetch")


# ---------------------------------------------------------------- b9

AXIS = """const c = document.querySelector(arguments[0]), svg = c && c.querySelector('svg.echart');
if (!svg) return null;
const t = [...svg.querySelectorAll('text.tick[text-anchor=end]')].map((e) => [e.textContent, +e.getAttribute('y') - 4]);
const p = [...svg.querySelectorAll('circle.pt')].map((e) => +e.getAttribute('cy'));
return t.length && (p.length || arguments[1]) ? {ticks: t, pts: p} : null;"""


# the tick labels a log axis draws to the left of its rotated title's right edge (none: every label clear of it)
OVER_TITLE = """const svg = document.querySelector(arguments[0] + ' svg.echart');
const t = [...svg.querySelectorAll('text.axis-title')].find((e) => (e.getAttribute('transform') || '').includes('rotate'));
const r = t.getBoundingClientRect();
return [...svg.querySelectorAll('text.tick[text-anchor=end]')].filter((e) => e.getBoundingClientRect().left < r.right + 1)
  .map((e) => [e.textContent, Math.round(e.getBoundingClientRect().left), Math.round(r.right)]);"""


def brackets(a):
    ys = [y for _, y in a["ticks"]]
    return min(ys) <= min(a["pts"]) + 0.5 and max(ys) >= max(a["pts"]) - 0.5


def _rel(drv, rel):
    drv.execute_script("const s = document.getElementById('o-e-rel'); s.value = arguments[0];"
                       " s.dispatchEvent(new Event('change', {bubbles: true}))", rel)
    H.wait(drv, "return document.getElementById('o-energy-label').textContent.includes(arguments[0])", 10,
           "relative to the first" if rel == "first" else "relative to the final")


@pytest.mark.parametrize("rel", ["first", "final"])
def test_a_log_axis_inside_one_decade_has_three_labels_around_the_data(fresh, rel):
    drv = fresh[0]
    U.open_doc(drv, OPT, wait_atoms=False)
    drv.execute_script("document.querySelector(\".bottom-tab[data-bottom='timeline']\").click()")
    H.wait(drv, AXIS, 60, "#o-energy-card")
    if drv.execute_script("return document.getElementById('o-e-log').getAttribute('aria-pressed')") != "true":
        drv.execute_script("document.getElementById('o-e-log').scrollIntoView({block: 'center'}); document.getElementById('o-e-log').click()")
    H.wait(drv, "return document.getElementById('o-e-log').getAttribute('aria-pressed') === 'true'", 10)
    _rel(drv, rel)
    try:
        H.wait(drv, "const a = (() => {" + AXIS + "})(); return a && new Set(a.ticks.map((t) => t[0])).size >= 3", 10, "#o-energy-card")
    except AssertionError:   # H.wait: timed out
        pass
    a = drv.execute_script(AXIS, "#o-energy-card")
    labels = [t[0] for t in a["ticks"]]
    assert len(set(labels)) >= 3 and brackets(a), (rel, a)
    assert all(re.match(LABEL, x) for x in labels), labels
    # the labels stand apart: from the bottom up, each at least one line above the one before
    ys = sorted((y for _, y in a["ticks"]), reverse=True)
    assert all(y0 - y1 >= 10 for y0, y1 in zip(ys, ys[1:])), a
    # and clear of the axis title ("|ΔE| (meV)", turned on its side at the left edge)
    assert drv.execute_script(OVER_TITLE, "#o-energy-card") == [], rel
    _rel(drv, "first")
    U.no_errors(drv)


def test_a_log_axis_over_several_decades_keeps_decade_labels(fresh):
    drv = fresh[0]
    drv.execute_script("Object.keys(localStorage).filter((k) => k.startsWith('mace.gui.scfcard.'))"
                       ".forEach((k) => localStorage.removeItem(k))")
    U.open_doc(drv, "sp/diamond_sp.out", wait_atoms=False)
    a = H.wait(drv, AXIS, 60, SCF, True)
    labels = [t[0] for t in a["ticks"]]
    assert len(labels) >= 2 and all(re.match(DECADE, x) for x in labels), labels
    U.no_errors(drv)
