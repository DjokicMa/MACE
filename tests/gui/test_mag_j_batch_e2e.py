"""Batch Setup with a magnetic order rule in a real browser (MACE_GUI_BROWSER picks it; Firefox by default), on the
six files of MAG-SPEC §11.2's sample (MAG-b's folder).

* "2 · Settings for all files" draws the Magnetic order rows after Spin polarized with the list in its batch mode:
  Custom and "A supercell…" grayed with "For one structure: use Calculation Setup.", "All" / "The first N for each
  structure"; choosing Antiferromagnetic, cells up to 2×, the first 2, with the ferromagnetic state posts exactly those
  answers, and template.json holds the rule's saved keys.
* "3 · Preview" gains Magnetic, Writes and Symmetry left and the closing line, each cell the SPEC's table's; Write
  reads "Write 12 Inputs"; an override to Ferromagnetic on one file changes that file's row only.
* Without a rule the Preview's table is the one it was (no column of the rule, no break mark in a name).
* With the names columns and the rule's columns at 1280x800 and the Inspector open, a file name breaks only after
  "/" and "_" and its column stays wider than its longest part.
* Themes: axe and the contrast sweep on the Preview in Light and Dark; no color literal in the batch pane's script or
  in the lines this package added to the workflow builder's.
"""
import json
import re
import shutil

import pytest

import guiharness as H
import p4util as U
from test_mag_b_cli_block import folder  # noqa: F401  (the six files of SPEC §11.2's sample)

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")
pytest.importorskip("spglib")

B = "#batch-host "
GOLD = H.REPO_ROOT / "tests" / "data" / "mag_golden" / "folder_summary.txt"
GRAYED = "For one structure: use Calculation Setup."
RULE = {"magnetic.order": "antiferromagnetic", "magnetic.cell": "2x", "magnetic.pick": "first:2",
        "magnetic.with_fm": True}
HOOK = """if (!window.__bodies) { window.__bodies = []; const f = window.fetch;
  window.fetch = function (u, o) { try { if (String(u && u.url || u).includes('batch/plan') && o && o.body) window.__bodies.push(JSON.parse(o.body)); } catch (e) { /* not JSON */ }
    return f.apply(window, arguments); }; }
  window.__bodies.length = 0"""


@pytest.fixture(scope="module")
def app(tmp_path_factory, folder):  # noqa: F811
    tmp = tmp_path_factory.mktemp("magj_e2e")
    root = H.examples_copy(tmp)
    (root / "six").mkdir()
    for f in folder[1]:
        shutil.copy2(f, root / "six" / f.name)
    # two files of one name, one in a subfolder: the names columns beside the rule's (a CIF at the top keeps the
    # first scan on CIFs)
    (root / "twins" / "b").mkdir(parents=True)
    for where in ("twins", "twins/b"):
        shutil.copy2(folder[0] / "NiO.cif", root / where / "NiO.cif")
    a = U.start_app(tmp, root=root)
    try:
        yield a, root
    finally:
        U.stop_app(a)


def js(drv, code, *a):
    return drv.execute_script(code, *a)


def row(key):
    return f"document.querySelector('{B.strip()}')?.querySelector('.sf-field[data-key=\"{key}\"]')"


def choose(drv, key, pattern):
    got = js(drv, f"""const r = {row(key)}, s = r && r.querySelector('select'); if (!s) return null;
        const o = [...s.options].find((x) => new RegExp(arguments[0]).test(x.textContent) && !x.disabled);
        if (!o) return null; s.value = o.value; s.dispatchEvent(new Event('change', {{bubbles: true}})); return o.textContent""", pattern)
    assert got, f"no entry {pattern} in {key}"


def open_batch(drv, folder_, n, recursive=False):
    js(drv, HOOK)
    js(drv, f"window.__mace.run('explorer.batch', {{dir: '{folder_}'}})")
    if recursive:
        H.wait(drv, f"return document.querySelectorAll('{B}[data-part=rows] tbody tr').length >= 1", 120)
        js(drv, f"const c = document.querySelector('{B}[data-b=recursive]'); c.checked = true; c.dispatchEvent(new Event('change', {{bubbles: true}}))")
    H.wait(drv, f"return document.querySelectorAll('{B}[data-part=rows] tbody tr').length === {n}", 120)
    js(drv, f"document.querySelector('{B}[data-go=\"settings\"]').click()")
    H.wait(drv, f"return !!document.querySelector('{B}[data-part=cry-form] .sf-field')", 300)


def set_rule(drv):
    choose(drv, "magnetic.order", "^(\\d+ - )?Antiferromagnetic$")
    H.wait(drv, f"return !!{row('magnetic.cell')} && !{row('magnetic.cell')}.hidden", 60)
    choose(drv, "magnetic.cell", "up to 2")
    H.wait(drv, f"return !!document.querySelector('{B}.sf-mag-batch')", 60)
    js(drv, f"""const b = document.querySelector('{B}.sf-mag-batch'); const n = b.querySelector('.sf-mag-n'); n.value = '2';
        const r = b.querySelector('input[value=first]'); r.checked = true; r.dispatchEvent(new Event('change', {{bubbles: true}}))""")
    H.wait(drv, "return window.__mace.doc().batch.answers['magnetic.pick'] === 'first:2'", 60)
    js(drv, f"{row('magnetic.with_fm')}.querySelector('input[type=checkbox]').click()")
    H.wait(drv, "return window.__mace.doc().batch.answers['magnetic.with_fm'] === true", 60)


def preview(drv, n):
    js(drv, f"document.querySelector('{B}[data-go=\"preview\"]').click()")
    H.wait(drv, f"return document.querySelectorAll('{B}[data-part=plan] tbody tr').length === {n} && !window.__mace.doc().batch.planning", 1800)


def heads(drv):
    return js(drv, f"return [...document.querySelectorAll('{B}[data-part=plan] thead th')].map((t) => t.textContent)")


def test_the_rule_in_settings_for_all_files(app):
    a, root = app
    drv = a[0]
    U.reset(drv)
    open_batch(drv, "six", 6)
    keys = js(drv, f"return [...document.querySelectorAll('{B}[data-part=cry-form] .sf-field')].map((f) => f.dataset.key)")
    at = keys.index("spin") + 1
    assert keys[at:at + 2] == ["magnetic.order", "magnetic.cell"], keys
    set_rule(drv)
    custom = js(drv, f"return [...{row('magnetic.order')}.querySelectorAll('option')].filter((o) => /Custom/.test(o.textContent)).map((o) => [o.disabled, o.title])")
    supercell = js(drv, f"return [...{row('magnetic.cell')}.querySelectorAll('option')].filter((o) => /supercell/.test(o.textContent)).map((o) => [o.disabled, o.title])")
    assert custom == [[True, GRAYED]] and supercell == [[True, GRAYED]], (custom, supercell)
    preview(drv, 6)
    body = js(drv, "return window.__bodies[window.__bodies.length - 1]")
    assert {k: v for k, v in body["template_answers"].items() if k.startswith("magnetic.")} == RULE, body
    js(drv, f"document.querySelector('{B}[data-go=\"write\"]').click()")
    assert js(drv, f"return document.querySelector('{B}[data-act=write]').textContent") == "Write 12 Inputs"
    el = drv.find_element("css selector", f"{B}[data-b=name]")
    el.clear()
    el.send_keys("batch_rule")
    js(drv, f"document.querySelector('{B}[data-act=write]').click()")
    H.wait(drv, f"return !!document.querySelector('{B}[data-part=commands]')", 1800)
    saved = {k: v for k, v in json.loads((root / "six" / "batch_rule" / "options" / "template.json").read_text()).items()
             if k.startswith("magnetic_")}
    assert saved == {"magnetic_order": "antiferromagnetic", "magnetic_cell": "2x", "magnetic_with_fm": True,
                     "magnetic_with_nm": False, "magnetic_symprec": 1e-05, "magnetic_pick": "first:2"}, saved
    U.no_errors(drv)


def test_the_preview_shows_the_rules_table(app):
    drv = app[0][0]
    U.reset(drv)
    open_batch(drv, "six", 6)
    set_rule(drv)
    preview(drv, 6)
    gold = GOLD.read_text(encoding="utf-8").rstrip("\n").split("\n")
    assert heads(drv)[:4] == ["File", "Magnetic", "Writes", "Symmetry left"], heads(drv)
    cells = js(drv, f"return [...document.querySelectorAll('{B}[data-part=plan] tbody tr')].map((r) => [...r.cells].slice(0, 4).map((c) => (c.querySelector('[data-part=file]') || c).textContent))")
    for (name, el, writes, sym), line in zip(cells, gold[2:-1]):
        assert name.split("/")[-1] == line[2:18].strip() and el == line[19:28].strip(), (name, line)
        assert (("%-35s %s" % (writes, sym)) if sym else writes).rstrip() == line[29:].rstrip(), (writes, sym, line)
    assert js(drv, f"return document.querySelector('{B}[data-part=magnetic-closing]').textContent") == gold[-1]
    # an override to Ferromagnetic on one file: its row only
    was = cells
    js(drv, f"document.querySelector('{B}[data-override=\"six/NiO.cif\"]').click()")
    H.wait(drv, "return !![...document.querySelectorAll('dialog[open]')].pop()?.querySelector('.sf-field[data-key=\"magnetic.order\"] select')", 60)
    js(drv, """const s = [...document.querySelectorAll('dialog[open]')].pop().querySelector('.sf-field[data-key="magnetic.order"] select');
        const o = [...s.options].find((x) => /Ferromagnetic$/.test(x.textContent)); s.value = o.value; s.dispatchEvent(new Event('change', {bubbles: true}))""")
    js(drv, "[...[...document.querySelectorAll('dialog[open]')].pop().querySelectorAll('button')].find((b) => /Apply Override/.test(b.textContent)).click()")
    H.wait(drv, "const b = window.__mace.doc().batch; return !!b.overrides['six/NiO.cif'] && b.plan && !b.planning", 1800)
    now = js(drv, f"return [...document.querySelectorAll('{B}[data-part=plan] tbody tr')].map((r) => [...r.cells].slice(0, 4).map((c) => (c.querySelector('[data-part=file]') || c).textContent))")
    for before, after in zip(was, now):
        if before[0] == "six/NiO.cif":
            assert after[2] == "FM", after
        else:
            assert after == before, (before, after)
    assert js(drv, f"return [...document.querySelectorAll('{B}[data-part=plan] tbody tr')].find((r) => (r.cells[0].querySelector('[data-part=file]') || r.cells[0]).textContent === 'six/NiO.cif').querySelector('.chip').textContent") == "override"
    U.no_errors(drv)


def test_without_a_rule_the_preview_is_as_it_was(app):
    drv = app[0][0]
    U.reset(drv)
    open_batch(drv, "six", 6)
    preview(drv, 6)
    assert heads(drv) == ["File", "Deck", "Status", "Changes vs default", ""], heads(drv)
    html = js(drv, f"return document.querySelector('{B}[data-part=plan]').outerHTML")
    assert "<wbr>" not in html and "data-mag-status" not in html and "overflow-wrap" not in html
    assert js(drv, f"return document.querySelector('{B}[data-part=magnetic-closing]')") is None
    U.no_errors(drv)


def test_names_break_only_at_their_separators(app):
    drv = app[0][0]
    U.reset(drv)
    drv.set_window_size(1280, 800)
    js(drv, "try { window.__mace.run('view.inspector', {open: true}); } catch (e) { /* the Inspector is open by default */ }")
    open_batch(drv, "twins", 2, recursive=True)
    set_rule(drv)
    preview(drv, 2)
    assert heads(drv)[:6] == ["File", "Runs as", "Why", "Magnetic", "Writes", "Symmetry left"], heads(drv)
    got = js(drv, f"""const name = [...document.querySelectorAll('{B}[data-part=plan] tbody tr')].map((r) => r.cells[0].querySelector('[data-part=file]') || r.cells[0]).find((c) => c.textContent === 'twins/b/NiO.cif');
        const td = name.closest('td');
        const probe = document.createElement('span'); probe.textContent = 'NiO.cif'; probe.style.whiteSpace = 'nowrap';
        td.appendChild(probe); const w = probe.getBoundingClientRect().width; probe.remove();
        return [name.innerHTML, td.clientWidth, w, td.scrollWidth <= td.clientWidth + 1]""")
    assert got[0] == "twins/<wbr>b/<wbr>NiO.cif" and got[1] >= got[2] and got[3], got


INSPECTOR_OPEN = f"return document.querySelector('{B.strip()}').getBoundingClientRect().right < window.innerWidth - 200"
FIT = f"""const t = document.querySelector('{B}[data-part=plan]'), host = document.querySelector('{B.strip()}');
    let p = host; while (p && p !== document.body && !/(auto|scroll)/.test(getComputedStyle(p).overflowY)) p = p.parentElement;
    const pane = (p && p !== document.body ? p : host).getBoundingClientRect();
    const rows = [...t.querySelectorAll('tbody tr')].map((r) => r.getBoundingClientRect());
    const cell = t.querySelector('tbody td'), cs = getComputedStyle(cell);
    const line = cs.lineHeight === 'normal' ? 1.2 * parseFloat(cs.fontSize) : parseFloat(cs.lineHeight);
    let s = host, wide = false; while (s && s !== document.body) {{ if (s.scrollWidth > s.clientWidth + 1 && /(auto|scroll)/.test(getComputedStyle(s).overflowX)) wide = true; s = s.parentElement; }}
    return {{wide, right: t.getBoundingClientRect().right, pane: pane.right, bottom: pane.bottom,
      btn: Math.max(...[...t.querySelectorAll('[data-override]')].map((b) => b.getBoundingClientRect().right)),
      rows: rows.filter((r) => r.top < pane.bottom).length, tallest: Math.max(...rows.map((r) => r.height)), line}}"""


@pytest.mark.parametrize("rule", [False, True])
def test_the_preview_fits_its_pane_at_1280_with_the_inspector_open(app, rule):
    """At 1280x800 with the Inspector open the Preview keeps the pane's width (no horizontal scroll, the row buttons
    inside it). With a rule no row is taller than the same browser's row without it plus one text line, and at most one
    row fewer shows above the bottom panel (its two-line sentence); the deck name stands on one line under its file."""
    drv = app[0][0]
    U.reset(drv)
    drv.set_window_size(1280, 800)
    open_batch(drv, "six", 6)
    if not js(drv, INSPECTOR_OPEN):
        js(drv, "try { window.__mace.run('view.inspector'); } catch (e) { /* asserted below */ }")
    assert js(drv, INSPECTOR_OPEN), "the Inspector is not open"
    preview(drv, 6)
    plain = js(drv, FIT)
    print("FIT plain", json.dumps(plain))
    assert not plain["wide"] and plain["right"] <= plain["pane"] + 1 and plain["btn"] <= plain["pane"] - 8, plain
    if not rule:
        return              # its row height and count: the same as at $BASE in this browser (compared in the run's log)
    js(drv, f"document.querySelector('{B}[data-go=\"settings\"]').click()")
    H.wait(drv, f"return !!document.querySelector('{B}[data-part=cry-form] .sf-field')", 300)
    set_rule(drv)
    preview(drv, 6)
    got = js(drv, FIT)
    print("FIT rule", json.dumps(got))
    assert not got["wide"] and got["right"] <= got["pane"] + 1 and got["btn"] <= got["pane"] - 8, got
    assert got["tallest"] <= plain["tallest"] + got["line"] + 1 and got["rows"] >= plain["rows"] - 1, (got, plain)
    # the deck name: one line, its whole name in its title and its text
    deck = js(drv, f"""return [...document.querySelectorAll('{B}[data-part=deck-name]')].map((d) => [d.title === d.textContent,
        d.getBoundingClientRect().height <= 1.5 * parseFloat(getComputedStyle(d).lineHeight === 'normal' ? 1.2 * parseFloat(getComputedStyle(d).fontSize) : getComputedStyle(d).lineHeight)])""")
    assert deck and all(a and b for a, b in deck), deck


@pytest.mark.parametrize("theme", ["light", "dark"])
def test_the_preview_passes_axe_and_the_contrast_sweep(app, theme):
    from test_a11y_e2e import _axe
    from test_uxr2_SF3a_batch_e2e import CONTRAST
    drv = app[0][0]
    U.reset(drv)
    js(drv, "window.__mace.settings.set('theme', arguments[0])", theme)
    open_batch(drv, "six", 6)
    set_rule(drv)
    preview(drv, 6)
    assert js(drv, CONTRAST, "#batch-host") == []
    assert _axe(drv, f"magj-{theme}", [["#batch-host"]]) == []


def test_no_color_literal_in_these_scripts():
    static = H.REPO_ROOT / "mace" / "gui" / "static"
    literal = r"#[0-9a-fA-F]{3,8}\b(?![\w-])|\brgba?\(|\bhsla?\("
    for p in ("js/batch/panel.js", "js/lazy/workflow_dialog.js"):
        assert re.findall(literal, (static / p).read_text()) == [], p
    css = (static / "css" / "workflow_builder.css").read_text()
    mine = css[css.index("/* Magnetic order"):]
    assert re.findall(literal, mine) == []
