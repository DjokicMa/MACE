"""In Firefox and Chromium: the 3D view's Spin arrows (MAG-SPEC §4.5, §4.8). The scene's own state is asserted
(``scene.spins(doc)``: atom, sign, token, start, end, mark), with one canvas check per theme.

Real files: the magnetic CIF of NiO (R-3m: three Ni up, three down), the suite's Quantum ESPRESSO NiO single point
(site moments +1.3825 and -1.3825 μB), the same run as the AFM-2 entry of a real study whose stored
``magnetic_order_details`` was doctored to name atom 2 changed, the suite's diamond run (no moment: the switch is
grayed with its reason), the AFM-2 deck of the magnetic-order goldens (no output beside it: the legend's note, no
arrow) and their AFM-1 deck beside its real CRYSTAL23 start (a primitive group: the arrows on the deck's two Ni)."""
import json
import shutil
import sqlite3
import sys

import pytest

import guiharness as H
import test_uxr2_q_guard_e2e as G
from test_uxr2_r2_cells_link_e2e import expand, frames

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")

sys.path.insert(0, str(H.REPO_ROOT / "tests"))
from test_mag_k_moments_api import AFM2, DIA_QE, GOLDEN, MCIF, NIO_QE, STARTS, _qe_study  # noqa: E402

NO_SPINS = "No spins to show: set Magnetic order, or open a magnetic structure or a spin-polarized run."
UP, DOWN = "--spin-atom-up", "--spin-atom-down"
EDITED = "The structure was edited: the file's spins no longer apply."
SVG_NOTE = "Spin arrows are not part of the SVG export."


@pytest.fixture(scope="module", params=G.BROWSERS)
def app(request, tmp_path_factory):
    tmp = tmp_path_factory.mktemp(f"magk_arrows_{request.param}")
    a = G.start(tmp, request.param, width=1400, height=900)
    spin = a.root / "spin"
    spin.mkdir()
    shutil.copyfile(MCIF, spin / MCIF.name)
    shutil.copyfile(AFM2, spin / AFM2.name)
    shutil.copyfile(GOLDEN / "AFM-1.d12", spin / "NiO_AFM-1.d12")
    shutil.copyfile(STARTS / "NiO_AFM-1.out", spin / "NiO_AFM-1.out")
    # two more copies of the magnetic CIF whose answers the late-answer cases hold back
    for name in ("late.mcif", "slow.mcif"):
        shutil.copyfile(MCIF, spin / name)
    # a run with no moments that no other case opens (its answer is fetched when the case opens it)
    shutil.copyfile(DIA_QE.with_suffix(".pwo"), spin / "flat.pwo")
    for p in (NIO_QE, DIA_QE):
        for suffix in (".pwi", ".pwo"):
            shutil.copyfile(p.with_suffix(suffix), spin / (p.name + suffix))
    # the same run as a study's AFM-2 entry, its stored details doctored to name atom 2 changed
    run = _qe_study(a.root / "study").with_suffix(".pwo")
    with sqlite3.connect(str(a.root / "study" / "materials.db")) as conn:
        for table in ("properties", "property_blobs"):
            for calc, text in conn.execute("SELECT calc_id, property_value_text FROM %s WHERE property_name = "
                                           "'magnetic_order_details'" % table).fetchall():
                d = json.loads(text)
                d["changed_sites"] = [2]
                conn.execute("UPDATE %s SET property_value_text = ? WHERE calc_id = ? AND property_name = "
                             "'magnetic_order_details'" % table, (json.dumps(d), calc))
    a.changed = run.relative_to(a.root).as_posix()
    # the page was loaded before these files existed: the Explorer lists them first (a file it has not listed does not
    # load the structure editor when it is the first document opened)
    listed = [p.relative_to(a.root).as_posix() for p in sorted(spin.iterdir())] + [a.changed]
    a.drv.execute_async_script("const done = arguments[0]; window.MACE.loadFiles().then(() => done(1), () => done(0))")
    H.wait(a.drv, "return arguments[0].every((p) => !!window.MACE.fileByPath(p))", 30, listed)
    try:
        yield a
    finally:
        G.stop(a)


def open_doc(drv, path):
    """Open ``path`` alone and wait for its moments' answer to be drawn (or for there to be none)."""
    drv.execute_script("document.querySelectorAll('dialog[open]').forEach((d) => d.close()); window.__mace.closeAll();"
                       "window.__mace.settings.set('reduceMotion', 'on')")
    drv.execute_async_script("const done = arguments[1]; window.__mace.open(arguments[0]).then((d) => done(d && d.kind))", path)
    H.wait(drv, """const sc = window.__mace.viewport && window.__mace.viewport.scene(); const ed = window.__maceEd && window.__maceEd.active();
      return !!(sc && ed && sc.doc === ed && ed.path === arguments[0] && window.__mace.viewport.displayed() > 0)""", 30, path)
    frames(drv, 6)


def spins(drv):
    return drv.execute_script("const sc = window.__mace.viewport.scene(); return sc.spins(sc.doc)")


def wait_spins(drv, atoms, drawn, timeout=20):
    """Wait until the scene draws arrows on ``atoms`` atoms of the structure and ``drawn`` arrows in all (the atoms'
    drawn periodic images carry their arrow too)."""
    H.wait(drv, """const sc = window.__mace.viewport.scene(), s = sc.spins(sc.doc);
      return s.filter((a) => !a.image).length === arguments[0] && s.length === arguments[1]""", timeout, atoms, drawn)
    return spins(drv)


def own(got):
    """The arrows on the structure's own atoms (not on a drawn periodic image)."""
    return [a for a in got if not a["image"]]


def length(a):
    return sum((e - s) ** 2 for s, e in zip(a["start"], a["end"])) ** 0.5


def drawn(a, factor):
    """An arrow's length: 1.8 A, or the drawn atom's diameter and 0.7 A when that is longer, times its size factor."""
    return 2 * max(0.9, a["radius"] + 0.35) * factor


def legend(drv):
    return drv.execute_script("return window.__mace.viewport.scene().spinLegendText()")


def symbols(drv):
    return drv.execute_script("return window.__maceEd.active().structure.symbols")


def history(drv):
    return drv.execute_script("const ed = window.__maceEd.active(); return [ed.rows.length, ed.pos, ed.rev, ed.dirty]")


def switch(drv):
    expand(drv, "render")
    return drv.execute_script("""const x = document.querySelector('#inspector [data-spin-arrows]'); if (!x) return null;
      const by = x.getAttribute('aria-describedby'), why = by ? document.getElementById(by) : null;
      return {checked: x.checked, disabled: x.disabled, label: x.closest('label').textContent.trim(), description: why ? why.textContent : ''}""")


def set_switch(drv, on):
    expand(drv, "render")
    drv.execute_script("const x = document.querySelector('#inspector [data-spin-arrows]'); if (x.checked !== arguments[0]) x.click()", on)
    frames(drv, 4)


#: pixels of the canvas (or of a PNG) whose color is the token's hue: the down arrows' blue (NiO's atoms are green and
#: red; the up token is close to oxygen's red, so the blue one is counted)
COUNT = """const [url, token] = [arguments[0], arguments[1]], done = arguments[arguments.length - 1];
  const t = window.MACE.vpVar(token).trim(), tc = [1, 3, 5].map((k) => parseInt(t.slice(k, k + 2), 16));
  const tn = Math.hypot(...tc);
  const img = new Image(); img.onload = () => {
    const c = document.createElement('canvas'); c.width = img.width; c.height = img.height;
    const g = c.getContext('2d'); g.drawImage(img, 0, 0);
    const d = g.getImageData(0, 0, c.width, c.height).data; let n = 0;
    for (let k = 0; k < d.length; k += 4) {
      if (d[k + 3] < 200) continue;
      const p = [d[k], d[k + 1], d[k + 2]], pn = Math.hypot(...p);
      if (pn < 40) continue;
      const cos = (p[0] * tc[0] + p[1] * tc[1] + p[2] * tc[2]) / (pn * tn);
      if (cos > 0.995 && pn > 0.4 * tn && pn < 1.4 * tn) n++;
    }
    done(n); };
  img.src = url;"""


def canvas_count(drv, token=DOWN):
    url = drv.execute_script("const v = window.MACE.state.viewers['viewer-main']; v.paintNow(); return v.getCanvas().toDataURL('image/png')")
    return drv.execute_async_script(COUNT, url, token)


def export_png(drv):
    """File › Export Image as PNG (the export reads the canvas): the data URL it would download."""
    drv.execute_script("window.__mace.run('file.exportImage')")
    H.wait(drv, "const d = document.getElementById('export-image'); return d && d.open", 10)
    drv.execute_script("""const d = document.getElementById('export-image'); d.querySelector('[data-k="format"]').value = 'png';
        d.querySelector('[data-k="triad"]').checked = false; d.dispatchEvent(new Event('change', {bubbles: true}));""")
    return drv.execute_async_script("""const done = arguments[0]; window.__maceExportHook = (url) => { window.__maceExportHook = null; done(url); };
        document.querySelector('#export-image [data-v="export"]').click();""")


def test_a_magnetic_cif_shows_its_own_spins(app):
    drv = app.drv
    open_doc(drv, "spin/" + MCIF.name)
    before = history(drv)
    every = wait_spins(drv, 6, 16)
    got = own(every)
    syms = symbols(drv)
    assert {syms[a["atom"]] for a in every} == {"Ni"}, every
    assert sorted(a["sign"] for a in got) == [-1, -1, -1, 1, 1, 1], got
    assert all(a["token"] == (UP if a["sign"] > 0 else DOWN) for a in got), got
    assert all(a["mark"] == "" for a in got)
    # equal moments, equal arrows: the largest moment's length along c, up arrows pointing up
    for a in every:
        assert abs(length(a) - drawn(a, 1.2 / 0.7)) < 1e-6, a
    text = legend(drv)
    assert "up" in text and "down" in text, text
    assert f"{MCIF.name} · starting moments (μB), largest 1.9. Arrows show sign and size, not direction." in text, text
    assert history(drv) == before, "the arrows changed the document"
    assert not H.errors(drv)


def test_a_finished_run_shows_its_moments(app):
    drv = app.drv
    from mace.properties import display
    open_doc(drv, f"spin/{NIO_QE.name}.pwo")
    got = own(wait_spins(drv, 2, 9))
    syms = symbols(drv)
    assert [syms[a["atom"]] for a in got] == ["Ni", "Ni"] and sorted(a["sign"] for a in got) == [-1, 1], got
    lengths = [length(a) for a in got]
    assert abs(lengths[0] / lengths[1] - 1.3825 / 1.3825) < 1e-9 and abs(lengths[0] - drawn(got[0], 1.2 / 0.7)) < 1e-6, lengths
    largest = display.format_value(1.3825, display.describe("magnetic_max_site_moment_mub")["precision"])
    assert f"Computed moments (μB), largest {largest}. Arrows show sign and size, not direction." in legend(drv)
    assert "Changed" not in legend(drv)


def test_a_changed_site_is_marked_ringed_and_named(app):
    drv = app.drv
    open_doc(drv, app.changed)
    got = own(wait_spins(drv, 2, 9))
    marks = {a["atom"]: a["mark"] for a in got}
    assert marks == {0: "", 1: "changed"}, got
    assert drv.execute_script("return window.__mace.viewport.scene().spinRingAtoms()") == 1
    assert "Changed from the starting pattern: Ni2." in legend(drv), legend(drv)


def test_no_moments_grays_the_switch_with_its_reason(app):
    drv = app.drv
    open_doc(drv, f"spin/{DIA_QE.name}.pwo")
    H.wait(drv, "const x = document.querySelector('#inspector [data-spin-arrows]'); return !!x && x.disabled", 20)
    s = switch(drv)
    assert s == {"checked": False, "disabled": True, "label": "Spin arrows", "description": NO_SPINS}, s
    assert spins(drv) == [] and legend(drv) == ""


def test_a_symmetric_deck_without_its_output_says_so_and_draws_no_arrow(app):
    drv = app.drv
    open_doc(drv, "spin/" + AFM2.name)
    H.wait(drv, "return window.__mace.viewport.scene().spinLegendText() !== ''", 20)
    assert spins(drv) == []
    assert ("This deck sets starting spins on atoms 3, 4 in CRYSTAL's numbering; open its output to see them on the "
            "atoms.") in legend(drv)


def test_the_switch_the_preview_and_the_theme_keep_the_arrows(app):
    drv = app.drv
    open_doc(drv, "spin/" + MCIF.name)
    got = wait_spins(drv, 6, 16)
    assert switch(drv)["checked"] is True
    set_switch(drv, False)
    assert wait_spins(drv, 0, 0) == [] and legend(drv) == ""
    set_switch(drv, True)
    assert wait_spins(drv, 6, 16) == got
    # a Builder preview (the scene's one preview layer) shown and cleared leaves the arrows
    drv.execute_script("""const sc = window.__mace.viewport.scene(), s = sc.doc.structure;
      sc.setPreview({atoms: {numbers: s.numbers, symbols: s.symbols, cart: s.cart}, cell: s.cell, kind: 'test'});""")
    frames(drv, 2)
    assert spins(drv) == got
    drv.execute_script("window.__mace.viewport.scene().setPreview(null)")
    frames(drv, 2)
    assert spins(drv) == got
    for theme in ("light", "dark"):
        drv.execute_script("window.__mace.settings.set('theme', arguments[0])", theme)
        frames(drv, 6)
        assert wait_spins(drv, 6, 16) == got, theme
        assert canvas_count(drv) > 0, theme
    drv.execute_script("window.__mace.settings.set('theme', 'light')")
    frames(drv, 4)


def test_a_png_export_holds_the_arrows_and_not_after_they_are_off(app):
    drv = app.drv
    open_doc(drv, "spin/" + MCIF.name)
    wait_spins(drv, 6, 16)
    url = export_png(drv)
    assert drv.execute_async_script(COUNT, url, DOWN) > 0
    set_switch(drv, False)
    wait_spins(drv, 0, 0)
    url = export_png(drv)
    assert drv.execute_async_script(COUNT, url, DOWN) == 0
    set_switch(drv, True)
    wait_spins(drv, 6, 16)


def test_a_primitive_deck_beside_its_start_shows_its_starting_pattern(app):
    drv = app.drv
    open_doc(drv, "spin/NiO_AFM-1.d12")
    every = wait_spins(drv, 2, 9)
    syms = symbols(drv)
    assert [(syms[a["atom"]], a["atom"], a["sign"]) for a in own(every)] == [("Ni", 2, 1), ("Ni", 3, -1)], every
    # the sign only: every arrow 1.8 Å, or the atom's diameter and 0.7 Å when that is longer
    for a in every:
        assert abs(length(a) - drawn(a, 1)) < 1e-6, a
    assert "NiO_AFM-1.d12 · starting pattern. Arrows show the sign only: MACE sets no spin direction." in legend(drv)


def test_an_edit_that_rebuilds_the_atoms_puts_the_line_in_place_of_the_arrows(app):
    drv = app.drv
    open_doc(drv, "spin/" + MCIF.name)
    wait_spins(drv, 6, 16)
    done = drv.execute_async_script("""const done = arguments[0], E = window.__maceEd, ed = E.active();
      E.editing.edit(ed, 'supercell', {matrix: [[2, 0, 0], [0, 1, 0], [0, 0, 1]]}, {wait: true}).then((r) => done(!!r), () => done(false));""")
    assert done, "the supercell was not applied"
    H.wait(drv, "return window.__mace.viewport.scene().spinLegendText().includes(arguments[0])", 20, EDITED)
    assert spins(drv) == []
    drv.execute_async_script("""const done = arguments[0], E = window.__maceEd;
      Promise.resolve(E.editing.undo(E.active())).then(() => done(true), () => done(false));""")
    got = own(wait_spins(drv, 6, 16))
    assert EDITED not in legend(drv) and sorted(a["sign"] for a in got) == [-1, -1, -1, 1, 1, 1]


def svg_note(drv):
    """The SVG note of File › Export Image (its text, shown with the SVG format)."""
    drv.execute_script("window.__mace.run('file.exportImage')")
    H.wait(drv, "const d = document.getElementById('export-image'); return d && d.open && !!d.querySelector('.svg-note')", 10)
    text = drv.execute_script("const d = document.getElementById('export-image'); const t = d.querySelector('.svg-note').textContent; d.close(); return t")
    frames(drv, 2)
    return text


def test_the_svg_note_names_the_arrows_only_while_they_are_shown(app):
    drv = app.drv
    open_doc(drv, "spin/" + MCIF.name)
    wait_spins(drv, 6, 16)
    assert SVG_NOTE in svg_note(drv)
    set_switch(drv, False)
    wait_spins(drv, 0, 0)
    assert SVG_NOTE not in svg_note(drv)
    set_switch(drv, True)
    wait_spins(drv, 6, 16)


#: holds back /api/moments for the named files by the given milliseconds (the page's own fetch, wrapped once), and
#: records for each file the number of scene draws ("vp:draw" measures) when its answer came back
LATE = """const late = arguments[0];
  if (!window.__magkLate) {
    const real = window.fetch.bind(window);
    window.__magkLate = {hold: {}, at: {}};
    window.fetch = (url, init) => {
      const m = String(url).match(/api\\/moments\\?path=([^&]+)/), path = m ? decodeURIComponent(m[1]) : null;
      const hold = path ? window.__magkLate.hold[path] : 0;
      if (!hold) return real(url, init);
      return new Promise((r) => setTimeout(r, hold)).then(() => real(url, init)).then((res) => {
        window.__magkLate.at[path] = performance.getEntriesByName('vp:draw', 'measure').length; return res; });
    };
  }
  Object.assign(window.__magkLate.hold, late);"""
DRAWS = "return performance.getEntriesByName('vp:draw', 'measure').length"


def test_an_answer_after_the_document_is_shown_draws_its_arrows_without_a_later_draw(app):
    """The first draw of an opening file is a stand-in the document adopts without a redraw; the moments' answer,
    held back until the document is shown, is drawn when it arrives, with no draw of the structure after it."""
    drv = app.drv
    drv.execute_script(LATE, {"spin/late.mcif": 4000})
    open_doc(drv, "spin/late.mcif")
    assert spins(drv) == [] and drv.execute_script("return !('spin/late.mcif' in window.__magkLate.at)"), "came early"
    got = own(wait_spins(drv, 6, 16))
    at = drv.execute_script("return window.__magkLate.at['spin/late.mcif']")
    assert drv.execute_script(DRAWS) == at, "the arrows waited for a later draw"
    assert sorted(a["sign"] for a in got) == [-1, -1, -1, 1, 1, 1]


def test_a_switch_while_an_answer_is_on_its_way_draws_the_shown_documents_arrows(app):
    """A file's answer that arrives after another document is shown is not drawn on that document."""
    drv = app.drv
    drv.execute_script(LATE, {"spin/slow.mcif": 4000})
    open_doc(drv, "spin/slow.mcif")
    assert spins(drv) == []
    drv.execute_async_script("const done = arguments[1]; window.__mace.open(arguments[0]).then(() => done(1))", "spin/NiO_AFM-1.d12")
    H.wait(drv, """const sc = window.__mace.viewport.scene(); return !!sc.doc && sc.doc.path === arguments[0]""", 30,
           "spin/NiO_AFM-1.d12")
    every = wait_spins(drv, 2, 9)
    H.wait(drv, "return 'spin/slow.mcif' in window.__magkLate.at", 20)
    frames(drv, 6)
    assert drv.execute_script("return window.__mace.viewport.scene().doc.path") == "spin/NiO_AFM-1.d12"
    assert spins(drv) == every and [a["atom"] for a in own(every)] == [2, 3], spins(drv)
    assert "NiO_AFM-1.d12" in legend(drv) and "slow.mcif" not in legend(drv), legend(drv)


def test_opening_and_closing_documents_keeps_one_listener_for_answers(app):
    """The scene listens once for the page: after documents are opened and closed, one answer for the shown file
    makes one resync."""
    drv = app.drv
    for _ in range(3):
        open_doc(drv, "spin/" + MCIF.name)
        wait_spins(drv, 6, 16)
        open_doc(drv, f"spin/{NIO_QE.name}.pwo")
        wait_spins(drv, 2, 9)
    n = drv.execute_script("""performance.clearMarks('vp:spins:resync');
      document.dispatchEvent(new CustomEvent('mace-spin-arrows', {detail: {path: window.__mace.viewport.scene().doc.path}}));
      document.dispatchEvent(new CustomEvent('mace-spin-arrows', {detail: {path: 'spin/not-this-one.mcif'}}));
      return performance.getEntriesByName('vp:spins:resync').length""")
    assert n == 1, n
    assert wait_spins(drv, 2, 9)


def test_an_answer_with_no_moments_makes_the_listener_render_nothing(app):
    """A render in the task of another listener's redraw loses the structure layer: the listener renders only when
    the arrows or the legend changed, in a later frame. A run with no moments: its answer is taken (a resync) and
    nothing is rendered."""
    drv = app.drv
    marks = "return [performance.getEntriesByName('vp:spins:resync').length, performance.getEntriesByName('vp:spins:render').length]"
    drv.execute_script("performance.clearMarks('vp:spins:resync'); performance.clearMarks('vp:spins:render')")
    open_doc(drv, "spin/flat.pwo")
    H.wait(drv, "const x = document.querySelector('#inspector [data-spin-arrows]'); return !!x && x.disabled", 20)
    frames(drv, 6)
    resync, render = drv.execute_script(marks)
    assert resync >= 1 and render == 0, (resync, render)

