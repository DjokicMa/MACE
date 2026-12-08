"""U-209 (UXR-G3 G3-40): the Settings dialog's size and its rows' places, in Firefox and Chromium.

The dialog takes min(1100 px, 90 % of the window) by min(760 px, 85 %): 1100 x 760 on a 1920x1080 window, 1100 x 680
on 1280x800. A section opens at its top (its heading in sight, after the pane was scrolled down in another section), and
a label of two lines gives its row the height. Rows moved, keys unchanged: Plot style and the four family styles to
Plots; Normal-mode amplitude to Viewport (Style); IR line shape to Plots; the Export rows stay in Files and data under a
sub-heading "Export"; the DOS carrier temperature to Files and data, and Properties is no section any more."""
import pytest

import guiharness as H
import test_uxr2_q_guard_e2e as G

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")

BOX = "const r = document.querySelector('#settings').getBoundingClientRect(); return [Math.round(r.width), Math.round(r.height)]"


@pytest.fixture(scope="module", params=G.BROWSERS)
def app(request, tmp_path_factory):
    a = G.start(tmp_path_factory.mktemp(f"uxr2q_layout_{request.param}"), request.param)
    try:
        yield a
    finally:
        H.set_viewport(a.drv, 1280, 800)
        G.stop(a)


def close(drv):
    drv.execute_script("document.querySelectorAll('dialog[open]').forEach((d) => d.close())")


@pytest.mark.parametrize("size,want", [((1920, 1080), [1100, 760]), ((1280, 800), [1100, 680])])
def test_the_dialog_uses_the_window(app, size, want):
    drv = app.drv
    H.set_viewport(drv, *size)
    G.open_settings(drv, "viewport")
    got = drv.execute_script(BOX)
    assert all(abs(g - w) <= 1 for g, w in zip(got, want)), (size, got, want)
    close(drv)
    H.set_viewport(drv, 1280, 800)


def test_a_section_opens_at_its_top(app):
    drv = app.drv
    G.open_settings(drv, "viewport")
    drv.execute_script("const p = document.querySelector('#settings .set-pane'); p.scrollTop = p.scrollHeight")
    assert drv.execute_script("return document.querySelector('#settings .set-pane').scrollTop") > 100
    for sec in ("mace", "appearance", "files"):
        G.section(drv, sec)
        got = drv.execute_script("""const p = document.querySelector('#settings .set-pane'), h = p.querySelector('h3.set-h');
            return [p.scrollTop, h.getBoundingClientRect().top >= p.getBoundingClientRect().top]""")
        assert got == [0, True], (sec, got)
        drv.execute_script("const p = document.querySelector('#settings .set-pane'); p.scrollTop = p.scrollHeight")
    close(drv)


def test_a_two_line_label_gives_its_row_the_height(app):
    drv = app.drv
    G.open_settings(drv)
    bad = []
    for sec in ("appearance", "viewport", "plots", "files", "mace", "advanced"):
        G.section(drv, sec)
        bad += drv.execute_script("""return [...document.querySelectorAll('#settings .set-pane .set-row')].filter((r) => r.offsetParent)
            .map((r) => [r.dataset.row, r.getBoundingClientRect(), (r.querySelector(':scope > label, :scope > .lbl') || r).getBoundingClientRect()])
            .filter(([, row, lab]) => lab.bottom > row.bottom + 0.5).map(([k]) => k)""")
    assert bad == [], bad
    close(drv)


def test_rows_sit_in_their_sections(app):
    drv = app.drv
    d = G.dump(drv)
    where = {r[0]: r[1] for r in d["schema"]}
    assert "properties" not in d["sections"], d["sections"]
    for key, sec in (("plots.style", "plots"), ("plots.style.band", "plots"), ("plots.style.spectra", "plots"),
                     ("plots.style.maps", "plots"), ("plots.style.scf", "plots"), ("freq.amplitudeScale", "viewport"),
                     ("spectra.lineShape", "plots"), ("export.dpi", "files"), ("export.units", "files"),
                     ("export.vectorShading", "files")):
        assert where[key] == sec, (key, where[key])
    assert next(r[1] for r in d["site"] if r[0] == "properties.dos_temperature_k") == "files"
    group = {r[0]: r[6] for r in d["schema"]}
    assert group["freq.amplitudeScale"] == "style"
    G.open_settings(drv, "files")
    H.wait(drv, "return !!document.querySelector(\"#settings [data-row='site:properties.dos_temperature_k'] input\")", 60)
    # the Export rows follow their own sub-heading, after the section's other rows
    got = drv.execute_script("""const p = document.querySelector('#settings .set-pane'), h = p.querySelector('h4.set-sub[data-group=export]');
        if (!h) return null;
        const after = []; for (let e = h.nextElementSibling; e && e.matches('.set-row'); e = e.nextElementSibling) after.push(e.dataset.row);
        return [h.textContent, after]""")
    assert got == ["Export", ["export.dpi", "export.units", "export.vectorShading"]], got
    G.open_settings(drv, "viewport")
    assert drv.execute_script("const r = document.querySelector(\"#settings [data-row='freq.amplitudeScale']\"); return r && r.closest('details').dataset.group") == "style"
    nav = drv.execute_script("return [...document.querySelectorAll('#settings .set-nav-item')].map((b) => b.dataset.sec)")
    assert "properties" not in nav, nav
    close(drv)
    assert not H.errors(drv), H.errors(drv)
