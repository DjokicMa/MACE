"""UXR2-r1 in Firefox and Chromium, the small dialogs: the Biomolecule switches keep aria-checked with their box,
Edit Cell's two radios are one labeled group, the empty Trash is a sentence and its line says when it empties
(U-214 a to c, U-174); Transform Cell's Cell choice is a 2 x 2 grid and "Read this file as..." stays on one line
(U-217); Export Animation names a trajectory's frames and an optimization's steps (U-224); Calculate Bonds shows
"Drawn atoms only" whole, Report a Problem's link is in the app's link color, Update MACE with no release found says so
and takes the focus to its first control, and so does the Tunnel dialog (U-228, U-188, U-214 d)."""
import json
import shutil
from pathlib import Path

import pytest

import guiharness as H
import p4util as U
import test_uxr2_q_guard_e2e as G
from test_uxr2_r2_cells_link_e2e import frames

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "tests" / "data"


@pytest.fixture(scope="module", params=G.BROWSERS)
def app(request, tmp_path_factory):
    a = G.start(tmp_path_factory.mktemp(f"uxr2r1_dlg_{request.param}"), request.param, width=1400, height=900)
    try:
        (a.root / "bio").mkdir()
        shutil.copyfile(DATA / "builder_fetch" / "rcsb" / "1P9I.cif", a.root / "bio" / "1P9I.cif")
        shutil.copy(DATA / "mcif" / "NiO_afm_R-3m.mcif", a.root / "structures" / "NiO_afm_R-3m.mcif")
        from test_codes_lammps_read import assemble
        assemble("h5-EC-md", a.root / "md" / "h5-EC-md")     # a LAMMPS MD run and its dump (11 frames)
        a.drv.execute_async_script("window.MACE.loadFiles().then(arguments[0])")
        yield a
    finally:
        G.stop(a)


def clean(drv):
    drv.execute_script("document.querySelectorAll('dialog[open]').forEach((d) => d.close()); window.__mace.closeAll();"
                       "document.querySelectorAll('#toasts > *').forEach((t) => t.remove())")


def open_doc(drv, path, want="structure"):
    clean(drv)
    kind = drv.execute_async_script("const done = arguments[1]; window.__mace.open(arguments[0]).then((d) => done(d && d.kind))",
                                    path)
    assert kind == want, kind
    if want == "structure":
        H.wait(drv, "return window.__mace.viewport.displayed() > 0", 30)
    frames(drv, 4)


def run(drv, cmd, sel):
    drv.execute_script("window.__mace.run(arguments[0])", cmd)
    H.wait(drv, f"return !!document.querySelector(arguments[0])", 30, sel)
    frames(drv, 4)


def test_the_biomolecule_switches_keep_aria_checked(app):
    drv = app.drv
    open_doc(drv, "bio/1P9I.cif")
    H.wait(drv, "return !!document.querySelector('#inspector .insp-section[data-key=bio] .bio .bio-strip')", 30)
    drv.execute_script("const s = document.querySelector('#inspector .insp-section[data-key=bio]');"
                       "if (s.classList.contains('collapsed')) s.querySelector('.insp-head').click();")
    state = "return [...document.querySelectorAll('#inspector .bio input[role=switch]')].filter((t) => !t.disabled)" \
            ".map((t) => [t.getAttribute('aria-label'), t.checked, t.getAttribute('aria-checked')])"
    sw = drv.execute_script(state)
    assert sw and all(a == str(c).lower() for _, c, a in sw), sw
    for k in range(len(sw)):
        for _ in range(2):
            drv.execute_script("[...document.querySelectorAll('#inspector .bio input[role=switch]')].filter((t) => !t.disabled)"
                               "[arguments[0]].click()", k)
            frames(drv, 3)
            now = drv.execute_script(state)
            assert all(a == str(c).lower() for _, c, a in now), (k, now)


def test_edit_cells_radios_are_one_labeled_group(app):
    drv = app.drv
    open_doc(drv, "structures/MgO.cif")
    run(drv, "edit.editCell", "dialog[open] input[name=ec-keep]")
    g = drv.execute_script("const r = document.querySelector('dialog[open] input[name=ec-keep]').closest('[role=radiogroup]');"
                           "return r && [r.getAttribute('aria-label'), [...r.querySelectorAll('label')].map((l) => l.textContent.trim()),"
                           " r.querySelectorAll('input[name=ec-keep]').length]")
    assert g and g[0] and g[2] == 2 and g[1] == ["Keep atoms at fractional positions", "Keep Cartesian positions"], g


def _when(days):
    from mace.gui import trash
    t = trash.retention_text("days", days)
    return "Emptied " + t[:1].lower() + t[1:]


def test_the_empty_trash_is_a_sentence_and_says_when_it_empties(app):
    drv = app.drv
    clean(drv)
    run(drv, "file.trash", "dialog#trash-dlg[open] .tr-facts p")
    H.wait(drv, "return !!document.querySelector('#trash-dlg .tr-empty')", 20)
    lst = drv.execute_script("const l = document.querySelector('#trash-dlg .tr-list'); return [l.getAttribute('role'), l.textContent.trim()]")
    assert lst == [None, "The Trash is empty."], lst
    line = drv.execute_script("return document.querySelector('#trash-dlg .tr-when').textContent.trim()")
    from mace.gui import trash
    assert line.startswith(_when(trash.DEFAULT_DAYS) + " · "), (line, _when(trash.DEFAULT_DAYS))
    assert line.startswith("Emptied after 7 days, at start"), line
    # another number of days in Settings: the line follows the server's sentence
    st, _, r = U.post(app.base, "api/settings", {"settings": {"files.trashRetention": "days", "files.trashDays": 3}})
    assert st == 200, r
    clean(drv)
    run(drv, "file.trash", "dialog#trash-dlg[open] .tr-when")
    line = drv.execute_script("return document.querySelector('#trash-dlg .tr-when').textContent.trim()")
    assert line.startswith(_when(3) + " · "), line
    U.post(app.base, "api/settings", {"settings": {"files.trashDays": trash.DEFAULT_DAYS}})


def test_transform_cells_choice_is_a_two_by_two_grid(app):
    drv = app.drv
    open_doc(drv, "structures/NiO_afm_R-3m.mcif")
    run(drv, "build.transform", "dialog.builder-dialog[open] .segment[aria-label=Cell] [data-k=setting]")
    H.wait(drv, "return !!document.querySelector('#tr-readas-h')", 20)
    boxes = drv.execute_script("return [...document.querySelectorAll('dialog[open] .segment[aria-label=Cell] [data-k]')]"
                               ".filter((b) => !b.hidden).map((b) => { const r = b.getBoundingClientRect(); return [b.textContent, Math.round(r.top), Math.round(r.left)]; })")
    assert len(boxes) == 4, boxes
    tops, lefts = sorted({t for _, t, _ in boxes}), sorted({x for _, _, x in boxes})
    assert len(tops) == 2 and len(lefts) == 2, boxes
    lines = drv.execute_script("const h = document.querySelector('#tr-readas-h'), r = document.createRange(); r.selectNodeContents(h);"
                               "return new Set([...r.getClientRects()].map((x) => Math.round(x.top))).size")
    assert lines == 1, lines


def test_export_animation_names_what_it_steps(app):
    drv = app.drv
    for path, word in (("md/h5-EC-md/job.lammpstrj", "This view: the trajectory's frames"),
                       ("outputs/Ag2Br3_opt_unfinished.out", "This view: the optimization's steps")):
        open_doc(drv, path, want="trajectory")
        run(drv, "file.exportAnimation", "dialog[open] select[data-k=source]")
        opts = drv.execute_script("return [...document.querySelectorAll('dialog[open] select[data-k=source] option')].map((o) => o.textContent)")
        assert word in opts, (path, opts)


def test_calculate_bonds_shows_drawn_atoms_only_whole(app):
    drv = app.drv
    open_doc(drv, "structures/MgO.cif")
    run(drv, "build.calculateBonds", "dialog[open] select[data-k=bondedOutside]")
    fit = drv.execute_script("""const s = document.querySelector('dialog[open] select[data-k=bondedOutside]'), cs = getComputedStyle(s);
        const c = document.createElement('canvas').getContext('2d'); c.font = `${cs.fontWeight} ${cs.fontSize} ${cs.fontFamily}`;
        const need = Math.max(...[...s.options].map((o) => c.measureText(o.textContent).width));
        return [need, s.clientWidth - parseFloat(cs.paddingLeft) - parseFloat(cs.paddingRight)]""")
    assert fit[0] + 16 <= fit[1], fit


def _color(drv, css):
    return drv.execute_script("const e = document.createElement('span'); e.style.color = arguments[0]; document.body.appendChild(e);"
                              "const c = getComputedStyle(e).color; e.remove(); return c", css)


def test_report_a_problems_link_is_in_the_apps_link_color(app):
    drv = app.drv
    clean(drv)
    run(drv, "help.report", "dialog[open] #diag-issue")
    got = drv.execute_script("return getComputedStyle(document.querySelector('#diag-issue')).color")
    assert got == _color(drv, "var(--accent)"), (got, _color(drv, "var(--accent)"))


NO_TAG = {"channel": "release", "enabled": False, "checked_at": 1795000000,
          "report": {"channel": "release", "current": {"version": "1.2.0", "describe": "v1.2.0-preview", "branch": "main"},
                     "target": {}, "available": False, "state": "unknown"}}


def test_update_with_no_release_found_says_so_and_focuses_its_first_control(app):
    drv = app.drv
    clean(drv)
    # the server's answer when no tag is found, given to the dialog through the app's own api call
    drv.execute_script("""const M = window.MACE, real = M.__realApi || M.api; M.__realApi = real;
        M.api = (p, o) => (/^update(\\/|$)/.test(p) ? Promise.resolve(JSON.parse(arguments[0])) : real(p, o));""", json.dumps(NO_TAG))
    try:
        run(drv, "help.checkUpdates", "dialog#update-dlg[open] #upd-channel")
        H.wait(drv, "return !!document.querySelector('#update-dlg .upd-versions')", 20)
        txt = drv.execute_script("return document.querySelector('#update-dlg .upd-versions').textContent")
        assert "No release found." in txt and "?" not in txt and "()" not in txt, txt
        assert drv.execute_script("return document.activeElement && document.activeElement.id") == "upd-channel"
    finally:
        drv.execute_script("const M = window.MACE; if (M.__realApi) { M.api = M.__realApi; delete M.__realApi; }")


def test_the_tunnel_dialog_focuses_its_first_control(app):
    drv = app.drv
    clean(drv)
    run(drv, "help.tunnel", "dialog#tunnel[open]")
    got = drv.execute_script("""const d = document.querySelector('dialog#tunnel'), a = document.activeElement;
        const first = d.querySelector('.dlg-body :is(button, a[href])');
        return [a === d, a === first, a && a.tagName, first && first.tagName]""")
    assert got[0] is False and got[1] is True, got
