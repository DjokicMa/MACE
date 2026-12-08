"""The Explorer's file operations in the browser (Marcus, 2026-11-05: "do it in 1.1.7"): a multi-selection to the Trash with
the count confirmed and Undo, F2 Rename, a drag onto a folder row, Move to…, New Folder…, the Trash dialog
(restore, an item of another folder, Empty Trash's "forever" confirmation), the keyboard, File › Export
Structure's code inputs and Submit… on every code's input. The real `mace gui` on a copy of examples/gui,
headless Firefox; the trash lives in the test's folder (site.toml [gui] trash_dir), never in $SCRATCH or
~/.local/share. Every path and count below is the test's own files."""
import shutil

import pytest

import guiharness as H
import p4util as U

pytest.importorskip("selenium.webdriver")
from selenium.webdriver.common.action_chains import ActionChains  # noqa: E402
from selenium.webdriver.common.keys import Keys  # noqa: E402

EC = H.REPO_ROOT / "examples" / "suite" / "5-molecule-0d" / "EC" / "OPT" / "EC_opt.cif"
QE_IN = H.REPO_ROOT / "tests" / "data" / "qe" / "F08b_hbn_vcrelax_2dxy" / "F08b_hbn_vcrelax_2dxy.pwi"
LMP_IN = H.REPO_ROOT / "tests" / "data" / "lammps" / "h4-EC-ftol0" / "job.lmp"
SI = (H.EXAMPLES / "structures" / "Si.cif").read_text()


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("fileops")
    root = H.examples_copy(tmp)
    (root / "work" / "sub").mkdir(parents=True)
    (root / "work" / "sub" / "keep.cif").write_text(SI)
    shutil.copy(EC, root / "structures" / "EC_opt.cif")
    (root / "inputs").mkdir()
    shutil.copy(QE_IN, root / "inputs" / "hbn.pwi")
    shutil.copy(LMP_IN, root / "inputs" / "ec.lmp")
    site = tmp / "site.toml"
    site.write_text(f'[gui]\ntrash_dir = "{tmp / "trash"}"\n')
    a = U.start_app(tmp, root=root, MACE_SITE_CONFIG=str(site), XDG_DATA_HOME=str(tmp / "data"), SCRATCH="")
    try:
        yield a + (tmp, site)
    finally:
        U.stop_app(a)


@pytest.fixture
def fresh(app):
    drv = app[0]
    ActionChains(drv).reset_actions()          # no key left held by a test that stopped half way
    U.reset(drv)
    drv.execute_script("window.MACE.state.selected.clear(); window.MACE.renderFiles()")
    return app


def put(root, rel, text=SI):
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)
    return p


def listed(drv, rel):
    """Reload the listing (the folder watcher would, in a moment) and wait for the row."""
    drv.execute_async_script("const d = arguments[0]; window.MACE.loadFiles().then(() => d(true))")
    H.wait(drv, f"return !!document.querySelector('#file-list .file[data-path=\"{rel}\"]')", 10)
    return drv.find_element("css selector", f'#file-list .file[data-path="{rel}"]')


def dialog_open(drv, did, timeout=10):
    H.wait(drv, f"const d = document.getElementById('{did}'); return !!d && d.open", timeout)
    return drv.find_element("css selector", f"#{did}")


def toast_button(drv, label):
    H.wait(drv, f"return [...document.querySelectorAll('#toasts .toast2 button')].some((b) => b.textContent === '{label}')", 10)
    drv.execute_script(f"[...document.querySelectorAll('#toasts .toast2 button')].find((b) => b.textContent === '{label}').click()")


def focus_row(drv, rel):
    drv.execute_script(f"document.querySelector('#file-list .file[data-path=\"{rel}\"]').focus()")
    assert drv.execute_script("return window.__mace.ctx().explorerFocus") is True


# ------------------------------------------------------------------ 7: selection, Trash, Undo
def test_two_picked_files_go_to_the_trash_after_the_count_is_confirmed_and_undo_brings_them_back(fresh):
    drv, root = fresh[0], fresh[2]
    a, b = put(root, "work/a.cif"), put(root, "work/b.cif")
    listed(drv, "work/a.cif")
    listed(drv, "work/b.cif")
    for rel in ("work/a.cif", "work/b.cif"):          # Ctrl-click (each click redraws the list: found again)
        drv.execute_script("document.querySelector(`#file-list .file[data-path=\"${arguments[0]}\"]`)"
                           ".dispatchEvent(new MouseEvent('click', {bubbles: true, cancelable: true, ctrlKey: true}))", rel)
    assert sorted(drv.execute_script("return [...window.MACE.state.selected]")) == ["work/a.cif", "work/b.cif"]
    focus_row(drv, "work/b.cif")
    U.keys(drv, Keys.DELETE)
    d = dialog_open(drv, "fo-trash")
    assert d.find_element("css selector", "h2").text == "Move 2 Items to Trash?"
    assert "Move 2 items to Trash?" in d.text and "work/a.cif" in d.text and "work/b.cif" in d.text
    assert a.is_file() and b.is_file()                      # nothing moves before the click
    drv.execute_script("document.querySelector('#fo-trash [data-r=yes]').click()")
    H.wait(drv, "return [...document.querySelectorAll('#toasts .toast2')].some((t) => t.textContent.includes('Moved 2 items to Trash'))", 15)
    assert not a.exists() and not b.exists()
    assert not drv.execute_script("return document.querySelector('#file-list .file[data-path=\"work/a.cif\"]')")
    toast_button(drv, "Undo")
    H._poll(lambda: (a.is_file() and b.is_file()), 15)
    assert a.read_text() == SI and b.read_text() == SI
    # one item goes to the Trash at once (Undo is in the notice): no confirmation
    listed(drv, "work/a.cif")
    focus_row(drv, "work/a.cif")
    drv.execute_script("window.MACE.state.selected.clear()")
    U.keys(drv, Keys.DELETE)
    H.wait(drv, "return [...document.querySelectorAll('#toasts .toast2')].some((t) => t.textContent.includes('Moved a.cif to Trash'))", 15)
    assert not drv.execute_script("const d = document.getElementById('fo-trash'); return !!d && d.open")
    assert not a.exists()
    U.no_errors(drv)


def test_delete_in_the_explorer_never_deletes_atoms(fresh):
    """With a structure open and atoms selected, Delete in the Explorer is Move to Trash; in the 3D view it stays
    the structure's Delete."""
    drv, root = fresh[0], fresh[2]
    U.open_doc(drv, "structures/MgO.cif")
    drv.execute_script("window.__mace.run('select.all')")
    n = drv.execute_script("return window.__mace.doc().structure.numbers.length")
    put(root, "work/del.cif")
    listed(drv, "work/del.cif")
    focus_row(drv, "work/del.cif")
    assert drv.execute_script("return window.__mace.menuReason('edit.delete')") != ""
    U.keys(drv, Keys.DELETE)
    H.wait(drv, "return [...document.querySelectorAll('#toasts .toast2')].some((t) => t.textContent.includes('Moved del.cif to Trash'))", 15)
    assert drv.execute_script("return window.__mace.doc().structure.numbers.length") == n
    U.no_errors(drv)


def test_f2_renames_one_file(fresh):
    drv, root = fresh[0], fresh[2]
    put(root, "work/r1.cif")
    listed(drv, "work/r1.cif")
    focus_row(drv, "work/r1.cif")
    U.keys(drv, Keys.F2)
    dialog_open(drv, "fo-rename")
    box = drv.find_element("css selector", "#fo-rename-name")
    assert box.get_attribute("value") == "r1.cif"
    # the stem is picked, so typing replaces the name and keeps the extension
    assert drv.execute_script("const i = document.getElementById('fo-rename-name'); return [i.selectionStart, i.selectionEnd]") == [0, 2]
    box.send_keys("r2")
    box.send_keys(Keys.ENTER)
    H.wait(drv, "const d = document.getElementById('fo-rename'); return !d.open", 10)
    assert (root / "work" / "r2.cif").is_file() and not (root / "work" / "r1.cif").exists()
    # a name that exists: refused in the dialog with the reason, the dialog stays
    put(root, "work/r3.cif")
    drv.execute_script("window.__mace.run('explorer.rename', {path: 'work/r2.cif'})")
    dialog_open(drv, "fo-rename")
    box = drv.find_element("css selector", "#fo-rename-name")
    box.clear()
    box.send_keys("r3.cif", Keys.ENTER)
    H.wait(drv, "return document.querySelector('#fo-rename .fo-err').textContent === 'r3.cif already exists in work'", 10)
    U.keys(drv, Keys.ESCAPE)
    assert not drv.execute_script("return document.getElementById('fo-rename').open")
    U.no_errors(drv)


def test_a_file_dragged_onto_a_folder_row_moves_there(fresh):
    drv, root = fresh[0], fresh[2]
    put(root, "work/drag.cif")
    listed(drv, "work/drag.cif")
    over = drv.execute_script("""
        const dt = new DataTransfer();
        const row = document.querySelector('#file-list .file[data-path="work/drag.cif"]');
        const dest = document.querySelector('#file-list .folder[data-dir="work/sub"]');
        row.dispatchEvent(new DragEvent('dragstart', {bubbles: true, cancelable: true, dataTransfer: dt}));
        dest.dispatchEvent(new DragEvent('dragover', {bubbles: true, cancelable: true, dataTransfer: dt}));
        const lit = dest.classList.contains('drop-into');
        dest.dispatchEvent(new DragEvent('drop', {bubbles: true, cancelable: true, dataTransfer: dt}));
        row.dispatchEvent(new DragEvent('dragend', {bubbles: true, dataTransfer: dt}));
        return [JSON.parse(dt.getData('application/x-mace-paths')), lit];""")
    assert over == [["work/drag.cif"], True], over
    H._poll(lambda: (root / "work" / "sub" / "drag.cif").is_file(), 15)
    assert (root / "work" / "sub" / "drag.cif").is_file() and not (root / "work" / "drag.cif").exists()
    H.wait(drv, "return [...document.querySelectorAll('#toasts .toast2')].some((t) => t.textContent.includes('Moved 1 item to work/sub'))", 10)
    U.no_errors(drv)


def test_move_to_lists_the_folders(fresh):
    drv, root = fresh[0], fresh[2]
    put(root, "work/m.cif")
    listed(drv, "work/m.cif")
    drv.execute_script("window.__mace.run('explorer.moveTo', {path: 'work/m.cif'})")
    d = dialog_open(drv, "fo-move")
    dirs = drv.execute_script("return [...document.querySelectorAll('#fo-move .fo-dir')].map((x) => [x.dataset.dir, x.querySelector('input').disabled])")
    assert dirs[0] == ["", False] and ["work", True] in dirs and ["work/sub", False] in dirs and ["structures", False] in dirs, dirs
    assert d.find_element("css selector", "h2").text == "Move 1 Item to…"
    drv.execute_script("document.querySelector('#fo-move .fo-dir[data-dir=\"work/sub\"] input').click();"
                       "document.querySelector('#fo-move [data-r=yes]').click()")
    H._poll(lambda: (root / "work" / "sub" / "m.cif").is_file(), 15)
    assert (root / "work" / "sub" / "m.cif").is_file()
    U.no_errors(drv)


def test_new_folder_shows_as_an_empty_folder_row(fresh):
    drv, root = fresh[0], fresh[2]
    drv.execute_script("window.__mace.run('explorer.newFolder', {dir: 'work'})")
    d = dialog_open(drv, "fo-new")
    assert "In work" in d.text
    box = drv.find_element("css selector", "#fo-new-name")
    box.send_keys("fresh", Keys.ENTER)
    H.wait(drv, "return !document.getElementById('fo-new').open", 10)
    assert (root / "work" / "fresh").is_dir()
    H.wait(drv, "return !!document.querySelector('#file-list .folder.no-files[data-dir=\"work/fresh\"]')", 15)
    U.no_errors(drv)


# ------------------------------------------------------------------ 7: the Trash dialog
def test_the_trash_dialog_lists_restores_and_empties(fresh):
    from mace.gui import trash
    drv, root, tmp, site = fresh[0], fresh[2], fresh[6], fresh[7]
    for k in [m["id"] for m in trash.items(trash.config({"MACE_SITE_CONFIG": str(site)}, {}))]:
        trash.delete(trash.config({"MACE_SITE_CONFIG": str(site)}, {}), [k])
    put(root, "work/t.cif")
    listed(drv, "work/t.cif")
    drv.execute_script("window.__mace.run('explorer.trash', {path: 'work/t.cif'})")
    H.wait(drv, "return [...document.querySelectorAll('#toasts .toast2')].some((t) => t.textContent.includes('Moved t.cif to Trash'))", 15)
    # an item another served folder trashed (same user, same trash)
    other = tmp / "other"
    other.mkdir(exist_ok=True)
    put(other, "far.cif")
    cfg = trash.config({"MACE_SITE_CONFIG": str(site)}, {})
    trash.put(cfg, other / "far.cif", other, "far.cif")
    drv.execute_script("window.__mace.run('file.trash')")
    d = dialog_open(drv, "trash-dlg")
    H.wait(drv, "return document.querySelectorAll('#trash-dlg .tr-row').length === 2", 10)
    rows = drv.execute_script("""return [...document.querySelectorAll('#trash-dlg .tr-row')].map((r) => [r.querySelector('.tr-name').textContent,
        r.querySelector('.tr-meta .muted').textContent, r.querySelector('[data-act=restore]').getAttribute('aria-disabled'),
        r.querySelector('[data-act=restore]').title])""")
    far = next(r for r in rows if r[0] == "far.cif")
    mine = next(r for r in rows if r[0] == "t.cif")
    assert far[1].startswith(f"from {other}") and far[2] == "true", far
    assert far[3] == f"Trashed from {other}: open that folder (File › Open Folder…) to restore it"
    assert mine[1].startswith("from work") and mine[2] is None, mine
    assert str(cfg.dir) in d.text and "Emptied after 7 days, at start · MACE" in d.text
    drv.execute_script("[...document.querySelectorAll('#trash-dlg .tr-row')].find((r) => r.querySelector('.tr-name').textContent === 't.cif')"
                       ".querySelector('[data-act=restore]').click()")
    H._poll(lambda: (root / "work" / "t.cif").is_file(), 15)
    assert (root / "work" / "t.cif").is_file()
    H.wait(drv, "return document.querySelectorAll('#trash-dlg .tr-row').length === 1", 10)
    drv.execute_script("document.querySelector('#trash-dlg [data-act=empty]').click()")
    c = dialog_open(drv, "fo-empty")
    assert "Delete 1 item forever? This cannot be undone." in c.text
    # a step that cannot be undone starts on Cancel
    assert drv.execute_script("return document.activeElement.dataset.r") == "no"
    drv.execute_script("document.querySelector('#fo-empty [data-r=yes]').click()")
    H.wait(drv, "return !!document.querySelector('#trash-dlg .tr-empty')", 10)
    assert trash.items(cfg) == []
    U.keys(drv, Keys.ESCAPE)
    assert not drv.execute_script("return document.getElementById('trash-dlg').open")
    U.no_errors(drv)


# ------------------------------------------------------------------ 7: the keyboard
def test_the_keyboard_reaches_every_new_control(fresh):
    drv, root = fresh[0], fresh[2]
    for n in ("k1", "k2", "k3"):
        put(root, f"work/{n}.cif")
    listed(drv, "work/k3.cif")
    focus_row(drv, "work/k1.cif")
    U.keys(drv, Keys.SHIFT, Keys.ARROW_DOWN)
    U.keys(drv, Keys.SHIFT, Keys.ARROW_DOWN)
    assert sorted(drv.execute_script("return [...window.MACE.state.selected]")) == ["work/k1.cif", "work/k2.cif", "work/k3.cif"]
    assert drv.execute_script("return document.activeElement.dataset.path") == "work/k3.cif"
    U.keys(drv, Keys.ARROW_UP)
    assert drv.execute_script("return document.activeElement.dataset.path") == "work/k2.cif"
    drv.execute_script("window.MACE.state.selected.clear(); window.MACE.renderFiles()")
    focus_row(drv, "work/k1.cif")
    U.keys(drv, Keys.CONTROL, "a")
    n = drv.execute_script("return document.querySelectorAll('#file-list .file[data-path]').length")
    assert drv.execute_script("return window.MACE.state.selected.size") == n > 3
    # the list is one Tab stop (UXR2-p2 row 4): one row holds tabIndex 0, every folder row takes the focus; Enter
    # opens a folder's menu
    assert drv.execute_script("return [...document.querySelectorAll('#file-list .file[data-path], #file-list .folder[data-dir]')]"
                              ".filter((r) => r.tabIndex === 0).length") == 1
    assert drv.execute_script("return [...document.querySelectorAll('#file-list .folder')].every((f) => f.tabIndex >= -1)")
    drv.execute_script("document.querySelector('#file-list .folder[data-dir=\"work/sub\"]').focus()")
    U.keys(drv, Keys.ENTER)
    H.wait(drv, "return !!document.querySelector('.menu[aria-label=\"Folder menu\"]')", 5)
    U.keys(drv, Keys.ESCAPE)
    # New Folder…: Tab goes from the name to Cancel and Create; Escape closes it
    drv.execute_script("window.__mace.run('explorer.newFolder', {dir: ''})")
    dialog_open(drv, "fo-new")
    seen = []
    for _ in range(4):
        U.keys(drv, Keys.TAB)
        seen.append(drv.execute_script("const a = document.activeElement; return a.dataset.r || a.id || a.getAttribute('aria-label') || a.tagName"))
    assert "no" in seen and "yes" in seen, seen
    U.keys(drv, Keys.ESCAPE)
    assert not drv.execute_script("return document.getElementById('fo-new').open")
    # Move to… on work/k1.cif alone: after the Ctrl+A above every folder's files are selected, so no folder is checked
    drv.execute_script("window.MACE.state.selected.clear(); window.MACE.state.selected.add('work/k1.cif'); window.MACE.renderFiles()")
    drv.execute_script("window.__mace.run('explorer.moveTo', {path: 'work/k1.cif'})")
    dialog_open(drv, "fo-move")
    assert drv.execute_script("return document.activeElement.name") == "fo-dir"
    U.keys(drv, Keys.ESCAPE)
    assert not drv.execute_script("return document.getElementById('fo-move').open")
    U.no_errors(drv)


# ------------------------------------------------------------------ 8: File › Export Structure
def test_export_structure_opens_setup_with_that_code(fresh):
    drv, base = fresh[0], fresh[1]
    U.open_doc(drv, "structures/MgO.cif")
    H.wait(drv, "return window.__mace.menuReason('file.export.QE') === '' && window.__mace.menuReason('file.export.LAMMPS') === ''", 30)
    drv.execute_script("window.__mace.run('file.export.QE')")
    H.wait(drv, "const s = document.querySelector('#su-code-name'); return !!s && s.value === 'qe'", 60)
    # a molecule: both codes set it up ("we should support whatever QE actually supports", Marcus Djokic,
    # 2026-11-14: QE writes a Martyna-Tuckerman box)
    st, _, codes = U.req(base, "api/setup/codes?path=structures/EC_opt.cif")
    qe = next(c for c in codes["codes"] if c["name"] == "qe")
    assert st == 200 and qe["offered"] is True and not qe["reason"], codes
    U.reset(drv)
    U.open_doc(drv, "structures/EC_opt.cif")
    H.wait(drv, "return window.__mace.menuReason('file.export.QE') === '' && window.__mace.menuReason('file.export.LAMMPS') === ''", 30)
    drv.execute_script("window.__mace.run('file.export.QE')")
    H.wait(drv, "const s = document.querySelector('#su-code-name'); return !!s && s.value === 'qe'", 60)
    U.reset(drv)
    U.open_doc(drv, "structures/EC_opt.cif")
    H.wait(drv, "return window.__mace.menuReason('file.export.LAMMPS') === ''", 30)
    drv.execute_script("window.__mace.run('file.export.LAMMPS')")
    H.wait(drv, "const s = document.querySelector('#su-code-name'); return !!s && s.value === 'lammps'", 60)
    U.no_errors(drv)


# ------------------------------------------------------------------ 9: Submit… on every code's input
def test_submit_takes_every_codes_input_from_the_explorer(fresh):
    drv = fresh[0]
    for rel in ("inputs/hbn.pwi", "inputs/ec.lmp", "outputs/Si_sp.d12"):
        assert drv.execute_script("return window.__mace.menuReason('explorer.submit', {path: arguments[0]})", rel) == "", rel
        assert drv.execute_script("return window.__mace.menuReason('explorer.runHere', {path: arguments[0]})", rel) == "", rel
    assert drv.execute_script("return window.__mace.menuReason('explorer.submit', {path: 'structures/MgO.cif'})") == \
        "Needs an input (.d12, .d3, .pwi, .lmp)"
    listed(drv, "inputs/hbn.pwi")
    drv.execute_script("""const r = document.querySelector('#file-list .file[data-path="inputs/hbn.pwi"]');
        r.scrollIntoView({block: 'center'}); const b = r.getBoundingClientRect();
        r.dispatchEvent(new MouseEvent('contextmenu', {bubbles: true, cancelable: true, button: 2, clientX: b.left + 20, clientY: b.top + b.height / 2}))""")
    H.wait(drv, "return !!document.querySelector('.menu[aria-label=\"Explorer menu\"]')", 5)
    off = drv.execute_script("""return [...document.querySelectorAll('.menu[aria-label="Explorer menu"] .menu-item')]
        .filter((b) => ['Submit…', 'Run on This Node…', 'Rename…', 'Move to…', 'Move to Trash', 'New Folder…'].includes(b.querySelector('.lbl').textContent))
        .map((b) => [b.querySelector('.lbl').textContent, b.getAttribute('aria-disabled')])""")
    assert sorted(off) == sorted([["Submit…", None], ["Run on This Node…", None], ["Rename…", None], ["Move to…", None],
                                  ["Move to Trash", None], ["New Folder…", None]]), off
    U.keys(drv, Keys.ESCAPE)
    U.no_errors(drv)


# ------------------------------------------------------------------ 10: the Undo note, only for a job's files
NOTE = "Running jobs could not be checked here"


def _toast(drv, text):
    return H.wait(drv, "return [...document.querySelectorAll('#toasts .toast2')].map((t) => t.textContent)"
                       ".find((t) => t.includes(arguments[0])) || ''", 15, text)


def test_the_undo_note_about_running_jobs_is_only_for_a_jobs_files(fresh):
    """Move to Trash of a plain file says nothing about jobs; of a folder holding a job script and its input, it says
    that running jobs could not be checked here (no scheduler and no MACE queue answers in this test's folder)."""
    drv, root = fresh[0], fresh[2]
    put(root, "work/plain.cif")
    listed(drv, "work/plain.cif")
    drv.execute_script("window.__mace.run('explorer.trash', {path: 'work/plain.cif'})")
    shown = _toast(drv, "Moved plain.cif to Trash")
    assert NOTE not in shown, shown
    put(root, "jobs/run1/run1.sh", "#!/bin/bash\n#SBATCH -J run1\n")
    put(root, "jobs/run1/run1.d12", (H.EXAMPLES / "outputs" / "Si_sp.d12").read_text())
    listed(drv, "jobs/run1/run1.sh")
    drv.execute_script("window.__mace.run('explorer.trash', {dir: 'jobs/run1'})")
    shown = _toast(drv, "Moved run1 to Trash")
    assert NOTE in shown, shown
    U.no_errors(drv)


# ------------------------------------------------------------------ 11: a long name keeps its details in view
def test_a_long_name_ellipsizes_and_its_details_stay_in_view(fresh):
    """At 1280 x 800 a 60-character CIF name loses its middle (the row's tooltip has the whole path) and the formula
    and atom count beside it stay drawn, inside the row."""
    drv, root = fresh[0], fresh[2]
    name = "a_very_long_structure_name_for_the_explorer_details_rows.cif"
    assert len(name) == 60
    rel = "work/" + name
    put(root, rel)
    U.reset(drv, 1280, 800)
    listed(drv, rel)
    H.wait(drv, "const d = window.MACE.state.details; return !!(d && d[arguments[0]] && d[arguments[0]].formula)", 60, rel)
    drv.execute_script("window.MACE.renderFiles()")
    got = drv.execute_script("""const b = document.querySelector(`#file-list .file[data-path="${arguments[0]}"]`);
        b.scrollIntoView({block: 'center'});
        const det = b.querySelector('.file-det'), head = b.querySelector('.mid-a'), r = b.getBoundingClientRect();
        const d = det ? det.getBoundingClientRect() : null;
        return {title: b.title, det: det ? det.textContent : null, shown: !!det && !det.classList.contains('cut')
                  && getComputedStyle(det).display !== 'none' && d.width > 0 && det.scrollWidth <= det.clientWidth + 1,
                inside: !!d && d.left >= r.left - 0.5 && d.right <= r.right + 0.5,
                ellipsized: head.scrollWidth > head.clientWidth + 1}""", rel)
    assert got["title"].startswith(rel) and got["det"] == "Si · 8 atoms", got      # Si.cif: Fd-3m, one site at 8a: 8 atoms
    assert got["shown"] and got["inside"] and got["ellipsized"], got
    U.reset(drv)
    U.no_errors(drv)
