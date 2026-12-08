"""The 1.2.0 preview's fix round, LIV-SPEC §D's D1, D3, D4, D5 and D8 (FIX-P456f part f1), in a browser
(Firefox; Chromium with MACE_GUI_BROWSER=chromium).

- D1: an input file (.d12, .pwi, .lmp) opened as a structure has a ``Structure | Text`` switch on its document, the
  text document of the same file has it too, and View › Open as Text opens the active document's file as text.
- D3: Calculation Setup's Run on This Node… and Submit… for QE and LAMMPS do what CRYSTAL's do: they write the input
  (as Write Input does), then open the dialog on it; nothing runs before the dialog's own confirmation.
- D4: Preview opens the input the command writes as a text document beside Setup (CRYSTAL's deck document), with the
  run record's notes and Copy.
- D5: the Explorer lists a LAMMPS ``<stem>.data`` beside its ``<stem>.lmp`` (the name the LAMMPS reader reads,
  ``mace/codes/lammps/read.py``: ``inp.with_suffix(".data")``), and Preview's status names that second file with its
  size.
- D8: Open Editors (and the tabs) tell the structure and the text document of one file apart.

Every expected text is read at test time (V2): file names and sizes from the folder (the written files on disk), the
input's text from the file Write Input writes, the dialog titles from ``submit_dialog.js``'s own words (as
``test_setup_code_switch.py`` reads them), the notes from the written run record."""
import json
import os
import shutil
import subprocess

import pytest

import guiharness as H
import p4util as U
from test_setup_code_switch import CMD, code_pane, form

pytestmark = pytest.mark.gui
pytest.importorskip("selenium.webdriver")
pytest.importorskip("ase")

MGO = H.REPO_ROOT / "examples" / "gui" / "structures" / "MgO.cif"
SI_D12 = H.REPO_ROOT / "examples" / "gui" / "outputs" / "Si_sp.d12"
STATUS = ("const s = document.getElementById('su-code-status'); return s && !s.textContent.startsWith('Running ')"
          " && !s.textContent.startsWith('Building') && s.textContent")
DIALOG = "const d = document.querySelector('#submit-dialog[open]'); return d && d.querySelector('#submit-title').textContent"
LAUNCH = """return ['runHere', 'submit'].map((a) => { const b = document.querySelector(`#inspector [data-cs=${a}]`);
    return [b.disabled, b.title]; })"""
ACTIVE = "const d = window.__mace.doc(); return d && {id: d.id, kind: d.kind, title: d.title, path: d.path, src: d.srcPath || null}"
SWITCH = """const s = arguments[0] ? document.querySelector(arguments[0]) : null; if (!s || s.offsetParent === null) return null;
    return [...s.querySelectorAll('button')].map((b) => [b.textContent.trim(), b.getAttribute('aria-checked')])"""
ROWS = "return [...document.querySelectorAll('#editors-rows .file')].map((b) => b.textContent)"


def _browser_env(conf=None):
    """FONTCONFIG_FILE for the browser (guiharness.software_gl_env copies the process environment)."""
    if conf is None:
        os.environ.pop("FONTCONFIG_FILE", None)
    else:
        os.environ["FONTCONFIG_FILE"] = str(conf)


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("liv_d")
    site = tmp / "site.toml"
    site.write_text("")
    pseudo = tmp / "pseudo"
    pseudo.mkdir()
    root = tmp / "root"
    root.mkdir()
    shutil.copyfile(MGO, root / "MgO.cif")
    shutil.copyfile(SI_D12, root / "Si_sp.d12")
    a = U.start_app(tmp, width=1400, height=900, root=root, MACE_SITE_CONFIG=str(site), MACE_QE_PSEUDO_ROOT=str(pseudo))
    try:
        for name in ("MgO.cif", "Si_sp.d12"):
            H.wait(a[0], "return !!window.MACE.fileByPath(arguments[0])", 30, name)
        yield a
    finally:
        U.stop_app(a)
        for d, _, names in os.walk(pseudo):        # the unpacked families are read-only (tests/conftest.py)
            os.chmod(d, 0o755)
            for n in names:
                os.chmod(os.path.join(d, n), 0o644)


# the code pane's In place (layout beside): these cases read the written files beside the CIF; Own folder, the
# default since UXR2-SF2b row 7, is tests/gui/test_uxr2_SF2_save_e2e.py's
BESIDE = "const b = document.querySelector('#inspector .su-code-layout input[value=beside]'); if (b && !b.checked) b.click()"


def _write(drv, root, overwrite=True):
    """Write Input in the code pane; the written names (Write Input's own status line)."""
    drv.execute_script("const o = document.querySelector('#inspector [data-cs=overwrite]'); if (o.checked !== arguments[0]) o.click()",
                       overwrite)
    drv.execute_script(BESIDE)
    drv.execute_script("document.querySelector('#inspector [data-cs=write]').click()")
    status = H.wait(drv, STATUS, 300)
    assert status.startswith("Wrote "), status
    written = status[len("Wrote "):].split(" (kept ")[0].split(", ")
    assert all((root / w).is_file() for w in written), written
    return written


def _close_dialog(drv):
    drv.execute_script("document.querySelector('#submit-dialog [data-act=cancel]').click()")
    H.wait(drv, "return !document.querySelector('#submit-dialog[open]')", 30)


def _fits(drv, selector):
    """Each element of `selector`: [text, clipped] (its content wider or taller than its box)."""
    return drv.execute_script("""return [...document.querySelectorAll(arguments[0])].filter((e) => e.offsetParent !== null)
        .map((e) => [e.textContent.trim(), e.scrollWidth > e.clientWidth + 1 || e.scrollHeight > e.clientHeight + 1])""", selector)


def _launch_titles():
    """CRYSTAL's footer tooltips for the same two buttons (setup/panel.js footer), with "deck" read as "input"."""
    import re
    src = (H.REPO_ROOT / "mace" / "gui" / "static" / "js" / "setup" / "panel.js").read_text(encoding="utf-8")
    run = re.search(r'id: "runNow", [^\n]*?title: "([^"]+)"', src).group(1)
    sub = re.search(r'id: "submitNow", [^\n]*?title: "([^"]+)"', src).group(1)
    return tuple(t.replace("deck", "input") for t in (run, sub))


# ------------------------------------------------------------------------------------------------------------ D3
@pytest.mark.parametrize("code", ["qe", "lammps"])
def test_run_and_submit_write_the_input_then_open_the_dialog(app, code):
    """D3: before any write both buttons are enabled (no "Write the input first"); each writes the input the pane
    describes, then opens its dialog on it, as CRYSTAL's runNow/submitNow do."""
    drv, base, root = app[0], app[1], app[2]
    U.reset(drv, 1400, 900)
    for p in root.iterdir():                         # nothing written before: a clean folder but the sources
        if p.name not in ("MgO.cif", "Si_sp.d12") and p.is_file():
            p.unlink()
    code_pane(drv, "MgO.cif", code=code, calc_type="SP")
    off = drv.execute_script(LAUNCH)
    assert off[0][0] is False and off[1][0] is False, off
    assert "Write the input first" not in (off[0][1] + off[1][1]), off
    st, _, caps = U.req(base, "api/submit/capabilities")
    assert st == 200
    for act, title in (("runHere", "Run on This Node"), ("submit", "Submit to SLURM" if caps.get("sbatch") else "Run on This Node")):
        drv.execute_script(BESIDE)
        drv.execute_script("const o = document.querySelector('#inspector [data-cs=overwrite]'); if (!o.checked) o.click()")
        drv.execute_script(f"document.querySelector('#inspector [data-cs={act}]').click()")
        got = H.wait(drv, DIALOG, 300)
        assert got == title, (act, got)
        status = drv.execute_script("return document.getElementById('su-code-status').textContent")
        assert status.startswith("Wrote "), status
        written = status[len("Wrote "):].split(" (kept ")[0].split(", ")
        inp = next(w for w in written if w.endswith(".pwi" if code == "qe" else ".lmp"))
        assert (root / inp).is_file(), written
        H.wait(drv, "const d = document.querySelector('#submit-dialog[open]'); return d && d.textContent.includes(arguments[0])",
               60, inp)
        _close_dialog(drv)
    U.no_errors(drv)


def test_run_and_submit_say_what_they_do_and_fit(app):
    """D3's button row: the two tooltips say they write first (CRYSTAL's sentences, "deck" read as "input"), and no
    launch button or the status line is clipped at 1280x800 (the font of this machine; the DejaVu case below)."""
    drv = app[0]
    U.reset(drv, 1280, 800)
    code_pane(drv, "MgO.cif", code="qe", calc_type="SP")
    run, sub = _launch_titles()
    titles = drv.execute_script(LAUNCH)
    assert [t[1] for t in titles] == [run, sub], titles
    fits = _fits(drv, "#inspector .su-code-acts button, #su-code-status")
    assert fits and not [f for f in fits if f[1]], fits


# ------------------------------------------------------------------------------------------------------------ D4
def test_preview_opens_the_input_as_a_document_beside_setup(app):
    """D4: Preview's input is a text document in view (its text the bytes Write Input then writes), with Copy and the
    run record's notes; Setup stays open on the structure; nothing is written by the preview."""
    drv, root = app[0], app[2]
    U.reset(drv, 1400, 900)
    code_pane(drv, "MgO.cif", code="qe", calc_type="SP")
    src = drv.execute_script(ACTIVE)
    before = sorted(p.name for p in root.iterdir())
    drv.execute_script("document.querySelector('#inspector [data-cs=preview]').click()")
    status = H.wait(drv, STATUS, 300)
    assert status.startswith("Preview of "), status
    name = status[len("Preview of "):].split(":")[0]
    doc = H.wait(drv, "const d = window.__mace.doc(); return d && d.kind === 'text' && d.title === arguments[0] && "
                      "{id: d.id, kind: d.kind, title: d.title, setupFor: d.setupFor}", 30, name)
    assert doc["setupFor"] == src["id"], (doc, src)
    assert sorted(p.name for p in root.iterdir()) == before
    shown = drv.execute_script("""const b = document.getElementById('text-body'), r = b.getBoundingClientRect();
        return {text: b.textContent, top: r.top, bottom: r.bottom, h: innerHeight, shown: b.offsetParent !== null}""")
    assert shown["shown"] and shown["top"] < shown["h"] and shown["bottom"] > 0, shown
    assert "&control" in shown["text"].lower(), shown["text"][:200]
    assert drv.execute_script("return !!document.querySelector('#inspector .setup')")
    assert drv.execute_script("return window.__mace.setup.state().code.name") == "qe"
    note = drv.execute_script("return document.getElementById('text-note').textContent")
    assert drv.execute_script(CMD)["command"] in note, note
    drv.execute_script("window.__maceLastCopy = null; document.querySelector('#tab-text [data-text=copy]').click()")
    assert H.wait(drv, "return window.__maceLastCopy", 10) == shown["text"]
    written = _write(drv, root)
    rec = next(w for w in written if w.endswith(".mace.json"))
    inp = next(w for w in written if w.endswith(".pwi"))
    assert (root / inp).read_text(encoding="utf-8") == shown["text"]
    notes = list(dict.fromkeys(json.loads((root / rec).read_text(encoding="utf-8"))["run"]["qe"].get("notes") or []))
    got = drv.execute_script("return [...document.querySelectorAll('#text-notes p')].map((p) => p.textContent)")
    assert got == notes, (got, notes)
    U.no_errors(drv)


# ------------------------------------------------------------------------------------------------------------ D5
def test_the_lammps_data_file_is_listed_and_named_by_preview(app):
    """D5: Preview's status names the data file the input reads, with its size; after Write Input the Explorer lists
    ``<stem>.data`` beside ``<stem>.lmp`` and opens it as text."""
    drv, root = app[0], app[2]
    U.reset(drv, 1400, 900)
    code_pane(drv, "MgO.cif", code="lammps", calc_type="SP")
    drv.execute_script("document.querySelector('#inspector [data-cs=preview]').click()")
    status = H.wait(drv, STATUS, 300)
    assert status.startswith("Preview of "), status
    written = _write(drv, root)
    lmp = next(w for w in written if w.endswith(".lmp"))
    data = next(w for w in written if w.endswith(".data"))
    assert data == lmp[:-4] + ".data", written
    size = (root / data).stat().st_size
    kb = f"{size / 2 ** 20:.1f} MB" if size >= 2 ** 20 else f"{max(1, round(size / 1024))} KB"
    assert status == f"Preview of {lmp}: nothing written; Write Input also writes {data} ({kb})", status
    listed = H.wait(drv, "const f = window.MACE.fileByPath(arguments[0]); return f && f.kind", 30, data)
    assert listed, listed
    assert drv.execute_script("return !!document.querySelector(`#file-list .file[data-path=\"${arguments[0]}\"]`)", data), "its row"
    U.open_doc(drv, data, wait_atoms=False)
    d = H.wait(drv, "const d = window.__mace.doc(); return d && d.kind === 'text' && d.srcPath === arguments[0] && d.srcPath", 30, data)
    assert d == data
    U.no_errors(drv)


# ------------------------------------------------------------------------------------------------------------ D1
def _written_inputs(drv, root):
    """A written .pwi and .lmp in the folder (Write Input in each code's pane), and the suite's Si_sp.d12."""
    names = {}
    for code, ext in (("qe", ".pwi"), ("lammps", ".lmp")):
        have = [p.name for p in root.iterdir() if p.suffix == ext]
        if not have:
            U.reset(drv, 1400, 900)
            code_pane(drv, "MgO.cif", code=code, calc_type="SP")
            have = [w for w in _write(drv, root) if w.endswith(ext)]
        names[ext] = have[0]
    names[".d12"] = "Si_sp.d12"
    for n in names.values():
        H.wait(drv, "return !!window.MACE.fileByPath(arguments[0])", 30, n)
    return names


@pytest.mark.parametrize("ext", [".pwi", ".lmp", ".d12"])
def test_an_input_has_a_structure_text_switch(app, ext):
    """D1: the structure document of an input shows ``Structure | Text`` (Structure pressed); Text opens the file as
    text, whose document shows the same switch (Text pressed); Structure goes back to the same structure document."""
    drv, root = app[0], app[2]
    name = _written_inputs(drv, root)[ext]
    U.reset(drv, 1400, 900)
    assert U.open_doc(drv, name) == "structure"
    s = drv.execute_script(ACTIVE)
    assert drv.execute_script(SWITCH, "#tab-structure .doc-as") == [["Structure", "true"], ["Text", "false"]]
    drv.execute_script("document.querySelector('#tab-structure .doc-as [data-as=text]').click()")
    t = H.wait(drv, "const d = window.__mace.doc(); return d && d.kind === 'text' && d.srcPath === arguments[0] && d.id", 30, name)
    assert drv.execute_script(SWITCH, "#tab-text .doc-as") == [["Structure", "false"], ["Text", "true"]]
    drv.execute_script("document.querySelector('#tab-text .doc-as [data-as=structure]').click()")
    H.wait(drv, "const d = window.__mace.doc(); return d && d.id === arguments[0]", 30, s["id"])
    assert t != s["id"]
    # a CIF is not an input: no switch on its document
    U.open_doc(drv, "MgO.cif")
    assert drv.execute_script(SWITCH, "#tab-structure .doc-as") is None
    U.no_errors(drv)


def test_view_menu_opens_the_active_file_as_text(app):
    """D1: View › Open as Text opens the active document's file as text (the Explorer row's command, now in View)."""
    drv, root = app[0], app[2]
    name = _written_inputs(drv, root)[".pwi"]
    U.reset(drv, 1400, 900)
    U.open_doc(drv, name)
    drv.execute_script("document.querySelectorAll('.menu-top').forEach((b) => { if (b.textContent === 'View')"
                       " b.dispatchEvent(new PointerEvent('pointerdown', {bubbles: true, button: 0})); })")
    item = H.wait(drv, """const m = [...document.querySelectorAll('.menu .menu-item')].find((x) => /^Open as Text/.test(x.textContent.trim()));
        return m && {disabled: m.getAttribute('aria-disabled') === 'true' || m.disabled}""", 10)
    assert item["disabled"] is False, item
    drv.execute_script("[...document.querySelectorAll('.menu .menu-item')].find((x) => /^Open as Text/.test(x.textContent.trim())).click()")
    H.wait(drv, "const d = window.__mace.doc(); return d && d.kind === 'text' && d.srcPath === arguments[0]", 30, name)
    U.no_errors(drv)


# ------------------------------------------------------------------------------------------------------------ D8
def test_open_editors_tell_the_structure_and_the_text_apart(app):
    """D8: the same .pwi open as a structure and as text gives two rows (and two tabs) that differ; the text one is
    marked "· text", and the mark is not clipped by the row's width."""
    drv, root = app[0], app[2]
    name = _written_inputs(drv, root)[".pwi"]
    U.reset(drv, 1280, 800)
    U.open_doc(drv, name)
    drv.execute_script("window.__mace.openAsText(arguments[0])", name)          # the Explorer row's Open as Text
    H.wait(drv, "const d = window.__mace.doc(); return d && d.kind === 'text' && d.srcPath === arguments[0]", 30, name)
    # the rows of this file (a CRYSTAL preview of an earlier case's deck may still arrive after the reset)
    rows = [r for r in drv.execute_script(ROWS) if name in r]
    assert len(rows) == 2 and rows[0] != rows[1], rows
    assert rows[1].endswith("· text") and not rows[0].endswith("· text"), rows
    tabs = [t for t in drv.execute_script("return [...document.querySelectorAll('#doc-tabs .doc-tab .t')].map((t) => t.textContent)")
            if t.startswith(name)]
    assert len(tabs) == 2 and tabs[0] != tabs[1], tabs
    mark = drv.execute_script("""const m = document.querySelector('#editors-rows .file.active .oe-as'), r = m && m.getBoundingClientRect(),
        row = m && m.closest('.file').getBoundingClientRect(); return m && [r.left >= row.left - 0.5, r.right <= row.right + 0.5, r.width > 0]""")
    assert mark == [True, True, True], mark
    U.no_errors(drv)


# ------------------------------------------------------------------------------------------------- the font class
def test_the_changed_rows_fit_in_dejavu_sans(tmp_path):
    """a2's font class (F456-13): the dev nodes draw the GUI in DejaVu Sans, wider than Noto Sans. Under a DejaVu-only
    fontconfig (test_shell_e2e._dejavu_only) the launch row and the status line with D5's sentence fit at 1280x800,
    the status line also in the Setup drawer (1024x700), and D8's marked row keeps its mark in view. (At 1024x700 the
    drawer's launch buttons "Run on This Node…" and "Batch Prepare + Submit…" are wider than their 143-px cells at the
    base already, in Noto Sans too: 144 and 180 px; a layout question for UX-R, not D3's.)"""
    from test_shell_e2e import DRAWN_IN, _dejavu_only
    conf = _dejavu_only(tmp_path)
    if conf is None:
        H._unavailable("DejaVu Sans is not installed here (fc-list)")
    _browser_env(conf)
    site = tmp_path / "site.toml"
    site.write_text("")
    pseudo = tmp_path / "pseudo"
    pseudo.mkdir()
    root = tmp_path / "root"
    root.mkdir()
    shutil.copyfile(MGO, root / "MgO.cif")
    try:
        a = U.start_app(tmp_path, width=1280, height=800, root=root, MACE_SITE_CONFIG=str(site), MACE_QE_PSEUDO_ROOT=str(pseudo))
    finally:
        _browser_env(None)
    drv = a[0]
    try:
        H.wait(drv, "return !!window.MACE.fileByPath('MgO.cif')", 30)
        U.open_doc(drv, "MgO.cif")
        drawn, dejavu = drv.execute_script(DRAWN_IN, "DejaVu Sans")
        assert abs(drawn - dejavu) < 0.01, (drawn, dejavu)
        for size in ((1280, 800), (1024, 700)):
            U.reset(drv, *size)
            code_pane(drv, "MgO.cif", code="lammps", calc_type="SP")
            drv.execute_script("document.querySelector('#inspector [data-cs=preview]').click()")
            status = H.wait(drv, STATUS, 300)
            assert "also writes" in status, status
            drv.execute_script("window.__mace.run('calc.setup', {open: true})")
            H.wait(drv, "return !!document.querySelector('#inspector .su-code-acts')", 30)
            fits = _fits(drv, "#inspector .su-code-acts button, #su-code-status" if size[0] >= 1280 else "#su-code-status")
            assert fits and not [f for f in fits if f[1]], (size, fits)
        written = _write(drv, root)
        lmp = next(w for w in written if w.endswith(".lmp"))
        H.wait(drv, "return !!window.MACE.fileByPath(arguments[0])", 30, lmp)
        U.reset(drv, 1280, 800)
        U.open_doc(drv, lmp)
        drv.execute_script("document.querySelector('#tab-structure .doc-as [data-as=text]').click()")
        H.wait(drv, "const d = window.__mace.doc(); return d && d.kind === 'text' && d.srcPath === arguments[0]", 30, lmp)
        mark = drv.execute_script("""const m = document.querySelector('#editors-rows .file.active .oe-as'), r = m && m.getBoundingClientRect(),
            row = m && m.closest('.file').getBoundingClientRect(); return m && [r.left >= row.left - 0.5, r.right <= row.right + 0.5, r.width > 0]""")
        assert mark == [True, True, True], mark
        assert not [f for f in _fits(drv, "#tab-text .doc-as button") if f[1]]
        U.no_errors(drv)
    finally:
        U.stop_app(a)
        for d, _, names in os.walk(pseudo):
            os.chmod(d, 0o755)
            for n in names:
                os.chmod(os.path.join(d, n), 0o644)


@pytest.mark.parametrize("theme", ["light", "dark"])
def test_the_switch_the_mark_and_the_data_chip_are_drawn_before_setup_opens(app, theme):
    """D1, D5, D8 on a fresh page where Calculation Setup was never opened (setup.css loads with it, shell.css with the
    page): the switch sits over the view (positioned), the "· text" mark does not shrink and the data file's chip has
    a background, in the light and the dark theme."""
    drv, base, root = app[0], app[1], app[2]
    names = _written_inputs(drv, root)
    data = next(p.name for p in root.iterdir() if p.suffix == ".data")
    H.load(drv, base)
    U.reset(drv, 1400, 900)
    drv.execute_script("window.__mace.settings.set('theme', arguments[0])", theme)
    assert not drv.execute_script("return [...document.styleSheets].some((s) => /setup\\.css/.test(s.href || ''))")
    U.open_doc(drv, names[".pwi"])
    pos = drv.execute_script("const s = document.querySelector('#tab-structure .doc-as'); return s && getComputedStyle(s).position")
    assert pos == "absolute", pos
    drv.execute_script("document.querySelector('#tab-structure .doc-as [data-as=text]').click()")
    H.wait(drv, "return !!document.querySelector('#editors-rows .file.active .oe-as')", 30)
    flex = drv.execute_script("return getComputedStyle(document.querySelector('#editors-rows .file.active .oe-as')).flexShrink")
    assert flex == "0", flex
    chip = drv.execute_script("""const b = [...document.querySelectorAll('#file-list .file')].find((x) => x.dataset.path === arguments[0]);
        const k = b && b.querySelector('.kb'); return k && getComputedStyle(k).backgroundColor""", data)
    assert chip and chip not in ("rgba(0, 0, 0, 0)", "transparent"), chip
    U.no_errors(drv)
