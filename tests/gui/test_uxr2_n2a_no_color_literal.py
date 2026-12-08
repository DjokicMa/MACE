"""UXR2 common §5: the lines UXR2-n2a adds to the GUI's JavaScript and CSS name no color literal (#rgb, rgb(, hsl(, a
color name); colors come through the theme's tokens. The lines are read from the files at their marks."""
import re

from conftest import REPO_ROOT

S = REPO_ROOT / "mace" / "gui" / "static"
COLOR = re.compile(r"#[0-9a-fA-F]{3,8}\b|\brgba?\(|\bhsla?\(|(?<![-\w])(red|green|blue|white|black|gray|orange|yellow|purple)(?![-\w])")
# (file, a line that starts a region of n2a's, how many lines)
REGIONS = [
    (S / "js" / "panelctx.js", "const FILE_NOUN = {", 1),
    (S / "js" / "panelctx.js", "const dimWords = (dim)", 3),
    (S / "js" / "panelctx.js", "// \"From hBN_doss.out, 2D (slab): read-only.\"", 5),
    (S / "js" / "panelctx.js", "  function openStructure(b, f, d) {", 9),
    (S / "js" / "groups.js", "  function paneInspectorX() {", 25),
    (S / "js" / "groups.js", "  function openEditors() {", 46),
    (S / "js" / "groups.js", "  // Open Editors: shell.js draws its rows again", 13),
    (S / "js" / "lazy" / "lazy_util.js", "const zoomOf = (d)", 5),
    (S / "js" / "lazy" / "lazy_util.js", "  // the panel's own px (its zoomed px", 9),
    (S / "css" / "panelctx.css", " * The tabs are never cut", 5),
    (S / "css" / "panelctx.css", "/* the source file's name: cut in the middle", 4),
    (S / "css" / "shell.css", "dialog.dlg, dialog.palette { --dlgz", 4),
    (S / "css" / "shell.css", ".tb-btn-text { height: var(--h-control);", 1),
    (S / "css" / "dialogs.css", "max-width: calc(100vw / var(--dlgz, 1) - 32px); max-height: calc(100dvh / var(--dlgz, 1) - var(--h-menubar)", 1),
    (S / "css" / "analysis.css", "dialog.dlg-panel.an-panel {", 1),
    (S / "css" / "builder_enumerate.css", "dialog.dlg-panel.wide.bld-gallery {", 1),
    (S / "css" / "submit.css", "dialog.submit-dlg {", 1),
    (S / "css" / "submit.css", ".rec-dlg {", 1),
    (S / "css" / "submit.css", ".confirm-pre {", 1),
    (S / "css" / "files.css", "dialog.fo-move-dlg {", 1),
    (S / "css" / "files.css", ".fo-dirs {", 1),
    (S / "css" / "files.css", "dialog.trash-dlg {", 1),
    (S / "css" / "files.css", ".tr-list {", 1),
    (S / "css" / "mechanics.css", "  width: min(860px, calc(100vw / var(--dlgz, 1) - 32px));", 1),
    (S / "css" / "mlip.css", ".mlip-dlg {", 1),
    (S / "css" / "mlip.css", ".mlip-log {", 1),
    (S / "css" / "mlip.css", ".mlip-license {", 1),
    (S / "css" / "update.css", ".upd-dlg {", 1),
    (S / "css" / "update.css", ".upd-pre {", 1),
    (S / "css" / "update.css", ".upd-log {", 1),
    (S / "css" / "connect.css", "#open-folder {", 1),
]


def test_no_color_literal_in_n2as_lines():
    bad = []
    for path, mark, n in REGIONS:
        lines = path.read_text(encoding="utf-8").splitlines()
        at = next(i for i, ln in enumerate(lines) if mark in ln)
        for k, ln in enumerate(lines[at:at + n]):
            code = ln.split("//")[0]
            if COLOR.search(code):
                bad.append(f"{path.name}:{at + k + 1}: {ln.strip()[:120]}")
    assert not bad, bad
