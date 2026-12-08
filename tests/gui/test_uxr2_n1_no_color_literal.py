"""UXR2 common §5: the lines UXR2-n1 adds to the GUI's JavaScript and CSS name no color literal (#rgb, rgb(, hsl(, a
color name); colors come through the theme's tokens. The lines are read from the files at their marks."""
import re

from conftest import REPO_ROOT

S = REPO_ROOT / "mace" / "gui" / "static"
COLOR = re.compile(r"#[0-9a-fA-F]{3,8}\b|\brgba?\(|\bhsla?\(|(?<![-\w])(red|green|blue|white|black|gray|orange|yellow|purple)(?![-\w])")
# (file, a line that starts a region of n1's, how many lines)
REGIONS = [
    (S / "js" / "ui.js", "/* ---------------------------------------------------------------- overflow */", 215),
    (S / "css" / "shell.css", "/* The toolbar folds by its own width", 13),
    (S / "css" / "shell.css", "  overflow: hidden; }   /* a narrow bar gives up items", 2),
    (S / "css" / "shell.css", "/* A dialog and the palette sit outside the zoomed .shell", 12),
    (S / "css" / "shell.css", "dialog.palette { width: 640px;", 1),
    (S / "css" / "shell.css", ".pal-scroll {", 1),
    (S / "css" / "shell.css", ".toast2 { position: relative;", 1),
    (S / "css" / "shell.css", ".toast2 .msg { min-width: 0;", 7),
    (S / "css" / "shell.css", "dialog.dlg.narrow {", 1),
    (S / "css" / "shell.css", "/* a narrower toolbar (its own width, ui.js)", 16),
    (S / "css" / "shell.css", "/* whole rows (ui.js sizes the scroller", 4),
    (S / "css" / "shell.css", "/* \"⋯\" (All tabs) beside the ×", 3),
    (S / "css" / "dialogs.css", "dialog.settings-dlg {", 1),
    (S / "css" / "dialogs.css", ".km-scroll {", 1),
    (S / "css" / "dialogs.css", "dialog.cheat-dlg {", 1),
    (S / "css" / "dialogs.css", ".cheat-body {", 1),
    (S / "css" / "dialogs.css", "dialog.hist-dlg {", 1),
    (S / "css" / "dialogs.css", ".hist-pre {", 1),
    (S / "css" / "dialogs.css", "dialog.dbb-dlg {", 1),
    (S / "js" / "lazy" / "submit_dialog.js", "document.dispatchEvent(new CustomEvent(\"mace-jobs-changed\", { detail: { ids: [], local: true } }));", 1),
]


def test_no_color_literal_in_n1s_lines():
    bad = []
    for path, mark, n in REGIONS:
        lines = path.read_text(encoding="utf-8").splitlines()
        at = next(i for i, ln in enumerate(lines) if mark in ln)
        for k, ln in enumerate(lines[at:at + n]):
            code = ln.split("//")[0]
            if COLOR.search(code):
                bad.append(f"{path.name}:{at + k + 1}: {ln.strip()[:120]}")
    assert not bad, bad
