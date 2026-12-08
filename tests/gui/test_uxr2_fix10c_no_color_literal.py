"""UXR2 common section 5: the lines UXR2-FIX10c adds to the GUI's JavaScript and CSS name no color literal (#rgb,
rgb(, hsl(, a color name); colors come through the theme's tokens. The lines are read from the files at their marks."""
import re

from conftest import REPO_ROOT

S = REPO_ROOT / "mace" / "gui" / "static"
COLOR = re.compile(r"#[0-9a-fA-F]{3,8}\b|\brgba?\(|\bhsla?\(|(?<![-\w])(red|green|blue|white|black|gray|orange|yellow|purple)(?![-\w])")
# (file, a line that starts a region of FIX10c's, how many lines)
REGIONS = [
    (S / "js" / "shell.js", "/* Below 1100px of the shell's own width", 8),
    (S / "js" / "commands.js", "export const keyContext = (c) => c.keyWhen || c.when;", 1),
    (S / "js" / "lazy" / "keymap_editor.js", '`<span class="km-when" role="cell" id="km-when-${k}" title="${H.esc(readableWhen(C.keyContext(r.c)))}">', 1),
    (S / "js" / "lazy" / "keymap_editor.js", "const clash = C.conflicts(chord.text, C.keyContext(c), id);", 1),
    (S / "js" / "lazy" / "keymap_editor.js", "for (const k of def) for (const o of C.conflicts(k, C.keyContext(c), id))", 1),
    (S / "css" / "panelctx.css", "/* 4 px a side: with Noto Sans the switch stays beside the tabs", 2),
    (S / "css" / "dialogs.css", "/* two lines at most inside the 32px row, then an ellipsis", 2),
]


def test_no_color_literal_in_fix10cs_lines():
    bad = []
    for path, mark, n in REGIONS:
        lines = path.read_text(encoding="utf-8").splitlines()
        at = next(i for i, ln in enumerate(lines) if mark in ln)
        for k, ln in enumerate(lines[at:at + n]):
            code = ln.split("//")[0]
            if COLOR.search(code):
                bad.append(f"{path.name}:{at + k + 1}: {ln.strip()[:120]}")
    assert not bad, bad
