"""UXR2 common §5: the lines UXR2-FIX10b adds to the GUI's JavaScript and CSS name no color literal (#rgb, rgb(,
hsl(, a color name); colors come through the theme's tokens. The lines are read from the files at their marks."""
import re

from conftest import REPO_ROOT

S = REPO_ROOT / "mace" / "gui" / "static"
COLOR = re.compile(r"#[0-9a-fA-F]{3,8}\b|\brgba?\(|\bhsla?\(|(?<![-\w])(red|green|blue|white|black|gray|orange|yellow|purple)(?![-\w])")
# (file, a line that starts a region of FIX10b's, how many lines)
REGIONS = [
    (S / "js" / "docs" / "workflow.js", "setHtml(listEl, `<ul>${items.map((w) => {", 1),
    (S / "js" / "docs" / "workflow.js", "const add = (k, v) => { if (v) meta.push(`<dl>", 1),
    (S / "js" / "docs" / "workflow.js", '<div class="wfv-meta">${meta.join("")}</div>', 1),
    (S / "css" / "workflow.css", ".wfv-meta > dl {", 1),
    (S / "js" / "lazy" / "anim_export.js", "bonds: H.bondValues ? H.bondValues() : undefined,", 1),
    (S / "js" / "ui.js", "// the strip just narrowed or widened (its overflow, or its own width", 4),
    (S / "js" / "shell.js", "/* A menu of the menubar and an entry of one, by their labels", 4),
    (S / "js" / "shell.js", "/* Below 1100px of the shell's own width", 8),
    (S / "css" / "shell.css", "/* below 1100px of the shell's own width", 7),
    (S / "js" / "palette.js", "// short enough for the box at 1280x800 and 1024x700", 3),
    (S / "js" / "palette.js", ': text.trim() ? "" : MODES_HINT;', 2),
    (S / "js" / "setup" / "code_switch.js", "// its default line (R4, U25), in CRYSTAL's wording", 5),
    (S / "app.js", " * Fewer than two whole decades inside the range", 26),
    (S / "app.js", "/* the left margin a log axis needs so its widest label stays clear", 9),
    (S / "app.js", "  let L = 60;       // a log axis's wider labels", 1),
]


def test_no_color_literal_in_fix10bs_lines():
    bad = []
    for path, mark, n in REGIONS:
        lines = path.read_text(encoding="utf-8").splitlines()
        at = next(i for i, ln in enumerate(lines) if mark in ln)
        for k, ln in enumerate(lines[at:at + n]):
            code = ln.split("//")[0]
            if COLOR.search(code):
                bad.append(f"{path.name}:{at + k + 1}: {ln.strip()[:120]}")
    assert not bad, bad
