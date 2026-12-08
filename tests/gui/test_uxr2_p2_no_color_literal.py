"""UXR2 common §5: the lines UXR2-p2 adds to the GUI's JavaScript, CSS and HTML name no color literal (#rgb, rgb(,
hsl(, a color name); colors come through the theme's tokens. The lines are read from the files at their marks."""
import re

from conftest import REPO_ROOT

S = REPO_ROOT / "mace" / "gui" / "static"
COLOR = re.compile(r"#[0-9a-fA-F]{3,8}\b|\brgba?\(|\bhsla?\(|\b(red|green|blue|white|black|gray|orange|yellow|purple)\b")
# (file, a line that starts a region of p2's, how many lines)
REGIONS = [
    (S / "app.js", "function optStep(t, k)", 24),
    (S / "app.js", "function readoutCh(t)", 11),
    (S / "app.js", "function formulaHtml(f)", 4),
    (S / "app.js", "const ROVING_ROWS =", 13),
    (S / "app.js", "const PHONON_DAT =", 7),
    (S / "app.js", "function comparePage(back)", 9),
    (S / "css" / "shell.css", ".views #tab-opt #opt-viewers { min-height: 280px; position: relative; }", 9),
    (S / "index.html", '<h2 id="cmp-title">', 9),
    (S / "js" / "shell.js", "const TRANSPORT = [", 40),
]


def test_no_color_literal_in_p2s_lines():
    bad = []
    for path, mark, n in REGIONS:
        lines = path.read_text(encoding="utf-8").splitlines()
        at = next(i for i, ln in enumerate(lines) if mark in ln)
        for k, ln in enumerate(lines[at:at + n]):
            code = ln.split("//")[0]
            if COLOR.search(code):
                bad.append(f"{path.name}:{at + k + 1}: {ln.strip()[:120]}")
    assert not bad, bad
