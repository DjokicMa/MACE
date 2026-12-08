"""UXR2 common §5: the lines UXR2-p1 adds to the GUI's JavaScript and CSS name no color literal (#rgb, rgb(, hsl(, a
color name); colors come through the theme's tokens. The lines are read from the files at their marks."""
import re

from conftest import REPO_ROOT

S = REPO_ROOT / "mace" / "gui" / "static"
COLOR = re.compile(r"#[0-9a-fA-F]{3,8}\b|\brgba?\(|\bhsla?\(|\b(red|green|blue|white|black|gray|orange|yellow|purple)\b")
# (file, a line that starts a region of p1's, how many lines)
REGIONS = [
    (S / "app.js", "function chipLabel(f)", 12),
    (S / "app.js", "function closeMiddleCuts()", 18),
    (S / "app.js", "async function unlistedFile(path, handed = false)", 12),
    (S / "app.js", "const UNREACHABLE =", 1),
    (S / "js" / "shell.js", "export async function openWorkflowDb(rel, o = {})", 22),
    (S / "js" / "docs" / "text.js", "if (r.run_output && !r.finished", 4),
]


def test_no_color_literal_in_p1s_lines():
    bad = []
    for path, mark, n in REGIONS:
        lines = path.read_text(encoding="utf-8").splitlines()
        at = next(i for i, ln in enumerate(lines) if mark in ln)
        for k, ln in enumerate(lines[at:at + n]):
            code = ln.split("//")[0]
            if COLOR.search(code):
                bad.append(f"{path.name}:{at + k + 1}: {ln.strip()[:120]}")
    assert not bad, bad
