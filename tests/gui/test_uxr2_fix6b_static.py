"""UXR2 common §5 for UXR2-FIX6b: the lines this package adds to the GUI's JavaScript and CSS name no color literal
(#rgb, rgb(, hsl(, a color name; colors come through the theme's tokens), read from the files at their marks; and
this package's browser files wait on the page, never on a fixed sleep."""
import re

from conftest import REPO_ROOT

S = REPO_ROOT / "mace" / "gui" / "static"
GUI = REPO_ROOT / "tests" / "gui"
COLOR = re.compile(r"#[0-9a-fA-F]{3,8}\b|\brgba?\(|\bhsla?\(|(?<![-\w])(red|green|blue|white|black|gray|orange|yellow|purple)(?![-\w])")
# (file, a line that starts a region of FIX6b's, how many lines)
REGIONS = [
    (S / "js" / "ui.js", "  // only an info or success notice closes by itself", 2),
    (S / "js" / "ui.js", "function fitMenubar() {", 30),
    (S / "js" / "ui.js", "for (const b of $$(\".tb-more, .bottom-more, .mb-more\"))", 1),
    (S / "css" / "shell.css", ".menubar .mb-more {", 2),
]
FILES = ["test_uxr2_fix6b_toast_e2e.py", "test_uxr2_fix6b_menubar_e2e.py", "test_uxr2_fix6b_toolbar_sweep_e2e.py"]


def test_no_color_literal_in_fix6b_lines():
    bad = []
    for path, mark, n in REGIONS:
        lines = path.read_text(encoding="utf-8").splitlines()
        at = next(i for i, ln in enumerate(lines) if mark in ln)
        for k, ln in enumerate(lines[at:at + n]):
            code = ln.split("//")[0].split("/*")[0]
            if COLOR.search(code):
                bad.append(f"{path.name}:{at + k + 1}: {ln.strip()[:120]}")
    assert not bad, bad


def test_no_fixed_sleep_in_the_browser_files():
    for name in FILES:
        assert "time." + "sleep" not in (GUI / name).read_text(encoding="utf-8"), name
