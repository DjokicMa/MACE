"""UXR2 common §5: the lines UXR2-p3 adds to the GUI's JavaScript, the plotly band figure and the sign-in page's style
in server.py name no
color literal (#rgb, rgb(, hsl(, a color name); colors come through the theme's tokens (the sign-in page reads
css/tokens.css when it is served). The lines are read from the files at their marks."""
import re

from conftest import REPO_ROOT

G = REPO_ROOT / "mace" / "gui"
COLOR = re.compile(r"#[0-9a-fA-F]{3,8}\b|\brgba?\(|\bhsla?\(|\b(red|green|blue|white|black|gray|orange|yellow|purple)\b")
# (file, a line that starts a region of p3's, how many lines)
REGIONS = [
    (G / "server.py", "_DENY_RULES = (", 24),
    (G / "server.py", "    def _deny_page(self, status: int = 403", 34),
    (G / "static" / "js" / "shell.js", "let tasksPanel = null, tasksTick = 0;", 20),
    (G / "static" / "js" / "shell.js", "function taskTimes() {", 13),
    (G / "static" / "app.js", "const TRJ_TEXT = (name) =>", 1),
    (G / "static" / "app.js", "function frameText(t, i, energy = true) {", 26),
    (G / "static" / "js" / "shell.js", "const TRANSPORT = [", 41),
    (G / "static" / "js" / "shell.js", "let activityHtml = \"\", actStop = \"\";", 39),
    (G / "static" / "js" / "shell.js", "let recentStop = \"\";", 33),
    (G / "static" / "js" / "shell.js", "function runPoint(t, k) {", 9),
    (REPO_ROOT / "mace" / "plotting" / "plotly_bands.py", "    ef_unknown = ", 2),
    (G / "static" / "js" / "docs" / "bandfig.js", "  const efUnknown = ", 1),
    (G / "static" / "js" / "docs" / "bandfig.js", "    yaxis: { title: { text: efUnknown ? ", 1),
]


def test_no_color_literal_in_p3s_lines():
    bad = []
    for path, mark, n in REGIONS:
        lines = path.read_text(encoding="utf-8").splitlines()
        at = next(i for i, ln in enumerate(lines) if ln.startswith(mark))
        for k, ln in enumerate(lines[at:at + n]):
            code = ln.split("//")[0] if path.suffix == ".js" else ln.split("#")[0] if not ln.lstrip().startswith('"') else ln
            if COLOR.search(code):
                bad.append(f"{path.name}:{at + k + 1}: {ln.strip()[:120]}")
    assert not bad, bad
