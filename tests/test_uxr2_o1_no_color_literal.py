"""UXR2-o1's lines in the GUI's JavaScript take their colors from the theme's tokens only (css/tokens.css, whose
legibility in every theme tests/gui/test_tokens_contrast.py pins): no ``#rgb``, ``rgb(``, ``hsl(`` or color name in
them. The lines are found by their content (the files hold other authors' lines). No line of the package is data
that is a color by its nature, so no exception is named."""
import re
from pathlib import Path

STATIC = Path(__file__).resolve().parent.parent / "mace" / "gui" / "static"
LITERAL = re.compile(r"#[0-9a-fA-F]{3,8}\b|\brgba?\(|\bhsla?\(|\b(?:white|black|red|green|blue|gray|grey|orange|yellow)\b")  # british-ok: a CSS color name


def _between(text, start, end):
    i = text.index(start)
    return text[i:text.index(end, i + len(start))]


def regions():
    shell = (STATIC / "js" / "shell.js").read_text(encoding="utf-8")
    lazy = (STATIC / "js" / "lazy" / "lazy_util.js").read_text(encoding="utf-8")
    return {
        "shell.js the server not reachable": _between(shell, "/* The server not reachable (U-182)", "/* The viewport and the editor"),
        "shell.js toolbar": _between(shell, "/* The toolbar is one Tab stop (U-198)", '$("#toolbar").addEventListener("click"'),
        "shell.js bottom tabs": _between(shell, '// "mace-bottom-tabs" after the strip', "\n}\n"),
        "shell.js status items": _between(shell, "/* The items that describe a group's active document (U-166)", "function renderStatus()"),
        "shell.js hooks": _between(shell, "/* For the Database view's buttons and the FREQ view (U-171)", "/* ======"),
        "shell.js banner": _between(shell, "function lost() {", "\n}\n"),
        "shell.js run card words": _between(shell, "/* The run card's words (U-185)", "function runCard(d) {"),
        "shell.js run card table": _between(shell, '<table class="kv rc-kv"><colgroup>', '${row("Spin"'),
        "shell.js time left": _between(shell, "const [first, second, why] = timeLeft", "</ol></details>`;"),
        "shell.js run box": _between(shell, "/* An MD run's input (.lmp, U-453)", "/* Inspector › 3D overlays"),
        "lazy_util.js one panel": _between(lazy, "// one side panel at a time (U-179)", "if (!d) {"),
    }


def test_the_rows_lines_name_no_color_literal():
    for name, text in regions().items():
        assert text.strip(), name
        hit = LITERAL.search(text)
        assert not hit, (name, hit.group(0), text[max(0, hit.start() - 80):hit.end() + 40])
