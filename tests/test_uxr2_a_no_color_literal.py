"""UXR2-a's lines in the GUI's CSS and JavaScript take their colors from the theme's tokens only (css/tokens.css,
whose legibility in every theme tests/gui/test_tokens_contrast.py pins): no ``#rgb``, ``rgb(``, ``hsl(`` or color
name in them. The lines are found by their content (the files have other authors' colors elsewhere)."""
import re
from pathlib import Path

STATIC = Path(__file__).resolve().parent.parent / "mace" / "gui" / "static"
LITERAL = re.compile(r"#[0-9a-fA-F]{3,8}\b|\brgba?\(|\bhsla?\(|\b(?:white|black|red|green|blue|gray|grey|orange|yellow)\b")  # british-ok: a CSS color name


def _between(text, start, end):
    i = text.index(start)
    return text[i:text.index(end, i + len(start))]


def regions():
    app_js = (STATIC / "app.js").read_text(encoding="utf-8")
    main = (STATIC / "js" / "editor" / "main.js").read_text(encoding="utf-8")
    panel = (STATIC / "js" / "setup" / "panel.js").read_text(encoding="utf-8")
    css = (STATIC / "app.css").read_text(encoding="utf-8")
    shell = (STATIC / "js" / "shell.js").read_text(encoding="utf-8")
    return {
        "app.js applyTheme": _between(app_js, "function applyTheme(", "\n}\n"),
        "editor/main.js theme redraw": _between(main, "v.__sceneRedraws = true;", 'document.addEventListener("mace-colors", redrawSoon);'),
        "editor/main.js fitDrawn": _between(main, "function fitDrawn(", "\n  }\n"),
        "editor/main.js fitInclude": _between(main, "function fitInclude(", "\n  }\n"),
        "setup/panel.js choose": _between(panel, "function choose(", "\n}\n"),
        "app.css .rc-kv": "\n".join(line for line in css.splitlines() if line.startswith((".rc-kv", "/* the card's width"))),
        "shell.js energy rows": _between(shell, "m.energy_ev === null || m.energy_ev === undefined", "</table>`;"),
    }


def test_the_rows_lines_name_no_color_literal():
    for name, text in regions().items():
        assert text.strip(), name
        hit = LITERAL.search(text)
        assert not hit, (name, hit.group(0), text[max(0, hit.start() - 80):hit.end() + 40])
