"""UXR2-FIXW2's lines in the GUI's CSS and JavaScript (rows 4 and 5) take their colors from the theme's tokens only
(css/tokens.css, whose legibility in every theme tests/gui/test_tokens_contrast.py pins): no ``#rgb``, ``rgb(``,
``hsl(`` or color name in them. The lines are found by their content (the files hold other authors' lines). No line
of the package is data that is a color by its nature, so no exception is named."""
import re
from pathlib import Path

STATIC = Path(__file__).resolve().parent.parent / "mace" / "gui" / "static"
LITERAL = re.compile(r"#[0-9a-fA-F]{3,8}\b|\brgba?\(|\bhsla?\(|\b(?:white|black|red|green|blue|gray|grey|orange|yellow)\b(?!-)")  # british-ok: a CSS color name (not white-space)


def _between(text, start, end):
    i = text.index(start)
    return text[i:text.index(end, i + len(start))]


def regions():
    plotkit = (STATIC / "js" / "plotkit.js").read_text(encoding="utf-8")
    thermo = (STATIC / "js" / "results" / "thermo.js").read_text(encoding="utf-8")
    css = (STATIC / "css" / "properties.css").read_text(encoding="utf-8")
    return {
        "plotkit.js a menu taller than the room below": _between(plotkit, "// taller than the room below the button", "place(el,"),
        "thermo.js a text value under the table": _between(thermo, "// a text value (the E_tot drift's note)", "const table ="),
        "thermo.js the note's line": _between(thermo, "${table}${(m.scalars || []).filter(text)", '.join("")}'),
        "properties.css the note": _between(css, ".thm-tnote { margin: 0; }", "\n"),
        "properties.css the narrow layout": _between(css, "/* a text value's sentence under the table", "  /* the player's column"),
    }


def test_the_rows_lines_name_no_color_literal():
    for name, text in regions().items():
        assert text.strip(), name
        hit = LITERAL.search(text)
        assert not hit, (name, hit.group(0), text[max(0, hit.start() - 80):hit.end() + 40])
