"""UXR2-q's lines in the Settings dialog's CSS and JavaScript take their colors from the theme's tokens only
(css/tokens.css, whose legibility in every theme tests/gui/test_tokens_contrast.py pins): no ``#rgb``, ``rgb(``,
``hsl(`` or color name in them. The lines are found by their content (the files have other authors' lines)."""
import re
from pathlib import Path

STATIC = Path(__file__).resolve().parent.parent / "mace" / "gui" / "static"
LITERAL = re.compile(r"#[0-9a-fA-F]{3,8}\b|\brgba?\(|\bhsla?\(|\b(?:white|black|red|green|blue|gray|grey|orange|yellow)\b")  # british-ok: a CSS color name


def _between(text, start, end):
    i = text.index(start)
    return text[i:text.index(end, i + len(start))]


def _lines(text, *starts):
    return "\n".join(line for line in text.splitlines() if line.startswith(starts))


def regions():
    dialog = (STATIC / "js" / "lazy" / "settings_dialog.js").read_text(encoding="utf-8")
    schema = (STATIC / "js" / "lazy" / "settings_schema.js").read_text(encoding="utf-8")
    mlip = (STATIC / "js" / "lazy" / "mlip_setup.js").read_text(encoding="utf-8")
    css = (STATIC / "css" / "dialogs.css").read_text(encoding="utf-8")
    return {
        "settings_dialog.js groups": _between(dialog, "/* A section with sub-headings", "function rowHtml("),
        "settings_dialog.js cliOptions": _between(dialog, "function cliOptions(", "\n}\n"),
        "settings_dialog.js siteRows": _between(dialog, "function siteRows(", "\n}\n"),
        "settings_dialog.js refreshDyn": _between(dialog, "function refreshDyn(", "\n}\n"),
        "settings_dialog.js stored and site hosts": _lines(dialog, "const storedAttrs", "const siteHost"),
        "settings_schema.js groups": _between(schema, "export const VIEWPORT_GROUPS", "export const SECTION_GROUPS"),
        "settings_schema.js rejoin and scales": _between(schema, "function rejoinOptions(", "\n}\n") + _lines(schema, "const UI_SCALES"),
        "mlip_setup.js nextStep": _between(mlip, "function nextStep(", "\n}\n"),
        "dialogs.css": _lines(css, "dialog.settings-dlg {", ".set-group", ".km-when {"),
    }


def test_the_rows_lines_name_no_color_literal():
    for name, text in regions().items():
        assert text.strip(), name
        hit = LITERAL.search(text)
        assert not hit, (name, hit.group(0), text[max(0, hit.start() - 80):hit.end() + 40])
