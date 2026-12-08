"""UXR2-o2's lines in the GUI's JavaScript take their colors from the theme's tokens only (css/tokens.css, whose
legibility in every theme tests/gui/test_tokens_contrast.py pins): no ``#rgb``, ``rgb(``, ``hsl(`` or color name in
them. The lines are found by their content (the file holds other authors' lines). No line of the package is data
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
    return {
        "frames": _between(shell, "/* Files with several frames (U-184)", "/* Each structure document keeps"),
        "close dialog": _between(shell, "/* Closing unsaved work asks", "function closeDoc(d, force = false) {"),
        "view along": _between(shell, "/* The View-along button (U-173)", "function viewAlong(k) {"),
        "cif names": _between(shell, "function exportName(d, fmt, cif = null) {", "async function waitIdle"),
        "drop": _between(shell, "const DROP_MAX = ", "/** A dropped file's tab title"),
        "records": _between(shell, "/* A build record (<name>.build.json)", "/* An input file (INPUT_KINDS)"),
        "switch": _between(shell, "/* One tab per file (U-187", "/* The run record's notes"),
        "frame note": _between(shell, "if (d && d.frameNote) {", "if (!d || d.fileKind !== \"lmp\""),
    }


def test_the_rows_lines_name_no_color_literal():
    for name, text in regions().items():
        assert text.strip(), name
        hit = LITERAL.search(text)
        assert not hit, (name, hit.group(0), text[max(0, hit.start() - 80):hit.end() + 40])
