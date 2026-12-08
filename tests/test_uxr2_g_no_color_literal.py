"""UXR2-g's lines in the Builder's CSS and JavaScript take their colors from the theme's tokens only (css/tokens.css,
whose legibility in every theme tests/gui/test_tokens_contrast.py pins): no ``#rgb``, ``rgb(``, ``hsl(`` or color
name in them. The lines are found by their content (the files have other authors' lines)."""
import re
from pathlib import Path

STATIC = Path(__file__).resolve().parent.parent / "mace" / "gui" / "static"
LITERAL = re.compile(r"#[0-9a-fA-F]{3,8}\b|\brgba?\(|\bhsla?\(|(?<![-\w])(?:white|black|red|green|blue|gray|grey|orange|yellow)(?![-\w])")  # british-ok: a CSS color name (not white-space)


def _read(rel):
    return (STATIC / rel).read_text(encoding="utf-8")


def _between(text, start, end):
    i = text.index(start)
    return text[i:text.index(end, i + len(start))]


def _lines(text, *starts):
    return "\n".join(line for line in text.splitlines() if line.lstrip().startswith(starts))


def regions():
    dialog, crystal = _read("js/lazy/builder_dialog.js"), _read("js/lazy/builder_crystal.js")
    preview, screen = _read("js/lazy/builder_preview.js"), _read("js/lazy/builder_screen.js")
    return {
        "builders.css label": _lines(_read("css/builders.css"), "dialog.builder-dialog .sf-form .sf-field > label"),
        "builder_crystal.css": _lines(_read("css/builder_crystal.css"), ".bc-lf {", ".br-list li .bld-term .sub.br-cell"),
        "builder_dialog.js hints": _between(dialog, "// B9: the hint shown", "/** Open `kind`"),
        "builder_crystal.js FIELDS": _between(crystal, "// a refusal's field by its label", "// the hints while"),
        "builder_crystal.js place": _between(crystal, "  function place() {", "  function failed("),
        # REFUSED_HINT ("Not built: fix the fields in red") names a color in words for the user, no style: left out
        "builder_preview.js state": _between(preview, "    state() {", "    async draw("),
        "builder_preview.js promptOf and fieldSentence": _between(preview, "export function promptOf(", "const SUB ="),
        "builder_screen.js constants": _between(screen, "/** A force or a volume change", "const FUNNEL"),
        "builder_screen.js tierLines": _between(screen, "  const modelField =", "  function draw() {"),
        "builder_screen.js acad and counts": _lines(screen, "const acadEl", "if (acadEl)", "if (run.kind === \"screen.mlip\")"),
        "builder_enumerate.js": _lines(_read("js/lazy/builder_enumerate.js"), "get label()"),
        "builder_tab.js parent": _between(_read("js/lazy/builder_tab.js"), "    const short =", "    tr.appendChild(td);"),
    }


def test_the_rows_lines_name_no_color_literal():
    for name, text in regions().items():
        assert text.strip(), name
        hit = LITERAL.search(text)
        assert not hit, (name, hit.group(0), text[max(0, hit.start() - 80):hit.end() + 40])
