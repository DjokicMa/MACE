"""The band figure's new lines (UXR2-k) take their colors from the theme's tokens only (css/tokens.css): no #rgb,
rgb(), hsl() or color name in the JavaScript this package added. The lines are found by their content (each block from
its first line to its last), so the check follows them when other lines of the file move."""
import re

import pytest

import guiharness as H

STATIC = H.REPO_ROOT / "mace" / "gui" / "static"
# (file, the first line of a block, its last line)
BLOCKS = [
    ("js/docs/bandfig.js", "/* A band / DOS plot's options as a new document opens with them", "return bandFigure(payload.band || null"),
    ("js/docs/bandfig.js", "// the key of Band style Overlay's dashed line", "export const OVERLAY_KEY"),
    ("js/docs/bandfig.js", "// a closed-shell Overlay (a metal): the dashed line drawn over the bands", "if (bk && !band.spin_polarized && spin.style === \"overlay\")"),
    ("js/docs/bandfig.js", "export function coopOneSet(dos) {", "return same ? { ...dos, spin_polarized: false"),
    ("js/docs/bandfig.js", "export const NARROW_PANEL = 140;", "a.tickangle = 0;"),
    ("js/docs/bandfig.js", "export function tickGuess(lo, hi) {", "export const AXIS_NUMBERS"),
    ("js/docs/bandfig.js", "// a COOP/COHP's spin keys tell α from β by line style alone", "if (dos.coop) coopInk ="),
    ("js/docs/bandfig.js", "// (a phonon band + DOS: a note under the DOS panel", "else keys.push(noDataKey(ink, grid));"),
    ("js/docs/bandfig.js", "// the margins the plot style's text needs, then the notes", "if (under.length) lay.margin.b +="),
    ("js/plotpresets.js", "export const GAP_TOL = 0.001;", "if (tops.length && bottoms.length"),
]
# a color name as a word (a token's name such as --viewport-white is not one)
COLOR = re.compile(r"#[0-9a-fA-F]{3,8}\b|\brgba?\(|\bhsla?\(|(?<![-\w])(?:white(?!-space)|black|red|green|blue|gray|grey|orange|yellow|purple)\b")  # british-ok: a CSS color name


def block(text, first, last):
    i = text.index(first)
    j = text.index(last, i)
    return text[i:text.index("\n", j) if "\n" in text[j:] else len(text)]


def literals(path, code):
    # comments say "dashed line" and the like in words; only the code is checked
    stripped = re.sub(r"/\*.*?\*/", "", code, flags=re.S)
    stripped = "\n".join(line.split("//")[0] if not path.endswith(".css") else line for line in stripped.splitlines())
    return COLOR.findall(stripped)


@pytest.mark.parametrize("path, first, last", BLOCKS, ids=[f"{p}:{a[:30]}" for p, a, _ in BLOCKS])
def test_no_color_literal_in_the_added_lines(path, first, last):
    text = (STATIC / path).read_text(encoding="utf-8")
    assert first in text, f"{path}: the block starting {first!r} is gone (update this list with the lines)"
    assert not literals(path, block(text, first, last)), (path, first)


def test_the_check_finds_a_literal():
    path, first, last = BLOCKS[3]
    code = block((STATIC / path).read_text(encoding="utf-8"), first, last)
    assert literals(path, code.replace("return dos;", 'return { ...dos, ink: "#fff" };', 1))
