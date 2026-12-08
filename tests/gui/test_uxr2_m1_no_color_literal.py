"""UXR2-m1's new lines in the results documents, Run Analysis and the Frames view take their colors from the theme's
tokens only (css/tokens.css): no #rgb, rgb(), hsl() or color name in the CSS rules and JavaScript strings this package
added. The lines are found by their content, so the check follows them when other lines of the file move. One
exception, named: the 3D axis line of mech.js keeps its transparent axis background, "rgba(0,0,0,0)", as it was before
this package (no color: the scene's own background shows through). No fixed sleep in this package's test files."""
import re
from pathlib import Path

import pytest

import guiharness as H

STATIC = H.REPO_ROOT / "mace" / "gui" / "static"
HERE = Path(__file__).resolve().parent
# (file, the first line of a block, its last line)
BLOCKS = [
    # U-156: a number in scientific form
    ("js/docs/mech.js", "const pow10 = (v, d = 1) => {", "return k === 0 ? m.replace("),
    # U-151: the opening camera
    ("js/docs/mech.js", "const box = el.getBoundingClientRect(), k = 1.7", "camera: { eye: { x: 1.25 * k"),
    # b's index ellipsoid in Dark: tick labels and titles in the theme's ink, drawn again on a theme change
    ("js/docs/mech.js", "const ax = (t) => ({ title: { text: t, font: { color: ink } }", "const ax = (t) => ({ title: { text: t, font: { color: ink } }"),
    ("js/docs/mech.js", 'document.addEventListener("mace-theme", () => { if (doc && doc.mech', 'document.addEventListener("mace-theme", () => { if (doc && doc.mech'),
    ("js/docs/mech.js", 'colorbar: { title: { text: `${f.symbol}${f.unit ? ` (${f.unit})` : ""}`, side: "right", font: { color: ink } }',
     'colorbar: { title: { text: `${f.symbol}${f.unit ? ` (${f.unit})` : ""}`, side: "right", font: { color: ink } }'),
    # b's CPHF tiles
    ("js/docs/mech.js", "const pe = de && de.principal_epsilon, ri = de && de.refractive_indices;", "if (de && c) {"),
    # U-157, U-131, 116b-06 (c): Run Analysis
    ("js/docs/runplot.js", 'import { AXIS_NUMBERS } from "./bandfig.js";', 'import { AXIS_NUMBERS } from "./bandfig.js";'),
    ("js/docs/runplot.js", 'meta: "cycles", marker: { color: css("--text-2") }', 'meta: "cycles", marker: { color: css("--text-2") }'),
    ("js/docs/runplot.js", "if (el.clientWidth >= 420) lay.legend = PK.legendSide();", "if (el.clientWidth >= 420) lay.legend = PK.legendSide();"),
    ("js/docs/runplot.js", "if (!traces.length) {", "return { traces, layout: lay };"),
    # the view strip, the tiles (CSS)
    ("css/mechanics.css", ".mv-tile-l { font-size: var(--fs-xs); color: var(--text-2); }", ".mv-tile-v {"),
    ("css/mechanics.css", ".mv-seg { gap: 0;", ".mv-seg > .rp-tabopts {"),
    # U-152: the Frames view
    ("css/properties.css", ".thm-cli-row .anr-cli { margin-top: 0; flex: 1; min-width: 0; overflow-wrap: normal;", ".thm-cli-row .anr-cli {"),
    ("css/properties.css", ".frm-player:has(> .thm-view) { display: grid; grid-template-columns: minmax(260px, 3fr)", ".frm-player > .thm-cli-row {"),
]
# the one pre-existing literal the moved axis line carries (see the docstring)
KEPT = 'backgroundcolor: "rgba(0,0,0,0)"'
# a color name as a word (a token's name such as --text-2 is not one)
COLOR = re.compile(r"#[0-9a-fA-F]{3,8}\b|\brgba?\(|\bhsla?\(|(?<![-\w])(?:white(?!-space)|black|red|green|blue|gray|grey|orange|yellow|purple)\b")  # british-ok: a CSS color name


def block(text, first, last):
    i = text.index(first)
    j = text.index(last, i)
    return text[i:text.index("\n", j) if "\n" in text[j:] else len(text)]


def code_of(text):
    # comments say what is drawn in words; only the code is checked
    stripped = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    return "\n".join(re.sub(r"(^|\s)//.*$", "", line) for line in stripped.splitlines())


@pytest.mark.parametrize("path, first, last", BLOCKS, ids=[f"{p}:{a[:30]}" for p, a, _ in BLOCKS])
def test_no_color_literal_in_the_added_lines(path, first, last):
    text = (STATIC / path).read_text(encoding="utf-8")
    assert first in text, f"{path}: the block starting {first!r} is gone (update this list with the lines)"
    hits = COLOR.findall(code_of(block(text, first, last)).replace(KEPT, ""))
    assert not hits, (path, first, hits)


def test_the_check_finds_a_color_literal():
    """A mutation: a literal written into one of the blocks is found."""
    assert COLOR.findall(code_of('meta: "cycles", marker: { color: "#e5484d" }'))
    assert COLOR.findall(code_of(".mv-seg > [role=\"tab\"] { background: white; }"))
    assert not COLOR.findall(code_of(".mv-seg > [role=\"tab\"] { background: var(--surface); white-space: nowrap; }"))


def test_no_fixed_sleep_in_this_package_s_tests():
    for p in sorted(HERE.glob("test_uxr2_m1_*.py")):
        assert "time." + "sleep" not in p.read_text(encoding="utf-8"), p.name
