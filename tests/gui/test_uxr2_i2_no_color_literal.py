"""The Calculation page's new lines (its figures on the plot document's builder, Open as Plot, the results and
spectra buttons, the resize, the image document's fit) take their colors from the theme's tokens only
(css/tokens.css): no #rgb, rgb(), hsl() or color name in the JavaScript and CSS they added, and no fixed sleep in
their browser file. The lines are found by their content (each block from its first line to its last), so the check
follows them when other lines of the file move."""
import re
from pathlib import Path

import pytest

import guiharness as H

STATIC = H.REPO_ROOT / "mace" / "gui" / "static"
# (file, the first line of a block, its last line)
BLOCKS = [
    ("js/docs/db/calc.js", "const NO_PLOT_TYPES = [\"SPOLBP\", \"ORBITALS\"];", "b.setAttribute(\"aria-describedby\", note.id);"),
    ("js/docs/db/calc.js", "function bandKinds(have) {", "(other.length ? `<p class=\"muted small\">Also stored:"),
    ("js/docs/db/calc.js", "async function drawBandDos(sec) {", "document.addEventListener(\"mace-colors\", retheme);"),
    ("js/docs/db/calc.js", "const pl = e.target.closest(\"[data-plot]\");", "if (!H.openResults || H.openResults(doc.output_rel"),
    ("js/docs/db/calc.js", "const two = BF.coopOneSet(d).spin_polarized;", "if (p.down && two) traces.push("),
    ("js/docs/plot.js", "export const settingOf = (get) =>", "return { ...BF.FIGURE_DEFAULTS, ...band, unit:"),
    ("css/db.css", ".dbc-fig.dbc-bf { height: 420px; }", ".dbc-more { margin: var(--s-2) 0; }"),
    ("css/plot.css", ".pv-img { flex: 0 1 auto;", ".pv-img { flex: 0 1 auto;"),
    # Compare's plots and heads, the page's words, the run strip's code
    ("js/docs/db/compare.js", "const CMP_CONFIG = {", "document.addEventListener(\"mace-colors\", retheme);"),
    ("js/docs/db/compare.js", "const runWords = (c) =>", "<tr class=\"dbcmp-note\"><td colspan="),
    ("js/docs/db/calc.js", "export const acadChip = (esc, c) =>", "export const acadChip = (esc, c) =>"),
    ("js/docs/db/calc.js", "const name = c.method_name || c.method,", "Lineage: ${esc(doc.lineage_note || doc.lineage"),
    ("js/docs/db/calc.js", "const cls = c.error_type ? c.error_text", "const cls = c.error_type ? c.error_text"),
    ("js/docs/db/calc.js", "const nd = doc.derived_count || 0,", "const nd = doc.derived_count || 0,"),
    ("js/docs/db/calc.js", "const zeroMode = (m) => Math.abs(", "<th class=\"num\">IR (km/mol)</th>"),
    ("js/lazy/properties_tab.js", "function codeWords(r) {", "return numbered && /^\\d+$/.test(release)"),
    ("css/db.css", ".dbx-view[data-view=calc] { scrollbar-gutter: stable; }", ".dbcmp-table tr.dbcmp-note td {"),
]
# a color name as a word (a token's name such as --viewport-white is not one)
COLOR = re.compile(r"#[0-9a-fA-F]{3,8}\b|\brgba?\(|\bhsla?\(|(?<![-\w])(?:white(?!-space)|black|red|green|blue|gray|grey|orange|yellow|purple)\b")  # british-ok: a CSS color name


def block(text, first, last):
    i = text.index(first)
    j = text.index(last, i)
    return text[i:text.index("\n", j) if "\n" in text[j:] else len(text)]


def literals(path, code):
    # comments name things in words; only the code is checked
    stripped = re.sub(r"/\*.*?\*/", "", code, flags=re.S)
    stripped = "\n".join(line.split("//")[0] if not path.endswith(".css") else line for line in stripped.splitlines())
    return COLOR.findall(stripped)


@pytest.mark.parametrize("path, first, last", BLOCKS, ids=[f"{p}:{a[:30]}" for p, a, _ in BLOCKS])
def test_no_color_literal_in_the_added_lines(path, first, last):
    text = (STATIC / path).read_text(encoding="utf-8")
    assert first in text, f"{path}: the block starting {first!r} is gone (update this list with the lines)"
    assert not literals(path, block(text, first, last)), (path, first)


def test_the_check_finds_a_literal():
    path, first, last = BLOCKS[6]
    code = block((STATIC / path).read_text(encoding="utf-8"), first, last)
    assert literals(path, code.replace("var(--s-2) 0;", "var(--s-2) 0; color: #fff;", 1))


def test_no_fixed_sleep_in_the_browser_file():
    for name in ("test_uxr2_i2_calc_e2e.py", "test_uxr2_i2_compare_e2e.py"):
        me = (Path(__file__).parent / name).read_text(encoding="utf-8")
        assert "time." + "sleep" not in me and "import time" not in me, name
