"""The plot documents' new lines take their colors from the theme's tokens only (css/tokens.css): no #rgb, rgb(),
hsl() or color name in the CSS rules and JavaScript strings this package added. The lines are found by their content
(each block from its first line to its last), so the check follows them when other lines of the file move."""
import re

import pytest

import guiharness as H

STATIC = H.REPO_ROOT / "mace" / "gui" / "static"
# (file, the first line of a block, its last line)
BLOCKS = [
    ("js/plotkit.js", "function closeMenus(refocus = true)", 'document.addEventListener("mace-doc-switch"'),
    ("js/docs/plot.js", "// the map's range: a line of text under the controls", "if (M) { const m = M.maps[o.which || 0];"),
    ("js/docs/plot.js", "// CRYSTAL wrote no Fermi level (a spin-locked SCF): where the plot's E_F is from", 'if (fn) fe.title = fn; else fe.removeAttribute("title");'),
    ("js/docs/plot.js", "// all temperatures: one hue from faint to strong", "// the color bar sits right of the plot"),
    ("js/docs/plot.js", "/* a phonon plot's Frequency from / to", "function bandFigure(d) {"),
    ("js/docs/plot.js", "const u = ph ? PK.UNIT_LABEL[o.unit] || o.unit : eU(doc);",'if (t.dataset.e === "fmin" || t.dataset.e === "fmax")'),
    ("js/docs/plot.js", "// a COOP/COHP run (its own document, or beside its bands)", "const cliKind = (d) =>"),
    ("js/docs/plot.js", "// the COOP run's own file (never the document's title)", "return cliCommand({ kind, file: relPath(dirOf(d.path), cp)"),
    ("js/bz_view.js", "/* each point's label beside its point on screen", "function fit() {"),
    ("js/docs/clicmd.js", "// a COOP or −COHP plot: its quantity and the energy window", "if (Number.isFinite(Number(emax)) && emax !== null) words.push(`--e-upper"),
    ("css/plot.css", ".pv-acts.pk-acts { gap: var(--s-0); }", ".pv-acts.pk-acts .tb-btn-text {"),
    ("css/plot.css", "/* where E_F is from when CRYSTAL wrote none", ".pv-note .pv-fermi {"),
    ("css/plot.css", "/* a select takes the width of its column", ".po-row select { width: 100%; }"),
    # the plot's exports, tables and menus (U-118 to U-127)
    ("js/plotkit.js", "/* plotly writes a quote inside a style attribute", "return `${head},${encodeURIComponent(svgQuotes("),
    ("js/plotkit.js", "// one file in another Plot style (the display keeps its own)", 'items.push({ v: `as:${s.id}:${fmt}`'),
    ("js/plotkit.js", "${f.range && extra ? `<div class=\"pk-head pk-zoom\"", "${f.range && extra ? `<div class=\"pk-head pk-zoom\""),
    ("js/plotkit.js", "// the figure mace plotting itself writes for this plot", 'if (f.pub) items.push("-", { v: "pub", label: "Publication Figure"'),
    ("js/docs/plot.js", "/* Export ▾ › PNG, SVG: the figure as shown.", "} finally { window.Plotly.purge(box); box.remove(); }"),
    ("js/docs/plot.js", "/* each column named by its quantity and unit, as plotted", "return dosBlock();"),
    ("js/docs/plot.js", "/* the menus offer what changes the drawing", "const SPIN_BANDS"),
    ("js/docs/plot.js", "/* the energy rows (Energy from / to, Fermi shift) in the unit", "const eStep"),
    ("js/docs/plot.js", "// Custom… of Background or Color pair", 'apply: (v) => [{ spin_colors: "custom"'),
    ("js/docs/plot.js", "// no run output beside the band file", "noZone: (e) =>"),
    ("js/docs/plot.js", "/* a log color axis's ticks", "return vals.length >= 2"),
    ("js/docs/plot.js", "/* a map's value column", "return unit ? `${name}_${unit}` : name;"),
    ("js/bz_view.js", "// noZone(err): the page's own sentence", "export function createBZ("),
    ("css/plot.css", "/* a select takes the rest of its row and its longest choice is whole", ".pk-catp .pk-row select {"),
    ("css/plot.css", "/* a plot menu's grayed item", ".pk-menu button:disabled:hover {"),
]
# a color name as a word (a token's name such as --viewport-white is not one)
COLOR = re.compile(r"#[0-9a-fA-F]{3,8}\b|\brgba?\(|\bhsla?\(|(?<![-\w])(?:white(?!-space)|black|red|green|blue|gray|grey|orange|yellow|purple)\b")  # british-ok: a CSS color name


def block(text, first, last):
    i = text.index(first)
    j = text.index(last, i)
    return text[i:text.index("\n", j) if "\n" in text[j:] else len(text)]


@pytest.mark.parametrize("path, first, last", BLOCKS, ids=[f"{p}:{a[:30]}" for p, a, _ in BLOCKS])
def test_no_color_literal_in_the_added_lines(path, first, last):
    text = (STATIC / path).read_text(encoding="utf-8")
    assert first in text, f"{path}: the block starting {first!r} is gone (update this list with the lines)"
    code = block(text, first, last)
    # comments say "white page" and the like in words; only the code is checked
    stripped = re.sub(r"/\*.*?\*/", "", code, flags=re.S)
    stripped = "\n".join(line.split("//")[0] if not path.endswith(".css") else line for line in stripped.splitlines())
    hits = COLOR.findall(stripped)
    assert not hits, (path, first, hits)
