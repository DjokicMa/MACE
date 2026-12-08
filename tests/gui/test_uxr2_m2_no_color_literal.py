"""The modes, volume and Structure Analysis documents' new lines take their colors from the theme's tokens only
(css/tokens.css): no #rgb, rgb(), hsl() or color name in the CSS rules and JavaScript strings this package added. The
lines are found by their content (each block from its first line to its last), so the check follows them when other
lines of the file move. No exception: none of these lines is data that is a color by its nature."""
import re

import pytest

import guiharness as H

STATIC = H.REPO_ROOT / "mace" / "gui" / "static"
# (file, the first line of a block, its last line)
BLOCKS = [
    # U-153, U-154, U-159: the modes document
    ("js/docs/freq.js", '<button class="tb-btn-text fv-qha" data-act="qha"', '<span>Quasi-harmonic Results</span></button>'),
    ("js/docs/freq.js", "// a QHA output's results document", "H.openResults(doc.path);"),
    ("js/docs/freq.js", "// a QHA output opens as its modes", '$(".fv-qha").hidden'),
    ("js/docs/freq.js", 'class="num">IR (km/mol)</span>', 'class="num">Raman (arb. units)</span>'),
    ("js/docs/freq.js", '<span role="gridcell">${zeroMode(m) ? "—"', '<span role="gridcell">${zeroMode(m) ? "—"'),
    ("js/docs/freq.js", "// the sticks in the top 80 px", "AX = 20"),
    ("js/docs/freq.js", "// round ticks from 0", 'class="lab tick-u"'),
    ("js/docs/freq.js", '<p class="muted small po-row po-stack fo-amp-note"', '<p class="muted small po-row po-stack fo-amp-note"'),
    ("css/freq.css", "/* the IR and Raman sticks (80 px)", ".fm-spec { flex: none;"),
    ("css/freq.css", ".fm-head, .fm-row { display: grid;", ".fm-head, .fm-row { display: grid;"),
    # U-160, U-161: Structure Analysis
    ("js/lazy/analysis_panel.js", "// the buttons, then the tab's command line", 'data-k="copycli"'),
    ("js/lazy/analysis_panel.js", 'd.querySelector(\'[data-k="copycli"]\').addEventListener', '"Command line copied"'),
    ("js/lazy/analysis_panel.js", "// the browser's own file control is hidden", 'box.querySelector(\'[data-k="pchoose"]\')'),
    ("js/lazy/analysis_panel.js", "rd.onload = () => {", 'box.querySelector(\'[data-k="ppath"]\').value = "";'),
    ("js/lazy/analysis_panel.js", '<label class="an-f"><span>Adsorbate</span>', "<span>Grid spacing (Å)</span>"),
    ("js/lazy/analysis_panel.js", "/** A source's name as written in print", "${esc(radiation(k))}"),
    ("js/lazy/analysis_panel.js", '<label class="an-f"><span>Radiation</span>', "<span>Crystallite size (nm)</span>"),
    ("css/analysis.css", "/* the panel's foot: the buttons, then the tab's command line", "#analysis-panel .an-pname"),
    # U-162: the volume document's slice map
    ("js/docs/volume.js", "// the color range of mace plotting's slices", "} else zr = MR.robustRange(values, { signed });"),
    ("js/docs/volume.js", "ncontours: d.opts.contours, autocontour: false,", "hovertemplate: `%{x:.2f}, %{y:.2f} Å: ${log"),
    ("js/docs/volume.js", "L.withUnit(`Distance along ⊥ ${a1}`", "L.withUnit(`Distance along ⊥ ${a1}`"),
    ("js/docs/volume.js", "/** A log color bar's ticks", "return vals.length >= 2"),
    ("css/volume.css", "/* plotly's mode bar on the map", ".vv-slice-plot:hover .modebar"),
]
# a color name as a word (a token's name such as --viewport-white is not one)
COLOR = re.compile(r"#[0-9a-fA-F]{3,8}\b|\brgba?\(|\bhsla?\(|(?<![-\w])(?:white(?!-space)|black|red|green|blue|gray|grey|orange|yellow|purple)\b")  # british-ok: a CSS color name


def block(text, first, last):
    i = text.index(first)
    j = text.index(last, i)
    return text[i:text.index("\n", j) if "\n" in text[j:] else len(text)]


def code_of(path, text):
    # comments say "the low end" and the like in words; only the code is checked
    stripped = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    return "\n".join(line.split("//")[0] if not path.endswith(".css") else line for line in stripped.splitlines())


@pytest.mark.parametrize("path, first, last", BLOCKS, ids=[f"{p}:{a[:30]}" for p, a, _ in BLOCKS])
def test_no_color_literal_in_the_added_lines(path, first, last):
    text = (STATIC / path).read_text(encoding="utf-8")
    assert first in text, f"{path}: the block starting {first!r} is gone (update this list with the lines)"
    hits = COLOR.findall(code_of(path, block(text, first, last)))
    assert not hits, (path, first, hits)


def test_the_check_finds_a_color_literal():
    """A mutation: a literal written into one of the blocks is found."""
    path, first, last = BLOCKS[-1]
    text = (STATIC / path).read_text(encoding="utf-8").replace("opacity: 0;", "opacity: 0; color: #fff;", 1)
    assert COLOR.findall(code_of(path, block(text, first, last)))
