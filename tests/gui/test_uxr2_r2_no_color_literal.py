"""UXR2-r2's new lines in the structure viewer, its tools, the Inspector and the image exports take their colors from
the theme's tokens only (css/tokens.css) or from what the view draws (the exported triad's colors are read from the
on-screen triad's computed paint): no #rgb, rgb(), hsl() or color name in the CSS rules and JavaScript strings this
package added. The lines are found by their content (each block from its first line to its last), so the check follows
them when other lines of the file move. No exception: none of these lines is data that is a color by its nature (the
element colors and the hatch tiles of print_patterns.js are not in them)."""
import re

import pytest

import guiharness as H

STATIC = H.REPO_ROOT / "mace" / "gui" / "static"
# (file, the first line of a block, its last line)
BLOCKS = [
    # U-159: the cells picker's link toggle
    ("js/cells_picker.js", '<button type="button" class="tb-btn-text sm cells-link"', "Same on All Axes</button>"),
    ("css/panelctx.css", ".cells-link { font-size: var(--fs-sm);", ".cells-link { font-size: var(--fs-sm);"),
    # U-215, U-216, depth cueing: Inspector › Range and Rendering
    ("js/viewport/display_panel.js", "function spinWhy(sp) {", 'return "Needs the spin moments of a CRYSTAL run of this structure.";'),
    ("js/viewport/display_panel.js", "let drawnLast = null;", "in the cell)`, warn: false };"),
    ("js/viewport/display_panel.js", "const info = curWhy ?", "const info = curWhy ?"),
    ("js/editor/inspector.js", '<div class="ins-row ins-btns"><button type="button" class="tb-btn-text ins-build"', 'data-cmd-run="build.supercell"'),
    ("css/editor.css", "/* the Cell and Symmetry sections' buttons", ".ins-row.ins-btns {"),
    ("js/lazy/settings_dialog.js", "// a fraction shown as a percentage", "const fmtNum"),
    # U-221, U-222, U-223: the tools and edits
    ("js/editor/main.js", "// the status bar's hovered atom was read before the edit", "hover(-1);"),
    ("js/editor/main.js", "// four atoms make a finished dihedral", '"Click an atom to start another measurement"'),
    ("js/editor/tools.js", "// one angle, the shorter way round", "[`turned ${shorter(orb.total)}`];"),
    ("js/editor/tools.js", "// in Sym mode one click adds the whole orbit", 'run: () => E.undo(e) });'),
    ("js/editor/commands.js", "function deleteSaid(ed, t) {", '{ label: "Undo", run: () => E.undo(ed) });'),
    ("css/editor.css", "/* Lasso draws a region; Orbit turns the view */", '[data-tool="orbit"] .viewer { cursor: all-scroll; }'),
    ("css/editor.css", "/* the gizmo lies under the panel's corner", ".vp-gz-panel.gz-left {"),
    ("js/viewport/gizmo_rotate.js", '<option value="view" hidden>View center</option>', '<option value="view" hidden>View center</option>'),
    ("js/viewport/gizmo_rotate.js", "// the view turns about its own center whatever the Pivot says", "Then click an atom: the selection turns about it"),
    ("js/viewport/gizmo_rotate.js", "// the wheels stay inside the view", "R = Math.max(30, Math.min(R,"),
    ("js/viewport/gizmo_overlay.js", "export function dockClear(panel, el, box) {", 'panel.classList.toggle("gz-left", !left);'),
    ("js/viewport/gizmo_move.js", "// the panel keeps clear of the arrows", "dockClear(panel, canvasEl(),"),
    ("js/viewport/pointer.js", "const slipped = d.kind", "if (d.moved && !slipped) return;"),
    # U-218: the camera's refits
    ("js/editor/main.js", "// (also after Show Polyhedra, opts.extra", "fitted = { ...fitted, view: v.getView() };"),
    ("js/viewport/scene.js", "let polyWas = { doc: null, on: false }", "deps.refit(s, d, { ...opts, extra: polyPoints() });"),
    ("js/viewport/scene.js", "function fitOpts(s, d, opts) {", "fitOpts(vdoc.structure, disp, deps.opts()));"),
    # U-219, U-220: the image exports
    ("js/lazy/export_svg.js", "export const TRIAD_SIZE", 'out.push("</g>");'),
    ("js/lazy/export_image.js", "const TS = o.triad ?", "const TS = o.triad ?"),
    ("js/lazy/export_image.js", "const side = Math.min(o.width, o.height)", "if (ti) g.drawImage("),
    ("js/lazy/export_image.js", "const tp = triad ? S.triadParts", "${S.triadMarkup(tp, m,"),
    ("js/viewport/print_patterns.js", "zf: depth(x.a) + x.r", "zf: depth(x.a) + x.r"),
    ("js/viewport/print_patterns.js", 'kind: "a", z: a.zf !== undefined', 'kind: "a", z: a.zf !== undefined'),
]
# a color name as a word (a token's name such as --viewport-white is not one)
COLOR = re.compile(r"#[0-9a-fA-F]{3,8}\b|\brgba?\(|\bhsla?\(|(?<![-\w])(?:white(?!-space)|black|red|green|blue|gray|grey|orange|yellow|purple)\b")  # british-ok: a CSS color name


def block(text, first, last):
    i = text.index(first)
    j = text.index(last, i)
    return text[i:text.index("\n", j) if "\n" in text[j:] else len(text)]


def code_of(path, text):
    # comments say what is drawn in words; only the code is checked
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
    path, first, last = BLOCKS[14]
    text = (STATIC / path).read_text(encoding="utf-8").replace("left: var(--s-3); }", "left: var(--s-3); color: #fff; }", 1)
    assert COLOR.findall(code_of(path, block(text, first, last)))
