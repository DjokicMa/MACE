"""UXR2-r1's new lines in the Atoms table and the small dialogs take their colors from the theme's tokens only
(css/tokens.css): no #rgb, rgb(), hsl() or color name in the JavaScript strings this package added (its inline styles
included). The lines are found by their content, so the check follows them when other lines of the file move. No
exception: none of these lines is data that is a color by its nature."""
import re

import pytest

import guiharness as H

STATIC = H.REPO_ROOT / "mace" / "gui" / "static"
# (file, the first line of a block, its last line)
BLOCKS = [
    # U-213, U-226: the Atoms table's moment column and unit headers
    ("js/editor/atoms_table.js", '// [header, key, class, data-c]', "const axisHead = "),
    ("js/editor/atoms_table.js", "const mom = hasMoments(doc && doc.structure);", "table.dataset.mom = String(mom);"),
    ("js/editor/atoms_table.js", '(mom ? `<td class="num" data-c="8">', '(mom ? `<td class="num" data-c="8">'),
    # U-214 a to c, U-174
    ("js/lazy/builder_bio.js", "function switchState(t, on) {", 't.nextElementSibling.textContent = on ? "Yes" : "No";'),
    ("js/lazy/cell_dialog.js", '<div class="row" role="radiogroup"', "Keep Cartesian positions</span></label></div>"),
    ("js/lazy/trash_dialog.js", "const when = String(state.retention_text", '<p class="small tr-when">Emptied'),
    ("js/lazy/trash_dialog.js", "// an empty Trash is a sentence", 'list.setAttribute("aria-label", "Items in the Trash");'),
    # U-217, U-224, U-228, U-188, U-214 d
    ("js/lazy/transform_dialog.js", '<span class="segment" role="radiogroup" aria-label="Cell"', '<span class="segment" role="radiogroup" aria-label="Cell"'),
    ("js/lazy/transform_dialog.js", '<b id="tr-readas-h"', '<b id="tr-readas-h"'),
    ("js/lazy/anim_export.js", "const sizeText = ", "const sizeText = "),
    ("js/lazy/anim_export.js", "// a trajectory file's frames", "\"the trajectory's frames\""),
    ("js/lazy/bonds_dialog.js", '<div class="grid3" style=', '<div class="grid3" style='),
    ("js/lazy/connect_ui.js", '<a id="diag-issue" style=', '<a id="diag-issue" style='),
    ("js/lazy/connect_ui.js", '($(".dlg-body :is(button, a[href])", d) || d).focus();', '($(".dlg-body :is(button, a[href])", d) || d).focus();'),
    ("js/lazy/update_dialog.js", '!t.version && !t.ref ? "No release found."', '!t.version && !t.ref ? "No release found."'),
    ("js/lazy/update_dialog.js", "const had = document.activeElement;", "const refocus = "),
    ("js/lazy/update_dialog.js", "if (refocus !== null", "if (again) again.focus();"),
]
# a color name as a word (a token's name such as --viewport-white is not one)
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
    hits = COLOR.findall(code_of(block(text, first, last)))
    assert not hits, (path, first, hits)


def test_the_check_finds_a_color_literal():
    """A mutation: a literal written into one of the blocks is found."""
    path, first, last = BLOCKS[12]
    text = (STATIC / path).read_text(encoding="utf-8").replace("color: var(--accent)", "color: #06c", 1)
    assert COLOR.findall(code_of(block(text, first, last)))
