"""F14-a (the delta pass's fix package): the lines it adds to CSS rules and JavaScript strings name colors only through
the theme's tokens (uxr2-impl-common section 5), found by a piece of each line."""
import re

from helpers import REPO_ROOT

STATIC = REPO_ROOT / "mace" / "gui" / "static"
COLOR = re.compile(r"#[0-9a-fA-F]{3,8}\b|\brgba?\(|\bhsla?\(|:\s*(?:white|black|red|green|blue|gray|grey)\b")  # british-ok: a CSS color name
ADDED = {
    "css/db.css": ["table.kv.dbm-keys td { padding-right", "table.kv.dbm-keys td.num", "table.kv.dbm-keys-other td.dbm-src"],
    "css/setup.css": [".sf-mag-crow > .sf-mag-link { font-size"],
    "css/builder_crystal.css": [".bc-sec :is(h3, h4)", ".bc-sec-h :is(h3, h4)"],
    "js/lazy/builder_dialog.js": ['<div class="bld-alert" role="alert" hidden>'],
    "js/lazy/builder_crystal.js": ['<div class="bld-alert" role="alert" hidden>', 'id="bc-pos-none"', "The crystal is in P1 already."],
    "js/lazy/builder_screen.js": ['<div class="bld-alert" role="alert" hidden>', "Available once the run has a result."],
    "js/lazy/defect_dialog.js": ['style="min-width:5em"', 'id="defect-${k}-none"', 'id="dsize-name"'],
    "js/lazy/builder_util.js": ["The dialog is still reading the structure."],
    "js/docs/db.js": ["There is no earlier view to go back to.", "There is no later view to go forward to."],
    "js/docs/db/table.js": ["line.id = b.dataset.why = `dbv-why-"],
    "js/docs/db/material.js": ["const CMP_WHY =", "const DBL_CMP_WHY ="],
    "js/docs/db/calc.js": ['why(esc, "The output is not in this folder")'],
    "js/setup/schema_form.js": ['const why = grayedOf(f) || lockedOf(f), tip = why ? ` title="${esc(why)}"` : "";'],
}


def test_no_color_literal_in_the_lines_this_package_adds():
    for rel, pieces in ADDED.items():
        text = (STATIC / rel).read_text(encoding="utf-8")
        for piece in pieces:
            lines = [ln for ln in text.splitlines() if piece in ln]
            assert lines, (rel, piece)
            for ln in lines:
                assert not COLOR.search(ln), (rel, ln)
