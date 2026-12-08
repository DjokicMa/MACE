"""UXR2-e1: the lines its commits add to the Submit dialog's script and style sheet name no color literal
(``#rgb``, ``rgb(``, ``hsl(``, a color name); colors come from the theme's tokens (``var(--...)``). The lines are e1's
against wave 3's integrated tip (its base); they are found by their content, a block from its first line to its last
per run of added lines, as tests/gui/test_uxr2_r2_no_color_literal.py finds r2's, so the check needs no git history
and follows the lines when other lines of the file move. No exception: neither file holds color data."""
import re

import pytest

import guiharness as H

STATIC = H.REPO_ROOT / "mace" / "gui" / "static"
LITERAL = re.compile(r"#[0-9a-fA-F]{3,8}\b(?![-\w])|\brgba?\(|\bhsla?\(|(?<![-\w.])(?:white|black|red|green|blue|"
                     r"gray|grey|orange|yellow|purple)(?![-\w])")  # british-ok: a CSS color name
# (file, the first line of a block, its last line)
BLOCKS = [
    ("js/lazy/submit_dialog.js", "// a run's seconds as the notice says th", "H.toast(msg, failed.length || r.code ? \"error\" : \"success\", action);\n}"),
    ("js/lazy/submit_dialog.js", "// \"Then run the rest of a workflow\": CR", "const workflowRow = () => (state.preview"),
    ("js/lazy/submit_dialog.js", "const out = { array: !!o.array, record: ", "const out = { array: !!o.array, record: "),
    ("js/lazy/submit_dialog.js", "if (o.progress && workflowRow()) out.pro", "if (o.progress && workflowRow()) out.pro"),
    ("js/lazy/submit_dialog.js", "if (state.where === \"slurm\" && (caps.net", "if (state.where === \"slurm\" && (caps.net"),
    ("js/lazy/submit_dialog.js", "// the queue cannot take jobs here: the ", "else { btn.removeAttribute(\"title\"); btn"),
    ("js/lazy/submit_dialog.js", "const label = state.where === \"local\" ? ", ": `Nothing is submitted until you click "),
    ("js/lazy/submit_dialog.js", "// SLURM's account: one clause and Chang", "data-act=\"account-change\" title=\"${H.esc"),
    ("js/lazy/submit_dialog.js", ": queue.name === \"none\" ? (queue.site_no", "<span class=\"muted\">(${H.esc(queue.cores"),
    ("js/lazy/submit_dialog.js", "// what the dialog leaves out for this q", "if (queue.site_note && !head.includes('d"),
    ("js/lazy/submit_dialog.js", "// CRYSTAL's job sizes and node types (m", "const want = (key) => (unit() === \"deck\""),
    ("js/lazy/submit_dialog.js", "const sources = [];", "const src = (o) => { if (o && o.source) "),
    ("js/lazy/submit_dialog.js", "if (res.scf && want(\"resources\")) rows.p", "if (res.scf && want(\"resources\")) rows.p"),
    ("js/lazy/submit_dialog.js", "if (want(\"walltime\") && ((wall.scf && wa", "if (want(\"walltime\") && ((wall.scf && wa"),
    ("js/lazy/submit_dialog.js", "if (want(\"by-type\") && Object.values(byT", "if (want(\"by-type\") && Object.values(byT"),
    ("js/lazy/submit_dialog.js", "if (ex.qos && want(\"qos\")) rows.push([\"Q", "if (ex.constraint && want(\"constraint\"))"),
    ("js/lazy/submit_dialog.js", "if (nf && want(\"node-types\")) rows.push(", "if (nf && want(\"node-types\")) rows.push("),
    ("js/lazy/submit_dialog.js", "if ((extra.value || []).length && want(\"", "if ((extra.value || []).length && want(\""),
    ("js/lazy/submit_dialog.js", "// rules want the term and its value dir", "`<dt data-site=\"${H.esc(k.toLowerCase()."),
    ("js/lazy/submit_dialog.js", "// the check of the codes this dialog su", "const r = await H.shell().apiTask(\"submit/site-che"),
    ("js/lazy/submit_dialog.js", "const scratchField = (o) => `<label clas", "const scratchField = (o) => `<label clas"),
    ("js/lazy/submit_dialog.js", "${workflowRow() ? `<label class=\"f inlin", "${answers(\"walltime\") ? `<label class=\"f"),
    ("js/lazy/submit_dialog.js", "${onSlurm() ? `<fieldset class=\"sub-ex\">", "${onSlurm() ? `<fieldset class=\"sub-ex\">"),
    ("js/lazy/submit_dialog.js", "${groups.map((g) => `<label class=\"tog\">", "${groups.map((g) => `<label class=\"tog\">"),
    ("js/lazy/submit_dialog.js", "${p ? (p.foreign_scripts || []).map((f) ", "(it has ${H.esc(f.has)} lines and no ${H"),
    ("js/lazy/submit_dialog.js", "html += `<div class=\"sub-row\"><span class=\"sub-k\">Inputs (${", "html += `<div class=\"sub-row\"><span class=\"sub-k\">Inputs (${"),
    ("js/lazy/submit_dialog.js", "${queue.can_submit ? \"\" : `<span class=\"", "${queue.can_submit ? \"\" : `<span class=\""),
    ("js/lazy/submit_dialog.js", "// a refusal: the command's own words ar", "if (p.code && state.where === \"slurm\" &&"),
    ("js/lazy/submit_dialog.js", "// too few finished runs to estimate fro", "const few = (x) => !x.wall && !x.error &"),
    ("js/lazy/submit_dialog.js", ": few(x) ? `${one ? \"No estimate yet: \" ", ": few(x) ? `${one ? \"No estimate yet: \" "),
    ("js/lazy/submit_dialog.js", "// the advisory line only beside an esti", "return `<div class=\"sub-row\"><span class=\"sub-k\">Runtime est"),
    ("js/lazy/submit_dialog.js", "// a local run is a long task: the dialo", "// and one notice that opens the output"),
    ("js/lazy/submit_dialog.js", "localRunDone(H, r, unit());", "localRunDone(H, r, unit());"),
    ("js/lazy/submit_dialog.js", "else if (b.dataset.act === \"account-chan", "pop.hidden = !pop.hidden; help.setAttrib"),
    ("js/lazy/submit_dialog.js", "// the Site settings fold stays as the u", "body.addEventListener(\"toggle\", (e) => {"),
    ("css/submit.css", "/* the Scratch directory box takes the r", ".sub-ex { border: 0; padding: 0; margin:"),
    ("css/submit.css", ".sub-ex-opts { display: flex; flex-wrap:", ".sub-ex > .field { display: block; clear"),
    ("css/submit.css", "/* the Site row's resolved values (mace ", ".sub-site-fold > summary:focus-visible {"),
]


def block(text, first, last):
    """The lines from the one holding ``first`` to the one where ``last`` (after it) ends."""
    i = text.index(first)
    j = text.index(last, i) + len(last)
    return text[text.rindex("\n", 0, i) + 1:text.index("\n", j) if "\n" in text[j:] else len(text)]


@pytest.mark.parametrize("path, first, last", BLOCKS, ids=[f"{p}:{a[:30]}" for p, a, _ in BLOCKS])
def test_no_color_literal_in_the_added_lines(path, first, last):
    text = (STATIC / path).read_text(encoding="utf-8")
    assert first in text, f"{path}: the block starting {first!r} is gone (update this list with the lines)"
    bad = [l for l in block(text, first, last).splitlines() if LITERAL.search(re.sub(r"(?://|/\*).*$", "", l))]
    assert bad == [], bad


def test_the_check_finds_a_color_literal():
    """A mutation: a literal written into one of the blocks is found."""
    path, first, last = BLOCKS[0]
    text = (STATIC / path).read_text(encoding="utf-8")
    text = text.replace(first, first + "\n  color: #fff;", 1)
    assert any(LITERAL.search(re.sub(r"(?://|/\*).*$", "", l)) for l in block(text, first, last).splitlines())
