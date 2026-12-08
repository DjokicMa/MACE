"""UXR2-e2a: the lines its commits add to the Jobs tab's and the Recover dialog's scripts and to the Jobs panel's style
rules name no color literal (``#rgb``, ``rgb(``, ``hsl(``, a color name); colors come from the theme's tokens
(``var(--...)``). The lines are e2a's against wave 4's merged tip (its base); they are found by their content, a block
from its first line to its last per run of added lines, as tests/gui/test_uxr2_r2_no_color_literal.py finds r2's, so
the check needs no git history and follows the lines when other lines of the file move. No exception: none of these
files holds color data."""
import re

import pytest

import guiharness as H

STATIC = H.REPO_ROOT / "mace" / "gui" / "static"
LITERAL = re.compile(r"#[0-9a-fA-F]{3,8}\b(?![-\w])|\brgba?\(|\bhsla?\(|(?<![-\w.])(?:white|black|red|green|blue|"
                     r"gray|grey|orange|yellow|purple)(?![-\w])")  # british-ok: a CSS color name
# (file, the first line of a block, its last line)
BLOCKS = [
    ("js/docs/jobs.js", "* (This folder / All my jobs), job array", "* this window ends (the mace-jobs-change"),
    ("js/docs/jobs.js", "let loading = false, recovering = false,", "const ACT_ICON = { details: \"info\", outp"),
    ("js/docs/jobs.js", "if (follow) { follow = false; followSubm", "load(true).then(() => { if (shown) sched"),
    ("js/docs/jobs.js", "const why = j.state === \"PENDING\" ? j.re", "aria-label=\"${esc(label)}\" title=\"${esc("),
    ("js/docs/jobs.js", "<td class=\"name\" title=\"${esc(j.deck_rel", "<td class=\"why\" title=\"${esc(why || \"\")}"),
    ("js/docs/jobs.js", "${act(\"details\", \"Details\", `Details of ", "${own ? \"\" : act(\"cancel\", \"Cancel\", `Ca"),
    ("js/docs/jobs.js", "html += `<table class=\"jobs-table\"><thea", "<th class=\"cpus\">CPUs</th><th class=\"why"),
    ("js/docs/jobs.js", "// one job: its own title; Recover Faile", "const one = body.ids && body.ids.length "),
    ("js/docs/jobs.js", "await recoverFlow(h, { title: one ? `Rec", "preview: () => h.apiTask(\"jobs/recover/p"),
    ("js/docs/jobs.js", "document.addEventListener(\"mace-jobs-cha", "document.addEventListener(\"mace-jobs-cha"),
    ("js/docs/recover_flow.js", "* what `mace recover --dry-run` would do", "* dry run's own (each entry's error_text"),
    ("js/docs/recover_flow.js", "*     title: the dialog's title, one: tr", "});\n}"),
    ("js/docs/recover_flow.js", "if (p.network && (p.ready || p.stale)) t", "if (!(await ask(p, o))) return null;"),
    ("js/docs/recover_flow.js", "const not = (r.results || []).filter((y)", "for (const x of not) toast(`${x.calc_id}"),
    ("css/submit.css", "/* one line per job: a free-text cell en", ".jobs-table :is(td.name, td.input, td.wh"),
    ("css/submit.css", "/* ... and cover the scroller's right pa", ".jobs-table tr.group td:last-child { pos"),
    ("css/submit.css", "/* the row's actions: one icon button ea", "* Reason or Node are left out (the Name "),
    ("css/submit.css", ".jobs-table th { white-space: normal; }", ".jobs-table td.trk { max-width: 80px; }"),
    ("css/submit.css", "/* Recover (recover_flow.js): the cause,", ".rec-raw .confirm-pre { margin: var(--s-"),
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
    path, first, last = BLOCKS[-1]
    text = (STATIC / path).read_text(encoding="utf-8")
    text = text.replace(first, first + "\n.rec-x { color: #fff; }", 1)
    assert any(LITERAL.search(re.sub(r"(?://|/\*).*$", "", l)) for l in block(text, first, last).splitlines())
