"""F13-c (the final review's area A, FR-A.md), what a function or a Setup run shows without a browser.

FR-A-2/23: a level of the SCF tolerances that SP offers and FREQ does not (Loose) kept for a FREQ is reset and named
in the result, so the form loads (the pane drops it with a toast), and the driver's stop for a menu without the
answer names the setting, not the question's regular expression. FR-A-25: the workflow review's "the later steps
could not be previewed" says why in one sentence (a missing program by its name, no traceback, no full path), and a
CLI warning is shown without the plain terminal's "[WARN]" tag. And the lines this package adds to CSS and
JavaScript hold no color literal (uxr2-impl-common section 5: colors only through the theme's tokens)."""
import json
import re
import sys

import pytest

import guiharness as H

sys.path.insert(0, str(H.REPO_ROOT))
from mace.gui import setup as S  # noqa: E402

TRACEBACK = """Traceback (most recent call last):
  File "/opt/conda/lib/python3.12/subprocess.py", line 1955, in _execute_child
    raise child_exception_type(errno_num, err_msg, err_filename)
FileNotFoundError: [Errno 2] No such file or directory: 'bash'
"""


def _run(work, path, rel, mode, calc, answers):
    store = {}
    get = lambda k: store.get(json.dumps(k, default=str))  # noqa: E731
    put = lambda k, v, n: store.__setitem__(json.dumps(k, default=str), v)  # noqa: E731
    req = S.Request({"answers": answers, "patches": {}, "preview": False})
    return S.run_setup(req, mode, calc, work, path, rel, S.source_key(mode, path), get, put, None, schema_info=S.schema())


def test_a_loose_tolerance_kept_for_freq_is_reset_and_named(tmp_path):
    pytest.importorskip("ase")
    cif = H.EXAMPLES / "structures" / "MgO.cif"
    r = _run(tmp_path / "freq", cif, "structures/MgO.cif", "cif2d12", "FREQ", {"tolerance": "Loose"})
    assert r["dropped_answers"] == [{"id": "tolerance", "label": "SCF tolerances", "value": "Loose"}]
    assert json.loads(r["json_text"])["calculation_type"] == "FREQ"
    # SP offers Loose: kept, asked and written
    r = _run(tmp_path / "sp", cif, "structures/MgO.cif", "cif2d12", "SP", {"tolerance": "Loose"})
    assert r["dropped_answers"] == []
    row = next(x for x in r["form"] if x["id"] == "tolerance")
    assert row["value"] == "Loose", row


def test_the_drivers_menu_stop_names_the_setting():
    error = "no menu line '<n>: Loose' for the question matching 'Select (tolerance level|SCF convergence level)'"
    assert S.driver_error(error) == "its SCF tolerances menu has no Loose"
    assert S.driver_error("more than 400 questions: stopped") == "more than 400 questions: stopped"


def test_a_projection_that_stopped_says_why_in_one_sentence():
    from mace.gui import workflow_build as W
    said = W.projection_failure(None, TRACEBACK)
    assert said == "bash was not found on this machine."
    # the projection's own refusal is kept, a full path cut to its name
    assert W.projection_failure({"ok": False, "error": "no OPT deck in /mnt/x/y/run"}, "") == "no OPT deck in run."
    said = W.projection_failure(None, 'Traceback (most recent call last):\n  File "/a/b.py", line 3\nValueError: no cell in /a/b/c.json\n')
    assert said == "no cell in c.json.", said
    for bad in ("Traceback", "File \"", "Error:", "/"):
        assert bad not in W.projection_failure(None, TRACEBACK)


def test_a_cli_warning_is_shown_without_its_level_tag():
    from mace.gui import submit as sub
    assert sub._cli_warnings("[WARN] Warning: No OPT jobs were submitted\nplain\n") == ["Warning: No OPT jobs were submitted"]


# ------------------------------------------------------------ colors only through the theme's tokens
STATIC = H.REPO_ROOT / "mace" / "gui" / "static"
COLOR = re.compile(r"#[0-9a-fA-F]{3,8}\b|\brgba?\(|\bhsla?\(|:\s*(?:white|black|red|green|blue|gray|grey)\b")  # british-ok: a CSS color name
# each line this package adds or changes in a CSS rule or a JavaScript string, by a piece of it
ADDED = {
    "css/setup.css": [".su-refused { display: flex", "border-left: 3px solid var(--danger)", ".su-code-meta { grid-column",
                      '.sf-field[data-type="orderings"]', ".sf-field > .sf-mag-actions", '.sf-mag-actions button[aria-disabled="true"]',
                      ".su-foot-state > span:not(.spinner)"],
    "js/setup/schema_form.js": [".sf-field > .sf-meta, .sf-field > .sf-grayed", ".sf-ktype { grid-column",
                                ".sf-sec > summary, .sf-sec > :is(h3, h4)", ".sf-sec-h > :is(h3, h4)"],
    "css/submit.css": [".bat-plan-wide", ".bat-table .bat-changes"],
}


def test_no_color_literal_in_the_lines_this_package_adds():
    for rel, pieces in ADDED.items():
        text = (STATIC / rel).read_text()
        for piece in pieces:
            lines = [ln for ln in text.splitlines() if piece in ln]
            assert lines, (rel, piece)
            for ln in lines:
                assert not COLOR.search(ln), (rel, ln)
