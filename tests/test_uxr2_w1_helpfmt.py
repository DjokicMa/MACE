"""One look for the help pages: mace.utils.helpfmt.

Hand-written pages read "Usage:", "Options:" and "Examples:"; argparse's read
"usage:" and "options:", echoed the option name as the placeholder and ran
past 80 columns. The formatter gives argparse pages the hand-written form and
wrap_page re-wraps a hand-written page; neither is applied to a page here.
"""
import subprocess
import sys
import textwrap

import pytest

from conftest import REPO_ROOT

DESCRIPTION = ("Run the demo: a description sentence long enough to go past the end of "
               "an eighty-column terminal, so that it has to be wrapped as a paragraph.")
EPILOG = "Examples:\n  mace demo --count 2 a-name-that-stays-on-one-line-however-long-it-is-made"


def _help(columns):
    code = textwrap.dedent(f"""
        from mace.utils import helpfmt
        p = helpfmt.parser("demo", description={DESCRIPTION!r}, epilog={EPILOG!r})
        p.add_argument("--count", type=int, default=3, metavar="N",
                       help="How many times the demo runs its one small step; a help text "
                            "long enough to be wrapped at least once")
        p.add_argument("--flag", action="store_true", help="A flag")
        p.add_argument("--name", help="A name, no default")
        p.print_help()
        """)
    env = {"PATH": "/usr/bin:/bin", "COLUMNS": columns, "LANG": "C.UTF-8"}
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                       cwd=REPO_ROOT, env=env, timeout=60)
    assert r.returncode == 0, r.stderr
    return r.stdout


@pytest.mark.parametrize("columns", ["80", "120"])
def test_the_page_has_the_mace_form_at_79_columns(columns):
    out = _help(columns)
    lines = out.splitlines()
    assert lines[0].startswith("Usage: mace demo"), out
    assert "Options:" in lines and "options:" not in out, out
    assert "(default: 3)" in out and "A flag (default" not in out and "no default (default" not in out
    assert max(len(ln) for ln in lines if not ln.startswith("  mace demo")) <= 79, out
    assert EPILOG.splitlines()[1] in lines, out          # the examples as written


def test_a_wide_columns_value_is_honored():
    out = _help("1000")
    assert any("How many times" in ln and "at least once" in ln for ln in out.splitlines()), out
    assert any(DESCRIPTION in ln for ln in out.splitlines()), out


def test_a_unique_prefix_of_a_flag_is_accepted_unless_the_caller_says_no():
    from mace.utils import helpfmt
    p = helpfmt.parser("demo")
    p.add_argument("--count", type=int)
    assert p.parse_args(["--cou", "2"]).count == 2
    q = helpfmt.parser("build run", allow_abbrev=False)
    q.add_argument("--count", type=int)
    assert q.prog == "mace build run"
    with pytest.raises(SystemExit) as e:
        q.parse_args(["--cou", "2"])
    assert e.value.code == 2


def test_positional_arguments_heading():
    from mace.utils import helpfmt
    p = helpfmt.parser("demo")
    p.add_argument("target", help="What to work on")
    assert "Positional arguments:" in p.format_help()
    assert isinstance(p.formatter_class(prog="x"), helpfmt.MaceHelpFormatter)


PAGE = """
Usage: mace demo [options] FILE, a usage line long enough to pass seventy-nine columns
Run the demo on FILE: a description line long enough to be wrapped at seventy-nine columns.

Options:
  --step-code STEP=CODE With --spec: run step STEP (e.g. SP_2) in CODE (e.g. qe); repeatable
  --interactive         Start interactive planning, with a help text long enough to be wrapped
  --x N                 Short

Examples:
  mace demo --step-code SP_2=qe --interactive a_long_file_name_that_stays_whole_on_its_line.d12
"""


def test_wrap_page_keeps_flags_examples_and_usage():
    from mace.utils import helpfmt
    out = helpfmt.wrap_page(PAGE).split("\n")
    src = PAGE.split("\n")
    assert src[1] in out and src[-2] in out            # the usage line and the example
    assert "  --x N                 Short" in out       # a line that fits
    long = [ln for ln in out if len(ln) > 79]
    assert long == [src[1], src[-2]], long
    i = out.index("  --step-code STEP=CODE With --spec: run step STEP (e.g. SP_2) in CODE (e.g.")
    assert out[i + 1] == " " * 24 + "qe); repeatable"
    j = [k for k, ln in enumerate(out) if ln.startswith("  --interactive")][0]
    assert out[j + 1].startswith(" " * 24) and out[j + 1][24] != " "
    d = [k for k, ln in enumerate(out) if ln.startswith("Run the demo on FILE")][0]
    assert not out[d + 1].startswith(" ") and len(out[d]) <= 79
