"""U-415 and the content halves of U-237, U-238 and U-247: help lines (UXR2-ad rows 5 and 9).

- ``mace update --help``: ``--check`` says "Report the current and the available version (fetches from origin;
  changes no file)"; ``setup_mace.py --help``: ``--add-to-path`` says "Add MACE to your PATH" (1.1.6: "Add
  Crystal Tools scripts to PATH").
- ``mace tau --help``: a blank line before "Masses:".
- Every argument of the tau, slice, animate, qe, calc and mlip sub-commands' help pages has a line of help text
  (the form of those pages is a later package's).

Every page is printed by ``mace_cli`` (or ``setup_mace.py``) as a subprocess.
"""
import re
import subprocess
import sys

import pytest

from helpers import MACE_CLI, REPO_ROOT, mace_env


def _help(tmp_path, *argv, script=MACE_CLI):
    pre = ["--no-banner"] if script == MACE_CLI else []
    p = subprocess.run([sys.executable, str(script), *pre, *argv, "--help"], cwd=str(tmp_path),
                       env=mace_env(tmp_path, MACE_SITE_CONFIG="none", USER="tester", COLUMNS="80"),
                       stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=300)
    assert p.returncode == 0, p.stderr
    return p.stdout


def _flat(text):
    return " ".join(text.split())


def test_update_check_says_what_it_does(tmp_path):
    text = _flat(_help(tmp_path, "update"))
    assert "--check Report the current and the available version (fetches from origin; changes no file)" in text


def test_setup_add_to_path_names_mace(tmp_path):
    text = _flat(_help(tmp_path, script=REPO_ROOT / "setup_mace.py"))
    assert "--add-to-path Add MACE to your PATH" in text
    assert "Crystal Tools" not in text


def test_tau_help_has_a_blank_line_before_masses(tmp_path):
    lines = _help(tmp_path, "tau").split("\n")
    i = next(k for k, ln in enumerate(lines) if ln.startswith("Masses:"))
    assert lines[i - 1] == "", lines[i - 2:i + 1]


PAGES = [("tau", "estimate"), ("tau", "strain"), ("tau", "fit"), ("slice",), ("animate",),
         ("qe", "pseudo", "cite"), ("qe", "pseudo", "unpack"), ("qe", "pseudo", "install"),
         ("calc", "list"), ("calc", "setup"), ("calc", "sp"), ("calc", "opt"), ("calc", "freq"), ("calc", "md"),
         ("calc", "charges"), ("mlip", "list"), ("mlip", "setup"), ("mlip", "fetch")]


def _bare(text):
    """The arguments of a help page's argument sections that have no help text."""
    out, section = [], False
    lines = text.split("\n")
    for k, ln in enumerate(lines):
        # argparse's sections ("options:", "backend options:"), not the epilog's ("Examples:", "examples:")
        if re.match(r"^[a-z][a-z ()]*:$", ln) and ln != "examples:":
            section = True
            continue
        if not ln.strip():
            section = False
            continue
        m = re.match(r"^  (\S.*?)(?:  +(\S.*))?$", ln)
        if not section or not m or m.group(2) or ln.startswith("   "):
            continue
        nxt = lines[k + 1] if k + 1 < len(lines) else ""
        if not re.match(r"^ {6,}\S", nxt):
            out.append(m.group(1))
    return out


@pytest.mark.parametrize("argv", PAGES, ids=["-".join(a) for a in PAGES])
def test_every_argument_has_a_line_of_help(tmp_path, argv):
    text = _help(tmp_path, *argv)
    assert _bare(text) == [], text
