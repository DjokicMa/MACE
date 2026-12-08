"""``mace setup`` in the command registry: ``mace help setup`` prints the group "Setup and information" with its new
first row and points at the command's own help (as ``mace help gui`` does, tests/test_cli_groups.py), and
``mace setup --help`` is the command's help. Through the real ``mace_cli``."""
import re

from helpers import minimal_env, run_mace

ROW = "What MACE can use here, and how to install the rest"


def _mace(tmp_path, *args):
    r = run_mace(*args, cwd=tmp_path, env=minimal_env(COLUMNS="200"), stdin=None, timeout=120)
    return r.returncode, re.sub(r"\x1b\[[0-9;]*m", "", r.stdout), r.stderr


def test_help_setup_is_the_group_with_its_row_and_the_hint(tmp_path):
    rc, out, err = _mace(tmp_path, "help", "setup")
    assert rc == 0, err
    lines = out.splitlines()
    assert any(ln.startswith("Setup and information") for ln in lines), out
    row = next(ln for ln in lines if ln.strip().startswith("setup ") and ROW in ln)
    site = next(i for i, ln in enumerate(lines) if ln.strip().startswith("site "))
    assert lines.index(row) < site, out
    assert lines[-1] == "mace setup --help for its options.", lines[-3:]
    assert "mace <command> --help shows a command's options and examples." not in out
    assert out != _mace(tmp_path, "setup", "--help")[1]


def test_setup_help_is_the_command_help(tmp_path):
    rc, out, err = _mace(tmp_path, "setup", "--help")
    assert rc == 0, err
    for words in ("Usage: mace setup list", "mace setup install python", "mace setup acknowledgments",
                  "The command line of Settings > Install and set up.", "--withdraw ID", "--academic", "Examples:"):
        assert words in out, words
    assert all(len(ln) <= 79 for ln in out.splitlines()), [ln for ln in out.splitlines() if len(ln) > 79]


def test_the_general_help_lists_setup_once(tmp_path):
    rc, out, err = _mace(tmp_path, "--help")
    assert rc == 0, err
    assert len([ln for ln in out.splitlines() if re.match(r"^  setup +" + re.escape(ROW) + r"$", ln)]) == 1, out
